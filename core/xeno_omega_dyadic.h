/*
 * core/xeno_omega_dyadic.h — OMEGA-DYADIC-ENVELOPE: Exact Dyadic Heads,
 * Certified Top-k/Top-p Support Predicates & Lazy Envelope Sampler
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance:
 *   Clean-room C99 port of bahira/omega-inference (Apache-2.0):
 *     - src/omega_inference/dyadic.py (m * 2^e exact dyadic heads & cross-shift cmp)
 *     - src/omega_inference/core.py   (support_cert for Top-k/Top-p, envelope_sample)
 *     - src/omega_inference/superpage.py (superpage pruning semantics)
 *
 * Guarantees:
 *   - xeno_dyadic_cmp_gt_i64: exact comparison of a*2^ea > b*2^eb for ALL int64_t
 *     and int32_t exponents with zero UB and zero overflow (handles 2^53 vs 2^53+1).
 *   - xeno_dyadic_argmax_exact: matches FP64 dequant(M, exps) @ q + bias identically
 *     (first index on ties) with 0 quantization gap between stored head and oracle.
 *   - xeno_omega_support_cert_topk / topp: sound for EVERY completion w in [lo, hi].
 *   - xeno_omega_envelope_sample: zero log(), 100% identical sampled index to full
 *     CDF evaluation (first j with cum[j] > u * total) while lazily evaluating only
 *     necessary high-gap entries inside the feasible bracket.
 *
 * Header-only strict C99, zero external deps,
 * -Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe.
 */

#ifndef XENO_OMEGA_DYADIC_H
#define XENO_OMEGA_DYADIC_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t xeno_omega_bitlen_u64(uint64_t v) {
    uint32_t bl = 0u;
    while (v != 0u) {
        bl++;
        v >>= 1;
    }
    return bl;
}

static inline uint64_t xeno_omega_abs_i64(int64_t x) {
    if (x >= 0) return (uint64_t)x;
    return (uint64_t)0 - (uint64_t)x;
}

/* Exact comparison: returns 1 iff a * 2^ea > b * 2^eb, else 0.
 * Zero overflow for ALL int64_t values (incl. INT64_MIN) and int32_t exponents. */
static inline int xeno_dyadic_cmp_gt_i64(
    int64_t  a,
    int32_t  ea,
    int64_t  b,
    int32_t  eb,
    int     *out_overflow
) {
    if (out_overflow) *out_overflow = 0;
    if (a == 0 && b == 0) return 0;
    if (a >= 0 && b < 0) return 1;
    if (a < 0 && b >= 0) return 0;
    if (a == 0) return 0; /* b > 0 */
    if (b == 0) return 1; /* a > 0 */

    int neg = (a < 0);
    uint64_t ua = xeno_omega_abs_i64(a);
    uint64_t ub = xeno_omega_abs_i64(b);
    int64_t top_a = (int64_t)xeno_omega_bitlen_u64(ua) + (int64_t)ea;
    int64_t top_b = (int64_t)xeno_omega_bitlen_u64(ub) + (int64_t)eb;

    int mag_gt;
    if (top_a != top_b) {
        mag_gt = (top_a > top_b) ? 1 : 0;
    } else {
        /* Exact alignment fits strictly within uint64_t because top_a == top_b! */
        if (ea >= eb) {
            int64_t diff = (int64_t)ea - (int64_t)eb;
            if (diff >= 64) {
                mag_gt = 1;
            } else {
                uint64_t sa = ua << (uint32_t)diff;
                mag_gt = (sa > ub) ? 1 : 0;
            }
        } else {
            int64_t diff = (int64_t)eb - (int64_t)ea;
            if (diff >= 64) {
                mag_gt = 0;
            } else {
                uint64_t sb = ub << (uint32_t)diff;
                mag_gt = (ua > sb) ? 1 : 0;
            }
        }
    }
    if (!neg) return mag_gt;
    /* Both negative: a > b iff |a| < |b|. */
    if (top_a != top_b) return (top_a < top_b) ? 1 : 0;
    if (ea >= eb) {
        int64_t diff = (int64_t)ea - (int64_t)eb;
        if (diff >= 64) return 0;
        uint64_t sa = ua << (uint32_t)diff;
        return (sa < ub) ? 1 : 0;
    } else {
        int64_t diff = (int64_t)eb - (int64_t)ea;
        if (diff >= 64) return 1;
        uint64_t sb = ub << (uint32_t)diff;
        return (ua < sb) ? 1 : 0;
    }
}

static inline double xeno_dyadic_dequant_entry_f64(int16_t m, int8_t e) {
    return ldexp((double)m, (int)e);
}

/* Quantizes a row of FP64 weights to exact dyadic w_hat[j] = m[j] * 2^e
 * with int16_t mantissas in [-32767, 32767] and shared power-of-two exponent e. */
static inline void xeno_dyadic_quantize_row_f64(
    const double *row,
    uint32_t      d,
    int16_t      *out_m,
    int8_t       *out_e
) {
    double amax = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double av = fabs(row[j]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0 || !isfinite(amax)) {
        for (uint32_t j = 0u; j < d; ++j) out_m[j] = 0;
        *out_e = 0;
        return;
    }
    int fexp = 0;
    (void)frexp(amax, &fexp); /* amax in [0.5, 1) * 2^fexp */
    int e = fexp - 15;        /* amax / 2^e in [16384, 32768) */
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    double inv_scale = ldexp(1.0, -e);
    for (uint32_t j = 0u; j < d; ++j) {
        double scaled = row[j] * inv_scale;
        if (scaled > 32767.0) scaled = 32767.0;
        if (scaled < -32767.0) scaled = -32767.0;
        long q = (scaled >= 0.0) ? (long)(scaled + 0.5) : (long)(scaled - 0.5);
        out_m[j] = (int16_t)q;
    }
    *out_e = (int8_t)e;
}

/* Exact argmax of dequant(M_rows, exps) @ q_i16 + bias (bias scaled by 2^0).
 * Ties break to the smallest token index. */
static inline int xeno_dyadic_argmax_exact(
    const int16_t *M_rows,
    const int8_t  *exps,
    const int32_t *bias,
    uint32_t       V,
    uint32_t       D,
    const int16_t *q_i16,
    uint32_t      *out_idx
) {
    if (!M_rows || !exps || !q_i16 || !out_idx || V == 0u || D == 0u) return -1;
    uint32_t best_j = 0u;
    int64_t best_num = 0;
    int32_t best_e = 0;
    int ov = 0;

    for (uint32_t j = 0u; j < V; ++j) {
        const int16_t *row = M_rows + (size_t)j * (size_t)D;
        int64_t dot = 0;
        for (uint32_t d = 0u; d < D; ++d) {
            dot += (int64_t)row[d] * (int64_t)q_i16[d];
        }
        int32_t ej = (int32_t)exps[j];
        int64_t num = dot;
        int32_t e_eff = ej;
        if (bias && bias[j] != 0) {
            /* Add exact integer bias (2^0) to dot * 2^ej cleanly when span allows. */
            if (ej == 0) {
                num = dot + (int64_t)bias[j];
            } else if (ej > 0 && ej <= 30) {
                num = (int64_t)((uint64_t)dot << (uint32_t)ej) + (int64_t)bias[j];
                e_eff = 0;
            } else if (ej < 0 && -ej <= 30) {
                num = dot + (int64_t)((uint64_t)(int64_t)bias[j] << (uint32_t)(-ej));
                e_eff = ej;
            } else {
                return -2;
            }
        }
        if (j == 0u || xeno_dyadic_cmp_gt_i64(num, e_eff, best_num, best_e, &ov)) {
            best_j = j;
            best_num = num;
            best_e = e_eff;
        }
    }
    *out_idx = best_j;
    return 0;
}

/* Sound Top-k support certificate: returns 1 iff for EVERY w in [lo, hi],
 * support[0..k-1] is strictly the exact Top-k (descending, ties -> smaller index). */
static inline int xeno_omega_support_cert_topk(
    const double   *lo,
    const double   *hi,
    uint32_t        n,
    const uint32_t *support,
    uint32_t        k
) {
    if (!lo || !hi || !support || k == 0u || k > n) return 0;
    uint8_t *in_s = (uint8_t *)calloc((size_t)n, 1u);
    if (!in_s) return 0;
    for (uint32_t idx = 0u; idx < k; ++idx) {
        uint32_t s = support[idx];
        if (s >= n || in_s[s]) {
            free(in_s);
            return 0;
        }
        in_s[s] = 1u;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (lo[i] > hi[i]) {
            free(in_s);
            return 0;
        }
    }
    int ok = 1;
    for (uint32_t idx = 0u; idx < k && ok; ++idx) {
        uint32_t i = support[idx];
        for (uint32_t j = 0u; j < n; ++j) {
            if (in_s[j]) continue;
            /* i must strictly beat j under worst case (w[i]=lo[i], w[j]=hi[j]). */
            int beats = (lo[i] > hi[j]) || (lo[i] == hi[j] && i < j);
            if (!beats) {
                ok = 0;
                break;
            }
        }
    }
    free(in_s);
    return ok;
}

/* Sound Top-p (nucleus) support certificate (clean-room port of omega-inference):
 * returns 1 iff support[0..k-1] is the exact nucleus prefix for ALL non-negative
 * completions w in [lo, hi]. */
static inline int xeno_omega_support_cert_topp(
    const double   *lo,
    const double   *hi,
    uint32_t        n,
    const uint32_t *support,
    uint32_t        k,
    double          p
) {
    if (!lo || !hi || !support || k == 0u || k > n || !(p > 0.0 && p <= 1.0)) return 0;
    for (uint32_t i = 0u; i < n; ++i) {
        if (lo[i] < 0.0 || hi[i] < lo[i]) return 0;
    }
    if (p == 1.0) return (k == n) ? 1 : 0;
    if (!xeno_omega_support_cert_topk(lo, hi, n, support, k)) return 0;

    uint8_t *in_s = (uint8_t *)calloc((size_t)n, 1u);
    if (!in_s) return 0;
    double sum_in_lo = 0.0, sum_in_hi = 0.0;
    double sum_out_lo = 0.0, sum_out_hi = 0.0;
    for (uint32_t idx = 0u; idx < k; ++idx) in_s[support[idx]] = 1u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (in_s[i]) {
            sum_in_lo += lo[i];
            sum_in_hi += hi[i];
        } else {
            sum_out_lo += lo[i];
            sum_out_hi += hi[i];
        }
    }
    free(in_s);

    /* Condition 1: cum(k) >= p * total in worst case (in=lo, out=hi). */
    if (p * sum_out_hi - (1.0 - p) * sum_in_lo > 0.0) return 0;
    if (k == 1u) return 1;

    /* Condition 2: cum(k-1) < p * total for every reachable last-ranked l in S. */
    for (uint32_t idx = 0u; idx < k; ++idx) {
        uint32_t l = support[idx];
        int reachable = 1;
        for (uint32_t idx2 = 0u; idx2 < k; ++idx2) {
            uint32_t i = support[idx2];
            if (i == l) continue;
            int cond = (i < l) ? (lo[l] <= hi[i]) : (lo[l] < hi[i]);
            if (!cond) {
                reachable = 0;
                break;
            }
        }
        if (!reachable) continue;
        double worst = (1.0 - p) * (sum_in_hi - hi[l]) - p * (lo[l] + sum_out_lo);
        if (worst >= 0.0) return 0;
    }
    return 1;
}

typedef double (*xeno_omega_eval_fn)(uint32_t idx, void *ctx);

/* Lazy exact categorical sampler (zero log(), 100% identical to full CDF draw):
 * finds the unique index j such that cum[j-1] <= u * total < cum[j] for ALL
 * non-negative weights w in [lo, hi], lazily evaluating highest-gap entries. */
static inline int xeno_omega_envelope_sample(
    const double      *lo_in,
    const double      *hi_in,
    uint32_t           n,
    double             u_unit,
    xeno_omega_eval_fn eval_fn,
    void              *ctx,
    uint32_t          *out_idx,
    uint32_t          *out_evals
) {
    if (!lo_in || !hi_in || !eval_fn || !out_idx || n == 0u) return -1;
    if (!(u_unit >= 0.0 && u_unit < 1.0)) return -1;

    double *lo = (double *)malloc((size_t)n * sizeof(double));
    double *hi = (double *)malloc((size_t)n * sizeof(double));
    double *pre_lo = (double *)malloc(((size_t)n + 1u) * sizeof(double));
    double *pre_hi = (double *)malloc(((size_t)n + 1u) * sizeof(double));
    if (!lo || !hi || !pre_lo || !pre_hi) {
        free(lo); free(hi); free(pre_lo); free(pre_hi);
        return -2;
    }
    memcpy(lo, lo_in, (size_t)n * sizeof(double));
    memcpy(hi, hi_in, (size_t)n * sizeof(double));

    uint32_t evals = 0u;
    int rc = 0;

    for (;;) {
        pre_lo[0] = 0.0;
        pre_hi[0] = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            pre_lo[i + 1u] = pre_lo[i] + lo[i];
            pre_hi[i + 1u] = pre_hi[i] + hi[i];
        }
        double tot_lo = pre_lo[n];
        double tot_hi = pre_hi[n];
        if (tot_hi <= 0.0) {
            *out_idx = 0u;
            break;
        }

        /* Find unique certified index j and feasible bracket [first_f, last_f]. */
        int found = -1;
        uint32_t first_f = n;
        uint32_t last_f = 0u;
        for (uint32_t j = 0u; j < n; ++j) {
            double p_lo_prev = pre_lo[j];
            double p_hi_prev = pre_hi[j];
            double s_lo_j = tot_lo - pre_lo[j];
            double s_hi_j1 = tot_hi - pre_hi[j + 1u];
            double p_lo_j = pre_lo[j + 1u];
            double p_hi_j = pre_hi[j + 1u];
            double s_lo_j1 = tot_lo - pre_lo[j + 1u];

            int left_ok = (p_hi_prev <= u_unit * (p_hi_prev + s_lo_j));
            int right_ok = (p_lo_j > u_unit * (p_lo_j + s_hi_j1));
            if (left_ok && right_ok) {
                found = (int)j;
                break;
            }
            int strictly_left = (p_hi_j <= u_unit * (p_hi_j + s_lo_j1));
            int strictly_right = (j > 0u && p_lo_prev > u_unit * (p_lo_prev + (tot_hi - pre_hi[j])));
            if (!strictly_left && !strictly_right) {
                if (j < first_f) first_f = j;
                if (j > last_f) last_f = j;
            }
        }
        if (found >= 0) {
            *out_idx = (uint32_t)found;
            break;
        }

        /* Pick highest-gap index inside feasible bracket first; if all exact,
         * tighten the largest-gap entry globally so total converges deterministically. */
        int pick = -1;
        double best_gap = 0.0;
        if (first_f <= last_f && first_f < n) {
            for (uint32_t i = first_f; i <= last_f; ++i) {
                double g = hi[i] - lo[i];
                if (g > best_gap) {
                    best_gap = g;
                    pick = (int)i;
                }
            }
        }
        if (pick < 0) {
            for (uint32_t i = 0u; i < n; ++i) {
                double g = hi[i] - lo[i];
                if (g > best_gap) {
                    best_gap = g;
                    pick = (int)i;
                }
            }
        }
        if (pick < 0) {
            /* Fully evaluated fallback (first j with cum[j] > u * total). */
            double thr = u_unit * tot_lo;
            uint32_t res = n - 1u;
            for (uint32_t j = 0u; j < n; ++j) {
                if (pre_lo[j + 1u] > thr) {
                    res = j;
                    break;
                }
            }
            *out_idx = res;
            break;
        }

        double v = eval_fn((uint32_t)pick, ctx);
        if (v < 0.0 || !isfinite(v)) v = 0.0;
        lo[pick] = v;
        hi[pick] = v;
        evals++;
    }

    if (out_evals) *out_evals = evals;
    free(lo); free(hi); free(pre_lo); free(pre_hi);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_OMEGA_DYADIC_H */
