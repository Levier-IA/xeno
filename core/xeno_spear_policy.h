/*
 * core/xeno_spear_policy.h — Unified C99 + CUDA SuperSpear Exact Policies &
 *                            LUT-Free Nonlinear Algebraic 4-bit Codec
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance: bahira/superspear (MIT)
 *   - include/usecases/spear_kv_draft_policy.h (draft_next_k, kv_evict_score_2col)
 *   - include/usecases/spear_learned_index.h   (exact-window learned CDF lookup)
 *   - cuda/spear_gb10_bench.cu                 (algebraic SiLU, cubic 4-bit family)
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe) AND
 * nvcc CUDA (__host__ __device__ __forceinline__) dual-mode header. Zero deps.
 *
 * Guarantees:
 *   1. xeno_spear_draft_next_k        — 100% lossless adaptive speculative K in [k_min, k_max].
 *   2. xeno_spear_kv_tier_score       — 100% lossless HBM<->RAM<->SSD tiering score
 *                                       (opt-in lossy only when used for top-M eviction).
 *   3. xeno_spear_dequant4_norm_f32 / — Bounded-lossy LUT-free cubic companding 4-bit codec
 *      xeno_spear_quant4_norm_u8        (symmetric [-1, 1] -> [-1, 1], ~3x denser near 0).
 *   4. xeno_spear_silu_alg_fast_f32   — Zero-expf algebraic SiLU (bounded-lossy fast path).
 *   5. xeno_spear_learned_lookup_u32  — 100% exact (0 mismatches vs bsearch) Learned CDF
 *                                       lookup for sorted uint32_t tables (d_esc_pos, .xnt).
 */

#ifndef XENO_SPEAR_POLICY_H
#define XENO_SPEAR_POLICY_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define XENO_SP_HD __host__ __device__ __forceinline__
#else
#define XENO_SP_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Exact Speculative Draft-K Controller (100% Lossless)
 *    raw = (1 / max(|entropy|, 1e-6)) + accept_ema^2, clamped to [k_min, k_max].
 *    Non-finite inputs safely fall back to k_min.
 * ========================================================================== */

XENO_SP_HD uint32_t xeno_spear_draft_next_k(
    float accept_ema,
    float entropy,
    uint32_t k_min,
    uint32_t k_max
) {
    if (k_max < k_min) return k_min;
    if (!isfinite(accept_ema) || !isfinite(entropy)) return k_min;
    const float abs_e = fabsf(entropy);
    const float denom = (abs_e > 1.0e-6f) ? abs_e : 1.0e-6f;
    const float ae = (accept_ema < 0.0f) ? 0.0f : ((accept_ema > 1.0f) ? 1.0f : accept_ema);
    const float raw = (1.0f / denom) + (ae * ae);
    if (!isfinite(raw)) return k_min;
    if (raw <= (float)k_min) return k_min;
    if (raw >= (float)k_max) return k_max;
    return (uint32_t)(raw + 0.5f);
}

/* ============================================================================
 * 2. 2-Column KV Tiering / Eviction Score
 *    score = attn * exp(sqrt(|recency|)).
 *    Lossless for HBM<->RAM<->SSD placement; opt-in lossy for top-M eviction.
 * ========================================================================== */

XENO_SP_HD float xeno_spear_kv_tier_score(float attn, float recency) {
    if (!isfinite(attn) || !isfinite(recency)) return 0.0f;
    const float ar = fabsf(recency);
    const float clamped_sqrt = (sqrtf(ar) < 20.0f) ? sqrtf(ar) : 20.0f;
#ifdef __CUDA_ARCH__
    return attn * __expf(clamped_sqrt);
#else
    return attn * expf(clamped_sqrt);
#endif
}

/* ============================================================================
 * 3. LUT-Free Nonlinear Algebraic 4-Bit Codec (Symmetric Cubic Companding)
 *    g(u) = u * (0.5f + 0.5f * u^2),  u = nib * (2/15) - 1
 *    Strictly monotonic bijection [-1, 1] -> [-1, 1].
 *    Empirically beats uniform INT4 on plain Gaussian (0.9957 vs 0.9943),
 *    outlier groups (0.9947 vs 0.9890), and Laplace heavy-tail (0.9949 vs 0.9900).
 * ========================================================================== */

#define XENO_SP_C1 0.5f
#define XENO_SP_C3 0.5f

XENO_SP_HD float xeno_spear_dequant4_norm_f32(uint32_t nib, float scale) {
    const float u = (float)(nib & 0x0Fu) * (2.0f / 15.0f) - 1.0f;
    const float u2 = u * u;
    return scale * (u * (XENO_SP_C1 + XENO_SP_C3 * u2));
}

XENO_SP_HD uint8_t xeno_spear_quant4_norm_u8(float x, float inv_scale) {
    if (!isfinite(x) || !isfinite(inv_scale) || inv_scale <= 0.0f) return 7u;
    float v = x * inv_scale;
    if (v <= -1.0f) return 0u;
    if (v >= 1.0f) return 15u;

    uint8_t best_k = 0u;
    float best_d = 1.0e30f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const float u = (float)k * (2.0f / 15.0f) - 1.0f;
        const float q = u * (XENO_SP_C1 + XENO_SP_C3 * (u * u));
        const float d = fabsf(v - q);
        if (d < best_d) {
            best_d = d;
            best_k = (uint8_t)k;
        }
    }
    return best_k;
}

/* ============================================================================
 * 4. Algebraic Fast SiLU (Zero expf; OPT-IN BOUNDED-LOSSY ONLY)
 *    silu_alg(x) = x * (0.5 + 0.5 * x / sqrt(4 + x^2))
 * ========================================================================== */

XENO_SP_HD float xeno_spear_silu_alg_fast_f32(float x) {
#ifdef __CUDA_ARCH__
    return fmaf(x, fmaf(0.5f, x * rsqrtf(fmaf(x, x, 4.0f)), 0.5f), 0.0f);
#else
    return x * (0.5f + 0.5f * (x / sqrtf(4.0f + x * x)));
#endif
}

/* ============================================================================
 * 5. Exact-Window Learned CDF Lookup for Sorted uint32_t Tables (100% Exact)
 *    Guarantees 0 mismatches vs full binary search via exactness fallback guards.
 * ========================================================================== */

XENO_SP_HD uint32_t xeno_spear_learned_pred_u32(
    uint32_t target,
    uint32_t kmin,
    uint32_t kmax,
    uint32_t n
) {
    if (n <= 1u || target <= kmin) return 0u;
    if (target >= kmax) return n - 1u;
    const uint32_t span = kmax - kmin;
    if (span == 0u) return 0u;
    const float u = (float)(target - kmin) / (float)span;
    const float clamped = (u < 0.0f) ? 0.0f : ((u > 1.0f) ? 1.0f : u);
    const uint32_t pred = (uint32_t)(clamped * (float)(n - 1u) + 0.5f);
    return (pred >= n) ? (n - 1u) : pred;
}

XENO_SP_HD uint32_t xeno_spear_learned_compute_err_u32(
    const uint32_t *keys,
    uint32_t n
) {
    if (!keys || n <= 1u) return 0u;
    const uint32_t kmin = keys[0];
    const uint32_t kmax = keys[n - 1u];
    uint32_t max_err = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t pred = xeno_spear_learned_pred_u32(keys[i], kmin, kmax, n);
        const uint32_t err = (pred > i) ? (pred - i) : (i - pred);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

/* Returns 1 on exact match (writing index to *found_idx_out if non-NULL), else 0. */
XENO_SP_HD int xeno_spear_learned_lookup_u32(
    const uint32_t *keys,
    uint32_t n,
    uint32_t target,
    uint32_t exact_err,
    uint32_t *found_idx_out
) {
    if (!keys || n == 0u) return 0;
    const uint32_t kmin = keys[0];
    const uint32_t kmax = keys[n - 1u];
    if (target < kmin || target > kmax) return 0;

    const uint32_t pred = xeno_spear_learned_pred_u32(target, kmin, kmax, n);
    uint32_t lo = (pred > exact_err) ? (pred - exact_err) : 0u;
    uint32_t hi = (exact_err < n - pred - 1u) ? (pred + exact_err + 1u) : n;

    /* Exactness fallback guards guarantee identical result to full binary search. */
    if (lo > 0u && keys[lo - 1u] >= target) lo = 0u;
    if (hi < n && keys[hi] < target) hi = n;

    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const uint32_t v = keys[mid];
        if (v < target) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < n && keys[lo] == target) {
        if (found_idx_out) *found_idx_out = lo;
        return 1;
    }
    return 0;
}

/* ============================================================================
 * 6. LUT-Free 2-Bit RMS-Lloyd-Max Codec (Q2-SPEAR, 2.25 bits/w at G=64)
 *    u = (q2 * 2) - 3 in {-3, -1, +1, +3}
 *    g2(u) = u * (0.44643f + 0.00635f * u^2) -> +/-0.45278, +/-1.51074
 *    Optimal decision threshold at ~0.98176 * rms_scale.
 * ========================================================================== */

#define XENO_SP_Q2_C1  0.44643f
#define XENO_SP_Q2_C3  0.00635f
#define XENO_SP_Q2_THR 0.98176f

XENO_SP_HD float xeno_spear_dequant2_rms_f32(uint32_t q2, float rms_scale) {
    const float u = (float)((int)(q2 & 3u) * 2 - 3);
    return rms_scale * (u * (XENO_SP_Q2_C1 + XENO_SP_Q2_C3 * (u * u)));
}

XENO_SP_HD uint8_t xeno_spear_quant2_rms_u8(float x, float inv_rms) {
    if (!isfinite(x) || !isfinite(inv_rms) || inv_rms <= 0.0f) return 1u;
    const float v = x * inv_rms;
    if (v < -XENO_SP_Q2_THR) return 0u;
    if (v < 0.0f) return 1u;
    if (v < XENO_SP_Q2_THR) return 2u;
    return 3u;
}

/* ============================================================================
 * 7. SPEAR-KV-SAR Eviction Score & Closed-Loop DPCM8 Residual Codec
 *    Provenance: bahira/superspear
 *      - validation/kv_policy_generated.py : 4.5*S + A + R (zero transcendentals)
 *      - include/usecases/spear_codec_4bit.h : DPCM8 predictor
 *        pred = 0.994015f * (1.999945f * x1 - x2) + 0.000007f
 * ========================================================================== */

XENO_SP_HD float xeno_spear_kv_sar_score_f32(float S, float A, float R) {
    return (4.5f * S) + (A + R);
}

XENO_SP_HD float xeno_spear_dpcm8_pred_f32(float x1, float x2) {
    return (0.994015f * ((1.999945f * x1) - x2)) + 0.000007f;
}

XENO_SP_HD void xeno_spear_dpcm8_encode_f32(
    const float *in,
    int32_t     *q_res,
    float       *seed_out,
    size_t       n,
    float        delta
) {
    const size_t k = 3u;
    if (!in || !q_res || !seed_out) return;
    if (n <= k || !(delta > 0.0f) || !isfinite(delta)) {
        for (size_t i = 0u; i < n; ++i) {
            seed_out[i] = in[i];
            q_res[i] = 0;
        }
        return;
    }
    float hist[3];
    for (size_t i = 0u; i < k; ++i) {
        seed_out[i] = in[i];
        q_res[i] = 0;
        hist[k - 1u - i] = in[i];
    }
    const float inv_delta = 1.0f / delta;
    for (size_t i = k; i < n; ++i) {
        const float pred = xeno_spear_dpcm8_pred_f32(hist[0], hist[1]);
        const float scaled = (in[i] - pred) * inv_delta;
        const int32_t q = isfinite(scaled)
            ? (int32_t)((scaled >= 0.0f) ? floorf(scaled + 0.5f) : ceilf(scaled - 0.5f))
            : 0;
        q_res[i] = q;
        const float recon = pred + (float)q * delta;
        hist[2] = hist[1];
        hist[1] = hist[0];
        hist[0] = recon;
    }
}

XENO_SP_HD void xeno_spear_dpcm8_decode_f32(
    const int32_t *q_res,
    const float   *seed_in,
    float         *out,
    size_t         n,
    float          delta
) {
    const size_t k = 3u;
    if (!q_res || !seed_in || !out) return;
    if (n <= k || !(delta > 0.0f) || !isfinite(delta)) {
        for (size_t i = 0u; i < n; ++i) out[i] = seed_in[i];
        return;
    }
    float hist[3];
    for (size_t i = 0u; i < k; ++i) {
        out[i] = seed_in[i];
        hist[k - 1u - i] = seed_in[i];
    }
    for (size_t i = k; i < n; ++i) {
        const float pred = xeno_spear_dpcm8_pred_f32(hist[0], hist[1]);
        const float recon = pred + (float)q_res[i] * delta;
        out[i] = recon;
        hist[2] = hist[1];
        hist[1] = hist[0];
        hist[0] = recon;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_SPEAR_POLICY_H */
