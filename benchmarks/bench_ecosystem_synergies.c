/*
 * benchmarks/bench_ecosystem_synergies.c — Experimental Benchmark Suite for S1-S4
 *
 * SPDX-License-Identifier: MIT
 *
 * Outputs structured JSON to stdout. Compile:
 *   gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG \
 *       -Icore benchmarks/bench_ecosystem_synergies.c -o /tmp/bench_eco_c -lm
 */

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_thermo_attn.h"
#include "xeno_e8_codec.h"
#include "xeno_omega_dyadic.h"
#include "xeno_spear_policy.h"

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double rng_u01(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_gauss(void) {
    double u1 = rng_u01(), u2 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}
static double rng_student_t3(void) {
    double g = rng_gauss(), c1 = rng_gauss(), c2 = rng_gauss(), c3 = rng_gauss();
    double ch = c1 * c1 + c2 * c2 + c3 * c3;
    return g / sqrt((ch < 1e-10 ? 1e-10 : ch) / 3.0);
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static double sqnr_db(const float *ref, const float *hat, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i], d = r - (double)hat[i];
        sig += r * r; err += d * d;
    }
    return 10.0 * log10(sig / (err + 1e-18));
}
static double cos_sim(const float *a, const float *b, size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ab += (double)a[i] * (double)b[i];
        aa += (double)a[i] * (double)a[i];
        bb += (double)b[i] * (double)b[i];
    }
    return ab / (sqrt(aa * bb) + 1e-18);
}

/* ============================================================================
 * Exp 1: S1 THERMO-ATTN-CERT(eps) (N=32768, Dk=64, Dv=32, PG=64)
 * ========================================================================== */
static void run_exp1_s1(void) {
    const uint32_t N = 32768u, DK = 64u, DV = 32u, PG = 64u, NC = N / PG;
    float *K = (float *)malloc((size_t)N * DK * sizeof(float));
    float *V = (float *)malloc((size_t)N * DV * sizeof(float));
    float *centers = (float *)malloc((size_t)NC * DK * sizeof(float));
    float *q = (float *)malloc(DK * sizeof(float));
    double *out_est = (double *)malloc(DV * sizeof(double));
    double *out_ref = (double *)malloc(DV * sizeof(double));

    for (uint32_t c = 0; c < NC; ++c) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < DK; ++d) {
            float v = (float)rng_gauss();
            centers[c * DK + d] = v;
            n2 += (double)v * (double)v;
        }
        float inv = 1.0f / (float)sqrt(n2);
        for (uint32_t d = 0; d < DK; ++d) centers[c * DK + d] *= inv;
    }
    for (uint32_t t = 0; t < N; ++t) {
        uint32_t c = t / PG;
        for (uint32_t d = 0; d < DK; ++d) K[t * DK + d] = centers[c * DK + d] + 0.04f * (float)rng_gauss();
        for (uint32_t d = 0; d < DV; ++d) V[t * DV + d] = (float)(rng_u01() * 2.0 - 1.0);
    }
    for (uint32_t d = 0; d < DK; ++d) q[d] = centers[123u * DK + d] + 0.02f * (float)rng_gauss();

    XenoThermoAttnIndex idx_c;
    xeno_thermo_attn_build(&idx_c, K, V, N, DK, DV, PG);

    /* Separate isotropic control */
    float *K_iso = (float *)malloc((size_t)N * DK * sizeof(float));
    for (uint32_t t = 0; t < N; ++t) {
        for (uint32_t d = 0; d < DK; ++d) K_iso[t * DK + d] = (float)rng_gauss();
    }
    XenoThermoAttnIndex idx_iso;
    xeno_thermo_attn_build(&idx_iso, K_iso, V, N, DK, DV, PG);

    struct { const char *name; const XenoThermoAttnIndex *idx; const float *Kp; double beta; double eps_lnz; double eps_out; } cases[3] = {
        {"clustered_peaked_beta24", &idx_c, K, 24.0, 1e-4, 1e-3},
        {"clustered_moderate_beta8", &idx_c, K, 8.0, 1e-3, 1e-2},
        {"isotropic_adv_beta1", &idx_iso, K_iso, 1.0, 1e-4, 1e-3},
    };

    printf("  \"exp1_s1_thermo_attn\": [\n");
    for (int ci = 0; ci < 3; ++ci) {
        double lnz_ref = 0.0;
        XenoThermoAttnStats st;
        memset(&st, 0, sizeof(st));
        const int reps = 5;
        double t0 = now_ms();
        for (int r = 0; r < reps; ++r) {
            xeno_thermo_attn_oracle(cases[ci].Kp, V, N, DK, DV, q, cases[ci].beta, out_ref, &lnz_ref);
        }
        double oracle_ms = (now_ms() - t0) / (double)reps;

        t0 = now_ms();
        for (int r = 0; r < reps; ++r) {
            xeno_thermo_attn_query(cases[ci].idx, q, cases[ci].beta, cases[ci].eps_lnz, cases[ci].eps_out, 0u, out_est, &st);
        }
        double thermo_ms = (now_ms() - t0) / (double)reps;
        double max_err = 0.0;
        for (uint32_t d = 0; d < DV; ++d) {
            double e = fabs(out_est[d] - out_ref[d]);
            if (e > max_err) max_err = e;
        }
        double lnz_err = fabs(st.lnZ_est - lnz_ref);
        double lnz_bracket = st.lnZ_hi - st.lnZ_lo;
        double prune_pct = 100.0 * (double)(st.pages_total - st.pages_opened) / (double)st.pages_total;
        double speedup = oracle_ms / (thermo_ms + 1e-9);
        int contained = (st.lnZ_lo <= lnz_ref + 1e-10 && lnz_ref <= st.lnZ_hi + 1e-10 && max_err <= st.err_out_bound + 1e-10) ? 1 : 0;
        const char *verdict = (contained && speedup >= 1.05 && prune_pct > 50.0) ? "GO" : "NO-GO";
        printf("    {\"case\": \"%s\", \"N\": %u, \"Dk\": %u, \"Dv\": %u, \"beta\": %.1f, "
               "\"oracle_ms\": %.4f, \"thermo_ms\": %.4f, \"speedup_x\": %.3f, "
               "\"pages_opened\": %u, \"pages_total\": %u, \"prune_pct\": %.2f, "
               "\"lnZ_err\": %.3e, \"lnZ_bracket\": %.3e, \"out_max_err\": %.3e, "
               "\"out_cert_bound\": %.3e, \"contained\": %d, \"certified\": %d, \"verdict\": \"%s\"}%s\n",
               cases[ci].name, N, DK, DV, cases[ci].beta,
               oracle_ms, thermo_ms, speedup,
               st.pages_opened, st.pages_total, prune_pct,
               lnz_err, lnz_bracket, max_err, st.err_out_bound, contained, st.certified, verdict,
               (ci < 2) ? "," : "");
    }
    printf("  ],\n");

    xeno_thermo_attn_free(&idx_c);
    xeno_thermo_attn_free(&idx_iso);
    free(K); free(K_iso); free(V); free(centers); free(q); free(out_est); free(out_ref);
}

/* ============================================================================
 * Exp 2: S2 Q2-H8-HADAMARD vs Q2-SPEAR (+FWHT ablation) vs Q4-SPEAR
 * ========================================================================== */
static void quant_q2_spear_mat(const float *W, float *What, uint32_t M, uint32_t K, int use_fwht, uint64_t seed) {
    const uint32_t G = 64u;
    float *row = (float *)malloc(K * sizeof(float));
    for (uint32_t m = 0; m < M; ++m) {
        memcpy(row, W + (size_t)m * K, K * sizeof(float));
        if (use_fwht) {
            xeno_rademacher_flip_f32(row, K, seed);
            xeno_fwht_inplace_f32(row, K);
        }
        for (uint32_t g = 0; g < K / G; ++g) {
            float *wg = row + g * G;
            double s2 = 0.0;
            for (uint32_t j = 0; j < G; ++j) s2 += (double)wg[j] * (double)wg[j];
            float rms = (float)sqrt(s2 / (double)G + 1e-12);
            float inv = 1.0f / rms;
            for (uint32_t j = 0; j < G; ++j) {
                uint8_t q = xeno_spear_quant2_rms_u8(wg[j], inv);
                wg[j] = xeno_spear_dequant2_rms_f32(q, rms);
            }
        }
        if (use_fwht) {
            xeno_fwht_inplace_f32(row, K);
            xeno_rademacher_flip_f32(row, K, seed);
        }
        memcpy(What + (size_t)m * K, row, K * sizeof(float));
    }
    free(row);
}

static void quant_q4_spear_mat(const float *W, float *What, uint32_t M, uint32_t K) {
    const uint32_t G = 64u;
    size_t n = (size_t)M * K;
    for (size_t g = 0; g < n / G; ++g) {
        const float *wg = W + g * G;
        float amax = 1e-8f;
        for (uint32_t j = 0; j < G; ++j) {
            float av = fabsf(wg[j]);
            if (av > amax) amax = av;
        }
        float inv = 1.0f / amax;
        for (uint32_t j = 0; j < G; ++j) {
            uint8_t q = xeno_spear_quant4_norm_u8(wg[j], inv);
            What[g * G + j] = xeno_spear_dequant4_norm_f32(q, amax);
        }
    }
}

static void run_exp2_s2(void) {
    XenoH8Lut lut;
    xeno_h8_init_lut(&lut);
    const uint64_t seed = 0xCAFEBABE12345678ULL;
    const uint32_t M = 512u, K = 512u;
    size_t nW = (size_t)M * K;
    float *W = (float *)malloc(nW * sizeof(float));
    float *W_eq = (float *)malloc(nW * sizeof(float));
    float *What = (float *)malloc(nW * sizeof(float));
    float *x = (float *)malloc(K * sizeof(float));
    float *x_eq = (float *)malloc(K * sizeof(float));
    float *act_amax = (float *)malloc(K * sizeof(float));
    float *inv_s = (float *)malloc(K * sizeof(float));
    float *y_ref = (float *)malloc(M * sizeof(float));
    float *y_hat = (float *)malloc(M * sizeof(float));
    uint16_t *codes = (uint16_t *)malloc((nW / 8u) * sizeof(uint16_t));
    uint16_t *scales = (uint16_t *)malloc((nW / 64u) * sizeof(uint16_t));

    const char *dists[4] = {"gaussian", "student_t3", "outlier_weight_1pct_10x", "outlier_act_weight_1pct_10x"};
    printf("  \"exp2_s2_q2_h8_codec\": {\n    \"distributions\": [\n");
    for (int di = 0; di < 4; ++di) {
        for (uint32_t j = 0; j < K; ++j) {
            int is_out = (di >= 2 && (j % 100u == 7u));
            act_amax[j] = (di == 3 && (j % 100u == 13u)) ? 10.0f : 1.0f;
            x[j] = (float)rng_gauss() * act_amax[j];
            for (uint32_t m = 0; m < M; ++m) {
                float v;
                if (di == 1) {
                    double t = rng_student_t3();
                    if (t > 20.0) t = 20.0;
                    if (t < -20.0) t = -20.0;
                    v = (float)t;
                } else {
                    v = (float)rng_gauss() * (is_out ? 10.0f : 1.0f);
                }
                W[(size_t)m * K + j] = v;
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t j = 0; j < K; ++j) acc += (double)W[(size_t)m * K + j] * (double)x[j];
            y_ref[m] = (float)acc;
        }

        /* 1. Q2-SPEAR plain */
        quant_q2_spear_mat(W, What, M, K, 0, seed);
        double s_q2p = sqnr_db(W, What, nW);
        for (uint32_t m = 0; m < M; ++m) {
            double a = 0.0; for (uint32_t j = 0; j < K; ++j) a += (double)What[(size_t)m * K + j] * x[j];
            y_hat[m] = (float)a;
        }
        double c_q2p = cos_sim(y_ref, y_hat, M);

        /* 2. Q2-SPEAR + FWHT */
        quant_q2_spear_mat(W, What, M, K, 1, seed);
        double s_q2f = sqnr_db(W, What, nW);
        for (uint32_t m = 0; m < M; ++m) {
            double a = 0.0; for (uint32_t j = 0; j < K; ++j) a += (double)What[(size_t)m * K + j] * x[j];
            y_hat[m] = (float)a;
        }
        double c_q2f = cos_sim(y_ref, y_hat, M);

        /* 3. Q2-H8 + FWHT (exact 2.25 bits/w) */
        xeno_h8_pack_matrix_fwht(&lut, W, M, K, seed, codes, scales);
        for (uint32_t m = 0; m < M; ++m) {
            float *r = What + (size_t)m * K;
            xeno_h8_unpack_row(&lut, codes + (size_t)m * (K / 8u), scales + (size_t)m * (K / 64u), K, r);
            xeno_fwht_inplace_f32(r, K);
            xeno_rademacher_flip_f32(r, K, seed);
        }
        double s_h8 = sqnr_db(W, What, nW);
        xeno_h8_gemv_fwht_f32(&lut, codes, scales, x, y_hat, M, K, seed);
        double c_h8 = cos_sim(y_ref, y_hat, M);

        /* 4. Equalize + Q2-H8 + FWHT (uses act_amax) */
        xeno_equalize_channels_f32(W, act_amax, M, K, 0.5f, W_eq, inv_s);
        for (uint32_t j = 0; j < K; ++j) x_eq[j] = x[j] * inv_s[j];
        xeno_h8_pack_matrix_fwht(&lut, W_eq, M, K, seed, codes, scales);
        xeno_h8_gemv_fwht_f32(&lut, codes, scales, x_eq, y_hat, M, K, seed);
        double c_h8eq = cos_sim(y_ref, y_hat, M);

        /* 5. Q4-SPEAR reference (4.25 bits/w) */
        quant_q4_spear_mat(W, What, M, K);
        double s_q4 = sqnr_db(W, What, nW);
        for (uint32_t m = 0; m < M; ++m) {
            double a = 0.0; for (uint32_t j = 0; j < K; ++j) a += (double)What[(size_t)m * K + j] * x[j];
            y_hat[m] = (float)a;
        }
        double c_q4 = cos_sim(y_ref, y_hat, M);

        printf("      {\"dist\": \"%s\", \"q2_spear_sqnr_db\": %.3f, \"q2_spear_cos\": %.6f, "
               "\"q2_fwht_sqnr_db\": %.3f, \"q2_fwht_cos\": %.6f, "
               "\"h8_fwht_sqnr_db\": %.3f, \"h8_fwht_cos\": %.6f, "
               "\"h8_eq_fwht_cos\": %.6f, \"q4_spear_sqnr_db\": %.3f, \"q4_spear_cos\": %.6f}%s\n",
               dists[di], s_q2p, c_q2p, s_q2f, c_q2f, s_h8, c_h8, c_h8eq, s_q4, c_q4,
               (di < 3) ? "," : "");
    }
    printf("    ],\n");

    /* GEMV latency + effective FP16 GB/s on 2048x1024 */
    const uint32_t Mb = 2048u, Kb = 1024u;
    size_t nB = (size_t)Mb * Kb;
    float *Wb = (float *)malloc(nB * sizeof(float));
    float *xb = (float *)malloc(Kb * sizeof(float));
    float *yb = (float *)malloc(Mb * sizeof(float));
    uint16_t *cb = (uint16_t *)malloc((nB / 8u) * sizeof(uint16_t));
    uint16_t *sb = (uint16_t *)malloc((nB / 64u) * sizeof(uint16_t));
    for (size_t i = 0; i < nB; ++i) Wb[i] = (float)rng_gauss();
    for (uint32_t j = 0; j < Kb; ++j) xb[j] = (float)rng_gauss();
    xeno_h8_pack_matrix_fwht(&lut, Wb, Mb, Kb, seed, cb, sb);

    const int reps = 20;
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r) {
        xeno_h8_gemv_fwht_f32(&lut, cb, sb, xb, yb, Mb, Kb, seed);
    }
    double h8_ms = (now_ms() - t0) / (double)reps;
    double eff_fp16_gbs = ((double)nB * 2.0 / 1e9) / (h8_ms / 1000.0);

    t0 = now_ms();
    for (int r = 0; r < reps; ++r) {
        for (uint32_t m = 0; m < Mb; ++m) {
            float acc = 0.0f;
            const float *row = Wb + (size_t)m * Kb;
            for (uint32_t j = 0; j < Kb; ++j) acc += row[j] * xb[j];
            yb[m] = acc;
        }
    }
    double f32_ms = (now_ms() - t0) / (double)reps;
    printf("    \"gemv_2048x1024\": {\"h8_fwht_ms\": %.4f, \"f32_ms\": %.4f, \"speedup_vs_f32_x\": %.3f, "
           "\"eff_fp16_bw_gbs\": %.2f, \"bits_per_w\": 2.25, \"ratio_vs_fp16\": 0.140625}\n  },\n",
           h8_ms, f32_ms, f32_ms / (h8_ms + 1e-9), eff_fp16_gbs);

    free(Wb); free(xb); free(yb); free(cb); free(sb);
    free(W); free(W_eq); free(What); free(x); free(x_eq);
    free(act_amax); free(inv_s); free(y_ref); free(y_hat); free(codes); free(scales);
}

/* ============================================================================
 * Exp 3: S3 OMEGA-DYADIC-ENVELOPE (V=4096, D=64)
 * ========================================================================== */
static double eval_exp3(uint32_t idx, void *ctx) {
    return ((const double *)ctx)[idx];
}

static void run_exp3_s3(void) {
    const uint32_t V = 4096u, D = 64u;
    double *W = (double *)malloc((size_t)V * D * sizeof(double));
    int16_t *Md = (int16_t *)malloc((size_t)V * D * sizeof(int16_t));
    int8_t *ed = (int8_t *)malloc(V * sizeof(int8_t));
    int8_t *Mi = (int8_t *)malloc((size_t)V * D * sizeof(int8_t));
    double *si = (double *)malloc(V * sizeof(double));
    int16_t *q16 = (int16_t *)malloc(D * sizeof(int16_t));
    double *qf = (double *)malloc(D * sizeof(double));
    int32_t *bias = (int32_t *)calloc(V, sizeof(int32_t));

    for (uint32_t j = 0; j < V; ++j) {
        double sc = ldexp(1.0, (int)(j % 5u) - 2);
        double amax = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            double v = rng_gauss() * sc;
            W[(size_t)j * D + d] = v;
            if (fabs(v) > amax) amax = fabs(v);
        }
        xeno_dyadic_quantize_row_f64(W + (size_t)j * D, D, Md + (size_t)j * D, &ed[j]);
        si[j] = amax / 127.0;
        for (uint32_t d = 0; d < D; ++d) {
            Mi[(size_t)j * D + d] = (int8_t)llround(W[(size_t)j * D + d] / si[j]);
        }
    }

    int dyadic_drift = 0, int8_drift = 0;
    const int nq = 20;
    for (int qi = 0; qi < nq; ++qi) {
        for (uint32_t d = 0; d < D; ++d) {
            q16[d] = (int16_t)((rng_u01() - 0.5) * 2000.0);
            qf[d] = (double)q16[d];
        }
        uint32_t dy_idx = 0u;
        xeno_dyadic_argmax_exact(Md, ed, bias, V, D, q16, &dy_idx);
        uint32_t ref_dy = 0u, ref_int8 = 0u, ref_w = 0u;
        double b_dy = -DBL_MAX, b_i8 = -DBL_MAX, b_w = -DBL_MAX;
        for (uint32_t j = 0; j < V; ++j) {
            double s_dy = 0.0, s_i8 = 0.0, s_w = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                s_dy += xeno_dyadic_dequant_entry_f64(Md[(size_t)j * D + d], ed[j]) * qf[d];
                s_i8 += (double)Mi[(size_t)j * D + d] * si[j] * qf[d];
                s_w += W[(size_t)j * D + d] * qf[d];
            }
            if (s_dy > b_dy) { b_dy = s_dy; ref_dy = j; }
            if (s_i8 > b_i8) { b_i8 = s_i8; ref_int8 = j; }
            if (s_w > b_w) { b_w = s_w; ref_w = j; }
        }
        if (dy_idx != ref_dy) dyadic_drift++;
        if (ref_int8 != ref_w) int8_drift++;
    }

    /* Lazy envelope sampler vs full CDF at T=0.5, T=1.0, T=2.0 */
    double *logits = (double *)malloc(V * sizeof(double));
    double *w_true = (double *)malloc(V * sizeof(double));
    double *w_lo = (double *)malloc(V * sizeof(double));
    double *w_hi = (double *)malloc(V * sizeof(double));
    for (uint32_t j = 0; j < V; ++j) {
        logits[j] = (j == 17u) ? 8.0 : ((j == 999u) ? 7.4 : ((j == 2048u) ? 6.9 : (rng_gauss() * 1.1)));
    }
    const double temps[3] = {0.5, 1.0, 2.0};
    printf("  \"exp3_s3_omega_dyadic\": {\n"
           "    \"V\": %u, \"D\": %u, \"queries\": %d, \"dyadic_vs_dequant_drift\": %d, \"int8_vs_fp64_drift\": %d,\n"
           "    \"envelope_sampler\": [\n", V, D, nq, dyadic_drift, int8_drift);
    for (int ti = 0; ti < 3; ++ti) {
        double T = temps[ti];
        double tot = 0.0, m = -DBL_MAX;
        for (uint32_t j = 0; j < V; ++j) if (logits[j] / T > m) m = logits[j] / T;
        for (uint32_t j = 0; j < V; ++j) {
            double z = logits[j] / T - m;
            w_true[j] = exp(z);
            tot += w_true[j];
            double sl = (j == 17u || j == 999u || j == 2048u) ? 0.30 : 0.05;
            w_lo[j] = exp(z - sl);
            w_hi[j] = exp(z + sl);
        }
        const int draws = 64;
        uint64_t sum_evals = 0u;
        int exact_hits = 0;
        double t0 = now_ms();
        for (int s = 0; s < draws; ++s) {
            double u = ((double)s + 0.31) / (double)draws;
            uint32_t got = 0u, ev = 0u;
            xeno_omega_envelope_sample(w_lo, w_hi, V, u, eval_exp3, w_true, &got, &ev);
            sum_evals += ev;
            double cum = 0.0, thr = u * tot;
            uint32_t ref_j = V - 1u;
            for (uint32_t j = 0; j < V; ++j) { cum += w_true[j]; if (cum > thr) { ref_j = j; break; } }
            if (got == ref_j) exact_hits++;
        }
        double env_ms = (now_ms() - t0) / (double)draws;
        t0 = now_ms();
        volatile uint32_t sink = 0u;
        for (int s = 0; s < draws; ++s) {
            double u = ((double)s + 0.31) / (double)draws;
            double tot2 = 0.0;
            for (uint32_t j = 0; j < V; ++j) tot2 += exp(logits[j] / T - m);
            double cum = 0.0, thr = u * tot2;
            for (uint32_t j = 0; j < V; ++j) { cum += exp(logits[j] / T - m); if (cum > thr) { sink ^= j; break; } }
        }
        double full_ms = (now_ms() - t0) / (double)draws;
        (void)sink;
        double mean_ev = (double)sum_evals / (double)draws;
        double saved_pct = 100.0 * (1.0 - mean_ev / (double)V);
        const char *verdict = (exact_hits == draws && saved_pct >= 50.0) ? "GO" : "NO-GO";
        printf("      {\"temp\": %.1f, \"draws\": %d, \"exact_hits\": %d, \"mean_evals\": %.1f, "
               "\"evals_saved_pct\": %.2f, \"env_ms\": %.4f, \"full_ms\": %.4f, \"speedup_x\": %.3f, \"verdict\": \"%s\"}%s\n",
               T, draws, exact_hits, mean_ev, saved_pct, env_ms, full_ms, full_ms / (env_ms + 1e-9), verdict,
               (ti < 2) ? "," : "");
    }
    printf("    ]\n  },\n");

    free(W); free(Md); free(ed); free(Mi); free(si); free(q16); free(qf); free(bias);
    free(logits); free(w_true); free(w_lo); free(w_hi);
}

/* ============================================================================
 * Exp 4: S4 SPEAR-KV-SAR & Closed-Loop DPCM8
 * ========================================================================== */
static void run_exp4_s4(void) {
    const size_t N = 4096u;
    const float delta = 0.01f;
    float *sig = (float *)malloc(N * sizeof(float));
    int32_t *qres = (int32_t *)malloc(N * sizeof(int32_t));
    float *seed = (float *)malloc(N * sizeof(float));
    float *rec = (float *)malloc(N * sizeof(float));

    double sm = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sig[i] = sinf((float)i * 0.025f) + 0.35f * cosf((float)i * 0.061f) + 0.02f * (float)rng_gauss();
        sm += (double)sig[i];
    }
    sm /= (double)N;
    xeno_spear_dpcm8_encode_f32(sig, qres, seed, N, delta);
    xeno_spear_dpcm8_decode_f32(qres, seed, rec, N, delta);

    double sig_var = 0.0, mse = 0.0, res_var = 0.0, rm = 0.0;
    size_t zero_bins = 0u, in_i8 = 0u;
    float max_err = 0.0f;
    for (size_t i = 3; i < N; ++i) {
        rm += (double)qres[i] * delta;
        if (qres[i] == 0) zero_bins++;
        if (qres[i] >= -127 && qres[i] <= 127) in_i8++;
    }
    rm /= (double)(N - 3);
    for (size_t i = 0; i < N; ++i) {
        double ds = (double)sig[i] - sm;
        sig_var += ds * ds;
        double e = (double)sig[i] - (double)rec[i];
        mse += e * e;
        if (fabs(e) > max_err) max_err = (float)fabs(e);
        if (i >= 3) {
            double dr = (double)qres[i] * delta - rm;
            res_var += dr * dr;
        }
    }
    sig_var /= (double)N;
    mse /= (double)N;
    res_var /= (double)(N - 3);
    double snr = 10.0 * log10(sig_var / (mse + 1e-18));
    printf("  \"exp4_s4_dpcm8\": {\"N\": %zu, \"delta\": %.4f, \"max_abs_err\": %.6f, \"mse\": %.3e, "
           "\"snr_db\": %.2f, \"res_var_ratio\": %.5f, \"zero_bin_pct\": %.2f, \"fits_int8_pct\": %.2f, "
           "\"verdict\": \"%s\"}\n",
           N, delta, max_err, mse, snr, res_var / (sig_var + 1e-18),
           100.0 * (double)zero_bins / (double)(N - 3),
           100.0 * (double)in_i8 / (double)(N - 3),
           (max_err <= 0.501f * delta && res_var < 0.05 * sig_var) ? "GO" : "NO-GO");

    free(sig); free(qres); free(seed); free(rec);
}

int main(void) {
    printf("{\n");
    run_exp1_s1();
    run_exp2_s2();
    run_exp3_s3();
    run_exp4_s4();
    printf("}\n");
    return 0;
}
