/*
 * core/xeno_deltanet.h — Fused C99 AVX2+OpenMP GatedDeltaNet Decode Step & RMSNorm(1+w)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 single-token decode kernels matching HuggingFace Qwen3.5 hybrid
 * linear-attention layers (`Qwen3_5GatedDeltaNet` + `Qwen3_5RMSNorm`):
 *   1. `xeno_deltanet_decode_step_f32`:
 *      Fuses causal depthwise conv1d state shift + SiLU + L2-norm(q, k) +
 *      1/sqrt(Dk) query scaling + exp(g) state decay + delta-rule update +
 *      output dot + gated RMSNorm (`norm(o) * norm_w * silu(z)`).
 *   2. `xeno_deltanet_rmsnorm_1pw_f32`:
 *      `norm(x) * (1.0f + weight)` matching `Qwen3_5RMSNorm`.
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable Win32 / Linux / macOS, AVX2 (+ optional FMA & OpenMP) + scalar fallback,
 * zero external dependencies.
 */

#ifndef XENO_DELTANET_H
#define XENO_DELTANET_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DN_USE_AVX2 1
#else
#define XENO_DN_USE_AVX2 0
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#if XENO_DN_USE_AVX2
static inline __m256 xeno_dn_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float xeno_dn_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_dn_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* ============================================================================
 * 1. Qwen3.5 RMSNorm: y[r, j] = (x[r, j] / rms(x[r])) * (1.0f + weight[j])
 *    Returns 0 on success, -1 on invalid arguments.
 * ========================================================================== */

static inline int xeno_deltanet_rmsnorm_1pw_f32(
    const float *x,
    const float *weight,
    uint32_t     rows,
    uint32_t     d,
    float        eps,
    float       *out
) {
    if (!x || !weight || !out || rows == 0u || d == 0u || eps < 0.0f) {
        return -1;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *xr = x + (size_t)r * (size_t)d;
        float *yr = out + (size_t)r * (size_t)d;
        float ss = 0.0f;
        uint32_t j = 0u;
#if XENO_DN_USE_AVX2
        __m256 v_ss = _mm256_setzero_ps();
        for (; j + 8u <= d; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            v_ss = xeno_dn_fmadd_ps(vx, vx, v_ss);
        }
        ss = xeno_dn_hsum_ps(v_ss);
#endif
        for (; j < d; ++j) {
            ss += xr[j] * xr[j];
        }
        float inv_rms = 1.0f / sqrtf(ss / (float)d + eps);

        j = 0u;
#if XENO_DN_USE_AVX2
        __m256 v_inv = _mm256_set1_ps(inv_rms);
        __m256 v_one = _mm256_set1_ps(1.0f);
        for (; j + 8u <= d; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            __m256 vw = _mm256_add_ps(v_one, _mm256_loadu_ps(weight + j));
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw));
        }
#endif
        for (; j < d; ++j) {
            yr[j] = (xr[j] * inv_rms) * (1.0f + weight[j]);
        }
    }
    return 0;
}

/* ============================================================================
 * 2. Fused Single-Token GatedDeltaNet Decode Step
 *    - mixed_qkv : [D_conv] where D_conv = 2*Hk*Dk + Hv*Dv
 *    - conv_state: [D_conv * L_conv] (updated in-place)
 *    - conv_w    : [D_conv * L_conv]
 *    - a_in, b_in, A_log, dt_bias: [Hv]
 *    - z_in      : [Hv * Dv]
 *    - norm_w    : [Dv]
 *    - rec_state : [Hv * Dk * Dv] (updated in-place)
 *    - out       : [Hv * Dv]
 *    Returns 0 on success, -1 on invalid args, -2 on OOM.
 * ========================================================================== */

static inline int xeno_deltanet_decode_step_f32(
    const float *mixed_qkv,
    float       *conv_state,
    const float *conv_w,
    const float *a_in,
    const float *b_in,
    const float *A_log,
    const float *dt_bias,
    const float *z_in,
    const float *norm_w,
    float        norm_eps,
    float       *rec_state,
    float       *out,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    if (!mixed_qkv || !conv_state || !conv_w || !a_in || !b_in ||
        !A_log || !dt_bias || !z_in || !norm_w || !rec_state || !out) {
        return -1;
    }
    if (Hk == 0u || Hv == 0u || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u || norm_eps < 0.0f) {
        return -1;
    }

    const size_t key_dim = (size_t)Hk * (size_t)Dk;
    const size_t val_dim = (size_t)Hv * (size_t)Dv;
    const size_t D_conv = (size_t)2u * key_dim + val_dim;

    float qkv_stack[8192];
    float *qkv_act = qkv_stack;
    int qkv_heap = 0;
    if (D_conv > 8192u) {
        qkv_act = (float *)malloc(D_conv * sizeof(float));
        if (!qkv_act) return -2;
        qkv_heap = 1;
    }

    /* Step A: causal depthwise conv1d state shift + dot + SiLU */
    for (size_t c = 0u; c < D_conv; ++c) {
        float *st = conv_state + c * (size_t)L_conv;
        const float *w = conv_w + c * (size_t)L_conv;
        float acc = 0.0f;
        for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
            st[k] = st[k + 1u];
            acc += st[k] * w[k];
        }
        st[L_conv - 1u] = mixed_qkv[c];
        acc += mixed_qkv[c] * w[L_conv - 1u];
        qkv_act[c] = xeno_dn_silu_f32(acc);
    }

    const float *q_base = qkv_act;
    const float *k_base = qkv_act + key_dim;
    const float *v_base = qkv_act + (size_t)2u * key_dim;
    const float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    const uint32_t group = Hv / Hk;
    const int n_heads = (int)Hv;
    int oom_err = 0;

    /* Step B: parallel over Hv value heads (4 heads/thread on 4T for Qwen3.5-0.8B) */
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Hv >= 4u)
#endif
    for (int h = 0; h < n_heads; ++h) {
        const uint32_t hu = (uint32_t)h;
        const uint32_t hk = hu / group;
        const float *qr = q_base + (size_t)hk * (size_t)Dk;
        const float *kr = k_base + (size_t)hk * (size_t)Dk;
        const float *vr = v_base + (size_t)hu * (size_t)Dv;
        const float *zr = z_in + (size_t)hu * (size_t)Dv;
        float *S = rec_state + (size_t)hu * (size_t)Dk * (size_t)Dv;
        float *oh = out + (size_t)hu * (size_t)Dv;

        float q_stack[256], k_stack[256], kvm_stack[256], del_stack[256], o_stack[256];
        float *q_loc = q_stack;
        float *k_loc = k_stack;
        float *kv_mem = kvm_stack;
        float *delta = del_stack;
        float *o_raw = o_stack;
        int head_heap = 0;

        if (Dk > 256u || Dv > 256u) {
            q_loc = (float *)malloc((size_t)Dk * sizeof(float));
            k_loc = (float *)malloc((size_t)Dk * sizeof(float));
            kv_mem = (float *)malloc((size_t)Dv * sizeof(float));
            delta = (float *)malloc((size_t)Dv * sizeof(float));
            o_raw = (float *)malloc((size_t)Dv * sizeof(float));
            if (!q_loc || !k_loc || !kv_mem || !delta || !o_raw) {
                free(q_loc); free(k_loc); free(kv_mem); free(delta); free(o_raw);
#if defined(_OPENMP)
                #pragma omp atomic write
#endif
                oom_err = 1;
                continue;
            }
            head_heap = 1;
        }

        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t i = 0u; i < Dk; ++i) {
            q_ss += qr[i] * qr[i];
            k_ss += kr[i] * kr[i];
        }
        const float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * inv_sqrt_dk;
        const float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
        for (uint32_t i = 0u; i < Dk; ++i) {
            q_loc[i] = qr[i] * q_inv;
            k_loc[i] = kr[i] * k_inv;
        }

        const float beta = 1.0f / (1.0f + expf(-b_in[hu]));
        const float x_sp = a_in[hu] + dt_bias[hu];
        const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        const float g = -expf(A_log[hu]) * sp;
        const float decay = expf(g);

        memset(kv_mem, 0, (size_t)Dv * sizeof(float));
        memset(o_raw, 0, (size_t)Dv * sizeof(float));

        /* Pass 1: decay S and compute kv_mem = S^T * k */
#if XENO_DN_USE_AVX2
        const __m256 v_decay = _mm256_set1_ps(decay);
#endif
        for (uint32_t i = 0u; i < Dk; ++i) {
            float *Si = S + (size_t)i * (size_t)Dv;
            const float ki = k_loc[i];
            uint32_t j = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vk = _mm256_set1_ps(ki);
            for (; j + 8u <= Dv; j += 8u) {
                __m256 s = _mm256_mul_ps(_mm256_loadu_ps(Si + j), v_decay);
                _mm256_storeu_ps(Si + j, s);
                __m256 kvm = _mm256_loadu_ps(kv_mem + j);
                _mm256_storeu_ps(kv_mem + j, xeno_dn_fmadd_ps(s, vk, kvm));
            }
#endif
            for (; j < Dv; ++j) {
                Si[j] *= decay;
                kv_mem[j] += Si[j] * ki;
            }
        }

        for (uint32_t j = 0u; j < Dv; ++j) {
            delta[j] = (vr[j] - kv_mem[j]) * beta;
        }

        /* Pass 2: S += k * delta^T and o_raw = S^T * q */
        for (uint32_t i = 0u; i < Dk; ++i) {
            float *Si = S + (size_t)i * (size_t)Dv;
            const float ki = k_loc[i];
            const float qi = q_loc[i];
            uint32_t j = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vk = _mm256_set1_ps(ki);
            const __m256 vq = _mm256_set1_ps(qi);
            for (; j + 8u <= Dv; j += 8u) {
                __m256 d = _mm256_loadu_ps(delta + j);
                __m256 s = xeno_dn_fmadd_ps(vk, d, _mm256_loadu_ps(Si + j));
                _mm256_storeu_ps(Si + j, s);
                __m256 ov = _mm256_loadu_ps(o_raw + j);
                _mm256_storeu_ps(o_raw + j, xeno_dn_fmadd_ps(s, vq, ov));
            }
#endif
            for (; j < Dv; ++j) {
                Si[j] += ki * delta[j];
                o_raw[j] += Si[j] * qi;
            }
        }

        /* Step C: Qwen3_5RMSNormGated: norm(o_raw) * norm_w * silu(z) */
        float ss = 0.0f;
        for (uint32_t j = 0u; j < Dv; ++j) {
            ss += o_raw[j] * o_raw[j];
        }
        const float inv_rms = 1.0f / sqrtf(ss / (float)Dv + norm_eps);
        for (uint32_t j = 0u; j < Dv; ++j) {
            oh[j] = (o_raw[j] * inv_rms) * norm_w[j] * xeno_dn_silu_f32(zr[j]);
        }

        if (head_heap) {
            free(q_loc); free(k_loc); free(kv_mem); free(delta); free(o_raw);
        }
    }

    if (qkv_heap) {
        free(qkv_act);
    }
    return oom_err ? -2 : 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_DELTANET_H */
