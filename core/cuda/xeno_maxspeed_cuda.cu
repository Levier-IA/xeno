/*
 * core/cuda/xeno_maxspeed_cuda.cu — Opt-In MAX-SPEED CUDA Kernels (SuperSpear
 *                                   W4A16 + Fused SwiGLU + MLA Q4 c_KV +
 *                                   DeltaNet BF16-State + Exact Learned CDF)
 *
 * SPDX-License-Identifier: MIT
 *
 * STATUS:
 *   - t4_sm75: verified_t4_sm75 (Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5,
 *     git_sha 367c18802a001aa368fc596239a87e719787a700, 22/22 PASS,
 *     receipt docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 19c606932aa69309d794ca6984fc779403cc61e70a82f36fbd84ae5033418862):
 *     W4A16 GEMV 4Kx4K B=1 198.93 us (3.103x, cos=0.9958), B=8 1155.07 us
 *     (0.788x vs dense, cos=0.9956 — use cuBLAS FP16 for B>=4),
 *     Fused SwiGLU 4864x896 B=1 88.07 us (2.864x, cos=0.9911);
 *     MLA Q4 c_KV 0.2656x / 0.3472x comb. (cos=0.9965-0.9980, evict50 1.887x-1.996x);
 *     DeltaNet BF16-state (1.0 MiB) K=1/4/8/16: 13.97/21.71/32.17/54.13 us
 *     (1.525x-1.846x vs FP32 fused, 1.525x-6.351x vs seq, cos=0.999988-0.999991);
 *     Learned CDF u32 (262K keys) 10.59 vs 33.45 us (3.160x, 0 mismatches);
 *     E2E Qwen2.5-0.5B Graph 152.14 / 137.99 / 120.36 / 495.29 tok/s
 *     (4.225x / 3.663x / 4.107x / 1.733x vs FP16 SDPA, 100.0% greedy agree,
 *     logit_cos 0.968-0.976, -120.3 to -1157.4 MB peak VRAM).
 *   - ultra_speed_t4_sm75: verified_t4_sm75 (Tesla T4, Receipt (8) f7487a6, 26/26 PASS,
 *     sha256 14c8407175b4a125b139fcfef64942591bfcfb85dac078903cf1016e8d386515):
 *     ultra_q4_full 188.29/165.73/145.22 tok/s (5.226x/4.487x/3.779x, 100.0% greedy agree);
 *     ultra_q4_win576 187.31/184.44/186.66 tok/s; Q2-SPEAR 4Kx4K 86.93 us (4.242x, 385.98 GB/s).
 *   - ultra_v2_t4_sm75: verified_t4_sm75 (Tesla T4, Receipt (9) f34bae497f357734ebe072061d05da3f6b7fd788,
 *     26/26 PASS, receipt docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 f59144dd5aa2dcadbd7f56d1baa280197e8f24cadf60136a21d59f9c54080027):
 *     Q4 GEMV 4Kx4K 95.231 us (6.641x, 352.35 GB/s, cos=0.9958), SwiGLU 54.815 us (4.597x, 318.03 GB/s);
 *     Q2 GEMV 4Kx4K 42.910 us (8.615x, 781.97 GB/s, cos=0.9424), 152K Q2 855.55 us (3.834x, 318.24 GB/s);
 *     lm_head b1_q4_us 867.914 us (3.780x, 313.71 GB/s, cos=0.9957 vs fused 2312.92 us);
 *     GQA Q4 win576 37.79 us (3.291x, D=64) / 67.18 us (4.525x, D=128);
 *     MAX-SPEED E2E 173.93/155.86/134.48/490.71 tok/s (100.0% greedy agree);
 *     ultra_q4_full 335.45/274.32/223.00 tok/s (9.421x/7.469x/7.536x, greedy 75.0%/100.0%/100.0%);
 *     ultra_q4_win576 330.43/324.60/325.59 tok/s; ultra_q2_ceiling 351.28/318.29/345.27 tok/s;
 *     ultra_mix_q4attn_q2mlp NO-GO in raw PTQ (greedy 1.56%-3.12%, logit_cos 0.397-0.486).
 *   - gb10_sm121: verified_gb10_sm121 standalone (v1 f7487a6 + v2 Turbo b9bf7c1, NVIDIA GB10, 580.178.04, cc=12.1,
 *     receipt docs/data/gb10_breakthrough_receipt_2026_12_26.json,
 *     sha256 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d, GO=25 NO-GO=9 FAIL=0):
 *     W4A16 GEMV 4Kx4K B=1 23.748 us (9.651x, 1412.9 GB/s), B=8 281.503 us (0.977x — cuBLAS at B>=4);
 *     SwiGLU B=1 17.057 us (4.668x, 1022.0 GB/s); MLA Q4 evict50 1.822x-1.967x;
 *     DeltaNet BF16-state 12.34-51.21 us; Learned CDF u32 12.828 us (2.284x, 0 mismatches).
 *   - ultra_v2_gb10_sm121: verified_gb10_sm121 standalone (v2 Turbo b9bf7c1, NVIDIA GB10, 580.178.04, cc=12.1,
 *     receipt docs/data/gb10_breakthrough_receipt_2026_12_26.json,
 *     sha256 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d, GO=25 NO-GO=9 FAIL=0):
 *     Q4 GEMV 4Kx4K B=1 23.748 us (9.651x, 1412.9 GB/s), SwiGLU B=1 17.057 us (4.668x, 1022.0 GB/s);
 *     Q2 4Kx4K 24.301 us (7.888x, 1380.8 GB/s), Q2 lm_head 197.584 us (6.819x, 1378.0 GB/s);
 *     lm_head b1_q4_us 304.669 us (4.650x, 893.7 GB/s, cos=0.9957 vs fused 619.653 us, 2.286x);
 *     RMSNorm+Q4 QKV 4.701x/4.077x; GQA Q4 win576 2.942x/2.948x; Learned CDF u32 12.828 us (2.284x).
 *   - Reproduce via notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb (Cell 4d) or:
 *       nvcc -O3 -std=c++17 -arch=sm_75 -DXENO_MAXSPEED_CUDA_MAIN -Icore \
 *            core/cuda/xeno_maxspeed_cuda.cu -o /tmp/bench_maxspeed_t4
 *
 * PRECISION & SCOPE:
 *   - OPT-IN BOUNDED-LOSSY: Q4-SPEAR GEMV, Fused SwiGLU, MLA Q4 c_KV,
 *     DeltaNet BF16-state, ULTRA-SPEED fused RMSNorm+Q4/Q2, Q2-SPEAR, and
 *     GQA Q4 KV trade bounded approximation error for maximum HBM bandwidth
 *     reduction. Strictly lossless defaults remain separate.
 *   - 100% EXACT: xeno_cuda_learned_cdf_lookup_u32 (0 mismatches vs bsearch).
 *
 * DGX Spark (GB10 sm_121) & CUDA Graph constraints:
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Explicit void *stream_ptr (cudaStream_t) on every C ABI entrypoint.
 *   - Zero internal cudaMalloc or cudaDeviceSynchronize inside launch wrappers.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "xeno_spear_policy.h"

#define XENO_MS_MAX_B    8u
#define XENO_MS_TILE_K   256u
#define XENO_MS_MLA_DC   512u
#define XENO_MS_MLA_DR   64u
#define XENO_MS_MLA_GT   8u
#define XENO_MS_DN_DK    128u

__device__ __forceinline__ float xeno_ms_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float xeno_ms_q4_lut_init(uint32_t lane) {
    return xeno_spear_dequant4_norm_f32(lane & 15u, 1.0f);
}

__device__ __forceinline__ float xeno_ms_q2_lut_init(uint32_t lane) {
    return xeno_spear_dequant2_rms_f32(lane & 3u, 1.0f);
}

__device__ __forceinline__ void xeno_ms_load_h8(const __half *ptr, float out[8]) {
    uint4 v = __ldg((const uint4 *)ptr);
    const __half2 *h2 = (const __half2 *)&v;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(h2[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

/* ALL 32 lanes of an active warp MUST execute __shfl_sync in lockstep. */
__device__ __forceinline__ float xeno_ms_dot_q4_h8(
    uint32_t word,
    float sc,
    const float xv[8],
    float q4_lut
) {
    float gd = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv = __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((word >> (4 * i)) & 0x0Fu));
        gd = fmaf(xv[i], lv, gd);
    }
    return sc * gd;
}

__device__ __forceinline__ float xeno_ms_dot_q2_h8(
    uint32_t word,
    float sc,
    const float xv[8],
    float q2_lut
) {
    float gd = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv = __shfl_sync(0xFFFFFFFFu, q2_lut, (int)((word >> (2 * i)) & 3u));
        gd = fmaf(xv[i], lv, gd);
    }
    return sc * gd;
}

extern "C" __global__ void xeno_ms_inc_cur_seq_kernel(int32_t *d_cur_seq, int32_t delta) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_cur_seq[0] += delta;
    }
}

/* ============================================================================
 * 1. SuperSpear LUT-Free W4A16 GEMV (4.25 bits/weight, G=64)
 *    Y[B, M] = X[B, K] @ W[M, K]^T + bias[M] (optional)
 *    grid=((M + 3) / 4), block=128 (4 warps = 4 output rows/CTA)
 * ========================================================================== */

extern "C" __global__ void xeno_q4_spear_gemv_f16_kernel(
    const __half   *__restrict__ d_x,       /* [B, K] */
    const uint32_t *__restrict__ d_w_q4,    /* [M, K/8] (8 nibbles/word) */
    const __half   *__restrict__ d_w_scale, /* [M, K/64] */
    const __half   *__restrict__ d_bias,    /* optional [M] */
    __half         *__restrict__ d_y,       /* [B, M] */
    uint32_t B,
    uint32_t M,
    uint32_t K
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = m_valid ? (d_w_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                s_x[b][i] = __half2float(xb[i]);
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = xeno_spear_dequant4_norm_f32((word >> (4 * i)) & 0x0Fu, sc);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial = fmaf(s_x[b][k_off + (uint32_t)i], w[i], partial);
                }
                acc[b] += partial;
            }
        }
        __syncthreads();
    }

    float bias_val = (m_valid && d_bias != nullptr) ? __half2float(d_bias[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            d_y[(size_t)b * (size_t)M + m] = __float2half(sum + bias_val);
        }
    }
}

/* ============================================================================
 * 2. Fused SuperSpear W4A16 SwiGLU GEMV (eliminates 2 HBM intermediate writes)
 *    Y[B, M] = act(X @ W_gate^T) * (X @ W_up^T)
 *    grid=((M + 3) / 4), block=128
 * ========================================================================== */

extern "C" __global__ void xeno_q4_spear_swiglu_gemv_f16_kernel(
    const __half   *__restrict__ d_x,
    const uint32_t *__restrict__ d_w_gate_q4,
    const __half   *__restrict__ d_w_gate_scale,
    const uint32_t *__restrict__ d_w_up_q4,
    const __half   *__restrict__ d_w_up_scale,
    __half         *__restrict__ d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *wg_row = m_valid ? (d_w_gate_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *sg_row = m_valid ? (d_w_gate_scale + (size_t)m * (size_t)n_groups) : nullptr;
    const uint32_t *wu_row = m_valid ? (d_w_up_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *su_row = m_valid ? (d_w_up_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    float g_acc[XENO_MS_MAX_B];
    float u_acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) {
        g_acc[b] = 0.0f;
        u_acc[b] = 0.0f;
    }

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                s_x[b][i] = __half2float(xb[i]);
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t wg_word = wg_row[k_idx >> 3];
            uint32_t wu_word = wu_row[k_idx >> 3];
            float scg = __half2float(sg_row[k_idx >> 6]);
            float scu = __half2float(su_row[k_idx >> 6]);
            float wg[8], wu[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wg[i] = xeno_spear_dequant4_norm_f32((wg_word >> (4 * i)) & 0x0Fu, scg);
                wu[i] = xeno_spear_dequant4_norm_f32((wu_word >> (4 * i)) & 0x0Fu, scu);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float xv = s_x[b][k_off + (uint32_t)i];
                    pg = fmaf(xv, wg[i], pg);
                    pu = fmaf(xv, wu[i], pu);
                }
                g_acc[b] += pg;
                u_acc[b] += pu;
            }
        }
        __syncthreads();
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float gsum = xeno_ms_warp_sum(g_acc[b]);
        float usum = xeno_ms_warp_sum(u_acc[b]);
        if (m_valid && lane == 0u) {
            float act = fast_act
                ? xeno_spear_silu_alg_fast_f32(gsum)
                : __fdividef(gsum, 1.0f + __expf(-gsum));
            d_y[(size_t)b * (size_t)M + m] = __float2half(act * usum);
        }
    }
}

/* ============================================================================
 * 3. DeepSeek-V4.1 Absorbed MLA Q4-SPEAR Latent c_KV (272 B/tok vs 1024 B BF16)
 *    c_KV: d_c = 512 -> 8 groups x 64 dims (256 B nibbles + 16 B FP16 scales)
 *    k_pe: d_rope = 64 raw BF16 (128 B) -> Combined 400 B/tok (0.3472x)
 * ========================================================================== */

extern "C" __global__ void xeno_mla_q4_spear_append_kernel(
    const uint16_t *__restrict__ d_in_ckv,   /* [B, n_new, 512] BF16 bits */
    const uint16_t *__restrict__ d_in_kpe,   /* [B, n_new, 64] BF16 bits */
    uint32_t n_new,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t t_start_val,
    uint32_t max_seq,
    uint8_t        *__restrict__ d_ckv_q4,   /* [B, max_seq, 256] */
    __half         *__restrict__ d_ckv_sc,   /* [B, max_seq, 8] */
    uint16_t       *__restrict__ d_kpe_cache /* [B, max_seq, 64] */
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t d0 = tid * 4u;
    uint32_t grp = tid >> 4; /* 0..7 (16 threads = 64 dims/group) */

    int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
    uint32_t t_start = (cur < 0) ? 0u : (uint32_t)cur;

    uint8_t  *b_q4 = d_ckv_q4 + (size_t)b * (size_t)max_seq * 256u;
    __half   *b_sc = d_ckv_sc + (size_t)b * (size_t)max_seq * 8u;
    uint16_t *b_kp = d_kpe_cache + (size_t)b * (size_t)max_seq * XENO_MS_MLA_DR;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        if (t >= max_seq) break;

        const uint16_t *ck_in = d_in_ckv + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_MS_MLA_DC + d0;
        float v0 = __uint_as_float(((uint32_t)ck_in[0]) << 16);
        float v1 = __uint_as_float(((uint32_t)ck_in[1]) << 16);
        float v2 = __uint_as_float(((uint32_t)ck_in[2]) << 16);
        float v3 = __uint_as_float(((uint32_t)ck_in[3]) << 16);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        /* Half-warp reduction (16 threads = 1 exact 64-dim group). */
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }

        float inv_sc = (amax > 1.0e-12f) ? (1.0f / amax) : 0.0f;
        uint8_t q0 = xeno_spear_quant4_norm_u8(v0, inv_sc);
        uint8_t q1 = xeno_spear_quant4_norm_u8(v1, inv_sc);
        uint8_t q2 = xeno_spear_quant4_norm_u8(v2, inv_sc);
        uint8_t q3 = xeno_spear_quant4_norm_u8(v3, inv_sc);
        uint16_t packed = (uint16_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4) |
                                     ((q2 & 0x0Fu) << 8) | ((q3 & 0x0Fu) << 12));
        ((uint16_t *)(b_q4 + (size_t)t * 256u))[tid] = packed;
        if ((tid & 15u) == 0u) {
            b_sc[(size_t)t * 8u + grp] = __float2half(amax);
        }
        if (tid < XENO_MS_MLA_DR) {
            b_kp[(size_t)t * XENO_MS_MLA_DR + tid] =
                d_in_kpe[((size_t)b * (size_t)n_new + (size_t)nt) * XENO_MS_MLA_DR + tid];
        }
    }
}

extern "C" __global__ void xeno_mla_q4_spear_attend_splitk_kernel(
    const float    *__restrict__ d_q_nope,        /* [B, Hq, 512] */
    const float    *__restrict__ d_q_pe,          /* [B, Hq, 64] */
    const uint8_t  *__restrict__ d_ckv_q4,        /* [B, max_seq, 256] */
    const __half   *__restrict__ d_ckv_sc,        /* [B, max_seq, 8] */
    const uint16_t *__restrict__ d_kpe_cache,     /* [B, max_seq, 64] */
    const int32_t  *__restrict__ d_active_tokens, /* optional [B, n_active] */
    uint32_t n_active,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o,        /* [B, Hq, num_splits, 512] */
    float          *__restrict__ d_part_m,        /* [B, Hq, num_splits] */
    float          *__restrict__ d_part_l         /* [B, Hq, num_splits] */
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base = blockIdx.y * XENO_MS_MLA_GT;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t d0 = tid * 4u;
    uint32_t grp = tid >> 4;
    uint32_t g_count = (h_base + XENO_MS_MLA_GT <= Hq) ? XENO_MS_MLA_GT : (Hq - h_base);

    __shared__ float s_qpe[XENO_MS_MLA_GT][XENO_MS_MLA_DR];
    __shared__ float s_red[4][XENO_MS_MLA_GT];
    __shared__ float s_m[XENO_MS_MLA_GT];
    __shared__ float s_l[XENO_MS_MLA_GT];
    __shared__ float s_alpha[XENO_MS_MLA_GT];
    __shared__ float s_beta[XENO_MS_MLA_GT];
    __shared__ uint32_t s_total;

    if (tid < XENO_MS_MLA_GT) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0u) {
        if (d_active_tokens != nullptr) {
            s_total = n_active;
        } else {
            int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)seq_len_val;
            uint32_t sl = (cur < 0) ? 0u : (uint32_t)cur;
            s_total = (sl > max_seq) ? max_seq : sl;
        }
    }

    float qn[XENO_MS_MLA_GT][4];
    float o_acc[XENO_MS_MLA_GT][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_MS_MLA_GT; ++g) {
        if (g < g_count) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MS_MLA_DC + d0;
            qn[g][0] = qg[0]; qn[g][1] = qg[1]; qn[g][2] = qg[2]; qn[g][3] = qg[3];
            if (tid < XENO_MS_MLA_DR) {
                s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MS_MLA_DR + tid];
            }
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        o_acc[g][0] = 0.0f; o_acc[g][1] = 0.0f; o_acc[g][2] = 0.0f; o_acc[g][3] = 0.0f;
    }
    __syncthreads();

    uint32_t total = s_total;
    uint32_t per_split = (total + num_splits - 1u) / num_splits;
    if (per_split == 0u) per_split = 1u;
    uint32_t i_lo = split_id * per_split;
    uint32_t i_hi = i_lo + per_split;
    if (i_hi > total) i_hi = total;

    const uint8_t  *b_q4 = d_ckv_q4 + (size_t)b * (size_t)max_seq * 256u;
    const __half   *b_sc = d_ckv_sc + (size_t)b * (size_t)max_seq * 8u;
    const uint16_t *b_kp = d_kpe_cache + (size_t)b * (size_t)max_seq * XENO_MS_MLA_DR;
    const int32_t  *b_act = d_active_tokens ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    for (uint32_t idx = i_lo; idx < i_hi; ++idx) {
        uint32_t t = b_act ? (uint32_t)b_act[idx] : idx;
        if (t >= max_seq) continue;

        uint16_t p = ((const uint16_t *)(b_q4 + (size_t)t * 256u))[tid];
        float sc = __half2float(b_sc[(size_t)t * 8u + grp]);
        float ck0 = xeno_spear_dequant4_norm_f32((uint32_t)(p & 0x0Fu), sc);
        float ck1 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 4) & 0x0Fu), sc);
        float ck2 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 8) & 0x0Fu), sc);
        float ck3 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 12) & 0x0Fu), sc);
        float kpe_val = (tid < XENO_MS_MLA_DR) ? __uint_as_float(((uint32_t)b_kp[(size_t)t * XENO_MS_MLA_DR + tid]) << 16) : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = fmaf(qn[g][0], ck0, 0.0f);
            acc = fmaf(qn[g][1], ck1, acc);
            acc = fmaf(qn[g][2], ck2, acc);
            acc = fmaf(qn[g][3], ck3, acc);
            if (tid < XENO_MS_MLA_DR) {
                acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            }
            acc = xeno_ms_warp_sum(acc);
            if (lane == 0u) s_red[wid][g] = acc;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float score = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * scale;
                float m_old = s_m[g];
                float l_old = s_l[g];
                float m_new = fmaxf(m_old, score);
                float alpha = (l_old == 0.0f) ? 0.0f : __expf(m_old - m_new);
                float beta  = __expf(score - m_new);
                s_alpha[g] = alpha;
                s_beta[g]  = beta;
                s_m[g]     = m_new;
                s_l[g]     = l_old * alpha + beta;
            }
        }
        __syncthreads();

        for (uint32_t g = 0u; g < g_count; ++g) {
            float a = s_alpha[g];
            float bt = s_beta[g];
            o_acc[g][0] = fmaf(ck0, bt, o_acc[g][0] * a);
            o_acc[g][1] = fmaf(ck1, bt, o_acc[g][1] * a);
            o_acc[g][2] = fmaf(ck2, bt, o_acc[g][2] * a);
            o_acc[g][3] = fmaf(ck3, bt, o_acc[g][3] * a);
        }
        __syncthreads();
    }

    for (uint32_t g = 0u; g < g_count; ++g) {
        size_t h_idx = (size_t)b * (size_t)Hq + (size_t)(h_base + g);
        size_t sm_idx = h_idx * (size_t)num_splits + (size_t)split_id;
        if (tid == 0u) {
            d_part_m[sm_idx] = s_m[g];
            d_part_l[sm_idx] = s_l[g];
        }
        float *po = d_part_o + sm_idx * XENO_MS_MLA_DC + d0;
        po[0] = o_acc[g][0]; po[1] = o_acc[g][1]; po[2] = o_acc[g][2]; po[3] = o_acc[g][3];
    }
}

extern "C" __global__ void xeno_mla_q4_spear_reduce_kernel(
    const float *__restrict__ d_part_o,
    const float *__restrict__ d_part_m,
    const float *__restrict__ d_part_l,
    uint32_t Hq,
    uint32_t num_splits,
    float       *__restrict__ d_out
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d0 = threadIdx.x * 4u;

    size_t h_idx = (size_t)b * (size_t)Hq + (size_t)h;
    const float *pm = d_part_m + h_idx * (size_t)num_splits;
    const float *pl = d_part_l + h_idx * (size_t)num_splits;
    const float *po = d_part_o + h_idx * (size_t)num_splits * XENO_MS_MLA_DC + d0;

    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }
    float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) {
            float w = __expf(pm[s] - m_max);
            l_tot += pl[s] * w;
            const float *ps = po + (size_t)s * XENO_MS_MLA_DC;
            o0 = fmaf(ps[0], w, o0); o1 = fmaf(ps[1], w, o1);
            o2 = fmaf(ps[2], w, o2); o3 = fmaf(ps[3], w, o3);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float *dst = d_out + h_idx * XENO_MS_MLA_DC + d0;
    dst[0] = o0 * inv_l; dst[1] = o1 * inv_l; dst[2] = o2 * inv_l; dst[3] = o3 * inv_l;
}

/* ============================================================================
 * 4. Qwen4 GatedDeltaNet MAX-SPEED (BF16 State Storage = 2x less HBM traffic)
 *    grid=(Hv, B), block=128, DK_FIXED=128, Dv <= 128
 * ========================================================================== */

extern "C" __global__ void xeno_dn_conv1d_silu_fast_chunk_kernel(
    const float *__restrict__ d_mixed_qkv,
    float       *__restrict__ d_conv_state,
    const float *__restrict__ d_conv_w,
    float       *__restrict__ d_qkv_act,
    uint32_t B,
    uint32_t K,
    uint32_t D_conv,
    uint32_t L_conv
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (c >= D_conv || b >= B) return;

    float *st_g = d_conv_state + ((size_t)b * (size_t)D_conv + (size_t)c) * (size_t)L_conv;
    const float *w_g = d_conv_w + (size_t)c * (size_t)L_conv;
    size_t bk_base = (size_t)b * (size_t)K * (size_t)D_conv + (size_t)c;

    if (L_conv <= 8u) {
        float reg_st[8], reg_w[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            reg_st[k] = (k < L_conv) ? st_g[k] : 0.0f;
            reg_w[k]  = (k < L_conv) ? w_g[k]  : 0.0f;
        }
        for (uint32_t t = 0u; t < K; ++t) {
            size_t idx = bk_base + (size_t)t * (size_t)D_conv;
            float x_new = d_mixed_qkv[idx];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
                reg_st[k] = reg_st[k + 1u];
                acc = fmaf(reg_st[k], reg_w[k], acc);
            }
            reg_st[L_conv - 1u] = x_new;
            acc = fmaf(x_new, reg_w[L_conv - 1u], acc);
            d_qkv_act[idx] = xeno_spear_silu_alg_fast_f32(acc);
        }
        for (uint32_t k = 0u; k < L_conv; ++k) st_g[k] = reg_st[k];
    }
}

extern "C" __global__ void xeno_dn_verify_chunk_bf16state_kernel(
    const float *__restrict__ d_qkv_act,
    const float *__restrict__ d_a_in,
    const float *__restrict__ d_b_in,
    const float *__restrict__ d_A_log,
    const float *__restrict__ d_dt_bias,
    const float *__restrict__ d_z_in,
    const float *__restrict__ d_norm_w,
    float norm_eps,
    float inv_sqrt_dk,
    __nv_bfloat16 *__restrict__ d_rec_state_bf16, /* [B, Hv, 128, Dv] BF16 */
    float *__restrict__ d_out,
    uint32_t K,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dv
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    uint32_t hk = h / (Hv / Hk);
    size_t key_dim = (size_t)Hk * (size_t)XENO_MS_DN_DK;
    size_t val_dim = (size_t)Hv * (size_t)Dv;
    size_t D_conv = 2u * key_dim + val_dim;

    __nv_bfloat16 *S_h = d_rec_state_bf16 + ((size_t)b * (size_t)Hv + (size_t)h) * (size_t)XENO_MS_DN_DK * (size_t)Dv;

    float s_col[XENO_MS_DN_DK];
    if (tid < Dv) {
        #pragma unroll
        for (int r = 0; r < (int)XENO_MS_DN_DK; ++r) {
            s_col[r] = __bfloat162float(S_h[(size_t)r * (size_t)Dv + (size_t)tid]);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < (int)XENO_MS_DN_DK; ++r) s_col[r] = 0.0f;
    }

    __shared__ float s_q[128], s_k[128], s_red[8], s_beta, s_decay, s_inv_rms;
    float a_log_h = d_A_log[h];
    float dt_bias_h = d_dt_bias[h];

    for (uint32_t t = 0u; t < K; ++t) {
        const float *qkv_t = d_qkv_act + ((size_t)b * (size_t)K + (size_t)t) * D_conv;
        const float *vr = qkv_t + 2u * key_dim + (size_t)h * (size_t)Dv;
        const float *zr = d_z_in + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;
        float *out_t = d_out + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;

        float q_raw = qkv_t[(size_t)hk * XENO_MS_DN_DK + tid];
        float k_raw = qkv_t[key_dim + (size_t)hk * XENO_MS_DN_DK + tid];
        float q_ss = xeno_ms_warp_sum(q_raw * q_raw);
        float k_ss = xeno_ms_warp_sum(k_raw * k_raw);
        if (lane == 0u) {
            s_red[wid] = q_ss;
            s_red[4u + wid] = k_ss;
        }
        __syncthreads();

        if (tid == 0u) {
            s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * inv_sqrt_dk;
            s_red[4] = rsqrtf(s_red[4] + s_red[5] + s_red[6] + s_red[7] + 1e-6f);
            size_t ab_idx = ((size_t)b * (size_t)K + (size_t)t) * (size_t)Hv + (size_t)h;
            float a_val = d_a_in[ab_idx];
            float b_val = d_b_in[ab_idx];
            s_beta = __fdividef(1.0f, 1.0f + __expf(-b_val));
            float x_sp = a_val + dt_bias_h;
            float sp = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
            s_decay = __expf(-__expf(a_log_h) * sp);
        }
        __syncthreads();

        s_q[tid] = q_raw * s_red[0];
        s_k[tid] = k_raw * s_red[4];
        __syncthreads();

        float decay = s_decay, beta = s_beta, o_raw_j = 0.0f;
        if (tid < Dv) {
            float kv_mem = 0.0f;
            #pragma unroll
            for (int r = 0; r < (int)XENO_MS_DN_DK; ++r) kv_mem = fmaf(s_col[r], s_k[r], kv_mem);
            float delta_j = (vr[tid] - decay * kv_mem) * beta;
            #pragma unroll
            for (int r = 0; r < (int)XENO_MS_DN_DK; ++r) {
                float sn = fmaf(s_k[r], delta_j, s_col[r] * decay);
                s_col[r] = sn;
                o_raw_j = fmaf(sn, s_q[r], o_raw_j);
            }
        }

        float o_sq = xeno_ms_warp_sum((tid < Dv) ? (o_raw_j * o_raw_j) : 0.0f);
        if (lane == 0u) s_red[wid] = o_sq;
        __syncthreads();

        if (tid == 0u) s_inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)Dv + norm_eps);
        __syncthreads();

        if (tid < Dv) {
            out_t[tid] = (o_raw_j * s_inv_rms) * d_norm_w[tid] * xeno_spear_silu_alg_fast_f32(zr[tid]);
        }
        __syncthreads();
    }

    if (tid < Dv) {
        #pragma unroll
        for (int r = 0; r < (int)XENO_MS_DN_DK; ++r) {
            S_h[(size_t)r * (size_t)Dv + (size_t)tid] = __float2bfloat16_rn(s_col[r]);
        }
    }
}

/* ============================================================================
 * 5. Exact GPU Learned CDF Lookup (0 mismatches vs full binary search)
 * ========================================================================== */

extern "C" __global__ void xeno_learned_cdf_lookup_u32_kernel(
    const uint32_t *__restrict__ d_keys,
    uint32_t n,
    const uint32_t *__restrict__ d_queries,
    uint32_t n_queries,
    uint32_t exact_err,
    int32_t        *__restrict__ d_out_idx
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;
    uint32_t found = 0u;
    int hit = xeno_spear_learned_lookup_u32(d_keys, n, d_queries[i], exact_err, &found);
    d_out_idx[i] = hit ? (int32_t)found : -1;
}

/* ============================================================================
 * 5b. ULTRA-SPEED v2 Turbo: 0-SMEM / 0-Barrier B=1 Fast Paths (__shfl_sync LUT)
 *     + Standalone RMSNorm FP16 + In-Place Half-Split RoPE + B>1 Residual Add
 * ========================================================================== */

extern "C" __global__ void xeno_q4_spear_gemv_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint32_t *__restrict__ d_w_q4,
    const __half   *__restrict__ d_w_scale,
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y,
    uint32_t M,
    uint32_t K,
    int add_res
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M) return; /* safe: 0 __syncthreads() in this kernel */

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = d_w_q4 + (size_t)m * (size_t)words_per_row;
    const __half   *s_row = d_w_scale + (size_t)m * (size_t)n_groups;

    float q4_lut = xeno_ms_q4_lut_init(lane);
    float acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t word = act ? __ldg(w_row + (k_idx >> 3)) : 0u;
        float sc = act ? __half2float(__ldg(s_row + (k_idx >> 6))) : 0.0f;
        acc += xeno_ms_dot_q4_h8(word, sc, xv, q4_lut);
    }

    float sum = xeno_ms_warp_sum(acc);
    if (lane == 0u) {
        float bval = (d_bias != nullptr) ? __half2float(__ldg(d_bias + m)) : 0.0f;
        float out_v = add_res ? (__half2float(d_y[m]) + sum + bval) : (sum + bval);
        d_y[m] = __float2half(out_v);
    }
}

extern "C" __global__ void xeno_q4_spear_qkv_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint32_t *__restrict__ d_w_qkv_q4,
    const __half   *__restrict__ d_w_qkv_scale,
    const __half   *__restrict__ d_bias_qkv,
    __half         *__restrict__ d_yq,
    __half         *__restrict__ d_yk,
    __half         *__restrict__ d_yv,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K
) {
    uint32_t M_tot = Mq + Mk + Mv;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M_tot) return;

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = d_w_qkv_q4 + (size_t)m * (size_t)words_per_row;
    const __half   *s_row = d_w_qkv_scale + (size_t)m * (size_t)n_groups;

    float q4_lut = xeno_ms_q4_lut_init(lane);
    float acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t word = act ? __ldg(w_row + (k_idx >> 3)) : 0u;
        float sc = act ? __half2float(__ldg(s_row + (k_idx >> 6))) : 0.0f;
        acc += xeno_ms_dot_q4_h8(word, sc, xv, q4_lut);
    }

    float sum = xeno_ms_warp_sum(acc);
    if (lane == 0u) {
        float bval = (d_bias_qkv != nullptr) ? __half2float(__ldg(d_bias_qkv + m)) : 0.0f;
        __half out_h = __float2half(sum + bval);
        if (m < Mq) d_yq[m] = out_h;
        else if (m < Mq + Mk) d_yk[m - Mq] = out_h;
        else d_yv[m - Mq - Mk] = out_h;
    }
}

extern "C" __global__ void xeno_q4_spear_swiglu_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint32_t *__restrict__ d_wg_q4,
    const __half   *__restrict__ d_sg,
    const uint32_t *__restrict__ d_wu_q4,
    const __half   *__restrict__ d_su,
    __half         *__restrict__ d_y,
    uint32_t M,
    uint32_t K,
    int fast_act
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M) return;

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *wg_row = d_wg_q4 + (size_t)m * (size_t)words_per_row;
    const __half   *sg_row = d_sg + (size_t)m * (size_t)n_groups;
    const uint32_t *wu_row = d_wu_q4 + (size_t)m * (size_t)words_per_row;
    const __half   *su_row = d_su + (size_t)m * (size_t)n_groups;

    float q4_lut = xeno_ms_q4_lut_init(lane);
    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t gw = act ? __ldg(wg_row + (k_idx >> 3)) : 0u;
        uint32_t uw = act ? __ldg(wu_row + (k_idx >> 3)) : 0u;
        float gs = act ? __half2float(__ldg(sg_row + (k_idx >> 6))) : 0.0f;
        float us = act ? __half2float(__ldg(su_row + (k_idx >> 6))) : 0.0f;
        g_acc += xeno_ms_dot_q4_h8(gw, gs, xv, q4_lut);
        u_acc += xeno_ms_dot_q4_h8(uw, us, xv, q4_lut);
    }

    float gsum = xeno_ms_warp_sum(g_acc);
    float usum = xeno_ms_warp_sum(u_acc);
    if (lane == 0u) {
        float act_v = fast_act
            ? xeno_spear_silu_alg_fast_f32(gsum)
            : __fdividef(gsum, 1.0f + __expf(-gsum));
        d_y[m] = __float2half(act_v * usum);
    }
}

extern "C" __global__ void xeno_q2_spear_gemv_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint16_t *__restrict__ d_w_q2,
    const __half   *__restrict__ d_w_rms_scale,
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y,
    uint32_t M,
    uint32_t K,
    int add_res
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M) return;

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *w_row = d_w_q2 + (size_t)m * (size_t)words_per_row;
    const __half   *s_row = d_w_rms_scale + (size_t)m * (size_t)n_groups;

    float q2_lut = xeno_ms_q2_lut_init(lane);
    float acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t word = act ? (uint32_t)__ldg(w_row + (k_idx >> 3)) : 0u;
        float sc = act ? __half2float(__ldg(s_row + (k_idx >> 6))) : 0.0f;
        acc += xeno_ms_dot_q2_h8(word, sc, xv, q2_lut);
    }

    float sum = xeno_ms_warp_sum(acc);
    if (lane == 0u) {
        float bval = (d_bias != nullptr) ? __half2float(__ldg(d_bias + m)) : 0.0f;
        float out_v = add_res ? (__half2float(d_y[m]) + sum + bval) : (sum + bval);
        d_y[m] = __float2half(out_v);
    }
}

extern "C" __global__ void xeno_q2_spear_qkv_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint16_t *__restrict__ d_w_qkv_q2,
    const __half   *__restrict__ d_w_qkv_rms_scale,
    const __half   *__restrict__ d_bias_qkv,
    __half         *__restrict__ d_yq,
    __half         *__restrict__ d_yk,
    __half         *__restrict__ d_yv,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K
) {
    uint32_t M_tot = Mq + Mk + Mv;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M_tot) return;

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *w_row = d_w_qkv_q2 + (size_t)m * (size_t)words_per_row;
    const __half   *s_row = d_w_qkv_rms_scale + (size_t)m * (size_t)n_groups;

    float q2_lut = xeno_ms_q2_lut_init(lane);
    float acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t word = act ? (uint32_t)__ldg(w_row + (k_idx >> 3)) : 0u;
        float sc = act ? __half2float(__ldg(s_row + (k_idx >> 6))) : 0.0f;
        acc += xeno_ms_dot_q2_h8(word, sc, xv, q2_lut);
    }

    float sum = xeno_ms_warp_sum(acc);
    if (lane == 0u) {
        float bval = (d_bias_qkv != nullptr) ? __half2float(__ldg(d_bias_qkv + m)) : 0.0f;
        __half out_h = __float2half(sum + bval);
        if (m < Mq) d_yq[m] = out_h;
        else if (m < Mq + Mk) d_yk[m - Mq] = out_h;
        else d_yv[m - Mq - Mk] = out_h;
    }
}

extern "C" __global__ void xeno_q2_spear_swiglu_b1_kernel(
    const __half   *__restrict__ d_x,
    const uint16_t *__restrict__ d_wg_q2,
    const __half   *__restrict__ d_sg,
    const uint16_t *__restrict__ d_wu_q2,
    const __half   *__restrict__ d_su,
    __half         *__restrict__ d_y,
    uint32_t M,
    uint32_t K,
    int fast_act
) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M) return;

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *wg_row = d_wg_q2 + (size_t)m * (size_t)words_per_row;
    const __half   *sg_row = d_sg + (size_t)m * (size_t)n_groups;
    const uint16_t *wu_row = d_wu_q2 + (size_t)m * (size_t)words_per_row;
    const __half   *su_row = d_su + (size_t)m * (size_t)n_groups;

    float q2_lut = xeno_ms_q2_lut_init(lane);
    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll 4
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        uint32_t k_idx = k0 + lane * 8u;
        int act = (k_idx < K);
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (act) xeno_ms_load_h8(d_x + k_idx, xv);
        uint32_t gw = act ? (uint32_t)__ldg(wg_row + (k_idx >> 3)) : 0u;
        uint32_t uw = act ? (uint32_t)__ldg(wu_row + (k_idx >> 3)) : 0u;
        float gs = act ? __half2float(__ldg(sg_row + (k_idx >> 6))) : 0.0f;
        float us = act ? __half2float(__ldg(su_row + (k_idx >> 6))) : 0.0f;
        g_acc += xeno_ms_dot_q2_h8(gw, gs, xv, q2_lut);
        u_acc += xeno_ms_dot_q2_h8(uw, us, xv, q2_lut);
    }

    float gsum = xeno_ms_warp_sum(g_acc);
    float usum = xeno_ms_warp_sum(u_acc);
    if (lane == 0u) {
        float act_v = fast_act
            ? xeno_spear_silu_alg_fast_f32(gsum)
            : __fdividef(gsum, 1.0f + __expf(-gsum));
        d_y[m] = __float2half(act_v * usum);
    }
}

extern "C" __global__ void xeno_q4_spear_gemv_res_f16_kernel(
    const __half   *__restrict__ d_x,
    const uint32_t *__restrict__ d_w_q4,
    const __half   *__restrict__ d_w_scale,
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y_io,
    uint32_t B,
    uint32_t M,
    uint32_t K
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = m_valid ? (d_w_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            for (uint32_t i = tid; i < tile_len; i += 128u) s_x[b][i] = __half2float(xb[i]);
        }
        __syncthreads();
        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = xeno_spear_dequant4_norm_f32((word >> (4 * i)) & 0x0Fu, sc);
            for (uint32_t b = 0u; b < B; ++b) {
                float p = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) p = fmaf(s_x[b][k_off + (uint32_t)i], w[i], p);
                acc[b] += p;
            }
        }
        __syncthreads();
    }
    float bval = (m_valid && d_bias != nullptr) ? __half2float(d_bias[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            size_t idx = (size_t)b * (size_t)M + m;
            d_y_io[idx] = __float2half(__half2float(d_y_io[idx]) + sum + bval);
        }
    }
}

extern "C" __global__ void xeno_q2_spear_gemv_res_f16_kernel(
    const __half   *__restrict__ d_x,
    const uint16_t *__restrict__ d_w_q2,
    const __half   *__restrict__ d_w_rms_scale,
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y_io,
    uint32_t B,
    uint32_t M,
    uint32_t K
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *w_row = m_valid ? (d_w_q2 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_rms_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            for (uint32_t i = tid; i < tile_len; i += 128u) s_x[b][i] = __half2float(xb[i]);
        }
        __syncthreads();
        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = (uint32_t)w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = xeno_spear_dequant2_rms_f32((word >> (2 * i)) & 3u, sc);
            for (uint32_t b = 0u; b < B; ++b) {
                float p = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) p = fmaf(s_x[b][k_off + (uint32_t)i], w[i], p);
                acc[b] += p;
            }
        }
        __syncthreads();
    }
    float bval = (m_valid && d_bias != nullptr) ? __half2float(d_bias[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            size_t idx = (size_t)b * (size_t)M + m;
            d_y_io[idx] = __float2half(__half2float(d_y_io[idx]) + sum + bval);
        }
    }
}

extern "C" __global__ void xeno_rmsnorm_f16_kernel(
    const __half *__restrict__ d_x,
    const __half *__restrict__ d_norm_w,
    float norm_eps,
    __half       *__restrict__ d_y,
    uint32_t K
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    const __half *xb = d_x + (size_t)b * (size_t)K;
    __half *yb = d_y + (size_t)b * (size_t)K;

    __shared__ float s_wred[4];
    __shared__ float s_inv_rms;

    float ss = 0.0f;
    for (uint32_t i = tid; i < K; i += 128u) {
        float v = __half2float(xb[i]);
        ss = fmaf(v, v, ss);
    }
    ss = xeno_ms_warp_sum(ss);
    if (lane == 0u) s_wred[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
        s_inv_rms = rsqrtf(tot / (float)K + norm_eps);
    }
    __syncthreads();
    float ir = s_inv_rms;
    for (uint32_t i = tid; i < K; i += 128u) {
        yb[i] = __float2half(__half2float(xb[i]) * ir * __half2float(d_norm_w[i]));
    }
}

extern "C" __global__ void xeno_rope_qk_f16_kernel(
    __half       *__restrict__ d_q,
    __half       *__restrict__ d_k,
    const __half *__restrict__ d_cos,
    const __half *__restrict__ d_sin,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t D
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t i = threadIdx.x;
    uint32_t half_d = D >> 1;
    if (i >= half_d) return;

    __half *ptr = (h < Hq)
        ? (d_q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)D)
        : (d_k + ((size_t)b * (size_t)Hkv + (size_t)(h - Hq)) * (size_t)D);
    const __half *cb = d_cos + (size_t)b * (size_t)D;
    const __half *sb = d_sin + (size_t)b * (size_t)D;

    float x0 = __half2float(ptr[i]);
    float x1 = __half2float(ptr[i + half_d]);
    float c0 = __half2float(cb[i]);
    float s0 = __half2float(sb[i]);
    float c1 = __half2float(cb[i + half_d]);
    float s1 = __half2float(sb[i + half_d]);
    ptr[i]          = __float2half(x0 * c0 - x1 * s0);
    ptr[i + half_d] = __float2half(x1 * c1 + x0 * s1);
}

/* ============================================================================
 * 6. C ABI Launch Wrappers (explicit stream_ptr, zero internal allocations)
 * ========================================================================== */

extern "C" int xeno_cuda_q4_spear_gemv_f16(
    const void *d_x,
    const uint32_t *d_w_q4,
    const void *d_w_scale,
    const void *d_bias,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_q4 || !d_w_scale || !d_y || B == 0u || B > XENO_MS_MAX_B ||
        M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u) {
        xeno_q4_spear_gemv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q4, (const __half *)d_w_scale,
            (const __half *)d_bias, (__half *)d_y, M, K, 0
        );
    } else {
        xeno_q4_spear_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q4, (const __half *)d_w_scale,
            (const __half *)d_bias, (__half *)d_y, B, M, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_q4_spear_swiglu_gemv_f16(
    const void *d_x,
    const uint32_t *d_w_gate_q4,
    const void *d_w_gate_scale,
    const uint32_t *d_w_up_q4,
    const void *d_w_up_scale,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act,
    void *stream_ptr
) {
    if (!d_x || !d_w_gate_q4 || !d_w_gate_scale || !d_w_up_q4 || !d_w_up_scale || !d_y ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u) {
        xeno_q4_spear_swiglu_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_gate_q4, (const __half *)d_w_gate_scale,
            d_w_up_q4, (const __half *)d_w_up_scale, (__half *)d_y,
            M, K, fast_act
        );
    } else {
        xeno_q4_spear_swiglu_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_gate_q4, (const __half *)d_w_gate_scale,
            d_w_up_q4, (const __half *)d_w_up_scale, (__half *)d_y,
            B, M, K, fast_act
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_mla_q4_spear_append(
    const uint16_t *d_in_ckv,
    const uint16_t *d_in_kpe,
    uint32_t n_new,
    int32_t *d_cur_seq,
    uint32_t t_start_val,
    int update_cur_seq,
    uint32_t max_seq,
    uint8_t *d_ckv_q4,
    void *d_ckv_sc,
    uint16_t *d_kpe_cache,
    uint32_t B,
    void *stream_ptr
) {
    if (!d_in_ckv || !d_in_kpe || !d_ckv_q4 || !d_ckv_sc || !d_kpe_cache ||
        B == 0u || max_seq == 0u || n_new == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_mla_q4_spear_append_kernel<<<B, 128u, 0, stream>>>(
        d_in_ckv, d_in_kpe, n_new, d_cur_seq, t_start_val, max_seq,
        d_ckv_q4, (__half *)d_ckv_sc, d_kpe_cache
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (d_cur_seq && update_cur_seq) {
        xeno_ms_inc_cur_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_mla_q4_spear_attend_splitk_f32(
    const float *d_q_nope,
    const float *d_q_pe,
    const uint8_t *d_ckv_q4,
    const void *d_ckv_sc,
    const uint16_t *d_kpe_cache,
    const int32_t *d_active_tokens,
    uint32_t n_active,
    const int32_t *d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t B,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float *d_part_o,
    float *d_part_m,
    float *d_part_l,
    float *d_out,
    void *stream_ptr
) {
    if (!d_q_nope || !d_q_pe || !d_ckv_q4 || !d_ckv_sc || !d_kpe_cache ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || max_seq == 0u || num_splits == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t head_tiles = (Hq + XENO_MS_MLA_GT - 1u) / XENO_MS_MLA_GT;
    dim3 grid(num_splits, head_tiles, B);
    xeno_mla_q4_spear_attend_splitk_kernel<<<grid, 128u, 0, stream>>>(
        d_q_nope, d_q_pe, d_ckv_q4, (const __half *)d_ckv_sc, d_kpe_cache,
        d_active_tokens, n_active, d_cur_seq, seq_len_val, max_seq,
        Hq, num_splits, scale, d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 rgrid(Hq, B);
    xeno_mla_q4_spear_reduce_kernel<<<rgrid, 128u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, num_splits, d_out
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_deltanet_verify_chunk_bf16state(
    const float *d_mixed_qkv,
    float *d_conv_state,
    const float *d_conv_w,
    const float *d_a_in,
    const float *d_b_in,
    const float *d_A_log,
    const float *d_dt_bias,
    const float *d_z_in,
    const float *d_norm_w,
    float norm_eps,
    void *d_rec_state_bf16,
    float *d_out,
    float *d_qkv_act_ws,
    uint32_t B,
    uint32_t K,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dv,
    uint32_t L_conv,
    void *stream_ptr
) {
    if (!d_mixed_qkv || !d_conv_state || !d_conv_w || !d_a_in || !d_b_in ||
        !d_A_log || !d_dt_bias || !d_z_in || !d_norm_w || !d_rec_state_bf16 ||
        !d_out || !d_qkv_act_ws) {
        return -1;
    }
    if (B == 0u || K == 0u || Hk == 0u || Hv == 0u || (Hv % Hk) != 0u ||
        Dv == 0u || Dv > 128u || L_conv == 0u || L_conv > 8u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t D_conv = 2u * Hk * XENO_MS_DN_DK + Hv * Dv;
    dim3 conv_grid((D_conv + 255u) / 256u, B);
    xeno_dn_conv1d_silu_fast_chunk_kernel<<<conv_grid, 256u, 0, stream>>>(
        d_mixed_qkv, d_conv_state, d_conv_w, d_qkv_act_ws, B, K, D_conv, L_conv
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    float inv_sqrt_dk = 1.0f / sqrtf((float)XENO_MS_DN_DK);
    dim3 head_grid(Hv, B);
    xeno_dn_verify_chunk_bf16state_kernel<<<head_grid, 128u, 0, stream>>>(
        d_qkv_act_ws, d_a_in, d_b_in, d_A_log, d_dt_bias, d_z_in,
        d_norm_w, norm_eps, inv_sqrt_dk, (__nv_bfloat16 *)d_rec_state_bf16,
        d_out, K, Hk, Hv, Dv
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_learned_cdf_lookup_u32(
    const uint32_t *d_keys,
    uint32_t n,
    const uint32_t *d_queries,
    uint32_t n_queries,
    uint32_t exact_err,
    int32_t *d_out_idx,
    void *stream_ptr
) {
    if (!d_keys || !d_queries || !d_out_idx || n == 0u || n_queries == 0u) return -1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (n_queries + 255u) / 256u;
    xeno_learned_cdf_lookup_u32_kernel<<<blocks, 256u, 0, stream>>>(
        d_keys, n, d_queries, n_queries, exact_err, d_out_idx
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * 6b. ULTRA-SPEED Opt-In Lossy Kernels (verified_t4_sm75 & verified_gb10_sm121 standalone)
 *     1. Fused RMSNorm + Q4-SPEAR GEMV / QKV / SwiGLU
 *     2. Q2-SPEAR (2.25 bits/w RMS-Lloyd-Max) GEMV / QKV / SwiGLU
 *     3. GQA Q4-SPEAR KV cache (D in {64, 128}, 0.265625x) + O(1) window
 * ========================================================================== */

__device__ __forceinline__ void xeno_ms_compute_inv_rms(
    const __half *__restrict__ d_x,
    uint32_t B,
    uint32_t K,
    float norm_eps,
    float *s_inv_rms,
    float *s_wred
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    for (uint32_t b = 0u; b < B; ++b) {
        const __half *xb = d_x + (size_t)b * (size_t)K;
        float ss = 0.0f;
        for (uint32_t i = tid; i < K; i += 128u) {
            float v = __half2float(xb[i]);
            ss = fmaf(v, v, ss);
        }
        ss = xeno_ms_warp_sum(ss);
        if (lane == 0u) s_wred[wid] = ss;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
            s_inv_rms[b] = rsqrtf(tot / (float)K + norm_eps);
        }
        __syncthreads();
    }
}

extern "C" __global__ void xeno_rmsnorm_q4_spear_gemv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint32_t *__restrict__ d_w_q4,
    const __half   *__restrict__ d_w_scale,
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = m_valid ? (d_w_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = xeno_spear_dequant4_norm_f32((word >> (4 * i)) & 0x0Fu, sc);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial = fmaf(s_x[b][k_off + (uint32_t)i], w[i], partial);
                }
                acc[b] += partial;
            }
        }
        __syncthreads();
    }

    float bias_val = (m_valid && d_bias != nullptr) ? __half2float(d_bias[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            d_y[(size_t)b * (size_t)M + m] = __float2half(sum + bias_val);
        }
    }
}

extern "C" __global__ void xeno_rmsnorm_q4_spear_qkv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint32_t *__restrict__ d_w_qkv_q4,
    const __half   *__restrict__ d_w_qkv_scale,
    const __half   *__restrict__ d_bias_qkv,
    __half         *__restrict__ d_yq,
    __half         *__restrict__ d_yk,
    __half         *__restrict__ d_yv,
    uint32_t B,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K
) {
    uint32_t M_tot = Mq + Mk + Mv;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M_tot);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *w_row = m_valid ? (d_w_qkv_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_qkv_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = xeno_spear_dequant4_norm_f32((word >> (4 * i)) & 0x0Fu, sc);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial = fmaf(s_x[b][k_off + (uint32_t)i], w[i], partial);
                }
                acc[b] += partial;
            }
        }
        __syncthreads();
    }

    float bias_val = (m_valid && d_bias_qkv != nullptr) ? __half2float(d_bias_qkv[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            __half out_h = __float2half(sum + bias_val);
            if (m < Mq) {
                d_yq[(size_t)b * (size_t)Mq + m] = out_h;
            } else if (m < Mq + Mk) {
                d_yk[(size_t)b * (size_t)Mk + (m - Mq)] = out_h;
            } else {
                d_yv[(size_t)b * (size_t)Mv + (m - Mq - Mk)] = out_h;
            }
        }
    }
}

extern "C" __global__ void xeno_rmsnorm_q4_spear_swiglu_gemv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint32_t *__restrict__ d_w_gate_q4,
    const __half   *__restrict__ d_w_gate_scale,
    const uint32_t *__restrict__ d_w_up_q4,
    const __half   *__restrict__ d_w_up_scale,
    __half         *__restrict__ d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint32_t *wg_row = m_valid ? (d_w_gate_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *sg_row = m_valid ? (d_w_gate_scale + (size_t)m * (size_t)n_groups) : nullptr;
    const uint32_t *wu_row = m_valid ? (d_w_up_q4 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *su_row = m_valid ? (d_w_up_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float g_acc[XENO_MS_MAX_B];
    float u_acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) {
        g_acc[b] = 0.0f;
        u_acc[b] = 0.0f;
    }

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t wg_word = wg_row[k_idx >> 3];
            uint32_t wu_word = wu_row[k_idx >> 3];
            float scg = __half2float(sg_row[k_idx >> 6]);
            float scu = __half2float(su_row[k_idx >> 6]);
            float wg[8], wu[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wg[i] = xeno_spear_dequant4_norm_f32((wg_word >> (4 * i)) & 0x0Fu, scg);
                wu[i] = xeno_spear_dequant4_norm_f32((wu_word >> (4 * i)) & 0x0Fu, scu);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float xv = s_x[b][k_off + (uint32_t)i];
                    pg = fmaf(xv, wg[i], pg);
                    pu = fmaf(xv, wu[i], pu);
                }
                g_acc[b] += pg;
                u_acc[b] += pu;
            }
        }
        __syncthreads();
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float gsum = xeno_ms_warp_sum(g_acc[b]);
        float usum = xeno_ms_warp_sum(u_acc[b]);
        if (m_valid && lane == 0u) {
            float act = fast_act
                ? xeno_spear_silu_alg_fast_f32(gsum)
                : __fdividef(gsum, 1.0f + __expf(-gsum));
            d_y[(size_t)b * (size_t)M + m] = __float2half(act * usum);
        }
    }
}

extern "C" __global__ void xeno_q2_spear_gemv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint16_t *__restrict__ d_w_q2,        /* [M, K/8] (8x2-bit/word) */
    const __half   *__restrict__ d_w_rms_scale, /* [M, K/64] */
    const __half   *__restrict__ d_bias,
    __half         *__restrict__ d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *w_row = m_valid ? (d_w_q2 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_rms_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = (uint32_t)w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = xeno_spear_dequant2_rms_f32((word >> (2 * i)) & 3u, sc);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial = fmaf(s_x[b][k_off + (uint32_t)i], w[i], partial);
                }
                acc[b] += partial;
            }
        }
        __syncthreads();
    }

    float bias_val = (m_valid && d_bias != nullptr) ? __half2float(d_bias[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            d_y[(size_t)b * (size_t)M + m] = __float2half(sum + bias_val);
        }
    }
}

extern "C" __global__ void xeno_rmsnorm_q2_spear_qkv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint16_t *__restrict__ d_w_qkv_q2,
    const __half   *__restrict__ d_w_qkv_rms_scale,
    const __half   *__restrict__ d_bias_qkv,
    __half         *__restrict__ d_yq,
    __half         *__restrict__ d_yk,
    __half         *__restrict__ d_yv,
    uint32_t B,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K
) {
    uint32_t M_tot = Mq + Mk + Mv;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M_tot);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *w_row = m_valid ? (d_w_qkv_q2 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *s_row = m_valid ? (d_w_qkv_rms_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) acc[b] = 0.0f;

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t word = (uint32_t)w_row[k_idx >> 3];
            float sc = __half2float(s_row[k_idx >> 6]);
            float w[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] = xeno_spear_dequant2_rms_f32((word >> (2 * i)) & 3u, sc);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial = fmaf(s_x[b][k_off + (uint32_t)i], w[i], partial);
                }
                acc[b] += partial;
            }
        }
        __syncthreads();
    }

    float bias_val = (m_valid && d_bias_qkv != nullptr) ? __half2float(d_bias_qkv[m]) : 0.0f;
    for (uint32_t b = 0u; b < B; ++b) {
        float sum = xeno_ms_warp_sum(acc[b]);
        if (m_valid && lane == 0u) {
            __half out_h = __float2half(sum + bias_val);
            if (m < Mq) {
                d_yq[(size_t)b * (size_t)Mq + m] = out_h;
            } else if (m < Mq + Mk) {
                d_yk[(size_t)b * (size_t)Mk + (m - Mq)] = out_h;
            } else {
                d_yv[(size_t)b * (size_t)Mv + (m - Mq - Mk)] = out_h;
            }
        }
    }
}

extern "C" __global__ void xeno_rmsnorm_q2_spear_swiglu_gemv_f16_kernel(
    const __half   *__restrict__ d_x,
    const __half   *__restrict__ d_norm_w,
    float norm_eps,
    const uint16_t *__restrict__ d_w_gate_q2,
    const __half   *__restrict__ d_w_gate_rms_scale,
    const uint16_t *__restrict__ d_w_up_q2,
    const __half   *__restrict__ d_w_up_rms_scale,
    __half         *__restrict__ d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act
) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    int m_valid = (m < M);

    uint32_t words_per_row = K >> 3;
    uint32_t n_groups = K >> 6;
    const uint16_t *wg_row = m_valid ? (d_w_gate_q2 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *sg_row = m_valid ? (d_w_gate_rms_scale + (size_t)m * (size_t)n_groups) : nullptr;
    const uint16_t *wu_row = m_valid ? (d_w_up_q2 + (size_t)m * (size_t)words_per_row) : nullptr;
    const __half   *su_row = m_valid ? (d_w_up_rms_scale + (size_t)m * (size_t)n_groups) : nullptr;

    __shared__ float s_x[XENO_MS_MAX_B][XENO_MS_TILE_K];
    __shared__ float s_inv_rms[XENO_MS_MAX_B];
    __shared__ float s_wred[4];

    if (d_norm_w != nullptr) {
        xeno_ms_compute_inv_rms(d_x, B, K, norm_eps, s_inv_rms, s_wred);
    }

    float g_acc[XENO_MS_MAX_B];
    float u_acc[XENO_MS_MAX_B];
    #pragma unroll
    for (uint32_t b = 0u; b < XENO_MS_MAX_B; ++b) {
        g_acc[b] = 0.0f;
        u_acc[b] = 0.0f;
    }

    uint32_t k_off = lane * 8u;
    for (uint32_t k0 = 0u; k0 < K; k0 += XENO_MS_TILE_K) {
        uint32_t tile_len = (k0 + XENO_MS_TILE_K <= K) ? XENO_MS_TILE_K : (K - k0);
        for (uint32_t b = 0u; b < B; ++b) {
            const __half *xb = d_x + (size_t)b * (size_t)K + k0;
            float ir = (d_norm_w != nullptr) ? s_inv_rms[b] : 1.0f;
            for (uint32_t i = tid; i < tile_len; i += 128u) {
                float xv = __half2float(xb[i]);
                if (d_norm_w != nullptr) xv *= ir * __half2float(d_norm_w[k0 + i]);
                s_x[b][i] = xv;
            }
        }
        __syncthreads();

        if (m_valid && k_off < tile_len) {
            uint32_t k_idx = k0 + k_off;
            uint32_t wg_word = (uint32_t)wg_row[k_idx >> 3];
            uint32_t wu_word = (uint32_t)wu_row[k_idx >> 3];
            float scg = __half2float(sg_row[k_idx >> 6]);
            float scu = __half2float(su_row[k_idx >> 6]);
            float wg[8], wu[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wg[i] = xeno_spear_dequant2_rms_f32((wg_word >> (2 * i)) & 3u, scg);
                wu[i] = xeno_spear_dequant2_rms_f32((wu_word >> (2 * i)) & 3u, scu);
            }
            for (uint32_t b = 0u; b < B; ++b) {
                float pg = 0.0f, pu = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float xv = s_x[b][k_off + (uint32_t)i];
                    pg = fmaf(xv, wg[i], pg);
                    pu = fmaf(xv, wu[i], pu);
                }
                g_acc[b] += pg;
                u_acc[b] += pu;
            }
        }
        __syncthreads();
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float gsum = xeno_ms_warp_sum(g_acc[b]);
        float usum = xeno_ms_warp_sum(u_acc[b]);
        if (m_valid && lane == 0u) {
            float act = fast_act
                ? xeno_spear_silu_alg_fast_f32(gsum)
                : __fdividef(gsum, 1.0f + __expf(-gsum));
            d_y[(size_t)b * (size_t)M + m] = __float2half(act * usum);
        }
    }
}

extern "C" __global__ void xeno_gqa_q4_spear_append_kernel(
    const __half  *__restrict__ d_in_k,    /* [B, Hkv, n_new, D] */
    const __half  *__restrict__ d_in_v,    /* [B, Hkv, n_new, D] */
    uint32_t n_new,
    const int32_t *__restrict__ d_cur_seq,
    uint32_t t_start_val,
    uint32_t max_seq,
    uint8_t       *__restrict__ d_k_q4,    /* [B, Hkv, max_seq, D/2] */
    __half        *__restrict__ d_k_sc,    /* [B, Hkv, max_seq, D/64] */
    uint8_t       *__restrict__ d_v_q4,
    __half        *__restrict__ d_v_sc,
    uint32_t Hkv,
    uint32_t D
) {
    uint32_t nt = blockIdx.x;
    uint32_t hkv = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t lane = threadIdx.x;

    int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
    uint32_t t = ((cur < 0) ? 0u : (uint32_t)cur) + nt;
    if (t >= max_seq) return;

    size_t bh = (size_t)b * (size_t)Hkv + (size_t)hkv;
    size_t in_base = (bh * (size_t)n_new + (size_t)nt) * (size_t)D;
    size_t dst_tok = bh * (size_t)max_seq + (size_t)t;

    if (D == 64u) {
        uint32_t d0 = lane * 2u;
        float k0 = __half2float(d_in_k[in_base + d0]);
        float k1 = __half2float(d_in_k[in_base + d0 + 1u]);
        float v0 = __half2float(d_in_v[in_base + d0]);
        float v1 = __half2float(d_in_v[in_base + d0 + 1u]);

        float kamax = fmaxf(fabsf(k0), fabsf(k1));
        float vamax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, off));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, off));
        }
        float kinv = (kamax > 1.0e-12f) ? (1.0f / kamax) : 0.0f;
        float vinv = (vamax > 1.0e-12f) ? (1.0f / vamax) : 0.0f;
        uint8_t kq0 = xeno_spear_quant4_norm_u8(k0, kinv);
        uint8_t kq1 = xeno_spear_quant4_norm_u8(k1, kinv);
        uint8_t vq0 = xeno_spear_quant4_norm_u8(v0, vinv);
        uint8_t vq1 = xeno_spear_quant4_norm_u8(v1, vinv);
        d_k_q4[dst_tok * 32u + lane] = (uint8_t)((kq0 & 0x0Fu) | ((kq1 & 0x0Fu) << 4));
        d_v_q4[dst_tok * 32u + lane] = (uint8_t)((vq0 & 0x0Fu) | ((vq1 & 0x0Fu) << 4));
        if (lane == 0u) {
            d_k_sc[dst_tok] = __float2half(kamax);
            d_v_sc[dst_tok] = __float2half(vamax);
        }
    } else {
        /* D == 128: half-warp (16 threads) = 1 exact 64-dim group */
        uint32_t d0 = lane * 4u;
        uint32_t grp = lane >> 4;
        float k0 = __half2float(d_in_k[in_base + d0]);
        float k1 = __half2float(d_in_k[in_base + d0 + 1u]);
        float k2 = __half2float(d_in_k[in_base + d0 + 2u]);
        float k3 = __half2float(d_in_k[in_base + d0 + 3u]);
        float v0 = __half2float(d_in_v[in_base + d0]);
        float v1 = __half2float(d_in_v[in_base + d0 + 1u]);
        float v2 = __half2float(d_in_v[in_base + d0 + 2u]);
        float v3 = __half2float(d_in_v[in_base + d0 + 3u]);

        float kamax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        float vamax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, off));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, off));
        }
        float kinv = (kamax > 1.0e-12f) ? (1.0f / kamax) : 0.0f;
        float vinv = (vamax > 1.0e-12f) ? (1.0f / vamax) : 0.0f;
        uint16_t kp = (uint16_t)(
            (xeno_spear_quant4_norm_u8(k0, kinv) & 0x0Fu) |
            ((xeno_spear_quant4_norm_u8(k1, kinv) & 0x0Fu) << 4) |
            ((xeno_spear_quant4_norm_u8(k2, kinv) & 0x0Fu) << 8) |
            ((xeno_spear_quant4_norm_u8(k3, kinv) & 0x0Fu) << 12));
        uint16_t vp = (uint16_t)(
            (xeno_spear_quant4_norm_u8(v0, vinv) & 0x0Fu) |
            ((xeno_spear_quant4_norm_u8(v1, vinv) & 0x0Fu) << 4) |
            ((xeno_spear_quant4_norm_u8(v2, vinv) & 0x0Fu) << 8) |
            ((xeno_spear_quant4_norm_u8(v3, vinv) & 0x0Fu) << 12));
        ((uint16_t *)(d_k_q4 + dst_tok * 64u))[lane] = kp;
        ((uint16_t *)(d_v_q4 + dst_tok * 64u))[lane] = vp;
        if ((lane & 15u) == 0u) {
            d_k_sc[dst_tok * 2u + grp] = __float2half(kamax);
            d_v_sc[dst_tok * 2u + grp] = __float2half(vamax);
        }
    }
}

extern "C" __global__ void xeno_gqa_q4_spear_attend_splitk_kernel(
    const __half  *__restrict__ d_q,             /* [B, Hq, D] */
    const uint8_t *__restrict__ d_k_q4,          /* [B, Hkv, max_seq, D/2] */
    const __half  *__restrict__ d_k_sc,          /* [B, Hkv, max_seq, D/64] */
    const uint8_t *__restrict__ d_v_q4,
    const __half  *__restrict__ d_v_sc,
    const int32_t *__restrict__ d_active_tokens, /* optional [B, n_active] */
    uint32_t n_active,
    uint32_t window_sink,
    uint32_t window_recent,
    const int32_t *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t D,
    uint32_t num_splits,
    float scale,
    float         *__restrict__ d_part_o,        /* [B, Hq, num_splits, D] */
    float         *__restrict__ d_part_m,        /* [B, Hq, num_splits] */
    float         *__restrict__ d_part_l         /* [B, Hq, num_splits] */
) {
    uint32_t split_id = blockIdx.x;
    uint32_t hq = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t lane = threadIdx.x;

    uint32_t q_per_kv = Hq / Hkv;
    uint32_t hkv = hq / q_per_kv;

    int32_t sl_raw = d_cur_seq ? d_cur_seq[0] : (int32_t)seq_len_val;
    uint32_t seq_len = (sl_raw < 0) ? 0u : (uint32_t)sl_raw;
    if (seq_len > max_seq) seq_len = max_seq;

    int use_active = (d_active_tokens != nullptr && n_active > 0u);
    int use_window = (!use_active && window_recent > 0u && seq_len > window_sink + window_recent);
    uint32_t n_tok = use_active ? n_active : (use_window ? (window_sink + window_recent) : seq_len);

    uint32_t per = (n_tok + num_splits - 1u) / num_splits;
    uint32_t i0 = split_id * per;
    uint32_t i1 = i0 + per;
    if (i1 > n_tok) i1 = n_tok;

    size_t bh = (size_t)b * (size_t)Hkv + (size_t)hkv;
    size_t bq = (size_t)b * (size_t)Hq + (size_t)hq;
    size_t pm_idx = (bq * (size_t)num_splits) + (size_t)split_id;
    size_t po_base = pm_idx * (size_t)D;

    if (i0 >= i1) {
        if (lane == 0u) {
            d_part_m[pm_idx] = -1.0e30f;
            d_part_l[pm_idx] = 0.0f;
        }
        return;
    }

    const uint8_t *kq_b = d_k_q4 + bh * (size_t)max_seq * (size_t)(D >> 1);
    const __half  *ks_b = d_k_sc + bh * (size_t)max_seq * (size_t)(D >> 6);
    const uint8_t *vq_b = d_v_q4 + bh * (size_t)max_seq * (size_t)(D >> 1);
    const __half  *vs_b = d_v_sc + bh * (size_t)max_seq * (size_t)(D >> 6);
    const int32_t *act_b = use_active ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float q4_lut = xeno_ms_q4_lut_init(lane);

    if (D == 64u) {
        uint32_t d0 = lane * 2u;
        float q0 = __half2float(d_q[bq * 64u + d0]);
        float q1 = __half2float(d_q[bq * 64u + d0 + 1u]);
        float a0 = 0.0f, a1 = 0.0f;

        for (uint32_t idx = i0; idx < i1; ++idx) {
            int32_t t_i;
            if (use_active) t_i = act_b[idx];
            else if (use_window) t_i = (idx < window_sink) ? (int32_t)idx : (int32_t)(seq_len - window_recent + (idx - window_sink));
            else t_i = (int32_t)idx;
            if (t_i < 0 || (uint32_t)t_i >= seq_len) continue;
            uint32_t t = (uint32_t)t_i;

            uint32_t kp = (uint32_t)__ldg(kq_b + (size_t)t * 32u + lane);
            float ksc = __half2float(__ldg(ks_b + t));
            float kl0 = __shfl_sync(0xFFFFFFFFu, q4_lut, (int)(kp & 0x0Fu));
            float kl1 = __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((kp >> 4) & 0x0Fu));
            float dot = ksc * fmaf(q0, kl0, q1 * kl1);
            dot = xeno_ms_warp_sum(dot) * scale;
            dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float m_new = fmaxf(m_run, dot);
            float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            m_run = m_new;

            uint32_t vp = (uint32_t)__ldg(vq_b + (size_t)t * 32u + lane);
            float pvsc = p * __half2float(__ldg(vs_b + t));
            float vl0 = __shfl_sync(0xFFFFFFFFu, q4_lut, (int)(vp & 0x0Fu));
            float vl1 = __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((vp >> 4) & 0x0Fu));
            a0 = fmaf(pvsc, vl0, a0 * alpha);
            a1 = fmaf(pvsc, vl1, a1 * alpha);
        }
        d_part_o[po_base + d0] = a0;
        d_part_o[po_base + d0 + 1u] = a1;
    } else {
        uint32_t d0 = lane * 4u;
        uint32_t grp = lane >> 4;
        float q0 = __half2float(d_q[bq * 128u + d0]);
        float q1 = __half2float(d_q[bq * 128u + d0 + 1u]);
        float q2 = __half2float(d_q[bq * 128u + d0 + 2u]);
        float q3 = __half2float(d_q[bq * 128u + d0 + 3u]);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint32_t idx = i0; idx < i1; ++idx) {
            int32_t t_i;
            if (use_active) t_i = act_b[idx];
            else if (use_window) t_i = (idx < window_sink) ? (int32_t)idx : (int32_t)(seq_len - window_recent + (idx - window_sink));
            else t_i = (int32_t)idx;
            if (t_i < 0 || (uint32_t)t_i >= seq_len) continue;
            uint32_t t = (uint32_t)t_i;

            uint32_t kp = (uint32_t)__ldg(((const uint16_t *)(kq_b + (size_t)t * 64u)) + lane);
            float ksc = __half2float(__ldg(ks_b + (size_t)t * 2u + grp));
            float dot = q0 * __shfl_sync(0xFFFFFFFFu, q4_lut, (int)(kp & 0x0Fu));
            dot = fmaf(q1, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((kp >> 4) & 0x0Fu)), dot);
            dot = fmaf(q2, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((kp >> 8) & 0x0Fu)), dot);
            dot = fmaf(q3, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((kp >> 12) & 0x0Fu)), dot);
            dot = xeno_ms_warp_sum(ksc * dot) * scale;
            dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float m_new = fmaxf(m_run, dot);
            float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            m_run = m_new;

            uint32_t vp = (uint32_t)__ldg(((const uint16_t *)(vq_b + (size_t)t * 64u)) + lane);
            float pvsc = p * __half2float(__ldg(vs_b + (size_t)t * 2u + grp));
            a0 = fmaf(pvsc, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)(vp & 0x0Fu)), a0 * alpha);
            a1 = fmaf(pvsc, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((vp >> 4) & 0x0Fu)), a1 * alpha);
            a2 = fmaf(pvsc, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((vp >> 8) & 0x0Fu)), a2 * alpha);
            a3 = fmaf(pvsc, __shfl_sync(0xFFFFFFFFu, q4_lut, (int)((vp >> 12) & 0x0Fu)), a3 * alpha);
        }
        d_part_o[po_base + d0] = a0;
        d_part_o[po_base + d0 + 1u] = a1;
        d_part_o[po_base + d0 + 2u] = a2;
        d_part_o[po_base + d0 + 3u] = a3;
    }

    if (lane == 0u) {
        d_part_m[pm_idx] = m_run;
        d_part_l[pm_idx] = l_run;
    }
}

extern "C" __global__ void xeno_gqa_q4_spear_reduce_kernel(
    const float *__restrict__ d_part_o,
    const float *__restrict__ d_part_m,
    const float *__restrict__ d_part_l,
    uint32_t Hq,
    uint32_t D,
    uint32_t num_splits,
    __half      *__restrict__ d_out
) {
    uint32_t hq = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;

    size_t bq = (size_t)b * (size_t)Hq + (size_t)hq;
    size_t pm_base = bq * (size_t)num_splits;

    float m_max = -1.0e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = d_part_l[pm_base + s];
        if (ls > 0.0f) m_max = fmaxf(m_max, d_part_m[pm_base + s]);
    }
    float l_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = d_part_l[pm_base + s];
        if (ls > 0.0f) l_tot += ls * __expf(d_part_m[pm_base + s] - m_max);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    uint32_t per_lane = D >> 5; /* 2 for D=64, 4 for D=128 */
    for (uint32_t i = 0u; i < per_lane; ++i) {
        uint32_t d = lane * per_lane + i;
        float acc = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            float ls = d_part_l[pm_base + s];
            if (ls > 0.0f) {
                float w = __expf(d_part_m[pm_base + s] - m_max);
                acc = fmaf(w, d_part_o[(pm_base + s) * (size_t)D + d], acc);
            }
        }
        d_out[bq * (size_t)D + d] = __float2half(acc * inv_l);
    }
}

extern "C" int xeno_cuda_rmsnorm_q4_spear_gemv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint32_t *d_w_q4,
    const void *d_w_scale,
    const void *d_bias,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_q4 || !d_w_scale || !d_y ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q4_spear_gemv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q4, (const __half *)d_w_scale,
            (const __half *)d_bias, (__half *)d_y, M, K, 0
        );
    } else {
        xeno_rmsnorm_q4_spear_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_q4, (const __half *)d_w_scale, (const __half *)d_bias,
            (__half *)d_y, B, M, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rmsnorm_q4_spear_qkv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint32_t *d_w_qkv_q4,
    const void *d_w_qkv_scale,
    const void *d_bias_qkv,
    void *d_yq,
    void *d_yk,
    void *d_yv,
    uint32_t B,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_qkv_q4 || !d_w_qkv_scale || !d_yq || !d_yk || !d_yv ||
        B == 0u || B > XENO_MS_MAX_B || Mq == 0u || Mk == 0u || Mv == 0u ||
        K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (Mq + Mk + Mv + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q4_spear_qkv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_qkv_q4, (const __half *)d_w_qkv_scale,
            (const __half *)d_bias_qkv, (__half *)d_yq, (__half *)d_yk, (__half *)d_yv,
            Mq, Mk, Mv, K
        );
    } else {
        xeno_rmsnorm_q4_spear_qkv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_qkv_q4, (const __half *)d_w_qkv_scale, (const __half *)d_bias_qkv,
            (__half *)d_yq, (__half *)d_yk, (__half *)d_yv, B, Mq, Mk, Mv, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rmsnorm_q4_spear_swiglu_gemv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint32_t *d_w_gate_q4,
    const void *d_w_gate_scale,
    const uint32_t *d_w_up_q4,
    const void *d_w_up_scale,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act,
    void *stream_ptr
) {
    if (!d_x || !d_w_gate_q4 || !d_w_gate_scale || !d_w_up_q4 || !d_w_up_scale || !d_y ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q4_spear_swiglu_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_gate_q4, (const __half *)d_w_gate_scale,
            d_w_up_q4, (const __half *)d_w_up_scale, (__half *)d_y,
            M, K, fast_act
        );
    } else {
        xeno_rmsnorm_q4_spear_swiglu_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_gate_q4, (const __half *)d_w_gate_scale,
            d_w_up_q4, (const __half *)d_w_up_scale, (__half *)d_y,
            B, M, K, fast_act
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_q2_spear_gemv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint16_t *d_w_q2,
    const void *d_w_rms_scale,
    const void *d_bias,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_q2 || !d_w_rms_scale || !d_y ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q2_spear_gemv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q2, (const __half *)d_w_rms_scale,
            (const __half *)d_bias, (__half *)d_y, M, K, 0
        );
    } else {
        xeno_q2_spear_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_q2, (const __half *)d_w_rms_scale, (const __half *)d_bias,
            (__half *)d_y, B, M, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rmsnorm_q2_spear_qkv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint16_t *d_w_qkv_q2,
    const void *d_w_qkv_rms_scale,
    const void *d_bias_qkv,
    void *d_yq,
    void *d_yk,
    void *d_yv,
    uint32_t B,
    uint32_t Mq,
    uint32_t Mk,
    uint32_t Mv,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_qkv_q2 || !d_w_qkv_rms_scale || !d_yq || !d_yk || !d_yv ||
        B == 0u || B > XENO_MS_MAX_B || Mq == 0u || Mk == 0u || Mv == 0u ||
        K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (Mq + Mk + Mv + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q2_spear_qkv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_qkv_q2, (const __half *)d_w_qkv_rms_scale,
            (const __half *)d_bias_qkv, (__half *)d_yq, (__half *)d_yk, (__half *)d_yv,
            Mq, Mk, Mv, K
        );
    } else {
        xeno_rmsnorm_q2_spear_qkv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_qkv_q2, (const __half *)d_w_qkv_rms_scale, (const __half *)d_bias_qkv,
            (__half *)d_yq, (__half *)d_yk, (__half *)d_yv, B, Mq, Mk, Mv, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rmsnorm_q2_spear_swiglu_gemv_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    const uint16_t *d_w_gate_q2,
    const void *d_w_gate_rms_scale,
    const uint16_t *d_w_up_q2,
    const void *d_w_up_rms_scale,
    void *d_y,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    int fast_act,
    void *stream_ptr
) {
    if (!d_x || !d_w_gate_q2 || !d_w_gate_rms_scale || !d_w_up_q2 || !d_w_up_rms_scale || !d_y ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u && !d_norm_w) {
        xeno_q2_spear_swiglu_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_gate_q2, (const __half *)d_w_gate_rms_scale,
            d_w_up_q2, (const __half *)d_w_up_rms_scale, (__half *)d_y,
            M, K, fast_act
        );
    } else {
        xeno_rmsnorm_q2_spear_swiglu_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, (const __half *)d_norm_w, norm_eps,
            d_w_gate_q2, (const __half *)d_w_gate_rms_scale,
            d_w_up_q2, (const __half *)d_w_up_rms_scale, (__half *)d_y,
            B, M, K, fast_act
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rmsnorm_f16(
    const void *d_x,
    const void *d_norm_w,
    float norm_eps,
    void *d_y,
    uint32_t B,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_norm_w || !d_y || B == 0u || B > XENO_MS_MAX_B || K == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_rmsnorm_f16_kernel<<<B, 128u, 0, stream>>>(
        (const __half *)d_x, (const __half *)d_norm_w, norm_eps, (__half *)d_y, K
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_rope_qk_f16(
    void *d_q,
    void *d_k,
    const void *d_cos,
    const void *d_sin,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t D,
    void *stream_ptr
) {
    if (!d_q || !d_k || !d_cos || !d_sin || B == 0u || Hq == 0u || Hkv == 0u ||
        (D != 64u && D != 128u)) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(Hq + Hkv, B);
    xeno_rope_qk_f16_kernel<<<grid, D >> 1, 0, stream>>>(
        (__half *)d_q, (__half *)d_k, (const __half *)d_cos, (const __half *)d_sin,
        Hq, Hkv, D
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_q4_spear_gemv_res_f16(
    const void *d_x,
    const uint32_t *d_w_q4,
    const void *d_w_scale,
    const void *d_bias,
    void *d_y_io,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_q4 || !d_w_scale || !d_y_io ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u) {
        xeno_q4_spear_gemv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q4, (const __half *)d_w_scale,
            (const __half *)d_bias, (__half *)d_y_io, M, K, 1
        );
    } else {
        xeno_q4_spear_gemv_res_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q4, (const __half *)d_w_scale,
            (const __half *)d_bias, (__half *)d_y_io, B, M, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_q2_spear_gemv_res_f16(
    const void *d_x,
    const uint16_t *d_w_q2,
    const void *d_w_rms_scale,
    const void *d_bias,
    void *d_y_io,
    uint32_t B,
    uint32_t M,
    uint32_t K,
    void *stream_ptr
) {
    if (!d_x || !d_w_q2 || !d_w_rms_scale || !d_y_io ||
        B == 0u || B > XENO_MS_MAX_B || M == 0u || K == 0u || (K & 63u) != 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t blocks = (M + 3u) / 4u;
    if (B == 1u) {
        xeno_q2_spear_gemv_b1_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q2, (const __half *)d_w_rms_scale,
            (const __half *)d_bias, (__half *)d_y_io, M, K, 1
        );
    } else {
        xeno_q2_spear_gemv_res_f16_kernel<<<blocks, 128u, 0, stream>>>(
            (const __half *)d_x, d_w_q2, (const __half *)d_w_rms_scale,
            (const __half *)d_bias, (__half *)d_y_io, B, M, K
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_gqa_q4_spear_append(
    const void *d_in_k,
    const void *d_in_v,
    uint32_t n_new,
    int32_t *d_cur_seq,
    uint32_t t_start_val,
    int advance_cur_seq,
    uint32_t max_seq,
    uint8_t *d_k_q4,
    void *d_k_sc,
    uint8_t *d_v_q4,
    void *d_v_sc,
    uint32_t B,
    uint32_t Hkv,
    uint32_t D,
    void *stream_ptr
) {
    if (!d_in_k || !d_in_v || !d_k_q4 || !d_k_sc || !d_v_q4 || !d_v_sc ||
        B == 0u || Hkv == 0u || n_new == 0u || max_seq == 0u ||
        (D != 64u && D != 128u)) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(n_new, Hkv, B);
    xeno_gqa_q4_spear_append_kernel<<<grid, 32u, 0, stream>>>(
        (const __half *)d_in_k, (const __half *)d_in_v, n_new,
        d_cur_seq, t_start_val, max_seq,
        d_k_q4, (__half *)d_k_sc, d_v_q4, (__half *)d_v_sc, Hkv, D
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (d_cur_seq && advance_cur_seq) {
        xeno_ms_inc_cur_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_gqa_q4_spear_attend_splitk_f16(
    const void *d_q,
    const uint8_t *d_k_q4,
    const void *d_k_sc,
    const uint8_t *d_v_q4,
    const void *d_v_sc,
    const int32_t *d_active_tokens,
    uint32_t n_active,
    uint32_t window_sink,
    uint32_t window_recent,
    const int32_t *d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t D,
    uint32_t num_splits,
    float scale,
    float *d_part_o,
    float *d_part_m,
    float *d_part_l,
    void *d_out,
    void *stream_ptr
) {
    if (!d_q || !d_k_q4 || !d_k_sc || !d_v_q4 || !d_v_sc ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || Hkv == 0u || (Hq % Hkv) != 0u ||
        max_seq == 0u || num_splits == 0u || (D != 64u && D != 128u)) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(num_splits, Hq, B);
    xeno_gqa_q4_spear_attend_splitk_kernel<<<grid, 32u, 0, stream>>>(
        (const __half *)d_q, d_k_q4, (const __half *)d_k_sc,
        d_v_q4, (const __half *)d_v_sc, d_active_tokens, n_active,
        window_sink, window_recent, d_cur_seq, seq_len_val, max_seq,
        Hq, Hkv, D, num_splits, scale, d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 rgrid(Hq, B);
    xeno_gqa_q4_spear_reduce_kernel<<<rgrid, 32u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, D, num_splits, (__half *)d_out
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * 7. Standalone Benchmark Harness (-DXENO_MAXSPEED_CUDA_MAIN)
 * ========================================================================== */

#ifdef XENO_MAXSPEED_CUDA_MAIN

#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "xeno_deltanet.h"

#define MS_CHECK(expr) do {                                                    \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                       \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__);          \
        return 1;                                                              \
    }                                                                          \
} while (0)

__global__ void ref_fp16_gemv_kernel(
    const __half *__restrict__ d_x,
    const __half *__restrict__ d_w,
    __half *__restrict__ d_y,
    uint32_t B, uint32_t M, uint32_t K
) {
    uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    uint32_t m = blockIdx.x * 4u + wid;
    if (m >= M) return;
    const __half *wr = d_w + (size_t)m * K;
    float acc[XENO_MS_MAX_B] = {0};
    for (uint32_t k = lane; k < K; k += 32u) {
        float wv = __half2float(wr[k]);
        for (uint32_t b = 0u; b < B; ++b) acc[b] = fmaf(__half2float(d_x[(size_t)b * K + k]), wv, acc[b]);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        float s = xeno_ms_warp_sum(acc[b]);
        if (lane == 0u) d_y[(size_t)b * M + m] = __float2half(s);
    }
}

__global__ void ref_bsearch_u32_kernel(
    const uint32_t *__restrict__ d_keys, uint32_t n,
    const uint32_t *__restrict__ d_queries, uint32_t n_queries,
    int32_t *__restrict__ d_out_idx
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;
    uint32_t target = d_queries[i];
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (d_keys[mid] < target) lo = mid + 1u;
        else hi = mid;
    }
    d_out_idx[i] = (lo < n && d_keys[lo] == target) ? (int32_t)lo : -1;
}

static uint64_t ms_rng = 0xA24BAED4963EE407ULL;
static float ms_randn(float std) {
    auto nx = []() {
        uint64_t z = (ms_rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    float u1 = ((float)(nx() & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
    float u2 = (float)(nx() & 0xFFFFFFu) / (float)0x1000000u;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * std;
}

static double cosine_sim_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    double d = sqrt(na * nb);
    return (d > 0.0) ? (dot / d) : 0.0;
}

static void quant_pack_matrix(
    const std::vector<float> &w, uint32_t M, uint32_t K,
    std::vector<uint32_t> &q4, std::vector<__half> &sc
) {
    float lv[16], thr[15];
    for (uint32_t k = 0u; k < 16u; ++k) lv[k] = xeno_spear_dequant4_norm_f32(k, 1.0f);
    for (uint32_t k = 0u; k < 15u; ++k) thr[k] = 0.5f * (lv[k] + lv[k + 1u]);

    uint32_t words = K >> 3, groups = K >> 6;
    q4.assign((size_t)M * words, 0u);
    sc.resize((size_t)M * groups);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t g = 0u; g < groups; ++g) {
            const float *src = w.data() + (size_t)m * K + g * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) amax = fmaxf(amax, fabsf(src[i]));
            sc[(size_t)m * groups + g] = __float2half(amax);
            float inv = (amax > 1e-12f) ? (1.0f / amax) : 0.0f;
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint32_t word = 0u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    float v = src[wi * 8u + ni] * inv;
                    uint32_t q = 0u;
                    if (v >= thr[7]) q += 8u;
                    if (v >= thr[(q == 0u) ? 3 : 11]) q += 4u;
                    if (v >= thr[q + 1u]) q += 2u;
                    if (q < 15u && v >= thr[q]) q += 1u;
                    word |= (q & 0x0Fu) << (4u * ni);
                }
                q4[(size_t)m * words + g * 8u + wi] = word;
            }
        }
    }
}

static void quant_pack_q2_matrix(
    const std::vector<float> &w, uint32_t M, uint32_t K,
    std::vector<uint16_t> &q2, std::vector<__half> &sc
) {
    uint32_t words = K >> 3, groups = K >> 6;
    q2.assign((size_t)M * words, 0u);
    sc.resize((size_t)M * groups);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t g = 0u; g < groups; ++g) {
            const float *src = w.data() + (size_t)m * K + g * 64u;
            float ss = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) ss = fmaf(src[i], src[i], ss);
            float rms = sqrtf(ss * (1.0f / 64.0f) + 1e-12f);
            sc[(size_t)m * groups + g] = __float2half(rms);
            float inv = 1.0f / rms;
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint16_t word = 0u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    uint8_t q = xeno_spear_quant2_rms_u8(src[wi * 8u + ni], inv);
                    word |= (uint16_t)(((uint16_t)q) << (2u * ni));
                }
                q2[(size_t)m * words + g * 8u + wi] = word;
            }
        }
    }
}

int main(void) {
    cudaDeviceProp prop;
    MS_CHECK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t stream = nullptr;
    MS_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    MS_CHECK(cudaEventCreate(&ev0));
    MS_CHECK(cudaEventCreate(&ev1));

    printf("{\n  \"status\": \"measured\",\n  \"device\": \"%s\",\n  \"compute_cap\": \"%d.%d\",\n",
           prop.name, prop.major, prop.minor);

    /* 1. Q4-SPEAR GEMV & Fused SwiGLU */
    printf("  \"q4_spear_gemv\": [\n");
    struct Gcfg { uint32_t M, K, B; int swiglu; };
    Gcfg gcfgs[3] = {{4096u, 4096u, 1u, 0}, {4096u, 4096u, 8u, 0}, {4864u, 896u, 1u, 1}};
    for (int ci = 0; ci < 3; ++ci) {
        uint32_t M = gcfgs[ci].M, K = gcfgs[ci].K, B = gcfgs[ci].B;
        std::vector<float> h_x((size_t)B * K), h_w1((size_t)M * K), h_w2((size_t)M * K);
        for (auto &v : h_x) v = ms_randn(0.5f);
        for (auto &v : h_w1) v = ms_randn(0.05f);
        for (auto &v : h_w2) v = ms_randn(0.05f);
        std::vector<__half> hx_h(h_x.size()), hw1_h(h_w1.size()), hw2_h(h_w2.size());
        for (size_t i = 0; i < h_x.size(); ++i) hx_h[i] = __float2half(h_x[i]);
        for (size_t i = 0; i < h_w1.size(); ++i) hw1_h[i] = __float2half(h_w1[i]);
        for (size_t i = 0; i < h_w2.size(); ++i) hw2_h[i] = __float2half(h_w2[i]);
        std::vector<uint32_t> q1, q2; std::vector<__half> s1, s2;
        quant_pack_matrix(h_w1, M, K, q1, s1);
        quant_pack_matrix(h_w2, M, K, q2, s2);

        __half *dx, *dw1, *dw2, *dy_ref, *dy_q4, *ds1, *ds2;
        uint32_t *dq1, *dq2;
        MS_CHECK(cudaMalloc(&dx, hx_h.size() * 2));
        MS_CHECK(cudaMalloc(&dw1, hw1_h.size() * 2));
        MS_CHECK(cudaMalloc(&dw2, hw2_h.size() * 2));
        MS_CHECK(cudaMalloc(&dy_ref, (size_t)B * M * 2));
        MS_CHECK(cudaMalloc(&dy_q4, (size_t)B * M * 2));
        MS_CHECK(cudaMalloc(&dq1, q1.size() * 4));
        MS_CHECK(cudaMalloc(&dq2, q2.size() * 4));
        MS_CHECK(cudaMalloc(&ds1, s1.size() * 2));
        MS_CHECK(cudaMalloc(&ds2, s2.size() * 2));
        MS_CHECK(cudaMemcpy(dx, hx_h.data(), hx_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dw1, hw1_h.data(), hw1_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dw2, hw2_h.data(), hw2_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dq1, q1.data(), q1.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dq2, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(ds1, s1.data(), s1.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(ds2, s2.data(), s2.size() * 2, cudaMemcpyHostToDevice));

        int iters = 30; uint32_t blks = (M + 3u) / 4u;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            ref_fp16_gemv_kernel<<<blks, 128u, 0, stream>>>(dx, dw1, dy_ref, B, M, K);
            if (gcfgs[ci].swiglu) ref_fp16_gemv_kernel<<<blks, 128u, 0, stream>>>(dx, dw2, dy_ref, B, M, K);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float dense_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&dense_ms, ev0, ev1));
        float dense_us = dense_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            if (gcfgs[ci].swiglu) xeno_cuda_q4_spear_swiglu_gemv_f16(dx, dq1, ds1, dq2, ds2, dy_q4, B, M, K, 1, stream);
            else xeno_cuda_q4_spear_gemv_f16(dx, dq1, ds1, nullptr, dy_q4, B, M, K, stream);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float q4_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&q4_ms, ev0, ev1));
        float q4_us = q4_ms * 1000.0f / iters;

        std::vector<__half> h_yref((size_t)B * M), h_yq4((size_t)B * M);
        std::vector<float> f_ref((size_t)B * M), f_q4((size_t)B * M);
        MS_CHECK(cudaMemcpy(h_yref.data(), dy_ref, h_yref.size() * 2, cudaMemcpyDeviceToHost));
        MS_CHECK(cudaMemcpy(h_yq4.data(), dy_q4, h_yq4.size() * 2, cudaMemcpyDeviceToHost));
        if (gcfgs[ci].swiglu) {
            for (uint32_t b = 0; b < B; ++b)
                for (uint32_t m = 0; m < M; ++m) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        float xv = h_x[(size_t)b * K + k];
                        g += xv * h_w1[(size_t)m * K + k];
                        u += xv * h_w2[(size_t)m * K + k];
                    }
                    f_ref[(size_t)b * M + m] = (g / (1.0f + expf(-g))) * u;
                    f_q4[(size_t)b * M + m] = __half2float(h_yq4[(size_t)b * M + m]);
                }
        } else {
            for (size_t i = 0; i < f_ref.size(); ++i) {
                f_ref[i] = __half2float(h_yref[i]);
                f_q4[i] = __half2float(h_yq4[i]);
            }
        }
        double cos = cosine_sim_f32(f_ref.data(), f_q4.data(), f_ref.size());
        double dense_bytes = (double)(gcfgs[ci].swiglu ? 2 : 1) * (double)M * K * 2.0;
        double eff_bw = (dense_bytes / (q4_us * 1e-6)) / 1e9;
        printf("    {\"M\": %u, \"K\": %u, \"B\": %u, \"swiglu\": %s, \"dense_us\": %.3f, \"q4_us\": %.3f, "
               "\"speedup\": %.4f, \"eff_fp16_bw_gbs\": %.2f, \"cosine_sim\": %.6f}%s\n",
               M, K, B, gcfgs[ci].swiglu ? "true" : "false",
               dense_us, q4_us, (q4_us > 0.0f) ? (dense_us / q4_us) : 0.0f, eff_bw, cos,
               (ci < 2) ? "," : "");
        cudaFree(dx); cudaFree(dw1); cudaFree(dw2); cudaFree(dy_ref); cudaFree(dy_q4);
        cudaFree(dq1); cudaFree(dq2); cudaFree(ds1); cudaFree(ds2);
    }
    printf("  ],\n");

    /* 2. MLA Q4-SPEAR c_KV */
    printf("  \"mla_q4_spear\": [\n");
    struct Mcfg { uint32_t Hq, T, splits; };
    Mcfg mcfgs[3] = {{32u, 4096u, 32u}, {32u, 16384u, 64u}, {128u, 4096u, 32u}};
    for (int ci = 0; ci < 3; ++ci) {
        uint32_t Hq = mcfgs[ci].Hq, T = mcfgs[ci].T, splits = mcfgs[ci].splits;
        float scale = 1.0f / sqrtf(576.0f);
        std::vector<float> h_ckv_f((size_t)T * 512), h_kpe_f((size_t)T * 64), h_qn((size_t)Hq * 512), h_qp((size_t)Hq * 64);
        std::vector<uint16_t> h_ckv_b(h_ckv_f.size()), h_kpe_b(h_kpe_f.size());
        for (size_t i = 0; i < h_ckv_f.size(); ++i) {
            float v = ms_randn(0.25f); uint32_t u; memcpy(&u, &v, 4); h_ckv_b[i] = (uint16_t)(u >> 16);
            u = ((uint32_t)h_ckv_b[i]) << 16; memcpy(&h_ckv_f[i], &u, 4);
        }
        for (size_t i = 0; i < h_kpe_f.size(); ++i) {
            float v = ms_randn(0.25f); uint32_t u; memcpy(&u, &v, 4); h_kpe_b[i] = (uint16_t)(u >> 16);
            u = ((uint32_t)h_kpe_b[i]) << 16; memcpy(&h_kpe_f[i], &u, 4);
        }
        for (auto &v : h_qn) v = ms_randn(1.0f);
        for (auto &v : h_qp) v = ms_randn(1.0f);

        uint16_t *d_ckv_in, *d_kpe_in, *d_kpe_c;
        uint8_t *d_q4; __half *d_sc;
        float *d_qn, *d_qp, *d_po, *d_pm, *d_pl, *d_out, *d_out50;
        int32_t *d_act;
        uint32_t n50 = T / 2u;
        std::vector<int32_t> h_act(n50);
        for (uint32_t i = 0; i < n50; ++i) h_act[i] = (int32_t)(i * 2u);

        MS_CHECK(cudaMalloc(&d_ckv_in, h_ckv_b.size() * 2));
        MS_CHECK(cudaMalloc(&d_kpe_in, h_kpe_b.size() * 2));
        MS_CHECK(cudaMalloc(&d_kpe_c, h_kpe_b.size() * 2));
        MS_CHECK(cudaMalloc(&d_q4, (size_t)T * 256));
        MS_CHECK(cudaMalloc(&d_sc, (size_t)T * 8 * 2));
        MS_CHECK(cudaMalloc(&d_qn, h_qn.size() * 4));
        MS_CHECK(cudaMalloc(&d_qp, h_qp.size() * 4));
        MS_CHECK(cudaMalloc(&d_po, (size_t)Hq * splits * 512 * 4));
        MS_CHECK(cudaMalloc(&d_pm, (size_t)Hq * splits * 4));
        MS_CHECK(cudaMalloc(&d_pl, (size_t)Hq * splits * 4));
        MS_CHECK(cudaMalloc(&d_out, (size_t)Hq * 512 * 4));
        MS_CHECK(cudaMalloc(&d_out50, (size_t)Hq * 512 * 4));
        MS_CHECK(cudaMalloc(&d_act, n50 * 4));

        MS_CHECK(cudaMemcpy(d_ckv_in, h_ckv_b.data(), h_ckv_b.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_kpe_in, h_kpe_b.data(), h_kpe_b.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_act, h_act.data(), n50 * 4, cudaMemcpyHostToDevice));

        int rc_a = xeno_cuda_mla_q4_spear_append(d_ckv_in, d_kpe_in, T, nullptr, 0u, 0, T, d_q4, d_sc, d_kpe_c, 1u, stream);
        int iters = 15;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_mla_q4_spear_attend_splitk_f32(d_qn, d_qp, d_q4, d_sc, d_kpe_c, nullptr, 0u, nullptr, T, T, 1u, Hq, splits, scale, d_po, d_pm, d_pl, d_out, stream);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float q4_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&q4_ms, ev0, ev1));
        float q4_us = q4_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_mla_q4_spear_attend_splitk_f32(d_qn, d_qp, d_q4, d_sc, d_kpe_c, d_act, n50, nullptr, T, T, 1u, Hq, splits, scale, d_po, d_pm, d_pl, d_out50, stream);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float ev_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&ev_ms, ev0, ev1));
        float ev_us = ev_ms * 1000.0f / iters;

        /* Check cosine similarity on head 0 vs CPU BF16 reference */
        std::vector<float> h_out0(512), h_ref0(512, 0.0f);
        MS_CHECK(cudaMemcpy(h_out0.data(), d_out, 512 * 4, cudaMemcpyDeviceToHost));
        std::vector<float> sc_all(T);
        float mx = -1e30f;
        for (uint32_t t = 0; t < T; ++t) {
            double d = 0.0;
            for (int k = 0; k < 512; ++k) d += (double)h_qn[k] * h_ckv_f[(size_t)t * 512 + k];
            for (int k = 0; k < 64; ++k) d += (double)h_qp[k] * h_kpe_f[(size_t)t * 64 + k];
            sc_all[t] = (float)(d * scale);
            if (sc_all[t] > mx) mx = sc_all[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < T; ++t) { float w = expf(sc_all[t] - mx); sc_all[t] = w; denom += w; }
        for (uint32_t t = 0; t < T; ++t) {
            float w = (float)(sc_all[t] / denom);
            for (int k = 0; k < 512; ++k) h_ref0[k] += w * h_ckv_f[(size_t)t * 512 + k];
        }
        double cos = cosine_sim_f32(h_ref0.data(), h_out0.data(), 512);
        printf("    {\"Hq\": %u, \"T\": %u, \"append_rc\": %d, \"ckv_ratio\": %.6f, \"combined_ratio\": %.6f, "
               "\"q4_us\": %.3f, \"q4_evict50_us\": %.3f, \"evict50_speedup\": %.4f, \"cosine_sim_h0\": %.6f}%s\n",
               Hq, T, rc_a, 272.0 / 1024.0, 400.0 / 1152.0,
               q4_us, ev_us, (ev_us > 0.0f) ? (q4_us / ev_us) : 0.0f, cos, (ci < 2) ? "," : "");
        cudaFree(d_ckv_in); cudaFree(d_kpe_in); cudaFree(d_kpe_c); cudaFree(d_q4); cudaFree(d_sc);
        cudaFree(d_qn); cudaFree(d_qp); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
        cudaFree(d_out); cudaFree(d_out50); cudaFree(d_act);
    }
    printf("  ],\n");

    /* 3. DeltaNet BF16-State MAX-SPEED */
    printf("  \"deltanet_bf16state\": [\n");
    const uint32_t B = 1u, Hk = 16u, Hv = 32u, Dk = 128u, Dv = 128u, L_conv = 4u, D_conv = 8192u;
    const size_t st_n = (size_t)Hv * Dk * Dv, cv_n = (size_t)D_conv * L_conv;
    std::vector<float> h_cw(cv_n), h_al(Hv), h_db(Hv), h_nw(Dv), h_si(st_n), h_ci(cv_n);
    std::vector<__nv_bfloat16> h_si_bf(st_n);
    for (auto &v : h_cw) v = ms_randn(0.15f);
    for (auto &v : h_al) v = ms_randn(0.3f) - 1.0f;
    for (auto &v : h_db) v = ms_randn(0.1f);
    for (auto &v : h_nw) v = 1.0f + ms_randn(0.05f);
    for (size_t i = 0; i < st_n; ++i) { h_si[i] = ms_randn(0.03f); h_si_bf[i] = __float2bfloat16_rn(h_si[i]); }
    for (auto &v : h_ci) v = ms_randn(0.05f);

    float *d_cw, *d_al, *d_db, *d_nw, *d_cv; __nv_bfloat16 *d_sb, *d_sb_i;
    MS_CHECK(cudaMalloc(&d_cw, cv_n * 4)); MS_CHECK(cudaMalloc(&d_al, Hv * 4));
    MS_CHECK(cudaMalloc(&d_db, Hv * 4));   MS_CHECK(cudaMalloc(&d_nw, Dv * 4));
    MS_CHECK(cudaMalloc(&d_cv, cv_n * 4));
    MS_CHECK(cudaMalloc(&d_sb, st_n * 2)); MS_CHECK(cudaMalloc(&d_sb_i, st_n * 2));
    MS_CHECK(cudaMemcpy(d_cw, h_cw.data(), cv_n * 4, cudaMemcpyHostToDevice));
    MS_CHECK(cudaMemcpy(d_al, h_al.data(), Hv * 4, cudaMemcpyHostToDevice));
    MS_CHECK(cudaMemcpy(d_db, h_db.data(), Hv * 4, cudaMemcpyHostToDevice));
    MS_CHECK(cudaMemcpy(d_nw, h_nw.data(), Dv * 4, cudaMemcpyHostToDevice));
    MS_CHECK(cudaMemcpy(d_sb_i, h_si_bf.data(), st_n * 2, cudaMemcpyHostToDevice));

    uint32_t Ks[4] = {1u, 4u, 8u, 16u};
    for (int ci = 0; ci < 4; ++ci) {
        uint32_t K = Ks[ci];
        size_t qn = (size_t)K * D_conv, an = (size_t)K * Hv, zn = (size_t)K * Hv * Dv;
        std::vector<float> hq(qn), ha(an), hb(an), hz(zn), href(zn, 0.0f), sr = h_si, cr = h_ci, hout(zn);
        for (auto &v : hq) v = ms_randn(0.3f);
        for (auto &v : ha) v = ms_randn(0.2f);
        for (auto &v : hb) v = ms_randn(0.2f);
        for (auto &v : hz) v = ms_randn(0.3f);
        xeno_deltanet_verify_chunk_f32(hq.data(), cr.data(), h_cw.data(), ha.data(), hb.data(), h_al.data(), h_db.data(), hz.data(), h_nw.data(), 1e-6f, sr.data(), href.data(), K, Hk, Hv, Dk, Dv, L_conv);

        float *dq, *da, *db, *dz, *dout, *dws;
        MS_CHECK(cudaMalloc(&dq, qn * 4)); MS_CHECK(cudaMalloc(&da, an * 4));
        MS_CHECK(cudaMalloc(&db, an * 4)); MS_CHECK(cudaMalloc(&dz, zn * 4));
        MS_CHECK(cudaMalloc(&dout, zn * 4)); MS_CHECK(cudaMalloc(&dws, qn * 4));
        MS_CHECK(cudaMemcpy(dq, hq.data(), qn * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(da, ha.data(), an * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(db, hb.data(), an * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dz, hz.data(), zn * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_cv, h_ci.data(), cv_n * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(d_sb, d_sb_i, st_n * 2, cudaMemcpyDeviceToDevice));

        int rc = xeno_cuda_deltanet_verify_chunk_bf16state(dq, d_cv, d_cw, da, db, d_al, d_db, dz, d_nw, 1e-6f, d_sb, dout, dws, B, K, Hk, Hv, Dv, L_conv, stream);
        MS_CHECK(cudaStreamSynchronize(stream));
        MS_CHECK(cudaMemcpy(hout.data(), dout, zn * 4, cudaMemcpyDeviceToHost));
        double cos = cosine_sim_f32(href.data(), hout.data(), zn);

        int iters = 40;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_deltanet_verify_chunk_bf16state(dq, d_cv, d_cw, da, db, d_al, d_db, dz, d_nw, 1e-6f, d_sb, dout, dws, B, K, Hk, Hv, Dv, L_conv, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float f_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&f_ms, ev0, ev1));
        printf("    {\"K\": %u, \"rc\": %d, \"fused_fast_us\": %.3f, \"state_bytes_mib\": 1.0, \"cosine_sim_out\": %.6f}%s\n",
               K, rc, f_ms * 1000.0f / iters, cos, (ci < 3) ? "," : "");
        cudaFree(dq); cudaFree(da); cudaFree(db); cudaFree(dz); cudaFree(dout); cudaFree(dws);
    }
    printf("  ],\n");
    cudaFree(d_cw); cudaFree(d_al); cudaFree(d_db); cudaFree(d_nw); cudaFree(d_cv); cudaFree(d_sb); cudaFree(d_sb_i);

    /* 4. Exact GPU Learned CDF Lookup */
    const uint32_t N_KEYS = 262144u, N_Q = 65536u;
    std::vector<uint32_t> h_keys(N_KEYS), h_queries(N_Q);
    uint32_t acc_k = 10u;
    for (uint32_t i = 0; i < N_KEYS; ++i) { acc_k += 1u + (i & 3u); h_keys[i] = acc_k; }
    for (uint32_t i = 0; i < N_Q; ++i) h_queries[i] = (i & 1u) ? h_keys[(i * 7919u) % N_KEYS] : (h_keys[(i * 3571u) % N_KEYS] + 1u);
    uint32_t exact_err = xeno_spear_learned_compute_err_u32(h_keys.data(), N_KEYS);

    uint32_t *d_keys, *d_qs; int32_t *d_bs, *d_lc;
    MS_CHECK(cudaMalloc(&d_keys, N_KEYS * 4)); MS_CHECK(cudaMalloc(&d_qs, N_Q * 4));
    MS_CHECK(cudaMalloc(&d_bs, N_Q * 4));     MS_CHECK(cudaMalloc(&d_lc, N_Q * 4));
    MS_CHECK(cudaMemcpy(d_keys, h_keys.data(), N_KEYS * 4, cudaMemcpyHostToDevice));
    MS_CHECK(cudaMemcpy(d_qs, h_queries.data(), N_Q * 4, cudaMemcpyHostToDevice));

    uint32_t qblks = (N_Q + 255u) / 256u;
    MS_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 30; ++it) ref_bsearch_u32_kernel<<<qblks, 256u, 0, stream>>>(d_keys, N_KEYS, d_qs, N_Q, d_bs);
    MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
    float bs_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&bs_ms, ev0, ev1));

    MS_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 30; ++it) xeno_cuda_learned_cdf_lookup_u32(d_keys, N_KEYS, d_qs, N_Q, exact_err, d_lc, stream);
    MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
    float lc_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&lc_ms, ev0, ev1));

    std::vector<int32_t> h_bs(N_Q), h_lc(N_Q);
    MS_CHECK(cudaMemcpy(h_bs.data(), d_bs, N_Q * 4, cudaMemcpyDeviceToHost));
    MS_CHECK(cudaMemcpy(h_lc.data(), d_lc, N_Q * 4, cudaMemcpyDeviceToHost));
    uint32_t mm = 0u;
    for (uint32_t i = 0; i < N_Q; ++i) if (h_bs[i] != h_lc[i]) ++mm;

    printf("  \"learned_cdf_u32\": {\"n_keys\": %u, \"n_queries\": %u, \"exact_err\": %u, "
           "\"bsearch_us\": %.3f, \"learned_us\": %.3f, \"speedup\": %.4f, \"mismatches\": %u},\n",
           N_KEYS, N_Q, exact_err, bs_ms * 1000.0f / 30.0f, lc_ms * 1000.0f / 30.0f,
           (lc_ms > 0.0f) ? (bs_ms / lc_ms) : 0.0f, mm);

    cudaFree(d_keys); cudaFree(d_qs); cudaFree(d_bs); cudaFree(d_lc);

    /* 5. ULTRA-SPEED Opt-In Lossy Micro-Benchmarks */
    printf("  \"ultra_speed\": {\n");

    /* 5a. Q2-SPEAR GEMV (2.25 bits/w, ratio 0.140625) */
    printf("    \"q2_spear_gemv\": [\n");
    struct Q2cfg { uint32_t M, K, B; };
    Q2cfg q2cfgs[2] = {{4096u, 4096u, 1u}, {151936u, 896u, 1u}};
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t M = q2cfgs[ci].M, K = q2cfgs[ci].K, B_g = q2cfgs[ci].B;
        std::vector<float> hx((size_t)B_g * K), hw((size_t)M * K);
        for (auto &v : hx) v = ms_randn(0.5f);
        for (auto &v : hw) v = ms_randn(0.05f);
        std::vector<__half> hx_h(hx.size()), hw_h(hw.size());
        for (size_t i = 0; i < hx.size(); ++i) hx_h[i] = __float2half(hx[i]);
        for (size_t i = 0; i < hw.size(); ++i) hw_h[i] = __float2half(hw[i]);
        std::vector<uint16_t> wq2; std::vector<__half> wsc;
        quant_pack_q2_matrix(hw, M, K, wq2, wsc);

        __half *dx, *dw, *dy_ref, *dy_q2, *ds;
        uint16_t *dq2;
        MS_CHECK(cudaMalloc(&dx, hx_h.size() * 2));
        MS_CHECK(cudaMalloc(&dw, hw_h.size() * 2));
        MS_CHECK(cudaMalloc(&dy_ref, (size_t)B_g * M * 2));
        MS_CHECK(cudaMalloc(&dy_q2, (size_t)B_g * M * 2));
        MS_CHECK(cudaMalloc(&dq2, wq2.size() * 2));
        MS_CHECK(cudaMalloc(&ds, wsc.size() * 2));
        MS_CHECK(cudaMemcpy(dx, hx_h.data(), hx_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dw, hw_h.data(), hw_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dq2, wq2.data(), wq2.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(ds, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));

        int iters = 20; uint32_t blks = (M + 3u) / 4u;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            ref_fp16_gemv_kernel<<<blks, 128u, 0, stream>>>(dx, dw, dy_ref, B_g, M, K);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float dense_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&dense_ms, ev0, ev1));
        float dense_us = dense_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_q2_spear_gemv_f16(dx, nullptr, 1e-6f, dq2, ds, nullptr, dy_q2, B_g, M, K, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float q2_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&q2_ms, ev0, ev1));
        float q2_us = q2_ms * 1000.0f / iters;

        size_t chk_n = (M < 4096u) ? M : 4096u;
        std::vector<__half> h_yref(chk_n), h_yq2(chk_n);
        std::vector<float> f_ref(chk_n), f_q2(chk_n);
        MS_CHECK(cudaMemcpy(h_yref.data(), dy_ref, chk_n * 2, cudaMemcpyDeviceToHost));
        MS_CHECK(cudaMemcpy(h_yq2.data(), dy_q2, chk_n * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < chk_n; ++i) {
            f_ref[i] = __half2float(h_yref[i]);
            f_q2[i] = __half2float(h_yq2[i]);
        }
        double cos = cosine_sim_f32(f_ref.data(), f_q2.data(), chk_n);
        double dense_bytes = (double)M * K * 2.0;
        double eff_bw = (dense_bytes / (q2_us * 1e-6)) / 1e9;
        printf("      {\"M\": %u, \"K\": %u, \"B\": %u, \"weight_ratio\": %.6f, \"dense_us\": %.3f, "
               "\"q2_us\": %.3f, \"speedup\": %.4f, \"eff_fp16_bw_gbs\": %.2f, \"cosine_sim\": %.6f}%s\n",
               M, K, B_g, (double)(K / 4u + (K / 64u) * 2u) / (double)(K * 2u),
               dense_us, q2_us, (q2_us > 0.0f) ? (dense_us / q2_us) : 0.0f, eff_bw, cos,
               (ci < 1) ? "," : "");
        cudaFree(dx); cudaFree(dw); cudaFree(dy_ref); cudaFree(dy_q2); cudaFree(dq2); cudaFree(ds);
    }
    printf("    ],\n");

    /* 5b. Fused RMSNorm + Q4-SPEAR lm_head (151936x896, B=1) */
    {
        uint32_t M = 151936u, K = 896u, B_g = 1u;
        std::vector<float> hx(K), hnw(K), hw((size_t)M * K);
        for (auto &v : hx) v = ms_randn(0.5f);
        for (auto &v : hnw) v = 1.0f + ms_randn(0.05f);
        for (auto &v : hw) v = ms_randn(0.05f);
        std::vector<__half> hx_h(K), hnw_h(K), hw_h(hw.size());
        for (uint32_t i = 0; i < K; ++i) { hx_h[i] = __float2half(hx[i]); hnw_h[i] = __float2half(hnw[i]); }
        for (size_t i = 0; i < hw.size(); ++i) hw_h[i] = __float2half(hw[i]);
        std::vector<uint32_t> wq4; std::vector<__half> wsc;
        quant_pack_matrix(hw, M, K, wq4, wsc);

        __half *dx, *dx_norm, *dnw, *dw, *dy_ref, *dy_q4, *dy_b1, *ds; uint32_t *dq4;
        MS_CHECK(cudaMalloc(&dx, K * 2));
        MS_CHECK(cudaMalloc(&dx_norm, K * 2));
        MS_CHECK(cudaMalloc(&dnw, K * 2));
        MS_CHECK(cudaMalloc(&dw, hw_h.size() * 2));
        MS_CHECK(cudaMalloc(&dy_ref, (size_t)M * 2));
        MS_CHECK(cudaMalloc(&dy_q4, (size_t)M * 2));
        MS_CHECK(cudaMalloc(&dy_b1, (size_t)M * 2));
        MS_CHECK(cudaMalloc(&dq4, wq4.size() * 4));
        MS_CHECK(cudaMalloc(&ds, wsc.size() * 2));
        MS_CHECK(cudaMemcpy(dx, hx_h.data(), K * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dnw, hnw_h.data(), K * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dw, hw_h.data(), hw_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dq4, wq4.data(), wq4.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(ds, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));

        int iters = 20; uint32_t blks = (M + 3u) / 4u;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            ref_fp16_gemv_kernel<<<blks, 128u, 0, stream>>>(dx, dw, dy_ref, B_g, M, K);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float dense_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&dense_ms, ev0, ev1));
        float dense_us = dense_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_rmsnorm_q4_spear_gemv_f16(dx, dnw, 1e-6f, dq4, ds, nullptr, dy_q4, B_g, M, K, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float q4_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&q4_ms, ev0, ev1));
        float q4_us = q4_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_rmsnorm_f16(dx, dnw, 1e-6f, dx_norm, B_g, K, stream);
            xeno_cuda_rmsnorm_q4_spear_gemv_f16(dx_norm, nullptr, 1e-6f, dq4, ds, nullptr, dy_b1, B_g, M, K, stream);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float b1_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&b1_ms, ev0, ev1));
        float b1_us = b1_ms * 1000.0f / iters;

        size_t chk_n = 4096u;
        double ss = 0.0;
        for (uint32_t i = 0; i < K; ++i) { double v = __half2float(hx_h[i]); ss += v * v; }
        float inv_rms = 1.0f / sqrtf((float)(ss / K) + 1e-6f);
        std::vector<float> xnorm(K), f_ref(chk_n, 0.0f), f_q4(chk_n, 0.0f), f_b1(chk_n, 0.0f);
        for (uint32_t i = 0; i < K; ++i) xnorm[i] = __half2float(hx_h[i]) * inv_rms * __half2float(hnw_h[i]);
        std::vector<__half> h_yq4(chk_n), h_yb1(chk_n);
        MS_CHECK(cudaMemcpy(h_yq4.data(), dy_q4, chk_n * 2, cudaMemcpyDeviceToHost));
        MS_CHECK(cudaMemcpy(h_yb1.data(), dy_b1, chk_n * 2, cudaMemcpyDeviceToHost));
        for (size_t m = 0; m < chk_n; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += (double)xnorm[k] * __half2float(hw_h[m * K + k]);
            f_ref[m] = (float)acc;
            f_q4[m] = __half2float(h_yq4[m]);
            f_b1[m] = __half2float(h_yb1[m]);
        }
        double cos = cosine_sim_f32(f_ref.data(), f_q4.data(), chk_n);
        double b1_cos = cosine_sim_f32(f_ref.data(), f_b1.data(), chk_n);
        double eff_bw = ((double)M * K * 2.0 / (q4_us * 1e-6)) / 1e9;
        double b1_eff_bw = ((double)M * K * 2.0 / (b1_us * 1e-6)) / 1e9;
        printf("    \"rmsnorm_q4_lmhead\": {\"M\": %u, \"K\": %u, \"B\": %u, \"dense_us\": %.3f, "
               "\"fused_q4_us\": %.3f, \"speedup\": %.4f, \"eff_fp16_bw_gbs\": %.2f, \"cosine_sim\": %.6f, "
               "\"b1_q4_us\": %.3f, \"b1_speedup\": %.4f, \"b1_eff_fp16_bw_gbs\": %.2f, \"b1_cosine_sim\": %.6f},\n",
               M, K, B_g, dense_us, q4_us, (q4_us > 0.0f) ? (dense_us / q4_us) : 0.0f, eff_bw, cos,
               b1_us, (b1_us > 0.0f) ? (dense_us / b1_us) : 0.0f, b1_eff_bw, b1_cos);
        cudaFree(dx); cudaFree(dx_norm); cudaFree(dnw); cudaFree(dw); cudaFree(dy_ref);
        cudaFree(dy_q4); cudaFree(dy_b1); cudaFree(dq4); cudaFree(ds);
    }

    /* 5c. Fused RMSNorm + Q4-SPEAR QKV (1 launch vs 3 separate FP16 GEMVs) */
    printf("    \"rmsnorm_q4_qkv\": [\n");
    struct Qkvcfg { uint32_t Mq, Mk, Mv, K, B; };
    Qkvcfg qkvcfgs[2] = {{896u, 128u, 128u, 896u, 1u}, {4096u, 1024u, 1024u, 4096u, 1u}};
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t Mq = qkvcfgs[ci].Mq, Mk = qkvcfgs[ci].Mk, Mv = qkvcfgs[ci].Mv, K = qkvcfgs[ci].K, B_g = qkvcfgs[ci].B;
        uint32_t Mt = Mq + Mk + Mv;
        std::vector<float> hx(K), hnw(K), hw((size_t)Mt * K);
        for (auto &v : hx) v = ms_randn(0.5f);
        for (auto &v : hnw) v = 1.0f + ms_randn(0.05f);
        for (auto &v : hw) v = ms_randn(0.05f);
        std::vector<__half> hx_h(K), hnw_h(K), hw_h(hw.size());
        for (uint32_t i = 0; i < K; ++i) { hx_h[i] = __float2half(hx[i]); hnw_h[i] = __float2half(hnw[i]); }
        for (size_t i = 0; i < hw.size(); ++i) hw_h[i] = __float2half(hw[i]);
        std::vector<uint32_t> wq4; std::vector<__half> wsc;
        quant_pack_matrix(hw, Mt, K, wq4, wsc);

        __half *dx, *dnw, *dw, *dyq, *dyk, *dyv, *ds; uint32_t *dq4;
        MS_CHECK(cudaMalloc(&dx, K * 2));
        MS_CHECK(cudaMalloc(&dnw, K * 2));
        MS_CHECK(cudaMalloc(&dw, hw_h.size() * 2));
        MS_CHECK(cudaMalloc(&dyq, Mq * 2));
        MS_CHECK(cudaMalloc(&dyk, Mk * 2));
        MS_CHECK(cudaMalloc(&dyv, Mv * 2));
        MS_CHECK(cudaMalloc(&dq4, wq4.size() * 4));
        MS_CHECK(cudaMalloc(&ds, wsc.size() * 2));
        MS_CHECK(cudaMemcpy(dx, hx_h.data(), K * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dnw, hnw_h.data(), K * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dw, hw_h.data(), hw_h.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dq4, wq4.data(), wq4.size() * 4, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(ds, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));

        int iters = 30;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            ref_fp16_gemv_kernel<<<(Mq + 3u) / 4u, 128u, 0, stream>>>(dx, dw, dyq, B_g, Mq, K);
            ref_fp16_gemv_kernel<<<(Mk + 3u) / 4u, 128u, 0, stream>>>(dx, dw + (size_t)Mq * K, dyk, B_g, Mk, K);
            ref_fp16_gemv_kernel<<<(Mv + 3u) / 4u, 128u, 0, stream>>>(dx, dw + (size_t)(Mq + Mk) * K, dyv, B_g, Mv, K);
        }
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float dense_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&dense_ms, ev0, ev1));
        float dense_us = dense_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_rmsnorm_q4_spear_qkv_f16(dx, dnw, 1e-6f, dq4, ds, nullptr, dyq, dyk, dyv, B_g, Mq, Mk, Mv, K, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float f_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&f_ms, ev0, ev1));
        float f_us = f_ms * 1000.0f / iters;

        double ss = 0.0;
        for (uint32_t i = 0; i < K; ++i) { double v = __half2float(hx_h[i]); ss += v * v; }
        float inv_rms = 1.0f / sqrtf((float)(ss / K) + 1e-6f);
        std::vector<float> xnorm(K), f_ref(Mt), f_out(Mt);
        for (uint32_t i = 0; i < K; ++i) xnorm[i] = __half2float(hx_h[i]) * inv_rms * __half2float(hnw_h[i]);
        std::vector<__half> hq(Mq), hk(Mk), hv(Mv);
        MS_CHECK(cudaMemcpy(hq.data(), dyq, Mq * 2, cudaMemcpyDeviceToHost));
        MS_CHECK(cudaMemcpy(hk.data(), dyk, Mk * 2, cudaMemcpyDeviceToHost));
        MS_CHECK(cudaMemcpy(hv.data(), dyv, Mv * 2, cudaMemcpyDeviceToHost));
        for (uint32_t m = 0; m < Mt; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += (double)xnorm[k] * __half2float(hw_h[(size_t)m * K + k]);
            f_ref[m] = (float)acc;
            if (m < Mq) f_out[m] = __half2float(hq[m]);
            else if (m < Mq + Mk) f_out[m] = __half2float(hk[m - Mq]);
            else f_out[m] = __half2float(hv[m - Mq - Mk]);
        }
        double cos = cosine_sim_f32(f_ref.data(), f_out.data(), Mt);
        printf("      {\"Mq\": %u, \"Mk\": %u, \"Mv\": %u, \"K\": %u, \"dense_3x_us\": %.3f, "
               "\"fused_q4_us\": %.3f, \"speedup\": %.4f, \"cosine_sim\": %.6f}%s\n",
               Mq, Mk, Mv, K, dense_us, f_us, (f_us > 0.0f) ? (dense_us / f_us) : 0.0f, cos,
               (ci < 1) ? "," : "");
        cudaFree(dx); cudaFree(dnw); cudaFree(dw); cudaFree(dyq); cudaFree(dyk); cudaFree(dyv); cudaFree(dq4); cudaFree(ds);
    }
    printf("    ],\n");

    /* 5d. GQA Q4-SPEAR KV Cache (D in {64, 128}, 0.265625x) + O(1) sink/recent window */
    printf("    \"gqa_q4_kv\": [\n");
    struct Gqacfg { uint32_t Hq, Hkv, D, T, splits; };
    Gqacfg gqacfgs[2] = {{14u, 2u, 64u, 4096u, 32u}, {32u, 8u, 128u, 4096u, 32u}};
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t Hq = gqacfgs[ci].Hq, Hkv = gqacfgs[ci].Hkv, D = gqacfgs[ci].D, T = gqacfgs[ci].T, splits = gqacfgs[ci].splits;
        float scale = 1.0f / sqrtf((float)D);
        std::vector<__half> h_q((size_t)Hq * D), h_k((size_t)Hkv * T * D), h_v((size_t)Hkv * T * D);
        for (auto &x : h_q) x = __float2half(ms_randn(1.0f));
        for (auto &x : h_k) x = __float2half(ms_randn(0.25f));
        for (auto &x : h_v) x = __float2half(ms_randn(0.25f));

        __half *dq, *dk, *dv, *dks, *dvs, *dout, *dout_w;
        uint8_t *dkq, *dvq;
        float *dpo, *dpm, *dpl;
        MS_CHECK(cudaMalloc(&dq, h_q.size() * 2));
        MS_CHECK(cudaMalloc(&dk, h_k.size() * 2));
        MS_CHECK(cudaMalloc(&dv, h_v.size() * 2));
        MS_CHECK(cudaMalloc(&dkq, (size_t)Hkv * T * (D >> 1)));
        MS_CHECK(cudaMalloc(&dvq, (size_t)Hkv * T * (D >> 1)));
        MS_CHECK(cudaMalloc(&dks, (size_t)Hkv * T * (D >> 6) * 2));
        MS_CHECK(cudaMalloc(&dvs, (size_t)Hkv * T * (D >> 6) * 2));
        MS_CHECK(cudaMalloc(&dpo, (size_t)Hq * splits * D * 4));
        MS_CHECK(cudaMalloc(&dpm, (size_t)Hq * splits * 4));
        MS_CHECK(cudaMalloc(&dpl, (size_t)Hq * splits * 4));
        MS_CHECK(cudaMalloc(&dout, (size_t)Hq * D * 2));
        MS_CHECK(cudaMalloc(&dout_w, (size_t)Hq * D * 2));
        MS_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        MS_CHECK(cudaMemcpy(dv, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

        int rc_a = xeno_cuda_gqa_q4_spear_append(dk, dv, T, nullptr, 0u, 0, T, dkq, dks, dvq, dvs, 1u, Hkv, D, stream);
        int iters = 20;
        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_gqa_q4_spear_attend_splitk_f16(dq, dkq, dks, dvq, dvs, nullptr, 0u, 0u, 0u, nullptr, T, T, 1u, Hq, Hkv, D, splits, scale, dpo, dpm, dpl, dout, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float full_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&full_ms, ev0, ev1));
        float full_us = full_ms * 1000.0f / iters;

        MS_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
            xeno_cuda_gqa_q4_spear_attend_splitk_f16(dq, dkq, dks, dvq, dvs, nullptr, 0u, 64u, 512u, nullptr, T, T, 1u, Hq, Hkv, D, splits, scale, dpo, dpm, dpl, dout_w, stream);
        MS_CHECK(cudaEventRecord(ev1, stream)); MS_CHECK(cudaEventSynchronize(ev1));
        float win_ms = 0.0f; MS_CHECK(cudaEventElapsedTime(&win_ms, ev0, ev1));
        float win_us = win_ms * 1000.0f / iters;

        std::vector<__half> h_out0(D);
        MS_CHECK(cudaMemcpy(h_out0.data(), dout, D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> sc_all(T), f_ref0(D, 0.0f), f_out0(D);
        float mx = -1e30f;
        for (uint32_t t = 0; t < T; ++t) {
            double d = 0.0;
            for (uint32_t k = 0; k < D; ++k) d += (double)__half2float(h_q[k]) * __half2float(h_k[(size_t)t * D + k]);
            sc_all[t] = (float)(d * scale);
            if (sc_all[t] > mx) mx = sc_all[t];
        }
        double den = 0.0;
        for (uint32_t t = 0; t < T; ++t) { float w = expf(sc_all[t] - mx); sc_all[t] = w; den += w; }
        for (uint32_t t = 0; t < T; ++t) {
            float w = (float)(sc_all[t] / den);
            for (uint32_t k = 0; k < D; ++k) f_ref0[k] += w * __half2float(h_v[(size_t)t * D + k]);
        }
        for (uint32_t k = 0; k < D; ++k) f_out0[k] = __half2float(h_out0[k]);
        double cos = cosine_sim_f32(f_ref0.data(), f_out0.data(), D);
        double kv_ratio = (double)((D >> 1) + (D >> 6) * 2u) / (double)(D * 2u);
        printf("      {\"Hq\": %u, \"Hkv\": %u, \"D\": %u, \"T\": %u, \"append_rc\": %d, \"kv_ratio\": %.6f, "
               "\"q4_full_us\": %.3f, \"q4_win576_us\": %.3f, \"win_speedup\": %.4f, \"cosine_sim_h0\": %.6f}%s\n",
               Hq, Hkv, D, T, rc_a, kv_ratio, full_us, win_us, (win_us > 0.0f) ? (full_us / win_us) : 0.0f, cos,
               (ci < 1) ? "," : "");
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs);
        cudaFree(dpo); cudaFree(dpm); cudaFree(dpl); cudaFree(dout); cudaFree(dout_w);
    }
    printf("    ]\n  }\n}\n");

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream);
    return 0;
}

#endif /* XENO_MAXSPEED_CUDA_MAIN */
