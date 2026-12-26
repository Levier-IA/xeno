/*
 * core/cuda/xeno_dsv41_csa2_kv_cuda.cu — Clean-Room CUDA Kernels for
 *   DeepSeek-V4.1-Flash CSA2 Absorbed Latent KV (NOPE=448 + RoPE=64 = 512)
 *
 * SPDX-License-Identifier: MIT
 *
 * Matches TensorFold's real DeepSeek-V4.1-Flash-1214 CSA2 cache geometry
 * (zig/kernels/cuda/deepseek_v41/{kv_glue.cu,attn_cuda.cu}):
 *   - Baseline row: 448 B FP8 E4M3FN (7 x 64 tiles) + 8 B UE8M0 scales
 *                   + 128 B BF16 RoPE = 584 B/tok.
 *   - Mode 1 (LOSSLESS SplitZip-FP8 E4M3):
 *       168 B packed 3-bit exponent codes (top-7 of 16 E4M3 exps, 7 = escape)
 *     + 224 B packed 4-bit (sign<<3 | mant3) nibbles
 *     +   8 B UE8M0 scales
 *     + 128 B BF16 RoPE
 *     = 528 B/tok (+ sparse ascending escape list) -> 0.9041x of 584 B/tok
 *       with bit-exact memcmp == 0 roundtrip and max_abs_err == 0.0 vs baseline.
 *   - Mode 2 (OPT-IN MAX-SPEED CSA2 Q4-SPEAR 448+64, bounded-lossy):
 *       224 B LUT-free cubic companding Q4 nibbles (7 x 64 groups)
 *     +  16 B scales (7 x FP16 + 1 pad FP16 for 16-byte alignment)
 *     + 128 B BF16 RoPE
 *     = 368 B/tok -> 0.6301x of 584 B/tok (-37.0% KV UMA).
 *
 * DGX Spark (GB10 sm_121) & CUDA Graph constraints:
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Explicit void *stream_ptr (cudaStream_t) and device cursor d_cur_seq.
 *   - Zero internal cudaMalloc or cudaDeviceSynchronize in C-ABI wrappers.
 *   - All warp shuffles (__shfl_down_sync / __shfl_xor_sync) execute uniformly
 *     across all 32 lanes with 0.0f for inactive dims (tid >= 112).
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "xeno_spear_policy.h"

#define XENO_CSA2_NOPE       448u
#define XENO_CSA2_DROPE      64u
#define XENO_CSA2_D          (XENO_CSA2_NOPE + XENO_CSA2_DROPE) /* 512 */
#define XENO_CSA2_TILE_SZ    64u
#define XENO_CSA2_TILES      7u   /* 7 x 64 = 448 */
#define XENO_CSA2_SCALES_B   8u   /* 7 UE8M0 tile scales + 1 zero byte */
#define XENO_CSA2_RAW_BYTES  584u /* 448 + 8 + 128 */
#define XENO_CSA2_GROUPS8    56u  /* 448 / 8 = 56 groups of 8 elements */
#define XENO_CSA2_EXP3_BYTES 168u /* 56 * 3 B = 168 B */
#define XENO_CSA2_SM4_BYTES  224u /* 56 * 4 B = 224 B */
#define XENO_CSA2_Q4_BYTES   224u /* 448 / 2 = 224 B */
#define XENO_CSA2_Q4_SC_HALF 8u   /* 7 FP16 scales + 1 pad = 16 B */
#define XENO_CSA2_ESC_FP8    7u
#define XENO_CSA2_GTILE      8u
#define XENO_CSA2_ACTIVE_THR 112u /* 448 / 4 = 112 active threads in CTA=128 */

__device__ __forceinline__ float xeno_csa2_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float xeno_csa2_pow2b(uint8_t ue8m0) {
    return __uint_as_float(((uint32_t)ue8m0) << 23);
}

/* Exact OCP FP8 E4M3FN byte -> FP32 (works identically across sm_75..sm_121). */
__device__ __forceinline__ float xeno_csa2_e4m3_to_f32(uint8_t u) {
    uint32_t sign = (uint32_t)(u & 0x80u) << 24;
    uint32_t exp  = (uint32_t)((u >> 3) & 0x0Fu);
    uint32_t mant = (uint32_t)(u & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        /* Subnormal: (-1)^s * (mant / 8) * 2^-6 = (-1)^s * mant * 2^-9 */
        float v = (float)mant * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u); /* NaN */
    }
    uint32_t f32_exp = (exp + (127u - 7u)) << 23;
    uint32_t f32_man = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_man);
}

__device__ __forceinline__ float xeno_csa2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint8_t xeno_csa2_lookup_esc(
    const uint32_t *__restrict__ pos,
    const uint8_t  *__restrict__ exp_vals,
    uint32_t count,
    uint32_t target
) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = pos[mid];
        if (v < target) lo = mid + 1u;
        else if (v > target) hi = mid;
        else return exp_vals[mid];
    }
    return 0u;
}

extern "C" __global__ void xeno_csa2_inc_cur_seq_kernel(int32_t *d_cur_seq, int32_t delta) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_cur_seq[0] += delta;
    }
}

/* ============================================================================
 * 1. Baseline TensorFold 584 B/tok (FP8 E4M3 [448] + UE8M0 [8] + BF16 RoPE [64])
 *    Absorbed G_TILE=8 Split-K Attention (dense or CSA2 sparse d_active_tokens)
 * ========================================================================== */

extern "C" __global__ void xeno_csa2_fp8_attend_splitk_kernel(
    const float    *__restrict__ d_q_nope,        /* [B, Hq, 448] */
    const float    *__restrict__ d_q_pe,          /* [B, Hq, 64] */
    const uint8_t  *__restrict__ d_nope_fp8,      /* [B, max_seq, 448] */
    const uint8_t  *__restrict__ d_ue8m0,         /* [B, max_seq, 8] */
    const uint16_t *__restrict__ d_kpe_bf16,      /* [B, max_seq, 64] */
    const int32_t  *__restrict__ d_active_tokens, /* optional [B, n_active] */
    uint32_t n_active,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o,        /* [B, Hq, num_splits, 448] */
    float          *__restrict__ d_part_m,        /* [B, Hq, num_splits] */
    float          *__restrict__ d_part_l         /* [B, Hq, num_splits] */
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base = blockIdx.y * XENO_CSA2_GTILE;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t d0 = tid * 4u;
    int active_dim = (tid < XENO_CSA2_ACTIVE_THR);
    uint32_t tile = active_dim ? (tid >> 4) : 0u; /* 0..6 (16 thr = 64 dims) */
    uint32_t g_count = (h_base + XENO_CSA2_GTILE <= Hq) ? XENO_CSA2_GTILE : (Hq - h_base);

    __shared__ float s_qpe[XENO_CSA2_GTILE][XENO_CSA2_DROPE];
    __shared__ float s_red[4][XENO_CSA2_GTILE];
    __shared__ float s_m[XENO_CSA2_GTILE];
    __shared__ float s_l[XENO_CSA2_GTILE];
    __shared__ float s_alpha[XENO_CSA2_GTILE];
    __shared__ float s_beta[XENO_CSA2_GTILE];
    __shared__ uint32_t s_total;

    if (tid < XENO_CSA2_GTILE) {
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

    float qn[XENO_CSA2_GTILE][4];
    float o_acc[XENO_CSA2_GTILE][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_CSA2_GTILE; ++g) {
        if (g < g_count && active_dim) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_NOPE + d0;
            qn[g][0] = qg[0]; qn[g][1] = qg[1]; qn[g][2] = qg[2]; qn[g][3] = qg[3];
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        if (g < g_count && tid < XENO_CSA2_DROPE) {
            s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_DROPE + tid];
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

    const uint8_t  *b_fp8 = d_nope_fp8 + (size_t)b * (size_t)max_seq * XENO_CSA2_NOPE;
    const uint8_t  *b_sc  = d_ue8m0    + (size_t)b * (size_t)max_seq * XENO_CSA2_SCALES_B;
    const uint16_t *b_kp  = d_kpe_bf16 + (size_t)b * (size_t)max_seq * XENO_CSA2_DROPE;
    const int32_t  *b_act = d_active_tokens ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    for (uint32_t idx = i_lo; idx < i_hi; ++idx) {
        uint32_t t = b_act ? (uint32_t)b_act[idx] : idx;
        if (t >= max_seq) continue;

        float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f, ck3 = 0.0f;
        if (active_dim) {
            uint32_t w4 = ((const uint32_t *)(b_fp8 + (size_t)t * XENO_CSA2_NOPE))[tid];
            float sc = xeno_csa2_pow2b(b_sc[(size_t)t * XENO_CSA2_SCALES_B + tile]);
            ck0 = xeno_csa2_e4m3_to_f32((uint8_t)(w4 & 0xFFu)) * sc;
            ck1 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 8) & 0xFFu)) * sc;
            ck2 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 16) & 0xFFu)) * sc;
            ck3 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 24) & 0xFFu)) * sc;
        }
        float kpe_val = (tid < XENO_CSA2_DROPE)
            ? xeno_csa2_bf16_to_f32(b_kp[(size_t)t * XENO_CSA2_DROPE + tid])
            : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = active_dim ? fmaf(qn[g][0], ck0, 0.0f) : 0.0f;
            if (active_dim) {
                acc = fmaf(qn[g][1], ck1, acc);
                acc = fmaf(qn[g][2], ck2, acc);
                acc = fmaf(qn[g][3], ck3, acc);
            }
            if (tid < XENO_CSA2_DROPE) {
                acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            }
            acc = xeno_csa2_warp_sum(acc);
            if (lane == 0u) s_red[wid][g] = acc;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float score = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * scale;
                float m_old = s_m[g];
                float l_old = s_l[g];
                float m_new = fmaxf(m_old, score);
                float alpha = (l_old == 0.0f) ? 0.0f : expf(m_old - m_new);
                float beta  = expf(score - m_new);
                s_alpha[g] = alpha;
                s_beta[g]  = beta;
                s_m[g]     = m_new;
                s_l[g]     = l_old * alpha + beta;
            }
        }
        __syncthreads();

        if (active_dim) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float a = s_alpha[g];
                float bt = s_beta[g];
                o_acc[g][0] = fmaf(ck0, bt, o_acc[g][0] * a);
                o_acc[g][1] = fmaf(ck1, bt, o_acc[g][1] * a);
                o_acc[g][2] = fmaf(ck2, bt, o_acc[g][2] * a);
                o_acc[g][3] = fmaf(ck3, bt, o_acc[g][3] * a);
            }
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
        if (active_dim) {
            float *po = d_part_o + sm_idx * XENO_CSA2_NOPE + d0;
            po[0] = o_acc[g][0]; po[1] = o_acc[g][1]; po[2] = o_acc[g][2]; po[3] = o_acc[g][3];
        }
    }
}

extern "C" __global__ void xeno_csa2_reduce_kernel(
    const float *__restrict__ d_part_o,
    const float *__restrict__ d_part_m,
    const float *__restrict__ d_part_l,
    uint32_t Hq,
    uint32_t num_splits,
    float       *__restrict__ d_out
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (tid >= XENO_CSA2_ACTIVE_THR) return;
    uint32_t d0 = tid * 4u;

    size_t h_idx = (size_t)b * (size_t)Hq + (size_t)h;
    const float *pm = d_part_m + h_idx * (size_t)num_splits;
    const float *pl = d_part_l + h_idx * (size_t)num_splits;
    const float *po = d_part_o + h_idx * (size_t)num_splits * XENO_CSA2_NOPE + d0;

    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }
    float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) {
            float w = expf(pm[s] - m_max);
            l_tot += pl[s] * w;
            const float *ps = po + (size_t)s * XENO_CSA2_NOPE;
            o0 = fmaf(ps[0], w, o0); o1 = fmaf(ps[1], w, o1);
            o2 = fmaf(ps[2], w, o2); o3 = fmaf(ps[3], w, o3);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float *dst = d_out + h_idx * XENO_CSA2_NOPE + d0;
    dst[0] = o0 * inv_l; dst[1] = o1 * inv_l; dst[2] = o2 * inv_l; dst[3] = o3 * inv_l;
}

/* ============================================================================
 * 2. Lossless SplitZip-FP8 E4M3 (528 B/tok + sparse ascending escapes)
 *    - 168 B packed 3-bit exponent codes + 224 B packed 4-bit (sign|mant3)
 *      + 8 B UE8M0 + 128 B BF16 RoPE = 528 B/tok (0.9041x of 584 B/tok).
 *    - Strict ascending escape indices with zero global atomics.
 * ========================================================================== */

extern "C" __global__ void xeno_csa2_splitzip_fp8_append_kernel(
    const uint8_t  *__restrict__ d_in_fp8,       /* [B, n_new, 448] */
    const uint8_t  *__restrict__ d_in_ue8m0,     /* [B, n_new, 8] */
    const uint16_t *__restrict__ d_in_kpe,       /* [B, n_new, 64] */
    uint32_t n_new,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t t_start_val,
    uint32_t max_seq,
    const uint8_t  *__restrict__ d_exp_to_code,  /* [16] */
    uint8_t        *__restrict__ d_exp3,         /* [B, max_seq, 168] */
    uint8_t        *__restrict__ d_sm4,          /* [B, max_seq, 224] */
    uint8_t        *__restrict__ d_ue8m0_cache,  /* [B, max_seq, 8] */
    uint16_t       *__restrict__ d_kpe_cache,    /* [B, max_seq, 64] */
    uint32_t       *__restrict__ d_esc_pos,      /* [B, esc_cap] */
    uint8_t        *__restrict__ d_esc_exp,      /* [B, esc_cap] */
    uint32_t       *__restrict__ d_esc_cnt,      /* [B] */
    uint32_t       *__restrict__ d_esc_overflow, /* optional [B] */
    uint32_t esc_cap
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ uint8_t  s_e2c[16];
    __shared__ uint8_t  s_codes[XENO_CSA2_NOPE];
    __shared__ uint8_t  s_sm[XENO_CSA2_NOPE];
    __shared__ uint32_t s_wcnt[4];
    __shared__ uint32_t s_wbase[4];
    __shared__ uint32_t s_round_total;
    __shared__ uint32_t s_esc_cnt;
    __shared__ uint32_t s_esc_ovf;
    __shared__ uint32_t s_t_start;

    if (tid < 16u) s_e2c[tid] = d_exp_to_code[tid];
    if (tid == 0u) {
        s_esc_cnt = d_esc_cnt[b];
        s_esc_ovf = d_esc_overflow ? d_esc_overflow[b] : 0u;
        int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
        s_t_start = (cur < 0) ? 0u : (uint32_t)cur;
    }
    __syncthreads();

    uint32_t t_start = s_t_start;
    uint8_t  *b_exp3 = d_exp3        + (size_t)b * (size_t)max_seq * XENO_CSA2_EXP3_BYTES;
    uint8_t  *b_sm4  = d_sm4         + (size_t)b * (size_t)max_seq * XENO_CSA2_SM4_BYTES;
    uint8_t  *b_sc   = d_ue8m0_cache + (size_t)b * (size_t)max_seq * XENO_CSA2_SCALES_B;
    uint16_t *b_kpe  = d_kpe_cache   + (size_t)b * (size_t)max_seq * XENO_CSA2_DROPE;
    uint32_t *b_ep   = d_esc_pos     + (size_t)b * (size_t)esc_cap;
    uint8_t  *b_ee   = d_esc_exp     + (size_t)b * (size_t)esc_cap;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        if (t >= max_seq) break;

        const uint8_t  *in_fp8 = d_in_fp8   + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_NOPE;
        const uint8_t  *in_sc  = d_in_ue8m0 + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_SCALES_B;
        const uint16_t *in_kpe = d_in_kpe   + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_DROPE;

        /* 4 uniform rounds x 128 threads = 512 >= 448 dims in strict ascending order */
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t d = r * 128u + tid;
            int valid = (d < XENO_CSA2_NOPE);
            uint8_t e = 0u;
            uint8_t c = 0u;
            if (valid) {
                uint8_t u = in_fp8[d];
                e = (uint8_t)((u >> 3) & 0x0Fu);
                c = s_e2c[e];
                s_codes[d] = c;
                s_sm[d] = (uint8_t)(((u >> 4) & 0x08u) | (u & 0x07u));
            }
            uint32_t is_esc = (uint32_t)(valid && (c == XENO_CSA2_ESC_FP8));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (lane == 0u) s_wcnt[wid] = (uint32_t)__popc(mask);
            __syncthreads();

            if (tid == 0u) {
                uint32_t run = 0u;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    s_wbase[w] = run;
                    run += s_wcnt[w];
                }
                s_round_total = run;
            }
            __syncthreads();

            if (is_esc) {
                uint32_t before = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                uint32_t slot = s_esc_cnt + s_wbase[wid] + (uint32_t)__popc(mask & before);
                if (slot < esc_cap) {
                    b_ep[slot] = t * XENO_CSA2_NOPE + d;
                    b_ee[slot] = e;
                } else {
                    atomicExch(&s_esc_ovf, 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) s_esc_cnt += s_round_total;
            __syncthreads();
        }

        /* Pack 56 groups of 8 elements -> 168 B exp3 + 224 B sm4 */
        if (tid < XENO_CSA2_GROUPS8) {
            uint32_t base = tid * 8u;
            uint32_t p3 = (uint32_t)s_codes[base + 0u]
                        | ((uint32_t)s_codes[base + 1u] << 3)
                        | ((uint32_t)s_codes[base + 2u] << 6)
                        | ((uint32_t)s_codes[base + 3u] << 9)
                        | ((uint32_t)s_codes[base + 4u] << 12)
                        | ((uint32_t)s_codes[base + 5u] << 15)
                        | ((uint32_t)s_codes[base + 6u] << 18)
                        | ((uint32_t)s_codes[base + 7u] << 21);
            uint8_t *edst = b_exp3 + (size_t)t * XENO_CSA2_EXP3_BYTES + tid * 3u;
            edst[0] = (uint8_t)(p3 & 0xFFu);
            edst[1] = (uint8_t)((p3 >> 8) & 0xFFu);
            edst[2] = (uint8_t)((p3 >> 16) & 0xFFu);

            uint32_t p4 = (uint32_t)s_sm[base + 0u]
                        | ((uint32_t)s_sm[base + 1u] << 4)
                        | ((uint32_t)s_sm[base + 2u] << 8)
                        | ((uint32_t)s_sm[base + 3u] << 12)
                        | ((uint32_t)s_sm[base + 4u] << 16)
                        | ((uint32_t)s_sm[base + 5u] << 20)
                        | ((uint32_t)s_sm[base + 6u] << 24)
                        | ((uint32_t)s_sm[base + 7u] << 28);
            ((uint32_t *)(b_sm4 + (size_t)t * XENO_CSA2_SM4_BYTES))[tid] = p4;
        }
        if (tid < XENO_CSA2_SCALES_B) {
            b_sc[(size_t)t * XENO_CSA2_SCALES_B + tid] = in_sc[tid];
        }
        if (tid < XENO_CSA2_DROPE) {
            b_kpe[(size_t)t * XENO_CSA2_DROPE + tid] = in_kpe[tid];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        d_esc_cnt[b] = s_esc_cnt;
        if (d_esc_overflow) d_esc_overflow[b] = s_esc_ovf;
    }
}

extern "C" __global__ void xeno_csa2_splitzip_fp8_decode_kernel(
    const uint8_t  *__restrict__ d_exp3,         /* [B, max_seq, 168] */
    const uint8_t  *__restrict__ d_sm4,          /* [B, max_seq, 224] */
    const uint8_t  *__restrict__ d_code_to_exp,  /* [8] */
    const uint32_t *__restrict__ d_esc_pos,      /* [B, esc_cap] */
    const uint8_t  *__restrict__ d_esc_exp,      /* [B, esc_cap] */
    const uint32_t *__restrict__ d_esc_cnt,      /* [B] */
    uint32_t seq_len,
    uint32_t max_seq,
    uint32_t esc_cap,
    uint8_t        *__restrict__ d_out_fp8       /* [B, max_seq, 448] */
) {
    uint32_t t = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t g = threadIdx.x;
    if (t >= seq_len || g >= XENO_CSA2_GROUPS8) return;

    __shared__ uint8_t s_c2e[8];
    if (g < 8u) s_c2e[g] = d_code_to_exp[g];
    __syncthreads();

    const uint8_t *esrc = d_exp3 + ((size_t)b * (size_t)max_seq + (size_t)t) * XENO_CSA2_EXP3_BYTES + g * 3u;
    uint32_t p3 = (uint32_t)esrc[0] | ((uint32_t)esrc[1] << 8) | ((uint32_t)esrc[2] << 16);
    uint32_t p4 = ((const uint32_t *)(d_sm4 + ((size_t)b * (size_t)max_seq + (size_t)t) * XENO_CSA2_SM4_BYTES))[g];

    const uint32_t *ep = d_esc_pos + (size_t)b * (size_t)esc_cap;
    const uint8_t  *ee = d_esc_exp + (size_t)b * (size_t)esc_cap;
    uint32_t ec = d_esc_cnt[b];
    uint8_t *dst = d_out_fp8 + ((size_t)b * (size_t)max_seq + (size_t)t) * XENO_CSA2_NOPE + g * 8u;

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t c = (p3 >> (3u * i)) & 0x07u;
        uint32_t sm = (p4 >> (4u * i)) & 0x0Fu;
        uint32_t idx = t * XENO_CSA2_NOPE + g * 8u + i;
        uint8_t e = (c == XENO_CSA2_ESC_FP8 && ec > 0u)
            ? xeno_csa2_lookup_esc(ep, ee, ec, idx)
            : s_c2e[c];
        dst[i] = (uint8_t)(((sm & 0x08u) << 4) | ((uint32_t)(e & 0x0Fu) << 3) | (sm & 0x07u));
    }
}

extern "C" __global__ void xeno_csa2_splitzip_fp8_attend_splitk_kernel(
    const float    *__restrict__ d_q_nope,
    const float    *__restrict__ d_q_pe,
    const uint8_t  *__restrict__ d_exp3,
    const uint8_t  *__restrict__ d_sm4,
    const uint8_t  *__restrict__ d_ue8m0,
    const uint16_t *__restrict__ d_kpe_bf16,
    const uint8_t  *__restrict__ d_code_to_exp,
    const uint32_t *__restrict__ d_esc_pos,
    const uint8_t  *__restrict__ d_esc_exp,
    const uint32_t *__restrict__ d_esc_cnt,
    uint32_t esc_cap,
    const int32_t  *__restrict__ d_active_tokens,
    uint32_t n_active,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o,
    float          *__restrict__ d_part_m,
    float          *__restrict__ d_part_l
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base = blockIdx.y * XENO_CSA2_GTILE;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t d0 = tid * 4u;
    int active_dim = (tid < XENO_CSA2_ACTIVE_THR);
    uint32_t tile = active_dim ? (tid >> 4) : 0u;
    uint32_t g_idx = active_dim ? (tid >> 1) : 0u;  /* 0..55 (2 threads per 8-elem group) */
    uint32_t half_bit = tid & 1u;                   /* 0 = elems 0..3, 1 = elems 4..7 */
    uint32_t g_count = (h_base + XENO_CSA2_GTILE <= Hq) ? XENO_CSA2_GTILE : (Hq - h_base);

    __shared__ uint8_t s_c2e[8];
    __shared__ float s_qpe[XENO_CSA2_GTILE][XENO_CSA2_DROPE];
    __shared__ float s_red[4][XENO_CSA2_GTILE];
    __shared__ float s_m[XENO_CSA2_GTILE];
    __shared__ float s_l[XENO_CSA2_GTILE];
    __shared__ float s_alpha[XENO_CSA2_GTILE];
    __shared__ float s_beta[XENO_CSA2_GTILE];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_ec;

    if (tid < 8u) s_c2e[tid] = d_code_to_exp[tid];
    if (tid < XENO_CSA2_GTILE) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0u) {
        s_ec = d_esc_cnt[b];
        if (d_active_tokens != nullptr) {
            s_total = n_active;
        } else {
            int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)seq_len_val;
            uint32_t sl = (cur < 0) ? 0u : (uint32_t)cur;
            s_total = (sl > max_seq) ? max_seq : sl;
        }
    }

    float qn[XENO_CSA2_GTILE][4];
    float o_acc[XENO_CSA2_GTILE][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_CSA2_GTILE; ++g) {
        if (g < g_count && active_dim) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_NOPE + d0;
            qn[g][0] = qg[0]; qn[g][1] = qg[1]; qn[g][2] = qg[2]; qn[g][3] = qg[3];
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        if (g < g_count && tid < XENO_CSA2_DROPE) {
            s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_DROPE + tid];
        }
        o_acc[g][0] = 0.0f; o_acc[g][1] = 0.0f; o_acc[g][2] = 0.0f; o_acc[g][3] = 0.0f;
    }
    __syncthreads();

    uint32_t total = s_total;
    uint32_t ec = s_ec;
    uint32_t per_split = (total + num_splits - 1u) / num_splits;
    if (per_split == 0u) per_split = 1u;
    uint32_t i_lo = split_id * per_split;
    uint32_t i_hi = i_lo + per_split;
    if (i_hi > total) i_hi = total;

    const uint8_t  *b_exp3 = d_exp3     + (size_t)b * (size_t)max_seq * XENO_CSA2_EXP3_BYTES;
    const uint8_t  *b_sm4  = d_sm4      + (size_t)b * (size_t)max_seq * XENO_CSA2_SM4_BYTES;
    const uint8_t  *b_sc   = d_ue8m0    + (size_t)b * (size_t)max_seq * XENO_CSA2_SCALES_B;
    const uint16_t *b_kp   = d_kpe_bf16 + (size_t)b * (size_t)max_seq * XENO_CSA2_DROPE;
    const uint32_t *b_ep   = d_esc_pos  + (size_t)b * (size_t)esc_cap;
    const uint8_t  *b_ee   = d_esc_exp  + (size_t)b * (size_t)esc_cap;
    const int32_t  *b_act  = d_active_tokens ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    for (uint32_t idx = i_lo; idx < i_hi; ++idx) {
        uint32_t t = b_act ? (uint32_t)b_act[idx] : idx;
        if (t >= max_seq) continue;

        float ck[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_dim) {
            const uint8_t *esrc = b_exp3 + (size_t)t * XENO_CSA2_EXP3_BYTES + g_idx * 3u;
            uint32_t p3 = (uint32_t)esrc[0] | ((uint32_t)esrc[1] << 8) | ((uint32_t)esrc[2] << 16);
            uint32_t p4 = ((const uint32_t *)(b_sm4 + (size_t)t * XENO_CSA2_SM4_BYTES))[g_idx];
            uint32_t shift3 = half_bit * 12u;
            uint32_t shift4 = half_bit * 16u;
            uint32_t c4 = (p3 >> shift3) & 0xFFFu;
            uint32_t sm16 = (p4 >> shift4) & 0xFFFFu;
            float sc = xeno_csa2_pow2b(b_sc[(size_t)t * XENO_CSA2_SCALES_B + tile]);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t c = (c4 >> (3u * i)) & 0x07u;
                uint32_t sm = (sm16 >> (4u * i)) & 0x0Fu;
                uint8_t e = (c == XENO_CSA2_ESC_FP8 && ec > 0u)
                    ? xeno_csa2_lookup_esc(b_ep, b_ee, ec, t * XENO_CSA2_NOPE + d0 + i)
                    : s_c2e[c];
                uint8_t fp8 = (uint8_t)(((sm & 0x08u) << 4) | ((uint32_t)(e & 0x0Fu) << 3) | (sm & 0x07u));
                ck[i] = xeno_csa2_e4m3_to_f32(fp8) * sc;
            }
        }
        float kpe_val = (tid < XENO_CSA2_DROPE)
            ? xeno_csa2_bf16_to_f32(b_kp[(size_t)t * XENO_CSA2_DROPE + tid])
            : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = active_dim ? fmaf(qn[g][0], ck[0], 0.0f) : 0.0f;
            if (active_dim) {
                acc = fmaf(qn[g][1], ck[1], acc);
                acc = fmaf(qn[g][2], ck[2], acc);
                acc = fmaf(qn[g][3], ck[3], acc);
            }
            if (tid < XENO_CSA2_DROPE) {
                acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            }
            acc = xeno_csa2_warp_sum(acc);
            if (lane == 0u) s_red[wid][g] = acc;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float score = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * scale;
                float m_old = s_m[g];
                float l_old = s_l[g];
                float m_new = fmaxf(m_old, score);
                float alpha = (l_old == 0.0f) ? 0.0f : expf(m_old - m_new);
                float beta  = expf(score - m_new);
                s_alpha[g] = alpha;
                s_beta[g]  = beta;
                s_m[g]     = m_new;
                s_l[g]     = l_old * alpha + beta;
            }
        }
        __syncthreads();

        if (active_dim) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float a = s_alpha[g];
                float bt = s_beta[g];
                o_acc[g][0] = fmaf(ck[0], bt, o_acc[g][0] * a);
                o_acc[g][1] = fmaf(ck[1], bt, o_acc[g][1] * a);
                o_acc[g][2] = fmaf(ck[2], bt, o_acc[g][2] * a);
                o_acc[g][3] = fmaf(ck[3], bt, o_acc[g][3] * a);
            }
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
        if (active_dim) {
            float *po = d_part_o + sm_idx * XENO_CSA2_NOPE + d0;
            po[0] = o_acc[g][0]; po[1] = o_acc[g][1]; po[2] = o_acc[g][2]; po[3] = o_acc[g][3];
        }
    }
}

/* ============================================================================
 * 3. Opt-In MAX-SPEED CSA2 Q4-SPEAR 448+64 (368 B/tok, -37.0% vs 584 B/tok)
 *    - 224 B LUT-free cubic Q4 + 16 B (7 x FP16 scales + 1 pad) + 128 B BF16 RoPE
 * ========================================================================== */

extern "C" __global__ void xeno_csa2_q4_spear_append_kernel(
    const uint8_t  *__restrict__ d_in_fp8,   /* [B, n_new, 448] */
    const uint8_t  *__restrict__ d_in_ue8m0, /* [B, n_new, 8] */
    const uint16_t *__restrict__ d_in_kpe,   /* [B, n_new, 64] */
    uint32_t n_new,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t t_start_val,
    uint32_t max_seq,
    uint8_t        *__restrict__ d_q4,       /* [B, max_seq, 224] */
    __half         *__restrict__ d_q4_sc,    /* [B, max_seq, 8] */
    uint16_t       *__restrict__ d_kpe_cache /* [B, max_seq, 64] */
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    int active_dim = (tid < XENO_CSA2_ACTIVE_THR);
    uint32_t grp = tid >> 4; /* 0..6 active; 7 dummy half-warp of warp 3 */

    int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
    uint32_t t_start = (cur < 0) ? 0u : (uint32_t)cur;

    uint8_t  *b_q4 = d_q4        + (size_t)b * (size_t)max_seq * XENO_CSA2_Q4_BYTES;
    __half   *b_sc = d_q4_sc     + (size_t)b * (size_t)max_seq * XENO_CSA2_Q4_SC_HALF;
    uint16_t *b_kp = d_kpe_cache + (size_t)b * (size_t)max_seq * XENO_CSA2_DROPE;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        if (t >= max_seq) break;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active_dim) {
            const uint8_t *in_fp8 = d_in_fp8 + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_NOPE;
            const uint8_t *in_sc  = d_in_ue8m0 + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_SCALES_B;
            uint32_t w4 = ((const uint32_t *)in_fp8)[tid];
            float sc = xeno_csa2_pow2b(in_sc[grp]);
            v0 = xeno_csa2_e4m3_to_f32((uint8_t)(w4 & 0xFFu)) * sc;
            v1 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 8) & 0xFFu)) * sc;
            v2 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 16) & 0xFFu)) * sc;
            v3 = xeno_csa2_e4m3_to_f32((uint8_t)((w4 >> 24) & 0xFFu)) * sc;
        }
        float amax = active_dim ? fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) : 0.0f;
        /* Uniform half-warp reduction (16 threads = 64 dims) across all 32 lanes. */
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }

        if (active_dim) {
            float inv_sc = (amax > 1.0e-12f) ? (1.0f / amax) : 0.0f;
            uint8_t q0 = xeno_spear_quant4_norm_u8(v0, inv_sc);
            uint8_t q1 = xeno_spear_quant4_norm_u8(v1, inv_sc);
            uint8_t q2 = xeno_spear_quant4_norm_u8(v2, inv_sc);
            uint8_t q3 = xeno_spear_quant4_norm_u8(v3, inv_sc);
            uint16_t packed = (uint16_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4) |
                                         ((q2 & 0x0Fu) << 8) | ((q3 & 0x0Fu) << 12));
            ((uint16_t *)(b_q4 + (size_t)t * XENO_CSA2_Q4_BYTES))[tid] = packed;
            if ((tid & 15u) == 0u) {
                b_sc[(size_t)t * XENO_CSA2_Q4_SC_HALF + grp] = __float2half(amax);
            }
        } else if (tid == XENO_CSA2_ACTIVE_THR) {
            b_sc[(size_t)t * XENO_CSA2_Q4_SC_HALF + 7u] = __float2half(0.0f);
        }
        if (tid < XENO_CSA2_DROPE) {
            b_kp[(size_t)t * XENO_CSA2_DROPE + tid] =
                d_in_kpe[((size_t)b * (size_t)n_new + (size_t)nt) * XENO_CSA2_DROPE + tid];
        }
    }
}

extern "C" __global__ void xeno_csa2_q4_spear_attend_splitk_kernel(
    const float    *__restrict__ d_q_nope,
    const float    *__restrict__ d_q_pe,
    const uint8_t  *__restrict__ d_q4,
    const __half   *__restrict__ d_q4_sc,
    const uint16_t *__restrict__ d_kpe_bf16,
    const int32_t  *__restrict__ d_active_tokens,
    uint32_t n_active,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o,
    float          *__restrict__ d_part_m,
    float          *__restrict__ d_part_l
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base = blockIdx.y * XENO_CSA2_GTILE;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t d0 = tid * 4u;
    int active_dim = (tid < XENO_CSA2_ACTIVE_THR);
    uint32_t grp = active_dim ? (tid >> 4) : 0u;
    uint32_t g_count = (h_base + XENO_CSA2_GTILE <= Hq) ? XENO_CSA2_GTILE : (Hq - h_base);

    __shared__ float s_qpe[XENO_CSA2_GTILE][XENO_CSA2_DROPE];
    __shared__ float s_red[4][XENO_CSA2_GTILE];
    __shared__ float s_m[XENO_CSA2_GTILE];
    __shared__ float s_l[XENO_CSA2_GTILE];
    __shared__ float s_alpha[XENO_CSA2_GTILE];
    __shared__ float s_beta[XENO_CSA2_GTILE];
    __shared__ uint32_t s_total;

    if (tid < XENO_CSA2_GTILE) {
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

    float qn[XENO_CSA2_GTILE][4];
    float o_acc[XENO_CSA2_GTILE][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_CSA2_GTILE; ++g) {
        if (g < g_count && active_dim) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_NOPE + d0;
            qn[g][0] = qg[0]; qn[g][1] = qg[1]; qn[g][2] = qg[2]; qn[g][3] = qg[3];
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        if (g < g_count && tid < XENO_CSA2_DROPE) {
            s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_DROPE + tid];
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

    const uint8_t  *b_q4 = d_q4       + (size_t)b * (size_t)max_seq * XENO_CSA2_Q4_BYTES;
    const __half   *b_sc = d_q4_sc    + (size_t)b * (size_t)max_seq * XENO_CSA2_Q4_SC_HALF;
    const uint16_t *b_kp = d_kpe_bf16 + (size_t)b * (size_t)max_seq * XENO_CSA2_DROPE;
    const int32_t  *b_act = d_active_tokens ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    for (uint32_t idx = i_lo; idx < i_hi; ++idx) {
        uint32_t t = b_act ? (uint32_t)b_act[idx] : idx;
        if (t >= max_seq) continue;

        float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f, ck3 = 0.0f;
        if (active_dim) {
            uint16_t p = ((const uint16_t *)(b_q4 + (size_t)t * XENO_CSA2_Q4_BYTES))[tid];
            float sc = __half2float(b_sc[(size_t)t * XENO_CSA2_Q4_SC_HALF + grp]);
            ck0 = xeno_spear_dequant4_norm_f32((uint32_t)(p & 0x0Fu), sc);
            ck1 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 4) & 0x0Fu), sc);
            ck2 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 8) & 0x0Fu), sc);
            ck3 = xeno_spear_dequant4_norm_f32((uint32_t)((p >> 12) & 0x0Fu), sc);
        }
        float kpe_val = (tid < XENO_CSA2_DROPE)
            ? xeno_csa2_bf16_to_f32(b_kp[(size_t)t * XENO_CSA2_DROPE + tid])
            : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = active_dim ? fmaf(qn[g][0], ck0, 0.0f) : 0.0f;
            if (active_dim) {
                acc = fmaf(qn[g][1], ck1, acc);
                acc = fmaf(qn[g][2], ck2, acc);
                acc = fmaf(qn[g][3], ck3, acc);
            }
            if (tid < XENO_CSA2_DROPE) {
                acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            }
            acc = xeno_csa2_warp_sum(acc);
            if (lane == 0u) s_red[wid][g] = acc;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float score = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * scale;
                float m_old = s_m[g];
                float l_old = s_l[g];
                float m_new = fmaxf(m_old, score);
                float alpha = (l_old == 0.0f) ? 0.0f : expf(m_old - m_new);
                float beta  = expf(score - m_new);
                s_alpha[g] = alpha;
                s_beta[g]  = beta;
                s_m[g]     = m_new;
                s_l[g]     = l_old * alpha + beta;
            }
        }
        __syncthreads();

        if (active_dim) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float a = s_alpha[g];
                float bt = s_beta[g];
                o_acc[g][0] = fmaf(ck0, bt, o_acc[g][0] * a);
                o_acc[g][1] = fmaf(ck1, bt, o_acc[g][1] * a);
                o_acc[g][2] = fmaf(ck2, bt, o_acc[g][2] * a);
                o_acc[g][3] = fmaf(ck3, bt, o_acc[g][3] * a);
            }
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
        if (active_dim) {
            float *po = d_part_o + sm_idx * XENO_CSA2_NOPE + d0;
            po[0] = o_acc[g][0]; po[1] = o_acc[g][1]; po[2] = o_acc[g][2]; po[3] = o_acc[g][3];
        }
    }
}

/* ============================================================================
 * 4. C ABI Launch Wrappers (explicit stream_ptr, zero internal allocations)
 * ========================================================================== */

extern "C" int xeno_cuda_csa2_splitzip_fp8_append(
    const uint8_t *d_in_fp8,
    const uint8_t *d_in_ue8m0,
    const uint16_t *d_in_kpe,
    uint32_t n_new,
    int32_t *d_cur_seq,
    uint32_t t_start_val,
    int update_cur_seq,
    uint32_t max_seq,
    const uint8_t *d_exp_to_code,
    uint8_t *d_exp3,
    uint8_t *d_sm4,
    uint8_t *d_ue8m0_cache,
    uint16_t *d_kpe_cache,
    uint32_t *d_esc_pos,
    uint8_t *d_esc_exp,
    uint32_t *d_esc_cnt,
    uint32_t *d_esc_overflow,
    uint32_t esc_cap,
    uint32_t B,
    void *stream_ptr
) {
    if (!d_in_fp8 || !d_in_ue8m0 || !d_in_kpe || !d_exp_to_code || !d_exp3 || !d_sm4 ||
        !d_ue8m0_cache || !d_kpe_cache || !d_esc_pos || !d_esc_exp || !d_esc_cnt ||
        B == 0u || max_seq == 0u || n_new == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_csa2_splitzip_fp8_append_kernel<<<B, 128u, 0, stream>>>(
        d_in_fp8, d_in_ue8m0, d_in_kpe, n_new, d_cur_seq, t_start_val, max_seq,
        d_exp_to_code, d_exp3, d_sm4, d_ue8m0_cache, d_kpe_cache,
        d_esc_pos, d_esc_exp, d_esc_cnt, d_esc_overflow, esc_cap
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (d_cur_seq && update_cur_seq) {
        xeno_csa2_inc_cur_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_csa2_splitzip_fp8_decode(
    const uint8_t *d_exp3,
    const uint8_t *d_sm4,
    const uint8_t *d_code_to_exp,
    const uint32_t *d_esc_pos,
    const uint8_t *d_esc_exp,
    const uint32_t *d_esc_cnt,
    uint32_t seq_len,
    uint32_t max_seq,
    uint32_t esc_cap,
    uint32_t B,
    uint8_t *d_out_fp8,
    void *stream_ptr
) {
    if (!d_exp3 || !d_sm4 || !d_code_to_exp || !d_esc_pos || !d_esc_exp || !d_esc_cnt ||
        !d_out_fp8 || B == 0u || seq_len == 0u || max_seq == 0u || seq_len > max_seq) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(seq_len, B);
    xeno_csa2_splitzip_fp8_decode_kernel<<<grid, XENO_CSA2_GROUPS8, 0, stream>>>(
        d_exp3, d_sm4, d_code_to_exp, d_esc_pos, d_esc_exp, d_esc_cnt,
        seq_len, max_seq, esc_cap, d_out_fp8
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_csa2_fp8_attend_splitk_f32(
    const float *d_q_nope,
    const float *d_q_pe,
    const uint8_t *d_nope_fp8,
    const uint8_t *d_ue8m0,
    const uint16_t *d_kpe_bf16,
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
    if (!d_q_nope || !d_q_pe || !d_nope_fp8 || !d_ue8m0 || !d_kpe_bf16 ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || max_seq == 0u || num_splits == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(num_splits, (Hq + XENO_CSA2_GTILE - 1u) / XENO_CSA2_GTILE, B);
    xeno_csa2_fp8_attend_splitk_kernel<<<grid, 128u, 0, stream>>>(
        d_q_nope, d_q_pe, d_nope_fp8, d_ue8m0, d_kpe_bf16,
        d_active_tokens, n_active, d_cur_seq, seq_len_val, max_seq,
        Hq, num_splits, scale, d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 rgrid(Hq, B);
    xeno_csa2_reduce_kernel<<<rgrid, 128u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, num_splits, d_out
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_csa2_splitzip_fp8_attend_splitk_f32(
    const float *d_q_nope,
    const float *d_q_pe,
    const uint8_t *d_exp3,
    const uint8_t *d_sm4,
    const uint8_t *d_ue8m0,
    const uint16_t *d_kpe_bf16,
    const uint8_t *d_code_to_exp,
    const uint32_t *d_esc_pos,
    const uint8_t *d_esc_exp,
    const uint32_t *d_esc_cnt,
    uint32_t esc_cap,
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
    if (!d_q_nope || !d_q_pe || !d_exp3 || !d_sm4 || !d_ue8m0 || !d_kpe_bf16 ||
        !d_code_to_exp || !d_esc_pos || !d_esc_exp || !d_esc_cnt ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || max_seq == 0u || num_splits == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(num_splits, (Hq + XENO_CSA2_GTILE - 1u) / XENO_CSA2_GTILE, B);
    xeno_csa2_splitzip_fp8_attend_splitk_kernel<<<grid, 128u, 0, stream>>>(
        d_q_nope, d_q_pe, d_exp3, d_sm4, d_ue8m0, d_kpe_bf16,
        d_code_to_exp, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
        d_active_tokens, n_active, d_cur_seq, seq_len_val, max_seq,
        Hq, num_splits, scale, d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 rgrid(Hq, B);
    xeno_csa2_reduce_kernel<<<rgrid, 128u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, num_splits, d_out
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_csa2_q4_spear_append(
    const uint8_t *d_in_fp8,
    const uint8_t *d_in_ue8m0,
    const uint16_t *d_in_kpe,
    uint32_t n_new,
    int32_t *d_cur_seq,
    uint32_t t_start_val,
    int update_cur_seq,
    uint32_t max_seq,
    uint8_t *d_q4,
    void *d_q4_sc,
    uint16_t *d_kpe_cache,
    uint32_t B,
    void *stream_ptr
) {
    if (!d_in_fp8 || !d_in_ue8m0 || !d_in_kpe || !d_q4 || !d_q4_sc || !d_kpe_cache ||
        B == 0u || max_seq == 0u || n_new == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_csa2_q4_spear_append_kernel<<<B, 128u, 0, stream>>>(
        d_in_fp8, d_in_ue8m0, d_in_kpe, n_new, d_cur_seq, t_start_val, max_seq,
        d_q4, (__half *)d_q4_sc, d_kpe_cache
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (d_cur_seq && update_cur_seq) {
        xeno_csa2_inc_cur_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_csa2_q4_spear_attend_splitk_f32(
    const float *d_q_nope,
    const float *d_q_pe,
    const uint8_t *d_q4,
    const void *d_q4_sc,
    const uint16_t *d_kpe_bf16,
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
    if (!d_q_nope || !d_q_pe || !d_q4 || !d_q4_sc || !d_kpe_bf16 ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || max_seq == 0u || num_splits == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid(num_splits, (Hq + XENO_CSA2_GTILE - 1u) / XENO_CSA2_GTILE, B);
    xeno_csa2_q4_spear_attend_splitk_kernel<<<grid, 128u, 0, stream>>>(
        d_q_nope, d_q_pe, d_q4, (const __half *)d_q4_sc, d_kpe_bf16,
        d_active_tokens, n_active, d_cur_seq, seq_len_val, max_seq,
        Hq, num_splits, scale, d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 rgrid(Hq, B);
    xeno_csa2_reduce_kernel<<<rgrid, 128u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, num_splits, d_out
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * 5. Standalone JSON Benchmark Driver (-DXENO_DSV41_CSA2_MAIN)
 *    Bounded cudaMalloc only (< 64 MiB peak VRAM), emits JSON to stdout.
 * ========================================================================== */

#ifdef XENO_DSV41_CSA2_MAIN

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CSA2_CUDA_CHECK(expr) do { \
    cudaError_t err__ = (expr); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

static uint32_t csa2_xs32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float csa2_randn(uint32_t *s) {
    float u1 = ((float)(csa2_xs32(s) & 0xFFFFFFu) + 1.0f) / 16777218.0f;
    float u2 = ((float)(csa2_xs32(s) & 0xFFFFFFu)) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static uint8_t csa2_host_f32_to_e4m3(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax == 0.0f) return (uint8_t)sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < (1.0f / 64.0f)) {
        int m = (int)(ax * 512.0f + 0.5f);
        if (m > 7) m = 7;
        return (uint8_t)(sign | (uint32_t)m);
    }
    int e = 0;
    float frac = frexpf(ax, &e); /* ax = frac * 2^e, 0.5 <= frac < 1.0 */
    int exp_f = e - 1 + 7;
    int mant = (int)((frac * 2.0f - 1.0f) * 8.0f + 0.5f);
    if (mant >= 8) { mant = 0; exp_f++; }
    if (exp_f >= 15) return (uint8_t)(sign | 0x7Eu);
    if (exp_f <= 0) return (uint8_t)sign;
    return (uint8_t)(sign | ((uint32_t)exp_f << 3) | (uint32_t)mant);
}

static double csa2_cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    double denom = sqrt(na * nb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

template <typename Fn>
static float csa2_time_ms(Fn fn, int warmup, int iters) {
    cudaEvent_t st, en;
    CSA2_CUDA_CHECK(cudaEventCreate(&st));
    CSA2_CUDA_CHECK(cudaEventCreate(&en));
    for (int i = 0; i < warmup; ++i) fn();
    CSA2_CUDA_CHECK(cudaDeviceSynchronize());
    CSA2_CUDA_CHECK(cudaEventRecord(st));
    for (int i = 0; i < iters; ++i) fn();
    CSA2_CUDA_CHECK(cudaEventRecord(en));
    CSA2_CUDA_CHECK(cudaEventSynchronize(en));
    float ms = 0.0f;
    CSA2_CUDA_CHECK(cudaEventElapsedTime(&ms, st, en));
    CSA2_CUDA_CHECK(cudaEventDestroy(st));
    CSA2_CUDA_CHECK(cudaEventDestroy(en));
    return ms / (float)iters;
}

int main(void) {
    cudaDeviceProp prop;
    CSA2_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const uint32_t B = 1u;
    const uint32_t T_max = 16384u;
    const uint32_t esc_cap = 262144u;
    uint32_t rng = 0xD541C5A2u;

    /* Synthesize realistic E4M3 + UE8M0 + BF16 RoPE CSA2 rows */
    std::vector<uint8_t> h_fp8((size_t)T_max * XENO_CSA2_NOPE);
    std::vector<uint8_t> h_sc((size_t)T_max * XENO_CSA2_SCALES_B, 0u);
    std::vector<uint16_t> h_kpe((size_t)T_max * XENO_CSA2_DROPE);
    uint64_t exp_hist[16];
    memset(exp_hist, 0, sizeof(exp_hist));

    for (uint32_t t = 0u; t < T_max; ++t) {
        for (uint32_t tile = 0u; tile < XENO_CSA2_TILES; ++tile) {
            float vals[XENO_CSA2_TILE_SZ];
            float amax = 0.0f;
            for (uint32_t j = 0u; j < XENO_CSA2_TILE_SZ; ++j) {
                float v = csa2_randn(&rng) * 0.45f;
                /* Occasional heavy-tail outlier inside tile */
                if ((csa2_xs32(&rng) & 255u) == 0u) v *= 6.0f;
                vals[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            int e_s = 0;
            frexpf(fmaxf(amax / 448.0f, 1e-12f), &e_s);
            int ue = e_s + 127;
            if (ue < 1) ue = 1;
            if (ue > 254) ue = 254;
            h_sc[(size_t)t * XENO_CSA2_SCALES_B + tile] = (uint8_t)ue;
            float inv_s = ldexpf(1.0f, 127 - ue);
            for (uint32_t j = 0u; j < XENO_CSA2_TILE_SZ; ++j) {
                uint8_t u = csa2_host_f32_to_e4m3(vals[j] * inv_s);
                h_fp8[(size_t)t * XENO_CSA2_NOPE + tile * XENO_CSA2_TILE_SZ + j] = u;
                exp_hist[(u >> 3) & 0x0Fu]++;
            }
        }
        for (uint32_t j = 0u; j < XENO_CSA2_DROPE; ++j) {
            float v = csa2_randn(&rng) * 0.3f;
            uint32_t bits;
            memcpy(&bits, &v, 4);
            h_kpe[(size_t)t * XENO_CSA2_DROPE + j] = (uint16_t)(bits >> 16);
        }
    }

    /* Calibrate top-7 E4M3 4-bit exponent codebook (code 7 = escape). */
    uint8_t h_e2c[16], h_c2e[8];
    uint8_t used[16];
    memset(h_e2c, XENO_CSA2_ESC_FP8, 16);
    memset(h_c2e, 0, 8);
    memset(used, 0, 16);
    for (uint32_t c = 0u; c < XENO_CSA2_ESC_FP8; ++c) {
        uint64_t best = 0;
        int best_e = -1;
        for (int e = 0; e < 16; ++e) {
            if (!used[e] && exp_hist[e] > best) { best = exp_hist[e]; best_e = e; }
        }
        if (best_e >= 0) {
            used[best_e] = 1;
            h_e2c[best_e] = (uint8_t)c;
            h_c2e[c] = (uint8_t)best_e;
        }
    }

    uint8_t *d_in_fp8 = nullptr, *d_in_sc = nullptr, *d_dec_fp8 = nullptr;
    uint16_t *d_in_kpe = nullptr, *d_kpe_sz = nullptr, *d_kpe_q4 = nullptr;
    uint8_t *d_exp3 = nullptr, *d_sm4 = nullptr, *d_sc_sz = nullptr;
    uint8_t *d_e2c = nullptr, *d_c2e = nullptr, *d_esc_exp = nullptr;
    uint32_t *d_esc_pos = nullptr, *d_esc_cnt = nullptr, *d_esc_ovf = nullptr;
    uint8_t *d_q4 = nullptr;
    __half *d_q4_sc = nullptr;
    int32_t *d_act = nullptr;

    CSA2_CUDA_CHECK(cudaMalloc(&d_in_fp8, h_fp8.size()));
    CSA2_CUDA_CHECK(cudaMalloc(&d_dec_fp8, h_fp8.size()));
    CSA2_CUDA_CHECK(cudaMalloc(&d_in_sc, h_sc.size()));
    CSA2_CUDA_CHECK(cudaMalloc(&d_sc_sz, h_sc.size()));
    CSA2_CUDA_CHECK(cudaMalloc(&d_in_kpe, h_kpe.size() * 2));
    CSA2_CUDA_CHECK(cudaMalloc(&d_kpe_sz, h_kpe.size() * 2));
    CSA2_CUDA_CHECK(cudaMalloc(&d_kpe_q4, h_kpe.size() * 2));
    CSA2_CUDA_CHECK(cudaMalloc(&d_exp3, (size_t)T_max * XENO_CSA2_EXP3_BYTES));
    CSA2_CUDA_CHECK(cudaMalloc(&d_sm4, (size_t)T_max * XENO_CSA2_SM4_BYTES));
    CSA2_CUDA_CHECK(cudaMalloc(&d_e2c, 16));
    CSA2_CUDA_CHECK(cudaMalloc(&d_c2e, 8));
    CSA2_CUDA_CHECK(cudaMalloc(&d_esc_pos, (size_t)esc_cap * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_esc_exp, esc_cap));
    CSA2_CUDA_CHECK(cudaMalloc(&d_esc_cnt, 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_esc_ovf, 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_q4, (size_t)T_max * XENO_CSA2_Q4_BYTES));
    CSA2_CUDA_CHECK(cudaMalloc(&d_q4_sc, (size_t)T_max * XENO_CSA2_Q4_SC_HALF * 2));

    CSA2_CUDA_CHECK(cudaMemcpy(d_in_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemcpy(d_in_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemcpy(d_in_kpe, h_kpe.data(), h_kpe.size() * 2, cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemcpy(d_e2c, h_e2c, 16, cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemcpy(d_c2e, h_c2e, 8, cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemset(d_esc_cnt, 0, 4));
    CSA2_CUDA_CHECK(cudaMemset(d_esc_ovf, 0, 4));

    int rc = xeno_cuda_csa2_splitzip_fp8_append(
        d_in_fp8, d_in_sc, d_in_kpe, T_max, nullptr, 0u, 0, T_max,
        d_e2c, d_exp3, d_sm4, d_sc_sz, d_kpe_sz,
        d_esc_pos, d_esc_exp, d_esc_cnt, d_esc_ovf, esc_cap, B, nullptr
    );
    CSA2_CUDA_CHECK((cudaError_t)rc);
    rc = xeno_cuda_csa2_q4_spear_append(
        d_in_fp8, d_in_sc, d_in_kpe, T_max, nullptr, 0u, 0, T_max,
        d_q4, d_q4_sc, d_kpe_q4, B, nullptr
    );
    CSA2_CUDA_CHECK((cudaError_t)rc);
    rc = xeno_cuda_csa2_splitzip_fp8_decode(
        d_exp3, d_sm4, d_c2e, d_esc_pos, d_esc_exp, d_esc_cnt,
        T_max, T_max, esc_cap, B, d_dec_fp8, nullptr
    );
    CSA2_CUDA_CHECK((cudaError_t)rc);
    CSA2_CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t h_esc_cnt = 0u, h_esc_ovf = 0u;
    CSA2_CUDA_CHECK(cudaMemcpy(&h_esc_cnt, d_esc_cnt, 4, cudaMemcpyDeviceToHost));
    CSA2_CUDA_CHECK(cudaMemcpy(&h_esc_ovf, d_esc_ovf, 4, cudaMemcpyDeviceToHost));

    std::vector<uint8_t> h_dec(h_fp8.size());
    CSA2_CUDA_CHECK(cudaMemcpy(h_dec.data(), d_dec_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
    int memcmp_zero = (memcmp(h_fp8.data(), h_dec.data(), h_fp8.size()) == 0) ? 1 : 0;

    double raw_bytes_total = (double)T_max * (double)XENO_CSA2_RAW_BYTES;
    double sz_bytes_total  = (double)T_max * (double)(XENO_CSA2_EXP3_BYTES + XENO_CSA2_SM4_BYTES + XENO_CSA2_SCALES_B + XENO_CSA2_DROPE * 2u)
                           + (double)h_esc_cnt * 5.0;
    double q4_bytes_total  = (double)T_max * (double)(XENO_CSA2_Q4_BYTES + XENO_CSA2_Q4_SC_HALF * 2u + XENO_CSA2_DROPE * 2u);
    double sz_ratio = sz_bytes_total / raw_bytes_total;
    double q4_ratio = q4_bytes_total / raw_bytes_total;

    /* Prepare sparse top-k token list (n_active=2048 out of 16384, mimicking CSA2). */
    const uint32_t n_act = 2048u;
    std::vector<int32_t> h_act(n_act);
    for (uint32_t i = 0u; i < n_act; ++i) h_act[i] = (int32_t)(i * 8u + (csa2_xs32(&rng) & 7u));
    CSA2_CUDA_CHECK(cudaMalloc(&d_act, (size_t)n_act * 4));
    CSA2_CUDA_CHECK(cudaMemcpy(d_act, h_act.data(), (size_t)n_act * 4, cudaMemcpyHostToDevice));

    /* Allocate query & partial buffers for max config (Hq=128, splits=64). */
    const uint32_t max_Hq = 128u, max_splits = 64u;
    std::vector<float> h_qn((size_t)max_Hq * XENO_CSA2_NOPE), h_qp((size_t)max_Hq * XENO_CSA2_DROPE);
    for (auto &x : h_qn) x = csa2_randn(&rng) * 0.25f;
    for (auto &x : h_qp) x = csa2_randn(&rng) * 0.25f;

    float *d_qn = nullptr, *d_qp = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    float *d_out_b = nullptr, *d_out_s = nullptr, *d_out_q = nullptr;
    CSA2_CUDA_CHECK(cudaMalloc(&d_qn, h_qn.size() * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_qp, h_qp.size() * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_po, (size_t)max_Hq * max_splits * XENO_CSA2_NOPE * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_pm, (size_t)max_Hq * max_splits * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_pl, (size_t)max_Hq * max_splits * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_out_b, (size_t)max_Hq * XENO_CSA2_NOPE * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_out_s, (size_t)max_Hq * XENO_CSA2_NOPE * 4));
    CSA2_CUDA_CHECK(cudaMalloc(&d_out_q, (size_t)max_Hq * XENO_CSA2_NOPE * 4));
    CSA2_CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, cudaMemcpyHostToDevice));
    CSA2_CUDA_CHECK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4, cudaMemcpyHostToDevice));

    struct Cfg { uint32_t Hq, T, splits; int sparse; };
    Cfg cfgs[] = {
        {32u,  4096u,  32u, 0},
        {128u, 4096u,  32u, 0},
        {128u, 16384u, 64u, 0},
        {128u, 16384u, 32u, 1},
    };
    const float scale = 1.0f / sqrtf((float)XENO_CSA2_D);

    printf("{\n");
    printf("  \"status\": \"measured\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"zero_copy\": 0,\n");
    printf("  \"layout\": \"TensorFold DeepSeek-V4.1-Flash CSA2 (NOPE=448 + RoPE=64)\",\n");
    printf("  \"baseline_bytes_per_tok\": %u,\n", XENO_CSA2_RAW_BYTES);
    printf("  \"splitzip_fp8_bytes_per_tok_base\": 528,\n");
    printf("  \"q4_spear_bytes_per_tok\": 368,\n");
    printf("  \"escape_count\": %u,\n", h_esc_cnt);
    printf("  \"escape_overflow\": %s,\n", h_esc_ovf ? "true" : "false");
    printf("  \"splitzip_fp8_memcmp_zero\": %s,\n", memcmp_zero ? "true" : "false");
    printf("  \"splitzip_fp8_ratio\": %.5f,\n", sz_ratio);
    printf("  \"q4_spear_ratio\": %.5f,\n", q4_ratio);
    printf("  \"configs\": [\n");

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        Cfg c = cfgs[ci];
        const int32_t *act_ptr = c.sparse ? d_act : nullptr;
        uint32_t na = c.sparse ? n_act : 0u;
        int iters = (c.T >= 16384u && !c.sparse) ? 10 : 25;

        float base_ms = csa2_time_ms([&]() {
            xeno_cuda_csa2_fp8_attend_splitk_f32(
                d_qn, d_qp, d_in_fp8, d_in_sc, d_in_kpe, act_ptr, na,
                nullptr, c.T, T_max, B, c.Hq, c.splits, scale,
                d_po, d_pm, d_pl, d_out_b, nullptr
            );
        }, 5, iters);

        float sz_ms = csa2_time_ms([&]() {
            xeno_cuda_csa2_splitzip_fp8_attend_splitk_f32(
                d_qn, d_qp, d_exp3, d_sm4, d_sc_sz, d_kpe_sz,
                d_c2e, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
                act_ptr, na, nullptr, c.T, T_max, B, c.Hq, c.splits, scale,
                d_po, d_pm, d_pl, d_out_s, nullptr
            );
        }, 5, iters);

        float q4_ms = csa2_time_ms([&]() {
            xeno_cuda_csa2_q4_spear_attend_splitk_f32(
                d_qn, d_qp, d_q4, d_q4_sc, d_kpe_q4, act_ptr, na,
                nullptr, c.T, T_max, B, c.Hq, c.splits, scale,
                d_po, d_pm, d_pl, d_out_q, nullptr
            );
        }, 5, iters);

        size_t n_out = (size_t)c.Hq * XENO_CSA2_NOPE;
        std::vector<float> hb(n_out), hs(n_out), hq(n_out);
        CSA2_CUDA_CHECK(cudaMemcpy(hb.data(), d_out_b, n_out * 4, cudaMemcpyDeviceToHost));
        CSA2_CUDA_CHECK(cudaMemcpy(hs.data(), d_out_s, n_out * 4, cudaMemcpyDeviceToHost));
        CSA2_CUDA_CHECK(cudaMemcpy(hq.data(), d_out_q, n_out * 4, cudaMemcpyDeviceToHost));

        double max_err_sz = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            double e = fabs((double)hb[i] - (double)hs[i]);
            if (e > max_err_sz) max_err_sz = e;
        }
        double cos_q4 = csa2_cos_sim(hb.data(), hq.data(), n_out);
        double eff_toks = (double)(c.sparse ? n_act : c.T);
        double base_gbs = (eff_toks * 584.0) / (base_ms * 1e6);
        double sz_gbs   = (eff_toks * 584.0) / (sz_ms * 1e6);
        double q4_gbs   = (eff_toks * 584.0) / (q4_ms * 1e6);

        printf("    {\n");
        printf("      \"Hq\": %u, \"T\": %u, \"splits\": %u, \"sparse\": %s, \"n_active\": %u,\n",
               c.Hq, c.T, c.splits, c.sparse ? "true" : "false", c.sparse ? n_act : c.T);
        printf("      \"fp8_584b_us\": %.3f, \"fp8_584b_eff_gbs\": %.3f,\n", base_ms * 1000.0f, base_gbs);
        printf("      \"splitzip_fp8_528b_us\": %.3f, \"splitzip_fp8_speedup_x\": %.4f, \"splitzip_fp8_eff_gbs\": %.3f, \"splitzip_fp8_max_abs_err\": %.9g,\n",
               sz_ms * 1000.0f, base_ms / sz_ms, sz_gbs, max_err_sz);
        printf("      \"q4_spear_368b_us\": %.3f, \"q4_spear_speedup_x\": %.4f, \"q4_spear_eff_gbs\": %.3f, \"q4_spear_cos_sim\": %.6f\n",
               q4_ms * 1000.0f, base_ms / q4_ms, q4_gbs, cos_q4);
        printf("    }%s\n", (ci + 1 < sizeof(cfgs) / sizeof(cfgs[0])) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    cudaFree(d_in_fp8); cudaFree(d_dec_fp8); cudaFree(d_in_sc); cudaFree(d_sc_sz);
    cudaFree(d_in_kpe); cudaFree(d_kpe_sz); cudaFree(d_kpe_q4);
    cudaFree(d_exp3); cudaFree(d_sm4); cudaFree(d_e2c); cudaFree(d_c2e);
    cudaFree(d_esc_pos); cudaFree(d_esc_exp); cudaFree(d_esc_cnt); cudaFree(d_esc_ovf);
    cudaFree(d_q4); cudaFree(d_q4_sc); cudaFree(d_act);
    cudaFree(d_qn); cudaFree(d_qp); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
    cudaFree(d_out_b); cudaFree(d_out_s); cudaFree(d_out_q);
    return (memcmp_zero && !h_esc_ovf) ? 0 : 1;
}

#endif /* XENO_DSV41_CSA2_MAIN */
