/*
 * benchmarks/xeno_zipkv_cuda_bridge.cu
 *
 * Shared-library CUDA bridge for Tesla T4 (sm_75) GQA decode benchmarks:
 *   - Legacy per-Hq Split-K (xeno_cuda_append_bf16_heads,
 *     xeno_cuda_attend_gqa_splitk_f16) kept intact for backward compatibility.
 *   - Full-Stack T4 additions (MIT, bounded cudaMalloc only, ZERO
 *     cudaHostRegisterMapped, explicit stream_ptr on every entrypoint for
 *     clean torch.cuda.CUDAGraph capture):
 *       1. xeno_cuda_append_bf16_heads_v2: device-pointer cur_seq + online
 *          per-page (PAGE=16) FP32 min/max bounding boxes (k_lo, k_hi).
 *       2. xeno_cuda_attend_gqa_shared_splitk_f16: shared-Hkv CTA tiling
 *          (loads compressed K/V ONCE across G=Hq/Hkv query heads), vectorized
 *          loads (D=64: uint8 code/uint16 sm; D=128: uint16 code/uint32 sm),
 *          and certified GPU page-box Holder pruning.
 *       3. xeno_cuda_vocab_horizon_argmax_f16: exact 2-stage super-page
 *          (TILE=64) L2-ball Cauchy-Schwarz pruning for FP16 LM heads.
 *
 * Build on Colab T4:
 *   nvcc -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC -Icore/cuda \
 *        benchmarks/xeno_zipkv_cuda_bridge.cu -o /tmp/libxeno_zipkv_cuda.so
 *
 * STATUS:
 *   - Legacy v1/v2 bridge + Full-Stack v3 (append_v2, shared_splitk,
 *     vocab_horizon): verified_t4_sm75 (Tesla T4, PyTorch 2.14.1+cu130,
 *     git_sha 03b1d9d24e89654c701e1e850cd52754e642d13e,
 *     docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 ef392d1b0ab238a32e2f5dc2e250790cb1ace338d315ef2fb84aa889dd2a5650):
 *     Qwen2.5-0.5B E2E Graph 105.96 / 89.55 / 76.89 / 311.06 tok/s
 *     (2.901x / 2.278x / 2.525x / 1.035x vs FP16 SDPA, 64/64 & 384/384 exact
 *     greedy match, -120.5 to -1171.6 MB peak VRAM, 0 box violations,
 *     0 escape overflows). Honest bottlenecks: 1-stage L2-ball VH prunes
 *     1.6-1.83% (0.725x B=1, 0.096x B=8 vs cuBLAS FP16 lm_head); Holder
 *     cutoff=20 prunes 0.0%.
 *   - v4 addition (xeno_cuda_attend_gqa_splitk_vec_f16): unverified_no_gpu
 *     (vectorized per-Hq Split-K with d_cur_seq + stream_ptr; run on Colab T4).
 *
 * SPDX-License-Identifier: MIT
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "xeno_zipkv_cuda.cu"

#define XENO_ZKV_PAGE 16u
#define XENO_ZKV_MAX_G 8u
#define XENO_VH_TILE 64u

/* Sorted binary search only executed on the rare (<0.2%) escape code c == 15. */
__device__ __forceinline__ uint8_t xeno_zkv_lookup_esc(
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

__device__ __forceinline__ float xeno_zkv_decode_elem_f32(
    uint8_t c,
    uint8_t s,
    uint32_t idx,
    const uint8_t *__restrict__ s_c2e,
    const uint32_t *__restrict__ ep,
    const uint8_t *__restrict__ ee,
    uint32_t ec
) {
    uint8_t e = (c == XENO_ZKV_ESC_BF16 && ec > 0u)
        ? xeno_zkv_lookup_esc(ep, ee, ec, idx)
        : s_c2e[c];
    uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)e << 7) | (s & 0x7Fu));
    return xeno_zkv_bf16_bits_to_f32(bits);
}

__device__ __forceinline__ float xeno_zkv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/* ============================================================================
 * Legacy append + per-Hq Split-K (kept backward-compatible)
 * ========================================================================== */

extern "C" __global__ void xeno_zkv_append_bf16_heads_kernel(
    const uint16_t *__restrict__ d_in,
    uint32_t n_new,
    uint32_t t_start,
    uint32_t max_seq,
    uint32_t head_dim,
    const uint8_t *__restrict__ d_exp_to_code, /* [256] */
    uint8_t  *__restrict__ d_codes,
    uint8_t  *__restrict__ d_sm,
    uint32_t *__restrict__ d_esc_pos,
    uint8_t  *__restrict__ d_esc_exp,
    uint32_t *__restrict__ d_esc_cnt,
    uint32_t esc_cap
) {
    uint32_t bh = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (lane >= 32u) return;

    __shared__ uint8_t s_e2c[256];
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_e2c[i] = d_exp_to_code[i];
    }
    __syncwarp();

    size_t head_elems = (size_t)max_seq * (size_t)head_dim;
    size_t in_head = (size_t)bh * (size_t)n_new * (size_t)head_dim;
    uint8_t *h_codes = d_codes + (size_t)bh * (head_elems >> 1);
    uint8_t *h_sm = d_sm + (size_t)bh * head_elems;
    uint32_t *h_ep = d_esc_pos + (size_t)bh * (size_t)esc_cap;
    uint8_t *h_ee = d_esc_exp + (size_t)bh * (size_t)esc_cap;
    uint32_t esc_cnt = d_esc_cnt[bh];

    uint32_t pairs_per_tok = head_dim >> 1;
    uint32_t pair_rounds = (pairs_per_tok + 15u) / 16u;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        size_t in_base = in_head + (size_t)nt * (size_t)head_dim;
        size_t dst_base = (size_t)t * (size_t)head_dim;
        size_t code_base = (size_t)t * (size_t)pairs_per_tok;

        for (uint32_t r = 0u; r < pair_rounds; ++r) {
            uint32_t d = r * 32u + lane;
            int valid = (d < head_dim);
            uint8_t c = 0u;
            uint8_t e = 0u;
            if (valid) {
                uint16_t u = d_in[in_base + d];
                e = (uint8_t)((u >> 7) & 0xFFu);
                c = s_e2c[e];
                h_sm[dst_base + d] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
            }
            uint8_t c_odd = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)c, 1);
            if (valid && ((lane & 1u) == 0u)) {
                h_codes[code_base + (d >> 1)] = (uint8_t)((c & 0x0Fu) | ((c_odd & 0x0Fu) << 4));
            }
            uint32_t is_esc = (uint32_t)(valid && (c == XENO_ZKV_ESC_BF16));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (is_esc) {
                uint32_t before = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                uint32_t slot = esc_cnt + (uint32_t)__popc(mask & before);
                if (slot < esc_cap) {
                    h_ep[slot] = (uint32_t)(dst_base + d);
                    h_ee[slot] = e;
                }
            }
            esc_cnt += (uint32_t)__popc(mask);
        }
    }
    if (lane == 0u) {
        d_esc_cnt[bh] = (esc_cnt < esc_cap) ? esc_cnt : esc_cap;
    }
}

extern "C" __global__ void xeno_zipkv_attend_gqa_splitk_kernel(
    const __half *__restrict__ d_q,
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint32_t *__restrict__ d_k_esc_pos,
    const uint8_t *__restrict__ d_k_esc_exp,
    const uint32_t *__restrict__ d_k_esc_cnt,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint32_t *__restrict__ d_v_esc_pos,
    const uint8_t *__restrict__ d_v_esc_exp,
    const uint32_t *__restrict__ d_v_esc_cnt,
    const uint8_t *__restrict__ d_k_c2e,
    const uint8_t *__restrict__ d_v_c2e,
    uint32_t n_tokens,
    uint32_t max_seq,
    uint32_t head_dim,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t esc_cap,
    float scale,
    float *__restrict__ d_partial_m,
    float *__restrict__ d_partial_l,
    float *__restrict__ d_partial_out
) {
    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_wout = smem + head_dim;
    __shared__ uint8_t s_kc2e[16];
    __shared__ uint8_t s_vc2e[16];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    uint32_t bhq = blockIdx.y;
    uint32_t b = bhq / Hq;
    uint32_t hq = bhq - b * Hq;
    uint32_t g = Hq / Hkv;
    uint32_t hkv = hq / g;
    uint32_t bhkv = b * Hkv + hkv;

    if (threadIdx.x < 16u) {
        s_kc2e[threadIdx.x] = d_k_c2e[threadIdx.x];
        s_vc2e[threadIdx.x] = d_v_c2e[threadIdx.x];
    }
    const __half *q_ptr = d_q + (size_t)bhq * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = __half2float(q_ptr[d]);
    }
    for (uint32_t i = threadIdx.x; i < 4u * head_dim; i += blockDim.x) {
        s_wout[i] = 0.0f;
    }
    __syncthreads();

    size_t head_elems = (size_t)max_seq * (size_t)head_dim;
    const uint8_t *k_codes = d_k_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *k_sm = d_k_sm + (size_t)bhkv * head_elems;
    const uint32_t *k_ep = d_k_esc_pos + (size_t)bhkv * (size_t)esc_cap;
    const uint8_t *k_ee = d_k_esc_exp + (size_t)bhkv * (size_t)esc_cap;
    uint32_t k_ec = d_k_esc_cnt[bhkv];

    const uint8_t *v_codes = d_v_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *v_sm = d_v_sm + (size_t)bhkv * head_elems;
    const uint32_t *v_ep = d_v_esc_pos + (size_t)bhkv * (size_t)esc_cap;
    const uint8_t *v_ee = d_v_esc_exp + (size_t)bhkv * (size_t)esc_cap;
    uint32_t v_ec = d_v_esc_cnt[bhkv];

    uint32_t tok_per_split = (n_tokens + gridDim.x - 1u) / gridDim.x;
    uint32_t t_start = blockIdx.x * tok_per_split;
    uint32_t t_end = t_start + tok_per_split;
    if (t_end > n_tokens) t_end = n_tokens;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float *w_out = s_wout + (size_t)warp * (size_t)head_dim;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (uint32_t t = t_start + warp; t < t_end; t += 4u) {
        size_t base = (size_t)t * (size_t)head_dim;
        float partial = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = k_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = k_sm[idx];
            partial += s_q[d] * xeno_zkv_decode_elem_f32(c, s, (uint32_t)idx, s_kc2e, k_ep, k_ee, k_ec);
        }
        partial = xeno_zkv_warp_sum(partial);
        float score = __shfl_sync(0xFFFFFFFFu, partial * scale, 0);
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;

        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = v_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = v_sm[idx];
            w_out[d] = w_out[d] * alpha + xeno_zkv_decode_elem_f32(c, s, (uint32_t)idx, s_vc2e, v_ep, v_ee, v_ec) * beta;
        }
        m_run = m_new;
    }

    if (lane == 0u) {
        s_wm[warp] = m_run;
        s_wl[warp] = l_run;
    }
    __syncthreads();

    float m_cta = -1e30f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f && s_wm[w] > m_cta) m_cta = s_wm[w];
    }
    float w_alpha[4];
    float l_cta = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f) {
            w_alpha[w] = expf(s_wm[w] - m_cta);
            l_cta += s_wl[w] * w_alpha[w];
        } else {
            w_alpha[w] = 0.0f;
        }
    }
    size_t p_idx = (size_t)bhq * (size_t)gridDim.x + (size_t)blockIdx.x;
    if (threadIdx.x == 0u) {
        d_partial_m[p_idx] = m_cta;
        d_partial_l[p_idx] = l_cta;
    }
    float *dst = d_partial_out + p_idx * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (w_alpha[w] > 0.0f) acc += s_wout[(size_t)w * (size_t)head_dim + d] * w_alpha[w];
        }
        dst[d] = acc;
    }
}

extern "C" __global__ void xeno_zipkv_attend_gqa_reduce_kernel(
    const float *__restrict__ d_partial_m,
    const float *__restrict__ d_partial_l,
    const float *__restrict__ d_partial_out,
    uint32_t num_splits,
    uint32_t head_dim,
    __half *__restrict__ d_out
) {
    uint32_t bhq = blockIdx.x;
    const float *pm = d_partial_m + (size_t)bhq * (size_t)num_splits;
    const float *pl = d_partial_l + (size_t)bhq * (size_t)num_splits;
    const float *po = d_partial_out + (size_t)bhq * (size_t)num_splits * (size_t)head_dim;

    float m_tot = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f && pm[s] > m_tot) m_tot = pm[s];
    }
    float l_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) l_tot += pl[s] * expf(pm[s] - m_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __half *out = d_out + (size_t)bhq * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (pl[s] > 0.0f) acc += po[(size_t)s * (size_t)head_dim + d] * expf(pm[s] - m_tot);
        }
        out[d] = __float2half_rn(acc * inv_l);
    }
}

/* ============================================================================
 * v3 Full-Stack 1: Device-seq append + online FP32 per-page min/max boxes
 * ========================================================================== */

extern "C" __global__ void xeno_zkv_append_bf16_heads_v2_kernel(
    const uint16_t *__restrict__ d_in,
    uint32_t n_new,
    uint32_t t_start_val,
    const uint32_t *__restrict__ d_cur_seq,
    uint32_t max_seq,
    uint32_t head_dim,
    const uint8_t *__restrict__ d_exp_to_code,
    uint8_t  *__restrict__ d_codes,
    uint8_t  *__restrict__ d_sm,
    uint32_t *__restrict__ d_esc_pos,
    uint8_t  *__restrict__ d_esc_exp,
    uint32_t *__restrict__ d_esc_cnt,
    uint32_t esc_cap,
    float    *__restrict__ d_k_lo,
    float    *__restrict__ d_k_hi,
    uint32_t max_pages
) {
    uint32_t bh = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (lane >= 32u) return;

    __shared__ uint8_t s_e2c[256];
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_e2c[i] = d_exp_to_code[i];
    }
    __syncwarp();

    uint32_t t_start = (d_cur_seq != NULL) ? (*d_cur_seq) : t_start_val;
    size_t head_elems = (size_t)max_seq * (size_t)head_dim;
    size_t in_head = (size_t)bh * (size_t)n_new * (size_t)head_dim;
    uint8_t *h_codes = d_codes + (size_t)bh * (head_elems >> 1);
    uint8_t *h_sm = d_sm + (size_t)bh * head_elems;
    uint32_t *h_ep = d_esc_pos + (size_t)bh * (size_t)esc_cap;
    uint8_t *h_ee = d_esc_exp + (size_t)bh * (size_t)esc_cap;
    uint32_t esc_cnt = d_esc_cnt[bh];

    int has_box = (d_k_lo != NULL && d_k_hi != NULL && max_pages > 0u);
    float *h_lo = has_box ? (d_k_lo + (size_t)bh * (size_t)max_pages * (size_t)head_dim) : NULL;
    float *h_hi = has_box ? (d_k_hi + (size_t)bh * (size_t)max_pages * (size_t)head_dim) : NULL;

    uint32_t pairs_per_tok = head_dim >> 1;
    uint32_t pair_rounds = (pairs_per_tok + 15u) / 16u;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        if (t >= max_seq) break;
        uint32_t page = t >> 4;
        size_t in_base = in_head + (size_t)nt * (size_t)head_dim;
        size_t dst_base = (size_t)t * (size_t)head_dim;
        size_t code_base = (size_t)t * (size_t)pairs_per_tok;
        size_t box_base = (size_t)page * (size_t)head_dim;

        for (uint32_t r = 0u; r < pair_rounds; ++r) {
            uint32_t d = r * 32u + lane;
            int valid = (d < head_dim);
            uint8_t c = 0u;
            uint8_t e = 0u;
            if (valid) {
                uint16_t u = d_in[in_base + d];
                e = (uint8_t)((u >> 7) & 0xFFu);
                c = s_e2c[e];
                h_sm[dst_base + d] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
                if (has_box && page < max_pages) {
                    float fv = xeno_zkv_bf16_bits_to_f32(u);
                    float lo_cur = h_lo[box_base + d];
                    float hi_cur = h_hi[box_base + d];
                    h_lo[box_base + d] = fminf(lo_cur, fv);
                    h_hi[box_base + d] = fmaxf(hi_cur, fv);
                }
            }
            uint8_t c_odd = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)c, 1);
            if (valid && ((lane & 1u) == 0u)) {
                h_codes[code_base + (d >> 1)] = (uint8_t)((c & 0x0Fu) | ((c_odd & 0x0Fu) << 4));
            }
            uint32_t is_esc = (uint32_t)(valid && (c == XENO_ZKV_ESC_BF16));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (is_esc) {
                uint32_t before = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                uint32_t slot = esc_cnt + (uint32_t)__popc(mask & before);
                if (slot < esc_cap) {
                    h_ep[slot] = (uint32_t)(dst_base + d);
                    h_ee[slot] = e;
                }
            }
            esc_cnt += (uint32_t)__popc(mask);
        }
    }
    if (lane == 0u) {
        d_esc_cnt[bh] = (esc_cnt < esc_cap) ? esc_cnt : esc_cap;
    }
}

/* ============================================================================
 * v3 Full-Stack 2: Shared-Hkv vectorized GQA Split-K + Holder page-box pruning
 *   Supports head_dim == 64 (2 elems/lane) and head_dim == 128 (4 elems/lane),
 *   G = Hq / Hkv <= 8.
 *   grid = (num_splits, B * Hkv), block = (128) [4 warps]
 *   smem = (5 * G * head_dim + 9 * G) * sizeof(float)
 * ========================================================================== */

template <uint32_t EPL>
__device__ __forceinline__ void xeno_zkv_load_vec_f32(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ sm,
    const uint32_t *__restrict__ ep,
    const uint8_t *__restrict__ ee,
    uint32_t ec,
    const uint8_t *__restrict__ s_c2e,
    uint32_t t,
    uint32_t head_dim,
    uint32_t lane,
    float out_v[EPL]
) {
    size_t base = (size_t)t * (size_t)head_dim;
    size_t code_base = base >> 1;
    uint32_t d0 = lane * EPL;
    if constexpr (EPL == 2u) {
        uint8_t cb = codes[code_base + lane];
        uint16_t smb = ((const uint16_t *)(sm + base))[lane];
        uint8_t c0 = cb & 0x0Fu;
        uint8_t c1 = (cb >> 4) & 0x0Fu;
        uint8_t s0 = (uint8_t)(smb & 0xFFu);
        uint8_t s1 = (uint8_t)((smb >> 8) & 0xFFu);
        out_v[0] = xeno_zkv_decode_elem_f32(c0, s0, (uint32_t)(base + d0), s_c2e, ep, ee, ec);
        out_v[1] = xeno_zkv_decode_elem_f32(c1, s1, (uint32_t)(base + d0 + 1u), s_c2e, ep, ee, ec);
    } else {
        uint16_t cw = ((const uint16_t *)(codes + code_base))[lane];
        uint32_t smw = ((const uint32_t *)(sm + base))[lane];
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            uint8_t c = (uint8_t)((cw >> (e * 4u)) & 0x0Fu);
            uint8_t s = (uint8_t)((smw >> (e * 8u)) & 0xFFu);
            out_v[e] = xeno_zkv_decode_elem_f32(c, s, (uint32_t)(base + d0 + e), s_c2e, ep, ee, ec);
        }
    }
}

template <uint32_t EPL>
__device__ __forceinline__ void xeno_zkv_score_tok_g(
    const uint8_t *__restrict__ k_codes,
    const uint8_t *__restrict__ k_sm,
    const uint32_t *__restrict__ k_ep,
    const uint8_t *__restrict__ k_ee,
    uint32_t k_ec,
    const uint8_t *__restrict__ s_kc2e,
    const float *__restrict__ s_q,
    uint32_t G,
    uint32_t head_dim,
    uint32_t t,
    uint32_t lane,
    float scale,
    float out_scores[XENO_ZKV_MAX_G]
) {
    float kv[EPL];
    xeno_zkv_load_vec_f32<EPL>(k_codes, k_sm, k_ep, k_ee, k_ec, s_kc2e, t, head_dim, lane, kv);
    uint32_t d0 = lane * EPL;
    for (uint32_t g = 0u; g < G; ++g) {
        const float *qg = s_q + (size_t)g * (size_t)head_dim + d0;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < EPL; ++e) {
            dot += qg[e] * kv[e];
        }
        dot = xeno_zkv_warp_sum(dot);
        out_scores[g] = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);
    }
}

template <uint32_t EPL>
__global__ void xeno_zipkv_attend_gqa_shared_splitk_kernel(
    const __half *__restrict__ d_q,
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint32_t *__restrict__ d_k_esc_pos,
    const uint8_t *__restrict__ d_k_esc_exp,
    const uint32_t *__restrict__ d_k_esc_cnt,
    const float *__restrict__ d_k_lo,
    const float *__restrict__ d_k_hi,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint32_t *__restrict__ d_v_esc_pos,
    const uint8_t *__restrict__ d_v_esc_exp,
    const uint32_t *__restrict__ d_v_esc_cnt,
    const uint8_t *__restrict__ d_k_c2e,
    const uint8_t *__restrict__ d_v_c2e,
    uint32_t n_tokens_val,
    const uint32_t *__restrict__ d_cur_seq,
    uint32_t max_seq,
    uint32_t max_pages,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t esc_cap,
    float scale,
    float holder_cutoff,
    uint32_t *__restrict__ d_pruned_pages,
    uint32_t *__restrict__ d_total_pages,
    float *__restrict__ d_partial_m,
    float *__restrict__ d_partial_l,
    float *__restrict__ d_partial_out
) {
    constexpr uint32_t head_dim = 32u * EPL;
    uint32_t G = Hq / Hkv;

    extern __shared__ float smem[];
    float *s_q = smem;                        /* [G * head_dim] */
    float *s_wout = s_q + (size_t)G * head_dim; /* [4 * G * head_dim] */
    float *s_wm = s_wout + (size_t)4u * G * head_dim; /* [4 * G] */
    float *s_wl = s_wm + (size_t)4u * G;      /* [4 * G] */
    float *s_mlb = s_wl + (size_t)4u * G;     /* [G] */

    __shared__ uint8_t s_kc2e[16];
    __shared__ uint8_t s_vc2e[16];

    uint32_t bhkv = blockIdx.y;
    uint32_t b = bhkv / Hkv;
    uint32_t hkv = bhkv - b * Hkv;
    uint32_t hq_base = hkv * G;

    if (threadIdx.x < 16u) {
        s_kc2e[threadIdx.x] = d_k_c2e[threadIdx.x];
        s_vc2e[threadIdx.x] = d_v_c2e[threadIdx.x];
    }

    uint32_t g_elems = G * head_dim;
    for (uint32_t i = threadIdx.x; i < g_elems; i += blockDim.x) {
        uint32_t g = i / head_dim;
        uint32_t d = i - g * head_dim;
        uint32_t bhq = b * Hq + hq_base + g;
        s_q[i] = __half2float(d_q[(size_t)bhq * head_dim + d]);
    }
    for (uint32_t i = threadIdx.x; i < 4u * g_elems; i += blockDim.x) {
        s_wout[i] = 0.0f;
    }
    __syncthreads();

    uint32_t n_tokens = (d_cur_seq != NULL) ? (*d_cur_seq + 1u) : n_tokens_val;
    if (n_tokens > max_seq) n_tokens = max_seq;
    uint32_t n_pages = (n_tokens + XENO_ZKV_PAGE - 1u) >> 4;

    size_t head_elems = (size_t)max_seq * head_dim;
    const uint8_t *k_codes = d_k_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *k_sm = d_k_sm + (size_t)bhkv * head_elems;
    const uint32_t *k_ep = d_k_esc_pos + (size_t)bhkv * esc_cap;
    const uint8_t *k_ee = d_k_esc_exp + (size_t)bhkv * esc_cap;
    uint32_t k_ec = d_k_esc_cnt[bhkv];

    const uint8_t *v_codes = d_v_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *v_sm = d_v_sm + (size_t)bhkv * head_elems;
    const uint32_t *v_ep = d_v_esc_pos + (size_t)bhkv * esc_cap;
    const uint8_t *v_ee = d_v_esc_exp + (size_t)bhkv * esc_cap;
    uint32_t v_ec = d_v_esc_cnt[bhkv];

    const float *k_lo = (d_k_lo != NULL) ? (d_k_lo + (size_t)bhkv * max_pages * head_dim) : NULL;
    const float *k_hi = (d_k_hi != NULL) ? (d_k_hi + (size_t)bhkv * max_pages * head_dim) : NULL;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t d0 = lane * EPL;

    int use_holder = (holder_cutoff > 0.0f && k_lo != NULL && k_hi != NULL && n_tokens > 0u && max_pages >= n_pages);
    if (use_holder) {
        if (warp == 0u || warp == 1u) {
            uint32_t anchor = (warp == 0u) ? 0u : (n_tokens - 1u);
            float sc[XENO_ZKV_MAX_G];
            xeno_zkv_score_tok_g<EPL>(k_codes, k_sm, k_ep, k_ee, k_ec, s_kc2e, s_q, G, head_dim, anchor, lane, scale, sc);
            if (lane == 0u) {
                for (uint32_t g = 0u; g < G; ++g) {
                    s_wm[warp * G + g] = sc[g];
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < G) {
            s_mlb[threadIdx.x] = fmaxf(s_wm[threadIdx.x], s_wm[G + threadIdx.x]);
        }
        __syncthreads();
    } else {
        if (threadIdx.x < G) {
            s_mlb[threadIdx.x] = -1e30f;
        }
        __syncthreads();
    }

    float m_run[XENO_ZKV_MAX_G];
    float l_run[XENO_ZKV_MAX_G];
    for (uint32_t g = 0u; g < G; ++g) {
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
    }

    float *w_out = s_wout + (size_t)warp * g_elems;
    uint32_t pages_per_split = (n_pages + gridDim.x - 1u) / gridDim.x;
    uint32_t p_start = blockIdx.x * pages_per_split;
    uint32_t p_end = p_start + pages_per_split;
    if (p_end > n_pages) p_end = n_pages;

    for (uint32_t p = p_start + warp; p < p_end; p += 4u) {
        if (lane == 0u && d_total_pages != NULL) {
            atomicAdd(d_total_pages, 1u);
        }

        /* Certified exact Holder page-box gate (only on fully written interior pages). */
        if (use_holder && p > 0u && (p + 1u) < n_pages) {
            const float *lo_p = k_lo + (size_t)p * head_dim + d0;
            const float *hi_p = k_hi + (size_t)p * head_dim + d0;
            float lo_v[EPL];
            float hi_v[EPL];
            #pragma unroll
            for (uint32_t e = 0u; e < EPL; ++e) {
                lo_v[e] = lo_p[e];
                hi_v[e] = hi_p[e];
            }
            int all_pruned = 1;
            for (uint32_t g = 0u; g < G; ++g) {
                const float *qg = s_q + (size_t)g * head_dim + d0;
                float ub_acc = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < EPL; ++e) {
                    ub_acc += fmaxf(qg[e] * lo_v[e], qg[e] * hi_v[e]);
                }
                ub_acc = xeno_zkv_warp_sum(ub_acc);
                float ub_g = scale * ub_acc;
                ub_g += 1e-4f * (fabsf(ub_g) + 1.0f);
                if (lane == 0u) {
                    float m_lb = fmaxf(m_run[g], s_mlb[g]);
                    if ((ub_g - m_lb) >= -holder_cutoff) {
                        all_pruned = 0;
                    }
                }
            }
            int skip = __shfl_sync(0xFFFFFFFFu, all_pruned, 0);
            if (skip) {
                if (lane == 0u && d_pruned_pages != NULL) {
                    atomicAdd(d_pruned_pages, 1u);
                }
                continue;
            }
        }

        uint32_t t_base = p << 4;
        uint32_t t_page_end = t_base + XENO_ZKV_PAGE;
        if (t_page_end > n_tokens) t_page_end = n_tokens;

        for (uint32_t t = t_base; t < t_page_end; ++t) {
            float sc[XENO_ZKV_MAX_G];
            xeno_zkv_score_tok_g<EPL>(k_codes, k_sm, k_ep, k_ee, k_ec, s_kc2e, s_q, G, head_dim, t, lane, scale, sc);

            float alpha[XENO_ZKV_MAX_G];
            float beta[XENO_ZKV_MAX_G];
            for (uint32_t g = 0u; g < G; ++g) {
                float m_new = fmaxf(m_run[g], sc[g]);
                float a = (l_run[g] == 0.0f) ? 0.0f : expf(m_run[g] - m_new);
                float bt = expf(sc[g] - m_new);
                l_run[g] = l_run[g] * a + bt;
                m_run[g] = m_new;
                alpha[g] = a;
                beta[g] = bt;
            }

            float vv[EPL];
            xeno_zkv_load_vec_f32<EPL>(v_codes, v_sm, v_ep, v_ee, v_ec, s_vc2e, t, head_dim, lane, vv);
            for (uint32_t g = 0u; g < G; ++g) {
                float *wo = w_out + (size_t)g * head_dim + d0;
                float a = alpha[g];
                float bt = beta[g];
                #pragma unroll
                for (uint32_t e = 0u; e < EPL; ++e) {
                    wo[e] = wo[e] * a + vv[e] * bt;
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t g = 0u; g < G; ++g) {
            s_wm[warp * G + g] = m_run[g];
            s_wl[warp * G + g] = l_run[g];
        }
    }
    __syncthreads();

    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t bhq = b * Hq + hq_base + g;
        float m_cta = -1e30f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            float wl = s_wl[w * G + g];
            float wm = s_wm[w * G + g];
            if (wl > 0.0f && wm > m_cta) m_cta = wm;
        }
        float w_alpha[4];
        float l_cta = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            float wl = s_wl[w * G + g];
            if (wl > 0.0f) {
                w_alpha[w] = expf(s_wm[w * G + g] - m_cta);
                l_cta += wl * w_alpha[w];
            } else {
                w_alpha[w] = 0.0f;
            }
        }
        size_t p_idx = (size_t)bhq * (size_t)gridDim.x + (size_t)blockIdx.x;
        if (threadIdx.x == 0u) {
            d_partial_m[p_idx] = m_cta;
            d_partial_l[p_idx] = l_cta;
        }
        float *dst = d_partial_out + p_idx * head_dim;
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w_alpha[w] > 0.0f) {
                    acc += s_wout[(size_t)w * g_elems + (size_t)g * head_dim + d] * w_alpha[w];
                }
            }
            dst[d] = acc;
        }
    }
}

/* ============================================================================
 * v3 Full-Stack 3: XENO-VOCAB-HORIZON FP16 Super-Page Exact Argmax (TILE=64)
 *   Zero host syncs, 100% CUDA-Graph capture safe.
 * ========================================================================== */

__device__ __forceinline__ int xeno_vh_f2ord(float val) {
    int bits = __float_as_int(val);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float xeno_vh_ord2f(int ord) {
    int bits = (ord >= 0) ? ord : (ord ^ 0x7FFFFFFF);
    return __int_as_float(bits);
}

__device__ __forceinline__ unsigned int xeno_vh_f2uord(float val) {
    int bits = __float_as_int(val);
    return (unsigned int)((bits >= 0) ? (bits ^ 0x80000000) : (~bits));
}

__device__ __forceinline__ void xeno_vh_atomic_max_float(int *addr, float val) {
    atomicMax(addr, xeno_vh_f2ord(val));
}

__device__ __forceinline__ float xeno_vh_dot_row_f16_vec8(
    const __half *__restrict__ w_row,
    const float *__restrict__ s_q,
    uint32_t d8
) {
    const uint4 *w4 = (const uint4 *)w_row;
    const float4 *q4 = (const float4 *)s_q;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < d8; ++i) {
        uint4 pack = w4[i];
        const __half2 *h2 = (const __half2 *)&pack;
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        float4 qa = q4[i * 2u];
        float4 qb = q4[i * 2u + 1u];
        acc += f0.x * qa.x + f0.y * qa.y + f1.x * qa.z + f1.y * qa.w
             + f2.x * qb.x + f2.y * qb.y + f3.x * qb.z + f3.y * qb.w;
    }
    return acc;
}

__global__ void xeno_vh_prep_q_kernel(
    const __half *__restrict__ d_h_f16,
    float *__restrict__ d_q_f32,
    float *__restrict__ d_q_norm,
    int *__restrict__ d_tau_ord,
    unsigned long long *__restrict__ d_best_ub_pack,
    unsigned long long *__restrict__ d_best_pack,
    uint32_t D
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const __half *hp = d_h_f16 + (size_t)b * D;
    float *qp = d_q_f32 + (size_t)b * D;

    float sq = 0.0f;
    for (uint32_t d = tid; d < D; d += blockDim.x) {
        float v = __half2float(hp[d]);
        qp[d] = v;
        sq += v * v;
    }
    sq = xeno_zkv_warp_sum(sq);
    __shared__ float s_sq[8];
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane == 0u) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nwarps; ++w) tot += s_sq[w];
        d_q_norm[b] = sqrtf(tot);
        d_tau_ord[b] = xeno_vh_f2ord(-1e30f);
        d_best_ub_pack[b] = 0ULL;
        d_best_pack[b] = 0ULL;
    }
}

__global__ void xeno_vh_stage1_bounds_kernel(
    const float4 *__restrict__ d_centers4,
    const float *__restrict__ d_radii,
    const float4 *__restrict__ d_q4,
    const float *__restrict__ d_q_norm,
    float *__restrict__ d_ub,
    unsigned long long *__restrict__ d_best_ub_pack,
    uint32_t n_pages,
    uint32_t d4
) {
    uint32_t p = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (p >= n_pages) return;
    uint32_t lane = threadIdx.x;

    const float4 *cp = d_centers4 + (size_t)p * d4;
    const float4 *qp = d_q4 + (size_t)b * d4;
    float acc = 0.0f;
    for (uint32_t i = lane; i < d4; i += 32u) {
        float4 c = cp[i];
        float4 q = qp[i];
        acc += c.x * q.x + c.y * q.y + c.z * q.z + c.w * q.w;
    }
    acc = xeno_zkv_warp_sum(acc);
    if (lane == 0u) {
        float ub = acc + d_q_norm[b] * d_radii[p];
        ub = ub + fabsf(ub) * 1e-4f + 1e-3f;
        d_ub[(size_t)b * n_pages + p] = ub;
        unsigned long long pack = ((unsigned long long)xeno_vh_f2uord(ub) << 32) | (unsigned int)p;
        atomicMax(&d_best_ub_pack[b], pack);
    }
}

__global__ void xeno_vh_seed_page_kernel(
    const __half *__restrict__ d_w_perm_f16,
    const int *__restrict__ d_perm,
    const float *__restrict__ d_q_f32,
    const unsigned long long *__restrict__ d_best_ub_pack,
    int *__restrict__ d_tau_ord,
    unsigned long long *__restrict__ d_best_pack,
    uint32_t V,
    uint32_t D
) {
    extern __shared__ float s_q[];
    uint32_t b = blockIdx.y;
    uint32_t r = threadIdx.x; /* 0..63 */
    const float *qp = d_q_f32 + (size_t)b * D;
    for (uint32_t d = r; d < D; d += blockDim.x) {
        s_q[d] = qp[d];
    }
    __syncthreads();

    uint32_t p = (uint32_t)(d_best_ub_pack[b] & 0xFFFFFFFFULL);
    uint32_t row = p * XENO_VH_TILE + r;
    float val = -1e30f;
    int orig_id = 0;
    if (row < V) {
        val = xeno_vh_dot_row_f16_vec8(d_w_perm_f16 + (size_t)row * D, s_q, D >> 3);
        orig_id = d_perm[row];
    }

    __shared__ float s_val[XENO_VH_TILE];
    __shared__ int s_idx[XENO_VH_TILE];
    s_val[r] = val;
    s_idx[r] = orig_id;
    __syncthreads();
    for (uint32_t stride = XENO_VH_TILE >> 1; stride > 0u; stride >>= 1) {
        if (r < stride && s_val[r + stride] > s_val[r]) {
            s_val[r] = s_val[r + stride];
            s_idx[r] = s_idx[r + stride];
        }
        __syncthreads();
    }
    if (r == 0u && s_val[0] > -1e29f) {
        float v = s_val[0];
        xeno_vh_atomic_max_float(&d_tau_ord[b], v);
        unsigned long long pack = ((unsigned long long)xeno_vh_f2uord(v) << 32) | (unsigned int)s_idx[0];
        atomicMax(&d_best_pack[b], pack);
    }
}

__global__ void xeno_vh_stage2_argmax_kernel(
    const __half *__restrict__ d_w_perm_f16,
    const int *__restrict__ d_perm,
    const float *__restrict__ d_q_f32,
    const float *__restrict__ d_ub,
    int *__restrict__ d_tau_ord,
    unsigned long long *__restrict__ d_best_pack,
    int *__restrict__ d_active_pages,
    int *__restrict__ d_total_pages,
    uint32_t V,
    uint32_t n_pages,
    uint32_t D
) {
    uint32_t p = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t r = threadIdx.x; /* 0..63 */
    if (p >= n_pages) return;

    /* CRITICAL: uniform CTA prune decision via __shared__ + __syncthreads(). */
    __shared__ int s_skip;
    if (r == 0u) {
        if (d_total_pages != NULL) atomicAdd(d_total_pages, 1);
        float tau = xeno_vh_ord2f(*(volatile int *)&d_tau_ord[b]);
        s_skip = (d_ub[(size_t)b * n_pages + p] < tau) ? 1 : 0;
        if (!s_skip && d_active_pages != NULL) atomicAdd(d_active_pages, 1);
    }
    __syncthreads();
    if (s_skip) return;

    extern __shared__ float s_q[];
    const float *qp = d_q_f32 + (size_t)b * D;
    for (uint32_t d = r; d < D; d += blockDim.x) {
        s_q[d] = qp[d];
    }
    __syncthreads();

    uint32_t row = p * XENO_VH_TILE + r;
    float val = -1e30f;
    int orig_id = 0;
    if (row < V) {
        val = xeno_vh_dot_row_f16_vec8(d_w_perm_f16 + (size_t)row * D, s_q, D >> 3);
        orig_id = d_perm[row];
    }

    __shared__ float s_val[XENO_VH_TILE];
    __shared__ int s_idx[XENO_VH_TILE];
    s_val[r] = val;
    s_idx[r] = orig_id;
    __syncthreads();
    for (uint32_t stride = XENO_VH_TILE >> 1; stride > 0u; stride >>= 1) {
        if (r < stride && s_val[r + stride] > s_val[r]) {
            s_val[r] = s_val[r + stride];
            s_idx[r] = s_idx[r + stride];
        }
        __syncthreads();
    }
    if (r == 0u && s_val[0] > -1e29f) {
        float v = s_val[0];
        xeno_vh_atomic_max_float(&d_tau_ord[b], v);
        unsigned long long pack = ((unsigned long long)xeno_vh_f2uord(v) << 32) | (unsigned int)s_idx[0];
        atomicMax(&d_best_pack[b], pack);
    }
}

__global__ void xeno_vh_extract_argmax_kernel(
    const unsigned long long *__restrict__ d_best_pack,
    int64_t *__restrict__ d_out_ids,
    uint32_t B
) {
    for (uint32_t b = threadIdx.x; b < B; b += blockDim.x) {
        d_out_ids[b] = (int64_t)(d_best_pack[b] & 0xFFFFFFFFULL);
    }
}

/* ============================================================================
 * C ABI entrypoints (ctypes-friendly)
 * ========================================================================== */

extern "C" int xeno_cuda_append_bf16_heads(
    const void *d_in_u16,
    uint32_t B_Hkv,
    uint32_t n_new,
    uint32_t t_start,
    uint32_t max_seq,
    uint32_t head_dim,
    const void *d_exp_to_code,
    void *d_codes,
    void *d_sm,
    void *d_esc_pos,
    void *d_esc_exp,
    void *d_esc_cnt,
    uint32_t esc_cap
) {
    if (B_Hkv == 0u || n_new == 0u) return 0;
    xeno_zkv_append_bf16_heads_kernel<<<B_Hkv, 32>>>(
        (const uint16_t *)d_in_u16, n_new, t_start, max_seq, head_dim,
        (const uint8_t *)d_exp_to_code,
        (uint8_t *)d_codes, (uint8_t *)d_sm,
        (uint32_t *)d_esc_pos, (uint8_t *)d_esc_exp, (uint32_t *)d_esc_cnt, esc_cap
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_attend_gqa_splitk_f16(
    const void *d_q_f16,
    const void *d_k_codes,
    const void *d_k_sm,
    const void *d_k_esc_pos,
    const void *d_k_esc_exp,
    const void *d_k_esc_cnt,
    const void *d_v_codes,
    const void *d_v_sm,
    const void *d_v_esc_pos,
    const void *d_v_esc_exp,
    const void *d_v_esc_cnt,
    const void *d_k_c2e,
    const void *d_v_c2e,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t n_tokens,
    uint32_t max_seq,
    uint32_t head_dim,
    uint32_t esc_cap,
    uint32_t num_splits,
    float scale,
    void *d_partial_m,
    void *d_partial_l,
    void *d_partial_out,
    void *d_out_f16
) {
    dim3 grid_sk(num_splits, B * Hq);
    size_t smem_bytes = (size_t)(5u * head_dim) * sizeof(float);
    xeno_zipkv_attend_gqa_splitk_kernel<<<grid_sk, 128, smem_bytes>>>(
        (const __half *)d_q_f16,
        (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
        (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
        (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
        (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
        (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
        n_tokens, max_seq, head_dim, Hq, Hkv, esc_cap, scale,
        (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
    );
    xeno_zipkv_attend_gqa_reduce_kernel<<<B * Hq, 128>>>(
        (const float *)d_partial_m, (const float *)d_partial_l, (const float *)d_partial_out,
        num_splits, head_dim, (__half *)d_out_f16
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_append_bf16_heads_v2(
    const void *d_in_u16,
    uint32_t B_Hkv,
    uint32_t n_new,
    uint32_t t_start_val,
    const void *d_cur_seq,
    uint32_t max_seq,
    uint32_t head_dim,
    const void *d_exp_to_code,
    void *d_codes,
    void *d_sm,
    void *d_esc_pos,
    void *d_esc_exp,
    void *d_esc_cnt,
    uint32_t esc_cap,
    void *d_k_lo,
    void *d_k_hi,
    uint32_t max_pages,
    void *stream_ptr
) {
    if (B_Hkv == 0u || n_new == 0u) return 0;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_zkv_append_bf16_heads_v2_kernel<<<B_Hkv, 32, 0, stream>>>(
        (const uint16_t *)d_in_u16, n_new, t_start_val, (const uint32_t *)d_cur_seq,
        max_seq, head_dim, (const uint8_t *)d_exp_to_code,
        (uint8_t *)d_codes, (uint8_t *)d_sm,
        (uint32_t *)d_esc_pos, (uint8_t *)d_esc_exp, (uint32_t *)d_esc_cnt, esc_cap,
        (float *)d_k_lo, (float *)d_k_hi, max_pages
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_attend_gqa_shared_splitk_f16(
    const void *d_q_f16,
    const void *d_k_codes,
    const void *d_k_sm,
    const void *d_k_esc_pos,
    const void *d_k_esc_exp,
    const void *d_k_esc_cnt,
    const void *d_k_lo,
    const void *d_k_hi,
    const void *d_v_codes,
    const void *d_v_sm,
    const void *d_v_esc_pos,
    const void *d_v_esc_exp,
    const void *d_v_esc_cnt,
    const void *d_k_c2e,
    const void *d_v_c2e,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t n_tokens_val,
    const void *d_cur_seq,
    uint32_t max_seq,
    uint32_t max_pages,
    uint32_t head_dim,
    uint32_t esc_cap,
    uint32_t num_splits,
    float scale,
    float holder_cutoff,
    void *d_pruned_pages,
    void *d_total_pages,
    void *d_partial_m,
    void *d_partial_l,
    void *d_partial_out,
    void *d_out_f16,
    void *stream_ptr
) {
    if (Hkv == 0u || (Hq % Hkv) != 0u) return -1;
    uint32_t G = Hq / Hkv;
    if (G == 0u || G > XENO_ZKV_MAX_G) return -2;
    if (head_dim != 64u && head_dim != 128u) return -3;

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid_sk(num_splits, B * Hkv);
    size_t smem_bytes = (size_t)(5u * G * head_dim + 9u * G) * sizeof(float);

    if (head_dim == 64u) {
        xeno_zipkv_attend_gqa_shared_splitk_kernel<2u><<<grid_sk, 128, smem_bytes, stream>>>(
            (const __half *)d_q_f16,
            (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
            (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
            (const float *)d_k_lo, (const float *)d_k_hi,
            (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
            (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
            (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
            n_tokens_val, (const uint32_t *)d_cur_seq, max_seq, max_pages,
            Hq, Hkv, esc_cap, scale, holder_cutoff,
            (uint32_t *)d_pruned_pages, (uint32_t *)d_total_pages,
            (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
        );
    } else {
        xeno_zipkv_attend_gqa_shared_splitk_kernel<4u><<<grid_sk, 128, smem_bytes, stream>>>(
            (const __half *)d_q_f16,
            (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
            (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
            (const float *)d_k_lo, (const float *)d_k_hi,
            (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
            (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
            (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
            n_tokens_val, (const uint32_t *)d_cur_seq, max_seq, max_pages,
            Hq, Hkv, esc_cap, scale, holder_cutoff,
            (uint32_t *)d_pruned_pages, (uint32_t *)d_total_pages,
            (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
        );
    }
    xeno_zipkv_attend_gqa_reduce_kernel<<<B * Hq, 128, 0, stream>>>(
        (const float *)d_partial_m, (const float *)d_partial_l, (const float *)d_partial_out,
        num_splits, head_dim, (__half *)d_out_f16
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_vocab_horizon_argmax_f16(
    const void *d_h_f16,
    const void *d_w_perm_f16,
    const void *d_perm,
    const void *d_centers_f32,
    const void *d_radii_f32,
    uint32_t B,
    uint32_t V,
    uint32_t n_pages,
    uint32_t D,
    void *d_q_f32,
    void *d_q_norm,
    void *d_ub,
    void *d_tau_ord,
    void *d_best_ub_pack,
    void *d_best_pack,
    void *d_active_pages,
    void *d_total_pages,
    void *d_out_ids,
    void *stream_ptr
) {
    if (B == 0u || V == 0u || n_pages == 0u || (D & 7u) != 0u) return -1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    size_t smem_q = (size_t)D * sizeof(float);

    xeno_vh_prep_q_kernel<<<B, 256, 0, stream>>>(
        (const __half *)d_h_f16, (float *)d_q_f32, (float *)d_q_norm,
        (int *)d_tau_ord, (unsigned long long *)d_best_ub_pack,
        (unsigned long long *)d_best_pack, D
    );
    xeno_vh_stage1_bounds_kernel<<<dim3(n_pages, B), 32, 0, stream>>>(
        (const float4 *)d_centers_f32, (const float *)d_radii_f32,
        (const float4 *)d_q_f32, (const float *)d_q_norm,
        (float *)d_ub, (unsigned long long *)d_best_ub_pack, n_pages, D >> 2
    );
    xeno_vh_seed_page_kernel<<<dim3(1u, B), XENO_VH_TILE, smem_q, stream>>>(
        (const __half *)d_w_perm_f16, (const int *)d_perm, (const float *)d_q_f32,
        (const unsigned long long *)d_best_ub_pack, (int *)d_tau_ord,
        (unsigned long long *)d_best_pack, V, D
    );
    xeno_vh_stage2_argmax_kernel<<<dim3(n_pages, B), XENO_VH_TILE, smem_q, stream>>>(
        (const __half *)d_w_perm_f16, (const int *)d_perm, (const float *)d_q_f32,
        (const float *)d_ub, (int *)d_tau_ord, (unsigned long long *)d_best_pack,
        (int *)d_active_pages, (int *)d_total_pages, V, n_pages, D
    );
    xeno_vh_extract_argmax_kernel<<<1u, 32u, 0, stream>>>(
        (const unsigned long long *)d_best_pack, (int64_t *)d_out_ids, B
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * v4 Vectorized Register-Resident Per-Hq Split-K (stream_ptr + d_cur_seq)
 *   Reuses xeno_zkv_load_vec_f32<EPL> and keeps output accumulators in
 *   registers across the token loop (zero smem bank traffic in hot loop).
 *   Optimal for high G=Hq/Hkv or small D=64 (e.g. Qwen2.5-0.5B G=7, D=64).
 *   grid = (num_splits, B * Hq), block = (128) [4 warps]
 *   smem = (5 * head_dim) * sizeof(float)
 * ========================================================================== */

template <uint32_t EPL>
__global__ void xeno_zipkv_attend_gqa_splitk_vec_kernel(
    const __half *__restrict__ d_q,
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint32_t *__restrict__ d_k_esc_pos,
    const uint8_t *__restrict__ d_k_esc_exp,
    const uint32_t *__restrict__ d_k_esc_cnt,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint32_t *__restrict__ d_v_esc_pos,
    const uint8_t *__restrict__ d_v_esc_exp,
    const uint32_t *__restrict__ d_v_esc_cnt,
    const uint8_t *__restrict__ d_k_c2e,
    const uint8_t *__restrict__ d_v_c2e,
    uint32_t n_tokens_val,
    const uint32_t *__restrict__ d_cur_seq,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t esc_cap,
    float scale,
    float *__restrict__ d_partial_m,
    float *__restrict__ d_partial_l,
    float *__restrict__ d_partial_out
) {
    constexpr uint32_t head_dim = 32u * EPL;

    extern __shared__ float smem[];
    float *s_q = smem;                  /* [head_dim] */
    float *s_wout = smem + head_dim;    /* [4 * head_dim] */
    __shared__ uint8_t s_kc2e[16];
    __shared__ uint8_t s_vc2e[16];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    uint32_t bhq = blockIdx.y;
    uint32_t b = bhq / Hq;
    uint32_t hq = bhq - b * Hq;
    uint32_t g = Hq / Hkv;
    uint32_t hkv = hq / g;
    uint32_t bhkv = b * Hkv + hkv;

    if (threadIdx.x < 16u) {
        s_kc2e[threadIdx.x] = d_k_c2e[threadIdx.x];
        s_vc2e[threadIdx.x] = d_v_c2e[threadIdx.x];
    }
    const __half *q_ptr = d_q + (size_t)bhq * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = __half2float(q_ptr[d]);
    }
    __syncthreads();

    uint32_t n_tokens = (d_cur_seq != NULL) ? (*d_cur_seq + 1u) : n_tokens_val;
    if (n_tokens > max_seq) n_tokens = max_seq;

    size_t head_elems = (size_t)max_seq * head_dim;
    const uint8_t *k_codes = d_k_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *k_sm = d_k_sm + (size_t)bhkv * head_elems;
    const uint32_t *k_ep = d_k_esc_pos + (size_t)bhkv * esc_cap;
    const uint8_t *k_ee = d_k_esc_exp + (size_t)bhkv * esc_cap;
    uint32_t k_ec = d_k_esc_cnt[bhkv];

    const uint8_t *v_codes = d_v_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *v_sm = d_v_sm + (size_t)bhkv * head_elems;
    const uint32_t *v_ep = d_v_esc_pos + (size_t)bhkv * esc_cap;
    const uint8_t *v_ee = d_v_esc_exp + (size_t)bhkv * esc_cap;
    uint32_t v_ec = d_v_esc_cnt[bhkv];

    uint32_t tok_per_split = (n_tokens + gridDim.x - 1u) / gridDim.x;
    uint32_t t_start = blockIdx.x * tok_per_split;
    uint32_t t_end = t_start + tok_per_split;
    if (t_end > n_tokens) t_end = n_tokens;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t d0 = lane * EPL;

    float q_reg[EPL];
    float acc_v[EPL];
    #pragma unroll
    for (uint32_t e = 0u; e < EPL; ++e) {
        q_reg[e] = s_q[d0 + e];
        acc_v[e] = 0.0f;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (uint32_t t = t_start + warp; t < t_end; t += 4u) {
        float kv[EPL];
        xeno_zkv_load_vec_f32<EPL>(k_codes, k_sm, k_ep, k_ee, k_ec, s_kc2e, t, head_dim, lane, kv);
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < EPL; ++e) {
            dot += q_reg[e] * kv[e];
        }
        dot = xeno_zkv_warp_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;

        float vv[EPL];
        xeno_zkv_load_vec_f32<EPL>(v_codes, v_sm, v_ep, v_ee, v_ec, s_vc2e, t, head_dim, lane, vv);
        #pragma unroll
        for (uint32_t e = 0u; e < EPL; ++e) {
            acc_v[e] = acc_v[e] * alpha + vv[e] * beta;
        }
    }

    float *w_out = s_wout + (size_t)warp * head_dim + d0;
    #pragma unroll
    for (uint32_t e = 0u; e < EPL; ++e) {
        w_out[e] = acc_v[e];
    }
    if (lane == 0u) {
        s_wm[warp] = m_run;
        s_wl[warp] = l_run;
    }
    __syncthreads();

    float m_cta = -1e30f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f && s_wm[w] > m_cta) m_cta = s_wm[w];
    }
    float w_alpha[4];
    float l_cta = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f) {
            w_alpha[w] = expf(s_wm[w] - m_cta);
            l_cta += s_wl[w] * w_alpha[w];
        } else {
            w_alpha[w] = 0.0f;
        }
    }
    size_t p_idx = (size_t)bhq * (size_t)gridDim.x + (size_t)blockIdx.x;
    if (threadIdx.x == 0u) {
        d_partial_m[p_idx] = m_cta;
        d_partial_l[p_idx] = l_cta;
    }
    float *dst = d_partial_out + p_idx * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (w_alpha[w] > 0.0f) acc += s_wout[(size_t)w * head_dim + d] * w_alpha[w];
        }
        dst[d] = acc;
    }
}

extern "C" int xeno_cuda_attend_gqa_splitk_vec_f16(
    const void *d_q_f16,
    const void *d_k_codes,
    const void *d_k_sm,
    const void *d_k_esc_pos,
    const void *d_k_esc_exp,
    const void *d_k_esc_cnt,
    const void *d_v_codes,
    const void *d_v_sm,
    const void *d_v_esc_pos,
    const void *d_v_esc_exp,
    const void *d_v_esc_cnt,
    const void *d_k_c2e,
    const void *d_v_c2e,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t n_tokens_val,
    const void *d_cur_seq,
    uint32_t max_seq,
    uint32_t head_dim,
    uint32_t esc_cap,
    uint32_t num_splits,
    float scale,
    void *d_partial_m,
    void *d_partial_l,
    void *d_partial_out,
    void *d_out_f16,
    void *stream_ptr
) {
    if (Hkv == 0u || (Hq % Hkv) != 0u) return -1;
    if (head_dim != 64u && head_dim != 128u) return -3;

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 grid_sk(num_splits, B * Hq);
    size_t smem_bytes = (size_t)(5u * head_dim) * sizeof(float);

    if (head_dim == 64u) {
        xeno_zipkv_attend_gqa_splitk_vec_kernel<2u><<<grid_sk, 128, smem_bytes, stream>>>(
            (const __half *)d_q_f16,
            (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
            (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
            (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
            (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
            (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
            n_tokens_val, (const uint32_t *)d_cur_seq, max_seq,
            Hq, Hkv, esc_cap, scale,
            (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
        );
    } else {
        xeno_zipkv_attend_gqa_splitk_vec_kernel<4u><<<grid_sk, 128, smem_bytes, stream>>>(
            (const __half *)d_q_f16,
            (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
            (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
            (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
            (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
            (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
            n_tokens_val, (const uint32_t *)d_cur_seq, max_seq,
            Hq, Hkv, esc_cap, scale,
            (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
        );
    }
    xeno_zipkv_attend_gqa_reduce_kernel<<<B * Hq, 128, 0, stream>>>(
        (const float *)d_partial_m, (const float *)d_partial_l, (const float *)d_partial_out,
        num_splits, head_dim, (__half *)d_out_f16
    );
    return (int)cudaGetLastError();
}
