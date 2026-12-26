/*
 * core/cuda/xeno_mla_zipkv_cuda.cu — Clean-Room CUDA Kernels for DeepSeek-V4.1
 *                                    Absorbed MLA Latent c_KV SplitZip-12b &
 *                                    Shared-Latent (G_TILE=8) Split-K Attention
 *
 * SPDX-License-Identifier: MIT
 *
 * STATUS:
 *   - t4_sm75: verified_t4_sm75 (Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5,
 *     git_sha 88ae98c3cee85daea1146288aab727c4ac2772e7,
 *     receipt docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432):
 *     d_c=512, d_rope=64, G_TILE=8: memcmp_zero == true, esc_overflow == false,
 *     box_violations == 0, c_KV ratio 0.75041, combined ratio 0.77814,
 *     max_abs_err_exact == 0.0, max_abs_err_bnb == 0.0; vs dense BF16 G_TILE=8:
 *     (Hq=32, T=4K) 1568.834 vs 1568.082 us (0.9995x),
 *     (Hq=32, T=16K) 12879.462 vs 13016.437 us (1.0106x),
 *     (Hq=128, T=4K) 12626.968 vs 12820.785 us (1.0153x);
 *     isotropic holder_cutoff=14.0 prunes 0.0%.
 *   - gb10_sm121: verified_gb10_sm121 (NVIDIA GB10, 580.178.04, cc=12.1,
 *     receipt docs/data/gb10_breakthrough_receipt_2026_12_26.json,
 *     sha256 dd9904a93ea2e483b37acf4ee821e7d88200b5e5727386d8c04653bb6f):
 *     memcmp_zero == true, esc_overflow == false, box_violations == 0,
 *     max_abs_err_exact == 0.0, max_abs_err_bnb == 0.0; vs dense BF16 G_TILE=8:
 *     (Hq=32, T=4K) 678.510 vs 692.235 us (1.020x),
 *     (Hq=32, T=16K) 2223.379 vs 2177.107 us (0.979x),
 *     (Hq=128, T=4K) 3101.024 vs 3181.290 us (1.026x).
 *   - Reproduce via notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb (Cell 4c) or:
 *       nvcc -O3 -std=c++17 -arch=sm_75 -DXENO_MLA_CUDA_MAIN -Icore/cuda \
 *            core/cuda/xeno_mla_zipkv_cuda.cu -o /tmp/bench_mla_zipkv_t4
 *
 * DGX Spark (GB10 sm_121) & CUDA Graph constraints:
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Explicit void *stream_ptr (cudaStream_t) and device-pointer d_cur_seq on
 *     C ABI entrypoints for clean torch.cuda.CUDAGraph capture.
 *   - Zero internal cudaMalloc or cudaDeviceSynchronize inside launch wrappers.
 *
 * Architecture notes:
 *   - Absorbed DeepSeek MLA cache stores ONE latent vector per token shared by
 *     ALL query heads Hq (Hkv == 1):
 *       c_KV: d_c = 512 BF16 (1024 B raw -> 256 B codes + 512 B sm = 768 B SplitZip-12b, ~0.75x)
 *       k_pe: d_rope = 64 BF16 (128 B raw, stored raw BF16)
 *       Combined per token: 1152 B raw -> 896 B (+ sparse rare escapes <0.2%) = 0.778x
 *   - Shared-Latent CTA tiling (G_TILE = 8): loads & decompresses c_KV[t] + k_pe[t]
 *     ONCE across 8 query heads in registers (4 dims/thread across 128 threads).
 *   - Optional sound combined 576-dim (c_KV[512] || k_pe[64]) PAGE=16 FP32 bounding
 *     boxes: a full 16-token page is skipped ONLY when ALL active heads in the tile
 *     satisfy ub_g + eps_round < m_run[g] - holder_cutoff and l_run[g] > 0.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define XENO_MLA_DC       512u
#define XENO_MLA_DROPE    64u
#define XENO_MLA_COMB     (XENO_MLA_DC + XENO_MLA_DROPE) /* 576 */
#define XENO_MLA_ESC_BF16 15u
#define XENO_MLA_PAGE     16u
#define XENO_MLA_GTILE    8u

__device__ __forceinline__ float xeno_mla_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float xeno_mla_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint8_t xeno_mla_lookup_esc(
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

__device__ __forceinline__ float xeno_mla_decode_elem_f32(
    uint8_t c,
    uint8_t s,
    uint32_t idx,
    const uint8_t  *__restrict__ s_c2e,
    const uint32_t *__restrict__ ep,
    const uint8_t  *__restrict__ ee,
    uint32_t ec
) {
    uint8_t e = (c == XENO_MLA_ESC_BF16 && ec > 0u)
        ? xeno_mla_lookup_esc(ep, ee, ec, idx)
        : s_c2e[c];
    uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)e << 7) | (s & 0x7Fu));
    return xeno_mla_bf16_to_f32(bits);
}

/* Race-free 1-thread cur_seq increment launched after multi-batch append. */
extern "C" __global__ void xeno_mla_inc_cur_seq_kernel(int32_t *d_cur_seq, int32_t delta) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_cur_seq[0] += delta;
    }
}

/* ============================================================================
 * 1. SplitZip-12b Append for Absorbed MLA Latent c_KV (512) + k_pe (64)
 *    grid=(B), block=128 (4 warps)
 *    - Strictly ascending escape positions (zero global atomics via ballot+popc
 *      and 4-warp shared prefix sum).
 *    - Optional online combined 576-dim PAGE=16 FP32 bounding boxes.
 * ========================================================================== */

extern "C" __global__ void xeno_mla_append_ckv_bf16_kernel(
    const uint16_t *__restrict__ d_in_ckv,       /* [B, n_new, 512] */
    const uint16_t *__restrict__ d_in_kpe,       /* [B, n_new, 64] */
    uint32_t n_new,
    const int32_t  *__restrict__ d_cur_seq,      /* optional [1] device cursor */
    uint32_t t_start_val,
    uint32_t max_seq,
    const uint8_t  *__restrict__ d_exp_to_code,  /* [256] */
    uint8_t        *__restrict__ d_codes,        /* [B, max_seq, 256] */
    uint8_t        *__restrict__ d_sm,           /* [B, max_seq, 512] */
    uint16_t       *__restrict__ d_kpe_cache,    /* [B, max_seq, 64] */
    uint32_t       *__restrict__ d_esc_pos,      /* [B, esc_cap] */
    uint8_t        *__restrict__ d_esc_exp,      /* [B, esc_cap] */
    uint32_t       *__restrict__ d_esc_cnt,      /* [B] */
    uint32_t       *__restrict__ d_esc_overflow, /* optional [B] */
    uint32_t esc_cap,
    float          *__restrict__ d_box_lo,       /* optional [B, max_pages, 576] */
    float          *__restrict__ d_box_hi        /* optional [B, max_pages, 576] */
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    __shared__ uint8_t  s_e2c[256];
    __shared__ uint32_t s_wcnt[4];
    __shared__ uint32_t s_wbase[4];
    __shared__ uint32_t s_round_total;
    __shared__ uint32_t s_esc_cnt;
    __shared__ uint32_t s_esc_ovf;
    __shared__ uint32_t s_t_start;

    for (uint32_t i = tid; i < 256u; i += 128u) {
        s_e2c[i] = d_exp_to_code[i];
    }
    if (tid == 0u) {
        s_esc_cnt = d_esc_cnt[b];
        s_esc_ovf = d_esc_overflow ? d_esc_overflow[b] : 0u;
        int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
        s_t_start = (cur < 0) ? 0u : (uint32_t)cur;
    }
    __syncthreads();

    uint32_t t_start = s_t_start;
    int has_boxes = (d_box_lo != nullptr && d_box_hi != nullptr);
    uint32_t max_pages = (max_seq + XENO_MLA_PAGE - 1u) / XENO_MLA_PAGE;

    uint8_t  *b_codes = d_codes + (size_t)b * (size_t)max_seq * 256u;
    uint8_t  *b_sm    = d_sm    + (size_t)b * (size_t)max_seq * XENO_MLA_DC;
    uint16_t *b_kpe   = d_kpe_cache + (size_t)b * (size_t)max_seq * XENO_MLA_DROPE;
    uint32_t *b_ep    = d_esc_pos + (size_t)b * (size_t)esc_cap;
    uint8_t  *b_ee    = d_esc_exp + (size_t)b * (size_t)esc_cap;
    float    *b_lo    = has_boxes ? (d_box_lo + (size_t)b * (size_t)max_pages * XENO_MLA_COMB) : nullptr;
    float    *b_hi    = has_boxes ? (d_box_hi + (size_t)b * (size_t)max_pages * XENO_MLA_COMB) : nullptr;

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        if (t >= max_seq) break; /* uniform across CTA */

        const uint16_t *in_ckv = d_in_ckv + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_MLA_DC;
        const uint16_t *in_kpe = d_in_kpe + ((size_t)b * (size_t)n_new + (size_t)nt) * XENO_MLA_DROPE;
        uint8_t  *codes_dst = b_codes + (size_t)t * 256u;
        uint8_t  *sm_dst    = b_sm    + (size_t)t * XENO_MLA_DC;
        uint16_t *kpe_dst   = b_kpe   + (size_t)t * XENO_MLA_DROPE;
        uint32_t page_idx   = t / XENO_MLA_PAGE;
        int      is_page_st = ((t & (XENO_MLA_PAGE - 1u)) == 0u);
        float   *blo        = has_boxes ? (b_lo + (size_t)page_idx * XENO_MLA_COMB) : nullptr;
        float   *bhi        = has_boxes ? (b_hi + (size_t)page_idx * XENO_MLA_COMB) : nullptr;

        /* 4 rounds x 128 threads = 512 dims in strict ascending index order */
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t d = r * 128u + tid;
            uint16_t u = in_ckv[d];
            uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
            uint8_t c = s_e2c[e];
            sm_dst[d] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));

            uint8_t c_odd = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)c, 1);
            if ((lane & 1u) == 0u) {
                codes_dst[d >> 1] = (uint8_t)((c & 0x0Fu) | ((c_odd & 0x0Fu) << 4));
            }

            if (has_boxes) {
                float vf = xeno_mla_bf16_to_f32(u);
                if (is_page_st) {
                    blo[d] = vf;
                    bhi[d] = vf;
                } else {
                    blo[d] = fminf(blo[d], vf);
                    bhi[d] = fmaxf(bhi[d], vf);
                }
            }

            uint32_t is_esc = (uint32_t)(c == XENO_MLA_ESC_BF16);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (lane == 0u) {
                s_wcnt[wid] = (uint32_t)__popc(mask);
            }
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
                    b_ep[slot] = t * XENO_MLA_DC + d;
                    b_ee[slot] = e;
                } else {
                    atomicExch(&s_esc_ovf, 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                s_esc_cnt += s_round_total;
            }
            __syncthreads();
        }

        if (tid < XENO_MLA_DROPE) {
            uint16_t kp = in_kpe[tid];
            kpe_dst[tid] = kp;
            if (has_boxes) {
                float kf = xeno_mla_bf16_to_f32(kp);
                uint32_t bd = XENO_MLA_DC + tid;
                if (is_page_st) {
                    blo[bd] = kf;
                    bhi[bd] = kf;
                } else {
                    blo[bd] = fminf(blo[bd], kf);
                    bhi[bd] = fmaxf(bhi[bd], kf);
                }
            }
        }
    }

    if (tid == 0u) {
        d_esc_cnt[b] = s_esc_cnt;
        if (d_esc_overflow && s_esc_ovf) {
            d_esc_overflow[b] = 1u;
        }
    }
}

/* ============================================================================
 * 2. Lossless Decode Kernel for c_KV Round-Trip Verification (memcmp == 0)
 *    grid=((n_tokens * 256 + 255) / 256, B), block=256 (2 elems/thread)
 * ========================================================================== */

extern "C" __global__ void xeno_mla_decode_ckv_bf16_kernel(
    const uint8_t  *__restrict__ d_codes,      /* [B, max_seq, 256] */
    const uint8_t  *__restrict__ d_sm,         /* [B, max_seq, 512] */
    const uint32_t *__restrict__ d_esc_pos,    /* [B, esc_cap] */
    const uint8_t  *__restrict__ d_esc_exp,    /* [B, esc_cap] */
    const uint32_t *__restrict__ d_esc_cnt,    /* [B] */
    uint32_t esc_cap,
    const uint8_t  *__restrict__ d_c2e,        /* [16] */
    uint32_t max_seq,
    uint32_t n_tokens,
    uint16_t       *__restrict__ d_out_ckv     /* [B, n_tokens, 512] */
) {
    __shared__ uint8_t s_c2e[16];
    if (threadIdx.x < 16u) {
        s_c2e[threadIdx.x] = d_c2e[threadIdx.x];
    }
    __syncthreads();

    uint32_t b = blockIdx.y;
    size_t pair_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n_pairs = (size_t)n_tokens * 256u;
    if (pair_idx >= n_pairs) return;

    const uint8_t  *b_codes = d_codes + (size_t)b * (size_t)max_seq * 256u;
    const uint8_t  *b_sm    = d_sm    + (size_t)b * (size_t)max_seq * XENO_MLA_DC;
    const uint32_t *b_ep    = d_esc_pos + (size_t)b * (size_t)esc_cap;
    const uint8_t  *b_ee    = d_esc_exp + (size_t)b * (size_t)esc_cap;
    uint32_t ec = d_esc_cnt[b];
    if (ec > esc_cap) ec = esc_cap;

    uint16_t *b_out = d_out_ckv + (size_t)b * (size_t)n_tokens * XENO_MLA_DC;

    uint8_t byte = b_codes[pair_idx];
    size_t i0 = pair_idx * 2u;
    size_t i1 = i0 + 1u;

    uint8_t c0 = (uint8_t)(byte & 0x0Fu);
    uint8_t s0 = b_sm[i0];
    uint8_t e0 = (c0 == XENO_MLA_ESC_BF16 && ec > 0u)
        ? xeno_mla_lookup_esc(b_ep, b_ee, ec, (uint32_t)i0)
        : s_c2e[c0];
    b_out[i0] = (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | ((uint16_t)e0 << 7) | (s0 & 0x7Fu));

    uint8_t c1 = (uint8_t)(byte >> 4);
    uint8_t s1 = b_sm[i1];
    uint8_t e1 = (c1 == XENO_MLA_ESC_BF16 && ec > 0u)
        ? xeno_mla_lookup_esc(b_ep, b_ee, ec, (uint32_t)i1)
        : s_c2e[c1];
    b_out[i1] = (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | ((uint16_t)e1 << 7) | (s1 & 0x7Fu));
}

/* ============================================================================
 * 3. Shared-Latent Absorbed MLA Split-K Decode Attention (G_TILE = 8)
 *    grid=(num_splits, (Hq + 7) / 8, B), block=128 (4 warps)
 *    Loads & decompresses c_KV[t] ONCE per 8 query heads via coalesced
 *    uint16_t code + uint32_t sm loads (4 dims/thread).
 *    Optional sound combined 576-dim PAGE=16 bounding-box pruning.
 * ========================================================================== */

extern "C" __global__ void xeno_mla_attend_absorbed_splitk_kernel(
    const float    *__restrict__ d_q_nope,       /* [B, Hq, 512] */
    const float    *__restrict__ d_q_pe,         /* [B, Hq, 64] */
    const uint8_t  *__restrict__ d_codes,        /* [B, max_seq, 256] */
    const uint8_t  *__restrict__ d_sm,           /* [B, max_seq, 512] */
    const uint16_t *__restrict__ d_kpe_cache,    /* [B, max_seq, 64] */
    const uint32_t *__restrict__ d_esc_pos,      /* [B, esc_cap] */
    const uint8_t  *__restrict__ d_esc_exp,      /* [B, esc_cap] */
    const uint32_t *__restrict__ d_esc_cnt,      /* [B] */
    uint32_t esc_cap,
    const uint8_t  *__restrict__ d_c2e,          /* [16] */
    const float    *__restrict__ d_box_lo,       /* optional [B, max_pages, 576] */
    const float    *__restrict__ d_box_hi,       /* optional [B, max_pages, 576] */
    uint32_t       *__restrict__ d_pages_pruned, /* optional [1] counter */
    const int32_t  *__restrict__ d_cur_seq,      /* optional [1] device seq_len */
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float holder_cutoff,                         /* <= 0 disables pruning */
    float          *__restrict__ d_part_o,       /* [B, Hq, num_splits, 512] */
    float          *__restrict__ d_part_m,       /* [B, Hq, num_splits] */
    float          *__restrict__ d_part_l        /* [B, Hq, num_splits] */
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base   = blockIdx.y * XENO_MLA_GTILE;
    uint32_t b        = blockIdx.z;
    uint32_t tid      = threadIdx.x;
    uint32_t lane     = tid & 31u;
    uint32_t wid      = tid >> 5;

    uint32_t g_count = (h_base + XENO_MLA_GTILE <= Hq) ? XENO_MLA_GTILE : (Hq - h_base);
    uint32_t d0 = tid * 4u;

    __shared__ uint8_t  s_c2e[16];
    __shared__ float    s_qpe[XENO_MLA_GTILE][XENO_MLA_DROPE];
    __shared__ float    s_red[4][XENO_MLA_GTILE];
    __shared__ float    s_m[XENO_MLA_GTILE];
    __shared__ float    s_l[XENO_MLA_GTILE];
    __shared__ float    s_alpha[XENO_MLA_GTILE];
    __shared__ float    s_beta[XENO_MLA_GTILE];
    __shared__ int      s_skip_page;
    __shared__ uint32_t s_seq_len;
    __shared__ uint32_t s_esc_cnt;

    if (tid < 16u) s_c2e[tid] = d_c2e[tid];
    if (tid < XENO_MLA_GTILE) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0u) {
        int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)seq_len_val;
        uint32_t sl = (cur < 0) ? 0u : (uint32_t)cur;
        s_seq_len = (sl > max_seq) ? max_seq : sl;
        uint32_t ec = d_esc_cnt[b];
        s_esc_cnt = (ec > esc_cap) ? esc_cap : ec;
    }

    float qn[XENO_MLA_GTILE][4];
    float o_acc[XENO_MLA_GTILE][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_MLA_GTILE; ++g) {
        if (g < g_count) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MLA_DC + d0;
            qn[g][0] = qg[0];
            qn[g][1] = qg[1];
            qn[g][2] = qg[2];
            qn[g][3] = qg[3];
            if (tid < XENO_MLA_DROPE) {
                s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MLA_DROPE + tid];
            }
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        o_acc[g][0] = 0.0f; o_acc[g][1] = 0.0f; o_acc[g][2] = 0.0f; o_acc[g][3] = 0.0f;
    }
    __syncthreads();

    uint32_t seq_len = s_seq_len;
    uint32_t ec = s_esc_cnt;

    /* Align split boundaries to PAGE=16 when possible for clean full-page pruning */
    uint32_t total_pages = (seq_len + XENO_MLA_PAGE - 1u) / XENO_MLA_PAGE;
    uint32_t pages_per_split = (total_pages + num_splits - 1u) / num_splits;
    if (pages_per_split == 0u) pages_per_split = 1u;
    uint32_t p_lo = split_id * pages_per_split;
    uint32_t p_hi = p_lo + pages_per_split;
    if (p_hi > total_pages) p_hi = total_pages;

    if (p_lo >= p_hi) {
        for (uint32_t g = 0u; g < g_count; ++g) {
            size_t h_idx = (size_t)b * (size_t)Hq + (size_t)(h_base + g);
            size_t sm_idx = h_idx * (size_t)num_splits + (size_t)split_id;
            if (tid == 0u) {
                d_part_m[sm_idx] = -1e30f;
                d_part_l[sm_idx] = 0.0f;
            }
            float *po = d_part_o + sm_idx * XENO_MLA_DC + d0;
            po[0] = 0.0f; po[1] = 0.0f; po[2] = 0.0f; po[3] = 0.0f;
        }
        return;
    }

    const uint8_t  *b_codes = d_codes + (size_t)b * (size_t)max_seq * 256u;
    const uint8_t  *b_sm    = d_sm    + (size_t)b * (size_t)max_seq * XENO_MLA_DC;
    const uint16_t *b_kpe   = d_kpe_cache + (size_t)b * (size_t)max_seq * XENO_MLA_DROPE;
    const uint32_t *b_ep    = d_esc_pos + (size_t)b * (size_t)esc_cap;
    const uint8_t  *b_ee    = d_esc_exp + (size_t)b * (size_t)esc_cap;
    int has_boxes = (holder_cutoff > 0.0f && d_box_lo != nullptr && d_box_hi != nullptr);
    uint32_t max_pages = (max_seq + XENO_MLA_PAGE - 1u) / XENO_MLA_PAGE;
    const float *b_lo = has_boxes ? (d_box_lo + (size_t)b * (size_t)max_pages * XENO_MLA_COMB) : nullptr;
    const float *b_hi = has_boxes ? (d_box_hi + (size_t)b * (size_t)max_pages * XENO_MLA_COMB) : nullptr;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        uint32_t t_lo = p * XENO_MLA_PAGE;
        uint32_t t_hi = t_lo + XENO_MLA_PAGE;
        if (t_hi > seq_len) t_hi = seq_len;

        /* Sound combined 576-dim page-box upper bound check (only on full finalized pages) */
        if (has_boxes && (t_hi - t_lo == XENO_MLA_PAGE)) {
            const float *plo = b_lo + (size_t)p * XENO_MLA_COMB;
            const float *phi = b_hi + (size_t)p * XENO_MLA_COMB;
            float ub_ck_lo0 = plo[d0], ub_ck_lo1 = plo[d0 + 1u], ub_ck_lo2 = plo[d0 + 2u], ub_ck_lo3 = plo[d0 + 3u];
            float ub_ck_hi0 = phi[d0], ub_ck_hi1 = phi[d0 + 1u], ub_ck_hi2 = phi[d0 + 2u], ub_ck_hi3 = phi[d0 + 3u];
            float kp_lo = (tid < XENO_MLA_DROPE) ? plo[XENO_MLA_DC + tid] : 0.0f;
            float kp_hi = (tid < XENO_MLA_DROPE) ? phi[XENO_MLA_DC + tid] : 0.0f;

            for (uint32_t g = 0u; g < g_count; ++g) {
                float u = 0.0f;
                u = fmaf(qn[g][0], (qn[g][0] >= 0.0f) ? ub_ck_hi0 : ub_ck_lo0, u);
                u = fmaf(qn[g][1], (qn[g][1] >= 0.0f) ? ub_ck_hi1 : ub_ck_lo1, u);
                u = fmaf(qn[g][2], (qn[g][2] >= 0.0f) ? ub_ck_hi2 : ub_ck_lo2, u);
                u = fmaf(qn[g][3], (qn[g][3] >= 0.0f) ? ub_ck_hi3 : ub_ck_lo3, u);
                if (tid < XENO_MLA_DROPE) {
                    float qp = s_qpe[g][tid];
                    u = fmaf(qp, (qp >= 0.0f) ? kp_hi : kp_lo, u);
                }
                u = xeno_mla_warp_sum(u);
                if (lane == 0u) s_red[wid][g] = u;
            }
            __syncthreads();

            if (tid == 0u) {
                int skip_all = 1;
                for (uint32_t g = 0u; g < g_count; ++g) {
                    if (s_l[g] <= 0.0f) {
                        skip_all = 0;
                        break;
                    }
                    float ub_g = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * scale;
                    float slack = fabsf(ub_g) * 1e-4f + 1e-5f;
                    if (ub_g + slack >= s_m[g] - holder_cutoff) {
                        skip_all = 0;
                        break;
                    }
                }
                s_skip_page = skip_all;
                if (skip_all && d_pages_pruned) {
                    atomicAdd(d_pages_pruned, 1u);
                }
            }
            __syncthreads();

            if (s_skip_page) {
                continue; /* uniform across CTA */
            }
        }

        for (uint32_t t = t_lo; t < t_hi; ++t) {
            const uint8_t  *codes_t = b_codes + (size_t)t * 256u;
            const uint8_t  *sm_t    = b_sm    + (size_t)t * XENO_MLA_DC;
            const uint16_t *kpe_t   = b_kpe   + (size_t)t * XENO_MLA_DROPE;

            uint16_t c2 = ((const uint16_t *)codes_t)[tid];
            uint32_t s4 = ((const uint32_t *)sm_t)[tid];
            uint32_t idx_base = t * XENO_MLA_DC + d0;

            float ck0 = xeno_mla_decode_elem_f32((uint8_t)(c2 & 0x0Fu),        (uint8_t)(s4 & 0xFFu),         idx_base + 0u, s_c2e, b_ep, b_ee, ec);
            float ck1 = xeno_mla_decode_elem_f32((uint8_t)((c2 >> 4) & 0x0Fu), (uint8_t)((s4 >> 8) & 0xFFu),  idx_base + 1u, s_c2e, b_ep, b_ee, ec);
            float ck2 = xeno_mla_decode_elem_f32((uint8_t)((c2 >> 8) & 0x0Fu), (uint8_t)((s4 >> 16) & 0xFFu), idx_base + 2u, s_c2e, b_ep, b_ee, ec);
            float ck3 = xeno_mla_decode_elem_f32((uint8_t)((c2 >> 12) & 0x0Fu),(uint8_t)((s4 >> 24) & 0xFFu), idx_base + 3u, s_c2e, b_ep, b_ee, ec);

            float kpe_val = (tid < XENO_MLA_DROPE) ? xeno_mla_bf16_to_f32(kpe_t[tid]) : 0.0f;

            for (uint32_t g = 0u; g < g_count; ++g) {
                float acc = fmaf(qn[g][0], ck0, 0.0f);
                acc = fmaf(qn[g][1], ck1, acc);
                acc = fmaf(qn[g][2], ck2, acc);
                acc = fmaf(qn[g][3], ck3, acc);
                if (tid < XENO_MLA_DROPE) {
                    acc = fmaf(s_qpe[g][tid], kpe_val, acc);
                }
                acc = xeno_mla_warp_sum(acc);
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
    }

    for (uint32_t g = 0u; g < g_count; ++g) {
        size_t h_idx = (size_t)b * (size_t)Hq + (size_t)(h_base + g);
        size_t sm_idx = h_idx * (size_t)num_splits + (size_t)split_id;
        if (tid == 0u) {
            d_part_m[sm_idx] = s_m[g];
            d_part_l[sm_idx] = s_l[g];
        }
        float *po = d_part_o + sm_idx * XENO_MLA_DC + d0;
        po[0] = o_acc[g][0];
        po[1] = o_acc[g][1];
        po[2] = o_acc[g][2];
        po[3] = o_acc[g][3];
    }
}

/* ============================================================================
 * 4. Exact Log-Sum-Exp Split-K Combine Kernel
 *    grid=(Hq, B), block=128 (4 dims/thread across d_c = 512)
 * ========================================================================== */

extern "C" __global__ void xeno_mla_attend_reduce_kernel(
    const float *__restrict__ d_part_o, /* [B, Hq, num_splits, 512] */
    const float *__restrict__ d_part_m, /* [B, Hq, num_splits] */
    const float *__restrict__ d_part_l, /* [B, Hq, num_splits] */
    uint32_t Hq,
    uint32_t num_splits,
    float       *__restrict__ d_out     /* [B, Hq, 512] */
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t d0 = tid * 4u;

    size_t h_idx = (size_t)b * (size_t)Hq + (size_t)h;
    const float *pm = d_part_m + h_idx * (size_t)num_splits;
    const float *pl = d_part_l + h_idx * (size_t)num_splits;
    const float *po_base = d_part_o + h_idx * (size_t)num_splits * XENO_MLA_DC + d0;

    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) {
            m_max = fmaxf(m_max, pm[s]);
        }
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = pl[s];
        if (ls > 0.0f) {
            float w = expf(pm[s] - m_max);
            l_tot += ls * w;
            const float *ps = po_base + (size_t)s * XENO_MLA_DC;
            o0 = fmaf(ps[0], w, o0);
            o1 = fmaf(ps[1], w, o1);
            o2 = fmaf(ps[2], w, o2);
            o3 = fmaf(ps[3], w, o3);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float *dst = d_out + h_idx * XENO_MLA_DC + d0;
    dst[0] = o0 * inv_l;
    dst[1] = o1 * inv_l;
    dst[2] = o2 * inv_l;
    dst[3] = o3 * inv_l;
}

/* ============================================================================
 * 5. C ABI Launch Wrappers (explicit stream_ptr, zero internal allocations)
 * ========================================================================== */

extern "C" int xeno_cuda_mla_append_ckv_bf16(
    const uint16_t *d_in_ckv,
    const uint16_t *d_in_kpe,
    uint32_t n_new,
    int32_t        *d_cur_seq,      /* optional device cursor */
    uint32_t t_start_val,
    int update_cur_seq,
    uint32_t max_seq,
    const uint8_t  *d_exp_to_code,
    uint8_t        *d_codes,
    uint8_t        *d_sm,
    uint16_t       *d_kpe_cache,
    uint32_t       *d_esc_pos,
    uint8_t        *d_esc_exp,
    uint32_t       *d_esc_cnt,
    uint32_t       *d_esc_overflow,
    uint32_t esc_cap,
    float          *d_box_lo,
    float          *d_box_hi,
    uint32_t B,
    void           *stream_ptr
) {
    if (!d_in_ckv || !d_in_kpe || !d_exp_to_code || !d_codes || !d_sm ||
        !d_kpe_cache || !d_esc_pos || !d_esc_exp || !d_esc_cnt ||
        B == 0u || max_seq == 0u || n_new == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_mla_append_ckv_bf16_kernel<<<B, 128u, 0, stream>>>(
        d_in_ckv, d_in_kpe, n_new, d_cur_seq, t_start_val, max_seq,
        d_exp_to_code, d_codes, d_sm, d_kpe_cache,
        d_esc_pos, d_esc_exp, d_esc_cnt, d_esc_overflow, esc_cap,
        d_box_lo, d_box_hi
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (d_cur_seq && update_cur_seq) {
        xeno_mla_inc_cur_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_mla_decode_ckv_bf16(
    const uint8_t  *d_codes,
    const uint8_t  *d_sm,
    const uint32_t *d_esc_pos,
    const uint8_t  *d_esc_exp,
    const uint32_t *d_esc_cnt,
    uint32_t esc_cap,
    const uint8_t  *d_c2e,
    uint32_t B,
    uint32_t max_seq,
    uint32_t n_tokens,
    uint16_t       *d_out_ckv,
    void           *stream_ptr
) {
    if (!d_codes || !d_sm || !d_esc_pos || !d_esc_exp || !d_esc_cnt ||
        !d_c2e || !d_out_ckv || B == 0u || max_seq == 0u || n_tokens == 0u) {
        return -1;
    }
    if (n_tokens > max_seq) return -1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    size_t n_pairs = (size_t)n_tokens * 256u;
    size_t blocks = (n_pairs + 255u) / 256u;
    if (blocks > 2147483647u) return -1;
    dim3 grid((unsigned int)blocks, B);
    xeno_mla_decode_ckv_bf16_kernel<<<grid, 256u, 0, stream>>>(
        d_codes, d_sm, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
        d_c2e, max_seq, n_tokens, d_out_ckv
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_mla_attend_splitk_f32(
    const float    *d_q_nope,
    const float    *d_q_pe,
    const uint8_t  *d_codes,
    const uint8_t  *d_sm,
    const uint16_t *d_kpe_cache,
    const uint32_t *d_esc_pos,
    const uint8_t  *d_esc_exp,
    const uint32_t *d_esc_cnt,
    uint32_t esc_cap,
    const uint8_t  *d_c2e,
    const float    *d_box_lo,
    const float    *d_box_hi,
    uint32_t       *d_pages_pruned,
    const int32_t  *d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t B,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float holder_cutoff,
    float          *d_part_o,
    float          *d_part_m,
    float          *d_part_l,
    float          *d_out,
    void           *stream_ptr
) {
    if (!d_q_nope || !d_q_pe || !d_codes || !d_sm || !d_kpe_cache ||
        !d_esc_pos || !d_esc_exp || !d_esc_cnt || !d_c2e ||
        !d_part_o || !d_part_m || !d_part_l || !d_out ||
        B == 0u || Hq == 0u || max_seq == 0u || num_splits == 0u) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t head_tiles = (Hq + XENO_MLA_GTILE - 1u) / XENO_MLA_GTILE;
    dim3 grid(num_splits, head_tiles, B);
    xeno_mla_attend_absorbed_splitk_kernel<<<grid, 128u, 0, stream>>>(
        d_q_nope, d_q_pe, d_codes, d_sm, d_kpe_cache,
        d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap, d_c2e,
        d_box_lo, d_box_hi, d_pages_pruned,
        d_cur_seq, seq_len_val, max_seq, Hq, num_splits, scale, holder_cutoff,
        d_part_o, d_part_m, d_part_l
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 rgrid(Hq, B);
    xeno_mla_attend_reduce_kernel<<<rgrid, 128u, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, Hq, num_splits, d_out
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * 6. Standalone T4/GB10 Verification & Benchmark Harness (-DXENO_MLA_CUDA_MAIN)
 * ========================================================================== */

#ifdef XENO_MLA_CUDA_MAIN

#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define MLA_CHECK(expr) do {                                                   \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                       \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__);          \
        return 1;                                                              \
    }                                                                          \
} while (0)

/* Dense BF16 baseline (same Shared-Latent G_TILE=8 Split-K structure for fair comparison) */
__global__ void xeno_mla_dense_bf16_splitk_kernel(
    const float    *__restrict__ d_q_nope,
    const float    *__restrict__ d_q_pe,
    const uint16_t *__restrict__ d_ckv_bf16,
    const uint16_t *__restrict__ d_kpe_bf16,
    uint32_t seq_len,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o,
    float          *__restrict__ d_part_m,
    float          *__restrict__ d_part_l
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base   = blockIdx.y * XENO_MLA_GTILE;
    uint32_t b        = blockIdx.z;
    uint32_t tid      = threadIdx.x;
    uint32_t lane     = tid & 31u;
    uint32_t wid      = tid >> 5;

    uint32_t g_count = (h_base + XENO_MLA_GTILE <= Hq) ? XENO_MLA_GTILE : (Hq - h_base);
    uint32_t d0 = tid * 4u;

    __shared__ float s_qpe[XENO_MLA_GTILE][XENO_MLA_DROPE];
    __shared__ float s_red[4][XENO_MLA_GTILE];
    __shared__ float s_m[XENO_MLA_GTILE];
    __shared__ float s_l[XENO_MLA_GTILE];
    __shared__ float s_alpha[XENO_MLA_GTILE];
    __shared__ float s_beta[XENO_MLA_GTILE];

    if (tid < XENO_MLA_GTILE) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }

    float qn[XENO_MLA_GTILE][4];
    float o_acc[XENO_MLA_GTILE][4];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_MLA_GTILE; ++g) {
        if (g < g_count) {
            const float *qg = d_q_nope + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MLA_DC + d0;
            qn[g][0] = qg[0]; qn[g][1] = qg[1]; qn[g][2] = qg[2]; qn[g][3] = qg[3];
            if (tid < XENO_MLA_DROPE) {
                s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_MLA_DROPE + tid];
            }
        } else {
            qn[g][0] = 0.0f; qn[g][1] = 0.0f; qn[g][2] = 0.0f; qn[g][3] = 0.0f;
        }
        o_acc[g][0] = 0.0f; o_acc[g][1] = 0.0f; o_acc[g][2] = 0.0f; o_acc[g][3] = 0.0f;
    }
    __syncthreads();

    uint32_t total_pages = (seq_len + XENO_MLA_PAGE - 1u) / XENO_MLA_PAGE;
    uint32_t pages_per_split = (total_pages + num_splits - 1u) / num_splits;
    if (pages_per_split == 0u) pages_per_split = 1u;
    uint32_t t_lo = split_id * pages_per_split * XENO_MLA_PAGE;
    uint32_t t_hi = (split_id + 1u) * pages_per_split * XENO_MLA_PAGE;
    if (t_hi > seq_len) t_hi = seq_len;

    const uint16_t *b_ckv = d_ckv_bf16 + (size_t)b * (size_t)max_seq * XENO_MLA_DC;
    const uint16_t *b_kpe = d_kpe_bf16 + (size_t)b * (size_t)max_seq * XENO_MLA_DROPE;

    for (uint32_t t = t_lo; t < t_hi; ++t) {
        const uint16_t *ct = b_ckv + (size_t)t * XENO_MLA_DC + d0;
        uint2 raw4 = *((const uint2 *)ct);
        float ck0 = xeno_mla_bf16_to_f32((uint16_t)(raw4.x & 0xFFFFu));
        float ck1 = xeno_mla_bf16_to_f32((uint16_t)(raw4.x >> 16));
        float ck2 = xeno_mla_bf16_to_f32((uint16_t)(raw4.y & 0xFFFFu));
        float ck3 = xeno_mla_bf16_to_f32((uint16_t)(raw4.y >> 16));
        float kpe_val = (tid < XENO_MLA_DROPE) ? xeno_mla_bf16_to_f32(b_kpe[(size_t)t * XENO_MLA_DROPE + tid]) : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = fmaf(qn[g][0], ck0, 0.0f);
            acc = fmaf(qn[g][1], ck1, acc);
            acc = fmaf(qn[g][2], ck2, acc);
            acc = fmaf(qn[g][3], ck3, acc);
            if (tid < XENO_MLA_DROPE) acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            acc = xeno_mla_warp_sum(acc);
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
                s_alpha[g] = alpha; s_beta[g] = beta;
                s_m[g] = m_new; s_l[g] = l_old * alpha + beta;
            }
        }
        __syncthreads();

        for (uint32_t g = 0u; g < g_count; ++g) {
            float a = s_alpha[g], bt = s_beta[g];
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
        float *po = d_part_o + sm_idx * XENO_MLA_DC + d0;
        po[0] = o_acc[g][0]; po[1] = o_acc[g][1]; po[2] = o_acc[g][2]; po[3] = o_acc[g][3];
    }
}

static uint64_t mla_rng = 0xD1B54A32D192ED03ULL;
static float mla_randn(float std) {
    auto next_u = []() {
        uint64_t z = (mla_rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    float u1 = ((float)(next_u() & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
    float u2 = (float)(next_u() & 0xFFFFFFu) / (float)0x1000000u;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * std;
}

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

int main(void) {
    cudaDeviceProp prop;
    MLA_CHECK(cudaGetDeviceProperties(&prop, 0));

    struct Cfg { uint32_t Hq; uint32_t T; uint32_t splits; };
    const Cfg cfgs[3] = {
        {32u,  4096u,  32u},
        {32u,  16384u, 64u},
        {128u, 4096u,  32u},
    };

    cudaStream_t stream = nullptr;
    MLA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    MLA_CHECK(cudaEventCreate(&ev0));
    MLA_CHECK(cudaEventCreate(&ev1));

    printf("{\n");
    printf("  \"status\": \"measured\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"d_c\": %u,\n  \"d_rope\": %u,\n  \"g_tile\": %u,\n",
           XENO_MLA_DC, XENO_MLA_DROPE, XENO_MLA_GTILE);
    printf("  \"configs\": [\n");

    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t B = 1u;
        const uint32_t Hq = cfgs[ci].Hq;
        const uint32_t T = cfgs[ci].T;
        const uint32_t splits = cfgs[ci].splits;
        const uint32_t max_pages = (T + XENO_MLA_PAGE - 1u) / XENO_MLA_PAGE;
        const uint32_t esc_cap = (uint32_t)(((size_t)T * XENO_MLA_DC) / 32u + 4096u);
        const float scale = 1.0f / sqrtf((float)XENO_MLA_COMB);

        std::vector<uint16_t> h_ckv((size_t)T * XENO_MLA_DC);
        std::vector<uint16_t> h_kpe((size_t)T * XENO_MLA_DROPE);
        uint32_t hist[256] = {0};
        for (size_t i = 0u; i < h_ckv.size(); ++i) {
            uint16_t bits = f32_to_bf16_bits(mla_randn(0.25f));
            h_ckv[i] = bits;
            hist[(bits >> 7) & 0xFFu]++;
        }
        for (size_t i = 0u; i < h_kpe.size(); ++i) {
            h_kpe[i] = f32_to_bf16_bits(mla_randn(0.25f));
        }

        /* Build top-15 exponent codebook */
        std::vector<uint32_t> order(256);
        for (uint32_t e = 0u; e < 256u; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return hist[a] > hist[b]; });
        uint8_t h_e2c[256], h_c2e[16];
        memset(h_e2c, XENO_MLA_ESC_BF16, sizeof(h_e2c));
        memset(h_c2e, 0, sizeof(h_c2e));
        for (uint8_t c = 0u; c < 15u; ++c) {
            h_e2c[order[c]] = c;
            h_c2e[c] = (uint8_t)order[c];
        }

        std::vector<float> h_qn((size_t)Hq * XENO_MLA_DC), h_qp((size_t)Hq * XENO_MLA_DROPE);
        for (auto &v : h_qn) v = mla_randn(1.0f);
        for (auto &v : h_qp) v = mla_randn(1.0f);

        uint16_t *d_ckv = nullptr, *d_ckv_dec = nullptr, *d_kpe = nullptr, *d_kpe_cache = nullptr;
        uint8_t *d_e2c = nullptr, *d_c2e = nullptr, *d_codes = nullptr, *d_sm = nullptr, *d_esc_exp = nullptr;
        uint32_t *d_esc_pos = nullptr, *d_esc_cnt = nullptr, *d_esc_ovf = nullptr, *d_pruned = nullptr;
        float *d_box_lo = nullptr, *d_box_hi = nullptr, *d_qn = nullptr, *d_qp = nullptr;
        float *d_part_o = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
        float *d_out_dense = nullptr, *d_out_exact = nullptr, *d_out_bnb = nullptr;

        MLA_CHECK(cudaMalloc(&d_ckv, h_ckv.size() * sizeof(uint16_t)));
        MLA_CHECK(cudaMalloc(&d_ckv_dec, h_ckv.size() * sizeof(uint16_t)));
        MLA_CHECK(cudaMalloc(&d_kpe, h_kpe.size() * sizeof(uint16_t)));
        MLA_CHECK(cudaMalloc(&d_kpe_cache, h_kpe.size() * sizeof(uint16_t)));
        MLA_CHECK(cudaMalloc(&d_e2c, 256u));
        MLA_CHECK(cudaMalloc(&d_c2e, 16u));
        MLA_CHECK(cudaMalloc(&d_codes, (size_t)T * 256u));
        MLA_CHECK(cudaMalloc(&d_sm, (size_t)T * XENO_MLA_DC));
        MLA_CHECK(cudaMalloc(&d_esc_pos, (size_t)esc_cap * sizeof(uint32_t)));
        MLA_CHECK(cudaMalloc(&d_esc_exp, (size_t)esc_cap));
        MLA_CHECK(cudaMalloc(&d_esc_cnt, sizeof(uint32_t)));
        MLA_CHECK(cudaMalloc(&d_esc_ovf, sizeof(uint32_t)));
        MLA_CHECK(cudaMalloc(&d_pruned, sizeof(uint32_t)));
        MLA_CHECK(cudaMalloc(&d_box_lo, (size_t)max_pages * XENO_MLA_COMB * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_box_hi, (size_t)max_pages * XENO_MLA_COMB * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_qn, h_qn.size() * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_qp, h_qp.size() * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_part_o, (size_t)Hq * splits * XENO_MLA_DC * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_part_m, (size_t)Hq * splits * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_part_l, (size_t)Hq * splits * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_out_dense, (size_t)Hq * XENO_MLA_DC * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_out_exact, (size_t)Hq * XENO_MLA_DC * sizeof(float)));
        MLA_CHECK(cudaMalloc(&d_out_bnb, (size_t)Hq * XENO_MLA_DC * sizeof(float)));

        MLA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemcpy(d_e2c, h_e2c, 256u, cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemcpy(d_c2e, h_c2e, 16u, cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice));
        MLA_CHECK(cudaMemset(d_esc_cnt, 0, sizeof(uint32_t)));
        MLA_CHECK(cudaMemset(d_esc_ovf, 0, sizeof(uint32_t)));
        MLA_CHECK(cudaMemset(d_pruned, 0, sizeof(uint32_t)));

        int rc_app = xeno_cuda_mla_append_ckv_bf16(
            d_ckv, d_kpe, T, nullptr, 0u, 0, T, d_e2c,
            d_codes, d_sm, d_kpe_cache, d_esc_pos, d_esc_exp, d_esc_cnt, d_esc_ovf, esc_cap,
            d_box_lo, d_box_hi, B, stream
        );
        int rc_dec = xeno_cuda_mla_decode_ckv_bf16(
            d_codes, d_sm, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
            d_c2e, B, T, T, d_ckv_dec, stream
        );
        MLA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_dec(h_ckv.size());
        uint32_t h_ec = 0u, h_ovf = 0u;
        MLA_CHECK(cudaMemcpy(h_dec.data(), d_ckv_dec, h_ckv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        MLA_CHECK(cudaMemcpy(&h_ec, d_esc_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        MLA_CHECK(cudaMemcpy(&h_ovf, d_esc_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int memcmp_zero = (memcmp(h_dec.data(), h_ckv.data(), h_ckv.size() * sizeof(uint16_t)) == 0) ? 1 : 0;

        /* Verify GPU box soundness on first 64 pages */
        std::vector<float> h_blo((size_t)max_pages * XENO_MLA_COMB), h_bhi((size_t)max_pages * XENO_MLA_COMB);
        MLA_CHECK(cudaMemcpy(h_blo.data(), d_box_lo, h_blo.size() * sizeof(float), cudaMemcpyDeviceToHost));
        MLA_CHECK(cudaMemcpy(h_bhi.data(), d_box_hi, h_bhi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        uint64_t box_viol = 0u;
        uint32_t check_pages = max_pages < 64u ? max_pages : 64u;
        for (uint32_t p = 0u; p < check_pages; ++p) {
            for (uint32_t t = p * XENO_MLA_PAGE; t < (p + 1u) * XENO_MLA_PAGE && t < T; ++t) {
                for (uint32_t g = 0u; g < 4u && g < Hq; ++g) {
                    double exact = 0.0, ub = 0.0;
                    for (uint32_t d = 0u; d < XENO_MLA_DC; ++d) {
                        double qv = h_qn[(size_t)g * XENO_MLA_DC + d];
                        exact += qv * bf16_bits_to_f32(h_ckv[(size_t)t * XENO_MLA_DC + d]);
                        ub += qv * ((qv >= 0.0) ? h_bhi[(size_t)p * XENO_MLA_COMB + d] : h_blo[(size_t)p * XENO_MLA_COMB + d]);
                    }
                    for (uint32_t d = 0u; d < XENO_MLA_DROPE; ++d) {
                        double qv = h_qp[(size_t)g * XENO_MLA_DROPE + d];
                        exact += qv * bf16_bits_to_f32(h_kpe[(size_t)t * XENO_MLA_DROPE + d]);
                        ub += qv * ((qv >= 0.0) ? h_bhi[(size_t)p * XENO_MLA_COMB + XENO_MLA_DC + d]
                                                : h_blo[(size_t)p * XENO_MLA_COMB + XENO_MLA_DC + d]);
                    }
                    if (exact > ub + 1e-4) ++box_viol;
                }
            }
        }

        const int warmup = 5;
        const int iters = 20;
        uint32_t head_tiles = (Hq + XENO_MLA_GTILE - 1u) / XENO_MLA_GTILE;
        dim3 g_sk(splits, head_tiles, B);
        dim3 g_rd(Hq, B);

        /* Dense BF16 MLA baseline */
        for (int it = 0; it < warmup; ++it) {
            xeno_mla_dense_bf16_splitk_kernel<<<g_sk, 128u, 0, stream>>>(
                d_qn, d_qp, d_ckv, d_kpe, T, T, Hq, splits, scale, d_part_o, d_part_m, d_part_l);
            xeno_mla_attend_reduce_kernel<<<g_rd, 128u, 0, stream>>>(d_part_o, d_part_m, d_part_l, Hq, splits, d_out_dense);
        }
        MLA_CHECK(cudaStreamSynchronize(stream));
        MLA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_mla_dense_bf16_splitk_kernel<<<g_sk, 128u, 0, stream>>>(
                d_qn, d_qp, d_ckv, d_kpe, T, T, Hq, splits, scale, d_part_o, d_part_m, d_part_l);
            xeno_mla_attend_reduce_kernel<<<g_rd, 128u, 0, stream>>>(d_part_o, d_part_m, d_part_l, Hq, splits, d_out_dense);
        }
        MLA_CHECK(cudaEventRecord(ev1, stream));
        MLA_CHECK(cudaEventSynchronize(ev1));
        float dense_ms = 0.0f;
        MLA_CHECK(cudaEventElapsedTime(&dense_ms, ev0, ev1));
        float dense_us = (dense_ms * 1000.0f) / (float)iters;

        /* XENO SplitZip-12b exact (holder_cutoff=0) */
        for (int it = 0; it < warmup; ++it) {
            xeno_cuda_mla_attend_splitk_f32(
                d_qn, d_qp, d_codes, d_sm, d_kpe_cache, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
                d_c2e, nullptr, nullptr, nullptr, nullptr, T, T, B, Hq, splits, scale, 0.0f,
                d_part_o, d_part_m, d_part_l, d_out_exact, stream);
        }
        MLA_CHECK(cudaStreamSynchronize(stream));
        MLA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_mla_attend_splitk_f32(
                d_qn, d_qp, d_codes, d_sm, d_kpe_cache, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
                d_c2e, nullptr, nullptr, nullptr, nullptr, T, T, B, Hq, splits, scale, 0.0f,
                d_part_o, d_part_m, d_part_l, d_out_exact, stream);
        }
        MLA_CHECK(cudaEventRecord(ev1, stream));
        MLA_CHECK(cudaEventSynchronize(ev1));
        float exact_ms = 0.0f;
        MLA_CHECK(cudaEventElapsedTime(&exact_ms, ev0, ev1));
        float exact_us = (exact_ms * 1000.0f) / (float)iters;

        /* XENO SplitZip-12b + combined 576-dim page boxes (holder_cutoff=14.0) */
        MLA_CHECK(cudaMemset(d_pruned, 0, sizeof(uint32_t)));
        xeno_cuda_mla_attend_splitk_f32(
            d_qn, d_qp, d_codes, d_sm, d_kpe_cache, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
            d_c2e, d_box_lo, d_box_hi, d_pruned, nullptr, T, T, B, Hq, splits, scale, 14.0f,
            d_part_o, d_part_m, d_part_l, d_out_bnb, stream);
        MLA_CHECK(cudaStreamSynchronize(stream));
        uint32_t h_pruned = 0u;
        MLA_CHECK(cudaMemcpy(&h_pruned, d_pruned, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        MLA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_mla_attend_splitk_f32(
                d_qn, d_qp, d_codes, d_sm, d_kpe_cache, d_esc_pos, d_esc_exp, d_esc_cnt, esc_cap,
                d_c2e, d_box_lo, d_box_hi, nullptr, nullptr, T, T, B, Hq, splits, scale, 14.0f,
                d_part_o, d_part_m, d_part_l, d_out_bnb, stream);
        }
        MLA_CHECK(cudaEventRecord(ev1, stream));
        MLA_CHECK(cudaEventSynchronize(ev1));
        float bnb_ms = 0.0f;
        MLA_CHECK(cudaEventElapsedTime(&bnb_ms, ev0, ev1));
        float bnb_us = (bnb_ms * 1000.0f) / (float)iters;

        std::vector<float> h_od((size_t)Hq * XENO_MLA_DC), h_oe((size_t)Hq * XENO_MLA_DC), h_ob((size_t)Hq * XENO_MLA_DC);
        MLA_CHECK(cudaMemcpy(h_od.data(), d_out_dense, h_od.size() * sizeof(float), cudaMemcpyDeviceToHost));
        MLA_CHECK(cudaMemcpy(h_oe.data(), d_out_exact, h_oe.size() * sizeof(float), cudaMemcpyDeviceToHost));
        MLA_CHECK(cudaMemcpy(h_ob.data(), d_out_bnb, h_ob.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float err_exact = 0.0f, err_bnb = 0.0f;
        for (size_t i = 0u; i < h_od.size(); ++i) {
            float ee = fabsf(h_oe[i] - h_od[i]);
            float eb = fabsf(h_ob[i] - h_od[i]);
            if (ee > err_exact) err_exact = ee;
            if (eb > err_bnb) err_bnb = eb;
        }

        double ckv_raw_bytes = (double)T * XENO_MLA_DC * 2.0;
        double ckv_comp_bytes = (double)T * 768.0 + (double)h_ec * 5.0;
        double comb_raw_bytes = (double)T * XENO_MLA_COMB * 2.0;
        double comb_comp_bytes = ckv_comp_bytes + (double)T * XENO_MLA_DROPE * 2.0;
        double total_tile_pages = (double)max_pages * (double)head_tiles;
        double pruned_pct = (total_tile_pages > 0.0) ? (100.0 * (double)h_pruned / total_tile_pages) : 0.0;

        printf("    {\"Hq\": %u, \"T\": %u, \"splits\": %u, \"append_rc\": %d, \"decode_rc\": %d, "
               "\"memcmp_zero\": %s, \"esc_count\": %u, \"esc_overflow\": %s, \"box_violations\": %llu, "
               "\"ckv_ratio\": %.5f, \"combined_ratio\": %.5f, "
               "\"dense_us\": %.3f, \"xeno_exact_us\": %.3f, \"speedup_exact\": %.4f, "
               "\"max_abs_err_exact\": %.3e, \"xeno_bnb_us\": %.3f, \"pages_pruned_pct\": %.2f, "
               "\"max_abs_err_bnb\": %.3e}%s\n",
               Hq, T, splits, rc_app, rc_dec,
               memcmp_zero ? "true" : "false",
               h_ec, h_ovf ? "true" : "false",
               (unsigned long long)box_viol,
               ckv_comp_bytes / ckv_raw_bytes,
               comb_comp_bytes / comb_raw_bytes,
               dense_us, exact_us, (exact_us > 0.0f) ? (dense_us / exact_us) : 0.0f,
               err_exact, bnb_us, pruned_pct, err_bnb, (ci < 2) ? "," : "");

        cudaFree(d_ckv); cudaFree(d_ckv_dec); cudaFree(d_kpe); cudaFree(d_kpe_cache);
        cudaFree(d_e2c); cudaFree(d_c2e); cudaFree(d_codes); cudaFree(d_sm);
        cudaFree(d_esc_pos); cudaFree(d_esc_exp); cudaFree(d_esc_cnt); cudaFree(d_esc_ovf); cudaFree(d_pruned);
        cudaFree(d_box_lo); cudaFree(d_box_hi); cudaFree(d_qn); cudaFree(d_qp);
        cudaFree(d_part_o); cudaFree(d_part_m); cudaFree(d_part_l);
        cudaFree(d_out_dense); cudaFree(d_out_exact); cudaFree(d_out_bnb);
    }

    printf("  ]\n}\n");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    return 0;
}

#endif /* XENO_MLA_CUDA_MAIN */
