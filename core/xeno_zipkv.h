/*
 * core/xeno_zipkv.h — Clean-Room Lossless KV Compression, Two-Size Slab Manager
 *                     & Fused Nibble-12b Decode Attention (Header-Only C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 designs inspired by:
 *   1. SplitZip (arXiv:2605.01708): offline-calibrated top-15 BF16 (4-bit code)
 *      and top-7 FP8 E5M2/E4M3 (3-bit code) lossless exponent coders with sparse
 *      escape streams (zero online histogramming on encode/decode).
 *   2. AdaCode (EMNLP 2026): minimal-cost contiguous k-bit exponent window
 *      selector (k in {2,3,4,5}) with sparse escape stream.
 *   3. ZipFusion (arXiv:2610.33719): two-size slab KV cache manager with elastic
 *      cross-layer borrowing (zero external fragmentation) and fused on-the-fly
 *      Nibble-12b decode attention (online softmax, zero full-KV writeback).
 *
 * Every codec is strictly bit-exact (memcmp == 0 on all uint16/uint8 bit patterns,
 * including NaN payloads, +/-Inf, -0.0, and subnormals).
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable Win32 / Linux / macOS / FTLC, AVX2 + scalar fallback, zero external deps.
 */

#ifndef XENO_ZIPKV_H
#define XENO_ZIPKV_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_ZIPKV_USE_AVX2 1
#else
#define XENO_ZIPKV_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/* ============================================================================
 * 0. Bit-Exact BF16 & LSB-First Bitstream Helpers
 * ========================================================================== */

static inline float xeno_zipkv_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void xeno_zipkv_bitpack(const uint8_t *vals, size_t n, uint32_t k, uint8_t *out) {
    size_t out_bytes = (n * (size_t)k + 7u) >> 3;
    if (out_bytes == 0u) return;
    memset(out, 0, out_bytes);
    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    uint32_t mask = (1u << k) - 1u;
    for (size_t i = 0u; i < n; ++i) {
        acc |= ((uint32_t)vals[i] & mask) << nbits;
        nbits += k;
        while (nbits >= 8u) {
            out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) {
        out[pos] = (uint8_t)(acc & 0xFFu);
    }
}

static inline void xeno_zipkv_bitunpack(const uint8_t *src, size_t n, uint32_t k, uint8_t *out) {
    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t src_bytes = (n * (size_t)k + 7u) >> 3;
    uint32_t mask = (1u << k) - 1u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)src[pos++]) << nbits;
            nbits += 8u;
        }
        out[i] = (uint8_t)(acc & mask);
        acc >>= k;
        nbits -= k;
    }
}

static inline size_t xeno_zipkv_packed_bytes(size_t n, uint32_t k) {
    return (n * (size_t)k + 7u) >> 3;
}

/* ============================================================================
 * 1. SplitZip Offline-Calibrated BF16 Codec (4-bit Top-15 + Escape=0xF)
 * ========================================================================== */

#define XENO_SPLITZIP_BF16_ESC 15u

typedef struct XenoSplitZipBf16Codebook {
    uint8_t exp_to_code[256]; /* 0..14 for frequent exponents, 15 = escape */
    uint8_t code_to_exp[16];  /* exponent for codes 0..14 */
} XenoSplitZipBf16Codebook;

static inline void xeno_splitzip_bf16_calibrate(
    const uint16_t *samples,
    size_t n,
    XenoSplitZipBf16Codebook *cb
) {
    uint64_t hist[256];
    uint8_t used[256];
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    memset(cb->exp_to_code, XENO_SPLITZIP_BF16_ESC, sizeof(cb->exp_to_code));
    memset(cb->code_to_exp, 0, sizeof(cb->code_to_exp));

    for (size_t i = 0u; i < n; ++i) {
        uint8_t e = (uint8_t)((samples[i] >> 7) & 0xFFu);
        hist[e]++;
    }
    for (uint32_t code = 0u; code < XENO_SPLITZIP_BF16_ESC; ++code) {
        uint64_t best_cnt = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] > best_cnt) {
                best_cnt = hist[e];
                best_e = e;
            }
        }
        if (best_e < 0) {
            for (int e = 0; e < 256; ++e) {
                if (!used[e]) {
                    best_e = e;
                    break;
                }
            }
        }
        if (best_e >= 0) {
            used[best_e] = 1u;
            cb->exp_to_code[best_e] = (uint8_t)code;
            cb->code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

/* Returns 0 on success, -1 if esc_cap is too small (still writes required count to *esc_count_out). */
static inline int xeno_splitzip_bf16_encode(
    const uint16_t *in,
    size_t n,
    const XenoSplitZipBf16Codebook *cb,
    uint8_t *codes_out,     /* size >= (n + 1) / 2 */
    uint8_t *sm_out,        /* size >= n */
    uint32_t *esc_pos_out,  /* size >= esc_cap */
    uint8_t *esc_exp_out,   /* size >= esc_cap */
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!cb || !esc_count_out) return -1;
    if (n > 0u && (!in || !codes_out || !sm_out)) return -1;

    size_t esc = 0u;
    size_t pairs = n >> 1;
    for (size_t j = 0u; j < pairs; ++j) {
        uint16_t u0 = in[j * 2u];
        uint16_t u1 = in[j * 2u + 1u];
        uint8_t e0 = (uint8_t)((u0 >> 7) & 0xFFu);
        uint8_t e1 = (uint8_t)((u1 >> 7) & 0xFFu);
        uint8_t c0 = cb->exp_to_code[e0];
        uint8_t c1 = cb->exp_to_code[e1];
        codes_out[j] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        sm_out[j * 2u] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        sm_out[j * 2u + 1u] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        if (c0 == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)(j * 2u);
                esc_exp_out[esc] = e0;
            }
            ++esc;
        }
        if (c1 == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)(j * 2u + 1u);
                esc_exp_out[esc] = e1;
            }
            ++esc;
        }
    }
    if (n & 1u) {
        size_t i = n - 1u;
        uint16_t u = in[i];
        uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
        uint8_t c = cb->exp_to_code[e];
        codes_out[pairs] = (uint8_t)(c & 0x0Fu);
        sm_out[i] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
        if (c == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_exp_out[esc] = e;
            }
            ++esc;
        }
    }
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_splitzip_bf16_decode(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoSplitZipBf16Codebook *cb,
    size_t n,
    uint16_t *out
) {
    if (!cb) return -1;
    if (n > 0u && (!codes || !sm || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_exp)) return -1;

    size_t pairs = n >> 1;
    for (size_t j = 0u; j < pairs; ++j) {
        uint8_t byte = codes[j];
        uint8_t c0 = (uint8_t)(byte & 0x0Fu);
        uint8_t c1 = (uint8_t)(byte >> 4);
        uint8_t s0 = sm[j * 2u];
        uint8_t s1 = sm[j * 2u + 1u];
        uint16_t e0 = (uint16_t)cb->code_to_exp[c0];
        uint16_t e1 = (uint16_t)cb->code_to_exp[c1];
        out[j * 2u] = (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | (e0 << 7) | (s0 & 0x7Fu));
        out[j * 2u + 1u] = (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | (e1 << 7) | (s1 & 0x7Fu));
    }
    if (n & 1u) {
        size_t i = n - 1u;
        uint8_t c = (uint8_t)(codes[pairs] & 0x0Fu);
        uint8_t s = sm[i];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        out[i] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
    }
    for (size_t k = 0u; k < esc_count; ++k) {
        uint32_t idx = esc_pos[k];
        if ((size_t)idx >= n) return -1;
        out[idx] = (uint16_t)((out[idx] & 0x807Fu) | (((uint16_t)esc_exp[k]) << 7));
    }
    return 0;
}

/* ============================================================================
 * 2. SplitZip FP8 Codec (E5M2: 6-bit dense, E4M3: 7-bit dense, + Escape)
 * ========================================================================== */

#define XENO_FP8_E5M2 0u
#define XENO_FP8_E4M3 1u
#define XENO_SPLITZIP_FP8_ESC 7u

typedef struct XenoSplitZipFp8Codebook {
    uint32_t fmt;             /* XENO_FP8_E5M2 or XENO_FP8_E4M3 */
    uint8_t exp_to_code[32];  /* 0..6 for top-7 exponents, 7 = escape */
    uint8_t code_to_exp[8];   /* exponent value for codes 0..6 */
} XenoSplitZipFp8Codebook;

static inline uint8_t xeno_fp8_get_exp(uint8_t b, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) return (uint8_t)((b >> 2) & 0x1Fu);
    return (uint8_t)((b >> 3) & 0x0Fu);
}

static inline uint8_t xeno_fp8_get_sm(uint8_t b, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) return (uint8_t)(((b >> 5) & 0x04u) | (b & 0x03u));
    return (uint8_t)(((b >> 4) & 0x08u) | (b & 0x07u));
}

static inline uint8_t xeno_fp8_pack_raw(uint8_t exp, uint8_t sm, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) {
        return (uint8_t)(((sm & 0x04u) << 5) | ((exp & 0x1Fu) << 2) | (sm & 0x03u));
    }
    return (uint8_t)(((sm & 0x08u) << 4) | ((exp & 0x0Fu) << 3) | (sm & 0x07u));
}

static inline uint32_t xeno_fp8_dense_bits(uint32_t fmt) {
    return (fmt == XENO_FP8_E5M2) ? 6u : 7u;
}

static inline void xeno_splitzip_fp8_calibrate(
    const uint8_t *samples,
    size_t n,
    uint32_t fmt,
    XenoSplitZipFp8Codebook *cb
) {
    uint64_t hist[32];
    uint8_t used[32];
    uint32_t n_exp = (fmt == XENO_FP8_E5M2) ? 32u : 16u;
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    cb->fmt = fmt;
    memset(cb->exp_to_code, XENO_SPLITZIP_FP8_ESC, sizeof(cb->exp_to_code));
    memset(cb->code_to_exp, 0, sizeof(cb->code_to_exp));

    for (size_t i = 0u; i < n; ++i) {
        uint8_t e = xeno_fp8_get_exp(samples[i], fmt);
        hist[e]++;
    }
    for (uint32_t code = 0u; code < XENO_SPLITZIP_FP8_ESC; ++code) {
        uint64_t best_cnt = 0u;
        int best_e = -1;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            if (!used[e] && hist[e] > best_cnt) {
                best_cnt = hist[e];
                best_e = (int)e;
            }
        }
        if (best_e < 0) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                if (!used[e]) {
                    best_e = (int)e;
                    break;
                }
            }
        }
        if (best_e >= 0) {
            used[best_e] = 1u;
            cb->exp_to_code[best_e] = (uint8_t)code;
            cb->code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

static inline int xeno_splitzip_fp8_encode(
    const uint8_t *in,
    size_t n,
    const XenoSplitZipFp8Codebook *cb,
    uint8_t *dense_out,     /* size >= ceil(n * bits / 8), bits = 6 (E5M2) or 7 (E4M3) */
    uint32_t *esc_pos_out,
    uint8_t *esc_raw_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!cb || !esc_count_out) return -1;
    if (cb->fmt != XENO_FP8_E5M2 && cb->fmt != XENO_FP8_E4M3) return -1;
    if (n > 0u && (!in || !dense_out)) return -1;

    uint32_t k = xeno_fp8_dense_bits(cb->fmt);
    uint32_t sm_bits = (cb->fmt == XENO_FP8_E5M2) ? 3u : 4u;
    size_t out_bytes = xeno_zipkv_packed_bytes(n, k);
    if (out_bytes > 0u) memset(dense_out, 0, out_bytes);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t esc = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t raw = in[i];
        uint8_t e = xeno_fp8_get_exp(raw, cb->fmt);
        uint8_t sm = xeno_fp8_get_sm(raw, cb->fmt);
        uint8_t code = cb->exp_to_code[e];
        uint32_t sym = (((uint32_t)code) << sm_bits) | (uint32_t)sm;
        acc |= sym << nbits;
        nbits += k;
        while (nbits >= 8u) {
            dense_out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
        if (code == XENO_SPLITZIP_FP8_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_raw_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_raw_out[esc] = raw;
            }
            ++esc;
        }
    }
    if (nbits > 0u) dense_out[pos] = (uint8_t)(acc & 0xFFu);
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_splitzip_fp8_decode(
    const uint8_t *dense,
    const uint32_t *esc_pos,
    const uint8_t *esc_raw,
    size_t esc_count,
    const XenoSplitZipFp8Codebook *cb,
    size_t n,
    uint8_t *out
) {
    if (!cb) return -1;
    if (cb->fmt != XENO_FP8_E5M2 && cb->fmt != XENO_FP8_E4M3) return -1;
    if (n > 0u && (!dense || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_raw)) return -1;

    uint32_t k = xeno_fp8_dense_bits(cb->fmt);
    uint32_t sm_bits = (cb->fmt == XENO_FP8_E5M2) ? 3u : 4u;
    uint32_t sm_mask = (1u << sm_bits) - 1u;
    uint32_t sym_mask = (1u << k) - 1u;
    size_t src_bytes = xeno_zipkv_packed_bytes(n, k);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)dense[pos++]) << nbits;
            nbits += 8u;
        }
        uint32_t sym = acc & sym_mask;
        acc >>= k;
        nbits -= k;
        uint8_t code = (uint8_t)(sym >> sm_bits);
        uint8_t sm = (uint8_t)(sym & sm_mask);
        out[i] = xeno_fp8_pack_raw(cb->code_to_exp[code], sm, cb->fmt);
    }
    for (size_t j = 0u; j < esc_count; ++j) {
        uint32_t idx = esc_pos[j];
        if ((size_t)idx >= n) return -1;
        out[idx] = esc_raw[j];
    }
    return 0;
}

/* ============================================================================
 * 3. AdaCode Optimal k-Bit Contiguous Exponent BF16 Codec (EMNLP 2026)
 * ========================================================================== */

typedef struct XenoAdaCodePlan {
    uint32_t k_bits;       /* 2, 3, 4, or 5 */
    uint8_t  e_base;       /* start of contiguous exponent window */
    size_t   escape_count; /* elements outside [e_base, e_base + (1<<k) - 2] */
    size_t   est_bytes;    /* packed_k_bytes + n + escape_count * 5 */
} XenoAdaCodePlan;

static inline void xeno_adacode_bf16_select_plan(
    const uint16_t *in,
    size_t n,
    XenoAdaCodePlan *plan_out
) {
    uint64_t hist[256];
    uint64_t pref[257];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < n; ++i) {
        hist[(in[i] >> 7) & 0xFFu]++;
    }
    pref[0] = 0u;
    for (int e = 0; e < 256; ++e) {
        pref[e + 1] = pref[e] + hist[e];
    }

    int first = 1;
    plan_out->k_bits = 4u;
    plan_out->e_base = 0u;
    plan_out->escape_count = n;
    plan_out->est_bytes = 0u;

    for (uint32_t k = 2u; k <= 5u; ++k) {
        uint32_t span = (1u << k) - 1u; /* reserve max code as escape */
        size_t code_bytes = xeno_zipkv_packed_bytes(n, k);
        for (uint32_t base = 0u; base + span <= 256u; ++base) {
            uint64_t covered = pref[base + span] - pref[base];
            size_t esc = (size_t)((uint64_t)n - covered);
            size_t total = code_bytes + n + esc * 5u;
            if (first || total < plan_out->est_bytes) {
                first = 0;
                plan_out->k_bits = k;
                plan_out->e_base = (uint8_t)base;
                plan_out->escape_count = esc;
                plan_out->est_bytes = total;
            }
        }
    }
}

static inline int xeno_adacode_bf16_encode(
    const uint16_t *in,
    size_t n,
    const XenoAdaCodePlan *plan,
    uint8_t *codes_out,    /* size >= ceil(n * plan->k_bits / 8) */
    uint8_t *sm_out,       /* size >= n */
    uint32_t *esc_pos_out,
    uint8_t *esc_exp_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!plan || !esc_count_out) return -1;
    if (plan->k_bits < 2u || plan->k_bits > 5u) return -1;
    if (n > 0u && (!in || !codes_out || !sm_out)) return -1;

    uint32_t k = plan->k_bits;
    uint32_t span = (1u << k) - 1u;
    uint32_t esc_code = span;
    uint32_t base = (uint32_t)plan->e_base;

    size_t out_bytes = xeno_zipkv_packed_bytes(n, k);
    if (out_bytes > 0u) memset(codes_out, 0, out_bytes);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t esc = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint16_t u = in[i];
        uint32_t e = (uint32_t)((u >> 7) & 0xFFu);
        sm_out[i] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
        uint32_t code = esc_code;
        if (e >= base && e < base + span) {
            code = e - base;
        } else {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_exp_out[esc] = (uint8_t)e;
            }
            ++esc;
        }
        acc |= code << nbits;
        nbits += k;
        while (nbits >= 8u) {
            codes_out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) codes_out[pos] = (uint8_t)(acc & 0xFFu);
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_adacode_bf16_decode(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoAdaCodePlan *plan,
    size_t n,
    uint16_t *out
) {
    if (!plan) return -1;
    if (plan->k_bits < 2u || plan->k_bits > 5u) return -1;
    if (n > 0u && (!codes || !sm || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_exp)) return -1;

    uint32_t k = plan->k_bits;
    uint32_t mask = (1u << k) - 1u;
    uint32_t base = (uint32_t)plan->e_base;
    size_t src_bytes = xeno_zipkv_packed_bytes(n, k);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)codes[pos++]) << nbits;
            nbits += 8u;
        }
        uint32_t code = acc & mask;
        acc >>= k;
        nbits -= k;
        uint8_t s = sm[i];
        uint16_t e = (uint16_t)((base + code) & 0xFFu);
        out[i] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
    }
    for (size_t j = 0u; j < esc_count; ++j) {
        uint32_t idx = esc_pos[j];
        if ((size_t)idx >= n) return -1;
        out[idx] = (uint16_t)((out[idx] & 0x807Fu) | (((uint16_t)esc_exp[j]) << 7));
    }
    return 0;
}

/* ============================================================================
 * 4. ZipFusion Two-Size Slab KV Manager + Elastic Cross-Layer Borrowing
 * ========================================================================== */

#define XENO_SLAB_COMPACT 0u
#define XENO_SLAB_FULL    1u

typedef struct XenoZipSlab {
    uint32_t slab_class;     /* XENO_SLAB_COMPACT or XENO_SLAB_FULL */
    int32_t  owner_layer;    /* -1 = free in shared pool, >= 0 = owning layer */
    uint8_t  is_shared;      /* 1 = belongs to elastic cross-layer tail pool */
    uint32_t slot_bytes;
    uint32_t slots_total;
    uint32_t live_count;
    uint8_t *slot_used;      /* slots_total bytes */
    uint32_t *page_sizes;    /* slots_total bytes recorded for accounting */
} XenoZipSlab;

typedef struct XenoZipSlabPool {
    uint32_t n_layers;
    uint32_t raw_page_bytes;
    uint32_t compact_slot_bytes;
    uint32_t full_slot_bytes;
    uint32_t slots_per_compact_slab;
    uint32_t slots_per_full_slab;
    uint32_t total_slabs;
    uint32_t n_shared_slabs;
    XenoZipSlab *slabs;
} XenoZipSlabPool;

typedef struct XenoZipSlabHandle {
    uint32_t slab_idx;
    uint32_t slot_idx;
    uint32_t layer;
    uint32_t slab_class;
    uint8_t  valid;
    uint8_t  borrowed;
} XenoZipSlabHandle;

typedef struct XenoZipSlabStats {
    uint64_t live_pages;
    uint64_t compact_pages;
    uint64_t full_pages;
    uint64_t raw_bytes_logical;
    uint64_t live_compressed_bytes;
    uint64_t allocated_slab_bytes;
    uint64_t external_frag_bytes;
    uint32_t active_slabs;
    uint32_t borrowed_slabs;
    uint32_t shared_slabs_total;
    double   capacity_gain;
} XenoZipSlabStats;

static inline void xeno_zipslab_free(XenoZipSlabPool *pool) {
    if (!pool) return;
    if (pool->slabs) {
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            free(pool->slabs[i].slot_used);
            free(pool->slabs[i].page_sizes);
        }
        free(pool->slabs);
    }
    memset(pool, 0, sizeof(*pool));
}

static inline int xeno_zipslab_init(
    XenoZipSlabPool *pool,
    uint32_t n_layers,
    uint32_t raw_page_bytes,
    uint32_t compact_slot_bytes,
    uint32_t priv_compact_per_layer,
    uint32_t priv_full_per_layer,
    uint32_t shared_compact_slabs,
    uint32_t shared_full_slabs,
    uint32_t slab_bytes
) {
    if (!pool || n_layers == 0u || raw_page_bytes == 0u || slab_bytes == 0u) return -1;
    if (compact_slot_bytes == 0u || compact_slot_bytes >= raw_page_bytes) {
        compact_slot_bytes = (uint32_t)((raw_page_bytes * 4u) / 5u);
        if (compact_slot_bytes == 0u) compact_slot_bytes = raw_page_bytes;
    }
    uint32_t slots_c = slab_bytes / compact_slot_bytes;
    uint32_t slots_f = slab_bytes / raw_page_bytes;
    if (slots_c == 0u || slots_f == 0u) return -1;

    uint32_t total = n_layers * (priv_compact_per_layer + priv_full_per_layer)
                   + shared_compact_slabs + shared_full_slabs;
    if (total == 0u) return -1;

    memset(pool, 0, sizeof(*pool));
    pool->slabs = (XenoZipSlab *)calloc(total, sizeof(XenoZipSlab));
    if (!pool->slabs) return -1;

    pool->n_layers = n_layers;
    pool->raw_page_bytes = raw_page_bytes;
    pool->compact_slot_bytes = compact_slot_bytes;
    pool->full_slot_bytes = raw_page_bytes;
    pool->slots_per_compact_slab = slots_c;
    pool->slots_per_full_slab = slots_f;
    pool->total_slabs = total;
    pool->n_shared_slabs = shared_compact_slabs + shared_full_slabs;

    uint32_t idx = 0u;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        for (uint32_t c = 0u; c < priv_compact_per_layer; ++c, ++idx) {
            pool->slabs[idx].slab_class = XENO_SLAB_COMPACT;
            pool->slabs[idx].owner_layer = (int32_t)l;
            pool->slabs[idx].is_shared = 0u;
            pool->slabs[idx].slot_bytes = compact_slot_bytes;
            pool->slabs[idx].slots_total = slots_c;
        }
        for (uint32_t f = 0u; f < priv_full_per_layer; ++f, ++idx) {
            pool->slabs[idx].slab_class = XENO_SLAB_FULL;
            pool->slabs[idx].owner_layer = (int32_t)l;
            pool->slabs[idx].is_shared = 0u;
            pool->slabs[idx].slot_bytes = raw_page_bytes;
            pool->slabs[idx].slots_total = slots_f;
        }
    }
    for (uint32_t c = 0u; c < shared_compact_slabs; ++c, ++idx) {
        pool->slabs[idx].slab_class = XENO_SLAB_COMPACT;
        pool->slabs[idx].owner_layer = -1;
        pool->slabs[idx].is_shared = 1u;
        pool->slabs[idx].slot_bytes = compact_slot_bytes;
        pool->slabs[idx].slots_total = slots_c;
    }
    for (uint32_t f = 0u; f < shared_full_slabs; ++f, ++idx) {
        pool->slabs[idx].slab_class = XENO_SLAB_FULL;
        pool->slabs[idx].owner_layer = -1;
        pool->slabs[idx].is_shared = 1u;
        pool->slabs[idx].slot_bytes = raw_page_bytes;
        pool->slabs[idx].slots_total = slots_f;
    }
    for (uint32_t i = 0u; i < total; ++i) {
        pool->slabs[i].slot_used = (uint8_t *)calloc(pool->slabs[i].slots_total, 1u);
        pool->slabs[i].page_sizes = (uint32_t *)calloc(pool->slabs[i].slots_total, sizeof(uint32_t));
        if (!pool->slabs[i].slot_used || !pool->slabs[i].page_sizes) {
            xeno_zipslab_free(pool);
            return -1;
        }
    }
    return 0;
}

static inline int xeno_zipslab_try_take(
    XenoZipSlabPool *pool,
    uint32_t slab_idx,
    uint32_t layer,
    uint32_t compressed_bytes,
    XenoZipSlabHandle *out
) {
    XenoZipSlab *s = &pool->slabs[slab_idx];
    if (s->live_count >= s->slots_total) return 0;
    for (uint32_t slot = 0u; slot < s->slots_total; ++slot) {
        if (!s->slot_used[slot]) {
            s->slot_used[slot] = 1u;
            s->page_sizes[slot] = compressed_bytes;
            s->live_count++;
            out->slab_idx = slab_idx;
            out->slot_idx = slot;
            out->layer = layer;
            out->slab_class = s->slab_class;
            out->valid = 1u;
            out->borrowed = s->is_shared;
            return 1;
        }
    }
    return 0;
}

static inline int xeno_zipslab_alloc_page(
    XenoZipSlabPool *pool,
    uint32_t layer,
    uint32_t compressed_bytes,
    XenoZipSlabHandle *out
) {
    if (!pool || !out || layer >= pool->n_layers) return -1;
    if (compressed_bytes > pool->full_slot_bytes) return -1;
    memset(out, 0, sizeof(*out));

    uint32_t want_class = (compressed_bytes <= pool->compact_slot_bytes)
                        ? XENO_SLAB_COMPACT : XENO_SLAB_FULL;

    /* 1. Try slabs already owned by this layer (private or already borrowed). */
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        XenoZipSlab *s = &pool->slabs[i];
        if (s->slab_class == want_class && s->owner_layer == (int32_t)layer) {
            if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
        }
    }
    /* 2. Borrow a free slab from the shared cross-layer tail pool (zero migration). */
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        XenoZipSlab *s = &pool->slabs[i];
        if (s->is_shared && s->slab_class == want_class && s->owner_layer == -1) {
            s->owner_layer = (int32_t)layer;
            if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
        }
    }
    /* 3. Fallback: compact page can safely spill into a full slab if compact pool is exhausted. */
    if (want_class == XENO_SLAB_COMPACT) {
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            XenoZipSlab *s = &pool->slabs[i];
            if (s->slab_class == XENO_SLAB_FULL && s->owner_layer == (int32_t)layer) {
                if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
            }
        }
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            XenoZipSlab *s = &pool->slabs[i];
            if (s->is_shared && s->slab_class == XENO_SLAB_FULL && s->owner_layer == -1) {
                s->owner_layer = (int32_t)layer;
                if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
            }
        }
    }
    return -1;
}

static inline int xeno_zipslab_free_page(
    XenoZipSlabPool *pool,
    XenoZipSlabHandle *handle
) {
    if (!pool || !handle || !handle->valid) return -1;
    if (handle->slab_idx >= pool->total_slabs) return -1;
    XenoZipSlab *s = &pool->slabs[handle->slab_idx];
    if (handle->slot_idx >= s->slots_total || !s->slot_used[handle->slot_idx]) return -1;

    s->slot_used[handle->slot_idx] = 0u;
    s->page_sizes[handle->slot_idx] = 0u;
    if (s->live_count > 0u) s->live_count--;
    if (s->is_shared && s->live_count == 0u) {
        s->owner_layer = -1; /* Return borrowed slab to shared tail pool */
    }
    handle->valid = 0u;
    return 0;
}

static inline void xeno_zipslab_stats(
    const XenoZipSlabPool *pool,
    XenoZipSlabStats *st
) {
    memset(st, 0, sizeof(*st));
    if (!pool) return;
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        const XenoZipSlab *s = &pool->slabs[i];
        if (s->is_shared) st->shared_slabs_total++;
        if (s->live_count > 0u) {
            st->active_slabs++;
            if (s->is_shared && s->owner_layer >= 0) st->borrowed_slabs++;
            st->allocated_slab_bytes += (uint64_t)s->live_count * (uint64_t)s->slot_bytes;
            for (uint32_t j = 0u; j < s->slots_total; ++j) {
                if (s->slot_used[j]) {
                    st->live_pages++;
                    st->live_compressed_bytes += (uint64_t)s->page_sizes[j];
                    if (s->slab_class == XENO_SLAB_COMPACT) st->compact_pages++;
                    else st->full_pages++;
                }
            }
        }
    }
    st->raw_bytes_logical = st->live_pages * (uint64_t)pool->raw_page_bytes;
    st->external_frag_bytes = 0u; /* Uniform slab slots eliminate external fragmentation */
    st->capacity_gain = (st->allocated_slab_bytes > 0u)
                      ? ((double)st->raw_bytes_logical / (double)st->allocated_slab_bytes)
                      : 1.0;
}

/* ============================================================================
 * 5. ZipFusion Fused Nibble-12b Decode Attention (Online Softmax, Zero Writeback)
 * ========================================================================== */

typedef struct XenoZipKvPageView {
    const uint8_t  *k_codes;
    const uint8_t  *k_sm;
    const uint32_t *k_esc_pos;
    const uint8_t  *k_esc_exp;
    size_t          k_esc_count;
    const uint8_t  *v_codes;
    const uint8_t  *v_sm;
    const uint32_t *v_esc_pos;
    const uint8_t  *v_esc_exp;
    size_t          v_esc_count;
    uint32_t        n_tokens;
} XenoZipKvPageView;

static inline float xeno_zipkv_dot_f32(const float *a, const float *b, uint32_t d) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if XENO_ZIPKV_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#endif
    for (; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

static inline void xeno_zipkv_decode_row_inline(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    size_t *esc_cursor,
    const XenoSplitZipBf16Codebook *cb,
    size_t row_base,
    uint32_t d,
    float *row_out
) {
    size_t cur = *esc_cursor;
    for (uint32_t j = 0u; j < d; ++j) {
        size_t idx = row_base + (size_t)j;
        uint8_t byte = codes[idx >> 1];
        uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        uint8_t s = sm[idx];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        while (cur < esc_count && (size_t)esc_pos[cur] < idx) ++cur;
        if (cur < esc_count && (size_t)esc_pos[cur] == idx) {
            e = (uint16_t)esc_exp[cur];
            ++cur;
        }
        uint16_t u16 = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
        row_out[j] = xeno_zipkv_bf16_to_f32(u16);
    }
    *esc_cursor = cur;
}

/*
 * Computes exact online-softmax attention over SplitZip-compressed BF16 K/V pages
 * by decoding one token row at a time into stack/scratch memory (zero full-KV allocation).
 * Returns 0 on success, -1 on invalid args / OOM.
 */
static inline int xeno_zipkv_attend_nibble12_f32(
    const float *q,
    const XenoZipKvPageView *pages,
    uint32_t n_pages,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *k_cb,
    const XenoSplitZipBf16Codebook *v_cb,
    float scale,
    float *out
) {
    if (!q || !out || !k_cb || !v_cb || head_dim == 0u) return -1;
    if (n_pages > 0u && !pages) return -1;
    if (scale <= 0.0f) scale = 1.0f / sqrtf((float)head_dim);

    float stack_buf[512];
    float *scratch = NULL;
    float *k_row = stack_buf;
    float *v_row = stack_buf + 256;
    if (head_dim > 256u) {
        scratch = (float *)malloc((size_t)head_dim * 2u * sizeof(float));
        if (!scratch) return -1;
        k_row = scratch;
        v_row = scratch + head_dim;
    }

    for (uint32_t d = 0u; d < head_dim; ++d) out[d] = 0.0f;
    double m_run = -1e300;
    double l_run = 0.0;

    for (uint32_t p = 0u; p < n_pages; ++p) {
        const XenoZipKvPageView *pg = &pages[p];
        if (pg->n_tokens == 0u) continue;
        if (!pg->k_codes || !pg->k_sm || !pg->v_codes || !pg->v_sm) {
            free(scratch);
            return -1;
        }
        size_t k_cur = 0u;
        size_t v_cur = 0u;
        for (uint32_t t = 0u; t < pg->n_tokens; ++t) {
            size_t base = (size_t)t * (size_t)head_dim;
            xeno_zipkv_decode_row_inline(
                pg->k_codes, pg->k_sm, pg->k_esc_pos, pg->k_esc_exp,
                pg->k_esc_count, &k_cur, k_cb, base, head_dim, k_row
            );
            double s = (double)xeno_zipkv_dot_f32(q, k_row, head_dim) * (double)scale;
            double m_new = (s > m_run) ? s : m_run;
            double alpha = (l_run == 0.0) ? 0.0 : exp(m_run - m_new);
            double beta = exp(s - m_new);
            l_run = l_run * alpha + beta;

            xeno_zipkv_decode_row_inline(
                pg->v_codes, pg->v_sm, pg->v_esc_pos, pg->v_esc_exp,
                pg->v_esc_count, &v_cur, v_cb, base, head_dim, v_row
            );
            float fa = (float)alpha;
            float fb = (float)beta;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                out[d] = out[d] * fa + v_row[d] * fb;
            }
            m_run = m_new;
        }
    }

    if (l_run > 0.0) {
        float inv_l = (float)(1.0 / l_run);
        for (uint32_t d = 0u; d < head_dim; ++d) out[d] *= inv_l;
    }
    free(scratch);
    return 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_ZIPKV_H */
