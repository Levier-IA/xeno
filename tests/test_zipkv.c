/* Standalone C99 verification suite for core/xeno_zipkv.h (FTLC / GCC / Clang / ASan safe). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_zipkv.h"

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t make_bf16(uint16_t sign, uint16_t exp, uint16_t mant) {
    return (uint16_t)(((sign & 1u) << 15) | ((exp & 0xFFu) << 7) | (mant & 0x7Fu));
}

static int test_splitzip_bf16(void) {
    uint32_t rng = 0x12345678u;
    const size_t n = 4097u; /* odd length */
    uint16_t *in = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *out = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *codes = (uint8_t *)malloc((n + 1u) / 2u);
    uint8_t *sm = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_exp = (uint8_t *)malloc(n);
    if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) return 1;

    /* LLM-like skewed exponent distribution with rare outliers, zeros, NaN, Inf, subnormals */
    const uint16_t hot[6] = {122u, 123u, 124u, 125u, 126u, 127u};
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        uint16_t e = (r % 200u == 0u) ? (uint16_t)(r & 0xFFu) : hot[r % 6u];
        in[i] = make_bf16((uint16_t)(r >> 31), e, (uint16_t)((r >> 8) & 0x7Fu));
    }
    in[0] = 0x0000u; /* +0 */
    in[1] = 0x8000u; /* -0 */
    in[2] = 0x7F80u; /* +Inf */
    in[3] = 0xFF80u; /* -Inf */
    in[4] = 0x7FC1u; /* NaN with payload */
    in[5] = 0x0005u; /* subnormal */

    XenoSplitZipBf16Codebook cb;
    xeno_splitzip_bf16_calibrate(in, n, &cb);
    size_t esc = 0u;
    if (xeno_splitzip_bf16_encode(in, n, &cb, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &cb, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: SplitZip BF16 memcmp mismatch\n");
        return 1;
    }
    double ratio = (double)((n + 1u) / 2u + n + esc * 5u) / (double)(n * 2u);
    printf("[SplitZip-BF16] n=%zu esc=%zu ratio=%.4f memcmp=0\n", n, esc, ratio);
    free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
    return (ratio < 0.78) ? 0 : 1;
}

static int test_splitzip_fp8(void) {
    uint32_t rng = 0x9E3779B9u;
    const size_t n = 4099u;
    uint8_t *in = (uint8_t *)malloc(n);
    uint8_t *out = (uint8_t *)malloc(n);
    uint8_t *dense = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_raw = (uint8_t *)malloc(n);
    if (!in || !out || !dense || !esc_pos || !esc_raw) return 1;

    /* Exhaustive check of all 256 byte values on both E5M2 and E4M3 */
    for (uint32_t fmt = 0u; fmt <= 1u; ++fmt) {
        for (size_t i = 0u; i < 256u; ++i) in[i] = (uint8_t)i;
        XenoSplitZipFp8Codebook cb;
        xeno_splitzip_fp8_calibrate(in, 256u, fmt, &cb);
        size_t esc = 0u;
        if (xeno_splitzip_fp8_encode(in, 256u, &cb, dense, esc_pos, esc_raw, 256u, &esc) != 0) return 1;
        if (xeno_splitzip_fp8_decode(dense, esc_pos, esc_raw, esc, &cb, 256u, out) != 0) return 1;
        if (memcmp(in, out, 256u) != 0) {
            fprintf(stderr, "FAIL: SplitZip FP8 fmt=%u exhaustive mismatch\n", fmt);
            return 1;
        }

        /* Skewed activations ratio check */
        for (size_t i = 0u; i < n; ++i) {
            uint32_t r = xorshift32(&rng);
            uint8_t e = (r % 100u == 0u) ? (uint8_t)(r & (fmt == XENO_FP8_E5M2 ? 0x1Fu : 0x0Fu))
                                         : (uint8_t)(12u + (r % 4u));
            uint8_t sm = (uint8_t)(r & (fmt == XENO_FP8_E5M2 ? 0x07u : 0x0Fu));
            in[i] = xeno_fp8_pack_raw(e, sm, fmt);
        }
        xeno_splitzip_fp8_calibrate(in, n, fmt, &cb);
        if (xeno_splitzip_fp8_encode(in, n, &cb, dense, esc_pos, esc_raw, n, &esc) != 0) return 1;
        if (xeno_splitzip_fp8_decode(dense, esc_pos, esc_raw, esc, &cb, n, out) != 0) return 1;
        if (memcmp(in, out, n) != 0) return 1;
        size_t db = xeno_zipkv_packed_bytes(n, xeno_fp8_dense_bits(fmt));
        double ratio = (double)(db + esc * 5u) / (double)n;
        printf("[SplitZip-FP8-%s] n=%zu esc=%zu ratio=%.4f memcmp=0\n",
               fmt == XENO_FP8_E5M2 ? "E5M2" : "E4M3", n, esc, ratio);
        if (ratio >= 0.95) return 1;
    }

    free(in); free(out); free(dense); free(esc_pos); free(esc_raw);
    return 0;
}

static int test_adacode_bf16(void) {
    uint32_t rng = 0xCAFEBABEu;
    const size_t n = 4096u;
    uint16_t *in = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *out = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *codes = (uint8_t *)malloc(n);
    uint8_t *sm = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_exp = (uint8_t *)malloc(n);
    if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) return 1;

    /* Tight exponent band (3 values -> k=2 beats fixed k=4!) */
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        in[i] = make_bf16((uint16_t)(r >> 31), (uint16_t)(124u + (r % 3u)), (uint16_t)((r >> 4) & 0x7Fu));
    }
    XenoAdaCodePlan plan;
    xeno_adacode_bf16_select_plan(in, n, &plan);
    size_t esc = 0u;
    if (xeno_adacode_bf16_encode(in, n, &plan, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_adacode_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &plan, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: AdaCode tight memcmp mismatch\n");
        return 1;
    }
    double ratio = (double)(xeno_zipkv_packed_bytes(n, plan.k_bits) + n + esc * 5u) / (double)(n * 2u);
    printf("[AdaCode-tight] k=%u base=%u esc=%zu ratio=%.4f memcmp=0\n",
           plan.k_bits, plan.e_base, esc, ratio);
    if (plan.k_bits != 2u || esc != plan.escape_count || ratio >= 0.65) return 1;

    /* Random uniform exponents (stress escapes) */
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        in[i] = (uint16_t)(r & 0xFFFFu);
    }
    xeno_adacode_bf16_select_plan(in, n, &plan);
    if (xeno_adacode_bf16_encode(in, n, &plan, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_adacode_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &plan, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0 || esc != plan.escape_count) {
        fprintf(stderr, "FAIL: AdaCode random memcmp/escape mismatch\n");
        return 1;
    }
    printf("[AdaCode-rand ] k=%u base=%u esc=%zu memcmp=0\n", plan.k_bits, plan.e_base, esc);

    free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
    return 0;
}

static int test_zipslab_elastic_borrowing(void) {
    XenoZipSlabPool pool;
    const uint32_t raw_pg = 4096u;
    const uint32_t compact_pg = 3276u; /* 80% */
    const uint32_t slab_bytes = 32768u;
    if (xeno_zipslab_init(&pool, 2u, raw_pg, compact_pg, 1u, 1u, 2u, 1u, slab_bytes) != 0) return 1;

    /* Fill layer 0 private compact slab (10 slots) + borrow 1 shared compact slab */
    XenoZipSlabHandle handles[16];
    for (int i = 0; i < 12; ++i) {
        if (xeno_zipslab_alloc_page(&pool, 0u, 3072u, &handles[i]) != 0) return 1;
    }
    if (!handles[10].borrowed || handles[10].slab_class != XENO_SLAB_COMPACT) return 1;

    /* Full page goes to full slab */
    XenoZipSlabHandle full_h;
    if (xeno_zipslab_alloc_page(&pool, 1u, 3900u, &full_h) != 0) return 1;
    if (full_h.slab_class != XENO_SLAB_FULL) return 1;

    XenoZipSlabStats st;
    xeno_zipslab_stats(&pool, &st);
    printf("[ZipSlab] live=%llu compact=%llu full=%llu borrowed=%u ext_frag=%llu cap_gain=%.3fx\n",
           (unsigned long long)st.live_pages,
           (unsigned long long)st.compact_pages,
           (unsigned long long)st.full_pages,
           st.borrowed_slabs,
           (unsigned long long)st.external_frag_bytes,
           st.capacity_gain);
    if (st.borrowed_slabs != 1u || st.external_frag_bytes != 0u || st.capacity_gain < 1.20) {
        xeno_zipslab_free(&pool);
        return 1;
    }

    /* Free borrowed pages -> borrowed slab returns to shared pool (0 borrowed) */
    if (xeno_zipslab_free_page(&pool, &handles[10]) != 0) return 1;
    if (xeno_zipslab_free_page(&pool, &handles[11]) != 0) return 1;
    xeno_zipslab_stats(&pool, &st);
    if (st.borrowed_slabs != 0u) {
        xeno_zipslab_free(&pool);
        return 1;
    }
    xeno_zipslab_free(&pool);
    return 0;
}

static int test_fused_nibble12_attention(void) {
    uint32_t rng = 0xDEADBEEFu;
    const uint32_t n_pages = 3u;
    const uint32_t pg_tok = 16u;
    const uint32_t d = 64u;
    const size_t total_tok = (size_t)n_pages * (size_t)pg_tok;
    const size_t pg_elems = (size_t)pg_tok * (size_t)d;

    float *q = (float *)malloc(d * sizeof(float));
    float *out_fused = (float *)malloc(d * sizeof(float));
    float *out_ref = (float *)malloc(d * sizeof(float));
    uint16_t *k_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    uint16_t *v_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    float *scores = (float *)malloc(total_tok * sizeof(float));
    if (!q || !out_fused || !out_ref || !k_all || !v_all || !scores) return 1;

    const uint16_t hot[6] = {123u, 124u, 125u, 126u, 127u, 128u};
    for (uint32_t j = 0u; j < d; ++j) {
        q[j] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    for (size_t i = 0u; i < total_tok * d; ++i) {
        uint32_t r1 = xorshift32(&rng);
        uint32_t r2 = xorshift32(&rng);
        /* Inject rare outlier exponents to verify escape handling inside fused attention */
        uint16_t ek = (r1 % 150u == 0u) ? 129u : hot[r1 % 6u];
        uint16_t ev = (r2 % 150u == 0u) ? 129u : hot[r2 % 6u];
        k_all[i] = make_bf16((uint16_t)(r1 >> 31), ek, (uint16_t)((r1 >> 8) & 0x7Fu));
        v_all[i] = make_bf16((uint16_t)(r2 >> 31), ev, (uint16_t)((r2 >> 8) & 0x7Fu));
    }

    XenoSplitZipBf16Codebook k_cb, v_cb;
    xeno_splitzip_bf16_calibrate(k_all, total_tok * d, &k_cb);
    xeno_splitzip_bf16_calibrate(v_all, total_tok * d, &v_cb);

    uint8_t *kc[3], *ks[3], *ke[3], *vc[3], *vs[3], *ve[3];
    uint32_t *kp[3], *vp[3];
    XenoZipKvPageView views[3];
    for (uint32_t p = 0u; p < n_pages; ++p) {
        kc[p] = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        ks[p] = (uint8_t *)malloc(pg_elems);
        kp[p] = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        ke[p] = (uint8_t *)malloc(pg_elems);
        vc[p] = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        vs[p] = (uint8_t *)malloc(pg_elems);
        vp[p] = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        ve[p] = (uint8_t *)malloc(pg_elems);
        size_t kesc = 0u, vesc = 0u;
        if (xeno_splitzip_bf16_encode(k_all + p * pg_elems, pg_elems, &k_cb, kc[p], ks[p], kp[p], ke[p], pg_elems, &kesc) != 0) return 1;
        if (xeno_splitzip_bf16_encode(v_all + p * pg_elems, pg_elems, &v_cb, vc[p], vs[p], vp[p], ve[p], pg_elems, &vesc) != 0) return 1;
        views[p].k_codes = kc[p]; views[p].k_sm = ks[p];
        views[p].k_esc_pos = kp[p]; views[p].k_esc_exp = ke[p]; views[p].k_esc_count = kesc;
        views[p].v_codes = vc[p]; views[p].v_sm = vs[p];
        views[p].v_esc_pos = vp[p]; views[p].v_esc_exp = ve[p]; views[p].v_esc_count = vesc;
        views[p].n_tokens = pg_tok;
    }

    float scale = 1.0f / sqrtf((float)d);
    if (xeno_zipkv_attend_nibble12_f32(q, views, n_pages, d, &k_cb, &v_cb, scale, out_fused) != 0) return 1;

    /* Exact FP32 reference over unpacked BF16 K/V */
    double max_s = -1e300;
    for (size_t t = 0u; t < total_tok; ++t) {
        double dot = 0.0;
        for (uint32_t j = 0u; j < d; ++j) dot += (double)q[j] * (double)xeno_zipkv_bf16_to_f32(k_all[t * d + j]);
        scores[t] = (float)(dot * (double)scale);
        if (scores[t] > max_s) max_s = scores[t];
    }
    double denom = 0.0;
    for (size_t t = 0u; t < total_tok; ++t) denom += exp((double)scores[t] - max_s);
    for (uint32_t j = 0u; j < d; ++j) {
        double acc = 0.0;
        for (size_t t = 0u; t < total_tok; ++t) {
            double w = exp((double)scores[t] - max_s) / denom;
            acc += w * (double)xeno_zipkv_bf16_to_f32(v_all[t * d + j]);
        }
        out_ref[j] = (float)acc;
    }

    double max_err = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double e = fabs((double)out_fused[j] - (double)out_ref[j]);
        if (e > max_err) max_err = e;
    }
    printf("[ZipKV-Attend] pages=%u tokens=%zu d=%u max_abs_err=%.3e\n", n_pages, total_tok, d, max_err);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        free(kc[p]); free(ks[p]); free(kp[p]); free(ke[p]);
        free(vc[p]); free(vs[p]); free(vp[p]); free(ve[p]);
    }
    free(q); free(out_fused); free(out_ref); free(k_all); free(v_all); free(scores);
    return (max_err < 1e-5) ? 0 : 1;
}

int main(void) {
    int rc = 0;
    rc |= test_splitzip_bf16();
    rc |= test_splitzip_fp8();
    rc |= test_adacode_bf16();
    rc |= test_zipslab_elastic_borrowing();
    rc |= test_fused_nibble12_attention();
    printf(rc == 0 ? "ALL XENO ZIPKV SYNERGY TESTS PASS\n" : "FAILURE\n");
    return rc == 0 ? 0 : 1;
}
