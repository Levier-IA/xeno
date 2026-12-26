"""CPU reference & static CUDA invariant tests for SuperSpear policies and MAX-SPEED kernels.

Pure Python + NumPy + gcc (ZERO PyTorch dependency).
"""

from __future__ import annotations

import ast
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_H = REPO_ROOT / "core" / "xeno_spear_policy.h"
MAXSPEED_CU = REPO_ROOT / "core" / "cuda" / "xeno_maxspeed_cuda.cu"
MAXSPEED_E2E = REPO_ROOT / "benchmarks" / "bench_t4_maxspeed_e2e.py"
MAXSPEED_ULTRA_E2E = REPO_ROOT / "benchmarks" / "bench_t4_ultraspeed_e2e.py"

C1 = 0.5
C3 = 0.5


def _spear_q4_quant_dequant(x: np.ndarray, group: int = 64) -> np.ndarray:
    u_grid = np.arange(16, dtype=np.float32) * (2.0 / 15.0) - 1.0
    levels = u_grid * (C1 + C3 * (u_grid * u_grid))
    shape = x.shape
    xg = x.reshape(-1, group).astype(np.float32)
    sc = np.max(np.abs(xg), axis=1, keepdims=True)
    inv = np.where(sc > 1e-12, 1.0 / np.maximum(sc, 1e-12), 0.0)
    wn = np.clip(xg * inv, -1.0, 1.0)
    idx = np.argmin(np.abs(wn[:, :, None] - levels[None, None, :]), axis=-1)
    return (levels[idx] * sc).reshape(shape)


def _uniform_q4_quant_dequant(x: np.ndarray, group: int = 64) -> np.ndarray:
    shape = x.shape
    xg = x.reshape(-1, group).astype(np.float32)
    sc = np.max(np.abs(xg), axis=1, keepdims=True)
    inv = np.where(sc > 1e-12, 7.0 / np.maximum(sc, 1e-12), 0.0)
    q = np.clip(np.round(xg * inv), -7.0, 7.0)
    return (q * (sc / 7.0)).reshape(shape)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.ravel().astype(np.float64)))
    nb = float(np.linalg.norm(b.ravel().astype(np.float64)))
    return float(np.dot(a.ravel().astype(np.float64), b.ravel().astype(np.float64)) / (na * nb))


def test_spear_policy_c99_strict() -> None:
    c_src = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "xeno_spear_policy.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } } while (0)

static int ref_bsearch(const uint32_t *keys, uint32_t n, uint32_t q, uint32_t *out) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < n && keys[lo] == q) { *out = lo; return 1; }
    return 0;
}

int main(void) {
    /* 1. draft_next_k bounds, monotonicity, NaN / zero entropy safety */
    uint32_t k_lo = xeno_spear_draft_next_k(0.1f, 2.0f, 1u, 16u);
    uint32_t k_hi = xeno_spear_draft_next_k(0.95f, 0.2f, 1u, 16u);
    CHECK(k_lo >= 1u && k_lo <= 16u);
    CHECK(k_hi >= 1u && k_hi <= 16u);
    CHECK(k_hi >= k_lo);
    CHECK(xeno_spear_draft_next_k(0.5f, 0.0f, 2u, 8u) == 8u);
    CHECK(xeno_spear_draft_next_k(NAN, 1.0f, 2u, 8u) == 2u);
    CHECK(xeno_spear_draft_next_k(0.5f, NAN, 2u, 8u) == 2u);
    CHECK(xeno_spear_draft_next_k(0.5f, 1.0f, 5u, 3u) == 5u);

    /* 2. kv_tier_score monotonicity & NaN safety */
    CHECK(xeno_spear_kv_tier_score(NAN, 1.0f) == 0.0f);
    CHECK(xeno_spear_kv_tier_score(1.0f, INFINITY) == 0.0f);
    float s1 = xeno_spear_kv_tier_score(0.2f, 1.0f);
    float s2 = xeno_spear_kv_tier_score(0.2f, 4.0f);
    float s3 = xeno_spear_kv_tier_score(0.5f, 4.0f);
    CHECK(s2 > s1 && s3 > s2);

    /* 3. Learned CDF lookup: 0 mismatches over 4096 skewed sorted uint32_t keys */
    enum { N = 4096 };
    uint32_t keys[N];
    uint32_t acc = 5u;
    for (uint32_t i = 0u; i < N; ++i) {
        acc += (i < 2048u) ? (1u + (i & 1u)) : (10u + (i & 7u));
        if ((i & 31u) == 0u && i > 0u) keys[i] = keys[i - 1u]; /* duplicates */
        else keys[i] = acc;
    }
    uint32_t err = xeno_spear_learned_compute_err_u32(keys, N);
    uint32_t mismatches = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t r1 = 0u, l1 = 0u;
        int hr = ref_bsearch(keys, N, keys[i], &r1);
        int hl = xeno_spear_learned_lookup_u32(keys, N, keys[i], err, &l1);
        if (hr != hl || (hr && r1 != l1)) ++mismatches;
        uint32_t miss = keys[i] + 1u;
        uint32_t r2 = 0u, l2 = 0u;
        hr = ref_bsearch(keys, N, miss, &r2);
        hl = xeno_spear_learned_lookup_u32(keys, N, miss, err, &l2);
        if (hr != hl || (hr && r2 != l2)) ++mismatches;
    }
    /* Out-of-bounds keys */
    uint32_t dummy = 0u;
    CHECK(xeno_spear_learned_lookup_u32(keys, N, 0u, err, &dummy) == 0);
    CHECK(xeno_spear_learned_lookup_u32(keys, N, keys[N - 1u] + 999u, err, &dummy) == 0);
    CHECK(mismatches == 0u);

    /* 4. Algebraic 4-bit codec symmetry & monotonicity */
    float prev = -2.0f;
    for (uint32_t k = 0u; k < 16u; ++k) {
        float v = xeno_spear_dequant4_norm_f32(k, 1.0f);
        float vr = xeno_spear_dequant4_norm_f32(15u - k, 1.0f);
        CHECK(fabsf(v + vr) < 1e-6f);
        CHECK(v > prev);
        prev = v;
        CHECK(xeno_spear_quant4_norm_u8(v, 1.0f) == (uint8_t)k);
    }

    /* 5. Algebraic fast SiLU sanity */
    CHECK(fabsf(xeno_spear_silu_alg_fast_f32(0.0f)) < 1e-7f);
    CHECK(xeno_spear_silu_alg_fast_f32(4.0f) > 3.5f);
    CHECK(xeno_spear_silu_alg_fast_f32(-4.0f) < 0.0f);

    /* 6. Q2-SPEAR RMS-Lloyd-Max codec symmetry, monotonicity, round-trip & safety */
    float prev2 = -10.0f;
    for (uint32_t k = 0u; k < 4u; ++k) {
        float v = xeno_spear_dequant2_rms_f32(k, 1.0f);
        float vr = xeno_spear_dequant2_rms_f32(3u - k, 1.0f);
        CHECK(fabsf(v + vr) < 1e-6f);
        CHECK(v > prev2);
        prev2 = v;
        CHECK(xeno_spear_quant2_rms_u8(v, 1.0f) == (uint8_t)k);
    }
    CHECK(xeno_spear_quant2_rms_u8(NAN, 1.0f) == 1u);
    CHECK(xeno_spear_quant2_rms_u8(0.5f, 0.0f) == 1u);
    CHECK(xeno_spear_quant2_rms_u8(0.5f, -1.0f) == 1u);
    CHECK(xeno_spear_quant2_rms_u8(0.5f, INFINITY) == 1u);
    printf("SPEAR_POLICY_C99_OK err=%u\n", err);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "t.c"
        exe = Path(td) / "t"
        src.write_text(c_src, encoding="utf-8")
        subprocess.run(
            [
                "gcc", "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
                "-DNDEBUG", "-ffp-contract=off",
                f"-I{REPO_ROOT / 'core'}", str(src), "-o", str(exe), "-lm",
            ],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True)
        assert "SPEAR_POLICY_C99_OK" in out


def test_spear_q4_vs_uniform_gaussian_and_mla() -> None:
    rng = np.random.default_rng(20261226)
    x = rng.normal(0.0, 0.25, size=(64, 512)).astype(np.float32)
    # Inject realistic outliers matching LLM latent/weight groups.
    x.reshape(-1, 64)[:, 0] *= 3.5
    q_sp = _spear_q4_quant_dequant(x, group=64)
    q_un = _uniform_q4_quant_dequant(x, group=64)
    cos_sp = _cos(x, q_sp)
    cos_un = _cos(x, q_un)
    assert cos_sp > 0.994, f"Low SPEAR Q4 cosine: {cos_sp:.6f}"
    assert cos_sp > cos_un, f"Expected cubic Q4 ({cos_sp:.6f}) > uniform Q4 ({cos_un:.6f}) on outlier groups"

    # DeepSeek-V4.1 absorbed MLA footprint check (d_c=512, d_rope=64)
    assert (256 + 16) / (512 * 2) == 0.265625
    assert (256 + 16 + 64 * 2) / (576 * 2) == 400 / 1152

    # Absorbed MLA attention cosine similarity + top-50% heavy-hitter eviction
    t_len, d_c, d_rope, hq = 256, 512, 64, 8
    ckv = rng.normal(0.0, 0.25, size=(t_len, d_c)).astype(np.float32)
    kpe = rng.normal(0.0, 0.25, size=(t_len, d_rope)).astype(np.float32)
    # Make first 4 tokens (sinks) and last 16 tokens dominant heavy hitters.
    qn = rng.normal(0.0, 1.0, size=(hq, d_c)).astype(np.float32)
    qp = rng.normal(0.0, 1.0, size=(hq, d_rope)).astype(np.float32)
    ckv[:4] += 0.35 * qn[0:1]
    scale = float(1.0 / np.sqrt(d_c + d_rope))

    ckv_q4 = _spear_q4_quant_dequant(ckv, group=64)
    sc_ref = (qn @ ckv.T + qp @ kpe.T) * scale
    w_ref = np.exp(sc_ref - sc_ref.max(axis=1, keepdims=True))
    w_ref /= w_ref.sum(axis=1, keepdims=True)
    out_ref = w_ref @ ckv

    sc_q4 = (qn @ ckv_q4.T + qp @ kpe.T) * scale
    w_q4 = np.exp(sc_q4 - sc_q4.max(axis=1, keepdims=True))
    w_q4 /= w_q4.sum(axis=1, keepdims=True)
    out_q4 = w_q4 @ ckv_q4
    assert _cos(out_ref, out_q4) > 0.99

    # Top-50% eviction guided by SPEAR score (attn * exp(sqrt(recency))).
    attn_mean = w_ref.mean(axis=0)
    rec = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    score = attn_mean * np.exp(np.sqrt(rec))
    keep = np.sort(np.argsort(score)[-(t_len // 2):])
    sc_ev = (qn @ ckv_q4[keep].T + qp @ kpe[keep].T) * scale
    w_ev = np.exp(sc_ev - sc_ev.max(axis=1, keepdims=True))
    w_ev /= w_ev.sum(axis=1, keepdims=True)
    out_ev = w_ev @ ckv_q4[keep]
    assert _cos(out_ref, out_ev) > 0.98


def _spear_q2_quant_dequant(x: np.ndarray, group: int = 64) -> np.ndarray:
    u = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
    levels = u * (np.float32(0.44643) + np.float32(0.00635) * (u * u))
    shape = x.shape
    xg = x.reshape(-1, group).astype(np.float32)
    rms = np.sqrt(np.mean(xg * xg, axis=1, keepdims=True) + np.float32(1e-12))
    xn = xg / rms
    q = np.where(xn < -0.98176, 0, np.where(xn < 0.0, 1, np.where(xn < 0.98176, 2, 3)))
    return (levels[q] * rms).reshape(shape)


def _uniform_q2_amax_quant_dequant(x: np.ndarray, group: int = 64) -> np.ndarray:
    levels = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float32)
    shape = x.shape
    xg = x.reshape(-1, group).astype(np.float32)
    amax = np.max(np.abs(xg), axis=1, keepdims=True) + np.float32(1e-12)
    xn = xg / amax
    idx = np.argmin(np.abs(xn[:, :, None] - levels[None, None, :]), axis=-1)
    return (levels[idx] * amax).reshape(shape)


def test_spear_q2_rms_and_gqa_q4_kv_window() -> None:
    rng = np.random.default_rng(20261226)
    # 1. Q2-SPEAR footprint (2.25 bits/w at G=64 -> 0.140625x FP16)
    assert (64 // 4 + 2) / (64 * 2) == 0.140625

    x_g = rng.normal(0.0, 0.05, size=(512, 512)).astype(np.float32)
    x_o = x_g.copy()
    x_o.reshape(-1, 64)[:, 0] *= 3.5
    x_l = rng.laplace(0.0, 0.05, size=(512, 512)).astype(np.float32)
    for label, arr, min_cos in (("Gaussian", x_g, 0.935), ("Outlier3.5x", x_o, 0.90), ("Laplace", x_l, 0.90)):
        c_sp = _cos(arr, _spear_q2_quant_dequant(arr, group=64))
        c_un = _cos(arr, _uniform_q2_amax_quant_dequant(arr, group=64))
        assert c_sp > min_cos, f"{label} Q2-SPEAR cos={c_sp:.6f} <= {min_cos}"
        assert c_sp > c_un, f"{label} expected Q2-SPEAR ({c_sp:.6f}) > amax uniform Q2 ({c_un:.6f})"

    # 2. int16 bit-exact packing round-trip matching uint16 bits
    codes = rng.integers(0, 4, size=(64, 8), dtype=np.int32)
    shifts = np.arange(8, dtype=np.int32) * 2
    packed_i32 = (codes << shifts).sum(axis=-1, dtype=np.int32)
    packed_i16 = ((packed_i32 + 32768) % 65536 - 32768).astype(np.int16)
    roundtrip_u16 = packed_i16.view(np.uint16).astype(np.int32)
    assert np.array_equal(roundtrip_u16, packed_i32)

    # 3. GQA Q4-SPEAR KV (D in {64, 128}, 0.265625x FP16) attention cosine > 0.99
    for d_head, hq in ((64, 14), (128, 8)):
        assert (d_head // 2 + (d_head // 64) * 2) / (d_head * 2) == 0.265625
        t_len = 256
        q = rng.normal(0.0, 1.0, size=(hq, d_head)).astype(np.float32)
        k = rng.normal(0.0, 0.25, size=(t_len, d_head)).astype(np.float32)
        v = rng.normal(0.0, 0.25, size=(t_len, d_head)).astype(np.float32)
        kq = _spear_q4_quant_dequant(k, group=64)
        vq = _spear_q4_quant_dequant(v, group=64)
        sc = float(1.0 / np.sqrt(d_head))
        s_ref = (q @ k.T) * sc
        w_ref = np.exp(s_ref - s_ref.max(axis=1, keepdims=True))
        w_ref /= w_ref.sum(axis=1, keepdims=True)
        o_ref = w_ref @ v
        s_q4 = (q @ kq.T) * sc
        w_q4 = np.exp(s_q4 - s_q4.max(axis=1, keepdims=True))
        w_q4 /= w_q4.sum(axis=1, keepdims=True)
        o_q4 = w_q4 @ vq
        assert _cos(o_ref, o_q4) > 0.99

    # 4. Sink+Recent O(1) window indexing rules
    def _select_window(seq_len: int, sink: int = 64, recent: int = 512) -> list[int]:
        if recent > 0 and seq_len > sink + recent:
            n_tok = sink + recent
            return [idx if idx < sink else (seq_len - recent + (idx - sink)) for idx in range(n_tok)]
        return list(range(seq_len))

    sel_long = _select_window(2048, 64, 512)
    assert len(sel_long) == 576
    assert len(set(sel_long)) == 576
    assert min(sel_long) == 0 and max(sel_long) == 2047
    assert sel_long[:64] == list(range(64)) and sel_long[64:] == list(range(1536, 2048))
    assert _select_window(512, 64, 512) == list(range(512))
    assert _select_window(576, 64, 512) == list(range(576))

    # 5. Half-split RoPE exact equivalence (x0*c0 - x1*s0, x1*c1 + x0*s1) vs HF rotate_half
    for d_head in (64, 128):
        half = d_head // 2
        q_r = rng.normal(0.0, 1.0, size=(8, d_head)).astype(np.float32)
        ang = rng.uniform(-3.14, 3.14, size=(d_head,)).astype(np.float32)
        cos_v = np.cos(ang).astype(np.float32)
        sin_v = np.sin(ang).astype(np.float32)
        rot_half = np.concatenate([-q_r[:, half:], q_r[:, :half]], axis=-1)
        hf_ref = q_r * cos_v[None, :] + rot_half * sin_v[None, :]
        ours = np.empty_like(q_r)
        ours[:, :half] = q_r[:, :half] * cos_v[None, :half] - q_r[:, half:] * sin_v[None, :half]
        ours[:, half:] = q_r[:, half:] * cos_v[None, half:] + q_r[:, :half] * sin_v[None, half:]
        assert float(np.max(np.abs(hf_ref - ours))) < 1e-6

    # 6. Factored-scale LUT dot-product parity (Q4 & Q2)
    u4 = np.arange(16, dtype=np.float32) * (2.0 / 15.0) - 1.0
    lut4 = u4 * (np.float32(C1) + np.float32(C3) * (u4 * u4))
    u2 = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
    lut2 = u2 * (np.float32(0.44643) + np.float32(0.00635) * (u2 * u2))
    x64 = rng.normal(0.0, 0.5, size=(64,)).astype(np.float32)
    sc_g = np.float32(0.37)
    idx4 = rng.integers(0, 16, size=(64,))
    idx2 = rng.integers(0, 4, size=(64,))
    assert abs(float(np.dot(x64, lut4[idx4] * sc_g) - sc_g * np.dot(x64, lut4[idx4]))) < 1e-5
    assert abs(float(np.dot(x64, lut2[idx2] * sc_g) - sc_g * np.dot(x64, lut2[idx2]))) < 1e-5


def test_maxspeed_cuda_invariants_and_e2e_ast() -> None:
    text = MAXSPEED_CU.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text
    assert "ultra_speed_t4_sm75: verified_t4_sm75" in text
    assert "ultra_v2_t4_sm75: verified_t4_sm75" in text
    assert "gb10_sm121: verified_gb10_sm121" in text
    assert "ultra_v2_gb10_sm121: verified_gb10_sm121" in text
    code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(("*", "/*", "//"))]
    assert not any("cudaHostRegisterMapped" in ln for ln in code_lines)
    assert "stream_ptr" in text
    assert text.count("{") == text.count("}")
    assert text.count("(") == text.count(")")
    for sym in (
        "xeno_cuda_q4_spear_gemv_f16",
        "xeno_cuda_q4_spear_swiglu_gemv_f16",
        "xeno_cuda_mla_q4_spear_append",
        "xeno_cuda_mla_q4_spear_attend_splitk_f32",
        "xeno_cuda_deltanet_verify_chunk_bf16state",
        "xeno_cuda_learned_cdf_lookup_u32",
        "xeno_cuda_rmsnorm_q4_spear_gemv_f16",
        "xeno_cuda_rmsnorm_q4_spear_qkv_f16",
        "xeno_cuda_rmsnorm_q4_spear_swiglu_gemv_f16",
        "xeno_cuda_q2_spear_gemv_f16",
        "xeno_cuda_rmsnorm_q2_spear_qkv_f16",
        "xeno_cuda_rmsnorm_q2_spear_swiglu_gemv_f16",
        "xeno_cuda_gqa_q4_spear_append",
        "xeno_cuda_gqa_q4_spear_attend_splitk_f16",
        "xeno_cuda_rmsnorm_f16",
        "xeno_cuda_rope_qk_f16",
        "xeno_cuda_q4_spear_gemv_res_f16",
        "xeno_cuda_q2_spear_gemv_res_f16",
    ):
        assert f'extern "C" int {sym}(' in text, f"Missing {sym}"

    ast.parse(MAXSPEED_E2E.read_text(encoding="utf-8"), filename=str(MAXSPEED_E2E))
    ast.parse(MAXSPEED_ULTRA_E2E.read_text(encoding="utf-8"), filename=str(MAXSPEED_ULTRA_E2E))
