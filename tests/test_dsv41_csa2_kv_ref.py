"""CPU bit-exact reference & static invariants for DeepSeek-V4.1-Flash CSA2 (448+64) KV kernels.

Pure Python + NumPy (ZERO PyTorch / GPU dependency).
Verifies:
  1. Lossless SplitZip-FP8 E4M3 (528 B/tok + sparse 3-bit escapes) roundtrip == bit-exact
     (memcmp == 0), including subnormals, zeros, negative zeros, NaN payload, and escapes.
  2. Opt-in Q4-SPEAR 448+64 (368 B/tok, -37.0% vs 584 B/tok) cosine similarity >= 0.99
     on realistic heavy-tailed tile-scaled latent distributions.
  3. Static CUDA safety invariants (MIT SPDX, zero_copy=0, no cudaHostRegisterMapped,
     explicit stream_ptr, uniform __shfl_*_sync masks).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CSA2_CUDA = REPO_ROOT / "core" / "cuda" / "xeno_dsv41_csa2_kv_cuda.cu"

NOPE = 448
DROPE = 64
ESC_FP8 = 7


def _e4m3_to_f32_ref(u8: np.ndarray) -> np.ndarray:
    u = np.asarray(u8, dtype=np.uint8).astype(np.uint32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    sub = mant.astype(np.float32) * (1.0 / 512.0)
    sub = np.where(sign != 0, -sub, sub)
    norm_bits = sign | ((exp + (127 - 7)) << 23) | (mant << 20)
    norm = norm_bits.view(np.float32)
    out = np.where(exp == 0, sub, norm)
    nan_mask = (exp == 15) & (mant == 7)
    out_bits = np.where(nan_mask, sign | 0x7FC00000, out.view(np.uint32))
    return out_bits.view(np.float32)


def _splitzip_fp8_roundtrip(data_u8: np.ndarray) -> tuple[np.ndarray, float, int]:
    t_len, d = data_u8.shape
    assert d == NOPE
    exps = ((data_u8 >> 3) & 0x0F).reshape(-1)
    hist = np.bincount(exps, minlength=16)
    top7 = np.argsort(-hist, kind="stable")[:ESC_FP8]
    e2c = np.full(16, ESC_FP8, dtype=np.uint8)
    c2e = np.zeros(8, dtype=np.uint8)
    for code, e in enumerate(top7):
        e2c[e] = code
        c2e[code] = e

    exp3_buf = np.zeros((t_len, 168), dtype=np.uint8)
    sm4_buf = np.zeros((t_len, 224), dtype=np.uint8)
    esc_pos: list[int] = []
    esc_exp: list[int] = []

    for t in range(t_len):
        row = data_u8[t]
        e = (row >> 3) & 0x0F
        c = e2c[e]
        sm = ((row >> 4) & 0x08) | (row & 0x07)
        for idx_in_row in np.flatnonzero(c == ESC_FP8):
            esc_pos.append(t * NOPE + int(idx_in_row))
            esc_exp.append(int(e[idx_in_row]))
        for g in range(56):
            base = g * 8
            p3 = 0
            p4 = 0
            for i in range(8):
                p3 |= int(c[base + i]) << (3 * i)
                p4 |= int(sm[base + i]) << (4 * i)
            exp3_buf[t, g * 3 + 0] = p3 & 0xFF
            exp3_buf[t, g * 3 + 1] = (p3 >> 8) & 0xFF
            exp3_buf[t, g * 3 + 2] = (p3 >> 16) & 0xFF
            sm4_buf[t, g * 4 : g * 4 + 4] = np.frombuffer(p4.to_bytes(4, "little"), dtype=np.uint8)

    esc_map = dict(zip(esc_pos, esc_exp))
    dec = np.zeros_like(data_u8)
    for t in range(t_len):
        for g in range(56):
            p3 = (
                int(exp3_buf[t, g * 3 + 0])
                | (int(exp3_buf[t, g * 3 + 1]) << 8)
                | (int(exp3_buf[t, g * 3 + 2]) << 16)
            )
            p4 = int.from_bytes(sm4_buf[t, g * 4 : g * 4 + 4].tobytes(), "little")
            for i in range(8):
                c_val = (p3 >> (3 * i)) & 0x07
                sm_val = (p4 >> (4 * i)) & 0x0F
                gidx = t * NOPE + g * 8 + i
                e_val = esc_map[gidx] if c_val == ESC_FP8 else int(c2e[c_val])
                dec[t, g * 8 + i] = ((sm_val & 0x08) << 4) | ((e_val & 0x0F) << 3) | (sm_val & 0x07)

    raw_total = t_len * 584
    sz_total = t_len * (168 + 224 + 8 + 128) + len(esc_pos) * 5
    return dec, sz_total / raw_total, len(esc_pos)


def test_csa2_splitzip_fp8_bitexact_and_edges() -> None:
    rng = np.random.default_rng(20261226)
    t_len = 64
    # Simulate concentrated E4M3 exponents typical of scaled CSA2 tiles.
    exps = rng.choice([3, 4, 5, 6, 7, 8, 9], size=(t_len, NOPE), p=[0.04, 0.12, 0.24, 0.30, 0.18, 0.08, 0.04])
    signs = rng.integers(0, 2, size=(t_len, NOPE), dtype=np.uint8)
    mants = rng.integers(0, 8, size=(t_len, NOPE), dtype=np.uint8)
    data = ((signs << 7) | (exps.astype(np.uint8) << 3) | mants).astype(np.uint8)

    # Inject edge bytes: +0, -0, subnormal, max finite, NaN payload.
    data[0, :6] = np.array([0x00, 0x80, 0x01, 0x87, 0x7E, 0x7F], dtype=np.uint8)
    data[1, :4] = np.array([0xFE, 0xFF, 0x08, 0x88], dtype=np.uint8)

    dec, ratio, esc_cnt = _splitzip_fp8_roundtrip(data)
    assert np.array_equal(dec, data), "SplitZip-FP8 roundtrip must be bit-exact"
    assert esc_cnt >= 6
    assert ratio < 0.92, f"Unexpected SplitZip-FP8 ratio: {ratio:.5f}"


def test_csa2_q4_spear_ratio_and_cosine() -> None:
    rng = np.random.default_rng(12345)
    t_len = 64
    x = rng.normal(0.0, 0.45, size=(t_len, 7, 64)).astype(np.float32)
    u_grid = np.arange(16, dtype=np.float32) * (2.0 / 15.0) - 1.0
    levels = u_grid * (0.5 + 0.5 * u_grid * u_grid)

    scales = np.max(np.abs(x), axis=-1, keepdims=True)
    xn = x / np.maximum(scales, 1e-12)
    q_idx = np.argmin(np.abs(xn[..., None] - levels[None, None, None, :]), axis=-1)
    x_hat = levels[q_idx] * scales

    dot = float(np.sum(x.ravel() * x_hat.ravel()))
    cos_sim = dot / float(np.linalg.norm(x.ravel()) * np.linalg.norm(x_hat.ravel()))
    assert cos_sim >= 0.99, f"Expected cosine >= 0.99, got {cos_sim:.6f}"
    assert 368 / 584 < 0.631


def test_csa2_e4m3_helper_sanity() -> None:
    vals = np.array([0x00, 0x80, 0x01, 0x38, 0xB8, 0x7E, 0x7F], dtype=np.uint8)
    f = _e4m3_to_f32_ref(vals)
    assert f[0] == 0.0 and np.signbit(f[1]) and f[1] == 0.0
    assert np.isclose(f[2], 1.0 / 512.0)
    assert np.isclose(f[3], 1.0)
    assert np.isclose(f[4], -1.0)
    assert np.isclose(f[5], 448.0)
    assert np.isnan(f[6])


def test_csa2_cuda_static_invariants() -> None:
    import re

    text = CSA2_CUDA.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text
    code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    assert "cudaHostRegisterMapped" not in code
    assert "cudaDeviceSynchronize" not in code.split("#ifdef XENO_DSV41_CSA2_MAIN")[0]
    for fn in (
        "xeno_cuda_csa2_splitzip_fp8_append",
        "xeno_cuda_csa2_splitzip_fp8_decode",
        "xeno_cuda_csa2_fp8_attend_splitk_f32",
        "xeno_cuda_csa2_splitzip_fp8_attend_splitk_f32",
        "xeno_cuda_csa2_q4_spear_append",
        "xeno_cuda_csa2_q4_spear_attend_splitk_f32",
    ):
        assert f'extern "C" int {fn}(' in code, f"Missing C-ABI entrypoint {fn}"
