"""CPU parity & CUDA invariant tests for core/cuda/xeno_e8_cuda.cu (Q2-H8-HADAMARD)."""
from __future__ import annotations

import itertools
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from xeno_py.fwht import fwht_last_axis

REPO = Path(__file__).resolve().parent.parent
E8_CU = REPO / "core" / "cuda" / "xeno_e8_cuda.cu"
CUDA_MAKEFILE = REPO / "core" / "cuda" / "Makefile"


def _warp_fwht64_ref(x: np.ndarray) -> np.ndarray:
    """Exact software mirror of xeno_warp_fwht64_f32 (32 lanes x 2 elems)."""
    assert x.ndim == 1 and x.size % 64 == 0
    out = np.empty_like(x, dtype=np.float32)
    for g in range(x.size // 64):
        blk = x[g * 64 : (g + 1) * 64].astype(np.float32)
        v0 = blk[0::2].copy()
        v1 = blk[1::2].copy()
        # Step 0: in-register butterfly (stride 1)
        a, b = v0.copy(), v1.copy()
        v0 = a + b
        v1 = a - b
        # Steps 1..5: __shfl_xor_sync across lanes (delta = 1, 2, 4, 8, 16)
        lanes = np.arange(32)
        for delta in (1, 2, 4, 8, 16):
            partner = lanes ^ delta
            p0 = v0[partner]
            p1 = v1[partner]
            even = (lanes & delta) == 0
            v0 = np.where(even, v0 + p0, p0 - v0)
            v1 = np.where(even, v1 + p1, p1 - v1)
        v0 *= np.float32(0.125)
        v1 *= np.float32(0.125)
        out[g * 64 : (g + 1) * 64 : 2] = v0
        out[g * 64 + 1 : (g + 1) * 64 : 2] = v1
    return out


def _py_h8_sign_f32(j: int, seed: int) -> float:
    mask = (1 << 64) - 1
    z = (seed + ((j + 1) * 0x9E3779B97F4A7C15)) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z ^= z >> 31
    return -1.0 if (z & 1) else 1.0


def _build_h8_set() -> set[tuple[int, ...]]:
    pats = sorted(
        (sum(v * v for v in u), u)
        for u in itertools.product((1, 3, 5), repeat=8)
        if sum(v * v for v in u) <= 48
    )
    return {u for _, u in pats[:256]}


def _project_d8(x: np.ndarray) -> np.ndarray:
    y = np.round(x)
    odd = (np.sum(y, axis=-1).astype(np.int64) & 1) != 0
    if np.any(odd):
        d = x[odd] - y[odd]
        idx = np.argmax(np.abs(d), axis=-1)
        rows = np.arange(d.shape[0])
        step = np.where(d[rows, idx] > 0.0, 1.0, -1.0)
        y_odd = y[odd].copy()
        y_odd[rows, idx] += step
        y[odd] = y_odd
    return y


def _quant_h8_block64(W: np.ndarray, h8_set: set[tuple[int, ...]], seed: int) -> np.ndarray:
    M, K = W.shape
    signs = np.array([_py_h8_sign_f32(j, seed) for j in range(K)], dtype=np.float64)
    Win = (W * signs[None, :]).reshape(M, K // 64, 64)
    Win = fwht_last_axis(Win, dtype=np.float64, normalize=True).reshape(M, K)
    Wg = Win.reshape(-1, 64)
    rms = np.sqrt(np.mean(Wg * Wg, axis=1, keepdims=True) + 1e-12)
    X0 = (Wg / rms).reshape(-1, 8)
    cands, errs = [], []
    for s in (0.72, 1.22):
        p = _project_d8(X0 / s - 0.5) + 0.5
        U = np.round(np.abs(2.0 * p)).astype(np.int64)
        bad = np.flatnonzero(~np.array([tuple(r) in h8_set for r in U]))
        for sh in (0.85, 0.70, 0.55, 0.40, 0.25):
            if bad.size == 0:
                break
            pc = _project_d8((X0[bad] / s) * sh - 0.5) + 0.5
            Uc = np.round(np.abs(2.0 * pc)).astype(np.int64)
            ok = np.array([tuple(r) in h8_set for r in Uc])
            p[bad[ok]] = pc[ok]
            bad = bad[~ok]
        if bad.size > 0:
            p[bad] = 0.5
        rec = p * s
        cands.append(rec)
        errs.append(np.sum((X0 - rec) ** 2, axis=1))
    best = np.where((errs[1] < errs[0])[:, None], cands[1], cands[0])
    Pg = best.reshape(-1, 64)
    alpha = np.sum(Wg * Pg, axis=1, keepdims=True) / (np.sum(Pg * Pg, axis=1, keepdims=True) + 1e-12)
    Wh = (Pg * alpha).reshape(M, K // 64, 64)
    return fwht_last_axis(Wh, dtype=np.float64, normalize=True).reshape(M, K) * signs[None, :]


def test_warp_fwht64_matches_reference() -> None:
    rng = np.random.default_rng(12345)
    for K in (64, 896, 4096):
        x = rng.standard_normal(K).astype(np.float32)
        got = _warp_fwht64_ref(x)
        ref = fwht_last_axis(x.reshape(K // 64, 64), dtype=np.float32, normalize=True).reshape(K)
        assert float(np.max(np.abs(got - ref))) < 1e-5


def test_stateless_sign_parity_with_c99() -> None:
    seed = 0xCAFEBABE12345678
    # Compile the exact stateless sign formula with gcc and verify bit-identical parity
    c_src = """
#include <stdint.h>
#include <stdio.h>
static inline float xeno_h8_sign_f32(uint32_t j, uint64_t seed) {
    uint64_t z = seed + (uint64_t)(j + 1u) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}
int main(void) {
    uint64_t seed = 0xCAFEBABE12345678ULL;
    for (uint32_t j = 0; j < 256u; ++j) {
        printf("%d", xeno_h8_sign_f32(j, seed) < 0.0f ? 1 : 0);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "sig_test.c"
        exe = Path(td) / "sig_test"
        src.write_text(c_src, encoding="utf-8")
        subprocess.check_call(["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)])
        c_bits = subprocess.check_output([str(exe)], text=True).strip()
    py_bits = "".join("1" if _py_h8_sign_f32(j, seed) < 0.0 else "0" for j in range(256))
    assert c_bits == py_bits


def test_block64_h8_sqnr_on_non_pow2_k896() -> None:
    rng = np.random.default_rng(42)
    h8_set = _build_h8_set()
    seed = 0xCAFEBABE12345678
    W_gauss = rng.standard_normal((256, 896))
    W_t3 = np.clip(rng.standard_t(3.0, size=(256, 896)), -20.0, 20.0)
    W_out = rng.standard_normal((256, 896)) * np.where((np.arange(896)[None, :] % 100) == 7, 10.0, 1.0)
    for name, W in (("gaussian", W_gauss), ("student_t3", W_t3), ("outlier_cols", W_out)):
        Wh = _quant_h8_block64(W, h8_set, seed)
        mse = float(np.mean((W - Wh) ** 2))
        sqnr = 10.0 * float(np.log10(float(np.mean(W * W)) / (mse + 1e-18)))
        assert sqnr >= 9.9, f"{name} SQNR={sqnr:.2f} dB < 9.9 dB"


def test_e8_cuda_invariants_and_makefile() -> None:
    text = E8_CU.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text
    assert "q2_h8_cuda_sm75: unverified_no_gpu" in text
    assert "q2_h8_cuda_sm121: unverified_no_gpu" in text
    code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(("*", "/*", "//"))]
    assert not any("cudaHostRegisterMapped" in ln for ln in code_lines)
    assert "stream_ptr" in text
    assert '"zero_copy": 0' in text.replace('\\"', '"')
    assert text.count("{") == text.count("}"), f"Braces mismatch: {text.count('{')} vs {text.count('}')}"
    assert text.count("(") == text.count(")"), f"Parens mismatch: {text.count('(')} vs {text.count(')')}"
    for sym in (
        "xeno_cuda_h8_fwht64_f16",
        "xeno_cuda_rmsnorm_h8_fwht64_f16",
        "xeno_cuda_q2_h8_gemv_f16",
        "xeno_cuda_q2_h8_gemv_res_f16",
        "xeno_cuda_q2_h8_swiglu_gemv_f16",
    ):
        assert re.search(rf'extern\s+"C"\s+int\s+{sym}\s*\(', text), f"Missing symbol {sym}"

    mk = CUDA_MAKEFILE.read_text(encoding="utf-8")
    assert "libxeno_e8_cuda.so" in mk
    assert "bench_e8_cuda" in mk
