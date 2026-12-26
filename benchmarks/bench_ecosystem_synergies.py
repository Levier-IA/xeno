#!/usr/bin/env python3
"""Cross-repo experimental benchmark driver for ecosystem synergies S1-S4.

Compiles & runs benchmarks/bench_ecosystem_synergies.c, compares against
SpearVM's ResidualQuantIndex (J-10 histogram softmax, loaded directly via
importlib without touching spur_math/__init__.py), runs causal KV eviction
comparison (SPEAR 4.5*S + A + R vs H2O vs Recency vs Random), and writes
docs/data/ecosystem_synergy_receipt_2026_12_26.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SPEARVM_HIST = REPO.parent / "SpearVM" / "spur_math" / "histogram_softmax.py"
OUT_JSON = REPO / "docs" / "data" / "ecosystem_synergy_receipt_2026_12_26.json"


def _load_histogram_softmax():
    spec = importlib.util.spec_from_file_location("spearvm_hist_softmax", SPEARVM_HIST)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.ResidualQuantIndex


def _bench_spearvm_j10() -> list[dict]:
    ResidualQuantIndex = _load_histogram_softmax()
    rng = np.random.default_rng(20261226)
    N, D, B, K = 32768, 64, 64, 32
    results = []
    for mode, beta, sigma in (
        ("clustered_peaked_beta24", 24.0, 0.04),
        ("clustered_moderate_beta8", 8.0, 0.04),
        ("isotropic_adv_beta1", 1.0, 1.0),
    ):
        C = rng.standard_normal((B, D))
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        F = rng.standard_normal((K, D)) * (sigma / np.sqrt(D))
        if "isotropic" in mode:
            X = rng.standard_normal((N, D))
            q = rng.standard_normal(D)
        else:
            b_ids = np.repeat(np.arange(B, dtype=np.int32), N // B)
            c_ids = rng.integers(0, K, size=N, dtype=np.uint8)
            X = C[b_ids] + F[c_ids]
            q = C[17] + 0.02 * rng.standard_normal(D)
        idx = ResidualQuantIndex.encode(X, C, F)
        t0 = time.perf_counter()
        for _ in range(5):
            r = idx.query_thermo(q, beta=beta, delta_cut=28.0)
        j10_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        results.append({
            "mode": mode,
            "N": N,
            "D": D,
            "B": B,
            "K": K,
            "beta": beta,
            "j10_ms": round(j10_ms, 4),
            "survivors": int(r["survivors"]),
            "exp_evals": int(r["exp_evals"]),
            "brute_exp_evals": int(r["brute_exp_evals"]),
            "exp_eval_reduction_x": round(r["brute_exp_evals"] / max(r["exp_evals"], 1), 2),
        })
    return results


def _bench_kv_eviction_causal() -> dict:
    """Strictly causal synthetic sink+topic+recency KV retention benchmark."""
    rng = np.random.default_rng(7)
    T, keep, trials = 512, 64, 40
    scores = {name: [] for name in ("spear_sar", "h2o", "recency", "random", "oracle")}
    for _ in range(trials):
        # First 4 tokens are attention sinks; 12 recurring topic anchors; rest noise/recent.
        past_len = T - 128
        anchor_pos = rng.choice(np.arange(4, past_len - 32), size=12, replace=False)
        # Historical attention matrix (past_len queries -> past_len keys, causal avg)
        w = rng.exponential(0.15, size=(past_len, past_len))
        w[:, :4] += 3.5  # strong sinks
        w[:, anchor_pos] += 1.2  # recurring topic anchors
        for i in range(past_len):
            w[i, max(0, i - 16) : i + 1] += 0.9
        w = np.tril(w)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

        # Future query attention mass over past_len keys (ground truth to retain)
        fut = rng.exponential(0.15, size=(128, past_len))
        fut[:, :4] += 3.5
        fut[:, anchor_pos] += 1.2
        fut[:, past_len - 16 :] += 0.7
        fut /= np.maximum(fut.sum(axis=1, keepdims=True), 1e-12)
        gt_mass = fut.mean(axis=0)

        # Features computable causally from past_len only
        A = w.sum(axis=0)  # H2O cumulative attention
        S = np.zeros(past_len, dtype=np.float64)
        S[:4] = A[:4]
        R = np.exp(-0.02 * (past_len - 1 - np.arange(past_len)))

        policies = {
            "spear_sar": (4.5 * S) + (A + R),
            "h2o": A,
            "recency": np.arange(past_len, dtype=np.float64),
            "random": rng.random(past_len),
            "oracle": gt_mass,
        }
        for name, sc in policies.items():
            idx = np.argpartition(sc, -keep)[-keep:]
            scores[name].append(float(gt_mass[idx].sum() * 100.0))

    summary = {k: round(float(np.mean(v)), 3) for k, v in scores.items()}
    summary["spear_minus_h2o_pts"] = round(summary["spear_sar"] - summary["h2o"], 3)
    summary["trials"] = trials
    summary["past_len"] = T - 128
    summary["keep"] = keep
    return summary


def main() -> None:
    bin_path = Path("/tmp/bench_eco_c")
    cmd = [
        "gcc", "-O3", "-march=native", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        "-Icore", "benchmarks/bench_ecosystem_synergies.c",
        "-o", str(bin_path), "-lm",
    ]
    subprocess.check_call(cmd, cwd=REPO)
    raw_c = subprocess.check_output([str(bin_path)], cwd=REPO, text=True)
    bin_path.unlink(missing_ok=True)
    c_res = json.loads(raw_c)

    j10_res = _bench_spearvm_j10()
    kv_res = _bench_kv_eviction_causal()

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    cpu_info = platform.processor() or platform.machine()

    receipt = {
        "date": "2026-12-26",
        "git_sha": git_sha,
        "cpu": cpu_info,
        "platform": platform.platform(),
        "provenance_repos": {
            "xeno": git_sha[:7],
            "xpv4-quantum-d128": subprocess.check_output(["git", "-C", str(REPO.parent / "xpv4-quantum-d128"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "omega-inference": subprocess.check_output(["git", "-C", str(REPO.parent / "omega-inference"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "superspear": subprocess.check_output(["git", "-C", str(REPO.parent / "superspear"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "SpearVM": subprocess.check_output(["git", "-C", str(REPO.parent / "SpearVM"), "rev-parse", "--short", "HEAD"], text=True).strip(),
        },
        "c_synergies": c_res,
        "cross_repo_spearvm_j10_histogram_softmax": j10_res,
        "cross_repo_kv_eviction_causal_synthetic": kv_res,
    }
    payload = json.dumps(receipt, indent=2) + "\n"
    OUT_JSON.write_text(payload)
    sha = hashlib.sha256(payload.encode()).hexdigest()
    print(f"Wrote {OUT_JSON} | sha256={sha}")
    print(payload)


if __name__ == "__main__":
    main()
