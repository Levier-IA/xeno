# Roadmap

This roadmap follows the project's one rule (`CONTRIBUTING.md`): **every number is measured, and every claim says what it does not cover.** Items are labelled:

- **[measured]** — a number exists in a results file or test in this repo.
- **[built]** — the code exists and passes tests, but no external comparison has been run.
- **[not measured]** — planned work. No number is claimed, and none should be quoted until it is in a `RESULTS_*.md`.

Current release: `0.9.1` (`CHANGELOG.md`, `pyproject.toml`).

---

## Done

### XPv4 exact vector search

- **[measured]** Exact top-k search with pruning: `0.129 ms` at 1M vectors (`1,085×`) in the Codex v8.0 suite (`README.md`, "XPv4 Codex v8.0" row).
- **[measured]** On clustered data, 10-15× at 99.9 % pruned; on isotropic data only 0.58-1.23× (`benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`, summarised in `CHANGELOG.md`). The honest boundary: pruning pays on clustered data, not on isotropic data.
- **[measured]** INT8 pre-filter with exact re-rank on FP32 survivors: 400/400 exact vs the FP32 top-k, 1.50× at N=1M (min over runs), 3.56× fewer key bytes (`CHANGELOG.md`, `tests/test_topk_i8.c`). **This is in the `Unreleased` section, not yet in a published version**; it is opt-in and the default memory is unchanged unless the tier is built.

### Packaging and archival

- **[measured]** PyPI package `xenocodec` `0.9.1` (sdist + multi-platform `cibuildwheel` matrix in `.github/workflows/publish-pypi.yml`, `CHANGELOG.md` 0.9.1).
- **[built]** Compressed HF model `ichibanm/Qwen4-35B-A3B-XENO` (33/33 shards verified bit-exact `SHA-256`, referenced in `index.html` and `README.md`).
- **[built]** Zenodo archive of the release (`CITATION.cff` / DOI `10.5281/zenodo.25122211`).
- **[measured]** CI: full CTest suite (23/23 suites with ASAN/UBSAN) and the Python suite pass on the maintained platforms.

### Core codec & CPU Reference Baselines

- **[measured]** BF16 storage `66.40 %`, live RAM `72.54 %`, 290/290 real tensors `memcmp == 0` on Qwen2.5-0.5B (`README.md`).
- **[measured]** Heterogeneous CPU corpus (`73,378 B`): XENO `32.65 %` vs `lzma` `44.39 %`, `bz2 -9` `48.09 %`, `zlib -9` `49.68 %` (`memcmp == 0`).
- **[measured]** `.xnt` streaming loader, bit-exact with SHA-256 checks (`README.md`, `CHANGELOG.md` 0.9.0).

---

## Next (prioritized)

### P0 - Reproducibility

- **Dockerfile** - **[built]** `Dockerfile` (dev/bench container: full CMake + CTest at build) and `Dockerfile.mcp` (minimal MCP server image) exist and are tracked. The "one command on a clean machine" gate is only partially verified end-to-end.
- **SHA-256 manifest for the HF shards** - **[measured]** All 33/33 shards on `ichibanm/Qwen4-35B-A3B-XENO` have been verified with 0 mismatches; publish a standalone `SHA256SUMS.txt` next to the HF release.

### P1 - Robustness

- **ASAN/UBSAN in CI** - **[measured]** Already runs on Linux for the XPv4 and CTest suites (`README.md`).
- **macOS / ARM64 CI** - **[built]** Multi-OS wheel matrix added via `cibuildwheel` (`publish-pypi.yml`); native NEON SIMD remains unimplemented (arm64 uses the bit-exact C99 scalar fallback).

### P2 - Community and trust docs

- **[built]** This roadmap, `SECURITY.md`, `CODE_OF_CONDUCT.md`.

### P3 - External comparisons (Measured vs Not Measured)

- **CPU lossless compressors (`zstd`, `lzma`, `zlib`, `bz2`)** - **[measured]** Benchmarked on CPU against XENO-2765-C and XENO-CPU v6 (`66.22 %` vs `lzma` / `bz2`, `375×–673×` faster decode).
- **LLM inference runtimes (`llama.cpp` / GGUF, `bitnet.cpp`, `vLLM`, `SGLang`, `ExLlamaV3`)** - **[not measured]** No head-to-head compression ratio or end-to-end token throughput comparison has been run against GGUF quantization or `bitnet.cpp` (XENO is lossless `BF16`, whereas GGUF/BitNet are lossy). What exists is a `llama.cpp` prefill parity check (`96.9 %`, `README.md`).
- **Non-T4 GPUs (`Ampere`, `Hopper`, `Ada`, `GB10 sm_121`)** - **[not measured]** CUDA kernels are validated on Tesla T4 (`sm_75`) only.

### P4 - Recent Synergy Additions (Dec 2026)

- **ZipKV AVX2 `vpshufb` + Certified B&B-Pruned Compressed Attention + DeltaNet `verify_chunk` / `StateVault`** - **[measured]** CPU receipt ([`docs/SPEED_BREAKTHROUGH_2026-12-26.md`](SPEED_BREAKTHROUGH_2026-12-26.md), [`docs/data/breakthroughs_2026_12_26.json`](data/breakthroughs_2026_12_26.json)): SplitZip BF16 decode `7.495 GB/s` (**`5.03×`** vs scalar, `memcmp == 0`); fused Nibble-12b attention **`4.94×–6.12×`** vs scalar (`err <= 4.28e-08`); certified B&B (`4K, d=128`, `0` box violations) prunes **`90.62%`** pages (**`4.34×`** vs dense BF16, `err = 2.79e-06 <= cert_ub`); `deltanet_verify_chunk` `max_err = 0.0` (`1.09×–2.38×` AVX2+OMP), `DeltaNetStateVault` `0.814×–0.857×` bit-exact.
- **ZipKV (`SplitZip` BF16/FP8 + `AdaCode` BF16 + `ZipSlab` + fused Nibble-12b attention)** - **[measured]** CPU C99/ASan/CTest/FTLC-wired (`core/xeno_zipkv.h`, `xeno_py/xeno_py/zipkv.py`, `docs/data/zipkv_synergy_claims.json`): on real `SmolLM2-135M-Instruct` BF16 KV, SplitZip `0.751756` (`24.82%` saved, `memcmp == 0`), AdaCode `0.751105` (`24.89%` saved, `memcmp == 0`), ZipSlab `1.25×` capacity gain (`0` ext. frag), fused attention `max_abs_err = 5e-09`. CUDA v1+v2 + Full-Stack v3 bridge (`core/cuda/xeno_zipkv_cuda.cu`, `benchmarks/xeno_zipkv_cuda_bridge.cu`) are **[measured]** on Tesla T4 `sm_75` (`docs/data/t4_breakthrough_receipt_2026_12_26.json`, `git_sha: 03b1d9d`, PyTorch `2.14.1+cu130`): BF16 v2 `vec8` **`115.688 GB/s`** (`1.62×`, `memcmp == 0`), FP8 E5M2 `81.20 GB/s` (`memcmp == 0`), Nibble-12b `4K d=128` Split-K **`45.36 us`** (**`112.19×`**, `err = 5.588e-09`); E2E `Qwen2.5-0.5B-Instruct` Graph **`105.96 / 89.55 / 76.89 / 311.06 tok/s`** (**`2.901× / 2.278× / 2.525× / 1.035×`** vs FP16 SDPA, `64/64` & `384/384` exact greedy match, **`-120.5 to -1,171.6 MB`** peak VRAM, `0` box violations, `0` escape overflows). Honest boundaries: 1-stage L2-ball `Vocab-Horizon` prunes `1.6%–1.83%` (`0.725×` B=1, `0.096×` B=8 vs cuBLAS FP16 `lm_head`), `Holder-KV` `cutoff=20.0` prunes `0.0%`, shared-`Hkv` micro `0.289×–0.599×` on batched/`Llama-8B-GQA` (and `1.93×` on `Qwen2.5-0.5B B=1 T=4096`). `GB10 sm_121` remains unverified.
- **Qwen4-35B-A3B GatedDeltaNet CUDA & DeepSeek-V4.1 Absorbed MLA `c_KV` SplitZip CUDA (`TensorFold v1.4.10` aligned)** - **[built]** Clean-room MIT `sm_75/sm_121` kernels ([`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu), [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)) + blueprint ([`docs/QWEN4_DEEPSEEK_V41_BOOSTS_2026-12-26.md`](QWEN4_DEEPSEEK_V41_BOOSTS_2026-12-26.md)): register-resident `verify_chunk` + XOR-delta checkpoint, and absorbed MLA `c_KV` (`d_c=512`, `d_rope=64`) SplitZip-12b + `G_TILE=8` shared-latent Split-K + optional `576-d` `PAGE=16` boxes (`stream_ptr` + `d_cur_seq`, zero `cudaHostRegisterMapped`). Aligned with `bahira/TensorFold` synced to upstream `v1.4.10` (`32e087d24c`, documenting native `qwen4_gdn.cu` / `qwen4_gdn_m1.cuh` / `dsv41` FP8 / host-only `kv_compress_lossless` vs XENO's fused lossless GPU value). CPU parity verified in [`tests/test_mla_zipkv_ref.py`](../tests/test_mla_zipkv_ref.py); GPU runtime is **`unverified_no_gpu`** pending Colab Cell 4c / GB10 receipt.
- **GatedDeltaNet, LastKV & HKV-L4 (`core/xeno_{deltanet,lastkv,hkv_l4}.h`)** - **[built]** Verified on CPU unit suites + `FTLC 0.4.23` cross-check CI; full real-model GPU end-to-end PPL/tok/s is **[not measured]**.
- **Superspear certified primitives & GB10 receipt gate (PR #104)** - **[measured]** `core/xeno_spear_certified.h` (`0` false negatives B&B filter, `0` mismatch learned CDF index), `recipes/fitq2-dgx-spark/eval_gb10_receipt.py` CPU-verified.
- **XENO-FRONTIER v0.2 (PR #103)** - **[measured]** Pipeline smoke-verified on CPU (`SmolLM2-135M-Instruct`, `XV7A-v2-packed` ratio `0.712229` bit-exact, Ed25519 receipts); no frontier model trained (**[not measured]** at scale).

---

## Known limits

- `x86_64` AVX2/AVX-512 is the optimized path; `arm64` uses a bit-exact C99 scalar fallback (NEON is not implemented).
- CUDA kernels are validated on `sm_75` (Tesla T4, incl. Full-Stack v3 E2E Graph `Qwen2.5-0.5B-Instruct` **`2.28×–2.90×`** `B=1`), not on `GB10 sm_121` / Hopper / Ada. Current 1-stage `Vocab-Horizon` (`1.6%–1.83%` pruned) adds overhead vs cuBLAS FP16 `lm_head` (`0.725×` B=1, `0.096×` B=8), `Holder-KV` `cutoff=20.0` prunes `0.0%`, and shared-`Hkv` micro trails SDPA on batched/`Llama-8B-GQA` (`0.29×–0.60×`).
- Open hardware-blocked issues: `#10` (Windows ProjFS requires admin + `projectedfslib.h`) and `#11` (WGSL Top7 GEMV on a real WebGPU device).
