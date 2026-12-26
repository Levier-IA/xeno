# XENO ZipKV Synergy Report — SplitZip × AdaCode × ZipFusion (2026-12-26)

**Status:** `[measured]` on CPU (Linux `x86_64`, GCC 13.3) **and** Tesla T4 (`sm_75`, CUDA v1+v2 + Full-Stack v3 `Shared-GQA` + `Holder-KV` + `Vocab-Horizon` + `CUDAGraph` vs PyTorch `2.14.1+cu130` FP16 SDPA; [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json), `sha256: ef392d1b0ab238a32e2f5dc2e250790cb1ace338d315ef2fb84aa889dd2a5650`, `git_sha: 03b1d9d`); `GB10 sm_121` remains `unverified_no_gpu`.
**Claims Receipt:** [`docs/data/zipkv_synergy_claims.json`](data/zipkv_synergy_claims.json) (`receipt_sha256`: `45cbb8922f7cc65af45f6c68b75c05a5293f5dd88ddd585463fc0703308b1df2`).

## 1. De-duplication Against Already-Shipped Work on `main@6b5d6ee`
Before coding, we audited `origin/main` to avoid duplicating existing assets:
- **Mode `0x06` (NF12 12-bit nibble + escape)** — already shipped in [`core/bf16/xeno_bf16_v3.{h,c}`](../core/bf16/xeno_bf16_v3.h) (`75.60%` @ `9.65–10.03 GB/s` on `Qwen2.5-0.5B`).
- **XENO-FRONTIER v0.2** — already shipped in PR `#103` (`cdff270`): `train_lora.py`, `eval_suite.py`, `XV7A-v2-packed` archive (`0.712229` bit-exact), Ed25519 receipts, pinned configs.
- **GatedDeltaNet, LastKV, HKV-L4** — already shipped on `main` (`90b2c0e`..`6b5d6ee`) with `FTLC 0.4.23` cross-check CI.
- **Superspear certified primitives + GB10 receipt gate** — already shipped in PR `#104` (`a781bed`).

## 2. New Clean-Room Building Blocks Delivered
| Component | Source | Paper | Guarantee |
|---|---|---|---|
| **SplitZip BF16** (4-bit top-15 + escape) | [`core/xeno_zipkv.h`](../core/xeno_zipkv.h) | arXiv:2605.01708 | `memcmp == 0` (NaN/Inf/±0/subnormal) |
| **SplitZip FP8** (E5M2 6b / E4M3 7b dense + escape) | [`core/xeno_zipkv.h`](../core/xeno_zipkv.h) | arXiv:2605.01708 | `memcmp == 0` (all 256 byte values) |
| **AdaCode BF16** (optimal contiguous `k∈{2,3,4,5}`-bit) | [`core/xeno_zipkv.h`](../core/xeno_zipkv.h) | EMNLP 2026 (`2026.emnlp-main.269`) | `memcmp == 0`, minimal-cost window |
| **ZipFusion Two-Size Slab Pool** (elastic cross-layer borrow) | [`core/xeno_zipkv.h`](../core/xeno_zipkv.h) | arXiv:2610.33719 §4.3 | `external_frag_bytes == 0`, zero migration |
| **ZipFusion Fused Nibble-12b Decode Attention** | [`core/xeno_zipkv.h`](../core/xeno_zipkv.h) | arXiv:2610.33719 §4.2 | Online softmax, zero full-KV writeback |
| **Pure-NumPy ctypes bindings** | [`xeno_py/xeno_py/zipkv.py`](../xeno_py/xeno_py/zipkv.py) | — | Zero PyTorch import invariant |
| **CUDA kernels (v1+v2 verified T4 `sm_75`)** | [`core/cuda/xeno_zipkv_cuda.cu`](../core/cuda/xeno_zipkv_cuda.cu) | GB10 `zero_copy=0` | v1+v2 **`verified_t4_sm75`**; `GB10` `unverified_no_gpu` |

## 3. Raw Measured Results

### A. C99 Unit Suite (`tests/test_zipkv.c`, `-O3 -ffp-contract=off -Wall -Wextra -Werror -DNDEBUG`, ASan/UBSan, CTest)
```text
[SplitZip-BF16] n=4097 esc=8 ratio=0.7549 memcmp=0
[SplitZip-FP8-E5M2] n=4099 esc=18 ratio=0.7721 memcmp=0
[SplitZip-FP8-E4M3] n=4099 esc=0 ratio=0.8751 memcmp=0
[AdaCode-tight] k=2 base=124 esc=0 ratio=0.6250 memcmp=0
[AdaCode-rand ] k=5 base=70 esc=3569 memcmp=0
[ZipSlab] live=13 compact=12 full=1 borrowed=1 ext_frag=0 cap_gain=1.227x
[ZipKV-Attend] pages=3 tokens=48 d=64 max_abs_err=1.192e-07
ALL XENO ZIPKV SYNERGY TESTS PASS
```

### B. Real-Model BF16 KV Activations (`HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`, CPU)
`30 layers × 3 KV heads × 65 tokens × 64 dim = 1,497,600 B` raw BF16 KV:

| Metric | Value | Status |
|---|---|---|
| SplitZip BF16 compressed bytes / ratio | `1,125,830 B` (`0.751756`, **`24.82%` saved**, `526` escapes) | `memcmp_exact: true` |
| SplitZip BF16 CPU encode / decode | `0.277 GB/s` / `0.443 GB/s` (single-thread C99 scalar) | `[measured]` |
| AdaCode BF16 compressed bytes / ratio | `1,124,855 B` (`0.751105`, **`24.89%` saved**, `60/60` chose `k=4`) | `memcmp_exact: true` |
| ZipSlab KV manager (`180` pages) | `180` compact / `0` full / `0` ext. frag / **`1.25×` capacity gain** | `[measured]` |
| Fused Nibble-12b attention (`layer 0, head 0`) | `max_abs_err_vs_fp32 = 5e-09` | `[measured]` |
| `GatedDeltaNet` CPU smoke (`Hk=2, Hv=4, Dk=64, Dv=64`) | `0.7748 ms/step`, finite | `[measured]` |
| CUDA v1+v2 + Full-Stack v3 on Tesla T4 (`sm_75`, `03b1d9d`) | BF16 v2 `vec8` **`115.688 GB/s`** (`1.62×`), FP8 E5M2 `81.20 GB/s`, 4K d=128 Split-K **`45.36 us`** (**`112.19×`**, `err = 5.588e-09`); E2E `Qwen2.5-0.5B-Instruct` Graph **`105.96 / 89.55 / 76.89 / 311.06 tok/s`** (**`2.901× / 2.278× / 2.525× / 1.035×`** vs FP16 SDPA, `64/64` & `384/384` exact greedy match, `-120.5 to -1,171.6 MB` peak VRAM, `0` box viol.); VH 1-stage `0.725×` B=1 / `0.096×` B=8 (`1.6%–1.83%` prn) | **`verified_t4_sm75`** |

## 4. Honest Gaps Still Open (Hardware-Gated)
- Auto-gate `Vocab-Horizon` off when `pruned < 50%` (currently 1-stage L2 ball prunes `1.6%–1.83%`, adding `+0.52 ms` at `B=1` and `+13.05 ms` at `B=8` vs cuBLAS FP16 `lm_head`), or upgrade to 2-stage hot-coordinate pruning; tune `Holder-KV` cutoff on real skewed KV (`0.0%` pruned at `cutoff=20.0`); verify `GB10 sm_121` using `eval_gb10_receipt.py`.
- Run `configs/xeno_frontier_qwen25_05b.yaml` on GPU with licensed large-scale SFT corpus and pinned external Ed25519 signing key.
- End-to-end `LastKV` / `HKV-L4` / `GatedDeltaNet` quality evaluation (PPL/tok/s) on a real hybrid Qwen3.5 checkpoint on GPU.
