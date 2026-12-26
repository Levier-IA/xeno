# XENO Speed Breakthroughs Report — AVX2 `vpshufb` × Certified B&B ZipKV × DeltaNet Chunk Verify (2026-12-26)

**Status:** `[measured]` on CPU (Linux `x86_64`, 4× vCPU, GCC 13.3, `-ffp-contract=off`) **and** Tesla T4 (`sm_75`, CUDA v1+v2 + GQA bridge + E2E `Qwen2.5-0.5B-Instruct` `tok/s` vs PyTorch `2.14.1+cu130` FP16 SDPA); `GB10 sm_121` remains `unverified_no_gpu`.
**Claims Receipt:** [`docs/data/breakthroughs_2026_12_26.json`](data/breakthroughs_2026_12_26.json) (`sha256`: `27592b7798672a6a6cd6c9ef6056bf069537da8efe4de2d16290a7c2fe9946de`).

## 1. Breakthroughs Shipped
1. **AVX2 `vpshufb` 32-Lane In-Register SplitZip Decode & Zero-Writeback Fused Nibble-12b Attention** ([`core/xeno_zipkv.h`](../core/xeno_zipkv.h)):
   - Broadcasts the 16-byte `code_to_exp[16]` LUT into one YMM register (`_mm256_broadcastsi128_si256`), decodes 32 BF16 exponents per iteration via `_mm256_shuffle_epi8`, and reassembles linear BF16 output bit-exactly (`memcmp == 0` across sizes `0..4097`, NaN payloads, `±Inf`, `±0`, subnormals).
   - Zero-escape rows inside attention bypass intermediate `k_row`/`v_row` buffers entirely using in-register 16-lane `vpshufb` widen-to-FP32 fused K-dot (`xeno_zipkv_dot_nibble12_fast_f32`) and V-axpby (`xeno_zipkv_axpby_nibble12_fast_f32`).
   - 8-element unrolled branch-minimized `xeno_splitzip_bf16_encode` indexed by element `i` (clean under GCC 13 `-O3 -Werror`).
2. **Certified Exact B&B-Pruned Compressed-KV Attention (`HKV-L4 Outward-Rounded INT8 Page Boxes × ZipKV SplitZip-12b`)** ([`core/xeno_zipkv.h`](../core/xeno_zipkv.h), [`xeno_py/xeno_py/zipkv.py`](../xeno_py/xeno_py/zipkv.py)):
   - Attaches sound IEEE-754 outward-rounded per-page INT8 bounding boxes (`k_scale = f32_up(amax/127)`, `k_min = floor`, `k_max = ceil`, `v_max_abs = f32_up(max|V|)`) to SplitZip-12b pages.
   - Evaluates `UB(q, page)` in `double` with AVX2 + conservative rounding slack, sorts pages descending by `UB`, and stops **without decompressing remaining pages** once certified `L_inf` output error satisfies `err_ub <= eps_cert` (with `w_tight` refinement throttled to `(idx & 15u) == 0u` to avoid `O(P^2)` `exp()` spikes).
3. **Read-Only Pass-1 `GatedDeltaNet` + Multi-Token L1-Resident `verify_chunk` + Bit-Exact `DeltaNetStateVault`** ([`core/xeno_deltanet.h`](../core/xeno_deltanet.h), [`xeno_py/xeno_py/deltanet.py`](../xeno_py/xeno_py/deltanet.py)):
   - Refactored `xeno_dn_head_step_f32` to sequential row-major Pass-1 (read-only `S`, 0 writes) + Pass-2 (fused decay + rank-1 + output, 1 write to `S`), eliminating 1 full `S` write pass while preserving hardware stream prefetching.
   - Note: an earlier 32-col strided tiling experiment regressed `18L` CPU latency (`0.1145–0.1302 ms` → `0.1457–0.1499 ms`) due to strided L2 accesses and was discarded after quiet A/B measurement.
   - Added `xeno_deltanet_verify_chunk_f32` (`K` tokens per head inside one OpenMP region, `max_err = 0.0` vs sequential `decode_step`) and AVX2 `xeno_deltanet_state_xor_u32` + `DeltaNetStateVault` (byte-transposed `zlib` XOR-delta checkpoints, `memcmp == 0` rollback).

## 2. Raw Measured CPU Results (`docs/data/breakthroughs_2026_12_26.json`)

### A. SplitZip BF16 Codec (16 MiB skewed LLM-like KV, `ratio = 0.754171`, `esc = 13,994`, `memcmp == 0`)
| Path | Encode (GB/s) | Decode (GB/s) | Speedup vs Scalar |
|---|---:|---:|---:|
| Scalar (`-DXENO_FORCE_SCALAR`) | `0.734` | `1.491` | `1.00×` |
| **AVX2 `vpshufb`** | `0.749` | **`7.495`** | **`5.03×`** (`16.92×` vs PR #105 `0.443 GB/s`) |

### B. Dense BF16 vs Fused Nibble-12b vs Certified B&B-Pruned AVX2 Nibble-12b (clustered KV, `page_size = 16`, `0` box violations)
| Case (`tokens`, `d`, `ratio`) | Dense BF16 (`us`) | Scalar ZipKV (`us`) | AVX2 ZipKV Full (`us`, `err`) | B&B `eps=1e-4` (`us`, pruned, `err`, `vs Dense`) | B&B `eps=1e-3` (`us`, pruned, `err`, `vs Dense`) |
|---|---:|---:|---:|---:|---:|
| `4096, d=64` (`0.7503`) | `214.70` | `1633.21` | `318.88` (`3.73e-08`) | `406.78` (`1.17%`, `7.26e-06`, `0.53×`) | `401.45` (`12.50%`, `5.01e-05`, `0.53×`) |
| `16384, d=64` (`0.7503`) | `882.38` | `6708.62` | `1357.76` (`2.89e-08`, **`4.94×` vs scalar**) | `1742.92` (`0.68%`, `4.64e-06`, `0.51×`) | `1766.28` (`7.42%`, `3.20e-05`, `0.50×`, **`3.80×` vs scalar**) |
| **`4096, d=128` (`0.7502`)** | `397.91` | `3203.27` | `523.35` (`4.28e-08`, **`6.12×` vs scalar**) | **`91.76`** (**`90.62%`**, `2.79e-06`, **`4.34×`**) | **`107.60`** (**`90.62%`**, `2.79e-06`, **`3.70×`**) |

- **Honest boundary:** B&B pruning pays off massively on sharp long-context attention (`4K d=128`: **`90.62%` pages skipped**, **`4.34×` faster than uncompressed dense BF16**, **`34.91×` faster than scalar ZipKV**), and adds box-sort overhead when `q·k` gaps are small (`d=64`, `0.7%–12.5%` pruned) or contexts are tiny (`SmolLM2` 8 pages: `0` pruned).
- **Real `HuggingFaceTB/SmolLM2-135M-Instruct` BF16 KV (`layer 0, head 0`, `128×64`, `8` pages):** `ratio = 0.752136`, `memcmp == 0`, `box_violations = 0`, `full_err = 4.47e-08`, `bnb_1e3_err = 2.98e-08`, `pages_pruned = 0/8`.

### C. `GatedDeltaNet` (`Qwen3.5` `Hk=16, Hv=16, Dk=128, Dv=128, L_conv=4`) & `DeltaNetStateVault`
| `K` | Scalar `seq -> chunk` (`us/tok`, `×`) | AVX2+OMP `seq -> chunk` (`us/tok`, `×`) | `max_err` | `DeltaNetStateVault` ratio (`memcmp == 0`) |
|---:|---:|---:|---:|---:|
| `1` | `294.66 -> 284.63` (`1.035×`) | `334.87 -> 140.65` (`2.381×`) | `0.0` | `0.8140` (`933,577 / 1,146,880 B`) |
| `4` | `292.67 -> 270.67` (`1.081×`) | `270.98 -> 249.36` (`1.087×`) | `0.0` | `0.8431` (`966,991 / 1,146,880 B`) |
| `8` | `258.06 -> 227.97` (`1.132×`) | `204.40 -> 187.37` (`1.091×`) | `0.0` | `0.8569` (`982,772 / 1,146,880 B`) |
| `16` | `265.00 -> 250.77` (`1.057×`) | `196.69 -> 130.68` (`1.505×`) | `0.0` | cumulative `0.8785` |

### D. Real Tesla T4 (`sm_75`) CUDA Validation (`docs/data/t4_breakthrough_receipt_2026_12_26.json`)
- **Hardware:** `Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5` · `PyTorch 2.14.1+cu130` · `git_sha: 6cc4deec00a36f548b16c279b44d7293aee9e943` · `sha256: 38ed45a6242814056b9ae36e13a13597d4dd6ac18702e1d3041bca3022b3f880`.
- **Colab Xeon CPU (`bench_breakthroughs_2026_12_26.py`, Cell 3 PASS):** SplitZip BF16 AVX2 `vpshufb` decode **`4.774 GB/s`** (**`11.7×`** vs scalar; `0.373 GB/s` enc = `0.91×`), fused attention `16K d=64` **`5.32×`** vs scalar, B&B `1e-3` **`4.79×`** vs scalar (`memcmp == 0`).

| Kernel (`core/cuda/xeno_zipkv_cuda.cu` v1 & v2) | Ratio / Size | v1 (`6cc4dee`) | **v2 (`6cc4dee`)** | Invariant |
|---|---:|---:|---:|---|
| `SplitZip BF16` encode (`32 MiB`, `28,237` esc) | `0.754208` | `74.452 GB/s` | — | `memcmp == 0` |
| `SplitZip BF16` decode (`32 MiB`, `28,237` esc) | `0.754208` | `75.108 GB/s` | **`115.436 GB/s`** (`1.54×` vs v1, `24.18×` vs Colab AVX2) | `memcmp == 0` |
| `SplitZip FP8 E5M2` decode (`16 MiB`, `20,834` esc) | — | `89.293 GB/s` | — | `memcmp == 0` |
| `ZipFusion Nibble-12b` (`4096×128`) | — | `4845.13 us` (1-warp, `err = 1.043e-07`) | **`45.45 us`** (Split-K 32, **`106.61×`** vs v1, `err = 5.588e-09`) | `max_abs_err = 5.588e-09` |
| Real `SmolLM2-135M-Instruct` KV on T4 (`512×64`, `32p`, `131,072 B`) | SplitZip `0.751831`, AdaCode `0.751549` | `0/32` pruned | — | `memcmp == 0`, `0` viol., `full_err = 1.49e-08`, `bnb_1e3_err = 2.05e-08` |

#### D.1 GQA Decode Micro-Benchmark vs PyTorch `2.14.1+cu130` FP16 SDPA (`enable_gqa=True`)
| Geometry | `B`, `Hq/Hkv`, `D`, `T`, `splits` | FP16 SDPA (`us`) | ZipKV Split-K (`us`) | Speedup (`×`) | `kv_ratio` | `max_abs_err` |
|---|---|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` | `1, 14/2, 64, 512, 16` | `90.68` | **`50.35`** | **`1.801×`** | `0.7505` | `2.44e-04` |
| `Qwen2.5-0.5B` | `1, 14/2, 64, 4096, 32` | `611.39` | **`234.84`** | **`2.603×`** | `0.7504` | `6.10e-05` |
| `Qwen2.5-0.5B` | `8, 14/2, 64, 2048, 16` | `461.02` | `705.33` | `0.654×` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `1, 32/8, 128, 4096, 32` | `495.46` | `658.15` | `0.753×` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `1, 32/8, 128, 8192, 32` | `495.41` | `1047.77` | `0.473×` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `4, 32/8, 128, 4096, 16` | `702.23` | `1995.61` | `0.352×` | `0.7504` | `6.10e-05` |

#### D.2 Real-Model E2E `Qwen/Qwen2.5-0.5B-Instruct` Autoregressive Decode (`tok/s` & Peak VRAM)
| Config (`B`, `prompt`, `gen`) | SDPA (`tok/s`) | ZipKV (`tok/s`) | Speedup (`×`) | Exact Match | KV Used / Raw FP16 (`ratio`) | Peak VRAM (ZipKV vs SDPA) |
|---|---:|---:|---:|---:|---:|---:|
| `B=1, P=512, +63` | `35.28` | **`36.93`** | **`1.047×`** | **`64/64`** | `5.06 / 6.74 MB` (`0.7512`) | `1123.7 vs 1114.0 MB` (`+9.7 MB`) |
| `B=1, P=1122, +63` | `29.12` | **`35.02`** | **`1.203×`** | **`64/64`** | `10.43 / 13.89 MB` (`0.7512`) | **`1316.0 vs 1448.1 MB`** (`-132.1 MB`) |
| `B=8, P=512, +47` | `282.69` | **`293.72`** | **`1.039×`** | **`384/384`** | `39.37 / 52.41 MB` (`0.7513`) | **`2269.6 vs 2527.7 MB`** (`-258.1 MB`) |

- **Honest boundary:** The current GQA bridge ([`benchmarks/xeno_zipkv_cuda_bridge.cu`](../benchmarks/xeno_zipkv_cuda_bridge.cu)) launches 1 CTA per `Hq` (re-reading the same `Hkv` KV slab `G = Hq/Hkv` times) and uses scalar `uint8_t` loads inside attention, so on `Llama-8B-GQA` and batched `B=8` micro benchmarks it runs `0.352×–0.753×` vs PyTorch Flash/cuDNN FP16 SDPA. A shared-`Hkv` tiled GQA CTA + vectorized loads is the next optimization.
- **Status:** v1, v2, and GQA bridge + E2E `Qwen2.5-0.5B-Instruct` are **`verified_t4_sm75`**; `GB10 sm_121` remains honestly tagged `unverified_no_gpu`.

## 3. Verification Matrix
- **GCC 13.3 `-O3 -mavx2 -mfma -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **GCC 13.3 `-O3 -DXENO_FORCE_SCALAR -ffp-contract=off -Wall -Wextra -Werror`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **ASan + UBSan**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **FTLC 0.4.23 (`-O3 -std=c99 -DNDEBUG -Wall -Wextra -Werror`)**: 6/6 suites PASS (`test_lastkv`, `test_hkv_l4`, `test_deltanet`, `test_zipkv`, `test_ds41_jewels`, `test_loop_engine`).
- **CMake + CTest**: `38/38` PASS (`31.79 s`).
- **Pytest (freshly compiled `.so`, incl. `sys.modules['torch'] = None; import xeno_py`)**: `14/14` PASS (`test_zipkv.py`, `test_deltanet.py`).
