# Qwen4-35B-A3B & DeepSeek-V4.1-Flash — Plan d'Accélération GPU XENO (`sm_75` / `sm_121`)

Date : `2026-12-26` · Licence : `MIT` · Base runtime : **`TensorFold v1.4.10`** (`32e087d24c`, Zig `0.17.0`, fatbins embarqués `sm_80`/`sm_86`/`sm_110`/`sm_120`/`sm_121`, fork `bahira/TensorFold` synchronisé sur `f9c6254e`) · Cibles : **Tesla T4 (`sm_75`)** & **DGX Spark GB10 (`sm_121`)**

> **Statut d'honnêteté :** Les noyaux CUDA XENO v1/v2, Full-Stack v4 (`xeno_cuda_attend_gqa_splitk_vec_f16` + auto-gate `Vocab-Horizon`), [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu) et [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu) sont tous **`verified_t4_sm75`** (**`18/18` PASS**, [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json), `git_sha: 88ae98c`, `sha256: 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432`). Les mesures historiques `Levier-IA/Qwen4-35B-XENO-DGX-Spark` (`448.75 tok/s @ x8`, `40.3 s` boot, `75.45 GB`) ont été capturées sur `TensorFold 1.3.8`. **`GB10 sm_121`** reste explicitement **`unverified_no_gpu`** jusqu'à réception d'un receipt matériel DGX Spark.

---

## 0. Déjà natif dans `TensorFold v1.4.10` (ne pas dupliquer)

Depuis `v1.4.10` (`ashhart/TensorFold`, 152 PRs depuis `v1.4.9`, migration Zig `0.17.0` complète — `src/tensorfold/` Python supprimé, archivé sur `bahira/TensorFold:archive/superspear-pre-v1.4.10` à `28e5c707`), les composants suivants sont **déjà livrés nativement** :

- **Qwen4 CUDA (`sm_120`/`sm_121`)** :
  - `zig/kernels/cuda/qwen4_gdn.cu` (`qwen4_gdn_chain`, `1024` threads/CTA, état registres `s[4][4]`).
  - `zig/kernels/cuda/qwen4_gdn_m1.cuh` (graphe CUDA `M=1` 0-ULP ; receipt RTX 5090 `docs/receipts/qwen4-cuda-m1-graph/perf-receipt.json` : **`+2.964%`**, `84.643 -> 87.152 tok/s`).
  - `zig/kernels/cuda/qwen4_dflash2.cu`, `qwen4_paged_attn.cu`, serving **Qwen4 CUDA UTQ**, `TF_QWEN4_AGG_PREFILL=1` (expérimental, jusqu'à 16 prompts concurrents).
- **DeepSeek-V4.1 CUDA (`sm_121`)** :
  - Binaire natif `tensorfold-dsv41` (`zig build dsv41-serve -Doptimize=ReleaseSafe -Dsm=121`).
  - `zig/kernels/cuda/deepseek_v41/{attn_cuda.cu, attn_split.cuh, kv_glue.cu}` : `c_KV` **FP8 E4M3 + échelles UE8M0 par bloc** + cluster Split-K (`TF_DSV41_ATTN_SPLIT=1|4`), `TF_DSV41_PREPARED_ONLY=1`, prototype host `latent_q2` FWHT-256 (`zig/build/dsv41_latent_q2.zig`).
- **Codec KV sans perte host/wire** :
  - `zig/src/core/kv_compress_lossless/{root,frame,codec,exp_pack,bundle}.zig` : Huffman 12-bit `exp_plane_pack` + `byte_plane_rle` + SHA-256 (**host/wire uniquement — non fusionné dans l'attention CUDA**).
- **Runtime & plateforme** :
  - Prompt-Cache O(1) COW Forks (`#11733`, primitive interne).
  - Hibernation agent `.tfsnap` (`#11720`/`#11756`, scope actuel : runner CPU dense GGUF ; GPU/CUDA prévu en `v1.5.0`).
  - Zero-Lossy CI Gate (`#11693`), librairie format `.tfimage` (`#11745`, non branchée en `1.4.10`), archives `-myelin` opt-in (`zero-Myelin` par défaut).

### Valeur incrémentale XENO au-dessus de `TensorFold v1.4.10`

1. **`XNT1 mode 3 (v7e4)`** (`-33.6%` BF16 lossless, `40.3 s` boot) & **`XNF8` Engram** (`-36.81 GB`, `11.87×` MT NEON) + **`O_TMPFILE`** (`-97.5%` Shmem).
2. **Décodage GPU sans perte fusionné en registres dans l'attention CUDA (`SplitZip-12b` BF16 & `FP8 E5M2`)** : largeur fixe à accès aléatoire côté GPU (vs Huffman host-only de `kv_compress_lossless`), et **`c_KV` BF16 strictement sans perte (`memcmp == 0`, `0.75041×` `c_KV` / `0.77814×` combiné + `G_TILE=8`, `max_abs_err = 0.0`)** (vs quantification lossy FP8 E4M3 de `dsv41/kv_glue.cu`), plus `FP8 E5M2` lossless (`84.372 GB/s` vérifié T4).
3. **Boîtes englobantes sound `576-d` (`PAGE=16`, `0` violations)** & élagage sub-page Higham (`core/xeno_ds41_jewels.h`) pour contextes `128K–1M`.
4. **`DeltaNetStateVault` XOR-delta GPU auto-inverse** (`xeno_cuda_deltanet_state_xor_u32`, `0` diffs vérifié T4) pour diffs compacts `.tfsnap` / COW (`xeno_deltanet_cuda.cu` reste une référence standalone MIT C-ABI / PyTorch et **ne remplace pas** `qwen4_gdn.cu` dans `TensorFold v1.4.10`).
5. **`DS41 Jewels`** (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`).

---

## 1. Matrice de transférabilité vers Qwen4-35B-A3B & DeepSeek-V4.1-Flash (`TensorFold v1.4.10`)

| Primitive / Boost XENO | Qwen4-35B-A3B (`hybrid GatedDeltaNet + GQA + MoE`, `TensorFold v1.4.10`, `sm_121`) | DeepSeek-V4.1-Flash (`MLA c_KV + MoE + Engram + mtp-native`, `sm_121`) | État |
| :--- | :--- | :--- | :--- |
| **`XNT1 mode 3 v7e4` (poids sans perte)** | **Déjà en prod** (receipt historique `1.3.8` : `75.45 GB`, `-33.6%`, `40.3 s` boot, `448.75 tok/s @ x8`, `512K` ctx, `47.4 GiB` KV pool) | **Déjà en prod** (`One-Spark` `75.17 tok/s @ C=4`, `2× Sparks TP=2` `97.55 tok/s @ C=4`) | En prod (repos `Levier-IA/*`) |
| **`XNF8` Engram + `O_TMPFILE`** | N/A (pas d'Engram) | **Déjà en prod** (`-36.81 GB` / `11.87×` MT NEON, `-97.5%` Shmem) | En prod (repos `Levier-IA/*`) |
| **`GatedDeltaNet` `verify_chunk` CUDA** | **Natif dans `v1.4.10`** (`qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`) ; réf XENO standalone **`2.337×–3.667×`** sur T4 (`K=4..16`, `320.4–560.6 GB/s`, `err <= 3.13e-07`) | N/A (pas de couches DeltaNet) | **`verified_t4_sm75`** / `sm_121`: `unverified_no_gpu` ([`xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)) |
| **`DeltaNetStateVault` XOR-delta GPU** | **Fort ROI** (diffs bit-exact auto-inverses `0` diffs T4 pour `.tfsnap` / COW / rollback spéculatif `MTP + DFlash2`) | N/A | **`verified_t4_sm75`** / `sm_121`: `unverified_no_gpu` |
| **Absorbed MLA `c_KV` `SplitZip-12b` + `G_TILE=8` Split-K** | N/A (GQA standard) | **Très fort ROI** (`memcmp == 0`, `0.75041×` `c_KV` / `0.77814×` combiné, `max_abs_err = 0.0`, **`0.9995×–1.0153×`** vs dense BF16 `G_TILE=8`) | **`verified_t4_sm75`** / `sm_121`: `unverified_no_gpu` ([`xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)) |
| **Boîtes englobantes combinées `576-d` (`PAGE=16`)** | — (sur GQA via `xeno_zipkv_cuda_bridge.cu`, `0` violations T4) | **Fort ROI long contexte (`128K–1M`)** (`0` violations T4 ; `0.0%` élagué sur données isotropes) | **`verified_t4_sm75`** / `sm_121`: `unverified_no_gpu` |
| **GQA `SplitZip-12b` + `attend_auto()` (`per-Hq` vec / `shared-Hkv` vec)** | **Fort ROI** sur les couches GQA (`64K–512K`, `−25%` VRAM KV lossless fusionné GPU, **`3.01×–3.41×` `B=1` & `2.75×` `B=8` E2E T4 Graph v4**) | Remplacé par MLA `c_KV` ci-dessus | **`verified_t4_sm75`** / `sm_121`: `unverified_no_gpu` |
| **`CUDAGraph` (`stream_ptr` + `d_cur_seq`)** | **Natif `v1.4.10`** (`M=1` 0-ULP) + noyaux XENO stream-explicites | **Oui** (`append_ckv` + incrément `d_cur_seq` dans un noyau 1-thread race-free + `attend_splitk`) | Vérifié T4 |
| **`DFlash2` / `MTP` exact tree** | **Natif `v1.4.10`** (`qwen4_dflash2.cu`) + réf C99 XENO | **Fort ROI** (`C=1` combiné avec `mtp-native` déjà présent dans le shard) | C99 CPU vérifié ([`core/xeno_dflash_tree.h`](../core/xeno_dflash_tree.h)) ; port CUDA DS4.1 à planifier |
| **`DS41 Jewels` (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`)** | Partiel (`Dinkelbach Dynamic-K` sur MoE/spec) | **Fort ROI** (union d'affinité MoE 384-bit + Dynamic-K causal + pruning sub-page certifié) | C99 CPU vérifié ([`core/xeno_ds41_jewels.h`](../core/xeno_ds41_jewels.h)) ; port CUDA à planifier |
| **`Vocab-Horizon` 1-stage L2-ball (`TILE=64`)** | **Auto-gaté / Exclu par défaut** | **Auto-gaté / Exclu par défaut** | **T4 Receipt `(6)`** : `1.60%–1.63%` élagué (`0.744×` `B=1`, `0.096×` `B=8` vs cuBLAS FP16) |
| **`Holder-KV` cutoff fixe `20.0`** | **Désactivé par défaut** (`cutoff=0` exact) | **Configurable** (ex. `14.0` sur long ctx) | **T4 Receipt `(6)`** : `0.0%` élagué sur données isotropes |
| **`cudaHostRegisterMapped` (zero-copy)** | **INTERDIT (`zero_copy = 0`)** | **INTERDIT (`zero_copy = 0`)** | Contrainte matérielle DGX Spark GB10 |

---

## 2. Architecture des nouveaux noyaux CUDA

### A. Qwen4-35B-A3B — [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)

Référence standalone MIT C-ABI / PyTorch à parité mathématique exacte avec [`core/xeno_deltanet.h`](../core/xeno_deltanet.h) (`Qwen3_5GatedDeltaNet` + `Qwen3_5RMSNorm(1+w)`). *(Dans `TensorFold v1.4.10`, le chemin de production reste `zig/kernels/cuda/qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`.)*

- **`xeno_dn_conv1d_silu_chunk_kernel`** : `grid=((D_conv + 255) / 256, B)`, `block=256`. Chemin rapide registres pour `L_conv <= 8`, fallback générique pour `L_conv > 8`.
- **`xeno_dn_verify_chunk_reg_kernel<DK_FIXED>`** (`DK_FIXED ∈ {64, 128}`, `Dv <= 128`) : `grid=(Hv, B)`, `block=128` (4 warps). Colonne `j` de `S_h[DK_FIXED, Dv]` résidente en registres sur tous les `K` tokens (`1` read + `1` write HBM d'état par chunk, `< 1.2 KiB` SMEM statique).
- **`xeno_dn_verify_chunk_generic_kernel`**, **`xeno_dn_rmsnorm_1pw_kernel`**, **`xeno_dn_state_xor_u32_kernel`**.

### B. DeepSeek-V4.1-Flash — [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)

Optimisé pour le cache **MLA absorbé** (`Hkv = 1`, `c_KV` `d_c = 512` BF16 + `k_pe` `d_rope = 64` BF16) en complément **strictement sans perte (`memcmp == 0`)** du chemin FP8 E4M3 de `TensorFold v1.4.10` (`dsv41/kv_glue.cu`) :

- **`1,152 B → 896 B/token`** (+ escapes rares `< 0.2%`, `5 B/escape`) → **`0.75041×` sur `c_KV`**, **`0.77814×` combiné** (`-256 MB/couche` à `1M` tokens).
- **`xeno_mla_append_ckv_bf16_kernel`** : escapes strictement croissants sans `atomicAdd` global (`__ballot_sync` + `__popc` + prefix-sum partagé 4 warps), boîtes FP32 `576-d` (`PAGE=16`), incrément `d_cur_seq` isolé dans `xeno_mla_inc_cur_seq_kernel<<<1, 1>>>`.
- **`xeno_mla_attend_absorbed_splitk_kernel`** : `G_TILE = 8` partagé (`1` décompression `c_KV` pour `8` têtes `Hq`, `< 3 KiB` SMEM), pruning page-box actif uniquement si toutes les têtes actives du tile respectent le cutoff + `l_run > 0.0f`.
- **`xeno_mla_attend_reduce_kernel`** : combinaison log-sum-exp exacte.

---

## 3. Installation `TensorFold v1.4.10`, compilation & intégration (`sm_75` / `sm_121`)

```bash
# Release Linux ARM64 (DGX Spark GB10 sm_121) — zero-Myelin par défaut
V=1.4.10
PLATFORM=linux-aarch64
curl -fLO https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz
curl -fLO https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz.sha256
sha256sum -c tensorfold-$V-$PLATFORM.tar.gz.sha256
tar -xzf tensorfold-$V-$PLATFORM.tar.gz

# Compilation depuis le fork bahira/TensorFold (Zig 0.17.0 requis)
zig build test-kv-compress-lossless-host
zig build dsv41-serve -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121

# Noyaux CUDA XENO (remplacer ARCH=sm_75 par ARCH=sm_121 sur DGX Spark GB10)
make -C core/cuda ARCH=sm_75 \
  libxeno_deltanet_cuda.so bench_deltanet_cuda \
  libxeno_mla_zipkv_cuda.so bench_mla_zipkv_cuda
```

### Checklist d'intégration TensorFold `v1.4.10` (`sm_121`)
1. **Zéro zero-copy** : `cudaMalloc` borné uniquement (jamais `cudaHostRegisterMapped`).
2. **Capture `CUDAGraph`** : transmettre `stream_ptr` explicite et `d_cur_seq` (device `int32[1]`).
3. **Qwen4-35B-A3B** : conserver `qwen4_gdn.cu` + `qwen4_gdn_m1.cuh` natifs de `v1.4.10` ; évaluer `xeno_cuda_deltanet_state_xor_u32` pour diffs `.tfsnap` / COW et `SplitZip-12b` fusionné sur les couches GQA (`64K–512K`).
4. **DeepSeek-V4.1-Flash** : calibrer le codebook top-15 exposants par couche pour le mode BF16 **strictement sans perte** (`xeno_mla_zipkv_cuda.cu`), activer `d_box_lo/hi` à partir de `T >= 16K`, et garder `holder_cutoff = 0.0` par défaut sur court contexte.
5. **Validation GB10 obligatoire** : archiver un receipt JSON `sm_121` dans `docs/data/` avant de retirer le tag `unverified_no_gpu` pour GB10.

---

## 4. Résultats mesurés sur Tesla T4 (`sm_75`, Receipt `(6)` `88ae98c`, `18/18` PASS)

Archive : [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json) · `sha256: 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432` · `Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5` · `PyTorch 2.14.1+cu130`.

### A. Qwen4-35B-A3B `GatedDeltaNet` (`B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4, D_conv=8192`)
| `K` | Seq (`us`) | Fused (`us`) | Speedup (`×`) | Eff. Seq State BW (`GB/s`) | `max_abs_err_out` | `max_abs_err_state` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `30.597` | `30.597` | `1.0000×` | `137.082` | `2.086e-07` | `7.451e-09` |
| `4` | `122.348` | `52.359` | **`2.3367×`** | `320.426` | `2.533e-07` | `1.211e-08` |
| `8` | `245.309` | `81.985` | **`2.9921×`** | `409.277` | `3.129e-07` | `8.382e-09` |
| `16` | `438.952` | `119.719` | **`3.6665×`** | `560.553` | `2.384e-07` | `7.451e-09` |

*(`state_xor_rc = 0`, `state_xor_diffs = 0`.)*

### B. DeepSeek-V4.1 Absorbed MLA `c_KV` SplitZip-12b (`d_c=512, d_rope=64, G_TILE=8`)
| `Hq`, `T`, `splits` | `c_KV` / Comb. Ratio | `memcmp_zero` / `ovf` / `box_v` | Dense BF16 (`us`) | XENO Exact (`us`, `×`, `err`) | XENO B&B `14.0` (`us`, prn, `err`) |
|---|---|---|---:|---:|---:|
| `32, 4096, 32` | `0.75041 / 0.77814` | `true / false / 0` | `1568.082` | `1568.834` (`0.9995×`, **`0.0`**) | `1568.098` (`0.0%`, **`0.0`**) |
| `32, 16384, 64` | `0.75041 / 0.77814` | `true / false / 0` | `13016.437` | **`12879.462`** (**`1.0106×`**, **`0.0`**) | `13156.347` (`0.0%`, **`0.0`**) |
| `128, 4096, 32` | `0.75042 / 0.77815` | `true / false / 0` | `12820.785` | **`12626.968`** (**`1.0153×`**, **`0.0`**) | `12993.725` (`0.0%`, **`0.0`**) |

### C. Full-Stack T4 v4 `Qwen2.5-0.5B-Instruct` (`auto_gqa_vec` + `auto_gated_vh` + `CUDAGraph`)
| Config (`B`, `P`, `gen`) | SDPA (`tok/s`) | **Graph v4 (`tok/s`, `×`, match)** | KV Ratio | Peak VRAM (Graph vs SDPA) |
|---|---:|---:|---:|---:|
| `B=1, P=512, +63` | `36.38` | **`124.17`** (**`3.413×`**, `64/64`) | `0.7512` | **`992.5 vs 1114.0 MB`** (`-121.5 MB`) |
| `B=1, P=2048, +63` | `37.11` | **`113.67`** (**`3.063×`**, `64/64`) | `0.7512` | **`1040.2 vs 1596.8 MB`** (`-556.6 MB`) |
| `B=1, P=4096, +63` | `33.89` | **`101.92`** (**`3.008×`**, `64/64`) | `0.7512` | **`1106.8 vs 2250.1 MB`** (`-1143.3 MB`) |
| `B=8, P=512, +47` | `286.00` | **`785.07`** (**`2.745×`**, `384/384`) | `0.7512` | **`1115.8 vs 2294.8 MB`** (`-1179.0 MB`) |

*(Réplication Receipt `(5)` sur `66fa360`, `sha256: 54bb7dafd67de7e8f19f9380d49fc0558a904aa94a673193ff888127a22af56d` : **`123.26 / 112.25 / 101.08 / 772.31 tok/s`** (`3.988× / 3.070× / 2.733× / 2.559×`). Micro `per_hq_vec` bat `shared` sur les 7 géométries, jusqu'à **`3.460×`** sur `Qwen2.5-0.5B 4K` et **`1.096×`** sur `Llama-8B-GQA 4K`.)*

### D. Statut global
| Composant | T4 (`sm_75`) | DGX Spark GB10 (`sm_121`) |
| :--- | :--- | :--- |
| `bahira/TensorFold` | Sync `v1.4.10` (`f9c6254e`) | Prêt à compiler (`Zig 0.17.0`) |
| `xeno_zipkv_cuda.cu` + bridge v4 | **`verified_t4_sm75`** (`88ae98c`) | **`unverified_no_gpu`** |
| `xeno_deltanet_cuda.cu` | **`verified_t4_sm75`** (`88ae98c`) | **`unverified_no_gpu`** |
| `xeno_mla_zipkv_cuda.cu` | **`verified_t4_sm75`** (`88ae98c`) | **`unverified_no_gpu`** |
| `tests/test_mla_zipkv_ref.py` | **CPU vérifié (`pytest`)** | N/A |

---

## 5. Mode MAX-SPEED (SuperSpear exact + opt-in bounded-lossy)

Séparation stricte : les chemins sans perte (`SplitZip-12b`, `xeno_deltanet_cuda.cu`, `xeno_mla_zipkv_cuda.cu`) restent **100 % inchangés par défaut**. [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) + [`core/cuda/xeno_maxspeed_cuda.cu`](../core/cuda/xeno_maxspeed_cuda.cu) ajoutent un mode **opt-in MAX-SPEED** :

### A. Gains SuperSpear **100 % sans perte**
- **`xeno_spear_draft_next_k(accept_ema, entropy, k_min, k_max)`** : ajuste `K ∈ [1..16]` devant `verify_chunk` / `MTP+DFlash2` (`+9.14%` vs `K` fixe mesuré dans `bahira/superspear`).
- **`xeno_spear_kv_tier_score(attn, recency)`** : `attn * exp(sqrt(|recency|))` pour placement **HBM ↔ RAM ↔ SSD** sans perte (lossy uniquement si éviction top-M opt-in).
- **`xeno_cuda_learned_cdf_lookup_u32`** : lookup CDF exact borné (`0` mismatch garanti vs binary search) pour tables triées DRAM/GPU (`d_esc_pos`, `.xnt`).

### B. Noyaux GPU **opt-in bounded-lossy** (**`verified_t4_sm75`**, Receipt `(7)` `367c188`, `22/22` PASS · `gb10_sm121`: `unverified_no_gpu`)
- **`xeno_cuda_q4_spear_gemv_f16`** & **`xeno_cuda_q4_spear_swiglu_gemv_f16`** : poids cubiques non linéaires SuperSpear **sans LUT** (`4.25 bits/w`, `G=64`, `c1=c3=0.5`, `3.76×` moins de BP vs FP16), `SwiGLU` fusionné en 1 kernel.
- **`xeno_cuda_mla_q4_spear_append` / `attend_splitk_f32`** : `c_KV` DeepSeek-V4.1 compressé à **`272 B/tok`** (`0.2656×` vs `1,024 B` BF16 ; combiné `c_KV+k_pe` **`400 B/tok` = `0.3472×`**), `G_TILE=8` partagé + support `d_active_tokens` pour éviction opt-in SPEAR.
- **`xeno_cuda_deltanet_verify_chunk_bf16state`** : état récurrent `S_h` stocké en `BF16` (`2.0 → 1.0 MiB/couche`, `2×` moins de trafic HBM), calcul interne en registres `FP32`.
- **Règle de dispatch batch mesurée** : activer **W4A16** pour **`B ∈ {1, 2}`** (`152.14 tok/s`, **`4.225×`** vs SDPA) et basculer sur **v4 lossless cuBLAS** pour **`B >= 4`** (`785.07 tok/s`, **`2.745×`** vs `495.29 tok/s` W4A16 à `B=8`).

| Workload (`Tesla T4 sm_75`, Receipt `(7)` `367c188`) | Baseline (`us`) | MAX-SPEED (`us`) | Speedup (`×`) | Qualité / Ratio |
|---|---:|---:|---:|---|
| `Q4-SPEAR GEMV 4K×4K, B=1` | `617.335` | **`198.930`** | **`3.103×`** (`168.7 GB/s`) | `cos = 0.995754` |
| `Q4-SPEAR GEMV 4K×4K, B=8` | `910.426` | `1155.072` | `0.788×` *(cuBLAS à `B>=4`)* | `cos = 0.995643` |
| `Fused Q4 SwiGLU 4864×896, B=1` | `252.186` | **`88.065`** | **`2.864×`** (`198.0 GB/s`) | `cos = 0.991077` |
| `MLA Q4 c_KV (Hq=32, T=4K)` | `1894.675` (Q4 full) | **`1004.192`** (`evict50`) | **`1.887×`** | `0.2656× / 0.3472×`, `cos = 0.996549` |
| `MLA Q4 c_KV (Hq=32, T=16K)` | `12843.021` (Q4 full) | **`6435.292`** (`evict50`) | **`1.996×`** | `0.2656× / 0.3472×`, `cos = 0.998018` |
| `MLA Q4 c_KV (Hq=128, T=4K)` | `12751.708` (Q4 full) | **`6389.329`** (`evict50`) | **`1.996×`** | `0.2656× / 0.3472×`, `cos = 0.996969` |
| `DeltaNet BF16-state K=1/4/8/16` | `21.3 / 35.7 / 55.9 / 99.9` (FP32 fused) | **`14.0 / 21.7 / 32.2 / 54.1`** | **`1.53×–1.85×`** (`6.35×` vs seq `K=16`) | `1.0 MiB`, `cos = 0.999988–0.999991` |
| **`Learned CDF u32 (262K keys)`** | `33.449` (`bsearch`) | **`10.587`** | **`3.160×`** | **`0` mismatches (100 % exact)** |

| E2E `Qwen2.5-0.5B-Instruct` MAX-SPEED Graph (`weight_ratio=0.2656`) | SDPA (`tok/s`) | **MAX-SPEED (`tok/s`, `×`)** | `logit_cos` (step 0) | Greedy Agree | VRAM Saved |
|---|---:|---:|---:|---:|---:|
| `B=1, P=512, +63` | `36.01` | **`152.14`** (**`4.225×`**) | `0.968193` | **`100.0%`** | `-120.3 MB` |
| `B=1, P=2048, +63` | `37.67` | **`137.99`** (**`3.663×`**) | `0.969439` | **`100.0%`** | `-566.2 MB` |
| `B=1, P=4096, +63` | `29.31` | **`120.36`** (**`4.107×`**) | `0.976275` | **`100.0%`** | `-1,153.1 MB` |
| `B=8, P=512, +47` | `285.80` | `495.29` (`1.733×` vs `785.07` v4) | `0.968684` | **`100.0%`** | `-1,157.4 MB` |

### C. Profil **ULTRA-SPEED v1 (`verified_t4_sm75`) & v2 Turbo (`unverified_no_gpu`)**
Séparé des chemins sans perte et de `bench_t4_maxspeed_e2e.py` :
- **Receipt `(8)` (`f7487a6`, `26/26` PASS, `sha256: 14c8407175b4a125b139fcfef64942591bfcfb85dac078903cf1016e8d386515`) — ULTRA-SPEED v1 `verified_t4_sm75`** :
  - `ultra_q4_full` E2E `Qwen2.5-0.5B` (`B=1`, `CUDAGraph`) : **`188.29 / 165.73 / 145.22 tok/s`** (**`5.226× / 4.487× / 3.779×`** vs FP16 SDPA, **`100.0%` greedy agree**, `-923.2 MB` à `4K`).
  - `ultra_q4_win576` (`sink=64, recent=512`) : **`187.31 / 184.44 / 186.66 tok/s`** (`5.199× / 4.994× / 4.857×`).
  - `Q2-SPEAR 4K×4K B=1` : `368.736 -> 86.933 us` (**`4.242×`**, **`385.98 GB/s`** eff. FP16, `cos=0.942438`).
  - `RMSNorm+Q4 QKV` : **`2.652×`** (`Qwen2.5`, `cos=0.995947`) / **`2.465×`** (`Llama-8B`, `cos=0.995609`).
  - `GQA Q4 KV` (`0.265625×`) `win576` : `D=64` **`3.415×`** (`cos=0.993599`) / `D=128` **`4.484×`** (`cos=0.996429`).
  - Limite honnête v1 : `lm_head` recalculait `RMSNorm(x)` dans `37,984` blocs (`2.066 ms` Q4 / `1.778 ms` Q2 = `~39%` du token) ; `ultra_q2_ceiling` (`195.47 tok/s`) dégrade la qualité sans calibration (`logit_cos = -0.075..+0.149`, `greedy_agree = 1.56%`).
- **ULTRA-SPEED v2 Turbo (`ultra_v2_t4_sm75: unverified_no_gpu`, `gb10_sm121: unverified_no_gpu`)** :
  - **LUT `__shfl_sync` 1 cycle** en registres de warp + échelles factorisées + `uint4` (`8` FP16/load) + **0 SMEM / 0 `__syncthreads()`** sur les 6 fast paths `B=1` (`xeno_{q4,q2}_spear_{gemv,qkv,swiglu}_b1_kernel`).
  - **`xeno_cuda_rmsnorm_f16`** (1 seul `RMSNorm` avant `lm_head`, mesure `b1_q4_us` ajoutée en section `5b`), **`xeno_cuda_rope_qk_f16`** (RoPE in-place sans PyTorch), **`xeno_cuda_{q4,q2}_spear_gemv_res_f16`** (residual-add fusionné).
  - **4 profils E2E** dans [`benchmarks/bench_t4_ultraspeed_e2e.py`](../benchmarks/bench_t4_ultraspeed_e2e.py) : `ultra_q4_full`, `ultra_q4_win576`, **`ultra_mix_q4attn_q2mlp`** (`4/2/4`), `ultra_q2_ceiling` (`model_fp16_resident: true` documenté).

```bash
# Build & bench standalone (ARCH=sm_75 sur T4 ou ARCH=sm_121 sur DGX Spark GB10)
make -C core/cuda ARCH=sm_75 libxeno_maxspeed_cuda.so bench_maxspeed_cuda
./core/cuda/bench_maxspeed_cuda | tee /tmp/t4_maxspeed_cuda.json
python3 benchmarks/bench_t4_maxspeed_e2e.py
python3 benchmarks/bench_t4_ultraspeed_e2e.py
```

*Statut : MAX-SPEED + ULTRA-SPEED v1 **`verified_t4_sm75`** (`f7487a6`, `26/26` PASS, `sha256: 14c8407175b4a125b139fcfef64942591bfcfb85dac078903cf1016e8d386515`) ; ULTRA-SPEED v2 Turbo **`ultra_v2_t4_sm75: unverified_no_gpu`** ; **`gb10_sm121: unverified_no_gpu`**.*
