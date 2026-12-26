# Qwen4-35B-A3B & DeepSeek-V4.1-Flash — Plan d'Accélération GPU XENO (`sm_75` / `sm_121`)

Date : `2026-12-26` · Licence : `MIT` · Base runtime : **`TensorFold v1.4.10`** (`32e087d24c`, Zig `0.17.0`, fatbins embarqués `sm_80`/`sm_86`/`sm_110`/`sm_120`/`sm_121`, fork `bahira/TensorFold` synchronisé sur `f9c6254e`) · Cibles : **Tesla T4 (`sm_75`)** & **DGX Spark GB10 (`sm_121`)**

> **Statut d'honnêteté :** Les noyaux CUDA XENO v1/v2 + Full-Stack v3 (`xeno_zipkv_cuda.cu`, `xeno_zipkv_cuda_bridge.cu`) sont **`verified_t4_sm75`** ([`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json), `git_sha: 03b1d9d`). Les mesures historiques `Levier-IA/Qwen4-35B-XENO-DGX-Spark` (`448.75 tok/s @ x8`, `40.3 s` boot, `75.45 GB`) ont été capturées sur `TensorFold 1.3.8`. Les **deux nouveaux noyaux CUDA** ([`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu) et [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)) ainsi que le dispatch v4 (`xeno_cuda_attend_gqa_splitk_vec_f16`) ont été écrits sur une VM CPU-only et restent explicitement **`unverified_no_gpu`** jusqu'à réception d'un receipt matériel T4 (`Cell 4c` du Colab) ou GB10 (`sm_121`).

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
2. **Décodage GPU sans perte fusionné en registres dans l'attention CUDA (`SplitZip-12b` BF16 & `FP8 E5M2`)** : largeur fixe à accès aléatoire côté GPU (vs Huffman host-only de `kv_compress_lossless`), et **`c_KV` BF16 strictement sans perte (`memcmp == 0`, `0.75×` `c_KV` / `0.778×` combiné + `G_TILE=8`)** (vs quantification lossy FP8 E4M3 de `dsv41/kv_glue.cu`), plus `FP8 E5M2` lossless (`81.20 GB/s` vérifié T4).
3. **Boîtes englobantes sound `576-d` (`PAGE=16`, `0` violations)** & élagage sub-page Higham (`core/xeno_ds41_jewels.h`) pour contextes `128K–1M`.
4. **`DeltaNetStateVault` XOR-delta GPU auto-inverse** (`xeno_cuda_deltanet_state_xor_u32`) pour diffs compacts `.tfsnap` / COW (`xeno_deltanet_cuda.cu` reste une référence standalone MIT C-ABI / PyTorch et **ne remplace pas** `qwen4_gdn.cu` dans `TensorFold v1.4.10`).
5. **`DS41 Jewels`** (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`).

---

## 1. Matrice de transférabilité vers Qwen4-35B-A3B & DeepSeek-V4.1-Flash (`TensorFold v1.4.10`)

| Primitive / Boost XENO | Qwen4-35B-A3B (`hybrid GatedDeltaNet + GQA + MoE`, `TensorFold v1.4.10`, `sm_121`) | DeepSeek-V4.1-Flash (`MLA c_KV + MoE + Engram + mtp-native`, `sm_121`) | État |
| :--- | :--- | :--- | :--- |
| **`XNT1 mode 3 v7e4` (poids sans perte)** | **Déjà en prod** (receipt historique `1.3.8` : `75.45 GB`, `-33.6%`, `40.3 s` boot, `448.75 tok/s @ x8`, `512K` ctx, `47.4 GiB` KV pool) | **Déjà en prod** (`One-Spark` `75.17 tok/s @ C=4`, `2× Sparks TP=2` `97.55 tok/s @ C=4`) | En prod (repos `Levier-IA/*`) |
| **`XNF8` Engram + `O_TMPFILE`** | N/A (pas d'Engram) | **Déjà en prod** (`-36.81 GB` / `11.87×` MT NEON, `-97.5%` Shmem) | En prod (repos `Levier-IA/*`) |
| **`GatedDeltaNet` `verify_chunk` CUDA** | **Natif dans `v1.4.10`** (`qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`) ; XENO fournit une référence standalone MIT C-ABI / PyTorch (`1` read + `1` write HBM sur `K` tokens) | N/A (pas de couches DeltaNet) | Natif `v1.4.10` / ref XENO **`unverified_no_gpu`** ([`xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)) |
| **`DeltaNetStateVault` XOR-delta GPU** | **Fort ROI** (diffs bit-exact auto-inverses pour `.tfsnap` / COW / rollback spéculatif `MTP + DFlash2`) | N/A | **`unverified_no_gpu`** (`xeno_cuda_deltanet_state_xor_u32`) |
| **Absorbed MLA `c_KV` `SplitZip-12b` + `G_TILE=8` Split-K** | N/A (GQA standard) | **Très fort ROI** (`BF16 memcmp == 0`, `0.75×` `c_KV` / `0.778×` combiné, `1` lecture partagée entre `8` têtes `Hq`) — complément sans perte au chemin FP8 E4M3 de `dsv41/kv_glue.cu` | CPU vérifié (`test_mla_zipkv_ref.py`), CUDA **`unverified_no_gpu`** ([`xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)) |
| **Boîtes englobantes combinées `576-d` (`PAGE=16`)** | — (sur GQA via `xeno_zipkv_cuda_bridge.cu`, `0` violations T4) | **Fort ROI long contexte (`128K–1M`)** (couvre `c_KV[512] || k_pe[64]`, élague uniquement si toutes les têtes actives du tile respectent le cutoff + `l_run > 0`) | CPU vérifié (`0` violations), CUDA **`unverified_no_gpu`** |
| **GQA `SplitZip-12b` + `attend_auto()` (`per-Hq` vec / `shared-Hkv` vec)** | **Fort ROI** sur les couches GQA (`64K–512K`, `−25%` VRAM KV lossless fusionné GPU, **jusqu'à `2.90×` `B=1` E2E T4 Graph** sur `Qwen2.5-0.5B`) | Remplacé par MLA `c_KV` ci-dessus | v3 **`verified_t4_sm75`**, v4 `per_hq_vec` **`unverified_no_gpu`** |
| **`CUDAGraph` (`stream_ptr` + `d_cur_seq`)** | **Natif `v1.4.10`** (`M=1` 0-ULP) + noyaux XENO stream-explicites | **Oui** (`append_ckv` + incrément `d_cur_seq` dans un noyau 1-thread race-free + `attend_splitk`) | Architecture appliquée à tous les nouveaux noyaux |
| **`DFlash2` / `MTP` exact tree** | **Natif `v1.4.10`** (`qwen4_dflash2.cu`) + réf C99 XENO | **Fort ROI** (`C=1` combiné avec `mtp-native` déjà présent dans le shard) | C99 CPU vérifié ([`core/xeno_dflash_tree.h`](../core/xeno_dflash_tree.h)) ; port CUDA DS4.1 à planifier |
| **`DS41 Jewels` (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`)** | Partiel (`Dinkelbach Dynamic-K` sur MoE/spec) | **Fort ROI** (union d'affinité MoE 384-bit + Dynamic-K causal + pruning sub-page certifié) | C99 CPU vérifié ([`core/xeno_ds41_jewels.h`](../core/xeno_ds41_jewels.h)) ; port CUDA à planifier |
| **`Vocab-Horizon` 1-stage L2-ball (`TILE=64`)** | **Auto-gaté / Exclu par défaut** | **Auto-gaté / Exclu par défaut** | **T4 Receipt `(4)`** : seulement `1.6%–1.83%` élagué (`0.725×` `B=1`, `0.096×` `B=8` vs cuBLAS FP16) |
| **`Holder-KV` cutoff fixe `20.0`** | **Désactivé par défaut** (`cutoff=0` exact) | **Configurable** (ex. `14.0` sur long ctx) | **T4 Receipt `(4)`** : `0.0%` élagué à `512–4096` tokens |
| **`cudaHostRegisterMapped` (zero-copy)** | **INTERDIT (`zero_copy = 0`)** | **INTERDIT (`zero_copy = 0`)** | Contrainte matérielle DGX Spark GB10 |

---

## 2. Architecture des nouveaux noyaux CUDA

### A. Qwen4-35B-A3B — [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)

Référence standalone MIT C-ABI / PyTorch à parité mathématique exacte avec [`core/xeno_deltanet.h`](../core/xeno_deltanet.h) (`Qwen3_5GatedDeltaNet` + `Qwen3_5RMSNorm(1+w)`). *(Dans `TensorFold v1.4.10`, le chemin de production reste `zig/kernels/cuda/qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`.)*

- **`xeno_dn_conv1d_silu_chunk_kernel`** : `grid=((D_conv + 255) / 256, B)`, `block=256`. Chemin rapide registres pour `L_conv <= 8` (1 read + 1 write `conv_state` sur `K` tokens), fallback générique pour `L_conv > 8`.
- **`xeno_dn_verify_chunk_reg_kernel<DK_FIXED>`** (`DK_FIXED ∈ {64, 128}`, `Dv <= 128`) : `grid=(Hv, B)`, `block=128` (4 warps).
  - Chaque thread `j` charge la colonne `j` de `S_h[DK_FIXED, Dv]` **une seule fois** dans `float s_col[DK_FIXED]`.
  - Sur tous les `K` tokens spéculatifs/MTP : normalisation L2 (`eps=1e-6`), `q *= 1/sqrt(Dk)`, `beta = sigmoid(b)`, `decay = exp(-exp(A_log) * softplus(a + dt_bias))`, Pass 1 (`kv_mem = S^T k`) + Pass 2 (`S = decay * S + k delta^T`, `o_raw = S^T q`) **100% en registres** (`K×` moins de trafic HBM d'état), puis `RMSNormGated` (`norm(o_raw) * norm_w * silu(z)`).
  - Mémoire partagée statique : **`< 1.2 KiB`** (sûr sur `sm_75` 48 KiB et `sm_121`).
- **`xeno_dn_verify_chunk_generic_kernel`** : fallback pour `(Dk, Dv)` arbitraires dans `48 KiB` SMEM.
- **`xeno_dn_rmsnorm_1pw_kernel`** : `norm(x) * (1.0f + w)` (`grid=(rows)`, `block=256`).
- **`xeno_dn_state_xor_u32_kernel`** : XOR-delta GPU auto-inverse pour `DeltaNetStateVault` (et diffs compacts `.tfsnap` / COW).

**ABI C (`extern "C"`, zéro `cudaMalloc` interne, `stream_ptr` explicite) :**

```c
int xeno_cuda_deltanet_rmsnorm_1pw_f32(
    const float *d_x, const float *d_weight,
    uint32_t rows, uint32_t d, float eps,
    float *d_out, void *stream_ptr);

int xeno_cuda_deltanet_verify_chunk_f32(
    const float *d_mixed_qkv, float *d_conv_state, const float *d_conv_w,
    const float *d_a_in, const float *d_b_in,
    const float *d_A_log, const float *d_dt_bias,
    const float *d_z_in, const float *d_norm_w, float norm_eps,
    float *d_rec_state, float *d_out, float *d_qkv_act_ws,
    uint32_t B, uint32_t K, uint32_t Hk, uint32_t Hv,
    uint32_t Dk, uint32_t Dv, uint32_t L_conv, void *stream_ptr);

int xeno_cuda_deltanet_state_xor_u32(
    const uint32_t *d_base, const uint32_t *d_cur,
    uint32_t *d_out, size_t n, void *stream_ptr);
```

Empreinte Qwen4-35B-A3B testée dans le harnais (`B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4, D_conv=8192`) :
- `rec_state` : `32 × 128 × 128 × 4 B = 2.00 MiB/couche` (`K=8` séquentiel lit+écrit `32 MiB/couche` vs **`4 MiB/couche` fusionné**, soit **`8×`** moins de trafic HBM d'état).

---

### B. DeepSeek-V4.1-Flash — [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)

Optimisé pour le cache **MLA absorbé** (`Hkv = 1`, `c_KV` `d_c = 512` BF16 + `k_pe` `d_rope = 64` BF16) en complément **strictement sans perte (`memcmp == 0`)** du chemin FP8 E4M3 de `TensorFold v1.4.10` (`dsv41/kv_glue.cu`) :

- **Empreinte par token** :
  - Brut BF16 : `512 × 2 B + 64 × 2 B = 1,152 B/token`.
  - XENO SplitZip-12b : `256 B (codes 4-bit) + 512 B (sign+mantissa) + 128 B (k_pe brut) = 896 B/token` (+ escapes rares `< 0.2%`, `5 B/escape`) → **`~0.75×` sur `c_KV`**, **`~0.778×` combiné** (**`-22.2%` mémoire KV sans perte, `memcmp == 0`**).
  - *Exemple `1M` tokens / couche (1 batch)* : `1.152 GB → 0.896 GB` (`-256 MB/couche`).
- **`xeno_mla_append_ckv_bf16_kernel`** : `grid=(B)`, `block=128` (4 warps).
  - Écrit `codes` (`256 B/tok`), `sm` (`512 B/tok`) et `k_pe` (`128 B/tok`).
  - Émet les escapes rares `c == 15` en **ordre strictement croissant** sans aucun `atomicAdd` global (`__ballot_sync` + `__popc` + prefix-sum partagé 4 warps).
  - Maintient optionnellement les boîtes FP32 combinées `576-d` (`[0..511]=c_KV`, `[512..575]=k_pe`) par page (`PAGE=16`).
  - Incrément de `d_cur_seq` isolé dans **`xeno_mla_inc_cur_seq_kernel<<<1, 1>>>`** (zéro race condition si `B > 1`, compatible `CUDAGraph`).
- **`xeno_mla_attend_absorbed_splitk_kernel`** : `grid=(num_splits, (Hq + 7) / 8, B)`, `block=128` (4 warps).
  - **Shared-Latent `G_TILE = 8`** : charge `uint16_t` (`codes`, 2 B) + `uint32_t` (`sm`, 4 B) et décompresse `c_KV[t]` **1 fois pour 8 têtes de requête**.
  - Chaque thread détient `4` dimensions (`d0 = tid * 4`), `qn[8][4]` et `o_acc[8][4]` en registres (`64` registres), `s_qpe[8][64]` (`2 KiB` SMEM). Total SMEM **`< 3 KiB`**.
  - Élagage page-box optionnel (`holder_cutoff > 0.0f`) : ne saute une page complète (`16` tokens) que si **toutes** les têtes actives du tile vérifient `ub_g + slack < m_run[g] - holder_cutoff` et `l_run[g] > 0.0f`.
- **`xeno_mla_attend_reduce_kernel`** : combinaison log-sum-exp exacte entre splits.

**ABI C (`extern "C"`, zéro `cudaMalloc` interne, `stream_ptr` explicite) :**

```c
int xeno_cuda_mla_append_ckv_bf16(
    const uint16_t *d_in_ckv, const uint16_t *d_in_kpe,
    uint32_t n_new, int32_t *d_cur_seq, uint32_t t_start_val, int update_cur_seq,
    uint32_t max_seq, const uint8_t *d_exp_to_code,
    uint8_t *d_codes, uint8_t *d_sm, uint16_t *d_kpe_cache,
    uint32_t *d_esc_pos, uint8_t *d_esc_exp, uint32_t *d_esc_cnt,
    uint32_t *d_esc_overflow, uint32_t esc_cap,
    float *d_box_lo, float *d_box_hi, uint32_t B, void *stream_ptr);

int xeno_cuda_mla_decode_ckv_bf16(
    const uint8_t *d_codes, const uint8_t *d_sm,
    const uint32_t *d_esc_pos, const uint8_t *d_esc_exp, const uint32_t *d_esc_cnt,
    uint32_t esc_cap, const uint8_t *d_c2e,
    uint32_t B, uint32_t max_seq, uint32_t n_tokens,
    uint16_t *d_out_ckv, void *stream_ptr);

int xeno_cuda_mla_attend_splitk_f32(
    const float *d_q_nope, const float *d_q_pe,
    const uint8_t *d_codes, const uint8_t *d_sm, const uint16_t *d_kpe_cache,
    const uint32_t *d_esc_pos, const uint8_t *d_esc_exp, const uint32_t *d_esc_cnt,
    uint32_t esc_cap, const uint8_t *d_c2e,
    const float *d_box_lo, const float *d_box_hi, uint32_t *d_pages_pruned,
    const int32_t *d_cur_seq, uint32_t seq_len_val, uint32_t max_seq,
    uint32_t B, uint32_t Hq, uint32_t num_splits,
    float scale, float holder_cutoff,
    float *d_part_o, float *d_part_m, float *d_part_l,
    float *d_out, void *stream_ptr);
```

---

## 3. Installation `TensorFold v1.4.10`, compilation & intégration (`sm_75` / `sm_121`)

### `TensorFold v1.4.10` (zero-Myelin par défaut, fork `bahira/TensorFold` synchronisé sur `v1.4.10`)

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
```

*(Note : l'édition opt-in `-myelin` se sélectionne uniquement via `install.sh --with-myelin` ou l'archive `-myelin.tar.gz`.)*

### Compilation standalone & bibliothèques partagées XENO CUDA

```bash
# Tesla T4 (sm_75) — remplacer ARCH=sm_121 sur DGX Spark GB10
make -C core/cuda ARCH=sm_75 \
  libxeno_deltanet_cuda.so bench_deltanet_cuda \
  libxeno_mla_zipkv_cuda.so bench_mla_zipkv_cuda

# Ou directement via nvcc :
nvcc -O3 -std=c++17 -arch=sm_75 -DXENO_DN_CUDA_MAIN -Icore \
  core/cuda/xeno_deltanet_cuda.cu -o /tmp/bench_deltanet_t4
/tmp/bench_deltanet_t4 | tee /tmp/t4_deltanet_cuda.json

nvcc -O3 -std=c++17 -arch=sm_75 -DXENO_MLA_CUDA_MAIN -Icore/cuda \
  core/cuda/xeno_mla_zipkv_cuda.cu -o /tmp/bench_mla_zipkv_t4
/tmp/bench_mla_zipkv_t4 | tee /tmp/t4_mla_zipkv_cuda.json
```

### Checklist d'intégration TensorFold `v1.4.10` (`sm_121`)

1. **Zéro zero-copy** : allouer `d_codes`, `d_sm`, `d_kpe_cache`, `d_esc_*`, `d_box_*`, `d_qkv_act_ws`, `d_part_*` via `cudaMalloc` borné uniquement.
2. **Capture `CUDAGraph`** : toujours transmettre `stream_ptr` explicite et `d_cur_seq` (device `int32[1]`).
3. **Qwen4-35B-A3B** : conserver `qwen4_gdn.cu` + `qwen4_gdn_m1.cuh` natifs de `v1.4.10` ; évaluer `xeno_cuda_deltanet_state_xor_u32` pour diffs compacts `.tfsnap` / COW et `SplitZip-12b` fusionné sur les couches GQA (`64K–512K`).
4. **DeepSeek-V4.1-Flash** : calibrer le codebook top-15 exposants par couche pour le mode BF16 **strictement sans perte** (`xeno_mla_zipkv_cuda.cu`), activer `d_box_lo/hi` à partir de `T >= 16K`, et garder `holder_cutoff = 0.0` (exact) par défaut sur court contexte.
5. **Validation obligatoire avant prod** : archiver un receipt JSON GB10 (`sm_121`) dans `docs/data/` avant de retirer le tag `unverified_no_gpu`.

---

## 4. Résultats & Statut de Vérification

| Composant | Preuve actuelle | Statut |
| :--- | :--- | :--- |
| `bahira/TensorFold` | Synchronisé sans force-push sur `ashhart/TensorFold v1.4.10` (`32e087d24c`, merge `f9c6254e`, diff arbre = `0 B`, ancien HEAD archivé `archive/superspear-pre-v1.4.10`) | **Synchronisé (`v1.4.10`)** |
| `xeno_zipkv_cuda.cu` v1/v2 + bridge v3 | [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json) (`BF16 vec8` **`115.688 GB/s`**, `Nibble-12b 4K×128 Split-K` **`45.36 us`**, `Qwen2.5-0.5B` E2E Graph **`2.28×–2.90×` `B=1`**) | **`verified_t4_sm75`** |
| `tests/test_mla_zipkv_ref.py` (CPU) | Parité `SplitZip-12b` `c_KV` `memcmp == 0`, ratios `< 0.77` / `< 0.80`, `G_TILE=8` `<= 1e-6`, `0` violations boxes `576-d`, invariants statiques CUDA | **CPU vérifié (`pytest`)** |
| `core/cuda/xeno_deltanet_cuda.cu` | À exécuter via [`notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb`](../notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb) Cell 4c ou `bench_deltanet_cuda` | **`unverified_no_gpu`** |
| `core/cuda/xeno_mla_zipkv_cuda.cu` | À exécuter via [`notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb`](../notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb) Cell 4c ou `bench_mla_zipkv_cuda` | **`unverified_no_gpu`** |
| `xeno_zipkv_cuda_bridge.cu` v4 (`per_hq_vec`) | À exécuter via Cell 4b du Colab T4 (receipt `(5)`) | **`unverified_no_gpu`** |
