# QSA Host-RAM KV Cache with Zero-Split GPU-LRU (CUDA & Vulkan, `feat/qsa-ram-kv`)

Opt-in host-RAM KV cache offloading for `qwen4exp` sparse-attention (QSA) models in `llama.cpp`, designed to run **256K–1M+ context windows** on VRAM-constrained GPUs without spilling Mixture-of-Experts (MoE) weights to system RAM.

Supports **zero-split GPU-LRU decode** on both **CUDA** (`cudaHostRegisterMapped` + full CUDA Graph reuse) and **Vulkan** (`VK_EXT_external_memory_host`), with a deterministic CPU reference implementation (`test-backend-ops -o QSA_KV_CACHE`) and automatic fallback to a CPU-managed GPU LRU on other backends.

## Why This Exists

Qwen4's QSA (Query-Sparse Attention) layers use a tiny single-head pooled Lightning Indexer to select at most **~2,051 active tokens** per attention layer — even when the context window is 512K or 1M tokens. Yet stock `llama.cpp` allocates all 10 full-attention KV layers in GPU VRAM (`4.1–10.6 GiB` at 512K–1M), forcing auto-fit to spill MoE weights into system RAM and shrinking microbatches.

Keeping the full 10-layer QSA KV cache in host system RAM while keeping the indexer, Gated DeltaNet (GDN) recurrent state, Hadamard rotations, and a small working-set GPU LRU cache in VRAM frees **4–10 GiB of VRAM** for GPU-resident MoE weights while preserving near-native decode speed.

> **When to use it vs. stock GPU KV:** At short contexts where the entire KV cache already fits in VRAM without spilling MoE weights (e.g., 64K on 22 GiB VRAM), keep `LLAMA_QSA_RAM_KV` off — stock GPU KV is faster in prefill (`1,692` vs. `1,008 tok/s` at 11K on CUDA, `-40%` because prefill still gathers unique rows on CPU) and slightly faster in decode (`69.2` vs. `68.3 tok/s`). RAM-KV wins decisively once the context window forces MoE weight spills (256K–1M+).

### How Much VRAM It Frees

RAM-KV frees the KV cache of the RAM-KV layers minus what it keeps on the GPU: the LRU working set (`LLAMA_QSA_RAM_KV_CACHE_SLOTS` rows per layer), the shared prefill staging buffer (`min(-c, LLAMA_QSA_RAM_KV_MAX_U)` rows) and the LRU state. On Qwen4-35B-A3B (10 QSA layers, 2 KV heads x 256) one cached token takes `832` bytes per layer with `-ctk q8_0 -ctv q4_0` (`1,088` with `q8_0/q8_0`, `2,048` with the default `f16/f16`):

| `-c` | KV cache (`q8_0/q4_0`) | VRAM freed (`CACHE_SLOTS=8192`, default `MAX_U`) |
|---:|---:|---:|
| 8,192 | `65 MiB` | none (uses ~`8 MiB` more) |
| 16,384 | `130 MiB` | ~`50 MiB` |
| 65,536 | `520 MiB` | ~`400 MiB` |
| 131,072 | `1,040 MiB` | ~`920 MiB` |
| 524,288 | `4,160 MiB` | ~`4,020 MiB` |
| 1,048,576 | `8,320 MiB` | ~`8,160 MiB` |

In the `IQ3_XXS` GSQ-RCO quant used in the benchmarks below, one MoE layer holds `178-432 MiB` of expert weights, so below about 64K RAM-KV frees less than one MoE layer and mostly adds its prefill overhead. With `LLAMA_QSA_RAM_KV_CACHE_SLOTS >= -c` the LRU holds the whole KV cache, no VRAM is freed, and a warning is logged.

## Architecture Overview

```text
                        ┌──────────────────────────────────────────────────────┐
                        │   Host System RAM (4 KiB-aligned per layer)          │
                        │   mem_attn K/V (e.g. 4.06 GiB @ 512K q8_0/q4_0)      │
                        │   0 MiB VRAM | cudaHostRegisterMapped / VK ext_host  │
                        └──────────┬─────────────────────────────┬─────────────┘
                                   │                             │
        PREFILL (n_tokens > 1)     │                             │ DECODE (n_tokens == 1, ZERO CPU SPLITS)
                                   ▼                             ▼
                  ┌─────────────────────────────┐  ┌───────────────────────────────────────────────────┐
                  │ CPU qsa_ram_kv_stage_op     │  │ Single CUDA Graph / Vulkan CmdBuffer per GPU:     │
                  │ packs only live u_cnt rows  │  │  1. SET_ROWS -> host-imported ram_k/v             │
                  │ -> GPU-0 shared staging     │  │  2. GGML_OP_QSA_KV_CACHE plan kernel (256T L1     │
                  │    buffer (gpu_prefill_k/v) │  │     prefix-sum + 2nd-chance clock LRU)            │
                  │ -> FlashAttention on GPU 0  │  │  3. GGML_OP_QSA_KV_CACHE copy kernel (128-bit     │
                  └─────────────────────────────┘  │     uint4/uvec4 miss copy RAM -> VRAM LRU slots)  │
                                                   │  4. GGML_OP_QSA_KV_CACHE mask kernel (F16 mask)   │
                                                   │  5. flash_attn_ext_rows (O(1) <= 2051 rows)       │
                                                   └───────────────────────────────────────────────────┘
```

### Five Core Building Blocks

1. **Host-RAM QSA KV + GPU Hadamard Rotations (`LLAMA_QSA_RAM_KV=1`):** Places `mem_attn` K/V in 4 KiB-aligned system RAM while keeping `mem_idx` (indexer), `mem_recr` (GDN recurrent state), and `init_rotation()` Hadamard matrices on each layer's GPU.
2. **Asymmetric GPU Indexer Quantization (`LLAMA_QSA_IDX_TYPE`):** Cuts GPU indexer VRAM by **-47.1%** (`1,360 → 720 MiB` at 512K, `2,720 → 1,440 MiB` at 1M) while keeping the main host-RAM KV at higher precision (`-ctk q8_0 -ctv q4_0` on CUDA or `-ctk q8_0 -ctv iq4_nl` on Vulkan).
3. **Zero-Split GPU-LRU (`LLAMA_QSA_RAM_KV_GPU_LRU=1`, default):** Imports each 4 KiB-aligned host-RAM KV layer directly onto its owning GPU via `ggml_backend_dev_buffer_from_host_ptr` (**0 MiB VRAM**):
   - **CUDA (`ggml-cuda`):** Registers host pages via `cudaHostRegister(..., cudaHostRegisterMapped | cudaHostRegisterPortable)` + `cudaHostGetDevicePointer` (keeping `props.caps.buffer_from_host_ptr = false` so normal mmap model weights stay in VRAM). Runs `GGML_OP_SET_ROWS`, `GGML_OP_QSA_KV_CACHE` (`qsa_kv_cache_plan_kernel`, `qsa_kv_cache_copy_kernel`, `qsa_kv_cache_mask_kernel`), and indirect `ggml_flash_attn_ext_rows` with **100% CUDA Graph reuse** and zero host synchronizations.
   - **Vulkan (`ggml-vulkan`):** Imports host pages via `VK_EXT_external_memory_host` (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) and runs the matching compute shaders (`qsa_kv_cache_{plan,copy,mask}.comp`) in one uninterrupted command buffer per GPU.
   - **CPU reference & fallback:** `ggml-cpu` implements the exact deterministic reference for `GGML_OP_QSA_KV_CACHE` (`test-backend-ops test -o QSA_KV_CACHE`). Backends without `buffer_from_host_ptr` (or when `LLAMA_QSA_RAM_KV_GPU_LRU=0` or `nb[1] % 16 != 0`) automatically fall back to the CPU-managed GPU LRU (`qsa_ram_kv_gpu_cache_op` + `ggml_backend_tensor_set_n`).
4. **Hybrid Multi-GPU Placement (`LLAMA_QSA_RAM_KV_FA_GPU=auto`, default):** Pins heavy prefill staging (`qsa_ram_fa` + `gpu_prefill_k/v`) to GPU 0 while keeping per-layer decode LRU caches and `qsa_ram_fa_lru` local to each layer's GPU (zero cross-GPU decode hops; identical to `0` on single-GPU systems).
5. **Trimmed Prefill Uploads (`LLAMA_QSA_RAM_KV_MAX_U`):** Uploads only `[0 .. GGML_PAD(u_cnt, 256))` live unique rows per prefill microbatch into a single shared GPU staging buffer, avoiding zero-tail PCIe transfers past 64K and fusing mixed-type K+V gathers.

## Quick Start

### Build (CUDA — Recommended on NVIDIA GPUs)

Include `q8_0-q4_0` (and/or `q8_0-q4_1`) in `GGML_CUDA_FA_QUANTS` so `ggml-cuda` compiles the native quantized vector FlashAttention kernels for asymmetric K/V quantization instead of converting K/V to F16:

```bash
cmake -S . -B build-cuda \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q4_0;q8_0-q4_1;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON
cmake --build build-cuda -j"$(nproc)" --target llama-server llama-completion test-backend-ops

# Verify CUDA == CPU bit-for-bit on GGML_OP_QSA_KV_CACHE
./build-cuda/bin/test-backend-ops test -o QSA_KV_CACHE
```

### Run (CUDA 512K Example)

Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU systems so `CUDA0` maps deterministically to your primary PCIe slot:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
LLAMA_QSA_RAM_KV=1 \
LLAMA_QSA_IDX_TYPE=q4_0 \
LLAMA_QSA_RAM_KV_CACHE_SLOTS=8192 \
LLAMA_QSA_RAM_KV_MAX_U=131072 \
./build-cuda/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -fa on -ctk q8_0 -ctv q4_0 -np 1 -c 524288 -ub 256 -b 512 --cache-ram 0
```

### Build & Run (Vulkan)

```bash
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build -j"$(nproc)" --target llama-server llama-completion test-backend-ops
./build/bin/test-backend-ops test -o QSA_KV_CACHE

GGML_VK_DISABLE_ASYNC=1 \
LLAMA_QSA_RAM_KV=1 \
LLAMA_QSA_IDX_TYPE=iq4_nl \
LLAMA_QSA_RAM_KV_CACHE_SLOTS=8192 \
LLAMA_QSA_RAM_KV_MAX_U=131072 \
./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -fa on -ctk q8_0 -ctv iq4_nl -np 1 -c 524288 -ub 256 -b 512 --cache-ram 0
```

> **Requirements:** `-fa on`, KV offload enabled (default), `-np 1` (`n_seq_max=1`), and a `qwen4exp` model. Everything is strictly opt-in — leaving `LLAMA_QSA_RAM_KV` unset preserves upstream `llama.cpp` behavior byte-for-byte.
>
> **Backend quant support:** Upstream `ggml-cuda` FlashAttention and Lightning Indexer support `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `f8_e4m3`, `f16`, and `bf16`; `ggml-vulkan` additionally supports `iq4_nl` (`q4_0` and `iq4_nl` have identical 18 B / 32-element block sizes).

## Environment Variables

Invalid or out-of-range values log an explicit `LLAMA_LOG_WARN` and fall back to the default.

| Variable | Default | Description |
|---|---:|---|
| `LLAMA_QSA_RAM_KV` | `0` | Set to `1` to enable sparse host-RAM KV offloading for QSA layers. |
| `LLAMA_QSA_IDX_TYPE` | *(same as `-ctk`)* | Override QSA GPU indexer KV type independently of main KV (`q4_0` on CUDA, `iq4_nl` on Vulkan: -47.1% indexer VRAM). |
| `LLAMA_QSA_RAM_KV_CACHE_SLOTS` | `0` | Persistent GPU working-set LRU slot count per RAM-KV layer (`0` or `2560..65536`; recommended: `8192`, ~`65 MiB` total VRAM across 10 layers for `q8_0/q4_0`). Keep it below `-c`: with `slots >= -c` the LRU holds the whole KV cache, RAM-KV frees no VRAM, and a warning is logged. |
| `LLAMA_QSA_RAM_KV_FA_GPU` | `auto` | FlashAttention / LRU placement: `auto` (`-2`, prefill on GPU 0, decode LRU local to each layer's GPU), `>= 0` (pin both to GPU index), `-1` (local GPU for both). |
| `LLAMA_QSA_RAM_KV_GPU_LRU` | `1` | `1` = zero-split GPU-LRU (CUDA `cudaHostRegisterMapped` or Vulkan `VK_EXT_external_memory_host`; a layer falls back if the import is unsupported or fails, or on CUDA if `GGML_CUDA_NO_PINNED=1` is set); `0` = CPU-managed GPU LRU fallback. |
| `LLAMA_QSA_RAM_KV_MAX_U` | `65536` | Max unique KV rows per prefill microbatch (`4096..262144`; `131072` keeps full `-ub 256` up to 128K filled context and drops cleanly to `ub=63` past 128K; ~`104 MiB` shared GPU-0 staging buffer for `q8_0/q4_0`). |
| `LLAMA_QSA_RAM_KV_LAYERS` | `0` | Optional: place only the first `K` QSA layers in host RAM (`0` = all QSA layers; keeping all layers in RAM with indirect `kv_rows` outperformed partial GPU KV in benchmarks). |
| `LLAMA_QSA_RAM_KV_PROFILE` | `0` | Set to `1` to log per-token CPU-LRU `lru` / `stage` / `dma` microsecond breakdown on exit. |
| `LLAMA_QSA_RAM_KV_STATS` | `0` | Set to `1` to log per-ubatch prefill unique-row counts (`u_cnt / u_max`). |

## Verified Benchmarks (Dual RTX 2080 Ti 11 GB, PCIe Gen3 ×16 + Gen3 ×4)

Hardware: Ryzen 7 9800X3D (32 GiB RAM), 2× RTX 2080 Ti (22 GiB total VRAM, `-fa on`, `-ub 256`, `-b 512`, `LRU 8192`, `FA_GPU=auto`). CUDA runs use `-ctk q8_0 -ctv q4_0`, `LLAMA_QSA_IDX_TYPE=q4_0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`; Vulkan runs use `-ctk q8_0 -ctv iq4_nl`, `LLAMA_QSA_IDX_TYPE=iq4_nl`, `GGML_VK_DISABLE_ASYNC=1` (identical KV/indexer byte footprints). All runs verified greedy needle recall (`--temp 0`).

### Qwen4-35B-A3B (`IQ3_XXS` GSQ-RCO) — CUDA vs Vulkan Head-to-Head

| Context | Backend & Engine | KV / Idx Quant | CPU MoE Spills | Decode Splits | Coding (`256 tok`) | 11K Prefill | 11K Decode (`256 tok`) | 77K Prefill | 77K Decode (`256 tok`) | 214K Decode (`256 tok`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **64K** | Vulkan Stock GPU KV | `q8/iq4_nl` / `iq4_nl` | `0` | `3` | `59.20` | `1,053.1` | `58.22` | — | — | — |
| **64K** | Vulkan RAM-KV + GPU-LRU | `q8/iq4_nl` / `iq4_nl` | `0` | `5` | `57.83` | `925.2` | `55.69` | — | — | — |
| **64K** | CUDA Stock GPU KV | `q8/q4_0` / `q4_0` | `0` | `3` | `75.88` | **`1,692.4`** | `69.16` | — | — | — |
| **64K** | **CUDA RAM-KV + GPU-LRU** | `q8/q4_0` / `q4_0` | `0` | `9` | **`73.29`** | `1,008.5` *(-40%)* | **`68.29`** | — | — | — |
| **512K** | Vulkan Stock GPU KV | `q8/q8` / `q8` | multi | — | — | `302.0` | `29.70` | — | — | — |
| **512K** | **CUDA Stock GPU KV (apples-to-apples)** | **`q8/q4_0` / `q4_0`** | **`23`** | — | `47.58` | `386.6` | `47.06` (`47.64` T1) | — | — | — |
| **512K** | Vulkan RAM-KV + CPU-LRU (`GPU_LRU=0`) | `q8/iq4_nl` / `iq4_nl` | `0` | `25` | `43.91` | `945.2` | `48.11` | `742.5` | `42.84` | `31.92` *(FA=0)* |
| **512K** | Vulkan RAM-KV + GPU-LRU | `q8/iq4_nl` / `iq4_nl` | `0` | `5` | `54.58` | `911.6` | `54.82` | `733.6` | `45.89` (`48.14` T1) | `37.51` (`38.19` T1, 3/3) |
| **512K** | CUDA RAM-KV + CPU-LRU (`GPU_LRU=0`) | `q8/q4_0` / `q4_0` | `1` | `23` | `66.97` | `1,010.8` | `65.82` | `711.0` | `47.68` (`55.09` T1) | — |
| **512K** | **CUDA RAM-KV + GPU-LRU** | **`q8/q4_0` / `q4_0`** | **`0`** | **`3–5`** | **`69.92`** *(+47% vs stock)* | **`986.3`** *(2.55× vs stock)* | **`67.46`** *(+43% vs stock)* | `704.1` | **`57.66`** (`58.56` T1) | **`54.00`** (`51.67` T1, 3/3) |
| **1M** | Vulkan Stock GPU KV (`-ub 64`) | `q8/q8` / `q8` | multi | — | — | `58.7` | `16.30` | — | — | — |
| **1M** | Vulkan RAM-KV + GPU-LRU (`-fitt 2048,1536`) | `q8/iq4_nl` / `iq4_nl` | `3` | `11` | `48.54` | **`782.5`** | `51.41` | — | — | — |
| **1M** | **CUDA RAM-KV + GPU-LRU** (`-fitt 2048,2560`*) | `q8/q4_0` / `q4_0` | `9`* | `25` | **`49.49`** | `634.0`* | **`55.57`** (`56.06` T1) | — | — | — |

*\*CUDA 1M reserved +1 GiB extra GPU-1 headroom (`-fitt 2048,2560`, 9 CPU MoE layers vs. 3 on Vulkan `-fitt 2048,1536`) and still beat Vulkan in decode (`55.6` vs. `51.4 tok/s`).*

### Cyber-Frost-35B (`IQ4_XS`, 29 GiB weights, 256K context, `-fitt 3072,2560`)

| Backend & Engine | Decode Splits | Coding (`256 tok`) | 11K Prefill | 11K Decode (`256 tok`) | LRU Hit Rate |
|---|---:|---:|---:|---:|---:|
| Vulkan RAM-KV + CPU-LRU (`GPU_LRU=0`) | `53` | `36.78 tok/s` | `366.0 tok/s` | `36.25 tok/s` | `96.46%` |
| Vulkan RAM-KV + GPU-LRU | `33` | `41.27 tok/s` | `367.8 tok/s` | `41.17 tok/s` (`42.68` T1) | `96.01%` |
| **CUDA RAM-KV + GPU-LRU** | `37` | **`50.56 tok/s`** | **`464.1 tok/s`** | **`56.76 tok/s`** (`56.02` T1) | `96.05%` |

## Host RAM & Pinned Memory Footprint

Measured on Linux (`/proc/<pid>/status` and `/proc/meminfo`) for `q8_0/q4_0` (`4.06 GiB` KV at 512K, `8.13 GiB` KV at 1M, `2.03 GiB` KV on Cyber-Frost-256K):

- **Anonymous resident RAM (`RssAnon`):** `llama_kv_cache` commits the full host KV buffer at startup on both GPU-LRU and CPU-LRU (~`5.43 GiB` `RssAnon` at 512K CUDA GPU-LRU vs. `5.41 GiB` CPU-LRU vs. `5.57 GiB` Vulkan GPU-LRU; `8.71 GiB` total `VmRSS` on Cyber-Frost-256K with 15 CPU MoE layers; `0.0 MiB` `VmSwap`).
- **Non-swappable driver pinning:** With CUDA `cudaHostRegisterMapped`, `nvidia.ko` pins the host KV pages in the kernel driver (not shown in Linux's `mlock`-only `VmLck`/`VmPin` counters), so the host KV allocation (`4.06 GiB` at 512K, `8.13 GiB` at 1M) cannot be swapped out while the server is running. Plan system RAM accordingly (the mmap'd GGUF file cache in `RssFile` remains clean reclaimable page cache).

## Verification

- **Bit-exact backend unit tests (`test-backend-ops test -o QSA_KV_CACHE`):** **7/7 tests PASS** on `CUDA0` (RTX 2080 Ti), `CUDA1` (RTX 2080 Ti), `Vulkan0` (NVIDIA), `Vulkan1` (NVIDIA), and `Vulkan2` (AMD RADV) — verifying `plan_rows`, `k_gpu`, `v_gpu`, `lru_state`, and `mask_out` **byte-for-byte (`memcmp == 0`)** against the `ggml-cpu` reference across cold fill, hits, duplicates, second-chance eviction wrap-around, `k_idxs[0]` invalidation, sentinel/`-inf`/`NaN` filtering, and `Q8_0/Q4_0` + `F16/F16` rows.
- **Greedy parity & numerical note:** 100% character-for-character match with stock GPU KV on `N11K-T1` (both CUDA and Vulkan) and `CODE-256` (Vulkan). On CUDA (`CODE-256` and `STORY-T1`), even with an identical multi-GPU layer split (`--fit off -ngl 99 -ts 45,55`), `kv_rows` FlashAttention accumulates the exact same `<= 2,051` rows in top-k score order rather than cell order `0..n_kv-1`, producing a ~`1 ULP` F32 summation rounding difference that flips occasional near-tie greedy tokens (e.g., `max_size` vs. `maxsize` at char 387).
- **Multi-turn GPU→CPU coherency:** Turn 1 pure-decode tokens written directly into mapped host RAM via GPU `GGML_OP_SET_ROWS` are read back accurately by Turn 2 CPU prefill on both CUDA and Vulkan (`STORY-T1 → STORY-T2`).
- **Slot save/restore (`state_read` invalidation):** Tested live on both CUDA and Vulkan (`--slot-save-path` + `--cache-ram 512`): saved Turn 1 (`66` tokens), clobbered KV + GPU-LRU with a 180-token unrelated prompt, restored Turn 1 (`POST /slots/0?action=restore`), and verified **3/3 exact vault code recall** with zero stale cache hits.
- **100% CUDA Graph reuse:** Verified via `GGML_CUDA_GRAPH_DEBUG=1` — every decode step replays captured CUDA graphs (`CUDA Graph id ... reused`) with zero update failures or graph disables.
- **214,105-token stress test (past 128K `ub=63` boundary):** 3/3 embedded needles retrieved accurately on both backends, with **CUDA reaching `54.00 tok/s` decode (`51.67` T1, `splits = 3`, `377.5 PP`, +44.0% over Vulkan's `37.51 tok/s`)**.

## Notes on Approaches Tested and Rejected

- **Partial per-layer RAM-KV (`LLAMA_QSA_RAM_KV_LAYERS=K`):** Implemented and verified accurate, but keeping all 10 QSA layers in RAM with indirect `kv_rows` FlashAttention beat partial native GPU KV on both prefill (`915.8` vs `733.0 tok/s`) and decode (`46.46` vs `43.39 tok/s`) because native GPU QSA builds a dense `[n_kv, n_tokens]` F16 mask on every step whereas indirect `kv_rows` stays `O(1)` over `<= 2,051` rows.
- **Dynamic MoE expert caching (`--moe-cache-mib` + `--moe-cache-cpu-share`):** Under `--fit`, carving out dynamic cache VRAM evicted permanently GPU-resident MoE layers and collapsed 11K prefill by `3.5–4.9×` due to `-ub 256` cache thrashing.
- **Draft-MTP (`--spec-type draft-mtp`) under `--fit`:** Evicted MoE layers into RAM, cutting 11K prefill by `33–36%` for only `+4–9%` decode.

## Known Limitations

- Single-slot / `n_seq_max=1` (`-np 1`) and `-fa on` required.
- Zero-split GPU-LRU requires `cudaHostRegisterMapped` (CUDA, NVIDIA GPUs) or `VK_EXT_external_memory_host` (Vulkan, NVIDIA Linux / Intel). Backends without host-pointer import (including HIP/MUSA and AMD Linux Vulkan) automatically fall back to the CPU-managed GPU LRU.
- WSL2: NVIDIA lists pinned system memory as limited under WSL2 ([CUDA on WSL User Guide, Known Limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications)). The zero-split CUDA path registers the whole host KV buffer of each RAM-KV layer with `cudaHostRegister` (`52 MiB` per layer at 64K, `416 MiB` at 512K for `q8_0/q4_0`), so the registration can fail there. A layer whose registration fails logs a `cudaHostRegister failed` warning and uses the CPU-managed GPU LRU; run with `-lv 4` to see how many layers use the zero-split path (`gpu_lru=N/M` in the `QSA GPU KV buffers` line). Set `LLAMA_QSA_RAM_KV_GPU_LRU=0` to skip the registration. This path has not been tested on WSL2.
- KV row byte stride must be a multiple of 16 bytes for 128-bit `uint4`/`uvec4` GPU-LRU copy (true for all standard Qwen4 head sizes and KV types; non-16-byte layouts automatically fall back to CPU-managed LRU).
- GPU hit/miss stat counters in `lru_state[4..6]` are 32-bit integers and wrap after ~2M decode steps per layer (only affects the exit hit-rate log line).
