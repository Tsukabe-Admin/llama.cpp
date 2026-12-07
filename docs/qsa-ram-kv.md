# QSA Host-RAM KV Cache with Zero-Split Vulkan GPU-LRU (`feat/qsa-ram-kv`)

Opt-in host-RAM KV cache offloading for `qwen4exp` sparse-attention (QSA) models in `llama.cpp`, designed to run **256K–1M+ context windows** on VRAM-constrained GPUs without spilling Mixture-of-Experts (MoE) weights to system RAM.

## Why This Exists

Qwen4's QSA (Query-Sparse Attention) layers use a tiny single-head pooled Lightning Indexer to select at most **~2,051 active tokens** per attention layer — even when the context window is 512K or 1M tokens. Yet stock `llama.cpp` allocates all 10 full-attention KV layers in GPU VRAM (`4.2–10.6 GiB` at 512K–1M), forcing auto-fit to spill MoE weights into system RAM and shrinking microbatches.

Keeping the full 10-layer QSA KV cache in host DDR5 RAM while keeping the indexer, Gated DeltaNet (GDN) recurrent state, Hadamard rotations, and a small working-set GPU LRU cache in VRAM frees **4–10 GiB of VRAM** for GPU-resident MoE weights while preserving near-native decode speed.

## Architecture Overview

```text
                        ┌──────────────────────────────────────────────┐
                        │   Host System RAM (4 KiB-aligned per layer)  │
                        │   mem_attn K/V (e.g. 4.16 GiB @ 512K q8/iq4) │
                        │   0 MiB VRAM  |  VK_EXT_external_memory_host │
                        └──────────┬───────────────────────┬───────────┘
                                   │                       │
        PREFILL (n_tokens > 1)     │                       │ DECODE (n_tokens == 1, ZERO CPU SPLITS)
                                   ▼                       ▼
                  ┌─────────────────────────────┐  ┌─────────────────────────────────────────────┐
                  │ CPU qsa_ram_kv_stage_op     │  │ Single Vulkan Command Buffer per GPU:       │
                  │ packs only live u_cnt rows  │  │  1. SET_ROWS -> host-imported ram_k/v_vk    │
                  │ -> GPU-0 PCIe x16 shared    │  │  2. qsa_kv_cache_plan.comp (L1-cached 256T  │
                  │    staging buffer           │  │     prefix-sum + 2nd-chance clock LRU)      │
                  │    (gpu_prefill_k/v)        │  │  3. qsa_kv_cache_copy.comp (uvec4 128-bit   │
                  │ -> FlashAttention on GPU 0  │  │     miss copy RAM -> VRAM LRU slots)        │
                  └─────────────────────────────┘  │  4. qsa_kv_cache_mask.comp (F16 kv_rows)    │
                                                   │  5. flash_attn_ext_rows (O(1) <= 2051 rows) │
                                                   └─────────────────────────────────────────────┘
```

### Five Core Building Blocks

1. **Host-RAM QSA KV + GPU Hadamard Rotations (`LLAMA_QSA_RAM_KV=1`):** Places `mem_attn` K/V in 4 KiB-aligned system RAM while keeping `mem_idx` (indexer), `mem_recr` (GDN recurrent state), and `init_rotation()` Hadamard matrices on each layer's GPU.
2. **Asymmetric GPU Indexer Quantization (`LLAMA_QSA_IDX_TYPE=iq4_nl`):** Cuts GPU indexer VRAM by **-47.1%** (`1,360 → 720 MiB` at 512K, `2,720 → 1,440 MiB` at 1M) while keeping the main host-RAM KV at higher precision (`-ctk q8_0 -ctv iq4_nl`).
3. **Zero-Split Vulkan GPU-LRU (`LLAMA_QSA_RAM_KV_GPU_LRU=1`, default):** Imports each 4 KiB-aligned host-RAM KV layer directly into Vulkan via `ggml_backend_dev_buffer_from_host_ptr` (`VK_EXT_external_memory_host`, `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, **0 MiB VRAM**). Runs `GGML_OP_SET_ROWS`, `GGML_OP_QSA_KV_CACHE` (L1-cached 256-thread deterministic prefix-sum planner + 2-warp `uvec4` 128-bit miss copier + compact F16 mask builder), and indirect `ggml_flash_attn_ext_rows` in one uninterrupted Vulkan command buffer per GPU — **eliminating all 20 CPU/Vulkan graph splits per decode token**. Automatically falls back to the CPU-managed GPU LRU (`qsa_ram_kv_gpu_cache_op` + `ggml_backend_tensor_set_n`) when `LLAMA_QSA_RAM_KV_GPU_LRU=0` or on backends without `buffer_from_host_ptr`.
4. **Hybrid Multi-GPU Placement (`LLAMA_QSA_RAM_KV_FA_GPU=auto`):** On asymmetric multi-GPU PCIe setups (e.g., GPU 0 on PCIe ×16 + GPU 1 on PCIe ×4), pins heavy prefill staging (`qsa_ram_fa` + `gpu_prefill_k/v`) to GPU 0's fast PCIe ×16 link while keeping per-layer decode LRU caches and `qsa_ram_fa_lru` local to each layer's GPU (eliminating cross-GPU hops during decode).
5. **Trimmed Prefill Uploads (`LLAMA_QSA_RAM_KV_MAX_U`):** Uploads only `[0 .. GGML_PAD(u_cnt, 256))` live unique rows per prefill microbatch into a single shared GPU staging buffer, avoiding zero-tail PCIe transfers past 64K and fusing mixed-type (`q8_0`/`iq4_nl`) K+V gathers.

## Quick Start

### Build (Vulkan)

```bash
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build -j"$(nproc)" --target llama-server llama-completion
```

### Run (512K Example)

```bash
GGML_VK_DISABLE_ASYNC=1 \
LLAMA_QSA_RAM_KV=1 \
LLAMA_QSA_IDX_TYPE=iq4_nl \
LLAMA_QSA_RAM_KV_FA_GPU=auto \
LLAMA_QSA_RAM_KV_GPU_LRU=1 \
LLAMA_QSA_RAM_KV_CACHE_SLOTS=8192 \
LLAMA_QSA_RAM_KV_MAX_U=131072 \
./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -fa on -ctk q8_0 -ctv iq4_nl -np 1 -c 524288 -ub 256 -b 512 --cache-ram 0
```

> **Requirements:** `-fa on`, KV offload enabled (default), `-np 1` (`n_seq_max=1`), and a `qwen4exp` model. Everything is strictly opt-in — leaving `LLAMA_QSA_RAM_KV` unset preserves upstream `llama.cpp` behavior byte-for-byte.

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `LLAMA_QSA_RAM_KV` | `0` | Set to `1` to enable sparse host-RAM KV offloading for QSA layers. |
| `LLAMA_QSA_IDX_TYPE` | *(same as `-ctk`)* | Override QSA GPU indexer KV type independently of main KV (recommended: `iq4_nl`, -47% indexer VRAM). |
| `LLAMA_QSA_RAM_KV_CACHE_SLOTS` | `0` | Persistent GPU working-set LRU slot count per RAM-KV layer (recommended: `8192`, ~`65 MiB` total VRAM across 10 layers for `q8_0/iq4_nl`). |
| `LLAMA_QSA_RAM_KV_FA_GPU` | `0` | FlashAttention / LRU placement: `auto` (prefill on GPU 0 ×16, decode LRU local to each layer's GPU — recommended for multi-GPU), `>= 0` (pin both to GPU index), `-1` (local GPU for both). |
| `LLAMA_QSA_RAM_KV_GPU_LRU` | `1` | `1` = zero-split Vulkan GPU-LRU via `VK_EXT_external_memory_host` (auto-falls back if unsupported); `0` = CPU-managed GPU LRU fallback. |
| `LLAMA_QSA_RAM_KV_MAX_U` | `65536` | Max unique KV rows per prefill microbatch (`131072` keeps full `-ub 256` up to 128K filled context and drops cleanly to `ub=63` past 128K; ~`104 MiB` shared GPU-0 staging buffer for `q8_0/iq4_nl`). |
| `LLAMA_QSA_RAM_KV_LAYERS` | `0` | Optional: place only the first `K` QSA layers in host RAM (`0` = all QSA layers; keeping all layers in RAM with indirect `kv_rows` outperformed partial GPU KV in benchmarks). |
| `LLAMA_QSA_RAM_KV_PROFILE` | `0` | Set to `1` to log per-token CPU-LRU `lru` / `stage` / `dma` microsecond breakdown on exit. |
| `LLAMA_QSA_RAM_KV_STATS` | `0` | Set to `1` to log per-ubatch prefill unique-row counts (`u_cnt / u_max`). |

## Verified Benchmarks (Dual RTX 2080 Ti 11 GB, PCIe Gen3 ×16 + Gen3 ×4, Vulkan)

Hardware: Ryzen 7 9800X3D (32 GiB DDR5), 2× RTX 2080 Ti (22 GiB total VRAM, `-fa on`, `-ub 256`, `-b 512`, `GGML_VK_DISABLE_ASYNC=1`). All runs verified greedy needle recall (`--temp 0`).

### Qwen4-35B-A3B (`IQ3_XXS` GSQ-RCO, `-ctk q8_0 -ctv iq4_nl`, `LLAMA_QSA_IDX_TYPE=iq4_nl`, `LRU 8192`, `FA_GPU=auto`)

| Context | Engine | Decode Splits | Coding (`256 tok`) | 11K Prefill | 11K Decode (`256 tok`) | 77K Prefill | 77K Decode (`256 tok`) | 214K Decode (`256 tok`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **64K** | Stock GPU KV | `3` | `59.20 tok/s` | `1,053.1 tok/s` | `58.22 tok/s` | — | — | — |
| **64K** | RAM-KV + Vulkan GPU-LRU | `5` | **`57.83 tok/s`** | `925.2 tok/s` | **`55.69 tok/s`** | — | — | — |
| **512K** | Stock GPU KV (`q8_0`) | — | — | `302.0 tok/s` | `29.70 tok/s` | — | — | — |
| **512K** | RAM-KV + CPU-LRU (`GPU_LRU=0`) | `25` | `43.91 tok/s` | `945.2 tok/s` | `48.11 tok/s` | `742.5 tok/s` | `42.84 tok/s` | `31.92 tok/s` *(FA=0)* |
| **512K** | **RAM-KV + Vulkan GPU-LRU** | **`5`** | **`54.58 tok/s`** | **`911.6 tok/s`** | **`54.82 tok/s`** | **`733.6 tok/s`** | **`45.89 tok/s`** (`48.14` T1) | **`37.51 tok/s`** (`38.19` T1, 3/3 needles) |
| **1M** | Stock GPU KV (`q8_0`, `-ub 64`) | — | — | `58.7 tok/s` | `16.30 tok/s` | — | — | — |
| **1M** | **RAM-KV + Vulkan GPU-LRU** | **`11`** | **`48.54 tok/s`** | **`782.5 tok/s`** | **`51.41 tok/s`** | — | — | — |

### Cyber-Frost-35B (`IQ4_XS`, 29 GiB weights, 256K context, `-ctk q8_0 -ctv iq4_nl`, `LRU 8192`, `FA_GPU=auto`)

| Config | Decode Splits | Coding (`256 tok`) | 11K Prefill | 11K Decode (`256 tok`) | LRU Hit Rate |
|---|---:|---:|---:|---:|---:|
| RAM-KV + CPU-LRU (`GPU_LRU=0`) | `53` | `36.78 tok/s` | `366.0 tok/s` | `36.25 tok/s` | `96.46%` |
| **RAM-KV + Vulkan GPU-LRU** | **`33`** | **`41.27 tok/s`** | **`367.8 tok/s`** | **`41.17 tok/s`** (`42.68` T1) | `96.01%` |

### Parity & Coherency Verification
- **Exact greedy token parity:** 100% character-for-character identical to stock GPU KV on `CODE-256` (256 tokens) and `N11K-T1` (11,096-token dual-needle prompt).
- **Multi-turn GPU→CPU coherency:** Turn 1 decode outputs written via GPU `GGML_OP_SET_ROWS` into host-imported DDR5 RAM are read back cleanly by Turn 2 CPU prefill with 100% bit-for-bit parity against stock GPU KV.
- **214,105-token stress test (past 128K `ub=63` boundary):** 3/3 embedded needles retrieved accurately with zero overflow (`peak_u = 52,314` of `129,213` rows), `381.2 tok/s` average prefill across 214K, and `37.51 tok/s` steady decode.

## Notes on Approaches Tested and Rejected

- **Partial per-layer RAM-KV (`LLAMA_QSA_RAM_KV_LAYERS=K`):** Implemented and verified accurate, but keeping all 10 QSA layers in RAM with indirect `kv_rows` FlashAttention beat partial native GPU KV on both prefill (`915.8` vs `733.0 tok/s`) and decode (`46.46` vs `43.39 tok/s`) because native GPU QSA builds a dense `[n_kv, n_tokens]` F16 mask on every step whereas indirect `kv_rows` stays `O(1)` over `<= 2,051` rows.
- **Dynamic MoE expert caching (`--moe-cache-mib` + `--moe-cache-cpu-share`):** Under `--fit`, carving out dynamic cache VRAM evicted permanently GPU-resident MoE layers and collapsed 11K prefill by `3.5–4.9×` due to `-ub 256` cache thrashing.
- **Draft-MTP (`--spec-type draft-mtp`) under `--fit`:** Evicted MoE layers into RAM, cutting 11K prefill by `33–36%` for only `+4–9%` decode.

## Known Limitations

- Single-slot / `n_seq_max=1` (`-np 1`) and `-fa on` required.
- Zero-split Vulkan GPU-LRU requires `VK_EXT_external_memory_host` (supported on NVIDIA Linux Vulkan and Intel; AMD Linux disables host import in `ggml-vulkan` due to amdgpu page re-faulting and automatically uses the CPU-managed GPU LRU fallback).
- KV row byte stride must be a multiple of 16 bytes for `uvec4` GPU-LRU copy (true for all standard Qwen4 head sizes and KV types; non-16-byte layouts automatically fall back to CPU-managed LRU).
