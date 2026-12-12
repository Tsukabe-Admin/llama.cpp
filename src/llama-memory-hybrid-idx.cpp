#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                     bool   ram_kv,
                 uint32_t   ram_kv_max_u,
                ggml_type   type_idx,
                 uint32_t   ram_kv_cache_slots,
                 uint32_t   ram_kv_layers) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr,
        ram_kv ? 0 : -1,
        (ram_kv && ram_kv_layers > 0 && filter_idx != nullptr) ?
            layer_filter_cb([&, n_ram = ram_kv_layers](int32_t il) {
                uint32_t qsa_seen = 0;
                for (int32_t j = 0; j < (int32_t) model.hparams.n_layer_all; ++j) {
                    if (filter_idx(j)) {
                        if (j == il) {
                            return qsa_seen >= n_ram; // true = stay on GPU, false = place in RAM
                        }
                        ++qsa_seen;
                    }
                }
                return true;
            }) : layer_filter_cb()),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        const ggml_type idx_t = (type_idx == GGML_TYPE_COUNT) ? type_k : type_idx;
        if (!no_alloc) {
            LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type = %s\n", __func__, kv_size, ggml_type_name(idx_t));
        }

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, idx_t, idx_t, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()),
    ram_kv(ram_kv),
    ram_kv_max_u(ram_kv_max_u),
    ram_kv_cache_slots(ram_kv && offload ? ram_kv_cache_slots : 0),
    gpu_kv_bufs(no_alloc) {
    if (ram_kv && filter_idx != nullptr) {
        const uint32_t n_layer_all = model.hparams.n_layer_all;
        ram_kv_layer_mask.assign(n_layer_all, 0);
        uint32_t qsa_seen = 0;
        for (uint32_t il = 0; il < n_layer_all; ++il) {
            if (filter_idx(il)) {
                if (ram_kv_layers == 0 || qsa_seen < ram_kv_layers) {
                    ram_kv_layer_mask[il] = 1;
                }
                ++qsa_seen;
            }
        }
    }

    if (ram_kv && offload && filter_idx != nullptr) {
        const uint32_t n_layer_all = model.hparams.n_layer_all;
        gpu_kv_by_layer.assign(n_layer_all, nullptr);

        // LLAMA_QSA_RAM_KV_FA_GPU:
        //   "auto" (or -2, default): decode LRU on each layer's local GPU, shared prefill staging on GPU 0
        //   >= 0: pin both decode LRU and prefill staging to that GPU index
        //   -1: keep both decode LRU and prefill on each layer's local GPU
        int  fa_gpu_idx = 0;
        bool fa_auto    = true;
        if (const char * env_fa = std::getenv("LLAMA_QSA_RAM_KV_FA_GPU"); env_fa != nullptr && env_fa[0] != '\0') {
            if (std::strcmp(env_fa, "auto") == 0) {
                fa_auto    = true;
                fa_gpu_idx = 0;
            } else {
                char * endp = nullptr;
                const long parsed = std::strtol(env_fa, &endp, 10);
                if (endp != env_fa && *endp == '\0' && parsed >= -2 && parsed <= 1024) {
                    if (parsed == -2) {
                        fa_auto    = true;
                        fa_gpu_idx = 0;
                    } else {
                        fa_auto    = false;
                        fa_gpu_idx = (int) parsed;
                    }
                } else if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: invalid LLAMA_QSA_RAM_KV_FA_GPU='%s' (expected 'auto', -1, or GPU index >= 0); using 'auto'\n",
                                   __func__, env_fa);
                }
            }
        }

        ggml_backend_dev_t pinned_dev = nullptr;
        if (fa_gpu_idx >= 0) {
            int gpu_seen = 0;
            for (const auto & ld : model.devices) {
                if (ggml_backend_dev_type(ld.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    if (gpu_seen == fa_gpu_idx) {
                        pinned_dev = ld.dev;
                        break;
                    }
                    ++gpu_seen;
                }
            }
        }
        ggml_backend_dev_t lru_pinned_dev = fa_auto ? nullptr : pinned_dev;

        // LLAMA_QSA_RAM_KV_GPU_LRU (default 1): zero-split GPU-LRU (CUDA/Vulkan) reading host-imported RAM KV directly
        const bool want_gpu_lru = []() {
            const char * env = std::getenv("LLAMA_QSA_RAM_KV_GPU_LRU");
            return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
        }();
        const uint32_t max_rows_gpu = GGML_PAD(
            std::max<uint32_t>(1u, model.hparams.indexer_top_k + (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool : 1u)),
            256u);
        const bool can_size_gpu_lru = want_gpu_lru && this->ram_kv_cache_slots >= max_rows_gpu && max_rows_gpu <= 4096u;

        std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
        auto get_ctx = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it != ctx_map.end()) {
                return it->second.get();
            }
            ggml_init_params p = {
                /*.mem_size   =*/ (size_t) (4 * n_layer_all + 16) * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr ctx(ggml_init(p));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for QSA GPU KV cache");
            }
            ggml_context * raw = ctx.get();
            ctx_map.emplace(buft, std::move(ctx));
            return raw;
        };

        int64_t common_n_head_kv = -1;
        bool    uniform_n_head_kv = true;
        ggml_backend_dev_t first_layer_dev = nullptr;

        for (uint32_t il = 0; il < n_layer_all; ++il) {
            if (!is_layer_ram_kv((int32_t) il)) {
                continue;
            }
            const int64_t n_head_kv = model.hparams.n_head_kv(il);
            if (common_n_head_kv < 0) {
                common_n_head_kv = n_head_kv;
                first_layer_dev  = model.dev_layer(il);
            } else if (common_n_head_kv != n_head_kv) {
                uniform_n_head_kv = false;
            }

            if (this->ram_kv_cache_slots > 0) {
                ggml_backend_dev_t layer_dev = model.dev_layer(il);
                ggml_backend_dev_t dev = lru_pinned_dev ? lru_pinned_dev
                    : (layer_dev && ggml_backend_dev_type(layer_dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? layer_dev : pinned_dev);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
                ggml_context * ctx = get_ctx(buft);

                const int64_t n_embd_head_k = model.hparams.n_embd_head_k();
                const int64_t n_embd_head_v = model.hparams.n_embd_head_v();

                auto layer = std::make_unique<qsa_gpu_kv_layer>();
                layer->il      = (int32_t) il;
                layer->n_slots = this->ram_kv_cache_slots;
                layer->kv_size = kv_size;
                layer->parent  = this;
                layer->k = ggml_new_tensor_4d(ctx, type_k, n_embd_head_k, n_head_kv, this->ram_kv_cache_slots, 1);
                layer->v = ggml_new_tensor_4d(ctx, type_v, n_embd_head_v, n_head_kv, this->ram_kv_cache_slots, 1);
                ggml_format_name(layer->k, "qsa_gpu_cache_k_l%u", il);
                ggml_format_name(layer->v, "qsa_gpu_cache_v_l%u", il);
                if (can_size_gpu_lru) {
                    layer->max_rows = max_rows_gpu;
                    const int64_t lru_state_ne = 8 + 2 * (int64_t) max_rows_gpu + 2 * (int64_t) this->ram_kv_cache_slots + (int64_t) kv_size;
                    layer->gpu_lru_state = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, lru_state_ne);
                    ggml_format_name(layer->gpu_lru_state, "qsa_gpu_lru_state_l%u", il);
                }
                if (!no_alloc) {
                    layer->init_lru(this->ram_kv_cache_slots, kv_size);
                    layer->synced_gen = gpu_kv_gen;
                }

                gpu_kv_by_layer[il] = layer.get();
                gpu_kv_layers.push_back(std::move(layer));
            }
        }

        // Shared single-layer GPU prefill staging buffer so deep prefill uploads only u_cnt live rows (not zero tail)
        if (uniform_n_head_kv && common_n_head_kv > 0 && pinned_dev != nullptr && this->ram_kv_max_u > 0) {
            const uint32_t prefill_cap = std::min<uint32_t>(kv_size, this->ram_kv_max_u);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(pinned_dev ? pinned_dev : first_layer_dev);
            ggml_context * ctx = get_ctx(buft);
            gpu_prefill_k = ggml_new_tensor_4d(ctx, type_k, model.hparams.n_embd_head_k(), common_n_head_kv, prefill_cap, 1);
            gpu_prefill_v = ggml_new_tensor_4d(ctx, type_v, model.hparams.n_embd_head_v(), common_n_head_kv, prefill_cap, 1);
            ggml_set_name(gpu_prefill_k, "qsa_gpu_prefill_k");
            ggml_set_name(gpu_prefill_v, "qsa_gpu_prefill_v");
        }

        size_t gpu_lru_enabled_layers = 0;
        if (!no_alloc && can_size_gpu_lru) {
            for (auto & layer : gpu_kv_layers) {
                ggml_tensor * k_host = get_mem_attn()->get_k_storage(layer->il);
                ggml_tensor * v_host = get_mem_attn()->get_v_storage(layer->il);
                if (!k_host || !v_host || !k_host->buffer || k_host->buffer != v_host->buffer ||
                    (k_host->nb[1] % 16) != 0 || (v_host->nb[1] % 16) != 0) {
                    continue;
                }
                void * host_base = ggml_backend_buffer_get_base(k_host->buffer);
                const size_t host_size = ggml_backend_buffer_get_size(k_host->buffer);
                if (!host_base || ((uintptr_t) host_base & 4095u) != 0 || (host_size & 4095u) != 0) {
                    continue;
                }
                ggml_backend_dev_t layer_dev = model.dev_layer(layer->il);
                ggml_backend_dev_t dev = lru_pinned_dev ? lru_pinned_dev
                    : (layer_dev && ggml_backend_dev_type(layer_dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? layer_dev : pinned_dev);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                ggml_backend_buffer_t hdev = ggml_backend_dev_buffer_from_host_ptr(dev, host_base, host_size, host_size);
                if (!hdev) {
                    continue;
                }
                layer->host_dev_buf.reset(hdev);

                ggml_init_params hp = {
                    /*.mem_size   =*/ 8 * ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                layer->host_dev_ctx.reset(ggml_init(hp));
                if (!layer->host_dev_ctx) {
                    layer->host_dev_buf.reset();
                    continue;
                }

                layer->ram_k_dev = ggml_new_tensor_3d(layer->host_dev_ctx.get(), k_host->type, k_host->ne[0], k_host->ne[1], k_host->ne[2]);
                layer->ram_v_dev = ggml_new_tensor_3d(layer->host_dev_ctx.get(), v_host->type, v_host->ne[0], v_host->ne[1], v_host->ne[2]);
                ggml_format_name(layer->ram_k_dev, "qsa_ram_k_dev_l%d", layer->il);
                ggml_format_name(layer->ram_v_dev, "qsa_ram_v_dev_l%d", layer->il);

                const size_t k_off = (const uint8_t *) k_host->data - (const uint8_t *) host_base;
                const size_t v_off = (const uint8_t *) v_host->data - (const uint8_t *) host_base;
                uint8_t * dev_base = (uint8_t *) ggml_backend_buffer_get_base(hdev);
                layer->ram_k_dev->buffer = hdev;
                layer->ram_k_dev->data   = dev_base + k_off;
                layer->ram_v_dev->buffer = hdev;
                layer->ram_v_dev->data   = dev_base + v_off;

                layer->gpu_lru = true;
                ++gpu_lru_enabled_layers;
            }
        }

        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = gpu_kv_bufs.emplace(std::move(ctx), buft, "qsa gpu kv cache");
            if (!no_alloc) {
                LLAMA_LOG_INFO("%s: %10s QSA GPU KV buffers = %8.2f MiB (LRU %u slots x %zu RAM-KV layers + shared prefill cap=%u, fa_mode=%s, gpu_lru=%zu/%zu)\n",
                               __func__, ggml_backend_buffer_name(buf),
                               ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0,
                               this->ram_kv_cache_slots, gpu_kv_layers.size(),
                               gpu_prefill_k ? (uint32_t) gpu_prefill_k->ne[2] : 0u,
                               fa_auto ? "auto" : (pinned_dev ? "pinned" : "local"),
                               gpu_lru_enabled_layers, gpu_kv_layers.size());
            }
        }
        if (!no_alloc && !gpu_kv_layers.empty() && this->ram_kv_cache_slots >= kv_size) {
            LLAMA_LOG_WARN("%s: LLAMA_QSA_RAM_KV_CACHE_SLOTS=%u is not smaller than the KV cache size (%u cells); the GPU LRU cache holds the whole KV cache, so LLAMA_QSA_RAM_KV frees no VRAM\n",
                           __func__, this->ram_kv_cache_slots, kv_size);
        }
        if (!no_alloc && gpu_lru_enabled_layers > 0) {
            for (auto & layer : gpu_kv_layers) {
                if (layer->gpu_lru) {
                    layer->init_gpu_lru();
                }
            }
        }
    }
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::init_lru(uint32_t slots, uint32_t cap) {
    n_slots = slots;
    kv_size = cap;
    cell_to_slot.assign(cap, -1);
    slot_to_cell.assign(slots, -1);
    lru_prev.resize(slots);
    lru_next.resize(slots);
    slot_pin.assign(slots, 0);
    pin_gen = 0;
    for (uint32_t s = 0; s < slots; ++s) {
        lru_prev[s] = (int32_t) s - 1;
        lru_next[s] = (s + 1 < slots) ? (int32_t) (s + 1) : -1;
    }
    lru_head = slots > 0 ? 0 : -1;
    lru_tail = slots > 0 ? (int32_t) (slots - 1) : -1;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::reset_lru() {
    for (uint32_t s = 0; s < n_slots; ++s) {
        const int32_t c = slot_to_cell[s];
        if (c >= 0 && (uint32_t) c < kv_size) {
            cell_to_slot[c] = -1;
        }
        slot_to_cell[s] = -1;
        lru_prev[s] = (int32_t) s - 1;
        lru_next[s] = (s + 1 < n_slots) ? (int32_t) (s + 1) : -1;
    }
    lru_head = n_slots > 0 ? 0 : -1;
    lru_tail = n_slots > 0 ? (int32_t) (n_slots - 1) : -1;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::init_gpu_lru() {
    if (!gpu_lru_state || !gpu_lru_state->buffer) {
        return;
    }
    const size_t off_miss       = 8;
    const size_t off_slot_kv    = off_miss + 2 * (size_t) max_rows;
    const size_t off_slot_step  = off_slot_kv + (size_t) n_slots;
    const size_t off_kv_to_slot = off_slot_step + (size_t) n_slots;

    ggml_backend_tensor_memset(gpu_lru_state, 0x00, 0, off_slot_kv * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0xFF, off_slot_kv * sizeof(int32_t), (size_t) n_slots * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0x00, off_slot_step * sizeof(int32_t), (size_t) n_slots * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0xFF, off_kv_to_slot * sizeof(int32_t), (size_t) kv_size * sizeof(int32_t));
    gpu_lru_clean = true;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::reset_gpu_lru() {
    if (!gpu_lru || !gpu_lru_state || !gpu_lru_state->buffer || gpu_lru_clean) {
        return;
    }
    const size_t off_miss       = 8;
    const size_t off_slot_kv    = off_miss + 2 * (size_t) max_rows;
    const size_t off_slot_step  = off_slot_kv + (size_t) n_slots;
    const size_t off_kv_to_slot = off_slot_step + (size_t) n_slots;

    // Reset header[0..3] (step, hand, n_miss, n_active), preserving stat counters in header[4..6]
    ggml_backend_tensor_memset(gpu_lru_state, 0x00, 0, 4 * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0xFF, off_slot_kv * sizeof(int32_t), (size_t) n_slots * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0x00, off_slot_step * sizeof(int32_t), (size_t) n_slots * sizeof(int32_t));
    ggml_backend_tensor_memset(gpu_lru_state, 0xFF, off_kv_to_slot * sizeof(int32_t), (size_t) kv_size * sizeof(int32_t));
    gpu_lru_clean = true;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::invalidate_gpu_cell_range(uint32_t start, uint32_t count) {
    if (!gpu_lru || !gpu_lru_state || !gpu_lru_state->buffer || count == 0 || start >= kv_size) {
        return;
    }
    const uint32_t clamped = std::min<uint32_t>(count, kv_size - start);
    const size_t off_kv_to_slot = 8 + 2 * (size_t) max_rows + 2 * (size_t) n_slots;
    ggml_backend_tensor_memset(gpu_lru_state, 0xFF, (off_kv_to_slot + start) * sizeof(int32_t), (size_t) clamped * sizeof(int32_t));
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::lru_move_tail(int32_t s) {
    if (s == lru_tail || s < 0) {
        return;
    }
    const int32_t p = lru_prev[s];
    const int32_t n = lru_next[s];
    if (p >= 0) { lru_next[p] = n; } else { lru_head = n; }
    if (n >= 0) { lru_prev[n] = p; } else { lru_tail = p; }
    lru_prev[s] = lru_tail;
    lru_next[s] = -1;
    if (lru_tail >= 0) { lru_next[lru_tail] = s; } else { lru_head = s; }
    lru_tail = s;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::lru_move_head(int32_t s) {
    if (s == lru_head || s < 0) {
        return;
    }
    const int32_t p = lru_prev[s];
    const int32_t n = lru_next[s];
    if (p >= 0) { lru_next[p] = n; } else { lru_head = n; }
    if (n >= 0) { lru_prev[n] = p; } else { lru_tail = p; }
    lru_prev[s] = -1;
    lru_next[s] = lru_head;
    if (lru_head >= 0) { lru_prev[lru_head] = s; } else { lru_tail = s; }
    lru_head = s;
}

void llama_memory_hybrid_idx::qsa_gpu_kv_layer::invalidate_cell(int32_t c) {
    if (c < 0 || (uint32_t) c >= kv_size) {
        return;
    }
    const int32_t s = cell_to_slot[c];
    if (s >= 0) {
        cell_to_slot[c] = -1;
        slot_to_cell[s] = -1;
        lru_move_head(s);
    }
}

llama_memory_hybrid_idx::qsa_gpu_kv_layer * llama_memory_hybrid_idx::get_ram_kv_gpu_layer(int32_t il) const {
    if (il < 0 || (size_t) il >= gpu_kv_by_layer.size()) {
        return nullptr;
    }
    return gpu_kv_by_layer[il];
}

void llama_memory_hybrid_idx::invalidate_ram_kv_gpu_cache() {
    ++gpu_kv_gen;
    for (auto & layer : gpu_kv_layers) {
        if (layer->gpu_lru) {
            layer->reset_gpu_lru();
        }
    }
}

void llama_memory_hybrid_idx::invalidate_ram_kv_gpu_cells(const llama_kv_cache::slot_info & sinfo) {
    if (gpu_kv_layers.empty()) {
        return;
    }
    const bool is_decode_1 = sinfo.n_stream() == 1 && sinfo.size() == 1;
    for (auto & layer : gpu_kv_layers) {
        if (layer->gpu_lru) {
            layer->gpu_lru_clean = false;
        }
    }
    // For zero-split GPU-LRU on single-token decode, GGML_OP_QSA_KV_CACHE invalidates k_idxs[0] directly on GPU
    if (!is_decode_1) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const uint32_t n = sinfo.size();
            uint32_t i = 0;
            while (i < n) {
                const uint32_t run_start = sinfo.idxs[s][i];
                uint32_t run_len = 1;
                while (i + run_len < n && sinfo.idxs[s][i + run_len] == run_start + run_len) {
                    ++run_len;
                }
                for (auto & layer : gpu_kv_layers) {
                    if (layer->gpu_lru) {
                        layer->invalidate_gpu_cell_range(run_start, run_len);
                    }
                }
                i += run_len;
            }
        }
    }
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            const int32_t cell = (int32_t) sinfo.idxs[s][i];
            for (auto & layer : gpu_kv_layers) {
                if (!layer->gpu_lru && layer->synced_gen == gpu_kv_gen) {
                    layer->invalidate_cell(cell);
                }
            }
        }
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        const uint32_t n_sel_max   = hparams_idx.indexer_top_k + (hparams_idx.indexer_kpool > 0 ? hparams_idx.indexer_kpool - 1 : 0);
        const uint32_t max_ub_deep = (ram_kv && n_sel_max > 0) ? std::max<uint32_t>(1, ram_kv_max_u / n_sel_max) : n_ubatch;
        const uint32_t used_base   = ram_kv ? get_mem_attn()->get_used_max() : 0;
        const uint32_t kv_cap      = ram_kv ? get_mem_attn()->get_size()     : 0;

        while (true) {
            uint32_t ub_limit = n_ubatch;
            if (ram_kv && ub_limit > max_ub_deep) {
                const uint32_t est_used = used_base + balloc.get_n_used() + ub_limit;
                const uint32_t est_n_kv = std::min(kv_cap, std::max<uint32_t>(256, GGML_PAD(est_used, 256)));
                if (est_n_kv > ram_kv_max_u) {
                    ub_limit = max_ub_deep;
                }
            }

            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(ub_limit);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;
                const uint32_t min_tail = n_rs_seq > 0 ? n_rs_seq + 1 : 0;
                if (min_tail > 0 && ub_limit < min_tail) {
                    ub_limit = min_tail;
                }

                ubatch = balloc.split_equal(ub_limit, !unified, min_tail);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    auto ctx = std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
    if (ctx->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE) {
        invalidate_ram_kv_gpu_cache();
    }
    return ctx;
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & buft_size : gpu_kv_bufs.memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;
    invalidate_ram_kv_gpu_cache();

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);
    invalidate_ram_kv_gpu_cache();

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    uint64_t total_steps    = 0;
    uint64_t total_hits     = 0;
    uint64_t total_misses   = 0;
    uint64_t total_bytes    = 0;
    uint64_t total_lru_us   = 0;
    uint64_t total_stage_us = 0;
    uint64_t total_dma_us   = 0;
    uint64_t total_regions  = 0;
    bool any_gpu_lru = false;
    for (const auto & layer : gpu_kv_layers) {
        if (layer->gpu_lru && layer->gpu_lru_state && layer->gpu_lru_state->buffer) {
            int32_t hdr[8] = { 0 };
            ggml_backend_tensor_get(layer->gpu_lru_state, hdr, 0, sizeof(hdr));
            const uint64_t l_steps  = (uint64_t) (uint32_t) hdr[4];
            const uint64_t l_hits   = (uint64_t) (uint32_t) hdr[5];
            const uint64_t l_misses = (uint64_t) (uint32_t) hdr[6];
            total_steps  += l_steps;
            total_hits   += l_hits;
            total_misses += l_misses;
            if (layer->k && layer->v) {
                total_bytes += l_misses * (layer->k->nb[2] + layer->v->nb[2]);
            }
            any_gpu_lru = true;
        } else {
            total_steps    += layer->stat_steps;
            total_hits     += layer->stat_hits;
            total_misses   += layer->stat_misses;
            total_bytes    += layer->stat_bytes;
            total_lru_us   += layer->stat_lru_us;
            total_stage_us += layer->stat_stage_us;
            total_dma_us   += layer->stat_dma_us;
            total_regions  += layer->stat_regions;
        }
    }
    const uint64_t total_req = total_hits + total_misses;
    if (total_req > 0) {
        LLAMA_LOG_INFO("qsa_ram_kv_gpu_cache%s: steps = %" PRIu64 ", hits = %" PRIu64 ", misses = %" PRIu64
                       ", hit rate = %.2f%%, uploaded = %.2f MiB (avg %.1f misses/layer-step)\n",
                       any_gpu_lru ? " (gpu-zero-split)" : "",
                       total_steps, total_hits, total_misses,
                       100.0 * (double) total_hits / (double) total_req,
                       (double) total_bytes / (1024.0 * 1024.0),
                       total_steps > 0 ? (double) total_misses / (double) total_steps : 0.0);
        if (total_lru_us + total_stage_us + total_dma_us > 0 && total_steps > 0) {
            const double n_tok = (double) total_steps / (double) std::max<size_t>(1, gpu_kv_layers.size());
            LLAMA_LOG_INFO("qsa_ram_kv_gpu_cache_profile: per-token (%zu layers) = %.3f ms total [lru=%.3f ms, stage=%.3f ms, dma=%.3f ms] | avg %.1f DMA regions/layer-step\n",
                           gpu_kv_layers.size(),
                           (double) (total_lru_us + total_stage_us + total_dma_us) / (1000.0 * n_tok),
                           (double) total_lru_us   / (1000.0 * n_tok),
                           (double) total_stage_us / (1000.0 * n_tok),
                           (double) total_dma_us   / (1000.0 * n_tok),
                           (double) total_regions  / (double) total_steps);
        }
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        if (mem->has_ram_kv_gpu_cache() && i_cur < sinfos_kpool.size()) {
            mem->invalidate_ram_kv_gpu_cells(sinfos_kpool[i_cur]);
        }
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();
    mem->set_ram_kv_gpu_n_kv(n_kv);

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
