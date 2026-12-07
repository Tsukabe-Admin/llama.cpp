#include "qsa-kv-cache.cuh"

#include <cstdint>

// Zero-split deterministic GPU working-set cache planner for QSA host-RAM KV decode (n_tokens == 1).
// Single block (256 threads) - matches qsa_kv_cache_plan.comp:
//   - Step 0: advance step counter and invalidate the newly written cell (k_idxs[0]) if cached
//   - Step 1: 256-thread deterministic gather + exclusive prefix-sum compaction of active KV cells
//   - Step 2: 256-thread parallel hit lookup + deterministic miss-list compaction
//   - Step 3: single-thread deterministic second-chance clock eviction over compacted misses only
//   - Step 4: zero-pad unused plan_rows[n_active..n_rows-1] to slot 0 (masked to -inf by mask kernel)

static __device__ __forceinline__ bool qsa_score_is_live(const float sc) {
    const uint32_t bits = __float_as_uint(sc);
    return bits != 0xFF800000u && (bits & 0x7FFFFFFFu) <= 0x7F800000u;
}

static __device__ __forceinline__ uint32_t qsa_block_exclusive_scan(uint32_t * s_scan, const uint32_t tid, const uint32_t val) {
    s_scan[tid] = val;
    __syncthreads();
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1u) {
        const uint32_t prev = (tid >= offset) ? s_scan[tid - offset] : 0u;
        __syncthreads();
        s_scan[tid] += prev;
        __syncthreads();
    }
    return s_scan[tid] - val;
}

static __global__ void qsa_kv_cache_plan_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ top_score,
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        const void    * __restrict__ k_idxs_raw,
        const bool                   k_idxs_is_i64,
        int32_t       * __restrict__ state,
        int32_t       * __restrict__ plan_rows,
        const uint32_t               n_top_pool,
        const uint32_t               n_pool,
        const uint32_t               kpool,
        const uint32_t               n_tail,
        const uint32_t               n_rows,
        const uint32_t               max_rows,
        const uint32_t               n_slots,
        const uint32_t               kv_cap,
        const uint32_t               n_kv_sentinel) {
    const uint32_t tid = threadIdx.x;

    __shared__ int32_t  s_kv[4096];
    __shared__ uint32_t s_miss_list[4096];
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_n_active;
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_step;

    const uint32_t off_miss       = 8u;
    const uint32_t off_slot_kv    = off_miss + 2u * max_rows;
    const uint32_t off_slot_step  = off_slot_kv + n_slots;
    const uint32_t off_kv_to_slot = off_slot_step + n_slots;

    // Step 0: advance step counter and invalidate newly written cell if previously cached
    if (tid == 0u) {
        const uint32_t step = (uint32_t) state[0] + 1u;
        state[0] = (int32_t) step;
        s_step = step;

        const int32_t new_kv = k_idxs_is_i64
            ? (int32_t) ((const int64_t *) k_idxs_raw)[0]
            : ((const int32_t *) k_idxs_raw)[0];
        if (new_kv >= 0 && (uint32_t) new_kv < kv_cap) {
            const int32_t old_slot = state[off_kv_to_slot + (uint32_t) new_kv];
            if (old_slot >= 0 && (uint32_t) old_slot < n_slots) {
                state[off_kv_to_slot + (uint32_t) new_kv]   = -1;
                state[off_slot_kv    + (uint32_t) old_slot] = -1;
                state[off_slot_step  + (uint32_t) old_slot] = 0;
            }
        }
    }
    __syncthreads();

    const uint32_t cur_step     = s_step;
    const uint32_t n_pool_elems = n_top_pool * kpool;
    const uint32_t n_sel_raw    = n_pool_elems + n_tail;
    const uint32_t n_sel        = n_sel_raw < 4096u ? n_sel_raw : 4096u;

    // Step 1: parallel deterministic candidate gather + 256-thread prefix-sum compaction
    const uint32_t chunk = (n_sel + 255u) / 256u; // <= 16
    const uint32_t c_beg = tid * chunk;
    const uint32_t c_end = (c_beg + chunk) < n_sel ? (c_beg + chunk) : n_sel;

    int32_t  local_kv[16];
    uint32_t local_cnt = 0u;
    for (uint32_t idx = c_beg; idx < c_end; ++idx) {
        int32_t kv = -1;
        if (idx < n_pool_elems) {
            const uint32_t p_i = idx / kpool;
            const uint32_t m   = idx - p_i * kpool;
            const int32_t  p   = top_k[p_i];
            const float    sc  = top_score[p_i];
            if (p >= 0 && (uint32_t) p < n_pool && qsa_score_is_live(sc)) {
                const int32_t c = pool_idxs[(uint32_t) p * kpool + m];
                if (c >= 0 && (uint32_t) c < n_kv_sentinel && (uint32_t) c < kv_cap) {
                    kv = c;
                }
            }
        } else {
            const int32_t c = tail_idxs[idx - n_pool_elems];
            if (c >= 0 && (uint32_t) c < n_kv_sentinel && (uint32_t) c < kv_cap) {
                kv = c;
            }
        }
        if (kv >= 0) {
            local_kv[local_cnt++] = kv;
        }
    }

    const uint32_t base_pos = qsa_block_exclusive_scan(s_scan, tid, local_cnt);
    if (tid == 255u) {
        const uint32_t total = base_pos + local_cnt;
        s_n_active = total < n_rows ? total : n_rows;
    }
    for (uint32_t k = 0u; k < local_cnt; ++k) {
        const uint32_t pos = base_pos + k;
        if (pos < n_rows) {
            s_kv[pos] = local_kv[k];
        }
    }
    __syncthreads();

    const uint32_t n_active = s_n_active;

    // Step 2: parallel hit lookup + deterministic miss-list compaction via prefix sum
    const uint32_t a_chunk = (n_active + 255u) / 256u; // <= 16
    const uint32_t a_beg   = tid * a_chunk;
    const uint32_t a_end   = (a_beg + a_chunk) < n_active ? (a_beg + a_chunk) : n_active;

    uint32_t local_miss[16];
    uint32_t local_mcnt = 0u;
    for (uint32_t i = a_beg; i < a_end; ++i) {
        const int32_t kv   = s_kv[i];
        const int32_t slot = state[off_kv_to_slot + (uint32_t) kv];
        if (slot >= 0 && (uint32_t) slot < n_slots) {
            state[off_slot_step + (uint32_t) slot] = (int32_t) cur_step;
            plan_rows[i] = slot;
        } else {
            local_miss[local_mcnt++] = i;
        }
    }

    const uint32_t miss_base = qsa_block_exclusive_scan(s_scan, tid, local_mcnt);
    if (tid == 255u) {
        s_n_miss = miss_base + local_mcnt;
    }
    for (uint32_t k = 0u; k < local_mcnt; ++k) {
        s_miss_list[miss_base + k] = local_miss[k];
    }
    __syncthreads();

    // Step 3: resolve ONLY the compacted misses deterministically in thread 0 (second-chance clock eviction)
    if (tid == 0u) {
        uint32_t hand = (uint32_t) state[1];
        if (hand >= n_slots) {
            hand = 0u;
        }
        const uint32_t n_miss    = s_n_miss;
        const uint32_t hot_floor = (cur_step > 1u) ? (cur_step - 1u) : 0u;
        uint32_t actual_miss = 0u;

        for (uint32_t m = 0u; m < n_miss; ++m) {
            const uint32_t i  = s_miss_list[m];
            const int32_t  kv = s_kv[i];

            const int32_t existing = state[off_kv_to_slot + (uint32_t) kv];
            if (existing >= 0 && (uint32_t) existing < n_slots) {
                state[off_slot_step + (uint32_t) existing] = (int32_t) cur_step;
                plan_rows[i] = existing;
                continue;
            }

            uint32_t slot = hand;
            uint32_t scanned = 0u;
            while (scanned < 2u * n_slots) {
                const uint32_t st = (uint32_t) state[off_slot_step + slot];
                if (st != cur_step) {
                    if (st == 0u || st < hot_floor || scanned >= n_slots) {
                        break;
                    }
                    state[off_slot_step + slot] = (int32_t) (hot_floor - 1u);
                }
                slot++;
                if (slot >= n_slots) {
                    slot = 0u;
                }
                scanned++;
            }
            hand = slot + 1u;
            if (hand >= n_slots) {
                hand = 0u;
            }

            const int32_t old_kv = state[off_slot_kv + slot];
            if (old_kv >= 0 && (uint32_t) old_kv < kv_cap && state[off_kv_to_slot + (uint32_t) old_kv] == (int32_t) slot) {
                state[off_kv_to_slot + (uint32_t) old_kv] = -1;
            }
            state[off_slot_kv    + slot]          = kv;
            state[off_slot_step  + slot]          = (int32_t) cur_step;
            state[off_kv_to_slot + (uint32_t) kv] = (int32_t) slot;
            plan_rows[i]                          = (int32_t) slot;

            state[off_miss + 2u * actual_miss + 0u] = kv;
            state[off_miss + 2u * actual_miss + 1u] = (int32_t) slot;
            actual_miss++;
        }

        state[1] = (int32_t) hand;
        state[2] = (int32_t) actual_miss;
        state[3] = (int32_t) n_active;
        state[4] = state[4] + 1;
        state[5] = state[5] + (int32_t) (n_active - actual_miss);
        state[6] = state[6] + (int32_t) actual_miss;
        plan_rows[n_rows] = (int32_t) n_active;
    }

    // Step 4: zero-pad unused row slots to slot 0 (masked to -inf in qsa_kv_cache_mask_kernel)
    for (uint32_t i = n_active + tid; i < n_rows; i += 256u) {
        plan_rows[i] = 0;
    }
}

// Parallel 128-bit (uint4) miss copier for QSA host-RAM KV decode:
// 2 warps (64 threads) per block: lanes 0..31 copy K, lanes 32..63 copy V simultaneously
// directly from mapped host system RAM into VRAM LRU cache slots across all SMs.
static __global__ void qsa_kv_cache_copy_kernel(
        const uint4   * __restrict__ ram_k,
        const uint4   * __restrict__ ram_v,
        uint4         * __restrict__ gpu_k,
        uint4         * __restrict__ gpu_v,
        const int32_t * __restrict__ state,
        const uint32_t               row_u4_k,
        const uint32_t               stride_u4_k,
        const uint32_t               row_u4_v,
        const uint32_t               stride_u4_v) {
    const uint32_t n_miss = (uint32_t) state[2];
    if (n_miss == 0u) {
        return;
    }

    const uint32_t tid      = threadIdx.x;
    const bool     is_v     = tid >= 32u;
    const uint32_t lane     = is_v ? (tid - 32u) : tid;
    const uint32_t off_miss = 8u;

    for (uint32_t m = blockIdx.x; m < n_miss; m += gridDim.x) {
        const uint64_t src_kv   = (uint64_t) (uint32_t) state[off_miss + 2u * m + 0u];
        const uint64_t dst_slot = (uint64_t) (uint32_t) state[off_miss + 2u * m + 1u];

        if (!is_v) {
            const uint4 * src = ram_k + src_kv   * (uint64_t) stride_u4_k;
            uint4       * dst = gpu_k + dst_slot * (uint64_t) stride_u4_k;
            for (uint32_t w = lane; w < row_u4_k; w += 32u) {
                dst[w] = src[w];
            }
        } else {
            const uint4 * src = ram_v + src_kv   * (uint64_t) stride_u4_v;
            uint4       * dst = gpu_v + dst_slot * (uint64_t) stride_u4_v;
            for (uint32_t w = lane; w < row_u4_v; w += 32u) {
                dst[w] = src[w];
            }
        }
    }
}

// Builds the compact F16 mask [n_rows, 1] for indirect kv_rows FlashAttention from plan_rows[n_rows] = n_active.
static __global__ void qsa_kv_cache_mask_kernel(
        const int32_t * __restrict__ plan_rows,
        uint16_t      * __restrict__ mask_out,
        const uint32_t               n_rows) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) {
        return;
    }
    const uint32_t n_active = (uint32_t) plan_rows[n_rows];
    // 0x0000 = +0.0h, 0xFC00 = -inf in IEEE 754 F16
    mask_out[i] = (i < n_active) ? (uint16_t) 0x0000u : (uint16_t) 0xFC00u;
}

void ggml_cuda_op_qsa_kv_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    // Mode 1: compact F16 mask builder from plan_rows[n_rows] = n_active
    if (dst->src[1] == nullptr) {
        const ggml_tensor * plan_rows = dst->src[0];
        const uint32_t n_rows = (uint32_t) ggml_get_op_params_i32(dst, 0);
        const dim3 grid_dims((n_rows + 255u) / 256u, 1, 1);
        const dim3 block_dims(256, 1, 1);

        qsa_kv_cache_mask_kernel<<<grid_dims, block_dims, 0, stream>>>(
            (const int32_t *) plan_rows->data,
            (uint16_t *)      dst->data,
            n_rows);
        return;
    }

    // Mode 0: zero-split GPU LRU planner + parallel host-RAM -> VRAM miss copier
    const ggml_tensor * k_ram     = dst->src[0];
    const ggml_tensor * v_ram     = dst->src[1];
    const ggml_tensor * k_gpu     = dst->src[2];
    const ggml_tensor * v_gpu     = dst->src[3];
    const ggml_tensor * lru_state = dst->src[4];
    const ggml_tensor * top_k     = dst->src[5];
    const ggml_tensor * top_score = dst->src[6];
    const ggml_tensor * pool_idxs = dst->src[7];
    const ggml_tensor * tail_idxs = dst->src[8];
    const ggml_tensor * k_idxs    = dst->src[9];

    const uint32_t n_rows        = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t max_rows      = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t n_kv_sentinel = (uint32_t) ggml_get_op_params_i32(dst, 2);

    GGML_ASSERT(k_ram->nb[1] == k_gpu->nb[2] && v_ram->nb[1] == v_gpu->nb[2]);
    GGML_ASSERT(k_ram->nb[1] % 16u == 0u && v_ram->nb[1] % 16u == 0u);
    GGML_ASSERT(((uintptr_t) k_ram->data | (uintptr_t) v_ram->data |
                 (uintptr_t) k_gpu->data | (uintptr_t) v_gpu->data) % 16u == 0u);

    const bool k_idxs_is_i64 = (k_idxs->type == GGML_TYPE_I64);

    qsa_kv_cache_plan_kernel<<<dim3(1, 1, 1), dim3(256, 1, 1), 0, stream>>>(
        (const int32_t *) top_k->data,
        (const float   *) top_score->data,
        (const int32_t *) pool_idxs->data,
        (const int32_t *) tail_idxs->data,
        k_idxs->data,
        k_idxs_is_i64,
        (int32_t *) lru_state->data,
        (int32_t *) dst->data,
        (uint32_t) top_k->ne[0],
        (uint32_t) pool_idxs->ne[1],
        (uint32_t) pool_idxs->ne[0],
        (uint32_t) tail_idxs->ne[0],
        n_rows,
        max_rows,
        (uint32_t) k_gpu->ne[2],
        (uint32_t) k_ram->ne[1],
        n_kv_sentinel);

    const uint32_t row_u4_k = (uint32_t) (k_ram->nb[1] / 16u);
    const uint32_t row_u4_v = (uint32_t) (v_ram->nb[1] / 16u);

    qsa_kv_cache_copy_kernel<<<dim3(64, 1, 1), dim3(64, 1, 1), 0, stream>>>(
        (const uint4   *) k_ram->data,
        (const uint4   *) v_ram->data,
        (uint4         *) k_gpu->data,
        (uint4         *) v_gpu->data,
        (const int32_t *) lru_state->data,
        row_u4_k,
        row_u4_k,
        row_u4_v,
        row_u4_v);
}
