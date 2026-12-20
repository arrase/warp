#pragma once

#include "warp/attn/attn.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::attn {

[[nodiscard]] inline bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] inline bool is_valid_kv_table(const AttnKvTableDeviceView& kv_table) noexcept {
    return kv_table.kv_base_va != nullptr && kv_table.d_block_tables != nullptr &&
           kv_table.max_logical_blocks_per_seq > 0 && kv_table.guard_block_id > 0U &&
           is_aligned(kv_table.kv_base_va, 16U) &&
           is_aligned(kv_table.d_block_tables, alignof(uint32_t));
}

[[nodiscard]] inline bool is_valid_rope_tab(const warp::kernels::RopeTab& tab,
                                            int expected_head_dim) noexcept {
    if (tab.head_dim != expected_head_dim || tab.head_dim <= 0 || (tab.head_dim % 2) != 0 ||
        tab.rotary_pairs < 0 || tab.rotary_pairs > (tab.head_dim / 2) || tab.max_positions <= 0LL) {
        return false;
    }
    if (tab.rotary_pairs > 0) {
        return tab.lo != nullptr && tab.hi != nullptr && is_aligned(tab.lo, 8U) &&
               is_aligned(tab.hi, 8U);
    }
    return true;
}

// Exact device-side mirror of choose_attn_split_kv() in attn_split_kv_plan.cpp.
__host__ __device__ __forceinline__ int choose_attn_split_kv_device(int active_kv_len, int n_kv,
                                                                    int sm_count,
                                                                    int min_kv_per_split) noexcept {
    if (active_kv_len <= 0 || n_kv <= 0 || sm_count <= 0 || min_kv_per_split <= 0) {
        return 1;
    }
    if (active_kv_len <= min_kv_per_split) {
        return 1;
    }
    const int64_t target_ctas = int64_t{2} * static_cast<int64_t>(sm_count);
    const auto kv = static_cast<int64_t>(n_kv);
    const int64_t target_splits = (target_ctas + kv - int64_t{1}) / kv;
    const int64_t max_by_work =
        static_cast<int64_t>(active_kv_len) / static_cast<int64_t>(min_kv_per_split);
    int64_t splits = (target_splits < max_by_work) ? target_splits : max_by_work;
    constexpr auto kMaxCap = static_cast<int64_t>(kAttnMaxSplitsCap);
    if (kMaxCap < splits) {
        splits = kMaxCap;
    }
    return static_cast<int>(splits);
}

// Active key range [k_start, k_end) for one decode query at logical position q_pos over kv_len
// cached keys. Guarantees (k_end - k_start) <= compute_active_kv_len(kv_len, window_size).
__host__ __device__ __forceinline__ void compute_decode_row_kv_range(int32_t q_pos, int32_t kv_len,
                                                                     int window_size, int& k_start,
                                                                     int& k_end) noexcept {
    if (q_pos < 0 || kv_len <= 0) {
        k_start = 0;
        k_end = 0;
        return;
    }
    const int start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int end = (q_pos < kv_len) ? (q_pos + 1) : kv_len;
    k_start = (start < end) ? start : end;
    k_end = end;
}

__host__ __device__ __forceinline__ void split_kv_bounds_for_split(int k_start, int k_end,
                                                                   int split_idx, int row_splits,
                                                                   int& out_start,
                                                                   int& out_end) noexcept {
    const int total = k_end - k_start;
    if (total <= 0 || split_idx < 0 || split_idx >= row_splits || row_splits <= 0) {
        out_start = k_start;
        out_end = k_start;
        return;
    }
    const int chunk = (total + row_splits - 1) / row_splits;
    const int s = k_start + (split_idx * chunk);
    const int e = s + chunk;
    out_start = (s < k_end) ? s : k_end;
    out_end = (e < k_end) ? e : k_end;
}

// Split-KV FP32 scratch layout (sized by plan_attn_decode_scratch with max_splits = plan.num_splits):
//   partial_o:   [total_rows, n_head, max_splits, head_dim] float — NORMALIZED per-split output
//                (O_acc / l_s, or 0.0f when l_s == 0).
//   partial_lse: [total_rows, n_head, max_splits]           float — safe_lse_from_log2(m_s, l_s)
//                (m_s * ln(2) + logf(l_s), or -INFINITY when empty).
__host__ __device__ __forceinline__ size_t split_kv_lse_index(int row, int head, int split,
                                                              int n_head, int max_splits) noexcept {
    return (
        (((static_cast<size_t>(row) * static_cast<size_t>(n_head)) + static_cast<size_t>(head)) *
         static_cast<size_t>(max_splits)) +
        static_cast<size_t>(split));
}

__host__ __device__ __forceinline__ size_t split_kv_o_offset(int row, int head, int split,
                                                             int n_head, int max_splits,
                                                             int head_dim) noexcept {
    return split_kv_lse_index(row, head, split, n_head, max_splits) * static_cast<size_t>(head_dim);
}

[[nodiscard]] inline AttnSplitKvPlan
make_decode_split_kv_plan(const AttnDecodeParams& params) noexcept {
    const int max_active = compute_active_kv_len(params.max_kv_len, params.cfg.window_size);
    return plan_attn_decode_scratch(params.total_rows, params.cfg.n_head, params.cfg.head_dim,
                                    max_active, params.cfg.n_kv, params.sm_count,
                                    params.min_kv_per_split);
}

// Shared deterministic ascending-order FP32 split-KV combine (implemented in attn_dispatch.cu).
[[nodiscard]] warp_status_t
launch_attn_split_kv_combine(const float* partial_o, const float* partial_lse, __nv_bfloat16* out,
                             const int32_t* d_positions, const int32_t* d_kv_lens, int total_rows,
                             int n_head, int n_kv, int head_dim, int window_size, int sm_count,
                             int min_kv_per_split, int max_splits, cudaStream_t stream) noexcept;

// FA2 launchers for HD in {64, 128, 256} (implemented in fa2_prefill.cu / fa2_decode.cu).
[[nodiscard]] warp_status_t prepare_fa2_kernels(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t launch_fa2_prefill(const AttnPrefillParams& params,
                                               const KvBlockGeometry& geom,
                                               cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_fa2_decode(const AttnDecodeParams& params,
                                              const KvBlockGeometry& geom,
                                              const AttnSplitKvPlan& plan,
                                              cudaStream_t stream) noexcept;

// Cooperative Split-D launchers for HD == 512 (implemented in split_d_hd512_prefill.cu /
// split_d_hd512_decode.cu).
[[nodiscard]] warp_status_t prepare_split_d_hd512_kernels(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t launch_split_d_hd512_prefill(const AttnPrefillParams& params,
                                                         const KvBlockGeometry& geom,
                                                         cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_split_d_hd512_decode(const AttnDecodeParams& params,
                                                        const KvBlockGeometry& geom,
                                                        const AttnSplitKvPlan& plan,
                                                        cudaStream_t stream) noexcept;

} // namespace warp::attn
