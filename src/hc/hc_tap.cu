#include "hc_internal.cuh"

#include "warp/hc/hc.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace warp::hc {
namespace {

using detail::is_aligned;
using detail::kBlockThreads;
using kernels::launch_pdl;
using kernels::pdl_launch_dependents;
using kernels::pdl_wait;

__global__ void __launch_bounds__(1)
    hc_layer_tap_reset_kernel(LayerTapGpuMeta* meta, int32_t prefill_len, int32_t min_pos,
                              int32_t ctx_rows) {
    pdl_wait();

    meta->min_pos = min_pos;
    meta->ctx_rows = ctx_rows;
    meta->prefill_len = prefill_len;
    meta->decode_rows = 0;

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    hc_layer_tap_commit_copy_kernel(__nv_bfloat16* prefill_lane, const __nv_bfloat16* decode_lane,
                                    const LayerTapGpuMeta* meta, const int32_t* d_accept_count,
                                    int32_t decode_row_offset, int32_t max_accept_count,
                                    uint32_t prefill_lane_capacity, uint32_t decode_lane_capacity,
                                    uint32_t hidden_size) {
    pdl_wait();

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const uint64_t slot = static_cast<uint64_t>(blockIdx.y);
    const int32_t raw_accept = *d_accept_count;
    const int32_t accept = max(0, min(raw_accept, max_accept_count));
    const auto cap_i64 = static_cast<int64_t>(prefill_lane_capacity);
    const int64_t first_r =
        (static_cast<int64_t>(accept) > cap_i64) ? (static_cast<int64_t>(accept) - cap_i64) : 0LL;

    if (static_cast<int64_t>(r) < first_r || r >= accept) {
        pdl_launch_dependents();
        return;
    }

    const int64_t old_prefill_len = static_cast<int64_t>(meta->prefill_len);
    const uint64_t dst_row = static_cast<uint64_t>(old_prefill_len + static_cast<int64_t>(r)) %
                             static_cast<uint64_t>(prefill_lane_capacity);
    const uint64_t src_row = static_cast<uint64_t>(decode_row_offset + r);
    const uint64_t hidden_u64 = static_cast<uint64_t>(hidden_size);

    const uint64_t src_base =
        ((slot * static_cast<uint64_t>(decode_lane_capacity)) + src_row) * hidden_u64;
    const uint64_t dst_base =
        ((slot * static_cast<uint64_t>(prefill_lane_capacity)) + dst_row) * hidden_u64;

    const auto* src_u4 = reinterpret_cast<const uint4*>(decode_lane + src_base);
    auto* dst_u4 = reinterpret_cast<uint4*>(prefill_lane + dst_base);
    const uint64_t n_vecs = hidden_u64 >> 3U;

    for (uint64_t v = static_cast<uint64_t>(threadIdx.x); v < n_vecs;
         v += static_cast<uint64_t>(kBlockThreads)) {
        dst_u4[v] = src_u4[v];
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(1)
    hc_layer_tap_commit_meta_kernel(LayerTapGpuMeta* meta, const int32_t* d_accept_count,
                                    int32_t max_accept_count, uint32_t prefill_lane_capacity) {
    pdl_wait();

    const int32_t raw_accept = *d_accept_count;
    const int32_t accept = max(0, min(raw_accept, max_accept_count));
    const int64_t new_prefill_len =
        static_cast<int64_t>(meta->prefill_len) + static_cast<int64_t>(accept);
    const auto cap_i64 = static_cast<int64_t>(prefill_lane_capacity);
    const int64_t window_min = (new_prefill_len > cap_i64) ? (new_prefill_len - cap_i64) : 0LL;
    const int64_t old_min = static_cast<int64_t>(meta->min_pos);
    const int64_t new_min_pos = (window_min > old_min) ? window_min : old_min;
    const int64_t new_ctx_rows = new_prefill_len - new_min_pos;

    meta->min_pos = static_cast<int32_t>(new_min_pos);
    meta->ctx_rows = static_cast<int32_t>(new_ctx_rows);
    meta->prefill_len = static_cast<int32_t>(new_prefill_len);
    meta->decode_rows = 0;

    pdl_launch_dependents();
}

} // namespace

warp_status_t layer_tap_reset_gpu(void* tap_base_va, const LayerTapConfig& cfg, int32_t prefill_len,
                                  int32_t min_pos, cudaStream_t stream) noexcept {
    LayerTapLayout layout{};
    if (compute_layer_tap_layout(cfg, layout) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (tap_base_va == nullptr || !is_aligned(tap_base_va, kHcScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (prefill_len < 0 || min_pos < 0 || min_pos > prefill_len) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto cap_i64 = static_cast<int64_t>(cfg.prefill_lane_capacity);
    const auto prefill_i64 = static_cast<int64_t>(prefill_len);
    const int64_t window_min = (prefill_i64 > cap_i64) ? (prefill_i64 - cap_i64) : 0LL;
    const int64_t eff_min = std::max<int64_t>(static_cast<int64_t>(min_pos), window_min);
    const int64_t ctx_rows = prefill_i64 - eff_min;

    auto* base_bytes = static_cast<std::byte*>(tap_base_va);
    auto* meta = reinterpret_cast<LayerTapGpuMeta*>(base_bytes + layout.meta_offset);
    return launch_pdl(hc_layer_tap_reset_kernel, dim3(1U), dim3(1U), 0U, stream, meta, prefill_len,
                      static_cast<int32_t>(eff_min), static_cast<int32_t>(ctx_rows));
}

warp_status_t layer_tap_commit_gpu(const LayerTapCommitParams& params,
                                   cudaStream_t stream) noexcept {
    LayerTapLayout layout{};
    if (compute_layer_tap_layout(params.cfg, layout) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.tap_base_va == nullptr || !is_aligned(params.tap_base_va, kHcScratchAlignBytes) ||
        params.d_accept_count == nullptr || !is_aligned(params.d_accept_count, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.decode_row_offset < 0 || params.max_accept_count <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if ((static_cast<int64_t>(params.decode_row_offset) +
         static_cast<int64_t>(params.max_accept_count)) >
        static_cast<int64_t>(params.cfg.decode_lane_capacity)) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* base_bytes = static_cast<std::byte*>(params.tap_base_va);
    auto* prefill_lane = reinterpret_cast<__nv_bfloat16*>(base_bytes + layout.prefill_lane_offset);
    const auto* decode_lane =
        reinterpret_cast<const __nv_bfloat16*>(base_bytes + layout.decode_lane_offset);
    auto* meta = reinterpret_cast<LayerTapGpuMeta*>(base_bytes + layout.meta_offset);

    const dim3 copy_grid(static_cast<uint32_t>(params.max_accept_count), params.cfg.num_tap_layers);
    if (const warp_status_t copy_st = launch_pdl(
            hc_layer_tap_commit_copy_kernel, copy_grid, dim3(kBlockThreads), 0U, stream,
            prefill_lane, decode_lane, meta, params.d_accept_count, params.decode_row_offset,
            params.max_accept_count, params.cfg.prefill_lane_capacity,
            params.cfg.decode_lane_capacity, params.cfg.hidden_size);
        copy_st != WARP_OK) {
        return copy_st;
    }

    return launch_pdl(hc_layer_tap_commit_meta_kernel, dim3(1U), dim3(1U), 0U, stream, meta,
                      params.d_accept_count, params.max_accept_count,
                      params.cfg.prefill_lane_capacity);
}

} // namespace warp::hc
