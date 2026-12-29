#include "warp/kernels/moe_dispatch.hpp"

#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_valid_moe_activation(MoeActivation act) noexcept {
    return act == MoeActivation::SwiGlu || act == MoeActivation::GeGlu;
}

[[nodiscard]] bool valid_nvfp4_expert_table(const MoeNvfp4ExpertTable& experts) noexcept {
    if (experts.d_experts_scales == nullptr || !is_aligned(experts.d_experts_scales, 4U)) {
        return false;
    }
    if (experts.d_expert_ptrs != nullptr) {
        if (!is_aligned(experts.d_expert_ptrs, alignof(const uint8_t*))) {
            return false;
        }
    } else {
        if (experts.experts_base == nullptr || !is_aligned(experts.experts_base, 16U) ||
            experts.blob_stride_bytes == 0ULL || (experts.blob_stride_bytes & 15ULL) != 0ULL) {
            return false;
        }
    }
    if (experts.d_expert_slot != nullptr && !is_aligned(experts.d_expert_slot, alignof(int32_t))) {
        return false;
    }
    return ((experts.gate_codes_offset & 15ULL) == 0ULL) &&
           ((experts.up_codes_offset & 15ULL) == 0ULL) &&
           ((experts.gate_scales_offset & 15ULL) == 0ULL) &&
           ((experts.up_scales_offset & 15ULL) == 0ULL) &&
           ((experts.down_codes_offset & 15ULL) == 0ULL) &&
           ((experts.down_scales_offset & 15ULL) == 0ULL);
}

[[nodiscard]] warp_status_t run_nvfp4_dispatch_to_slots(const MoeNvfp4DispatchParams& params,
                                                        __nv_bfloat16*& slot_out_bf16_out,
                                                        cudaStream_t stream) noexcept {
    if (params.x_bf16 == nullptr || params.topk_indices == nullptr ||
        params.topk_weights == nullptr || params.m <= 0LL || params.m > kMaxI32 ||
        !is_valid_moe_geometry(params.geom) || params.geom.codec != WarpCodec::NVFP4_PLANES ||
        !is_valid_moe_activation(params.geom.activation) || params.geom.hidden_size > kMaxI32 ||
        params.geom.intermediate_size > (kMaxI32 / 2LL) ||
        !valid_nvfp4_expert_table(params.experts) || !is_aligned(params.x_bf16, 16U) ||
        !is_aligned(params.topk_indices, alignof(int32_t)) ||
        !is_aligned(params.topk_weights, alignof(float)) ||
        !std::isfinite(params.fixed_mid_global_scale) || params.fixed_mid_global_scale < 0.0F ||
        !std::isfinite(params.fixed_input_global_scale) || params.fixed_input_global_scale < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_online_counts != nullptr &&
        !is_aligned(params.d_online_counts, alignof(uint32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_pinned_cold_worklist != nullptr) {
        if (!is_aligned(params.d_pinned_cold_worklist, alignof(CpuColdWorklist)) ||
            params.m > static_cast<int64_t>(kMoeMaxColdTokens) ||
            params.geom.top_k > kMoeMaxColdTopK) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const MoeNvfp4DispatchScratchLayout lay = moe_nvfp4_dispatch_scratch_layout(
        params.m, params.geom, params.cal, params.fixed_mid_global_scale);
    if (lay.total_bytes == 0U || params.scratch == nullptr ||
        params.scratch_bytes < lay.total_bytes ||
        !is_aligned(params.scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* base = static_cast<uint8_t*>(params.scratch);
    void* align_scratch = base + lay.align_offset;
    auto* slot_out_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.slot_out_bf16_offset);
    void* compute_scratch = base + lay.compute_offset;

    const auto* expert_ptrs_void =
        reinterpret_cast<const void* const*>(params.experts.d_expert_ptrs);

    MoeAlignWorkspace ws{};
    if (const warp_status_t align_st = moe_align_and_split(
            params.topk_indices, params.topk_weights, params.experts.d_expert_slot,
            expert_ptrs_void, params.d_online_counts, params.m, params.geom.num_experts,
            params.geom.top_k, params.cal.m_e_switch_nvfp4, lay.block_m, align_scratch,
            lay.align.total_bytes, params.d_pinned_cold_worklist, &ws, stream);
        align_st != WARP_OK) {
        return align_st;
    }
    if (params.ev_cold_worklist_ready != nullptr &&
        cudaEventRecord(params.ev_cold_worklist_ready, stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    if (lay.mode != MoeDispatchMode::GroupedOnly) {
        const bool only_small = (lay.mode == MoeDispatchMode::HybridSplit);
        if (const warp_status_t tile_st = moe_nvfp4_w4a16_tile_layer(
                params.x_bf16, params.experts, ws, slot_out_bf16, params.m, params.geom.hidden_size,
                params.geom.intermediate_size, params.geom.num_experts, params.geom.top_k,
                params.geom.activation, params.cal.sm_count, only_small, compute_scratch,
                lay.tile.total_bytes, stream);
            tile_st != WARP_OK) {
            return tile_st;
        }
    }

    if (lay.mode != MoeDispatchMode::TileOnly) {
        const bool only_large = (lay.mode == MoeDispatchMode::HybridSplit);
        if (const warp_status_t grp_st = moe_nvfp4_w4a4_grouped_layer(
                params.x_bf16, params.experts, ws, slot_out_bf16, params.m, params.geom.hidden_size,
                params.geom.intermediate_size, params.geom.num_experts, params.geom.top_k,
                params.geom.activation, lay.grouped_mode, lay.block_m, only_large, compute_scratch,
                lay.grouped.total_bytes, stream, params.fixed_mid_global_scale,
                params.fixed_input_global_scale);
            grp_st != WARP_OK) {
            return grp_st;
        }
    }

    slot_out_bf16_out = slot_out_bf16;
    return WARP_OK;
}

template <typename DstT>
[[nodiscard]] warp_status_t run_nvfp4_dispatch_layer(const MoeNvfp4DispatchParams& params,
                                                     DstT* out, cudaStream_t stream) noexcept {
    if (out == nullptr || !is_aligned(out, alignof(DstT))) {
        return WARP_ERR_INVALID_ARG;
    }

    __nv_bfloat16* slot_out_bf16 = nullptr;
    if (const warp_status_t st = run_nvfp4_dispatch_to_slots(params, slot_out_bf16, stream);
        st != WARP_OK) {
        return st;
    }

    const auto* expert_ptrs_void =
        reinterpret_cast<const void* const*>(params.experts.d_expert_ptrs);
    if constexpr (std::is_same_v<DstT, float>) {
        return moe_weighted_finalize_f32(slot_out_bf16, params.topk_indices, params.topk_weights,
                                         params.experts.d_expert_slot, expert_ptrs_void, out,
                                         params.m, params.geom.hidden_size, params.geom.num_experts,
                                         params.geom.top_k, stream);
    } else {
        return moe_weighted_finalize_bf16(slot_out_bf16, params.topk_indices, params.topk_weights,
                                          params.experts.d_expert_slot, expert_ptrs_void, out,
                                          params.m, params.geom.hidden_size,
                                          params.geom.num_experts, params.geom.top_k, stream);
    }
}

} // namespace

warp_status_t moe_nvfp4_dispatch_prepare() noexcept {
    if (const warp_status_t st = moe_nvfp4_w4a16_tile_prepare(); st != WARP_OK) {
        return st;
    }
    return moe_nvfp4_w4a4_grouped_prepare();
}

warp_status_t moe_nvfp4_dispatch_layer_f32(const MoeNvfp4DispatchParams& params, float* out_f32,
                                           cudaStream_t stream) noexcept {
    return run_nvfp4_dispatch_layer<float>(params, out_f32, stream);
}

warp_status_t moe_nvfp4_dispatch_layer_bf16(const MoeNvfp4DispatchParams& params,
                                            __nv_bfloat16* out_bf16, cudaStream_t stream) noexcept {
    return run_nvfp4_dispatch_layer<__nv_bfloat16>(params, out_bf16, stream);
}

warp_status_t moe_nvfp4_dispatch_slots_bf16(const MoeNvfp4DispatchParams& params,
                                            __nv_bfloat16** slot_out_bf16_out,
                                            cudaStream_t stream) noexcept {
    if (slot_out_bf16_out == nullptr || params.d_pinned_cold_worklist != nullptr ||
        params.ev_cold_worklist_ready != nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    __nv_bfloat16* slot_out_bf16 = nullptr;
    if (const warp_status_t st = run_nvfp4_dispatch_to_slots(params, slot_out_bf16, stream);
        st != WARP_OK) {
        return st;
    }
    *slot_out_bf16_out = slot_out_bf16;
    return WARP_OK;
}

} // namespace warp::kernels
