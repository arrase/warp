#pragma once

#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include "warp/cublaslt_executor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

// Single 256 B-aligned reusable device scratch layout for moe_int4_dispatch_layer_{f32,bf16}.
struct MoeInt4DispatchScratchLayout {
    MoeAlignScratchLayout align{};
    MoeInt4W4A16ScratchLayout tile{};
    MoeInt4W4A8ScratchLayout grouped{};
    MoeDispatchMode mode = MoeDispatchMode::TileOnly;
    int32_t block_m = 0;
    size_t align_offset = 0U;
    size_t slot_out_bf16_offset = 0U;
    size_t compute_offset = 0U;
    size_t compute_bytes = 0U;
    size_t total_bytes = 0U;
};

// Single 256 B-aligned reusable device scratch layout for moe_nvfp4_dispatch_layer_{f32,bf16}.
struct MoeNvfp4DispatchScratchLayout {
    MoeAlignScratchLayout align{};
    MoeNvfp4TileScratchLayout tile{};
    MoeNvfp4GroupedScratchLayout grouped{};
    MoeDispatchMode mode = MoeDispatchMode::TileOnly;
    MoeNvfp4GroupedMode grouped_mode = MoeNvfp4GroupedMode::Bf16Intermediate;
    int32_t block_m = 0;
    size_t align_offset = 0U;
    size_t slot_out_bf16_offset = 0U;
    size_t compute_offset = 0U;
    size_t compute_bytes = 0U;
    size_t total_bytes = 0U;
};

namespace detail {

[[nodiscard]] inline bool moe_dispatch_append_slice(size_t& cursor, size_t count, size_t elem_bytes,
                                                    size_t& offset_out) noexcept {
    size_t raw_bytes = 0U;
    size_t aligned_bytes = 0U;
    size_t next_cursor = 0U;
    if (!warp::checked_mul(count, elem_bytes, raw_bytes) ||
        !warp::checked_align_up_pow2(raw_bytes, kMoeScratchAlignBytes, aligned_bytes) ||
        !warp::checked_add(cursor, aligned_bytes, next_cursor)) {
        return false;
    }
    offset_out = cursor;
    cursor = next_cursor;
    return true;
}

[[nodiscard]] inline bool valid_moe_dispatch_calibration(const MoeDispatchCalibration& cal,
                                                         WarpCodec codec) noexcept {
    if (cal.sm_count <= 0 || cal.hybrid_min_avg_me <= 0LL ||
        cal.grouped_min_avg_me < cal.hybrid_min_avg_me ||
        cal.prefill_block_m != kMoeDefaultPrefillBlockM) {
        return false;
    }
    if (codec == WarpCodec::INT4_SYM_G32) {
        return cal.m_e_switch_int4 > 0LL;
    }
    if (codec == WarpCodec::NVFP4_PLANES) {
        return cal.m_e_switch_nvfp4 > 0LL;
    }
    return false;
}

} // namespace detail

// Pure-CPU scratch planner for INT4_SYM_G32 MoE layer dispatch (zero hot-path allocations).
[[nodiscard]] inline MoeInt4DispatchScratchLayout
moe_int4_dispatch_scratch_layout(int64_t m, const MoeLayerGeometry& geom,
                                 const MoeDispatchCalibration& cal) noexcept {
    if (m <= 0LL || !is_valid_moe_geometry(geom) || geom.codec != WarpCodec::INT4_SYM_G32 ||
        !detail::valid_moe_dispatch_calibration(cal, WarpCodec::INT4_SYM_G32)) {
        return {};
    }

    const int32_t block_m = kMoeDefaultPrefillBlockM;
    const MoeAlignScratchLayout align_lay =
        moe_align_scratch_layout(m, geom.num_experts, geom.top_k, block_m);
    if (align_lay.total_bytes == 0U) {
        return {};
    }

    const MoeDispatchMode mode = select_moe_dispatch_mode(m, geom, cal);
    const bool use_tile = (mode != MoeDispatchMode::GroupedOnly);
    const bool use_grouped = (mode != MoeDispatchMode::TileOnly);

    MoeInt4W4A16ScratchLayout tile_lay{};
    if (use_tile) {
        tile_lay = moe_int4_w4a16_tile_scratch_layout(m, geom.hidden_size, geom.intermediate_size,
                                                      geom.num_experts, geom.top_k, cal.sm_count);
        if (tile_lay.total_bytes == 0U) {
            return {};
        }
    }

    MoeInt4W4A8ScratchLayout grouped_lay{};
    if (use_grouped) {
        grouped_lay = moe_int4_w4a8_grouped_scratch_layout(
            m, geom.hidden_size, geom.intermediate_size, geom.num_experts, geom.top_k, block_m);
        if (grouped_lay.total_bytes == 0U) {
            return {};
        }
    }

    MoeInt4DispatchScratchLayout lay{};
    lay.align = align_lay;
    lay.tile = tile_lay;
    lay.grouped = grouped_lay;
    lay.mode = mode;
    lay.block_m = block_m;

    size_t cursor = 0U;
    if (!detail::moe_dispatch_append_slice(cursor, align_lay.total_bytes, 1U, lay.align_offset)) {
        return {};
    }

    if (mode == MoeDispatchMode::HybridSplit) {
        size_t total_pairs = 0U;
        if (size_t slot_elems = 0U;
            !warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(geom.top_k),
                               total_pairs) ||
            !warp::checked_mul(total_pairs, static_cast<size_t>(geom.hidden_size), slot_elems) ||
            !detail::moe_dispatch_append_slice(cursor, slot_elems, sizeof(uint16_t),
                                               lay.slot_out_bf16_offset)) {
            return {};
        }
        lay.compute_bytes = std::max(tile_lay.total_bytes, grouped_lay.total_bytes);
        if (!detail::moe_dispatch_append_slice(cursor, lay.compute_bytes, 1U, lay.compute_offset)) {
            return {};
        }
    } else if (mode == MoeDispatchMode::TileOnly) {
        lay.compute_bytes = tile_lay.total_bytes;
        if (!detail::moe_dispatch_append_slice(cursor, lay.compute_bytes, 1U, lay.compute_offset)) {
            return {};
        }
        lay.slot_out_bf16_offset = lay.compute_offset + tile_lay.slot_out_bf16_offset;
    } else {
        lay.compute_bytes = grouped_lay.total_bytes;
        if (!detail::moe_dispatch_append_slice(cursor, lay.compute_bytes, 1U, lay.compute_offset)) {
            return {};
        }
        lay.slot_out_bf16_offset = lay.compute_offset + grouped_lay.slot_out_bf16_offset;
    }

    lay.total_bytes = cursor;
    return lay;
}

// Pure-CPU scratch planner for NVFP4_PLANES MoE layer dispatch (zero hot-path allocations).
[[nodiscard]] inline MoeNvfp4DispatchScratchLayout
moe_nvfp4_dispatch_scratch_layout(int64_t m, const MoeLayerGeometry& geom,
                                  const MoeDispatchCalibration& cal,
                                  float fixed_mid_global_scale = 0.0F) noexcept {
    if (m <= 0LL || !is_valid_moe_geometry(geom) || geom.codec != WarpCodec::NVFP4_PLANES ||
        !detail::valid_moe_dispatch_calibration(cal, WarpCodec::NVFP4_PLANES) ||
        !std::isfinite(fixed_mid_global_scale) || fixed_mid_global_scale < 0.0F) {
        return {};
    }

    // Gate D silicon lock-in: BM = 64 beats BM = 32 across all M >= 16 (Uniform & Zipf).
    const int32_t block_m = kMoeDefaultPrefillBlockM;
    const MoeNvfp4GroupedMode grouped_mode = (fixed_mid_global_scale > 0.0F)
                                                 ? MoeNvfp4GroupedMode::DirectNvfp4Epilogue
                                                 : MoeNvfp4GroupedMode::Bf16Intermediate;

    const MoeAlignScratchLayout align_lay =
        moe_align_scratch_layout(m, geom.num_experts, geom.top_k, block_m);
    if (align_lay.total_bytes == 0U) {
        return {};
    }

    const MoeDispatchMode mode = select_moe_dispatch_mode(m, geom, cal);
    const bool use_tile = (mode != MoeDispatchMode::GroupedOnly);
    const bool use_grouped = (mode != MoeDispatchMode::TileOnly);

    MoeNvfp4TileScratchLayout tile_lay{};
    if (use_tile) {
        tile_lay = moe_nvfp4_tile_scratch_layout(m, geom.num_experts, geom.top_k, geom.hidden_size,
                                                 geom.intermediate_size, cal.sm_count);
        if (tile_lay.total_bytes == 0U) {
            return {};
        }
    }

    MoeNvfp4GroupedScratchLayout grouped_lay{};
    if (use_grouped) {
        grouped_lay =
            moe_nvfp4_grouped_scratch_layout(m, geom.num_experts, geom.top_k, geom.hidden_size,
                                             geom.intermediate_size, block_m, grouped_mode);
        if (grouped_lay.total_bytes == 0U) {
            return {};
        }
    }

    size_t total_pairs = 0U;
    size_t slot_elems = 0U;
    if (!warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(geom.top_k), total_pairs) ||
        !warp::checked_mul(total_pairs, static_cast<size_t>(geom.hidden_size), slot_elems)) {
        return {};
    }

    MoeNvfp4DispatchScratchLayout lay{};
    lay.align = align_lay;
    lay.tile = tile_lay;
    lay.grouped = grouped_lay;
    lay.mode = mode;
    lay.grouped_mode = grouped_mode;
    lay.block_m = block_m;
    lay.compute_bytes = std::max(tile_lay.total_bytes, grouped_lay.total_bytes);

    size_t cursor = 0U;
    if (!detail::moe_dispatch_append_slice(cursor, align_lay.total_bytes, 1U, lay.align_offset) ||
        !detail::moe_dispatch_append_slice(cursor, slot_elems, sizeof(uint16_t),
                                           lay.slot_out_bf16_offset) ||
        !detail::moe_dispatch_append_slice(cursor, lay.compute_bytes, 1U, lay.compute_offset)) {
        return {};
    }
    lay.total_bytes = cursor;
    return lay;
}

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Helper constructing the cached Gate E BF16 cuBLASLt algorithm key for MoE router logits.
[[nodiscard]] inline CublasLtAlgoKey make_moe_router_cublaslt_key(
    const MoeLayerGeometry& geom, CublasLtRegime regime = CublasLtRegime::Decode,
    CublasLtOutputDtype logits_dtype = CublasLtOutputDtype::BF16) noexcept {
    return CublasLtAlgoKey{
        .precision = CublasLtPrecision::BF16,
        .n = static_cast<uint64_t>(geom.num_experts),
        .k = static_cast<uint64_t>(geom.hidden_size),
        .regime = regime,
        .output_dtype = logits_dtype,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
}

// End-to-end Gate E router forward parameters (optional prenorm -> cuBLASLt BF16 -> top-K softmax).
// - When precomputed_prenorm_bf16 == nullptr: provide exactly one of x_bf16 or x_f32
//   (x_f32 requires MoeRouterPolicy::PreNormScaledSoftmax).
// - When precomputed_prenorm_bf16 != nullptr (PreNormScaledSoftmax only): skips router prenorm and
//   feeds precomputed_prenorm_bf16 directly into the BF16 router projection.
struct MoeRouterForwardParams {
    const __nv_bfloat16* x_bf16 = nullptr;
    const __nv_bfloat16* router_proj_bf16 = nullptr;
    const void* router_scale_opt = nullptr;
    MoeScaleDtype router_scale_dtype = MoeScaleDtype::F32;
    const void* per_expert_scale_opt = nullptr;
    MoeScaleDtype per_expert_scale_dtype = MoeScaleDtype::F32;
    int32_t* topk_indices_out = nullptr;
    float* topk_weights_out = nullptr;
    int64_t m = 0LL;
    MoeLayerGeometry geom{};
    CublasLtRegime cublaslt_regime = CublasLtRegime::Decode;
    CublasLtOutputDtype logits_dtype = CublasLtOutputDtype::BF16;
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    const float* x_f32 = nullptr;
    const __nv_bfloat16* precomputed_prenorm_bf16 = nullptr;
};

// Unified INT4_SYM_G32 MoE layer dispatch parameters (align -> compute -> deterministic finalize).
struct MoeInt4DispatchParams {
    const __nv_bfloat16* x_bf16 = nullptr;
    const int32_t* topk_indices = nullptr;
    const float* topk_weights = nullptr;
    MoeInt4ExpertWeights weights{};
    const MoeInt4SlotTmaDescs* d_tma_table = nullptr;
    bool tma_indexed_by_expert = false;
    int64_t m = 0LL;
    MoeLayerGeometry geom{};
    MoeDispatchCalibration cal{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    uint32_t* d_online_counts = nullptr;
    CpuColdWorklist* d_pinned_cold_worklist = nullptr;
    // Eager-stream-only (intended for HYBRID_ELASTIC eager per-layer GPU||CPU overlap); leave
    // nullptr under CUDA Graph capture.
    cudaEvent_t ev_cold_worklist_ready = nullptr;
};

// Unified NVFP4_PLANES MoE layer dispatch parameters (align -> compute -> deterministic finalize).
// Selects C2 DirectNvfp4Epilogue when fixed_mid_global_scale > 0.0f and C1 Bf16Intermediate when
// fixed_mid_global_scale == 0.0f.
struct MoeNvfp4DispatchParams {
    const __nv_bfloat16* x_bf16 = nullptr;
    const int32_t* topk_indices = nullptr;
    const float* topk_weights = nullptr;
    MoeNvfp4ExpertTable experts{};
    int64_t m = 0LL;
    MoeLayerGeometry geom{};
    MoeDispatchCalibration cal{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    float fixed_mid_global_scale = 0.0F;
    float fixed_input_global_scale = 0.0F;
    uint32_t* d_online_counts = nullptr;
    CpuColdWorklist* d_pinned_cold_worklist = nullptr;
    // Eager-stream-only (intended for HYBRID_ELASTIC eager per-layer GPU||CPU overlap); leave
    // nullptr under CUDA Graph capture.
    cudaEvent_t ev_cold_worklist_ready = nullptr;
};

// ---- Gate E Router + INT4_SYM_G32 Dispatcher (moe_dispatch.cu, sm_120) ----

[[nodiscard]] warp_status_t moe_router_forward(const CublasLtExecutor& executor,
                                               CublasLtPipelineState& pipeline,
                                               const MoeRouterForwardParams& params,
                                               cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_int4_dispatch_prepare(int64_t max_m = 64LL) noexcept;

[[nodiscard]] warp_status_t moe_int4_dispatch_layer_f32(const MoeInt4DispatchParams& params,
                                                        float* out_f32,
                                                        cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_int4_dispatch_layer_bf16(const MoeInt4DispatchParams& params,
                                                         __nv_bfloat16* out_bf16,
                                                         cudaStream_t stream) noexcept;

// Executes align + active expert compute into params.scratch[lay.slot_out_bf16_offset] without
// finalizing, allowing multi-batch prefill streaming to populate all disjoint (token, top_k) rows
// across batches and run a single deterministic ascending-k moe_weighted_finalize_* at the end.
[[nodiscard]] warp_status_t moe_int4_dispatch_slots_bf16(const MoeInt4DispatchParams& params,
                                                         __nv_bfloat16** slot_out_bf16_out,
                                                         cudaStream_t stream) noexcept;

// NVFP4_PLANES dispatcher entry points for sm_120a.

[[nodiscard]] warp_status_t moe_nvfp4_dispatch_prepare() noexcept;

[[nodiscard]] warp_status_t moe_nvfp4_dispatch_layer_f32(const MoeNvfp4DispatchParams& params,
                                                         float* out_f32,
                                                         cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_nvfp4_dispatch_layer_bf16(const MoeNvfp4DispatchParams& params,
                                                          __nv_bfloat16* out_bf16,
                                                          cudaStream_t stream) noexcept;

// Executes align + active expert compute into params.scratch[lay.slot_out_bf16_offset] without
// finalizing, allowing multi-batch prefill streaming to populate all disjoint (token, top_k) rows
// across batches and run a single deterministic ascending-k moe_weighted_finalize_* at the end.
[[nodiscard]] warp_status_t moe_nvfp4_dispatch_slots_bf16(const MoeNvfp4DispatchParams& params,
                                                          __nv_bfloat16** slot_out_bf16_out,
                                                          cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
