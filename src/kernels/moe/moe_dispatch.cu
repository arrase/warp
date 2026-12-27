#include "warp/kernels/moe_dispatch.hpp"

#include "warp/checked_math.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"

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
constexpr int64_t kMaxGridY = 65535LL;
constexpr uint64_t kW4A8TileN64 = 64ULL;

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_u64(uint64_t val, uint64_t align) noexcept {
    return (val & (align - 1ULL)) == 0ULL;
}

[[nodiscard]] bool is_valid_scale_dtype(MoeScaleDtype dtype) noexcept {
    return dtype == MoeScaleDtype::BF16 || dtype == MoeScaleDtype::F32;
}

[[nodiscard]] size_t scale_align_bytes(MoeScaleDtype dtype) noexcept {
    return (dtype == MoeScaleDtype::BF16) ? alignof(__nv_bfloat16) : alignof(float);
}

[[nodiscard]] bool is_valid_moe_activation(MoeActivation act) noexcept {
    return act == MoeActivation::GeGlu || act == MoeActivation::SwiGlu;
}

[[nodiscard]] bool valid_int4_weights_for_tile(const MoeInt4ExpertWeights& w) noexcept {
    const bool has_base = (w.experts_base != nullptr);
    const bool has_ptrs = (w.d_expert_ptrs != nullptr);
    if (has_base == has_ptrs) {
        return false;
    }
    if (has_base &&
        (!is_aligned(w.experts_base, kW4A16BaseAlignBytes) || w.blob_stride_bytes == 0ULL ||
         !is_aligned_u64(w.blob_stride_bytes, kW4A16BaseAlignBytes))) {
        return false;
    }
    if (has_ptrs && !is_aligned(w.d_expert_ptrs, alignof(const void*))) {
        return false;
    }
    if (w.d_expert_slot != nullptr && !is_aligned(w.d_expert_slot, alignof(int32_t))) {
        return false;
    }
    return is_aligned_u64(w.gate_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.up_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.gate_scales_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.up_scales_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.down_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.down_scales_offset, kW4A16BaseAlignBytes);
}

[[nodiscard]] warp_status_t validate_and_align_int4_dispatch(const MoeInt4DispatchParams& params,
                                                             MoeInt4DispatchScratchLayout& lay_out,
                                                             MoeAlignWorkspace& ws_out,
                                                             cudaStream_t stream) noexcept {
    if (params.x_bf16 == nullptr || params.topk_indices == nullptr ||
        params.topk_weights == nullptr || params.m <= 0LL || params.m > kMaxI32 ||
        !is_valid_moe_geometry(params.geom) || params.geom.codec != WarpCodec::INT4_SYM_G32 ||
        !is_valid_moe_activation(params.geom.activation) || params.geom.hidden_size > kMaxI32 ||
        params.geom.intermediate_size > (kMaxI32 / 2LL) ||
        !is_aligned(params.x_bf16, kW4A16BaseAlignBytes) ||
        !is_aligned(params.topk_indices, alignof(int32_t)) ||
        !is_aligned(params.topk_weights, alignof(float))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.weights.d_expert_slot != nullptr &&
        !is_aligned(params.weights.d_expert_slot, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.weights.d_expert_ptrs != nullptr &&
        !is_aligned(params.weights.d_expert_ptrs, alignof(const void*))) {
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

    const MoeInt4DispatchScratchLayout lay =
        moe_int4_dispatch_scratch_layout(params.m, params.geom, params.cal);
    if (lay.total_bytes == 0U || params.scratch == nullptr ||
        params.scratch_bytes < lay.total_bytes ||
        !is_aligned(params.scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (lay.mode != MoeDispatchMode::GroupedOnly) {
        if (!valid_int4_weights_for_tile(params.weights) || lay.tile.max_chunks <= 0LL ||
            lay.tile.max_chunks > kMaxGridY) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (lay.mode != MoeDispatchMode::TileOnly) {
        uint64_t gu_wsc_rows = 0ULL;
        uint64_t dn_wsc_rows = 0ULL;
        const auto h_u = static_cast<uint64_t>(params.geom.hidden_size);
        const auto inter_u = static_cast<uint64_t>(params.geom.intermediate_size);
        const bool wsc_ok =
            warp::checked_mul((inter_u * uint64_t{2}) / kW4A8TileN64,
                              h_u / static_cast<uint64_t>(kInt4GemmKAlign), gu_wsc_rows) &&
            warp::checked_mul(h_u / kW4A8TileN64, inter_u / static_cast<uint64_t>(kInt4GemmKAlign),
                              dn_wsc_rows) &&
            gu_wsc_rows <= static_cast<uint64_t>(kMaxI32) &&
            dn_wsc_rows <= static_cast<uint64_t>(kMaxI32);
        if (!wsc_ok || params.d_tma_table == nullptr ||
            !is_aligned(params.d_tma_table, alignof(MoeInt4SlotTmaDescs)) ||
            (params.weights.d_expert_ptrs != nullptr && !params.tma_indexed_by_expert) ||
            lay.align.max_m_blocks > kMaxGridY || lay.align.max_padded_tokens > kMaxI32) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (lay.mode != MoeDispatchMode::GroupedOnly) {
        if (const warp_status_t smem_st = moe_int4_w4a16_tile_ensure_smem(
                params.m, params.geom.hidden_size, params.geom.intermediate_size, stream);
            smem_st != WARP_OK) {
            return smem_st;
        }
    }
    if (lay.mode != MoeDispatchMode::TileOnly) {
        if (const warp_status_t smem_st = moe_int4_w4a8_grouped_ensure_smem(
                params.geom.hidden_size, params.geom.intermediate_size, lay.align.max_m_blocks,
                params.geom.activation, stream);
            smem_st != WARP_OK) {
            return smem_st;
        }
    }

    auto* base = static_cast<uint8_t*>(params.scratch);
    void* align_scratch = base + lay.align_offset;
    MoeAlignWorkspace ws{};
    if (const warp_status_t align_st = moe_align_and_split(
            params.topk_indices, params.topk_weights, params.weights.d_expert_slot,
            params.weights.d_expert_ptrs, params.d_online_counts, params.m, params.geom.num_experts,
            params.geom.top_k, params.cal.m_e_switch_int4, lay.block_m, align_scratch,
            lay.align.total_bytes, params.d_pinned_cold_worklist, &ws, stream);
        align_st != WARP_OK) {
        return align_st;
    }
    if (params.ev_cold_worklist_ready != nullptr &&
        cudaEventRecord(params.ev_cold_worklist_ready, stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    lay_out = lay;
    ws_out = ws;
    return WARP_OK;
}

[[nodiscard]] warp_status_t
run_int4_tile_passes(const MoeInt4DispatchParams& params, const MoeInt4DispatchScratchLayout& lay,
                     const MoeAlignWorkspace& ws, MoeExpertFilter filter, void* compute_scratch,
                     __nv_bfloat16* slot_out_bf16, cudaStream_t stream) noexcept {
    auto* tile_base = static_cast<uint8_t*>(compute_scratch);
    auto* act_bf16 = reinterpret_cast<__nv_bfloat16*>(tile_base + lay.tile.act_bf16_offset);
    if (const warp_status_t st = moe_int4_w4a16_tile_gate_up_act(
            params.x_bf16, params.weights, ws, act_bf16, params.m, params.geom.hidden_size,
            params.geom.intermediate_size, params.geom.num_experts, params.geom.top_k,
            params.geom.activation, params.cal.sm_count, filter, compute_scratch,
            lay.tile.total_bytes, stream);
        st != WARP_OK) {
        return st;
    }
    return moe_int4_w4a16_tile_down(act_bf16, params.weights, ws, slot_out_bf16, params.m,
                                    params.geom.hidden_size, params.geom.intermediate_size,
                                    params.geom.num_experts, params.geom.top_k, params.cal.sm_count,
                                    filter, compute_scratch, lay.tile.total_bytes, stream);
}

[[nodiscard]] warp_status_t
run_int4_grouped_passes(const MoeInt4DispatchParams& params,
                        const MoeInt4DispatchScratchLayout& lay, const MoeAlignWorkspace& ws,
                        MoeExpertFilter filter, int64_t m_e_switch, void* compute_scratch,
                        __nv_bfloat16* slot_out_bf16, cudaStream_t stream) noexcept {
    auto* grp_base = static_cast<uint8_t*>(compute_scratch);
    auto* act1_codes = reinterpret_cast<int8_t*>(grp_base + lay.grouped.act1_codes_offset);
    auto* act1_scales = reinterpret_cast<float*>(grp_base + lay.grouped.act1_scales_offset);
    auto* act2_codes = reinterpret_cast<int8_t*>(grp_base + lay.grouped.act2_codes_offset);
    auto* act2_scales = reinterpret_cast<float*>(grp_base + lay.grouped.act2_scales_offset);
    if (const warp_status_t st = moe_permute_act_q8_g32_bf16(
            params.x_bf16, ws, act1_codes, act1_scales, params.m, params.geom.hidden_size,
            params.geom.top_k, lay.block_m, filter, m_e_switch, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = moe_int4_w4a8_grouped_gate_up_act(
            act1_codes, act1_scales, params.weights, params.d_tma_table,
            params.tma_indexed_by_expert, ws, act2_codes, act2_scales, params.geom.hidden_size,
            params.geom.intermediate_size, lay.block_m, params.geom.activation, filter, m_e_switch,
            stream);
        st != WARP_OK) {
        return st;
    }
    return moe_int4_w4a8_grouped_down(act2_codes, act2_scales, params.weights, params.d_tma_table,
                                      params.tma_indexed_by_expert, ws, slot_out_bf16, params.m,
                                      params.geom.hidden_size, params.geom.intermediate_size,
                                      params.geom.top_k, lay.block_m, filter, m_e_switch, stream);
}

template <typename DstT>
[[nodiscard]] warp_status_t run_int4_dispatch_layer(const MoeInt4DispatchParams& params, DstT* out,
                                                    cudaStream_t stream) noexcept {
    if (out == nullptr || !is_aligned(out, alignof(DstT))) {
        return WARP_ERR_INVALID_ARG;
    }
    MoeInt4DispatchScratchLayout lay{};
    MoeAlignWorkspace ws{};
    if (const warp_status_t st = validate_and_align_int4_dispatch(params, lay, ws, stream);
        st != WARP_OK) {
        return st;
    }

    auto* base = static_cast<uint8_t*>(params.scratch);
    void* compute_scratch = base + lay.compute_offset;
    auto* slot_out_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.slot_out_bf16_offset);

    if (lay.mode == MoeDispatchMode::TileOnly) {
        if constexpr (std::is_same_v<DstT, float>) {
            return moe_int4_w4a16_tile_layer_f32(
                params.x_bf16, params.topk_indices, params.topk_weights, params.weights, ws, out,
                params.m, params.geom.hidden_size, params.geom.intermediate_size,
                params.geom.num_experts, params.geom.top_k, params.geom.activation,
                params.cal.sm_count, MoeExpertFilter::AllResident, compute_scratch,
                lay.tile.total_bytes, stream);
        } else {
            return moe_int4_w4a16_tile_layer_bf16(
                params.x_bf16, params.topk_indices, params.topk_weights, params.weights, ws, out,
                params.m, params.geom.hidden_size, params.geom.intermediate_size,
                params.geom.num_experts, params.geom.top_k, params.geom.activation,
                params.cal.sm_count, MoeExpertFilter::AllResident, compute_scratch,
                lay.tile.total_bytes, stream);
        }
    }

    if (lay.mode == MoeDispatchMode::GroupedOnly) {
        if constexpr (std::is_same_v<DstT, float>) {
            return moe_int4_w4a8_grouped_layer_f32(
                params.x_bf16, params.topk_indices, params.topk_weights, params.weights,
                params.d_tma_table, params.tma_indexed_by_expert, ws, out, params.m,
                params.geom.hidden_size, params.geom.intermediate_size, params.geom.num_experts,
                params.geom.top_k, lay.block_m, params.geom.activation,
                MoeExpertFilter::AllResident, 0LL, compute_scratch, lay.grouped.total_bytes,
                stream);
        } else {
            return moe_int4_w4a8_grouped_layer_bf16(
                params.x_bf16, params.topk_indices, params.topk_weights, params.weights,
                params.d_tma_table, params.tma_indexed_by_expert, ws, out, params.m,
                params.geom.hidden_size, params.geom.intermediate_size, params.geom.num_experts,
                params.geom.top_k, lay.block_m, params.geom.activation,
                MoeExpertFilter::AllResident, 0LL, compute_scratch, lay.grouped.total_bytes,
                stream);
        }
    }

    // Hybrid per-expert M_e split: SmallOnly in W4A16 + LargeOnly in W4A8 -> single finalize.
    if (const warp_status_t st = run_int4_tile_passes(params, lay, ws, MoeExpertFilter::SmallOnly,
                                                      compute_scratch, slot_out_bf16, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = run_int4_grouped_passes(
            params, lay, ws, MoeExpertFilter::LargeOnly, params.cal.m_e_switch_int4,
            compute_scratch, slot_out_bf16, stream);
        st != WARP_OK) {
        return st;
    }

    if constexpr (std::is_same_v<DstT, float>) {
        return moe_weighted_finalize_f32(slot_out_bf16, params.topk_indices, params.topk_weights,
                                         params.weights.d_expert_slot, params.weights.d_expert_ptrs,
                                         out, params.m, params.geom.hidden_size,
                                         params.geom.num_experts, params.geom.top_k, stream);
    } else {
        return moe_weighted_finalize_bf16(
            slot_out_bf16, params.topk_indices, params.topk_weights, params.weights.d_expert_slot,
            params.weights.d_expert_ptrs, out, params.m, params.geom.hidden_size,
            params.geom.num_experts, params.geom.top_k, stream);
    }
}

[[nodiscard]] bool validate_router_forward_inputs(const MoeRouterForwardParams& params,
                                                  bool is_prenorm, bool use_precomputed) noexcept {
    if (params.router_proj_bf16 == nullptr || params.topk_indices_out == nullptr ||
        params.topk_weights_out == nullptr || params.m <= 0LL || params.m > kMaxI32 ||
        !is_valid_moe_geometry(params.geom) || params.geom.hidden_size > kMaxI32 ||
        (params.logits_dtype != CublasLtOutputDtype::BF16 &&
         params.logits_dtype != CublasLtOutputDtype::FP32) ||
        (params.cublaslt_regime != CublasLtRegime::Decode &&
         params.cublaslt_regime != CublasLtRegime::Prefill) ||
        !is_aligned(params.topk_indices_out, alignof(int32_t)) ||
        !is_aligned(params.topk_weights_out, alignof(float))) {
        return false;
    }

    const bool has_bf16 = (params.x_bf16 != nullptr);
    const bool has_f32 = (params.x_f32 != nullptr);
    if (has_bf16 && has_f32) {
        return false;
    }
    if (use_precomputed) {
        if (!is_prenorm || !is_aligned(params.precomputed_prenorm_bf16, alignof(__nv_bfloat16))) {
            return false;
        }
    } else {
        if (has_bf16 == has_f32) {
            return false;
        }
        if (has_f32 && (!is_prenorm || !is_aligned(params.x_f32, alignof(float)))) {
            return false;
        }
        if (has_bf16 && !is_aligned(params.x_bf16, alignof(__nv_bfloat16))) {
            return false;
        }
        if (is_prenorm &&
            (params.router_scale_opt == nullptr ||
             !is_valid_scale_dtype(params.router_scale_dtype) ||
             !is_aligned(params.router_scale_opt, scale_align_bytes(params.router_scale_dtype)))) {
            return false;
        }
    }
    if (params.per_expert_scale_opt != nullptr &&
        (!is_valid_scale_dtype(params.per_expert_scale_dtype) ||
         !is_aligned(params.per_expert_scale_opt,
                     scale_align_bytes(params.per_expert_scale_dtype)))) {
        return false;
    }
    return true;
}

} // namespace

warp_status_t moe_router_forward(const CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                                 const MoeRouterForwardParams& params,
                                 cudaStream_t stream) noexcept {
    const bool is_prenorm = (params.geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax);
    const bool use_precomputed = (params.precomputed_prenorm_bf16 != nullptr);
    if (!validate_router_forward_inputs(params, is_prenorm, use_precomputed)) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool fp32_logits = (params.logits_dtype == CublasLtOutputDtype::FP32);
    const MoeRouterScratchLayout lay =
        moe_router_scratch_layout(params.m, params.geom, fp32_logits);
    if (lay.total_bytes == 0U || params.scratch == nullptr ||
        params.scratch_bytes < lay.total_bytes ||
        !is_aligned(params.scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* scratch_bytes_ptr = static_cast<std::byte*>(params.scratch);
    auto* normed_bf16 = reinterpret_cast<__nv_bfloat16*>(scratch_bytes_ptr + lay.normed_offset);
    std::byte* logits_bytes = scratch_bytes_ptr + lay.logits_offset;

    const std::byte* gemm_act = nullptr;
    if (use_precomputed) {
        gemm_act = reinterpret_cast<const std::byte*>(params.precomputed_prenorm_bf16);
    } else if (is_prenorm) {
        gemm_act = scratch_bytes_ptr + lay.normed_offset;
    } else {
        gemm_act = reinterpret_cast<const std::byte*>(params.x_bf16);
    }

    const CublasLtAlgoKey key =
        make_moe_router_cublaslt_key(params.geom, params.cublaslt_regime, params.logits_dtype);
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(params.m),
        .weight = reinterpret_cast<const std::byte*>(params.router_proj_bf16),
        .activation = gemm_act,
        .output = logits_bytes,
    };

    // Atomic pre-validation so invalid cuBLASLt state/operands reject before writing scratch.
    if (!pipeline.valid()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::optional<CublasLtAlgoEntry> entry = executor.cache().find(key);
    if (!entry.has_value()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t val_st =
            validate_cublaslt_operands(key, ops, pipeline.workspace(), pipeline.workspace_bytes(),
                                       entry->required_workspace_bytes);
        val_st != WARP_OK) {
        return val_st;
    }

    if (is_prenorm && !use_precomputed) {
        const warp_status_t norm_st =
            (params.x_f32 != nullptr)
                ? moe_router_prenorm_scale_f32(params.x_f32, params.router_scale_opt,
                                               params.router_scale_dtype, normed_bf16, params.m,
                                               static_cast<int32_t>(params.geom.hidden_size),
                                               params.geom.router_rms_eps, stream)
                : moe_router_prenorm_scale_bf16(params.x_bf16, params.router_scale_opt,
                                                params.router_scale_dtype, normed_bf16, params.m,
                                                params.geom.hidden_size, params.geom.router_rms_eps,
                                                stream);
        if (norm_st != WARP_OK) {
            return norm_st;
        }
    }

    if (const warp_status_t gemm_st = executor.execute(pipeline, key, ops, stream);
        gemm_st != WARP_OK) {
        return gemm_st;
    }

    if (fp32_logits) {
        return moe_router_topk_softmax_f32(
            reinterpret_cast<const float*>(logits_bytes), params.per_expert_scale_opt,
            params.per_expert_scale_dtype, params.topk_indices_out, params.topk_weights_out,
            params.m, params.geom.num_experts, params.geom.top_k, params.geom.router_policy,
            params.geom.norm_topk_prob, stream);
    }
    return moe_router_topk_softmax_f32(
        reinterpret_cast<const __nv_bfloat16*>(logits_bytes), params.per_expert_scale_opt,
        params.per_expert_scale_dtype, params.topk_indices_out, params.topk_weights_out, params.m,
        params.geom.num_experts, params.geom.top_k, params.geom.router_policy,
        params.geom.norm_topk_prob, stream);
}

warp_status_t moe_int4_dispatch_prepare(int64_t max_m) noexcept {
    if (max_m <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = moe_int4_w4a16_tile_prepare(max_m); st != WARP_OK) {
        return st;
    }
    return moe_int4_w4a8_grouped_prepare();
}

warp_status_t moe_int4_dispatch_layer_f32(const MoeInt4DispatchParams& params, float* out_f32,
                                          cudaStream_t stream) noexcept {
    return run_int4_dispatch_layer<float>(params, out_f32, stream);
}

warp_status_t moe_int4_dispatch_layer_bf16(const MoeInt4DispatchParams& params,
                                           __nv_bfloat16* out_bf16, cudaStream_t stream) noexcept {
    return run_int4_dispatch_layer<__nv_bfloat16>(params, out_bf16, stream);
}

warp_status_t moe_int4_dispatch_slots_bf16(const MoeInt4DispatchParams& params,
                                           __nv_bfloat16** slot_out_bf16_out,
                                           cudaStream_t stream) noexcept {
    if (slot_out_bf16_out == nullptr || params.d_pinned_cold_worklist != nullptr ||
        params.ev_cold_worklist_ready != nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    MoeInt4DispatchScratchLayout lay{};
    MoeAlignWorkspace ws{};
    if (const warp_status_t st = validate_and_align_int4_dispatch(params, lay, ws, stream);
        st != WARP_OK) {
        return st;
    }

    auto* base = static_cast<uint8_t*>(params.scratch);
    void* compute_scratch = base + lay.compute_offset;
    auto* slot_out_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.slot_out_bf16_offset);
    *slot_out_bf16_out = slot_out_bf16;

    if (lay.mode == MoeDispatchMode::TileOnly) {
        return run_int4_tile_passes(params, lay, ws, MoeExpertFilter::AllResident, compute_scratch,
                                    slot_out_bf16, stream);
    }
    if (lay.mode == MoeDispatchMode::GroupedOnly) {
        return run_int4_grouped_passes(params, lay, ws, MoeExpertFilter::AllResident, 0LL,
                                       compute_scratch, slot_out_bf16, stream);
    }
    if (const warp_status_t st = run_int4_tile_passes(params, lay, ws, MoeExpertFilter::SmallOnly,
                                                      compute_scratch, slot_out_bf16, stream);
        st != WARP_OK) {
        return st;
    }
    return run_int4_grouped_passes(params, lay, ws, MoeExpertFilter::LargeOnly,
                                   params.cal.m_e_switch_int4, compute_scratch, slot_out_bf16,
                                   stream);
}

} // namespace warp::kernels
