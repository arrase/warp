#pragma once

#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/moe_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

inline constexpr int32_t kMoeTileSmallMCols = 8;
inline constexpr int32_t kMoeTileMediumMCols = 16;

// Selects which resident experts execute (used by per-expert M_e hybrid dispatch).
enum class MoeExpertFilter : uint8_t {
    AllResident = 0U,
    SmallOnly = 1U,
    LargeOnly = 2U,
};

// Trivially-copyable per-expert INT4_SYM_G32 SoA addressing descriptor.
// Exactly one of experts_base (VA_MoE compact hot-slot addressing: base + slot * blob_stride)
// or d_expert_ptrs (per-expert device pointer table) must be non-null.
struct MoeInt4ExpertWeights {
    const void* experts_base = nullptr;
    const void* const* d_expert_ptrs = nullptr;
    const int32_t* d_expert_slot = nullptr;
    uint64_t blob_stride_bytes = 0ULL;
    uint64_t gate_codes_offset = 0ULL;
    uint64_t up_codes_offset = 0ULL;
    uint64_t gate_scales_offset = 0ULL;
    uint64_t up_scales_offset = 0ULL;
    uint64_t down_codes_offset = 0ULL;
    uint64_t down_scales_offset = 0ULL;
};

static_assert(std::is_trivially_copyable_v<MoeInt4ExpertWeights>);

[[nodiscard]] inline MoeInt4ExpertWeights
make_moe_int4_expert_weights(const MoeExpertBlobLayout& layout, const void* experts_base,
                             const int32_t* d_expert_slot = nullptr,
                             const void* const* d_expert_ptrs = nullptr) noexcept {
    return MoeInt4ExpertWeights{
        .experts_base = experts_base,
        .d_expert_ptrs = d_expert_ptrs,
        .d_expert_slot = d_expert_slot,
        .blob_stride_bytes = layout.blob_stride_bytes,
        .gate_codes_offset = layout.planes.gate_codes_offset,
        .up_codes_offset = layout.planes.up_codes_offset,
        .gate_scales_offset = layout.planes.gate_scales_offset,
        .up_scales_offset = layout.planes.up_scales_offset,
        .down_codes_offset = layout.planes.down_codes_offset,
        .down_scales_offset = layout.planes.down_scales_offset,
    };
}

// 256 B-aligned scratch layout for moe_int4_w4a16_tile_* kernels (zero hot-path mallocs).
struct MoeInt4W4A16ScratchLayout {
    int32_t m_cols = 0;
    int64_t max_chunks = 0LL;
    int ks_gate_up = 0;
    int ks_down = 0;
    size_t num_chunks_offset = 0U;
    size_t work_expert_offset = 0U;
    size_t work_m_off_offset = 0U;
    size_t work_m_cnt_offset = 0U;
    size_t act_bf16_offset = 0U;
    size_t slot_out_bf16_offset = 0U;
    size_t partial_f32_offset = 0U;
    size_t total_bytes = 0U;
};

// 256 B-aligned scratch layout for moe_int4_w4a8_grouped_* kernels (128 B TMA alignment).
struct MoeInt4W4A8ScratchLayout {
    int64_t max_m_blocks = 0LL;
    int64_t max_padded_tokens = 0LL;
    size_t act1_codes_offset = 0U;
    size_t act1_scales_offset = 0U;
    size_t act2_codes_offset = 0U;
    size_t act2_scales_offset = 0U;
    size_t slot_out_bf16_offset = 0U;
    size_t total_bytes = 0U;
};

namespace detail {

[[nodiscard]] inline bool moe_int4_append_slice(size_t& cursor, size_t count, size_t elem_bytes,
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

} // namespace detail

[[nodiscard]] inline MoeInt4W4A16ScratchLayout
moe_int4_w4a16_tile_scratch_layout(int64_t m, int64_t hidden_size, int64_t intermediate_size,
                                   int32_t num_experts, int32_t top_k, int sm_count) noexcept {
    if (m <= 0LL || hidden_size <= 0LL || intermediate_size <= 0LL ||
        intermediate_size > (std::numeric_limits<int64_t>::max() / 2LL) ||
        (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL || num_experts <= 0 ||
        num_experts > kMoeMaxExperts || top_k <= 0 || top_k > num_experts || top_k > kMoeMaxTopK ||
        sm_count <= 0) {
        return {};
    }

    const int32_t m_cols =
        (m <= static_cast<int64_t>(kMoeTileSmallMCols)) ? kMoeTileSmallMCols : kMoeTileMediumMCols;
    const int64_t max_chunks = moe_max_m_blocks(m, num_experts, top_k, m_cols);
    if (max_chunks <= 0LL) {
        return {};
    }

    size_t total_pairs = 0U;
    if (!warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(top_k), total_pairs)) {
        return {};
    }

    const int64_t n_gu = intermediate_size * 2LL;
    const int ks_gu = choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, n_gu, hidden_size, sm_count);
    const int ks_dn =
        choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, hidden_size, intermediate_size, sm_count);

    size_t act_elems = 0U;
    size_t slot_elems = 0U;
    size_t gu_elems = 0U;
    size_t gu_partial_elems = 0U;
    size_t dn_partial_elems = 0U;
    if (!warp::checked_mul(total_pairs, static_cast<size_t>(intermediate_size), act_elems) ||
        !warp::checked_mul(total_pairs, static_cast<size_t>(hidden_size), slot_elems) ||
        !warp::checked_mul(total_pairs, static_cast<size_t>(n_gu), gu_elems) ||
        !warp::checked_mul(static_cast<size_t>(ks_gu), gu_elems, gu_partial_elems)) {
        return {};
    }
    if (ks_dn > 1) {
        if (!warp::checked_mul(static_cast<size_t>(ks_dn), slot_elems, dn_partial_elems)) {
            return {};
        }
    }
    const size_t max_partial_elems = std::max(gu_partial_elems, dn_partial_elems);

    MoeInt4W4A16ScratchLayout lay{};
    lay.m_cols = m_cols;
    lay.max_chunks = max_chunks;
    lay.ks_gate_up = ks_gu;
    lay.ks_down = ks_dn;

    size_t cursor = 0U;
    const auto u_chunks = static_cast<size_t>(max_chunks);
    if (!detail::moe_int4_append_slice(cursor, 1U, sizeof(int32_t), lay.num_chunks_offset) ||
        !detail::moe_int4_append_slice(cursor, u_chunks, sizeof(int32_t), lay.work_expert_offset) ||
        !detail::moe_int4_append_slice(cursor, u_chunks, sizeof(int32_t), lay.work_m_off_offset) ||
        !detail::moe_int4_append_slice(cursor, u_chunks, sizeof(int32_t), lay.work_m_cnt_offset) ||
        !detail::moe_int4_append_slice(cursor, act_elems, sizeof(uint16_t), lay.act_bf16_offset) ||
        !detail::moe_int4_append_slice(cursor, slot_elems, sizeof(uint16_t),
                                       lay.slot_out_bf16_offset) ||
        !detail::moe_int4_append_slice(cursor, max_partial_elems, sizeof(float),
                                       lay.partial_f32_offset)) {
        return {};
    }
    lay.total_bytes = cursor;
    return lay;
}

[[nodiscard]] inline MoeInt4W4A8ScratchLayout
moe_int4_w4a8_grouped_scratch_layout(int64_t m, int64_t hidden_size, int64_t intermediate_size,
                                     int32_t num_experts, int32_t top_k, int32_t block_m) noexcept {
    if (m <= 0LL || hidden_size <= 0LL || intermediate_size <= 0LL ||
        (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL || num_experts <= 0 ||
        num_experts > kMoeMaxExperts || top_k <= 0 || top_k > num_experts || top_k > kMoeMaxTopK ||
        block_m != kMoeDefaultPrefillBlockM) {
        return {};
    }

    const int64_t max_blocks = moe_max_m_blocks(m, num_experts, top_k, block_m);
    const int64_t max_padded = moe_max_padded_tokens(m, num_experts, top_k, block_m);
    if (max_blocks <= 0LL || max_padded <= 0LL) {
        return {};
    }

    size_t total_pairs = 0U;
    size_t act1_codes_elems = 0U;
    size_t act1_scales_elems = 0U;
    size_t act2_codes_elems = 0U;
    size_t act2_scales_elems = 0U;
    size_t slot_elems = 0U;
    const auto u_padded = static_cast<size_t>(max_padded);
    const auto u_h = static_cast<size_t>(hidden_size);
    const auto u_i = static_cast<size_t>(intermediate_size);
    if (!warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(top_k), total_pairs) ||
        !warp::checked_mul(u_padded, u_h, act1_codes_elems) ||
        !warp::checked_mul(u_padded, u_h / static_cast<size_t>(kInt4GemmKAlign),
                           act1_scales_elems) ||
        !warp::checked_mul(u_padded, u_i, act2_codes_elems) ||
        !warp::checked_mul(u_padded, u_i / static_cast<size_t>(kInt4GemmKAlign),
                           act2_scales_elems) ||
        !warp::checked_mul(total_pairs, u_h, slot_elems)) {
        return {};
    }

    MoeInt4W4A8ScratchLayout lay{};
    lay.max_m_blocks = max_blocks;
    lay.max_padded_tokens = max_padded;

    size_t cursor = 0U;
    if (!detail::moe_int4_append_slice(cursor, act1_codes_elems, sizeof(int8_t),
                                       lay.act1_codes_offset) ||
        !detail::moe_int4_append_slice(cursor, act1_scales_elems, sizeof(float),
                                       lay.act1_scales_offset) ||
        !detail::moe_int4_append_slice(cursor, act2_codes_elems, sizeof(int8_t),
                                       lay.act2_codes_offset) ||
        !detail::moe_int4_append_slice(cursor, act2_scales_elems, sizeof(float),
                                       lay.act2_scales_offset) ||
        !detail::moe_int4_append_slice(cursor, slot_elems, sizeof(uint16_t),
                                       lay.slot_out_bf16_offset)) {
        return {};
    }
    lay.total_bytes = cursor;
    return lay;
}

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Pre-encoded 2D TMA descriptors (SWIZZLE_64B for INT4 codes, SWIZZLE_NONE for F16 scales)
// for a single expert slot. Fixed per VA_MoE slot or per streamed expert pointer; 100% CUDA
// Graph-safe with zero descriptor updates during inference.
struct alignas(128) MoeInt4SlotTmaDescs {
    CUtensorMap gu_wt;
    CUtensorMap gu_wsc;
    CUtensorMap dn_wt;
    CUtensorMap dn_wsc;
};

static_assert(std::is_trivially_copyable_v<MoeInt4SlotTmaDescs>);
static_assert(sizeof(MoeInt4SlotTmaDescs) == 512U);

[[nodiscard]] inline size_t moe_int4_tma_table_bytes(int32_t num_entries) noexcept {
    if (num_entries <= 0) {
        return 0U;
    }
    return static_cast<size_t>(num_entries) * sizeof(MoeInt4SlotTmaDescs);
}

// ---- Decode / small-M_e INT4_SYM_G32 W4A16 moe_tile kernels (moe_int4_w4a16_tile.cu) ----

// Pre-configures dynamic shared memory (> 48 KiB) for all moe_tile W4A16 kernels reachable for
// 1 <= m <= max_m so CUDA Graph capture never calls cudaFuncSetAttribute.
[[nodiscard]] warp_status_t moe_int4_w4a16_tile_prepare(int64_t max_m = 64LL) noexcept;

// Ensures > 48 KiB dynamic shared memory is ready on the active device for the given tile shape
// (rejects unprepared CUDA Graph capture cleanly before any kernel is enqueued).
[[nodiscard]] warp_status_t moe_int4_w4a16_tile_ensure_smem(int64_t m, int64_t hidden_size,
                                                            int64_t intermediate_size,
                                                            cudaStream_t stream) noexcept;

// Pass 1 helper: direct token-gather gate_up + deterministic split-K FP32 reduce + activation ->
// act_bf16_out [m * top_k, intermediate_size] (only writes rows belonging to filtered active
// experts).
[[nodiscard]] warp_status_t moe_int4_w4a16_tile_gate_up_act(
    const __nv_bfloat16* x_bf16, const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws,
    __nv_bfloat16* act_bf16_out, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, int sm_count,
    MoeExpertFilter filter, void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

// Pass 2 helper: direct pair-gather down_proj + deterministic split-K FP32 reduce ->
// slot_outputs_bf16 [m * top_k, hidden_size] (only writes rows belonging to filtered active
// experts).
[[nodiscard]] warp_status_t
moe_int4_w4a16_tile_down(const __nv_bfloat16* act_bf16, const MoeInt4ExpertWeights& weights,
                         const MoeAlignWorkspace& ws, __nv_bfloat16* slot_outputs_bf16, int64_t m,
                         int64_t hidden_size, int64_t intermediate_size, int32_t num_experts,
                         int32_t top_k, int sm_count, MoeExpertFilter filter, void* scratch,
                         size_t scratch_bytes, cudaStream_t stream) noexcept;

// Full 2-pass W4A16 moe_tile layer (Pass 1 gate_up+act -> Pass 2 down -> deterministic finalize).
// Bit-exact NT = 1..8 invariant; zero float atomicAdd; 100% CUDA Graph capture-safe.
// Requires filter == MoeExpertFilter::AllResident (hybrid SmallOnly/LargeOnly dispatch uses the
// pass helpers into a shared slot_outputs buffer followed by a single moe_weighted_finalize_*).
[[nodiscard]] warp_status_t moe_int4_w4a16_tile_layer_f32(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws, float* out_f32, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    MoeActivation activation, int sm_count, MoeExpertFilter filter, void* scratch,
    size_t scratch_bytes, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_int4_w4a16_tile_layer_bf16(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws, __nv_bfloat16* out_bf16,
    int64_t m, int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    MoeActivation activation, int sm_count, MoeExpertFilter filter, void* scratch,
    size_t scratch_bytes, cudaStream_t stream) noexcept;

// ---- Grouped Prefill INT4_SYM_G32 W4A8 2D-TMA kernels (moe_int4_w4a8_grouped.cu) ----

// Pre-configures dynamic shared memory (> 48 KiB) for all grouped W4A8 4-stage kernels.
[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_prepare() noexcept;

// Ensures > 48 KiB dynamic shared memory is ready on the active device for the given grouped
// W4A8 shape (rejects unprepared CUDA Graph capture cleanly before any kernel is enqueued).
[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_ensure_smem(int64_t hidden_size,
                                                              int64_t intermediate_size,
                                                              int64_t max_m_blocks,
                                                              MoeActivation activation,
                                                              cudaStream_t stream) noexcept;

// Encodes num_slots 2D TMA descriptor sets for contiguous / VA_MoE slot addressing
// (experts_base + slot * blob_stride_bytes) and copies them to d_tma_table_out.
[[nodiscard]] warp_status_t moe_int4_encode_tma_table_slots(const MoeInt4ExpertWeights& weights,
                                                            int32_t num_slots, int64_t hidden_size,
                                                            int64_t intermediate_size,
                                                            MoeInt4SlotTmaDescs* d_tma_table_out,
                                                            cudaStream_t stream) noexcept;

// Encodes num_experts 2D TMA descriptor sets for indirect host-known expert base pointers
// (e.g. mixed VA_MoE resident slots + VA_Scratch streamed slots) and copies to d_tma_table_out.
[[nodiscard]] warp_status_t
moe_int4_encode_tma_table_ptrs(const void* const* host_expert_ptrs, int32_t num_experts,
                               const MoeInt4ExpertWeights& offsets, int64_t hidden_size,
                               int64_t intermediate_size, MoeInt4SlotTmaDescs* d_tma_table_out,
                               cudaStream_t stream) noexcept;

// Fused token gather + G32 even/odd symmetric INT8 activation quantization into padded layout
// [max_padded_tokens, hidden_size] with zero-filled padded tail rows.
[[nodiscard]] warp_status_t moe_permute_act_q8_g32_bf16(
    const __nv_bfloat16* x_bf16, const MoeAlignWorkspace& ws, int8_t* act_codes_out,
    float* act_scales_out, int64_t m, int64_t hidden_size, int32_t top_k, int32_t block_m,
    MoeExpertFilter filter, int64_t m_e_switch, cudaStream_t stream) noexcept;

// Grouped Pass 1: epilogue-fused gate_up + activation -> act2_codes [max_padded, I] + act2_scales
// [max_padded, I/32] (G32 even/odd symmetric INT8).
[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_gate_up_act(
    const int8_t* act1_codes, const float* act1_scales, const MoeInt4ExpertWeights& weights,
    const MoeInt4SlotTmaDescs* d_tma_table, bool tma_indexed_by_expert, const MoeAlignWorkspace& ws,
    int8_t* act2_codes_out, float* act2_scales_out, int64_t hidden_size, int64_t intermediate_size,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    cudaStream_t stream) noexcept;

// Grouped Pass 2: down_proj with direct epilogue scatter-unpermute to per-slot
// slot_outputs_bf16 [m * top_k, hidden_size] (zero float atomicAdd).
[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_down(
    const int8_t* act2_codes, const float* act2_scales, const MoeInt4ExpertWeights& weights,
    const MoeInt4SlotTmaDescs* d_tma_table, bool tma_indexed_by_expert, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_outputs_bf16, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t top_k, int32_t block_m, MoeExpertFilter filter, int64_t m_e_switch,
    cudaStream_t stream) noexcept;

// Full 2-pass grouped W4A8 prefill MoE layer (permute_q8 -> Pass 1 epilogue-fused gate_up+act ->
// Pass 2 down -> deterministic finalize). 100% CUDA Graph-safe, zero D2H syncs.
// Requires filter == MoeExpertFilter::AllResident (hybrid SmallOnly/LargeOnly dispatch uses the
// pass helpers into a shared slot_outputs buffer followed by a single moe_weighted_finalize_*).
[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_layer_f32(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeInt4SlotTmaDescs* d_tma_table,
    bool tma_indexed_by_expert, const MoeAlignWorkspace& ws, float* out_f32, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_int4_w4a8_grouped_layer_bf16(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeInt4SlotTmaDescs* d_tma_table,
    bool tma_indexed_by_expert, const MoeAlignWorkspace& ws, __nv_bfloat16* out_bf16, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
