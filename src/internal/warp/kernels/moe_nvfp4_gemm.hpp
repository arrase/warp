#pragma once

#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/moe_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

inline constexpr int32_t kMoeNvfp4TileM = 8;
inline constexpr int32_t kMoeNvfp4GroupedBlockM32 = 32;
inline constexpr int32_t kMoeNvfp4GroupedBlockM64 = 64;

enum class MoeNvfp4GroupedMode : uint8_t {
    // Gate C Candidate (C1): grouped gate_up + activation -> BF16 intermediate -> grouped NVFP4
    // activation quantization -> grouped down_proj.
    Bf16Intermediate = 0U,
    // Gate C Candidate (C2): grouped gate_up + activation -> direct in-epilogue NVFP4 quantization
    // (eliminating BF16 intermediate DRAM round-trip) -> grouped down_proj.
    DirectNvfp4Epilogue = 1U,
};

enum class MoeNvfp4ProjKind : uint8_t {
    Gate = 0U,
    Up = 1U,
    Down = 2U,
};

// Device-visible descriptor for NVFP4_PLANES MoE expert weights and per-expert [E, 3] FP32 global
// scales {s_gate, s_up, s_down}. Supports either compact hot-slot addressing
// (experts_base + d_expert_slot[e] * blob_stride_bytes, with d_expert_slot == nullptr meaning
// identity slot = e) or direct indirect pointers (d_expert_ptrs[e], overriding base+slot when
// non-null; nullptr entry denotes a cold/absent expert).
struct MoeNvfp4ExpertTable {
    const uint8_t* experts_base = nullptr;
    const int32_t* d_expert_slot = nullptr;
    const uint8_t* const* d_expert_ptrs = nullptr;
    const float* d_experts_scales = nullptr;
    uint64_t gate_codes_offset = 0ULL;
    uint64_t up_codes_offset = 0ULL;
    uint64_t gate_scales_offset = 0ULL;
    uint64_t up_scales_offset = 0ULL;
    uint64_t down_codes_offset = 0ULL;
    uint64_t down_scales_offset = 0ULL;
    uint64_t blob_stride_bytes = 0ULL;
};

[[nodiscard]] inline MoeNvfp4ExpertTable
make_moe_nvfp4_expert_table(const MoeExpertBlobLayout& layout, const uint8_t* experts_base,
                            const int32_t* d_expert_slot, const float* d_experts_scales,
                            const uint8_t* const* d_expert_ptrs = nullptr) noexcept {
    return MoeNvfp4ExpertTable{
        .experts_base = experts_base,
        .d_expert_slot = d_expert_slot,
        .d_expert_ptrs = d_expert_ptrs,
        .d_experts_scales = d_experts_scales,
        .gate_codes_offset = layout.planes.gate_codes_offset,
        .up_codes_offset = layout.planes.up_codes_offset,
        .gate_scales_offset = layout.planes.gate_scales_offset,
        .up_scales_offset = layout.planes.up_scales_offset,
        .down_codes_offset = layout.planes.down_codes_offset,
        .down_scales_offset = layout.planes.down_scales_offset,
        .blob_stride_bytes = layout.blob_stride_bytes,
    };
}

// 256 B-aligned scratch offsets for NVFP4_PLANES moe_tile W4A16 (worklist + BF16 intermediate +
// deterministic FP32 split-K partials).
struct MoeNvfp4TileScratchLayout {
    int64_t max_items = 0LL;
    int ks_gate_up = 1;
    int ks_down = 1;
    size_t item_expert_ids_offset = 0U;
    size_t item_sorted_bases_offset = 0U;
    size_t item_m_counts_offset = 0U;
    size_t num_items_offset = 0U;
    size_t inter_bf16_offset = 0U;
    size_t partial_offset = 0U;
    size_t partial_bytes = 0U;
    size_t total_bytes = 0U;
};

// 256 B-aligned scratch offsets for NVFP4_PLANES grouped W4A4 prefill (worklist + single-pass
// quantized input activations + block-packed mid activations + optional C1 BF16 intermediate).
struct MoeNvfp4GroupedScratchLayout {
    int64_t max_blocks = 0LL;
    int64_t max_padded_rows = 0LL;
    int32_t block_m = 0;
    size_t blk_expert_ids_offset = 0U;
    size_t blk_sorted_bases_offset = 0U;
    size_t blk_m_counts_offset = 0U;
    size_t num_blocks_offset = 0U;
    size_t amax_scratch_offset = 0U;
    size_t s_global_a_offset = 0U;
    size_t s_global_mid_offset = 0U;
    size_t x_codes_offset = 0U;
    size_t x_scales_offset = 0U;
    size_t mid_codes_offset = 0U;
    size_t mid_scales_offset = 0U;
    size_t inter_bf16_offset = 0U;
    size_t total_bytes = 0U;
};

namespace detail {

[[nodiscard]] inline bool moe_nvfp4_append_slice(size_t& cursor, size_t count, size_t elem_bytes,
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

[[nodiscard]] inline size_t moe_nvfp4_splitk_bytes(int ks, int64_t total_pairs,
                                                   int64_t n_cols) noexcept {
    if (ks <= 1) {
        return 0U;
    }
    size_t pn = 0U;
    size_t kspn = 0U;
    size_t raw = 0U;
    size_t aligned = 0U;
    if (!warp::checked_mul(static_cast<size_t>(total_pairs), static_cast<size_t>(n_cols), pn) ||
        !warp::checked_mul(static_cast<size_t>(ks), pn, kspn) ||
        !warp::checked_mul(kspn, sizeof(float), raw) ||
        !warp::checked_align_up_pow2(raw, kMoeScratchAlignBytes, aligned)) {
        return 0U;
    }
    return aligned;
}

} // namespace detail

[[nodiscard]] inline MoeNvfp4TileScratchLayout
moe_nvfp4_tile_scratch_layout(int64_t m, int32_t num_experts, int32_t top_k, int64_t hidden_size,
                              int64_t intermediate_size, int sm_count) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (m <= 0LL || num_experts <= 0 || num_experts > kMoeMaxExperts || top_k <= 0 ||
        top_k > num_experts || top_k > kMoeMaxTopK || hidden_size <= 0LL || hidden_size > kMaxDim ||
        (hidden_size % kNvfp4GemmRowAlign) != 0LL || intermediate_size <= 0LL ||
        intermediate_size > (kMaxDim / 2LL) || (intermediate_size % kNvfp4GemmRowAlign) != 0LL ||
        sm_count <= 0) {
        return {};
    }

    const int64_t max_items = moe_max_m_blocks(m, num_experts, top_k, kMoeNvfp4TileM);
    if (max_items <= 0LL || max_items > 65535LL) {
        return {};
    }

    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    const int ks_gu =
        choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, intermediate_size, hidden_size, sm_count);
    const int ks_down =
        choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, hidden_size, intermediate_size, sm_count);
    if (ks_gu <= 0 || ks_down <= 0 ||
        ((intermediate_size / 64LL) * static_cast<int64_t>(ks_gu)) > kMaxDim ||
        ((hidden_size / 64LL) * static_cast<int64_t>(ks_down)) > kMaxDim) {
        return {};
    }

    size_t partial_gu = 0U;
    if (ks_gu > 1) {
        partial_gu = detail::moe_nvfp4_splitk_bytes(ks_gu, total_pairs, 2LL * intermediate_size);
        if (partial_gu == 0U) {
            return {};
        }
    }
    size_t partial_dn = 0U;
    if (ks_down > 1) {
        partial_dn = detail::moe_nvfp4_splitk_bytes(ks_down, total_pairs, hidden_size);
        if (partial_dn == 0U) {
            return {};
        }
    }

    MoeNvfp4TileScratchLayout lay{};
    lay.max_items = max_items;
    lay.ks_gate_up = ks_gu;
    lay.ks_down = ks_down;
    lay.partial_bytes = std::max(partial_gu, partial_dn);

    const auto u_items = static_cast<size_t>(max_items);
    size_t inter_elems = 0U;
    if (!warp::checked_mul(static_cast<size_t>(total_pairs), static_cast<size_t>(intermediate_size),
                           inter_elems)) {
        return {};
    }

    size_t cursor = 0U;
    if (!detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_expert_ids_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_sorted_bases_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_m_counts_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, 1U, sizeof(int32_t), lay.num_items_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, inter_elems, sizeof(uint16_t),
                                        lay.inter_bf16_offset)) {
        return {};
    }
    if (lay.partial_bytes > 0U) {
        if (!detail::moe_nvfp4_append_slice(cursor, lay.partial_bytes, 1U, lay.partial_offset)) {
            return {};
        }
    }

    lay.total_bytes = cursor;
    return lay;
}

[[nodiscard]] inline MoeNvfp4TileScratchLayout
moe_nvfp4_tile_proj_scratch_layout(int64_t m, int32_t num_experts, int32_t top_k, int64_t n_dim,
                                   int64_t k_dim, int sm_count) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (m <= 0LL || num_experts <= 0 || num_experts > kMoeMaxExperts || top_k <= 0 ||
        top_k > num_experts || top_k > kMoeMaxTopK || n_dim <= 0LL || n_dim > kMaxDim ||
        (n_dim % kNvfp4GemmRowAlign) != 0LL || k_dim <= 0LL || k_dim > kMaxDim ||
        (k_dim % kNvfp4GemmKAlign) != 0LL || sm_count <= 0) {
        return {};
    }

    const int64_t max_items = moe_max_m_blocks(m, num_experts, top_k, kMoeNvfp4TileM);
    if (max_items <= 0LL || max_items > 65535LL) {
        return {};
    }

    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    const int ks = choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, n_dim, k_dim, sm_count);
    if (ks <= 0 || ((n_dim / 64LL) * static_cast<int64_t>(ks)) > kMaxDim) {
        return {};
    }
    size_t partial_bytes = 0U;
    if (ks > 1) {
        partial_bytes = detail::moe_nvfp4_splitk_bytes(ks, total_pairs, n_dim);
        if (partial_bytes == 0U) {
            return {};
        }
    }

    MoeNvfp4TileScratchLayout lay{};
    lay.max_items = max_items;
    lay.ks_down = ks;
    lay.partial_bytes = partial_bytes;

    const auto u_items = static_cast<size_t>(max_items);
    size_t cursor = 0U;
    if (!detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_expert_ids_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_sorted_bases_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_items, sizeof(int32_t),
                                        lay.item_m_counts_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, 1U, sizeof(int32_t), lay.num_items_offset)) {
        return {};
    }
    if (partial_bytes > 0U) {
        if (!detail::moe_nvfp4_append_slice(cursor, partial_bytes, 1U, lay.partial_offset)) {
            return {};
        }
    }

    lay.total_bytes = cursor;
    return lay;
}

[[nodiscard]] inline MoeNvfp4GroupedScratchLayout
moe_nvfp4_grouped_scratch_layout(int64_t m, int32_t num_experts, int32_t top_k, int64_t hidden_size,
                                 int64_t intermediate_size, int32_t block_m,
                                 MoeNvfp4GroupedMode mode) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (m <= 0LL || num_experts <= 0 || num_experts > kMoeMaxExperts || top_k <= 0 ||
        top_k > num_experts || top_k > kMoeMaxTopK || hidden_size <= 0LL || hidden_size > kMaxDim ||
        (hidden_size % kNvfp4GemmRowAlign) != 0LL || intermediate_size <= 0LL ||
        intermediate_size > (kMaxDim / 2LL) || (intermediate_size % kNvfp4GemmRowAlign) != 0LL ||
        (block_m != kMoeNvfp4GroupedBlockM32 && block_m != kMoeNvfp4GroupedBlockM64)) {
        return {};
    }

    const int64_t max_blocks = moe_max_m_blocks(m, num_experts, top_k, block_m);
    const int64_t max_padded = moe_max_padded_tokens(m, num_experts, top_k, block_m);
    if (max_blocks <= 0LL || max_blocks > 65535LL || max_padded <= 0LL) {
        return {};
    }

    const auto u_blocks = static_cast<size_t>(max_blocks);
    const auto u_m = static_cast<size_t>(m);
    const auto u_padded = static_cast<size_t>(max_padded);
    const auto u_h = static_cast<size_t>(hidden_size);
    const auto u_i = static_cast<size_t>(intermediate_size);

    size_t x_codes_bytes = 0U;
    size_t x_scales_bytes = 0U;
    size_t mid_codes_bytes = 0U;
    size_t mid_scales_bytes = 0U;
    if (!warp::checked_mul(u_m, u_h / 2U, x_codes_bytes) ||
        !warp::checked_mul(u_m, u_h / static_cast<size_t>(kNvfp4GroupSize), x_scales_bytes) ||
        !warp::checked_mul(u_padded, u_i / 2U, mid_codes_bytes) ||
        !warp::checked_mul(u_padded, u_i / static_cast<size_t>(kNvfp4GroupSize),
                           mid_scales_bytes)) {
        return {};
    }

    MoeNvfp4GroupedScratchLayout lay{};
    lay.max_blocks = max_blocks;
    lay.max_padded_rows = max_padded;
    lay.block_m = block_m;

    size_t cursor = 0U;
    if (!detail::moe_nvfp4_append_slice(cursor, u_blocks, sizeof(int32_t),
                                        lay.blk_expert_ids_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_blocks, sizeof(int32_t),
                                        lay.blk_sorted_bases_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, u_blocks, sizeof(int32_t),
                                        lay.blk_m_counts_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, 1U, sizeof(int32_t), lay.num_blocks_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, kActAmaxScratchBytes, 1U,
                                        lay.amax_scratch_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, 1U, sizeof(float), lay.s_global_a_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, 1U, sizeof(float), lay.s_global_mid_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, x_codes_bytes, 1U, lay.x_codes_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, x_scales_bytes, 1U, lay.x_scales_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, mid_codes_bytes, 1U, lay.mid_codes_offset) ||
        !detail::moe_nvfp4_append_slice(cursor, mid_scales_bytes, 1U, lay.mid_scales_offset)) {
        return {};
    }

    if (mode == MoeNvfp4GroupedMode::Bf16Intermediate) {
        size_t inter_elems = 0U;
        if (!warp::checked_mul(u_padded, u_i, inter_elems) ||
            !detail::moe_nvfp4_append_slice(cursor, inter_elems, sizeof(uint16_t),
                                            lay.inter_bf16_offset)) {
            return {};
        }
    }

    lay.total_bytes = cursor;
    return lay;
}

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Pre-configures dynamic shared memory attributes for all NVFP4_PLANES moe_tile W4A16 kernels
// on the active device for CUDA Graph capture safety.
[[nodiscard]] warp_status_t moe_nvfp4_w4a16_tile_prepare() noexcept;

// Full 2-pass NVFP4_PLANES moe_tile W4A16 MoE layer (Pass 1 gate_up + SwiGLU/GeGLU -> Pass 2 down)
// emitting [m * top_k, hidden_size] per-slot BF16 outputs for all active resident experts (or only
// small-M_e experts when only_small_experts == true). Applies distinct per-expert FP32 scales
// {s_gate[e], s_up[e], s_down[e]} from experts.d_experts_scales, uses M/M_e-independent split-K
// with deterministic FP32 reduction (zero float atomicAdd), and is 100% CUDA Graph-safe.
[[nodiscard]] warp_status_t moe_nvfp4_w4a16_tile_layer(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_out_bf16, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, int sm_count,
    bool only_small_experts, void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

// Single-projection NVFP4_PLANES moe_tile W4A16 grouped GEMM emitting [m * top_k, n_dim] BF16 slot
// outputs for MoeNvfp4ProjKind::{Gate, Up, Down} using the corresponding per-expert FP32 scale
// s_gate[e], s_up[e], or s_down[e]. Gate/Up gather x_bf16[pair_idx / top_k, :]; Down reads
// x_bf16[pair_idx, :].
[[nodiscard]] warp_status_t
moe_nvfp4_w4a16_tile_proj_bf16(const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts,
                               const MoeAlignWorkspace& ws, __nv_bfloat16* slot_out_bf16, int64_t m,
                               int64_t n_dim, int64_t k_dim, int32_t num_experts, int32_t top_k,
                               MoeNvfp4ProjKind proj_kind, int sm_count, bool only_small_experts,
                               void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

// Pre-configures dynamic shared memory attributes for all NVFP4_PLANES grouped W4A4 OMMA.SF
// kernels on the active device for CUDA Graph capture safety.
[[nodiscard]] warp_status_t moe_nvfp4_w4a4_grouped_prepare() noexcept;

// Full 2-pass NVFP4_PLANES grouped W4A4 OMMA.SF MoE layer emitting [m * top_k, hidden_size]
// per-slot BF16 outputs for all active resident experts (or only large-M_e experts when
// only_large_experts == true). Applies distinct per-expert FP32 scales {s_gate[e], s_up[e],
// s_down[e]}, enforces UE4M3 <= 0x7E on all quantized activations, supports Gate C modes
// (Bf16Intermediate and DirectNvfp4Epilogue), and is 100% CUDA Graph-safe.
// For DirectNvfp4Epilogue (C2), fixed_mid_global_scale must be finite and > 0.0f.
[[nodiscard]] warp_status_t moe_nvfp4_w4a4_grouped_layer(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_out_bf16, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, MoeNvfp4GroupedMode mode,
    int32_t block_m, bool only_large_experts, void* scratch, size_t scratch_bytes,
    cudaStream_t stream, float fixed_mid_global_scale = 0.0F,
    float fixed_input_global_scale = 0.0F) noexcept;

#endif

} // namespace warp::kernels
