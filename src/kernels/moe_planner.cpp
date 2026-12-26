#include "warp/checked_math.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/window_split_k.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace warp::kernels {
namespace {

inline constexpr int64_t kInt4GroupsPerStep = 8LL; // 8 * G32 = 256
inline constexpr int64_t kNvfp4ChunkK = 256LL;     // 16 * G16 = 256

[[nodiscard]] bool append_aligned_slice(size_t& cursor, size_t count, size_t elem_bytes,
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

[[nodiscard]] bool valid_codec_shape(WarpCodec codec, int64_t n, int64_t k) noexcept {
    if (n <= 0LL || k <= 0LL) {
        return false;
    }
    if (codec == WarpCodec::INT4_SYM_G32) {
        return (n % kInt4GemmRowAlign) == 0LL && (k % kInt4GemmKAlign) == 0LL;
    }
    if (codec == WarpCodec::NVFP4_PLANES) {
        return (n % kNvfp4GemmRowAlign) == 0LL && (k % kNvfp4GemmKAlign) == 0LL;
    }
    return false;
}

} // namespace

bool is_valid_moe_geometry(const MoeLayerGeometry& geom) noexcept {
    const bool valid_activation =
        (geom.activation == MoeActivation::GeGlu || geom.activation == MoeActivation::SwiGlu);
    const bool valid_router_policy = (geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax ||
                                      geom.router_policy == MoeRouterPolicy::SoftmaxTopK);
    if (!valid_activation || !valid_router_policy || geom.hidden_size <= 0LL ||
        geom.intermediate_size <= 0LL || geom.num_experts <= 0 ||
        geom.num_experts > kMoeMaxExperts || geom.top_k <= 0 || geom.top_k > geom.num_experts ||
        geom.top_k > kMoeMaxTopK || !std::isfinite(geom.router_rms_eps) ||
        geom.router_rms_eps < 0.0F) {
        return false;
    }
    if (geom.codec == WarpCodec::INT4_SYM_G32) {
        return (geom.hidden_size % kInt4GemmRowAlign) == 0LL &&
               (geom.intermediate_size % kInt4GemmRowAlign) == 0LL;
    }
    if (geom.codec == WarpCodec::NVFP4_PLANES) {
        return (geom.hidden_size % kNvfp4GemmRowAlign) == 0LL &&
               (geom.intermediate_size % kNvfp4GemmRowAlign) == 0LL;
    }
    return false;
}

MoeDispatchCalibration default_moe_dispatch_calibration(int sm_count) noexcept {
    MoeDispatchCalibration cal{};
    cal.sm_count = sm_count;
    cal.m_e_switch_int4 = kMoeDefaultMSwitchInt4;
    cal.m_e_switch_nvfp4 = kMoeDefaultMSwitchNvfp4;
    cal.hybrid_min_avg_me = kMoeDefaultHybridMinAvgMe;
    cal.grouped_min_avg_me = kMoeDefaultGroupedMinAvgMe;
    cal.prefill_block_m = kMoeDefaultPrefillBlockM;
    return cal;
}

MoeDispatchCalibration calibrate_moe_dispatch_from_roofline(int sm_count, double bf16_tflops,
                                                            double int8_tops) noexcept {
    MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm_count);
    const Int4GemmCalibration dense_int4 =
        calibrate_int4_gemm_from_roofline(sm_count, bf16_tflops, int8_tops);
    cal.m_e_switch_int4 = dense_int4.m_switch;
    return cal;
}

int64_t moe_m_e_switch(const MoeDispatchCalibration& cal, WarpCodec codec) noexcept {
    if (codec == WarpCodec::INT4_SYM_G32) {
        return cal.m_e_switch_int4;
    }
    if (codec == WarpCodec::NVFP4_PLANES) {
        return cal.m_e_switch_nvfp4;
    }
    return 0LL;
}

MoeExpertRegime select_moe_expert_regime(const MoeDispatchCalibration& cal, WarpCodec codec,
                                         int64_t expert_tokens) noexcept {
    const int64_t threshold = moe_m_e_switch(cal, codec);
    if (threshold <= 0LL || expert_tokens < threshold) {
        return MoeExpertRegime::DecodeTile;
    }
    return MoeExpertRegime::PrefillGrouped;
}

MoeDispatchMode select_moe_dispatch_mode(int64_t m, const MoeLayerGeometry& geom,
                                         const MoeDispatchCalibration& cal) noexcept {
    const int64_t sw = moe_m_e_switch(cal, geom.codec);
    if (m <= 0LL || !is_valid_moe_geometry(geom) || sw <= 0LL || cal.hybrid_min_avg_me <= 0LL ||
        cal.grouped_min_avg_me < cal.hybrid_min_avg_me) {
        return MoeDispatchMode::TileOnly;
    }
    if (m < sw) {
        return MoeDispatchMode::TileOnly;
    }

    // Exact overflow-free comparison of floor((m * top_k) / (scale * E)) against thresholds:
    // A >= B * D <=> floor(A / D) >= B for non-negative integers A, B and D > 0.
    const uint64_t se = ((sw >= 32LL) ? 2ULL : 1ULL) * static_cast<uint64_t>(geom.num_experts);
    const auto um = static_cast<uint64_t>(m);
    const auto uk = static_cast<uint64_t>(geom.top_k);
    const uint64_t q = um / se;
    const uint64_t r = um % se;

    uint64_t q_pairs = 0ULL;
    uint64_t scaled_avg_me = 0ULL;
    if (!warp::checked_mul(q, uk, q_pairs) ||
        !warp::checked_add(q_pairs, (r * uk) / se, scaled_avg_me)) {
        return MoeDispatchMode::GroupedOnly;
    }

    if (std::cmp_less(scaled_avg_me, cal.hybrid_min_avg_me)) {
        return MoeDispatchMode::TileOnly;
    }
    if (std::cmp_greater_equal(scaled_avg_me, cal.grouped_min_avg_me)) {
        return MoeDispatchMode::GroupedOnly;
    }
    return MoeDispatchMode::HybridSplit;
}

int choose_moe_tile_split_k(WarpCodec codec, int64_t n, int64_t k, int sm_count) noexcept {
    if (!valid_codec_shape(codec, n, k) || sm_count <= 0) {
        return 1;
    }
    if (codec == WarpCodec::INT4_SYM_G32) {
        const int64_t tiles = n / kInt4GemmRowAlign;
        const int64_t k_groups = k / kInt4GemmKAlign;
        const int64_t total_steps = (k_groups + kInt4GroupsPerStep - 1LL) / kInt4GroupsPerStep;
        return detail::choose_window_split_k(tiles, total_steps, sm_count);
    }
    const int64_t tiles = n / kNvfp4GemmRowAlign;
    const int64_t total_steps = ((k - 1LL) / kNvfp4ChunkK) + 1LL;
    return detail::choose_window_split_k(tiles, total_steps, sm_count);
}

size_t moe_tile_split_k_scratch_bytes(WarpCodec codec, int64_t total_pairs, int64_t n, int64_t k,
                                      int sm_count) noexcept {
    if (total_pairs <= 0LL || !valid_codec_shape(codec, n, k) || sm_count <= 0) {
        return 0U;
    }
    const int ks = choose_moe_tile_split_k(codec, n, k, sm_count);
    return detail::split_k_partial_scratch_bytes(ks, total_pairs, n, kMoeScratchAlignBytes);
}

int64_t moe_max_m_blocks(int64_t m, int32_t num_experts, int32_t top_k, int32_t block_m) noexcept {
    if (m <= 0LL || num_experts <= 0 || num_experts > kMoeMaxExperts || top_k <= 0 ||
        top_k > num_experts || top_k > kMoeMaxTopK || block_m <= 0) {
        return 0LL;
    }
    const auto um = static_cast<uint64_t>(m);
    const auto uk = static_cast<uint64_t>(top_k);
    uint64_t total_pairs = 0ULL;
    if (!warp::checked_mul(um, uk, total_pairs) ||
        total_pairs > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return 0LL;
    }

    const uint64_t active_cap = std::min<uint64_t>(total_pairs, static_cast<uint64_t>(num_experts));
    const uint64_t blocks =
        ((total_pairs - active_cap) / static_cast<uint64_t>(block_m)) + active_cap;
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return 0LL;
    }
    return static_cast<int64_t>(blocks);
}

int64_t moe_max_padded_tokens(int64_t m, int32_t num_experts, int32_t top_k,
                              int32_t block_m) noexcept {
    const int64_t max_blocks = moe_max_m_blocks(m, num_experts, top_k, block_m);
    if (max_blocks <= 0LL) {
        return 0LL;
    }
    uint64_t padded = 0ULL;
    if (!warp::checked_mul(static_cast<uint64_t>(max_blocks), static_cast<uint64_t>(block_m),
                           padded) ||
        padded > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return 0LL;
    }
    return static_cast<int64_t>(padded);
}

MoeAlignScratchLayout moe_align_scratch_layout(int64_t m, int32_t num_experts, int32_t top_k,
                                               int32_t block_m) noexcept {
    const int64_t max_blocks = moe_max_m_blocks(m, num_experts, top_k, block_m);
    const int64_t max_padded = moe_max_padded_tokens(m, num_experts, top_k, block_m);
    if (max_blocks <= 0LL || max_padded <= 0LL) {
        return {};
    }

    const auto u_padded = static_cast<size_t>(max_padded);
    const auto u_blocks = static_cast<size_t>(max_blocks);
    const auto u_experts = static_cast<size_t>(num_experts);

    MoeAlignScratchLayout lay{};
    lay.max_m_blocks = max_blocks;
    lay.max_padded_tokens = max_padded;

    size_t cursor = 0U;
    if (!append_aligned_slice(cursor, u_padded, sizeof(int32_t), lay.sorted_token_ids_offset) ||
        !append_aligned_slice(cursor, u_blocks, sizeof(int32_t), lay.expert_ids_offset) ||
        !append_aligned_slice(cursor, u_experts + 1U, sizeof(int32_t), lay.expert_offsets_offset) ||
        !append_aligned_slice(cursor, u_experts, sizeof(int32_t), lay.expert_counts_offset) ||
        !append_aligned_slice(cursor, 1U, sizeof(int32_t), lay.num_tokens_post_padded_offset) ||
        !append_aligned_slice(cursor, 1U, sizeof(int32_t), lay.num_m_blocks_offset) ||
        !append_aligned_slice(cursor, u_blocks, sizeof(int32_t), lay.tile_expert_ids_offset) ||
        !append_aligned_slice(cursor, u_blocks, sizeof(int32_t), lay.tile_m_offsets_offset) ||
        !append_aligned_slice(cursor, u_blocks, sizeof(int32_t), lay.tile_m_counts_offset) ||
        !append_aligned_slice(cursor, u_experts, sizeof(int32_t), lay.small_expert_ids_offset) ||
        !append_aligned_slice(cursor, u_experts, sizeof(int32_t), lay.large_expert_ids_offset) ||
        !append_aligned_slice(cursor, 1U, sizeof(int32_t), lay.num_small_experts_offset) ||
        !append_aligned_slice(cursor, 1U, sizeof(int32_t), lay.num_large_experts_offset)) {
        return {};
    }

    lay.total_bytes = cursor;
    return lay;
}

MoeAlignWorkspace bind_moe_align_workspace(void* scratch_base, size_t scratch_bytes,
                                           const MoeAlignScratchLayout& layout) noexcept {
    if (scratch_base == nullptr || layout.total_bytes == 0U || scratch_bytes < layout.total_bytes ||
        (reinterpret_cast<uintptr_t>(scratch_base) & (kMoeScratchAlignBytes - 1U)) != 0U) {
        return {};
    }

    auto* base = static_cast<uint8_t*>(scratch_base);
    auto ptr_at = [base](size_t offset) noexcept -> int32_t* {
        return reinterpret_cast<int32_t*>(base + offset);
    };

    return MoeAlignWorkspace{
        .sorted_token_ids = ptr_at(layout.sorted_token_ids_offset),
        .expert_ids = ptr_at(layout.expert_ids_offset),
        .expert_offsets = ptr_at(layout.expert_offsets_offset),
        .expert_counts = ptr_at(layout.expert_counts_offset),
        .d_num_tokens_post_padded = ptr_at(layout.num_tokens_post_padded_offset),
        .d_num_m_blocks = ptr_at(layout.num_m_blocks_offset),
        .d_tile_expert_ids = ptr_at(layout.tile_expert_ids_offset),
        .d_tile_m_offsets = ptr_at(layout.tile_m_offsets_offset),
        .d_tile_m_counts = ptr_at(layout.tile_m_counts_offset),
        .d_small_expert_ids = ptr_at(layout.small_expert_ids_offset),
        .d_large_expert_ids = ptr_at(layout.large_expert_ids_offset),
        .d_num_small_experts = ptr_at(layout.num_small_experts_offset),
        .d_num_large_experts = ptr_at(layout.num_large_experts_offset),
        .max_m_blocks = layout.max_m_blocks,
        .max_padded_tokens = layout.max_padded_tokens,
    };
}

MoeRouterScratchLayout moe_router_scratch_layout(int64_t m, const MoeLayerGeometry& geom,
                                                 bool fp32_logits) noexcept {
    if (m <= 0LL || !is_valid_moe_geometry(geom)) {
        return {};
    }

    const auto um = static_cast<size_t>(m);
    const auto uh = static_cast<size_t>(geom.hidden_size);
    const auto ue = static_cast<size_t>(geom.num_experts);
    const size_t logit_bytes = fp32_logits ? sizeof(float) : sizeof(uint16_t);

    MoeRouterScratchLayout lay{};
    size_t cursor = 0U;
    if (geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax) {
        size_t mh = 0U;
        if (!warp::checked_mul(um, uh, mh) ||
            !append_aligned_slice(cursor, mh, sizeof(uint16_t), lay.normed_offset)) {
            return {};
        }
    }

    size_t me = 0U;
    if (!warp::checked_mul(um, ue, me) ||
        !append_aligned_slice(cursor, me, logit_bytes, lay.logits_offset)) {
        return {};
    }

    lay.total_bytes = cursor;
    return lay;
}

} // namespace warp::kernels
