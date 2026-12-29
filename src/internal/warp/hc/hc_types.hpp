#pragma once

#include "warp.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace warp::hc {

inline constexpr size_t kHcScratchAlignBytes = 256U;
inline constexpr uint32_t kHcMaxStreams = 8U;
inline constexpr uint32_t kHcDefaultSmallMMaxTokens = 4U;
inline constexpr uint32_t kLayerTapMaxLayers = 8U;

enum class LayerTapLane : uint8_t {
    Prefill = 0U,
    Decode = 1U,
};

struct HcConfig {
    uint32_t hc_count = 4U;
    uint32_t hidden_size = 2048U;
    uint32_t hc_lowrank = 256U;
    float rms_norm_eps = 1.0e-6F;
    uint32_t small_m_max_tokens = kHcDefaultSmallMMaxTokens;
};

struct LayerTapConfig {
    std::array<uint32_t, kLayerTapMaxLayers> tap_layers = {20U, 24U, 28U, 32U, 36U, 0U, 0U, 0U};
    uint32_t num_tap_layers = 5U;
    uint32_t hidden_size = 2048U;
    uint32_t prefill_lane_capacity = 2048U;
    uint32_t decode_lane_capacity = 64U;
};

// 16-byte GPU-resident control metadata for CUDA Graph-safe dual-lane layer tap commit/draft.
struct alignas(16) LayerTapGpuMeta {
    int32_t min_pos = 0;
    int32_t ctx_rows = 0;
    int32_t prefill_len = 0;
    int32_t decode_rows = 0;
};
static_assert(sizeof(LayerTapGpuMeta) == 16U);
static_assert(std::is_trivially_copyable_v<LayerTapGpuMeta>);

// 256 B-aligned, pairwise disjoint 64-bit workspace slices inside VA_Scratch for token-major
// [T, hc_count, hidden_size] BF16 gated residual execution.
// When with_quant_scratch == true (FP8 HcWeights via cuBLASLt), quant_act and quant_scales reserve
// FP8 E4M3 activation staging [T, max(hc_hidden, hc_lowrank)] and per-tensor scale + amax scratch.
struct HcScratchPlan {
    size_t hyper_normed_offset = 0U;
    size_t hyper_normed_bytes = 0U;
    size_t mix_down_offset = 0U;
    size_t mix_down_bytes = 0U;
    size_t mix_up_offset = 0U;
    size_t mix_up_bytes = 0U;
    size_t injection_weights_offset = 0U;
    size_t injection_weights_bytes = 0U;
    size_t block_input_offset = 0U;
    size_t block_input_bytes = 0U;
    size_t hyper_pong_offset = 0U;
    size_t hyper_pong_bytes = 0U;
    size_t quant_act_offset = 0U;
    size_t quant_act_bytes = 0U;
    size_t quant_scales_offset = 0U;
    size_t quant_scales_bytes = 0U;
    size_t total_bytes = 0U;
};

// Fixed-VA GPU allocation layout for dual-lane BF16 LayerTapBuffer:
//   - prefill_lane: [num_tap_layers, prefill_lane_capacity, hidden_size] BF16
//   - decode_lane:  [num_tap_layers, decode_lane_capacity, hidden_size] BF16
//   - meta:         LayerTapGpuMeta (16 B)
struct LayerTapLayout {
    size_t prefill_lane_offset = 0U;
    size_t prefill_lane_bytes = 0U;
    size_t decode_lane_offset = 0U;
    size_t decode_lane_bytes = 0U;
    size_t meta_offset = 0U;
    size_t total_bytes = 0U;
};

[[nodiscard]] warp_status_t validate_hc_config(const HcConfig& cfg) noexcept;

// Validates LayerTapConfig, including strictly ascending tap_layers[0..num_tap_layers - 1].
[[nodiscard]] warp_status_t validate_layer_tap_config(const LayerTapConfig& cfg) noexcept;

// Returns exact 64-bit byte size of token-major [num_tokens, hc_count, hidden_size] BF16 stream
// buffer, or 0 on invalid arguments or overflow.
[[nodiscard]] size_t compute_hc_stream_bytes(const HcConfig& cfg, int64_t num_tokens) noexcept;

[[nodiscard]] warp_status_t compute_hc_scratch_plan(const HcConfig& cfg, int64_t num_tokens,
                                                    bool include_hyper_pong, HcScratchPlan& out,
                                                    bool with_quant_scratch = false) noexcept;

// Proves all active scratch slices are 256 B-aligned, within [0, total_bytes), and pairwise
// non-overlapping.
[[nodiscard]] warp_status_t verify_hc_scratch_disjoint(const HcScratchPlan& plan) noexcept;

[[nodiscard]] warp_status_t compute_layer_tap_layout(const LayerTapConfig& cfg,
                                                     LayerTapLayout& out) noexcept;

// Returns 0-based tap slot in [0, num_tap_layers - 1] matching layer_idx, or -1 if not tapped
// or cfg is invalid.
[[nodiscard]] int32_t find_tap_slot(const LayerTapConfig& cfg, uint32_t layer_idx) noexcept;

// Returns 64-bit byte offset from LayerTapBuffer base VA to [tap_slot, row_offset, 0..hidden_size)
// inside the requested lane, or -1 on invalid arguments or overflow.
[[nodiscard]] int64_t layer_tap_slice_offset_bytes(const LayerTapConfig& cfg, LayerTapLane lane,
                                                   uint32_t tap_slot, int64_t row_offset) noexcept;

} // namespace warp::hc
