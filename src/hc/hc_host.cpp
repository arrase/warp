#include "warp/checked_math.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/kernels/quantize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace warp::hc {
namespace {

constexpr uint32_t kHiddenAlignElems = 8U;
constexpr size_t kFp8ScaleAndAmaxBytes = kHcScratchAlignBytes + warp::kernels::kActAmaxScratchBytes;
constexpr size_t kMaxSignedOffsetBytes = static_cast<size_t>(std::numeric_limits<int64_t>::max());

struct Slice {
    size_t offset = 0U;
    size_t bytes = 0U;
};

[[nodiscard]] bool append_aligned_slice(size_t& cursor, size_t raw_bytes, size_t& offset_out,
                                        size_t& bytes_out) noexcept {
    if (raw_bytes == 0U) {
        return false;
    }
    size_t aligned_bytes = 0U;
    size_t next_cursor = 0U;
    if (!checked_align_up_pow2(raw_bytes, kHcScratchAlignBytes, aligned_bytes) ||
        !checked_add(cursor, aligned_bytes, next_cursor) || next_cursor > kMaxSignedOffsetBytes) {
        return false;
    }
    offset_out = cursor;
    bytes_out = raw_bytes;
    cursor = next_cursor;
    return true;
}

[[nodiscard]] bool compute_tap_layout_and_validate(const LayerTapConfig& cfg,
                                                   LayerTapLayout& out) noexcept {
    if (cfg.num_tap_layers == 0U || cfg.num_tap_layers > kLayerTapMaxLayers) {
        return false;
    }
    if (cfg.hidden_size == 0U || (cfg.hidden_size % kHiddenAlignElems) != 0U) {
        return false;
    }
    if (cfg.prefill_lane_capacity == 0U || cfg.decode_lane_capacity == 0U) {
        return false;
    }
    for (uint32_t i = 1U; i < cfg.num_tap_layers; ++i) {
        if (cfg.tap_layers[i] <= cfg.tap_layers[i - 1U]) {
            return false;
        }
    }

    size_t row_bytes = 0U;
    size_t prefill_rows = 0U;
    size_t prefill_bytes = 0U;
    size_t decode_rows = 0U;
    size_t decode_bytes = 0U;
    if (!checked_mul(static_cast<size_t>(cfg.hidden_size), sizeof(uint16_t), row_bytes) ||
        !checked_mul(static_cast<size_t>(cfg.num_tap_layers),
                     static_cast<size_t>(cfg.prefill_lane_capacity), prefill_rows) ||
        !checked_mul(prefill_rows, row_bytes, prefill_bytes) ||
        !checked_mul(static_cast<size_t>(cfg.num_tap_layers),
                     static_cast<size_t>(cfg.decode_lane_capacity), decode_rows) ||
        !checked_mul(decode_rows, row_bytes, decode_bytes)) {
        return false;
    }

    LayerTapLayout layout{};
    size_t cursor = 0U;
    if (size_t meta_bytes_unused = 0U;
        !append_aligned_slice(cursor, prefill_bytes, layout.prefill_lane_offset,
                              layout.prefill_lane_bytes) ||
        !append_aligned_slice(cursor, decode_bytes, layout.decode_lane_offset,
                              layout.decode_lane_bytes) ||
        !append_aligned_slice(cursor, sizeof(LayerTapGpuMeta), layout.meta_offset,
                              meta_bytes_unused)) {
        return false;
    }
    layout.total_bytes = cursor;
    out = layout;
    return true;
}

} // namespace

warp_status_t validate_hc_config(const HcConfig& cfg) noexcept {
    if (cfg.hc_count == 0U || cfg.hc_count > kHcMaxStreams) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.hidden_size == 0U || (cfg.hidden_size % kHiddenAlignElems) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t hc_hidden = 0ULL;
        !checked_mul(static_cast<uint64_t>(cfg.hc_count), static_cast<uint64_t>(cfg.hidden_size),
                     hc_hidden) ||
        hc_hidden > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.hc_lowrank == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t validate_layer_tap_config(const LayerTapConfig& cfg) noexcept {
    LayerTapLayout unused{};
    return compute_tap_layout_and_validate(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

size_t compute_hc_stream_bytes(const HcConfig& cfg, int64_t num_tokens) noexcept {
    if (num_tokens <= 0LL || validate_hc_config(cfg) != WARP_OK) {
        return 0U;
    }
    const size_t hc_hidden =
        static_cast<size_t>(cfg.hc_count) * static_cast<size_t>(cfg.hidden_size);
    size_t total_elems = 0U;
    size_t total_bytes = 0U;
    if (!checked_mul(static_cast<size_t>(num_tokens), hc_hidden, total_elems) ||
        !checked_mul(total_elems, sizeof(uint16_t), total_bytes) ||
        total_bytes > kMaxSignedOffsetBytes) {
        return 0U;
    }
    return total_bytes;
}

warp_status_t compute_hc_scratch_plan(const HcConfig& cfg, int64_t num_tokens,
                                      bool include_hyper_pong, HcScratchPlan& out,
                                      bool with_quant_scratch) noexcept {
    out = {};
    if (num_tokens <= 0LL || validate_hc_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto tokens = static_cast<size_t>(num_tokens);
    const size_t hc_hidden =
        static_cast<size_t>(cfg.hc_count) * static_cast<size_t>(cfg.hidden_size);

    size_t hyper_elems = 0U;
    size_t hyper_normed_raw = 0U;
    size_t mix_down_elems = 0U;
    size_t mix_down_raw = 0U;
    size_t inject_elems = 0U;
    size_t inject_raw = 0U;
    size_t block_elems = 0U;
    size_t block_raw = 0U;
    if (!checked_mul(tokens, hc_hidden, hyper_elems) ||
        !checked_mul(hyper_elems, sizeof(uint16_t), hyper_normed_raw) ||
        !checked_mul(tokens, static_cast<size_t>(cfg.hc_lowrank), mix_down_elems) ||
        !checked_mul(mix_down_elems, sizeof(uint16_t), mix_down_raw) ||
        !checked_mul(tokens, static_cast<size_t>(cfg.hc_count), inject_elems) ||
        !checked_mul(inject_elems, sizeof(float), inject_raw) ||
        !checked_mul(tokens, static_cast<size_t>(cfg.hidden_size), block_elems) ||
        !checked_mul(block_elems, sizeof(uint16_t), block_raw)) {
        return WARP_ERR_INVALID_ARG;
    }

    HcScratchPlan plan{};
    size_t cursor = 0U;
    if (!append_aligned_slice(cursor, hyper_normed_raw, plan.hyper_normed_offset,
                              plan.hyper_normed_bytes) ||
        !append_aligned_slice(cursor, mix_down_raw, plan.mix_down_offset, plan.mix_down_bytes) ||
        !append_aligned_slice(cursor, hyper_normed_raw, plan.mix_up_offset, plan.mix_up_bytes) ||
        !append_aligned_slice(cursor, inject_raw, plan.injection_weights_offset,
                              plan.injection_weights_bytes) ||
        !append_aligned_slice(cursor, block_raw, plan.block_input_offset, plan.block_input_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (include_hyper_pong) {
        const size_t pong_raw = compute_hc_stream_bytes(cfg, num_tokens);
        if (!append_aligned_slice(cursor, pong_raw, plan.hyper_pong_offset,
                                  plan.hyper_pong_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (with_quant_scratch) {
        const size_t max_k = std::max(hc_hidden, static_cast<size_t>(cfg.hc_lowrank));
        size_t quant_act_raw = 0U;
        if (!checked_mul(tokens, max_k, quant_act_raw) ||
            !append_aligned_slice(cursor, quant_act_raw, plan.quant_act_offset,
                                  plan.quant_act_bytes) ||
            !append_aligned_slice(cursor, kFp8ScaleAndAmaxBytes, plan.quant_scales_offset,
                                  plan.quant_scales_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    plan.total_bytes = cursor;
    if (verify_hc_scratch_disjoint(plan) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    out = plan;
    return WARP_OK;
}

warp_status_t verify_hc_scratch_disjoint(const HcScratchPlan& plan) noexcept {
    if (plan.total_bytes == 0U || (plan.total_bytes % kHcScratchAlignBytes) != 0U ||
        plan.total_bytes > kMaxSignedOffsetBytes) {
        return WARP_ERR_INVALID_ARG;
    }
    if (plan.hyper_normed_bytes == 0U || plan.mix_down_bytes == 0U || plan.mix_up_bytes == 0U ||
        plan.injection_weights_bytes == 0U || plan.block_input_bytes == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (plan.hyper_pong_bytes == 0U && plan.hyper_pong_offset != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const bool has_quant_act = plan.quant_act_bytes > 0U;
    if (const bool has_quant_scales = plan.quant_scales_bytes > 0U;
        has_quant_act != has_quant_scales) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!has_quant_act && (plan.quant_act_offset != 0U || plan.quant_scales_offset != 0U)) {
        return WARP_ERR_INVALID_ARG;
    }

    std::array<Slice, 8U> slices = {
        Slice{.offset = plan.hyper_normed_offset, .bytes = plan.hyper_normed_bytes},
        Slice{.offset = plan.mix_down_offset, .bytes = plan.mix_down_bytes},
        Slice{.offset = plan.mix_up_offset, .bytes = plan.mix_up_bytes},
        Slice{.offset = plan.injection_weights_offset, .bytes = plan.injection_weights_bytes},
        Slice{.offset = plan.block_input_offset, .bytes = plan.block_input_bytes},
        Slice{},
        Slice{},
        Slice{},
    };
    size_t slice_count = 5U;
    if (plan.hyper_pong_bytes > 0U) {
        slices[slice_count++] =
            Slice{.offset = plan.hyper_pong_offset, .bytes = plan.hyper_pong_bytes};
    }
    if (has_quant_act) {
        slices[slice_count++] =
            Slice{.offset = plan.quant_act_offset, .bytes = plan.quant_act_bytes};
        slices[slice_count++] =
            Slice{.offset = plan.quant_scales_offset, .bytes = plan.quant_scales_bytes};
    }

    std::array<size_t, 8U> ends{};
    for (size_t i = 0U; i < slice_count; ++i) {
        if ((slices[i].offset % kHcScratchAlignBytes) != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t end = 0U;
        if (!checked_add(slices[i].offset, slices[i].bytes, end) || end > plan.total_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        ends[i] = end;
    }

    for (size_t i = 0U; i < slice_count; ++i) {
        for (size_t j = i + 1U; j < slice_count; ++j) {
            const bool disjoint = (ends[i] <= slices[j].offset) || (ends[j] <= slices[i].offset);
            if (!disjoint) {
                return WARP_ERR_INVALID_ARG;
            }
        }
    }
    return WARP_OK;
}

warp_status_t compute_layer_tap_layout(const LayerTapConfig& cfg, LayerTapLayout& out) noexcept {
    if (!compute_tap_layout_and_validate(cfg, out)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

int32_t find_tap_slot(const LayerTapConfig& cfg, uint32_t layer_idx) noexcept {
    if (validate_layer_tap_config(cfg) != WARP_OK) {
        return -1;
    }
    for (uint32_t i = 0U; i < cfg.num_tap_layers; ++i) {
        if (cfg.tap_layers[i] == layer_idx) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

int64_t layer_tap_slice_offset_bytes(const LayerTapConfig& cfg, LayerTapLane lane,
                                     uint32_t tap_slot, int64_t row_offset) noexcept {
    LayerTapLayout layout{};
    if (compute_layer_tap_layout(cfg, layout) != WARP_OK) {
        return -1LL;
    }
    if (tap_slot >= cfg.num_tap_layers || row_offset < 0LL) {
        return -1LL;
    }

    size_t lane_offset = 0U;
    uint32_t lane_capacity = 0U;
    switch (lane) {
    case LayerTapLane::Prefill:
        lane_offset = layout.prefill_lane_offset;
        lane_capacity = cfg.prefill_lane_capacity;
        break;
    case LayerTapLane::Decode:
        lane_offset = layout.decode_lane_offset;
        lane_capacity = cfg.decode_lane_capacity;
        break;
    default:
        return -1LL;
    }

    if (std::cmp_greater_equal(row_offset, lane_capacity)) {
        return -1LL;
    }

    size_t slot_base_row = 0U;
    size_t row_index = 0U;
    size_t row_bytes = 0U;
    size_t rel_bytes = 0U;
    size_t abs_bytes = 0U;
    if (!checked_mul(static_cast<size_t>(tap_slot), static_cast<size_t>(lane_capacity),
                     slot_base_row) ||
        !checked_add(slot_base_row, static_cast<size_t>(row_offset), row_index) ||
        !checked_mul(static_cast<size_t>(cfg.hidden_size), sizeof(uint16_t), row_bytes) ||
        !checked_mul(row_index, row_bytes, rel_bytes) ||
        !checked_add(lane_offset, rel_bytes, abs_bytes) || abs_bytes > kMaxSignedOffsetBytes) {
        return -1LL;
    }
    return static_cast<int64_t>(abs_bytes);
}

} // namespace warp::hc
