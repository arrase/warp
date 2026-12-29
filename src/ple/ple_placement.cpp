#include "warp/ple/ple_types.hpp"

#include "warp/checked_math.hpp"
#include "warp/kernels/quantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::ple {
namespace {

[[nodiscard]] constexpr bool is_power_of_two_u32(uint32_t value) noexcept {
    return value != 0U && (value & (value - 1U)) == 0U;
}

[[nodiscard]] constexpr bool is_valid_placement(PlePlacement placement) noexcept {
    return placement == PlePlacement::Auto || placement == PlePlacement::NvmeIoUring ||
           placement == PlePlacement::HostRam;
}

[[nodiscard]] bool append_aligned_slice(size_t& cursor, size_t raw_bytes, size_t& offset_out,
                                        size_t& bytes_out) noexcept {
    constexpr auto kMaxSignedOffsetBytes = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    if (raw_bytes == 0U) {
        return false;
    }
    size_t aligned_bytes = 0U;
    size_t next_cursor = 0U;
    if (!checked_align_up_pow2(raw_bytes, kPleScratchAlignBytes, aligned_bytes) ||
        !checked_add(cursor, aligned_bytes, next_cursor) || next_cursor > kMaxSignedOffsetBytes) {
        return false;
    }
    offset_out = cursor;
    bytes_out = raw_bytes;
    cursor = next_cursor;
    return true;
}

} // namespace

warp_status_t validate_ple_config(const PleConfig& cfg) noexcept {
    if (cfg.vocab_size == 0U || cfg.hidden_size == 0U || cfg.hc_count == 0U ||
        cfg.ple_embed_dim == 0U || cfg.ple_conv_kernel_size == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.ngram_size < 2U || cfg.ngram_size > 3U || cfg.heads_per_ngram == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (ple_head_dim(cfg) != kPleRowDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.ngram_vocab_size_base < 2ULL || cfg.make_ngram_vocab_size_divisible_by == 0U ||
        cfg.eos_token_id < 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

uint64_t compute_ple_conv_state_bytes(const PleConfig& cfg, uint32_t max_slots) noexcept {
    if (validate_ple_config(cfg) != WARP_OK || max_slots == 0U) {
        return 0ULL;
    }
    const uint64_t state_len = short_conv_state_len(cfg);
    uint64_t hc_hidden = 0ULL;
    uint64_t elems_per_slot = 0ULL;
    uint64_t bytes_per_slot = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(cfg.hc_count), static_cast<uint64_t>(cfg.hidden_size),
                     hc_hidden) ||
        !checked_mul(hc_hidden, state_len, elems_per_slot) ||
        !checked_mul(elems_per_slot, static_cast<uint64_t>(sizeof(uint16_t)), bytes_per_slot) ||
        !checked_mul(bytes_per_slot, static_cast<uint64_t>(max_slots), total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

uint64_t compute_ple_conv_stage_bytes(const PleConfig& cfg, uint32_t max_slots,
                                      uint32_t max_spec_steps) noexcept {
    if (validate_ple_config(cfg) != WARP_OK || max_slots == 0U || max_spec_steps == 0U ||
        max_spec_steps > kPleMaxSpecWindow) {
        return 0ULL;
    }
    uint64_t hc_hidden = 0ULL;
    uint64_t elems_per_slot = 0ULL;
    uint64_t bytes_per_slot = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(cfg.hc_count), static_cast<uint64_t>(cfg.hidden_size),
                     hc_hidden) ||
        !checked_mul(hc_hidden, static_cast<uint64_t>(max_spec_steps), elems_per_slot) ||
        !checked_mul(elems_per_slot, static_cast<uint64_t>(sizeof(uint16_t)), bytes_per_slot) ||
        !checked_mul(bytes_per_slot, static_cast<uint64_t>(max_slots), total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

warp_status_t compute_ple_scratch_plan(const PleConfig& cfg, uint32_t max_tokens,
                                       PleScratchPlan& out) noexcept {
    out = {};
    if (validate_ple_config(cfg) != WARP_OK || max_tokens == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto tokens = static_cast<size_t>(max_tokens);
    size_t hc_hidden = 0U;
    size_t ple_emb_elems = 0U;
    size_t ple_emb_raw = 0U;
    size_t hc_elems = 0U;
    size_t hc_bf16_raw = 0U;
    size_t val_elems = 0U;
    size_t val_bf16_raw = 0U;
    if (!checked_mul(static_cast<size_t>(cfg.hc_count), static_cast<size_t>(cfg.hidden_size),
                     hc_hidden) ||
        !checked_mul(tokens, static_cast<size_t>(cfg.ple_embed_dim), ple_emb_elems) ||
        !checked_mul(ple_emb_elems, sizeof(uint16_t), ple_emb_raw) ||
        !checked_mul(tokens, hc_hidden, hc_elems) ||
        !checked_mul(hc_elems, sizeof(uint16_t), hc_bf16_raw) ||
        !checked_mul(tokens, static_cast<size_t>(cfg.hidden_size), val_elems) ||
        !checked_mul(val_elems, sizeof(uint16_t), val_bf16_raw)) {
        return WARP_ERR_INVALID_ARG;
    }

    PleScratchPlan plan{};
    size_t cursor = 0U;
    if (!append_aligned_slice(cursor, ple_emb_raw, plan.ple_embeddings_offset,
                              plan.ple_embeddings_bytes) ||
        !append_aligned_slice(cursor, hc_bf16_raw, plan.key_proj_offset, plan.key_proj_bytes) ||
        !append_aligned_slice(cursor, val_bf16_raw, plan.value_proj_offset,
                              plan.value_proj_bytes) ||
        !append_aligned_slice(cursor, hc_bf16_raw, plan.query_normed_offset,
                              plan.query_normed_bytes) ||
        !append_aligned_slice(cursor, hc_bf16_raw, plan.gated_value_offset,
                              plan.gated_value_bytes) ||
        !append_aligned_slice(cursor, hc_bf16_raw, plan.conv_in_offset, plan.conv_in_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    constexpr auto kMaxSignedOffsetBytes = static_cast<size_t>(std::numeric_limits<int64_t>::max());
    size_t codes_aligned = 0U;
    size_t fp8_extra_raw = 0U;
    size_t fp8_extra_aligned = 0U;
    size_t fp8_act_quant_bytes = 0U;
    const size_t mxfp8_scales_raw = warp::kernels::mxfp8_scale_buffer_bytes(
        static_cast<int64_t>(tokens), static_cast<int64_t>(cfg.ple_embed_dim));
    size_t mxfp8_scales_aligned = 0U;
    size_t mxfp8_act_quant_bytes = 0U;
    size_t min_act_quant_total = 0U;
    if (mxfp8_scales_raw == 0U ||
        !checked_align_up_pow2(ple_emb_elems, kPleScratchAlignBytes, codes_aligned) ||
        !checked_add(kPleScratchAlignBytes, warp::kernels::kActAmaxScratchBytes, fp8_extra_raw) ||
        !checked_align_up_pow2(fp8_extra_raw, kPleScratchAlignBytes, fp8_extra_aligned) ||
        !checked_add(codes_aligned, fp8_extra_aligned, fp8_act_quant_bytes) ||
        !checked_align_up_pow2(mxfp8_scales_raw, kPleScratchAlignBytes, mxfp8_scales_aligned) ||
        !checked_add(codes_aligned, mxfp8_scales_aligned, mxfp8_act_quant_bytes) ||
        !checked_add(plan.query_normed_offset, std::max(fp8_act_quant_bytes, mxfp8_act_quant_bytes),
                     min_act_quant_total) ||
        min_act_quant_total > kMaxSignedOffsetBytes) {
        return WARP_ERR_INVALID_ARG;
    }
    plan.total_bytes = std::max(cursor, min_act_quant_total);
    out = plan;
    return WARP_OK;
}

uint64_t compute_ple_row_cache_bytes(uint32_t cache_rows) noexcept {
    if (cache_rows == 0U) {
        return 0ULL;
    }
    if (!is_power_of_two_u32(cache_rows) || cache_rows < kPleRowCacheWays) {
        return 0ULL;
    }
    uint64_t payload_bytes = 0ULL;
    uint64_t tag_bytes = 0ULL;
    uint64_t set_meta_bytes = 0ULL;
    uint64_t subtotal = 0ULL;
    uint64_t total = 0ULL;
    const auto num_sets = static_cast<uint64_t>(cache_rows / kPleRowCacheWays);
    if (!checked_mul(static_cast<uint64_t>(cache_rows), static_cast<uint64_t>(kPleRowBytes),
                     payload_bytes) ||
        !checked_mul(static_cast<uint64_t>(cache_rows), kPleRowCacheTagBytes, tag_bytes) ||
        !checked_mul(num_sets, kPleRowCacheSetMetaBytes, set_meta_bytes)) {
        return 0ULL;
    }
    if (!checked_add(payload_bytes, tag_bytes, subtotal) ||
        !checked_add(subtotal, set_meta_bytes, total)) {
        return 0ULL;
    }
    return total;
}

uint64_t compute_ple_iouring_host_ram_bytes(uint32_t queue_depth, uint32_t cache_rows) noexcept {
    if (queue_depth == 0U) {
        return 0ULL;
    }
    const uint64_t cache_bytes = compute_ple_row_cache_bytes(cache_rows);
    if (cache_rows != 0U && cache_bytes == 0ULL) {
        return 0ULL;
    }
    uint64_t bounce_bytes = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(queue_depth), static_cast<uint64_t>(kPleBounceSlotBytes),
                     bounce_bytes) ||
        !checked_add(cache_bytes, bounce_bytes, total) ||
        !checked_add(total, kPlePinnedSyncFlagBytes, total) ||
        !checked_add(total, kPleKeepAliveBufBytes, total)) {
        return 0ULL;
    }
    return total;
}

warp_status_t resolve_ple_placement(PlePlacement requested, uint64_t ple_section_bytes,
                                    uint64_t ple_iouring_ram_bytes,
                                    uint64_t effective_host_total_bytes,
                                    uint64_t host_ram_available_bytes, PlePlacement& out_resolved,
                                    uint64_t& out_host_ple_bytes) noexcept {
    out_resolved = PlePlacement::NvmeIoUring;
    out_host_ple_bytes = 0ULL;

    if (!is_valid_placement(requested)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (ple_section_bytes == 0ULL) {
        out_resolved = (requested == PlePlacement::HostRam) ? PlePlacement::HostRam
                                                            : PlePlacement::NvmeIoUring;
        out_host_ple_bytes = 0ULL;
        return WARP_OK;
    }
    if (requested == PlePlacement::NvmeIoUring) {
        out_resolved = PlePlacement::NvmeIoUring;
        out_host_ple_bytes = ple_iouring_ram_bytes;
        return WARP_OK;
    }
    if (requested == PlePlacement::HostRam) {
        out_resolved = PlePlacement::HostRam;
        out_host_ple_bytes = ple_section_bytes;
        return WARP_OK;
    }

    if (effective_host_total_bytes >= kPleAutoHostRamThresholdBytes &&
        host_ram_available_bytes >= ple_section_bytes) {
        out_resolved = PlePlacement::HostRam;
        out_host_ple_bytes = ple_section_bytes;
    } else {
        out_resolved = PlePlacement::NvmeIoUring;
        out_host_ple_bytes = ple_iouring_ram_bytes;
    }
    return WARP_OK;
}

} // namespace warp::ple
