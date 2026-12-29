#include "warp/checked_math.hpp"
#include "warp/qsa/qsa_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace warp::qsa {
namespace {

constexpr uint32_t kTailHeaderU32Count = 4U;
constexpr uint32_t kNvfp4HeadDim = 256U;

[[nodiscard]] bool is_valid_sub_block_bytes(uint32_t sub_block_bytes) noexcept {
    return sub_block_bytes == kKvSubBlock16KiB || sub_block_bytes == kKvSubBlock32KiB ||
           sub_block_bytes == kKvSubBlock64KiB;
}

[[nodiscard]] bool is_valid_kv_codec(QsaKvCodec codec) noexcept {
    return codec == QsaKvCodec::Int8 || codec == QsaKvCodec::Nvfp4Fwht256;
}

struct PerTokenPlaneBytes {
    uint64_t k_code = 0ULL;
    uint64_t k_scale = 0ULL;
    uint64_t k_global_scale = 0ULL;
    uint64_t kv_total = 0ULL;
    uint64_t indexer_k_per_group = 0ULL;
};

[[nodiscard]] bool compute_plane_unit_bytes(const QsaConfig& cfg,
                                            PerTokenPlaneBytes& out) noexcept {
    const auto kv_heads = static_cast<uint64_t>(cfg.num_kv_heads);
    const auto head_dim = static_cast<uint64_t>(cfg.head_dim);
    const auto idx_kv_heads = static_cast<uint64_t>(cfg.indexer_kv_heads);
    const auto idx_head_dim = static_cast<uint64_t>(cfg.indexer_head_dim);

    uint64_t k_code = 0ULL;
    uint64_t k_scale = 0ULL;
    uint64_t k_global = 0ULL;
    if (cfg.kv_codec == QsaKvCodec::Int8) {
        if (uint64_t groups = 0ULL; !checked_mul(kv_heads, head_dim, k_code) ||
                                    !checked_mul(kv_heads, head_dim / kQsaInt8GroupSize, groups) ||
                                    !checked_mul(groups, uint64_t{sizeof(uint16_t)}, k_scale)) {
            return false;
        }
        k_global = 0ULL;
    } else {
        if (!checked_mul(kv_heads, head_dim / uint64_t{2}, k_code) ||
            !checked_mul(kv_heads, head_dim / kQsaNvfp4GroupSize, k_scale) ||
            !checked_mul(kv_heads, uint64_t{sizeof(float)}, k_global)) {
            return false;
        }
    }

    uint64_t per_plane = 0ULL;
    uint64_t kv_total = 0ULL;
    if (!checked_add(k_code, k_scale, per_plane) || !checked_add(per_plane, k_global, per_plane) ||
        !checked_mul(uint64_t{2}, per_plane, kv_total)) {
        return false;
    }

    uint64_t idx_elems = 0ULL;
    uint64_t idx_group_bytes = 0ULL;
    if (!checked_mul(idx_kv_heads, idx_head_dim, idx_elems) ||
        !checked_mul(idx_elems, uint64_t{sizeof(uint16_t)}, idx_group_bytes)) {
        return false;
    }

    out = PerTokenPlaneBytes{
        .k_code = k_code,
        .k_scale = k_scale,
        .k_global_scale = k_global,
        .kv_total = kv_total,
        .indexer_k_per_group = idx_group_bytes,
    };
    return true;
}

[[nodiscard]] bool layout_block_for_groups(const QsaConfig& cfg, const PerTokenPlaneBytes& units,
                                           uint64_t groups, QsaKvBlockGeometry& out) noexcept {
    constexpr uint64_t kAlign = kQsaPlaneAlignBytes;
    const auto limit = static_cast<uint64_t>(cfg.sub_block_bytes);

    uint64_t tokens = 0ULL;
    if (!checked_mul(groups, static_cast<uint64_t>(cfg.indexer_compress_ratio), tokens)) {
        return false;
    }

    uint64_t k_codes_bytes = 0ULL;
    uint64_t k_scales_bytes = 0ULL;
    uint64_t k_global_bytes = 0ULL;
    uint64_t idx_bytes = 0ULL;
    if (!checked_mul(tokens, units.k_code, k_codes_bytes) ||
        !checked_mul(tokens, units.k_scale, k_scales_bytes) ||
        !checked_mul(tokens, units.k_global_scale, k_global_bytes) ||
        !checked_mul(groups, units.indexer_k_per_group, idx_bytes)) {
        return false;
    }

    uint64_t cursor = 0ULL;
    const uint64_t k_codes_off = cursor;
    if (!checked_add(cursor, k_codes_bytes, cursor) ||
        !checked_align_up_pow2(cursor, kAlign, cursor)) {
        return false;
    }

    const uint64_t v_codes_off = cursor;
    if (!checked_add(cursor, k_codes_bytes, cursor) ||
        !checked_align_up_pow2(cursor, kAlign, cursor)) {
        return false;
    }

    const uint64_t k_scales_off = cursor;
    if (!checked_add(cursor, k_scales_bytes, cursor) ||
        !checked_align_up_pow2(cursor, kAlign, cursor)) {
        return false;
    }

    const uint64_t v_scales_off = cursor;
    if (!checked_add(cursor, k_scales_bytes, cursor) ||
        !checked_align_up_pow2(cursor, kAlign, cursor)) {
        return false;
    }

    uint64_t k_global_off = 0ULL;
    uint64_t v_global_off = 0ULL;
    if (k_global_bytes > 0ULL) {
        k_global_off = cursor;
        if (!checked_add(cursor, k_global_bytes, cursor) ||
            !checked_align_up_pow2(cursor, kAlign, cursor)) {
            return false;
        }
        v_global_off = cursor;
        if (!checked_add(cursor, k_global_bytes, cursor) ||
            !checked_align_up_pow2(cursor, kAlign, cursor)) {
            return false;
        }
    }

    const uint64_t indexer_k_off = cursor;
    uint64_t used_bytes = 0ULL;
    if (!checked_add(indexer_k_off, idx_bytes, used_bytes) || used_bytes > limit) {
        return false;
    }

    out = QsaKvBlockGeometry{
        .sub_block_bytes = cfg.sub_block_bytes,
        .kv_bytes_per_token = static_cast<uint32_t>(units.kv_total),
        .k_code_bytes_per_token = static_cast<uint32_t>(units.k_code),
        .k_scale_bytes_per_token = static_cast<uint32_t>(units.k_scale),
        .k_global_scale_bytes_per_token = static_cast<uint32_t>(units.k_global_scale),
        .indexer_k_bytes_per_group = static_cast<uint32_t>(units.indexer_k_per_group),
        .groups_per_kv_block = static_cast<uint32_t>(groups),
        .tokens_per_kv_block = static_cast<uint32_t>(tokens),
        .block_ids_per_logical_block = 1U,
        .k_codes_offset = static_cast<uint32_t>(k_codes_off),
        .v_codes_offset = static_cast<uint32_t>(v_codes_off),
        .k_scales_offset = static_cast<uint32_t>(k_scales_off),
        .v_scales_offset = static_cast<uint32_t>(v_scales_off),
        .k_global_scales_offset = static_cast<uint32_t>(k_global_off),
        .v_global_scales_offset = static_cast<uint32_t>(v_global_off),
        .indexer_k_offset = static_cast<uint32_t>(indexer_k_off),
        .used_bytes_per_block = static_cast<uint32_t>(used_bytes),
    };
    return true;
}

[[nodiscard]] bool validate_mrope_sections(const QsaConfig& cfg) noexcept {
    if (cfg.rotary_dim == 0U || (cfg.rotary_dim % 2U) != 0U || cfg.rotary_dim > cfg.head_dim ||
        cfg.rotary_dim > cfg.indexer_head_dim) {
        return false;
    }
    const auto rotary_pairs = static_cast<uint64_t>(cfg.rotary_dim / 2U);
    if (const uint64_t section_sum = static_cast<uint64_t>(cfg.mrope_section[0]) +
                                     static_cast<uint64_t>(cfg.mrope_section[1]) +
                                     static_cast<uint64_t>(cfg.mrope_section[2]);
        section_sum != rotary_pairs) {
        return false;
    }
    if (cfg.mrope_interleaved) {
        if (cfg.mrope_section[1] > 0U &&
            (1ULL + (3ULL * static_cast<uint64_t>(cfg.mrope_section[1] - 1U))) >= rotary_pairs) {
            return false;
        }
        if (cfg.mrope_section[2] > 0U &&
            (2ULL + (3ULL * static_cast<uint64_t>(cfg.mrope_section[2] - 1U))) >= rotary_pairs) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool compute_geometry_and_validate(const QsaConfig& cfg,
                                                 QsaKvBlockGeometry& out) noexcept {
    if (cfg.num_q_heads == 0U || cfg.num_kv_heads == 0U ||
        (cfg.num_q_heads % cfg.num_kv_heads) != 0U) {
        return false;
    }
    if (!is_valid_kv_codec(cfg.kv_codec)) {
        return false;
    }
    if (cfg.head_dim == 0U || (cfg.head_dim % kQsaInt8GroupSize) != 0U) {
        return false;
    }
    if (cfg.kv_codec == QsaKvCodec::Nvfp4Fwht256 && cfg.head_dim != kNvfp4HeadDim) {
        return false;
    }
    if (cfg.indexer_q_heads == 0U || cfg.indexer_kv_heads != 1U || cfg.indexer_head_dim == 0U ||
        (cfg.indexer_head_dim % kQsaPlaneAlignBytes) != 0U) {
        return false;
    }
    if (!validate_mrope_sections(cfg)) {
        return false;
    }
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0F ||
        !std::isfinite(cfg.attn_scale) || cfg.attn_scale <= 0.0F ||
        !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        return false;
    }
    if (cfg.indexer_compress_ratio == 0U || cfg.indexer_budget == 0U ||
        (cfg.indexer_budget % cfg.indexer_compress_ratio) != 0U) {
        return false;
    }
    if (!is_valid_sub_block_bytes(cfg.sub_block_bytes)) {
        return false;
    }

    PerTokenPlaneBytes units{};
    if (!compute_plane_unit_bytes(cfg, units)) {
        return false;
    }

    uint64_t kv_per_group = 0ULL;
    uint64_t min_bytes_per_group = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(cfg.indexer_compress_ratio), units.kv_total,
                     kv_per_group) ||
        !checked_add(kv_per_group, units.indexer_k_per_group, min_bytes_per_group) ||
        min_bytes_per_group == 0ULL || min_bytes_per_group > cfg.sub_block_bytes) {
        return false;
    }

    uint64_t groups = static_cast<uint64_t>(cfg.sub_block_bytes) / min_bytes_per_group;
    while (groups > 0ULL) {
        if (layout_block_for_groups(cfg, units, groups, out)) {
            return true;
        }
        --groups;
    }
    return false;
}

[[nodiscard]] bool align_scratch_u64(uint64_t raw_bytes, uint64_t& out_aligned) noexcept {
    return checked_align_up_pow2(raw_bytes, static_cast<uint64_t>(kQsaScratchAlignBytes),
                                 out_aligned);
}

[[nodiscard]] bool checked_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) noexcept {
    uint64_t ab = 0ULL;
    return checked_mul(a, b, ab) && checked_mul(ab, c, out);
}

[[nodiscard]] bool checked_aligned_bytes(uint64_t a, uint64_t b, uint64_t elem_bytes,
                                         uint64_t& out_aligned) noexcept {
    uint64_t raw = 0ULL;
    return checked_mul3(a, b, elem_bytes, raw) && align_scratch_u64(raw, out_aligned);
}

} // namespace

bool qsa_kv_codec_from_c(warp_kv_codec_t c_codec, QsaKvCodec& out) noexcept {
    switch (c_codec) {
    case WARP_KV_CODEC_INT8:
        out = QsaKvCodec::Int8;
        return true;
    case WARP_KV_CODEC_NVFP4_FWHT256:
        out = QsaKvCodec::Nvfp4Fwht256;
        return true;
    default:
        return false;
    }
}

warp_kv_codec_t qsa_kv_codec_to_c(QsaKvCodec codec) noexcept {
    return (codec == QsaKvCodec::Int8) ? WARP_KV_CODEC_INT8 : WARP_KV_CODEC_NVFP4_FWHT256;
}

warp_status_t validate_qsa_config(const QsaConfig& cfg) noexcept {
    QsaKvBlockGeometry unused{};
    return compute_geometry_and_validate(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

warp_status_t compute_qsa_kv_block_geometry(const QsaConfig& cfg,
                                            QsaKvBlockGeometry& out) noexcept {
    if (!compute_geometry_and_validate(cfg, out)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t resolve_qsa_kv_token(const QsaConfig& cfg, uint32_t logical_pos,
                                   QsaKvTokenLocation& out) noexcept {
    QsaKvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t logical_block_idx = logical_pos / geom.tokens_per_kv_block;
    const uint32_t tok_in_block = logical_pos % geom.tokens_per_kv_block;
    const uint32_t group_in_block = tok_in_block / cfg.indexer_compress_ratio;
    const uint32_t tok_in_group = tok_in_block % cfg.indexer_compress_ratio;

    const uint32_t k_code_off = geom.k_codes_offset + (tok_in_block * geom.k_code_bytes_per_token);
    const uint32_t v_code_off = geom.v_codes_offset + (tok_in_block * geom.k_code_bytes_per_token);
    const uint32_t k_scale_off =
        geom.k_scales_offset + (tok_in_block * geom.k_scale_bytes_per_token);
    const uint32_t v_scale_off =
        geom.v_scales_offset + (tok_in_block * geom.k_scale_bytes_per_token);
    const uint32_t k_global_off =
        (geom.k_global_scale_bytes_per_token > 0U)
            ? (geom.k_global_scales_offset + (tok_in_block * geom.k_global_scale_bytes_per_token))
            : 0U;
    const uint32_t v_global_off =
        (geom.k_global_scale_bytes_per_token > 0U)
            ? (geom.v_global_scales_offset + (tok_in_block * geom.k_global_scale_bytes_per_token))
            : 0U;

    const uint32_t idx_off =
        geom.indexer_k_offset + (group_in_block * geom.indexer_k_bytes_per_group);

    out = QsaKvTokenLocation{
        .logical_pos = logical_pos,
        .logical_block_idx = logical_block_idx,
        .tok_in_block = tok_in_block,
        .group_in_block = group_in_block,
        .tok_in_group = tok_in_group,
        .k_codes_byte_offset = k_code_off,
        .v_codes_byte_offset = v_code_off,
        .k_scales_byte_offset = k_scale_off,
        .v_scales_byte_offset = v_scale_off,
        .k_global_scales_byte_offset = k_global_off,
        .v_global_scales_byte_offset = v_global_off,
        .indexer_k_byte_offset = idx_off,
    };
    return WARP_OK;
}

uint64_t compute_qsa_kv_blocks_for_tokens(const QsaConfig& cfg, uint64_t context_tokens) noexcept {
    if (context_tokens == 0ULL) {
        return 0ULL;
    }
    QsaKvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0ULL;
    }
    return ceil_div_u64(context_tokens, static_cast<uint64_t>(geom.tokens_per_kv_block));
}

uint64_t compute_qsa_kv_vmm_pages(const QsaConfig& cfg, uint32_t num_qsa_layers,
                                  uint64_t context_tokens, uint32_t batch_size) noexcept {
    if (num_qsa_layers == 0U || context_tokens == 0ULL || batch_size == 0U) {
        return 0ULL;
    }
    QsaKvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0ULL;
    }

    const uint64_t blocks_per_seq_layer =
        ceil_div_u64(context_tokens, static_cast<uint64_t>(geom.tokens_per_kv_block));
    uint64_t total_blocks = 0ULL;
    uint64_t raw_bytes = 0ULL;
    uint64_t aligned_bytes = 0ULL;
    if (!checked_mul(blocks_per_seq_layer, static_cast<uint64_t>(num_qsa_layers), total_blocks) ||
        !checked_mul(total_blocks, static_cast<uint64_t>(batch_size), total_blocks) ||
        !checked_mul(total_blocks, static_cast<uint64_t>(geom.sub_block_bytes), raw_bytes) ||
        !checked_align_up_pow2(raw_bytes, kVmmPageBytes, aligned_bytes)) {
        return 0ULL;
    }
    return aligned_bytes / kVmmPageBytes;
}

uint64_t compute_qsa_kv_vram_bytes(const QsaConfig& cfg, uint32_t num_qsa_layers,
                                   uint64_t context_tokens, uint32_t batch_size) noexcept {
    const uint64_t pages =
        compute_qsa_kv_vmm_pages(cfg, num_qsa_layers, context_tokens, batch_size);
    uint64_t total_bytes = 0ULL;
    if (pages == 0ULL || !checked_mul(pages, kVmmPageBytes, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

bool is_qsa_prefix_aligned(const QsaConfig& cfg, uint64_t prefix_tokens) noexcept {
    QsaKvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return false;
    }
    return (prefix_tokens % static_cast<uint64_t>(geom.tokens_per_kv_block)) == 0ULL;
}

uint32_t choose_qsa_split_kv(uint32_t max_active_selected_tokens, uint32_t num_kv_heads,
                             uint32_t sm_count, uint32_t min_kv_per_split) noexcept {
    if (max_active_selected_tokens == 0U || num_kv_heads == 0U || sm_count == 0U ||
        min_kv_per_split == 0U) {
        return 1U;
    }
    if (max_active_selected_tokens <= min_kv_per_split) {
        return 1U;
    }

    const uint64_t target_ctas = uint64_t{2} * static_cast<uint64_t>(sm_count);
    const uint64_t target_splits = ceil_div_u64(target_ctas, static_cast<uint64_t>(num_kv_heads));
    const uint64_t max_by_work =
        static_cast<uint64_t>(max_active_selected_tokens) / static_cast<uint64_t>(min_kv_per_split);
    const uint64_t splits =
        std::min({target_splits, max_by_work, static_cast<uint64_t>(kQsaMaxSplitsCap)});
    return static_cast<uint32_t>(std::max<uint64_t>(1ULL, splits));
}

warp_status_t plan_qsa_scratch(const QsaConfig& cfg, uint32_t q_len, uint32_t max_kv_len,
                               uint32_t sm_count, QsaScratchPlan& out, uint32_t q_tile,
                               uint32_t min_kv_per_split) noexcept {
    out = {};
    if (q_len == 0U || max_kv_len == 0U || sm_count == 0U || q_tile == 0U ||
        min_kv_per_split == 0U || validate_qsa_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t max_selected_u64 = 0ULL;
    if (!checked_add(static_cast<uint64_t>(cfg.indexer_budget),
                     static_cast<uint64_t>(cfg.indexer_compress_ratio - 1U), max_selected_u64) ||
        max_selected_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t eff_q_tile = std::min(q_len, q_tile);
    const uint64_t max_groups =
        static_cast<uint64_t>(max_kv_len) / static_cast<uint64_t>(cfg.indexer_compress_ratio);
    const auto active_selected = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(max_kv_len), max_selected_u64));
    const uint32_t num_splits =
        choose_qsa_split_kv(active_selected, cfg.num_kv_heads, sm_count, min_kv_per_split);

    // Persistent per-call outputs placed first so Phase 1 (Indexer) and Phase 2 (Sparse-Attn
    // split-KV) can cleanly overlay at stage_union_offset without clobbering selected_indices.
    uint64_t sel_elems = 0ULL;
    uint64_t sel_raw = 0ULL;
    uint64_t sel_aligned = 0ULL;
    uint64_t cnt_raw = 0ULL;
    uint64_t cnt_aligned = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(q_len), max_selected_u64, sel_elems) ||
        !checked_mul(sel_elems, uint64_t{sizeof(int32_t)}, sel_raw) ||
        !align_scratch_u64(sel_raw, sel_aligned) ||
        !checked_mul(static_cast<uint64_t>(q_len), uint64_t{sizeof(int32_t)}, cnt_raw) ||
        !align_scratch_u64(cnt_raw, cnt_aligned)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t cursor = 0ULL;
    const uint64_t sel_off = cursor;
    if (!checked_add(cursor, sel_aligned, cursor)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t cnt_off = cursor;
    if (!checked_add(cursor, cnt_aligned, cursor)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t stage_union_off = cursor;

    // Phase 1 (Indexer): indexer_scores + single-buffer radix topk_scratch (max_groups * uint32_t
    // per concurrent top-k row for in-place RadixThreshold compaction).
    uint32_t topk_q_tile = 0U;
    uint64_t scores_off = 0ULL;
    uint64_t scores_bytes = 0ULL;
    uint64_t topk_off = 0ULL;
    uint64_t topk_bytes = 0ULL;
    uint64_t topk_row_stride = 0ULL;
    uint64_t phase1_bytes = 0ULL;
    if (max_groups > 0ULL) {
        topk_q_tile = std::min(eff_q_tile, kQsaMaxTopkConcurrentRows);

        if (!checked_aligned_bytes(static_cast<uint64_t>(eff_q_tile), max_groups,
                                   uint64_t{sizeof(float)}, scores_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        scores_off = stage_union_off;

        if (!checked_aligned_bytes(max_groups, 1ULL, uint64_t{sizeof(uint32_t)}, topk_row_stride) ||
            !checked_mul(static_cast<uint64_t>(topk_q_tile), topk_row_stride, topk_bytes) ||
            !checked_add(scores_off, scores_bytes, topk_off) ||
            !checked_add(scores_bytes, topk_bytes, phase1_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    // Phase 2 (Sparse-Attn split-KV): partial_o + partial_lse overlaid at stage_union_off.
    uint64_t partial_o_off = 0ULL;
    uint64_t partial_o_bytes = 0ULL;
    uint64_t partial_lse_off = 0ULL;
    uint64_t partial_lse_bytes = 0ULL;
    uint64_t phase2_bytes = 0ULL;
    if (num_splits > 1U) {
        if (uint64_t lse_elems = 0ULL;
            !checked_mul3(static_cast<uint64_t>(q_len), static_cast<uint64_t>(cfg.num_q_heads),
                          static_cast<uint64_t>(num_splits), lse_elems) ||
            !checked_aligned_bytes(lse_elems, static_cast<uint64_t>(cfg.head_dim),
                                   uint64_t{sizeof(float)}, partial_o_bytes) ||
            !checked_aligned_bytes(lse_elems, 1ULL, uint64_t{sizeof(float)}, partial_lse_bytes) ||
            !checked_add(stage_union_off, partial_o_bytes, partial_lse_off) ||
            !checked_add(partial_o_bytes, partial_lse_bytes, phase2_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        partial_o_off = stage_union_off;
    }

    uint64_t total_bytes = 0ULL;
    if (!checked_add(stage_union_off, std::max(phase1_bytes, phase2_bytes), total_bytes) ||
        total_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    out = QsaScratchPlan{
        .indexer_q_tile = eff_q_tile,
        .topk_q_tile = topk_q_tile,
        .max_groups = static_cast<uint32_t>(max_groups),
        .max_selected_tokens = static_cast<uint32_t>(max_selected_u64),
        .num_splits = num_splits,
        .selected_indices_offset = static_cast<size_t>(sel_off),
        .selected_indices_bytes = static_cast<size_t>(sel_aligned),
        .selected_counts_offset = static_cast<size_t>(cnt_off),
        .selected_counts_bytes = static_cast<size_t>(cnt_aligned),
        .stage_union_offset = static_cast<size_t>(stage_union_off),
        .indexer_scores_offset = static_cast<size_t>(scores_off),
        .indexer_scores_bytes = static_cast<size_t>(scores_bytes),
        .topk_scratch_offset = static_cast<size_t>(topk_off),
        .topk_scratch_bytes = static_cast<size_t>(topk_bytes),
        .topk_row_stride_bytes = static_cast<size_t>(topk_row_stride),
        .partial_o_offset = static_cast<size_t>(partial_o_off),
        .partial_o_bytes = static_cast<size_t>(partial_o_bytes),
        .partial_lse_offset = static_cast<size_t>(partial_lse_off),
        .partial_lse_bytes = static_cast<size_t>(partial_lse_bytes),
        .total_scratch_bytes = static_cast<size_t>(total_bytes),
    };
    return WARP_OK;
}

size_t compute_qsa_scratch_bytes(const QsaConfig& cfg, uint32_t q_len, uint32_t max_kv_len,
                                 uint32_t sm_count, uint32_t q_tile,
                                 uint32_t min_kv_per_split) noexcept {
    QsaScratchPlan plan{};
    if (plan_qsa_scratch(cfg, q_len, max_kv_len, sm_count, plan, q_tile, min_kv_per_split) !=
        WARP_OK) {
        return 0U;
    }
    return plan.total_scratch_bytes;
}

warp_status_t compute_qsa_tail_state_layout(const QsaConfig& cfg, QsaTailStateLayout& out,
                                            uint32_t max_spec_window) noexcept {
    out = {};
    if (max_spec_window == 0U || max_spec_window > kQsaMaxSpecWindow ||
        validate_qsa_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t max_tail = cfg.indexer_compress_ratio - 1U;
    uint64_t staging_tokens = 0ULL;
    uint64_t k_floats = 0ULL;
    uint64_t entry_floats = 0ULL;
    uint64_t entry_bytes = 0ULL;
    if (!checked_add(static_cast<uint64_t>(max_tail), static_cast<uint64_t>(max_spec_window),
                     staging_tokens) ||
        !checked_mul(static_cast<uint64_t>(cfg.indexer_kv_heads),
                     static_cast<uint64_t>(cfg.indexer_head_dim), k_floats) ||
        // rotary_dim = (rotary_dim / 2) cos + (rotary_dim / 2) sin floats.
        !checked_add(k_floats, static_cast<uint64_t>(cfg.rotary_dim), entry_floats) ||
        !checked_mul(entry_floats, uint64_t{sizeof(float)}, entry_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    constexpr uint64_t kHeaderBytes = kTailHeaderU32Count * sizeof(uint32_t);
    uint64_t live_offset = 0ULL;
    uint64_t live_bytes = 0ULL;
    uint64_t staging_offset = 0ULL;
    uint64_t staging_bytes = 0ULL;
    uint64_t raw_total = 0ULL;
    uint64_t aligned_total = 0ULL;
    if (!checked_align_up_pow2(kHeaderBytes, static_cast<uint64_t>(kQsaPlaneAlignBytes),
                               live_offset) ||
        !checked_mul(static_cast<uint64_t>(max_tail), entry_bytes, live_bytes) ||
        !checked_add(live_offset, live_bytes, staging_offset) ||
        !checked_align_up_pow2(staging_offset, static_cast<uint64_t>(kQsaPlaneAlignBytes),
                               staging_offset) ||
        !checked_mul(staging_tokens, entry_bytes, staging_bytes) ||
        !checked_add(staging_offset, staging_bytes, raw_total) ||
        !align_scratch_u64(raw_total, aligned_total)) {
        return WARP_ERR_INVALID_ARG;
    }

    out = QsaTailStateLayout{
        .max_tail_tokens = max_tail,
        .rollback_staging_tokens = static_cast<uint32_t>(staging_tokens),
        .token_entry_floats = static_cast<uint32_t>(entry_floats),
        .token_entry_bytes = static_cast<uint32_t>(entry_bytes),
        .header_offset = 0U,
        .live_tail_offset = static_cast<size_t>(live_offset),
        .rollback_staging_offset = static_cast<size_t>(staging_offset),
        .bytes_per_slot_layer = static_cast<size_t>(aligned_total),
    };
    return WARP_OK;
}

size_t compute_qsa_tail_state_bytes(const QsaConfig& cfg, uint32_t max_slots,
                                    uint32_t num_qsa_layers, uint32_t max_spec_window) noexcept {
    if (max_slots == 0U || num_qsa_layers == 0U) {
        return 0U;
    }
    QsaTailStateLayout layout{};
    if (compute_qsa_tail_state_layout(cfg, layout, max_spec_window) != WARP_OK) {
        return 0U;
    }
    uint64_t slot_layers = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(max_slots), static_cast<uint64_t>(num_qsa_layers),
                     slot_layers) ||
        !checked_mul(slot_layers, static_cast<uint64_t>(layout.bytes_per_slot_layer),
                     total_bytes) ||
        total_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return 0U;
    }
    return static_cast<size_t>(total_bytes);
}

warp_status_t compute_qsa_group_plan(uint32_t past_kv_len, uint32_t q_len, uint32_t compress_ratio,
                                     uint32_t budget, QsaGroupPlan& out) noexcept {
    out = {};
    if (q_len == 0U || compress_ratio == 0U || budget == 0U || (budget % compress_ratio) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    uint32_t new_kv_len = 0U;
    uint32_t max_selected = 0U;
    if (!checked_add(past_kv_len, q_len, new_kv_len) ||
        !checked_add(budget, compress_ratio - 1U, max_selected)) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t init_groups = past_kv_len / compress_ratio;
    const uint32_t init_tail = past_kv_len % compress_ratio;
    const uint32_t final_groups = new_kv_len / compress_ratio;
    const uint32_t final_tail = new_kv_len % compress_ratio;

    out = QsaGroupPlan{
        .past_kv_len = past_kv_len,
        .q_len = q_len,
        .new_kv_len = new_kv_len,
        .initial_complete_groups = init_groups,
        .initial_tail_len = init_tail,
        .final_complete_groups = final_groups,
        .final_tail_len = final_tail,
        .newly_completed_groups = final_groups - init_groups,
        .topk_groups = budget / compress_ratio,
        .max_selected_tokens = max_selected,
        .prefix_group_aligned = (init_tail == 0U),
    };
    return WARP_OK;
}

warp_status_t compute_qsa_verify_boundaries(uint32_t past_kv_len, uint32_t nt,
                                            uint32_t compress_ratio, uint32_t budget,
                                            std::vector<QsaVerifyQueryBoundary>& out) {
    out.clear();
    QsaGroupPlan plan{};
    if (compute_qsa_group_plan(past_kv_len, nt, compress_ratio, budget, plan) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    out.reserve(nt);
    for (uint32_t i = 0U; i < nt; ++i) {
        const uint32_t q_pos = past_kv_len + i;
        const uint32_t kv_len = q_pos + 1U;
        const uint32_t eligible_groups = kv_len / compress_ratio;
        const uint32_t selected_groups = std::min(eligible_groups, plan.topk_groups);
        const uint32_t tail_count = kv_len % compress_ratio;
        const uint32_t total_selected = (selected_groups * compress_ratio) + tail_count;
        const bool completes = (tail_count == 0U);

        out.push_back(QsaVerifyQueryBoundary{
            .query_idx = i,
            .q_pos = q_pos,
            .eligible_complete_groups = eligible_groups,
            .selected_complete_groups = selected_groups,
            .tail_start_pos = eligible_groups * compress_ratio,
            .tail_count = tail_count,
            .total_selected_tokens = total_selected,
            .pad_tokens = plan.max_selected_tokens - total_selected,
            .completes_group = completes,
            .completed_group_idx = completes ? (eligible_groups - 1U) : 0U,
        });
    }
    return WARP_OK;
}

warp_status_t compute_qsa_rollback_state(uint32_t past_kv_len, uint32_t nt, uint32_t accept_count,
                                         uint32_t compress_ratio, QsaRollbackState& out) noexcept {
    out = {};
    if (nt == 0U || nt > kQsaMaxSpecWindow || accept_count > nt || compress_ratio == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    uint32_t verified_kv_len = 0U;
    if (!checked_add(past_kv_len, nt, verified_kv_len)) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t init_tail = past_kv_len % compress_ratio;
    const uint32_t verified_groups = verified_kv_len / compress_ratio;
    const uint32_t committed_kv_len = past_kv_len + accept_count;
    const uint32_t committed_groups = committed_kv_len / compress_ratio;
    const uint32_t committed_tail = committed_kv_len % compress_ratio;
    const uint32_t total_staged_committed = init_tail + accept_count;

    out = QsaRollbackState{
        .committed_kv_len = committed_kv_len,
        .committed_complete_groups = committed_groups,
        .committed_tail_len = committed_tail,
        .rolled_back_tokens = nt - accept_count,
        .rolled_back_groups = verified_groups - committed_groups,
        .staging_tail_start_idx = total_staged_committed - committed_tail,
        .tail_token_start_pos = committed_groups * compress_ratio,
    };
    return WARP_OK;
}

warp_status_t compute_mrope_inv_freq(const QsaConfig& cfg, std::vector<float>& out_inv_freq) {
    out_inv_freq.clear();
    if (validate_qsa_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t rotary_pairs = cfg.rotary_dim / 2U;
    const auto theta = static_cast<double>(cfg.rope_theta);
    const auto dim = static_cast<double>(cfg.rotary_dim);

    out_inv_freq.resize(rotary_pairs);
    for (uint32_t i = 0U; i < rotary_pairs; ++i) {
        const double exponent = (-2.0 * static_cast<double>(i)) / dim;
        out_inv_freq[i] = static_cast<float>(std::pow(theta, exponent));
    }
    return WARP_OK;
}

warp_status_t compute_mrope_axis_map(const QsaConfig& cfg, std::vector<uint8_t>& out_axis_map) {
    out_axis_map.clear();
    if (validate_qsa_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t rotary_pairs = cfg.rotary_dim / 2U;
    out_axis_map.assign(rotary_pairs, uint8_t{0U});

    if (cfg.mrope_interleaved) {
        for (uint32_t k = 0U; k < cfg.mrope_section[1]; ++k) {
            out_axis_map[1U + (3U * k)] = 1U;
        }
        for (uint32_t k = 0U; k < cfg.mrope_section[2]; ++k) {
            out_axis_map[2U + (3U * k)] = 2U;
        }
    } else {
        const uint32_t s0 = cfg.mrope_section[0];
        const uint32_t s1 = cfg.mrope_section[1];
        for (uint32_t k = s0; k < s0 + s1; ++k) {
            out_axis_map[k] = 1U;
        }
        for (uint32_t k = s0 + s1; k < rotary_pairs; ++k) {
            out_axis_map[k] = 2U;
        }
    }
    return WARP_OK;
}

} // namespace warp::qsa
