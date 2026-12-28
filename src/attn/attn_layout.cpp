#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace warp::attn {
namespace {

struct KSpans {
    int32_t span0_beg = 0;
    int32_t span0_end = 0;
    int32_t span1_beg = 0;
    int32_t span1_end = 0;
};

struct IsolatedSegmentSpan {
    int32_t k_beg = 0;
    int32_t k_end = 0;
    KSpans spans{};
};

[[nodiscard]] bool is_valid_sub_block_bytes(uint32_t sub_block_bytes) noexcept {
    return sub_block_bytes == kKvSubBlock16KiB || sub_block_bytes == kKvSubBlock32KiB ||
           sub_block_bytes == kKvSubBlock64KiB;
}

[[nodiscard]] bool is_valid_nonpaged_mask(AttnNonPagedMask mask) noexcept {
    return mask == AttnNonPagedMask::BidirectionalVarlen ||
           mask == AttnNonPagedMask::IsolatedQuestions;
}

[[nodiscard]] bool validate_isolated_units(std::span<const int32_t> unit_seg_offsets,
                                           std::span<const int32_t> seg_lengths,
                                           int total_k) noexcept {
    if (total_k <= 0 || unit_seg_offsets.size() < 2U || unit_seg_offsets.front() != 0 ||
        unit_seg_offsets.back() < 0 ||
        static_cast<size_t>(unit_seg_offsets.back()) != seg_lengths.size()) {
        return false;
    }

    int64_t running_k = 0LL;
    for (size_t u = 0U; u + 1U < unit_seg_offsets.size(); ++u) {
        const int32_t s_beg = unit_seg_offsets[u];
        const int32_t s_end = unit_seg_offsets[u + 1U];
        if (s_beg < 0 || s_end <= s_beg || static_cast<size_t>(s_end) > seg_lengths.size()) {
            return false;
        }
        for (int32_t s = s_beg; s < s_end; ++s) {
            const int32_t len = seg_lengths[static_cast<size_t>(s)];
            if (len <= 0) {
                return false;
            }
            running_k += static_cast<int64_t>(len);
            if (running_k > static_cast<int64_t>(total_k)) {
                return false;
            }
        }
    }
    return running_k == static_cast<int64_t>(total_k);
}

[[nodiscard]] bool lookup_isolated_k_span_len(std::span<const int32_t> unit_seg_offsets,
                                              std::span<const int32_t> seg_lengths, int32_t k_row,
                                              int64_t& active_k_out) noexcept {
    int32_t unit_k_beg = 0;
    for (size_t u = 0U; u + 1U < unit_seg_offsets.size(); ++u) {
        const int32_t s_beg = unit_seg_offsets[u];
        const int32_t s_end = unit_seg_offsets[u + 1U];
        int32_t unit_len = 0;
        for (int32_t s = s_beg; s < s_end; ++s) {
            unit_len += seg_lengths[static_cast<size_t>(s)];
        }
        if (const int32_t unit_k_end = unit_k_beg + unit_len; k_row >= unit_k_end) {
            unit_k_beg = unit_k_end;
            continue;
        }
        const int32_t state_len = seg_lengths[static_cast<size_t>(s_beg)];
        if (k_row < (unit_k_beg + state_len)) {
            active_k_out = static_cast<int64_t>(unit_len);
            return true;
        }
        int32_t seg_k = unit_k_beg + state_len;
        for (int32_t s = s_beg + 1; s < s_end; ++s) {
            const int32_t seg_len = seg_lengths[static_cast<size_t>(s)];
            if (k_row < (seg_k + seg_len)) {
                active_k_out = static_cast<int64_t>(state_len) + static_cast<int64_t>(seg_len);
                return true;
            }
            seg_k += seg_len;
        }
        return false;
    }
    return false;
}

void append_span_tiles(int32_t q_beg, int32_t q_end, KSpans spans, int tile_br,
                       std::vector<AttnNonPagedQTileDesc>& tiles_out) {
    for (int32_t q = q_beg; q < q_end;) {
        const int32_t count = std::min<int32_t>(tile_br, q_end - q);
        tiles_out.push_back(AttnNonPagedQTileDesc{
            .q_row_start = q,
            .q_row_count = count,
            .span0_k_beg = spans.span0_beg,
            .span0_k_end = spans.span0_end,
            .span1_k_beg = spans.span1_beg,
            .span1_k_end = spans.span1_end,
            .pad0 = 0,
            .pad1 = 0,
        });
        q += count;
    }
}

[[nodiscard]] bool has_same_spans(const AttnNonPagedQTileDesc& tile,
                                  const IsolatedSegmentSpan& seg) noexcept {
    return tile.span0_k_beg == seg.spans.span0_beg && tile.span0_k_end == seg.spans.span0_end &&
           tile.span1_k_beg == seg.spans.span1_beg && tile.span1_k_end == seg.spans.span1_end;
}

// Analytical isolated-questions visibility spans per unit:
//   - STATE segment attends to the entire unit [unit_k_beg, unit_k_end).
//   - Question 0 is contiguous with STATE and merges into a single KV span [unit_k_beg, qseg_end).
//   - Question j >= 1 attends to disjoint spans [unit_k_beg, state_k_end) U [qseg_beg, qseg_end).
[[nodiscard]] std::vector<IsolatedSegmentSpan>
build_isolated_segment_spans(std::span<const int32_t> unit_seg_offsets,
                             std::span<const int32_t> seg_lengths) {
    std::vector<IsolatedSegmentSpan> seg_spans;
    seg_spans.reserve(seg_lengths.size());

    int32_t unit_k_beg = 0;
    for (size_t u = 0U; u + 1U < unit_seg_offsets.size(); ++u) {
        const int32_t s_beg = unit_seg_offsets[u];
        const int32_t s_end = unit_seg_offsets[u + 1U];
        int32_t unit_len = 0;
        for (int32_t s = s_beg; s < s_end; ++s) {
            unit_len += seg_lengths[static_cast<size_t>(s)];
        }
        const int32_t unit_k_end = unit_k_beg + unit_len;
        const int32_t state_k_end = unit_k_beg + seg_lengths[static_cast<size_t>(s_beg)];

        seg_spans.push_back(IsolatedSegmentSpan{
            .k_beg = unit_k_beg,
            .k_end = state_k_end,
            .spans = KSpans{.span0_beg = unit_k_beg, .span0_end = unit_k_end},
        });

        int32_t qseg_k_beg = state_k_end;
        for (int32_t s = s_beg + 1; s < s_end; ++s) {
            const int32_t qseg_k_end = qseg_k_beg + seg_lengths[static_cast<size_t>(s)];
            const KSpans spans = (qseg_k_beg == state_k_end)
                                     ? KSpans{.span0_beg = unit_k_beg, .span0_end = qseg_k_end}
                                     : KSpans{
                                           .span0_beg = unit_k_beg,
                                           .span0_end = state_k_end,
                                           .span1_beg = qseg_k_beg,
                                           .span1_end = qseg_k_end,
                                       };
            seg_spans.push_back(
                IsolatedSegmentSpan{.k_beg = qseg_k_beg, .k_end = qseg_k_end, .spans = spans});
            qseg_k_beg = qseg_k_end;
        }
        unit_k_beg = unit_k_end;
    }
    return seg_spans;
}

// Map pruned Q rows (q_row_offsets -> K row index) to their owning segment span, coalescing
// consecutive Q rows that share identical KV spans up to tile_br rows per Q-tile.
[[nodiscard]] warp_status_t
emit_mapped_isolated_q_tiles(std::span<const IsolatedSegmentSpan> seg_spans,
                             std::span<const int32_t> q_row_offsets, int total_k, int tile_br,
                             std::vector<AttnNonPagedQTileDesc>& tiles_out) {
    size_t seg_idx = 0U;
    for (size_t qi = 0U; qi < q_row_offsets.size(); ++qi) {
        const int32_t k_row = q_row_offsets[qi];
        if (k_row < 0 || k_row >= total_k) {
            tiles_out.clear();
            return WARP_ERR_INVALID_ARG;
        }
        if (k_row < seg_spans[seg_idx].k_beg || k_row >= seg_spans[seg_idx].k_end) {
            const auto it = std::ranges::upper_bound(seg_spans, k_row, std::ranges::less{},
                                                     &IsolatedSegmentSpan::k_end);
            seg_idx = static_cast<size_t>(it - seg_spans.begin());
        }
        const IsolatedSegmentSpan& seg = seg_spans[seg_idx];
        const auto q_i32 = static_cast<int32_t>(qi);
        if (!tiles_out.empty() && tiles_out.back().q_row_count < tile_br &&
            (tiles_out.back().q_row_start + tiles_out.back().q_row_count) == q_i32 &&
            has_same_spans(tiles_out.back(), seg)) {
            tiles_out.back().q_row_count += 1;
        } else {
            tiles_out.push_back(AttnNonPagedQTileDesc{
                .q_row_start = q_i32,
                .q_row_count = 1,
                .span0_k_beg = seg.spans.span0_beg,
                .span0_k_end = seg.spans.span0_end,
                .span1_k_beg = seg.spans.span1_beg,
                .span1_k_end = seg.spans.span1_end,
                .pad0 = 0,
                .pad1 = 0,
            });
        }
    }
    return WARP_OK;
}

[[nodiscard]] bool compute_geometry_and_validate(const AttnLayerConfig& cfg,
                                                 KvBlockGeometry& out) noexcept {
    if (cfg.head_dim <= 0 || (cfg.head_dim % 16) != 0) {
        return false;
    }
    if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0 ||
        (cfg.n_head / cfg.n_kv) > kAttnMaxGroupSize) {
        return false;
    }
    if (cfg.window_size < 0 || cfg.max_chunk_tokens < 1 || cfg.ring_capacity_tokens < 0) {
        return false;
    }
    if (cfg.window_size == 0 && cfg.ring_capacity_tokens > 0) {
        return false;
    }
    if (!std::isfinite(cfg.attn_scale) || cfg.attn_scale <= 0.0F) {
        return false;
    }
    if (!is_valid_sub_block_bytes(cfg.sub_block_bytes)) {
        return false;
    }

    uint32_t plane_bytes = 0U;
    uint32_t k_plane_bytes = 0U;
    uint32_t v_plane_offset_bytes = 0U;
    int block_ids_per_logical_block = 0;
    uint32_t total_planes = 0U;

    switch (cfg.kv_layout) {
    case KvStorageLayout::UnifiedKV:
        if (cfg.k_eq_v) {
            return false;
        }
        plane_bytes = cfg.sub_block_bytes / 2U;
        k_plane_bytes = plane_bytes;
        v_plane_offset_bytes = plane_bytes;
        block_ids_per_logical_block = 1;
        total_planes = 2U;
        break;
    case KvStorageLayout::SplitKV:
        if (cfg.k_eq_v) {
            return false;
        }
        plane_bytes = cfg.sub_block_bytes;
        k_plane_bytes = plane_bytes;
        v_plane_offset_bytes = 0U;
        block_ids_per_logical_block = 2;
        total_planes = 2U;
        break;
    case KvStorageLayout::VOnly:
        if (!cfg.k_eq_v) {
            return false;
        }
        plane_bytes = cfg.sub_block_bytes;
        k_plane_bytes = 0U;
        v_plane_offset_bytes = 0U;
        block_ids_per_logical_block = 1;
        total_planes = 1U;
        break;
    default:
        return false;
    }

    const uint64_t bpt_kv_u64 =
        static_cast<uint64_t>(cfg.n_kv) * static_cast<uint64_t>(cfg.head_dim) * sizeof(uint16_t);
    if (bpt_kv_u64 > static_cast<uint64_t>(plane_bytes)) {
        return false;
    }
    const auto bytes_per_token_kv = static_cast<uint32_t>(bpt_kv_u64);
    const auto block_tokens = static_cast<int>(plane_bytes / bytes_per_token_kv);

    if (cfg.window_size > 0 && cfg.ring_capacity_tokens > 0) {
        const int64_t min_ring =
            static_cast<int64_t>(cfg.window_size - 1) + static_cast<int64_t>(cfg.max_chunk_tokens);
        if (static_cast<int64_t>(cfg.ring_capacity_tokens) < min_ring ||
            (cfg.ring_capacity_tokens % block_tokens) != 0) {
            return false;
        }
    }

    out = KvBlockGeometry{
        .bytes_per_token_kv = bytes_per_token_kv,
        .bytes_per_token_total = bytes_per_token_kv * total_planes,
        .block_tokens = block_tokens,
        .block_ids_per_logical_block = block_ids_per_logical_block,
        .k_plane_bytes = k_plane_bytes,
        .v_plane_offset_bytes = v_plane_offset_bytes,
    };
    return true;
}

[[nodiscard]] bool estimate_group_kv_bytes(int num_layers, const AttnLayerConfig& cfg,
                                           int64_t context_tokens, int batch_size,
                                           uint64_t& out_bytes) noexcept {
    out_bytes = 0ULL;
    if (num_layers == 0) {
        return true;
    }
    KvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return false;
    }

    uint64_t logical_blocks_per_seq = 0ULL;
    if (cfg.window_size > 0) {
        const int64_t cap_tokens = (cfg.ring_capacity_tokens > 0)
                                       ? static_cast<int64_t>(cfg.ring_capacity_tokens)
                                       : (static_cast<int64_t>(cfg.window_size - 1) +
                                          static_cast<int64_t>(cfg.max_chunk_tokens));
        if (cfg.ring_capacity_tokens == 0 && context_tokens > cap_tokens) {
            // Dynamic linear paging on SWA can straddle 1 extra partial block at the window start.
            const uint64_t straddle_tokens =
                static_cast<uint64_t>(cap_tokens) + static_cast<uint64_t>(geom.block_tokens - 1);
            logical_blocks_per_seq =
                ceil_div_u64(straddle_tokens, static_cast<uint64_t>(geom.block_tokens));
        } else {
            const int64_t stored_tokens = std::min(context_tokens, cap_tokens);
            logical_blocks_per_seq = ceil_div_u64(static_cast<uint64_t>(stored_tokens),
                                                  static_cast<uint64_t>(geom.block_tokens));
        }
    } else {
        logical_blocks_per_seq = ceil_div_u64(static_cast<uint64_t>(context_tokens),
                                              static_cast<uint64_t>(geom.block_tokens));
    }

    uint64_t total = logical_blocks_per_seq;
    const bool ok =
        checked_mul(total, static_cast<uint64_t>(geom.block_ids_per_logical_block), total) &&
        checked_mul(total, static_cast<uint64_t>(num_layers), total) &&
        checked_mul(total, static_cast<uint64_t>(batch_size), total) &&
        checked_mul(total, static_cast<uint64_t>(cfg.sub_block_bytes), total) &&
        checked_align_up_pow2(total, kVmmPageBytes, total);
    out_bytes = ok ? total : 0ULL;
    return ok;
}

} // namespace

bool is_supported_phase06_head_dim(int head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512;
}

bool is_supported_phase11_nonpaged_head_dim(int head_dim) noexcept {
    return head_dim == 64 || head_dim == 80 || head_dim == 256 || head_dim == 512;
}

bool is_supported_nonpaged_unpad_head_dim(int head_dim, int unpadded_head_dim) noexcept {
    if (!is_supported_phase11_nonpaged_head_dim(head_dim)) {
        return false;
    }
    if (unpadded_head_dim == 0 || unpadded_head_dim == head_dim) {
        return true;
    }
    return head_dim == 80 && unpadded_head_dim == 72;
}

warp_status_t validate_nonpaged_tile_slice(int total_tiles, int tile_offset,
                                           int num_q_tiles) noexcept {
    if (total_tiles <= 0 || tile_offset < 0 || num_q_tiles <= 0 || tile_offset >= total_tiles ||
        num_q_tiles > (total_tiles - tile_offset)) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t validate_attn_bidir_spans(std::span<const AttnBidirSpan> spans, int kv_len) noexcept {
    if (kv_len < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    int32_t prev_end = 0;
    for (const AttnBidirSpan& s : spans) {
        if (s.start < prev_end || s.end <= s.start || s.end > kv_len) {
            return WARP_ERR_INVALID_ARG;
        }
        prev_end = s.end;
    }
    return WARP_OK;
}

warp_status_t validate_attn_layer_config(const AttnLayerConfig& cfg) noexcept {
    KvBlockGeometry unused{};
    return compute_geometry_and_validate(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

warp_status_t validate_attn_nonpaged_config(const AttnNonPagedConfig& cfg) noexcept {
    if (cfg.head_dim <= 0 || (cfg.head_dim % 16) != 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0 ||
        (cfg.n_head / cfg.n_kv) > kAttnMaxGroupSize) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(cfg.attn_scale) || cfg.attn_scale <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_valid_nonpaged_mask(cfg.mask)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.window_size < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t validate_nonpaged_cu_seqlens(std::span<const int32_t> cu_q,
                                           std::span<const int32_t> cu_k, int total_q,
                                           int total_k) noexcept {
    if (total_q <= 0 || total_k <= 0 || cu_q.size() < 2U || cu_q.size() != cu_k.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cu_q.front() != 0 || cu_q.back() != total_q || cu_k.front() != 0 ||
        cu_k.back() != total_k) {
        return WARP_ERR_INVALID_ARG;
    }
    for (size_t i = 1U; i < cu_k.size(); ++i) {
        if (cu_q[i] < cu_q[i - 1U] || cu_k[i] <= cu_k[i - 1U]) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

warp_status_t build_nonpaged_varlen_q_tiles(std::span<const int32_t> cu_q,
                                            std::span<const int32_t> cu_k, int total_q, int total_k,
                                            std::vector<AttnNonPagedQTileDesc>& tiles_out,
                                            int tile_br) {
    tiles_out.clear();
    if (tile_br <= 0 || validate_nonpaged_cu_seqlens(cu_q, cu_k, total_q, total_k) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    for (size_t s = 0U; s + 1U < cu_k.size(); ++s) {
        const int32_t q_beg = cu_q[s];
        const int32_t q_end = cu_q[s + 1U];
        if (q_beg == q_end) {
            continue;
        }
        append_span_tiles(q_beg, q_end, KSpans{.span0_beg = cu_k[s], .span0_end = cu_k[s + 1U]},
                          tile_br, tiles_out);
    }
    return WARP_OK;
}

// Build Gate D analytical 2-span Q-tile descriptors for isolated_questions (full or pruned Q).
warp_status_t build_isolated_questions_q_tiles(std::span<const int32_t> unit_seg_offsets,
                                               std::span<const int32_t> seg_lengths, int total_k,
                                               std::span<const int32_t> q_row_offsets,
                                               std::vector<AttnNonPagedQTileDesc>& tiles_out,
                                               int tile_br) {
    tiles_out.clear();
    if (tile_br <= 0 ||
        q_row_offsets.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        !validate_isolated_units(unit_seg_offsets, seg_lengths, total_k)) {
        return WARP_ERR_INVALID_ARG;
    }

    const std::vector<IsolatedSegmentSpan> seg_spans =
        build_isolated_segment_spans(unit_seg_offsets, seg_lengths);
    if (q_row_offsets.empty()) {
        for (const IsolatedSegmentSpan& seg : seg_spans) {
            append_span_tiles(seg.k_beg, seg.k_end, seg.spans, tile_br, tiles_out);
        }
        return WARP_OK;
    }
    return emit_mapped_isolated_q_tiles(seg_spans, q_row_offsets, total_k, tile_br, tiles_out);
}

double attn_nonpaged_tiles_active_flops(int n_head, int head_dim,
                                        std::span<const AttnNonPagedQTileDesc> tiles) noexcept {
    if (n_head <= 0 || head_dim <= 0 || tiles.empty()) {
        return 0.0;
    }
    double pairs = 0.0;
    for (const AttnNonPagedQTileDesc& t : tiles) {
        if (t.q_row_count <= 0 || t.span0_k_beg < 0 || t.span1_k_beg < 0 ||
            t.span0_k_end < t.span0_k_beg || t.span1_k_end < t.span1_k_beg) {
            return 0.0;
        }
        const int64_t k_count =
            (static_cast<int64_t>(t.span0_k_end) - static_cast<int64_t>(t.span0_k_beg)) +
            (static_cast<int64_t>(t.span1_k_end) - static_cast<int64_t>(t.span1_k_beg));
        pairs += static_cast<double>(t.q_row_count) * static_cast<double>(k_count);
    }
    return 4.0 * static_cast<double>(n_head) * static_cast<double>(head_dim) * pairs;
}

double attn_nonpaged_varlen_active_flops(int n_head, int head_dim, std::span<const int32_t> cu_q,
                                         std::span<const int32_t> cu_k, int total_q,
                                         int total_k) noexcept {
    if (n_head <= 0 || head_dim <= 0 ||
        validate_nonpaged_cu_seqlens(cu_q, cu_k, total_q, total_k) != WARP_OK) {
        return 0.0;
    }
    double pairs = 0.0;
    for (size_t s = 0U; s + 1U < cu_k.size(); ++s) {
        const auto q_len = static_cast<double>(cu_q[s + 1U] - cu_q[s]);
        const auto k_len = static_cast<double>(cu_k[s + 1U] - cu_k[s]);
        pairs += q_len * k_len;
    }
    return 4.0 * static_cast<double>(n_head) * static_cast<double>(head_dim) * pairs;
}

double attn_isolated_active_flops(int n_head, int head_dim,
                                  std::span<const int32_t> unit_seg_offsets,
                                  std::span<const int32_t> seg_lengths, int total_k,
                                  std::span<const int32_t> q_row_offsets) noexcept {
    if (n_head <= 0 || head_dim <= 0 ||
        !validate_isolated_units(unit_seg_offsets, seg_lengths, total_k)) {
        return 0.0;
    }

    double pairs = 0.0;
    if (q_row_offsets.empty()) {
        for (size_t u = 0U; u + 1U < unit_seg_offsets.size(); ++u) {
            const int32_t s_beg = unit_seg_offsets[u];
            const int32_t s_end = unit_seg_offsets[u + 1U];
            int64_t unit_len = 0LL;
            for (int32_t s = s_beg; s < s_end; ++s) {
                unit_len += static_cast<int64_t>(seg_lengths[static_cast<size_t>(s)]);
            }
            const auto state_len = static_cast<int64_t>(seg_lengths[static_cast<size_t>(s_beg)]);
            pairs += static_cast<double>(state_len) * static_cast<double>(unit_len);
            for (int32_t s = s_beg + 1; s < s_end; ++s) {
                const auto q_len = static_cast<int64_t>(seg_lengths[static_cast<size_t>(s)]);
                pairs += static_cast<double>(q_len) * static_cast<double>(state_len + q_len);
            }
        }
    } else {
        for (const int32_t k_row : q_row_offsets) {
            int64_t active_k = 0LL;
            if (k_row < 0 || k_row >= total_k ||
                !lookup_isolated_k_span_len(unit_seg_offsets, seg_lengths, k_row, active_k)) {
                return 0.0;
            }
            pairs += static_cast<double>(active_k);
        }
    }
    return 4.0 * static_cast<double>(n_head) * static_cast<double>(head_dim) * pairs;
}

warp_status_t compute_kv_block_geometry(const AttnLayerConfig& cfg, KvBlockGeometry& out) noexcept {
    if (!compute_geometry_and_validate(cfg, out)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t resolve_kv_slot(const AttnLayerConfig& cfg, int32_t logical_pos,
                              KvSlotLocation& out) noexcept {
    if (logical_pos < 0) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }
    KvBlockGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }

    const int32_t ring_pos =
        (cfg.ring_capacity_tokens > 0) ? (logical_pos % cfg.ring_capacity_tokens) : logical_pos;
    const int32_t logical_block_idx = ring_pos / geom.block_tokens;
    const int32_t tok_in_block = ring_pos % geom.block_tokens;
    const uint32_t plane_offset = static_cast<uint32_t>(tok_in_block) * geom.bytes_per_token_kv;
    const uint32_t k_offset = (cfg.kv_layout == KvStorageLayout::VOnly) ? 0U : plane_offset;
    const uint32_t v_offset = geom.v_plane_offset_bytes + plane_offset;

    out = KvSlotLocation{
        .logical_pos = logical_pos,
        .ring_pos = ring_pos,
        .logical_block_idx = logical_block_idx,
        .tok_in_block = tok_in_block,
        .k_byte_offset = k_offset,
        .v_byte_offset = v_offset,
    };
    return WARP_OK;
}

uint64_t estimate_model_kv_bytes(int swa_layers, const AttnLayerConfig& swa_cfg, int global_layers,
                                 const AttnLayerConfig& global_cfg, int64_t context_tokens,
                                 int batch_size) noexcept {
    if (swa_layers < 0 || global_layers < 0 || context_tokens <= 0LL || batch_size <= 0) {
        return 0ULL;
    }
    uint64_t swa_bytes = 0ULL;
    uint64_t global_bytes = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!estimate_group_kv_bytes(swa_layers, swa_cfg, context_tokens, batch_size, swa_bytes) ||
        !estimate_group_kv_bytes(global_layers, global_cfg, context_tokens, batch_size,
                                 global_bytes) ||
        !checked_add(swa_bytes, global_bytes, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

} // namespace warp::attn
