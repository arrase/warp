#include "warp/attn/attn_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace warp::attn {
namespace {

[[nodiscard]] bool is_valid_sub_block_bytes(uint32_t sub_block_bytes) noexcept {
    return sub_block_bytes == kKvSubBlock16KiB || sub_block_bytes == kKvSubBlock32KiB ||
           sub_block_bytes == kKvSubBlock64KiB;
}

[[nodiscard]] bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] bool checked_align_up_2m(uint64_t raw_bytes, uint64_t& aligned_bytes) noexcept {
    constexpr uint64_t kMask = kVmmPageBytes - 1ULL;
    uint64_t padded = 0ULL;
    if (!checked_add_u64(raw_bytes, kMask, padded)) {
        return false;
    }
    aligned_bytes = padded & ~kMask;
    return true;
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

    uint64_t sub_blocks_per_seq_layer = 0ULL;
    uint64_t total_layers_batch = 0ULL;
    uint64_t total_sub_blocks = 0ULL;
    uint64_t payload_bytes = 0ULL;
    if (!checked_mul_u64(logical_blocks_per_seq,
                         static_cast<uint64_t>(geom.block_ids_per_logical_block),
                         sub_blocks_per_seq_layer) ||
        !checked_mul_u64(static_cast<uint64_t>(num_layers), static_cast<uint64_t>(batch_size),
                         total_layers_batch) ||
        !checked_mul_u64(sub_blocks_per_seq_layer, total_layers_batch, total_sub_blocks) ||
        !checked_mul_u64(total_sub_blocks, static_cast<uint64_t>(cfg.sub_block_bytes),
                         payload_bytes) ||
        !checked_align_up_2m(payload_bytes, out_bytes)) {
        out_bytes = 0ULL;
        return false;
    }
    return true;
}

} // namespace

bool is_supported_phase06_head_dim(int head_dim) noexcept {
    return head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512;
}

warp_status_t validate_attn_layer_config(const AttnLayerConfig& cfg) noexcept {
    KvBlockGeometry unused{};
    return compute_geometry_and_validate(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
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
        !checked_add_u64(swa_bytes, global_bytes, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

} // namespace warp::attn
