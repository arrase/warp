#pragma once

#include "warp/attn/attn.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace warp::attn {

// Trivially-copyable device descriptor for paged VA_KV lookup.
// Plain pointers (never __restrict__) so nvcc/ptxas never hoists loads before pdl_wait().
// Sub-block interior layout matches resolve_kv_slot() byte-for-byte:
//   plane[tok_in_blk, kv_head, head_dim] contiguous BF16.
//   UnifiedKV: K at byte 0, V at v_plane_offset_bytes (= sub_block_bytes / 2).
//   SplitKV:   K at byte 0 of k_blk, V at byte 0 of v_blk (v_plane_offset_bytes == 0).
//   VOnly:     V at byte 0 of v_blk (v_plane_offset_bytes == 0, k_blk == guard_block_id).
struct KvDeviceView {
    uint8_t* base_va = nullptr;
    const uint32_t* d_block_tables = nullptr;
    int max_logical_blocks_per_seq = 0;
    uint32_t guard_block_id = 0U;
    uint32_t sub_block_bytes = 0U;
    int block_tokens = 0;
    int block_tokens_shift = -1;
    int block_tokens_mask = 0;
    int ring_capacity_tokens = 0;
    int n_kv = 0;
    int head_dim = 0;
    KvStorageLayout kv_layout = KvStorageLayout::UnifiedKV;
    uint32_t v_plane_offset_bytes = 0U;
    size_t tok_stride_elems = 0U;
};

static_assert(std::is_trivially_copyable_v<KvDeviceView>);

[[nodiscard]] inline KvDeviceView make_kv_device_view(const AttnKvTableDeviceView& table,
                                                      const AttnLayerConfig& cfg,
                                                      const KvBlockGeometry& geom) noexcept {
    int shift = -1;
    if (geom.block_tokens > 0) {
        const auto bt = static_cast<uint32_t>(geom.block_tokens);
        if ((bt & (bt - 1U)) == 0U) {
            shift = std::countr_zero(bt);
        }
    }
    return KvDeviceView{
        .base_va = static_cast<uint8_t*>(table.kv_base_va),
        .d_block_tables = table.d_block_tables,
        .max_logical_blocks_per_seq = table.max_logical_blocks_per_seq,
        .guard_block_id = table.guard_block_id,
        .sub_block_bytes = cfg.sub_block_bytes,
        .block_tokens = geom.block_tokens,
        .block_tokens_shift = shift,
        .block_tokens_mask = (shift >= 0) ? (geom.block_tokens - 1) : 0,
        .ring_capacity_tokens = cfg.ring_capacity_tokens,
        .n_kv = cfg.n_kv,
        .head_dim = cfg.head_dim,
        .kv_layout = cfg.kv_layout,
        .v_plane_offset_bytes = geom.v_plane_offset_bytes,
        .tok_stride_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim),
    };
}

__host__ __device__ __forceinline__ int32_t kv_ring_pos(int32_t logical_pos,
                                                        int ring_cap) noexcept {
    return (ring_cap > 0) ? (logical_pos % ring_cap) : logical_pos;
}

__host__ __device__ __forceinline__ void
kv_block_ids_for_ring_pos(const KvDeviceView& view, int seq_id, int32_t ring_pos,
                          uint32_t& out_k_blk, uint32_t& out_v_blk, int& out_tok_in_blk) noexcept {
    if (seq_id < 0 || ring_pos < 0 || view.block_tokens <= 0 ||
        view.max_logical_blocks_per_seq <= 0) {
        out_k_blk = view.guard_block_id;
        out_v_blk = view.guard_block_id;
        out_tok_in_blk = 0;
        return;
    }

    int32_t logical_blk = 0;
    int32_t tok_in_blk = 0;
    if (view.block_tokens_shift >= 0) {
        logical_blk = ring_pos >> view.block_tokens_shift;
        tok_in_blk = ring_pos & view.block_tokens_mask;
    } else {
        logical_blk = ring_pos / view.block_tokens;
        tok_in_blk = ring_pos - (logical_blk * view.block_tokens);
    }

    if (logical_blk < 0 || logical_blk >= view.max_logical_blocks_per_seq) {
        out_k_blk = view.guard_block_id;
        out_v_blk = view.guard_block_id;
        out_tok_in_blk = 0;
        return;
    }

    const size_t entry =
        (static_cast<size_t>(seq_id) * static_cast<size_t>(view.max_logical_blocks_per_seq)) +
        static_cast<size_t>(logical_blk);
    out_tok_in_blk = static_cast<int>(tok_in_blk);

    if (view.kv_layout == KvStorageLayout::UnifiedKV) {
        const uint32_t raw = view.d_block_tables[entry];
        const uint32_t clamped = (raw < view.guard_block_id) ? raw : view.guard_block_id;
        out_k_blk = clamped;
        out_v_blk = clamped;
        return;
    }

    if (view.kv_layout == KvStorageLayout::SplitKV) {
        const uint32_t raw_k = view.d_block_tables[entry * 2U];
        const uint32_t raw_v = view.d_block_tables[(entry * 2U) + 1U];
        out_k_blk = (raw_k < view.guard_block_id) ? raw_k : view.guard_block_id;
        out_v_blk = (raw_v < view.guard_block_id) ? raw_v : view.guard_block_id;
        return;
    }

    // KvStorageLayout::VOnly
    const uint32_t raw_v = view.d_block_tables[entry];
    out_k_blk = view.guard_block_id;
    out_v_blk = (raw_v < view.guard_block_id) ? raw_v : view.guard_block_id;
}

__host__ __device__ __forceinline__ void
kv_block_ids_for_pos(const KvDeviceView& view, int seq_id, int32_t logical_pos, uint32_t& out_k_blk,
                     uint32_t& out_v_blk, int& out_tok_in_blk) noexcept {
    if (logical_pos < 0) {
        out_k_blk = view.guard_block_id;
        out_v_blk = view.guard_block_id;
        out_tok_in_blk = 0;
        return;
    }
    const int32_t ring_pos = kv_ring_pos(logical_pos, view.ring_capacity_tokens);
    kv_block_ids_for_ring_pos(view, seq_id, ring_pos, out_k_blk, out_v_blk, out_tok_in_blk);
}

__host__ __device__ __forceinline__ __nv_bfloat16*
kv_k_head_ptr(const KvDeviceView& view, uint32_t k_blk, int tok_in_blk, int kv_head) noexcept {
    const size_t blk_off = static_cast<size_t>(k_blk) * static_cast<size_t>(view.sub_block_bytes);
    const size_t elem_off = ((static_cast<size_t>(tok_in_blk) * static_cast<size_t>(view.n_kv)) +
                             static_cast<size_t>(kv_head)) *
                            static_cast<size_t>(view.head_dim);
    return reinterpret_cast<__nv_bfloat16*>(view.base_va + blk_off) + elem_off;
}

__host__ __device__ __forceinline__ __nv_bfloat16*
kv_v_head_ptr(const KvDeviceView& view, uint32_t v_blk, int tok_in_blk, int kv_head) noexcept {
    const size_t blk_off =
        (static_cast<size_t>(v_blk) * static_cast<size_t>(view.sub_block_bytes)) +
        static_cast<size_t>(view.v_plane_offset_bytes);
    const size_t elem_off = ((static_cast<size_t>(tok_in_blk) * static_cast<size_t>(view.n_kv)) +
                             static_cast<size_t>(kv_head)) *
                            static_cast<size_t>(view.head_dim);
    return reinterpret_cast<__nv_bfloat16*>(view.base_va + blk_off) + elem_off;
}

} // namespace warp::attn
