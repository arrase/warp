#pragma once

#include "warp.h"
#include "warp/vmm_types.hpp"

#include <cstddef>
#include <cstdint>

namespace warp::attn {

inline constexpr size_t kAttnScratchAlignBytes = 256U;
inline constexpr int kAttnMaxGroupSize = 16;
inline constexpr int kAttnSplitDHeadDim = 512;
inline constexpr int kAttnSplitDWarps = 4;
inline constexpr int kAttnSplitDBc = 16;
inline constexpr size_t kAttnSplitDMaxSmemBytes = 87808U; // 85.75 KiB (< 99.00 KiB = 101,376 B)
inline constexpr int kAttnMinKvPerSplit = 256;
inline constexpr int kAttnMaxSplitsCap = 128;

enum class KvStorageLayout : uint8_t {
    UnifiedKV = 0U,
    SplitKV = 1U,
    VOnly = 2U,
};

// Empirical A/B Gate A defaults (RTX 5060 Ti sm_120):
// - SWA (16Q/8KV HD=256 W=1024): UnifiedKV @ 64 KiB (8 tok/blk = 32 KiB K + 32 KiB V).
// - Global k_eq_v VOnly (HD=512): 64 KiB (64 tok/blk on 12b 1KV; 32 tok/blk on 26b 2KV).
inline constexpr KvStorageLayout kDefaultSwaKvLayout = KvStorageLayout::UnifiedKV;
inline constexpr uint32_t kDefaultSwaSubBlockBytes = kKvSubBlock64KiB;
inline constexpr KvStorageLayout kDefaultGlobalKvLayout = KvStorageLayout::VOnly;
inline constexpr uint32_t kDefaultGlobal12bSubBlockBytes = kKvSubBlock64KiB;
inline constexpr uint32_t kDefaultGlobal26bSubBlockBytes = kKvSubBlock64KiB;

struct AttnLayerConfig {
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int window_size = 0;
    float attn_scale = 1.0F;
    bool k_eq_v = false;
    KvStorageLayout kv_layout = kDefaultSwaKvLayout;
    uint32_t sub_block_bytes = kDefaultSwaSubBlockBytes;
    int ring_capacity_tokens = 0;
    int max_chunk_tokens = 1;
};

struct KvBlockGeometry {
    uint32_t bytes_per_token_kv = 0U;
    uint32_t bytes_per_token_total = 0U;
    int block_tokens = 0;
    int block_ids_per_logical_block = 1;
    uint32_t k_plane_bytes = 0U;
    uint32_t v_plane_offset_bytes = 0U;
};

struct KvSlotLocation {
    int32_t logical_pos = 0;
    int32_t ring_pos = 0;
    int32_t logical_block_idx = 0;
    int32_t tok_in_block = 0;
    uint32_t k_byte_offset = 0U;
    uint32_t v_byte_offset = 0U;
};

struct AttnSplitKvPlan {
    int num_splits = 1;
    int min_kv_per_split = kAttnMinKvPerSplit;
    size_t partial_o_offset = 0U;
    size_t partial_lse_offset = 0U;
    size_t total_scratch_bytes = 0U;
};

[[nodiscard]] bool is_supported_phase06_head_dim(int head_dim) noexcept;

[[nodiscard]] warp_status_t validate_attn_layer_config(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t compute_kv_block_geometry(const AttnLayerConfig& cfg,
                                                      KvBlockGeometry& out) noexcept;

[[nodiscard]] warp_status_t resolve_kv_slot(const AttnLayerConfig& cfg, int32_t logical_pos,
                                            KvSlotLocation& out) noexcept;

[[nodiscard]] int compute_active_kv_len(int kv_len, int window_size) noexcept;

// Deterministic split-KV factor keyed strictly by (active_kv_len, n_kv, sm_count, min_kv_per_split)
// — never by batch size B or multi-token count NT.
[[nodiscard]] int choose_attn_split_kv(int active_kv_len, int n_kv, int sm_count,
                                       int min_kv_per_split = kAttnMinKvPerSplit) noexcept;

// Computes 256 B-aligned FP32 partial_o and partial_lse scratch slices (0 bytes when num_splits <=
// 1; returns num_splits == 0, min_kv_per_split == 0 on invalid args or size_t overflow).
[[nodiscard]] AttnSplitKvPlan
plan_attn_decode_scratch(int total_rows, int n_head, int head_dim, int max_active_kv_len, int n_kv,
                         int sm_count, int min_kv_per_split = kAttnMinKvPerSplit) noexcept;

[[nodiscard]] size_t attn_decode_scratch_bytes(int total_rows, int n_head, int head_dim,
                                               int max_active_kv_len, int n_kv, int sm_count,
                                               int min_kv_per_split = kAttnMinKvPerSplit) noexcept;

// Estimates total physical VRAM across one shared SWA KvArena and one shared Global KvArena
// (rounded up to 2 MiB VMM physical pages per arena).
[[nodiscard]] uint64_t estimate_model_kv_bytes(int swa_layers, const AttnLayerConfig& swa_cfg,
                                               int global_layers, const AttnLayerConfig& global_cfg,
                                               int64_t context_tokens, int batch_size = 1) noexcept;

// Exact active attention FLOPs: 4 * n_head * head_dim * unmasked_qk_pairs (causal + SWA).
[[nodiscard]] double attn_active_flops(int n_head, int head_dim, int q_len, int q_offset,
                                       int kv_len, int window_size) noexcept;

// Active BF16 bytes transferred during M=1 decode (Q read + active K/V or V-only read + O write).
[[nodiscard]] uint64_t attn_decode_active_bytes(int n_head, int n_kv, int head_dim, int kv_len,
                                                int window_size, bool k_eq_v) noexcept;

} // namespace warp::attn
