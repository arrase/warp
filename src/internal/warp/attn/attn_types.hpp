#pragma once

#include "warp.h"
#include "warp/vmm_types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace warp::attn {

inline constexpr size_t kAttnScratchAlignBytes = 256U;
inline constexpr int kAttnMaxGroupSize = 16;
inline constexpr int kAttnSplitDHeadDim = 512;
inline constexpr int kAttnSplitDWarps = 4;
inline constexpr int kAttnSplitDBc = 16;
inline constexpr size_t kAttnSplitDMaxSmemBytes = 87808U; // 85.75 KiB (< 99.00 KiB = 101,376 B)
inline constexpr int kAttnMinKvPerSplit = 256;
inline constexpr int kAttnMaxSplitsCap = 128;
inline constexpr int kAttnNonPagedHd256Br = 64;

enum class KvStorageLayout : uint8_t {
    UnifiedKV = 0U,
    SplitKV = 1U,
    VOnly = 2U,
};

enum class AttnNonPagedMask : uint8_t {
    BidirectionalVarlen = 0U,
    IsolatedQuestions = 1U,
};

// Empirical A/B Gate A defaults (RTX 5060 Ti sm_120):
// - SWA (16Q/8KV HD=256 W=1024): UnifiedKV @ 64 KiB (8 tok/blk = 32 KiB K + 32 KiB V).
// - Global k_eq_v VOnly (HD=512): 64 KiB (64 tok/blk with 1 KV head; 32 tok/blk with 2 KV heads).
inline constexpr KvStorageLayout kDefaultSwaKvLayout = KvStorageLayout::UnifiedKV;
inline constexpr uint32_t kDefaultSwaSubBlockBytes = kKvSubBlock64KiB;
inline constexpr KvStorageLayout kDefaultGlobalKvLayout = KvStorageLayout::VOnly;
inline constexpr uint32_t kDefaultGlobalSubBlockBytes = kKvSubBlock64KiB;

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

struct AttnNonPagedConfig {
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    float attn_scale = 1.0F;
    AttnNonPagedMask mask = AttnNonPagedMask::BidirectionalVarlen;
    // 0 = full bidirectional; > 0 = inclusive symmetric radius |q - k| <= window_size.
    int32_t window_size = 0;
};

// Compact 32-byte POD describing one Q-row tile (up to tile_br rows) and up to 2 disjoint
// contiguous KV spans [span0_k_beg, span0_k_end) U [span1_k_beg, span1_k_end).
// - BidirectionalVarlen: span0 = [seq_k_beg, seq_k_end), span1 = [0, 0).
// - IsolatedQuestions:
//     State rows:    span0 = [unit_k_beg, unit_k_end), span1 = [0, 0).
//     Question rows: span0 = [unit_k_beg, state_k_end), span1 = [qseg_k_beg, qseg_k_end)
//                    (merged into span0 when qseg_k_beg == state_k_end).
struct alignas(16) AttnNonPagedQTileDesc {
    int32_t q_row_start = 0;
    int32_t q_row_count = 0;
    int32_t span0_k_beg = 0;
    int32_t span0_k_end = 0;
    int32_t span1_k_beg = 0;
    int32_t span1_k_end = 0;
    int32_t pad0 = 0;
    int32_t pad1 = 0;
};
static_assert(sizeof(AttnNonPagedQTileDesc) == 32U);
static_assert(std::is_trivially_copyable_v<AttnNonPagedQTileDesc>);

// Model-agnostic bidirectional token span [start, end) inside paged SWA prefill.
struct AttnBidirSpan {
    int32_t start = 0; // inclusive absolute token position
    int32_t end = 0;   // exclusive absolute token position
};
static_assert(sizeof(AttnBidirSpan) == 8U);
static_assert(std::is_trivially_copyable_v<AttnBidirSpan>);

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

[[nodiscard]] bool is_supported_phase11_nonpaged_head_dim(int head_dim) noexcept;

[[nodiscard]] bool is_supported_nonpaged_unpad_head_dim(int head_dim,
                                                        int unpadded_head_dim) noexcept;

[[nodiscard]] warp_status_t validate_nonpaged_tile_slice(int total_tiles, int tile_offset,
                                                         int num_q_tiles) noexcept;

[[nodiscard]] warp_status_t validate_attn_bidir_spans(std::span<const AttnBidirSpan> spans,
                                                      int kv_len) noexcept;

[[nodiscard]] warp_status_t validate_attn_layer_config(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t validate_attn_nonpaged_config(const AttnNonPagedConfig& cfg) noexcept;

[[nodiscard]] warp_status_t validate_nonpaged_cu_seqlens(std::span<const int32_t> cu_q,
                                                         std::span<const int32_t> cu_k, int total_q,
                                                         int total_k) noexcept;

[[nodiscard]] warp_status_t build_nonpaged_varlen_q_tiles(
    std::span<const int32_t> cu_q, std::span<const int32_t> cu_k, int total_q, int total_k,
    std::vector<AttnNonPagedQTileDesc>& tiles_out, int tile_br = kAttnNonPagedHd256Br);

// Builds analytical 2-span Q-tile descriptors for packed isolated-question units.
// unit_seg_offsets is a CSR offset array of length num_units + 1 indexing seg_lengths; for each
// unit, the first segment is the shared state and remaining segments are isolated questions.
// When q_row_offsets is empty, emits full-Q tiles covering [0, total_k); otherwise maps each
// query row i to global token index q_row_offsets[i] (supporting prune_last and Q-chunking).
[[nodiscard]] warp_status_t build_isolated_questions_q_tiles(
    std::span<const int32_t> unit_seg_offsets, std::span<const int32_t> seg_lengths, int total_k,
    std::span<const int32_t> q_row_offsets, std::vector<AttnNonPagedQTileDesc>& tiles_out,
    int tile_br = kAttnNonPagedHd256Br);

[[nodiscard]] double
attn_nonpaged_tiles_active_flops(int n_head, int head_dim,
                                 std::span<const AttnNonPagedQTileDesc> tiles) noexcept;

[[nodiscard]] double attn_nonpaged_varlen_active_flops(int n_head, int head_dim,
                                                       std::span<const int32_t> cu_q,
                                                       std::span<const int32_t> cu_k, int total_q,
                                                       int total_k) noexcept;

[[nodiscard]] double
attn_isolated_active_flops(int n_head, int head_dim, std::span<const int32_t> unit_seg_offsets,
                           std::span<const int32_t> seg_lengths, int total_k,
                           std::span<const int32_t> q_row_offsets = {}) noexcept;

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
