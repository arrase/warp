#pragma once

#include "warp.h"
#include "warp/vmm_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace warp::qsa {

inline constexpr size_t kQsaScratchAlignBytes = 256U;
inline constexpr uint32_t kQsaPlaneAlignBytes = 16U;
inline constexpr uint32_t kQsaMaxMropeSections = 3U;
inline constexpr uint32_t kQsaDefaultTopKGroups = 512U;
inline constexpr uint32_t kQsaDefaultCompressRatio = 4U;
inline constexpr uint32_t kQsaDefaultBudgetTokens = 2048U;
inline constexpr uint32_t kQsaMaxTailTokens = 3U;
inline constexpr uint32_t kQsaDefaultMaxSelectedTokens = 2051U;
inline constexpr uint32_t kQsaDefaultIndexerQTile = 16U;
inline constexpr uint32_t kQsaMaxTopkConcurrentRows = 16U;
inline constexpr uint32_t kQsaInt8GroupSize = 32U;
inline constexpr uint32_t kQsaNvfp4GroupSize = 16U;
inline constexpr uint32_t kQsaMinKvPerSplit = 256U;
inline constexpr uint32_t kQsaMaxSplitsCap = 128U;
inline constexpr uint32_t kQsaMaxSpecWindow = 8U;

// Intra-token KV cache byte formats packed inside each unified VA_KV sub-block:
// - Int8:
//     * k_codes / v_codes: signed int8_t [num_kv_heads, head_dim] (symmetric [-127, 127]).
//     * k_scales / v_scales: uint16_t IEEE-754 FP16 scales per 32-element group,
//       [num_kv_heads, head_dim / 32].
//     * k_global_scales / v_global_scales: unused (0 B/token).
// - Nvfp4Fwht256:
//     * k_codes / v_codes: FWHT-256 rotated E2M1 nibbles packed as uint8_t
//       [num_kv_heads, head_dim / 2], even/odd packing: byte[b] = nib(2*b) | (nib(2*b + 1) << 4).
//     * k_scales / v_scales: flat (non-swizzled) uint8_t UE4M3 <= 0x7E per 16 elements,
//       [num_kv_heads, head_dim / 16].
//     * k_global_scales / v_global_scales: positive finite FP32 global scale per KV head/plane,
//       [num_kv_heads].
// - Indexer K (compressed 4:1 mean -> (1+w) RMSNorm -> partial M-RoPE): BF16
//   [indexer_kv_heads, indexer_head_dim] per group.
enum class QsaKvCodec : uint8_t {
    Int8 = 0U,
    Nvfp4Fwht256 = 1U,
};

struct QsaConfig {
    uint32_t num_q_heads = 16U;
    uint32_t num_kv_heads = 2U;
    uint32_t head_dim = 256U;
    uint32_t rotary_dim = 64U;
    std::array<uint32_t, kQsaMaxMropeSections> mrope_section = {11U, 11U, 10U};
    float rope_theta = 10000000.0F;
    bool mrope_interleaved = true;
    float attn_scale = 0.0625F; // 1 / sqrt(256)
    float rms_norm_eps = 1.0e-6F;

    uint32_t indexer_q_heads = 4U;
    uint32_t indexer_kv_heads = 1U;
    uint32_t indexer_head_dim = 128U;
    uint32_t indexer_budget = kQsaDefaultBudgetTokens;
    uint32_t indexer_compress_ratio = kQsaDefaultCompressRatio;

    QsaKvCodec kv_codec = QsaKvCodec::Nvfp4Fwht256;
    uint32_t sub_block_bytes = warp::kKvSubBlock64KiB;
};

// Unified KvArena sub-block geometry packing main KV planes and compressed Indexer K groups
// together with 16-byte plane alignment and exact compression-group multiples per block.
// Single source of truth consumed identically by feasibility.cpp and GPU kernels (0 B drift).
struct QsaKvBlockGeometry {
    uint32_t sub_block_bytes = 0U;
    uint32_t kv_bytes_per_token = 0U;
    uint32_t k_code_bytes_per_token = 0U;
    uint32_t k_scale_bytes_per_token = 0U;
    uint32_t k_global_scale_bytes_per_token = 0U;
    uint32_t indexer_k_bytes_per_group = 0U;
    uint32_t groups_per_kv_block = 0U;
    uint32_t tokens_per_kv_block = 0U;
    uint32_t block_ids_per_logical_block = 1U;

    uint32_t k_codes_offset = 0U;
    uint32_t v_codes_offset = 0U;
    uint32_t k_scales_offset = 0U;
    uint32_t v_scales_offset = 0U;
    uint32_t k_global_scales_offset = 0U;
    uint32_t v_global_scales_offset = 0U;
    uint32_t indexer_k_offset = 0U;
    uint32_t used_bytes_per_block = 0U;
};

struct QsaKvTokenLocation {
    uint32_t logical_pos = 0U;
    uint32_t logical_block_idx = 0U;
    uint32_t tok_in_block = 0U;
    uint32_t group_in_block = 0U;
    uint32_t tok_in_group = 0U;
    uint32_t k_codes_byte_offset = 0U;
    uint32_t v_codes_byte_offset = 0U;
    uint32_t k_scales_byte_offset = 0U;
    uint32_t v_scales_byte_offset = 0U;
    uint32_t k_global_scales_byte_offset = 0U;
    uint32_t v_global_scales_byte_offset = 0U;
    uint32_t indexer_k_byte_offset = 0U;
};

// Per-call VA_Scratch plan for QSA execution.
// Layout:
// - [0 .. stage_union_offset): persistent per-call outputs (selected_indices, selected_counts).
// - [stage_union_offset .. total_scratch_bytes): 256 B-aligned union overlaying:
//     * Phase 1 (Indexer): indexer_scores [indexer_q_tile, max_groups] FP32 + single-buffer
//       radix topk_scratch (topk_q_tile concurrent rows, max_groups * sizeof(uint32_t) per row).
//     * Phase 2 (Sparse-Attn split-KV): partial_o + partial_lse.
// total_scratch_bytes = stage_union_offset + max(phase1_bytes, phase2_bytes).
struct QsaScratchPlan {
    uint32_t indexer_q_tile = 0U;
    uint32_t topk_q_tile = 0U;
    uint32_t max_groups = 0U;
    uint32_t max_selected_tokens = 0U;
    uint32_t num_splits = 0U;
    size_t selected_indices_offset = 0U;
    size_t selected_indices_bytes = 0U;
    size_t selected_counts_offset = 0U;
    size_t selected_counts_bytes = 0U;
    size_t stage_union_offset = 0U;
    size_t indexer_scores_offset = 0U;
    size_t indexer_scores_bytes = 0U;
    size_t topk_scratch_offset = 0U;
    size_t topk_scratch_bytes = 0U;
    size_t topk_row_stride_bytes = 0U;
    size_t partial_o_offset = 0U;
    size_t partial_o_bytes = 0U;
    size_t partial_lse_offset = 0U;
    size_t partial_lse_bytes = 0U;
    size_t total_scratch_bytes = 0U;
};

// Per-slot, per-layer incomplete compression tail + speculative verify rollback staging layout.
// Header stores 4 uint32_t fields: (tail_len, committed_kv_len, staged_base_tail_len, staged_nt).
// Each token entry packs (k[indexer_kv_heads * indexer_head_dim], cos[rotary_dim/2],
// sin[rotary_dim/2]) in FP32.
struct QsaTailStateLayout {
    uint32_t max_tail_tokens = 0U;
    uint32_t rollback_staging_tokens = 0U;
    uint32_t token_entry_floats = 0U;
    uint32_t token_entry_bytes = 0U;
    size_t header_offset = 0U;
    size_t live_tail_offset = 0U;
    size_t rollback_staging_offset = 0U;
    size_t bytes_per_slot_layer = 0U;
};

struct QsaGroupPlan {
    uint32_t past_kv_len = 0U;
    uint32_t q_len = 0U;
    uint32_t new_kv_len = 0U;
    uint32_t initial_complete_groups = 0U;
    uint32_t initial_tail_len = 0U;
    uint32_t final_complete_groups = 0U;
    uint32_t final_tail_len = 0U;
    uint32_t newly_completed_groups = 0U;
    uint32_t topk_groups = 0U;
    uint32_t max_selected_tokens = 0U;
    bool prefix_group_aligned = false;
};

// Exact per-query causal selection boundary for speculative verify / prefill.
// Compact selected_indices_out row contract ([max_selected_tokens] int32_t per query row):
// - [0 .. selected_complete_groups * compress_ratio): expanded complete-group KV token indices.
// - [selected_complete_groups * compress_ratio .. total_selected_tokens): 0..(compress_ratio - 1)
//   incomplete tail token indices [tail_start_pos .. q_pos] placed immediately after complete
//   groups (never at fixed [indexer_budget .. max_selected_tokens) slots with interior -1 gaps).
// - [total_selected_tokens .. max_selected_tokens): trailing -1 padding (pad_tokens entries).
// qsa_sparse_attn iterates strictly over [0 .. selected_counts[row]), where
// selected_counts[row] == total_selected_tokens <= min(kv_len[row], max_selected_tokens).
struct QsaVerifyQueryBoundary {
    uint32_t query_idx = 0U;
    uint32_t q_pos = 0U;
    uint32_t eligible_complete_groups = 0U;
    uint32_t selected_complete_groups = 0U;
    uint32_t tail_start_pos = 0U;
    uint32_t tail_count = 0U;
    uint32_t total_selected_tokens = 0U;
    uint32_t pad_tokens = 0U;
    bool completes_group = false;
    uint32_t completed_group_idx = 0U;
};

struct QsaRollbackState {
    uint32_t committed_kv_len = 0U;
    uint32_t committed_complete_groups = 0U;
    uint32_t committed_tail_len = 0U;
    uint32_t rolled_back_tokens = 0U;
    uint32_t rolled_back_groups = 0U;
    uint32_t staging_tail_start_idx = 0U;
    uint32_t tail_token_start_pos = 0U;
};

[[nodiscard]] bool qsa_kv_codec_from_c(warp_kv_codec_t c_codec, QsaKvCodec& out) noexcept;

[[nodiscard]] warp_kv_codec_t qsa_kv_codec_to_c(QsaKvCodec codec) noexcept;

[[nodiscard]] warp_status_t validate_qsa_config(const QsaConfig& cfg) noexcept;

[[nodiscard]] warp_status_t compute_qsa_kv_block_geometry(const QsaConfig& cfg,
                                                          QsaKvBlockGeometry& out) noexcept;

[[nodiscard]] warp_status_t resolve_qsa_kv_token(const QsaConfig& cfg, uint32_t logical_pos,
                                                 QsaKvTokenLocation& out) noexcept;

// Logical sub-blocks required per sequence and per QSA layer for context_tokens (0 on error).
[[nodiscard]] uint64_t compute_qsa_kv_blocks_for_tokens(const QsaConfig& cfg,
                                                        uint64_t context_tokens) noexcept;

// Exact 2 MiB VMM physical pages for one shared QSA KvArena across num_qsa_layers and batch_size.
[[nodiscard]] uint64_t compute_qsa_kv_vmm_pages(const QsaConfig& cfg, uint32_t num_qsa_layers,
                                                uint64_t context_tokens,
                                                uint32_t batch_size = 1U) noexcept;

// Exact 2 MiB VMM-aligned physical VRAM bytes for one shared QSA KvArena (0 on error/overflow).
[[nodiscard]] uint64_t compute_qsa_kv_vram_bytes(const QsaConfig& cfg, uint32_t num_qsa_layers,
                                                 uint64_t context_tokens,
                                                 uint32_t batch_size = 1U) noexcept;

// True iff prefix_tokens falls on an exact unified KV sub-block (and compression-group) boundary.
[[nodiscard]] bool is_qsa_prefix_aligned(const QsaConfig& cfg, uint64_t prefix_tokens) noexcept;

// Deterministic split-KV factor keyed strictly by (max_active_selected_tokens, num_kv_heads,
// sm_count, min_kv_per_split) — invariant to batch size B and multi-token verify count NT.
// Coupled with the compact selected_indices layout ([0 .. selected_counts[row]) containing
// complete-group tokens followed immediately by 0..3 tail tokens and trailing -1 padding in
// [selected_counts[row] .. max_selected_tokens)): qsa_sparse_attn iterates strictly over
// [0 .. selected_counts[row]) partitioned across active_selected = min(max_kv_len, max_selected),
// guaranteeing tail tokens are never skipped when kv_len < indexer_budget.
[[nodiscard]] uint32_t choose_qsa_split_kv(uint32_t max_active_selected_tokens,
                                           uint32_t num_kv_heads, uint32_t sm_count,
                                           uint32_t min_kv_per_split = kQsaMinKvPerSplit) noexcept;

[[nodiscard]] warp_status_t
plan_qsa_scratch(const QsaConfig& cfg, uint32_t q_len, uint32_t max_kv_len, uint32_t sm_count,
                 QsaScratchPlan& out, uint32_t q_tile = kQsaDefaultIndexerQTile,
                 uint32_t min_kv_per_split = kQsaMinKvPerSplit) noexcept;

[[nodiscard]] size_t
compute_qsa_scratch_bytes(const QsaConfig& cfg, uint32_t q_len, uint32_t max_kv_len,
                          uint32_t sm_count, uint32_t q_tile = kQsaDefaultIndexerQTile,
                          uint32_t min_kv_per_split = kQsaMinKvPerSplit) noexcept;

[[nodiscard]] warp_status_t
compute_qsa_tail_state_layout(const QsaConfig& cfg, QsaTailStateLayout& out,
                              uint32_t max_spec_window = kQsaMaxSpecWindow) noexcept;

[[nodiscard]] size_t
compute_qsa_tail_state_bytes(const QsaConfig& cfg, uint32_t max_slots, uint32_t num_qsa_layers = 1U,
                             uint32_t max_spec_window = kQsaMaxSpecWindow) noexcept;

[[nodiscard]] warp_status_t compute_qsa_group_plan(uint32_t past_kv_len, uint32_t q_len,
                                                   uint32_t compress_ratio, uint32_t budget,
                                                   QsaGroupPlan& out) noexcept;

[[nodiscard]] warp_status_t compute_qsa_verify_boundaries(uint32_t past_kv_len, uint32_t nt,
                                                          uint32_t compress_ratio, uint32_t budget,
                                                          std::vector<QsaVerifyQueryBoundary>& out);

[[nodiscard]] warp_status_t compute_qsa_rollback_state(uint32_t past_kv_len, uint32_t nt,
                                                       uint32_t accept_count,
                                                       uint32_t compress_ratio,
                                                       QsaRollbackState& out) noexcept;

[[nodiscard]] warp_status_t compute_mrope_inv_freq(const QsaConfig& cfg,
                                                   std::vector<float>& out_inv_freq);

[[nodiscard]] warp_status_t compute_mrope_axis_map(const QsaConfig& cfg,
                                                   std::vector<uint8_t>& out_axis_map);

} // namespace warp::qsa
