#pragma once

#include "warp/qsa/qsa_types.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::qsa {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Device-resident paged VA_KV descriptor for CUDA Graph-safe QSA execution.
// Unified sub-block packs main KV planes and compressed Indexer K groups (1 block ID per logical
// block): sequence s, logical block b maps to d_block_tables[s * max_logical_blocks_per_seq + b].
struct QsaKvTableDeviceView {
    void* kv_base_va = nullptr;
    const uint32_t* d_block_tables = nullptr;
    int max_logical_blocks_per_seq = 0;
    uint32_t guard_block_id = 0U;
};

// Computes 3D M-RoPE (cos, sin) tables in half-dim layout [total_tokens, rotary_dim / 2] FP32
// ([T, 32] for default rotary_dim = 64), matching NeoX rotate_half where frequency pair j rotates
// (x[j], x[j + rotary_dim / 2]) and leaves [rotary_dim .. head_dim) unrotated.
// d_positions holds M-RoPE position IDs: [3, total_tokens] (T, H, W) when positions_are_3d is true,
// or [total_tokens] 1D M-RoPE position IDs when false (distinct from 1D logical KV sequence
// positions in QsaIndexerParams::d_positions and QsaKvAppendParams::d_positions).
struct QsaMropeParams {
    const int32_t* d_positions = nullptr; // [3, total_tokens] if positions_are_3d, else [T]
    const float* d_inv_freq = nullptr;    // [rotary_dim / 2] FP32
    float* cos_out = nullptr;             // half-dim [total_tokens, rotary_dim / 2] FP32
    float* sin_out = nullptr;             // half-dim [total_tokens, rotary_dim / 2] FP32
    int total_tokens = 0;
    bool positions_are_3d = false;
    QsaConfig cfg{};
};

// Updates compressed Indexer K blocks + per-slot 0..3 incomplete tail and runs causal FP32
// ReLU-head-summed scoring + deterministic partitioned topk_512 selection.
// Compact selected_indices_out contract ([total_rows, max_selected_tokens] int32_t):
// - Row r writes valid KV token indices compactly into [0 .. selected_counts_out[r]): expanded
//   complete-group tokens followed immediately by the 0..(compress_ratio - 1) incomplete tail
//   tokens (never placed at fixed [indexer_budget .. max_selected_tokens) with interior -1 gaps).
// - Trailing entries [selected_counts_out[r] .. max_selected_tokens) are padded with -1.
// Pointer and stride defaults:
// - *_row_stride == 0       -> tightly packed BF16 row width.
// - d_row_to_seq == nullptr -> all rows map to sequence 0.
// - d_cu_seqlens == nullptr -> single sequence [0, total_rows] (num_seqs == 1). When num_seqs > 1,
//                              [num_seqs + 1] cumulative row offsets for per-slot tail updates.
// - d_positions             -> 1D logical KV sequence positions [0 .. kv_len) (distinct from
//                              3D M-RoPE position IDs passed to QsaMropeParams).
// - d_kv_lens == nullptr    -> row r uses effective KV length d_positions[r] + 1.
// - d_slot_ids == nullptr   -> sequence s maps to tail state slot s.
// - max_spec_steps          -> must match QsaRollbackParams::max_spec_steps so d_tail_states
//                              per-slot stride matches compute_qsa_tail_state_layout().
struct QsaIndexerParams {
    const __nv_bfloat16* q_in = nullptr;     // [total_rows, indexer_q_heads * indexer_head_dim]
    int64_t q_row_stride = 0LL;              // 0 -> tightly packed
    const __nv_bfloat16* k_in = nullptr;     // [total_rows, indexer_kv_heads * indexer_head_dim]
    int64_t k_row_stride = 0LL;              // 0 -> tightly packed
    const __nv_bfloat16* q_norm_w = nullptr; // [indexer_head_dim] BF16 ((1 + w) RMSNorm)
    const __nv_bfloat16* k_norm_w = nullptr; // [indexer_head_dim] BF16 ((1 + w) RMSNorm)
    const float* cos = nullptr;              // half-dim [total_rows, rotary_dim / 2] FP32
    const float* sin = nullptr;              // half-dim [total_rows, rotary_dim / 2] FP32
    int total_rows = 0;
    int max_kv_len = 0;
    uint32_t num_seqs = 1U;
    const int32_t* d_cu_seqlens = nullptr; // optional [num_seqs + 1]; nullptr -> [0, total_rows]
    const int32_t* d_row_to_seq = nullptr;
    const int32_t* d_positions = nullptr; // [total_rows] 1D logical KV positions [0 .. kv_len)
    const int32_t* d_kv_lens = nullptr;
    const int32_t* d_slot_ids = nullptr;
    void* d_tail_states = nullptr; // per-slot tail state array for one layer
    uint32_t max_spec_steps = kQsaMaxSpecWindow;
    bool speculative_verify = false;
    QsaKvTableDeviceView kv_table{};
    uint32_t q_tile = kQsaDefaultIndexerQTile;
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    int32_t* selected_indices_out = nullptr; // [total_rows, max_selected], compact [0..cnt) + -1
    int32_t* selected_counts_out = nullptr;  // [total_rows] compact valid token count per row
    QsaConfig cfg{};
};

// Prepares main Q (de-interleaving [Q_h | gate_h], (1 + w) q_norm, M-RoPE, fused warp-shuffle
// FWHT256 for NVFP4) and quantizes/appends K ((1 + w) k_norm, M-RoPE, fused FWHT256) and V
// (no v_norm, fused FWHT256) into unified VA_KV sub-blocks.
// d_positions holds 1D logical KV sequence positions [0 .. kv_len) for paged VA_KV placement
// (distinct from 3D M-RoPE position IDs passed to QsaMropeParams).
struct QsaKvAppendParams {
    const __nv_bfloat16* q_proj = nullptr; // optional [total_rows, 2 * num_q_heads * head_dim]
    int64_t q_proj_row_stride = 0LL;       // 0 -> tightly packed (2 * num_q_heads * head_dim)
    const __nv_bfloat16* k_src = nullptr;  // [total_rows, num_kv_heads * head_dim]
    int64_t k_row_stride = 0LL;            // 0 -> tightly packed (num_kv_heads * head_dim)
    const __nv_bfloat16* v_src = nullptr;  // [total_rows, num_kv_heads * head_dim]
    int64_t v_row_stride = 0LL;            // 0 -> tightly packed (num_kv_heads * head_dim)
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const float* cos = nullptr;        // half-dim [total_rows, rotary_dim / 2] FP32
    const float* sin = nullptr;        // half-dim [total_rows, rotary_dim / 2] FP32
    __nv_bfloat16* q_out = nullptr;    // optional [total_rows, num_q_heads, head_dim]
    __nv_bfloat16* gate_out = nullptr; // optional [total_rows, num_q_heads, head_dim]
    int total_rows = 0;
    const int32_t* d_row_to_seq = nullptr;
    const int32_t* d_positions = nullptr; // [total_rows] 1D logical KV positions [0 .. kv_len)
    QsaKvTableDeviceView kv_table{};
    QsaConfig cfg{};
};

// Sparse GQA over compact selected_indices (<= 2,051 keys/row) from unified VA_KV sub-blocks with
// B/NT-invariant deterministic split-KV, O(1) inverse FWHT256 on final O (for NVFP4+FWHT256),
// and fused o = o * sigmoid(gate) epilogue.
// Compact iteration contract:
// - selected_indices[row, 0 .. selected_counts[row]) holds all valid KV token indices (complete-
//   group tokens immediately followed by 0..(compress_ratio - 1) incomplete tail tokens), with
//   trailing -1 padding strictly in [selected_counts[row] .. max_selected_tokens).
// - qsa_sparse_attn iterates strictly over [0 .. selected_counts[row]) (partitioned by
//   choose_qsa_split_kv over active_selected = min(max_kv_len, max_selected_tokens)), so split-KV
//   never skips tail tokens when kv_len < indexer_budget.
struct QsaAttnParams {
    const __nv_bfloat16* q = nullptr;    // [total_rows, num_q_heads, head_dim]
    const __nv_bfloat16* gate = nullptr; // [total_rows, num_q_heads, head_dim] or q_proj if
                                         // gate_interleaved_q_proj
    int64_t gate_row_stride = 0LL;       // 0 -> tightly packed
    bool gate_interleaved_q_proj = false;
    const int32_t* selected_indices = nullptr; // [total_rows, max_selected], compact [0..cnt) + -1
    const int32_t* selected_counts = nullptr;  // [total_rows] valid counts; iterates [0..count)
    __nv_bfloat16* out = nullptr;              // [total_rows, num_q_heads, head_dim]
    int total_rows = 0;
    const int32_t* d_row_to_seq = nullptr;
    int max_kv_len = 0;
    int sm_count = 0;
    uint32_t min_kv_per_split = kQsaMinKvPerSplit;
    QsaKvTableDeviceView kv_table{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    QsaConfig cfg{};
};

// Transactional commit/rollback of per-slot 0..3 incomplete tail state after speculative verify.
struct QsaRollbackParams {
    void* d_tail_states = nullptr;
    const int32_t* d_slot_ids = nullptr;      // optional [batch_size]; nullptr -> 0..batch_size-1
    const int32_t* d_accept_counts = nullptr; // [batch_size] in [0, max_spec_steps]
    int batch_size = 0;
    uint32_t max_spec_steps = kQsaMaxSpecWindow;
    QsaConfig cfg{};
};

[[nodiscard]] warp_status_t qsa_prepare(const QsaConfig& cfg) noexcept;

[[nodiscard]] warp_status_t qsa_mrope_compute(const QsaMropeParams& params,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t qsa_indexer_update_and_topk(const QsaIndexerParams& params,
                                                        cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t qsa_kv_append(const QsaKvAppendParams& params,
                                          cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t qsa_sparse_attn(const QsaAttnParams& params,
                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t qsa_rollback_slot(const QsaRollbackParams& params,
                                              cudaStream_t stream) noexcept;

#endif

} // namespace warp::qsa
