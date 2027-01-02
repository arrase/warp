#pragma once

#include "dflash2_types.hpp"
#include "warp.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::speculative_dflash2 {

inline constexpr uint32_t kDflash2AttnChunkSize = 32U;
inline constexpr uint32_t kDflash2AttnMaxSplits = 36U;
inline constexpr uint32_t kDflash2AttnHeadDim = 128U;
inline constexpr uint32_t kDflash2AttnPartialStrideFloats = 132U;

[[nodiscard]] uint32_t dflash2_ring_attn_num_splits(uint32_t sliding_window, uint32_t block_size,
                                                    uint32_t num_slots, uint32_t num_kv_heads,
                                                    uint32_t sm_count) noexcept;

[[nodiscard]] size_t dflash2_ring_attn_scratch_bytes(uint32_t num_slots, uint32_t block_size,
                                                     uint32_t num_heads, uint32_t head_dim,
                                                     uint32_t num_splits) noexcept;

[[nodiscard]] size_t dflash2_selector_pairs_scratch_bytes(uint32_t num_slots, uint32_t num_drafts,
                                                          uint32_t top_k) noexcept;

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

struct Dflash2QkvPrepParams {
    const __nv_bfloat16* q_in = nullptr;
    const __nv_bfloat16* k_in = nullptr;
    const __nv_bfloat16* v_in = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const Dflash2GpuSlotMeta* d_meta = nullptr;
    __nv_bfloat16* q_out = nullptr;
    __nv_bfloat16* ring_k = nullptr;
    __nv_bfloat16* ring_v = nullptr;
    int64_t q_row_stride = 0LL;
    int64_t kv_row_stride = 0LL;
    int64_t ring_slot_stride_elems = 0LL;
    uint32_t num_slots = 0U;
    uint32_t block_size = kDflash2BlockSize;
    uint32_t num_heads = 16U;
    uint32_t num_kv_heads = 2U;
    uint32_t head_dim = kDflash2AttnHeadDim;
    uint32_t ring_cap = 0U;
    float rms_norm_eps = 1.0e-6F;
    float rope_theta = 1.0e7F;
};

struct Dflash2CtxKvWriteParams {
    const __nv_bfloat16* k_in = nullptr;
    const __nv_bfloat16* v_in = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const Dflash2GpuSlotMeta* d_meta = nullptr; // nullptr => prefill scalar pos0 mode
    __nv_bfloat16* ring_k = nullptr;
    __nv_bfloat16* ring_v = nullptr;
    int64_t kv_row_stride = 0LL;
    int64_t ring_slot_stride_elems = 0LL;
    uint32_t num_slots = 1U;
    uint32_t rows_per_slot = 0U;
    uint32_t prefill_slot_idx = 0U;
    int32_t prefill_pos0 = 0;
    bool guard_by_keep = true;
    uint32_t num_kv_heads = 2U;
    uint32_t head_dim = kDflash2AttnHeadDim;
    uint32_t ring_cap = 0U;
    float rms_norm_eps = 1.0e-6F;
    float rope_theta = 1.0e7F;
};

struct Dflash2RingAttnParams {
    const __nv_bfloat16* q = nullptr;
    const __nv_bfloat16* ring_k = nullptr;
    const __nv_bfloat16* ring_v = nullptr;
    const Dflash2GpuSlotMeta* d_meta = nullptr;
    float* partial_scratch = nullptr;
    __nv_bfloat16* out = nullptr;
    int64_t ring_slot_stride_elems = 0LL;
    uint32_t num_slots = 0U;
    uint32_t block_size = kDflash2BlockSize;
    uint32_t num_heads = 16U;
    uint32_t num_kv_heads = 2U;
    uint32_t head_dim = kDflash2AttnHeadDim;
    uint32_t sliding_window = 2048U;
    uint32_t ring_cap = 0U;
    uint32_t num_splits = 0U;
    bool is_causal = true;
    float attn_scale = 0.08838834764831845F;
};

struct Dflash2SelectorParams {
    const int32_t* topk_ids = nullptr;           // [num_slots, num_drafts, top_k]
    const float* topk_logits = nullptr;          // [num_slots, num_drafts, top_k]
    const float* h_proj = nullptr;               // [num_slots, num_drafts, selector_rank]
    const __nv_bfloat16* pred_base_cb = nullptr; // [shortlist_or_vocab, selector_rank]
    const __nv_bfloat16* succ_base_cb = nullptr; // [shortlist_or_vocab, selector_rank]
    const __nv_bfloat16* pred_full_cb = nullptr; // [vocab_size, selector_rank] (if col_of != null)
    const __nv_bfloat16* succ_full_cb = nullptr; // [vocab_size, selector_rank] (if col_of != null)
    const int32_t* col_of = nullptr;             // [vocab_size] (nullable => full VRAM mode)
    const Dflash2GpuSlotMeta* d_meta = nullptr;  // [num_slots] (anchor_token_id, pos0)
    float* pairs_scratch = nullptr;              // [num_slots, num_drafts, top_k, top_k]
    int32_t* draft_tokens_out = nullptr;         // [num_slots, num_drafts]
    int32_t* draft_topk_ids_out = nullptr;       // [num_slots, num_drafts, top_k]
    float* draft_topk_probs_out = nullptr;       // [num_slots, num_drafts, top_k]
    float* draft_conf_out = nullptr;             // optional [num_slots, num_drafts]
    const uint64_t* d_seeds = nullptr;           // optional per-slot [num_slots]
    const float* d_temperatures = nullptr;       // optional per-slot [num_slots]
    uint64_t seed = 0ULL;
    float temperature = 0.0F;
    uint32_t num_slots = 0U;
    uint32_t num_drafts = kDflash2DraftTokens;
    uint32_t top_k = kDflash2SelectorTopK;
    uint32_t selector_rank = 256U;
    uint32_t vocab_size = 0U;
};

// Packs [num_tap_layers, lane_cap, hidden_size] at rows (row_offset + r) % lane_cap into
// contiguous [rows, num_tap_layers * hidden_size] BF16 (prefill / fixed-row mode).
[[nodiscard]] warp_status_t dflash2_pack_tap_bf16(const __nv_bfloat16* tap_lane,
                                                  __nv_bfloat16* packed_out,
                                                  uint32_t num_tap_layers, uint32_t lane_cap,
                                                  uint32_t hidden_size, uint32_t row_offset,
                                                  uint32_t rows, cudaStream_t stream) noexcept;

// Packs [num_tap_layers, lane_cap, hidden_size] for B slots using GPU-resident d_meta[s]
// (commit_src_row, keep) into contiguous [num_slots * rows_per_slot, num_tap_layers * hidden_size]
// BF16 (zeros tail rows r >= keep cleanly for fixed-shape CUDA Graph commit).
[[nodiscard]] warp_status_t dflash2_pack_tap_slots_bf16(const __nv_bfloat16* tap_lane,
                                                        const Dflash2GpuSlotMeta* d_meta,
                                                        __nv_bfloat16* packed_out,
                                                        uint32_t num_tap_layers, uint32_t lane_cap,
                                                        uint32_t hidden_size, uint32_t num_slots,
                                                        uint32_t rows_per_slot,
                                                        cudaStream_t stream) noexcept;

// Builds [num_slots * block_size, hidden_size] FP32 draft residual stream: row 0 gathers
// embed_tokens[d_meta[s].anchor_token_id] (VRAM or UVA mapped pinned host), rows 1..block_size-1
// copy mask_embed[0..hidden_size-1]. When input_norm_w and xn_out are both non-null, fuses Layer 0
// direct * w RMSNorm(eps) into BF16 xn_out in the same launch (zero extra kernel).
[[nodiscard]] warp_status_t dflash2_build_draft_inputs_f32(
    const __nv_bfloat16* embed_tokens, const __nv_bfloat16* mask_embed,
    const Dflash2GpuSlotMeta* d_meta, float* x_res_out, const __nv_bfloat16* input_norm_w,
    __nv_bfloat16* xn_out, uint32_t num_slots, uint32_t block_size, uint32_t hidden_size,
    uint32_t vocab_size, float eps, cudaStream_t stream) noexcept;

// Pre-sublayer 2-tap grouped causal dynamic convolution (zero-padded at t == 0 per slot),
// consuming FP32 dynamic kernel weights from kernel_projection.
[[nodiscard]] warp_status_t dflash2_dyn_conv2_pre_bf16(const __nv_bfloat16* xn,
                                                       const __nv_bfloat16* base_kernel,
                                                       const float* dyn, __nv_bfloat16* out,
                                                       uint32_t num_slots, uint32_t block_size,
                                                       uint32_t hidden_size,
                                                       uint32_t conv_group_size,
                                                       cudaStream_t stream) noexcept;

// Post-sublayer 2-tap grouped causal dynamic convolution + in-place FP32 residual add
// (sublayer_out in FP32 from cuBLASLt or BF16 from window_gemm).
[[nodiscard]] warp_status_t dflash2_dyn_conv2_post_add_f32(
    float* x_res, const float* sublayer_out, const __nv_bfloat16* base_kernel, const float* dyn,
    uint32_t num_slots, uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size,
    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t dflash2_dyn_conv2_post_add_f32_bf16(
    float* x_res, const __nv_bfloat16* sublayer_out, const __nv_bfloat16* base_kernel,
    const float* dyn, uint32_t num_slots, uint32_t block_size, uint32_t hidden_size,
    uint32_t conv_group_size, cudaStream_t stream) noexcept;

// Gate B1 fused kernel: post-sublayer dyn_conv2 FP32 residual writeback + next-sublayer direct * w
// RMSNorm(eps) -> BF16 xn_next in a single launch. When skip_anchor_row_for_norm is true, row
// t == 0 updates x_res only and rows t = 1..block_size-1 write xn_next contiguously as
// [num_slots * (block_size - 1), hidden_size].
[[nodiscard]] warp_status_t dflash2_dyn_conv2_post_add_rmsnorm_f32(
    float* x_res, const float* sublayer_out, const __nv_bfloat16* base_kernel, const float* dyn,
    const __nv_bfloat16* next_norm_w, __nv_bfloat16* xn_next, uint32_t num_slots,
    uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size, float eps,
    bool skip_anchor_row_for_norm, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
    float* x_res, const __nv_bfloat16* sublayer_out, const __nv_bfloat16* base_kernel,
    const float* dyn, const __nv_bfloat16* next_norm_w, __nv_bfloat16* xn_next, uint32_t num_slots,
    uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size, float eps,
    bool skip_anchor_row_for_norm, cudaStream_t stream) noexcept;

// Applies direct * w q_norm/k_norm + full-head 1D NeoX RoPE (pos = d_meta[s].pos0 + t), writing Q
// to q_out and rotated K + V into each slot's circular ring at (pos % ring_cap).
[[nodiscard]] warp_status_t dflash2_qkv_norm_rope_ring_write_bf16(
    const Dflash2QkvPrepParams& params, cudaStream_t stream) noexcept;

// Applies direct * w k_norm + full-head 1D NeoX RoPE to context K and writes (K, V) into the
// circular ring (supports both prefill scalar pos0 and GPU-resident d_meta commit).
[[nodiscard]] warp_status_t dflash2_ctx_kv_norm_rope_ring_write_bf16(
    const Dflash2CtxKvWriteParams& params, cudaStream_t stream) noexcept;

// Circular-ring sliding-window GQA (HD = 128) with deterministic split-KV and GPU-resident
// pos0/min_pos (supports both is_causal = true and is_causal = false).
[[nodiscard]] warp_status_t dflash2_ring_window_attn_bf16(const Dflash2RingAttnParams& params,
                                                          cudaStream_t stream) noexcept;

// Gate C1 Candidate 1: 2-stage parallel bilinear transition dots + warp walk.
[[nodiscard]] warp_status_t dflash2_candidate_path_parallel(const Dflash2SelectorParams& params,
                                                            cudaStream_t stream) noexcept;

// Gate C1 Candidate 2: single-CTA per-slot sequential bilinear selector.
[[nodiscard]] warp_status_t dflash2_candidate_path_slots(const Dflash2SelectorParams& params,
                                                         cudaStream_t stream) noexcept;

#endif

} // namespace warp::speculative_dflash2
