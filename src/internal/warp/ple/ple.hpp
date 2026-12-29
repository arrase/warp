#pragma once

#include "warp/ple/ple_types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include "warp/cublaslt_executor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::ple {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

struct PleDequantParams {
    const uint8_t* d_packed_rows = nullptr; // [num_rows, 72] IQ4_NL_ROW
    __nv_bfloat16* d_out_bf16 = nullptr;    // [num_rows, 128] BF16
    uint32_t num_rows = 0U;
};

struct PleLayerWeights {
    // Projection weights: BF16 or quantized (for CublasLt / quantized projection paths).
    const __nv_bfloat16* key_proj_bf16 = nullptr;   // [hc_count * hidden_size, ple_embed_dim]
    const __nv_bfloat16* value_proj_bf16 = nullptr; // [hidden_size, ple_embed_dim]
    const void* key_proj_q = nullptr;
    const void* key_proj_scale = nullptr;
    const void* value_proj_q = nullptr;
    const void* value_proj_scale = nullptr;
    CublasLtPrecision proj_precision = CublasLtPrecision::BF16;

    // Grouped (1 + w) RMSNorm weights (group_size = hidden_size, FP32 eps = 1e-6).
    const __nv_bfloat16* norm_key_w = nullptr;   // [hc_count * hidden_size]
    const __nv_bfloat16* norm_query_w = nullptr; // [hc_count * hidden_size]
    const __nv_bfloat16* norm_conv_w = nullptr;  // [hc_count * hidden_size]

    // Dilated depthwise causal Conv1d weight [hc_count * hidden_size, ple_conv_kernel_size].
    const __nv_bfloat16* conv1d_w = nullptr;
};

struct PleLayerParams {
    // Token-major [total_tokens, hc_count * hidden_size] BF16 residual buffers.
    const __nv_bfloat16* d_hidden_states = nullptr;
    __nv_bfloat16* d_hidden_out = nullptr;
    bool residual_add = true;

    // Provide either packed IQ4_NL_ROW rows [total_tokens * num_heads, 72] OR pre-dequantized
    // BF16 embeddings [total_tokens, ple_embed_dim].
    const uint8_t* d_packed_rows = nullptr;
    const __nv_bfloat16* d_ple_embeddings = nullptr;

    // Optional pre-projected key [total_tokens, hc_count * hidden_size] and value
    // [total_tokens, hidden_size] buffers (used when projections run via CublasLtExecutor).
    const __nv_bfloat16* d_key_proj_out = nullptr;
    const __nv_bfloat16* d_value_proj_out = nullptr;

    // Per-slot dilated short_conv state pointers: each [hc_count * hidden_size, 9] BF16.
    __nv_bfloat16* const* d_conv_state_ptrs = nullptr; // [batch_size]
    // Optional per-slot staged conv input history [max_spec_steps, hc_count * hidden_size] BF16
    // for non-mutating NT = 1..8 speculative verify before commit/rollback.
    __nv_bfloat16* const* d_conv_stage_ptrs = nullptr; // [batch_size]
    const int32_t* d_cu_seqlens = nullptr;             // optional [batch_size + 1]
    const uint8_t* d_conv_mask = nullptr;              // optional [total_tokens]

    int32_t batch_size = 1;
    int32_t seq_len = 1;
    int32_t total_tokens = 1;
    bool mutate_conv_state = true;

    void* d_scratch = nullptr;
    size_t scratch_bytes = 0U;
    const CublasLtExecutor* cublas_executor = nullptr;
    CublasLtPipelineState* cublas_pipeline = nullptr;
    PleLayerWeights weights{};
    PleConfig cfg{};
};

struct PleSyncWaitParams {
    const uint32_t* d_pinned_sync_flag = nullptr; // Device-mapped PortableMapped 4 KiB flag
    uint32_t expected_seq = 0U;           // 1..kPleSyncSeqMask (kPleSyncAbortBit wakes immediately)
    uint32_t* d_abort_observed = nullptr; // Optional device flag set on kPleSyncAbortBit
};

// Commits accept_counts[i] staged conv1d inputs (0..max_spec_steps) into the live dilated conv
// state, rolling back rejected draft tokens (accept_count == 0 is a no-op).
// Contiguous layouts:
//   d_conv_state    : [max_slots, hc_count * hidden_size, short_conv_state_len] BF16
//                     (default [max_slots, 8192, 9] BF16)
//   d_staged_inputs : [max_slots, max_spec_steps, hc_count * hidden_size] BF16
//                     (default [max_slots, 8, 8192] BF16)
struct PleConvRollbackParams {
    __nv_bfloat16* d_conv_state = nullptr;          // [max_slots, hc_hidden, 9] BF16
    const __nv_bfloat16* d_staged_inputs = nullptr; // [max_slots, max_spec_steps, hc_hidden] BF16
    const int32_t* d_slot_ids = nullptr; // optional [batch_size] slot indices (0..batch_size-1)
    const int32_t* d_accept_counts = nullptr; // [batch_size] in [0, max_spec_steps]
    int32_t batch_size = 0;
    int32_t max_slots = 0;
    int32_t max_spec_steps = 0;
    PleConfig cfg{};
};

[[nodiscard]] warp_status_t ple_prepare(const PleConfig& cfg) noexcept;

[[nodiscard]] warp_status_t ple_dequant_iq4_nl_row(const PleDequantParams& params,
                                                   cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t ple_layer_forward(const PleLayerParams& params,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t ple_wait_pinned_flag(const PleSyncWaitParams& params,
                                                 cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t ple_conv_snapshot(const __nv_bfloat16* d_slot_conv_state,
                                              __nv_bfloat16* dst_snapshot, const PleConfig& cfg,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t ple_conv_restore(const __nv_bfloat16* src_snapshot,
                                             __nv_bfloat16* d_slot_conv_state, const PleConfig& cfg,
                                             cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t ple_conv_commit_or_rollback(const PleConvRollbackParams& params,
                                                        cudaStream_t stream) noexcept;

#endif

} // namespace warp::ple
