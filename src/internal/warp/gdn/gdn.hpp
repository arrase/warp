#pragma once

#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/gdn/gdn_types.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::gdn {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Conv history uses [conv_dim, 3] FP32 per sequence/slot (3 = conv_kernel - 1).
struct GdnConv4PrefillParams {
    const __nv_bfloat16* qkv_in = nullptr;     // [total_tokens, conv_dim] BF16
    const __nv_bfloat16* conv_w = nullptr;     // [conv_dim, conv_kernel] BF16
    __nv_bfloat16* mixed_qkv_out = nullptr;    // [total_tokens, conv_dim] BF16
    const float* initial_conv_state = nullptr; // optional [num_seqs, conv_dim, 3] FP32
    float* final_conv_state =
        nullptr; // optional [num_seqs, conv_dim, 3] FP32 (ignored/null in transient mode)
    const int32_t* d_cu_seqlens = nullptr; // [num_seqs + 1] int32
    const int32_t* d_prev_idx =
        nullptr; // optional [3, total_tokens] int32 (tap * total_tokens + t)
    int total_tokens = 0;
    int num_seqs = 1;
    GdnConfig cfg{};
};

struct GdnRecurrenceChunkedParams {
    // [total_tokens, conv_dim] BF16: post-conv4 mixed_qkv when conv_w == nullptr, or raw
    // pre-conv4 in_proj_qkv when conv_w != nullptr (Gate C fused conv4 + SiLU path).
    const __nv_bfloat16* mixed_qkv = nullptr;
    const __nv_bfloat16* z = nullptr;      // [total_tokens, value_dim] BF16
    const __nv_bfloat16* a = nullptr;      // [total_tokens, n_v_heads] BF16
    const __nv_bfloat16* b = nullptr;      // [total_tokens, n_v_heads] BF16
    const float* a_log = nullptr;          // [n_v_heads] FP32
    const float* dt_bias = nullptr;        // [n_v_heads] FP32
    const __nv_bfloat16* norm_w = nullptr; // [head_v_dim] BF16
    __nv_bfloat16* out = nullptr;          // [total_tokens, value_dim] BF16
    const float* initial_state = nullptr;  // optional FP32 initial recurrent state (HeadVK)
    float* final_state = nullptr; // optional FP32 final state (ignored/null when transient_mode)
    const int32_t* d_cu_seqlens = nullptr;        // optional [num_seqs + 1] int32 (null -> 1 seq)
    const int32_t* d_initial_state_idx = nullptr; // optional [num_seqs] int32 (<0 -> zero init)
    // Optional Gate C fused conv4 + SiLU parameters (all null when mixed_qkv is pre-convolved):
    const __nv_bfloat16* conv_w = nullptr;     // optional [conv_dim, conv_kernel] BF16
    const float* initial_conv_state = nullptr; // optional [num_seqs, conv_dim, 3] FP32
    float* final_conv_state = nullptr;         // optional [num_seqs, conv_dim, 3] FP32
    const int32_t* d_prev_idx = nullptr;       // optional [3, total_tokens] int32
    int total_tokens = 0;
    int num_seqs = 1;
    // When true, final_state (and final_conv_state) is ignored and may be null.
    bool transient_mode = false;
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    GdnConfig cfg{};
};

struct GdnStepDecodeParams {
    const __nv_bfloat16* qkv_in = nullptr; // [batch_size, conv_dim] BF16
    const __nv_bfloat16* z = nullptr;      // [batch_size, value_dim] BF16
    const __nv_bfloat16* a = nullptr;      // [batch_size, n_v_heads] BF16
    const __nv_bfloat16* b = nullptr;      // [batch_size, n_v_heads] BF16
    const __nv_bfloat16* conv_w = nullptr; // [conv_dim, conv_kernel] BF16
    const float* a_log = nullptr;          // [n_v_heads] FP32
    const float* dt_bias = nullptr;        // [n_v_heads] FP32
    const __nv_bfloat16* norm_w = nullptr; // [head_v_dim] BF16
    __nv_bfloat16* out = nullptr;          // [batch_size, value_dim] BF16
    float* const* d_state_ptrs = nullptr;  // [batch_size] per-slot state FP32 pointers
    float* const* d_conv_ptrs = nullptr;   // [batch_size] per-slot [conv_dim, 3] FP32 pointers
    int batch_size = 0;
    GdnConfig cfg{};
};

// Batch-major [batch_size, num_steps, ...] BF16 I/O (qkv_in, z, a, b, out).
struct GdnVerifyWindowParams {
    const __nv_bfloat16* qkv_in = nullptr;      // [batch_size, num_steps, conv_dim] BF16
    const __nv_bfloat16* z = nullptr;           // [batch_size, num_steps, value_dim] BF16
    const __nv_bfloat16* a = nullptr;           // [batch_size, num_steps, n_v_heads] BF16
    const __nv_bfloat16* b = nullptr;           // [batch_size, num_steps, n_v_heads] BF16
    const __nv_bfloat16* conv_w = nullptr;      // [conv_dim, conv_kernel] BF16
    const float* a_log = nullptr;               // [n_v_heads] FP32
    const float* dt_bias = nullptr;             // [n_v_heads] FP32
    const __nv_bfloat16* norm_w = nullptr;      // [head_v_dim] BF16
    __nv_bfloat16* out = nullptr;               // [batch_size, num_steps, value_dim] BF16
    const float* const* d_state_ptrs = nullptr; // [batch_size] per-slot state FP32 pointers
    const float* const* d_conv_ptrs = nullptr;  // [batch_size] per-slot [conv_dim, 3] FP32 pointers
    // [batch_size] per-slot base pointers (commit_row_va(slot_b, 0, layer_idx));
    // step s resides at byte offset s * geom.commit_row_bytes_per_layer.
    void* const* d_commit_row_ptrs = nullptr;
    int batch_size = 0;
    int num_steps = 0;
    GdnConfig cfg{};
};

struct GdnCommitReplayParams {
    float* const* d_state_ptrs = nullptr; // [batch_size] per-slot state FP32 pointers
    float* const* d_conv_ptrs = nullptr;  // [batch_size] per-slot [conv_dim, 3] FP32 pointers
    // [batch_size] per-slot base pointers (commit_row_va(slot_b, 0, layer_idx));
    // step s resides at byte offset s * geom.commit_row_bytes_per_layer.
    const void* const* d_commit_row_ptrs = nullptr;
    const int32_t* d_accept_counts = nullptr; // [batch_size] int32 in [0, max_spec_steps]
    int batch_size = 0;
    int max_spec_steps = 0;
    GdnConfig cfg{};
};

struct GdnSnapshotEvacuateParams {
    const GdnStatePool* pool = nullptr;
    int slot_id = -1;
    std::byte* dst_pinned_host = nullptr;
    size_t dst_capacity_bytes = 0U;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    // When non-null, compute_stream waits on prev_d2h_done_event before starting the D2D copy
    // into the shared deferral buffer.
    cudaEvent_t prev_d2h_done_event = nullptr;
    cudaEvent_t deferral_ready_event = nullptr;
    cudaEvent_t d2h_done_event = nullptr;
};

struct GdnSnapshotRestoreParams {
    const GdnStatePool* pool = nullptr;
    int dst_slot_id = -1;
    const std::byte* src_pinned_host = nullptr;
    size_t src_bytes = 0U;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t h2d_done_event = nullptr;
};

[[nodiscard]] warp_status_t gdn_prepare(const GdnConfig& cfg) noexcept;

[[nodiscard]] warp_status_t gdn_conv4_prefill(const GdnConv4PrefillParams& params,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t gdn_recurrence_chunked(const GdnRecurrenceChunkedParams& params,
                                                   cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t gdn_step_decode(const GdnStepDecodeParams& params,
                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t gdn_verify_window(const GdnVerifyWindowParams& params,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t gdn_commit_replay(const GdnCommitReplayParams& params,
                                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
gdn_snapshot_evacuate_d2h_async(const GdnSnapshotEvacuateParams& params) noexcept;

[[nodiscard]] warp_status_t
gdn_snapshot_restore_h2d_async(const GdnSnapshotRestoreParams& params) noexcept;

#endif

} // namespace warp::gdn
