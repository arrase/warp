#include "gdn_internal.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

inline constexpr int kMaxTrackedDevices = 64;
inline constexpr int kMaxGridDim = 65535;

[[nodiscard]] std::array<std::atomic<bool>, kMaxTrackedDevices>& gdn_prepared_flags() noexcept {
    static std::array<std::atomic<bool>, kMaxTrackedDevices> flags{};
    return flags;
}

} // namespace

warp_status_t ensure_gdn_prepared_for_launch(cudaStream_t stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxTrackedDevices) {
        return WARP_ERR_CUDA;
    }
    auto& flags = gdn_prepared_flags();
    if (flags[static_cast<size_t>(dev)].load(std::memory_order_acquire)) {
        return WARP_OK;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
        cap_err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(cap_err);
    }
    if (capture_status != cudaStreamCaptureStatusNone) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = prepare_gdn_prefill_kernels(); st != WARP_OK) {
        return st;
    }
    flags[static_cast<size_t>(dev)].store(true, std::memory_order_release);
    return WARP_OK;
}

warp_status_t gdn_prepare(const GdnConfig& cfg) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxTrackedDevices) {
        return WARP_ERR_CUDA;
    }
    if (const warp_status_t st = prepare_gdn_prefill_kernels(); st != WARP_OK) {
        return st;
    }
    gdn_prepared_flags()[static_cast<size_t>(dev)].store(true, std::memory_order_release);
    return WARP_OK;
}

warp_status_t gdn_conv4_prefill(const GdnConv4PrefillParams& params, cudaStream_t stream) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.total_tokens <= 0 || params.num_seqs <= 0 || params.num_seqs > kMaxGridDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.qkv_in == nullptr || params.conv_w == nullptr || params.mixed_qkv_out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.num_seqs > 1 && params.d_cu_seqlens == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_prev_idx != nullptr && params.initial_conv_state != nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.qkv_in, alignof(__nv_bfloat16)) || !is_aligned(params.conv_w, 4U) ||
        !is_aligned(params.mixed_qkv_out, alignof(__nv_bfloat16)) ||
        (params.initial_conv_state != nullptr &&
         !is_aligned(params.initial_conv_state, alignof(float))) ||
        (params.final_conv_state != nullptr &&
         !is_aligned(params.final_conv_state, alignof(float))) ||
        (params.d_cu_seqlens != nullptr && !is_aligned(params.d_cu_seqlens, alignof(int32_t))) ||
        (params.d_prev_idx != nullptr && !is_aligned(params.d_prev_idx, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_gdn_prepared_for_launch(stream); st != WARP_OK) {
        return st;
    }
    return launch_gdn_conv4_prefill(params, geom, stream);
}

warp_status_t gdn_recurrence_chunked(const GdnRecurrenceChunkedParams& params,
                                     cudaStream_t stream) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.total_tokens <= 0 || params.num_seqs <= 0 || params.num_seqs > kMaxGridDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.mixed_qkv == nullptr || params.z == nullptr || params.a == nullptr ||
        params.b == nullptr || params.a_log == nullptr || params.dt_bias == nullptr ||
        params.norm_w == nullptr || params.out == nullptr || params.scratch == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.num_seqs > 1 && params.d_cu_seqlens == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_initial_state_idx != nullptr && params.initial_state == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.conv_w == nullptr) {
        if (params.initial_conv_state != nullptr || params.final_conv_state != nullptr ||
            params.d_prev_idx != nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        if (!is_aligned(params.conv_w, 4U) ||
            (params.d_prev_idx != nullptr && params.initial_conv_state != nullptr)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (!is_aligned(params.mixed_qkv, 16U) || !is_aligned(params.z, alignof(__nv_bfloat16)) ||
        !is_aligned(params.a, alignof(__nv_bfloat16)) ||
        !is_aligned(params.b, alignof(__nv_bfloat16)) ||
        !is_aligned(params.a_log, alignof(float)) || !is_aligned(params.dt_bias, alignof(float)) ||
        !is_aligned(params.norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.out, alignof(__nv_bfloat16)) ||
        !is_aligned(params.scratch, kGdnScratchAlignBytes) ||
        (params.initial_state != nullptr && !is_aligned(params.initial_state, alignof(float))) ||
        (params.final_state != nullptr && !is_aligned(params.final_state, alignof(float))) ||
        (params.d_cu_seqlens != nullptr && !is_aligned(params.d_cu_seqlens, alignof(int32_t))) ||
        (params.d_initial_state_idx != nullptr &&
         !is_aligned(params.d_initial_state_idx, alignof(int32_t))) ||
        (params.initial_conv_state != nullptr &&
         !is_aligned(params.initial_conv_state, alignof(float))) ||
        (params.final_conv_state != nullptr &&
         !is_aligned(params.final_conv_state, alignof(float))) ||
        (params.d_prev_idx != nullptr && !is_aligned(params.d_prev_idx, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t required_scratch = gdn_prefill_scratch_bytes(
        params.cfg, params.total_tokens, params.num_seqs, params.transient_mode);
    if (required_scratch == 0U || params.scratch_bytes < required_scratch) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_gdn_prepared_for_launch(stream); st != WARP_OK) {
        return st;
    }
    return launch_gdn_recurrence_chunked(params, geom, stream);
}

warp_status_t gdn_step_decode(const GdnStepDecodeParams& params, cudaStream_t stream) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.batch_size <= 0 || params.batch_size > kMaxGridDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.qkv_in == nullptr || params.z == nullptr || params.a == nullptr ||
        params.b == nullptr || params.conv_w == nullptr || params.a_log == nullptr ||
        params.dt_bias == nullptr || params.norm_w == nullptr || params.out == nullptr ||
        params.d_state_ptrs == nullptr || params.d_conv_ptrs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.qkv_in, alignof(__nv_bfloat16)) ||
        !is_aligned(params.z, alignof(__nv_bfloat16)) ||
        !is_aligned(params.a, alignof(__nv_bfloat16)) ||
        !is_aligned(params.b, alignof(__nv_bfloat16)) || !is_aligned(params.conv_w, 4U) ||
        !is_aligned(params.a_log, alignof(float)) || !is_aligned(params.dt_bias, alignof(float)) ||
        !is_aligned(params.norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.out, alignof(__nv_bfloat16)) ||
        !is_aligned(params.d_state_ptrs, alignof(float*)) ||
        !is_aligned(params.d_conv_ptrs, alignof(float*))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_gdn_prepared_for_launch(stream); st != WARP_OK) {
        return st;
    }
    return launch_gdn_step_decode(params, geom, stream);
}

warp_status_t gdn_verify_window(const GdnVerifyWindowParams& params, cudaStream_t stream) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.batch_size <= 0 || params.batch_size > kMaxGridDim || params.num_steps <= 0 ||
        params.num_steps > kGdnMaxSpecWindow) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.qkv_in == nullptr || params.z == nullptr || params.a == nullptr ||
        params.b == nullptr || params.conv_w == nullptr || params.a_log == nullptr ||
        params.dt_bias == nullptr || params.norm_w == nullptr || params.out == nullptr ||
        params.d_state_ptrs == nullptr || params.d_conv_ptrs == nullptr ||
        params.d_commit_row_ptrs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.qkv_in, alignof(__nv_bfloat16)) ||
        !is_aligned(params.z, alignof(__nv_bfloat16)) ||
        !is_aligned(params.a, alignof(__nv_bfloat16)) ||
        !is_aligned(params.b, alignof(__nv_bfloat16)) || !is_aligned(params.conv_w, 4U) ||
        !is_aligned(params.a_log, alignof(float)) || !is_aligned(params.dt_bias, alignof(float)) ||
        !is_aligned(params.norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.out, alignof(__nv_bfloat16)) ||
        !is_aligned(params.d_state_ptrs, alignof(const float*)) ||
        !is_aligned(params.d_conv_ptrs, alignof(const float*)) ||
        !is_aligned(params.d_commit_row_ptrs, alignof(void*))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_gdn_prepared_for_launch(stream); st != WARP_OK) {
        return st;
    }
    return launch_gdn_verify_window(params, geom, stream);
}

warp_status_t gdn_commit_replay(const GdnCommitReplayParams& params, cudaStream_t stream) noexcept {
    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.batch_size <= 0 || params.batch_size > kMaxGridDim || params.max_spec_steps <= 0 ||
        params.max_spec_steps > kGdnMaxSpecWindow) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_state_ptrs == nullptr || params.d_conv_ptrs == nullptr ||
        params.d_commit_row_ptrs == nullptr || params.d_accept_counts == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.d_state_ptrs, alignof(float*)) ||
        !is_aligned(params.d_conv_ptrs, alignof(float*)) ||
        !is_aligned(params.d_commit_row_ptrs, alignof(const void*)) ||
        !is_aligned(params.d_accept_counts, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_gdn_prepared_for_launch(stream); st != WARP_OK) {
        return st;
    }
    return launch_gdn_commit_replay(params, geom, stream);
}

} // namespace warp::gdn
