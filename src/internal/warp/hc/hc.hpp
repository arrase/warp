#pragma once

#include "warp/hc/hc_types.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include "warp/cublaslt_executor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::hc {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

struct HcWeights {
    const __nv_bfloat16* norm_weight = nullptr;         // [hc_count * hidden_size] BF16, (1 + w)
    const void* input_mix_weight_down = nullptr;        // [hc_lowrank, hc_count * hidden_size]
    const void* input_mix_weight_down_scales = nullptr; // optional per-tensor FP32 scale (FP8)
    const void* input_mix_weight_up = nullptr;          // [hc_count * hidden_size, hc_lowrank]
    const void* input_mix_weight_up_scales = nullptr;   // optional per-tensor FP32 scale (FP8)
    const __nv_bfloat16* block_inject_weight =
        nullptr; // [hc_count, hc_count * hidden_size] BF16 (nullptr for final mixer)
    CublasLtPrecision mix_proj_precision = CublasLtPrecision::BF16; // BF16 or FP8
};

// Optional ring-buffer tap capture on HcMixParams / HcCombineAndMixParams:
// - tap_lane_base == nullptr: disabled at zero cost.
// - tap_lane_base != nullptr && tap_lane_capacity > 0: row t writes to
//   tap_lane_base + ((uint64_t(tap_write_pos) + uint64_t(t)) % tap_lane_capacity) * hidden_size,
//   cleanly handling prefill chunk wrap across prefill_lane_capacity = 2048 and decode_lane.
// - tap_lane_base != nullptr && tap_lane_capacity == 0: direct linear write at
//   tap_lane_base + (uint64_t(tap_write_pos) + uint64_t(t)) * hidden_size.
struct HcMixParams {
    const __nv_bfloat16* hyper_in = nullptr;  // [num_tokens, hc_count, hidden_size] BF16
    __nv_bfloat16* block_input_out = nullptr; // [num_tokens, hidden_size] BF16
    float* injection_weights_out = nullptr;   // [num_tokens, hc_count] FP32
    __nv_bfloat16* tap_lane_base = nullptr;   // optional BF16 tap lane base (nullptr = disabled)
    uint32_t tap_lane_capacity = 0U;          // > 0: ring wrap (tap_write_pos + t) % capacity
    uint32_t tap_write_pos = 0U;              // starting row index in tap lane
    int64_t num_tokens = 0LL;
    HcWeights weights{};
    HcConfig cfg{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    const CublasLtExecutor* cublas_executor = nullptr;
    CublasLtPipelineState* cublas_pipeline = nullptr;
};

struct HcCombineParams {
    const __nv_bfloat16* hyper_in = nullptr;     // [num_tokens, hc_count, hidden_size] BF16
    const __nv_bfloat16* sublayer_out = nullptr; // [num_tokens, hidden_size] BF16
    const float* injection_weights = nullptr;    // [num_tokens, hc_count] FP32
    __nv_bfloat16* hyper_out = nullptr;          // [num_tokens, hc_count, hidden_size] (may alias)
    int64_t num_tokens = 0LL;
    HcConfig cfg{};
};

// Delayed-combine fusion: combines previous sublayer output into hyper_in -> hyper_out and
// simultaneously computes the next sublayer's grouped (1 + w) RMSNorm, block_input, injection
// weights, and optional ring-buffer tap capture into tap_lane_base.
struct HcCombineAndMixParams {
    const __nv_bfloat16* hyper_in = nullptr;          // [num_tokens, hc_count, hidden_size] BF16
    const __nv_bfloat16* prev_sublayer_out = nullptr; // [num_tokens, hidden_size] BF16
    const float* prev_injection_weights = nullptr;    // [num_tokens, hc_count] FP32
    __nv_bfloat16* hyper_out = nullptr;               // [num_tokens, hc_count, hidden_size] BF16
    __nv_bfloat16* next_block_input_out = nullptr;    // [num_tokens, hidden_size] BF16
    float* next_injection_weights_out = nullptr;      // [num_tokens, hc_count] FP32 (optional)
    __nv_bfloat16* tap_lane_base = nullptr;           // optional BF16 tap lane base (nullptr = off)
    uint32_t tap_lane_capacity = 0U;                  // > 0: ring wrap (tap_write_pos + t) % cap
    uint32_t tap_write_pos = 0U;                      // starting row index in tap lane
    int64_t num_tokens = 0LL;
    HcWeights next_weights{};
    HcConfig cfg{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    const CublasLtExecutor* cublas_executor = nullptr;
    CublasLtPipelineState* cublas_pipeline = nullptr;
};

// Final hyper-connection mixer (use_combine = false): collapses [num_tokens, hc_count, hidden_size]
// into [num_tokens, hidden_size] BF16 without producing injection weights.
struct HcFinalMixerParams {
    const __nv_bfloat16* hyper_in = nullptr; // [num_tokens, hc_count, hidden_size] BF16
    __nv_bfloat16* hidden_out = nullptr;     // [num_tokens, hidden_size] BF16
    int64_t num_tokens = 0LL;
    HcWeights weights{};
    HcConfig cfg{};
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
    const CublasLtExecutor* cublas_executor = nullptr;
    CublasLtPipelineState* cublas_pipeline = nullptr;
};

// CUDA Graph-safe commit of GPU-resident accepted decode_lane rows into prefill_lane.
struct LayerTapCommitParams {
    void* tap_base_va = nullptr;
    const int32_t* d_accept_count = nullptr; // [1] device-resident accepted token count
    int32_t decode_row_offset = 0;
    int32_t max_accept_count = 0; // fixed launch bound for CUDA Graph capture
    LayerTapConfig cfg{};
};

[[nodiscard]] warp_status_t hc_prepare(const HcConfig& cfg) noexcept;

[[nodiscard]] warp_status_t hc_init_streams(const __nv_bfloat16* embed_in, __nv_bfloat16* hyper_out,
                                            int64_t num_tokens, const HcConfig& cfg,
                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t hc_mix(const HcMixParams& params, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t hc_combine(const HcCombineParams& params, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t hc_combine_and_mix(const HcCombineAndMixParams& params,
                                               cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t hc_final_mixer(const HcFinalMixerParams& params,
                                           cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t layer_tap_reset_gpu(void* tap_base_va, const LayerTapConfig& cfg,
                                                int32_t prefill_len, int32_t min_pos,
                                                cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t layer_tap_commit_gpu(const LayerTapCommitParams& params,
                                                 cudaStream_t stream) noexcept;

#endif

} // namespace warp::hc
