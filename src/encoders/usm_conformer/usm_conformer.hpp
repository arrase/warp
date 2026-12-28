#pragma once

#include "usm_conformer/usm_conformer_streamer.hpp"

#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>

namespace warp::encoders::usm_conformer {

struct UsmConformerConfig {
    int num_layers = 12;
    int hidden_size = 1024;
    int num_heads = 8;
    int head_dim = 128;
    int ffn_dim = 4096;
    int output_proj_dims = 1536;
    int out_dim = 512;
    int feature_size = 128;
    int subsampling_c0 = 128;
    int subsampling_c1 = 32;
    int conv_kernel_size = 5;
    int attention_chunk_size = 12;
    int attention_context_left = 13;
    int attention_context_right = 0;
    int max_mel_frames = 2999;
    int max_soft_tokens = 750;
    float attention_logit_cap = 50.0F;
    float attention_invalid_logits_value = -1.0e9F;
    float gradient_clipping = 1.0e10F;
    float residual_weight = 0.5F;
    float rms_norm_eps = 1.0e-6F;
};

struct AudioMelClipInput {
    int mel_frames = 0;                 // Valid unpadded frames T_mel in [1, 2999]
    const float* host_mel128 = nullptr; // Row-major [mel_frames, 128] f32
    size_t mel128_floats = 0U;          // Expected: mel_frames * 128
};

// Optional bisectable golden-trace hooks (pass nullptr in production for zero overhead).
struct UsmConformerTraceHooks {
    using TensorFn = std::function<void(const void* d_ptr, int rows, int cols, bool is_f32,
                                        cudaStream_t stream)>;
    using LayerFn = std::function<void(int layer_idx, const void* d_ptr, int rows, int cols,
                                       bool is_f32, cudaStream_t stream)>;

    TensorFn on_sscp_out;
    LayerFn on_layer_attn_out;
    LayerFn on_layer_out;
    TensorFn on_output_proj;
    TensorFn on_embed_audio_out;
};

struct UsmConformerRunStats {
    int total_mel_frames = 0;
    int total_soft_tokens = 0;
    size_t encoder_borrowed_pages = 0U;
    uint64_t encoder_borrow_time_us = 0ULL;
};

namespace detail {

struct alignas(16) AudioClipDesc {
    int32_t mel_offset = 0; // Frame offset in concatenated [total_mel_frames, 128]
    int32_t mel_frames = 0; // T_mel for this clip
    int32_t t1_offset = 0;  // Frame offset in concatenated layer0 output [total_t1, 64, 128]
    int32_t t1_frames = 0;  // T1 = (T_mel + 1) / 2
    int32_t t2_offset = 0;  // Token offset in concatenated layer1 / conformer [total_t2, 1024]
    int32_t t2_frames = 0;  // T2 = (T1 + 1) / 2
    int32_t pad0 = 0;
    int32_t pad1 = 0;
};
static_assert(sizeof(AudioClipDesc) == 32U);
static_assert(std::is_trivially_copyable_v<AudioClipDesc>);

struct alignas(16) AudioAttnBlockDesc {
    int32_t clip_offset = 0; // Token start of this clip in [0, total_soft_tokens)
    int32_t clip_len = 0;    // Token count T2 of this clip
    int32_t q_start = 0;     // Local query start within clip: b * 12
    int32_t pad0 = 0;
};
static_assert(sizeof(AudioAttnBlockDesc) == 16U);
static_assert(std::is_trivially_copyable_v<AudioAttnBlockDesc>);

// Stage 1: Fused SSCP Conv2d(3x3, s=2, p=1) + FP32 LayerNorm + ReLU.
[[nodiscard]] warp_status_t
launch_conformer_sscp_layer0_bf16(const float* d_mel_f32, const AudioClipDesc* d_clips,
                                  int num_clips, int total_t1, const __nv_bfloat16* d_conv0_w,
                                  const __nv_bfloat16* d_norm0_w, __nv_bfloat16* d_out_nhwc,
                                  float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_conformer_sscp_layer1_bf16(const __nv_bfloat16* d_l0_nhwc, const AudioClipDesc* d_clips,
                                  int num_clips, int total_t2, const __nv_bfloat16* d_conv1_w,
                                  const __nv_bfloat16* d_norm1_w, __nv_bfloat16* d_out_flat,
                                  float eps, cudaStream_t stream) noexcept;

// Stage 2: Conformer norms, activations, fused ClippableLinear epilogues, LConv1D, and 12x24 attn.
[[nodiscard]] warp_status_t launch_conformer_clip_rmsnorm_clamp_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* norm_w, const __nv_bfloat16* clamp_min,
    const __nv_bfloat16* clamp_max, __nv_bfloat16* dst, int rows, int dim, float grad_clip,
    float eps, bool clip_grad, bool clamp_out, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_clip_rmsnorm_clamp3_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* norm_w, const __nv_bfloat16* q_min,
    const __nv_bfloat16* q_max, const __nv_bfloat16* k_min, const __nv_bfloat16* k_max,
    const __nv_bfloat16* v_min, const __nv_bfloat16* v_max, __nv_bfloat16* dst_q,
    __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, int rows, int dim, float grad_clip, float eps,
    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_clamp_silu_clamp_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* in_clamp_min, const __nv_bfloat16* in_clamp_max,
    const __nv_bfloat16* out_clamp_min, const __nv_bfloat16* out_clamp_max, __nv_bfloat16* dst,
    int rows, int cols, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_clamp_post_norm_res_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_min,
    const __nv_bfloat16* branch_max, const __nv_bfloat16* post_norm_w,
    const __nv_bfloat16* norm_out_w, int rows, int dim, float res_weight, float grad_clip,
    float eps, bool fuse_norm_out, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_lconv1d_fused_bf16(
    const __nv_bfloat16* linear_start_out, const __nv_bfloat16* start_out_min,
    const __nv_bfloat16* start_out_max, const __nv_bfloat16* dw_conv_w,
    const __nv_bfloat16* conv_norm_w, const __nv_bfloat16* end_in_min,
    const __nv_bfloat16* end_in_max, const int32_t* d_token_clip_start, __nv_bfloat16* dst,
    int total_tokens, float grad_clip, float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_clamp_res_norm_clamp_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_min,
    const __nv_bfloat16* branch_max, const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_in_min, const __nv_bfloat16* next_in_max, __nv_bfloat16* dst_norm,
    int rows, int dim, float grad_clip, float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_conformer_local_attn_12x24_bf16(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    const __nv_bfloat16* d_rel_k, const __nv_bfloat16* d_per_dim_scale,
    const __nv_bfloat16* q_out_min, const __nv_bfloat16* q_out_max, const __nv_bfloat16* k_out_min,
    const __nv_bfloat16* k_out_max, const __nv_bfloat16* v_out_min, const __nv_bfloat16* v_out_max,
    const __nv_bfloat16* post_in_min, const __nv_bfloat16* post_in_max,
    const AudioAttnBlockDesc* d_blocks, int num_blocks, __nv_bfloat16* d_out, float logit_cap,
    float invalid_logits_val, bool fuse_clamps, cudaStream_t stream) noexcept;

// Stage 3: output_proj bias add + unweighted RMSNorm(1536, eps).
[[nodiscard]] warp_status_t
launch_conformer_bias_rmsnorm_bf16(__nv_bfloat16* d_out_proj, const __nv_bfloat16* d_bias,
                                   __nv_bfloat16* d_out_normed, int rows, int dim, float eps,
                                   bool write_pre_norm, cudaStream_t stream) noexcept;

// Standalone BF16 clamp (used by golden trace hooks and Gate B2 parity verification).
[[nodiscard]] warp_status_t launch_conformer_clamp_bf16(const __nv_bfloat16* src,
                                                        const __nv_bfloat16* clamp_min,
                                                        const __nv_bfloat16* clamp_max,
                                                        __nv_bfloat16* dst, size_t count,
                                                        cudaStream_t stream) noexcept;

} // namespace detail

// Standalone BF16 USM Conformer Acoustic Tower (12L, E=1024, 8Hx128, FFN=4096, 12x24 causal-left
// local attention, 480 ClippableLinear scalars, dual projection 1024->1536->512), strictly
// decoupled from PipelineARuntime and WarpFile.
class UsmConformerAudio {
  public:
    static constexpr int kHiddenSize = 1024;
    static constexpr int kNumHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kFfnDim = 4096;
    static constexpr int kOutputProjDims = 1536;
    static constexpr int kFeatureSize = 128;
    static constexpr int kSubsamplingC0 = 128;
    static constexpr int kSubsamplingC1 = 32;
    static constexpr int kConvKernelSize = 5;
    static constexpr int kAttnChunkSize = 12;
    static constexpr int kAttnContextLeft = 13;
    static constexpr int kAttnContextRight = 0;
    static constexpr int kRelPosLen = 13;

    [[nodiscard]] static constexpr int compute_sscp_tokens(int mel_frames) noexcept {
        const int t1 = (mel_frames + 1) / 2;
        return (t1 + 1) / 2;
    }

    // Prepares all BF16 cuBLASLt plans once at load time.
    [[nodiscard]] static warp_status_t prepare(const UsmConformerConfig& cfg,
                                               CublasLtExecutor& cublas,
                                               CublasLtPipelineState& cublas_state,
                                               cudaStream_t stream);

    // Validates clip frame counts, float buffer sizes, and soft-token caps without touching GPU.
    [[nodiscard]] static warp_status_t validate_clips(const UsmConformerConfig& cfg,
                                                      std::span<const AudioMelClipInput> clips,
                                                      int& out_total_mel_frames,
                                                      int& out_total_soft_tokens) noexcept;

    // Encodes 1..K unpadded f32 AUDIO_MEL128 clips into caller-owned d_out_embeds
    // ([total_soft_tokens, cfg.out_dim] BF16, 256 B-aligned, located OUTSIDE EncoderRegion).
    [[nodiscard]] static warp_status_t
    encode(const UsmConformerConfig& cfg, const AudioWeightSource& weights,
           std::span<const AudioMelClipInput> clips, __nv_bfloat16* d_out_embeds,
           ScratchArena* encoder_region_scratch, ScratchArena* local_act_scratch,
           CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
           cudaStream_t compute_stream, cudaStream_t copy_stream,
           cudaEvent_t mel_dma_done_event = nullptr, const UsmConformerTraceHooks* trace = nullptr,
           UsmConformerRunStats* out_stats = nullptr);
};

} // namespace warp::encoders::usm_conformer
