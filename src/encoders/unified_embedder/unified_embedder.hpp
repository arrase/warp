#pragma once

#include "warp.h"
#include "warp/cublaslt_executor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>

namespace warp::encoders::unified_embedder {

inline constexpr size_t kUnifiedAlignBytes = 256U;

struct UnifiedEmbedderConfig {
    // Vision parameters (gemma4:12b-it-qat defaults)
    int patch_size = 16;
    int pooling_kernel_size = 3;
    int max_soft_tokens = 280;
    int mm_embed_dim = 3840;
    int mm_posemb_size = 1120;
    int output_proj_dims = 3840;
    float layer_norm_eps = 1.0e-5F;
    float rms_norm_eps = 1.0e-6F;

    // Audio parameters (gemma4:12b-it-qat defaults)
    int audio_embed_dim = 640;
    int audio_samples_per_token = 640;

    [[nodiscard]] constexpr int patch_side() const noexcept {
        return patch_size * pooling_kernel_size;
    }

    [[nodiscard]] constexpr int patch_dim() const noexcept {
        const int side = patch_side();
        return side * side * 3;
    }
};

// Always-resident BF16 device pointers for the 10 vision tensors (95.22 MiB).
struct UnifiedVisionWeights {
    const __nv_bfloat16* patch_ln1_weight = nullptr;            // [patch_dim]
    const __nv_bfloat16* patch_ln1_bias = nullptr;              // [patch_dim]
    const __nv_bfloat16* patch_dense_weight = nullptr;          // [mm_embed_dim, patch_dim]
    const __nv_bfloat16* patch_dense_bias = nullptr;            // [mm_embed_dim]
    const __nv_bfloat16* patch_ln2_weight = nullptr;            // [mm_embed_dim]
    const __nv_bfloat16* patch_ln2_bias = nullptr;              // [mm_embed_dim]
    const __nv_bfloat16* pos_embedding = nullptr;               // [mm_posemb_size, 2, mm_embed_dim]
    const __nv_bfloat16* pos_norm_weight = nullptr;             // [mm_embed_dim]
    const __nv_bfloat16* pos_norm_bias = nullptr;               // [mm_embed_dim]
    const __nv_bfloat16* embedding_projection_weight = nullptr; // [output_proj_dims, mm_embed_dim]
};

// Always-resident BF16 device pointer for the 1 audio tensor (4.69 MiB).
struct UnifiedAudioWeights {
    const __nv_bfloat16* embedding_projection_weight =
        nullptr; // [output_proj_dims, audio_embed_dim]
};

struct UnifiedVisionImageInput {
    int width = 0;
    int height = 0;
    const uint8_t* host_rgb8 = nullptr;
    size_t rgb8_bytes = 0U;
};

struct UnifiedAudioClipInput {
    const float* host_pcm = nullptr;
    size_t num_samples = 0U;
};

// Optional bisectable golden-trace hooks (pass nullptr in production for zero overhead).
struct UnifiedVisionTraceHooks {
    using TensorFn = std::function<void(const void* d_ptr, int rows, int cols, bool is_f32,
                                        cudaStream_t stream)>;

    TensorFn on_raw_patches_bf16;
    TensorFn on_after_ln1;
    TensorFn on_after_dense;
    TensorFn on_after_ln2;
    TensorFn on_after_add_pos;
    TensorFn on_after_pos_norm;
    TensorFn on_after_rmsnorm;
    TensorFn on_vision_embeds;
};

struct UnifiedAudioTraceHooks {
    using TensorFn = std::function<void(const void* d_ptr, int rows, int cols, bool is_f32,
                                        cudaStream_t stream)>;

    TensorFn on_after_rmsnorm;
    TensorFn on_audio_embeds;
};

namespace detail {

struct alignas(16) UnifiedImageDesc {
    uint64_t rgb8_byte_offset = 0ULL;
    int32_t width = 0;
    int32_t height = 0;
    int32_t token_offset = 0;
    int32_t grid_w = 0;
    int32_t grid_h = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(UnifiedImageDesc) == 32U);
static_assert(std::is_trivially_copyable_v<UnifiedImageDesc>);

struct alignas(16) UnifiedAudioClipDesc {
    uint64_t pcm_float_offset = 0ULL;
    uint64_t num_samples = 0ULL;
    int32_t token_offset = 0;
    int32_t num_tokens = 0;
    int32_t pad0 = 0;
    int32_t pad1 = 0;
};
static_assert(sizeof(UnifiedAudioClipDesc) == 32U);
static_assert(std::is_trivially_copyable_v<UnifiedAudioClipDesc>);

[[nodiscard]] warp_status_t launch_unified_vision_gather_ln1_bf16(
    const uint8_t* d_rgb8, const UnifiedImageDesc* d_imgs, int num_images, int single_width,
    int single_grid_w, int patch_side, const __nv_bfloat16* ln1_w, const __nv_bfloat16* ln1_b,
    __nv_bfloat16* d_out, int total_tokens, float ln_eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_unified_vision_post_dense_fused(
    const __nv_bfloat16* d_dense_out, const __nv_bfloat16* dense_bias, const __nv_bfloat16* ln2_w,
    const __nv_bfloat16* ln2_b, const __nv_bfloat16* pos_emb, const __nv_bfloat16* pos_norm_w,
    const __nv_bfloat16* pos_norm_b, const UnifiedImageDesc* d_imgs, int num_images,
    int single_grid_w, __nv_bfloat16* d_out, int total_tokens, int embed_dim, float ln_eps,
    float rms_eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_unified_audio_frame_rmsnorm_bf16(
    const float* d_pcm, const UnifiedAudioClipDesc* d_clips, int num_clips,
    uint64_t single_num_samples, __nv_bfloat16* d_out, int total_tokens, int samples_per_token,
    float rms_eps, cudaStream_t stream) noexcept;

// Bisectable golden-trace launchers (only invoked when UnifiedVisionTraceHooks is active).
[[nodiscard]] warp_status_t
launch_unified_vision_gather_bf16(const uint8_t* d_rgb8, const UnifiedImageDesc* d_imgs,
                                  int num_images, int single_width, int single_grid_w,
                                  int patch_side, __nv_bfloat16* d_patches_bf16, int total_tokens,
                                  cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_unified_layernorm_bf16(const __nv_bfloat16* src,
                                                          const __nv_bfloat16* weight,
                                                          const __nv_bfloat16* bias,
                                                          __nv_bfloat16* dst, int rows, int dim,
                                                          float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_unified_add_bias_bf16(const __nv_bfloat16* d_src,
                                                         const __nv_bfloat16* bias,
                                                         __nv_bfloat16* d_out, int rows, int dim,
                                                         cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_unified_add_pos2d_bf16(const __nv_bfloat16* src, const __nv_bfloat16* pos_emb,
                              const UnifiedImageDesc* d_imgs, int num_images, int single_grid_w,
                              __nv_bfloat16* dst, int total_tokens, int embed_dim,
                              cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_unified_rmsnorm_unweighted_bf16(const __nv_bfloat16* src,
                                                                   __nv_bfloat16* dst, int rows,
                                                                   int dim, float eps,
                                                                   cudaStream_t stream) noexcept;

} // namespace detail

// Standalone GPU projector for always-resident multimodal vision (95.22 MiB BF16) and audio
// (4.69 MiB BF16) embeddings, strictly decoupled from PipelineARuntime and WarpFile.
// Locked Empirical Gate A/B winners:
//   - Vision: (A1) fused 48x48x3 [0,1] gather->bf16->LN1 + (A6) BF16 patch_dense +
//             (A3) fused bias+LN2+Pos2D+LN3+RMSNorm + (A7) concatenated batch + PdlScope.
//   - Audio:  (B1) fused f32->bf16+zero-pad+RMSNorm(640) + (B4) async copy_stream H2D +
//             (B3) concatenated short batches / async-pipelined long multi-clip batches + PdlScope.
class UnifiedEmbedder {
  public:
    // Prepares all 3 BF16 cuBLASLt GEMM plans once at model load time.
    [[nodiscard]] static warp_status_t prepare(const UnifiedEmbedderConfig& cfg,
                                               CublasLtExecutor& cublas,
                                               CublasLtPipelineState& cublas_state,
                                               cudaStream_t stream);

    // Validates vision image inputs without touching the GPU.
    [[nodiscard]] static warp_status_t
    validate_images(const UnifiedEmbedderConfig& cfg, std::span<const UnifiedVisionImageInput> imgs,
                    int& out_total_tokens) noexcept;

    // Validates audio clip inputs without touching the GPU.
    [[nodiscard]] static warp_status_t validate_audio(const UnifiedEmbedderConfig& cfg,
                                                      std::span<const UnifiedAudioClipInput> clips,
                                                      int& out_total_tokens) noexcept;

    // Computes exact 256 B-aligned transient GPU scratch bytes required for encode_vision().
    [[nodiscard]] static warp_status_t
    required_vision_scratch_bytes(const UnifiedEmbedderConfig& cfg,
                                  std::span<const UnifiedVisionImageInput> imgs, bool with_trace,
                                  size_t& out_bytes) noexcept;

    // Computes exact 256 B-aligned transient GPU scratch bytes required for encode_audio().
    [[nodiscard]] static warp_status_t
    required_audio_scratch_bytes(const UnifiedEmbedderConfig& cfg,
                                 std::span<const UnifiedAudioClipInput> clips,
                                 size_t& out_bytes) noexcept;

    // Encodes 1..K RGB8 images into caller-owned d_out_embeds ([total_tokens, output_proj_dims]
    // BF16, 256 B-aligned) using caller-provided transient GPU scratch (256 B-aligned).
    // Strictly zero cudaStreamSynchronize inside encode_vision().
    [[nodiscard]] static warp_status_t
    encode_vision(const UnifiedEmbedderConfig& cfg, const UnifiedVisionWeights& weights,
                  std::span<const UnifiedVisionImageInput> imgs, __nv_bfloat16* d_out_embeds,
                  std::byte* d_scratch, size_t scratch_bytes, CublasLtExecutor& cublas,
                  CublasLtPipelineState& cublas_state, cudaStream_t compute_stream,
                  cudaEvent_t input_dma_done_event = nullptr,
                  const UnifiedVisionTraceHooks* trace = nullptr);

    // Encodes 1..K unpadded 16 kHz f32 PCM clips into caller-owned d_out_embeds
    // ([total_tokens, output_proj_dims] BF16, 256 B-aligned).
    // When copy_stream != nullptr && copy_stream != compute_stream, BOTH input_dma_done_event and
    // scratch_ready_event (cudaEventDisableTiming) MUST be non-null: scratch_ready_event is
    // recorded on compute_stream at entry and waited on by copy_stream before writing d_scratch,
    // and input_dma_done_event synchronizes H2D DMA completion back to compute_stream.
    // Strictly zero cudaStreamSynchronize inside encode_audio().
    [[nodiscard]] static warp_status_t
    encode_audio(const UnifiedEmbedderConfig& cfg, const UnifiedAudioWeights& weights,
                 std::span<const UnifiedAudioClipInput> clips, __nv_bfloat16* d_out_embeds,
                 std::byte* d_scratch, size_t scratch_bytes, CublasLtExecutor& cublas,
                 CublasLtPipelineState& cublas_state, cudaStream_t compute_stream,
                 cudaStream_t copy_stream = nullptr, cudaEvent_t input_dma_done_event = nullptr,
                 cudaEvent_t scratch_ready_event = nullptr,
                 const UnifiedAudioTraceHooks* trace = nullptr);
};

} // namespace warp::encoders::unified_embedder
