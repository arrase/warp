#pragma once

#include "gemma4_vit/gemma4_vit_streamer.hpp"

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

namespace warp::encoders::gemma4_vit {

struct Gemma4ViTConfig {
    int num_layers = 27;
    int ffn_dim = 4304;
    int out_dim = 2816;
    int patch_size = 16;
    int pooling_kernel_size = 3;
    int max_soft_tokens = 280;
    float rope_theta = 100.0F;
    float rms_norm_eps = 1.0e-6F;
};

struct VisionImageInput {
    int width = 0;
    int height = 0;
    const uint8_t* host_rgb8 = nullptr;
    size_t rgb8_bytes = 0U;
};

// Optional bisectable golden-trace hooks (pass nullptr in production for zero overhead).
struct Gemma4ViTTraceHooks {
    using TensorFn = std::function<void(const void* d_ptr, int rows, int cols, bool is_f32,
                                        cudaStream_t stream)>;
    using LayerFn = std::function<void(int layer_idx, const void* d_ptr, int rows, int cols,
                                       bool is_f32, cudaStream_t stream)>;

    TensorFn on_patch_embed;
    LayerFn on_layer_out;
    TensorFn on_pooler_out;
    TensorFn on_vision_out;
    TensorFn on_embed_vision_out;
};

struct Gemma4ViTRunStats {
    int total_patches = 0;
    int total_soft_tokens = 0;
    size_t encoder_borrowed_pages = 0U;
    uint64_t encoder_borrow_time_us = 0ULL;
};

namespace detail {

struct alignas(16) VisionImagePatchDesc {
    uint64_t rgb8_byte_offset = 0ULL;
    int32_t width = 0;
    int32_t height = 0;
    int32_t patch_offset = 0;
    int32_t patch_w = 0;
    int32_t patch_h = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(VisionImagePatchDesc) == 32U);
static_assert(std::is_trivially_copyable_v<VisionImagePatchDesc>);

struct alignas(16) VisionSoftTokenDesc {
    int32_t patch_base = 0;
    int32_t patch_w = 0;
    int32_t ox = 0;
    int32_t oy = 0;
};
static_assert(sizeof(VisionSoftTokenDesc) == 16U);
static_assert(std::is_trivially_copyable_v<VisionSoftTokenDesc>);

[[nodiscard]] warp_status_t
launch_vit_patch_embed_prep_bf16(const uint8_t* d_rgb8, const VisionImagePatchDesc* d_imgs,
                                 int num_images, int patch_size, int row_start, int row_count,
                                 __nv_bfloat16* d_patches_bf16, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_vit_add_pos2d_bf16(const __nv_bfloat16* proj_out, const __nv_bfloat16* pos_emb_x,
                          const __nv_bfloat16* pos_emb_y, const int32_t* d_pos_xy,
                          const __nv_bfloat16* next_norm_w, __nv_bfloat16* d_h,
                          __nv_bfloat16* d_h_norm, int rows, int embed_dim, float eps,
                          bool fuse_next_norm, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_vit_qkv_norm_rope2d_pad_bf16(
    const __nv_bfloat16* qkv_src, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const int32_t* d_pos_xy, const float2* d_rope_cos_sin, __nv_bfloat16* q_out,
    __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, int n_heads, int head_dim,
    int padded_head_dim, float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_vit_rmsnorm_bf16(const __nv_bfloat16* src,
                                                    const __nv_bfloat16* weight, __nv_bfloat16* dst,
                                                    int rows, int dim, float eps,
                                                    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_vit_post_norm_res_bf16(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                              const __nv_bfloat16* post_norm_w, const __nv_bfloat16* next_norm_w,
                              __nv_bfloat16* d_h_norm, int rows, int embed_dim, float eps,
                              bool fuse_next_norm, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_vit_geglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                                                  int rows, int ffn_dim,
                                                  cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_vit_pool_scale_std_rmsnorm_bf16(
    const __nv_bfloat16* d_h, const VisionSoftTokenDesc* d_soft_descs,
    const __nv_bfloat16* std_bias, const __nv_bfloat16* std_scale, __nv_bfloat16* d_pool_normed,
    int total_soft_tokens, int embed_dim, int pooling_kernel_size, float eps, bool standardize,
    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_vit_pool_scale_f32(const __nv_bfloat16* d_h,
                                                      const VisionSoftTokenDesc* d_soft_descs,
                                                      float* d_pooler_f32, int total_soft_tokens,
                                                      int embed_dim, int pooling_kernel_size,
                                                      cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_vit_standardize_f32_to_bf16(const float* d_pooler_f32, const __nv_bfloat16* std_bias,
                                   const __nv_bfloat16* std_scale, __nv_bfloat16* d_vision_bf16,
                                   int total_soft_tokens, int embed_dim, bool standardize,
                                   cudaStream_t stream) noexcept;

} // namespace detail

// Shared BF16 Gemma 4 Vision Tower decoupled from PipelineARuntime and WarpFile.
// Instantiated for:
//   - Gemma4ViT<1152, 16, 72, 80, true>  (gemma4:26b-a4b, Phase 17)
//   - Gemma4ViT<768,  12, 64, 64, false> (embeddinggemma-2, Phase 20)
template <int kEmbed, int kHeads, int kHeadDim, int kPaddedHeadDim, bool kStandardize>
class Gemma4ViT {
    static_assert(kEmbed == kHeads * kHeadDim);
    static_assert((kHeadDim % 4) == 0 && kHeadDim > 0 && kHeadDim <= 128);
    static_assert(kPaddedHeadDim >= kHeadDim && (kPaddedHeadDim % 16) == 0);

  public:
    static constexpr int kEmbedDim = kEmbed;
    static constexpr int kNumHeads = kHeads;
    static constexpr int kHeadDimReal = kHeadDim;
    static constexpr int kHeadDimPadded = kPaddedHeadDim;
    static constexpr bool kUseStandardize = kStandardize;

    // Prepares all BF16 cuBLASLt plans and non-paged FA2 SMEM attributes once at load time.
    [[nodiscard]] static warp_status_t prepare(const Gemma4ViTConfig& cfg, CublasLtExecutor& cublas,
                                               CublasLtPipelineState& cublas_state,
                                               cudaStream_t stream);

    // Validates image dimensions, byte counts, and soft-token caps without touching the GPU.
    [[nodiscard]] static warp_status_t validate_images(const Gemma4ViTConfig& cfg,
                                                       std::span<const VisionImageInput> images,
                                                       int& out_total_patches,
                                                       int& out_total_soft_tokens) noexcept;

    // Encodes 1..K RGB8 images layer-major into caller-owned d_out_embeds ([total_soft_tokens,
    // out_dim] BF16, 256 B-aligned, located OUTSIDE EncoderRegion). When local_act_scratch is
    // provided in VRAM-resident mode, transient activations are carved from it instead of the
    // shared VA_Scratch (preserving mutex-safe EncoderRegion fallback on scratch).
    [[nodiscard]] static warp_status_t
    encode(const Gemma4ViTConfig& cfg, const VisionWeightSource& weights,
           std::span<const VisionImageInput> images, __nv_bfloat16* d_out_embeds,
           ScratchArena& scratch, CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
           cudaStream_t compute_stream, cudaStream_t copy_stream,
           cudaEvent_t rgb8_dma_done_event = nullptr, const Gemma4ViTTraceHooks* trace = nullptr,
           Gemma4ViTRunStats* out_stats = nullptr, ScratchArena* local_act_scratch = nullptr);
};

using Gemma4ViT26b = Gemma4ViT<1152, 16, 72, 80, true>;
using Gemma4ViTEmbed2 = Gemma4ViT<768, 12, 64, 64, false>;

extern template class Gemma4ViT<1152, 16, 72, 80, true>;
extern template class Gemma4ViT<768, 12, 64, 64, false>;

} // namespace warp::encoders::gemma4_vit
