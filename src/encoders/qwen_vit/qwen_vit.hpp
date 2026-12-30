#pragma once

#include "qwen_vit/qwen_vit_streamer.hpp"

#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

namespace warp::encoders::qwen_vit {

struct QwenViTConfig {
    uint32_t num_layers = 27U;
    uint32_t hidden_size = 1152U;
    uint32_t num_heads = 16U;
    uint32_t head_dim = 72U;
    uint32_t padded_head_dim = 80U;
    uint32_t intermediate_size = 4304U;
    uint32_t out_hidden_size = 2048U;
    uint32_t patch_size = 16U;
    uint32_t spatial_merge_size = 2U;
    uint32_t temporal_patch_size = 2U;
    uint32_t num_position_embeddings = 2304U;
    float rope_theta = 10000.0F;
    float ln_eps = 1.0e-6F;
    uint32_t max_patches = 65536U;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    uint64_t merger_offset = 0ULL;
    uint64_t merger_bytes = 0ULL;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    uint32_t encoder_borrow_pages = 0U;
};

struct QwenVisionImageInput {
    const uint8_t* rgb8_host = nullptr;
    uint32_t height = 0U;
    uint32_t width = 0U;
};

// Decoupled cooperative preemption hooks (zero dependency on PipelineARuntime).
struct EncoderPreemptHooks {
    std::atomic<uint32_t>* pipe_b_pending = nullptr;
    std::atomic<uint64_t>* pipe_a_preempt_yields = nullptr;
    std::atomic<bool>* safe_point_pending = nullptr;
    std::mutex* yield_mu = nullptr;
    std::condition_variable* yield_cv = nullptr;
    std::atomic<uint32_t>* pipe_b_active_models = nullptr;
    bool green_ctx_active = false;
    int sm_count = 0;
};

// Optional per-stage device trace buffers/callbacks for bisectable golden tests.
struct QwenViTTraceHooks {
    using BlockFn = std::function<void(uint32_t block_idx, const __nv_bfloat16* d_h, uint32_t rows,
                                       uint32_t cols, cudaStream_t stream)>;

    __nv_bfloat16* after_patch_embed = nullptr; // [total_patches, hidden_size] BF16
    __nv_bfloat16* after_pos_embed = nullptr;   // [total_patches, hidden_size] BF16
    __nv_bfloat16* after_block0 = nullptr;      // [total_patches, hidden_size] BF16
    __nv_bfloat16* after_last_block = nullptr;  // [total_patches, hidden_size] BF16
    __nv_bfloat16* after_merger = nullptr;      // [total_merged_tokens, out_hidden_size] BF16
    BlockFn on_block_out;
};

struct QwenViTRunStats {
    uint64_t yield_count = 0ULL;
    size_t peak_activation_bytes = 0U;
    size_t borrowed_pages = 0U;
    uint64_t borrow_time_us = 0ULL;
    uint32_t total_patches = 0U;
    uint32_t total_merged_tokens = 0U;
};

namespace detail {

struct alignas(16) QwenImagePatchDesc {
    uint64_t rgb8_byte_offset = 0ULL;
    int32_t width = 0;
    int32_t height = 0;
    int32_t patch_offset = 0;
    int32_t grid_w = 0;
    int32_t grid_h = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(QwenImagePatchDesc) == 32U);
static_assert(std::is_trivially_copyable_v<QwenImagePatchDesc>);

[[nodiscard]] warp_status_t
launch_qwen_patch_rows_bf16(const uint8_t* d_rgb8, const QwenImagePatchDesc* d_imgs, int num_images,
                            int patch_size, int merge_size, int row_start, int row_count,
                            __nv_bfloat16* d_patches_bf16, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_add_bias_pos_embed_bilinear_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* proj_bias, const __nv_bfloat16* pos_embed,
    const QwenImagePatchDesc* d_imgs, int num_images, int merge_size, int pos_grid_side,
    int row_start, int row_count, int hidden_size, bool add_bias, __nv_bfloat16* dst,
    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_bias_add_bf16(__nv_bfloat16* data,
                                                      const __nv_bfloat16* bias, int64_t rows,
                                                      int cols, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_layernorm_bf16(const __nv_bfloat16* src,
                                                       const __nv_bfloat16* weight,
                                                       const __nv_bfloat16* bias,
                                                       __nv_bfloat16* dst, int64_t rows, int dim,
                                                       float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_qkv_bias_rope2d_pad_bf16(
    const __nv_bfloat16* qkv_src, const __nv_bfloat16* qkv_bias, const int32_t* d_pos_rc,
    const float2* d_rope_cos_sin, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int64_t rows, int n_heads, int head_dim, int padded_head_dim, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_bias_res_layernorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_bias,
    const __nv_bfloat16* norm_w, const __nv_bfloat16* norm_b, __nv_bfloat16* d_norm_out,
    int64_t rows, int hidden_size, float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_bias_res_bf16(__nv_bfloat16* d_h,
                                                      const __nv_bfloat16* branch_out,
                                                      const __nv_bfloat16* branch_bias,
                                                      int64_t rows, int hidden_size,
                                                      cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_bias_gelu_tanh_bf16(__nv_bfloat16* data,
                                                            const __nv_bfloat16* bias, int64_t rows,
                                                            int cols, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_qwen_merger_bias_gelu_erf_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* bias, __nv_bfloat16* dst, int64_t rows,
    int src_cols, int dst_row_stride, int dst_col_offset, cudaStream_t stream) noexcept;

} // namespace detail

// Decoupled 27-layer QwenViT vision tower for Qwen4-35B-A3B (zero PipelineARuntime / WarpFile
// headers). Supports VRAM-resident execution (with automatic activation-only ScopedEncoderBorrow
// fallback at high patch counts), EncoderRegion double-slot streaming, and cooperative yielding
// for Pipeline B P0-Ultra (< 2 ms) coexistence on < 64 SM GPUs.
class QwenViT {
  public:
    // Prepares BF16 cuBLASLt GEMM plans and non-paged FA2 SMEM attributes once at load time.
    [[nodiscard]] static warp_status_t prepare(const QwenViTConfig& cfg, CublasLtExecutor& cublas,
                                               CublasLtPipelineState& cublas_state,
                                               cudaStream_t stream, int sm_count_target = 0);

    // Validates config, image dimensions (multiples of patch_size * spatial_merge_size), and
    // max_patches cap without touching the GPU.
    [[nodiscard]] static warp_status_t validate_images(const QwenViTConfig& cfg,
                                                       std::span<const QwenVisionImageInput> images,
                                                       uint32_t& out_total_patches,
                                                       uint32_t& out_total_merged_tokens) noexcept;

    // Encodes 1..K RGB8 images into caller-owned d_out_embeds ([total_merged_tokens,
    // out_hidden_size] BF16, 256 B-aligned, located OUTSIDE EncoderRegion).
    [[nodiscard]] static warp_status_t
    encode(const QwenViTConfig& cfg, const QwenViTWeightSource& weights,
           std::span<const QwenVisionImageInput> images, __nv_bfloat16* d_out_embeds,
           ScratchArena& scratch, CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
           cudaStream_t compute_stream, cudaStream_t copy_stream,
           const EncoderPreemptHooks* preempt_hooks = nullptr,
           cudaEvent_t rgb8_dma_done_event = nullptr, const QwenViTTraceHooks* trace = nullptr,
           QwenViTRunStats* out_stats = nullptr, ScratchArena* local_act_scratch = nullptr);
};

} // namespace warp::encoders::qwen_vit
