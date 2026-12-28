#pragma once

#include "embgemma2_config.hpp"
#include "embgemma2_engine.hpp"
#include "embgemma2_weights.hpp"

#include "gemma4_vit/gemma4_vit.hpp"
#include "usm_conformer/usm_conformer.hpp"
#include "warp/core/embed_facade.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace warp::models::embeddinggemma2 {

// Optional C++ debug / empirical A/B ablation flags (non-C-ABI; default = optimal production path).
struct EmbeddingGemma2DebugOptions {
    bool force_eager = false;
    bool unfused_ple_ablation = false;     // Gate A2: split PLE post-norm + res + scalar + pre-norm
    bool uncommuted_pool_ablation = false; // Gate A3: Linear(512->768) -> MeanPool instead of
                                           // MeanPool -> Linear(512->768)
};

// Optional bisectable golden-trace hooks (pass nullptr in production for zero overhead).
struct EmbeddingGemma2TraceHooks {
    using TensorFn = std::function<void(const void* d_ptr, int rows, int cols, bool is_f32,
                                        cudaStream_t stream)>;
    using LayerFn = std::function<void(int layer_idx, const void* d_ptr, int rows, int cols,
                                       bool is_f32, cudaStream_t stream)>;

    TensorFn on_inputs_embeds;    // [T, 512] BF16
    TensorFn on_ple_all;          // [T, 24 * 512] BF16 token-major
    LayerFn on_layer_out;         // [T, 512] BF16
    TensorFn on_final_norm;       // [T, 512] BF16
    TensorFn on_projected_tokens; // [T, 768] BF16 (invoked when uncommuted_pool_ablation == true)
    const encoders::gemma4_vit::Gemma4ViTTraceHooks* vision_trace = nullptr;
    const encoders::usm_conformer::UsmConformerTraceHooks* audio_trace = nullptr;
};

namespace detail {

inline constexpr size_t kFp8AmaxScratchBytes = 256U * sizeof(float);

[[nodiscard]] warp_status_t
launch_embgemma2_embed_gather_scale_bf16(const __nv_bfloat16* embed_table, const int32_t* d_tokens,
                                         __nv_bfloat16* d_out, int total_tokens, int hidden_size,
                                         int vocab_size, float embed_scale,
                                         cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_embgemma2_scatter_media_bf16(const __nv_bfloat16* d_media_src, const int32_t* d_dst_indices,
                                    __nv_bfloat16* d_inputs_embeds, int num_media_tokens,
                                    int hidden_size, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_ple_scale_rmsnorm_bf16(
    const __nv_bfloat16* d_ple_raw, const __nv_bfloat16* d_norm_w, __nv_bfloat16* d_ple_out,
    int total_tokens, int num_layers, int hidden_ple, float ple_scale, float eps,
    bool transpose_to_layer_major, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_rmsnorm_bf16(const __nv_bfloat16* d_src,
                                                          const __nv_bfloat16* d_norm_w,
                                                          __nv_bfloat16* d_dst, int rows,
                                                          int hidden_size, float eps,
                                                          cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_post_norm_res_prenorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_branch, const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w, __nv_bfloat16* d_next_norm_out, int rows, int hidden_size,
    float eps, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_geglu_tanh_bf16(const __nv_bfloat16* d_gate,
                                                             const __nv_bfloat16* d_up,
                                                             __nv_bfloat16* d_out, int rows,
                                                             int ffn_dim, int in_row_stride,
                                                             cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_gelu_tanh_mul_bf16(const __nv_bfloat16* d_ple_gate,
                                                                const __nv_bfloat16* d_ple_layer,
                                                                __nv_bfloat16* d_out, int rows,
                                                                int hidden_ple,
                                                                cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_ple_postnorm_res_scale_prenorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_ple_proj, const __nv_bfloat16* d_post_ple_w,
    const __nv_bfloat16* d_layer_scalar, const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_norm_out, int rows, int hidden_size, float eps,
    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_residual_add_bf16(__nv_bfloat16* d_h,
                                                               const __nv_bfloat16* d_branch,
                                                               int rows, int hidden_size,
                                                               cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_scale_scalar_bf16(__nv_bfloat16* d_h,
                                                               const __nv_bfloat16* d_layer_scalar,
                                                               int rows, int hidden_size,
                                                               cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_zero_tail_rows_bf16(__nv_bfloat16* d_buf,
                                                                 const int32_t* d_actual_seq_len,
                                                                 int bucket_rows, int row_elems,
                                                                 cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_embgemma2_mean_pool_f32(const __nv_bfloat16* d_h_norm, const int32_t* d_seq_offsets,
                               const int32_t* d_single_seq_len, float* d_pooled_f32, int batch_size,
                               int hidden_size, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_proj_f32_bf16w(const float* d_pooled_f32,
                                                            const __nv_bfloat16* d_proj_w,
                                                            float* d_proj_f32, int batch_size,
                                                            int hidden_size, int out_dim,
                                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_mrl_l2norm_f32(const float* d_proj_f32,
                                                            float* d_out_f32, int batch_size,
                                                            int full_dim, int resolved_dim,
                                                            const int32_t* d_resolved_dim,
                                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_mean_pool_mrl_l2norm_bf16_to_f32(
    const __nv_bfloat16* d_proj_bf16, const int32_t* d_seq_offsets, float* d_out_f32,
    int batch_size, int full_dim, int resolved_dim, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
launch_embgemma2_quant_bf16_to_fp8(const __nv_bfloat16* d_x, uint8_t* d_codes_e4m3,
                                   float* d_scale_out, float* d_amax_scratch, int64_t rows,
                                   int64_t k_dim, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t launch_embgemma2_quant_bf16_to_mxfp8(const __nv_bfloat16* d_x,
                                                                 uint8_t* d_codes_e4m3,
                                                                 uint8_t* d_scales_ue8m0,
                                                                 int64_t rows, int64_t k_dim,
                                                                 cudaStream_t stream) noexcept;

} // namespace detail

class EmbeddingGemma2Runner final : public warp::core::EmbedModelFacade {
  private:
    struct PrivateTag {};

    struct CapturedBucketGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        int bucket_m = 0;
        int num_tiles = 0;
        bool budget_reserved = false;
    };

  public:
    EmbeddingGemma2Runner(PrivateTag, std::unique_ptr<EmbeddingGemma2Weights> weights,
                          uint32_t max_context_tokens, uint32_t max_batch,
                          bool disable_cuda_graphs) noexcept
        : weights_(std::move(weights)), max_context_tokens_(max_context_tokens),
          max_batch_(max_batch), enable_cuda_graphs_(!disable_cuda_graphs) {}
    ~EmbeddingGemma2Runner() noexcept override;

    EmbeddingGemma2Runner(const EmbeddingGemma2Runner&) = delete;
    EmbeddingGemma2Runner& operator=(const EmbeddingGemma2Runner&) = delete;
    EmbeddingGemma2Runner(EmbeddingGemma2Runner&&) = delete;
    EmbeddingGemma2Runner& operator=(EmbeddingGemma2Runner&&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<EmbeddingGemma2Runner>>
    create(const EmbeddingGemma2Options& options);

    [[nodiscard]] core::EmbedModelSpec spec() const noexcept override;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override;

    [[nodiscard]] warp_status_t on_before_park() override;
    void on_weights_parked() noexcept override;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override;

    void clear_graph_cache() noexcept override;
    [[nodiscard]] uint64_t graphs_reserved_bytes() const noexcept override;
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept override;
    [[nodiscard]] bool cuda_graphs_enabled() const noexcept override { return enable_cuda_graphs_; }
    [[nodiscard]] warp_status_t reconfigure(uint32_t max_context_tokens, uint32_t max_batch,
                                            bool enable_cuda_graphs) override;

    [[nodiscard]] warp_status_t
    run_embed(const core::EmbedRunInput& input, std::vector<float>& out_embeddings,
              core::EmbedRunTelemetry* out_telemetry = nullptr) noexcept override;

    [[nodiscard]] warp_status_t
    run_embed_ext(const core::EmbedRunInput& input, std::vector<float>& out_embeddings,
                  core::EmbedRunTelemetry* out_telemetry = nullptr,
                  const EmbeddingGemma2DebugOptions& debug_opts = {},
                  const EmbeddingGemma2TraceHooks* trace = nullptr) noexcept;

    [[nodiscard]] const EmbeddingGemma2Weights& weights() const noexcept { return *weights_; }
    [[nodiscard]] const EmbeddingGemma2Config& config() const noexcept {
        return weights_->config();
    }
    [[nodiscard]] size_t captured_graph_count() const noexcept { return graph_cache_.size(); }

  private:
    [[nodiscard]] warp_status_t capture_short_bucket_graph(int bucket_m,
                                                           CapturedBucketGraph& out_graph) noexcept;
    [[nodiscard]] warp_status_t run_short_bucket_graph(const core::EmbedRunInput& input,
                                                       int bucket_m, uint32_t resolved_dim,
                                                       std::vector<float>& out_embeddings,
                                                       core::EmbedRunTelemetry* telemetry) noexcept;
    [[nodiscard]] warp_status_t run_eager(const core::EmbedRunInput& input, uint32_t resolved_dim,
                                          std::vector<float>& out_embeddings,
                                          core::EmbedRunTelemetry* telemetry,
                                          const EmbeddingGemma2DebugOptions& debug_opts,
                                          const EmbeddingGemma2TraceHooks* trace) noexcept;

    std::unique_ptr<EmbeddingGemma2Weights> weights_;
    uint32_t max_context_tokens_ = 2048U;
    uint32_t max_batch_ = 64U;
    bool enable_cuda_graphs_ = true;
    bool weights_parked_ = false;

    // Fixed persistent device slice (ShortGraphMetaPacket + d_out_f32) and pinned host staging.
    ScopedPersistentScratch graph_io_dev_;
    PinnedWarpArena graph_io_pinned_;
    std::unordered_map<int, CapturedBucketGraph> graph_cache_;
};

} // namespace warp::models::embeddinggemma2
