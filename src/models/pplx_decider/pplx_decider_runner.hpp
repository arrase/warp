#pragma once

#include "pplx_decider_engine.hpp"
#include "pplx_decider_weights.hpp"

#include "warp/core/classify_facade.hpp"
#include "warp/result.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace warp::models::pplx_decider {

struct PplxTraceHooks {
    // Invoked on host after synchronizing the compute stream.
    std::function<void(const __nv_bfloat16* h_bf16, int64_t rows)> on_embed;
    std::function<void(int layer_idx, const __nv_bfloat16* h_bf16, int64_t rows)> on_layer_out;
    std::function<void(const __nv_bfloat16* norm_bf16, int64_t num_q)> on_final_norm;
};

class PplxDecider4bRunner final : public warp::core::ClassifyModelFacade {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PplxDecider4bRunner>>
    create(const PplxDecider4bOptions& options);

    ~PplxDecider4bRunner() noexcept override;

    PplxDecider4bRunner(const PplxDecider4bRunner&) = delete;
    PplxDecider4bRunner& operator=(const PplxDecider4bRunner&) = delete;
    PplxDecider4bRunner(PplxDecider4bRunner&&) = delete;
    PplxDecider4bRunner& operator=(PplxDecider4bRunner&&) = delete;

    [[nodiscard]] warp::core::ClassifyModelSpec spec() const noexcept override;
    [[nodiscard]] VirtualArena* weight_arena() noexcept override;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override;

    [[nodiscard]] warp_status_t on_before_park() override;
    void on_weights_parked() noexcept override;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override;

    void clear_graph_cache() noexcept override;
    [[nodiscard]] uint64_t graphs_reserved_bytes() const noexcept override;
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept override;
    [[nodiscard]] bool cuda_graphs_enabled() const noexcept override { return enable_cuda_graphs_; }
    [[nodiscard]] warp_status_t reconfigure(uint32_t max_context_tokens,
                                            bool enable_cuda_graphs) override;

    [[nodiscard]] warp_status_t run_classify(const warp::core::ClassifyRunInput& input,
                                             std::vector<float>& out_logits) noexcept override;

    // Diagnostic/test entry point (bypasses CUDA Graph cache when tracing or prune_last=false).
    [[nodiscard]] warp_status_t run_classify_ext(const warp::core::ClassifyRunInput& input,
                                                 std::vector<float>& out_logits,
                                                 const PplxTraceHooks* trace = nullptr,
                                                 bool prune_last_layer = true) noexcept;

    [[nodiscard]] const PplxDecider4bWeights& weights() const noexcept { return *weights_; }
    [[nodiscard]] size_t captured_graph_count() const noexcept { return graph_cache_.size(); }

  private:
    struct PrivateTag {};

    struct CapturedBucketGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        std::byte* d_meta_block = nullptr;
        float* d_logits = nullptr;
        int bucket_m = 0;
        int num_full_tiles = 0;
        bool budget_reserved = false;
    };

  public:
    explicit PplxDecider4bRunner(PrivateTag, std::unique_ptr<PplxDecider4bWeights> weights,
                                 bool disable_cuda_graphs) noexcept;

  private:
    [[nodiscard]] warp_status_t run_short_bucket_graph(const warp::core::ClassifyRunInput& input,
                                                       int bucket_m,
                                                       std::vector<float>& out_logits) noexcept;
    [[nodiscard]] warp_status_t capture_short_bucket_graph(int bucket_m,
                                                           CapturedBucketGraph& out_graph) noexcept;
    [[nodiscard]] warp_status_t run_eager(const warp::core::ClassifyRunInput& input,
                                          std::vector<float>& out_logits,
                                          const PplxTraceHooks* trace,
                                          bool prune_last_layer) noexcept;

    std::unique_ptr<PplxDecider4bWeights> weights_;
    bool enable_cuda_graphs_ = true;
    bool weights_parked_ = false;
    std::unordered_map<int, CapturedBucketGraph> graph_cache_;
    cudaStream_t aux_stream_ = nullptr;
    bool aux_stream_registered_ = false;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    PinnedWarpArena graph_io_pinned_{};
};

} // namespace warp::models::pplx_decider
