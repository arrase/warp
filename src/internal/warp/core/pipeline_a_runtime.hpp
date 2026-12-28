#pragma once

#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/prober_core.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_green_ctx.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace warp::core {

// Shared GPU runtime substrate for Pipeline A models.
// Owned by WarpEngine (or standalone test/eval harness) and injected non-owning into every
// Pipeline A model runner so VMM physical pages, VA_Scratch, StreamQuiescer, CUDA Graphs budget,
// and cuBLASLt workspace/cache are shared across co-resident models without duplication.
class PipelineARuntime {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PipelineARuntime>>
    create(const warp_prober_result_t& prober, int device_index = 0,
           GreenCtxPartition* green_ctx_partition = nullptr);

    ~PipelineARuntime() noexcept;

    PipelineARuntime(const PipelineARuntime&) = delete;
    PipelineARuntime& operator=(const PipelineARuntime&) = delete;
    PipelineARuntime(PipelineARuntime&&) = delete;
    PipelineARuntime& operator=(PipelineARuntime&&) = delete;

    [[nodiscard]] PhysicalPageReservoir& reservoir() noexcept { return *reservoir_; }
    [[nodiscard]] const PhysicalPageReservoir& reservoir() const noexcept { return *reservoir_; }
    [[nodiscard]] StreamQuiescer& quiescer() noexcept { return *quiescer_; }
    [[nodiscard]] const StreamQuiescer& quiescer() const noexcept { return *quiescer_; }
    [[nodiscard]] CudaGraphsPoolBudget& graphs_budget() noexcept { return *graphs_budget_; }
    [[nodiscard]] const CudaGraphsPoolBudget& graphs_budget() const noexcept {
        return *graphs_budget_;
    }
    [[nodiscard]] ScratchArena& scratch_arena() noexcept { return scratch_arena_; }
    [[nodiscard]] const ScratchArena& scratch_arena() const noexcept { return scratch_arena_; }
    [[nodiscard]] CublasLtPipelineState& cublaslt_pipeline() noexcept { return cublaslt_pipeline_; }
    [[nodiscard]] const CublasLtPipelineState& cublaslt_pipeline() const noexcept {
        return cublaslt_pipeline_;
    }
    [[nodiscard]] CublasLtExecutor& cublaslt_executor() noexcept { return cublaslt_executor_; }
    [[nodiscard]] const CublasLtExecutor& cublaslt_executor() const noexcept {
        return cublaslt_executor_;
    }
    [[nodiscard]] CudaDeviceArena& cublaslt_workspace() noexcept { return cublaslt_workspace_; }
    [[nodiscard]] const CudaDeviceArena& cublaslt_workspace() const noexcept {
        return cublaslt_workspace_;
    }
    [[nodiscard]] uint64_t cublaslt_allocated_workspace_bytes() const noexcept {
        return cublaslt_workspace_.size();
    }
    [[nodiscard]] uint64_t cublaslt_reserved_workspace_bytes() const noexcept {
        return tier_budget_.cublaslt_workspaces_bytes;
    }
    [[nodiscard]] uint64_t live_vram_arena_budget_bytes() const noexcept {
        return live_vram_arena_budget_bytes_;
    }
    [[nodiscard]] cudaStream_t compute_stream() const noexcept { return compute_stream_; }
    [[nodiscard]] const warp_prober_result_t& prober_result() const noexcept {
        return prober_result_;
    }
    [[nodiscard]] const TierBudget& tier_budget() const noexcept { return tier_budget_; }
    [[nodiscard]] int device_index() const noexcept { return device_index_; }
    [[nodiscard]] const VmmDriverOps& vmm_ops() const noexcept { return vmm_ops_; }

    [[nodiscard]] GreenCtxPartition* green_ctx_partition() const noexcept {
        return green_ctx_partition_;
    }
    [[nodiscard]] bool green_ctx_active() const noexcept { return green_ctx_active_; }
    [[nodiscard]] uint32_t green_ctx_backfill_sms() const noexcept {
        return green_ctx_backfill_sms_;
    }
    [[nodiscard]] uint32_t sm_count_target() const noexcept {
        return green_ctx_active_ ? green_ctx_backfill_sms_ : 0U;
    }

    [[nodiscard]] Result<cudaStream_t> create_aux_stream() const;
    void destroy_aux_stream(cudaStream_t stream) const noexcept;

    void set_pipe_b_preempt_hooks(std::atomic<uint32_t>* pipe_b_pending,
                                  std::atomic<uint64_t>* pipe_a_preempt_yields,
                                  std::atomic<bool>* safe_point_pending = nullptr,
                                  std::mutex* yield_mu = nullptr,
                                  std::condition_variable* yield_cv = nullptr,
                                  std::atomic<uint32_t>* pipe_b_active_models = nullptr) noexcept {
        pipe_b_pending_ = pipe_b_pending;
        pipe_a_preempt_yields_ = pipe_a_preempt_yields;
        safe_point_pending_ = safe_point_pending;
        yield_mu_ = yield_mu;
        yield_cv_ = yield_cv;
        pipe_b_active_models_ = pipe_b_active_models;
    }
    [[nodiscard]] std::atomic<uint32_t>* pipe_b_pending() const noexcept { return pipe_b_pending_; }
    [[nodiscard]] std::atomic<uint64_t>* pipe_a_preempt_yields() const noexcept {
        return pipe_a_preempt_yields_;
    }
    [[nodiscard]] std::atomic<bool>* safe_point_pending() const noexcept {
        return safe_point_pending_;
    }
    [[nodiscard]] std::mutex* yield_mu() const noexcept { return yield_mu_; }
    [[nodiscard]] std::condition_variable* yield_cv() const noexcept { return yield_cv_; }
    [[nodiscard]] std::atomic<uint32_t>* pipe_b_active_models() const noexcept {
        return pipe_b_active_models_;
    }

  private:
    struct PrivateTag {};

  public:
    explicit PipelineARuntime(PrivateTag) noexcept {}

  private:
    warp_prober_result_t prober_result_{};
    TierBudget tier_budget_{};
    uint64_t live_vram_arena_budget_bytes_ = 0ULL;
    int device_index_ = 0;
    GreenCtxPartition* green_ctx_partition_ = nullptr;
    bool green_ctx_active_ = false;
    uint32_t green_ctx_backfill_sms_ = 0U;
    std::atomic<uint32_t>* pipe_b_pending_ = nullptr;
    std::atomic<uint64_t>* pipe_a_preempt_yields_ = nullptr;
    std::atomic<bool>* safe_point_pending_ = nullptr;
    std::mutex* yield_mu_ = nullptr;
    std::condition_variable* yield_cv_ = nullptr;
    std::atomic<uint32_t>* pipe_b_active_models_ = nullptr;

    // Reverse-destruction order:
    //   cublaslt_executor_ -> cublaslt_pipeline_ -> cublaslt_workspace_
    //   -> compute_stream_ (synced, unregistered from quiescer_, destroyed in destructor)
    //   -> scratch_arena_ -> graphs_budget_ -> quiescer_ -> reservoir_
    VmmDriverOps vmm_ops_{};
    std::unique_ptr<PhysicalPageReservoir> reservoir_;
    std::unique_ptr<StreamQuiescer> quiescer_;
    std::unique_ptr<CudaGraphsPoolBudget> graphs_budget_;
    ScratchArena scratch_arena_;
    cudaStream_t compute_stream_ = nullptr;
    bool compute_stream_registered_ = false;
    bool stream_from_green_ctx_ = false;
    CudaDeviceArena cublaslt_workspace_;
    CublasLtPipelineState cublaslt_pipeline_;
    CublasLtExecutor cublaslt_executor_;
};

} // namespace warp::core
