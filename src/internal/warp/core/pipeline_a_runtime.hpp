#pragma once

#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/prober_core.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_runtime_api.h>

#include <memory>

namespace warp::core {

// Shared GPU runtime substrate for Pipeline A models.
// Owned by WarpEngine (or standalone test/eval harness) and injected non-owning into every
// Pipeline A model runner so VMM physical pages, VA_Scratch, StreamQuiescer, CUDA Graphs budget,
// and cuBLASLt workspace/cache are shared across co-resident models without duplication.
class PipelineARuntime {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PipelineARuntime>>
    create(const warp_prober_result_t& prober, int device_index = 0);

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

  private:
    struct PrivateTag {};

  public:
    explicit PipelineARuntime(PrivateTag) noexcept {}

  private:
    warp_prober_result_t prober_result_{};
    TierBudget tier_budget_{};
    uint64_t live_vram_arena_budget_bytes_ = 0ULL;
    int device_index_ = 0;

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
    CudaDeviceArena cublaslt_workspace_;
    CublasLtPipelineState cublaslt_pipeline_;
    CublasLtExecutor cublaslt_executor_;
};

} // namespace warp::core
