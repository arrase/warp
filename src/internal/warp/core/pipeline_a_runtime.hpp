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
    [[nodiscard]] StreamQuiescer& quiescer() noexcept { return *quiescer_; }
    [[nodiscard]] CudaGraphsPoolBudget& graphs_budget() noexcept { return *graphs_budget_; }
    [[nodiscard]] ScratchArena& scratch_arena() noexcept { return scratch_arena_; }
    [[nodiscard]] CublasLtPipelineState& cublaslt_pipeline() noexcept { return cublaslt_.pipeline; }
    [[nodiscard]] CublasLtExecutor& cublaslt_executor() noexcept { return cublaslt_.executor; }
    [[nodiscard]] uint64_t cublaslt_allocated_workspace_bytes() const noexcept {
        return cublaslt_.workspace.size();
    }
    [[nodiscard]] uint64_t cublaslt_reserved_workspace_bytes() const noexcept {
        return tier_budget_.cublaslt_workspaces_bytes;
    }
    [[nodiscard]] uint64_t live_vram_arena_budget_bytes() const noexcept {
        return live_vram_arena_budget_bytes_;
    }
    [[nodiscard]] cudaStream_t compute_stream() const noexcept { return stream_.compute; }
    [[nodiscard]] const warp_prober_result_t& prober_result() const noexcept {
        return prober_result_;
    }
    [[nodiscard]] int device_index() const noexcept { return device_index_; }

    [[nodiscard]] GreenCtxPartition* green_ctx_partition() const noexcept {
        return green_ctx_.partition;
    }
    [[nodiscard]] bool green_ctx_active() const noexcept { return green_ctx_.active; }
    [[nodiscard]] uint32_t sm_count_target() const noexcept {
        return green_ctx_.active ? green_ctx_.backfill_sms : 0U;
    }

    [[nodiscard]] Result<cudaStream_t> create_aux_stream() const;
    void destroy_aux_stream(cudaStream_t stream) const noexcept;

    void set_pipe_b_preempt_hooks(std::atomic<uint32_t>* pipe_b_pending,
                                  std::atomic<uint64_t>* pipe_a_preempt_yields,
                                  std::atomic<bool>* safe_point_pending = nullptr,
                                  std::mutex* yield_mu = nullptr,
                                  std::condition_variable* yield_cv = nullptr,
                                  std::atomic<uint32_t>* pipe_b_active_models = nullptr) noexcept {
        preempt_hooks_ = PreemptHooks{
            .pipe_b_pending = pipe_b_pending,
            .pipe_a_preempt_yields = pipe_a_preempt_yields,
            .safe_point_pending = safe_point_pending,
            .yield_mu = yield_mu,
            .yield_cv = yield_cv,
            .pipe_b_active_models = pipe_b_active_models,
        };
    }
    [[nodiscard]] std::atomic<uint32_t>* pipe_b_pending() const noexcept {
        return preempt_hooks_.pipe_b_pending;
    }
    [[nodiscard]] std::atomic<uint64_t>* pipe_a_preempt_yields() const noexcept {
        return preempt_hooks_.pipe_a_preempt_yields;
    }
    [[nodiscard]] std::atomic<bool>* safe_point_pending() const noexcept {
        return preempt_hooks_.safe_point_pending;
    }
    [[nodiscard]] std::mutex* yield_mu() const noexcept { return preempt_hooks_.yield_mu; }
    [[nodiscard]] std::condition_variable* yield_cv() const noexcept {
        return preempt_hooks_.yield_cv;
    }
    [[nodiscard]] std::atomic<uint32_t>* pipe_b_active_models() const noexcept {
        return preempt_hooks_.pipe_b_active_models;
    }

  private:
    struct PrivateTag {};

    struct GreenCtxState {
        GreenCtxPartition* partition = nullptr;
        bool active = false;
        uint32_t backfill_sms = 0U;
    };

    struct PreemptHooks {
        std::atomic<uint32_t>* pipe_b_pending = nullptr;
        std::atomic<uint64_t>* pipe_a_preempt_yields = nullptr;
        std::atomic<bool>* safe_point_pending = nullptr;
        std::mutex* yield_mu = nullptr;
        std::condition_variable* yield_cv = nullptr;
        std::atomic<uint32_t>* pipe_b_active_models = nullptr;
    };

    struct StreamState {
        cudaStream_t compute = nullptr;
        bool registered = false;
        bool from_green_ctx = false;
    };

    struct CublasLtState {
        // Reverse-destruction order: executor -> pipeline -> workspace.
        CudaDeviceArena workspace;
        CublasLtPipelineState pipeline;
        CublasLtExecutor executor;
    };

  public:
    explicit PipelineARuntime(PrivateTag) noexcept {}

  private:
    warp_prober_result_t prober_result_{};
    TierBudget tier_budget_{};
    uint64_t live_vram_arena_budget_bytes_ = 0ULL;
    int device_index_ = 0;
    GreenCtxState green_ctx_{};
    PreemptHooks preempt_hooks_{};

    // Reverse-destruction order:
    //   cublaslt_ (executor -> pipeline -> workspace)
    //   -> stream_.compute (synced, unregistered from quiescer_, destroyed in destructor)
    //   -> scratch_arena_ -> graphs_budget_ -> quiescer_ -> reservoir_
    VmmDriverOps vmm_ops_{};
    std::unique_ptr<PhysicalPageReservoir> reservoir_;
    std::unique_ptr<StreamQuiescer> quiescer_;
    std::unique_ptr<CudaGraphsPoolBudget> graphs_budget_;
    ScratchArena scratch_arena_;
    StreamState stream_{};
    CublasLtState cublaslt_;
};

} // namespace warp::core
