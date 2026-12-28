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
#include <cstdint>
#include <memory>

namespace warp::core {

inline constexpr uint64_t kDefaultSmallSmPipeBCublasLtWorkspaceBytes = 16ULL * 1024ULL * 1024ULL;

struct PipelineBRuntimeConfig {
    int device_index = 0;
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CudaGraphsPoolBudget* graphs_budget = nullptr;
    ScratchArena* encoder_region_scratch = nullptr;
    GreenCtxPartition* green_ctx_partition = nullptr;
    uint64_t local_scratch_slab_bytes = 64ULL * 1024ULL * 1024ULL;
    uint64_t local_scratch_persistent_bytes = 8ULL * 1024ULL * 1024ULL;
    uint64_t cublaslt_workspace_bytes = 0ULL; // 0 = auto from prober/Gate C1
};

// Isolated GPU runtime substrate for Pipeline B models.
// Borrows the engine-wide PhysicalPageReservoir, StreamQuiescer, CudaGraphsPoolBudget, and shared
// EncoderRegion ScratchArena (used only for mutex-serialized EncoderRegion borrowing on 16 GB),
// while owning its own high-priority / Green Context streams, local transient ScratchArena,
// cuBLASLt workspace/executor, and atomic preemption signal.
class PipelineBRuntime {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PipelineBRuntime>>
    create(const warp_prober_result_t& prober, const PipelineBRuntimeConfig& cfg);

    ~PipelineBRuntime() noexcept;

    PipelineBRuntime(const PipelineBRuntime&) = delete;
    PipelineBRuntime& operator=(const PipelineBRuntime&) = delete;
    PipelineBRuntime(PipelineBRuntime&&) = delete;
    PipelineBRuntime& operator=(PipelineBRuntime&&) = delete;

    [[nodiscard]] PhysicalPageReservoir& reservoir() noexcept { return *reservoir_; }
    [[nodiscard]] const PhysicalPageReservoir& reservoir() const noexcept { return *reservoir_; }
    [[nodiscard]] StreamQuiescer& quiescer() noexcept { return *quiescer_; }
    [[nodiscard]] const StreamQuiescer& quiescer() const noexcept { return *quiescer_; }
    [[nodiscard]] CudaGraphsPoolBudget& graphs_budget() noexcept { return *graphs_budget_; }
    [[nodiscard]] const CudaGraphsPoolBudget& graphs_budget() const noexcept {
        return *graphs_budget_;
    }
    [[nodiscard]] ScratchArena& encoder_region_scratch() noexcept {
        return *encoder_region_scratch_;
    }
    [[nodiscard]] const ScratchArena& encoder_region_scratch() const noexcept {
        return *encoder_region_scratch_;
    }
    [[nodiscard]] ScratchArena& local_act_scratch() noexcept { return local_act_scratch_; }
    [[nodiscard]] const ScratchArena& local_act_scratch() const noexcept {
        return local_act_scratch_;
    }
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
    [[nodiscard]] cudaStream_t compute_stream() const noexcept { return compute_stream_; }
    [[nodiscard]] cudaStream_t copy_stream() const noexcept { return copy_stream_; }
    [[nodiscard]] const warp_prober_result_t& prober_result() const noexcept {
        return prober_result_;
    }
    [[nodiscard]] int device_index() const noexcept { return device_index_; }
    [[nodiscard]] bool green_ctx_active() const noexcept { return green_ctx_active_; }
    [[nodiscard]] uint32_t green_ctx_p0_sms() const noexcept { return green_ctx_p0_sms_; }
    [[nodiscard]] uint32_t sm_count_target() const noexcept {
        return green_ctx_active_ ? green_ctx_p0_sms_ : 0U;
    }

    // Lock-free signal observed by Pipeline A preemption checkpoints on < 64 SM GPUs.
    [[nodiscard]] std::atomic<uint32_t>& pending_requests_atomic() noexcept {
        return pending_requests_;
    }
    [[nodiscard]] const std::atomic<uint32_t>& pending_requests_atomic() const noexcept {
        return pending_requests_;
    }
    void increment_pending() noexcept {
        pending_requests_.fetch_add(1U, std::memory_order_release);
    }
    void decrement_pending() noexcept {
        pending_requests_.fetch_sub(1U, std::memory_order_release);
    }
    [[nodiscard]] bool has_pending() const noexcept {
        return pending_requests_.load(std::memory_order_acquire) > 0U;
    }

    void record_preempt_yield() noexcept {
        preempt_yields_total_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t preempt_yields_total() const noexcept {
        return preempt_yields_total_.load(std::memory_order_relaxed);
    }

  private:
    struct PrivateTag {};

  public:
    explicit PipelineBRuntime(PrivateTag) noexcept {}

  private:
    warp_prober_result_t prober_result_{};
    int device_index_ = 0;
    bool green_ctx_active_ = false;
    uint32_t green_ctx_p0_sms_ = 0U;

    // Non-owning engine-wide references (outlive PipelineBRuntime).
    PhysicalPageReservoir* reservoir_ = nullptr;
    StreamQuiescer* quiescer_ = nullptr;
    CudaGraphsPoolBudget* graphs_budget_ = nullptr;
    ScratchArena* encoder_region_scratch_ = nullptr;
    GreenCtxPartition* green_ctx_partition_ = nullptr;

    // Reverse-destruction order:
    //   cublaslt_executor_ -> cublaslt_pipeline_ -> cublaslt_workspace_
    //   -> compute_stream_ / copy_stream_ (synced, unregistered from quiescer_, destroyed)
    //   -> local_act_scratch_
    ScratchArena local_act_scratch_;
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;
    bool compute_stream_registered_ = false;
    bool copy_stream_registered_ = false;
    bool streams_from_green_ctx_ = false;
    CudaDeviceArena cublaslt_workspace_;
    CublasLtPipelineState cublaslt_pipeline_;
    CublasLtExecutor cublaslt_executor_;

    std::atomic<uint32_t> pending_requests_{0U};
    std::atomic<uint64_t> preempt_yields_total_{0ULL};
};

} // namespace warp::core
