#pragma once

#include "warp/pinned_host_memory.hpp"
#include "warp/result.hpp"
#include "warp/sampling/phase_sampler.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>

namespace warp::scheduler {

// Model-agnostic GPU Pipe A continuous-batching scheduler and CUDA Graph executor.
class SchedulerPipeA final : public PipeAEngineFacade {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PipeAEngineFacade>>
    create(std::unique_ptr<PipeAModelBackend> backend, const SchedulerConfig& config,
           const RunnerTraceHooks* trace_hooks = nullptr);

    ~SchedulerPipeA() noexcept override;

    SchedulerPipeA(const SchedulerPipeA&) = delete;
    SchedulerPipeA& operator=(const SchedulerPipeA&) = delete;
    SchedulerPipeA(SchedulerPipeA&&) = delete;
    SchedulerPipeA& operator=(SchedulerPipeA&&) = delete;

    [[nodiscard]] warp_status_t submit(const GenerationRequest& req) override;
    [[nodiscard]] warp_status_t step(const StepCallback& on_event) override;
    [[nodiscard]] warp_status_t run_until_idle(const StepCallback& on_event) override;
    [[nodiscard]] warp_status_t cancel(uint64_t request_id) override;
    [[nodiscard]] warp_status_t answer_now(uint64_t request_id) override;
    [[nodiscard]] warp_status_t clear_cache() override;
    [[nodiscard]] warp_status_t score_forced(const ForcedScoreRequest& req,
                                             ForcedScoreResult& out) override;
    [[nodiscard]] EngineMetrics metrics() const override;
    [[nodiscard]] const EngineModelInfo& model_info() const override;
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const override;

  private:
    struct PrivateTag {};

  public:
    SchedulerPipeA(PrivateTag, std::unique_ptr<PipeAModelBackend> backend,
                   const SchedulerConfig& effective_config, const PrefixCacheConfig& cache_cfg,
                   const RunnerTraceHooks* trace_hooks);

  private:
    struct SlotRuntime {
        uint64_t request_id = 0ULL;
        sampling::PhaseSamplerHost sampler;
        uint64_t sampling_step_idx = 0ULL;
        bool initialized = false;
    };

    struct StageLayout {
        size_t token_ids_off = 0U;
        size_t positions_off = 0U;
        size_t kv_lens_off = 0U;
        size_t row_to_seq_off = 0U;
        size_t row_params_off = 0U;
        size_t bias_entries_off = 0U;
        size_t swa_tables_off = 0U;
        size_t global_tables_off = 0U;
        size_t total_bytes = 0U;
    };

    [[nodiscard]] warp_status_t init_gpu_resources();
    [[nodiscard]] warp_status_t ensure_slot_sampler(size_t slot_idx);
    void clear_slot_runtime(size_t slot_idx) noexcept;

    [[nodiscard]] warp_status_t execute_prefill_step(const PrefillPlan& plan,
                                                     const StepCallback& on_event);
    [[nodiscard]] warp_status_t execute_decode_step(const DecodePlan& plan,
                                                    const StepCallback& on_event);

    [[nodiscard]] warp_status_t launch_sampling_tail(int rows, uint32_t max_top_logprobs,
                                                     bool in_graph, cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t capture_decode_graph(int bucket_rows);
    [[nodiscard]] warp_status_t upload_stage_async(int buf_idx, size_t bytes);

    void pack_slot_block_tables(int buf_idx, size_t slot_idx, const SequenceKvState& kv_state);
    void fill_all_block_tables_guard(int buf_idx);

    [[nodiscard]] std::byte* host_stage_ptr(int buf_idx) noexcept {
        return host_stage_[static_cast<size_t>(buf_idx)].data();
    }
    [[nodiscard]] sampling::SamplingTokenResult* host_results_ptr(int buf_idx) noexcept {
        return reinterpret_cast<sampling::SamplingTokenResult*>(
            host_results_[static_cast<size_t>(buf_idx)].data());
    }

    std::unique_ptr<PipeAModelBackend> backend_;
    SchedulerConfig config_{};
    const RunnerTraceHooks* trace_hooks_ = nullptr;

    PrefixCache prefix_cache_;
    SchedulerCore core_;

    cudaStream_t stream_ = nullptr;
    bool stream_registered_ = false;

    int max_bucket_rows_ = 1;
    int max_meta_rows_ = 1;
    int max_swa_blocks_per_seq_ = 0;
    int max_global_blocks_per_seq_ = 0;
    int swa_layer_stride_entries_ = 0;
    int global_layer_stride_entries_ = 0;
    size_t max_bias_entries_ = 0U;

    StageLayout stage_layout_{};
    std::byte* d_stage_base_ = nullptr;
    sampling::SamplingTokenResult* d_sampling_results_ = nullptr;
    void* d_sampling_scratch_ = nullptr;
    size_t d_sampling_scratch_bytes_ = 0U;
    int32_t* d_forced_targets_ = nullptr;
    sampling::ForcedScoreRowOutput* d_forced_outputs_ = nullptr;

    std::array<PinnedHostMemory::CudaPinned, 2U> host_stage_{};
    std::array<PinnedHostMemory::CudaPinned, 2U> host_results_{};
    std::array<cudaEvent_t, 2U> stage_done_evt_{nullptr, nullptr};
    std::array<cudaEvent_t, 2U> d2h_done_evt_{nullptr, nullptr};
    std::array<bool, 2U> stage_evt_pending_{false, false};
    int next_buf_idx_ = 0;

    std::vector<SlotRuntime> slot_rt_;
    std::unordered_map<int, cudaGraphExec_t> captured_graphs_;
};

} // namespace warp::scheduler

#endif
