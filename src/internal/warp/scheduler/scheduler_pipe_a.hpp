#pragma once

#include "warp/pinned_host_memory.hpp"
#include "warp/result.hpp"
#include "warp/sampling/phase_sampler.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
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
    [[nodiscard]] warp_status_t score_forced_chunks(const ForcedScoreRequest& req,
                                                    const ScoreChunkCallback& on_chunk) override;
    [[nodiscard]] EngineMetrics metrics() const override;
    [[nodiscard]] const EngineModelInfo& model_info() const override;
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const override;
    [[nodiscard]] int max_logits_rows() const noexcept override {
        return backend_->max_logits_rows();
    }

  private:
    struct PrivateTag {};

  public:
    SchedulerPipeA(PrivateTag, std::unique_ptr<PipeAModelBackend> backend,
                   const SchedulerConfig& effective_config, const PrefixCacheConfig& cache_cfg,
                   const RunnerTraceHooks* trace_hooks);

  private:
    static constexpr size_t kValidateLatencyCap = 4096U;

    struct SlotRuntime {
        uint64_t request_id = 0ULL;
        sampling::PhaseSamplerHost sampler;
        LlgSlotController llg;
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

    struct SampledSlotMeta {
        size_t slot_idx = 0U;
        int logits_row = 0;
        int param_idx = 0;
        bool will_sample = true;
        bool is_reasoning_forced = false;
        bool is_llg_forced = false;
        bool needs_mask = false;
        bool needs_llg_check = false;
        bool is_idle_fork = false;
        bool mask_error = false;
        bool resampled = false;
        bool bypassed_idle_thought = false;
        uint64_t llg_cpu_ns = 0ULL;
        sampling::ReasoningPhase pre_phase = sampling::ReasoningPhase::Answer;
    };

    struct PendingFfEnqueue {
        size_t slot_idx = 0U;
        std::vector<int32_t> tokens;
        bool grammar_stopped = false;
    };

    [[nodiscard]] warp_status_t init_gpu_resources();
    [[nodiscard]] warp_status_t ensure_slot_sampler(size_t slot_idx);
    void clear_slot_runtime(size_t slot_idx) noexcept;

    [[nodiscard]] warp_status_t execute_prefill_step(const PrefillPlan& plan,
                                                     const StepCallback& on_event);
    [[nodiscard]] warp_status_t execute_decode_step(const DecodePlan& plan,
                                                    const StepCallback& on_event);

    [[nodiscard]] warp_status_t score_forced_impl(const ForcedScoreRequest& req,
                                                  const ScoreChunkCallback* on_chunk,
                                                  ForcedScoreResult* full_out);

    [[nodiscard]] warp_status_t launch_sampling_tail(int rows, uint32_t max_top_logprobs,
                                                     cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t launch_sampling_single_row(int logits_row, int param_idx,
                                                           uint32_t top_logprobs,
                                                           cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t
    compute_and_upload_masks_overlapped(std::span<SampledSlotMeta> metas);
    [[nodiscard]] warp_status_t
    validate_and_resample_optimistic(std::span<SampledSlotMeta> metas,
                                     std::span<sampling::SamplingTokenResult> sampled_results);
    void commit_sampled_slot(SampledSlotMeta& meta, const sampling::SamplingTokenResult& gpu_res,
                             int kv_len_after, std::vector<StepEvent>& out_events,
                             bool& out_finished, std::vector<PendingFfEnqueue>& out_ff_enqueues);
    void record_llg_cpu_latency(uint64_t latency_ns) noexcept;
    void record_validate_latency(uint64_t latency_ns) noexcept;

    [[nodiscard]] warp_status_t capture_decode_graph(int bucket_rows);
    [[nodiscard]] warp_status_t upload_stage_async(size_t bytes);

    void pack_slot_block_tables(size_t slot_idx, const SequenceKvState& kv_state);
    void fill_all_block_tables_guard();

    [[nodiscard]] std::byte* host_stage_ptr() noexcept { return host_stage_.data(); }
    [[nodiscard]] sampling::SamplingTokenResult* host_results_ptr() noexcept {
        return reinterpret_cast<sampling::SamplingTokenResult*>(host_results_.data());
    }
    [[nodiscard]] uint32_t* host_bitmask_ptr(size_t idx) noexcept {
        return reinterpret_cast<uint32_t*>(host_bitmasks_.data() + (idx * mask_stride_bytes_));
    }
    [[nodiscard]] uint32_t* dev_bitmask_ptr(size_t idx) noexcept {
        return reinterpret_cast<uint32_t*>(d_bitmasks_ + (idx * mask_stride_bytes_));
    }

    std::unique_ptr<PipeAModelBackend> backend_;
    SchedulerConfig config_{};
    const RunnerTraceHooks* trace_hooks_ = nullptr;

    PrefixCache prefix_cache_;
    SchedulerCore core_;

    cudaStream_t stream_ = nullptr;
    bool stream_registered_ = false;
    cudaStream_t mask_copy_stream_ = nullptr;
    bool mask_stream_registered_ = false;
    cudaEvent_t mask_ready_event_ = nullptr;

    int max_bucket_rows_ = 1;
    int max_meta_rows_ = 1;
    int max_swa_blocks_per_seq_ = 0;
    int max_global_blocks_per_seq_ = 0;
    int swa_layer_stride_entries_ = 0;
    int global_layer_stride_entries_ = 0;
    size_t max_bias_entries_ = 0U;

    size_t mask_words_per_slot_ = 0U;
    size_t mask_bytes_per_slot_ = 0U;
    size_t mask_stride_bytes_ = 0U;

    StageLayout stage_layout_{};
    std::byte* d_stage_base_ = nullptr;
    std::byte* d_bitmasks_ = nullptr;
    sampling::SamplingTokenResult* d_sampling_results_ = nullptr;
    void* d_sampling_scratch_ = nullptr;
    size_t d_sampling_scratch_bytes_ = 0U;
    int32_t* d_forced_targets_ = nullptr;
    sampling::ForcedScoreRowOutput* d_forced_outputs_ = nullptr;

    PinnedHostMemory::CudaPinned host_stage_{};
    PinnedHostMemory::CudaPinned host_results_{};
    PinnedHostMemory::CudaPinned host_bitmasks_{};

    std::vector<SlotRuntime> slot_rt_;
    std::unordered_map<uint64_t, LlgSlotController> pending_llg_;
    std::unordered_map<int, cudaGraphExec_t> captured_graphs_;

    std::array<uint64_t, kValidateLatencyCap> validate_ns_ring_{};
    size_t validate_ns_count_ = 0U;
    size_t validate_ns_head_ = 0U;
    uint64_t llg_validate_count_ = 0ULL;
    uint64_t llg_mask_count_ = 0ULL;
    uint64_t llg_reject_count_ = 0ULL;
    uint64_t llg_ff_tokens_total_ = 0ULL;
};

} // namespace warp::scheduler

#endif
