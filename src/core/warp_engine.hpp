#pragma once

#include "warp.h"
#include "warp/core/control_channel.hpp"
#include "warp/core/eventfd_notifier.hpp"
#include "warp/core/output_slab_pool.hpp"
#include "warp/core/spsc_ring.hpp"
#include "warp/core/staging_lease_pool.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::core {

void record_last_error(const char* msg) noexcept;
[[nodiscard]] const char* last_error_message() noexcept;

template <typename Fn> [[nodiscard]] warp_status_t ffi_guard(Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (const std::bad_alloc&) {
        record_last_error("out of memory");
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        record_last_error(ex.what());
        return WARP_ERR_INTERNAL;
    } catch (...) {
        record_last_error("unknown internal error");
        return WARP_ERR_INTERNAL;
    }
}

struct GateKnobs {
    scheduler::LlgExecMode llg_exec_mode = scheduler::LlgExecMode::GraphOverlappedMask;
    scheduler::FfTokensMode ff_tokens_mode = scheduler::FfTokensMode::MultiRowDecodeGraph;
    EventFdPolicy eventfd_policy = EventFdPolicy::DekkerCoalesced;
    SchedulerWaitPolicy wait_policy = SchedulerWaitPolicy::Blocking;
    OutputSlabMode output_slab_mode = OutputSlabMode::MultiClass;
};

struct ModelLoadOutcome {
    std::unique_ptr<scheduler::PipeAEngineFacade> facade;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    warp_status_t status = WARP_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK && facade != nullptr; }

    [[nodiscard]] static ModelLoadOutcome failure(warp_status_t err_status, std::string msg) {
        ModelLoadOutcome out{};
        out.status = err_status;
        out.error = std::move(msg);
        return out;
    }
};

using ModelLoaderFn = std::function<ModelLoadOutcome(const warp_model_config_t& cfg,
                                                     const scheduler::SchedulerConfig& sched_cfg,
                                                     const warp_prober_result_t& prober)>;

struct EngineTestHooks {
    ModelLoaderFn model_loader;
    std::unique_ptr<StagingBacking> staging_backing;
    warp_prober_result_t prober_result{};
    uint32_t max_queue_depth = 0U;
    OutputSlabPoolConfig slab_config{};
    bool override_slab_config = false;
};

class WarpEngine {
  public:
    [[nodiscard]] static warp_status_t create(const warp_engine_options_t* opts,
                                              std::unique_ptr<WarpEngine>& out);

    [[nodiscard]] static warp_status_t create_for_test(const warp_engine_options_t* opts,
                                                       EngineTestHooks hooks,
                                                       std::unique_ptr<WarpEngine>& out);

    ~WarpEngine() noexcept;

    WarpEngine(const WarpEngine&) = delete;
    WarpEngine& operator=(const WarpEngine&) = delete;
    WarpEngine(WarpEngine&&) = delete;
    WarpEngine& operator=(WarpEngine&&) = delete;

    [[nodiscard]] int event_fd() const noexcept { return eventfd_.fd(); }

    [[nodiscard]] warp_status_t model_load(const warp_model_config_t& cfg,
                                           warp_model_load_result_t* out_result);
    [[nodiscard]] warp_status_t model_set_residency(std::string_view model_id,
                                                    warp_residency_t target_residency);
    [[nodiscard]] warp_status_t models_query(warp_model_info_t* out_models, uint32_t capacity,
                                             uint32_t& out_count) const;

    [[nodiscard]] warp_status_t staging_acquire(uint64_t size_bytes,
                                                warp_staging_lease_t& out_lease);
    [[nodiscard]] warp_status_t staging_release(uint64_t lease_handle);

    [[nodiscard]] warp_status_t submit(const warp_request_t& req);
    [[nodiscard]] warp_status_t drain_events(warp_event_t* out_events, uint32_t capacity,
                                             uint32_t& out_count);
    [[nodiscard]] warp_status_t output_release(uint64_t slab_handle);

    [[nodiscard]] warp_status_t cancel(uint64_t request_id);
    [[nodiscard]] warp_status_t answer_now(uint64_t request_id);

    [[nodiscard]] warp_status_t metrics(warp_engine_metrics_t& out_metrics) const;
    [[nodiscard]] warp_status_t cache_clear(const char* model_id);

    void shutdown() noexcept;

  private:
    struct PrivateTag {};

    struct SubmitItem {
        warp_task_kind_t task_kind = WARP_TASK_GENERATE;
        uint64_t request_id = 0ULL;
        uint64_t staging_lease_handle = kInvalidHandle;
        bool needs_top_logprobs = false;
        bool pending_answer_now = false;
        scheduler::GenerationRequest gen{};
        scheduler::ForcedScoreRequest score{};
    };

    struct ActiveRequestState {
        uint64_t staging_lease_handle = kInvalidHandle;
        uint32_t step_index = 0U;
        bool needs_top_logprobs = false;
        bool is_score_forced = false;
    };

    struct PendingEvent {
        warp_event_t event{};
        warp_slab_kind_t slab_kind = WARP_SLAB_NONE;
        uint32_t slab_bytes = 0U;
        std::array<warp_top_logprob_t, WARP_MAX_TOP_LOGPROBS> top_logprobs{};
    };

    struct ModelSnapshot {
        std::string model_id;
        warp_residency_t residency = WARP_RESIDENCY_UNLOADED;
        scheduler::EngineModelInfo info{};
        uint32_t max_batch = 0U;
        uint32_t max_context_tokens = 0U;
        uint32_t max_chunk_tokens = 0U;
        uint32_t eval_lm_head_micro_batch = 0U;
        uint32_t max_logits_rows = 0U;
        uint64_t vram_kv_budget_bytes = 0ULL;
        uint64_t pinned_ram_bytes = 0ULL;
    };

    struct ModelLoadPayload {
        std::string model_id;
        std::string model_path;
        uint32_t flags = 0U;
        uint32_t max_batch = 0U;
        uint32_t max_context_tokens = 0U;
        uint32_t max_chunk_tokens = 0U;
        uint32_t eval_lm_head_micro_batch = 0U;
        uint32_t target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
        warp_model_load_result_t result{};
    };

  public:
    WarpEngine(PrivateTag, const warp_prober_result_t& prober, const GateKnobs& knobs,
               uint64_t spsc_capacity, std::unique_ptr<StagingLeasePool> staging_pool,
               OutputSlabPoolConfig slab_cfg, ModelLoaderFn model_loader, uint32_t max_queue_depth,
               bool using_cuda_pinned);

  private:
    static constexpr uint32_t kDefaultMaxQueueDepth = 256U;

    [[nodiscard]] static warp_status_t
    create_impl(const warp_engine_options_t* opts, const warp_prober_result_t& prober,
                std::unique_ptr<StagingBacking> backing, ModelLoaderFn loader,
                uint32_t max_queue_depth, const OutputSlabPoolConfig* slab_override,
                bool using_cuda_pinned, std::unique_ptr<WarpEngine>& out);

    void worker_loop() noexcept;
    void cleanup_on_worker_exit() noexcept;

    void drain_and_handle_controls(bool& stop_requested, bool defer_structural = false);
    void handle_control_command(ControlCommand& cmd, bool& stop_requested);
    void handle_model_load(ControlCommand& cmd);
    void handle_set_residency(ControlCommand& cmd);
    void handle_cache_clear(ControlCommand& cmd);
    void handle_cancel(uint64_t request_id);
    void handle_answer_now(uint64_t request_id);

    void ingest_pending_submits();
    void execute_score_forced(const SubmitItem& item, bool& stop_requested);
    void emit_step_event(const scheduler::StepEvent& step_ev);
    void fail_all_active_generation(warp_status_t err_status);

    [[nodiscard]] bool flush_pending_events();
    [[nodiscard]] bool can_step_generation() noexcept;
    void release_request_resources(uint64_t request_id) noexcept;
    void remove_known_request_id(uint64_t request_id);
    void refresh_cached_metrics();

    // Cache-line aligned (64 B) lock-free/sync primitives first to minimize class padding.
    SpscRing spsc_ring_;
    EventFdNotifier eventfd_;
    OutputSlabPool output_slabs_;
    ControlChannel<SubmitItem> control_channel_;

    std::unique_ptr<StagingLeasePool> staging_pool_;
    std::atomic<uint64_t> spsc_backpressure_stalls_{0ULL};

    // Worker-thread-exclusive 8-byte aligned state.
    std::unique_ptr<scheduler::PipeAEngineFacade> facade_;
    uint64_t loaded_vram_kv_budget_bytes_ = 0ULL;
    uint64_t loaded_pinned_ram_bytes_ = 0ULL;
    std::optional<uint64_t> active_score_request_id_;
    std::thread worker_;

    ModelLoaderFn model_loader_;
    std::string loaded_model_id_;
    mutable std::mutex state_mu_;
    std::unordered_set<uint64_t> known_request_ids_;
    std::unordered_map<uint64_t, ActiveRequestState> active_requests_;
    std::unordered_set<uint64_t> pending_answer_now_;
    std::deque<SubmitItem> pending_submits_;
    std::deque<PendingEvent> pending_events_;
    std::deque<ControlCommand> deferred_controls_;
    scheduler::EngineMetrics cached_metrics_{};
    std::optional<ModelSnapshot> model_snapshot_;
    warp_prober_result_t prober_result_{};

    uint32_t max_queue_depth_ = kDefaultMaxQueueDepth;
    uint32_t loaded_max_batch_ = 4U;
    uint32_t loaded_max_context_tokens_ = 32768U;
    uint32_t loaded_max_chunk_tokens_ = 512U;
    uint32_t loaded_eval_lm_head_micro_batch_ = 64U;

    bool using_cuda_pinned_ = false;
    bool shutting_down_ = false;
    bool active_score_cancelled_ = false;
    bool worker_started_ = false;
    GateKnobs knobs_{};
};

[[nodiscard]] warp_status_t create_test_engine(const warp_engine_options_t* opts,
                                               EngineTestHooks hooks,
                                               warp_engine_t** out_engine) noexcept;

} // namespace warp::core

struct warp_engine_t {
    std::unique_ptr<warp::core::WarpEngine> impl;
};
