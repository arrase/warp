#pragma once

#include "warp.h"
#include "warp/core/classify_facade.hpp"
#include "warp/core/control_channel.hpp"
#include "warp/core/eventfd_notifier.hpp"
#include "warp/core/output_slab_pool.hpp"
#include "warp/core/residency_manager.hpp"
#include "warp/core/spsc_ring.hpp"
#include "warp/core/staging_lease_pool.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <array>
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

class PipelineARuntime;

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

enum class ModelKind : uint8_t {
    Generate = 0U,
    Classify = 1U,
};

struct ModelLoadOutcome {
    std::unique_ptr<scheduler::PipeAEngineFacade> facade;
    std::unique_ptr<ClassifyModelFacade> classify_facade;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    warp_status_t status = WARP_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept {
        return status == WARP_OK && ((facade != nullptr) != (classify_facade != nullptr));
    }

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
    ResidencyOps residency_ops{};
    warp_prober_result_t prober_result{};
    uint32_t max_queue_depth = 0U;
    OutputSlabPoolConfig slab_config{};
    bool override_slab_config = false;
};

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

namespace detail {

struct ModelSnapshot {
    ModelKind kind = ModelKind::Generate;
    std::string model_id;
    warp_residency_t residency = WARP_RESIDENCY_UNLOADED;
    bool residency_transitioning = false;
    scheduler::EngineModelInfo info{};
    uint32_t num_readout_classes = 0U;
    uint32_t max_batch = 0U;
    uint32_t max_context_tokens = 0U;
    uint32_t max_chunk_tokens = 0U;
    uint32_t eval_lm_head_micro_batch = 0U;
    uint32_t max_logits_rows = 0U;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t vram_kv_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t host_mlocked_bytes = 0ULL;
    bool is_mlocked = false;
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

struct LoadedModelEntry {
    ModelKind kind = ModelKind::Generate;
    std::string model_id;
    std::unique_ptr<scheduler::PipeAEngineFacade> chat_facade;
    std::unique_ptr<ClassifyModelFacade> classify_facade;
    warp_residency_t residency = WARP_RESIDENCY_VRAM_ACTIVE;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t host_mlocked_bytes = 0ULL;
    bool is_mlocked = false;
    uint32_t max_batch = 4U;
    uint32_t max_context_tokens = 32768U;
    uint32_t max_chunk_tokens = 512U;
    uint32_t eval_lm_head_micro_batch = 64U;
};

using StringU32Map =
    std::unordered_map<std::string, uint32_t, TransparentStringHash, std::equal_to<>>;
using LoadedModelMap =
    std::unordered_map<std::string, LoadedModelEntry, TransparentStringHash, std::equal_to<>>;

} // namespace detail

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
    friend struct EngineWorker;

    struct PrivateTag {};

    struct SubmitItem {
        warp_task_kind_t task_kind = WARP_TASK_GENERATE;
        warp_priority_t priority = WARP_PRIORITY_P2;
        uint64_t request_id = 0ULL;
        std::string model_id;
        uint64_t staging_lease_handle = kInvalidHandle;
        bool needs_top_logprobs = false;
        bool pending_answer_now = false;
        scheduler::GenerationRequest gen{};
        scheduler::ForcedScoreRequest score{};
        ClassifyRunInput classify{};
    };

    struct ActiveRequestState {
        std::string model_id;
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

    using ModelSnapshot = detail::ModelSnapshot;
    using ModelLoadPayload = detail::ModelLoadPayload;
    using LoadedModelEntry = detail::LoadedModelEntry;

    struct EngineCreateParams {
        warp_prober_result_t prober{};
        uint64_t spsc_capacity = SpscRing::kDefaultCapacity;
        std::unique_ptr<StagingLeasePool> staging_pool;
        OutputSlabPoolConfig slab_cfg{};
        std::unique_ptr<PipelineARuntime> pipe_a_runtime;
        std::unique_ptr<CudaResidencyTransfer> cuda_residency_transfer;
        std::unique_ptr<ModelResidencyManager> residency_manager;
        ModelLoaderFn model_loader;
        uint32_t max_queue_depth = 0U;
        bool using_cuda_pinned = false;
    };

    struct EngineConfig {
        ModelLoaderFn model_loader;
        warp_prober_result_t prober_result{};
        uint32_t max_queue_depth = kDefaultMaxQueueDepth;
        bool using_cuda_pinned = false;
    };

    struct WorkerState {
        std::optional<uint64_t> active_score_request_id;
        std::optional<uint64_t> active_classify_request_id;
        std::unordered_map<uint64_t, ActiveRequestState> active_requests;
        std::unordered_set<uint64_t> pending_answer_now;
        std::deque<SubmitItem> pending_p0_system1;
        std::deque<SubmitItem> pending_submits;
        std::deque<PendingEvent> pending_events;
        std::deque<ControlCommand> deferred_controls;
        std::vector<float> classify_logits_scratch;
        bool active_score_cancelled = false;
        bool active_classify_cancelled = false;
    };

    struct SharedState {
        std::unordered_map<uint64_t, std::string> known_requests;
        detail::StringU32Map in_flight_by_model;
        scheduler::EngineMetrics cached_metrics{};
        std::vector<ModelSnapshot> model_snapshots;
        bool shutting_down = false;
    };

  public:
    WarpEngine(PrivateTag, EngineCreateParams params);

  private:
    static constexpr uint32_t kDefaultMaxQueueDepth = 256U;

    [[nodiscard]] static SubmitItem build_submit_item(const warp_request_t& req,
                                                      bool staged_zero_copy);
    [[nodiscard]] static warp_status_t
    validate_submit_against_snapshot(const warp_request_t& req, const ModelSnapshot& snap,
                                     const std::optional<StagingLeaseView>& lease_view,
                                     SubmitItem& item) noexcept;
    [[nodiscard]] warp_status_t commit_submitted_item_locked(const warp_request_t& req,
                                                             SubmitItem& item);

    // Cache-line aligned (64 B) lock-free/sync primitives first to minimize class padding.
    SpscRing spsc_ring_;
    EventFdNotifier eventfd_;
    OutputSlabPool output_slabs_;
    ControlChannel<SubmitItem> control_channel_;

    std::unique_ptr<StagingLeasePool> staging_pool_;
    std::atomic<uint64_t> spsc_backpressure_stalls_{0ULL};

    // Destruction order (reverse): worker_ -> models_ -> residency_manager_
    // -> cuda_residency_transfer_ -> pipe_a_runtime_.
    std::unique_ptr<PipelineARuntime> pipe_a_runtime_;
    std::unique_ptr<CudaResidencyTransfer> cuda_residency_transfer_;
    std::unique_ptr<ModelResidencyManager> residency_manager_;
    EngineConfig config_;
    detail::LoadedModelMap models_;
    WorkerState worker_state_;
    mutable std::mutex state_mu_;
    SharedState shared_;
    std::jthread worker_;
};

[[nodiscard]] warp_status_t create_test_engine(const warp_engine_options_t* opts,
                                               EngineTestHooks hooks,
                                               warp_engine_t** out_engine) noexcept;

} // namespace warp::core

struct warp_engine_t {
    std::unique_ptr<warp::core::WarpEngine> impl;
};
