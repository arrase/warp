#pragma once

#include "warp.h"
#include "warp/core/classify_facade.hpp"
#include "warp/core/control_channel.hpp"
#include "warp/core/embed_facade.hpp"
#include "warp/core/eventfd_notifier.hpp"
#include "warp/core/memory_governor.hpp"
#include "warp/core/output_slab_pool.hpp"
#include "warp/core/residency_manager.hpp"
#include "warp/core/spsc_ring.hpp"
#include "warp/core/staging_lease_pool.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_green_ctx.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {
class PinnedHostMemory;
} // namespace warp

namespace warp::core {

class PipelineARuntime;
class PipelineBRuntime;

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
    Embed = 2U,
};

struct ModelLoadOutcome {
    std::unique_ptr<scheduler::PipeAEngineFacade> facade = nullptr;
    std::unique_ptr<ClassifyModelFacade> classify_facade = nullptr;
    std::unique_ptr<EmbedModelFacade> embed_facade = nullptr;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    warp_status_t status = WARP_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept {
        const int count = static_cast<int>(facade != nullptr) +
                          static_cast<int>(classify_facade != nullptr) +
                          static_cast<int>(embed_facade != nullptr);
        return status == WARP_OK && count == 1;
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

using FootprintInspectorFn =
    std::function<Result<ModelFootprintSpec>(const warp_model_config_t& cfg)>;

struct GovernorRuntimeBindings {
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CudaGraphsPoolBudget* graphs_budget = nullptr;
    ScratchArena* scratch_arena = nullptr;
    PinnedHostMemory* pinned_host_memory = nullptr;
    uint64_t cublaslt_allocated_bytes = 0ULL;
    uint64_t cublaslt_reserved_bytes = 0ULL;
};

struct EngineTestHooks {
    ModelLoaderFn model_loader;
    FootprintInspectorFn footprint_inspector;
    std::unique_ptr<StagingBacking> staging_backing;
    ResidencyOps residency_ops{};
    warp_prober_result_t prober_result{};
    std::optional<BudgetSnapshot> base_budget_override;
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CudaGraphsPoolBudget* graphs_budget = nullptr;
    ScratchArena* scratch_arena = nullptr;
    uint32_t max_queue_depth = 0U;
    uint64_t pipe_b_cublaslt_workspace_bytes = 0ULL;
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

struct KvAdmissionGeometry {
    uint32_t swa_layers = 0U;
    uint32_t swa_block_tokens = 0U;
    uint32_t swa_ids_per_logical = 1U;
    uint32_t swa_ring_blocks = 0U;
    uint32_t global_layers = 0U;
    uint32_t global_block_tokens = 0U;
    uint32_t global_ids_per_logical = 1U;
};

struct ModelAdmissionRecord {
    struct KvAtomics {
        std::atomic<uint32_t> swa_layers{0U};
        std::atomic<uint32_t> swa_block_tokens{0U};
        std::atomic<uint32_t> swa_ids_per_logical{1U};
        std::atomic<uint32_t> swa_ring_blocks{0U};
        std::atomic<uint32_t> global_layers{0U};
        std::atomic<uint32_t> global_block_tokens{0U};
        std::atomic<uint32_t> global_ids_per_logical{1U};
    };

    struct MediaAtomics {
        std::atomic<bool> supports_vision{false};
        std::atomic<bool> supports_audio{false};
        std::atomic<uint32_t> vision_side_multiple{0U};
        std::atomic<uint32_t> vision_max_tokens_per_image{0U};
        std::atomic<uint64_t> vision_media_embed_va_bytes{0ULL};
        std::atomic<bool> vision_is_causal{false};
    };

    std::string model_id;
    ModelKind kind = ModelKind::Generate;
    ModelAdmissionSlot slot;

    std::atomic<uint32_t> max_context_tokens{0U};
    std::atomic<uint32_t> max_batch{0U};
    std::atomic<uint32_t> max_chunk_tokens{0U};
    std::atomic<uint32_t> eval_lm_head_micro_batch{0U};
    std::atomic<uint32_t> max_logits_rows{0U};
    std::atomic<int32_t> vocab_size{0};
    std::atomic<uint32_t> hidden_size{0U};
    std::atomic<uint32_t> embedding_dim{0U};

    MediaAtomics media;
    KvAtomics kv;
    std::atomic<uint64_t> last_active_ns{0ULL};

    std::mutex reactivate_mu;
    std::shared_future<warp_status_t> active_reactivation;
    bool reactivation_in_progress = false;

    void store_geometry(const KvAdmissionGeometry& g) noexcept {
        kv.swa_layers.store(g.swa_layers);
        kv.swa_block_tokens.store(g.swa_block_tokens);
        kv.swa_ids_per_logical.store(g.swa_ids_per_logical);
        kv.swa_ring_blocks.store(g.swa_ring_blocks);
        kv.global_layers.store(g.global_layers);
        kv.global_block_tokens.store(g.global_block_tokens);
        kv.global_ids_per_logical.store(g.global_ids_per_logical);
    }
};

struct MoeMemoryUsage {
    uint64_t vram_bytes = 0ULL;
    uint64_t vram_budget_bytes = 0ULL;
    uint32_t hot_experts = 0U;
    uint32_t total_experts = 0U;
};

struct MediaMemoryUsage {
    uint64_t vram_bytes = 0ULL;
    uint64_t pinned_bytes = 0ULL;
    bool present = false;
};

struct HostMemoryUsage {
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t pinned_gdn_snapshot_bytes = 0ULL;
    uint64_t pinned_drafter_bytes = 0ULL;
    uint64_t mlocked_bytes = 0ULL;
    uint64_t parked_bytes = 0ULL;
    uint64_t ple_bytes = 0ULL;
    bool is_mlocked = false;
    bool has_ple = false;
};

struct ModelMemoryUsage {
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_kv_bytes = 0ULL;
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t vram_graphs_bytes = 0ULL;
    uint64_t persistent_scratch_bytes = 0ULL;
    MoeMemoryUsage moe{};
    MediaMemoryUsage vision{};
    MediaMemoryUsage audio{};
    HostMemoryUsage host{};
};

struct ModelSnapshot {
    ModelKind kind = ModelKind::Generate;
    std::string model_id;
    ModelLifecycleState lifecycle_state = ModelLifecycleState::Unloaded;
    warp_residency_t residency = WARP_RESIDENCY_UNLOADED;
    ResolvedModelConfig active_config{};
    scheduler::EngineModelInfo info{};
    uint32_t num_readout_classes = 0U;
    uint32_t embedding_dim = 0U;
    uint32_t max_batch = 0U;
    uint32_t max_context_tokens = 0U;
    uint32_t max_chunk_tokens = 0U;
    uint32_t eval_lm_head_micro_batch = 0U;
    uint32_t max_logits_rows = 0U;
    ModelMemoryUsage mem{};
    std::shared_ptr<ModelAdmissionRecord> admission;
};

struct LoadedModelEntry;
struct PipeBInstallPayload;

struct ModelLoadPayload {
    std::string model_id;
    std::string model_path;
    bool has_model_path = false;
    uint32_t flags = 0U;
    uint32_t max_batch = 0U;
    uint32_t max_context_tokens = 0U;
    uint32_t max_chunk_tokens = 0U;
    uint32_t eval_lm_head_micro_batch = 0U;
    uint32_t target_residency = WARP_TARGET_RESIDENCY_AUTO;
    uint32_t kv_codec = WARP_KV_CODEC_AUTO;
    uint32_t speculative = WARP_SPECULATIVE_AUTO;
    uint32_t priority = WARP_MODEL_PRIORITY_AUTO;
    uint64_t moe_vram_budget_bytes = 0ULL;
    uint32_t vision_mode = WARP_VISION_MODE_AUTO;
    uint32_t audio_mode = static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO);
    uint32_t ple_placement = static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO);
    warp_model_load_result_t result{};
    std::shared_ptr<PipeBInstallPayload> pipe_b_install;
};

struct LoadedModelEntry {
    ModelKind kind = ModelKind::Generate;
    std::string model_id;
    std::unique_ptr<scheduler::PipeAEngineFacade> chat_facade;
    std::unique_ptr<ClassifyModelFacade> classify_facade;
    std::unique_ptr<EmbedModelFacade> embed_facade;
    std::shared_ptr<ModelAdmissionRecord> admission;
    ModelFootprintSpec spec{};
    ResolvedModelConfig active_config{};
    warp_residency_t residency = WARP_RESIDENCY_VRAM_ACTIVE;
    bool parkable = false;
    ModelMemoryUsage mem{};
    uint64_t planned_swa_kv_pages = 0ULL;
    uint64_t planned_global_kv_pages = 0ULL;
    uint64_t planned_moe_pages = 0ULL;
    uint32_t embedding_dim = 0U;
    uint32_t max_batch = 4U;
    uint32_t max_context_tokens = 32768U;
    uint32_t max_chunk_tokens = 512U;
    uint32_t eval_lm_head_micro_batch = 64U;
    uint32_t max_logits_rows = 64U;
};

struct PipeBInstallPayload {
    LoadedModelEntry entry{};
    ModelSnapshot snap{};
    LoadPlanOutcome plan{};
    std::vector<VirtualArena*> parkable_arenas;
    std::vector<UnmapOnlyHook> unmap_only_hooks;
    ResidencyCallbacks callbacks{};
    uint64_t loaded_at_ns = 0ULL;
};

struct RequestTrackEntry {
    std::shared_ptr<ModelAdmissionRecord> admission;
    uint32_t reserved_swa_blocks = 0U;
    uint32_t reserved_global_blocks = 0U;
};

enum class PendingTransitionKind : uint8_t {
    Reconfig = 0U,
    Park = 1U,
    Unload = 2U,
};

struct PendingTransition {
    PendingTransitionKind kind = PendingTransitionKind::Reconfig;
    std::string model_id;
    ModelLifecycleState prev_state = ModelLifecycleState::VramActive;
    ModelLifecycleState draining_state = ModelLifecycleState::DrainingForReconfig;
    ControlCommand cmd{};
};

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

    [[nodiscard]] int event_fd(warp_pipeline_t pipeline = WARP_PIPELINE_A) const noexcept {
        return (pipeline == WARP_PIPELINE_B) ? pipe_b_.eventfd.fd() : pipe_a_.eventfd.fd();
    }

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
    [[nodiscard]] warp_status_t drain_events(warp_pipeline_t pipeline, warp_event_t* out_events,
                                             uint32_t capacity, uint32_t& out_count);
    [[nodiscard]] warp_status_t output_release(uint64_t slab_handle);

    [[nodiscard]] warp_status_t cancel(uint64_t request_id);
    [[nodiscard]] warp_status_t answer_now(uint64_t request_id);

    [[nodiscard]] warp_status_t metrics(warp_engine_metrics_t& out_metrics) const;
    [[nodiscard]] warp_status_t cache_clear(const char* model_id);

    void shutdown() noexcept;

  private:
    friend struct EngineWorker;
    friend struct EngineWorkerB;
    friend struct ModelLifecycleOps;
    friend struct PipeBModelLifecycleOps;
    friend struct PipelineSharedOps;
    friend struct ScopedEncoderOwnerLockA;

    struct PrivateTag {};

    struct SafePointTask {
        std::function<void()> fn;
        std::promise<void> done;
    };

    struct SubmitItem {
        warp_task_kind_t task_kind = WARP_TASK_GENERATE;
        warp_priority_t priority = WARP_PRIORITY_P2;
        uint64_t request_id = 0ULL;
        std::string model_id;
        uint64_t staging_lease_handle = kInvalidHandle;
        std::shared_ptr<std::atomic<uint64_t>> shared_lease;
        bool is_multimodal = false;
        bool needs_top_logprobs = false;
        bool pending_answer_now = false;
        bool counted_in_pipe_b_pending = false;
        scheduler::GenerationRequest gen{};
        scheduler::ForcedScoreRequest score{};
        ClassifyRunInput classify{};
        EmbedRunInput embed{};
        std::vector<EmbedMediaSpan> embed_media_spans;
    };

    struct ActiveRequestState {
        std::string model_id;
        uint64_t staging_lease_handle = kInvalidHandle;
        std::shared_ptr<std::atomic<uint64_t>> shared_lease;
        uint32_t step_index = 0U;
        bool needs_top_logprobs = false;
        bool is_score_forced = false;
        bool is_multimodal = false;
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
    using ModelAdmissionRecord = detail::ModelAdmissionRecord;
    using RequestTrackEntry = detail::RequestTrackEntry;
    using PendingTransition = detail::PendingTransition;
    using PendingTransitionKind = detail::PendingTransitionKind;

    struct EngineCreateParams {
        warp_prober_result_t prober{};
        BudgetSnapshot base_budget{};
        GovernorRuntimeBindings runtime_bindings{};
        uint64_t spsc_capacity = SpscRing::kDefaultCapacity;
        std::unique_ptr<StagingLeasePool> staging_pool;
        OutputSlabPoolConfig slab_cfg{};
        std::unique_ptr<GreenCtxPartition> green_ctx_partition;
        std::unique_ptr<PipelineARuntime> pipe_a_runtime;
        std::unique_ptr<CudaResidencyTransfer> cuda_residency_transfer;
        std::unique_ptr<ModelResidencyManager> residency_manager;
        ModelLoaderFn model_loader;
        FootprintInspectorFn footprint_inspector;
        uint64_t pipe_b_cublaslt_workspace_bytes = 0ULL;
        uint64_t staging_max_pool_bytes = 0ULL;
        bool using_cuda_pinned = false;
        bool allow_synthetic_test_loader_fallback = false;
    };

    struct EngineConfig {
        ModelLoaderFn model_loader;
        FootprintInspectorFn footprint_inspector;
        warp_prober_result_t prober_result{};
        uint64_t pipe_b_cublaslt_workspace_bytes = 0ULL;
        uint64_t staging_max_pool_bytes = 0ULL;
        bool using_cuda_pinned = false;
        bool allow_synthetic_test_loader_fallback = false;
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
        std::deque<PendingTransition> pending_transitions;
        std::vector<float> classify_logits_scratch;
        bool active_score_cancelled = false;
        bool active_classify_cancelled = false;
    };

    struct WorkerBState {
        std::optional<uint64_t> active_embed_request_id;
        std::deque<SubmitItem> pending_submits;
        std::deque<PendingEvent> pending_events;
        std::deque<ControlCommand> deferred_controls;
        std::deque<PendingTransition> pending_transitions;
        std::vector<float> embed_output_scratch;
        bool active_embed_cancelled = false;
    };

    struct SharedState {
        std::unordered_map<uint64_t, RequestTrackEntry> known_requests;
        scheduler::EngineMetrics cached_metrics{};
        VramAccountingSnapshot last_accounting{};
        uint64_t vram_scratch_bytes = 0ULL;
        uint64_t vram_moe_bytes = 0ULL;
        uint64_t pipe_b_vram_weights_bytes = 0ULL;
        std::vector<ModelSnapshot> model_snapshots;
        bool shutting_down = false;
    };

  public:
    WarpEngine(PrivateTag, EngineCreateParams params);

  private:
    [[nodiscard]] static SubmitItem build_submit_item(const warp_request_t& req,
                                                      bool staged_zero_copy);
    [[nodiscard]] static warp_status_t
    validate_submit_against_admission(const warp_request_t& req, const ModelAdmissionRecord& rec,
                                      const std::optional<StagingLeaseView>& lease_view,
                                      SubmitItem& item);
    [[nodiscard]] std::shared_ptr<ModelAdmissionRecord>
    lookup_admission_record(std::string_view model_id) const;
    void sync_governor_live_stats();
    [[nodiscard]] warp_status_t
    reactivate_model_if_parked(const std::shared_ptr<ModelAdmissionRecord>& rec);
    [[nodiscard]] warp_status_t model_load_dry_run(const warp_model_config_t& cfg,
                                                   warp_model_load_result_t* out_result);
    [[nodiscard]] warp_status_t
    commit_submitted_item_locked(const warp_request_t& req, SubmitItem& item,
                                 const std::shared_ptr<ModelAdmissionRecord>& rec,
                                 uint32_t swa_blocks, uint32_t global_blocks);
    [[nodiscard]] std::pair<uint64_t, uint64_t> estimate_pipe_b_runtime_overhead() const noexcept;
    [[nodiscard]] Result<PipelineBRuntime*> ensure_pipe_b_runtime();
    void process_safe_point_requests_from_worker_a() noexcept;

    void notify_pipe_b_yield_waiters() noexcept {
        {
            const std::scoped_lock lk(sync_.pipe_b_yield_mu);
        }
        sync_.pipe_b_yield_cv.notify_all();
    }

    template <typename Fn> auto run_on_worker_a_safepoint(Fn&& fn) -> decltype(fn()) {
        using Ret = decltype(fn());
        bool is_worker_a = false;
        bool alive = false;
        {
            const std::scoped_lock lk(sync_.mu);
            is_worker_a = (std::this_thread::get_id() == sync_.worker_a_thread_id);
            alive = sync_.worker_a_alive.load();
        }
        if (is_worker_a) {
            return fn();
        }
        if (!alive) {
            if constexpr (std::is_void_v<Ret>) {
                return;
            } else {
                return Ret{};
            }
        }

        if constexpr (std::is_void_v<Ret>) {
            auto task = std::make_shared<SafePointTask>();
            task->fn = [&fn] { fn(); };
            std::future<void> fut = task->done.get_future();
            {
                const std::scoped_lock lk(sync_.mu);
                if (!sync_.worker_a_alive.load()) {
                    return;
                }
                sync_.queue.push_back(task);
                sync_.pending.store(true);
            }
            notify_pipe_b_yield_waiters();
            pipe_a_.control_channel.notify_space_available();
            sync_.cv.notify_all();
            fut.get();
        } else {
            std::optional<Ret> result;
            auto task = std::make_shared<SafePointTask>();
            task->fn = [&fn, &result] { result.emplace(fn()); };
            std::future<void> fut = task->done.get_future();
            {
                const std::scoped_lock lk(sync_.mu);
                if (!sync_.worker_a_alive.load()) {
                    return Ret{};
                }
                sync_.queue.push_back(task);
                sync_.pending.store(true);
            }
            notify_pipe_b_yield_waiters();
            pipe_a_.control_channel.notify_space_available();
            sync_.cv.notify_all();
            fut.get();
            return result.has_value() ? std::move(*result) : Ret{};
        }
    }

    struct PipelineChannels {
        SpscRing spsc_ring;
        EventFdNotifier eventfd;
        OutputSlabPool output_slabs;
        ControlChannel<SubmitItem> control_channel;

        PipelineChannels(uint64_t spsc_capacity, const OutputSlabPoolConfig& slab_cfg)
            : spsc_ring(spsc_capacity), output_slabs(slab_cfg) {}
    };

    struct EngineCounters {
        std::atomic<uint64_t> spsc_backpressure_stalls{0ULL};
        std::atomic<uint64_t> refused_capacity_total{0ULL};
    };

    struct PipeBCounters {
        std::atomic<uint32_t> pending{0U};
        std::atomic<uint32_t> active_models{0U};
        std::atomic<uint64_t> pipe_a_preempt_yields{0ULL};
        std::atomic<uint64_t> cublaslt_allocated_bytes{0ULL};
        std::atomic<uint64_t> local_scratch_bytes{0ULL};
        std::atomic<bool> budget_accounted{false};
        std::atomic<uint64_t> embed_requests_total{0ULL};
        std::atomic<uint64_t> embed_items_total{0ULL};
        std::atomic<uint64_t> embed_graph_launches{0ULL};
        std::atomic<uint64_t> embed_eager_launches{0ULL};
        std::atomic<uint64_t> vision_images_total{0ULL};
        std::atomic<uint64_t> vision_encode_time_us{0ULL};
        std::atomic<uint64_t> audio_clips_total{0ULL};
        std::atomic<uint64_t> audio_encode_time_us{0ULL};
        std::atomic<uint64_t> encoder_borrow_count{0ULL};
        std::atomic<uint64_t> encoder_borrow_time_us{0ULL};
    };

    struct RuntimeSubsystems {
        // Reverse-destruction order: residency_manager -> cuda_residency_transfer
        // -> pipe_b_runtime -> pipe_a_runtime -> green_ctx_partition -> governor.
        MemoryGovernorCore governor;
        GovernorRuntimeBindings bindings{};
        std::unique_ptr<GreenCtxPartition> green_ctx_partition;
        std::unique_ptr<PipelineARuntime> pipe_a_runtime;
        std::unique_ptr<PipelineBRuntime> pipe_b_runtime;
        std::unique_ptr<CudaResidencyTransfer> cuda_residency_transfer;
        std::unique_ptr<ModelResidencyManager> residency_manager;

        RuntimeSubsystems(const BudgetSnapshot& base_budget,
                          const GovernorRuntimeBindings& runtime_bindings,
                          std::unique_ptr<GreenCtxPartition> green_ctx,
                          std::unique_ptr<PipelineARuntime> pipe_a,
                          std::unique_ptr<CudaResidencyTransfer> transfer,
                          std::unique_ptr<ModelResidencyManager> residency) noexcept;
        ~RuntimeSubsystems() noexcept;
        RuntimeSubsystems(const RuntimeSubsystems&) = delete;
        RuntimeSubsystems& operator=(const RuntimeSubsystems&) = delete;
        RuntimeSubsystems(RuntimeSubsystems&&) = delete;
        RuntimeSubsystems& operator=(RuntimeSubsystems&&) = delete;
    };

    struct SafePointCoordinator {
        std::mutex encoder_owner_mu;
        std::mutex pipe_b_yield_mu;
        std::condition_variable pipe_b_yield_cv;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::shared_ptr<SafePointTask>> queue;
        std::atomic<bool> pending{false};
        std::atomic<bool> worker_a_alive{false};
        std::thread::id worker_a_thread_id;
    };

    struct WorkerThreads {
        // Reverse-destruction order: b joins/destroys before a.
        std::jthread a;
        std::jthread b;
    };

    // Cache-line aligned (64 B) lock-free/sync primitives first to minimize class padding.
    PipelineChannels pipe_a_;
    PipelineChannels pipe_b_;
    std::unique_ptr<StagingLeasePool> staging_pool_;
    EngineCounters counters_;
    PipeBCounters pipe_b_stats_;

    // Destruction order (reverse): workers_.b -> workers_.a -> models_b_ -> models_
    // -> rt_.residency_manager -> rt_.cuda_residency_transfer -> rt_.pipe_b_runtime
    // -> rt_.pipe_a_runtime -> rt_.green_ctx_partition -> rt_.governor.
    RuntimeSubsystems rt_;
    EngineConfig config_;
    SafePointCoordinator sync_;
    mutable std::mutex accounting_mu_;

    detail::LoadedModelMap models_;
    detail::LoadedModelMap models_b_;
    WorkerState worker_state_;
    WorkerBState worker_b_state_;
    mutable std::shared_mutex admission_dir_mu_;
    std::vector<std::shared_ptr<ModelAdmissionRecord>> admission_dir_;
    mutable std::mutex state_mu_;
    SharedState shared_;
    WorkerThreads workers_;
};

[[nodiscard]] warp_status_t create_test_engine(const warp_engine_options_t* opts,
                                               EngineTestHooks hooks,
                                               warp_engine_t** out_engine) noexcept;

} // namespace warp::core

struct warp_engine_t {
    std::unique_ptr<warp::core::WarpEngine> impl;
};
