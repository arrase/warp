#include "warp_engine.hpp"

#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp/host_memory.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime_api.h>
#include <llguidance.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::core {
namespace {

constexpr uint32_t kDefaultMaxBatch = 4U;
constexpr uint32_t kDefaultMaxContextTokens = 32768U;
constexpr uint32_t kDefaultMaxChunkTokens = 512U;
constexpr uint32_t kDefaultEvalLmHeadMicroBatch = 64U;
constexpr std::chrono::milliseconds kBackpressureWaitTimeout{50};
constexpr std::chrono::milliseconds kIdleWaitTimeout{250};

[[nodiscard]] uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

template <size_t N> void copy_cstr(char (&dst)[N], std::string_view src) noexcept {
    static_assert(N > 0U);
    const size_t n = src.copy(dst, N - 1U);
    dst[n] = '\0';
}

// GPU pinned staging backing over Phase 03's PinnedHostMemory::CudaPinned.
class CudaPinnedStagingBacking final : public StagingBacking {
  public:
    explicit CudaPinnedStagingBacking(uint64_t host_pinned_budget_bytes) noexcept
        : host_pinned_budget_bytes_(host_pinned_budget_bytes) {}

    ~CudaPinnedStagingBacking() noexcept override { release(); }

    CudaPinnedStagingBacking(const CudaPinnedStagingBacking&) = delete;
    CudaPinnedStagingBacking& operator=(const CudaPinnedStagingBacking&) = delete;
    CudaPinnedStagingBacking(CudaPinnedStagingBacking&&) = delete;
    CudaPinnedStagingBacking& operator=(CudaPinnedStagingBacking&&) = delete;

    [[nodiscard]] StagingBackingAllocation allocate(uint64_t size_bytes) noexcept override {
        release();
        if (size_bytes == 0ULL) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_INVALID_ARG,
            };
        }
        try {
            PinnedHostMemory& mgr = PinnedHostMemory::global(host_pinned_budget_bytes_);
            PinnedHostMemory::ReserveOutcome outcome =
                mgr.reserve_unregistered(static_cast<size_t>(size_bytes));
            if (!outcome.ok()) {
                return StagingBackingAllocation{
                    .data = nullptr,
                    .size_bytes = 0ULL,
                    .status = (outcome.status != WARP_OK) ? outcome.status : WARP_ERR_INTERNAL,
                };
            }
            if (const Result<bool> pin_res =
                    outcome.block->pin_with_cuda(HostRegisterMode::Portable);
                !pin_res.ok()) {
                return StagingBackingAllocation{
                    .data = nullptr,
                    .size_bytes = 0ULL,
                    .status = WARP_ERR_CUDA,
                };
            }
            block_.emplace(std::move(*outcome.block));
            return StagingBackingAllocation{
                .data = block_->data(),
                .size_bytes = static_cast<uint64_t>(block_->logical_size()),
                .status = WARP_OK,
            };
        } catch (const std::bad_alloc&) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_OUT_OF_MEMORY,
            };
        } catch (...) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_INTERNAL,
            };
        }
    }

    void release() noexcept override { block_.reset(); }

  private:
    uint64_t host_pinned_budget_bytes_ = 0ULL;
    std::optional<PinnedHostMemory::CudaPinned> block_;
};

[[nodiscard]] ModelLoadOutcome default_model_loader(const warp_model_config_t& cfg,
                                                    const scheduler::SchedulerConfig& sched_cfg,
                                                    const warp_prober_result_t& prober) {
    const std::filesystem::path model_path(cfg.model_path);
    if (std::error_code ec; !std::filesystem::exists(model_path, ec)) {
        return ModelLoadOutcome::failure(WARP_ERR_IO, "model file does not exist");
    }

    Result<WarpFile> opened = WarpFile::open(model_path);
    if (!opened.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_FORMAT, std::move(opened.error));
    }

    const uint32_t arch_id = opened.value->header().arch_id;
    if (!is_valid_warp_arch_id(arch_id)) {
        return ModelLoadOutcome::failure(WARP_ERR_FORMAT, "unknown .warp arch_id");
    }
    if (arch_id != static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED)) {
        return ModelLoadOutcome::failure(WARP_ERR_UNSUPPORTED,
                                         "model architecture is not supported in v0.1");
    }

    models::gemma4_12b::Gemma4_12bOptions opts{};
    opts.warp_path = model_path;
    opts.device_index = prober.device_index;
    opts.force_tied_bf16_lm_head = (cfg.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U;
    opts.scheduler = sched_cfg;
    opts.preprobed_result = &prober;

    const uint64_t pinned_before =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    Result<std::unique_ptr<scheduler::PipeAEngineFacade>> engine_res =
        models::gemma4_12b::create_gemma4_12b_engine(opts);
    if (!engine_res.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_CUDA, std::move(engine_res.error));
    }
    const uint64_t pinned_after =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();

    const uint64_t weights_bytes = (*engine_res.value)->model_info().vram_weights_bytes;
    return ModelLoadOutcome{
        .facade = std::move(*engine_res.value),
        .vram_kv_budget_bytes = sat_sub_u64(prober.vram_budget_for_arenas_bytes, weights_bytes),
        .pinned_ram_bytes = sat_sub_u64(pinned_after, pinned_before),
        .status = WARP_OK,
        .error = {},
    };
}

[[nodiscard]] sampling::ReasoningEffort to_reasoning_effort(uint32_t raw) noexcept {
    using enum sampling::ReasoningEffort;
    switch (raw) {
    case WARP_REASONING_EFFORT_LOW:
        return Low;
    case WARP_REASONING_EFFORT_MEDIUM:
        return Medium;
    case WARP_REASONING_EFFORT_HIGH:
        return High;
    case WARP_REASONING_EFFORT_NONE:
    default:
        return Default;
    }
}

[[nodiscard]] uint64_t compute_staging_pool_bytes(const warp_engine_options_t* opts,
                                                  const warp_prober_result_t& prober) noexcept {
    const uint64_t requested = (opts != nullptr && opts->staging_pool_bytes > 0ULL)
                                   ? opts->staging_pool_bytes
                                   : kDefaultStagingPoolBytes;
    const uint64_t quarter_budget = prober.max_pinned_ram_budget_bytes / 4ULL;
    if (quarter_budget == 0ULL) {
        return requested;
    }
    return std::min(requested, quarter_budget);
}

void free_matcher_if_present(LlgMatcher*& matcher) noexcept {
    if (matcher != nullptr) {
        llg_free_matcher(matcher);
        matcher = nullptr;
    }
}

[[nodiscard]] bool is_structural_control(ControlCommandKind kind) noexcept {
    using enum ControlCommandKind;
    return kind == CacheClear || kind == ModelLoad || kind == SetResidency;
}

void complete_command(const ControlCommand& cmd, warp_status_t status) {
    if (cmd.completion != nullptr) {
        cmd.completion->set_value(status);
    }
}

void cancel_command_completion(const ControlCommand& cmd) noexcept {
    if (cmd.completion != nullptr) {
        try {
            cmd.completion->set_value(WARP_ERR_CANCELLED);
        } catch (const std::future_error& ex) {
            record_last_error(ex.what());
        }
    }
}

[[nodiscard]] warp_event_t make_terminal_event(uint64_t request_id, warp_status_t status,
                                               warp_event_kind_t kind,
                                               warp_finish_reason_t reason) noexcept {
    warp_event_t ev{};
    ev.request_id = request_id;
    ev.timestamp_ns = monotonic_ns();
    ev.token_id = -1;
    ev.status = static_cast<uint32_t>(status);
    ev.flags = WARP_EVENT_FLAG_FINISHED;
    ev.event_kind = static_cast<uint8_t>(kind);
    ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_NONE);
    ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
    ev.finish_reason = static_cast<uint8_t>(reason);
    return ev;
}

[[nodiscard]] bool prompt_is_inside_staging_lease(const warp_request_t& req,
                                                  const StagingLeaseView& lease) noexcept {
    if (lease.data == nullptr || req.prompt_tokens == nullptr || req.prompt_token_count == 0U) {
        return false;
    }
    const uint64_t byte_len = static_cast<uint64_t>(req.prompt_token_count) * sizeof(int32_t);
    const auto base = std::bit_cast<uintptr_t>(lease.data);
    const auto ptr = std::bit_cast<uintptr_t>(req.prompt_tokens);
    if (ptr < base) {
        return false;
    }
    const auto offset = static_cast<uint64_t>(ptr - base);
    if ((offset % alignof(int32_t)) != 0U) {
        return false;
    }
    return offset <= lease.capacity_bytes && byte_len <= (lease.capacity_bytes - offset);
}

void populate_generation_request(const warp_request_t& req, scheduler::GenerationRequest& gen,
                                 bool staged_zero_copy) {
    gen.request_id = req.request_id;
    if (staged_zero_copy) {
        gen.prompt_tokens_view =
            std::span<const int32_t>(req.prompt_tokens, req.prompt_token_count);
    } else {
        gen.prompt_tokens.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_token_count);
    }
    gen.max_new_tokens = static_cast<int32_t>(req.max_new_tokens);
    gen.sampling.temperature = req.temperature;
    gen.sampling.top_k = req.top_k;
    gen.sampling.top_p = (req.top_p == 0.0F) ? 1.0F : req.top_p;
    gen.sampling.min_p = req.min_p;
    gen.sampling.seed = req.seed;
    gen.sampling.top_logprobs = req.top_logprobs;
    if (req.logit_bias_count > 0U) {
        gen.sampling.logit_bias.reserve(req.logit_bias_count);
        for (uint32_t i = 0U; i < req.logit_bias_count; ++i) {
            gen.sampling.logit_bias.push_back(sampling::LogitBiasEntry{
                .token_id = req.logit_biases[i].token_id,
                .bias = req.logit_biases[i].bias,
            });
        }
    }
    gen.reasoning.enable_thinking = (req.flags & WARP_REQ_FLAG_ENABLE_THINKING) != 0U;
    gen.reasoning.reasoning_effort = to_reasoning_effort(req.reasoning_effort);
    gen.reasoning.reasoning_budget_tokens = req.reasoning_budget_tokens;
    gen.reasoning.answer_room = req.answer_room;
    gen.reasoning.soft_stop_tokens = req.soft_stop_tokens;
    gen.reasoning.thinking_loop_tokens = req.thinking_loop_tokens;
    gen.reasoning.prompt_opens_thought = (req.flags & WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT) != 0U;
    gen.grammar_after_thought = (req.flags & WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT) != 0U;
    gen.grammar_lazy_tool_trigger = (req.flags & WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER) != 0U;
}

[[nodiscard]] bool validate_prompt_tokens(std::span<const int32_t> tokens, uint32_t max_context,
                                          int32_t vocab_size) noexcept {
    if (tokens.size() > max_context) {
        return false;
    }
    return std::ranges::all_of(tokens,
                               [vocab_size](int32_t tok) { return tok >= 0 && tok < vocab_size; });
}

[[nodiscard]] bool validate_logit_biases(std::span<const warp_logit_bias_t> biases,
                                         int32_t vocab_size) noexcept {
    return std::ranges::all_of(biases, [vocab_size](const warp_logit_bias_t& lb) {
        return lb.token_id >= 0 && lb.token_id < vocab_size && std::isfinite(lb.bias);
    });
}

struct EngineFactoryConfig {
    const warp_engine_options_t* opts = nullptr;
    warp_prober_result_t prober{};
    std::unique_ptr<StagingBacking> backing;
    ModelLoaderFn loader;
    uint32_t max_queue_depth = 0U;
    std::optional<OutputSlabPoolConfig> slab_override;
    bool using_cuda_pinned = false;
};

struct ActiveScoreGuard {
    std::optional<uint64_t>& req_id_slot;
    bool& cancelled_slot;

    ActiveScoreGuard(std::optional<uint64_t>& req_slot, bool& cancel_slot) noexcept
        : req_id_slot(req_slot), cancelled_slot(cancel_slot) {}
    ~ActiveScoreGuard() noexcept {
        req_id_slot.reset();
        cancelled_slot = false;
    }

    ActiveScoreGuard(const ActiveScoreGuard&) = delete;
    ActiveScoreGuard& operator=(const ActiveScoreGuard&) = delete;
    ActiveScoreGuard(ActiveScoreGuard&&) = delete;
    ActiveScoreGuard& operator=(ActiveScoreGuard&&) = delete;
};

struct ScoreChunkState {
    uint64_t req_id = 0ULL;
    bool& stop_requested;
    bool& emitted_any;
};

} // namespace

// Worker-thread controller owning scheduler loop, control handling, and outbound event flushing.
struct EngineWorker {
    WarpEngine& eng;

    [[nodiscard]] static warp_status_t create_impl(EngineFactoryConfig cfg,
                                                   std::unique_ptr<WarpEngine>& out) {
        out.reset();
        const uint64_t spsc_cap = (cfg.opts != nullptr && cfg.opts->spsc_ring_capacity > 0U)
                                      ? static_cast<uint64_t>(cfg.opts->spsc_ring_capacity)
                                      : SpscRing::kDefaultCapacity;

        const uint64_t pool_bytes = compute_staging_pool_bytes(cfg.opts, cfg.prober);
        auto staging_pool = std::make_unique<StagingLeasePool>(
            StagingPoolConfig{
                .pool_bytes = pool_bytes,
                .max_slots = kDefaultStagingMaxSlots,
                .pool_id = 0U,
            },
            std::move(cfg.backing));
        if (!staging_pool->valid()) {
            return staging_pool->init_status();
        }

        WarpEngine::EngineCreateParams params{
            .prober = cfg.prober,
            .spsc_capacity = spsc_cap,
            .staging_pool = std::move(staging_pool),
            .slab_cfg = cfg.slab_override.value_or(OutputSlabPoolConfig{}),
            .model_loader = std::move(cfg.loader),
            .max_queue_depth = cfg.max_queue_depth,
            .using_cuda_pinned = cfg.using_cuda_pinned,
        };
        auto engine = std::make_unique<WarpEngine>(WarpEngine::PrivateTag{}, std::move(params));
        if (!engine->eventfd_.valid()) {
            return WARP_ERR_IO;
        }

        engine->worker_ =
            std::jthread([raw = engine.get()]() noexcept { EngineWorker{*raw}.run(); });
        out = std::move(engine);
        return WARP_OK;
    }

    void run() noexcept {
        if (eng.config_.using_cuda_pinned) {
            (void)cudaSetDevice(eng.config_.prober_result.device_index);
        }

        bool stop_requested = false;
        while (!stop_requested) {
            try {
                run_iteration(stop_requested);
            } catch (const std::bad_alloc&) {
                report_active_failure_guarded(
                    WARP_ERR_OUT_OF_MEMORY,
                    "out of memory while reporting active generation failure");
            } catch (...) {
                report_active_failure_guarded(
                    WARP_ERR_INTERNAL, "internal error while reporting active generation failure");
            }
        }
        cleanup_on_exit();
    }

    void report_active_failure_guarded(warp_status_t err_status,
                                       const char* fallback_msg) noexcept {
        try {
            fail_all_active_generation(err_status);
            (void)flush_pending_events();
        } catch (...) {
            record_last_error(fallback_msg);
        }
    }

    void run_iteration(bool& stop_requested) {
        // 1. Always drain high-priority control commands first, even under SPSC backpressure.
        drain_and_handle_controls(stop_requested);
        if (stop_requested) {
            return;
        }

        // 2. Try to flush any previously backpressured outbound events.
        (void)flush_pending_events();

        // 3. Ingest inbound submissions into pending_submits / facade.
        ingest_pending_submits();

        // 4. Execute queued forced-score task if present at head of pending_submits.
        if (auto& submits = eng.worker_state_.pending_submits;
            !submits.empty() && submits.front().task_kind == WARP_TASK_SCORE_FORCED) {
            const WarpEngine::SubmitItem score_item = std::move(submits.front());
            submits.pop_front();
            execute_score_forced(score_item, stop_requested);
            refresh_cached_metrics();
            return;
        }

        // 5. Retry any queued answer_now commands for newly admitted requests.
        if (eng.model_.facade != nullptr && !eng.worker_state_.pending_answer_now.empty()) {
            std::erase_if(eng.worker_state_.pending_answer_now, [this](uint64_t req_id) {
                return !eng.worker_state_.active_requests.contains(req_id) ||
                       eng.model_.facade->answer_now(req_id) == WARP_OK;
            });
        }

        // 6. Step generation or sleep on idle / lossless outbound backpressure.
        step_or_wait_generation();
    }

    void step_or_wait_generation() {
        const bool has_active_gen = !eng.worker_state_.active_requests.empty();
        const bool has_pending_out = !eng.worker_state_.pending_events.empty();

        if (!has_active_gen && !has_pending_out && eng.worker_state_.pending_submits.empty()) {
            (void)eng.control_channel_.wait_for_work_or_space(kIdleWaitTimeout,
                                                              /*wake_on_submit=*/true);
            return;
        }

        // Enforce lossless backpressure before stepping generation.
        if (has_pending_out || (has_active_gen && !can_step_generation())) {
            eng.control_channel_.clear_space_pending();
            (void)flush_pending_events();
            if (!eng.worker_state_.pending_events.empty() ||
                (has_active_gen && !can_step_generation())) {
                eng.spsc_backpressure_stalls_.fetch_add(1ULL);
                (void)eng.control_channel_.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                                  /*wake_on_submit=*/false);
                return;
            }
        }

        if (has_active_gen && eng.model_.facade != nullptr) {
            if (const warp_status_t st = eng.model_.facade->step(
                    [this](const scheduler::StepEvent& ev) { emit_step_event(ev); });
                st != WARP_OK) {
                fail_all_active_generation(st);
            }
            refresh_cached_metrics();
            (void)flush_pending_events();
        }
    }

    void cleanup_on_exit() noexcept {
        auto& ws = eng.worker_state_;
        while (!ws.deferred_controls.empty()) {
            const ControlCommand cmd = std::move(ws.deferred_controls.front());
            ws.deferred_controls.pop_front();
            cancel_command_completion(cmd);
        }
        std::vector<ControlCommand> leftover_controls;
        (void)eng.control_channel_.drain_controls(leftover_controls);
        for (const ControlCommand& cmd : leftover_controls) {
            cancel_command_completion(cmd);
        }

        std::vector<WarpEngine::SubmitItem> leftover_submits;
        (void)eng.control_channel_.drain_submits(leftover_submits);
        for (WarpEngine::SubmitItem& item : leftover_submits) {
            release_unadmitted_resources(item);
        }
        for (WarpEngine::SubmitItem& item : ws.pending_submits) {
            release_unadmitted_resources(item);
        }
        ws.pending_submits.clear();

        eng.model_.facade.reset();

        for (const auto& [req_id, state] : ws.active_requests) {
            (void)req_id;
            if (state.staging_lease_handle != kInvalidHandle) {
                (void)eng.staging_pool_->release_from_engine(state.staging_lease_handle);
            }
        }
        ws.active_requests.clear();
        ws.pending_answer_now.clear();
        ws.pending_events.clear();
        ws.active_score_request_id.reset();
        ws.active_score_cancelled = false;
        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshot.reset();
            eng.shared_.known_request_ids.clear();
            eng.shared_.cached_metrics = scheduler::EngineMetrics{};
        }
    }

    void release_unadmitted_resources(WarpEngine::SubmitItem& item) noexcept {
        free_matcher_if_present(item.gen.grammar_matcher);
        if (item.staging_lease_handle != kInvalidHandle) {
            (void)eng.staging_pool_->release_from_engine(item.staging_lease_handle);
        }
    }

    void drain_fresh_submits() {
        std::vector<WarpEngine::SubmitItem> fresh;
        (void)eng.control_channel_.drain_submits(fresh);
        for (WarpEngine::SubmitItem& item : fresh) {
            eng.worker_state_.pending_submits.push_back(std::move(item));
        }
    }

    void drain_and_handle_controls(bool& stop_requested, bool defer_structural = false) {
        auto& deferred = eng.worker_state_.deferred_controls;
        if (!defer_structural) {
            while (!deferred.empty()) {
                const ControlCommand cmd = std::move(deferred.front());
                deferred.pop_front();
                if (stop_requested) {
                    cancel_command_completion(cmd);
                } else {
                    handle_control_command(cmd, stop_requested);
                }
            }
        }

        std::vector<ControlCommand> controls;
        (void)eng.control_channel_.drain_controls(controls);
        for (ControlCommand& cmd : controls) {
            if (stop_requested) {
                cancel_command_completion(cmd);
                continue;
            }
            if (defer_structural && is_structural_control(cmd.kind)) {
                deferred.push_back(std::move(cmd));
                continue;
            }
            handle_control_command(cmd, stop_requested);
        }

        if (stop_requested) {
            while (!deferred.empty()) {
                const ControlCommand cmd = std::move(deferred.front());
                deferred.pop_front();
                cancel_command_completion(cmd);
            }
        }
    }

    void handle_control_command(const ControlCommand& cmd, bool& stop_requested) {
        using enum ControlCommandKind;
        switch (cmd.kind) {
        case Shutdown:
            stop_requested = true;
            return;
        case Cancel:
            handle_cancel(cmd.request_id);
            return;
        case AnswerNow:
            handle_answer_now(cmd.request_id);
            return;
        case CacheClear:
            handle_cache_clear(cmd);
            return;
        case ModelLoad:
            handle_model_load(cmd);
            return;
        case SetResidency:
            handle_set_residency(cmd);
            return;
        }
    }

    void handle_model_load(const ControlCommand& cmd) {
        if (eng.model_.facade != nullptr) {
            complete_command(cmd, WARP_ERR_UNSUPPORTED);
            return;
        }

        auto payload = std::static_pointer_cast<WarpEngine::ModelLoadPayload>(cmd.payload);
        if (payload == nullptr) {
            complete_command(cmd, WARP_ERR_INVALID_ARG);
            return;
        }

        warp_model_config_t cfg{};
        cfg.struct_size = sizeof(warp_model_config_t);
        cfg.flags = payload->flags;
        cfg.model_id = payload->model_id.c_str();
        cfg.model_path = payload->model_path.c_str();
        cfg.max_batch = payload->max_batch;
        cfg.max_context_tokens = payload->max_context_tokens;
        cfg.max_chunk_tokens = payload->max_chunk_tokens;
        cfg.eval_lm_head_micro_batch = payload->eval_lm_head_micro_batch;
        cfg.target_residency = payload->target_residency;

        scheduler::SchedulerConfig sched_cfg{};
        sched_cfg.max_batch = static_cast<int>(payload->max_batch);
        sched_cfg.max_context_tokens = static_cast<int>(payload->max_context_tokens);
        sched_cfg.max_chunk_tokens = static_cast<int>(payload->max_chunk_tokens);
        sched_cfg.eval_lm_head_micro_batch = static_cast<int>(payload->eval_lm_head_micro_batch);
        sched_cfg.enable_prefix_cache =
            (payload->flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
        sched_cfg.enable_cuda_graphs = (payload->flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) == 0U;

        try {
            ModelLoadOutcome outcome =
                eng.config_.model_loader(cfg, sched_cfg, eng.config_.prober_result);
            if (!outcome.ok()) {
                complete_command(cmd,
                                 outcome.status != WARP_OK ? outcome.status : WARP_ERR_INTERNAL);
                return;
            }
            install_loaded_model(*payload, std::move(outcome));
            complete_command(cmd, WARP_OK);
        } catch (const std::bad_alloc&) {
            complete_command(cmd, WARP_ERR_OUT_OF_MEMORY);
        } catch (const std::system_error&) {
            complete_command(cmd, WARP_ERR_INTERNAL);
        }
    }

    void install_loaded_model(WarpEngine::ModelLoadPayload& payload, ModelLoadOutcome outcome) {
        auto& m = eng.model_;
        m.facade = std::move(outcome.facade);
        m.model_id = payload.model_id;
        m.max_batch = payload.max_batch;
        m.max_context_tokens = payload.max_context_tokens;
        m.max_chunk_tokens = payload.max_chunk_tokens;
        m.eval_lm_head_micro_batch = payload.eval_lm_head_micro_batch;
        m.vram_kv_budget_bytes = outcome.vram_kv_budget_bytes;
        m.pinned_ram_bytes = outcome.pinned_ram_bytes;

        const scheduler::EngineModelInfo& info = m.facade->model_info();
        const scheduler::EngineMetrics init_metrics = m.facade->metrics();
        const int facade_max_logits = m.facade->max_logits_rows();
        const uint32_t max_logits_rows =
            (facade_max_logits > 0) ? static_cast<uint32_t>(facade_max_logits)
                                    : std::max({
                                          m.max_batch,
                                          static_cast<uint32_t>(scheduler::kMaxFfDecodeRows),
                                          m.eval_lm_head_micro_batch,
                                      });

        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshot = WarpEngine::ModelSnapshot{
                .model_id = m.model_id,
                .residency = WARP_RESIDENCY_VRAM_ACTIVE,
                .info = info,
                .max_batch = m.max_batch,
                .max_context_tokens = m.max_context_tokens,
                .max_chunk_tokens = m.max_chunk_tokens,
                .eval_lm_head_micro_batch = m.eval_lm_head_micro_batch,
                .max_logits_rows = max_logits_rows,
                .vram_kv_budget_bytes = m.vram_kv_budget_bytes,
                .pinned_ram_bytes = m.pinned_ram_bytes,
            };
            eng.shared_.cached_metrics = init_metrics;
        }

        payload.result = warp_model_load_result_t{
            .struct_size = sizeof(warp_model_load_result_t),
            .residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE),
            .vram_weights_bytes = info.vram_weights_bytes,
            .vram_kv_budget_bytes = m.vram_kv_budget_bytes,
            .pinned_ram_bytes = m.pinned_ram_bytes,
            .max_context_tokens = m.max_context_tokens,
            .max_batch = m.max_batch,
            .feasible = 1U,
            .reserved = 0U,
        };
    }

    void handle_set_residency(const ControlCommand& cmd) {
        warp_status_t status = WARP_OK;
        if (eng.model_.facade == nullptr || eng.model_.model_id != cmd.model_id) {
            status = WARP_ERR_NOT_FOUND;
        } else if (cmd.target_residency == WARP_RESIDENCY_RAM_PARKED) {
            status = WARP_ERR_UNSUPPORTED;
        } else if (cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE) {
            status = WARP_OK;
        } else if (cmd.target_residency == WARP_RESIDENCY_UNLOADED) {
            status = unload_active_model();
        } else {
            status = WARP_ERR_INVALID_ARG;
        }
        complete_command(cmd, status);
    }

    [[nodiscard]] warp_status_t unload_active_model() {
        bool has_in_flight = false;
        {
            const std::scoped_lock lock(eng.state_mu_);
            has_in_flight = !eng.shared_.known_request_ids.empty();
        }
        if (has_in_flight || !eng.worker_state_.active_requests.empty() ||
            !eng.worker_state_.pending_submits.empty()) {
            return WARP_ERR_BUSY;
        }
        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshot.reset();
            eng.shared_.cached_metrics = scheduler::EngineMetrics{};
        }
        eng.model_.facade.reset();
        eng.worker_state_.pending_answer_now.clear();
        eng.model_.model_id.clear();
        eng.model_.vram_kv_budget_bytes = 0ULL;
        eng.model_.pinned_ram_bytes = 0ULL;
        return WARP_OK;
    }

    void handle_cache_clear(const ControlCommand& cmd) {
        warp_status_t status = WARP_OK;
        if (cmd.model_id.empty()) {
            if (eng.model_.facade != nullptr) {
                status = eng.model_.facade->clear_cache();
                refresh_cached_metrics();
            }
        } else if (eng.model_.facade == nullptr || eng.model_.model_id != cmd.model_id) {
            status = WARP_ERR_NOT_FOUND;
        } else {
            status = eng.model_.facade->clear_cache();
            refresh_cached_metrics();
        }
        complete_command(cmd, status);
    }

    void handle_cancel(uint64_t request_id) {
        auto& ws = eng.worker_state_;
        if (ws.active_score_request_id.has_value() && *ws.active_score_request_id == request_id) {
            ws.active_score_cancelled = true;
            return;
        }

        // Drain any not-yet-ingested submits first so cancel matches immediately queued requests.
        drain_fresh_submits();

        for (auto it = ws.pending_submits.begin(); it != ws.pending_submits.end(); ++it) {
            if (it->request_id == request_id) {
                release_unadmitted_resources(*it);
                ws.pending_submits.erase(it);
                ws.pending_answer_now.erase(request_id);
                remove_known_request_id(request_id);
                ws.pending_events.push_back(WarpEngine::PendingEvent{
                    .event = make_terminal_event(request_id, WARP_ERR_CANCELLED,
                                                 WARP_EVENT_COMPLETE, WARP_FINISH_CANCELLED),
                });
                (void)flush_pending_events();
                return;
            }
        }

        if (const auto active_it = ws.active_requests.find(request_id);
            active_it != ws.active_requests.end()) {
            if (eng.model_.facade != nullptr && !active_it->second.is_score_forced) {
                (void)eng.model_.facade->cancel(request_id);
            }
            release_request_resources(request_id);
            ws.pending_answer_now.erase(request_id);
            remove_known_request_id(request_id);
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(request_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                             WARP_FINISH_CANCELLED),
            });
            refresh_cached_metrics();
            (void)flush_pending_events();
        }
    }

    void handle_answer_now(uint64_t request_id) {
        drain_fresh_submits();
        auto& ws = eng.worker_state_;
        for (WarpEngine::SubmitItem& item : ws.pending_submits) {
            if (item.request_id == request_id) {
                item.pending_answer_now = true;
                return;
            }
        }
        if (eng.model_.facade != nullptr && ws.active_requests.contains(request_id) &&
            eng.model_.facade->answer_now(request_id) != WARP_OK) {
            ws.pending_answer_now.insert(request_id);
        }
    }

    void finish_unadmitted_submit(WarpEngine::SubmitItem& item, warp_status_t status,
                                  warp_event_kind_t kind, warp_finish_reason_t reason) {
        release_unadmitted_resources(item);
        remove_known_request_id(item.request_id);
        eng.worker_state_.pending_events.push_back(WarpEngine::PendingEvent{
            .event = make_terminal_event(item.request_id, status, kind, reason),
        });
    }

    void ingest_pending_submits() {
        drain_fresh_submits();
        auto& ws = eng.worker_state_;

        while (!ws.pending_submits.empty()) {
            WarpEngine::SubmitItem& front = ws.pending_submits.front();
            if (front.task_kind == WARP_TASK_SCORE_FORCED) {
                // Forced-score items execute directly in the main loop.
                return;
            }

            WarpEngine::SubmitItem item = std::move(front);
            ws.pending_submits.pop_front();

            if (eng.model_.facade == nullptr) {
                finish_unadmitted_submit(item, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                         WARP_FINISH_ERROR);
                continue;
            }
            if (item.gen.max_new_tokens == 0) {
                finish_unadmitted_submit(item, WARP_OK, WARP_EVENT_COMPLETE, WARP_FINISH_LENGTH);
                continue;
            }
            if (const warp_status_t st = eng.model_.facade->submit(item.gen); st != WARP_OK) {
                finish_unadmitted_submit(item, st, WARP_EVENT_ERROR, WARP_FINISH_ERROR);
                continue;
            }

            // Ownership of item.gen.grammar_matcher transferred into facade.
            item.gen.grammar_matcher = nullptr;
            ws.active_requests.try_emplace(item.request_id,
                                           WarpEngine::ActiveRequestState{
                                               .staging_lease_handle = item.staging_lease_handle,
                                               .step_index = 0U,
                                               .needs_top_logprobs = item.needs_top_logprobs,
                                               .is_score_forced = false,
                                           });
            if (item.pending_answer_now || ws.pending_answer_now.contains(item.request_id)) {
                if (eng.model_.facade->answer_now(item.request_id) == WARP_OK) {
                    ws.pending_answer_now.erase(item.request_id);
                } else {
                    ws.pending_answer_now.insert(item.request_id);
                }
            }
        }
    }

    [[nodiscard]] warp_status_t wait_for_score_chunk_space(uint32_t bytes, bool& stop_requested) {
        const auto has_space = [this, bytes]() noexcept {
            return eng.worker_state_.pending_events.empty() &&
                   eng.spsc_ring_.free_space_producer(1ULL) >= 1ULL &&
                   eng.output_slabs_.has_available(bytes);
        };
        while (true) {
            drain_and_handle_controls(stop_requested, /*defer_structural=*/true);
            if (stop_requested || eng.worker_state_.active_score_cancelled) {
                return WARP_ERR_CANCELLED;
            }
            (void)flush_pending_events();
            if (has_space()) {
                return WARP_OK;
            }
            eng.control_channel_.clear_space_pending();
            (void)flush_pending_events();
            if (has_space()) {
                return WARP_OK;
            }
            eng.spsc_backpressure_stalls_.fetch_add(1ULL);
            (void)eng.control_channel_.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                              /*wake_on_submit=*/false);
        }
    }

    [[nodiscard]] warp_status_t handle_score_chunk(ScoreChunkState& state, uint32_t chunk_offset,
                                                   std::span<const warp_score_entry_t> entries,
                                                   uint32_t prefix_hit_tokens, bool is_final) {
        if (entries.empty()) {
            return WARP_OK;
        }
        const auto bytes = static_cast<uint32_t>(entries.size() * sizeof(warp_score_entry_t));
        if (bytes > kOutputSlabMaxBytes) {
            return WARP_ERR_INTERNAL;
        }
        if (const warp_status_t wait_st = wait_for_score_chunk_space(bytes, state.stop_requested);
            wait_st != WARP_OK) {
            return wait_st;
        }

        const OutputSlabLease slab = eng.output_slabs_.acquire(bytes, WARP_SLAB_SCORE_CHUNK);
        if (!slab.valid()) {
            return WARP_ERR_INTERNAL;
        }
        std::memcpy(slab.data, entries.data(), bytes);

        warp_event_t ev{};
        ev.request_id = state.req_id;
        ev.output_slab_handle = slab.handle;
        ev.output_slab_data = slab.data;
        ev.timestamp_ns = monotonic_ns();
        ev.token_id = -1;
        ev.logprob = 0.0F;
        ev.step_index = chunk_offset;
        ev.output_slab_bytes = bytes;
        ev.status = static_cast<uint32_t>(WARP_OK);
        ev.aux_u32 = prefix_hit_tokens;
        ev.flags = is_final ? WARP_EVENT_FLAG_FINISHED : WARP_EVENT_FLAG_NONE;
        ev.top_logprobs_count = static_cast<uint16_t>(entries.size());
        ev.event_kind = static_cast<uint8_t>(WARP_EVENT_SCORE_CHUNK);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_SCORE_CHUNK);
        ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
        ev.finish_reason = static_cast<uint8_t>(is_final ? WARP_FINISH_STOP : WARP_FINISH_NONE);

        (void)eng.spsc_ring_.try_push(ev);
        eng.eventfd_.notify_after_push();
        state.emitted_any = true;
        return WARP_OK;
    }

    void execute_score_forced(const WarpEngine::SubmitItem& item, bool& stop_requested) {
        const uint64_t req_id = item.request_id;
        const uint64_t lease_handle = item.staging_lease_handle;
        auto& ws = eng.worker_state_;

        if (eng.model_.facade == nullptr) {
            if (lease_handle != kInvalidHandle) {
                (void)eng.staging_pool_->release_from_engine(lease_handle);
            }
            remove_known_request_id(req_id);
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            return;
        }

        ws.active_score_request_id = req_id;
        ws.active_score_cancelled = false;
        const ActiveScoreGuard score_guard(ws.active_score_request_id, ws.active_score_cancelled);
        bool emitted_any = false;
        ScoreChunkState chunk_state{
            .req_id = req_id,
            .stop_requested = stop_requested,
            .emitted_any = emitted_any,
        };
        const auto on_chunk = [this, &chunk_state](uint32_t chunk_offset,
                                                   std::span<const warp_score_entry_t> entries,
                                                   uint32_t prefix_hit_tokens, bool is_final) {
            return handle_score_chunk(chunk_state, chunk_offset, entries, prefix_hit_tokens,
                                      is_final);
        };

        const warp_status_t st = eng.model_.facade->score_forced_chunks(item.score, on_chunk);

        const bool was_cancelled = ws.active_score_cancelled;
        ws.active_score_request_id.reset();
        ws.active_score_cancelled = false;

        if (lease_handle != kInvalidHandle) {
            (void)eng.staging_pool_->release_from_engine(lease_handle);
        }
        remove_known_request_id(req_id);

        if (stop_requested) {
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        if (was_cancelled || st == WARP_ERR_CANCELLED) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                             WARP_FINISH_CANCELLED),
            });
        } else if (st != WARP_OK) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, st, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
        } else if (!emitted_any) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event =
                    make_terminal_event(req_id, WARP_OK, WARP_EVENT_COMPLETE, WARP_FINISH_STOP),
            });
        }
        (void)flush_pending_events();
        drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
    }

    void emit_step_event(const scheduler::StepEvent& step_ev) {
        auto& ws = eng.worker_state_;
        uint32_t step_idx = 0U;
        if (const auto it = ws.active_requests.find(step_ev.request_id);
            it != ws.active_requests.end()) {
            step_idx = it->second.step_index++;
        }

        WarpEngine::PendingEvent pe{};
        warp_event_t& ev = pe.event;
        ev.request_id = step_ev.request_id;
        ev.output_slab_handle = kInvalidHandle;
        ev.output_slab_data = nullptr;
        ev.timestamp_ns = monotonic_ns();
        ev.token_id = step_ev.token_id;
        ev.logprob = step_ev.logprob;
        ev.step_index = step_idx;
        ev.output_slab_bytes = 0U;
        ev.status = static_cast<uint32_t>(step_ev.status);
        ev.aux_u32 = 0U;

        uint16_t flags = WARP_EVENT_FLAG_NONE;
        if (step_ev.is_finished) {
            flags |= WARP_EVENT_FLAG_FINISHED;
        }
        if (step_ev.is_forced) {
            flags |= WARP_EVENT_FLAG_FORCED;
        }
        if (step_ev.grammar_mutated) {
            flags |= WARP_EVENT_FLAG_GRAMMAR_MUTATED;
        }
        ev.flags = flags;

        const uint32_t top_n = std::min<uint32_t>(step_ev.top_count, WARP_MAX_TOP_LOGPROBS);
        ev.top_logprobs_count = static_cast<uint16_t>(top_n);
        warp_event_kind_t event_kind = WARP_EVENT_TOKEN;
        if (step_ev.status != WARP_OK) {
            event_kind = WARP_EVENT_ERROR;
        } else if (step_ev.token_id < 0 && step_ev.is_finished) {
            event_kind = WARP_EVENT_COMPLETE;
        }
        ev.event_kind = static_cast<uint8_t>(event_kind);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_NONE);
        ev.reasoning_phase = static_cast<uint8_t>(step_ev.phase);

        warp_finish_reason_t reason = step_ev.finish_reason;
        if (step_ev.is_finished && reason == WARP_FINISH_NONE) {
            reason = (step_ev.status != WARP_OK) ? WARP_FINISH_ERROR : WARP_FINISH_STOP;
        }
        ev.finish_reason = static_cast<uint8_t>(reason);

        if (top_n > 0U) {
            pe.slab_kind = WARP_SLAB_TOP_LOGPROBS;
            pe.slab_bytes = top_n * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
            for (uint32_t i = 0U; i < top_n; ++i) {
                pe.top_logprobs[i] = warp_top_logprob_t{
                    .token_id = step_ev.top_logprobs[i].token_id,
                    .logprob = step_ev.top_logprobs[i].logprob,
                };
            }
        }

        ws.pending_events.push_back(pe);

        if (step_ev.is_finished) {
            release_request_resources(step_ev.request_id);
            ws.pending_answer_now.erase(step_ev.request_id);
            remove_known_request_id(step_ev.request_id);
        }
    }

    void fail_all_active_generation(warp_status_t err_status) {
        auto& ws = eng.worker_state_;
        std::vector<uint64_t> ids;
        ids.reserve(ws.active_requests.size());
        for (const auto& [req_id, state] : ws.active_requests) {
            if (!state.is_score_forced) {
                ids.push_back(req_id);
            }
        }
        for (const uint64_t req_id : ids) {
            if (eng.model_.facade != nullptr) {
                (void)eng.model_.facade->cancel(req_id);
            }
            release_request_resources(req_id);
            ws.pending_answer_now.erase(req_id);
            remove_known_request_id(req_id);
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event =
                    make_terminal_event(req_id, err_status, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
        }
    }

    [[nodiscard]] bool try_flush_front_event() noexcept {
        if (eng.spsc_ring_.free_space_producer(1ULL) == 0ULL) {
            return false;
        }
        auto& queue = eng.worker_state_.pending_events;
        WarpEngine::PendingEvent& front = queue.front();
        if (front.slab_bytes > 0U) {
            if (!eng.output_slabs_.has_available(front.slab_bytes)) {
                return false;
            }
            const OutputSlabLease slab =
                eng.output_slabs_.acquire(front.slab_bytes, front.slab_kind);
            if (!slab.valid()) {
                return false;
            }
            std::memcpy(slab.data, front.top_logprobs.data(), front.slab_bytes);
            front.event.output_slab_handle = slab.handle;
            front.event.output_slab_data = slab.data;
            front.event.output_slab_bytes = front.slab_bytes;
            front.event.output_slab_kind = static_cast<uint8_t>(front.slab_kind);
        }

        (void)eng.spsc_ring_.try_push(front.event);
        queue.pop_front();
        return true;
    }

    [[nodiscard]] bool flush_pending_events() noexcept {
        bool pushed_any = false;
        const auto& queue = eng.worker_state_.pending_events;
        while (!queue.empty() && try_flush_front_event()) {
            pushed_any = true;
        }
        if (pushed_any) {
            eng.eventfd_.notify_after_push();
        }
        return queue.empty();
    }

    [[nodiscard]] bool can_step_generation() noexcept {
        const uint64_t ring_cap = eng.spsc_ring_.capacity();
        const uint64_t cancel_headroom =
            std::min<uint64_t>(static_cast<uint64_t>(eng.model_.max_batch) + 4ULL,
                               std::max<uint64_t>(1ULL, ring_cap / 4ULL));
        const uint64_t active_batch =
            std::max<uint64_t>(1ULL, std::min<uint64_t>(eng.worker_state_.active_requests.size(),
                                                        eng.model_.max_batch));
        if (const uint64_t needed = std::min<uint64_t>(ring_cap, active_batch + cancel_headroom);
            eng.spsc_ring_.free_space_producer(needed) < needed) {
            return false;
        }

        for (const auto& [req_id, state] : eng.worker_state_.active_requests) {
            (void)req_id;
            if (!state.needs_top_logprobs) {
                continue;
            }
            if (constexpr uint32_t kMaxTopBytes =
                    WARP_MAX_TOP_LOGPROBS * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
                !eng.output_slabs_.has_available(kMaxTopBytes)) {
                return false;
            }
            break;
        }
        return true;
    }

    void release_request_resources(uint64_t request_id) noexcept {
        auto& active = eng.worker_state_.active_requests;
        if (const auto it = active.find(request_id); it != active.end()) {
            if (it->second.staging_lease_handle != kInvalidHandle) {
                (void)eng.staging_pool_->release_from_engine(it->second.staging_lease_handle);
            }
            active.erase(it);
        }
    }

    void remove_known_request_id(uint64_t request_id) {
        const std::scoped_lock lock(eng.state_mu_);
        eng.shared_.known_request_ids.erase(request_id);
    }

    void refresh_cached_metrics() {
        if (eng.model_.facade == nullptr) {
            return;
        }
        const scheduler::EngineMetrics fresh = eng.model_.facade->metrics();
        const std::scoped_lock lock(eng.state_mu_);
        eng.shared_.cached_metrics = fresh;
    }
};

WarpEngine::WarpEngine(PrivateTag, EngineCreateParams params)
    : spsc_ring_(params.spsc_capacity), output_slabs_(params.slab_cfg),
      staging_pool_(std::move(params.staging_pool)),
      config_(EngineConfig{
          .model_loader = std::move(params.model_loader),
          .prober_result = params.prober,
          .max_queue_depth =
              (params.max_queue_depth > 0U) ? params.max_queue_depth : kDefaultMaxQueueDepth,
          .using_cuda_pinned = params.using_cuda_pinned,
      }) {}

WarpEngine::~WarpEngine() noexcept {
    shutdown();
}

warp_status_t WarpEngine::create(const warp_engine_options_t* opts,
                                 std::unique_ptr<WarpEngine>& out) {
    warp_prober_result_t prober{};
    if (opts != nullptr && opts->preprobed_result != nullptr) {
        prober = *opts->preprobed_result;
    } else {
        warp_prober_options_t probe_opts{};
        probe_opts.struct_size = sizeof(warp_prober_options_t);
        probe_opts.device_index = (opts != nullptr) ? opts->device_index : 0;
        probe_opts.desktop_reserve_bytes = (opts != nullptr) ? opts->desktop_reserve_bytes : 0ULL;
        probe_opts.flags = WARP_PROBER_FLAG_NONE;
        probe_opts.reserved = 0U;
        prober.struct_size = sizeof(warp_prober_result_t);
        if (const warp_status_t st = warp_prober_run(&probe_opts, &prober); st != WARP_OK) {
            return st;
        }
    }

    if (cudaSetDevice(prober.device_index) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    return EngineWorker::create_impl(
        EngineFactoryConfig{
            .opts = opts,
            .prober = prober,
            .backing =
                std::make_unique<CudaPinnedStagingBacking>(prober.max_pinned_ram_budget_bytes),
            .loader = default_model_loader,
            .max_queue_depth = kDefaultMaxQueueDepth,
            .slab_override = std::nullopt,
            .using_cuda_pinned = true,
        },
        out);
}

warp_status_t WarpEngine::create_for_test(const warp_engine_options_t* opts, EngineTestHooks hooks,
                                          std::unique_ptr<WarpEngine>& out) {
    warp_prober_result_t prober = hooks.prober_result;
    if (opts != nullptr && opts->preprobed_result != nullptr) {
        prober = *opts->preprobed_result;
    }
    if (prober.struct_size == 0U) {
        prober.struct_size = sizeof(warp_prober_result_t);
    }
    if (prober.max_pinned_ram_budget_bytes == 0ULL) {
        prober.max_pinned_ram_budget_bytes = 256ULL * kMiB;
    }

    std::unique_ptr<StagingBacking> backing = std::move(hooks.staging_backing);
    if (backing == nullptr) {
        backing = std::make_unique<HostStagingBacking>(prober.max_pinned_ram_budget_bytes);
    }

    ModelLoaderFn loader = std::move(hooks.model_loader);
    if (!loader) {
        loader = [](const warp_model_config_t&, const scheduler::SchedulerConfig&,
                    const warp_prober_result_t&) {
            return ModelLoadOutcome::failure(WARP_ERR_UNSUPPORTED, "no test loader");
        };
    }

    return EngineWorker::create_impl(
        EngineFactoryConfig{
            .opts = opts,
            .prober = prober,
            .backing = std::move(backing),
            .loader = std::move(loader),
            .max_queue_depth = hooks.max_queue_depth,
            .slab_override =
                hooks.override_slab_config ? std::optional(hooks.slab_config) : std::nullopt,
            .using_cuda_pinned = false,
        },
        out);
}

void WarpEngine::shutdown() noexcept {
    bool already_shutting_down = false;
    {
        const std::scoped_lock lock(state_mu_);
        already_shutting_down = std::exchange(shared_.shutting_down, true);
    }
    if (!already_shutting_down) {
        control_channel_.request_shutdown();
        eventfd_.force_wake();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
}

warp_status_t WarpEngine::model_load(const warp_model_config_t& cfg,
                                     warp_model_load_result_t* out_result) {
    auto payload = std::make_shared<ModelLoadPayload>();
    payload->model_id = cfg.model_id;
    payload->model_path = cfg.model_path;
    payload->flags = cfg.flags;
    payload->max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : kDefaultMaxBatch;
    payload->max_context_tokens =
        (cfg.max_context_tokens > 0U) ? cfg.max_context_tokens : kDefaultMaxContextTokens;
    payload->max_chunk_tokens =
        (cfg.max_chunk_tokens > 0U) ? cfg.max_chunk_tokens : kDefaultMaxChunkTokens;
    payload->eval_lm_head_micro_batch = (cfg.eval_lm_head_micro_batch > 0U)
                                            ? cfg.eval_lm_head_micro_batch
                                            : kDefaultEvalLmHeadMicroBatch;
    payload->target_residency = (cfg.target_residency == WARP_RESIDENCY_UNLOADED)
                                    ? static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE)
                                    : cfg.target_residency;

    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd{};
    cmd.kind = ControlCommandKind::ModelLoad;
    cmd.model_id = payload->model_id;
    cmd.model_path = payload->model_path;
    cmd.target_residency = static_cast<warp_residency_t>(payload->target_residency);
    cmd.payload = payload;
    cmd.completion = std::move(promise);

    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        control_channel_.push_control(std::move(cmd));
    }

    const warp_status_t st = future.get();
    if (st == WARP_OK && out_result != nullptr) {
        *out_result = payload->result;
    }
    return st;
}

warp_status_t WarpEngine::model_set_residency(std::string_view model_id,
                                              warp_residency_t target_residency) {
    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd{};
    cmd.kind = ControlCommandKind::SetResidency;
    cmd.model_id = std::string(model_id);
    cmd.target_residency = target_residency;
    cmd.completion = std::move(promise);

    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        control_channel_.push_control(std::move(cmd));
    }

    return future.get();
}

warp_status_t WarpEngine::models_query(warp_model_info_t* out_models, uint32_t capacity,
                                       uint32_t& out_count) const {
    const std::scoped_lock lock(state_mu_);
    if (!shared_.model_snapshot.has_value()) {
        out_count = 0U;
        return WARP_OK;
    }
    if (capacity == 0U) {
        out_count = 1U;
        return WARP_OK;
    }

    const ModelSnapshot& snap = *shared_.model_snapshot;
    warp_model_info_t& dst = out_models[0];
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = sizeof(warp_model_info_t);
    dst.residency = static_cast<uint32_t>(snap.residency);
    copy_cstr(dst.model_id, snap.model_id);
    dst.vocab_size = static_cast<uint32_t>(std::max(0, snap.info.vocab_size));
    dst.hidden_size = static_cast<uint32_t>(std::max(0, snap.info.hidden_size));
    dst.num_layers = static_cast<uint32_t>(std::max(0, snap.info.num_layers));
    dst.max_context_tokens = snap.max_context_tokens;
    dst.max_batch = snap.max_batch;
    dst.max_chunk_tokens = snap.max_chunk_tokens;
    dst.uses_mxfp8_lm_head = snap.info.uses_mxfp8_lm_head ? 1U : 0U;
    dst.in_flight_requests = static_cast<uint32_t>(shared_.known_request_ids.size());
    dst.vram_weights_bytes = snap.info.vram_weights_bytes;
    dst.vram_kv_bytes = shared_.cached_metrics.vram_kv_bytes;
    dst.pinned_ram_bytes = snap.pinned_ram_bytes;
    dst.active_weight_bytes_per_token = snap.info.active_weight_bytes_per_token;
    dst.kv_bytes_per_token_per_seq = snap.info.kv_bytes_per_token_per_seq;
    dst.swa_active_kv_bytes_per_seq = snap.info.swa_active_kv_bytes_per_seq;

    out_count = 1U;
    return WARP_OK;
}

warp_status_t WarpEngine::staging_acquire(uint64_t size_bytes, warp_staging_lease_t& out_lease) {
    return staging_pool_->acquire(size_bytes, out_lease);
}

warp_status_t WarpEngine::staging_release(uint64_t lease_handle) {
    return staging_pool_->release_from_host(lease_handle);
}

WarpEngine::SubmitItem WarpEngine::build_submit_item(const warp_request_t& req,
                                                     bool staged_zero_copy) {
    SubmitItem item{};
    item.task_kind = static_cast<warp_task_kind_t>(req.task_kind);
    item.request_id = req.request_id;
    item.staging_lease_handle = req.staging_lease_handle;
    item.needs_top_logprobs = (req.top_logprobs > 0U);
    if (item.task_kind == WARP_TASK_GENERATE) {
        populate_generation_request(req, item.gen, staged_zero_copy);
    } else {
        item.score.token_ids.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_token_count);
        item.score.use_prefix_cache = (req.flags & WARP_REQ_FLAG_USE_PREFIX_CACHE) != 0U;
        item.score.capture_full_logits = false;
    }
    return item;
}

warp_status_t WarpEngine::validate_submit_against_snapshot(const warp_request_t& req,
                                                           const ModelSnapshot& snap,
                                                           SubmitItem& item) noexcept {
    if (!validate_prompt_tokens(std::span<const int32_t>(req.prompt_tokens, req.prompt_token_count),
                                snap.max_context_tokens, snap.info.vocab_size)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (item.task_kind == WARP_TASK_GENERATE) {
        if (req.logit_bias_count > 0U &&
            !validate_logit_biases(
                std::span<const warp_logit_bias_t>(req.logit_biases, req.logit_bias_count),
                snap.info.vocab_size)) {
            return WARP_ERR_INVALID_ARG;
        }
        return WARP_OK;
    }

    const uint32_t chunk_sz =
        (req.score_chunk_size > 0U) ? req.score_chunk_size : snap.max_chunk_tokens;
    const uint32_t micro_b = (req.score_lm_head_micro_batch > 0U) ? req.score_lm_head_micro_batch
                                                                  : snap.eval_lm_head_micro_batch;
    if (chunk_sz > snap.max_chunk_tokens || micro_b == 0U || micro_b > snap.max_logits_rows) {
        return WARP_ERR_INVALID_ARG;
    }
    item.score.chunk_size = static_cast<int>(chunk_sz);
    item.score.lm_head_micro_batch = static_cast<int>(micro_b);
    return WARP_OK;
}

warp_status_t WarpEngine::submit(const warp_request_t& req) {
    // Validate staging lease handle read-only before allocating or transferring ownership.
    std::optional<StagingLeaseView> lease_view;
    if (req.staging_lease_handle != kInvalidHandle) {
        lease_view = staging_pool_->lookup_leased(req.staging_lease_handle);
        if (!lease_view.has_value()) {
            return WARP_ERR_INVALID_HANDLE;
        }
    }

    const bool staged_zero_copy =
        lease_view.has_value() && prompt_is_inside_staging_lease(req, *lease_view);

    // Build SubmitItem before touching ownership state so std::bad_alloc leaves caller intact.
    SubmitItem item = build_submit_item(req, staged_zero_copy);

    const std::scoped_lock lock(state_mu_);
    if (shared_.shutting_down) {
        return WARP_ERR_CANCELLED;
    }
    if (!shared_.model_snapshot.has_value() ||
        shared_.model_snapshot->residency != WARP_RESIDENCY_VRAM_ACTIVE ||
        shared_.model_snapshot->model_id != req.model_id) {
        return WARP_ERR_NOT_FOUND;
    }

    if (const warp_status_t st =
            validate_submit_against_snapshot(req, *shared_.model_snapshot, item);
        st != WARP_OK) {
        return st;
    }

    if (shared_.known_request_ids.contains(req.request_id)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (shared_.known_request_ids.size() >= static_cast<size_t>(config_.max_queue_depth)) {
        return WARP_REFUSED_CAPACITY;
    }

    // Insert before transitioning staging lease so any allocation failure leaves caller intact.
    shared_.known_request_ids.insert(req.request_id);

    // Commit point: atomically take ownership of staging lease and grammar_matcher.
    if (req.staging_lease_handle != kInvalidHandle) {
        if (const warp_status_t st = staging_pool_->mark_submitted(req.staging_lease_handle);
            st != WARP_OK) {
            shared_.known_request_ids.erase(req.request_id);
            return st;
        }
    }
    if (item.task_kind == WARP_TASK_GENERATE) {
        item.gen.grammar_matcher = static_cast<LlgMatcher*>(req.grammar_matcher);
    }

    auto rollback_commit = [this, req_id = req.request_id, lease = req.staging_lease_handle] {
        if (lease != kInvalidHandle) {
            (void)staging_pool_->revert_submitted(lease);
        }
        shared_.known_request_ids.erase(req_id);
    };

    bool pushed = false;
    try {
        pushed = control_channel_.push_submit(std::move(item));
    } catch (...) {
        rollback_commit();
        throw;
    }
    if (!pushed) {
        rollback_commit();
        return WARP_ERR_CANCELLED;
    }
    return WARP_OK;
}

warp_status_t WarpEngine::drain_events(warp_event_t* out_events, uint32_t capacity,
                                       uint32_t& out_count) {
    out_count = 0U;
    if (capacity == 0U) {
        return WARP_OK;
    }

    // Disarm Dekker consumer flag while actively draining to suppress write(efd) syscalls.
    eventfd_.disarm();
    size_t drained = spsc_ring_.drain_batch(std::span<warp_event_t>(out_events, capacity));
    if (drained == 0U) {
        // Clear any stale counter before arming so poll()/AsyncFd sleeps cleanly, then fence and
        // re-check the ring once to close the Dekker StoreLoad race window.
        (void)eventfd_.drain_fd();
        eventfd_.arm_and_fence();
        drained = spsc_ring_.drain_batch(std::span<warp_event_t>(out_events, capacity));
        if (drained > 0U) {
            eventfd_.disarm();
        }
    }

    if (drained > 0U) {
        control_channel_.notify_space_available();
    }
    out_count = static_cast<uint32_t>(drained);
    return WARP_OK;
}

warp_status_t WarpEngine::output_release(uint64_t slab_handle) {
    const warp_status_t st = output_slabs_.release(slab_handle);
    if (st == WARP_OK) {
        control_channel_.notify_space_available();
    }
    return st;
}

warp_status_t WarpEngine::cancel(uint64_t request_id) {
    control_channel_.push_control(ControlCommand::make_cancel(request_id));
    return WARP_OK;
}

warp_status_t WarpEngine::answer_now(uint64_t request_id) {
    control_channel_.push_control(ControlCommand::make_answer_now(request_id));
    return WARP_OK;
}

warp_status_t WarpEngine::metrics(warp_engine_metrics_t& out_metrics) const {
    scheduler::EngineMetrics snap{};
    {
        const std::scoped_lock lock(state_mu_);
        snap = shared_.cached_metrics;
    }

    std::memset(&out_metrics, 0, sizeof(out_metrics));
    out_metrics.struct_size = sizeof(warp_engine_metrics_t);
    out_metrics.decode_steps = snap.decode_steps;
    out_metrics.graph_launches = snap.graph_launches;
    out_metrics.eager_decode_launches = snap.eager_decode_launches;
    out_metrics.captured_graph_count = snap.captured_graph_count;
    out_metrics.prefix_cache_hits = snap.prefix_cache_hits;
    out_metrics.prefix_cache_hit_tokens = snap.prefix_cache_hit_tokens;
    out_metrics.prefix_cache_misses = snap.prefix_cache_misses;
    out_metrics.kv_swa_live_blocks = snap.kv_swa_live_blocks;
    out_metrics.kv_global_live_blocks = snap.kv_global_live_blocks;
    out_metrics.vram_weights_bytes = snap.vram_weights_bytes;
    out_metrics.vram_kv_bytes = snap.vram_kv_bytes;

    if (config_.using_cuda_pinned) {
        const PinnedHostMemory& pinned = PinnedHostMemory::global();
        out_metrics.pinned_ram_current_bytes = pinned.active_pinned_bytes();
        out_metrics.pinned_ram_peak_bytes = pinned.peak_pinned_bytes();
    } else {
        out_metrics.pinned_ram_current_bytes = staging_pool_->used_bytes();
        out_metrics.pinned_ram_peak_bytes = staging_pool_->peak_used_bytes();
    }

    out_metrics.staging_leases_live = staging_pool_->live_leases();
    out_metrics.output_slabs_live = output_slabs_.live_count();
    out_metrics.spsc_occupancy = spsc_ring_.occupancy_approx();
    out_metrics.spsc_backpressure_stalls = spsc_backpressure_stalls_.load();
    out_metrics.eventfd_writes_total = eventfd_.writes_total();
    out_metrics.llg_validate_count = snap.llg_validate_count;
    out_metrics.llg_validate_p50_ns = snap.llg_validate_p50_ns;
    out_metrics.llg_mask_count = snap.llg_mask_count;
    out_metrics.llg_reject_count = snap.llg_reject_count;
    out_metrics.llg_ff_tokens_total = snap.llg_ff_tokens_total;
    return WARP_OK;
}

warp_status_t WarpEngine::cache_clear(const char* model_id) {
    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd = ControlCommand::make_cache_clear(
        (model_id != nullptr) ? std::string(model_id) : std::string{}, std::move(promise));

    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        control_channel_.push_control(std::move(cmd));
    }

    return future.get();
}

} // namespace warp::core
