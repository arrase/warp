#include "warp_engine.hpp"

#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp/host_memory.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime_api.h>
#include <llguidance.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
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
    timespec ts{};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL) + static_cast<uint64_t>(ts.tv_nsec);
}

[[nodiscard]] std::string_view env_str(const char* name) noexcept {
    const char* val = std::getenv(name);
    return (val != nullptr) ? std::string_view(val) : std::string_view{};
}

[[nodiscard]] GateKnobs read_gate_knobs() noexcept {
    GateKnobs knobs{};
    if (env_str("WARP_GATE_A_MODE") == "optimistic") {
        knobs.llg_exec_mode = scheduler::LlgExecMode::OptimisticResample;
    }
    const std::string_view gate_b = env_str("WARP_GATE_B_MODE");
    if (gate_b == "prefill") {
        knobs.ff_tokens_mode = scheduler::FfTokensMode::PrefillChunkBurst;
    } else if (gate_b == "step") {
        knobs.ff_tokens_mode = scheduler::FfTokensMode::StepByStepForced;
    }
    if (env_str("WARP_GATE_C_EVENTFD") == "unconditional") {
        knobs.eventfd_policy = EventFdPolicy::UnconditionalBatch;
    }
    if (env_str("WARP_GATE_C_WAIT") == "spin") {
        knobs.wait_policy = SchedulerWaitPolicy::ShortPauseSpin;
    }
    if (env_str("WARP_GATE_D_SLAB") == "unified") {
        knobs.output_slab_mode = OutputSlabMode::Unified4KiB;
    }
    return knobs;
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
    std::error_code ec;
    if (!std::filesystem::exists(model_path, ec)) {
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
    switch (raw) {
    case WARP_REASONING_EFFORT_LOW:
        return sampling::ReasoningEffort::Low;
    case WARP_REASONING_EFFORT_MEDIUM:
        return sampling::ReasoningEffort::Medium;
    case WARP_REASONING_EFFORT_HIGH:
        return sampling::ReasoningEffort::High;
    case WARP_REASONING_EFFORT_NONE:
    default:
        return sampling::ReasoningEffort::Default;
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
    return kind == ControlCommandKind::CacheClear || kind == ControlCommandKind::ModelLoad ||
           kind == ControlCommandKind::SetResidency;
}

void cancel_command_completion(ControlCommand& cmd) noexcept {
    if (cmd.completion != nullptr) {
        try {
            cmd.completion->set_value(WARP_ERR_CANCELLED);
        } catch (const std::future_error& ex) {
            record_last_error(ex.what());
        }
    }
}

} // namespace

WarpEngine::WarpEngine(PrivateTag, const warp_prober_result_t& prober, const GateKnobs& knobs,
                       uint64_t spsc_capacity, std::unique_ptr<StagingLeasePool> staging_pool,
                       OutputSlabPoolConfig slab_cfg, ModelLoaderFn model_loader,
                       uint32_t max_queue_depth, bool using_cuda_pinned)
    : spsc_ring_(spsc_capacity), eventfd_(knobs.eventfd_policy), output_slabs_(slab_cfg),
      control_channel_(knobs.wait_policy), staging_pool_(std::move(staging_pool)),
      model_loader_(std::move(model_loader)), prober_result_(prober),
      max_queue_depth_(max_queue_depth > 0U ? max_queue_depth : kDefaultMaxQueueDepth),
      using_cuda_pinned_(using_cuda_pinned), knobs_(knobs) {}

WarpEngine::~WarpEngine() noexcept {
    shutdown();
}

warp_status_t WarpEngine::create_impl(const warp_engine_options_t* opts,
                                      const warp_prober_result_t& prober,
                                      std::unique_ptr<StagingBacking> backing, ModelLoaderFn loader,
                                      uint32_t max_queue_depth,
                                      const OutputSlabPoolConfig* slab_override,
                                      bool using_cuda_pinned, std::unique_ptr<WarpEngine>& out) {
    out.reset();
    const GateKnobs knobs = read_gate_knobs();
    const uint64_t spsc_cap = (opts != nullptr && opts->spsc_ring_capacity > 0U)
                                  ? static_cast<uint64_t>(opts->spsc_ring_capacity)
                                  : SpscRing::kDefaultCapacity;

    const uint64_t pool_bytes = compute_staging_pool_bytes(opts, prober);
    auto staging_pool = std::make_unique<StagingLeasePool>(
        StagingPoolConfig{
            .pool_bytes = pool_bytes,
            .max_slots = kDefaultStagingMaxSlots,
            .pool_id = 0U,
        },
        std::move(backing));
    if (!staging_pool->valid()) {
        return staging_pool->init_status();
    }

    OutputSlabPoolConfig slab_cfg{};
    if (slab_override != nullptr) {
        slab_cfg = *slab_override;
    } else {
        slab_cfg.mode = knobs.output_slab_mode;
    }

    auto engine = std::make_unique<WarpEngine>(PrivateTag{}, prober, knobs, spsc_cap,
                                               std::move(staging_pool), slab_cfg, std::move(loader),
                                               max_queue_depth, using_cuda_pinned);
    if (!engine->eventfd_.valid()) {
        return WARP_ERR_IO;
    }

    engine->worker_ = std::thread(&WarpEngine::worker_loop, engine.get());
    engine->worker_started_ = true;
    out = std::move(engine);
    return WARP_OK;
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

    auto backing = std::make_unique<CudaPinnedStagingBacking>(prober.max_pinned_ram_budget_bytes);
    return create_impl(opts, prober, std::move(backing), default_model_loader,
                       kDefaultMaxQueueDepth, nullptr, /*using_cuda_pinned=*/true, out);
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

    const OutputSlabPoolConfig* slab_ptr =
        hooks.override_slab_config ? &hooks.slab_config : nullptr;
    return create_impl(opts, prober, std::move(backing), std::move(loader), hooks.max_queue_depth,
                       slab_ptr, /*using_cuda_pinned=*/false, out);
}

void WarpEngine::shutdown() noexcept {
    {
        const std::scoped_lock lock(state_mu_);
        if (shutting_down_) {
            if (worker_started_ && worker_.joinable()) {
                worker_.join();
            }
            return;
        }
        shutting_down_ = true;
    }
    control_channel_.request_shutdown();
    eventfd_.force_wake();
    if (worker_started_ && worker_.joinable()) {
        worker_.join();
    }
    worker_started_ = false;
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
        if (shutting_down_) {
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
        if (shutting_down_) {
            return WARP_ERR_CANCELLED;
        }
        control_channel_.push_control(std::move(cmd));
    }

    return future.get();
}

warp_status_t WarpEngine::models_query(warp_model_info_t* out_models, uint32_t capacity,
                                       uint32_t& out_count) const {
    const std::scoped_lock lock(state_mu_);
    if (!model_snapshot_.has_value()) {
        out_count = 0U;
        return WARP_OK;
    }
    if (capacity == 0U) {
        out_count = 1U;
        return WARP_OK;
    }

    const ModelSnapshot& snap = *model_snapshot_;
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
    dst.in_flight_requests = static_cast<uint32_t>(known_request_ids_.size());
    dst.vram_weights_bytes = snap.info.vram_weights_bytes;
    dst.vram_kv_bytes = cached_metrics_.vram_kv_bytes;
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

warp_status_t WarpEngine::submit(const warp_request_t& req) {
    // Validate staging lease handle read-only before allocating or transferring ownership.
    if (req.staging_lease_handle != kInvalidHandle &&
        !staging_pool_->lookup_leased(req.staging_lease_handle).has_value()) {
        return WARP_ERR_INVALID_HANDLE;
    }

    // Build SubmitItem before touching ownership state so std::bad_alloc leaves caller intact.
    SubmitItem item{};
    item.task_kind = static_cast<warp_task_kind_t>(req.task_kind);
    item.request_id = req.request_id;
    item.staging_lease_handle = req.staging_lease_handle;
    item.needs_top_logprobs = (req.top_logprobs > 0U);

    if (item.task_kind == WARP_TASK_GENERATE) {
        item.gen.request_id = req.request_id;
        item.gen.prompt_tokens.assign(req.prompt_tokens,
                                      req.prompt_tokens + req.prompt_token_count);
        item.gen.max_new_tokens = static_cast<int32_t>(req.max_new_tokens);
        item.gen.sampling.temperature = req.temperature;
        item.gen.sampling.top_k = req.top_k;
        item.gen.sampling.top_p = (req.top_p == 0.0F) ? 1.0F : req.top_p;
        item.gen.sampling.min_p = req.min_p;
        item.gen.sampling.seed = req.seed;
        item.gen.sampling.top_logprobs = req.top_logprobs;
        if (req.logit_bias_count > 0U) {
            item.gen.sampling.logit_bias.reserve(req.logit_bias_count);
            for (uint32_t i = 0U; i < req.logit_bias_count; ++i) {
                item.gen.sampling.logit_bias.push_back(sampling::LogitBiasEntry{
                    .token_id = req.logit_biases[i].token_id,
                    .bias = req.logit_biases[i].bias,
                });
            }
        }
        item.gen.reasoning.enable_thinking = (req.flags & WARP_REQ_FLAG_ENABLE_THINKING) != 0U;
        item.gen.reasoning.reasoning_effort = to_reasoning_effort(req.reasoning_effort);
        item.gen.reasoning.reasoning_budget_tokens = req.reasoning_budget_tokens;
        item.gen.reasoning.answer_room = req.answer_room;
        item.gen.reasoning.soft_stop_tokens = req.soft_stop_tokens;
        item.gen.reasoning.thinking_loop_tokens = req.thinking_loop_tokens;
        item.gen.reasoning.prompt_opens_thought =
            (req.flags & WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT) != 0U;
        item.gen.grammar_after_thought = (req.flags & WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT) != 0U;
        item.gen.grammar_lazy_tool_trigger =
            (req.flags & WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER) != 0U;
    } else {
        item.score.token_ids.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_token_count);
        item.score.use_prefix_cache = (req.flags & WARP_REQ_FLAG_USE_PREFIX_CACHE) != 0U;
        item.score.capture_full_logits = false;
    }

    const std::scoped_lock lock(state_mu_);
    if (shutting_down_) {
        return WARP_ERR_CANCELLED;
    }
    if (!model_snapshot_.has_value() || model_snapshot_->residency != WARP_RESIDENCY_VRAM_ACTIVE ||
        model_snapshot_->model_id != req.model_id) {
        return WARP_ERR_NOT_FOUND;
    }

    const ModelSnapshot& snap = *model_snapshot_;
    if (req.prompt_token_count > snap.max_context_tokens) {
        return WARP_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0U; i < req.prompt_token_count; ++i) {
        if (req.prompt_tokens[i] < 0 || req.prompt_tokens[i] >= snap.info.vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (item.task_kind == WARP_TASK_GENERATE) {
        for (uint32_t i = 0U; i < req.logit_bias_count; ++i) {
            const warp_logit_bias_t& lb = req.logit_biases[i];
            if (lb.token_id < 0 || lb.token_id >= snap.info.vocab_size || !std::isfinite(lb.bias)) {
                return WARP_ERR_INVALID_ARG;
            }
        }
    } else {
        const uint32_t chunk_sz =
            (req.score_chunk_size > 0U) ? req.score_chunk_size : snap.max_chunk_tokens;
        const uint32_t micro_b = (req.score_lm_head_micro_batch > 0U)
                                     ? req.score_lm_head_micro_batch
                                     : snap.eval_lm_head_micro_batch;
        if (chunk_sz > snap.max_chunk_tokens || micro_b == 0U || micro_b > snap.max_logits_rows) {
            return WARP_ERR_INVALID_ARG;
        }
        item.score.chunk_size = static_cast<int>(chunk_sz);
        item.score.lm_head_micro_batch = static_cast<int>(micro_b);
    }

    if (known_request_ids_.contains(req.request_id)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (known_request_ids_.size() >= static_cast<size_t>(max_queue_depth_)) {
        return WARP_REFUSED_CAPACITY;
    }

    // Insert before transitioning staging lease so any allocation failure leaves caller intact.
    known_request_ids_.insert(req.request_id);

    // Commit point: atomically take ownership of staging lease and grammar_matcher.
    if (req.staging_lease_handle != kInvalidHandle) {
        if (const warp_status_t st = staging_pool_->mark_submitted(req.staging_lease_handle);
            st != WARP_OK) {
            known_request_ids_.erase(req.request_id);
            return st;
        }
    }
    if (item.task_kind == WARP_TASK_GENERATE) {
        item.gen.grammar_matcher = static_cast<LlgMatcher*>(req.grammar_matcher);
    }

    bool pushed = false;
    try {
        pushed = control_channel_.push_submit(std::move(item));
    } catch (...) {
        if (req.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->revert_submitted(req.staging_lease_handle);
        }
        known_request_ids_.erase(req.request_id);
        throw;
    }
    if (!pushed) {
        if (req.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->revert_submitted(req.staging_lease_handle);
        }
        known_request_ids_.erase(req.request_id);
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
        snap = cached_metrics_;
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

    if (using_cuda_pinned_) {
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
    out_metrics.spsc_backpressure_stalls =
        spsc_backpressure_stalls_.load(std::memory_order_relaxed);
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
        if (shutting_down_) {
            return WARP_ERR_CANCELLED;
        }
        control_channel_.push_control(std::move(cmd));
    }

    return future.get();
}

// ---- Worker Thread Implementation ----

void WarpEngine::worker_loop() noexcept {
    if (using_cuda_pinned_) {
        (void)cudaSetDevice(prober_result_.device_index);
    }

    bool stop_requested = false;
    while (!stop_requested) {
        try {
            // 1. Always drain high-priority control commands first, even under SPSC backpressure.
            drain_and_handle_controls(stop_requested);
            if (stop_requested) {
                break;
            }

            // 2. Try to flush any previously backpressured outbound events.
            (void)flush_pending_events();

            // 3. Ingest inbound submissions into pending_submits_ / facade_.
            ingest_pending_submits();

            // 4. Execute queued forced-score task if present at head of pending_submits_.
            if (!pending_submits_.empty() &&
                pending_submits_.front().task_kind == WARP_TASK_SCORE_FORCED) {
                const SubmitItem score_item = std::move(pending_submits_.front());
                pending_submits_.pop_front();
                execute_score_forced(score_item, stop_requested);
                refresh_cached_metrics();
                continue;
            }

            // 5. Retry any queued answer_now commands for newly admitted requests.
            if (facade_ != nullptr && !pending_answer_now_.empty()) {
                for (auto it = pending_answer_now_.begin(); it != pending_answer_now_.end();) {
                    if (!active_requests_.contains(*it) || facade_->answer_now(*it) == WARP_OK) {
                        it = pending_answer_now_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }

            const bool has_active_gen = !active_requests_.empty();
            const bool has_pending_out = !pending_events_.empty();

            if (!has_active_gen && !has_pending_out && pending_submits_.empty()) {
                (void)control_channel_.wait_for_work_or_space(kIdleWaitTimeout,
                                                              /*wake_on_submit=*/true);
                continue;
            }

            // 6. Enforce lossless backpressure before stepping generation.
            if (has_pending_out || (has_active_gen && !can_step_generation())) {
                control_channel_.clear_space_pending();
                (void)flush_pending_events();
                if (!pending_events_.empty() || (has_active_gen && !can_step_generation())) {
                    spsc_backpressure_stalls_.fetch_add(1ULL, std::memory_order_relaxed);
                    (void)control_channel_.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                                  /*wake_on_submit=*/false);
                    continue;
                }
            }

            if (has_active_gen && facade_ != nullptr) {
                const warp_status_t st =
                    facade_->step([this](const scheduler::StepEvent& ev) { emit_step_event(ev); });
                if (st != WARP_OK) {
                    fail_all_active_generation(st);
                }
                (void)flush_pending_events();
                refresh_cached_metrics();
            }
        } catch (const std::bad_alloc&) {
            try {
                fail_all_active_generation(WARP_ERR_OUT_OF_MEMORY);
                (void)flush_pending_events();
            } catch (...) {
                record_last_error("out of memory while reporting active generation failure");
            }
        } catch (...) {
            try {
                fail_all_active_generation(WARP_ERR_INTERNAL);
                (void)flush_pending_events();
            } catch (...) {
                record_last_error("internal error while reporting active generation failure");
            }
        }
    }

    cleanup_on_worker_exit();
}

void WarpEngine::cleanup_on_worker_exit() noexcept {
    while (!deferred_controls_.empty()) {
        ControlCommand cmd = std::move(deferred_controls_.front());
        deferred_controls_.pop_front();
        cancel_command_completion(cmd);
    }
    std::vector<ControlCommand> leftover_controls;
    (void)control_channel_.drain_controls(leftover_controls);
    for (ControlCommand& cmd : leftover_controls) {
        cancel_command_completion(cmd);
    }

    std::vector<SubmitItem> leftover_submits;
    (void)control_channel_.drain_submits(leftover_submits);
    for (SubmitItem& item : leftover_submits) {
        free_matcher_if_present(item.gen.grammar_matcher);
        if (item.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->release_from_engine(item.staging_lease_handle);
        }
    }
    for (SubmitItem& item : pending_submits_) {
        free_matcher_if_present(item.gen.grammar_matcher);
        if (item.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->release_from_engine(item.staging_lease_handle);
        }
    }
    pending_submits_.clear();

    for (const auto& [req_id, state] : active_requests_) {
        (void)req_id;
        if (state.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->release_from_engine(state.staging_lease_handle);
        }
    }
    active_requests_.clear();
    pending_answer_now_.clear();
    pending_events_.clear();
    active_score_request_id_.reset();
    active_score_cancelled_ = false;

    facade_.reset();
    {
        const std::scoped_lock lock(state_mu_);
        model_snapshot_.reset();
        known_request_ids_.clear();
        cached_metrics_ = scheduler::EngineMetrics{};
    }
}

void WarpEngine::drain_and_handle_controls(bool& stop_requested, bool defer_structural) {
    if (!defer_structural) {
        while (!deferred_controls_.empty()) {
            ControlCommand cmd = std::move(deferred_controls_.front());
            deferred_controls_.pop_front();
            if (stop_requested) {
                cancel_command_completion(cmd);
            } else {
                handle_control_command(cmd, stop_requested);
            }
        }
    }

    std::vector<ControlCommand> controls;
    (void)control_channel_.drain_controls(controls);
    for (ControlCommand& cmd : controls) {
        if (stop_requested) {
            cancel_command_completion(cmd);
            continue;
        }
        if (defer_structural && is_structural_control(cmd.kind)) {
            deferred_controls_.push_back(std::move(cmd));
            continue;
        }
        handle_control_command(cmd, stop_requested);
    }

    if (stop_requested) {
        while (!deferred_controls_.empty()) {
            ControlCommand cmd = std::move(deferred_controls_.front());
            deferred_controls_.pop_front();
            cancel_command_completion(cmd);
        }
    }
}

void WarpEngine::handle_control_command(ControlCommand& cmd, bool& stop_requested) {
    switch (cmd.kind) {
    case ControlCommandKind::Shutdown:
        stop_requested = true;
        return;
    case ControlCommandKind::Cancel:
        handle_cancel(cmd.request_id);
        return;
    case ControlCommandKind::AnswerNow:
        handle_answer_now(cmd.request_id);
        return;
    case ControlCommandKind::CacheClear:
        handle_cache_clear(cmd);
        return;
    case ControlCommandKind::ModelLoad:
        handle_model_load(cmd);
        return;
    case ControlCommandKind::SetResidency:
        handle_set_residency(cmd);
        return;
    }
}

void WarpEngine::handle_model_load(ControlCommand& cmd) {
    auto finish_status = [&](warp_status_t st) {
        if (cmd.completion != nullptr) {
            cmd.completion->set_value(st);
        }
    };

    if (facade_ != nullptr) {
        finish_status(WARP_ERR_UNSUPPORTED);
        return;
    }

    auto payload = std::static_pointer_cast<ModelLoadPayload>(cmd.payload);
    if (payload == nullptr) {
        finish_status(WARP_ERR_INVALID_ARG);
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
    sched_cfg.enable_prefix_cache = (payload->flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    sched_cfg.enable_cuda_graphs = (payload->flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) == 0U;
    sched_cfg.llg_exec_mode = knobs_.llg_exec_mode;
    sched_cfg.ff_tokens_mode = knobs_.ff_tokens_mode;

    try {
        ModelLoadOutcome outcome = model_loader_(cfg, sched_cfg, prober_result_);
        if (!outcome.ok()) {
            finish_status(outcome.status != WARP_OK ? outcome.status : WARP_ERR_INTERNAL);
            return;
        }

        facade_ = std::move(outcome.facade);
        loaded_model_id_ = payload->model_id;
        loaded_max_batch_ = payload->max_batch;
        loaded_max_context_tokens_ = payload->max_context_tokens;
        loaded_max_chunk_tokens_ = payload->max_chunk_tokens;
        loaded_eval_lm_head_micro_batch_ = payload->eval_lm_head_micro_batch;
        loaded_vram_kv_budget_bytes_ = outcome.vram_kv_budget_bytes;
        loaded_pinned_ram_bytes_ = outcome.pinned_ram_bytes;

        const scheduler::EngineModelInfo& info = facade_->model_info();
        const scheduler::EngineMetrics init_metrics = facade_->metrics();
        const int facade_max_logits = facade_->max_logits_rows();
        const uint32_t max_logits_rows =
            (facade_max_logits > 0) ? static_cast<uint32_t>(facade_max_logits)
                                    : std::max({
                                          loaded_max_batch_,
                                          static_cast<uint32_t>(scheduler::kMaxFfDecodeRows),
                                          loaded_eval_lm_head_micro_batch_,
                                      });

        {
            const std::scoped_lock lock(state_mu_);
            model_snapshot_ = ModelSnapshot{
                .model_id = loaded_model_id_,
                .residency = WARP_RESIDENCY_VRAM_ACTIVE,
                .info = info,
                .max_batch = loaded_max_batch_,
                .max_context_tokens = loaded_max_context_tokens_,
                .max_chunk_tokens = loaded_max_chunk_tokens_,
                .eval_lm_head_micro_batch = loaded_eval_lm_head_micro_batch_,
                .max_logits_rows = max_logits_rows,
                .vram_kv_budget_bytes = loaded_vram_kv_budget_bytes_,
                .pinned_ram_bytes = loaded_pinned_ram_bytes_,
            };
            cached_metrics_ = init_metrics;
        }

        payload->result = warp_model_load_result_t{
            .struct_size = sizeof(warp_model_load_result_t),
            .residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE),
            .vram_weights_bytes = info.vram_weights_bytes,
            .vram_kv_budget_bytes = loaded_vram_kv_budget_bytes_,
            .pinned_ram_bytes = loaded_pinned_ram_bytes_,
            .max_context_tokens = loaded_max_context_tokens_,
            .max_batch = loaded_max_batch_,
            .feasible = 1U,
            .reserved = 0U,
        };
        finish_status(WARP_OK);
    } catch (...) {
        if (cmd.completion != nullptr) {
            cmd.completion->set_exception(std::current_exception());
        }
    }
}

void WarpEngine::handle_set_residency(ControlCommand& cmd) {
    warp_status_t status = WARP_OK;
    if (facade_ == nullptr || loaded_model_id_ != cmd.model_id) {
        status = WARP_ERR_NOT_FOUND;
    } else if (cmd.target_residency == WARP_RESIDENCY_RAM_PARKED) {
        status = WARP_ERR_UNSUPPORTED;
    } else if (cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE) {
        status = WARP_OK;
    } else if (cmd.target_residency == WARP_RESIDENCY_UNLOADED) {
        bool has_in_flight = false;
        {
            const std::scoped_lock lock(state_mu_);
            has_in_flight = !known_request_ids_.empty();
        }
        if (has_in_flight || !active_requests_.empty() || !pending_submits_.empty()) {
            status = WARP_ERR_BUSY;
        } else {
            {
                const std::scoped_lock lock(state_mu_);
                model_snapshot_.reset();
                cached_metrics_ = scheduler::EngineMetrics{};
            }
            facade_.reset();
            pending_answer_now_.clear();
            loaded_model_id_.clear();
            loaded_vram_kv_budget_bytes_ = 0ULL;
            loaded_pinned_ram_bytes_ = 0ULL;
            status = WARP_OK;
        }
    } else {
        status = WARP_ERR_INVALID_ARG;
    }

    if (cmd.completion != nullptr) {
        cmd.completion->set_value(status);
    }
}

void WarpEngine::handle_cache_clear(ControlCommand& cmd) {
    warp_status_t status = WARP_OK;
    if (cmd.model_id.empty()) {
        if (facade_ != nullptr) {
            status = facade_->clear_cache();
            refresh_cached_metrics();
        }
    } else if (facade_ == nullptr || loaded_model_id_ != cmd.model_id) {
        status = WARP_ERR_NOT_FOUND;
    } else {
        status = facade_->clear_cache();
        refresh_cached_metrics();
    }

    if (cmd.completion != nullptr) {
        cmd.completion->set_value(status);
    }
}

void WarpEngine::handle_cancel(uint64_t request_id) {
    if (active_score_request_id_.has_value() && *active_score_request_id_ == request_id) {
        active_score_cancelled_ = true;
        return;
    }

    // Drain any not-yet-ingested submits first so cancel matches immediately queued requests.
    std::vector<SubmitItem> fresh;
    (void)control_channel_.drain_submits(fresh);
    for (SubmitItem& item : fresh) {
        pending_submits_.push_back(std::move(item));
    }

    auto emit_cancelled = [&](uint64_t id) {
        PendingEvent pe{};
        pe.event.request_id = id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(WARP_ERR_CANCELLED);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
        pe.event.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_NONE);
        pe.event.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_CANCELLED);
        pending_events_.push_back(pe);
        (void)flush_pending_events();
    };

    for (auto it = pending_submits_.begin(); it != pending_submits_.end(); ++it) {
        if (it->request_id == request_id) {
            free_matcher_if_present(it->gen.grammar_matcher);
            if (it->staging_lease_handle != kInvalidHandle) {
                (void)staging_pool_->release_from_engine(it->staging_lease_handle);
            }
            pending_submits_.erase(it);
            pending_answer_now_.erase(request_id);
            remove_known_request_id(request_id);
            emit_cancelled(request_id);
            return;
        }
    }

    if (const auto active_it = active_requests_.find(request_id);
        active_it != active_requests_.end()) {
        if (facade_ != nullptr && !active_it->second.is_score_forced) {
            (void)facade_->cancel(request_id);
        }
        release_request_resources(request_id);
        pending_answer_now_.erase(request_id);
        remove_known_request_id(request_id);
        emit_cancelled(request_id);
        refresh_cached_metrics();
    }
}

void WarpEngine::handle_answer_now(uint64_t request_id) {
    std::vector<SubmitItem> fresh;
    (void)control_channel_.drain_submits(fresh);
    for (SubmitItem& item : fresh) {
        pending_submits_.push_back(std::move(item));
    }

    for (SubmitItem& item : pending_submits_) {
        if (item.request_id == request_id) {
            item.pending_answer_now = true;
            return;
        }
    }
    if (facade_ != nullptr && active_requests_.contains(request_id) &&
        facade_->answer_now(request_id) != WARP_OK) {
        pending_answer_now_.insert(request_id);
    }
}

void WarpEngine::ingest_pending_submits() {
    std::vector<SubmitItem> fresh;
    (void)control_channel_.drain_submits(fresh);
    for (SubmitItem& item : fresh) {
        pending_submits_.push_back(std::move(item));
    }

    while (!pending_submits_.empty()) {
        SubmitItem& front = pending_submits_.front();
        if (front.task_kind == WARP_TASK_SCORE_FORCED) {
            // Forced-score items execute directly in the main loop.
            return;
        }

        SubmitItem item = std::move(front);
        pending_submits_.pop_front();

        if (facade_ == nullptr) {
            free_matcher_if_present(item.gen.grammar_matcher);
            if (item.staging_lease_handle != kInvalidHandle) {
                (void)staging_pool_->release_from_engine(item.staging_lease_handle);
            }
            remove_known_request_id(item.request_id);
            PendingEvent pe{};
            pe.event.request_id = item.request_id;
            pe.event.timestamp_ns = monotonic_ns();
            pe.event.token_id = -1;
            pe.event.status = static_cast<uint32_t>(WARP_ERR_NOT_FOUND);
            pe.event.flags = WARP_EVENT_FLAG_FINISHED;
            pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
            pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
            pending_events_.push_back(pe);
            continue;
        }

        if (item.gen.max_new_tokens == 0) {
            free_matcher_if_present(item.gen.grammar_matcher);
            if (item.staging_lease_handle != kInvalidHandle) {
                (void)staging_pool_->release_from_engine(item.staging_lease_handle);
            }
            remove_known_request_id(item.request_id);
            PendingEvent pe{};
            pe.event.request_id = item.request_id;
            pe.event.timestamp_ns = monotonic_ns();
            pe.event.token_id = -1;
            pe.event.status = static_cast<uint32_t>(WARP_OK);
            pe.event.flags = WARP_EVENT_FLAG_FINISHED;
            pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
            pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_LENGTH);
            pending_events_.push_back(pe);
            continue;
        }

        const warp_status_t st = facade_->submit(item.gen);
        if (st != WARP_OK) {
            free_matcher_if_present(item.gen.grammar_matcher);
            if (item.staging_lease_handle != kInvalidHandle) {
                (void)staging_pool_->release_from_engine(item.staging_lease_handle);
            }
            remove_known_request_id(item.request_id);
            PendingEvent pe{};
            pe.event.request_id = item.request_id;
            pe.event.timestamp_ns = monotonic_ns();
            pe.event.token_id = -1;
            pe.event.status = static_cast<uint32_t>(st);
            pe.event.flags = WARP_EVENT_FLAG_FINISHED;
            pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
            pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
            pending_events_.push_back(pe);
            continue;
        }

        // Ownership of item.gen.grammar_matcher transferred into facade_.
        item.gen.grammar_matcher = nullptr;
        active_requests_.emplace(item.request_id,
                                 ActiveRequestState{
                                     .staging_lease_handle = item.staging_lease_handle,
                                     .step_index = 0U,
                                     .needs_top_logprobs = item.needs_top_logprobs,
                                     .is_score_forced = false,
                                 });
        if (item.pending_answer_now || pending_answer_now_.contains(item.request_id)) {
            if (facade_->answer_now(item.request_id) == WARP_OK) {
                pending_answer_now_.erase(item.request_id);
            } else {
                pending_answer_now_.insert(item.request_id);
            }
        }
    }
}

void WarpEngine::execute_score_forced(const SubmitItem& item, bool& stop_requested) {
    const uint64_t req_id = item.request_id;
    const uint64_t lease_handle = item.staging_lease_handle;

    if (facade_ == nullptr) {
        if (lease_handle != kInvalidHandle) {
            (void)staging_pool_->release_from_engine(lease_handle);
        }
        remove_known_request_id(req_id);
        PendingEvent pe{};
        pe.event.request_id = req_id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(WARP_ERR_NOT_FOUND);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
        pending_events_.push_back(pe);
        (void)flush_pending_events();
        return;
    }

    struct ActiveScoreGuard {
        std::optional<uint64_t>& req_id_slot;
        bool& cancelled_slot;
        ~ActiveScoreGuard() noexcept {
            req_id_slot.reset();
            cancelled_slot = false;
        }
    };
    active_score_request_id_ = req_id;
    active_score_cancelled_ = false;
    const ActiveScoreGuard score_guard{
        .req_id_slot = active_score_request_id_,
        .cancelled_slot = active_score_cancelled_,
    };
    bool emitted_any = false;

    const auto on_chunk = [&](uint32_t chunk_offset, std::span<const warp_score_entry_t> entries,
                              uint32_t prefix_hit_tokens, bool is_final) -> warp_status_t {
        if (entries.empty()) {
            return WARP_OK;
        }
        const auto bytes = static_cast<uint32_t>(entries.size() * sizeof(warp_score_entry_t));
        if (bytes > kOutputSlabMaxBytes) {
            return WARP_ERR_INTERNAL;
        }

        while (true) {
            drain_and_handle_controls(stop_requested, /*defer_structural=*/true);
            if (stop_requested || active_score_cancelled_) {
                return WARP_ERR_CANCELLED;
            }
            (void)flush_pending_events();
            if (pending_events_.empty() && spsc_ring_.free_space_producer(1ULL) >= 1ULL &&
                output_slabs_.has_available(bytes)) {
                break;
            }
            control_channel_.clear_space_pending();
            (void)flush_pending_events();
            if (pending_events_.empty() && spsc_ring_.free_space_producer(1ULL) >= 1ULL &&
                output_slabs_.has_available(bytes)) {
                break;
            }
            spsc_backpressure_stalls_.fetch_add(1ULL, std::memory_order_relaxed);
            (void)control_channel_.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                          /*wake_on_submit=*/false);
        }

        const OutputSlabLease slab = output_slabs_.acquire(bytes, WARP_SLAB_SCORE_CHUNK);
        if (!slab.valid()) {
            return WARP_ERR_INTERNAL;
        }
        std::memcpy(slab.data, entries.data(), bytes);

        warp_event_t ev{};
        ev.request_id = req_id;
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

        (void)spsc_ring_.try_push(ev);
        eventfd_.notify_after_push();
        emitted_any = true;
        return WARP_OK;
    };

    const warp_status_t st = facade_->score_forced_chunks(item.score, on_chunk);

    const bool was_cancelled = active_score_cancelled_;
    active_score_request_id_.reset();
    active_score_cancelled_ = false;

    if (lease_handle != kInvalidHandle) {
        (void)staging_pool_->release_from_engine(lease_handle);
    }
    remove_known_request_id(req_id);

    if (stop_requested) {
        drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
        return;
    }

    if (was_cancelled || st == WARP_ERR_CANCELLED) {
        PendingEvent pe{};
        pe.event.request_id = req_id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(WARP_ERR_CANCELLED);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_CANCELLED);
        pending_events_.push_back(pe);
    } else if (st != WARP_OK) {
        PendingEvent pe{};
        pe.event.request_id = req_id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(st);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
        pending_events_.push_back(pe);
    } else if (!emitted_any) {
        PendingEvent pe{};
        pe.event.request_id = req_id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(WARP_OK);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_STOP);
        pending_events_.push_back(pe);
    }
    (void)flush_pending_events();
    drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
}

void WarpEngine::emit_step_event(const scheduler::StepEvent& step_ev) {
    uint32_t step_idx = 0U;
    if (const auto it = active_requests_.find(step_ev.request_id); it != active_requests_.end()) {
        step_idx = it->second.step_index++;
    }

    PendingEvent pe{};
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

    pending_events_.push_back(pe);

    if (step_ev.is_finished) {
        release_request_resources(step_ev.request_id);
        pending_answer_now_.erase(step_ev.request_id);
        remove_known_request_id(step_ev.request_id);
    }
}

void WarpEngine::fail_all_active_generation(warp_status_t err_status) {
    std::vector<uint64_t> ids;
    ids.reserve(active_requests_.size());
    for (const auto& [req_id, state] : active_requests_) {
        if (!state.is_score_forced) {
            ids.push_back(req_id);
        }
    }
    for (const uint64_t req_id : ids) {
        if (facade_ != nullptr) {
            (void)facade_->cancel(req_id);
        }
        release_request_resources(req_id);
        pending_answer_now_.erase(req_id);
        remove_known_request_id(req_id);

        PendingEvent pe{};
        pe.event.request_id = req_id;
        pe.event.timestamp_ns = monotonic_ns();
        pe.event.token_id = -1;
        pe.event.status = static_cast<uint32_t>(err_status);
        pe.event.flags = WARP_EVENT_FLAG_FINISHED;
        pe.event.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
        pe.event.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
        pending_events_.push_back(pe);
    }
}

bool WarpEngine::flush_pending_events() {
    bool pushed_any = false;
    while (!pending_events_.empty()) {
        if (spsc_ring_.free_space_producer(1ULL) == 0ULL) {
            break;
        }

        PendingEvent& front = pending_events_.front();
        OutputSlabLease slab{};
        if (front.slab_bytes > 0U) {
            if (!output_slabs_.has_available(front.slab_bytes)) {
                break;
            }
            slab = output_slabs_.acquire(front.slab_bytes, front.slab_kind);
            if (!slab.valid()) {
                break;
            }
            std::memcpy(slab.data, front.top_logprobs.data(), front.slab_bytes);
            front.event.output_slab_handle = slab.handle;
            front.event.output_slab_data = slab.data;
            front.event.output_slab_bytes = front.slab_bytes;
            front.event.output_slab_kind = static_cast<uint8_t>(front.slab_kind);
        }

        (void)spsc_ring_.try_push(front.event);
        pending_events_.pop_front();
        pushed_any = true;
    }

    if (pushed_any) {
        eventfd_.notify_after_push();
    }
    return pending_events_.empty();
}

bool WarpEngine::can_step_generation() noexcept {
    const uint64_t ring_cap = spsc_ring_.capacity();
    const uint64_t cancel_headroom = std::min<uint64_t>(
        static_cast<uint64_t>(loaded_max_batch_) + 4ULL, std::max<uint64_t>(1ULL, ring_cap / 4ULL));
    const uint64_t active_batch =
        std::max<uint64_t>(1ULL, std::min<uint64_t>(active_requests_.size(), loaded_max_batch_));
    const uint64_t needed = std::min<uint64_t>(ring_cap, active_batch + cancel_headroom);
    if (spsc_ring_.free_space_producer(needed) < needed) {
        return false;
    }

    for (const auto& [req_id, state] : active_requests_) {
        (void)req_id;
        if (state.needs_top_logprobs) {
            constexpr uint32_t kMaxTopBytes =
                WARP_MAX_TOP_LOGPROBS * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
            if (!output_slabs_.has_available(kMaxTopBytes)) {
                return false;
            }
            break;
        }
    }
    return true;
}

void WarpEngine::release_request_resources(uint64_t request_id) noexcept {
    if (const auto it = active_requests_.find(request_id); it != active_requests_.end()) {
        if (it->second.staging_lease_handle != kInvalidHandle) {
            (void)staging_pool_->release_from_engine(it->second.staging_lease_handle);
        }
        active_requests_.erase(it);
    }
}

void WarpEngine::remove_known_request_id(uint64_t request_id) {
    const std::scoped_lock lock(state_mu_);
    known_request_ids_.erase(request_id);
}

void WarpEngine::refresh_cached_metrics() {
    if (facade_ == nullptr) {
        return;
    }
    const scheduler::EngineMetrics fresh = facade_->metrics();
    const std::scoped_lock lock(state_mu_);
    cached_metrics_ = fresh;
}

} // namespace warp::core
