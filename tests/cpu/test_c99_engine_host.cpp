#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp_engine.hpp"

#include "warp/core/classify_facade.hpp"
#include "warp/core/generational_handle.hpp"
#include "warp/core/residency_manager.hpp"
#include "warp/host_memory.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/sampling/phase_sampler.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"

#include <gtest/gtest.h>
#include <llguidance.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::core {
namespace {

constexpr int32_t kFakeVocabSize = 256;

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

[[nodiscard]] UniqueLlgTokenizer make_minimal_llg_tokenizer() {
    std::vector<uint32_t> lens;
    std::vector<uint8_t> bytes;
    lens.reserve(kFakeVocabSize);
    for (int32_t i = 0; i < kFakeVocabSize; ++i) {
        std::string piece;
        if (i == 1) {
            piece.push_back(static_cast<char>(0xFFU));
            piece.append("<eos>");
        } else if (i >= 32 && i <= 126) {
            piece.push_back(static_cast<char>(i));
        } else {
            piece.push_back(static_cast<char>(0xFFU));
            piece.append("<tok_" + std::to_string(i) + ">");
        }
        lens.push_back(static_cast<uint32_t>(piece.size()));
        bytes.insert(bytes.end(), piece.begin(), piece.end());
    }

    LlgTokenizerInitV2 init{};
    init.struct_size = sizeof(LlgTokenizerInitV2);
    init.vocab_size = static_cast<uint32_t>(kFakeVocabSize);
    init.tok_eos = 1U;
    init.token_lens = lens.data();
    init.token_bytes = bytes.data();
    init.use_approximate_greedy_tokenize_fn = true;

    std::array<char, 256> err{};
    return UniqueLlgTokenizer(llg_new_tokenizer_v2(&init, err.data(), err.size()));
}

[[nodiscard]] LlgMatcher* make_json_matcher(const LlgTokenizer* tok) {
    LlgConstraintInit init{};
    llg_constraint_init_set_defaults(&init, tok);
    init.log_stderr_level = 0U;
    init.log_buffer_level = 0U;
    return llg_new_matcher(&init, "json_object", "");
}

struct FakeFacadeCounters {
    std::atomic<uint64_t> submits{0ULL};
    std::atomic<uint64_t> steps{0ULL};
    std::atomic<uint64_t> cancels{0ULL};
    std::atomic<uint64_t> answer_nows{0ULL};
    std::atomic<uint64_t> cache_clears{0ULL};
    std::atomic<uint64_t> score_calls{0ULL};
    std::atomic<uint64_t> last_cancelled_id{0ULL};
    std::atomic<uint64_t> last_answer_now_id{0ULL};
    std::atomic<bool> block_steps{false};
    std::atomic<bool> in_score_forced{false};
    std::atomic<bool> cache_clear_called_during_score{false};
};

class FakePipeAFacade final : public scheduler::PipeAEngineFacade {
  public:
    FakePipeAFacade(std::string model_id, std::shared_ptr<FakeFacadeCounters> counters)
        : counters_(std::move(counters)) {
        info_.model_id = std::move(model_id);
        info_.vocab_size = kFakeVocabSize;
        info_.hidden_size = 3840;
        info_.num_layers = 48;
        info_.max_context_tokens = 4096;
        info_.uses_mxfp8_lm_head = true;
        info_.vram_weights_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
        info_.active_weight_bytes_per_token = 5ULL * 1024ULL * 1024ULL * 1024ULL;
        info_.kv_bytes_per_token_per_seq = 8192ULL;
        info_.swa_active_kv_bytes_per_seq = 1024ULL * 1024ULL;
        dialect_.eos_token_ids = {1};
    }

    ~FakePipeAFacade() noexcept override = default;

    warp_status_t submit(const scheduler::GenerationRequest& req) override {
        counters_->submits.fetch_add(1ULL, std::memory_order_relaxed);
        Slot s{};
        s.request_id = req.request_id;
        s.max_new_tokens = req.max_new_tokens;
        s.top_logprobs = req.sampling.top_logprobs;
        s.llg.reset(req.grammar_matcher);
        slots_.push_back(std::move(s));
        return WARP_OK;
    }

    warp_status_t step(const scheduler::StepCallback& on_event) override {
        if (counters_->block_steps.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return WARP_OK;
        }
        if (slots_.empty()) {
            return WARP_OK;
        }
        counters_->steps.fetch_add(1ULL, std::memory_order_relaxed);
        ++decode_steps_;

        for (auto it = slots_.begin(); it != slots_.end();) {
            ++it->generated;
            const bool done = (it->generated >= it->max_new_tokens);

            scheduler::StepEvent ev{};
            ev.request_id = it->request_id;
            ev.token_id = static_cast<int32_t>(65 + (it->generated % 26));
            ev.logprob = -0.1F * static_cast<float>(it->generated % 10);
            ev.top_count = std::min<uint32_t>(it->top_logprobs, WARP_MAX_TOP_LOGPROBS);
            for (uint32_t k = 0U; k < ev.top_count; ++k) {
                ev.top_logprobs[k] = sampling::TopLogprobEntry{
                    .token_id = static_cast<int32_t>((ev.token_id + static_cast<int32_t>(k)) %
                                                     kFakeVocabSize),
                    .logprob = ev.logprob - (0.05F * static_cast<float>(k)),
                };
            }
            ev.phase =
                it->answered ? sampling::ReasoningPhase::Answer : sampling::ReasoningPhase::Thought;
            ev.is_finished = done;
            ev.is_forced = false;
            ev.status = WARP_OK;
            ev.grammar_mutated = it->llg.has_matcher();
            ev.finish_reason = done ? WARP_FINISH_LENGTH : WARP_FINISH_NONE;

            if (on_event) {
                on_event(ev);
            }
            if (done) {
                it = slots_.erase(it);
            } else {
                ++it;
            }
        }
        return WARP_OK;
    }

    warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
        while (!slots_.empty()) {
            if (const warp_status_t st = step(on_event); st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    warp_status_t cancel(uint64_t request_id) override {
        counters_->cancels.fetch_add(1ULL, std::memory_order_relaxed);
        counters_->last_cancelled_id.store(request_id, std::memory_order_release);
        for (auto it = slots_.begin(); it != slots_.end(); ++it) {
            if (it->request_id == request_id) {
                slots_.erase(it);
                return WARP_OK;
            }
        }
        return WARP_ERR_NOT_FOUND;
    }

    warp_status_t answer_now(uint64_t request_id) override {
        counters_->answer_nows.fetch_add(1ULL, std::memory_order_relaxed);
        counters_->last_answer_now_id.store(request_id, std::memory_order_release);
        for (Slot& s : slots_) {
            if (s.request_id == request_id) {
                s.answered = true;
                return WARP_OK;
            }
        }
        return WARP_ERR_INVALID_ARG;
    }

    warp_status_t clear_cache() override {
        if (counters_->in_score_forced.load(std::memory_order_acquire)) {
            counters_->cache_clear_called_during_score.store(true, std::memory_order_release);
        }
        counters_->cache_clears.fetch_add(1ULL, std::memory_order_relaxed);
        return WARP_OK;
    }

    warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                               scheduler::ForcedScoreResult&) override {
        return WARP_ERR_UNSUPPORTED;
    }

    warp_status_t score_forced_chunks(const scheduler::ForcedScoreRequest& req,
                                      const scheduler::ScoreChunkCallback& on_chunk) override {
        counters_->score_calls.fetch_add(1ULL, std::memory_order_relaxed);
        if (req.token_ids.size() < 2U) {
            return WARP_ERR_INVALID_ARG;
        }
        struct ScoreScope {
            std::atomic<bool>& flag;
            ~ScoreScope() noexcept { flag.store(false, std::memory_order_release); }
        };
        counters_->in_score_forced.store(true, std::memory_order_release);
        const ScoreScope scope{counters_->in_score_forced};
        const uint32_t prefix_hit = req.use_prefix_cache ? 16U : 0U;
        const uint32_t total_targets =
            static_cast<uint32_t>(req.token_ids.size() - 1U) > prefix_hit
                ? static_cast<uint32_t>(req.token_ids.size() - 1U - prefix_hit)
                : 1U;
        constexpr uint32_t kChunkMax = 512U;
        uint32_t offset = 0U;
        while (offset < total_targets) {
            const uint32_t count = std::min(kChunkMax, total_targets - offset);
            std::vector<warp_score_entry_t> entries(count);
            for (uint32_t i = 0U; i < count; ++i) {
                entries[i] = warp_score_entry_t{
                    .target_logprob = -0.25F - (0.001F * static_cast<float>(offset + i)),
                    .argmax_id = static_cast<int32_t>((offset + i) % kFakeVocabSize),
                };
            }
            const bool is_final = (offset + count >= total_targets);
            if (const warp_status_t st = on_chunk(offset, entries, prefix_hit, is_final);
                st != WARP_OK) {
                return st;
            }
            offset += count;
        }
        return WARP_OK;
    }

    scheduler::EngineMetrics metrics() const override {
        scheduler::EngineMetrics m{};
        m.decode_steps = decode_steps_;
        m.vram_weights_bytes = info_.vram_weights_bytes;
        m.vram_kv_bytes = 2ULL * 1024ULL * 1024ULL;
        return m;
    }

    const scheduler::EngineModelInfo& model_info() const override { return info_; }
    const sampling::ReasoningDialect& dialect() const override { return dialect_; }

  private:
    struct Slot {
        uint64_t request_id = 0ULL;
        int32_t max_new_tokens = 0;
        int32_t generated = 0;
        uint32_t top_logprobs = 0U;
        bool answered = false;
        scheduler::LlgSlotController llg;
    };

    std::shared_ptr<FakeFacadeCounters> counters_;
    scheduler::EngineModelInfo info_{};
    sampling::ReasoningDialect dialect_{};
    std::deque<Slot> slots_;
    uint64_t decode_steps_ = 0ULL;
};

struct EngineDeleter {
    void operator()(warp_engine_t* eng) const noexcept { (void)warp_engine_destroy(eng); }
};
using UniqueEngine = std::unique_ptr<warp_engine_t, EngineDeleter>;

[[nodiscard]] UniqueEngine make_fake_engine(std::shared_ptr<FakeFacadeCounters>& out_counters,
                                            uint32_t spsc_capacity = 64U,
                                            uint32_t max_queue_depth = 32U,
                                            OutputSlabPoolConfig* slab_override = nullptr) {
    out_counters = std::make_shared<FakeFacadeCounters>();
    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = spsc_capacity;
    opts.staging_pool_bytes = 4ULL * 1024ULL * 1024ULL;

    EngineTestHooks hooks{};
    hooks.max_queue_depth = max_queue_depth;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
    if (slab_override != nullptr) {
        hooks.slab_config = *slab_override;
        hooks.override_slab_config = true;
    }
    hooks.model_loader = [counters = out_counters](const warp_model_config_t& cfg,
                                                   const scheduler::SchedulerConfig&,
                                                   const warp_prober_result_t&) {
        return ModelLoadOutcome{
            .facade = std::make_unique<FakePipeAFacade>(cfg.model_id, counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL,
            .pinned_ram_bytes = 128ULL * 1024ULL * 1024ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    EXPECT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    return UniqueEngine(raw);
}

[[nodiscard]] warp_model_config_t make_model_cfg(const char* id = "fake-gemma") {
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.model_id = id;
    cfg.model_path = "/tmp/fake.warp";
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 4096U;
    cfg.max_chunk_tokens = 512U;
    cfg.eval_lm_head_micro_batch = 64U;
    cfg.target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
    return cfg;
}

[[nodiscard]] std::vector<warp_event_t>
drain_until_finished(warp_engine_t* eng, int efd, uint64_t expected_req_id, int timeout_ms = 2000) {
    std::vector<warp_event_t> collected;
    std::array<warp_event_t, 32> buf{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (std::chrono::steady_clock::now() < deadline) {
        std::memset(buf.data(), 0xA5, sizeof(buf));
        uint32_t got = 0U;
        EXPECT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, buf.data(),
                                    static_cast<uint32_t>(buf.size()), &got),
                  WARP_OK);
        if (got > 0U) {
            for (uint32_t i = 0U; i < got; ++i) {
                collected.push_back(buf[i]);
                if (buf[i].request_id == expected_req_id &&
                    (buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    return collected;
                }
            }
            continue;
        }
        pollfd pfd{};
        pfd.fd = efd;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1U, 100);
        if (rc > 0) {
            uint64_t cnt = 0ULL;
            while (::read(efd, &cnt, sizeof(cnt)) > 0) {
            }
        }
    }
    return collected;
}

TEST(C99EngineHostTest, FullLifecycleModelQueryResidencyCacheAndMetrics) {
    std::shared_ptr<FakeFacadeCounters> counters;
    UniqueEngine eng = make_fake_engine(counters);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);
    ASSERT_GE(efd, 0);
    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);
    ASSERT_GE(efd_b, 0);
    EXPECT_NE(efd_b, efd);

    // Initially 0 models loaded.
    uint32_t count = 99U;
    ASSERT_EQ(warp_models_query(eng.get(), nullptr, 0U, &count), WARP_OK);
    EXPECT_EQ(count, 0U);

    // Load model.
    const warp_model_config_t cfg = make_model_cfg("model-a");
    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, &load_res), WARP_OK);
    EXPECT_EQ(load_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(load_res.feasible, 1U);
    EXPECT_GT(load_res.vram_weights_bytes, 0ULL);

    // Reloading while loaded performs hot in-place reconfiguration (Phase 13).
    warp_model_config_t reconfig = cfg;
    reconfig.model_path = nullptr;
    reconfig.max_context_tokens = 8192U;
    EXPECT_EQ(warp_model_load(eng.get(), &reconfig, &load_res), WARP_OK);
    EXPECT_EQ(load_res.max_context_tokens, 8192U);
    EXPECT_EQ(load_res.feasible, 1U);

    // Query loaded model metadata.
    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_STREQ(info.model_id, "model-a");
    EXPECT_EQ(info.vocab_size, static_cast<uint32_t>(kFakeVocabSize));
    EXPECT_EQ(info.uses_mxfp8_lm_head, 1U);
    EXPECT_EQ(info.in_flight_requests, 0U);

    // Cache clear: unknown model -> NOT_FOUND, matching & NULL -> OK.
    EXPECT_EQ(warp_cache_clear(eng.get(), "missing"), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(warp_cache_clear(eng.get(), "model-a"), WARP_OK);
    EXPECT_EQ(warp_cache_clear(eng.get(), nullptr), WARP_OK);
    EXPECT_EQ(counters->cache_clears.load(), 2ULL);

    // Submit generation with top_logprobs = 4, answer_now, drain all events, release slabs.
    const std::array<int32_t, 4> prompt = {10, 20, 30, 40};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 42ULL;
    req.model_id = "model-a";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 12U;
    req.top_logprobs = 4U;
    req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
    ASSERT_EQ(warp_answer_now(eng.get(), 42ULL), WARP_OK);

    const std::vector<warp_event_t> events = drain_until_finished(eng.get(), efd, 42ULL);
    ASSERT_EQ(events.size(), 12U);
    for (size_t i = 0U; i < events.size(); ++i) {
        EXPECT_EQ(events[i].request_id, 42ULL);
        EXPECT_EQ(events[i].step_index, static_cast<uint32_t>(i));
        EXPECT_EQ(events[i].event_kind, static_cast<uint8_t>(WARP_EVENT_TOKEN));
        EXPECT_EQ(events[i].output_slab_kind, static_cast<uint8_t>(WARP_SLAB_TOP_LOGPROBS));
        EXPECT_EQ(events[i].top_logprobs_count, 4U);
        ASSERT_NE(events[i].output_slab_data, nullptr);
        ASSERT_EQ(warp_output_release(eng.get(), events[i].output_slab_handle), WARP_OK);
        // Double release must deterministically return WARP_ERR_INVALID_HANDLE.
        EXPECT_EQ(warp_output_release(eng.get(), events[i].output_slab_handle),
                  WARP_ERR_INVALID_HANDLE);
    }
    EXPECT_NE(events.back().flags & WARP_EVENT_FLAG_FINISHED, 0U);

    // Metrics reflect 0 live slabs/leases and non-zero decode steps.
    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.decode_steps, 12ULL);
    EXPECT_EQ(metrics.output_slabs_live, 0ULL);
    EXPECT_EQ(metrics.staging_leases_live, 0ULL);

    // Residency transitions: RAM_PARKED unsupported, VRAM_ACTIVE idempotent, UNLOADED succeeds.
    EXPECT_EQ(warp_model_set_residency(eng.get(), "missing", WARP_RESIDENCY_UNLOADED),
              WARP_ERR_NOT_FOUND);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "model-a", WARP_RESIDENCY_RAM_PARKED),
              WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "model-a", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "model-a", WARP_RESIDENCY_UNLOADED), WARP_OK);

    ASSERT_EQ(warp_models_query(eng.get(), nullptr, 0U, &count), WARP_OK);
    EXPECT_EQ(count, 0U);
}

TEST(C99EngineHostTest, SubmitOwnershipRetentionOnErrorAndGenerationalHandles) {
    std::shared_ptr<FakeFacadeCounters> counters;
    UniqueEngine eng = make_fake_engine(counters, /*spsc_capacity=*/64U, /*max_queue_depth=*/2U);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    warp_model_config_t cfg = make_model_cfg("model-own");
    cfg.max_batch = 2U;
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    const UniqueLlgTokenizer tok = make_minimal_llg_tokenizer();
    ASSERT_NE(tok, nullptr);

    // 1. Generational double-release and stale ABA checks on staging pool via C-ABI.
    warp_staging_lease_t lease1{};
    lease1.struct_size = sizeof(lease1);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 256ULL, &lease1), WARP_OK);
    EXPECT_NE(lease1.handle, 0ULL);
    EXPECT_NE(lease1.data, nullptr);
    ASSERT_EQ(warp_staging_release(eng.get(), lease1.handle), WARP_OK);
    EXPECT_EQ(warp_staging_release(eng.get(), lease1.handle), WARP_ERR_INVALID_HANDLE);

    warp_staging_lease_t lease2{};
    lease2.struct_size = sizeof(lease2);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 256ULL, &lease2), WARP_OK);
    EXPECT_NE(lease2.handle, lease1.handle);
    // Stale ABA handle from lease1 must fail without disturbing lease2.
    EXPECT_EQ(warp_staging_release(eng.get(), lease1.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(warp_staging_release(eng.get(), 0ULL), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(warp_output_release(eng.get(), 0ULL), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(warp_output_release(eng.get(), encode_handle(1U, 7U, 0U)), WARP_ERR_INVALID_HANDLE);

    // 2. Failed warp_submit MUST NOT consume staging lease or free grammar_matcher.
    LlgMatcher* retained_matcher = make_json_matcher(tok.get());
    ASSERT_NE(retained_matcher, nullptr);

    const std::array<int32_t, 2> bad_prompt = {10, kFakeVocabSize + 5};
    warp_request_t bad_req{};
    bad_req.struct_size = sizeof(bad_req);
    bad_req.task_kind = WARP_TASK_GENERATE;
    bad_req.request_id = 100ULL;
    bad_req.model_id = "model-own";
    bad_req.prompt_tokens = bad_prompt.data();
    bad_req.prompt_token_count = static_cast<uint32_t>(bad_prompt.size());
    bad_req.max_new_tokens = 4U;
    bad_req.top_p = 1.0F;
    bad_req.staging_lease_handle = lease2.handle;
    bad_req.grammar_matcher = retained_matcher;

    EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_INVALID_ARG);
    // Unknown model_id also retains ownership.
    const std::array<int32_t, 2> good_prompt = {10, 20};
    bad_req.prompt_tokens = good_prompt.data();
    bad_req.model_id = "wrong-model";
    EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_NOT_FOUND);

    // Caller still owns both lease2 and retained_matcher -> can release both cleanly!
    EXPECT_EQ(warp_staging_release(eng.get(), lease2.handle), WARP_OK);
    llg_free_matcher(retained_matcher);

    // 3. Successful warp_submit transfers ownership of both lease and grammar_matcher to engine.
    warp_staging_lease_t lease3{};
    lease3.struct_size = sizeof(lease3);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 512ULL, &lease3), WARP_OK);
    LlgMatcher* transferred_matcher = make_json_matcher(tok.get());
    ASSERT_NE(transferred_matcher, nullptr);

    counters->block_steps.store(true, std::memory_order_release);

    warp_request_t ok_req{};
    ok_req.struct_size = sizeof(ok_req);
    ok_req.task_kind = WARP_TASK_GENERATE;
    ok_req.request_id = 101ULL;
    ok_req.model_id = "model-own";
    ok_req.prompt_tokens = good_prompt.data();
    ok_req.prompt_token_count = static_cast<uint32_t>(good_prompt.size());
    ok_req.max_new_tokens = 3U;
    ok_req.top_p = 1.0F;
    ok_req.staging_lease_handle = lease3.handle;
    ok_req.grammar_matcher = transferred_matcher;
    ASSERT_EQ(warp_submit(eng.get(), &ok_req), WARP_OK);

    // Host MUST NOT release an in-flight lease now owned by the engine!
    EXPECT_EQ(warp_staging_release(eng.get(), lease3.handle), WARP_ERR_INVALID_HANDLE);

    // Fill live max_batch = 2: 2nd succeeds, 3rd returns WARP_REFUSED_CAPACITY immediately
    // without consuming its lease/matcher (Phase 13 Decision #1)!
    warp_request_t req2 = ok_req;
    req2.request_id = 102ULL;
    req2.staging_lease_handle = 0ULL;
    req2.grammar_matcher = nullptr;
    ASSERT_EQ(warp_submit(eng.get(), &req2), WARP_OK);

    warp_staging_lease_t lease4{};
    lease4.struct_size = sizeof(lease4);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 128ULL, &lease4), WARP_OK);
    LlgMatcher* cap_matcher = make_json_matcher(tok.get());
    warp_request_t req3 = ok_req;
    req3.request_id = 103ULL;
    req3.staging_lease_handle = lease4.handle;
    req3.grammar_matcher = cap_matcher;
    EXPECT_EQ(warp_submit(eng.get(), &req3), WARP_REFUSED_CAPACITY);
    // Caller retained lease4 and cap_matcher!
    EXPECT_EQ(warp_staging_release(eng.get(), lease4.handle), WARP_OK);
    llg_free_matcher(cap_matcher);

    // Unload while requests are in flight enters DRAINING_FOR_UNLOAD (closing admission
    // atomically while letting active requests finish), then unloads cleanly once drained!
    std::atomic<warp_status_t> unload_st{WARP_ERR_INTERNAL};
    std::thread unload_thread([&] {
        unload_st.store(warp_model_set_residency(eng.get(), "model-own", WARP_RESIDENCY_UNLOADED),
                        std::memory_order_release);
    });

    // Wait briefly for worker to process SetResidency and close admission gate.
    const auto drain_gate_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    warp_request_t req4 = req2;
    req4.request_id = 104ULL;
    warp_status_t gate_st = WARP_REFUSED_CAPACITY;
    while (std::chrono::steady_clock::now() < drain_gate_deadline) {
        gate_st = warp_submit(eng.get(), &req4);
        if (gate_st == WARP_ERR_BUSY) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(gate_st, WARP_ERR_BUSY);

    // Unblock worker and drain completions -> lease3/transferred_matcher freed and unload finishes.
    counters->block_steps.store(false, std::memory_order_release);
    (void)drain_until_finished(eng.get(), efd, 102ULL);
    unload_thread.join();
    EXPECT_EQ(unload_st.load(std::memory_order_acquire), WARP_OK);

    // Wait briefly for both requests to complete if 101 finished before/after 102.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    while (std::chrono::steady_clock::now() < deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
        if (m.staging_leases_live == 0ULL) {
            break;
        }
        std::array<warp_event_t, 16> tmp{};
        uint32_t got = 0U;
        (void)warp_drain_events(eng.get(), WARP_PIPELINE_A, tmp.data(), 16U, &got);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_EQ(m.staging_leases_live, 0ULL);
}

TEST(C99EngineHostTest, BackpressureCancelAndDestroyNeverDeadlockAndDropZeroEvents) {
    std::shared_ptr<FakeFacadeCounters> counters;
    OutputSlabPoolConfig small_slabs{
        .class0_slots = 32U,
        .class1_slots = 4U,
        .class2_slots = 4U,
    };
    UniqueEngine eng =
        make_fake_engine(counters, /*spsc_capacity=*/16U, /*max_queue_depth=*/16U, &small_slabs);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("bp-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // 1. Submit long request with staging lease + top_logprobs, deliberately DO NOT drain events
    //    so SPSC ring saturates and worker enters backpressure!
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 256ULL, &lease), WARP_OK);

    const std::array<int32_t, 2> prompt = {5, 6};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 777ULL;
    req.model_id = "bp-model";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 200U;
    req.top_logprobs = 2U;
    req.top_p = 1.0F;
    req.staging_lease_handle = lease.handle;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    // Wait until backpressure stall counter increments (ring saturated!).
    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    const auto stall_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < stall_deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
        if (metrics.spsc_backpressure_stalls > 0ULL) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(metrics.spsc_backpressure_stalls, 0ULL);

    // Call warp_cancel while SPSC ring is backpressured -> must execute on worker immediately!
    ASSERT_EQ(warp_cancel(eng.get(), 777ULL), WARP_OK);
    const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < cancel_deadline) {
        if (counters->last_cancelled_id.load(std::memory_order_acquire) == 777ULL) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(counters->last_cancelled_id.load(std::memory_order_acquire), 777ULL);

    // Now drain all buffered events and verify monotonic step_index (0 drops) + terminal cancel!
    const std::vector<warp_event_t> drained = drain_until_finished(eng.get(), efd, 777ULL);
    ASSERT_FALSE(drained.empty());
    bool saw_cancel = false;
    uint32_t expected_step = 0U;
    for (const warp_event_t& ev : drained) {
        if (ev.output_slab_handle != 0ULL) {
            EXPECT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
        }
        if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
            EXPECT_EQ(ev.step_index, expected_step);
            ++expected_step;
        } else if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_COMPLETE)) {
            EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_ERR_CANCELLED));
            EXPECT_EQ(ev.finish_reason, static_cast<uint8_t>(WARP_FINISH_CANCELLED));
            EXPECT_NE(ev.flags & WARP_EVENT_FLAG_FINISHED, 0U);
            saw_cancel = true;
        }
    }
    EXPECT_TRUE(saw_cancel);

    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.output_slabs_live, 0ULL);
    EXPECT_EQ(metrics.staging_leases_live, 0ULL);

    // 2. Saturate ring again and call warp_engine_destroy WITHOUT draining -> must not deadlock!
    warp_staging_lease_t lease2{};
    lease2.struct_size = sizeof(lease2);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 256ULL, &lease2), WARP_OK);
    req.request_id = 778ULL;
    req.staging_lease_handle = lease2.handle;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const uint64_t stalls_before = metrics.spsc_backpressure_stalls;
    const auto stall2_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < stall2_deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
        if (metrics.spsc_backpressure_stalls > stalls_before) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(metrics.spsc_backpressure_stalls, stalls_before);

    // Destroy immediately while ring is full and consumer never drains again.
    eng.reset();
}

TEST(C99EngineHostTest, ScoreForcedChunkStreamingOver4KiBSlabs) {
    std::shared_ptr<FakeFacadeCounters> counters;
    OutputSlabPoolConfig small_slabs{
        .class0_slots = 8U,
        .class1_slots = 4U,
        .class2_slots = 2U, // Only 2x 4KiB slabs -> forces slab backpressure & recycling!
    };
    UniqueEngine eng =
        make_fake_engine(counters, /*spsc_capacity=*/16U, /*max_queue_depth=*/16U, &small_slabs);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("score-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // 1200 tokens with prefix_hit = 16 -> 1183 targets -> 3 chunks (512, 512, 159) across 2 slabs.
    std::vector<int32_t> tokens(1200U);
    for (size_t i = 0U; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>(i % kFakeVocabSize);
    }

    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_SCORE_FORCED;
    req.request_id = 900ULL;
    req.model_id = "score-model";
    req.prompt_tokens = tokens.data();
    req.prompt_token_count = static_cast<uint32_t>(tokens.size());
    req.flags = WARP_REQ_FLAG_USE_PREFIX_CACHE;
    req.score_chunk_size = 512U;
    req.score_lm_head_micro_batch = 64U;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    std::vector<warp_score_entry_t> all_entries;
    uint32_t chunks_seen = 0U;
    bool finished = false;
    std::array<warp_event_t, 8> buf{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while (!finished && std::chrono::steady_clock::now() < deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(),
                                    static_cast<uint32_t>(buf.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            pollfd pfd{};
            pfd.fd = efd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1U, 100) > 0) {
                uint64_t cnt = 0ULL;
                while (::read(efd, &cnt, sizeof(cnt)) > 0) {
                }
            }
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = buf[i];
            EXPECT_EQ(ev.request_id, 900ULL);
            EXPECT_EQ(ev.event_kind, static_cast<uint8_t>(WARP_EVENT_SCORE_CHUNK));
            EXPECT_EQ(ev.output_slab_kind, static_cast<uint8_t>(WARP_SLAB_SCORE_CHUNK));
            EXPECT_EQ(ev.aux_u32, 16U);
            EXPECT_EQ(ev.step_index, static_cast<uint32_t>(all_entries.size()));
            EXPECT_EQ(ev.output_slab_bytes,
                      static_cast<uint32_t>(ev.top_logprobs_count) * sizeof(warp_score_entry_t));
            ASSERT_NE(ev.output_slab_data, nullptr);

            const auto* entries = static_cast<const warp_score_entry_t*>(ev.output_slab_data);
            for (uint16_t k = 0U; k < ev.top_logprobs_count; ++k) {
                all_entries.push_back(entries[k]);
            }
            ASSERT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
            ++chunks_seen;
            if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                EXPECT_EQ(ev.finish_reason, static_cast<uint8_t>(WARP_FINISH_STOP));
                finished = true;
            }
        }
    }

    EXPECT_TRUE(finished);
    EXPECT_EQ(chunks_seen, 3U);
    ASSERT_EQ(all_entries.size(), 1183U);
    EXPECT_FLOAT_EQ(all_entries.front().target_logprob, -0.25F);
    EXPECT_EQ(all_entries.front().argmax_id, 0);
    EXPECT_EQ(all_entries.back().argmax_id, static_cast<int32_t>(1182 % kFakeVocabSize));

    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.output_slabs_live, 0ULL);
}

TEST(C99EngineHostTest, FfiGuardCatchesSyntheticBadAllocAndExceptionsWithoutTerminate) {
    // Direct ffi_guard checks.
    EXPECT_EQ(ffi_guard([]() -> warp_status_t { throw std::bad_alloc(); }), WARP_ERR_OUT_OF_MEMORY);
    EXPECT_STREQ(last_error_message(), "out of memory");

    EXPECT_EQ(ffi_guard([]() -> warp_status_t { throw std::runtime_error("synthetic boom"); }),
              WARP_ERR_INTERNAL);
    EXPECT_STREQ(last_error_message(), "synthetic boom");

    EXPECT_EQ(ffi_guard([]() -> warp_status_t { throw 42; }), WARP_ERR_INTERNAL);

    // End-to-end through real extern "C" warp_model_load throwing std::bad_alloc.
    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 32U;
    opts.staging_pool_bytes = 1024ULL * 1024ULL;

    EngineTestHooks hooks{};
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    hooks.model_loader = [](const warp_model_config_t&, const scheduler::SchedulerConfig&,
                            const warp_prober_result_t&) -> ModelLoadOutcome {
        throw std::bad_alloc();
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    const warp_model_config_t cfg = make_model_cfg("oom-model");
    EXPECT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_ERR_OUT_OF_MEMORY);
}

TEST(C99EngineHostTest, DekkerEventFdCoalescesWritesAcrossStreamingBurst) {
    std::shared_ptr<FakeFacadeCounters> counters;
    UniqueEngine eng = make_fake_engine(counters, /*spsc_capacity=*/256U, /*max_queue_depth=*/16U);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("dekker-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // Phase 1: submit a 128-token burst while consumer is disarmed (never armed yet) -> Dekker
    // issues 0 write(efd) syscalls while pushing all 128 tokens into the 256-slot ring!
    constexpr uint32_t kBurstTokens = 128U;
    const std::array<int32_t, 2> prompt = {11, 12};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 554ULL;
    req.model_id = "dekker-model";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = kBurstTokens;
    req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const auto burst_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    while (std::chrono::steady_clock::now() < burst_deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
        if (metrics.decode_steps >= kBurstTokens) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(metrics.decode_steps, kBurstTokens);
    EXPECT_EQ(metrics.eventfd_writes_total, 0ULL);

    const std::vector<warp_event_t> burst_events = drain_until_finished(eng.get(), efd, 554ULL);
    ASSERT_EQ(burst_events.size(), kBurstTokens);
    for (uint32_t i = 0U; i < kBurstTokens; ++i) {
        EXPECT_EQ(burst_events[i].step_index, i);
    }

    // Phase 2: 2000-token streaming loop with poll(efd) + warp_drain_events -> 0 lost wakeups.
    constexpr uint32_t kTokens = 2000U;
    req.request_id = 555ULL;
    req.max_new_tokens = kTokens;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> events = drain_until_finished(eng.get(), efd, 555ULL, 5000);
    ASSERT_EQ(events.size(), kTokens);
    for (uint32_t i = 0U; i < kTokens; ++i) {
        EXPECT_EQ(events[i].request_id, 555ULL);
        EXPECT_EQ(events[i].step_index, i);
    }
    EXPECT_NE(events.back().flags & WARP_EVENT_FLAG_FINISHED, 0U);

    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    // Even across interactive polling, total writes must remain strictly below total events.
    EXPECT_LT(metrics.eventfd_writes_total, kBurstTokens + kTokens);
}

TEST(C99EngineHostTest, ScoreForcedCacheClearCancelZeroAndQueuedAnswerNow) {
    std::shared_ptr<FakeFacadeCounters> counters;
    OutputSlabPoolConfig tiny_score_slabs{
        .class0_slots = 8U,
        .class1_slots = 4U,
        .class2_slots = 1U, // Single 4 KiB slab forces backpressure after chunk 0!
    };
    UniqueEngine eng = make_fake_engine(counters, /*spsc_capacity=*/16U, /*max_queue_depth=*/16U,
                                        &tiny_score_slabs);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("score-ctrl-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    std::vector<int32_t> tokens(1200U);
    for (size_t i = 0U; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>(i % kFakeVocabSize);
    }

    // Reject score_chunk_size / score_lm_head_micro_batch > INT32_MAX or > max_logits_rows
    // before touching staging lease ownership.
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 256ULL, &lease), WARP_OK);

    warp_request_t invalid_score{};
    invalid_score.struct_size = sizeof(invalid_score);
    invalid_score.task_kind = WARP_TASK_SCORE_FORCED;
    invalid_score.request_id = 10ULL;
    invalid_score.model_id = "score-ctrl-model";
    invalid_score.prompt_tokens = tokens.data();
    invalid_score.prompt_token_count = static_cast<uint32_t>(tokens.size());
    invalid_score.staging_lease_handle = lease.handle;
    invalid_score.score_chunk_size = 0x80000000U;
    EXPECT_EQ(warp_submit(eng.get(), &invalid_score), WARP_ERR_INVALID_ARG);
    invalid_score.score_chunk_size = 512U;
    invalid_score.score_lm_head_micro_batch = 0x80000000U;
    EXPECT_EQ(warp_submit(eng.get(), &invalid_score), WARP_ERR_INVALID_ARG);
    invalid_score.score_lm_head_micro_batch = 65U; // > max_logits_rows (64)
    EXPECT_EQ(warp_submit(eng.get(), &invalid_score), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);

    // 1. Mid-backpressure warp_cache_clear + queued generation + warp_answer_now behind score.
    warp_request_t score_req{};
    score_req.struct_size = sizeof(score_req);
    score_req.task_kind = WARP_TASK_SCORE_FORCED;
    score_req.request_id = 50ULL;
    score_req.model_id = "score-ctrl-model";
    score_req.prompt_tokens = tokens.data();
    score_req.prompt_token_count = static_cast<uint32_t>(tokens.size());
    score_req.score_chunk_size = 512U;
    score_req.score_lm_head_micro_batch = 64U;
    ASSERT_EQ(warp_submit(eng.get(), &score_req), WARP_OK);

    // Wait until worker stalls on chunk 1 due to single 4 KiB slab exhaustion.
    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    const auto stall_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < stall_deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
        if (metrics.spsc_backpressure_stalls > 0ULL) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(metrics.spsc_backpressure_stalls, 0ULL);

    // Queue a generation request behind SCORE_FORCED and immediately send answer_now for it!
    const std::array<int32_t, 2> gen_prompt = {10, 20};
    warp_request_t gen_req{};
    gen_req.struct_size = sizeof(gen_req);
    gen_req.task_kind = WARP_TASK_GENERATE;
    gen_req.request_id = 51ULL;
    gen_req.model_id = "score-ctrl-model";
    gen_req.prompt_tokens = gen_prompt.data();
    gen_req.prompt_token_count = static_cast<uint32_t>(gen_prompt.size());
    gen_req.max_new_tokens = 4U;
    gen_req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);
    ASSERT_EQ(warp_answer_now(eng.get(), 51ULL), WARP_OK);
    ASSERT_EQ(warp_answer_now(eng.get(), 999999ULL), WARP_OK);

    // Issue warp_cache_clear concurrently while worker is backpressured inside SCORE_FORCED.
    std::atomic<warp_status_t> clear_status{WARP_ERR_INTERNAL};
    std::atomic<bool> clear_done{false};
    std::thread clear_thread([&] {
        clear_status.store(warp_cache_clear(eng.get(), "score-ctrl-model"),
                           std::memory_order_release);
        clear_done.store(true, std::memory_order_release);
    });

    // Drain all events for score request 50 and generation request 51 while releasing slabs.
    bool score_done = false;
    bool gen_done = false;
    std::vector<warp_event_t> gen_events;
    std::array<warp_event_t, 8> buf{};
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((!score_done || !gen_done) && std::chrono::steady_clock::now() < drain_deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(),
                                    static_cast<uint32_t>(buf.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            if (buf[i].output_slab_handle != 0ULL) {
                ASSERT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
            }
            if (buf[i].request_id == 50ULL && (buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                score_done = true;
            } else if (buf[i].request_id == 51ULL) {
                gen_events.push_back(buf[i]);
                if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    gen_done = true;
                }
            }
        }
    }
    clear_thread.join();

    EXPECT_TRUE(score_done);
    EXPECT_TRUE(gen_done);
    EXPECT_TRUE(clear_done.load(std::memory_order_acquire));
    EXPECT_EQ(clear_status.load(std::memory_order_acquire), WARP_OK);
    EXPECT_FALSE(counters->cache_clear_called_during_score.load(std::memory_order_acquire));
    EXPECT_EQ(counters->cache_clears.load(std::memory_order_acquire), 1ULL);

    ASSERT_EQ(gen_events.size(), 4U);
    for (const warp_event_t& ev : gen_events) {
        EXPECT_EQ(ev.reasoning_phase, static_cast<uint8_t>(WARP_PHASE_ANSWER));
    }

    // 2. warp_cancel(eng, 0ULL) must cancel an active SCORE_FORCED with request_id == 0ULL.
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    const uint64_t stalls_before = metrics.spsc_backpressure_stalls;
    score_req.request_id = 0ULL;
    ASSERT_EQ(warp_submit(eng.get(), &score_req), WARP_OK);

    // Wait until chunk 0 has acquired the sole 4 KiB slab AND chunk 1 has stalled inside on_chunk.
    const auto stall0_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < stall0_deadline) {
        ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
        if (metrics.output_slabs_live == 1ULL && metrics.spsc_backpressure_stalls > stalls_before) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(metrics.output_slabs_live, 1ULL);
    ASSERT_GT(metrics.spsc_backpressure_stalls, stalls_before);

    ASSERT_EQ(warp_cancel(eng.get(), 0ULL), WARP_OK);

    const std::vector<warp_event_t> cancel0_events = drain_until_finished(eng.get(), efd, 0ULL);
    ASSERT_FALSE(cancel0_events.empty());
    uint32_t score_chunks = 0U;
    for (const warp_event_t& ev : cancel0_events) {
        EXPECT_EQ(ev.request_id, 0ULL);
        if (ev.output_slab_handle != 0ULL) {
            EXPECT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
        }
        if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_SCORE_CHUNK)) {
            ++score_chunks;
        }
    }
    EXPECT_EQ(score_chunks, 1U);
    EXPECT_EQ(cancel0_events.back().event_kind, static_cast<uint8_t>(WARP_EVENT_COMPLETE));
    EXPECT_EQ(cancel0_events.back().status, static_cast<uint32_t>(WARP_ERR_CANCELLED));
    EXPECT_EQ(cancel0_events.back().finish_reason, static_cast<uint8_t>(WARP_FINISH_CANCELLED));
    EXPECT_NE(cancel0_events.back().flags & WARP_EVENT_FLAG_FINISHED, 0U);

    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.output_slabs_live, 0ULL);
}

TEST(C99EngineHostTest, MidBurstFfEosMaxNewTokensAndTerminalCompleteMapping) {
    class FfBurstFacade final : public scheduler::PipeAEngineFacade {
      public:
        FfBurstFacade() {
            info_.model_id = "ff-burst-model";
            info_.vocab_size = kFakeVocabSize;
            info_.hidden_size = 256;
            info_.num_layers = 4;
            info_.max_context_tokens = 128;
            dialect_.eos_token_ids = {1};
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            Pending p{};
            p.request_id = req.request_id;
            p.max_new_tokens = req.max_new_tokens;
            p.burst = req.prompt_tokens;
            if (req.request_id == 300ULL) {
                p.emit_empty_terminal = true;
            } else {
                const warp_status_t st = p.sampler.init(info_.vocab_size, req.sampling, dialect_,
                                                        req.reasoning, req.max_new_tokens, {});
                if (st != WARP_OK) {
                    return st;
                }
            }
            queue_.push_back(std::move(p));
            return WARP_OK;
        }

        warp_status_t step(const scheduler::StepCallback& on_event) override {
            if (queue_.empty()) {
                return WARP_OK;
            }
            Pending cur = std::move(queue_.front());
            queue_.pop_front();

            std::vector<scheduler::StepEvent> events;
            if (cur.emit_empty_terminal) {
                scheduler::StepEvent fin{};
                fin.request_id = cur.request_id;
                fin.token_id = -1;
                fin.is_finished = true;
                fin.status = WARP_OK;
                fin.finish_reason = WARP_FINISH_LENGTH;
                events.push_back(fin);
            } else {
                uint64_t step_idx = 0ULL;
                const bool ff_finished = scheduler::consume_ff_burst_tokens(
                    cur.request_id, cur.burst, cur.sampler, step_idx, events);
                if (!ff_finished) {
                    // Would only run if ff_tokens did NOT terminate early.
                    sampling::SamplingTokenResult tail{};
                    tail.sampled_id = 90;
                    tail.sampled_logprob = -0.1F;
                    scheduler::StepEvent tev =
                        cur.sampler.consume_gpu_result(cur.request_id, tail, false);
                    tev.is_finished = true;
                    tev.finish_reason = WARP_FINISH_LENGTH;
                    events.push_back(tev);
                }
            }
            for (const scheduler::StepEvent& ev : events) {
                on_event(ev);
            }
            return WARP_OK;
        }

        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            while (!queue_.empty()) {
                if (const warp_status_t st = step(on_event); st != WARP_OK) {
                    return st;
                }
            }
            return WARP_OK;
        }
        warp_status_t cancel(uint64_t) override { return WARP_OK; }
        warp_status_t answer_now(uint64_t) override { return WARP_OK; }
        warp_status_t clear_cache() override { return WARP_OK; }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                                   scheduler::ForcedScoreResult&) override {
            return WARP_ERR_UNSUPPORTED;
        }
        scheduler::EngineMetrics metrics() const override { return {}; }
        const scheduler::EngineModelInfo& model_info() const override { return info_; }
        const sampling::ReasoningDialect& dialect() const override { return dialect_; }

      private:
        struct Pending {
            uint64_t request_id = 0ULL;
            int32_t max_new_tokens = 0;
            std::vector<int32_t> burst;
            sampling::PhaseSamplerHost sampler;
            bool emit_empty_terminal = false;
        };

        scheduler::EngineModelInfo info_{};
        sampling::ReasoningDialect dialect_{};
        std::deque<Pending> queue_;
    };

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 1024ULL * 1024ULL;

    EngineTestHooks hooks{};
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    hooks.model_loader = [](const warp_model_config_t&, const scheduler::SchedulerConfig&,
                            const warp_prober_result_t&) {
        ModelLoadOutcome outcome{};
        outcome.facade = std::make_unique<FfBurstFacade>();
        outcome.status = WARP_OK;
        return outcome;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("ff-burst-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // 1. Mid-burst EOS (token 1 at index 2 of 5): stops immediately, strictly 1 FINISHED event.
    const std::array<int32_t, 5> eos_burst = {65, 66, 1, 67, 68};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 100ULL;
    req.model_id = "ff-burst-model";
    req.prompt_tokens = eos_burst.data();
    req.prompt_token_count = static_cast<uint32_t>(eos_burst.size());
    req.max_new_tokens = 10U;
    req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> eos_evs = drain_until_finished(eng.get(), efd, 100ULL);
    ASSERT_EQ(eos_evs.size(), 3U);
    EXPECT_EQ(eos_evs[0].token_id, 65);
    EXPECT_EQ(eos_evs[0].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(eos_evs[1].token_id, 66);
    EXPECT_EQ(eos_evs[1].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(eos_evs[2].token_id, 1);
    EXPECT_NE(eos_evs[2].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(eos_evs[2].finish_reason, static_cast<uint8_t>(WARP_FINISH_STOP));

    // 2. Mid-burst max_new_tokens (3 of 5): stops immediately, strictly 1 FINISHED event.
    const std::array<int32_t, 5> len_burst = {70, 71, 72, 73, 74};
    req.request_id = 200ULL;
    req.prompt_tokens = len_burst.data();
    req.prompt_token_count = static_cast<uint32_t>(len_burst.size());
    req.max_new_tokens = 3U;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> len_evs = drain_until_finished(eng.get(), efd, 200ULL);
    ASSERT_EQ(len_evs.size(), 3U);
    EXPECT_EQ(len_evs[0].token_id, 70);
    EXPECT_EQ(len_evs[0].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(len_evs[1].token_id, 71);
    EXPECT_EQ(len_evs[1].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(len_evs[2].token_id, 72);
    EXPECT_NE(len_evs[2].flags & WARP_EVENT_FLAG_FINISHED, 0U);
    EXPECT_EQ(len_evs[2].finish_reason, static_cast<uint8_t>(WARP_FINISH_LENGTH));

    // 3. Terminal StepEvent with status == WARP_OK && token_id < 0 maps to WARP_EVENT_COMPLETE.
    req.request_id = 300ULL;
    req.max_new_tokens = 1U;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> term_evs = drain_until_finished(eng.get(), efd, 300ULL);
    ASSERT_EQ(term_evs.size(), 1U);
    EXPECT_EQ(term_evs[0].event_kind, static_cast<uint8_t>(WARP_EVENT_COMPLETE));
    EXPECT_EQ(term_evs[0].token_id, -1);
    EXPECT_EQ(term_evs[0].status, static_cast<uint32_t>(WARP_OK));
    EXPECT_EQ(term_evs[0].finish_reason, static_cast<uint8_t>(WARP_FINISH_LENGTH));
    EXPECT_NE(term_evs[0].flags & WARP_EVENT_FLAG_FINISHED, 0U);
}

TEST(C99EngineHostTest, StagedZeroCopyPromptAndIsolatedCapacityReject) {
    struct ZeroCopyInspectState {
        std::atomic<const int32_t*> last_view_ptr{nullptr};
        std::atomic<size_t> last_view_len{0U};
        std::atomic<size_t> last_vec_len{999U};
        std::atomic<uint64_t> reject_req_id{0ULL};
    };

    class ZeroCopyCapacityFacade final : public scheduler::PipeAEngineFacade {
      public:
        explicit ZeroCopyCapacityFacade(std::shared_ptr<ZeroCopyInspectState> state)
            : state_(std::move(state)) {
            info_.model_id = "zc-model";
            info_.vocab_size = kFakeVocabSize;
            info_.hidden_size = 256;
            info_.num_layers = 4;
            info_.max_context_tokens = 256;
            dialect_.eos_token_ids = {1};
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            state_->last_view_ptr.store(req.prompt_tokens_view.data(), std::memory_order_release);
            state_->last_view_len.store(req.prompt_tokens_view.size(), std::memory_order_release);
            state_->last_vec_len.store(req.prompt_tokens.size(), std::memory_order_release);
            const std::span<const int32_t> span = req.prompt_span();
            slots_.push_back(Slot{
                .request_id = req.request_id,
                .first_token = span.empty() ? -1 : span.front(),
                .max_new_tokens = req.max_new_tokens,
            });
            return WARP_OK;
        }

        warp_status_t step(const scheduler::StepCallback& on_event) override {
            const uint64_t reject_id = state_->reject_req_id.load(std::memory_order_acquire);
            for (auto it = slots_.begin(); it != slots_.end();) {
                if (it->request_id == reject_id) {
                    scheduler::StepEvent ev{};
                    ev.request_id = it->request_id;
                    ev.token_id = -1;
                    ev.status = WARP_REFUSED_CAPACITY;
                    ev.is_finished = true;
                    ev.finish_reason = WARP_FINISH_ERROR;
                    on_event(ev);
                    it = slots_.erase(it);
                    continue;
                }
                ++it->generated;
                const bool done = (it->generated >= it->max_new_tokens);
                scheduler::StepEvent ev{};
                ev.request_id = it->request_id;
                ev.token_id = it->first_token + it->generated;
                ev.status = WARP_OK;
                ev.is_finished = done;
                ev.finish_reason = done ? WARP_FINISH_LENGTH : WARP_FINISH_NONE;
                on_event(ev);
                if (done) {
                    it = slots_.erase(it);
                } else {
                    ++it;
                }
            }
            return WARP_OK;
        }

        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            while (!slots_.empty()) {
                if (const warp_status_t st = step(on_event); st != WARP_OK) {
                    return st;
                }
            }
            return WARP_OK;
        }
        warp_status_t cancel(uint64_t) override { return WARP_OK; }
        warp_status_t answer_now(uint64_t) override { return WARP_OK; }
        warp_status_t clear_cache() override { return WARP_OK; }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                                   scheduler::ForcedScoreResult&) override {
            return WARP_ERR_UNSUPPORTED;
        }
        scheduler::EngineMetrics metrics() const override { return {}; }
        const scheduler::EngineModelInfo& model_info() const override { return info_; }
        const sampling::ReasoningDialect& dialect() const override { return dialect_; }

      private:
        struct Slot {
            uint64_t request_id = 0ULL;
            int32_t first_token = 0;
            int32_t max_new_tokens = 0;
            int32_t generated = 0;
        };

        std::shared_ptr<ZeroCopyInspectState> state_;
        scheduler::EngineModelInfo info_{};
        sampling::ReasoningDialect dialect_{};
        std::deque<Slot> slots_;
    };

    auto state = std::make_shared<ZeroCopyInspectState>();
    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 1024ULL * 1024ULL;

    EngineTestHooks hooks{};
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    hooks.model_loader = [state](const warp_model_config_t&, const scheduler::SchedulerConfig&,
                                 const warp_prober_result_t&) {
        ModelLoadOutcome outcome{};
        outcome.facade = std::make_unique<ZeroCopyCapacityFacade>(state);
        outcome.status = WARP_OK;
        return outcome;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("zc-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // 1. Staged zero-copy prompt inside leased buffer avoids copying into GenerationRequest::prompt_tokens.
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 16ULL * sizeof(int32_t), &lease), WARP_OK);
    auto* staged_tokens = static_cast<int32_t*>(lease.data);
    staged_tokens[0] = 40;
    staged_tokens[1] = 41;
    staged_tokens[2] = 42;

    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 801ULL;
    req.model_id = "zc-model";
    req.prompt_tokens = staged_tokens;
    req.prompt_token_count = 3U;
    req.max_new_tokens = 2U;
    req.top_p = 1.0F;
    req.staging_lease_handle = lease.handle;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> zc_evs = drain_until_finished(eng.get(), efd, 801ULL);
    ASSERT_EQ(zc_evs.size(), 2U);
    EXPECT_EQ(zc_evs[0].token_id, 41);
    EXPECT_EQ(zc_evs[1].token_id, 42);
    EXPECT_EQ(state->last_view_ptr.load(std::memory_order_acquire), staged_tokens);
    EXPECT_EQ(state->last_view_len.load(std::memory_order_acquire), 3U);
    EXPECT_EQ(state->last_vec_len.load(std::memory_order_acquire), 0U);

    // 2. Per-request WARP_REFUSED_CAPACITY error isolates rejected request without failing healthy one.
    state->reject_req_id.store(803ULL, std::memory_order_release);

    warp_staging_lease_t lease_reject{};
    lease_reject.struct_size = sizeof(lease_reject);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 16ULL * sizeof(int32_t), &lease_reject), WARP_OK);
    auto* reject_tokens = static_cast<int32_t*>(lease_reject.data);
    reject_tokens[0] = 10;

    const std::array<int32_t, 2> healthy_prompt = {50, 51};
    warp_request_t healthy_req = req;
    healthy_req.request_id = 802ULL;
    healthy_req.prompt_tokens = healthy_prompt.data();
    healthy_req.prompt_token_count = 2U;
    healthy_req.max_new_tokens = 3U;
    healthy_req.staging_lease_handle = 0ULL;

    warp_request_t reject_req = req;
    reject_req.request_id = 803ULL;
    reject_req.prompt_tokens = reject_tokens;
    reject_req.prompt_token_count = 1U;
    reject_req.max_new_tokens = 3U;
    reject_req.staging_lease_handle = lease_reject.handle;

    ASSERT_EQ(warp_submit(eng.get(), &healthy_req), WARP_OK);
    ASSERT_EQ(warp_submit(eng.get(), &reject_req), WARP_OK);

    bool healthy_done = false;
    bool reject_done = false;
    uint32_t healthy_tokens = 0U;
    std::array<warp_event_t, 16> buf{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((!healthy_done || !reject_done) && std::chrono::steady_clock::now() < deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(), 16U, &got), WARP_OK);
        if (got == 0U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            if (buf[i].request_id == 802ULL) {
                EXPECT_EQ(buf[i].status, static_cast<uint32_t>(WARP_OK));
                EXPECT_EQ(buf[i].event_kind, static_cast<uint8_t>(WARP_EVENT_TOKEN));
                ++healthy_tokens;
                if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    healthy_done = true;
                }
            } else if (buf[i].request_id == 803ULL) {
                EXPECT_EQ(buf[i].event_kind, static_cast<uint8_t>(WARP_EVENT_ERROR));
                EXPECT_EQ(buf[i].status, static_cast<uint32_t>(WARP_REFUSED_CAPACITY));
                EXPECT_NE(buf[i].flags & WARP_EVENT_FLAG_FINISHED, 0U);
                reject_done = true;
            }
        }
    }
    EXPECT_TRUE(healthy_done);
    EXPECT_TRUE(reject_done);
    EXPECT_EQ(healthy_tokens, 3U);

    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.staging_leases_live, 0ULL);
}

// ============================================================================
// Phase 12: Multi-Model Coexistence, Classify Slabs, P0-System1, & RAM Parking
// ============================================================================

struct HostMockResidencyEnv {
    vmm_test::FakeVmmDriver driver;
    StreamQuiescer quiescer;
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    HostPinnedBudgetTracker tracker;
    std::mutex mu;
    std::unordered_map<VmmPhysHandle, std::vector<std::byte>> phys_mem;

    HostMockResidencyEnv()
        : quiescer(driver.make_ops()), reservoir(vmm_test::create_reservoir_or_fail(driver, 32ULL)),
          tracker(128ULL * kMiB, 1ULL, []() noexcept { return 0ULL; }) {}

    [[nodiscard]] ResidencyOps make_ops() noexcept {
        return ResidencyOps{
            .ctx = reinterpret_cast<ResidencyOpsContext*>(this),
            .quiesce_fn = &thunk_quiesce,
            .copy_d2h_fn = &thunk_d2h,
            .copy_h2d_fn = &thunk_h2d,
            .reserve_mlocked_fn = &thunk_reserve_mlocked,
        };
    }

    [[nodiscard]] HostMlockOps make_mlock_ops() noexcept {
        HostMlockOps ops{};
        ops.mlock_fn = [](HostMlockContext*, const std::byte*, size_t) noexcept { return 0; };
        ops.munlock_fn = [](HostMlockContext*, const std::byte*, size_t) noexcept { return 0; };
        ops.munmap_fn = [](HostMlockContext*, std::byte* addr, size_t len) noexcept {
            return ::munmap(addr, len);
        };
        ops.query_rlimit_memlock = [](HostMlockContext*) noexcept {
            return std::numeric_limits<uint64_t>::max();
        };
        ops.query_vm_lck = [](HostMlockContext*) -> uint64_t { return 0ULL; };
        return ops;
    }

    void write_weight_tag(const VirtualArena& arena, uint32_t tag) {
        const std::scoped_lock lock(mu);
        for (size_t p = 0U; p < arena.usable_pages(); ++p) {
            const VmmPhysHandle h = arena.page_handle(p);
            std::vector<std::byte>& page = phys_mem[h];
            page.resize(kVmmPageBytes, std::byte{0x5A});
            std::memcpy(page.data(), &tag, sizeof(tag));
        }
    }

    [[nodiscard]] uint32_t read_weight_tag(const VirtualArena& arena) {
        const std::scoped_lock lock(mu);
        if (arena.usable_pages() == 0U) {
            return 0U;
        }
        const VmmPhysHandle h = arena.page_handle(0U);
        const auto it = phys_mem.find(h);
        if (it == phys_mem.end() || it->second.size() < sizeof(uint32_t)) {
            return 0U;
        }
        uint32_t tag = 0U;
        std::memcpy(&tag, it->second.data(), sizeof(tag));
        return tag;
    }

  private:
    static HostMockResidencyEnv* self(ResidencyOpsContext* ctx) noexcept {
        return reinterpret_cast<HostMockResidencyEnv*>(ctx);
    }

    static warp_status_t thunk_quiesce(ResidencyOpsContext* ctx) noexcept {
        return self(ctx)->quiescer.quiesce_and_run([]() noexcept { return WARP_OK; });
    }

    static warp_status_t thunk_d2h(ResidencyOpsContext* ctx, std::byte* dst, VmmDevicePtr src_va,
                                   size_t bytes) noexcept {
        HostMockResidencyEnv* env = self(ctx);
        const std::scoped_lock lock(env->mu);
        const size_t pages = bytes / kVmmPageBytes;
        for (size_t p = 0U; p < pages; ++p) {
            const auto h = env->driver.mapping_handle(src_va + (p * kVmmPageBytes));
            if (!h.has_value()) {
                return WARP_ERR_CUDA;
            }
            const auto it = env->phys_mem.find(*h);
            if (it == env->phys_mem.end() || it->second.size() != kVmmPageBytes) {
                return WARP_ERR_INTERNAL;
            }
            std::memcpy(dst + (p * kVmmPageBytes), it->second.data(), kVmmPageBytes);
        }
        return WARP_OK;
    }

    static warp_status_t thunk_h2d(ResidencyOpsContext* ctx, VmmDevicePtr dst_va,
                                   const std::byte* src, size_t bytes) noexcept {
        HostMockResidencyEnv* env = self(ctx);
        const std::scoped_lock lock(env->mu);
        const size_t pages = bytes / kVmmPageBytes;
        for (size_t p = 0U; p < pages; ++p) {
            const auto h = env->driver.mapping_handle(dst_va + (p * kVmmPageBytes));
            if (!h.has_value()) {
                return WARP_ERR_CUDA;
            }
            std::vector<std::byte>& page = env->phys_mem[*h];
            page.resize(kVmmPageBytes, std::byte{0xDD});
            std::memcpy(page.data(), src + (p * kVmmPageBytes), kVmmPageBytes);
        }
        return WARP_OK;
    }

    static HostMlockedOutcome thunk_reserve_mlocked(ResidencyOpsContext* ctx, size_t bytes) {
        HostMockResidencyEnv* env = self(ctx);
        const HostMlockOps mops = env->make_mlock_ops();
        return env->tracker.reserve_mlocked(bytes, &mops);
    }
};

struct MockClassifyCounters {
    std::atomic<uint64_t> runs{0ULL};
    std::atomic<uint64_t> parked_cb{0ULL};
    std::atomic<uint64_t> reactivated_cb{0ULL};
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool gate_enabled = false;
    uint64_t runs_entered = 0ULL;
    uint64_t runs_allowed = 0ULL;
    std::mutex order_mu;
    std::vector<std::string> exec_order;
};

class MockClassifyFacade final : public ClassifyModelFacade {
  public:
    static constexpr uint32_t kNumClasses = 255U;
    static constexpr size_t kArenaPages = 2U;
    static constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
    static constexpr uint32_t kWeightTag = 0x12345678U;

    MockClassifyFacade(HostMockResidencyEnv* env, std::shared_ptr<MockClassifyCounters> counters)
        : env_(env), counters_(std::move(counters)) {
        spec_.vocab_size = kFakeVocabSize;
        spec_.hidden_size = 2560U;
        spec_.num_layers = 32U;
        spec_.max_context_tokens = 256U;
        spec_.num_readout_classes = kNumClasses;
        spec_.vram_weights_bytes = kArenaBytes;
        spec_.pinned_ram_bytes = 64ULL * kMiB;
        spec_.active_weight_bytes_per_token = kArenaBytes;
        spec_.readout_temperature = 1.3302962111834522;

        if (env_ != nullptr) {
            auto out = VirtualArena::create(*env_->reservoir, env_->quiescer,
                                            VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                               .trailing_guard_pages = 1U,
                                                               .internal_guard_pages = {}});
            EXPECT_TRUE(out.ok());
            arena_ = std::move(*out.value);
            EXPECT_EQ(arena_.map_range(0U, kArenaPages), WARP_OK);
            env_->write_weight_tag(arena_, kWeightTag);
        }
    }

    ~MockClassifyFacade() noexcept override = default;

    [[nodiscard]] ClassifyModelSpec spec() const noexcept override { return spec_; }

    [[nodiscard]] VirtualArena* weight_arena() noexcept override {
        return arena_.valid() ? &arena_ : nullptr;
    }

    void on_weights_parked() noexcept override {
        counters_->parked_cb.fetch_add(1ULL, std::memory_order_relaxed);
    }

    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override {
        counters_->reactivated_cb.fetch_add(1ULL, std::memory_order_relaxed);
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t run_classify(const ClassifyRunInput& input,
                                             std::vector<float>& out_logits) noexcept override {
        {
            std::unique_lock lock(counters_->gate_mu);
            const uint64_t my_seq = ++counters_->runs_entered;
            counters_->gate_cv.notify_all();
            counters_->gate_cv.wait(lock, [&]() noexcept {
                return !counters_->gate_enabled || counters_->runs_allowed >= my_seq;
            });
        }
        counters_->runs.fetch_add(1ULL, std::memory_order_relaxed);
        {
            const std::scoped_lock lock(counters_->order_mu);
            counters_->exec_order.emplace_back("classify");
        }
        const uint32_t tag = (env_ != nullptr) ? env_->read_weight_tag(arena_) : kWeightTag;
        const float tag_bias = (tag == kWeightTag) ? 1.0F : -999.0F;
        const size_t q_count = input.markers.size();
        out_logits.resize(q_count * kNumClasses);
        for (size_t q = 0U; q < q_count; ++q) {
            const int32_t marker_pos = input.markers[q];
            const int32_t marker_tok = input.tokens[static_cast<size_t>(marker_pos)];
            for (uint32_t c = 0U; c < kNumClasses; ++c) {
                out_logits[(q * kNumClasses) + c] =
                    tag_bias + (0.01F * static_cast<float>(marker_tok)) +
                    (0.001F * static_cast<float>(c)) + (0.1F * static_cast<float>(q));
            }
        }
        return WARP_OK;
    }

  private:
    HostMockResidencyEnv* env_ = nullptr;
    std::shared_ptr<MockClassifyCounters> counters_;
    ClassifyModelSpec spec_{};
    VirtualArena arena_;
};

[[nodiscard]] uint64_t stage_classify_payload(warp_engine_t* eng, warp_classify_mode_t mode,
                                              std::span<const int32_t> tokens,
                                              std::span<const int32_t> seq_offsets,
                                              std::span<const int32_t> seg_lengths,
                                              std::span<const int32_t> markers,
                                              warp_staging_lease_t& out_lease) {
    const uint64_t hdr_sz = sizeof(warp_classify_payload_header_t);
    const uint64_t tok_sz = tokens.size() * sizeof(int32_t);
    const uint64_t seq_sz = seq_offsets.size() * sizeof(int32_t);
    const uint64_t seg_sz =
        (mode == WARP_CLASSIFY_MODE_ISOLATED) ? (seg_lengths.size() * sizeof(int32_t)) : 0ULL;
    const uint64_t mrk_sz = markers.size() * sizeof(int32_t);
    const uint64_t total_bytes = hdr_sz + tok_sz + seq_sz + seg_sz + mrk_sz;

    out_lease = {};
    out_lease.struct_size = sizeof(out_lease);
    EXPECT_EQ(warp_staging_acquire(eng, total_bytes, &out_lease), WARP_OK);
    if (out_lease.data == nullptr) {
        return 0ULL;
    }

    std::memset(out_lease.data, 0xA5, static_cast<size_t>(total_bytes));
    const auto tok_off = static_cast<uint32_t>(hdr_sz);
    const auto seq_off = static_cast<uint32_t>(tok_off + tok_sz);
    const uint32_t seg_off =
        (mode == WARP_CLASSIFY_MODE_ISOLATED) ? static_cast<uint32_t>(seq_off + seq_sz) : 0U;
    const uint32_t mrk_off = (mode == WARP_CLASSIFY_MODE_ISOLATED)
                                 ? static_cast<uint32_t>(seg_off + seg_sz)
                                 : static_cast<uint32_t>(seq_off + seq_sz);

    warp_classify_payload_header_t hdr{};
    hdr.struct_size = sizeof(hdr);
    hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
    hdr.mode = static_cast<uint32_t>(mode);
    hdr.total_tokens = static_cast<uint32_t>(tokens.size());
    hdr.num_questions = static_cast<uint32_t>(markers.size());
    hdr.num_seqs_or_units =
        seq_offsets.empty() ? 0U : static_cast<uint32_t>(seq_offsets.size() - 1U);
    hdr.num_segments =
        (mode == WARP_CLASSIFY_MODE_ISOLATED) ? static_cast<uint32_t>(seg_lengths.size()) : 0U;
    hdr.tokens_byte_offset = tok_off;
    hdr.seq_offsets_byte_offset = seq_off;
    hdr.seg_lengths_byte_offset = seg_off;
    hdr.markers_byte_offset = mrk_off;
    hdr.reserved = 0U;

    auto* base = static_cast<std::byte*>(out_lease.data);
    std::memcpy(base, &hdr, sizeof(hdr));
    if (tok_sz > 0ULL) {
        std::memcpy(base + tok_off, tokens.data(), static_cast<size_t>(tok_sz));
    }
    if (seq_sz > 0ULL) {
        std::memcpy(base + seq_off, seq_offsets.data(), static_cast<size_t>(seq_sz));
    }
    if (seg_sz > 0ULL) {
        std::memcpy(base + seg_off, seg_lengths.data(), static_cast<size_t>(seg_sz));
    }
    if (mrk_sz > 0ULL) {
        std::memcpy(base + mrk_off, markers.data(), static_cast<size_t>(mrk_sz));
    }
    return out_lease.handle;
}

TEST(C99EngineHostTest, MultiModelCoexistenceClassifySlabsAndRamParkingRoundTrip) {
    HostMockResidencyEnv res_env;
    auto chat_counters = std::make_shared<FakeFacadeCounters>();
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.max_queue_depth = 32U;
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.model_loader = [&res_env, chat_counters, cls_counters](
                             const warp_model_config_t& cfg, const scheduler::SchedulerConfig&,
                             const warp_prober_result_t&) -> ModelLoadOutcome {
        const std::string_view id(cfg.model_id);
        if (id.starts_with("cls-")) {
            return ModelLoadOutcome{
                .facade = nullptr,
                .classify_facade = std::make_unique<MockClassifyFacade>(&res_env, cls_counters),
                .vram_kv_budget_bytes = 0ULL,
                .pinned_ram_bytes = 64ULL * kMiB,
                .status = WARP_OK,
                .error = {},
            };
        }
        return ModelLoadOutcome{
            .facade = std::make_unique<FakePipeAFacade>(cfg.model_id, chat_counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 4ULL * kGiB,
            .pinned_ram_bytes = 128ULL * kMiB,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    // 1. Load 1 chat model + 1 classify model simultaneously; verify hot reconfig & CPU-only
    //    DRY_RUN work cleanly (Phase 13).
    const warp_model_config_t chat_cfg = make_model_cfg("chat-a");
    const warp_model_config_t cls_cfg = make_model_cfg("cls-b");
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_load(eng.get(), &cls_cfg, nullptr), WARP_OK);

    warp_model_load_result_t dry_res{};
    dry_res.struct_size = sizeof(dry_res);
    warp_model_config_t dry_reconfig = chat_cfg;
    dry_reconfig.model_path = nullptr;
    dry_reconfig.flags = WARP_MODEL_FLAG_DRY_RUN;
    EXPECT_EQ(warp_model_load(eng.get(), &dry_reconfig, &dry_res), WARP_OK);
    EXPECT_EQ(dry_res.feasible, 1U);

    warp_model_config_t dry_missing = make_model_cfg("cls-dry");
    dry_missing.flags = WARP_MODEL_FLAG_DRY_RUN;
    EXPECT_EQ(warp_model_load(eng.get(), &dry_missing, &dry_res), WARP_ERR_NOT_FOUND);

    std::array<warp_model_info_t, 4> infos{};
    for (warp_model_info_t& info : infos) {
        info.struct_size = sizeof(info);
    }
    uint32_t model_count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), infos.data(), 4U, &model_count), WARP_OK);
    ASSERT_EQ(model_count, 2U);
    EXPECT_STREQ(infos[0].model_id, "chat-a");
    EXPECT_STREQ(infos[1].model_id, "cls-b");
    EXPECT_EQ(infos[1].residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(infos[1].host_mlocked_bytes, 0ULL);
    EXPECT_EQ(infos[1].is_mlocked, 0U);

    // 2. WARP_TASK_CLASSIFY (SEPARATE mode, 3 questions -> 3 Class-1 1020 B slabs).
    const std::array<int32_t, 12> sep_tokens = {10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33};
    const std::array<int32_t, 4> sep_cu = {0, 4, 8, 12};
    const std::array<int32_t, 3> sep_markers = {3, 7, 11};
    warp_staging_lease_t lease_sep{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, sep_tokens, sep_cu, {},
                                     sep_markers, lease_sep),
              0ULL);

    warp_request_t cls_req{};
    cls_req.struct_size = sizeof(cls_req);
    cls_req.task_kind = WARP_TASK_CLASSIFY;
    cls_req.request_id = 5001ULL;
    cls_req.model_id = "cls-b";
    cls_req.prompt_tokens = nullptr;
    cls_req.prompt_token_count = static_cast<uint32_t>(sep_tokens.size());
    cls_req.staging_lease_handle = lease_sep.handle;
    cls_req.priority = WARP_PRIORITY_P0_SYSTEM1;
    ASSERT_EQ(warp_submit(eng.get(), &cls_req), WARP_OK);

    const std::vector<warp_event_t> sep_evs = drain_until_finished(eng.get(), efd, 5001ULL);
    ASSERT_EQ(sep_evs.size(), 3U);
    std::vector<float> baseline_logits;
    for (uint32_t q = 0U; q < 3U; ++q) {
        const warp_event_t& ev = sep_evs[q];
        EXPECT_EQ(ev.event_kind, static_cast<uint8_t>(WARP_EVENT_CLASSIFY));
        EXPECT_EQ(ev.output_slab_kind, static_cast<uint8_t>(WARP_SLAB_CLASSIFY));
        EXPECT_EQ(ev.step_index, q);
        EXPECT_EQ(ev.aux_u32, MockClassifyFacade::kNumClasses);
        EXPECT_EQ(ev.output_slab_bytes, MockClassifyFacade::kNumClasses * sizeof(float));
        EXPECT_EQ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U, (q == 2U));
        ASSERT_NE(ev.output_slab_data, nullptr);
        const auto* row = static_cast<const float*>(ev.output_slab_data);
        baseline_logits.insert(baseline_logits.end(), row, row + MockClassifyFacade::kNumClasses);
        ASSERT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
    }

    // 3. WARP_TASK_CLASSIFY (ISOLATED mode, 2 units, 4 questions).
    const std::array<int32_t, 14> iso_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    const std::array<int32_t, 3> iso_unit_offsets = {0, 3, 6};
    const std::array<int32_t, 6> iso_seg_lengths = {3, 2, 2, 3, 2, 2};
    const std::array<int32_t, 4> iso_markers = {4, 6, 11, 13};
    warp_staging_lease_t lease_iso{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_ISOLATED, iso_tokens,
                                     iso_unit_offsets, iso_seg_lengths, iso_markers, lease_iso),
              0ULL);
    cls_req.request_id = 5002ULL;
    cls_req.prompt_token_count = static_cast<uint32_t>(iso_tokens.size());
    cls_req.staging_lease_handle = lease_iso.handle;
    ASSERT_EQ(warp_submit(eng.get(), &cls_req), WARP_OK);

    const std::vector<warp_event_t> iso_evs = drain_until_finished(eng.get(), efd, 5002ULL);
    ASSERT_EQ(iso_evs.size(), 4U);
    for (uint32_t q = 0U; q < 4U; ++q) {
        EXPECT_EQ(iso_evs[q].event_kind, static_cast<uint8_t>(WARP_EVENT_CLASSIFY));
        EXPECT_EQ(iso_evs[q].step_index, q);
        EXPECT_EQ(iso_evs[q].aux_u32, MockClassifyFacade::kNumClasses);
        ASSERT_EQ(warp_output_release(eng.get(), iso_evs[q].output_slab_handle), WARP_OK);
    }

    // 4. RAM Parking round-trip on cls-b while chat-a stays VRAM_ACTIVE!
    ASSERT_EQ(warp_model_set_residency(eng.get(), "cls-b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    EXPECT_EQ(cls_counters->parked_cb.load(), 1ULL);
    EXPECT_EQ(res_env.reservoir->in_use_pages(), 0U);

    ASSERT_EQ(warp_models_query(eng.get(), infos.data(), 4U, &model_count), WARP_OK);
    ASSERT_EQ(model_count, 2U);
    EXPECT_EQ(infos[0].residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(infos[1].residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(infos[1].vram_weights_bytes, 0ULL);
    EXPECT_EQ(infos[1].host_mlocked_bytes, MockClassifyFacade::kArenaBytes);
    EXPECT_EQ(infos[1].is_mlocked, 1U);

    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.host_mlocked_current_bytes, MockClassifyFacade::kArenaBytes);
    EXPECT_EQ(m.host_mlocked_peak_bytes, MockClassifyFacade::kArenaBytes);

    // Submitting a valid request to a RAM_PARKED model triggers on-demand auto-reactivation
    // (Phase 13 Decision #2), restoring bit-exact logits and reconciling host_mlocked back to 0!
    warp_staging_lease_t lease_parked{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, sep_tokens, sep_cu, {},
                                     sep_markers, lease_parked),
              0ULL);
    cls_req.request_id = 5003ULL;
    cls_req.prompt_token_count = static_cast<uint32_t>(sep_tokens.size());
    cls_req.staging_lease_handle = lease_parked.handle;
    ASSERT_EQ(warp_submit(eng.get(), &cls_req), WARP_OK);
    EXPECT_EQ(cls_counters->reactivated_cb.load(), 1ULL);
    EXPECT_EQ(res_env.reservoir->in_use_pages(), MockClassifyFacade::kArenaPages);

    const std::vector<warp_event_t> auto_evs = drain_until_finished(eng.get(), efd, 5003ULL);
    ASSERT_EQ(auto_evs.size(), 3U);
    std::vector<float> auto_logits;
    for (const warp_event_t& ev : auto_evs) {
        const auto* row = static_cast<const float*>(ev.output_slab_data);
        auto_logits.insert(auto_logits.end(), row, row + MockClassifyFacade::kNumClasses);
        ASSERT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
    }
    EXPECT_EQ(auto_logits, baseline_logits);

    // Park and explicitly unpark via warp_model_set_residency(VRAM_ACTIVE) -> bit-exact too!
    ASSERT_EQ(warp_model_set_residency(eng.get(), "cls-b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    ASSERT_EQ(warp_model_set_residency(eng.get(), "cls-b", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(cls_counters->reactivated_cb.load(), 2ULL);
    EXPECT_EQ(res_env.reservoir->in_use_pages(), MockClassifyFacade::kArenaPages);

    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.host_mlocked_current_bytes, 0ULL);
    EXPECT_EQ(m.host_mlocked_peak_bytes, MockClassifyFacade::kArenaBytes);
    EXPECT_EQ(m.host_parked_current_bytes, 0ULL);
    EXPECT_EQ(m.host_parked_peak_bytes, MockClassifyFacade::kArenaBytes);

    warp_staging_lease_t lease_after{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, sep_tokens, sep_cu, {},
                                     sep_markers, lease_after),
              0ULL);
    cls_req.request_id = 5004ULL;
    cls_req.staging_lease_handle = lease_after.handle;
    ASSERT_EQ(warp_submit(eng.get(), &cls_req), WARP_OK);

    const std::vector<warp_event_t> after_evs = drain_until_finished(eng.get(), efd, 5004ULL);
    ASSERT_EQ(after_evs.size(), 3U);
    std::vector<float> restored_logits;
    for (const warp_event_t& ev : after_evs) {
        const auto* row = static_cast<const float*>(ev.output_slab_data);
        restored_logits.insert(restored_logits.end(), row, row + MockClassifyFacade::kNumClasses);
        ASSERT_EQ(warp_output_release(eng.get(), ev.output_slab_handle), WARP_OK);
    }
    EXPECT_EQ(restored_logits, baseline_logits);

    // 5. Load directly with target_residency = WARP_RESIDENCY_RAM_PARKED.
    warp_model_config_t parked_load_cfg = make_model_cfg("cls-preparked");
    parked_load_cfg.target_residency = WARP_RESIDENCY_RAM_PARKED;
    warp_model_load_result_t parked_load_res{};
    parked_load_res.struct_size = sizeof(parked_load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &parked_load_cfg, &parked_load_res), WARP_OK);
    EXPECT_EQ(parked_load_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(parked_load_res.vram_weights_bytes, 0ULL);

    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.staging_leases_live, 0ULL);
    EXPECT_EQ(m.output_slabs_live, 0ULL);
    EXPECT_EQ(m.host_mlocked_current_bytes, MockClassifyFacade::kArenaBytes);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

TEST(C99EngineHostTest, P0System1ClassifyPreemptsQueuedGenerationAtStepBoundary) {
    auto chat_counters = std::make_shared<FakeFacadeCounters>();
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    class SlowOrderChatFacade final : public scheduler::PipeAEngineFacade {
      public:
        SlowOrderChatFacade(std::shared_ptr<FakeFacadeCounters> chat_c,
                            std::shared_ptr<MockClassifyCounters> cls_c)
            : inner_("chat-p1", std::move(chat_c)), cls_c_(std::move(cls_c)) {}

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            return inner_.submit(req);
        }
        warp_status_t step(const scheduler::StepCallback& on_event) override {
            {
                const std::scoped_lock lock(cls_c_->order_mu);
                cls_c_->exec_order.emplace_back("chat_step");
            }
            return inner_.step(on_event);
        }
        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            return inner_.run_until_idle(on_event);
        }
        warp_status_t cancel(uint64_t id) override { return inner_.cancel(id); }
        warp_status_t answer_now(uint64_t id) override { return inner_.answer_now(id); }
        warp_status_t clear_cache() override { return inner_.clear_cache(); }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest& r,
                                   scheduler::ForcedScoreResult& o) override {
            return inner_.score_forced(r, o);
        }
        scheduler::EngineMetrics metrics() const override { return inner_.metrics(); }
        const scheduler::EngineModelInfo& model_info() const override {
            return inner_.model_info();
        }
        const sampling::ReasoningDialect& dialect() const override { return inner_.dialect(); }

      private:
        FakePipeAFacade inner_;
        std::shared_ptr<MockClassifyCounters> cls_c_;
    };

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 128U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.model_loader = [chat_counters, cls_counters](
                             const warp_model_config_t& cfg, const scheduler::SchedulerConfig&,
                             const warp_prober_result_t&) -> ModelLoadOutcome {
        if (std::string_view(cfg.model_id) == "cls-p0") {
            return ModelLoadOutcome{
                .facade = nullptr,
                .classify_facade = std::make_unique<MockClassifyFacade>(nullptr, cls_counters),
                .vram_kv_budget_bytes = 0ULL,
                .pinned_ram_bytes = 0ULL,
                .status = WARP_OK,
                .error = {},
            };
        }
        return ModelLoadOutcome{
            .facade = std::make_unique<SlowOrderChatFacade>(chat_counters, cls_counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t chat_cfg = make_model_cfg("chat-p1");
    const warp_model_config_t cls_cfg = make_model_cfg("cls-p0");
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_load(eng.get(), &cls_cfg, nullptr), WARP_OK);

    // Pause chat steps, queue a long generation request, then submit P0-System1 classify.
    chat_counters->block_steps.store(true, std::memory_order_release);

    const std::array<int32_t, 2> prompt = {10, 11};
    warp_request_t gen_req{};
    gen_req.struct_size = sizeof(gen_req);
    gen_req.task_kind = WARP_TASK_GENERATE;
    gen_req.request_id = 6001ULL;
    gen_req.model_id = "chat-p1";
    gen_req.prompt_tokens = prompt.data();
    gen_req.prompt_token_count = 2U;
    gen_req.max_new_tokens = 25U;
    gen_req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);

    // Wait for worker to enter chat_step (paused at step boundary).
    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < wait_deadline) {
        const std::scoped_lock lock(cls_counters->order_mu);
        if (!cls_counters->exec_order.empty()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Queue a second generation AND a P0-System1 classify while chat is paused!
    gen_req.request_id = 6002ULL;
    gen_req.max_new_tokens = 10U;
    ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);

    const std::array<int32_t, 4> cls_tokens = {1, 2, 3, 4};
    const std::array<int32_t, 2> cls_cu = {0, 4};
    const std::array<int32_t, 1> cls_markers = {3};
    warp_staging_lease_t lease{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, cls_tokens, cls_cu, {},
                                     cls_markers, lease),
              0ULL);
    warp_request_t cls_req{};
    cls_req.struct_size = sizeof(cls_req);
    cls_req.task_kind = WARP_TASK_CLASSIFY;
    cls_req.request_id = 6003ULL;
    cls_req.model_id = "cls-p0";
    cls_req.staging_lease_handle = lease.handle;
    cls_req.priority = WARP_PRIORITY_P0_SYSTEM1;
    ASSERT_EQ(warp_submit(eng.get(), &cls_req), WARP_OK);

    // Unblock chat: classify MUST run at the very next step boundary strictly before gen finishes!
    chat_counters->block_steps.store(false, std::memory_order_release);

    bool cls_done = false;
    bool gen1_done = false;
    bool gen2_done = false;
    bool cls_finished_before_gen1 = false;
    std::array<warp_event_t, 32> buf{};
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((!cls_done || !gen1_done || !gen2_done) &&
           std::chrono::steady_clock::now() < drain_deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(), 32U, &got), WARP_OK);
        if (got == 0U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            if (buf[i].output_slab_handle != 0ULL) {
                ASSERT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
            }
            if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                if (buf[i].request_id == 6003ULL) {
                    cls_done = true;
                    cls_finished_before_gen1 = !gen1_done;
                } else if (buf[i].request_id == 6001ULL) {
                    gen1_done = true;
                } else if (buf[i].request_id == 6002ULL) {
                    gen2_done = true;
                }
            }
        }
    }
    EXPECT_TRUE(cls_done);
    EXPECT_TRUE(gen1_done);
    EXPECT_TRUE(gen2_done);
    EXPECT_TRUE(cls_finished_before_gen1);
    EXPECT_EQ(cls_counters->runs.load(), 1ULL);
}

TEST(C99EngineHostTest, ClassifyPayloadNegativeRedControlsAndBusyPark) {
    HostMockResidencyEnv res_env;
    auto chat_counters = std::make_shared<FakeFacadeCounters>();
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.model_loader = [&res_env, chat_counters, cls_counters](
                             const warp_model_config_t& cfg, const scheduler::SchedulerConfig&,
                             const warp_prober_result_t&) -> ModelLoadOutcome {
        if (std::string_view(cfg.model_id) == "cls-neg") {
            return ModelLoadOutcome{
                .facade = nullptr,
                .classify_facade = std::make_unique<MockClassifyFacade>(&res_env, cls_counters),
                .vram_kv_budget_bytes = 0ULL,
                .pinned_ram_bytes = 0ULL,
                .status = WARP_OK,
                .error = {},
            };
        }
        return ModelLoadOutcome{
            .facade = std::make_unique<FakePipeAFacade>(cfg.model_id, chat_counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t chat_cfg = make_model_cfg("chat-neg");
    const warp_model_config_t cls_cfg = make_model_cfg("cls-neg");
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_load(eng.get(), &cls_cfg, nullptr), WARP_OK);

    const auto expect_classify_rejected =
        [&](const warp_classify_payload_header_t& hdr, std::span<const int32_t> tail_words,
            warp_status_t expected_status, const char* target_model = "cls-neg") {
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            const uint64_t bytes = sizeof(hdr) + (tail_words.size() * sizeof(int32_t)) + 64ULL;
            ASSERT_EQ(warp_staging_acquire(eng.get(), bytes, &lease), WARP_OK);
            const std::span<std::byte> lease_bytes(static_cast<std::byte*>(lease.data),
                                                   static_cast<size_t>(bytes));
            std::memcpy(lease_bytes.data(), &hdr, sizeof(hdr));
            if (!tail_words.empty()) {
                std::memcpy(lease_bytes.subspan(sizeof(hdr)).data(), tail_words.data(),
                            tail_words.size() * sizeof(int32_t));
            }

            warp_request_t req{};
            req.struct_size = sizeof(req);
            req.task_kind = WARP_TASK_CLASSIFY;
            req.request_id = 7000ULL;
            req.model_id = target_model;
            req.staging_lease_handle = lease.handle;
            req.priority = WARP_PRIORITY_P0_SYSTEM1;
            EXPECT_EQ(warp_submit(eng.get(), &req), expected_status);
            // Caller MUST retain staging lease on failure.
            EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
        };

    // Valid baseline header layout: [hdr(48)] [tokens:4(16)] [cu:2(8)] [markers:1(4)]
    warp_classify_payload_header_t valid_hdr{};
    valid_hdr.struct_size = sizeof(valid_hdr);
    valid_hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
    valid_hdr.mode = WARP_CLASSIFY_MODE_SEPARATE;
    valid_hdr.total_tokens = 4U;
    valid_hdr.num_questions = 1U;
    valid_hdr.num_seqs_or_units = 1U;
    valid_hdr.num_segments = 0U;
    valid_hdr.tokens_byte_offset = 48U;
    valid_hdr.seq_offsets_byte_offset = 64U;
    valid_hdr.seg_lengths_byte_offset = 0U;
    valid_hdr.markers_byte_offset = 72U;
    const std::array<int32_t, 7> valid_tail = {1, 2, 3, 4, 0, 4, 3};

    // 1. Bad struct_size, bad magic, nonzero reserved, bad mode.
    {
        auto h = valid_hdr;
        h.struct_size = 44U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);

        h = valid_hdr;
        h.magic = 0xDEADBEEFU;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);

        h = valid_hdr;
        h.reserved = 1U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);

        h = valid_hdr;
        h.mode = 99U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);
    }

    // 2. Unaligned offset, header overlap, out-of-bounds offset overflow.
    {
        auto h = valid_hdr;
        h.tokens_byte_offset = 49U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);

        h = valid_hdr;
        h.tokens_byte_offset = 16U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);

        h = valid_hdr;
        h.markers_byte_offset = 0xFFFFFFFCU;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);
    }

    // 3. Out-of-bounds marker, non-monotonic cu_seqlens, out-of-vocab token, SEPARATE with segments.
    {
        std::array<int32_t, 7> bad_marker = valid_tail;
        bad_marker[6] = 4; // == total_tokens -> out of bounds!
        expect_classify_rejected(valid_hdr, bad_marker, WARP_ERR_INVALID_ARG);

        bad_marker[6] = -1;
        expect_classify_rejected(valid_hdr, bad_marker, WARP_ERR_INVALID_ARG);

        std::array<int32_t, 7> bad_cu = valid_tail;
        bad_cu[5] = 3; // cu[1] != total_tokens
        expect_classify_rejected(valid_hdr, bad_cu, WARP_ERR_INVALID_ARG);

        std::array<int32_t, 7> bad_tok = valid_tail;
        bad_tok[2] = kFakeVocabSize; // >= vocab_size
        expect_classify_rejected(valid_hdr, bad_tok, WARP_ERR_INVALID_ARG);

        auto h = valid_hdr;
        h.num_segments = 2U;
        expect_classify_rejected(h, valid_tail, WARP_ERR_INVALID_ARG);
    }

    // 4. ISOLATED negative: unit with < 2 segments, zero seg_length, sum != total_tokens.
    {
        warp_classify_payload_header_t iso = valid_hdr;
        iso.mode = WARP_CLASSIFY_MODE_ISOLATED;
        iso.num_seqs_or_units = 1U;
        iso.num_segments = 2U;
        iso.tokens_byte_offset = 48U;
        iso.seq_offsets_byte_offset = 64U;
        iso.seg_lengths_byte_offset = 72U;
        iso.markers_byte_offset = 80U;
        // tokens[4], unit_offsets[2] = {0, 2}, seg_lengths[2] = {2, 1} (sum=3 != 4), marker=3
        const std::array<int32_t, 9> bad_sum = {1, 2, 3, 4, 0, 2, 2, 1, 3};
        expect_classify_rejected(iso, bad_sum, WARP_ERR_INVALID_ARG);

        const std::array<int32_t, 9> zero_seg = {1, 2, 3, 4, 0, 2, 4, 0, 3};
        expect_classify_rejected(iso, zero_seg, WARP_ERR_INVALID_ARG);
    }

    // 4b. Oversized batch: 2 sequences each <= max_context_tokens (256), but total_tokens > 256 ->
    // rejected synchronously with WARP_ERR_INVALID_ARG, preserving caller's StagingLease.
    {
        const std::vector<int32_t> big_toks(300U, 5);
        const std::array<int32_t, 3> big_cu = {0, 150, 300};
        const std::array<int32_t, 2> big_mrk = {149, 299};
        warp_staging_lease_t big_lease{};
        ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, big_toks, big_cu,
                                         {}, big_mrk, big_lease),
                  0ULL);
        warp_request_t big_req{};
        big_req.struct_size = sizeof(big_req);
        big_req.task_kind = WARP_TASK_CLASSIFY;
        big_req.request_id = 7009ULL;
        big_req.model_id = "cls-neg";
        big_req.staging_lease_handle = big_lease.handle;
        big_req.priority = WARP_PRIORITY_P0_SYSTEM1;
        EXPECT_EQ(warp_submit(eng.get(), &big_req), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), big_lease.handle), WARP_OK);
    }

    // 5. Wrong task kind for model kind -> WARP_ERR_UNSUPPORTED.
    expect_classify_rejected(valid_hdr, valid_tail, WARP_ERR_UNSUPPORTED, "chat-neg");
    {
        const std::array<int32_t, 2> p = {1, 2};
        warp_request_t gen_to_cls{};
        gen_to_cls.struct_size = sizeof(gen_to_cls);
        gen_to_cls.task_kind = WARP_TASK_GENERATE;
        gen_to_cls.request_id = 7001ULL;
        gen_to_cls.model_id = "cls-neg";
        gen_to_cls.prompt_tokens = p.data();
        gen_to_cls.prompt_token_count = 2U;
        gen_to_cls.max_new_tokens = 1U;
        gen_to_cls.top_p = 1.0F;
        EXPECT_EQ(warp_submit(eng.get(), &gen_to_cls), WARP_ERR_UNSUPPORTED);
    }

    // 6. Parking classify model while a request is in flight enters DRAINING_FOR_PARK:
    //    admission closes atomically (new submits return WARP_ERR_BUSY so drain can never be
    //    starved), already-admitted requests finish cleanly, and park succeeds (WARP_OK).
    {
        const std::scoped_lock lock(cls_counters->gate_mu);
        cls_counters->gate_enabled = true;
        cls_counters->runs_entered = 0ULL;
        cls_counters->runs_allowed = 0ULL;
    }

    const std::array<int32_t, 4> busy_toks = {1, 2, 3, 4};
    const std::array<int32_t, 2> busy_cu = {0, 4};
    const std::array<int32_t, 1> busy_mrk = {3};
    uint64_t next_req_id = 7010ULL;
    uint64_t submitted_count = 0ULL;
    const auto try_submit_busy_classify = [&]() -> warp_status_t {
        warp_staging_lease_t lease{};
        EXPECT_EQ(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, busy_toks, busy_cu,
                                         {}, busy_mrk, lease),
                  lease.handle);
        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_CLASSIFY;
        req.request_id = next_req_id++;
        req.model_id = "cls-neg";
        req.staging_lease_handle = lease.handle;
        req.priority = WARP_PRIORITY_P0_SYSTEM1;
        const warp_status_t st = warp_submit(eng.get(), &req);
        if (st == WARP_OK) {
            ++submitted_count;
        } else {
            EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
        }
        return st;
    };

    ASSERT_EQ(try_submit_busy_classify(), WARP_OK); // 7010: blocks inside run_classify
    {
        std::unique_lock lock(cls_counters->gate_mu);
        ASSERT_TRUE(cls_counters->gate_cv.wait_for(lock, std::chrono::seconds(2), [&]() noexcept {
            return cls_counters->runs_entered >= 1ULL;
        }));
    }
    ASSERT_EQ(try_submit_busy_classify(), WARP_OK); // 7011: queued behind 7010 (in_flight == 2)

    std::atomic<warp_status_t> park_status{WARP_ERR_INTERNAL};
    std::atomic<bool> park_done{false};
    std::thread park_thread([&] {
        park_status.store(warp_model_set_residency(eng.get(), "cls-neg", WARP_RESIDENCY_RAM_PARKED),
                          std::memory_order_release);
        park_done.store(true, std::memory_order_release);
        cls_counters->gate_cv.notify_all();
    });

    uint64_t drained_finished = 0ULL;
    const auto drain_completed_nonblocking = [&]() {
        std::array<warp_event_t, 32> buf{};
        uint32_t got = 0U;
        while (warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(), 32U, &got) == WARP_OK &&
               got > 0U) {
            for (uint32_t i = 0U; i < got; ++i) {
                if (buf[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
                }
                if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    ++drained_finished;
                }
            }
        }
    };

    // Step through gated requests one at a time while keeping at least one queued behind the
    // currently gated request. As soon as park_thread enqueues SetResidency(RAM_PARKED) and the
    // worker crosses a step boundary, the model enters DRAINING_FOR_PARK while in_flight >= 1, so
    // the next submit MUST return WARP_ERR_BUSY and retain its staging lease.
    const auto busy_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    uint64_t released = 0ULL;
    bool saw_draining_busy = false;
    while (!saw_draining_busy && std::chrono::steady_clock::now() < busy_deadline) {
        drain_completed_nonblocking();
        if (submitted_count < released + 2ULL) {
            const warp_status_t st = try_submit_busy_classify();
            if (st == WARP_ERR_BUSY) {
                saw_draining_busy = true;
                break;
            }
            ASSERT_EQ(st, WARP_OK);
        }
        {
            const std::scoped_lock lock(cls_counters->gate_mu);
            ++released;
            cls_counters->runs_allowed = released;
        }
        cls_counters->gate_cv.notify_all();

        {
            std::unique_lock lock(cls_counters->gate_mu);
            (void)cls_counters->gate_cv.wait_for(
                lock, std::chrono::milliseconds(50), [&]() noexcept {
                    return park_done.load(std::memory_order_acquire) ||
                           cls_counters->runs_entered > released;
                });
        }

        // Probe admission immediately after the step boundary while the next request is gated.
        if (!park_done.load(std::memory_order_acquire) && submitted_count < released + 3ULL) {
            const warp_status_t probe_st = try_submit_busy_classify();
            if (probe_st == WARP_ERR_BUSY) {
                saw_draining_busy = true;
                break;
            }
            ASSERT_EQ(probe_st, WARP_OK);
        }
    }
    EXPECT_TRUE(saw_draining_busy);
    EXPECT_FALSE(park_done.load(std::memory_order_acquire));

    // Unblock remaining in-flight classify requests -> drain completes and park finishes WARP_OK!
    {
        const std::scoped_lock lock(cls_counters->gate_mu);
        cls_counters->gate_enabled = false;
    }
    cls_counters->gate_cv.notify_all();
    park_thread.join();

    EXPECT_TRUE(park_done.load(std::memory_order_acquire));
    EXPECT_EQ(park_status.load(std::memory_order_acquire), WARP_OK);

    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (drained_finished < submitted_count &&
           std::chrono::steady_clock::now() < drain_deadline) {
        drain_completed_nonblocking();
        if (drained_finished < submitted_count) {
            pollfd pfd{.fd = efd, .events = POLLIN, .revents = 0};
            if (::poll(&pfd, 1U, 50) > 0) {
                uint64_t val = 0ULL;
                while (::read(efd, &val, sizeof(val)) > 0) {
                }
            }
        }
    }
    EXPECT_EQ(drained_finished, submitted_count);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

TEST(C99EngineHostTest, ReconfigRamParkedWithAutoResidencyStaysParked) {
    HostMockResidencyEnv res_env;
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.model_loader = [&res_env, cls_counters](const warp_model_config_t&,
                                                  const scheduler::SchedulerConfig&,
                                                  const warp_prober_result_t&) -> ModelLoadOutcome {
        return ModelLoadOutcome{
            .facade = nullptr,
            .classify_facade = std::make_unique<MockClassifyFacade>(&res_env, cls_counters),
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 64ULL * kMiB,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    const warp_model_config_t load_cfg = make_model_cfg("cls-auto-parked");
    ASSERT_EQ(warp_model_load(eng.get(), &load_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_set_residency(eng.get(), "cls-auto-parked", WARP_RESIDENCY_RAM_PARKED),
              WARP_OK);
    ASSERT_EQ(res_env.reservoir->in_use_pages(), 0U);
    ASSERT_EQ(cls_counters->reactivated_cb.load(), 0ULL);

    // Reconfiguring a RAM_PARKED model with WARP_TARGET_RESIDENCY_AUTO must keep it RAM_PARKED.
    warp_model_config_t reconfig{};
    reconfig.struct_size = sizeof(reconfig);
    reconfig.model_id = "cls-auto-parked";
    reconfig.model_path = nullptr;
    reconfig.flags = WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    reconfig.max_context_tokens = 128U;
    reconfig.target_residency = WARP_TARGET_RESIDENCY_AUTO;

    warp_model_load_result_t reconfig_res{};
    reconfig_res.struct_size = sizeof(reconfig_res);
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, &reconfig_res), WARP_OK);
    EXPECT_EQ(reconfig_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(reconfig_res.max_context_tokens, 128U);
    EXPECT_EQ(cls_counters->reactivated_cb.load(), 0ULL);
    EXPECT_EQ(res_env.reservoir->in_use_pages(), 0U);

    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(info.max_context_tokens, 128U);
    EXPECT_EQ(info.cuda_graphs_enabled, 0U);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

TEST(C99EngineHostTest, FailedParkDuringReconfigRollsBackAndPreservesKvCapacity) {
    struct FaultableResidencyEnv {
        HostMockResidencyEnv base;
        std::atomic<bool> fail_d2h{false};
        ResidencyOps base_ops{};

        FaultableResidencyEnv() : base_ops(base.make_ops()) {}

        [[nodiscard]] ResidencyOps make_ops() noexcept {
            return ResidencyOps{
                .ctx = reinterpret_cast<ResidencyOpsContext*>(this),
                .quiesce_fn =
                    [](ResidencyOpsContext* ctx) noexcept {
                        auto* s = reinterpret_cast<FaultableResidencyEnv*>(ctx);
                        return s->base_ops.quiesce_fn(s->base_ops.ctx);
                    },
                .copy_d2h_fn = [](ResidencyOpsContext* ctx, std::byte* dst, VmmDevicePtr src_va,
                                  size_t bytes) noexcept -> warp_status_t {
                    auto* s = reinterpret_cast<FaultableResidencyEnv*>(ctx);
                    if (s->fail_d2h.load(std::memory_order_acquire)) {
                        return WARP_ERR_CUDA;
                    }
                    return s->base_ops.copy_d2h_fn(s->base_ops.ctx, dst, src_va, bytes);
                },
                .copy_h2d_fn =
                    [](ResidencyOpsContext* ctx, VmmDevicePtr dst_va, const std::byte* src,
                       size_t bytes) noexcept {
                        auto* s = reinterpret_cast<FaultableResidencyEnv*>(ctx);
                        return s->base_ops.copy_h2d_fn(s->base_ops.ctx, dst_va, src, bytes);
                    },
                .reserve_mlocked_fn =
                    [](ResidencyOpsContext* ctx, size_t bytes) {
                        auto* s = reinterpret_cast<FaultableResidencyEnv*>(ctx);
                        return s->base_ops.reserve_mlocked_fn(s->base_ops.ctx, bytes);
                    },
            };
        }
    };

    struct ReconfigTrack {
        std::atomic<size_t> swa_max_pages{0U};
        std::atomic<size_t> global_max_pages{0U};
        std::atomic<int> max_context_tokens{0};
        std::atomic<bool> report_zero_avail_blocks{false};
    };

    constexpr size_t kChatArenaPages = 2U;
    constexpr uint64_t kChatArenaBytes = kChatArenaPages * kVmmPageBytes;

    class ParkableChatFacade final : public scheduler::PipeAEngineFacade {
      public:
        ParkableChatFacade(std::string model_id, HostMockResidencyEnv* env,
                           std::shared_ptr<FakeFacadeCounters> counters,
                           std::shared_ptr<ReconfigTrack> track,
                           const scheduler::SchedulerConfig& init_cfg)
            : inner_(std::move(model_id), std::move(counters)), track_(std::move(track)),
              cfg_(init_cfg) {
            track_->max_context_tokens.store(init_cfg.max_context_tokens,
                                             std::memory_order_release);
            auto out = VirtualArena::create(*env->reservoir, env->quiescer,
                                            VirtualArenaConfig{.virtual_bytes = kChatArenaBytes,
                                                               .trailing_guard_pages = 1U,
                                                               .internal_guard_pages = {}});
            EXPECT_TRUE(out.ok());
            arena_ = std::move(*out.value);
            EXPECT_EQ(arena_.map_range(0U, kChatArenaPages), WARP_OK);
            env->write_weight_tag(arena_, 0xCAFEBABEU);
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            return inner_.submit(req);
        }
        warp_status_t step(const scheduler::StepCallback& on_event) override {
            return inner_.step(on_event);
        }
        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            return inner_.run_until_idle(on_event);
        }
        warp_status_t cancel(uint64_t id) override { return inner_.cancel(id); }
        warp_status_t answer_now(uint64_t id) override { return inner_.answer_now(id); }
        warp_status_t clear_cache() override { return inner_.clear_cache(); }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest& r,
                                   scheduler::ForcedScoreResult& o) override {
            return inner_.score_forced(r, o);
        }
        scheduler::EngineMetrics metrics() const override { return inner_.metrics(); }
        const scheduler::EngineModelInfo& model_info() const override {
            return inner_.model_info();
        }
        const sampling::ReasoningDialect& dialect() const override { return inner_.dialect(); }

        std::vector<VirtualArena*> weight_arenas() override { return {&arena_}; }

        warp_status_t set_kv_max_pages(size_t swa_pages, size_t global_pages) override {
            swa_pages_ = swa_pages;
            global_pages_ = global_pages;
            track_->swa_max_pages.store(swa_pages_, std::memory_order_release);
            track_->global_max_pages.store(global_pages_, std::memory_order_release);
            return WARP_OK;
        }

        warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                  size_t new_swa_max_pages, size_t new_global_max_pages) override {
            cfg_ = new_cfg;
            swa_pages_ = new_swa_max_pages;
            global_pages_ = new_global_max_pages;
            track_->max_context_tokens.store(cfg_.max_context_tokens, std::memory_order_release);
            track_->swa_max_pages.store(swa_pages_, std::memory_order_release);
            track_->global_max_pages.store(global_pages_, std::memory_order_release);
            return WARP_OK;
        }

        [[nodiscard]] scheduler::EngineMemorySnapshot memory_snapshot() const noexcept override {
            return scheduler::EngineMemorySnapshot{
                .kv_budget_bytes =
                    static_cast<uint64_t>(swa_pages_ + global_pages_) * kVmmPageBytes,
            };
        }

        scheduler::EngineAvailability availability() const noexcept override {
            if (track_->report_zero_avail_blocks.load(std::memory_order_acquire)) {
                return scheduler::EngineAvailability{};
            }
            constexpr uint32_t kBlocksPerPage =
                static_cast<uint32_t>(kVmmPageBytes / kKvSubBlock64KiB);
            return scheduler::EngineAvailability{
                .available_slots = 1U,
                .available_swa_kv_blocks = static_cast<uint32_t>(swa_pages_) * kBlocksPerPage,
                .available_global_kv_blocks = static_cast<uint32_t>(global_pages_) * kBlocksPerPage,
            };
        }

      private:
        FakePipeAFacade inner_;
        VirtualArena arena_;
        std::shared_ptr<ReconfigTrack> track_;
        scheduler::SchedulerConfig cfg_{};
        size_t swa_pages_ = 0U;
        size_t global_pages_ = 0U;
    };

    FaultableResidencyEnv res_env;
    auto counters = std::make_shared<FakeFacadeCounters>();
    auto track = std::make_shared<ReconfigTrack>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.footprint_inspector = [](const warp_model_config_t&) -> Result<ModelFootprintSpec> {
        ModelFootprintSpec spec{};
        spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
        spec.default_priority = WARP_MODEL_PRIORITY_P1;
        spec.native_context_tokens = 8192U;
        spec.vocab_size = static_cast<uint32_t>(kFakeVocabSize);
        spec.hidden_size = 3840U;
        spec.kv.swa_layers = 2U;
        spec.kv.swa_kv_heads = 2U;
        spec.kv.swa_head_dim = 64U;
        spec.kv.swa_window_size = 512U;
        spec.kv.global_layers = 1U;
        spec.kv.global_kv_heads = 2U;
        spec.kv.global_head_dim = 64U;
        spec.default_max_batch = 4U;
        spec.weights.vram_bytes = kChatArenaBytes;
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [&res_env, counters,
                          track](const warp_model_config_t& cfg,
                                 const scheduler::SchedulerConfig& sched_cfg,
                                 const warp_prober_result_t&) -> ModelLoadOutcome {
        return ModelLoadOutcome{
            .facade = std::make_unique<ParkableChatFacade>(cfg.model_id, &res_env.base, counters,
                                                           track, sched_cfg),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t load_cfg = make_model_cfg("chat-failpark");
    ASSERT_EQ(warp_model_load(eng.get(), &load_cfg, nullptr), WARP_OK);
    const size_t initial_swa_pages = track->swa_max_pages.load(std::memory_order_acquire);
    const size_t initial_global_pages = track->global_max_pages.load(std::memory_order_acquire);
    ASSERT_GT(initial_swa_pages, 0U);
    ASSERT_GT(initial_global_pages, 0U);

    // Inject D2H failure and attempt VRAM_ACTIVE -> RAM_PARKED reconfigure with a new context size.
    res_env.fail_d2h.store(true, std::memory_order_release);
    warp_model_config_t reconfig = load_cfg;
    reconfig.model_path = nullptr;
    reconfig.max_context_tokens = 2048U;
    reconfig.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    warp_model_load_result_t reconfig_res{};
    reconfig_res.struct_size = sizeof(reconfig_res);
    EXPECT_EQ(warp_model_load(eng.get(), &reconfig, &reconfig_res), WARP_ERR_CUDA);

    // Model must remain VRAM_ACTIVE with rolled-back config and intact KV caps.
    EXPECT_EQ(track->max_context_tokens.load(std::memory_order_acquire), 4096);
    EXPECT_EQ(track->swa_max_pages.load(std::memory_order_acquire), initial_swa_pages);
    EXPECT_EQ(track->global_max_pages.load(std::memory_order_acquire), initial_global_pages);

    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info.max_context_tokens, 4096U);

    // Subsequent submit MUST succeed cleanly with intact KV capacity!
    const std::array<int32_t, 4> prompt = {10, 20, 30, 40};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 8101ULL;
    req.model_id = "chat-failpark";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 4U;
    req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
    const std::vector<warp_event_t> evs1 = drain_until_finished(eng.get(), efd, 8101ULL);
    ASSERT_EQ(evs1.size(), 4U);

    // Also verify failed explicit park on a facade reporting {0, 0} available_kv_blocks() restores
    // KV capacity from LoadedModelEntry::planned_{swa,global}_kv_pages instead of wiping to {0, 0}.
    track->report_zero_avail_blocks.store(true, std::memory_order_release);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "chat-failpark", WARP_RESIDENCY_RAM_PARKED),
              WARP_ERR_CUDA);
    req.request_id = 8102ULL;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
    const std::vector<warp_event_t> evs2 = drain_until_finished(eng.get(), efd, 8102ULL);
    ASSERT_EQ(evs2.size(), 4U);

    eng.reset();
    res_env.base.reservoir.reset();
    res_env.base.driver.expect_zero_leaks();
}

// Residency test double that pauses H2D reactivation so concurrent warp_submit() calls can be
// observed deterministically while a model slot is in the Reactivating state.
struct GatedUnparkResidencyEnv {
    HostMockResidencyEnv base;
    ResidencyOps base_ops{};
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool gate_h2d = false;
    bool h2d_entered = false;
    bool h2d_release = false;

    GatedUnparkResidencyEnv() : base_ops(base.make_ops()) {}

    void arm_h2d_gate() {
        const std::scoped_lock lock(gate_mu);
        gate_h2d = true;
    }

    [[nodiscard]] bool wait_h2d_entered(std::chrono::seconds timeout) {
        std::unique_lock lock(gate_mu);
        return gate_cv.wait_for(lock, timeout, [this]() noexcept { return h2d_entered; });
    }

    void release_h2d_gate() {
        {
            const std::scoped_lock lock(gate_mu);
            h2d_release = true;
        }
        gate_cv.notify_all();
    }

    [[nodiscard]] ResidencyOps make_ops() noexcept {
        return ResidencyOps{
            .ctx = reinterpret_cast<ResidencyOpsContext*>(this),
            .quiesce_fn =
                [](ResidencyOpsContext* ctx) noexcept {
                    auto* s = reinterpret_cast<GatedUnparkResidencyEnv*>(ctx);
                    return s->base_ops.quiesce_fn(s->base_ops.ctx);
                },
            .copy_d2h_fn =
                [](ResidencyOpsContext* ctx, std::byte* dst, VmmDevicePtr src_va,
                   size_t bytes) noexcept {
                    auto* s = reinterpret_cast<GatedUnparkResidencyEnv*>(ctx);
                    return s->base_ops.copy_d2h_fn(s->base_ops.ctx, dst, src_va, bytes);
                },
            .copy_h2d_fn =
                [](ResidencyOpsContext* ctx, VmmDevicePtr dst_va, const std::byte* src,
                   size_t bytes) noexcept {
                    auto* s = reinterpret_cast<GatedUnparkResidencyEnv*>(ctx);
                    {
                        std::unique_lock lock(s->gate_mu);
                        if (s->gate_h2d) {
                            s->h2d_entered = true;
                            s->gate_cv.notify_all();
                            s->gate_cv.wait(lock, [s]() noexcept { return s->h2d_release; });
                        }
                    }
                    return s->base_ops.copy_h2d_fn(s->base_ops.ctx, dst_va, src, bytes);
                },
            .reserve_mlocked_fn =
                [](ResidencyOpsContext* ctx, size_t bytes) {
                    auto* s = reinterpret_cast<GatedUnparkResidencyEnv*>(ctx);
                    return s->base_ops.reserve_mlocked_fn(s->base_ops.ctx, bytes);
                },
        };
    }
};

[[nodiscard]] warp_status_t create_gated_classify_engine(GatedUnparkResidencyEnv& res_env,
                                                         UniqueEngine& out_eng) {
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.model_loader = [&res_env, cls_counters](const warp_model_config_t&,
                                                  const scheduler::SchedulerConfig&,
                                                  const warp_prober_result_t&) -> ModelLoadOutcome {
        return ModelLoadOutcome{
            .facade = nullptr,
            .classify_facade = std::make_unique<MockClassifyFacade>(&res_env.base, cls_counters),
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 64ULL * kMiB,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    const warp_status_t st = create_test_engine(&opts, std::move(hooks), &raw);
    out_eng.reset(raw);
    return st;
}

TEST(C99EngineHostTest, ConcurrentSubmitDuringExplicitUnparkWaitsWithoutBusyError) {
    GatedUnparkResidencyEnv res_env;
    UniqueEngine eng;
    ASSERT_EQ(create_gated_classify_engine(res_env, eng), WARP_OK);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cls_cfg = make_model_cfg("cls-race");
    ASSERT_EQ(warp_model_load(eng.get(), &cls_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_set_residency(eng.get(), "cls-race", WARP_RESIDENCY_RAM_PARKED), WARP_OK);

    // Stage classify payload before launching concurrent unpark + submit.
    const std::array<int32_t, 4> tokens = {1, 2, 3, 4};
    const std::array<int32_t, 2> cu = {0, 4};
    const std::array<int32_t, 1> markers = {3};
    warp_staging_lease_t lease{};
    ASSERT_NE(stage_classify_payload(eng.get(), WARP_CLASSIFY_MODE_SEPARATE, tokens, cu, {},
                                     markers, lease),
              0ULL);

    res_env.arm_h2d_gate();

    std::atomic<warp_status_t> unpark_st{WARP_ERR_INTERNAL};
    std::thread unpark_thread([&] {
        unpark_st.store(warp_model_set_residency(eng.get(), "cls-race", WARP_RESIDENCY_VRAM_ACTIVE),
                        std::memory_order_release);
    });

    // Wait until explicit unpark is deterministically mid-transfer (slot == Reactivating).
    ASSERT_TRUE(res_env.wait_h2d_entered(std::chrono::seconds(2)));

    std::atomic<bool> submit_finished{false};
    std::atomic<warp_status_t> submit_st{WARP_ERR_INTERNAL};
    std::thread submit_thread([&] {
        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_CLASSIFY;
        req.request_id = 8201ULL;
        req.model_id = "cls-race";
        req.prompt_token_count = static_cast<uint32_t>(tokens.size());
        req.staging_lease_handle = lease.handle;
        req.priority = WARP_PRIORITY_P0_SYSTEM1;
        submit_st.store(warp_submit(eng.get(), &req), std::memory_order_release);
        submit_finished.store(true, std::memory_order_release);
    });

    // Submitter must block cleanly on the worker's reactivation future rather than returning BUSY.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(submit_finished.load(std::memory_order_acquire));

    res_env.release_h2d_gate();

    unpark_thread.join();
    submit_thread.join();
    EXPECT_EQ(unpark_st.load(std::memory_order_acquire), WARP_OK);
    EXPECT_EQ(submit_st.load(std::memory_order_acquire), WARP_OK);

    const std::vector<warp_event_t> evs = drain_until_finished(eng.get(), efd, 8201ULL);
    ASSERT_EQ(evs.size(), 1U);
    ASSERT_EQ(warp_output_release(eng.get(), evs[0].output_slab_handle), WARP_OK);

    eng.reset();
    res_env.base.reservoir.reset();
    res_env.base.driver.expect_zero_leaks();
}

struct MockMoeSpecRecord {
    std::mutex mu;
    scheduler::SchedulerConfig last_load_sched{};
    scheduler::SchedulerConfig last_reconfig_sched{};
    uint32_t reconfig_calls = 0U;
    uint32_t park_calls = 0U;
    uint32_t reactivate_calls = 0U;
    std::vector<std::string> events;
    warp_speculative_mode_t last_active_spec_mode = WARP_SPECULATIVE_DISABLED;
    warp_speculative_mode_t spec_mode_on_reactivate = WARP_SPECULATIVE_DISABLED;
    bool drafter_mapped_on_reactivate = false;
    bool fail_next_reactivate = false;
    MoeArena* moe_arena_ptr = nullptr;
};

class MockMoeSpecFacade final : public scheduler::PipeAEngineFacade {
  public:
    static constexpr size_t kDensePages = 2U;
    static constexpr uint64_t kDenseBytes = kDensePages * kVmmPageBytes;
    static constexpr uint64_t kDrafterBytes = kVmmPageBytes;
    static constexpr uint32_t kMoeLayers = 2U;
    static constexpr uint32_t kMoeExpertsPerLayer = 4U;
    static constexpr uint64_t kMoeBlobStride = 1ULL * kMiB;
    static constexpr size_t kFullMoePages = 4U;
    static constexpr uint64_t kStagingPinnedBytes = 64ULL * 1024ULL;

    MockMoeSpecFacade(std::string model_id, HostMockResidencyEnv* env,
                      const scheduler::SchedulerConfig& init_sched,
                      std::shared_ptr<MockMoeSpecRecord> rec)
        : env_(env), rec_(std::move(rec)), active_cfg_(init_sched),
          host_experts_(kFullMoePages * kVmmPageBytes, std::byte{0x3C}) {
        info_.model_id = std::move(model_id);
        info_.vocab_size = kFakeVocabSize;
        info_.hidden_size = 2816;
        info_.num_layers = 30;
        info_.max_context_tokens = init_sched.max_context_tokens;
        info_.uses_mxfp8_lm_head = true;
        info_.vram_weights_bytes = kDenseBytes;

        spec_mode_ = (init_sched.speculative == WARP_SPECULATIVE_AUTO) ? WARP_SPECULATIVE_ENABLED
                                                                       : init_sched.speculative;
        drafter_mapped_ = (spec_mode_ == WARP_SPECULATIVE_ENABLED);

        auto dense_out = VirtualArena::create(*env_->reservoir, env_->quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kDenseBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        EXPECT_TRUE(dense_out.ok());
        dense_arena_ = std::move(*dense_out.value);
        EXPECT_EQ(dense_arena_.map_range(0U, kDensePages), WARP_OK);
        env_->write_weight_tag(dense_arena_, 0xCAFEBABEU);

        MoeTransferOps xfer{};
        xfer.copy_h2d_async = [](MoeTransferContext*, VmmDevicePtr, const std::byte*, size_t,
                                 VmmStreamHandle) noexcept { return WARP_OK; };
        xfer.upload_slot_table_async = [](MoeTransferContext*, VmmDevicePtr, const int32_t*, size_t,
                                          VmmStreamHandle) noexcept { return WARP_OK; };

        const size_t init_pages =
            (init_sched.moe_max_pages > 0U)
                ? std::min(init_sched.moe_max_pages, kFullMoePages)
                : ((init_sched.moe_vram_budget_bytes > 0ULL)
                       ? std::min<size_t>(
                             static_cast<size_t>(init_sched.moe_vram_budget_bytes / kVmmPageBytes),
                             kFullMoePages)
                       : 3U);
        active_moe_pages_ = init_pages;

        MoeArenaConfig mcfg{};
        mcfg.num_layers = kMoeLayers;
        mcfg.num_experts = kMoeExpertsPerLayer;
        mcfg.blob_stride_bytes = kMoeBlobStride;
        mcfg.backing_mode = MoeBackingMode::HybridPinned;
        mcfg.host_experts_base = host_experts_.data();
        mcfg.host_experts_bytes = host_experts_.size();
        mcfg.min_pages = 1U;
        mcfg.max_pages = init_pages;
        mcfg.transfer_ops = xfer;

        auto moe_out = MoeArena::create(*env_->reservoir, env_->quiescer, mcfg);
        EXPECT_TRUE(moe_out.ok());
        moe_arena_ = std::move(*moe_out.value);
        EXPECT_EQ(moe_arena_->seed_from_profile({}, init_pages), WARP_OK);
        {
            const std::scoped_lock lock(rec_->mu);
            rec_->moe_arena_ptr = moe_arena_.get();
            rec_->last_active_spec_mode = spec_mode_;
        }
    }

    ~MockMoeSpecFacade() noexcept override = default;

    warp_status_t submit(const scheduler::GenerationRequest&) override { return WARP_OK; }
    warp_status_t step(const scheduler::StepCallback&) override { return WARP_OK; }
    warp_status_t run_until_idle(const scheduler::StepCallback&) override { return WARP_OK; }
    warp_status_t cancel(uint64_t) override { return WARP_OK; }
    warp_status_t answer_now(uint64_t) override { return WARP_OK; }
    warp_status_t clear_cache() override { return WARP_OK; }
    warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                               scheduler::ForcedScoreResult&) override {
        return WARP_ERR_UNSUPPORTED;
    }

    scheduler::EngineMetrics metrics() const override {
        scheduler::EngineMetrics m{};
        m.decode_steps = 10ULL;
        m.vram_weights_bytes = info_.vram_weights_bytes;
        m.spec.draft_tokens_total = 40ULL;
        m.spec.accepted_tokens_total = 32ULL;
        m.spec.verify_steps_total = 10ULL;
        m.spec.suffix_hits_total = 6ULL;
        m.spec.drafter_time_us = 1200ULL;
        m.moe.gpu_time_us = 3400ULL;
        m.moe.cpu_time_us = 2100ULL;
        m.moe.cold_experts_total = 48ULL;
        return m;
    }

    const scheduler::EngineModelInfo& model_info() const override { return info_; }
    const sampling::ReasoningDialect& dialect() const override { return dialect_; }

    std::vector<VirtualArena*> weight_arenas() override { return {&dense_arena_}; }

    warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg, size_t, size_t) override {
        spec_mode_ = (new_cfg.speculative == WARP_SPECULATIVE_AUTO) ? WARP_SPECULATIVE_ENABLED
                                                                    : new_cfg.speculative;
        drafter_mapped_ = !parked_ && (spec_mode_ == WARP_SPECULATIVE_ENABLED);
        {
            const std::scoped_lock lock(rec_->mu);
            rec_->last_reconfig_sched = new_cfg;
            ++rec_->reconfig_calls;
            rec_->events.emplace_back("reconfigure");
            rec_->last_active_spec_mode = spec_mode_;
        }

        if (moe_arena_ != nullptr &&
            (new_cfg.moe_max_pages > 0U || new_cfg.moe_vram_budget_bytes > 0ULL)) {
            const size_t target =
                (new_cfg.moe_max_pages > 0U)
                    ? std::min(new_cfg.moe_max_pages, kFullMoePages)
                    : std::min<size_t>(
                          static_cast<size_t>(new_cfg.moe_vram_budget_bytes / kVmmPageBytes),
                          kFullMoePages);
            if (target < moe_arena_->stats().mapped_pages) {
                if (const warp_status_t st = moe_arena_->retract_tail_pages(target);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (const warp_status_t st = moe_arena_->set_page_cap(target); st != WARP_OK) {
                return st;
            }
            if (!parked_ && target > moe_arena_->stats().mapped_pages) {
                if (const warp_status_t st = moe_arena_->seed_from_profile({}, target);
                    st != WARP_OK) {
                    return st;
                }
            }
            active_moe_pages_ = target;
        }
        active_cfg_ = new_cfg;
        info_.max_context_tokens = new_cfg.max_context_tokens;
        return WARP_OK;
    }

    void on_weights_parked() noexcept override {
        parked_ = true;
        drafter_mapped_ = false;
        const std::scoped_lock lock(rec_->mu);
        ++rec_->park_calls;
        rec_->events.emplace_back("park");
    }

    warp_status_t on_weights_reactivated() noexcept override {
        {
            const std::scoped_lock lock(rec_->mu);
            ++rec_->reactivate_calls;
            rec_->events.emplace_back("reactivate");
            rec_->spec_mode_on_reactivate = spec_mode_;
            rec_->drafter_mapped_on_reactivate = (spec_mode_ == WARP_SPECULATIVE_ENABLED);
            if (rec_->fail_next_reactivate) {
                rec_->fail_next_reactivate = false;
                return WARP_ERR_OUT_OF_MEMORY;
            }
        }
        parked_ = false;
        drafter_mapped_ = (spec_mode_ == WARP_SPECULATIVE_ENABLED);
        if (moe_arena_ != nullptr) {
            const size_t target = std::min(active_moe_pages_, moe_arena_->stats().max_pages);
            if (moe_arena_->stats().mapped_pages < target) {
                return moe_arena_->seed_from_profile({}, target);
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] scheduler::EngineMemorySnapshot memory_snapshot() const noexcept override {
        return scheduler::EngineMemorySnapshot{
            .pinned_staging_bytes = kStagingPinnedBytes,
            .vram_moe_bytes =
                (moe_arena_ != nullptr)
                    ? (static_cast<uint64_t>(moe_arena_->stats().mapped_pages) * kVmmPageBytes)
                    : 0ULL,
            .vram_drafter_bytes = drafter_mapped_ ? kDrafterBytes : 0ULL,
            .moe_hot_experts = (moe_arena_ != nullptr)
                                   ? static_cast<uint32_t>(moe_arena_->stats().hot_expert_count)
                                   : 0U,
            .moe_total_experts = kMoeLayers * kMoeExpertsPerLayer,
        };
    }

    scheduler::EngineArenaHandles arena_handles() noexcept override {
        return scheduler::EngineArenaHandles{.moe_arena = moe_arena_.get()};
    }
    warp_speculative_mode_t active_speculative_mode() const noexcept override { return spec_mode_; }

  private:
    HostMockResidencyEnv* env_ = nullptr;
    std::shared_ptr<MockMoeSpecRecord> rec_;
    scheduler::EngineModelInfo info_{};
    sampling::ReasoningDialect dialect_{};
    scheduler::SchedulerConfig active_cfg_{};
    VirtualArena dense_arena_;
    std::vector<std::byte> host_experts_;
    std::unique_ptr<MoeArena> moe_arena_;
    size_t active_moe_pages_ = 0U;
    warp_speculative_mode_t spec_mode_ = WARP_SPECULATIVE_DISABLED;
    bool drafter_mapped_ = false;
    bool parked_ = false;
};

TEST(C99EngineHostTest, MoeVaAndSpeculativeLifecycleReconfigAndMetrics) {
    HostMockResidencyEnv res_env;
    auto rec = std::make_shared<MockMoeSpecRecord>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    ModelFootprintSpec moe_spec{};
    moe_spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4);
    moe_spec.pipeline_kind = WARP_PIPELINE_A;
    moe_spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    moe_spec.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    moe_spec.default_priority = WARP_MODEL_PRIORITY_P1;
    moe_spec.native_context_tokens = 32768U;
    moe_spec.vocab_size = static_cast<uint32_t>(kFakeVocabSize);
    moe_spec.hidden_size = 2816U;
    moe_spec.default_max_batch = 2U;
    moe_spec.weights.vram_bytes = MockMoeSpecFacade::kDenseBytes;
    moe_spec.weights.vram_drafter_bytes = MockMoeSpecFacade::kDrafterBytes;
    moe_spec.moe.vram_experts_bytes = MockMoeSpecFacade::kFullMoePages * kVmmPageBytes;
    moe_spec.moe.layers = MockMoeSpecFacade::kMoeLayers;
    moe_spec.moe.num_experts = MockMoeSpecFacade::kMoeExpertsPerLayer;
    moe_spec.moe.blob_stride_bytes = MockMoeSpecFacade::kMoeBlobStride;

    BudgetSnapshot budget{};
    budget.gpu_tier = WARP_TIER_16G;
    budget.sm_count = 36U;
    budget.vram_total_bytes = 15ULL * kMiB;
    budget.vram_usable_bytes = 15ULL * kMiB;
    budget.va_scratch_bytes = 2ULL * kMiB;
    budget.vram_reserved_runtime_overhead_bytes = 2ULL * kMiB;
    budget.vram_allocated_runtime_overhead_bytes = 2ULL * kMiB;
    // 13 MiB arena budget: full (4+2+8=14) > 13 -> HYBRID; 13 - (6 + ~20 KiB MMU) -> 3 MoE pages.
    budget.vram_budget_for_arenas_bytes = 13ULL * kMiB;
    budget.host.pinned_budget_bytes = 128ULL * kMiB;
    budget.host.ram_available_bytes = 256ULL * kMiB;
    budget.host.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    budget.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.base_budget_override = budget;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 128ULL * kMiB;
    hooks.footprint_inspector = [moe_spec](const warp_model_config_t&) {
        return Result<ModelFootprintSpec>::success(moe_spec);
    };
    hooks.model_loader = [&res_env, rec](const warp_model_config_t& cfg,
                                         const scheduler::SchedulerConfig& sched_cfg,
                                         const warp_prober_result_t&) -> ModelLoadOutcome {
        {
            const std::scoped_lock lock(rec->mu);
            rec->last_load_sched = sched_cfg;
        }
        constexpr uint64_t kInitialPinned = (MockMoeSpecFacade::kFullMoePages * kVmmPageBytes) +
                                            MockMoeSpecFacade::kStagingPinnedBytes;
        return ModelLoadOutcome{
            .facade = std::make_unique<MockMoeSpecFacade>(cfg.model_id, &res_env, sched_cfg, rec),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = kInitialPinned,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // 1. Load with AUTO speculative + AUTO MoE budget -> HYBRID_ELASTIC, 3 MoE pages, MTP enabled.
    warp_model_config_t cfg = make_model_cfg("gemma4:26b-mock");
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 4096U;
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    cfg.moe_vram_budget_bytes = 0ULL;
    warp_model_load_result_t lres{};
    lres.struct_size = sizeof(lres);
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, &lres), WARP_OK);
    EXPECT_EQ(lres.profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(lres.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED));
    EXPECT_EQ(lres.vram_weights_bytes,
              MockMoeSpecFacade::kDenseBytes + MockMoeSpecFacade::kDrafterBytes);
    EXPECT_EQ(lres.feasibility.vram_moe_budget_bytes, 3ULL * kVmmPageBytes);

    {
        const std::scoped_lock lock(rec->mu);
        EXPECT_TRUE(rec->last_load_sched.is_hybrid_elastic);
        EXPECT_EQ(rec->last_load_sched.speculative, WARP_SPECULATIVE_ENABLED);
        EXPECT_EQ(rec->last_load_sched.moe_max_pages, 3U);
        EXPECT_EQ(rec->last_load_sched.moe_vram_budget_bytes, 3ULL * kVmmPageBytes);
    }

    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(info.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED));
    EXPECT_EQ(info.vram_weights_bytes,
              MockMoeSpecFacade::kDenseBytes + MockMoeSpecFacade::kDrafterBytes);
    constexpr uint64_t kExpectedPinnedRam =
        (MockMoeSpecFacade::kFullMoePages * kVmmPageBytes) + MockMoeSpecFacade::kStagingPinnedBytes;
    EXPECT_EQ(info.vram_moe_bytes, 3ULL * kVmmPageBytes);
    EXPECT_EQ(info.moe_hot_experts, 6U);
    EXPECT_EQ(info.moe_total_experts, 8U);
    EXPECT_EQ(info.pinned_ram_bytes, kExpectedPinnedRam);

    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.vram_weights_bytes,
              MockMoeSpecFacade::kDenseBytes + MockMoeSpecFacade::kDrafterBytes);
    EXPECT_EQ(m.vram_moe_bytes, 3ULL * kVmmPageBytes);
    EXPECT_EQ(m.spec_draft_tokens_total, 40ULL);
    EXPECT_EQ(m.spec_accepted_tokens_total, 32ULL);
    EXPECT_EQ(m.spec_verify_steps_total, 10ULL);
    EXPECT_EQ(m.spec_suffix_hits_total, 6ULL);
    EXPECT_EQ(m.spec_drafter_time_us, 1200ULL);
    EXPECT_EQ(m.moe_gpu_time_us, 3400ULL);
    EXPECT_EQ(m.moe_cpu_time_us, 2100ULL);
    EXPECT_EQ(m.moe_cold_experts_total, 48ULL);

    // 2. Live reconfigure: switch speculative -> SUFFIX_ONLY (unmaps drafter) & shrink MoE -> 4 MiB.
    warp_model_config_t reconf = cfg;
    reconf.model_path = nullptr;
    reconf.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    reconf.moe_vram_budget_bytes = 2ULL * kVmmPageBytes;
    warp_model_load_result_t rres{};
    rres.struct_size = sizeof(rres);
    ASSERT_EQ(warp_model_load(eng.get(), &reconf, &rres), WARP_OK);
    EXPECT_EQ(rres.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_SUFFIX_ONLY));
    EXPECT_EQ(rres.vram_weights_bytes, MockMoeSpecFacade::kDenseBytes);
    EXPECT_EQ(rres.feasibility.vram_moe_budget_bytes, 2ULL * kVmmPageBytes);
    EXPECT_EQ(rres.pinned_ram_bytes, kExpectedPinnedRam);
    {
        const std::scoped_lock lock(rec->mu);
        EXPECT_EQ(rec->reconfig_calls, 1U);
        EXPECT_EQ(rec->last_reconfig_sched.speculative, WARP_SPECULATIVE_SUFFIX_ONLY);
        EXPECT_EQ(rec->last_reconfig_sched.moe_max_pages, 2U);
        EXPECT_EQ(rec->last_reconfig_sched.moe_vram_budget_bytes, 2ULL * kVmmPageBytes);
    }

    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    EXPECT_EQ(info.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_SUFFIX_ONLY));
    EXPECT_EQ(info.vram_weights_bytes, MockMoeSpecFacade::kDenseBytes);
    EXPECT_EQ(info.vram_moe_bytes, 2ULL * kVmmPageBytes);
    EXPECT_EQ(info.moe_hot_experts, 4U);
    EXPECT_EQ(info.pinned_ram_bytes, kExpectedPinnedRam);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.vram_weights_bytes, MockMoeSpecFacade::kDenseBytes);
    EXPECT_EQ(m.vram_moe_bytes, 2ULL * kVmmPageBytes);

    // 3. Park: UnmapOnlyHook retracts VA_MoE to 0 pages with ZERO double-parking into HostMlocked!
    ASSERT_EQ(warp_model_set_residency(eng.get(), "gemma4:26b-mock", WARP_RESIDENCY_RAM_PARKED),
              WARP_OK);
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(info.vram_weights_bytes, 0ULL);
    EXPECT_EQ(info.vram_moe_bytes, 0ULL);
    EXPECT_EQ(info.moe_hot_experts, 0U);
    EXPECT_EQ(info.host_parked_bytes, MockMoeSpecFacade::kDenseBytes);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.vram_moe_bytes, 0ULL);
    EXPECT_EQ(res_env.reservoir->in_use_pages(), 0U);

    // 4. Unpark: restores dense weights + VA_MoE (2 pages = 4 hot experts).
    ASSERT_EQ(warp_model_set_residency(eng.get(), "gemma4:26b-mock", WARP_RESIDENCY_VRAM_ACTIVE),
              WARP_OK);
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info.vram_weights_bytes, MockMoeSpecFacade::kDenseBytes);
    EXPECT_EQ(info.vram_moe_bytes, 2ULL * kVmmPageBytes);
    EXPECT_EQ(info.moe_hot_experts, 4U);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.vram_moe_bytes, 2ULL * kVmmPageBytes);

    // 5. Unload unregisters :va_moe cleanly and releases every physical page.
    ASSERT_EQ(warp_model_set_residency(eng.get(), "gemma4:26b-mock", WARP_RESIDENCY_UNLOADED),
              WARP_OK);
    ASSERT_EQ(warp_models_query(eng.get(), nullptr, 0U, &count), WARP_OK);
    EXPECT_EQ(count, 0U);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

TEST(C99EngineHostTest, SyntheticFallbackPreservesMoeAndSpeculativeFootprintSpec) {
    HostMockResidencyEnv res_env;
    auto rec = std::make_shared<MockMoeSpecRecord>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 128ULL * kMiB;
    hooks.model_loader = [&res_env, rec](const warp_model_config_t& cfg,
                                         const scheduler::SchedulerConfig& sched_cfg,
                                         const warp_prober_result_t&) -> ModelLoadOutcome {
        constexpr uint64_t kInitialPinned = (MockMoeSpecFacade::kFullMoePages * kVmmPageBytes) +
                                            MockMoeSpecFacade::kStagingPinnedBytes;
        return ModelLoadOutcome{
            .facade = std::make_unique<MockMoeSpecFacade>(cfg.model_id, &res_env, sched_cfg, rec),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = kInitialPinned,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // Load with nonexistent path + no footprint_inspector -> exercises spec_from_loaded_outcome().
    warp_model_config_t cfg = make_model_cfg("gemma4:26b-synth");
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // Dry-run reconfigure with explicit speculative=ENABLED and moe_vram_budget=4 MiB only succeeds
    // when spec_from_loaded_outcome() preserved arch_id, supported_speculative_mask,
    // vram_drafter_bytes, and spec.moe!
    warp_model_config_t dry = cfg;
    dry.model_path = nullptr;
    dry.flags = WARP_MODEL_FLAG_DRY_RUN;
    dry.speculative = WARP_SPECULATIVE_ENABLED;
    dry.moe_vram_budget_bytes = 2ULL * kVmmPageBytes;
    warp_model_load_result_t dres{};
    dres.struct_size = sizeof(dres);
    ASSERT_EQ(warp_model_load(eng.get(), &dry, &dres), WARP_OK);
    EXPECT_EQ(dres.feasible, 1U);
    EXPECT_EQ(dres.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED));
    EXPECT_EQ(dres.vram_weights_bytes,
              MockMoeSpecFacade::kDenseBytes + MockMoeSpecFacade::kDrafterBytes);
    EXPECT_EQ(dres.feasibility.vram_moe_budget_bytes, 2ULL * kVmmPageBytes);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

TEST(C99EngineHostTest, RamParkedToVramActiveReconfigOrdersBeforeUnparkAndRollsBackMoeCap) {
    HostMockResidencyEnv res_env;
    auto rec = std::make_shared<MockMoeSpecRecord>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    ModelFootprintSpec moe_spec{};
    moe_spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4);
    moe_spec.pipeline_kind = WARP_PIPELINE_A;
    moe_spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    moe_spec.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    moe_spec.default_priority = WARP_MODEL_PRIORITY_P1;
    moe_spec.native_context_tokens = 32768U;
    moe_spec.vocab_size = static_cast<uint32_t>(kFakeVocabSize);
    moe_spec.hidden_size = 2816U;
    moe_spec.default_max_batch = 2U;
    moe_spec.weights.vram_bytes = MockMoeSpecFacade::kDenseBytes;
    moe_spec.weights.vram_drafter_bytes = MockMoeSpecFacade::kDrafterBytes;
    moe_spec.moe.vram_experts_bytes = MockMoeSpecFacade::kFullMoePages * kVmmPageBytes;
    moe_spec.moe.layers = MockMoeSpecFacade::kMoeLayers;
    moe_spec.moe.num_experts = MockMoeSpecFacade::kMoeExpertsPerLayer;
    moe_spec.moe.blob_stride_bytes = MockMoeSpecFacade::kMoeBlobStride;

    BudgetSnapshot budget{};
    budget.gpu_tier = WARP_TIER_16G;
    budget.sm_count = 36U;
    budget.vram_total_bytes = 15ULL * kMiB;
    budget.vram_usable_bytes = 15ULL * kMiB;
    budget.va_scratch_bytes = 2ULL * kMiB;
    budget.vram_reserved_runtime_overhead_bytes = 2ULL * kMiB;
    budget.vram_allocated_runtime_overhead_bytes = 2ULL * kMiB;
    budget.vram_budget_for_arenas_bytes = 13ULL * kMiB;
    budget.host.pinned_budget_bytes = 128ULL * kMiB;
    budget.host.ram_available_bytes = 256ULL * kMiB;
    budget.host.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    budget.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.base_budget_override = budget;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 128ULL * kMiB;
    hooks.footprint_inspector = [moe_spec](const warp_model_config_t&) {
        return Result<ModelFootprintSpec>::success(moe_spec);
    };
    hooks.model_loader = [&res_env, rec](const warp_model_config_t& cfg,
                                         const scheduler::SchedulerConfig& sched_cfg,
                                         const warp_prober_result_t&) -> ModelLoadOutcome {
        return ModelLoadOutcome{
            .facade = std::make_unique<MockMoeSpecFacade>(cfg.model_id, &res_env, sched_cfg, rec),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = (MockMoeSpecFacade::kFullMoePages * kVmmPageBytes) +
                                MockMoeSpecFacade::kStagingPinnedBytes,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // 1. Load active with MTP enabled (3 MoE pages), then park into RAM.
    warp_model_config_t cfg = make_model_cfg("gemma4:26b-reconf-order");
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 4096U;
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);
    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "gemma4:26b-reconf-order", WARP_RESIDENCY_RAM_PARKED),
        WARP_OK);
    {
        const std::scoped_lock lock(rec->mu);
        rec->events.clear();
    }

    // 2. RAM_PARKED -> VRAM_ACTIVE with speculative = DISABLED & 2 MoE pages MUST run
    //    reconfigure() BEFORE unpark() so on_weights_reactivated() never maps the disabled MTP.
    warp_model_config_t wake_cfg = cfg;
    wake_cfg.model_path = nullptr;
    wake_cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    wake_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    wake_cfg.moe_vram_budget_bytes = 2ULL * kVmmPageBytes;
    warp_model_load_result_t wres{};
    wres.struct_size = sizeof(wres);
    ASSERT_EQ(warp_model_load(eng.get(), &wake_cfg, &wres), WARP_OK);
    {
        const std::scoped_lock lock(rec->mu);
        ASSERT_EQ(rec->events.size(), 2U);
        EXPECT_EQ(rec->events[0], "reconfigure");
        EXPECT_EQ(rec->events[1], "reactivate");
        EXPECT_EQ(rec->spec_mode_on_reactivate, WARP_SPECULATIVE_DISABLED);
        EXPECT_FALSE(rec->drafter_mapped_on_reactivate);
    }

    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED));
    EXPECT_EQ(info.vram_weights_bytes, MockMoeSpecFacade::kDenseBytes);
    EXPECT_EQ(info.vram_moe_bytes, 2ULL * kVmmPageBytes);

    // 3. Failed unpark() during RAM_PARKED -> VRAM_ACTIVE reconfigure rolls back facade config
    //    AND restores old_moe_cap (2 pages) cleanly.
    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "gemma4:26b-reconf-order", WARP_RESIDENCY_RAM_PARKED),
        WARP_OK);
    MoeArena* moe = nullptr;
    {
        const std::scoped_lock lock(rec->mu);
        moe = rec->moe_arena_ptr;
        rec->events.clear();
        rec->fail_next_reactivate = true;
    }
    ASSERT_NE(moe, nullptr);
    ASSERT_EQ(moe->stats().max_pages, 2U);

    warp_model_config_t fail_wake = wake_cfg;
    fail_wake.speculative = WARP_SPECULATIVE_ENABLED;
    fail_wake.moe_vram_budget_bytes = 1ULL * kVmmPageBytes;
    warp_model_load_result_t fres{};
    fres.struct_size = sizeof(fres);
    EXPECT_EQ(warp_model_load(eng.get(), &fail_wake, &fres), WARP_ERR_OUT_OF_MEMORY);
    EXPECT_EQ(moe->stats().max_pages, 2U);
    {
        const std::scoped_lock lock(rec->mu);
        ASSERT_GE(rec->events.size(), 3U);
        EXPECT_EQ(rec->events[0], "reconfigure");
        EXPECT_EQ(rec->events[1], "reactivate");
        EXPECT_EQ(rec->events[2], "reconfigure"); // rollback while RAM_PARKED
        EXPECT_EQ(rec->last_active_spec_mode, WARP_SPECULATIVE_DISABLED);
    }
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

    // 4. Failed unpark() inside make_room_and_unpark restores old_moe_cap cleanly.
    ASSERT_EQ(moe->set_page_cap(4U), WARP_OK);
    {
        const std::scoped_lock lock(rec->mu);
        rec->fail_next_reactivate = true;
    }
    EXPECT_EQ(
        warp_model_set_residency(eng.get(), "gemma4:26b-reconf-order", WARP_RESIDENCY_VRAM_ACTIVE),
        WARP_ERR_OUT_OF_MEMORY);
    EXPECT_EQ(moe->stats().max_pages, 4U);

    // 5. Clean unpark & unload verify zero leaks after rollback.
    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "gemma4:26b-reconf-order", WARP_RESIDENCY_VRAM_ACTIVE),
        WARP_OK);
    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "gemma4:26b-reconf-order", WARP_RESIDENCY_UNLOADED),
        WARP_OK);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

namespace {

class FakeVisionPipeAFacade final : public scheduler::PipeAEngineFacade {
  public:
    struct Counters {
        std::atomic<uint64_t> submits{0ULL};
        std::atomic<uint64_t> media_consumed_calls{0ULL};
        std::atomic<uint64_t> last_media_span_count{0ULL};
        std::atomic<bool> block_decode{false};
        std::atomic<bool> prefill_consumed{false};
        std::atomic<bool> two_chunk_prefill{false};
        std::atomic<bool> block_second_prefill_chunk{false};
        std::atomic<bool> mid_prefill_reached{false};
        std::atomic<bool> score_ran_during_active_prefill{false};
        std::atomic<uint64_t> score_forced_calls{0ULL};
    };

    FakeVisionPipeAFacade(std::string model_id, bool vision_enabled,
                          std::shared_ptr<Counters> counters, bool audio_enabled = false,
                          int32_t hidden_size = 2816)
        : vision_enabled_(vision_enabled), audio_enabled_(audio_enabled),
          has_coupled_audio_(audio_enabled),
          vision_mode_(audio_enabled ? WARP_VISION_MODE_VRAM
                                     : (vision_enabled ? WARP_VISION_MODE_ENCODER_REGION
                                                       : WARP_VISION_MODE_DISABLED)),
          counters_(std::move(counters)) {
        info_.model_id = std::move(model_id);
        info_.vocab_size = kFakeVocabSize;
        info_.hidden_size = hidden_size;
        info_.num_layers = 30;
        info_.max_context_tokens = 8192;
        info_.vram_weights_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        dialect_.eos_token_ids = {1};
    }

    warp_status_t submit(const scheduler::GenerationRequest& req) override {
        for (const scheduler::MediaSpanDesc& sp : req.media_spans) {
            if (sp.kind == WARP_MEDIA_IMAGE_RGB8 && !vision_enabled_) {
                return WARP_ERR_UNSUPPORTED;
            }
            if (sp.kind == WARP_MEDIA_AUDIO_PCM16K && !audio_enabled_) {
                return WARP_ERR_UNSUPPORTED;
            }
            if (sp.kind != WARP_MEDIA_IMAGE_RGB8 && sp.kind != WARP_MEDIA_AUDIO_PCM16K) {
                return WARP_ERR_UNSUPPORTED;
            }
        }
        counters_->submits.fetch_add(1ULL);
        counters_->last_media_span_count.store(req.media_spans.size());
        Slot s{};
        s.request_id = req.request_id;
        s.max_new_tokens = req.max_new_tokens;
        for (const scheduler::MediaSpanDesc& sp : req.media_spans) {
            if (sp.kind == WARP_MEDIA_IMAGE_RGB8) {
                ++s.vision_count;
            } else if (sp.kind == WARP_MEDIA_AUDIO_PCM16K) {
                ++s.audio_count;
            }
        }
        s.on_media_consumed = req.on_media_consumed;
        slots_.push_back(std::move(s));
        return WARP_OK;
    }

    warp_status_t step(const scheduler::StepCallback& on_event) override {
        if (slots_.empty()) {
            return WARP_OK;
        }
        Slot& s = slots_.front();
        if (!s.prefill_done) {
            if (s.on_media_consumed) {
                auto cb = std::move(s.on_media_consumed);
                s.on_media_consumed = nullptr;
                cb();
                counters_->media_consumed_calls.fetch_add(1ULL);
            }
            if (s.prefill_chunks_done == 0) {
                vision_images_total_ += s.vision_count;
                vision_encode_time_us_ += (s.vision_count > 0U) ? 1234ULL : 0ULL;
                audio_clips_total_ += s.audio_count;
                audio_encode_time_us_ += (s.audio_count > 0U) ? 777ULL : 0ULL;
            }
            if (counters_->two_chunk_prefill.load()) {
                if (s.prefill_chunks_done == 0) {
                    s.prefill_chunks_done = 1;
                    counters_->mid_prefill_reached.store(true);
                    return WARP_OK;
                }
                if (counters_->block_second_prefill_chunk.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    return WARP_OK;
                }
            }
            s.prefill_chunks_done = 2;
            s.prefill_done = true;
            counters_->prefill_consumed.store(true);
            return WARP_OK;
        }
        if (counters_->block_decode.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return WARP_OK;
        }
        ++s.generated;
        const bool done = (s.generated >= s.max_new_tokens);
        scheduler::StepEvent ev{};
        ev.request_id = s.request_id;
        ev.token_id = 42;
        ev.logprob = -0.25F;
        ev.is_finished = done;
        ev.status = WARP_OK;
        ev.finish_reason = done ? WARP_FINISH_LENGTH : WARP_FINISH_NONE;
        if (on_event) {
            on_event(ev);
        }
        if (done) {
            slots_.pop_front();
        }
        return WARP_OK;
    }

    warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
        while (!slots_.empty()) {
            if (const warp_status_t st = step(on_event); st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    warp_status_t cancel(uint64_t request_id) override {
        std::erase_if(slots_, [request_id](const Slot& s) { return s.request_id == request_id; });
        return WARP_OK;
    }
    warp_status_t answer_now(uint64_t) override { return WARP_OK; }
    warp_status_t clear_cache() override { return WARP_OK; }
    warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                               scheduler::ForcedScoreResult&) override {
        return WARP_ERR_UNSUPPORTED;
    }
    warp_status_t score_forced_chunks(const scheduler::ForcedScoreRequest& req,
                                      const scheduler::ScoreChunkCallback& on_chunk) override {
        size_t img_cnt = 0U;
        size_t aud_cnt = 0U;
        for (const scheduler::MediaSpanDesc& sp : req.media_spans) {
            if (sp.kind == WARP_MEDIA_IMAGE_RGB8) {
                if (!vision_enabled_) {
                    return WARP_ERR_UNSUPPORTED;
                }
                ++img_cnt;
            } else if (sp.kind == WARP_MEDIA_AUDIO_PCM16K) {
                if (!audio_enabled_) {
                    return WARP_ERR_UNSUPPORTED;
                }
                ++aud_cnt;
            } else {
                return WARP_ERR_UNSUPPORTED;
            }
        }
        if (availability().has_active_prefill) {
            counters_->score_ran_during_active_prefill.store(true);
        }
        counters_->score_forced_calls.fetch_add(1ULL);
        counters_->last_media_span_count.store(req.media_spans.size());
        if (req.on_media_consumed) {
            req.on_media_consumed();
            counters_->media_consumed_calls.fetch_add(1ULL);
        }
        vision_images_total_ += img_cnt;
        vision_encode_time_us_ += (img_cnt > 0U) ? 500ULL : 0ULL;
        audio_clips_total_ += aud_cnt;
        audio_encode_time_us_ += (aud_cnt > 0U) ? 333ULL : 0ULL;
        const size_t n = req.token_ids.size() - 1U;
        constexpr size_t kMaxSlabEntries = 512U;
        for (size_t off = 0U; off < n; off += kMaxSlabEntries) {
            const size_t cnt = std::min(kMaxSlabEntries, n - off);
            std::vector<warp_score_entry_t> entries(cnt, warp_score_entry_t{-0.5F, 10});
            const bool is_final = (off + cnt == n);
            if (const warp_status_t st =
                    on_chunk(static_cast<uint32_t>(off), entries, 0U, is_final);
                st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    scheduler::EngineMetrics metrics() const override {
        scheduler::EngineMetrics m{};
        m.vram_weights_bytes = info_.vram_weights_bytes;
        m.vision.vision_images_total = vision_images_total_;
        m.vision.vision_encode_time_us = vision_encode_time_us_;
        m.vision.audio_clips_total = audio_clips_total_;
        m.vision.audio_encode_time_us = audio_encode_time_us_;
        return m;
    }
    const scheduler::EngineModelInfo& model_info() const override { return info_; }
    const sampling::ReasoningDialect& dialect() const override { return dialect_; }
    warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg, size_t, size_t) override {
        vision_mode_ = new_cfg.vision_mode;
        vision_enabled_ = (new_cfg.vision_mode != WARP_VISION_MODE_DISABLED);
        if (has_coupled_audio_) {
            audio_enabled_ = vision_enabled_;
        }
        return WARP_OK;
    }

    scheduler::MediaCapabilities media_capabilities() const noexcept override {
        return scheduler::MediaCapabilities{
            .vision =
                scheduler::VisionCapabilities{
                    .supported = vision_enabled_,
                    .has_weights = vision_enabled_,
                    .active_mode = vision_mode_,
                },
            .audio =
                scheduler::AudioCapabilities{
                    .supported = audio_enabled_,
                    .has_weights = audio_enabled_,
                },
        };
    }
    scheduler::EngineAvailability availability() const noexcept override {
        return scheduler::EngineAvailability{
            .has_active_prefill = std::ranges::any_of(slots_,
                                                      [](const Slot& s) noexcept {
                                                          return !s.prefill_done &&
                                                                 s.prefill_chunks_done > 0;
                                                      }),
        };
    }

  private:
    struct Slot {
        uint64_t request_id = 0ULL;
        int32_t max_new_tokens = 0;
        int32_t generated = 0;
        size_t vision_count = 0U;
        size_t audio_count = 0U;
        int prefill_chunks_done = 0;
        bool prefill_done = false;
        std::function<void()> on_media_consumed;
    };

    bool vision_enabled_ = false;
    bool audio_enabled_ = false;
    bool has_coupled_audio_ = false;
    warp_vision_mode_t vision_mode_ = WARP_VISION_MODE_DISABLED;
    std::shared_ptr<Counters> counters_;
    scheduler::EngineModelInfo info_{};
    sampling::ReasoningDialect dialect_{};
    std::deque<Slot> slots_;
    uint64_t vision_images_total_ = 0ULL;
    uint64_t vision_encode_time_us_ = 0ULL;
    uint64_t audio_clips_total_ = 0ULL;
    uint64_t audio_encode_time_us_ = 0ULL;
};

struct StagedMultimodalPayload {
    const int32_t* tokens_ptr = nullptr;
    uint32_t token_count = 0U;
};

StagedMultimodalPayload pack_test_multimodal_lease(void* lease_data, uint64_t lease_cap,
                                                   std::span<const int32_t> tokens,
                                                   std::span<const warp_media_item_desc_t> items) {
    auto* base = static_cast<uint8_t*>(lease_data);
    std::memset(base, 0, static_cast<size_t>(lease_cap));
    const uint32_t tok_off = sizeof(warp_media_payload_header_t);
    const uint32_t tok_bytes = static_cast<uint32_t>(tokens.size() * sizeof(int32_t));
    const uint32_t items_off = (tok_off + tok_bytes + 7U) & ~7U;
    const uint32_t items_bytes =
        static_cast<uint32_t>(items.size() * sizeof(warp_media_item_desc_t));
    uint64_t cursor = (static_cast<uint64_t>(items_off) + items_bytes + 63ULL) & ~63ULL;

    std::memcpy(base + tok_off, tokens.data(), tok_bytes);
    for (size_t i = 0U; i < items.size(); ++i) {
        warp_media_item_desc_t d = items[i];
        if (d.byte_offset == 0ULL) {
            d.byte_offset = cursor;
        }
        std::memcpy(base + items_off + (i * sizeof(d)), &d, sizeof(d));
        if (d.byte_offset + d.byte_length > cursor) {
            cursor = (d.byte_offset + d.byte_length + 63ULL) & ~63ULL;
        }
    }

    warp_media_payload_header_t hdr{};
    hdr.struct_size = sizeof(hdr);
    hdr.magic = WARP_MEDIA_PAYLOAD_MAGIC;
    hdr.token_count = static_cast<uint32_t>(tokens.size());
    hdr.item_count = static_cast<uint32_t>(items.size());
    hdr.tokens_byte_offset = tok_off;
    hdr.items_byte_offset = items_off;
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
    return StagedMultimodalPayload{
        .tokens_ptr = reinterpret_cast<const int32_t*>(base + tok_off),
        .token_count = hdr.token_count,
    };
}

} // namespace

TEST(C99EngineHostTest, MultimodalStagingValidationAndImmediateLeaseRelease) {
    auto vis_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();
    auto txt_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.model_loader = [vis_counters, txt_counters](const warp_model_config_t& cfg,
                                                      const scheduler::SchedulerConfig&,
                                                      const warp_prober_result_t&) {
        const bool is_vis = (std::string_view(cfg.model_id) == "vision-model");
        return ModelLoadOutcome{
            .facade = std::make_unique<FakeVisionPipeAFacade>(cfg.model_id, is_vis,
                                                              is_vis ? vis_counters : txt_counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    warp_model_config_t vcfg{};
    vcfg.struct_size = sizeof(vcfg);
    vcfg.model_id = "vision-model";
    vcfg.model_path = "/synthetic/vision.warp";
    vcfg.max_batch = 2U;
    vcfg.max_context_tokens = 8192U;
    vcfg.max_chunk_tokens = 512U;
    ASSERT_EQ(warp_model_load(eng.get(), &vcfg, nullptr), WARP_OK);

    warp_model_config_t tcfg = vcfg;
    tcfg.model_id = "text-only-model";
    ASSERT_EQ(warp_model_load(eng.get(), &tcfg, nullptr), WARP_OK);

    const std::array<int32_t, 8> prompt = {2, 10, 11, 12, 13, 14, 15, 16};
    // Each valid Gemma 4 vision image has dims divisible by 48 (16*3) and
    // (dim0/48)*(dim1/48) == token_count: 48x96 -> 1*2 == 2 soft tokens, 48*96*3 == 13824 B.
    const std::array<warp_media_item_desc_t, 2> two_items{{
        warp_media_item_desc_t{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 1U,
            .token_count = 2U,
            .dim0 = 48U,
            .dim1 = 96U,
            .dim2 = 3U,
            .byte_offset = 0ULL,
            .byte_length = 48ULL * 96ULL * 3ULL,
            .content_hash_lo = 0x1111ULL,
            .content_hash_hi = 0x2222ULL,
        },
        warp_media_item_desc_t{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 4U,
            .token_count = 2U,
            .dim0 = 48U,
            .dim1 = 96U,
            .dim2 = 3U,
            .byte_offset = 0ULL,
            .byte_length = 48ULL * 96ULL * 3ULL,
            .content_hash_lo = 0x3333ULL,
            .content_hash_hi = 0x4444ULL,
        },
    }};

    auto make_mm_req = [](uint64_t id, const char* mid, const StagedMultimodalPayload& p,
                          uint64_t lease_h, uint32_t task_kind) {
        warp_request_t r{};
        r.struct_size = sizeof(r);
        r.task_kind = task_kind;
        r.request_id = id;
        r.model_id = mid;
        r.prompt_tokens = p.tokens_ptr;
        r.prompt_token_count = p.token_count;
        r.staging_lease_handle = lease_h;
        r.max_new_tokens = (task_kind == WARP_TASK_GENERATE) ? 4U : 0U;
        r.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        r.top_p = 1.0F;
        return r;
    };

    // 1. Negative red-controls: corrupt magic, misaligned pixels, OOB, overlapping spans,
    //    dim2 != 3, dim0/dim1/token_count mismatch, > 64 spans, > 32 MiB visual soft tokens,
    //    wrong prompt ptr, and multimodal on text-only model.
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
        auto staged =
            pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt, two_items);

        // Text-only model -> WARP_ERR_UNSUPPORTED.
        auto r_txt =
            make_mm_req(100ULL, "text-only-model", staged, lease.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r_txt), WARP_ERR_UNSUPPORTED);

        // Wrong prompt_tokens pointer (not lease_base + tokens_byte_offset).
        auto r_ptr = make_mm_req(101ULL, "vision-model", staged, lease.handle, WARP_TASK_GENERATE);
        r_ptr.prompt_tokens = prompt.data();
        EXPECT_EQ(warp_submit(eng.get(), &r_ptr), WARP_ERR_INVALID_ARG);

        // Corrupt magic.
        auto* hdr = static_cast<warp_media_payload_header_t*>(lease.data);
        hdr->magic = 0xDEADBEEFU;
        auto r_bad = make_mm_req(102ULL, "vision-model", staged, lease.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        hdr->magic = WARP_MEDIA_PAYLOAD_MAGIC;

        // Misaligned pixel byte_offset (+1 off 64 B alignment).
        auto* item0 = reinterpret_cast<warp_media_item_desc_t*>(static_cast<uint8_t*>(lease.data) +
                                                                hdr->items_byte_offset);
        auto* item1 = item0 + 1;
        const uint64_t orig_off = item0->byte_offset;
        item0->byte_offset = orig_off + 1ULL;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        item0->byte_offset = orig_off;

        // OOB total_payload_bytes > lease.capacity_bytes.
        const uint64_t orig_total = hdr->total_payload_bytes;
        hdr->total_payload_bytes = lease.capacity_bytes + 64ULL;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        hdr->total_payload_bytes = orig_total;

        // Overlapping token spans (valid dims, overlapping offsets [1,3) and [2,4)).
        item1->token_offset = 2U;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        item1->token_offset = 4U;

        // Bad dim0/dim1/token_count mismatch: dim0 not divisible by 48.
        item0->dim0 = 50U;
        item0->byte_length = 50ULL * 96ULL * 3ULL;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        item0->dim0 = 48U;
        item0->byte_length = 48ULL * 96ULL * 3ULL;

        // Bad dim0/dim1/token_count mismatch: (dim0/48)*(dim1/48) != token_count.
        item0->token_count = 1U;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);
        item0->token_count = 2U;

        // Invalid channel count dim2 != 3.
        item0->dim2 = 4U;
        item0->byte_length = 48ULL * 96ULL * 4ULL;
        EXPECT_EQ(warp_submit(eng.get(), &r_bad), WARP_ERR_INVALID_ARG);

        // Caller retains lease ownership after all rejections.
        EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
    }

    // 1b. Upfront admission caps: > 64 spans, single image > 280 soft tokens, and > 32 MiB total
    //     visual embeddings MUST be rejected synchronously at warp_submit() while preserving lease.
    {
        // > 64 spans (65 valid 48x48 1-token images sharing one 64B-aligned pixel buffer).
        const std::vector<int32_t> prompt65(132U, 10);
        const uint64_t tok_off = sizeof(warp_media_payload_header_t);
        const uint64_t items_off = (tok_off + (prompt65.size() * sizeof(int32_t)) + 7ULL) & ~7ULL;
        const uint64_t pix_off =
            (items_off + (65ULL * sizeof(warp_media_item_desc_t)) + 63ULL) & ~63ULL;
        std::vector<warp_media_item_desc_t> spans65(65U);
        for (uint32_t i = 0U; i < 65U; ++i) {
            spans65[i] = warp_media_item_desc_t{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 1U + (i * 2U),
                .token_count = 1U,
                .dim0 = 48U,
                .dim1 = 48U,
                .dim2 = 3U,
                .byte_offset = pix_off,
                .byte_length = 48ULL * 48ULL * 3ULL,
                .content_hash_lo = i + 1ULL,
                .content_hash_hi = 0ULL,
            };
        }
        warp_staging_lease_t lease65{};
        lease65.struct_size = sizeof(lease65);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease65), WARP_OK);
        auto staged65 =
            pack_test_multimodal_lease(lease65.data, lease65.capacity_bytes, prompt65, spans65);
        auto r65 =
            make_mm_req(103ULL, "vision-model", staged65, lease65.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r65), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), lease65.handle), WARP_OK);

        // Single image > 280 soft tokens (15*48 x 19*48 = 720x912 -> 285 soft tokens).
        const std::vector<int32_t> prompt285(300U, 10);
        const std::array<warp_media_item_desc_t, 1> span285{{
            warp_media_item_desc_t{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 1U,
                .token_count = 285U,
                .dim0 = 720U,
                .dim1 = 912U,
                .dim2 = 3U,
                .byte_offset = 0ULL,
                .byte_length = 720ULL * 912ULL * 3ULL,
                .content_hash_lo = 1ULL,
                .content_hash_hi = 2ULL,
            },
        }};
        warp_staging_lease_t lease285{};
        lease285.struct_size = sizeof(lease285);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 2ULL * kMiB, &lease285), WARP_OK);
        auto staged285 =
            pack_test_multimodal_lease(lease285.data, lease285.capacity_bytes, prompt285, span285);
        auto r285 =
            make_mm_req(104ULL, "vision-model", staged285, lease285.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r285), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), lease285.handle), WARP_OK);

        // > 32 MiB total visual soft tokens: 22 valid 280-token images (14*48 x 20*48 = 672x960)
        // = 6160 soft tokens * 2816 hidden * 2 B = 34,693,120 B > 32 MiB (33,554,432 B).
        const std::vector<int32_t> prompt22(6200U, 10);
        const uint64_t items_off22 = (tok_off + (prompt22.size() * sizeof(int32_t)) + 7ULL) & ~7ULL;
        const uint64_t pix_off22 =
            (items_off22 + (22ULL * sizeof(warp_media_item_desc_t)) + 63ULL) & ~63ULL;
        std::vector<warp_media_item_desc_t> spans22(22U);
        for (uint32_t i = 0U; i < 22U; ++i) {
            spans22[i] = warp_media_item_desc_t{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 1U + (i * 280U),
                .token_count = 280U,
                .dim0 = 672U,
                .dim1 = 960U,
                .dim2 = 3U,
                .byte_offset = pix_off22,
                .byte_length = 672ULL * 960ULL * 3ULL,
                .content_hash_lo = 100ULL + i,
                .content_hash_hi = 0ULL,
            };
        }
        warp_staging_lease_t lease22{};
        lease22.struct_size = sizeof(lease22);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 3ULL * kMiB, &lease22), WARP_OK);
        auto staged22 =
            pack_test_multimodal_lease(lease22.data, lease22.capacity_bytes, prompt22, spans22);
        auto r22 =
            make_mm_req(105ULL, "vision-model", staged22, lease22.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r22), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), lease22.handle), WARP_OK);
    }

    // 2. Valid multimodal GENERATE: StagingLease MUST be released immediately after encode while
    //    decode is still blocked (staging_leases_live == 0 during decode!).
    {
        vis_counters->block_decode.store(true);
        vis_counters->prefill_consumed.store(false);
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
        auto staged =
            pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt, two_items);
        auto req = make_mm_req(200ULL, "vision-model", staged, lease.handle, WARP_TASK_GENERATE);
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!vis_counters->prefill_consumed.load() &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(vis_counters->prefill_consumed.load());

        warp_engine_metrics_t mid_m{};
        mid_m.struct_size = sizeof(mid_m);
        ASSERT_EQ(warp_engine_metrics(eng.get(), &mid_m), WARP_OK);
        EXPECT_EQ(mid_m.staging_leases_live, 0ULL);
        EXPECT_EQ(vis_counters->last_media_span_count.load(), 2ULL);
        EXPECT_EQ(vis_counters->media_consumed_calls.load(), 1ULL);

        vis_counters->block_decode.store(false);
        bool finished = false;
        while (!finished && std::chrono::steady_clock::now() < deadline) {
            std::array<warp_event_t, 16> evs{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                if (evs[i].request_id == 200ULL &&
                    (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            }
            if (!finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_TRUE(finished);
        warp_engine_metrics_t end_m{};
        end_m.struct_size = sizeof(end_m);
        ASSERT_EQ(warp_engine_metrics(eng.get(), &end_m), WARP_OK);
        EXPECT_EQ(end_m.staging_leases_live, 0ULL);
        EXPECT_EQ(end_m.vision_images_total, 2ULL);
        EXPECT_GT(end_m.vision_encode_time_us, 0ULL);
    }

    // 3. Valid multimodal SCORE_FORCED (with request_id == 0ULL) releases staging lease cleanly
    //    and drains score chunks.
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
        auto staged =
            pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt, two_items);
        auto req = make_mm_req(0ULL, "vision-model", staged, lease.handle, WARP_TASK_SCORE_FORCED);
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

        bool finished = false;
        uint32_t scored_total = 0U;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!finished && std::chrono::steady_clock::now() < deadline) {
            std::array<warp_event_t, 16> evs{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                if (evs[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle), WARP_OK);
                }
                if (evs[i].request_id == 0ULL) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    scored_total += evs[i].top_logprobs_count;
                    if ((evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = true;
                    }
                }
            }
            if (!finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_TRUE(finished);
        EXPECT_EQ(scored_total, 7U);
        warp_engine_metrics_t m{};
        m.struct_size = sizeof(m);
        ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
        EXPECT_EQ(m.staging_leases_live, 0ULL);
        EXPECT_EQ(m.output_slabs_live, 0ULL);
        EXPECT_EQ(m.vision_images_total, 4ULL);
    }

    // 4. Queued WARP_TASK_SCORE_FORCED MUST defer while target model has an active mid-prefill,
    //    then execute immediately after prefill finishes without colliding on vision_embed_arena_.
    {
        vis_counters->two_chunk_prefill.store(true);
        vis_counters->block_second_prefill_chunk.store(true);
        vis_counters->mid_prefill_reached.store(false);
        vis_counters->score_ran_during_active_prefill.store(false);
        const uint64_t score_calls_before = vis_counters->score_forced_calls.load();

        warp_staging_lease_t gen_lease{};
        gen_lease.struct_size = sizeof(gen_lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &gen_lease), WARP_OK);
        auto gen_staged =
            pack_test_multimodal_lease(gen_lease.data, gen_lease.capacity_bytes, prompt, two_items);
        auto gen_req =
            make_mm_req(400ULL, "vision-model", gen_staged, gen_lease.handle, WARP_TASK_GENERATE);
        ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!vis_counters->mid_prefill_reached.load() &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(vis_counters->mid_prefill_reached.load());

        // Submit SCORE_FORCED while request 400 is paused mid-prefill.
        warp_staging_lease_t score_lease{};
        score_lease.struct_size = sizeof(score_lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &score_lease), WARP_OK);
        auto score_staged = pack_test_multimodal_lease(score_lease.data, score_lease.capacity_bytes,
                                                       prompt, two_items);
        auto score_req = make_mm_req(401ULL, "vision-model", score_staged, score_lease.handle,
                                     WARP_TASK_SCORE_FORCED);
        ASSERT_EQ(warp_submit(eng.get(), &score_req), WARP_OK);

        // Give the worker several iterations while chunk 2 is blocked: SCORE_FORCED must remain
        // deferred!
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(vis_counters->score_forced_calls.load(), score_calls_before);
        EXPECT_FALSE(vis_counters->score_ran_during_active_prefill.load());

        // Unblock chunk 2 -> prefill completes, deferred SCORE_FORCED runs cleanly, both finish.
        vis_counters->block_second_prefill_chunk.store(false);
        bool gen_done = false;
        bool score_done = false;
        while ((!gen_done || !score_done) && std::chrono::steady_clock::now() < deadline) {
            std::array<warp_event_t, 16> evs{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                if (evs[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle), WARP_OK);
                }
                if (evs[i].request_id == 400ULL &&
                    (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    gen_done = true;
                }
                if (evs[i].request_id == 401ULL &&
                    (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    score_done = true;
                }
            }
            if (!gen_done || !score_done) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_TRUE(gen_done);
        ASSERT_TRUE(score_done);
        EXPECT_EQ(vis_counters->score_forced_calls.load(), score_calls_before + 1ULL);
        EXPECT_FALSE(vis_counters->score_ran_during_active_prefill.load());
        vis_counters->two_chunk_prefill.store(false);
    }
}

// Builds a multimodal warp_request_t bound to a staged pinned lease for negative rejection checks.
warp_request_t make_multimodal_rejection_request(uint64_t id, const char* model_id,
                                                 const StagedMultimodalPayload& payload,
                                                 uint64_t lease_handle, uint32_t task_kind) {
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = task_kind;
    req.request_id = id;
    req.model_id = model_id;
    req.prompt_tokens = payload.tokens_ptr;
    req.prompt_token_count = payload.token_count;
    req.staging_lease_handle = lease_handle;
    req.max_new_tokens = (task_kind == WARP_TASK_GENERATE) ? 4U : 0U;
    req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
    req.top_p = 1.0F;
    return req;
}

// Verifies audio multimodal payloads are rejected synchronously without leaking the caller's lease.
void assert_audio_payload_rejected_without_leak(warp_engine_t* eng, std::span<const int32_t> prompt,
                                                uint64_t req_id_base,
                                                std::span<const warp_media_item_desc_t> items) {
    auto assert_live_leases = [&](uint64_t expected) {
        warp_engine_metrics_t metrics{};
        metrics.struct_size = sizeof(metrics);
        ASSERT_EQ(warp_engine_metrics(eng, &metrics), WARP_OK);
        EXPECT_EQ(metrics.staging_leases_live, expected);
    };

    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng, 65536ULL, &lease), WARP_OK);
    assert_live_leases(1ULL);

    auto staged = pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt, items);
    auto r_gen = make_multimodal_rejection_request(req_id_base, "vision-model", staged,
                                                   lease.handle, WARP_TASK_GENERATE);
    EXPECT_EQ(warp_submit(eng, &r_gen), WARP_ERR_UNSUPPORTED);

    auto r_score = make_multimodal_rejection_request(req_id_base + 1ULL, "vision-model", staged,
                                                     lease.handle, WARP_TASK_SCORE_FORCED);
    EXPECT_EQ(warp_submit(eng, &r_score), WARP_ERR_UNSUPPORTED);

    auto r_txt = make_multimodal_rejection_request(req_id_base + 2ULL, "text-only-model", staged,
                                                   lease.handle, WARP_TASK_GENERATE);
    EXPECT_EQ(warp_submit(eng, &r_txt), WARP_ERR_UNSUPPORTED);

    // Caller retains lease ownership on synchronous rejection and releases cleanly.
    assert_live_leases(1ULL);
    EXPECT_EQ(warp_staging_release(eng, lease.handle), WARP_OK);
    assert_live_leases(0ULL);
}

warp_media_item_desc_t make_test_media_desc(uint32_t kind, uint32_t token_offset,
                                            uint32_t token_count, uint32_t dim0, uint32_t dim1,
                                            uint32_t dim2, uint64_t hash_lo, uint64_t hash_hi) {
    return warp_media_item_desc_t{
        .kind = kind,
        .token_offset = token_offset,
        .token_count = token_count,
        .dim0 = dim0,
        .dim1 = dim1,
        .dim2 = dim2,
        .byte_offset = 0ULL,
        .byte_length = static_cast<uint64_t>(dim0) * dim1 * dim2,
        .content_hash_lo = hash_lo,
        .content_hash_hi = hash_hi,
    };
}

// Phase 18 negative control: C++ engine rejects audio kinds on image-only/text-only models
// until Phases 19/20 wire the audio runners, without leaking staged leases or invoking runners.
TEST(C99EngineHostTest, RejectsAudioMultimodalPayloadsWithoutLeakingLeases) {
    auto vis_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();
    auto txt_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.model_loader = [vis_counters, txt_counters](const warp_model_config_t& cfg,
                                                      const scheduler::SchedulerConfig&,
                                                      const warp_prober_result_t&) {
        const bool is_vis = (std::string_view(cfg.model_id) == "vision-model");
        return ModelLoadOutcome{
            .facade = std::make_unique<FakeVisionPipeAFacade>(cfg.model_id, is_vis,
                                                              is_vis ? vis_counters : txt_counters),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    warp_model_config_t vcfg{};
    vcfg.struct_size = sizeof(vcfg);
    vcfg.model_id = "vision-model";
    vcfg.model_path = "/synthetic/vision.warp";
    vcfg.max_batch = 2U;
    vcfg.max_context_tokens = 8192U;
    vcfg.max_chunk_tokens = 512U;
    ASSERT_EQ(warp_model_load(eng.get(), &vcfg, nullptr), WARP_OK);

    warp_model_config_t tcfg = vcfg;
    tcfg.model_id = "text-only-model";
    ASSERT_EQ(warp_model_load(eng.get(), &tcfg, nullptr), WARP_OK);

    // Stage standalone AUDIO_PCM16K, standalone AUDIO_MEL128, and mixed IMAGE_RGB8 + AUDIO_PCM16K.
    const std::array<int32_t, 8> prompt = {2, 10, 11, 12, 13, 14, 15, 16};
    const auto pcm_item =
        make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 640U, 1U, 4U, 0xAA01ULL, 0xBB02ULL);
    const auto mel_item =
        make_test_media_desc(WARP_MEDIA_AUDIO_MEL128, 1U, 1U, 4U, 128U, 4U, 0xCC03ULL, 0xDD04ULL);
    const std::array<warp_media_item_desc_t, 2> mixed_items{{
        make_test_media_desc(WARP_MEDIA_IMAGE_RGB8, 1U, 2U, 48U, 96U, 3U, 0x1111ULL, 0x2222ULL),
        make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 4U, 1U, 640U, 1U, 4U, 0x3333ULL, 0x4444ULL),
    }};

    assert_audio_payload_rejected_without_leak(
        eng.get(), prompt, 500ULL, std::span<const warp_media_item_desc_t>(&pcm_item, 1U));
    assert_audio_payload_rejected_without_leak(
        eng.get(), prompt, 510ULL, std::span<const warp_media_item_desc_t>(&mel_item, 1U));
    assert_audio_payload_rejected_without_leak(eng.get(), prompt, 520ULL, mixed_items);

    EXPECT_EQ(vis_counters->media_consumed_calls.load(), 0ULL);
    EXPECT_EQ(txt_counters->media_consumed_calls.load(), 0ULL);
}

TEST(C99EngineHostTest, TrimodalAudioPcm16kAdmissionTailsAnd32MiBCeiling) {
    auto tri_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();
    auto vis_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();
    auto txt_counters = std::make_shared<FakeVisionPipeAFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 16ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.model_loader = [tri_counters, vis_counters, txt_counters](
                             const warp_model_config_t& cfg, const scheduler::SchedulerConfig&,
                             const warp_prober_result_t&) {
        const std::string_view id(cfg.model_id);
        if (id == "trimodal-12b") {
            return ModelLoadOutcome{
                .facade = std::make_unique<FakeVisionPipeAFacade>(cfg.model_id, true, tri_counters,
                                                                  /*audio_enabled=*/true,
                                                                  /*hidden_size=*/3840),
                .classify_facade = nullptr,
                .vram_kv_budget_bytes = 0ULL,
                .pinned_ram_bytes = 0ULL,
                .status = WARP_OK,
                .error = {},
            };
        }
        const bool is_vis = (id == "vision-only-26b");
        return ModelLoadOutcome{
            .facade = std::make_unique<FakeVisionPipeAFacade>(
                cfg.model_id, is_vis, is_vis ? vis_counters : txt_counters,
                /*audio_enabled=*/false, /*hidden_size=*/2816),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.model_id = "trimodal-12b";
    cfg.model_path = "/synthetic/trimodal12b.warp";
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 8192U;
    cfg.max_chunk_tokens = 512U;
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    cfg.model_id = "vision-only-26b";
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    cfg.model_id = "text-only";
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    // 1. Verify warp_models_query propagates has_vision and has_audio accurately.
    {
        std::array<warp_model_info_t, 4> infos{};
        for (warp_model_info_t& info : infos) {
            info.struct_size = sizeof(info);
        }
        uint32_t count = 0U;
        ASSERT_EQ(warp_models_query(eng.get(), infos.data(), 4U, &count), WARP_OK);
        ASSERT_EQ(count, 3U);
        bool saw_tri = false;
        bool saw_vis = false;
        bool saw_txt = false;
        for (uint32_t i = 0U; i < count; ++i) {
            EXPECT_EQ(infos[i].vram_audio_bytes, 0ULL);
            EXPECT_EQ(infos[i].pinned_audio_bytes, 0ULL);
            EXPECT_EQ(infos[i].pipeline, static_cast<uint32_t>(WARP_PIPELINE_A));
            EXPECT_EQ(infos[i].embedding_dim, 0U);
            const std::string_view mid(infos[i].model_id);
            if (mid == "trimodal-12b") {
                saw_tri = true;
                EXPECT_EQ(infos[i].has_vision, 1U);
                EXPECT_EQ(infos[i].has_audio, 1U);
                EXPECT_EQ(infos[i].audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_VRAM));
                EXPECT_EQ(infos[i].hidden_size, 3840U);
            } else if (mid == "vision-only-26b") {
                saw_vis = true;
                EXPECT_EQ(infos[i].has_vision, 1U);
                EXPECT_EQ(infos[i].has_audio, 0U);
                EXPECT_EQ(infos[i].audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));
            } else if (mid == "text-only") {
                saw_txt = true;
                EXPECT_EQ(infos[i].has_vision, 0U);
                EXPECT_EQ(infos[i].has_audio, 0U);
                EXPECT_EQ(infos[i].audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));
            }
        }
        EXPECT_TRUE(saw_tri && saw_vis && saw_txt);
    }

    auto drain_request = [&](uint64_t req_id) {
        bool finished = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!finished && std::chrono::steady_clock::now() < deadline) {
            std::array<warp_event_t, 16> evs{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                if (evs[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle), WARP_OK);
                }
                if (evs[i].request_id == req_id &&
                    (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    finished = true;
                }
            }
            if (!finished) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        ASSERT_TRUE(finished);
    };

    // 2. Accept 750-token (30 s, > max_chunk_tokens = 512!) AUDIO_PCM16K on trimodal-12b
    //    for both GENERATE and SCORE_FORCED, while rejecting the same payload on vision-only-26b.
    {
        const std::vector<int32_t> prompt_760(760U, 10);
        const auto clip_30s = make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 5U, 750U, 480000U, 1U,
                                                   4U, 0xA001ULL, 0xB002ULL);
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 4ULL * kMiB, &lease), WARP_OK);
        auto staged =
            pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt_760,
                                       std::span<const warp_media_item_desc_t>(&clip_30s, 1U));

        // Vision-only 26b rejects AUDIO_PCM16K with WARP_ERR_UNSUPPORTED (lease preserved).
        auto r_26b = make_multimodal_rejection_request(600ULL, "vision-only-26b", staged,
                                                       lease.handle, WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &r_26b), WARP_ERR_UNSUPPORTED);

        // Trimodal 12b accepts 750-token audio (> 512 chunk) cleanly!
        auto r_gen = make_multimodal_rejection_request(601ULL, "trimodal-12b", staged, lease.handle,
                                                       WARP_TASK_GENERATE);
        ASSERT_EQ(warp_submit(eng.get(), &r_gen), WARP_OK);
        drain_request(601ULL);

        // Also accept 750-token audio on WARP_TASK_SCORE_FORCED.
        warp_staging_lease_t score_lease{};
        score_lease.struct_size = sizeof(score_lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 4ULL * kMiB, &score_lease), WARP_OK);
        auto score_staged =
            pack_test_multimodal_lease(score_lease.data, score_lease.capacity_bytes, prompt_760,
                                       std::span<const warp_media_item_desc_t>(&clip_30s, 1U));
        auto r_score = make_multimodal_rejection_request(
            602ULL, "trimodal-12b", score_staged, score_lease.handle, WARP_TASK_SCORE_FORCED);
        ASSERT_EQ(warp_submit(eng.get(), &r_score), WARP_OK);
        drain_request(602ULL);

        warp_engine_metrics_t m{};
        m.struct_size = sizeof(m);
        ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
        EXPECT_EQ(m.staging_leases_live, 0ULL);
        EXPECT_EQ(m.audio_clips_total, 2ULL);
        EXPECT_EQ(m.audio_encode_time_us, 777ULL + 333ULL);
        EXPECT_EQ(m.vision_images_total, 0ULL);
    }

    // 3. Accept short < 640 and non-multiple audio tails: 1 -> 1 tok, 639 -> 1 tok, 641 -> 2 tok.
    {
        struct TailCase {
            uint64_t req_id;
            uint32_t samples;
            uint32_t tokens;
        };
        const std::array<TailCase, 3U> tails{{
            {610ULL, 1U, 1U},
            {611ULL, 639U, 1U},
            {612ULL, 641U, 2U},
        }};
        const std::array<int32_t, 8> short_prompt = {2, 10, 11, 12, 13, 14, 15, 16};
        for (const TailCase& tc : tails) {
            const auto item = make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, tc.tokens,
                                                   tc.samples, 1U, 4U, tc.req_id, 0ULL);
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
            auto staged =
                pack_test_multimodal_lease(lease.data, lease.capacity_bytes, short_prompt,
                                           std::span<const warp_media_item_desc_t>(&item, 1U));
            auto req = make_multimodal_rejection_request(tc.req_id, "trimodal-12b", staged,
                                                         lease.handle, WARP_TASK_GENERATE);
            ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK) << "samples=" << tc.samples;
            drain_request(tc.req_id);
        }
    }

    // 4. Negative red controls on trimodal-12b (bad dims, > 120 s, wrong token_count, MEL128,
    //    unknown kind) must reject synchronously while keeping caller lease intact.
    {
        const std::array<int32_t, 16> prompt16 = {2,  10, 11, 12, 13, 14, 15, 16,
                                                  17, 18, 19, 20, 21, 22, 23, 24};
        auto check_reject = [&](uint64_t id, const warp_media_item_desc_t& bad_item,
                                warp_status_t expected_status) {
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
            auto staged =
                pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt16,
                                           std::span<const warp_media_item_desc_t>(&bad_item, 1U));
            auto req = make_multimodal_rejection_request(id, "trimodal-12b", staged, lease.handle,
                                                         WARP_TASK_GENERATE);
            EXPECT_EQ(warp_submit(eng.get(), &req), expected_status) << "id=" << id;
            EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
        };

        // MEL128 unsupported on Pipeline A.
        check_reject(
            620ULL, make_test_media_desc(WARP_MEDIA_AUDIO_MEL128, 1U, 1U, 4U, 128U, 4U, 1ULL, 0ULL),
            WARP_ERR_UNSUPPORTED);
        // Unknown kind -> INVALID_ARG.
        check_reject(621ULL, make_test_media_desc(99U, 1U, 1U, 640U, 1U, 4U, 1ULL, 0ULL),
                     WARP_ERR_INVALID_ARG);
        // dim0 == 0 -> INVALID_ARG.
        check_reject(622ULL,
                     make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 0U, 1U, 4U, 1ULL, 0ULL),
                     WARP_ERR_INVALID_ARG);
        // dim0 > 1,920,000 (120 s cap) -> INVALID_ARG.
        {
            warp_media_item_desc_t over_cap{};
            over_cap.kind = WARP_MEDIA_AUDIO_PCM16K;
            over_cap.token_offset = 1U;
            over_cap.token_count = 3001U;
            over_cap.dim0 = scheduler::kMaxAudioPcm16kSamples + 1U;
            over_cap.dim1 = 1U;
            over_cap.dim2 = 4U;
            over_cap.byte_length = static_cast<uint64_t>(over_cap.dim0) * 4ULL;
            const std::vector<int32_t> p3010(3010U, 10);
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            ASSERT_EQ(warp_staging_acquire(eng.get(), 8ULL * kMiB, &lease), WARP_OK);
            auto staged =
                pack_test_multimodal_lease(lease.data, lease.capacity_bytes, p3010,
                                           std::span<const warp_media_item_desc_t>(&over_cap, 1U));
            auto req = make_multimodal_rejection_request(623ULL, "trimodal-12b", staged,
                                                         lease.handle, WARP_TASK_GENERATE);
            EXPECT_EQ(warp_submit(eng.get(), &req), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
        }
        // Wrong dim1 != 1, dim2 != 4, wrong token_count (641 samples needs 2 tokens, not 1),
        // wrong byte_length.
        check_reject(
            624ULL, make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 640U, 2U, 4U, 1ULL, 0ULL),
            WARP_ERR_INVALID_ARG);
        check_reject(
            625ULL, make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 640U, 1U, 2U, 1ULL, 0ULL),
            WARP_ERR_INVALID_ARG);
        check_reject(
            626ULL, make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 641U, 1U, 4U, 1ULL, 0ULL),
            WARP_ERR_INVALID_ARG);
        {
            auto bad_len =
                make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 640U, 1U, 4U, 1ULL, 0ULL);
            bad_len.byte_length -= 4ULL;
            check_reject(627ULL, bad_len, WARP_ERR_INVALID_ARG);
        }
    }

    // 5. Exact 32 MiB media embedding VA ceiling at hidden_size == 3840:
    //    4,369 combined image+audio tokens (15 * 280 + 169) * 3840 * 2 = 33,553,920 B <= 32 MiB -> OK!
    //    4,370 combined image+audio tokens (15 * 280 + 170) * 3840 * 2 = 33,561,600 B >  32 MiB -> INVALID_ARG!
    {
        auto build_ceiling_items = [](uint32_t audio_tokens, uint64_t& out_tok_count) {
            const uint32_t total_soft = (15U * 280U) + audio_tokens;
            out_tok_count = static_cast<uint64_t>(total_soft) + 16ULL;
            const uint64_t tok_off = sizeof(warp_media_payload_header_t);
            const uint64_t items_off = (tok_off + (out_tok_count * sizeof(int32_t)) + 7ULL) & ~7ULL;
            const uint64_t img_pix_off =
                (items_off + (16ULL * sizeof(warp_media_item_desc_t)) + 63ULL) & ~63ULL;
            constexpr uint64_t kImgBytes = 672ULL * 960ULL * 3ULL;
            const uint64_t aud_off = (img_pix_off + kImgBytes + 63ULL) & ~63ULL;

            std::vector<warp_media_item_desc_t> items;
            items.reserve(16U);
            for (uint32_t i = 0U; i < 15U; ++i) {
                items.push_back(warp_media_item_desc_t{
                    .kind = WARP_MEDIA_IMAGE_RGB8,
                    .token_offset = 1U + (i * 280U),
                    .token_count = 280U,
                    .dim0 = 672U,
                    .dim1 = 960U,
                    .dim2 = 3U,
                    .byte_offset = img_pix_off,
                    .byte_length = kImgBytes,
                    .content_hash_lo = 1000ULL + i,
                    .content_hash_hi = 0ULL,
                });
            }
            const uint32_t aud_samples = audio_tokens * scheduler::kAudioPcm16kSamplesPerToken;
            items.push_back(warp_media_item_desc_t{
                .kind = WARP_MEDIA_AUDIO_PCM16K,
                .token_offset = 1U + (15U * 280U),
                .token_count = audio_tokens,
                .dim0 = aud_samples,
                .dim1 = 1U,
                .dim2 = 4U,
                .byte_offset = aud_off,
                .byte_length = static_cast<uint64_t>(aud_samples) * 4ULL,
                .content_hash_lo = 2000ULL + audio_tokens,
                .content_hash_hi = 0ULL,
            });
            return items;
        };

        // 4,370 tokens -> REJECTED synchronously (lease retained & released cleanly).
        {
            uint64_t prompt_len = 0ULL;
            const auto items_4370 = build_ceiling_items(170U, prompt_len);
            const std::vector<int32_t> prompt_4370(static_cast<size_t>(prompt_len), 10);
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            ASSERT_EQ(warp_staging_acquire(eng.get(), 4ULL * kMiB, &lease), WARP_OK);
            auto staged = pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt_4370,
                                                     items_4370);
            auto req = make_multimodal_rejection_request(630ULL, "trimodal-12b", staged,
                                                         lease.handle, WARP_TASK_GENERATE);
            EXPECT_EQ(warp_submit(eng.get(), &req), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
        }

        // 4,369 tokens -> ACCEPTED and completes cleanly with 0 leaked leases!
        {
            uint64_t prompt_len = 0ULL;
            const auto items_4369 = build_ceiling_items(169U, prompt_len);
            const std::vector<int32_t> prompt_4369(static_cast<size_t>(prompt_len), 10);
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            ASSERT_EQ(warp_staging_acquire(eng.get(), 4ULL * kMiB, &lease), WARP_OK);
            auto staged = pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt_4369,
                                                     items_4369);
            auto req = make_multimodal_rejection_request(631ULL, "trimodal-12b", staged,
                                                         lease.handle, WARP_TASK_GENERATE);
            ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
            drain_request(631ULL);

            warp_engine_metrics_t m{};
            m.struct_size = sizeof(m);
            ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
            EXPECT_EQ(m.staging_leases_live, 0ULL);
            EXPECT_EQ(m.vision_images_total, 15ULL);
            EXPECT_EQ(m.audio_clips_total, 6ULL);
        }
    }
}

TEST(C99EngineHostTest, AlwaysResidentUnifiedDisabledClearsCapabilitiesAndRejectsEncoderRegion) {
    auto counters = std::make_shared<FakeVisionPipeAFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.footprint_inspector = [](const warp_model_config_t&) {
        ModelFootprintSpec spec{};
        spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
        spec.native_context_tokens = 262144U;
        spec.vocab_size = kFakeVocabSize;
        spec.hidden_size = 3840U;
        spec.default_max_batch = 4U;
        spec.weights.vram_bytes = 2ULL * kGiB;
        spec.vision.bytes = 100ULL * kMiB;
        spec.vision.always_resident = true;
        spec.vision.has_audio = true;
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [counters](const warp_model_config_t& cfg,
                                    const scheduler::SchedulerConfig& scfg,
                                    const warp_prober_result_t&) {
        const bool media_on = (scfg.vision_mode != WARP_VISION_MODE_DISABLED);
        return ModelLoadOutcome{
            .facade = std::make_unique<FakeVisionPipeAFacade>(cfg.model_id, media_on, counters,
                                                              /*audio_enabled=*/media_on,
                                                              /*hidden_size=*/3840),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // 1. ENCODER_REGION rejected with WARP_ERR_UNSUPPORTED on always-resident model.
    warp_model_config_t bad_cfg{};
    bad_cfg.struct_size = sizeof(bad_cfg);
    bad_cfg.model_id = "gemma12b-bad";
    bad_cfg.model_path = "/synthetic/gemma12b.warp";
    bad_cfg.max_batch = 2U;
    bad_cfg.max_context_tokens = 8192U;
    bad_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    warp_model_load_result_t bad_res{};
    bad_res.struct_size = sizeof(bad_res);
    EXPECT_EQ(warp_model_load(eng.get(), &bad_cfg, &bad_res), WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(bad_res.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE));

    // 2. DISABLED clears has_vision and has_audio, reports 0 B media VRAM, and rejects audio.
    warp_model_config_t dis_cfg = bad_cfg;
    dis_cfg.model_id = "gemma12b-dis";
    dis_cfg.vision_mode = WARP_VISION_MODE_DISABLED;
    warp_model_load_result_t dis_res{};
    dis_res.struct_size = sizeof(dis_res);
    ASSERT_EQ(warp_model_load(eng.get(), &dis_cfg, &dis_res), WARP_OK);
    EXPECT_EQ(dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    EXPECT_EQ(dis_res.vram_vision_bytes, 0ULL);
    EXPECT_EQ(dis_res.pinned_vision_bytes, 0ULL);

    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(info.has_vision, 0U);
    EXPECT_EQ(info.has_audio, 0U);
    EXPECT_EQ(info.vram_vision_bytes, 0ULL);

    const std::array<int32_t, 8> prompt = {2, 10, 11, 12, 13, 14, 15, 16};
    const auto pcm_item =
        make_test_media_desc(WARP_MEDIA_AUDIO_PCM16K, 1U, 1U, 640U, 1U, 4U, 0x11ULL, 0x22ULL);
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
    auto staged =
        pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt,
                                   std::span<const warp_media_item_desc_t>(&pcm_item, 1U));
    auto r_dis = make_multimodal_rejection_request(700ULL, "gemma12b-dis", staged, lease.handle,
                                                   WARP_TASK_GENERATE);
    EXPECT_EQ(warp_submit(eng.get(), &r_dis), WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
}

TEST(C99EngineHostTest, EmbedRequestValidationAndAudioModePropagation) {
    auto counters = std::make_shared<FakeVisionPipeAFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.footprint_inspector = [](const warp_model_config_t& cfg) {
        ModelFootprintSpec spec{};
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
        spec.native_context_tokens = 262144U;
        spec.vocab_size = kFakeVocabSize;
        spec.hidden_size = 3840U;
        spec.default_max_batch = 4U;
        spec.weights.vram_bytes = 2ULL * kGiB;
        if (std::string_view(cfg.model_id).starts_with("unified")) {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
            spec.vision.bytes = 100ULL * kMiB;
            spec.vision.always_resident = true;
            spec.vision.has_audio = true;
        } else {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4);
        }
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [counters](const warp_model_config_t& cfg,
                                    const scheduler::SchedulerConfig& scfg,
                                    const warp_prober_result_t&) {
        const bool is_unified = std::string_view(cfg.model_id).starts_with("unified");
        const bool media_on = is_unified && (scfg.vision_mode != WARP_VISION_MODE_DISABLED);
        return ModelLoadOutcome{
            .facade = std::make_unique<FakeVisionPipeAFacade>(cfg.model_id, media_on, counters,
                                                              /*audio_enabled=*/media_on,
                                                              /*hidden_size=*/3840),
            .classify_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // 1. audio_mode must propagate through ModelLoadPayload into feasibility (not silently AUTO).
    warp_model_config_t base_cfg{};
    base_cfg.struct_size = sizeof(base_cfg);
    base_cfg.model_path = "/synthetic/model.warp";
    base_cfg.max_batch = 2U;
    base_cfg.max_context_tokens = 8192U;

    {
        warp_model_config_t txt_enc = base_cfg;
        txt_enc.model_id = "text-only-enc";
        txt_enc.audio_mode = WARP_AUDIO_MODE_ENCODER_REGION;
        warp_model_load_result_t res{};
        res.struct_size = sizeof(res);
        EXPECT_EQ(warp_model_load(eng.get(), &txt_enc, &res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));

        warp_model_config_t txt_vram = base_cfg;
        txt_vram.model_id = "text-only-vram";
        txt_vram.audio_mode = WARP_AUDIO_MODE_VRAM;
        res = {};
        res.struct_size = sizeof(res);
        EXPECT_EQ(warp_model_load(eng.get(), &txt_vram, &res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));
    }
    {
        warp_model_config_t uni_enc = base_cfg;
        uni_enc.model_id = "unified-enc";
        uni_enc.audio_mode = WARP_AUDIO_MODE_ENCODER_REGION;
        warp_model_load_result_t res{};
        res.struct_size = sizeof(res);
        EXPECT_EQ(warp_model_load(eng.get(), &uni_enc, &res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));

        warp_model_config_t uni_conflict = base_cfg;
        uni_conflict.model_id = "unified-conflict";
        uni_conflict.vision_mode = WARP_VISION_MODE_DISABLED;
        uni_conflict.audio_mode = WARP_AUDIO_MODE_VRAM;
        res = {};
        res.struct_size = sizeof(res);
        EXPECT_EQ(warp_model_load(eng.get(), &uni_conflict, &res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));
    }

    // Load a model cleanly for non-null WARP_TASK_EMBED submission validation.
    warp_model_config_t ok_cfg = base_cfg;
    ok_cfg.model_id = "unified-ok";
    ASSERT_EQ(warp_model_load(eng.get(), &ok_cfg, nullptr), WARP_OK);

    // Coupled hot reconfig: VRAM -> DISABLED -> VRAM with audio_mode = AUTO succeeds cleanly.
    {
        warp_model_config_t reconf_dis = ok_cfg;
        reconf_dis.model_path = nullptr;
        reconf_dis.vision_mode = WARP_VISION_MODE_DISABLED;
        warp_model_load_result_t dis_res{};
        dis_res.struct_size = sizeof(dis_res);
        ASSERT_EQ(warp_model_load(eng.get(), &reconf_dis, &dis_res), WARP_OK);
        EXPECT_EQ(dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(dis_res.audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));

        warp_model_config_t reconf_vram = ok_cfg;
        reconf_vram.model_path = nullptr;
        reconf_vram.vision_mode = WARP_VISION_MODE_VRAM;
        warp_model_load_result_t en_res{};
        en_res.struct_size = sizeof(en_res);
        ASSERT_EQ(warp_model_load(eng.get(), &reconf_vram, &en_res), WARP_OK);
        EXPECT_EQ(en_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
        EXPECT_EQ(en_res.audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_VRAM));
    }

    // 2. Non-null engine WARP_TASK_EMBED validation: invalid requests -> WARP_ERR_INVALID_ARG;
    //    well-formed requests reach admission/submit and return WARP_ERR_UNSUPPORTED.
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    ASSERT_EQ(warp_staging_acquire(eng.get(), 4096ULL, &lease), WARP_OK);

    const std::array<int32_t, 2> dummy_prompt = {1, 2};
    warp_request_t emb{};
    emb.struct_size = sizeof(emb);
    emb.task_kind = WARP_TASK_EMBED;
    emb.request_id = 8100ULL;
    emb.model_id = "unified-ok";
    emb.staging_lease_handle = lease.handle;
    emb.priority = WARP_PRIORITY_P0_ULTRA;

    {
        warp_request_t bad = emb;
        bad.staging_lease_handle = 0ULL;
        EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);

        bad = emb;
        bad.prompt_tokens = dummy_prompt.data();
        EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);

        bad = emb;
        bad.prompt_tokens = dummy_prompt.data();
        bad.prompt_token_count = 2U;
        EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);

        bad = emb;
        bad.prompt_token_count = 2U;
        EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);

        for (const uint32_t bad_flag :
             {WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, WARP_REQ_FLAG_USE_PREFIX_CACHE,
              WARP_REQ_FLAG_ENABLE_THINKING}) {
            bad = emb;
            bad.flags = bad_flag;
            EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);
        }

        bad = emb;
        bad.embed_dimensions = 192U;
        EXPECT_EQ(warp_submit(eng.get(), &bad), WARP_ERR_INVALID_ARG);
    }

    for (const uint32_t dim : {0U, 128U, 256U, 512U, 768U}) {
        warp_request_t ok_emb = emb;
        ok_emb.embed_dimensions = dim;
        EXPECT_EQ(warp_submit(eng.get(), &ok_emb), WARP_ERR_UNSUPPORTED);
    }

    // Rejected/unsupported submits preserve caller lease ownership.
    EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
}

// ============================================================================
// Phase 20: Dual-Pipeline Concurrency (TSan), Embed Payloads, & Safe-Point Reclaim
// ============================================================================

class FakeEmbedFacade final : public EmbedModelFacade {
  public:
    struct Counters {
        std::atomic<uint64_t> run_calls{0ULL};
        std::atomic<uint64_t> multimodal_calls{0ULL};
        std::atomic<uint64_t> encoder_borrows{0ULL};
        std::atomic<uint64_t> reconfig_calls{0ULL};
    };

    FakeEmbedFacade(EmbedModelSpec spec, std::shared_ptr<Counters> counters,
                    ScratchArena* borrow_scratch = nullptr, size_t borrow_pages = 0U)
        : spec_(spec), counters_(std::move(counters)), borrow_scratch_(borrow_scratch),
          borrow_pages_(borrow_pages) {}

    [[nodiscard]] EmbedModelSpec spec() const noexcept override { return spec_; }

    [[nodiscard]] warp_status_t reconfigure(uint32_t max_context_tokens, uint32_t max_batch,
                                            bool enable_cuda_graphs) override {
        spec_.max_context_tokens = max_context_tokens;
        spec_.max_batch = max_batch;
        graphs_enabled_ = enable_cuda_graphs;
        if (counters_) {
            counters_->reconfig_calls.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return WARP_OK;
    }

    [[nodiscard]] bool cuda_graphs_enabled() const noexcept override { return graphs_enabled_; }

    [[nodiscard]] warp_status_t run_embed(const EmbedRunInput& input,
                                          std::vector<float>& out_embeddings,
                                          EmbedRunTelemetry* out_telemetry) noexcept override {
        try {
            if (counters_) {
                counters_->run_calls.fetch_add(1ULL, std::memory_order_relaxed);
                if (!input.media_spans.empty()) {
                    counters_->multimodal_calls.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }

            ScopedEncoderBorrow borrow;
            uint64_t borrowed_count = 0ULL;
            if (!input.media_spans.empty() && borrow_scratch_ != nullptr && borrow_pages_ > 0U) {
                auto b_res = ScopedEncoderBorrow::acquire_auto(*borrow_scratch_, borrow_pages_);
                if (!b_res.ok()) {
                    return b_res.status;
                }
                borrow = std::move(*b_res.value);
                borrowed_count = 1ULL;
                if (counters_) {
                    counters_->encoder_borrows.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }

            const size_t batch_size =
                (input.seq_offsets.size() >= 2U) ? (input.seq_offsets.size() - 1U) : 0U;
            const uint32_t dim = (input.dimensions > 0U) ? input.dimensions : spec_.embedding_dim;
            out_embeddings.assign(batch_size * static_cast<size_t>(dim), 0.0F);
            for (size_t b = 0U; b < batch_size; ++b) {
                const uint32_t beg = input.seq_offsets[b];
                const uint32_t end = input.seq_offsets[b + 1U];
                uint64_t seed = 17ULL + (b * 31ULL);
                for (uint32_t t = beg; t < end; ++t) {
                    seed = (seed * 131ULL) + static_cast<uint64_t>(input.tokens[t] + 1);
                }
                float norm_sq = 0.0F;
                for (uint32_t d = 0U; d < dim; ++d) {
                    const float val = static_cast<float>((seed + d) % 97U) + 1.0F;
                    out_embeddings[(b * static_cast<size_t>(dim)) + d] = val;
                    norm_sq += val * val;
                }
                const float inv_norm = 1.0F / std::sqrt(norm_sq);
                for (uint32_t d = 0U; d < dim; ++d) {
                    out_embeddings[(b * static_cast<size_t>(dim)) + d] *= inv_norm;
                }
            }

            if (out_telemetry != nullptr) {
                out_telemetry->graph_launches =
                    (batch_size == 1U && input.media_spans.empty()) ? 1ULL : 0ULL;
                out_telemetry->eager_launches =
                    (batch_size == 1U && input.media_spans.empty()) ? 0ULL : 1ULL;
                for (const EmbedMediaSpan& sp : input.media_spans) {
                    if (sp.kind == WARP_MEDIA_IMAGE_RGB8) {
                        out_telemetry->vision_images += 1ULL;
                        out_telemetry->vision_encode_time_us += 10ULL;
                    } else if (sp.kind == WARP_MEDIA_AUDIO_MEL128) {
                        out_telemetry->audio_clips += 1ULL;
                        out_telemetry->audio_encode_time_us += 12ULL;
                    }
                }
                out_telemetry->encoder_borrow_count = borrowed_count;
                out_telemetry->encoder_borrow_time_us = borrowed_count * 5ULL;
            }
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

  private:
    EmbedModelSpec spec_{};
    std::shared_ptr<Counters> counters_;
    ScratchArena* borrow_scratch_ = nullptr;
    size_t borrow_pages_ = 0U;
    bool graphs_enabled_ = true;
};

struct PackedEmbedPayload {
    warp_embed_payload_header_t hdr{};
};

[[nodiscard]] PackedEmbedPayload
pack_test_embed_lease(void* lease_data, uint64_t capacity_bytes, std::span<const int32_t> tokens,
                      std::span<const uint32_t> seq_offsets,
                      std::span<const warp_media_item_desc_t> raw_items = {},
                      std::span<const uint32_t> item_seq_indices = {}) {
    auto* base = static_cast<std::byte*>(lease_data);
    std::memset(base, 0, static_cast<size_t>(capacity_bytes));

    const uint32_t batch_size =
        (seq_offsets.size() >= 2U) ? static_cast<uint32_t>(seq_offsets.size() - 1U) : 0U;
    uint64_t cursor = sizeof(warp_embed_payload_header_t);

    const uint32_t tokens_off = static_cast<uint32_t>(cursor);
    if (!tokens.empty()) {
        std::memcpy(base + cursor, tokens.data(), tokens.size() * sizeof(int32_t));
        cursor += tokens.size() * sizeof(int32_t);
    }

    const uint32_t offsets_off = static_cast<uint32_t>(cursor);
    if (!seq_offsets.empty()) {
        std::memcpy(base + cursor, seq_offsets.data(), seq_offsets.size() * sizeof(uint32_t));
        cursor += seq_offsets.size() * sizeof(uint32_t);
    }

    uint32_t items_off = 0U;
    uint32_t seq_idx_off = 0U;
    if (!raw_items.empty()) {
        cursor = round_up_u64(cursor, alignof(warp_media_item_desc_t));
        items_off = static_cast<uint32_t>(cursor);
        cursor += raw_items.size() * sizeof(warp_media_item_desc_t);

        cursor = round_up_u64(cursor, alignof(uint32_t));
        seq_idx_off = static_cast<uint32_t>(cursor);
        std::memcpy(base + cursor, item_seq_indices.data(),
                    item_seq_indices.size() * sizeof(uint32_t));
        cursor += item_seq_indices.size() * sizeof(uint32_t);

        for (size_t i = 0U; i < raw_items.size(); ++i) {
            cursor = round_up_u64(cursor, 64ULL);
            warp_media_item_desc_t desc = raw_items[i];
            desc.byte_offset = cursor;
            std::memset(base + cursor, static_cast<int>(0x2A + i),
                        static_cast<size_t>(desc.byte_length));
            cursor += desc.byte_length;
            std::memcpy(base + items_off + (i * sizeof(warp_media_item_desc_t)), &desc,
                        sizeof(desc));
        }
    }

    warp_embed_payload_header_t hdr{};
    hdr.struct_size = sizeof(warp_embed_payload_header_t);
    hdr.magic = WARP_EMBED_PAYLOAD_MAGIC;
    hdr.batch_size = batch_size;
    hdr.total_tokens = static_cast<uint32_t>(tokens.size());
    hdr.item_count = static_cast<uint32_t>(raw_items.size());
    hdr.tokens_byte_offset = tokens_off;
    hdr.seq_offsets_byte_offset = offsets_off;
    hdr.items_byte_offset = items_off;
    hdr.item_seq_indices_byte_offset = seq_idx_off;
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
    return PackedEmbedPayload{.hdr = hdr};
}

[[nodiscard]] std::vector<warp_event_t>
drain_pipeline_until_finished(warp_engine_t* engine, warp_pipeline_t pipeline, int efd,
                              uint64_t expected_req_id, int timeout_ms = 5000) {
    std::vector<warp_event_t> collected;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 32> buf{};
        uint32_t got = 0U;
        EXPECT_EQ(warp_drain_events(engine, pipeline, buf.data(), 32U, &got), WARP_OK);
        if (got > 0U) {
            for (uint32_t i = 0U; i < got; ++i) {
                collected.push_back(buf[i]);
                if (buf[i].request_id == expected_req_id &&
                    (buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    return collected;
                }
            }
            continue;
        }
        pollfd pfd{};
        pfd.fd = efd;
        pfd.events = POLLIN;
        if (::poll(&pfd, 1U, 50) > 0) {
            uint64_t cnt = 0ULL;
            while (::read(efd, &cnt, sizeof(cnt)) > 0) {
            }
        }
    }
    return collected;
}

TEST(C99EngineHostTest, DualPipelineEmbedLifecycleAndNegativeControls) {
    auto gen_counters = std::make_shared<FakeFacadeCounters>();
    auto emb_counters = std::make_shared<FakeEmbedFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 8ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.footprint_inspector = [](const warp_model_config_t& cfg) {
        ModelFootprintSpec spec{};
        if (std::string_view(cfg.model_id) == "embed-b") {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
            spec.pipeline_kind = WARP_PIPELINE_B;
            spec.stateless_readout = true;
            spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
            spec.native_context_tokens = 2048U;
            spec.vocab_size = kFakeVocabSize;
            spec.hidden_size = 512U;
            spec.embedding_dim = 768U;
            spec.default_max_batch = 16U;
            spec.weights.vram_bytes = 512ULL * kMiB;
            spec.vision.bytes = 128ULL * kMiB;
            spec.audio.bytes = 256ULL * kMiB;
        } else {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
            spec.pipeline_kind = WARP_PIPELINE_A;
            spec.native_context_tokens = 8192U;
            spec.vocab_size = kFakeVocabSize;
            spec.hidden_size = 3840U;
            spec.default_max_batch = 4U;
            spec.weights.vram_bytes = 2ULL * kGiB;
            spec.vision.bytes = 64ULL * kMiB;
            spec.vision.always_resident = true;
            spec.vision.has_audio = true;
        }
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [gen_counters, emb_counters](const warp_model_config_t& cfg,
                                                      const scheduler::SchedulerConfig&,
                                                      const warp_prober_result_t&) {
        if (std::string_view(cfg.model_id) == "embed-b") {
            EmbedModelSpec es{};
            es.vocab_size = kFakeVocabSize;
            es.hidden_size = 512U;
            es.embedding_dim = 768U;
            es.num_layers = 24U;
            es.max_context_tokens = (cfg.max_context_tokens > 0U) ? cfg.max_context_tokens : 2048U;
            es.max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : 16U;
            es.vram_weights_bytes = 512ULL * kMiB;
            es.vram_vision_bytes = 128ULL * kMiB;
            es.vram_audio_bytes = 256ULL * kMiB;
            es.vision_mode = WARP_VISION_MODE_VRAM;
            es.audio_mode = WARP_AUDIO_MODE_VRAM;
            es.supports_vision = true;
            es.supports_audio = true;
            ModelLoadOutcome out{};
            out.embed_facade = std::make_unique<FakeEmbedFacade>(es, emb_counters);
            out.status = WARP_OK;
            return out;
        }
        ModelLoadOutcome out{};
        out.facade = std::make_unique<FakeVisionPipeAFacade>(
            cfg.model_id, true, std::make_shared<FakeVisionPipeAFacade::Counters>(), true, 3840);
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd_a = -1;
    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd_a), WARP_OK);
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);
    EXPECT_NE(efd_a, efd_b);

    const warp_model_config_t chat_cfg = make_model_cfg("chat-a");
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);

    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_batch = 16U;
    emb_cfg.max_context_tokens = 2048U;
    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, &load_res), WARP_OK);
    EXPECT_EQ(load_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(load_res.vram_audio_bytes, 256ULL * kMiB);

    std::array<warp_model_info_t, 4> infos{};
    for (auto& inf : infos) {
        inf.struct_size = sizeof(inf);
    }
    uint32_t model_cnt = 0U;
    ASSERT_EQ(warp_models_query(eng.get(), infos.data(), 4U, &model_cnt), WARP_OK);
    ASSERT_EQ(model_cnt, 2U);
    bool found_b = false;
    for (uint32_t i = 0U; i < model_cnt; ++i) {
        if (std::string_view(infos[i].model_id) == "embed-b") {
            found_b = true;
            EXPECT_EQ(infos[i].pipeline, static_cast<uint32_t>(WARP_PIPELINE_B));
            EXPECT_EQ(infos[i].embedding_dim, 768U);
            EXPECT_EQ(infos[i].has_vision, 1U);
            EXPECT_EQ(infos[i].has_audio, 1U);
            EXPECT_EQ(infos[i].vram_audio_bytes, 256ULL * kMiB);
        }
    }
    ASSERT_TRUE(found_b);

    // Batched text embedding (B = 3, MRL dim = 256).
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 4096ULL, &lease), WARP_OK);
        const std::array<int32_t, 6> toks = {10, 20, 30, 40, 50, 60};
        const std::array<uint32_t, 4> offs = {0U, 2U, 4U, 6U};
        (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs);

        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_EMBED;
        req.request_id = 9001ULL;
        req.model_id = "embed-b";
        req.staging_lease_handle = lease.handle;
        req.priority = WARP_PRIORITY_P0_ULTRA;
        req.embed_dimensions = 256U;
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

        const auto evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 9001ULL);
        ASSERT_EQ(evs.size(), 3U);
        for (size_t b = 0U; b < 3U; ++b) {
            EXPECT_EQ(evs[b].event_kind, static_cast<uint8_t>(WARP_EVENT_EMBED));
            EXPECT_EQ(evs[b].output_slab_kind, static_cast<uint8_t>(WARP_SLAB_EMBED));
            EXPECT_EQ(evs[b].step_index, static_cast<uint32_t>(b));
            EXPECT_EQ(evs[b].aux_u32, 256U);
            EXPECT_EQ(evs[b].output_slab_bytes, 256U * sizeof(float));
            EXPECT_EQ((evs[b].flags & WARP_EVENT_FLAG_FINISHED) != 0U, b == 2U);
            ASSERT_NE(evs[b].output_slab_data, nullptr);
            const auto* vec = static_cast<const float*>(evs[b].output_slab_data);
            double norm_sq = 0.0;
            for (uint32_t d = 0U; d < 256U; ++d) {
                norm_sq += static_cast<double>(vec[d]) * static_cast<double>(vec[d]);
            }
            EXPECT_NEAR(std::sqrt(norm_sq), 1.0, 1e-5);
            ASSERT_EQ(warp_output_release(eng.get(), evs[b].output_slab_handle), WARP_OK);
        }
        // Negative control: double output_release on a Pipeline B slab handle.
        EXPECT_EQ(warp_output_release(eng.get(), evs[0].output_slab_handle),
                  WARP_ERR_INVALID_HANDLE);
    }

    // Multimodal IMAGE_RGB8 + AUDIO_MEL128 embed request on Pipeline B.
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 128ULL * 1024ULL, &lease), WARP_OK);
        const std::array<int32_t, 8> toks = {2, 10, 11, 12, 13, 14, 15, 16};
        const std::array<uint32_t, 2> offs = {0U, 8U};
        warp_media_item_desc_t img{};
        img.kind = WARP_MEDIA_IMAGE_RGB8;
        img.token_offset = 1U;
        img.token_count = 1U;
        img.dim0 = 48U;
        img.dim1 = 48U;
        img.dim2 = 3U;
        img.byte_length = 48ULL * 48ULL * 3ULL;
        warp_media_item_desc_t aud{};
        aud.kind = WARP_MEDIA_AUDIO_MEL128;
        aud.token_offset = 4U;
        aud.token_count = 2U;
        aud.dim0 = 8U;
        aud.dim1 = 128U;
        aud.dim2 = 4U;
        aud.byte_length = 8ULL * 128ULL * 4ULL;
        const std::array<warp_media_item_desc_t, 2> items = {img, aud};
        const std::array<uint32_t, 2> item_seqs = {0U, 0U};
        (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs, items, item_seqs);

        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_EMBED;
        req.request_id = 9002ULL;
        req.model_id = "embed-b";
        req.staging_lease_handle = lease.handle;
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
        const auto evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 9002ULL);
        ASSERT_EQ(evs.size(), 1U);
        EXPECT_EQ(evs[0].aux_u32, 768U);
        ASSERT_EQ(warp_output_release(eng.get(), evs[0].output_slab_handle), WARP_OK);
    }

    // Negative controls for malformed embed envelopes and cross-pipeline media rejections.
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
        const std::array<int32_t, 4> toks = {1, 2, 3, 4};
        const std::array<uint32_t, 2> offs = {0U, 4U};

        warp_request_t bad_req{};
        bad_req.struct_size = sizeof(bad_req);
        bad_req.task_kind = WARP_TASK_EMBED;
        bad_req.request_id = 9010ULL;
        bad_req.model_id = "embed-b";
        bad_req.staging_lease_handle = lease.handle;

        // 1. Bad magic.
        auto packed = pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs);
        packed.hdr.magic = 0xDEADBEEFU;
        std::memcpy(lease.data, &packed.hdr, sizeof(packed.hdr));
        EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_INVALID_ARG);

        // 2. Out-of-bounds media token span.
        warp_media_item_desc_t oob_img{};
        oob_img.kind = WARP_MEDIA_IMAGE_RGB8;
        oob_img.token_offset = 4U;
        oob_img.token_count = 1U;
        oob_img.dim0 = 48U;
        oob_img.dim1 = 48U;
        oob_img.dim2 = 3U;
        oob_img.byte_length = 48ULL * 48ULL * 3ULL;
        const std::array<uint32_t, 1> seq0 = {0U};
        (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs,
                                    std::span<const warp_media_item_desc_t>(&oob_img, 1U), seq0);
        EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_INVALID_ARG);

        // 3. AUDIO_PCM16K rejected on Pipeline B.
        warp_media_item_desc_t pcm{};
        pcm.kind = WARP_MEDIA_AUDIO_PCM16K;
        pcm.token_offset = 1U;
        pcm.token_count = 1U;
        pcm.dim0 = 640U;
        pcm.dim1 = 1U;
        pcm.dim2 = 4U;
        pcm.byte_length = 640ULL * 4ULL;
        (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs,
                                    std::span<const warp_media_item_desc_t>(&pcm, 1U), seq0);
        EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_UNSUPPORTED);

        // 4. AUDIO_MEL128 rejected on Pipeline A.
        const std::array<int32_t, 6> prompt = {2, 10, 11, 12, 13, 14};
        const auto mel_item =
            make_test_media_desc(WARP_MEDIA_AUDIO_MEL128, 1U, 2U, 8U, 128U, 4U, 1ULL, 2ULL);
        auto staged =
            pack_test_multimodal_lease(lease.data, lease.capacity_bytes, prompt,
                                       std::span<const warp_media_item_desc_t>(&mel_item, 1U));
        auto pipe_a_mel = make_multimodal_rejection_request(9011ULL, "chat-a", staged, lease.handle,
                                                            WARP_TASK_GENERATE);
        EXPECT_EQ(warp_submit(eng.get(), &pipe_a_mel), WARP_ERR_UNSUPPORTED);

        EXPECT_EQ(warp_staging_release(eng.get(), lease.handle), WARP_OK);
    }

    // Metrics, cache_clear, hot reconfig, and unload on Pipeline B.
    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.embed_requests_total, 2ULL);
    EXPECT_EQ(m.embed_items_total, 4ULL);
    EXPECT_EQ(m.embed_eager_launches, 2ULL);
    EXPECT_EQ(m.vision_images_total, 1ULL);
    EXPECT_EQ(m.audio_clips_total, 1ULL);
    EXPECT_EQ(m.staging_leases_live, 0ULL);
    EXPECT_EQ(m.output_slabs_live, 0ULL);

    EXPECT_EQ(warp_cache_clear(eng.get(), "embed-b"), WARP_OK);
    warp_model_config_t reconf = emb_cfg;
    reconf.model_path = nullptr;
    reconf.max_batch = 8U;
    EXPECT_EQ(warp_model_load(eng.get(), &reconf, &load_res), WARP_OK);
    EXPECT_EQ(emb_counters->reconfig_calls.load(), 1ULL);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_UNLOADED), WARP_OK);
}

TEST(C99EngineHostTest, DualPipelineConcurrentTSanStressAndDisjointSlabs) {
    auto gen_counters = std::make_shared<FakeFacadeCounters>();
    auto emb_counters = std::make_shared<FakeEmbedFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 128U;
    opts.staging_pool_bytes = 8ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.model_loader = [gen_counters, emb_counters](const warp_model_config_t& cfg,
                                                      const scheduler::SchedulerConfig&,
                                                      const warp_prober_result_t&) {
        if (std::string_view(cfg.model_id) == "embed-b") {
            EmbedModelSpec es{};
            es.vocab_size = kFakeVocabSize;
            es.hidden_size = 512U;
            es.embedding_dim = 768U;
            es.num_layers = 24U;
            es.max_context_tokens = 2048U;
            es.max_batch = 32U;
            es.vram_weights_bytes = 256ULL * kMiB;
            ModelLoadOutcome out{};
            out.embed_facade = std::make_unique<FakeEmbedFacade>(es, emb_counters);
            out.status = WARP_OK;
            return out;
        }
        ModelLoadOutcome out{};
        out.facade = std::make_unique<FakePipeAFacade>(cfg.model_id, gen_counters);
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    const warp_model_config_t chat_cfg = make_model_cfg("chat-a");
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);
    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_batch = 32U;
    emb_cfg.max_context_tokens = 2048U;
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, nullptr), WARP_OK);

    int efd_a = -1;
    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd_a), WARP_OK);
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);

    constexpr int kReqsPerPipe = 24;
    std::atomic<int> done_a{0};
    std::atomic<int> done_b{0};

    std::thread drain_a([&]() {
        while (done_a.load(std::memory_order_acquire) < kReqsPerPipe) {
            std::array<warp_event_t, 32> buf{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, buf.data(), 32U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                if (buf[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
                }
                if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    done_a.fetch_add(1, std::memory_order_release);
                }
            }
            if (got == 0U) {
                pollfd pfd{.fd = efd_a, .events = POLLIN, .revents = 0};
                if (::poll(&pfd, 1U, 20) > 0) {
                    uint64_t cnt = 0ULL;
                    while (::read(efd_a, &cnt, sizeof(cnt)) > 0) {
                    }
                }
            }
        }
    });

    std::thread drain_b([&]() {
        while (done_b.load(std::memory_order_acquire) < kReqsPerPipe) {
            std::array<warp_event_t, 32> buf{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_B, buf.data(), 32U, &got),
                      WARP_OK);
            for (uint32_t i = 0U; i < got; ++i) {
                EXPECT_EQ(buf[i].event_kind, static_cast<uint8_t>(WARP_EVENT_EMBED));
                if (buf[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
                }
                if ((buf[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    done_b.fetch_add(1, std::memory_order_release);
                }
            }
            if (got == 0U) {
                pollfd pfd{.fd = efd_b, .events = POLLIN, .revents = 0};
                if (::poll(&pfd, 1U, 20) > 0) {
                    uint64_t cnt = 0ULL;
                    while (::read(efd_b, &cnt, sizeof(cnt)) > 0) {
                    }
                }
            }
        }
    });

    std::thread submit_a([&]() {
        const std::array<int32_t, 4> prompt = {2, 10, 20, 30};
        for (int i = 0; i < kReqsPerPipe; ++i) {
            warp_request_t req{};
            req.struct_size = sizeof(req);
            req.task_kind = WARP_TASK_GENERATE;
            req.request_id = 10000ULL + static_cast<uint64_t>(i);
            req.model_id = "chat-a";
            req.prompt_tokens = prompt.data();
            req.prompt_token_count = static_cast<uint32_t>(prompt.size());
            req.max_new_tokens = 3U;
            req.top_logprobs = 4U;
            while (warp_submit(eng.get(), &req) == WARP_REFUSED_CAPACITY) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    });

    std::thread submit_b([&]() {
        const std::array<int32_t, 4> toks = {5, 6, 7, 8};
        const std::array<uint32_t, 2> offs = {0U, 4U};
        for (int i = 0; i < kReqsPerPipe; ++i) {
            warp_staging_lease_t lease{};
            lease.struct_size = sizeof(lease);
            while (warp_staging_acquire(eng.get(), 4096ULL, &lease) != WARP_OK) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs);
            warp_request_t req{};
            req.struct_size = sizeof(req);
            req.task_kind = WARP_TASK_EMBED;
            req.request_id = 20000ULL + static_cast<uint64_t>(i);
            req.model_id = "embed-b";
            req.staging_lease_handle = lease.handle;
            req.priority = WARP_PRIORITY_P0_ULTRA;
            req.embed_dimensions = 128U;
            while (warp_submit(eng.get(), &req) == WARP_REFUSED_CAPACITY) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            warp_engine_metrics_t mm{};
            mm.struct_size = sizeof(mm);
            EXPECT_EQ(warp_engine_metrics(eng.get(), &mm), WARP_OK);
        }
    });

    submit_a.join();
    submit_b.join();
    drain_a.join();
    drain_b.join();

    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &m), WARP_OK);
    EXPECT_EQ(m.embed_requests_total, static_cast<uint64_t>(kReqsPerPipe));
    EXPECT_EQ(m.embed_items_total, static_cast<uint64_t>(kReqsPerPipe));
    EXPECT_EQ(m.embed_graph_launches, static_cast<uint64_t>(kReqsPerPipe));
    EXPECT_EQ(m.staging_leases_live, 0ULL);
    EXPECT_EQ(m.output_slabs_live, 0ULL);
}

class FakeSafePointKvPipeAFacade final : public scheduler::PipeAEngineFacade {
  public:
    struct ReclaimStats {
        std::atomic<uint64_t> reclaim_calls{0ULL};
        std::atomic<uint64_t> wrong_thread_calls{0ULL};
        std::mutex tid_mu;
        std::optional<std::thread::id> worker_a_tid;
    };

    FakeSafePointKvPipeAFacade(std::string model_id, PhysicalPageReservoir& reservoir,
                               StreamQuiescer& quiescer, std::shared_ptr<ReclaimStats> stats)
        : stats_(std::move(stats)) {
        info_.model_id = std::move(model_id);
        info_.vocab_size = kFakeVocabSize;
        info_.hidden_size = 512;
        info_.num_layers = 4;
        info_.max_context_tokens = 2048;
        info_.vram_weights_bytes = 2ULL * kVmmPageBytes;
        dialect_.eos_token_ids = {1};
        auto kv_res = VirtualArena::create(reservoir, quiescer,
                                           VirtualArenaConfig{.virtual_bytes = 4ULL * kVmmPageBytes,
                                                              .trailing_guard_pages = 1U,
                                                              .internal_guard_pages = {}});
        EXPECT_TRUE(kv_res.ok());
        kv_arena_ = std::move(*kv_res.value);
        EXPECT_EQ(kv_arena_.map_range(0U, 4U), WARP_OK);
    }

    void record_worker_thread() {
        const std::scoped_lock lk(stats_->tid_mu);
        if (!stats_->worker_a_tid.has_value()) {
            stats_->worker_a_tid = std::this_thread::get_id();
        }
    }

    warp_status_t submit(const scheduler::GenerationRequest& req) override {
        record_worker_thread();
        pending_.push_back(req);
        return WARP_OK;
    }

    warp_status_t step(const scheduler::StepCallback& on_event) override {
        record_worker_thread();
        if (pending_.empty()) {
            return WARP_OK;
        }
        const auto req = pending_.front();
        pending_.pop_front();
        scheduler::StepEvent ev{};
        ev.request_id = req.request_id;
        ev.token_id = 42;
        ev.is_finished = true;
        ev.status = WARP_OK;
        ev.finish_reason = WARP_FINISH_STOP;
        if (on_event) {
            on_event(ev);
        }
        return WARP_OK;
    }

    warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
        while (!pending_.empty()) {
            (void)step(on_event);
        }
        return WARP_OK;
    }
    warp_status_t cancel(uint64_t) override { return WARP_OK; }
    warp_status_t answer_now(uint64_t) override { return WARP_OK; }
    warp_status_t clear_cache() override { return WARP_OK; }
    warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                               scheduler::ForcedScoreResult&) override {
        return WARP_ERR_UNSUPPORTED;
    }
    scheduler::EngineMetrics metrics() const override { return {}; }
    const scheduler::EngineModelInfo& model_info() const override { return info_; }
    const sampling::ReasoningDialect& dialect() const override { return dialect_; }
    [[nodiscard]] size_t reclaimable_kv_pages() const noexcept override {
        return kv_arena_.mapped_pages();
    }
    [[nodiscard]] size_t evict_unpinned_kv_pages(size_t target_pages) override {
        stats_->reclaim_calls.fetch_add(1ULL, std::memory_order_relaxed);
        {
            const std::scoped_lock lk(stats_->tid_mu);
            if (stats_->worker_a_tid.has_value() &&
                *stats_->worker_a_tid != std::this_thread::get_id()) {
                stats_->wrong_thread_calls.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
        const size_t mapped = kv_arena_.mapped_pages();
        const size_t to_evict = std::min(mapped, target_pages);
        if (to_evict > 0U) {
            EXPECT_EQ(kv_arena_.unmap_range(mapped - to_evict, to_evict), WARP_OK);
        }
        return to_evict;
    }
    [[nodiscard]] scheduler::EngineMemorySnapshot memory_snapshot() const noexcept override {
        scheduler::EngineMemorySnapshot s{};
        s.kv_global_mapped_bytes = kv_arena_.mapped_pages() * kVmmPageBytes;
        return s;
    }

  private:
    scheduler::EngineModelInfo info_{};
    sampling::ReasoningDialect dialect_{};
    VirtualArena kv_arena_;
    std::shared_ptr<ReclaimStats> stats_;
    std::deque<scheduler::GenerationRequest> pending_;
};

TEST(C99EngineHostTest, DualPipelineSafePointEncoderRegionReclaimUnderTSan) {
    vmm_test::FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    // Tight reservoir: 1 zero-page + 4 slab pages + 4 KV pages = 9 pages total so any 2-page
    // EncoderRegion borrow from Pipeline B MUST trigger safe-point KV eviction on Pipeline A!
    auto reservoir = vmm_test::create_reservoir_or_fail(driver, 9ULL);
    auto scratch_res =
        ScratchArena::create(*reservoir, quiescer,
                             ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                .encoder_region_bytes = 4ULL * kVmmPageBytes,
                                                .persistent_bytes = kVmmPageBytes});
    ASSERT_TRUE(scratch_res.ok());
    ScratchArena scratch = std::move(*scratch_res.value);

    auto reclaim_stats = std::make_shared<FakeSafePointKvPipeAFacade::ReclaimStats>();
    auto emb_counters = std::make_shared<FakeEmbedFacade::Counters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    BudgetSnapshot tight_budget{};
    tight_budget.gpu_tier = WARP_TIER_16G;
    tight_budget.sm_count = 36U;
    tight_budget.vram_total_bytes = 16ULL * kVmmPageBytes;
    tight_budget.vram_usable_bytes = 12ULL * kVmmPageBytes;
    tight_budget.va_scratch_bytes = 4ULL * kVmmPageBytes;
    tight_budget.vram_reserved_runtime_overhead_bytes = 4ULL * kVmmPageBytes;
    tight_budget.vram_allocated_runtime_overhead_bytes = 4ULL * kVmmPageBytes;
    tight_budget.vram_budget_for_arenas_bytes = 8ULL * kVmmPageBytes;
    tight_budget.host.ram_available_bytes = 32ULL * kGiB;
    tight_budget.host.pinned_budget_bytes = 8ULL * kGiB;
    tight_budget.host.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();

    EngineTestHooks hooks{};
    hooks.base_budget_override = tight_budget;
    hooks.reservoir = reservoir.get();
    hooks.quiescer = &quiescer;
    hooks.scratch_arena = &scratch;
    hooks.footprint_inspector = [](const warp_model_config_t& cfg) {
        ModelFootprintSpec spec{};
        if (std::string_view(cfg.model_id) == "embed-b") {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
            spec.pipeline_kind = WARP_PIPELINE_B;
            spec.stateless_readout = true;
            spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
            spec.native_context_tokens = 2048U;
            spec.vocab_size = kFakeVocabSize;
            spec.hidden_size = 512U;
            spec.embedding_dim = 768U;
            spec.default_max_batch = 8U;
            spec.weights.vram_bytes = kVmmPageBytes;
            spec.vision.bytes = 2ULL * kVmmPageBytes;
            spec.vision.encoder_borrow_pages = 2U;
        } else {
            spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
            spec.pipeline_kind = WARP_PIPELINE_A;
            spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
            spec.default_priority = WARP_MODEL_PRIORITY_P1;
            spec.native_context_tokens = 2048U;
            spec.vocab_size = kFakeVocabSize;
            spec.hidden_size = 512U;
            spec.kv.global_layers = 1U;
            spec.kv.global_kv_heads = 1U;
            spec.kv.global_head_dim = 64U;
            spec.default_max_batch = 2U;
            spec.weights.vram_bytes = kVmmPageBytes;
        }
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [res_ptr = reservoir.get(), q_ptr = &quiescer, sc_ptr = &scratch,
                          reclaim_stats, emb_counters](const warp_model_config_t& cfg,
                                                       const scheduler::SchedulerConfig&,
                                                       const warp_prober_result_t&) {
        if (std::string_view(cfg.model_id) == "embed-b") {
            EmbedModelSpec es{};
            es.vocab_size = kFakeVocabSize;
            es.hidden_size = 512U;
            es.embedding_dim = 768U;
            es.num_layers = 24U;
            es.max_context_tokens = 2048U;
            es.max_batch = 8U;
            es.vram_weights_bytes = 2ULL * kVmmPageBytes;
            es.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
            es.supports_vision = true;
            ModelLoadOutcome out{};
            out.embed_facade = std::make_unique<FakeEmbedFacade>(es, emb_counters, sc_ptr, 2U);
            out.status = WARP_OK;
            return out;
        }
        ModelLoadOutcome out{};
        out.facade = std::make_unique<FakeSafePointKvPipeAFacade>(cfg.model_id, *res_ptr, *q_ptr,
                                                                  reclaim_stats);
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    warp_model_config_t chat_cfg = make_model_cfg("chat-a");
    chat_cfg.max_context_tokens = 2048U;
    chat_cfg.max_batch = 2U;
    ASSERT_EQ(warp_model_load(eng.get(), &chat_cfg, nullptr), WARP_OK);
    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_context_tokens = 2048U;
    emb_cfg.max_batch = 8U;
    emb_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, nullptr), WARP_OK);

    int efd_a = -1;
    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd_a), WARP_OK);
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);

    // Run 1 Pipeline A request first so worker_a_tid is recorded in reclaim_stats.
    {
        const std::array<int32_t, 2> prompt = {2, 3};
        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_GENERATE;
        req.request_id = 30001ULL;
        req.model_id = "chat-a";
        req.prompt_tokens = prompt.data();
        req.prompt_token_count = 2U;
        req.max_new_tokens = 1U;
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
        const auto evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_A, efd_a, 30001ULL);
        ASSERT_EQ(evs.size(), 1U);
    }

    // Force tight 9-page cap right before borrowing so EncoderRegion MUST trigger safe-point KV
    // reclaim regardless of governor headroom rounding.
    reservoir->set_max_pages(9ULL);

    // Trigger multimodal embed on Pipeline B -> borrows 2 pages from ScratchArena -> triggers
    // governor reclaim -> must execute evict_unpinned_kv_pages strictly on worker_a's thread!
    {
        warp_staging_lease_t lease{};
        lease.struct_size = sizeof(lease);
        ASSERT_EQ(warp_staging_acquire(eng.get(), 65536ULL, &lease), WARP_OK);
        const std::array<int32_t, 4> toks = {2, 10, 11, 12};
        const std::array<uint32_t, 2> offs = {0U, 4U};
        warp_media_item_desc_t img{};
        img.kind = WARP_MEDIA_IMAGE_RGB8;
        img.token_offset = 1U;
        img.token_count = 1U;
        img.dim0 = 48U;
        img.dim1 = 48U;
        img.dim2 = 3U;
        img.byte_length = 48ULL * 48ULL * 3ULL;
        const std::array<uint32_t, 1> seq0 = {0U};
        (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs,
                                    std::span<const warp_media_item_desc_t>(&img, 1U), seq0);
        warp_request_t req{};
        req.struct_size = sizeof(req);
        req.task_kind = WARP_TASK_EMBED;
        req.request_id = 30002ULL;
        req.model_id = "embed-b";
        req.staging_lease_handle = lease.handle;
        ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
        const auto evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 30002ULL);
        ASSERT_EQ(evs.size(), 1U);
        EXPECT_EQ(evs[0].status, static_cast<uint32_t>(WARP_OK));
        ASSERT_EQ(warp_output_release(eng.get(), evs[0].output_slab_handle), WARP_OK);
    }

    EXPECT_GT(reclaim_stats->reclaim_calls.load(), 0ULL);
    EXPECT_EQ(reclaim_stats->wrong_thread_calls.load(), 0ULL);
    EXPECT_EQ(emb_counters->encoder_borrows.load(), 1ULL);
    EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
}

class ParkableEmbedFacade final : public EmbedModelFacade {
  public:
    static constexpr size_t kArenaPages = 2U;
    static constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
    static constexpr uint32_t kWeightTag = 0x517EB00BU;

    struct Controls {
        std::atomic<uint64_t> run_calls{0ULL};
        std::atomic<uint64_t> reconfig_calls{0ULL};
        std::atomic<uint64_t> park_cb_calls{0ULL};
        std::atomic<uint64_t> reactivate_cb_calls{0ULL};
        std::atomic<warp_status_t> next_run_status{WARP_OK};
        std::atomic<warp_status_t> next_reconfig_status{WARP_OK};
        std::atomic<bool> emit_bad_output_size{false};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool gate_active = false;
        bool entered = false;
        bool release = false;
    };

    ParkableEmbedFacade(HostMockResidencyEnv* env, EmbedModelSpec spec,
                        std::shared_ptr<Controls> controls)
        : env_(env), spec_(spec), controls_(std::move(controls)) {
        if (env_ != nullptr) {
            auto out = VirtualArena::create(*env_->reservoir, env_->quiescer,
                                            VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                               .trailing_guard_pages = 1U,
                                                               .internal_guard_pages = {}});
            EXPECT_TRUE(out.ok());
            arena_ = std::move(*out.value);
            EXPECT_EQ(arena_.map_range(0U, kArenaPages), WARP_OK);
            env_->write_weight_tag(arena_, kWeightTag);
        }
    }

    ~ParkableEmbedFacade() noexcept override = default;

    [[nodiscard]] EmbedModelSpec spec() const noexcept override { return spec_; }

    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override {
        return arena_.valid() ? std::vector<VirtualArena*>{&arena_} : std::vector<VirtualArena*>{};
    }

    void on_weights_parked() noexcept override {
        if (controls_ != nullptr) {
            controls_->park_cb_calls.fetch_add(1ULL);
        }
    }

    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override {
        if (controls_ != nullptr) {
            controls_->reactivate_cb_calls.fetch_add(1ULL);
        }
        return WARP_OK;
    }

    [[nodiscard]] bool cuda_graphs_enabled() const noexcept override { return graphs_enabled_; }

    [[nodiscard]] warp_status_t reconfigure(uint32_t max_context_tokens, uint32_t max_batch,
                                            bool enable_cuda_graphs) override {
        if (controls_ != nullptr) {
            controls_->reconfig_calls.fetch_add(1ULL);
            if (const warp_status_t st = controls_->next_reconfig_status.load(); st != WARP_OK) {
                return st;
            }
        }
        spec_.max_context_tokens = max_context_tokens;
        spec_.max_batch = max_batch;
        graphs_enabled_ = enable_cuda_graphs;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t run_embed(const EmbedRunInput& input,
                                          std::vector<float>& out_embeddings,
                                          EmbedRunTelemetry* out_telemetry) noexcept override {
        try {
            if (controls_ != nullptr) {
                controls_->run_calls.fetch_add(1ULL);
                {
                    std::unique_lock lock(controls_->gate_mu);
                    if (controls_->gate_active) {
                        controls_->entered = true;
                        controls_->gate_cv.notify_all();
                        controls_->gate_cv.wait(lock, [this] { return controls_->release; });
                    }
                }
                if (const warp_status_t st = controls_->next_run_status.load(); st != WARP_OK) {
                    return st;
                }
            }
            if (env_ != nullptr && arena_.valid() && env_->read_weight_tag(arena_) != kWeightTag) {
                return WARP_ERR_INTERNAL;
            }
            const size_t batch_size =
                (input.seq_offsets.size() >= 2U) ? (input.seq_offsets.size() - 1U) : 0U;
            const uint32_t dim = (input.dimensions > 0U) ? input.dimensions : spec_.embedding_dim;
            if (controls_ != nullptr && controls_->emit_bad_output_size.load()) {
                out_embeddings.assign(1U, 1.0F);
                return WARP_OK;
            }
            out_embeddings.assign(batch_size * static_cast<size_t>(dim),
                                  1.0F / std::sqrt(static_cast<float>(dim)));
            if (out_telemetry != nullptr) {
                out_telemetry->graph_launches = 1ULL;
            }
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

  private:
    HostMockResidencyEnv* env_ = nullptr;
    EmbedModelSpec spec_{};
    std::shared_ptr<Controls> controls_;
    VirtualArena arena_;
    bool graphs_enabled_ = true;
};

[[nodiscard]] warp_status_t submit_text_embed(warp_engine_t* eng, uint64_t req_id,
                                              const char* model_id) {
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    if (const warp_status_t st = warp_staging_acquire(eng, 4096ULL, &lease); st != WARP_OK) {
        return st;
    }
    const std::array<int32_t, 3> toks = {2, 11, 23};
    const std::array<uint32_t, 2> offs = {0U, 3U};
    (void)pack_test_embed_lease(lease.data, lease.capacity_bytes, toks, offs);
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_EMBED;
    req.request_id = req_id;
    req.model_id = model_id;
    req.staging_lease_handle = lease.handle;
    const warp_status_t st = warp_submit(eng, &req);
    if (st != WARP_OK) {
        (void)warp_staging_release(eng, lease.handle);
    }
    return st;
}

[[nodiscard]] std::optional<warp_model_info_t> find_model_info(warp_engine_t* eng,
                                                               std::string_view model_id) {
    std::array<warp_model_info_t, 8> infos{};
    for (warp_model_info_t& info : infos) {
        info.struct_size = sizeof(info);
    }
    uint32_t count = 0U;
    if (warp_models_query(eng, infos.data(), static_cast<uint32_t>(infos.size()), &count) !=
        WARP_OK) {
        return std::nullopt;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        if (std::string_view(infos[i].model_id) == model_id) {
            return infos[i];
        }
    }
    return std::nullopt;
}

[[nodiscard]] warp_model_info_t require_model_info(warp_engine_t* eng, std::string_view model_id) {
    const std::optional<warp_model_info_t> info = find_model_info(eng, model_id);
    EXPECT_TRUE(info.has_value()) << "missing model: " << model_id;
    return info.value_or(warp_model_info_t{});
}

[[nodiscard]] ModelFootprintSpec make_parkable_embed_spec() noexcept {
    ModelFootprintSpec spec{};
    spec.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
    spec.pipeline_kind = WARP_PIPELINE_B;
    spec.stateless_readout = true;
    spec.default_priority = WARP_MODEL_PRIORITY_P1;
    spec.native_context_tokens = 2048U;
    spec.vocab_size = kFakeVocabSize;
    spec.hidden_size = 512U;
    spec.embedding_dim = 768U;
    spec.default_max_batch = 8U;
    spec.weights.vram_bytes = ParkableEmbedFacade::kArenaBytes;
    return spec;
}

[[nodiscard]] EmbedModelSpec
make_parkable_embed_model_spec(const warp_model_config_t& cfg) noexcept {
    EmbedModelSpec es{};
    es.vocab_size = kFakeVocabSize;
    es.hidden_size = 512U;
    es.embedding_dim = 768U;
    es.num_layers = 24U;
    es.max_context_tokens = (cfg.max_context_tokens > 0U) ? cfg.max_context_tokens : 2048U;
    es.max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : 8U;
    es.vram_weights_bytes = ParkableEmbedFacade::kArenaBytes;
    return es;
}

TEST(C99EngineHostTest, PipeBLifecycleParkReactivateUnparkCacheClearUnload) {
    HostMockResidencyEnv res_env;
    auto controls = std::make_shared<ParkableEmbedFacade::Controls>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.footprint_inspector = [](const warp_model_config_t&) {
        return Result<ModelFootprintSpec>::success(make_parkable_embed_spec());
    };
    hooks.model_loader = [&res_env, controls](const warp_model_config_t& cfg,
                                              const scheduler::SchedulerConfig&,
                                              const warp_prober_result_t&) {
        ModelLoadOutcome out{};
        out.embed_facade = std::make_unique<ParkableEmbedFacade>(
            &res_env, make_parkable_embed_model_spec(cfg), controls);
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);

    // 1. Load directly into RAM_PARKED and verify mlocked snapshot + zero VRAM weights.
    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_batch = 8U;
    emb_cfg.max_context_tokens = 1024U;
    emb_cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, &load_res), WARP_OK);
    EXPECT_EQ(load_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(load_res.vram_weights_bytes, 0ULL);
    const warp_model_info_t parked_info = require_model_info(eng.get(), "embed-b");
    EXPECT_EQ(parked_info.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(parked_info.host_mlocked_bytes, ParkableEmbedFacade::kArenaBytes);

    // 2. Submit while RAM_PARKED -> transparent auto-reactivation to VRAM_ACTIVE + valid output.
    ASSERT_EQ(submit_text_embed(eng.get(), 31001ULL, "embed-b"), WARP_OK);
    const auto evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 31001ULL);
    ASSERT_EQ(evs.size(), 1U);
    EXPECT_EQ(evs[0].event_kind, static_cast<uint8_t>(WARP_EVENT_EMBED));
    EXPECT_EQ(evs[0].status, static_cast<uint32_t>(WARP_OK));
    ASSERT_EQ(warp_output_release(eng.get(), evs[0].output_slab_handle), WARP_OK);
    EXPECT_EQ(require_model_info(eng.get(), "embed-b").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

    // 3. Explicit park (plus idempotent repeat), explicit unpark (plus idempotent repeat),
    //    cache_clear on Pipeline B, invalid residency rejection, and explicit unload.
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    EXPECT_EQ(require_model_info(eng.get(), "embed-b").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(warp_cache_clear(eng.get(), "embed-b"), WARP_OK);
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", static_cast<warp_residency_t>(99)),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_UNLOADED), WARP_OK);
    EXPECT_FALSE(find_model_info(eng.get(), "embed-b").has_value());
    EXPECT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_VRAM_ACTIVE),
              WARP_ERR_NOT_FOUND);
    EXPECT_EQ(submit_text_embed(eng.get(), 31002ULL, "embed-b"), WARP_ERR_NOT_FOUND);
}

TEST(C99EngineHostTest, PipeBHotReconfigRollbackAndCrossPipelineEviction) {
    HostMockResidencyEnv res_env;
    auto controls = std::make_shared<ParkableEmbedFacade::Controls>();
    auto cls_counters = std::make_shared<MockClassifyCounters>();

    BudgetSnapshot tight_budget{};
    tight_budget.gpu_tier = WARP_TIER_16G;
    tight_budget.sm_count = 36U;
    tight_budget.vram_total_bytes = 12ULL * kMiB;
    tight_budget.vram_usable_bytes = 10ULL * kMiB;
    tight_budget.va_scratch_bytes = 4ULL * kMiB;
    tight_budget.vram_reserved_runtime_overhead_bytes = 4ULL * kMiB;
    tight_budget.vram_allocated_runtime_overhead_bytes = 4ULL * kMiB;
    tight_budget.vram_budget_for_arenas_bytes = 6ULL * kMiB;
    tight_budget.host.pinned_budget_bytes = 128ULL * kMiB;
    tight_budget.host.ram_available_bytes = 512ULL * kMiB;
    tight_budget.host.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    tight_budget.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.base_budget_override = tight_budget;
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.footprint_inspector = [](const warp_model_config_t& cfg) {
        if (std::string_view(cfg.model_id) == "embed-b") {
            return Result<ModelFootprintSpec>::success(make_parkable_embed_spec());
        }
        ModelFootprintSpec cls_spec{};
        cls_spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4);
        cls_spec.pipeline_kind = WARP_PIPELINE_A;
        cls_spec.stateless_readout = true;
        cls_spec.default_priority = WARP_MODEL_PRIORITY_P1;
        cls_spec.native_context_tokens = 256U;
        cls_spec.vocab_size = kFakeVocabSize;
        cls_spec.hidden_size = 2560U;
        cls_spec.default_max_batch = 1U;
        cls_spec.weights.vram_bytes = MockClassifyFacade::kArenaBytes;
        cls_spec.weights.pinned_embed_bytes = 64ULL * kMiB;
        return Result<ModelFootprintSpec>::success(cls_spec);
    };
    hooks.model_loader = [&res_env, controls, cls_counters](const warp_model_config_t& cfg,
                                                            const scheduler::SchedulerConfig&,
                                                            const warp_prober_result_t&) {
        ModelLoadOutcome out{};
        if (std::string_view(cfg.model_id) == "embed-b") {
            out.embed_facade = std::make_unique<ParkableEmbedFacade>(
                &res_env, make_parkable_embed_model_spec(cfg), controls);
        } else {
            out.classify_facade = std::make_unique<MockClassifyFacade>(&res_env, cls_counters);
            out.pinned_ram_bytes = 64ULL * kMiB;
        }
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    // 1. Load embed-b active, run DRY_RUN reconfig, then live in-place reconfig.
    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_batch = 8U;
    emb_cfg.max_context_tokens = 1024U;
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, nullptr), WARP_OK);

    warp_model_config_t reconfig = emb_cfg;
    reconfig.model_path = nullptr;
    reconfig.max_batch = 4U;
    reconfig.max_context_tokens = 512U;
    reconfig.flags = WARP_MODEL_FLAG_DRY_RUN | WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    warp_model_load_result_t dry_res{};
    dry_res.struct_size = sizeof(dry_res);
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, &dry_res), WARP_OK);
    EXPECT_EQ(dry_res.feasible, 1U);
    EXPECT_EQ(controls->reconfig_calls.load(), 0ULL);

    reconfig.flags = WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    warp_model_load_result_t live_res{};
    live_res.struct_size = sizeof(live_res);
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, &live_res), WARP_OK);
    EXPECT_EQ(controls->reconfig_calls.load(), 1ULL);
    const warp_model_info_t reconf_info = require_model_info(eng.get(), "embed-b");
    EXPECT_EQ(reconf_info.max_batch, 4U);
    EXPECT_EQ(reconf_info.max_context_tokens, 512U);

    // 2. Hot-reconfig park -> unpark -> injected reconfigure() failure rollback.
    reconfig.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, &live_res), WARP_OK);
    EXPECT_EQ(live_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

    reconfig.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, &live_res), WARP_OK);
    EXPECT_EQ(live_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

    controls->next_reconfig_status.store(WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_model_load(eng.get(), &reconfig, &live_res), WARP_ERR_INVALID_ARG);
    controls->next_reconfig_status.store(WARP_OK);
    EXPECT_EQ(require_model_info(eng.get(), "embed-b").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

    // 3. Cross-pipeline eviction: loading Pipeline A cls-a parks idle Pipeline B embed-b,
    //    and unparking embed-b parks idle Pipeline A cls-a.
    warp_model_config_t cls_cfg = make_model_cfg("cls-a");
    cls_cfg.max_batch = 1U;
    cls_cfg.max_context_tokens = 256U;
    ASSERT_EQ(warp_model_load(eng.get(), &cls_cfg, nullptr), WARP_OK);
    EXPECT_EQ(require_model_info(eng.get(), "cls-a").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(require_model_info(eng.get(), "embed-b").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

    ASSERT_EQ(warp_model_set_residency(eng.get(), "embed-b", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(require_model_info(eng.get(), "embed-b").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(require_model_info(eng.get(), "cls-a").residency,
              static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

    // 4. Unload embed-b via model_load(..., TARGET_RESIDENCY_UNLOADED).
    reconfig.target_residency = WARP_TARGET_RESIDENCY_UNLOADED;
    ASSERT_EQ(warp_model_load(eng.get(), &reconfig, nullptr), WARP_OK);
    EXPECT_FALSE(find_model_info(eng.get(), "embed-b").has_value());
}

TEST(C99EngineHostTest, PipeBCancelQueuedAndRunErrorPropagation) {
    HostMockResidencyEnv res_env;
    auto controls = std::make_shared<ParkableEmbedFacade::Controls>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 64ULL * kMiB;
    hooks.footprint_inspector = [](const warp_model_config_t&) {
        return Result<ModelFootprintSpec>::success(make_parkable_embed_spec());
    };
    hooks.model_loader = [&res_env, controls](const warp_model_config_t& cfg,
                                              const scheduler::SchedulerConfig&,
                                              const warp_prober_result_t&) {
        ModelLoadOutcome out{};
        out.embed_facade = std::make_unique<ParkableEmbedFacade>(
            &res_env, make_parkable_embed_model_spec(cfg), controls);
        out.status = WARP_OK;
        return out;
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);

    warp_model_config_t emb_cfg = make_model_cfg("embed-b");
    emb_cfg.max_batch = 4U;
    emb_cfg.max_context_tokens = 1024U;
    ASSERT_EQ(warp_model_load(eng.get(), &emb_cfg, nullptr), WARP_OK);

    // 1. Hold req 40001 in run_embed, queue req 40002 behind it, cancel 40002, then release gate.
    {
        const std::scoped_lock lk(controls->gate_mu);
        controls->gate_active = true;
    }
    ASSERT_EQ(submit_text_embed(eng.get(), 40001ULL, "embed-b"), WARP_OK);
    {
        std::unique_lock lk(controls->gate_mu);
        controls->gate_cv.wait(lk, [&controls] { return controls->entered; });
    }
    ASSERT_EQ(submit_text_embed(eng.get(), 40002ULL, "embed-b"), WARP_OK);
    ASSERT_EQ(warp_cancel(eng.get(), 40002ULL), WARP_OK);
    {
        const std::scoped_lock lk(controls->gate_mu);
        controls->release = true;
        controls->gate_active = false;
    }
    controls->gate_cv.notify_all();

    bool got_40001 = false;
    bool got_40002 = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((!got_40001 || !got_40002) && std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 16> buf{};
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_B, buf.data(), 16U, &got), WARP_OK);
        for (uint32_t i = 0U; i < got; ++i) {
            if (buf[i].request_id == 40001ULL) {
                EXPECT_EQ(buf[i].event_kind, static_cast<uint8_t>(WARP_EVENT_EMBED));
                EXPECT_EQ(buf[i].status, static_cast<uint32_t>(WARP_OK));
                ASSERT_EQ(warp_output_release(eng.get(), buf[i].output_slab_handle), WARP_OK);
                got_40001 = true;
            } else if (buf[i].request_id == 40002ULL) {
                EXPECT_EQ(buf[i].event_kind, static_cast<uint8_t>(WARP_EVENT_COMPLETE));
                EXPECT_EQ(buf[i].status, static_cast<uint32_t>(WARP_ERR_CANCELLED));
                EXPECT_EQ(buf[i].finish_reason, static_cast<uint8_t>(WARP_FINISH_CANCELLED));
                got_40002 = true;
            }
        }
        if (!got_40001 || !got_40002) {
            pollfd pfd{.fd = efd_b, .events = POLLIN, .revents = 0};
            if (::poll(&pfd, 1U, 50) > 0) {
                uint64_t cnt = 0ULL;
                while (::read(efd_b, &cnt, sizeof(cnt)) > 0) {
                }
            }
        }
    }
    EXPECT_TRUE(got_40001);
    EXPECT_TRUE(got_40002);

    // 2. Propagate facade run_embed() error status -> WARP_EVENT_ERROR.
    controls->next_run_status.store(WARP_ERR_CUDA);
    ASSERT_EQ(submit_text_embed(eng.get(), 40003ULL, "embed-b"), WARP_OK);
    const auto err_evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 40003ULL);
    ASSERT_EQ(err_evs.size(), 1U);
    EXPECT_EQ(err_evs[0].event_kind, static_cast<uint8_t>(WARP_EVENT_ERROR));
    EXPECT_EQ(err_evs[0].status, static_cast<uint32_t>(WARP_ERR_CUDA));

    // 3. Guard against malformed output vector length -> WARP_ERR_INTERNAL + zero leaked leases.
    controls->next_run_status.store(WARP_OK);
    controls->emit_bad_output_size.store(true);
    ASSERT_EQ(submit_text_embed(eng.get(), 40004ULL, "embed-b"), WARP_OK);
    const auto bad_evs = drain_pipeline_until_finished(eng.get(), WARP_PIPELINE_B, efd_b, 40004ULL);
    ASSERT_EQ(bad_evs.size(), 1U);
    EXPECT_EQ(bad_evs[0].event_kind, static_cast<uint8_t>(WARP_EVENT_ERROR));
    EXPECT_EQ(bad_evs[0].status, static_cast<uint32_t>(WARP_ERR_INTERNAL));

    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.staging_leases_live, 0ULL);
    EXPECT_EQ(metrics.output_slabs_live, 0ULL);
    EXPECT_EQ(metrics.embed_requests_total, 2ULL);
}

TEST(C99EngineHostTest, PlePlacementPropagationQueryAndReconfig) {
    constexpr uint64_t kPleTableBytes = ple::compute_ple_section_bytes(160003584ULL);
    const uint64_t kIoUringRamBytes = ple::compute_ple_iouring_host_ram_bytes();

    auto make_ple_engine = [&](uint64_t host_total_gib, uint64_t host_avail_gib,
                               bool model_has_ple) {
        auto counters = std::make_shared<FakeFacadeCounters>();
        warp_engine_options_t opts{};
        opts.struct_size = sizeof(opts);
        opts.spsc_ring_capacity = 64U;
        opts.staging_pool_bytes = 4ULL * kMiB;

        BudgetSnapshot b{};
        b.gpu_tier = WARP_TIER_32G;
        b.sm_count = 64U;
        b.vram_total_bytes = 32ULL * kGiB;
        b.vram_usable_bytes = 30ULL * kGiB;
        b.va_scratch_bytes = kVaScratchBytes;
        b.vram_reserved_runtime_overhead_bytes = 1024ULL * kMiB;
        b.vram_allocated_runtime_overhead_bytes = 1024ULL * kMiB;
        b.vram_budget_for_arenas_bytes = 29ULL * kGiB;
        b.host.pinned_budget_bytes = 24ULL * kGiB;
        b.host.ram_available_bytes = host_avail_gib * kGiB;
        b.host.rlimit_memlock_remaining_bytes = host_avail_gib * kGiB;
        b.host.effective_host_total_bytes = host_total_gib * kGiB;
        b.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;

        EngineTestHooks hooks{};
        hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
        hooks.prober_result.max_pinned_ram_budget_bytes = 24ULL * kGiB;
        hooks.base_budget_override = b;
        hooks.footprint_inspector = [model_has_ple, kIoUringRamBytes](const warp_model_config_t&) {
            ModelFootprintSpec s{};
            s.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
            s.pipeline_kind = WARP_PIPELINE_A;
            s.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
            s.default_priority = WARP_MODEL_PRIORITY_P1;
            s.native_context_tokens = 32768U;
            s.vocab_size = kFakeVocabSize;
            s.hidden_size = 2048U;
            s.default_max_batch = 2U;
            s.weights.vram_bytes = 4ULL * kGiB;
            if (model_has_ple) {
                s.ple.table_bytes = kPleTableBytes;
                s.ple.iouring_ram_bytes = kIoUringRamBytes;
            }
            return Result<ModelFootprintSpec>::success(s);
        };
        hooks.model_loader = [counters](const warp_model_config_t& cfg,
                                        const scheduler::SchedulerConfig&,
                                        const warp_prober_result_t&) {
            return ModelLoadOutcome{
                .facade = std::make_unique<FakePipeAFacade>(cfg.model_id, counters),
                .classify_facade = nullptr,
                .embed_facade = nullptr,
                .vram_kv_budget_bytes = 0ULL,
                .pinned_ram_bytes = 0ULL,
                .status = WARP_OK,
                .error = {},
            };
        };

        warp_engine_t* raw = nullptr;
        EXPECT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
        return UniqueEngine(raw);
    };

    // 1. Non-PLE model rejects explicit NVME_IOURING / HOST_RAM with WARP_ERR_UNSUPPORTED,
    //    and C-ABI rejects invalid enum / nonzero reserved_ple with WARP_ERR_INVALID_ARG.
    {
        UniqueEngine eng = make_ple_engine(64ULL, 52ULL, /*model_has_ple=*/false);
        ASSERT_NE(eng, nullptr);

        warp_model_config_t bad_enum = make_model_cfg("no-ple");
        bad_enum.ple_placement = 3U;
        warp_model_load_result_t res{};
        res.struct_size = sizeof(res);
        EXPECT_EQ(warp_model_load(eng.get(), &bad_enum, &res), WARP_ERR_INVALID_ARG);

        warp_model_config_t bad_res = make_model_cfg("no-ple");
        bad_res.reserved_ple = 1U;
        EXPECT_EQ(warp_model_load(eng.get(), &bad_res, &res), WARP_ERR_INVALID_ARG);

        warp_model_config_t unsup = make_model_cfg("no-ple");
        unsup.ple_placement = WARP_PLE_PLACEMENT_HOST_RAM;
        EXPECT_EQ(warp_model_load(eng.get(), &unsup, &res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT));
    }

    // 2. PLE model on 32 GiB host (< 60 GiB) AUTO -> NVME_IOURING reflected in load_result & query.
    {
        UniqueEngine eng = make_ple_engine(32ULL, 24ULL, /*model_has_ple=*/true);
        ASSERT_NE(eng, nullptr);

        warp_model_config_t cfg = make_model_cfg("ple-32g");
        warp_model_load_result_t res{};
        res.struct_size = sizeof(res);
        ASSERT_EQ(warp_model_load(eng.get(), &cfg, &res), WARP_OK);
        EXPECT_EQ(res.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
        EXPECT_EQ(res.host_ple_bytes, kIoUringRamBytes);
        EXPECT_EQ(res.feasibility.recommended_ple_placement,
                  static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
        EXPECT_EQ(res.feasibility.host_ple_bytes, kIoUringRamBytes);

        warp_model_info_t info{};
        info.struct_size = sizeof(info);
        uint32_t count = 0U;
        ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
        ASSERT_EQ(count, 1U);
        EXPECT_EQ(info.has_ple, 1U);
        EXPECT_EQ(info.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
        EXPECT_EQ(info.host_ple_bytes, kIoUringRamBytes);
    }

    // 3. PLE model on 64 GiB host (>= 60 GiB) AUTO -> HOST_RAM, hot reconfig -> NVME_IOURING.
    {
        UniqueEngine eng = make_ple_engine(64ULL, 52ULL, /*model_has_ple=*/true);
        ASSERT_NE(eng, nullptr);

        warp_model_config_t cfg = make_model_cfg("ple-64g");
        warp_model_load_result_t res{};
        res.struct_size = sizeof(res);
        ASSERT_EQ(warp_model_load(eng.get(), &cfg, &res), WARP_OK);
        EXPECT_EQ(res.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
        EXPECT_EQ(res.host_ple_bytes, kPleTableBytes);

        warp_model_info_t info{};
        info.struct_size = sizeof(info);
        uint32_t count = 0U;
        ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
        ASSERT_EQ(count, 1U);
        EXPECT_EQ(info.has_ple, 1U);
        EXPECT_EQ(info.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
        EXPECT_EQ(info.host_ple_bytes, kPleTableBytes);

        warp_model_config_t reconf = cfg;
        reconf.model_path = nullptr;
        reconf.ple_placement = WARP_PLE_PLACEMENT_NVME_IOURING;
        res = {};
        res.struct_size = sizeof(res);
        ASSERT_EQ(warp_model_load(eng.get(), &reconf, &res), WARP_OK);
        EXPECT_EQ(res.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
        EXPECT_EQ(res.host_ple_bytes, kIoUringRamBytes);

        ASSERT_EQ(warp_models_query(eng.get(), &info, 1U, &count), WARP_OK);
        ASSERT_EQ(count, 1U);
        EXPECT_EQ(info.has_ple, 1U);
        EXPECT_EQ(info.ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
        EXPECT_EQ(info.host_ple_bytes, kIoUringRamBytes);
    }
}

TEST(C99EngineHostTest, ReasoningEffortXHighAcceptedAndOutOfRangeRejected) {
    std::shared_ptr<FakeFacadeCounters> counters;
    UniqueEngine eng = make_fake_engine(counters);
    ASSERT_NE(eng, nullptr);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("xhigh-model");
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, nullptr), WARP_OK);

    const std::array<int32_t, 3> prompt = {10, 20, 30};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 500ULL;
    req.model_id = "xhigh-model";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 4U;
    req.top_p = 1.0F;
    req.reasoning_effort = static_cast<uint32_t>(WARP_REASONING_EFFORT_XHIGH) + 1U;
    EXPECT_EQ(warp_submit(eng.get(), &req), WARP_ERR_INVALID_ARG);

    req.reasoning_effort = static_cast<uint32_t>(WARP_REASONING_EFFORT_XHIGH);
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);

    const std::vector<warp_event_t> events = drain_until_finished(eng.get(), efd, 500ULL);
    ASSERT_EQ(events.size(), 4U);
    EXPECT_NE(events.back().flags & WARP_EVENT_FLAG_FINISHED, 0U);

    warp_engine_metrics_t metrics{};
    metrics.struct_size = sizeof(metrics);
    ASSERT_EQ(warp_engine_metrics(eng.get(), &metrics), WARP_OK);
    EXPECT_EQ(metrics.gdn_snapshots_evacuated_total, 0ULL);
    EXPECT_EQ(metrics.gdn_snapshots_restored_total, 0ULL);
    EXPECT_EQ(metrics.gdn_snapshots_live, 0ULL);
    EXPECT_EQ(metrics.gdn_snapshots_evicted_total, 0ULL);
    EXPECT_EQ(metrics.gdn_snapshots_pinned_bytes, 0ULL);
}

TEST(C99EngineHostTest, ScoreForcedDefersWhenAvailableSlotsZeroAndRunsOnRelease) {
    struct SlotGateState {
        std::atomic<bool> block_decode{true};
        std::atomic<bool> decode_entered{false};
        std::atomic<uint64_t> score_calls{0ULL};
        std::atomic<bool> score_ran_with_zero_slots{false};
    };

    class SingleSlotFacade final : public scheduler::PipeAEngineFacade {
      public:
        SingleSlotFacade(std::string model_id, std::shared_ptr<SlotGateState> state)
            : state_(std::move(state)) {
            info_.model_id = std::move(model_id);
            info_.vocab_size = kFakeVocabSize;
            info_.hidden_size = 2048;
            info_.num_layers = 16;
            info_.max_context_tokens = 4096;
            info_.vram_weights_bytes = 2ULL * kGiB;
            dialect_.eos_token_ids = {1};
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            if (active_id_.has_value()) {
                return WARP_REFUSED_CAPACITY;
            }
            active_id_ = req.request_id;
            return WARP_OK;
        }
        warp_status_t step(const scheduler::StepCallback& on_event) override {
            if (!active_id_.has_value()) {
                return WARP_OK;
            }
            state_->decode_entered.store(true, std::memory_order_release);
            if (state_->block_decode.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return WARP_OK;
            }
            const uint64_t finished_id = *active_id_;
            active_id_.reset();
            if (on_event) {
                scheduler::StepEvent ev{};
                ev.request_id = finished_id;
                ev.token_id = 42;
                ev.logprob = -0.1F;
                ev.is_finished = true;
                ev.status = WARP_OK;
                ev.finish_reason = WARP_FINISH_LENGTH;
                on_event(ev);
            }
            return WARP_OK;
        }
        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            while (active_id_.has_value()) {
                if (const warp_status_t st = step(on_event); st != WARP_OK) {
                    return st;
                }
            }
            return WARP_OK;
        }
        warp_status_t cancel(uint64_t id) override {
            if (active_id_ == id) {
                active_id_.reset();
            }
            return WARP_OK;
        }
        warp_status_t answer_now(uint64_t) override { return WARP_OK; }
        warp_status_t clear_cache() override { return WARP_OK; }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest&,
                                   scheduler::ForcedScoreResult&) override {
            return WARP_ERR_UNSUPPORTED;
        }
        warp_status_t score_forced_chunks(const scheduler::ForcedScoreRequest& req,
                                          const scheduler::ScoreChunkCallback& on_chunk) override {
            if (availability().available_slots == 0U) {
                state_->score_ran_with_zero_slots.store(true, std::memory_order_release);
            }
            state_->score_calls.fetch_add(1ULL, std::memory_order_relaxed);
            std::vector<warp_score_entry_t> entries(req.token_ids.size() - 1U,
                                                    warp_score_entry_t{-0.25F, 7});
            return on_chunk(0U, entries, 0U, true);
        }
        scheduler::EngineMetrics metrics() const override {
            scheduler::EngineMetrics m{};
            m.vram_weights_bytes = info_.vram_weights_bytes;
            return m;
        }
        const scheduler::EngineModelInfo& model_info() const override { return info_; }
        const sampling::ReasoningDialect& dialect() const override { return dialect_; }
        scheduler::EngineAvailability availability() const noexcept override {
            return scheduler::EngineAvailability{
                .available_slots = active_id_.has_value() ? 0U : 1U,
            };
        }

      private:
        scheduler::EngineModelInfo info_{};
        sampling::ReasoningDialect dialect_{};
        std::shared_ptr<SlotGateState> state_;
        std::optional<uint64_t> active_id_;
    };

    auto gate = std::make_shared<SlotGateState>();
    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 4ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 8ULL * kGiB;
    hooks.model_loader = [gate](const warp_model_config_t& cfg, const scheduler::SchedulerConfig&,
                                const warp_prober_result_t&) {
        return ModelLoadOutcome{
            .facade = std::make_unique<SingleSlotFacade>(cfg.model_id, gate),
            .classify_facade = nullptr,
            .embed_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = 0ULL,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    warp_model_config_t load_cfg = make_model_cfg("slot-gated-model");
    load_cfg.max_batch = 2U;
    ASSERT_EQ(warp_model_load(eng.get(), &load_cfg, nullptr), WARP_OK);

    const std::array<int32_t, 4> prompt = {10, 20, 30, 40};
    warp_request_t gen_req{};
    gen_req.struct_size = sizeof(gen_req);
    gen_req.task_kind = WARP_TASK_GENERATE;
    gen_req.request_id = 601ULL;
    gen_req.model_id = "slot-gated-model";
    gen_req.prompt_tokens = prompt.data();
    gen_req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    gen_req.max_new_tokens = 1U;
    gen_req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!gate->decode_entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(gate->decode_entered.load(std::memory_order_acquire));

    warp_request_t score_req{};
    score_req.struct_size = sizeof(score_req);
    score_req.task_kind = WARP_TASK_SCORE_FORCED;
    score_req.request_id = 602ULL;
    score_req.model_id = "slot-gated-model";
    score_req.prompt_tokens = prompt.data();
    score_req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    score_req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &score_req), WARP_OK);

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(gate->score_calls.load(std::memory_order_relaxed), 0ULL);
    EXPECT_FALSE(gate->score_ran_with_zero_slots.load(std::memory_order_acquire));

    gate->block_decode.store(false, std::memory_order_release);
    bool gen_done = false;
    bool score_done = false;
    while ((!gen_done || !score_done) && std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 16> evs{};
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got), WARP_OK);
        for (uint32_t i = 0U; i < got; ++i) {
            if (evs[i].output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle), WARP_OK);
            }
            if (evs[i].request_id == 601ULL && (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                gen_done = true;
            }
            if (evs[i].request_id == 602ULL && (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                score_done = true;
            }
        }
        if (!gen_done || !score_done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(gen_done);
    ASSERT_TRUE(score_done);
    EXPECT_EQ(gate->score_calls.load(std::memory_order_relaxed), 1ULL);
    EXPECT_FALSE(gate->score_ran_with_zero_slots.load(std::memory_order_acquire));
}

TEST(C99EngineHostTest, GdnTelemetryPinnedRamDeltaPropagationAndParkZeroesVramGdn) {
    struct GdnTelemetryState {
        std::atomic<uint64_t> vram_gdn_bytes{64ULL * kMiB};
        std::atomic<uint64_t> pinned_gdn_snapshot_bytes{0ULL};
    };

    constexpr size_t kArenaPages = 2U;
    constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
    constexpr uint64_t kBasePinnedBytes = 16ULL * kMiB;
    constexpr uint64_t kSnapBytes = 32ULL * kMiB;

    class GdnTelemetryFacade final : public scheduler::PipeAEngineFacade {
      public:
        GdnTelemetryFacade(std::string model_id, HostMockResidencyEnv* env,
                           std::shared_ptr<FakeFacadeCounters> counters,
                           std::shared_ptr<GdnTelemetryState> state)
            : inner_(std::move(model_id), std::move(counters)), state_(std::move(state)) {
            auto out = VirtualArena::create(*env->reservoir, env->quiescer,
                                            VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                               .trailing_guard_pages = 1U,
                                                               .internal_guard_pages = {}});
            EXPECT_TRUE(out.ok());
            arena_ = std::move(*out.value);
            EXPECT_EQ(arena_.map_range(0U, kArenaPages), WARP_OK);
            env->write_weight_tag(arena_, 0x12345678U);
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            return inner_.submit(req);
        }
        warp_status_t step(const scheduler::StepCallback& on_event) override {
            return inner_.step(on_event);
        }
        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            return inner_.run_until_idle(on_event);
        }
        warp_status_t cancel(uint64_t id) override { return inner_.cancel(id); }
        warp_status_t answer_now(uint64_t id) override { return inner_.answer_now(id); }
        warp_status_t clear_cache() override {
            state_->pinned_gdn_snapshot_bytes.store(0ULL, std::memory_order_release);
            return inner_.clear_cache();
        }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest& r,
                                   scheduler::ForcedScoreResult& o) override {
            return inner_.score_forced(r, o);
        }
        scheduler::EngineMetrics metrics() const override {
            scheduler::EngineMetrics m = inner_.metrics();
            m.gdn_cache.pinned_bytes =
                state_->pinned_gdn_snapshot_bytes.load(std::memory_order_acquire);
            return m;
        }
        const scheduler::EngineModelInfo& model_info() const override {
            return inner_.model_info();
        }
        const sampling::ReasoningDialect& dialect() const override { return inner_.dialect(); }
        std::vector<VirtualArena*> weight_arenas() override { return {&arena_}; }
        warp_status_t on_before_park() override {
            state_->pinned_gdn_snapshot_bytes.store(0ULL, std::memory_order_release);
            return WARP_OK;
        }
        scheduler::EngineMemorySnapshot memory_snapshot() const noexcept override {
            return scheduler::EngineMemorySnapshot{
                .vram_gdn_bytes = state_->vram_gdn_bytes.load(std::memory_order_acquire),
                .pinned_gdn_snapshot_bytes =
                    state_->pinned_gdn_snapshot_bytes.load(std::memory_order_acquire),
            };
        }

      private:
        FakePipeAFacade inner_;
        VirtualArena arena_;
        std::shared_ptr<GdnTelemetryState> state_;
    };

    HostMockResidencyEnv res_env;
    auto counters = std::make_shared<FakeFacadeCounters>();
    auto state = std::make_shared<GdnTelemetryState>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 256ULL * kMiB;
    hooks.footprint_inspector = [](const warp_model_config_t&) -> Result<ModelFootprintSpec> {
        ModelFootprintSpec spec{};
        spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
        spec.default_priority = WARP_MODEL_PRIORITY_P1;
        spec.native_context_tokens = 4096U;
        spec.vocab_size = static_cast<uint32_t>(kFakeVocabSize);
        spec.hidden_size = 2048U;
        spec.default_max_batch = 2U;
        spec.weights.vram_bytes = kArenaBytes;
        return Result<ModelFootprintSpec>::success(spec);
    };
    hooks.model_loader = [&res_env, counters, state](const warp_model_config_t& cfg,
                                                     const scheduler::SchedulerConfig&,
                                                     const warp_prober_result_t&) {
        return ModelLoadOutcome{
            .facade = std::make_unique<GdnTelemetryFacade>(cfg.model_id, &res_env, counters, state),
            .classify_facade = nullptr,
            .embed_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = kBasePinnedBytes,
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const warp_model_config_t load_cfg = make_model_cfg("gdn-telemetry-model");
    ASSERT_EQ(warp_model_load(eng.get(), &load_cfg, nullptr), WARP_OK);

    auto query_single = [&]() {
        warp_model_info_t info{};
        info.struct_size = sizeof(info);
        uint32_t cnt = 0U;
        EXPECT_EQ(warp_models_query(eng.get(), &info, 1U, &cnt), WARP_OK);
        EXPECT_EQ(cnt, 1U);
        return info;
    };

    warp_model_info_t info = query_single();
    EXPECT_EQ(info.vram_gdn_bytes, 64ULL * kMiB);
    EXPECT_EQ(info.pinned_ram_bytes, kBasePinnedBytes);

    // Grow live GDN pinned snapshot footprint and run a 1-token request to refresh telemetry.
    state->pinned_gdn_snapshot_bytes.store(kSnapBytes, std::memory_order_release);
    const std::array<int32_t, 3> prompt = {5, 6, 7};
    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 701ULL;
    req.model_id = "gdn-telemetry-model";
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 1U;
    req.top_p = 1.0F;
    ASSERT_EQ(warp_submit(eng.get(), &req), WARP_OK);
    (void)drain_until_finished(eng.get(), efd, 701ULL);

    info = query_single();
    EXPECT_EQ(info.pinned_ram_bytes, kBasePinnedBytes + kSnapBytes);
    EXPECT_EQ(info.vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(kBasePinnedBytes + kSnapBytes));

    // Cache clear drops live snapshots back to 0 and subtracts exact delta from pinned_ram_bytes.
    ASSERT_EQ(warp_cache_clear(eng.get(), "gdn-telemetry-model"), WARP_OK);
    info = query_single();
    EXPECT_EQ(info.pinned_ram_bytes, kBasePinnedBytes);

    // Park to RAM zeroes vram_gdn_bytes on the parked entry & query snapshot.
    ASSERT_EQ(warp_model_set_residency(eng.get(), "gdn-telemetry-model", WARP_RESIDENCY_RAM_PARKED),
              WARP_OK);
    info = query_single();
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(info.vram_gdn_bytes, 0ULL);

    // Unpark restores vram_gdn_bytes cleanly.
    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "gdn-telemetry-model", WARP_RESIDENCY_VRAM_ACTIVE),
        WARP_OK);
    info = query_single();
    EXPECT_EQ(info.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info.vram_gdn_bytes, 64ULL * kMiB);
}

TEST(C99EngineHostTest, Dflash2PinnedRamNoDoubleCountAndParkUnparkReconfig) {
    constexpr size_t kArenaPages = 2U;
    constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
    constexpr uint64_t kDrafterVramBytes = 12ULL * kMiB;
    constexpr uint64_t kDrafterSlotBytes = 2ULL * kMiB;
    constexpr uint64_t kDrafterPinnedBytes = 32ULL * kMiB;
    constexpr uint64_t kBaseEmbedPinned = 16ULL * kMiB;

    class DflashPinnedFacade final : public scheduler::PipeAEngineFacade {
      public:
        DflashPinnedFacade(std::string model_id, HostMockResidencyEnv* env,
                           std::shared_ptr<FakeFacadeCounters> counters,
                           warp_speculative_mode_t init_spec)
            : inner_(std::move(model_id), std::move(counters)),
              spec_mode_(init_spec == WARP_SPECULATIVE_AUTO ? WARP_SPECULATIVE_ENABLED : init_spec),
              drafter_enabled_(spec_mode_ == WARP_SPECULATIVE_ENABLED),
              drafter_was_enabled_(drafter_enabled_) {
            auto out = VirtualArena::create(*env->reservoir, env->quiescer,
                                            VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                               .trailing_guard_pages = 1U,
                                                               .internal_guard_pages = {}});
            EXPECT_TRUE(out.ok());
            arena_ = std::move(*out.value);
            EXPECT_EQ(arena_.map_range(0U, kArenaPages), WARP_OK);
            env->write_weight_tag(arena_, 0xDF1A5402U);
        }

        warp_status_t submit(const scheduler::GenerationRequest& req) override {
            return inner_.submit(req);
        }
        warp_status_t step(const scheduler::StepCallback& on_event) override {
            return inner_.step(on_event);
        }
        warp_status_t run_until_idle(const scheduler::StepCallback& on_event) override {
            return inner_.run_until_idle(on_event);
        }
        warp_status_t cancel(uint64_t id) override { return inner_.cancel(id); }
        warp_status_t answer_now(uint64_t id) override { return inner_.answer_now(id); }
        warp_status_t clear_cache() override { return inner_.clear_cache(); }
        warp_status_t score_forced(const scheduler::ForcedScoreRequest& r,
                                   scheduler::ForcedScoreResult& o) override {
            return inner_.score_forced(r, o);
        }
        scheduler::EngineMetrics metrics() const override { return inner_.metrics(); }
        const scheduler::EngineModelInfo& model_info() const override {
            return inner_.model_info();
        }
        const sampling::ReasoningDialect& dialect() const override { return inner_.dialect(); }
        std::vector<VirtualArena*> weight_arenas() override { return {&arena_}; }
        warp_speculative_mode_t active_speculative_mode() const noexcept override {
            return spec_mode_;
        }
        warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg, size_t,
                                  size_t) override {
            spec_mode_ = (new_cfg.speculative == WARP_SPECULATIVE_AUTO) ? WARP_SPECULATIVE_ENABLED
                                                                        : new_cfg.speculative;
            drafter_was_enabled_ = (spec_mode_ == WARP_SPECULATIVE_ENABLED);
            drafter_enabled_ = drafter_was_enabled_ && !parked_;
            return WARP_OK;
        }
        void on_weights_parked() noexcept override {
            if (!parked_) {
                drafter_was_enabled_ = drafter_enabled_;
            }
            drafter_enabled_ = false;
            parked_ = true;
        }
        warp_status_t on_weights_reactivated() noexcept override {
            parked_ = false;
            drafter_enabled_ = drafter_was_enabled_;
            return WARP_OK;
        }
        scheduler::EngineMemorySnapshot memory_snapshot() const noexcept override {
            return scheduler::EngineMemorySnapshot{
                .vram_drafter_bytes = drafter_enabled_ ? kDrafterVramBytes : 0ULL,
                .pinned_drafter_bytes = drafter_enabled_ ? kDrafterPinnedBytes : 0ULL,
                .vram_drafter_slot_bytes = kDrafterSlotBytes,
            };
        }

      private:
        FakePipeAFacade inner_;
        VirtualArena arena_;
        warp_speculative_mode_t spec_mode_ = WARP_SPECULATIVE_DISABLED;
        bool drafter_enabled_ = false;
        bool drafter_was_enabled_ = false;
        bool parked_ = false;
    };

    HostMockResidencyEnv res_env;
    auto counters = std::make_shared<FakeFacadeCounters>();

    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.spsc_ring_capacity = 64U;
    opts.staging_pool_bytes = 2ULL * kMiB;

    EngineTestHooks hooks{};
    hooks.residency_ops = res_env.make_ops();
    hooks.reservoir = res_env.reservoir.get();
    hooks.quiescer = &res_env.quiescer;
    hooks.prober_result.struct_size = sizeof(warp_prober_result_t);
    hooks.prober_result.max_pinned_ram_budget_bytes = 256ULL * kMiB;
    hooks.model_loader = [&res_env, counters](const warp_model_config_t& cfg,
                                              const scheduler::SchedulerConfig& sched_cfg,
                                              const warp_prober_result_t&) -> ModelLoadOutcome {
        const uint64_t embed_pin =
            (std::string_view(cfg.model_id) == "dflash-direct-parked") ? kBaseEmbedPinned : 0ULL;
        const bool want_drafter = (sched_cfg.speculative == WARP_SPECULATIVE_AUTO ||
                                   sched_cfg.speculative == WARP_SPECULATIVE_ENABLED);
        return ModelLoadOutcome{
            .facade = std::make_unique<DflashPinnedFacade>(cfg.model_id, &res_env, counters,
                                                           sched_cfg.speculative),
            .classify_facade = nullptr,
            .embed_facade = nullptr,
            .vram_kv_budget_bytes = 0ULL,
            .pinned_ram_bytes = embed_pin + (want_drafter ? kDrafterPinnedBytes : 0ULL),
            .status = WARP_OK,
            .error = {},
        };
    };

    warp_engine_t* raw = nullptr;
    ASSERT_EQ(create_test_engine(&opts, std::move(hooks), &raw), WARP_OK);
    UniqueEngine eng(raw);

    auto query_by_id = [&](std::string_view id) {
        std::array<warp_model_info_t, 4U> infos{};
        for (warp_model_info_t& it : infos) {
            it.struct_size = sizeof(it);
        }
        uint32_t cnt = 0U;
        EXPECT_EQ(warp_models_query(eng.get(), infos.data(), 4U, &cnt), WARP_OK);
        for (uint32_t i = 0U; i < cnt; ++i) {
            if (std::string_view(infos[i].model_id) == id) {
                return infos[i];
            }
        }
        ADD_FAILURE() << "model not found: " << id;
        return warp_model_info_t{};
    };

    // 1. Load via spec_from_loaded_outcome (no footprint_inspector): pinned_embed must NOT
    //    double-count pinned_drafter_bytes.
    warp_model_config_t cfg = make_model_cfg("dflash-pinned-only");
    cfg.max_batch = 1U;
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    warp_model_load_result_t lres{};
    lres.struct_size = sizeof(lres);
    ASSERT_EQ(warp_model_load(eng.get(), &cfg, &lres), WARP_OK);
    EXPECT_EQ(lres.pinned_ram_bytes, kDrafterPinnedBytes);
    EXPECT_EQ(query_by_id("dflash-pinned-only").pinned_ram_bytes, kDrafterPinnedBytes);

    // Dry-run with ENABLED vs DISABLED: pinned_embed_bytes must be 0 (NOT kDrafterPinnedBytes),
    // so ENABLED reports staging + kDrafterPinnedBytes (never 2x) and DISABLED reports staging.
    warp_model_config_t dry = cfg;
    dry.model_path = nullptr;
    dry.flags = WARP_MODEL_FLAG_DRY_RUN;
    warp_model_load_result_t dres_on{};
    dres_on.struct_size = sizeof(dres_on);
    ASSERT_EQ(warp_model_load(eng.get(), &dry, &dres_on), WARP_OK);
    EXPECT_EQ(dres_on.feasibility.pinned_drafter_bytes, kDrafterPinnedBytes);

    dry.speculative = WARP_SPECULATIVE_DISABLED;
    warp_model_load_result_t dres_off{};
    dres_off.struct_size = sizeof(dres_off);
    ASSERT_EQ(warp_model_load(eng.get(), &dry, &dres_off), WARP_OK);
    EXPECT_EQ(dres_off.feasibility.pinned_drafter_bytes, 0ULL);
    EXPECT_LT(dres_off.pinned_ram_bytes, kDrafterPinnedBytes);
    EXPECT_EQ(dres_on.pinned_ram_bytes, dres_off.pinned_ram_bytes + kDrafterPinnedBytes);

    // 2. Park drops pinned_drafter_bytes -> 0; unpark restores kDrafterPinnedBytes.
    ASSERT_EQ(warp_model_set_residency(eng.get(), "dflash-pinned-only", WARP_RESIDENCY_RAM_PARKED),
              WARP_OK);
    EXPECT_EQ(query_by_id("dflash-pinned-only").pinned_ram_bytes, 0ULL);

    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "dflash-pinned-only", WARP_RESIDENCY_VRAM_ACTIVE),
        WARP_OK);
    EXPECT_EQ(query_by_id("dflash-pinned-only").pinned_ram_bytes, kDrafterPinnedBytes);

    // 3. Reconfigure ENABLED -> DISABLED drops pure-drafter pinned_ram_bytes cleanly to 0;
    //    DISABLED -> ENABLED restores kDrafterPinnedBytes.
    warp_model_config_t reconf = cfg;
    reconf.model_path = nullptr;
    reconf.speculative = WARP_SPECULATIVE_DISABLED;
    warp_model_load_result_t rres{};
    rres.struct_size = sizeof(rres);
    ASSERT_EQ(warp_model_load(eng.get(), &reconf, &rres), WARP_OK);
    EXPECT_EQ(rres.pinned_ram_bytes, 0ULL);
    EXPECT_EQ(query_by_id("dflash-pinned-only").pinned_ram_bytes, 0ULL);

    reconf.speculative = WARP_SPECULATIVE_ENABLED;
    rres = {};
    rres.struct_size = sizeof(rres);
    ASSERT_EQ(warp_model_load(eng.get(), &reconf, &rres), WARP_OK);
    EXPECT_EQ(rres.pinned_ram_bytes, kDrafterPinnedBytes);
    EXPECT_EQ(query_by_id("dflash-pinned-only").pinned_ram_bytes, kDrafterPinnedBytes);

    ASSERT_EQ(warp_model_set_residency(eng.get(), "dflash-pinned-only", WARP_RESIDENCY_UNLOADED),
              WARP_OK);

    // 4. Load directly into RAM_PARKED: finalize_installed_residency subtracts drafter pinned RAM.
    warp_model_config_t parked_cfg = make_model_cfg("dflash-direct-parked");
    parked_cfg.max_batch = 1U;
    parked_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    parked_cfg.target_residency = WARP_RESIDENCY_RAM_PARKED;
    warp_model_load_result_t pres{};
    pres.struct_size = sizeof(pres);
    ASSERT_EQ(warp_model_load(eng.get(), &parked_cfg, &pres), WARP_OK);
    EXPECT_EQ(pres.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(pres.pinned_ram_bytes, kBaseEmbedPinned);
    EXPECT_EQ(query_by_id("dflash-direct-parked").pinned_ram_bytes, kBaseEmbedPinned);

    ASSERT_EQ(
        warp_model_set_residency(eng.get(), "dflash-direct-parked", WARP_RESIDENCY_VRAM_ACTIVE),
        WARP_OK);
    EXPECT_EQ(query_by_id("dflash-direct-parked").pinned_ram_bytes,
              kBaseEmbedPinned + kDrafterPinnedBytes);

    ASSERT_EQ(warp_model_set_residency(eng.get(), "dflash-direct-parked", WARP_RESIDENCY_UNLOADED),
              WARP_OK);

    eng.reset();
    res_env.reservoir.reset();
    res_env.driver.expect_zero_leaks();
}

} // namespace
} // namespace warp::core
