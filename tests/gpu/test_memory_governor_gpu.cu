#include "warp.h"

#include "warp/core/memory_governor.hpp"
#include "warp/host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_feasibility_c.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <poll.h>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace warp::core {
namespace {

constexpr uint32_t kGemmaVocabSize = 262144U;
constexpr uint32_t kPplxReadoutClasses = 255U;
constexpr uint32_t kDefaultSpscCap = 64U;
constexpr uint64_t kDefaultStagingPoolBytes = 2ULL * kMiB;
constexpr uint64_t kWaitTimeoutMs = 180000ULL;

constexpr std::array<int32_t, 8U> kShortGenPrompt = {2, 105, 2364, 107, 1000, 106, 107, 105};
constexpr std::array<warp_logit_bias_t, 3U> kGemmaEosSuppress = {{
    {1, -100.0F},
    {50, -100.0F},
    {106, -100.0F},
}};

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path gemma_mxfp8_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path gemma_tied_bf16_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path pplx_warp_path() {
    return source_root() / ".warp_golden" / "pplx-decider:4b.warp";
}

[[nodiscard]] std::filesystem::path gemma26b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] bool file_readable(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec && access(p.c_str(), R_OK) == 0;
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t opts{};
        opts.struct_size = static_cast<uint32_t>(sizeof(opts));
        opts.device_index = 0;
        opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        warp_prober_result_t res{};
        res.struct_size = static_cast<uint32_t>(sizeof(res));
        EXPECT_EQ(warp_prober_run(&opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

// Simulates a tight 16 GB-class VRAM arena budget on 16-96 GB Blackwell GPUs via desktop reserve.
[[nodiscard]] warp_prober_result_t
make_tight_arena_prober(const warp_prober_result_t& base,
                        uint64_t max_arena_budget_bytes) noexcept {
    warp_prober_result_t out = base;
    if (base.vram_budget_for_arenas_bytes > max_arena_budget_bytes) {
        const uint64_t target_usable = max_arena_budget_bytes + base.base_runtime_overhead_bytes;
        const uint64_t new_reserve =
            align_up_u64(sat_sub_u64(base.vram_free_bytes, target_usable), kVmmPageBytes);
        out.desktop_reserve_bytes = std::max(base.desktop_reserve_bytes, new_reserve);
        out.vram_usable_bytes = sat_sub_u64(base.vram_free_bytes, out.desktop_reserve_bytes);
        out.vram_budget_for_arenas_bytes =
            sat_sub_u64(out.vram_usable_bytes, out.base_runtime_overhead_bytes);
    }
    return out;
}

struct OverbudgetVramShape {
    uint32_t max_batch = 4U;
    uint32_t max_context_tokens = 262144U;
    uint32_t max_chunk_tokens = 512U;
};

// Selects a Gemma 4 shape guaranteed to overflow VRAM on 16-96 GB GPUs while staying < 24 MiB
// persistent scratch (guaranteeing WARP_INFEASIBLE_VRAM_BUDGET, never PERSISTENT_SCRATCH).
[[nodiscard]] OverbudgetVramShape pick_overbudget_vram_shape(uint64_t vram_usable_bytes) noexcept {
    if (vram_usable_bytes <= 18ULL * kGiB) {
        return {4U, 262144U, 512U};
    }
    if (vram_usable_bytes <= 28ULL * kGiB) {
        return {8U, 262144U, 512U};
    }
    if (vram_usable_bytes <= 40ULL * kGiB) {
        return {12U, 262144U, 512U};
    }
    if (vram_usable_bytes <= 50ULL * kGiB) {
        return {16U, 262144U, 512U};
    }
    if (vram_usable_bytes <= 68ULL * kGiB) {
        return {24U, 262144U, 512U};
    }
    return {16U, 131072U, 12288U};
}

struct ThreadJoinGuard {
    std::atomic<bool>* stop = nullptr;
    std::thread* thread = nullptr;

    ~ThreadJoinGuard() noexcept {
        if (stop != nullptr) {
            stop->store(true, std::memory_order_release);
        }
        if (thread != nullptr && thread->joinable()) {
            thread->join();
        }
    }
};

struct EngineDeleter {
    void operator()(warp_engine_t* eng) const noexcept { (void)warp_engine_destroy(eng); }
};
using UniqueEngine = std::unique_ptr<warp_engine_t, EngineDeleter>;

struct LiveEngineFixture {
    UniqueEngine engine;
    int event_fd = -1;
};

[[nodiscard]] LiveEngineFixture
create_live_engine(const warp_prober_result_t& prober,
                   uint64_t staging_bytes = kDefaultStagingPoolBytes,
                   uint32_t spsc_cap = kDefaultSpscCap) {
    LiveEngineFixture fx{};
    warp_engine_options_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(opts));
    opts.device_index = prober.device_index;
    opts.flags = WARP_ENGINE_FLAG_NONE;
    opts.spsc_ring_capacity = spsc_cap;
    opts.staging_pool_bytes = staging_bytes;
    opts.preprobed_result = &prober;

    warp_engine_t* raw = nullptr;
    EXPECT_EQ(warp_engine_create(&opts, &raw), WARP_OK);
    fx.engine.reset(raw);
    if (fx.engine != nullptr) {
        EXPECT_EQ(warp_engine_event_fd(fx.engine.get(), WARP_PIPELINE_A, &fx.event_fd), WARP_OK);
        EXPECT_GE(fx.event_fd, 0);
    }
    return fx;
}

[[nodiscard]] uint64_t monotonic_ms() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

int poll_event_fd(int efd, int timeout_ms) noexcept {
    struct pollfd pfd{};
    pfd.fd = efd;
    pfd.events = POLLIN;
    for (;;) {
        const int rc = poll(&pfd, 1U, timeout_ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc > 0) {
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                return -1;
            }
            uint64_t val = 0ULL;
            for (;;) {
                const ssize_t n = read(efd, &val, sizeof(val));
                if (n > 0 || (n < 0 && errno == EINTR)) {
                    continue;
                }
                break;
            }
        }
        return rc;
    }
}

[[nodiscard]] warp_model_config_t
make_model_cfg(const char* model_id, const char* model_path, uint32_t max_batch,
               uint32_t max_context_tokens, uint32_t flags = WARP_MODEL_FLAG_NONE,
               warp_model_priority_t priority = WARP_MODEL_PRIORITY_AUTO,
               warp_target_residency_t residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE,
               uint32_t max_chunk_tokens = 512U, uint32_t eval_micro_batch = 16U) noexcept {
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.flags = flags;
    cfg.model_id = model_id;
    cfg.model_path = model_path;
    cfg.max_batch = max_batch;
    cfg.max_context_tokens = max_context_tokens;
    cfg.max_chunk_tokens = max_chunk_tokens;
    cfg.eval_lm_head_micro_batch = eval_micro_batch;
    cfg.target_residency = static_cast<uint32_t>(residency);
    cfg.kv_codec = static_cast<uint32_t>(WARP_KV_CODEC_AUTO);
    cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_AUTO);
    cfg.priority = static_cast<uint32_t>(priority);
    return cfg;
}

[[nodiscard]] warp_request_t make_greedy_gen_req(uint64_t req_id, const char* model_id,
                                                 std::span<const int32_t> prompt,
                                                 uint32_t max_new_tokens,
                                                 bool suppress_eos = true) noexcept {
    warp_request_t req{};
    req.struct_size = static_cast<uint32_t>(sizeof(req));
    req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
    req.request_id = req_id;
    req.model_id = model_id;
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    if (suppress_eos) {
        req.logit_biases = kGemmaEosSuppress.data();
        req.logit_bias_count = static_cast<uint32_t>(kGemmaEosSuppress.size());
    }
    req.max_new_tokens = max_new_tokens;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P1);
    req.flags = WARP_REQ_FLAG_NONE;
    req.temperature = 0.0F;
    req.top_k = 0;
    req.top_p = 1.0F;
    req.min_p = 0.0F;
    req.reasoning_effort = static_cast<uint32_t>(WARP_REASONING_EFFORT_NONE);
    return req;
}

[[nodiscard]] std::vector<warp_model_info_t> query_models(warp_engine_t* eng) {
    uint32_t total = 0U;
    EXPECT_EQ(warp_models_query(eng, nullptr, 0U, &total), WARP_OK);
    std::vector<warp_model_info_t> out(total);
    for (auto& info : out) {
        info.struct_size = static_cast<uint32_t>(sizeof(warp_model_info_t));
    }
    if (total > 0U) {
        uint32_t got = 0U;
        EXPECT_EQ(warp_models_query(eng, out.data(), total, &got), WARP_OK);
        EXPECT_EQ(got, total);
    }
    return out;
}

[[nodiscard]] const warp_model_info_t* find_model(const std::vector<warp_model_info_t>& models,
                                                  std::string_view model_id) noexcept {
    for (const auto& m : models) {
        if (std::string_view(m.model_id) == model_id) {
            return &m;
        }
    }
    return nullptr;
}

[[nodiscard]] warp_engine_metrics_t query_metrics(warp_engine_t* eng) {
    warp_engine_metrics_t m{};
    m.struct_size = static_cast<uint32_t>(sizeof(m));
    EXPECT_EQ(warp_engine_metrics(eng, &m), WARP_OK);
    return m;
}

[[nodiscard]] std::vector<int32_t> run_greedy_generate(warp_engine_t* eng, int efd,
                                                       const char* model_id, uint64_t req_id,
                                                       std::span<const int32_t> prompt,
                                                       uint32_t max_new_tokens,
                                                       bool suppress_eos = true) {
    // Sentinel pre-fill with -1 so skipped writes cannot silently pass.
    std::vector<int32_t> tokens(max_new_tokens, -1);
    const warp_request_t req =
        make_greedy_gen_req(req_id, model_id, prompt, max_new_tokens, suppress_eos);
    EXPECT_EQ(warp_submit(eng, &req), WARP_OK);

    uint32_t count = 0U;
    bool finished = false;
    const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
    std::array<warp_event_t, 32U> batch{};

    while (!finished && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        EXPECT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                    static_cast<uint32_t>(batch.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = batch[i];
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
            if (ev.request_id != req_id) {
                continue;
            }
            EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
            if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
                EXPECT_GE(ev.token_id, 0);
                EXPECT_LT(static_cast<uint32_t>(ev.token_id), kGemmaVocabSize);
                if (count < tokens.size()) {
                    tokens[count] = ev.token_id;
                }
                ++count;
            }
            if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                finished = true;
            }
        }
    }
    EXPECT_TRUE(finished) << "req_id=" << req_id << " timed out";
    if (suppress_eos) {
        EXPECT_EQ(count, max_new_tokens);
    } else {
        EXPECT_GT(count, 0U);
        EXPECT_LE(count, max_new_tokens);
    }
    tokens.resize(std::min<size_t>(count, tokens.size()));
    return tokens;
}

constexpr uint32_t kPplxClassifyTokens = 34U;

void prepare_pplx_classify_lease(warp_engine_t* eng, warp_staging_lease_t& out_lease) {
    constexpr std::array<int32_t, kPplxClassifyTokens> kTokens = {
        248045, 9707, 11,   1917,   220,    16,   248061, 300,  400,  500,    600,    700,
        800,    900,  1000, 248062, 248045, 9707, 11,     1917, 220,  17,     248061, 350,
        450,    550,  650,  750,    850,    950,  1050,   1150, 1250, 248062,
    };
    constexpr std::array<int32_t, 3U> kCuSeqlens = {0, 16, 34};
    constexpr std::array<int32_t, 2U> kMarkers = {15, 33};

    const auto tok_off = static_cast<uint32_t>(sizeof(warp_classify_payload_header_t));
    const auto cu_off = tok_off + static_cast<uint32_t>(sizeof(kTokens));
    const auto mrk_off = cu_off + static_cast<uint32_t>(sizeof(kCuSeqlens));
    const uint64_t total_bytes = static_cast<uint64_t>(mrk_off) + sizeof(kMarkers);

    out_lease = {};
    out_lease.struct_size = static_cast<uint32_t>(sizeof(out_lease));
    ASSERT_EQ(warp_staging_acquire(eng, total_bytes, &out_lease), WARP_OK);
    ASSERT_NE(out_lease.data, nullptr);

    warp_classify_payload_header_t hdr{};
    hdr.struct_size = static_cast<uint32_t>(sizeof(hdr));
    hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
    hdr.mode = static_cast<uint32_t>(WARP_CLASSIFY_MODE_SEPARATE);
    hdr.total_tokens = kPplxClassifyTokens;
    hdr.num_questions = static_cast<uint32_t>(kMarkers.size());
    hdr.num_seqs_or_units = 2U;
    hdr.num_segments = 0U;
    hdr.tokens_byte_offset = tok_off;
    hdr.seq_offsets_byte_offset = cu_off;
    hdr.seg_lengths_byte_offset = 0U;
    hdr.markers_byte_offset = mrk_off;

    auto* base = static_cast<std::byte*>(out_lease.data);
    std::memset(base, 0xA5, static_cast<size_t>(total_bytes));
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, kTokens.data(), sizeof(kTokens));
    std::memcpy(base + cu_off, kCuSeqlens.data(), sizeof(kCuSeqlens));
    std::memcpy(base + mrk_off, kMarkers.data(), sizeof(kMarkers));
}

[[nodiscard]] warp_request_t make_pplx_classify_req(uint64_t req_id, const char* model_id,
                                                    uint64_t lease_handle) noexcept {
    warp_request_t req{};
    req.struct_size = static_cast<uint32_t>(sizeof(req));
    req.task_kind = static_cast<uint32_t>(WARP_TASK_CLASSIFY);
    req.request_id = req_id;
    req.model_id = model_id;
    req.prompt_token_count = kPplxClassifyTokens;
    req.staging_lease_handle = lease_handle;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P0_SYSTEM1);
    return req;
}

void run_pplx_classify(warp_engine_t* eng, int efd, const char* model_id, uint64_t req_id,
                       std::vector<float>& out_logits) {
    // Anti-zeroing sentinel pre-fill.
    out_logits.assign(2U * kPplxReadoutClasses, std::numeric_limits<float>::quiet_NaN());

    warp_staging_lease_t lease{};
    ASSERT_NO_FATAL_FAILURE(prepare_pplx_classify_lease(eng, lease));
    const warp_request_t req = make_pplx_classify_req(req_id, model_id, lease.handle);
    ASSERT_EQ(warp_submit(eng, &req), WARP_OK);

    uint32_t seen = 0U;
    bool finished = false;
    const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
    std::array<warp_event_t, 16U> batch{};

    while (!finished && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                    static_cast<uint32_t>(batch.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = batch[i];
            if (ev.request_id == req_id) {
                EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                EXPECT_EQ(ev.event_kind, static_cast<uint8_t>(WARP_EVENT_CLASSIFY));
                EXPECT_EQ(ev.output_slab_kind, static_cast<uint8_t>(WARP_SLAB_CLASSIFY));
                EXPECT_EQ(ev.aux_u32, kPplxReadoutClasses);
                EXPECT_EQ(ev.step_index, seen);
                if (ev.output_slab_data != nullptr && ev.step_index < 2U) {
                    std::memcpy(out_logits.data() + (ev.step_index * kPplxReadoutClasses),
                                ev.output_slab_data, kPplxReadoutClasses * sizeof(float));
                }
                ++seen;
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            }
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
        }
    }
    ASSERT_TRUE(finished);
    ASSERT_EQ(seen, 2U);
    for (const float v : out_logits) {
        ASSERT_TRUE(std::isfinite(v));
    }
}

void drain_until_finished(warp_engine_t* eng, int efd, uint64_t req_id, bool expect_ok_status) {
    bool finished = false;
    const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
    std::array<warp_event_t, 32U> batch{};
    while (!finished && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                    static_cast<uint32_t>(batch.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = batch[i];
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
            if (ev.request_id == req_id) {
                if (expect_ok_status) {
                    EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                }
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            }
        }
    }
    EXPECT_TRUE(finished) << "req_id=" << req_id << " did not drain to FINISHED";
}

// =========================================================================
// 1. Live v0.2 Coexistence & Byte-Exact Reconciliation vs warp_feasibility_c.h
// =========================================================================
TEST(MemoryGovernorGpuTest, LiveV02CoexistenceAndByteExactReconciliation) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path pplx_path = pplx_warp_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(pplx_path)) << "Missing " << pplx_path;

    const warp_prober_result_t& prober = cached_gpu_prober();

    // Pure-CPU feasibility oracle via warp_feasibility_c.h (0 B drift target).
    warp_feasibility_model_spec_t gemma_spec{};
    gemma_spec.struct_size = static_cast<uint32_t>(sizeof(gemma_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(mxfp8_path.c_str(), &gemma_spec), WARP_OK);

    warp_feasibility_model_spec_t pplx_spec{};
    pplx_spec.struct_size = static_cast<uint32_t>(sizeof(pplx_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(pplx_path.c_str(), &pplx_spec), WARP_OK);

    warp_feasibility_budget_t base_feas_budget{};
    base_feas_budget.struct_size = static_cast<uint32_t>(sizeof(base_feas_budget));
    ASSERT_EQ(warp_feasibility_budget_from_prober(&prober, &base_feas_budget), WARP_OK);

    const std::string mxfp8_str = mxfp8_path.string();
    const std::string pplx_str = pplx_path.string();
    const warp_model_config_t gemma_cfg =
        make_model_cfg("gemma4:12b", mxfp8_str.c_str(), 4U, 8192U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    const warp_model_config_t pplx_cfg =
        make_model_cfg("pplx-decider:4b", pplx_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P0_SYSTEM1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 0U, 0U);

    warp_feasibility_t gemma_feas{};
    ASSERT_EQ(warp_feasibility_evaluate(&gemma_spec, &base_feas_budget, &gemma_cfg, &gemma_feas),
              WARP_OK);
    ASSERT_EQ(gemma_feas.feasible, 1U);

    warp_feasibility_budget_t coexist_budget = base_feas_budget;
    coexist_budget.vram_occupied_by_other_models_bytes =
        gemma_feas.vram_weights_bytes + gemma_feas.vram_vision_bytes +
        gemma_feas.vram_kv_budget_bytes + gemma_feas.vram_gdn_bytes +
        gemma_feas.vram_mmu_overhead_bytes;
    coexist_budget.host_pinned_used_bytes =
        gemma_feas.pinned_ram_bytes + gemma_feas.pinned_driver_ram_overhead_bytes;
    coexist_budget.host_ram_used_by_models_bytes =
        coexist_budget.host_pinned_used_bytes + gemma_feas.host_ram_bytes;

    warp_feasibility_t pplx_feas{};
    ASSERT_EQ(warp_feasibility_evaluate(&pplx_spec, &coexist_budget, &pplx_cfg, &pplx_feas),
              WARP_OK);
    ASSERT_EQ(pplx_feas.feasible, 1U);

    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    const warp_engine_metrics_t m_empty = query_metrics(eng);
    const uint64_t expected_cublaslt_ws =
        prober.cublaslt_workspaces_bytes /
        ((prober.green_ctx_enabled != 0U || prober.green_ctx_p0_sms > 0U) ? 2ULL : 1ULL);
    EXPECT_EQ(m_empty.vram_scratch_bytes, prober.va_scratch_bytes);
    EXPECT_EQ(m_empty.vram_cuda_graphs_reserved_bytes, 0ULL);
    EXPECT_EQ(m_empty.vram_cublaslt_reserved_bytes, prober.cublaslt_workspaces_bytes);
    EXPECT_EQ(m_empty.vram_cublaslt_workspace_bytes, expected_cublaslt_ws);
    EXPECT_EQ(m_empty.vram_scratch_bytes + prober.cuda_graphs_pool_bytes +
                  m_empty.vram_cublaslt_reserved_bytes,
              prober.base_runtime_overhead_bytes);
    EXPECT_EQ(m_empty.vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(m_empty.pinned_ram_current_bytes));
    EXPECT_EQ(m_empty.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(m_empty.pinned_ram_current_bytes));
    EXPECT_EQ(m_empty.vram_reservoir_used_bytes, prober.va_scratch_bytes);
    EXPECT_EQ(m_empty.vram_reservoir_free_bytes, 0ULL);

    // Load both models into live coexistence and assert 0 B drift vs warp_feasibility_c.h.
    warp_model_load_result_t gemma_res{};
    gemma_res.struct_size = static_cast<uint32_t>(sizeof(gemma_res));
    ASSERT_EQ(warp_model_load(eng, &gemma_cfg, &gemma_res), WARP_OK);
    EXPECT_EQ(gemma_res.feasible, 1U);
    EXPECT_EQ(gemma_res.vram_weights_bytes, gemma_feas.vram_weights_bytes);
    EXPECT_EQ(gemma_res.vram_kv_budget_bytes, gemma_feas.vram_kv_budget_bytes);
    EXPECT_EQ(gemma_res.pinned_ram_bytes, gemma_feas.pinned_ram_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_weights_bytes, gemma_feas.vram_weights_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_kv_budget_bytes, gemma_feas.vram_kv_budget_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_gdn_bytes, gemma_feas.vram_gdn_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_runtime_overhead_bytes,
              gemma_feas.vram_runtime_overhead_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_mmu_overhead_bytes, gemma_feas.vram_mmu_overhead_bytes);
    EXPECT_EQ(gemma_res.feasibility.pinned_ram_bytes, gemma_feas.pinned_ram_bytes);
    EXPECT_EQ(gemma_res.feasibility.pinned_driver_ram_overhead_bytes,
              gemma_feas.pinned_driver_ram_overhead_bytes);
    EXPECT_EQ(gemma_res.feasibility.vram_total_required_bytes,
              gemma_feas.vram_total_required_bytes);

    warp_model_load_result_t pplx_res{};
    pplx_res.struct_size = static_cast<uint32_t>(sizeof(pplx_res));
    ASSERT_EQ(warp_model_load(eng, &pplx_cfg, &pplx_res), WARP_OK);
    EXPECT_EQ(pplx_res.feasible, 1U);
    EXPECT_EQ(pplx_res.vram_weights_bytes, pplx_feas.vram_weights_bytes);
    EXPECT_EQ(pplx_res.vram_kv_budget_bytes, 0ULL);
    EXPECT_EQ(pplx_res.pinned_ram_bytes, pplx_feas.pinned_ram_bytes);
    EXPECT_EQ(pplx_res.feasibility.vram_weights_bytes, pplx_feas.vram_weights_bytes);
    EXPECT_EQ(pplx_res.feasibility.vram_runtime_overhead_bytes,
              pplx_feas.vram_runtime_overhead_bytes);
    EXPECT_EQ(pplx_res.feasibility.vram_mmu_overhead_bytes, pplx_feas.vram_mmu_overhead_bytes);
    EXPECT_EQ(pplx_res.feasibility.pinned_ram_bytes, pplx_feas.pinned_ram_bytes);
    EXPECT_EQ(pplx_res.feasibility.pinned_driver_ram_overhead_bytes,
              pplx_feas.pinned_driver_ram_overhead_bytes);
    EXPECT_EQ(pplx_res.feasibility.vram_total_required_bytes, pplx_feas.vram_total_required_bytes);

    // Run live traffic on both models to activate KV pages and CUDA Graphs.
    const std::vector<int32_t> gen_toks =
        run_greedy_generate(eng, fx.event_fd, "gemma4:12b", 101ULL, kShortGenPrompt, 8U);
    EXPECT_EQ(gen_toks.size(), 8U);
    std::vector<float> cls_logits;
    run_pplx_classify(eng, fx.event_fd, "pplx-decider:4b", 102ULL, cls_logits);

    // Verify per-arena warp_models_query breakdown and byte-exact warp_engine_metrics.
    const std::vector<warp_model_info_t> models = query_models(eng);
    ASSERT_EQ(models.size(), 2U);
    const warp_model_info_t* g_info = find_model(models, "gemma4:12b");
    const warp_model_info_t* p_info = find_model(models, "pplx-decider:4b");
    ASSERT_NE(g_info, nullptr);
    ASSERT_NE(p_info, nullptr);

    EXPECT_EQ(g_info->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(g_info->vram_weights_bytes, gemma_feas.vram_weights_bytes);
    EXPECT_EQ(g_info->vram_kv_budget_bytes, gemma_feas.vram_kv_budget_bytes);
    EXPECT_GT(g_info->vram_kv_bytes, 0ULL);
    EXPECT_LE(g_info->vram_kv_bytes, g_info->vram_kv_budget_bytes);
    EXPECT_EQ(g_info->vram_gdn_bytes, 0ULL);
    EXPECT_GT(g_info->vram_graphs_bytes, 0ULL);
    EXPECT_EQ(g_info->pinned_ram_bytes, gemma_feas.pinned_ram_bytes);
    EXPECT_EQ(g_info->vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(g_info->pinned_ram_bytes));
    EXPECT_EQ(g_info->pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(g_info->pinned_ram_bytes));
    EXPECT_EQ(g_info->kv_codec, static_cast<uint32_t>(WARP_KV_CODEC_BF16));
    EXPECT_EQ(g_info->speculative, gemma_res.speculative);
    EXPECT_EQ(g_info->speculative, static_cast<uint32_t>(gemma_spec.vram_drafter_bytes > 0ULL
                                                             ? WARP_SPECULATIVE_ENABLED
                                                             : WARP_SPECULATIVE_DISABLED));
    EXPECT_EQ(g_info->priority, static_cast<uint32_t>(WARP_MODEL_PRIORITY_P1));

    EXPECT_EQ(p_info->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(p_info->vram_weights_bytes, pplx_feas.vram_weights_bytes);
    EXPECT_EQ(p_info->vram_kv_budget_bytes, 0ULL);
    EXPECT_EQ(p_info->vram_kv_bytes, 0ULL);
    EXPECT_EQ(p_info->pinned_ram_bytes, pplx_feas.pinned_ram_bytes);
    EXPECT_EQ(p_info->vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(p_info->pinned_ram_bytes));
    EXPECT_EQ(p_info->pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(p_info->pinned_ram_bytes));
    EXPECT_EQ(p_info->priority, static_cast<uint32_t>(WARP_MODEL_PRIORITY_P0_SYSTEM1));

    const warp_engine_metrics_t m_live = query_metrics(eng);
    EXPECT_EQ(m_live.vram_scratch_bytes, prober.va_scratch_bytes);
    EXPECT_EQ(m_live.vram_cublaslt_reserved_bytes, prober.cublaslt_workspaces_bytes);
    EXPECT_EQ(m_live.vram_cublaslt_workspace_bytes, m_empty.vram_cublaslt_workspace_bytes);
    EXPECT_EQ(m_live.vram_cuda_graphs_reserved_bytes,
              g_info->vram_graphs_bytes + p_info->vram_graphs_bytes);
    EXPECT_LE(m_live.vram_cuda_graphs_reserved_bytes, prober.cuda_graphs_pool_bytes);
    EXPECT_EQ(m_live.vram_weights_bytes, g_info->vram_weights_bytes + p_info->vram_weights_bytes);
    EXPECT_EQ(m_live.vram_kv_bytes, g_info->vram_kv_bytes + p_info->vram_kv_bytes);
    EXPECT_EQ(m_live.vram_reservoir_used_bytes,
              m_live.vram_scratch_bytes + m_live.vram_weights_bytes + g_info->vram_vision_bytes +
                  m_live.vram_kv_bytes);
    EXPECT_EQ(m_live.pinned_ram_current_bytes, m_empty.pinned_ram_current_bytes +
                                                   g_info->pinned_ram_bytes +
                                                   p_info->pinned_ram_bytes);
    EXPECT_EQ(m_live.vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(m_live.pinned_ram_current_bytes));
    // HostPinnedBudgetTracker sums ceil(mapped_i / 36) per HostPinnedBlock (7 live blocks across
    // staging + 2 models), so the sum lies in [ceil(total / 36), ceil(total / 36) + 6].
    const uint64_t expected_driver_ram_floor =
        pinned_driver_ram_overhead_bytes(m_live.pinned_ram_current_bytes);
    EXPECT_GE(m_live.pinned_driver_ram_overhead_bytes, expected_driver_ram_floor);
    EXPECT_LE(m_live.pinned_driver_ram_overhead_bytes, expected_driver_ram_floor + 6ULL);
    EXPECT_EQ(m_live.host_mlocked_current_bytes, 0ULL);
    EXPECT_EQ(m_live.host_parked_current_bytes, 0ULL);

    // Verify host_mlocked_current_bytes vs host_parked_current_bytes vs /proc/self/status VmLck,
    // LIFO physical handle retention (used + free conservation), and 0 B MMU / pinned/36 tax for
    // unregistered HostMlocked parking.
    const uint64_t total_res_live =
        m_live.vram_reservoir_used_bytes + m_live.vram_reservoir_free_bytes;
    const uint64_t vmlck_before_park = read_proc_status_vmlck();
    ASSERT_EQ(warp_model_set_residency(eng, "pplx-decider:4b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    const uint64_t vmlck_parked = read_proc_status_vmlck();
    const std::vector<warp_model_info_t> models_parked = query_models(eng);
    const warp_model_info_t* p_parked = find_model(models_parked, "pplx-decider:4b");
    ASSERT_NE(p_parked, nullptr);
    const warp_engine_metrics_t m_parked = query_metrics(eng);
    const uint64_t expected_mlock =
        (p_parked->is_mlocked != 0U) ? pplx_feas.vram_weights_bytes : 0ULL;
    EXPECT_EQ(p_parked->vram_weights_bytes, 0ULL);
    EXPECT_EQ(p_parked->vram_graphs_bytes, 0ULL);
    EXPECT_EQ(p_parked->host_parked_bytes, pplx_feas.vram_weights_bytes);
    EXPECT_EQ(p_parked->host_mlocked_bytes, expected_mlock);
    EXPECT_EQ(m_parked.vram_cuda_graphs_reserved_bytes, g_info->vram_graphs_bytes);
    EXPECT_EQ(m_parked.host_parked_current_bytes, pplx_feas.vram_weights_bytes);
    EXPECT_EQ(m_parked.host_mlocked_current_bytes, expected_mlock);
    EXPECT_EQ(vmlck_parked, vmlck_before_park + expected_mlock);
    EXPECT_EQ(m_parked.pinned_ram_current_bytes, m_live.pinned_ram_current_bytes);
    EXPECT_EQ(m_parked.vram_mmu_overhead_bytes, m_live.vram_mmu_overhead_bytes);
    EXPECT_EQ(m_parked.pinned_driver_ram_overhead_bytes, m_live.pinned_driver_ram_overhead_bytes);
    EXPECT_EQ(m_parked.vram_reservoir_used_bytes,
              m_parked.vram_scratch_bytes + g_info->vram_weights_bytes + g_info->vram_vision_bytes +
                  m_parked.vram_kv_bytes);
    EXPECT_EQ(m_parked.vram_reservoir_free_bytes,
              m_live.vram_reservoir_free_bytes + pplx_feas.vram_weights_bytes);
    EXPECT_EQ(m_parked.vram_reservoir_used_bytes + m_parked.vram_reservoir_free_bytes,
              total_res_live);

    ASSERT_EQ(warp_model_set_residency(eng, "pplx-decider:4b", WARP_RESIDENCY_VRAM_ACTIVE),
              WARP_OK);
    const warp_engine_metrics_t m_restored = query_metrics(eng);
    EXPECT_EQ(m_restored.host_parked_current_bytes, 0ULL);
    EXPECT_EQ(m_restored.host_mlocked_current_bytes, 0ULL);
    EXPECT_EQ(read_proc_status_vmlck(), vmlck_before_park);
    EXPECT_EQ(m_restored.pinned_ram_current_bytes, m_live.pinned_ram_current_bytes);
    EXPECT_EQ(m_restored.vram_mmu_overhead_bytes, m_live.vram_mmu_overhead_bytes);
    EXPECT_EQ(m_restored.pinned_driver_ram_overhead_bytes, m_live.pinned_driver_ram_overhead_bytes);
    EXPECT_EQ(m_restored.vram_reservoir_used_bytes, m_live.vram_reservoir_used_bytes);
    EXPECT_EQ(m_restored.vram_reservoir_free_bytes, m_live.vram_reservoir_free_bytes);
    EXPECT_EQ(m_restored.vram_reservoir_used_bytes + m_restored.vram_reservoir_free_bytes,
              total_res_live);
}

// =========================================================================
// 2. Multi-Arena Park/Unpark (1-Arena MXFP8 & 2-Arena Tied-BF16) + Bit-Exact Decode
// =========================================================================
TEST(MemoryGovernorGpuTest, MultiArenaParkUnparkAndBitExactDecode) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path bf16_path = gemma_tied_bf16_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(bf16_path)) << "Missing " << bf16_path;

    const warp_prober_result_t& prober = cached_gpu_prober();
    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();
    EXPECT_EQ(query_metrics(eng).vram_reservoir_free_bytes, 0ULL);

    struct VariantCase {
        const char* model_id;
        std::filesystem::path path;
        uint32_t expected_mxfp8;
        uint64_t expected_base_weights_bytes;
        uint64_t expected_mtp_weights_bytes;
    };
    const std::array<VariantCase, 2U> variants = {{
        {"gemma4-1arena-mxfp8", mxfp8_path, 1U, 7172259840ULL, 7537164288ULL},
        {"gemma4-2arena-bf16", bf16_path, 0U, 8147435520ULL, 8147435520ULL},
    }};

    uint64_t next_req_id = 200ULL;
    for (const VariantCase& tc : variants) {
        SCOPED_TRACE(tc.model_id);
        const warp_engine_metrics_t m_before = query_metrics(eng);
        ASSERT_EQ(m_before.vram_weights_bytes, 0ULL);
        ASSERT_EQ(m_before.vram_kv_bytes, 0ULL);
        ASSERT_EQ(m_before.vram_cuda_graphs_reserved_bytes, 0ULL);

        const std::string path_str = tc.path.string();
        const warp_model_config_t cfg =
            make_model_cfg(tc.model_id, path_str.c_str(), 2U, 4096U, WARP_MODEL_FLAG_NONE,
                           WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
        warp_model_load_result_t lres{};
        lres.struct_size = static_cast<uint32_t>(sizeof(lres));
        ASSERT_EQ(warp_model_load(eng, &cfg, &lres), WARP_OK);
        const uint64_t expected_weights_bytes =
            (lres.speculative == static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED))
                ? tc.expected_mtp_weights_bytes
                : tc.expected_base_weights_bytes;
        EXPECT_EQ(lres.vram_weights_bytes, expected_weights_bytes);

        const std::vector<warp_model_info_t> active_models = query_models(eng);
        const warp_model_info_t* info = find_model(active_models, tc.model_id);
        ASSERT_NE(info, nullptr);
        EXPECT_EQ(info->uses_mxfp8_lm_head, tc.expected_mxfp8);
        EXPECT_EQ(info->vram_weights_bytes, expected_weights_bytes);

        // Baseline greedy decode activates both KV cache and CUDA Graph pool.
        const std::vector<int32_t> tokens_before =
            run_greedy_generate(eng, fx.event_fd, tc.model_id, next_req_id++, kShortGenPrompt, 8U);
        ASSERT_EQ(tokens_before.size(), 8U);

        const warp_engine_metrics_t m_active = query_metrics(eng);
        const uint64_t res_total_active =
            m_active.vram_reservoir_used_bytes + m_active.vram_reservoir_free_bytes;
        EXPECT_GT(m_active.vram_kv_bytes, 0ULL);
        EXPECT_GT(m_active.vram_cuda_graphs_reserved_bytes, 0ULL);

        // Park -> verify 0 leaked reservoir/KV/graph pages, exact VmLck delta, LIFO retention,
        // and 0 B MMU / pinned/36 tax for unregistered HostMlocked.
        const uint64_t vmlck_before_park = read_proc_status_vmlck();
        ASSERT_EQ(warp_model_set_residency(eng, tc.model_id, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
        const uint64_t vmlck_parked = read_proc_status_vmlck();

        const std::vector<warp_model_info_t> parked_models = query_models(eng);
        const warp_model_info_t* pinfo = find_model(parked_models, tc.model_id);
        ASSERT_NE(pinfo, nullptr);
        const warp_engine_metrics_t m_parked = query_metrics(eng);

        const uint64_t expected_parked_bytes =
            tc.expected_base_weights_bytes + lres.vram_vision_bytes;
        const uint64_t expected_mlock = (pinfo->is_mlocked != 0U) ? expected_parked_bytes : 0ULL;
        EXPECT_EQ(pinfo->residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
        EXPECT_EQ(pinfo->vram_weights_bytes, 0ULL);
        EXPECT_EQ(pinfo->vram_kv_bytes, 0ULL);
        EXPECT_EQ(pinfo->vram_kv_budget_bytes, 0ULL);
        EXPECT_EQ(pinfo->vram_graphs_bytes, 0ULL);
        EXPECT_EQ(pinfo->host_parked_bytes, expected_parked_bytes);
        EXPECT_EQ(pinfo->host_mlocked_bytes, expected_mlock);

        EXPECT_EQ(m_parked.vram_weights_bytes, 0ULL);
        EXPECT_EQ(m_parked.vram_kv_bytes, 0ULL);
        EXPECT_EQ(m_parked.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(m_parked.kv_global_live_blocks, 0ULL);
        EXPECT_EQ(m_parked.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_parked.vram_reservoir_used_bytes, m_before.vram_reservoir_used_bytes);
        EXPECT_EQ(m_parked.vram_reservoir_free_bytes,
                  m_active.vram_reservoir_free_bytes + expected_weights_bytes +
                      lres.vram_vision_bytes + m_active.vram_kv_bytes);
        EXPECT_EQ(m_parked.vram_reservoir_used_bytes + m_parked.vram_reservoir_free_bytes,
                  res_total_active);
        EXPECT_EQ(m_parked.pinned_ram_current_bytes, m_active.pinned_ram_current_bytes);
        EXPECT_EQ(m_parked.vram_mmu_overhead_bytes, m_active.vram_mmu_overhead_bytes);
        EXPECT_EQ(m_parked.pinned_driver_ram_overhead_bytes,
                  m_active.pinned_driver_ram_overhead_bytes);
        EXPECT_EQ(m_parked.host_parked_current_bytes, expected_parked_bytes);
        EXPECT_EQ(m_parked.host_mlocked_current_bytes, expected_mlock);
        EXPECT_EQ(vmlck_parked, vmlck_before_park + expected_mlock);

        // Unpark -> verify exact reconciliation back to 0 parked/mlocked and bit-exact decode.
        ASSERT_EQ(warp_model_set_residency(eng, tc.model_id, WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
        const warp_engine_metrics_t m_unparked = query_metrics(eng);
        EXPECT_EQ(m_unparked.host_parked_current_bytes, 0ULL);
        EXPECT_EQ(m_unparked.host_mlocked_current_bytes, 0ULL);
        EXPECT_EQ(read_proc_status_vmlck(), vmlck_before_park);
        EXPECT_EQ(m_unparked.pinned_ram_current_bytes, m_active.pinned_ram_current_bytes);
        EXPECT_EQ(m_unparked.vram_mmu_overhead_bytes, m_active.vram_mmu_overhead_bytes);
        EXPECT_EQ(m_unparked.pinned_driver_ram_overhead_bytes,
                  m_active.pinned_driver_ram_overhead_bytes);
        EXPECT_EQ(m_unparked.vram_weights_bytes, expected_weights_bytes);
        EXPECT_EQ(m_unparked.vram_kv_bytes, 0ULL);
        EXPECT_EQ(m_unparked.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_unparked.vram_reservoir_used_bytes, m_before.vram_reservoir_used_bytes +
                                                            expected_weights_bytes +
                                                            lres.vram_vision_bytes);
        EXPECT_EQ(m_unparked.vram_reservoir_free_bytes, m_parked.vram_reservoir_free_bytes -
                                                            expected_weights_bytes -
                                                            lres.vram_vision_bytes);
        EXPECT_EQ(m_unparked.vram_reservoir_used_bytes + m_unparked.vram_reservoir_free_bytes,
                  res_total_active);

        const std::vector<int32_t> tokens_after =
            run_greedy_generate(eng, fx.event_fd, tc.model_id, next_req_id++, kShortGenPrompt, 8U);
        EXPECT_EQ(tokens_after, tokens_before);
        const warp_engine_metrics_t m_after_decode = query_metrics(eng);
        EXPECT_GT(m_after_decode.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_after_decode.vram_reservoir_used_bytes +
                      m_after_decode.vram_reservoir_free_bytes,
                  res_total_active);

        // Unload cleanly before testing the next variant.
        ASSERT_EQ(warp_model_set_residency(eng, tc.model_id, WARP_RESIDENCY_UNLOADED), WARP_OK);
        const warp_engine_metrics_t m_unloaded = query_metrics(eng);
        EXPECT_EQ(m_unloaded.vram_reservoir_used_bytes, m_before.vram_reservoir_used_bytes);
        EXPECT_EQ(m_unloaded.vram_reservoir_used_bytes + m_unloaded.vram_reservoir_free_bytes,
                  res_total_active);
        EXPECT_EQ(m_unloaded.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_unloaded.vram_weights_bytes, 0ULL);
        EXPECT_EQ(m_unloaded.vram_kv_bytes, 0ULL);
        EXPECT_EQ(m_unloaded.host_parked_current_bytes, 0ULL);
        EXPECT_EQ(m_unloaded.host_mlocked_current_bytes, 0ULL);
    }
}

// =========================================================================
// 3. Capacity Pressure Parking (P1 Parks Idle P0-System1) & On-Demand Auto-Reactivation
// =========================================================================
TEST(MemoryGovernorGpuTest, CapacityPressureParkingP1ParksIdleP0System1AndAutoReactivate) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path pplx_path = pplx_warp_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(pplx_path)) << "Missing " << pplx_path;

    // Cap arena budget to 12.5 GiB (16 GB-class ceiling) so capacity parking executes
    // deterministically on any 16-96 GB Blackwell GPU without silent skips.
    const warp_prober_result_t tight_prober =
        make_tight_arena_prober(cached_gpu_prober(), (12ULL * kGiB) + (512ULL * kMiB));
    LiveEngineFixture fx = create_live_engine(tight_prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    const std::string mxfp8_str = mxfp8_path.string();
    const std::string pplx_str = pplx_path.string();

    // 1) Load P0-System1 pplx-decider:4b and capture bit-exact baseline logits.
    const warp_model_config_t pplx_cfg =
        make_model_cfg("pplx-decider:4b", pplx_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P0_SYSTEM1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 0U, 0U);
    ASSERT_EQ(warp_model_load(eng, &pplx_cfg, nullptr), WARP_OK);

    std::vector<float> baseline_logits;
    run_pplx_classify(eng, fx.event_fd, "pplx-decider:4b", 300ULL, baseline_logits);

    // 2) Dynamically pick the highest co-resident context for P1 gemma4_primary (models_to_park==0)
    //    leaving >= 64 MiB headroom (for challenger MMU) and strictly < 2.408 GiB free.
    constexpr std::array<uint32_t, 7U> kCandidateCtxs = {
        65536U, 49152U, 32768U, 24576U, 16384U, 8192U, 4096U,
    };
    uint32_t selected_ctx = 0U;
    for (const uint32_t ctx : kCandidateCtxs) {
        const warp_model_config_t dry_g =
            make_model_cfg("gemma4_primary", mxfp8_str.c_str(), 4U, ctx, WARP_MODEL_FLAG_DRY_RUN,
                           WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
        warp_model_load_result_t dry_res{};
        dry_res.struct_size = static_cast<uint32_t>(sizeof(dry_res));
        if (warp_model_load(eng, &dry_g, &dry_res) == WARP_OK && dry_res.feasible == 1U &&
            dry_res.feasibility.models_to_park_count == 0U &&
            dry_res.feasibility.vram_available_bytes >=
                dry_res.feasibility.vram_total_required_bytes + (64ULL * kMiB)) {
            selected_ctx = ctx;
            break;
        }
    }
    ASSERT_GT(selected_ctx, 0U) << "Could not find a co-resident Gemma 4 context on this GPU";

    const warp_model_config_t gemma_primary_cfg =
        make_model_cfg("gemma4_primary", mxfp8_str.c_str(), 4U, selected_ctx, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    ASSERT_EQ(warp_model_load(eng, &gemma_primary_cfg, nullptr), WARP_OK);

    // Confirm both models are co-resident in VRAM_ACTIVE.
    {
        const std::vector<warp_model_info_t> cur = query_models(eng);
        ASSERT_EQ(cur.size(), 2U);
        ASSERT_EQ(find_model(cur, "gemma4_primary")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        ASSERT_EQ(find_model(cur, "pplx-decider:4b")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    }

    // 3) Keep gemma4_primary actively busy (in_flight == 1) while pplx-decider:4b is idle, and
    //    load a 3rd P1 model exceeding free VRAM -> MemoryGovernor MUST automatically park idle
    //    P0-System1 (pplx-decider:4b) to RAM_PARKED instead of failing!
    const warp_request_t busy_req =
        make_greedy_gen_req(301ULL, "gemma4_primary", kShortGenPrompt, 32U, true);
    ASSERT_EQ(warp_submit(eng, &busy_req), WARP_OK);

    const warp_model_config_t third_p1_cfg =
        make_model_cfg("pplx_p1_challenger", pplx_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 0U, 0U);
    warp_model_load_result_t third_res{};
    third_res.struct_size = static_cast<uint32_t>(sizeof(third_res));
    ASSERT_EQ(warp_model_load(eng, &third_p1_cfg, &third_res), WARP_OK);
    EXPECT_EQ(third_res.feasible, 1U);
    EXPECT_EQ(third_res.feasibility.models_to_park_count, 1U);
    EXPECT_EQ(third_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

    // Verify pplx-decider:4b was automatically parked to RAM_PARKED while gemma4_primary stayed
    // VRAM_ACTIVE and completed its in-flight decode cleanly.
    {
        const std::vector<warp_model_info_t> after_third = query_models(eng);
        ASSERT_EQ(after_third.size(), 3U);
        const warp_model_info_t* g_prim = find_model(after_third, "gemma4_primary");
        const warp_model_info_t* p_sys1 = find_model(after_third, "pplx-decider:4b");
        const warp_model_info_t* p_chal = find_model(after_third, "pplx_p1_challenger");
        ASSERT_NE(g_prim, nullptr);
        ASSERT_NE(p_sys1, nullptr);
        ASSERT_NE(p_chal, nullptr);
        EXPECT_EQ(g_prim->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(p_chal->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(p_sys1->residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
        EXPECT_EQ(p_sys1->vram_weights_bytes, 0ULL);
        EXPECT_GT(p_sys1->host_parked_bytes, 0ULL);
    }

    drain_until_finished(eng, fx.event_fd, 301ULL, /*expect_ok_status=*/true);

    // Refresh gemma4_primary's last_active_ns so pplx_p1_challenger is strictly the LRU P1 victim.
    (void)run_greedy_generate(eng, fx.event_fd, "gemma4_primary", 304ULL, kShortGenPrompt, 2U);

    // 4) Submit classify directly to RAM_PARKED pplx-decider:4b -> automatic on-demand
    //    reactivation (RAM_PARKED -> VRAM_ACTIVE) parks LRU P1 victim pplx_p1_challenger and
    //    returns bit-exact valid logits!
    std::vector<float> reactivated_logits;
    run_pplx_classify(eng, fx.event_fd, "pplx-decider:4b", 302ULL, reactivated_logits);
    ASSERT_EQ(reactivated_logits.size(), baseline_logits.size());
    EXPECT_EQ(std::memcmp(reactivated_logits.data(), baseline_logits.data(),
                          baseline_logits.size() * sizeof(float)),
              0);

    {
        const std::vector<warp_model_info_t> after_react = query_models(eng);
        const warp_model_info_t* g_prim = find_model(after_react, "gemma4_primary");
        const warp_model_info_t* p_sys1 = find_model(after_react, "pplx-decider:4b");
        const warp_model_info_t* p_chal = find_model(after_react, "pplx_p1_challenger");
        ASSERT_NE(g_prim, nullptr);
        ASSERT_NE(p_sys1, nullptr);
        ASSERT_NE(p_chal, nullptr);
        EXPECT_EQ(g_prim->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(p_sys1->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_GT(p_sys1->vram_weights_bytes, 0ULL);
        EXPECT_EQ(p_sys1->host_parked_bytes, 0ULL);
        EXPECT_EQ(p_chal->residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
        EXPECT_EQ(p_chal->vram_weights_bytes, 0ULL);
        EXPECT_GT(p_chal->host_parked_bytes, 0ULL);
    }

    // 5) Exercise a P1 Gemma 4 alias load ("gemma4_alias") over gemma4:12b-it-qat-mxfp8.warp
    //    whose footprint exceeds remaining VRAM -> automatically parks idle P0-System1, then
    //    verify negative refusal while sole VRAM resident is busy, followed by auto-reactivation.
    ASSERT_EQ(warp_model_set_residency(eng, "pplx_p1_challenger", WARP_RESIDENCY_UNLOADED),
              WARP_OK);
    ASSERT_EQ(warp_model_set_residency(eng, "gemma4_primary", WARP_RESIDENCY_UNLOADED), WARP_OK);

    uint32_t alias_park_ctx = 0U;
    for (const uint32_t ctx : {131072U, 98304U, 65536U, 49152U, 32768U, 24576U, 16384U}) {
        const warp_model_config_t dry_alias =
            make_model_cfg("gemma4_alias", mxfp8_str.c_str(), 4U, ctx, WARP_MODEL_FLAG_DRY_RUN,
                           WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
        warp_model_load_result_t dry_res{};
        dry_res.struct_size = static_cast<uint32_t>(sizeof(dry_res));
        if (warp_model_load(eng, &dry_alias, &dry_res) == WARP_OK && dry_res.feasible == 1U &&
            dry_res.feasibility.models_to_park_count >= 1U) {
            alias_park_ctx = ctx;
            break;
        }
    }
    ASSERT_GT(alias_park_ctx, 0U) << "Failed to find a Gemma 4 alias context that parks pplx";

    const warp_model_config_t alias_cfg =
        make_model_cfg("gemma4_alias", mxfp8_str.c_str(), 4U, alias_park_ctx, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    ASSERT_EQ(warp_model_load(eng, &alias_cfg, nullptr), WARP_OK);
    {
        const std::vector<warp_model_info_t> after_alias = query_models(eng);
        EXPECT_EQ(find_model(after_alias, "gemma4_alias")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(find_model(after_alias, "pplx-decider:4b")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    }

    // Negative control: while ALL VRAM-resident models (sole gemma4_alias) have in_flight > 0,
    // submitting directly to RAM_PARKED pplx-decider:4b MUST return WARP_REFUSED_CAPACITY and
    // retain caller staging lease ownership without parking gemma4_alias.
    {
        const warp_request_t alias_busy =
            make_greedy_gen_req(305ULL, "gemma4_alias", kShortGenPrompt, 32U, true);
        ASSERT_EQ(warp_submit(eng, &alias_busy), WARP_OK);

        warp_staging_lease_t denied_lease{};
        ASSERT_NO_FATAL_FAILURE(prepare_pplx_classify_lease(eng, denied_lease));
        const warp_request_t denied_req =
            make_pplx_classify_req(306ULL, "pplx-decider:4b", denied_lease.handle);
        const uint64_t refused_before = query_metrics(eng).refused_capacity_total;
        EXPECT_EQ(warp_submit(eng, &denied_req), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(query_metrics(eng).refused_capacity_total, refused_before + 1ULL);
        EXPECT_EQ(warp_staging_release(eng, denied_lease.handle), WARP_OK);

        const std::vector<warp_model_info_t> after_denied = query_models(eng);
        EXPECT_EQ(find_model(after_denied, "gemma4_alias")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(find_model(after_denied, "pplx-decider:4b")->residency,
                  static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));

        ASSERT_EQ(warp_cancel(eng, 305ULL), WARP_OK);
        drain_until_finished(eng, fx.event_fd, 305ULL, /*expect_ok_status=*/false);
    }

    std::vector<float> react_logits_2;
    run_pplx_classify(eng, fx.event_fd, "pplx-decider:4b", 303ULL, react_logits_2);
    EXPECT_EQ(std::memcmp(react_logits_2.data(), baseline_logits.data(),
                          baseline_logits.size() * sizeof(float)),
              0);
    const std::vector<warp_model_info_t> after_react2 = query_models(eng);
    EXPECT_EQ(find_model(after_react2, "pplx-decider:4b")->residency,
              static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(find_model(after_react2, "gemma4_alias")->residency,
              static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
}

// =========================================================================
// 4. Side-Effect-Free Over-Budget Dry Run
// =========================================================================
TEST(MemoryGovernorGpuTest, SideEffectFreeOverBudgetDryRun) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path bf16_path = gemma_tied_bf16_path();
    const std::filesystem::path pplx_path = pplx_warp_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(bf16_path)) << "Missing " << bf16_path;
    ASSERT_TRUE(file_readable(pplx_path)) << "Missing " << pplx_path;

    const warp_prober_result_t& prober = cached_gpu_prober();
    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    const std::string mxfp8_str = mxfp8_path.string();
    const std::string bf16_str = bf16_path.string();
    const std::string pplx_str = pplx_path.string();

    const warp_model_config_t gemma_cfg =
        make_model_cfg("gemma4:12b", mxfp8_str.c_str(), 4U, 8192U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    const warp_model_config_t pplx_cfg =
        make_model_cfg("pplx-decider:4b", pplx_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P0_SYSTEM1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 0U, 0U);
    ASSERT_EQ(warp_model_load(eng, &gemma_cfg, nullptr), WARP_OK);
    ASSERT_EQ(warp_model_load(eng, &pplx_cfg, nullptr), WARP_OK);

    // Run one request so KV cache and graphs are populated before snapshot.
    (void)run_greedy_generate(eng, fx.event_fd, "gemma4:12b", 400ULL, kShortGenPrompt, 6U);

    size_t free_before = 0U;
    size_t total_before = 0U;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total_before), cudaSuccess);
    const std::vector<warp_model_info_t> models_before = query_models(eng);
    const warp_engine_metrics_t metrics_before = query_metrics(eng);
    const OverbudgetVramShape ov = pick_overbudget_vram_shape(prober.vram_usable_bytes);

    // A) Over-budget in-place dry_run on loaded model (sized dynamically for 16-96 GB GPUs).
    {
        const warp_model_config_t dry_cfg = make_model_cfg(
            "gemma4:12b", nullptr, ov.max_batch, ov.max_context_tokens, WARP_MODEL_FLAG_DRY_RUN,
            WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_AUTO, ov.max_chunk_tokens, 16U);
        warp_model_load_result_t res{};
        res.struct_size = static_cast<uint32_t>(sizeof(res));
        const warp_status_t st = warp_model_load(eng, &dry_cfg, &res);
        EXPECT_TRUE(st == WARP_REFUSED_CAPACITY || st == WARP_ERR_OUT_OF_MEMORY)
            << "status=" << warp_status_message(st);
        EXPECT_EQ(res.feasible, 0U);
        EXPECT_EQ(res.feasibility.feasible, 0U);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
        EXPECT_GT(res.feasibility.vram_weights_bytes, 0ULL);
        EXPECT_GT(res.feasibility.vram_kv_budget_bytes, 0ULL);
        EXPECT_GT(res.feasibility.vram_deficit_bytes, 0ULL);
        EXPECT_GT(res.feasibility.max_achievable_context_tokens, 0U);
        EXPECT_LT(res.feasibility.max_achievable_context_tokens, ov.max_context_tokens);
    }

    // B) Over-budget 3rd model dry_run (tied-BF16 sized dynamically for 16-96 GB GPUs).
    {
        const warp_model_config_t dry_3rd =
            make_model_cfg("overbudget_3rd", bf16_str.c_str(), ov.max_batch, ov.max_context_tokens,
                           WARP_MODEL_FLAG_DRY_RUN, WARP_MODEL_PRIORITY_P1,
                           WARP_TARGET_RESIDENCY_VRAM_ACTIVE, ov.max_chunk_tokens, 16U);
        warp_model_load_result_t res{};
        res.struct_size = static_cast<uint32_t>(sizeof(res));
        const warp_status_t st = warp_model_load(eng, &dry_3rd, &res);
        EXPECT_TRUE(st == WARP_REFUSED_CAPACITY || st == WARP_ERR_OUT_OF_MEMORY)
            << "status=" << warp_status_message(st);
        EXPECT_EQ(res.feasible, 0U);
        EXPECT_EQ(res.feasibility.feasible, 0U);
        EXPECT_EQ(res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
        EXPECT_EQ(res.feasibility.vram_weights_bytes, 8147435520ULL);
        EXPECT_GT(res.feasibility.vram_total_required_bytes, res.feasibility.vram_available_bytes);
        EXPECT_GT(res.feasibility.vram_deficit_bytes, 0ULL);
    }

    size_t free_after = 0U;
    size_t total_after = 0U;
    ASSERT_EQ(cudaMemGetInfo(&free_after, &total_after), cudaSuccess);
    const std::vector<warp_model_info_t> models_after = query_models(eng);
    const warp_engine_metrics_t metrics_after = query_metrics(eng);

    EXPECT_EQ(free_after, free_before);
    EXPECT_EQ(total_after, total_before);
    ASSERT_EQ(models_after.size(), models_before.size());
    EXPECT_EQ(std::memcmp(models_after.data(), models_before.data(),
                          models_before.size() * sizeof(warp_model_info_t)),
              0);
    EXPECT_EQ(std::memcmp(&metrics_after, &metrics_before, sizeof(warp_engine_metrics_t)), 0);
}

// =========================================================================
// 5. Hot Reconfiguration Under Concurrent Load & Atomic OOM/Mid-Reconfig Rollback
// =========================================================================
TEST(MemoryGovernorGpuTest, HotReconfigurationUnderConcurrentLoadAndOomRollback) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path pplx_path = pplx_warp_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(pplx_path)) << "Missing " << pplx_path;

    const warp_prober_result_t& prober = cached_gpu_prober();
    const std::string mxfp8_str = mxfp8_path.string();
    const std::string pplx_str = pplx_path.string();

    {
        LiveEngineFixture fx = create_live_engine(prober);
        ASSERT_NE(fx.engine, nullptr);
        warp_engine_t* eng = fx.engine.get();

        const warp_engine_metrics_t m_empty = query_metrics(eng);
        const warp_model_config_t init_cfg =
            make_model_cfg("gemma4-reconfig", mxfp8_str.c_str(), 4U, 8192U, WARP_MODEL_FLAG_NONE,
                           WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
        ASSERT_EQ(warp_model_load(eng, &init_cfg, nullptr), WARP_OK);

        // Baseline bit-exact greedy decode before hot reconfigurations.
        constexpr uint32_t kReconfigTokens = 6U;
        const std::vector<int32_t> ref_tokens = run_greedy_generate(
            eng, fx.event_fd, "gemma4-reconfig", 500ULL, kShortGenPrompt, kReconfigTokens);
        ASSERT_EQ(ref_tokens.size(), kReconfigTokens);

        // Background thread continuously submits & drains greedy decode requests during reconfig.
        std::atomic<bool> stop_traffic{false};
        std::atomic<uint64_t> completed_reqs{0ULL};
        std::atomic<uint64_t> busy_rejects{0ULL};
        std::atomic<uint32_t> traffic_errors{0U};

        std::thread traffic_thread([&]() {
            uint64_t req_id = 600ULL;
            std::array<warp_event_t, 32U> batch{};
            while (!stop_traffic.load(std::memory_order_acquire)) {
                const uint64_t cur_id = req_id++;
                const warp_request_t req = make_greedy_gen_req(
                    cur_id, "gemma4-reconfig", kShortGenPrompt, kReconfigTokens, true);
                const warp_status_t st = warp_submit(eng, &req);
                if (st == WARP_ERR_BUSY) {
                    busy_rejects.fetch_add(1ULL, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    continue;
                }
                if (st != WARP_OK) {
                    traffic_errors.fetch_add(1U, std::memory_order_relaxed);
                    return;
                }

                std::vector<int32_t> got_toks;
                got_toks.reserve(kReconfigTokens);
                bool finished = false;
                const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
                while (!finished && monotonic_ms() < deadline) {
                    uint32_t got = 0U;
                    if (warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                          static_cast<uint32_t>(batch.size()), &got) != WARP_OK) {
                        traffic_errors.fetch_add(1U, std::memory_order_relaxed);
                        return;
                    }
                    if (got == 0U) {
                        (void)poll_event_fd(fx.event_fd, 50);
                        continue;
                    }
                    for (uint32_t i = 0U; i < got; ++i) {
                        const warp_event_t& ev = batch[i];
                        if (ev.output_slab_handle != 0ULL &&
                            warp_output_release(eng, ev.output_slab_handle) != WARP_OK) {
                            traffic_errors.fetch_add(1U, std::memory_order_relaxed);
                        }
                        if (ev.request_id != cur_id) {
                            continue;
                        }
                        if (ev.status != static_cast<uint32_t>(WARP_OK)) {
                            traffic_errors.fetch_add(1U, std::memory_order_relaxed);
                        }
                        if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
                            got_toks.push_back(ev.token_id);
                        }
                        if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            finished = true;
                        }
                    }
                }
                if (!finished || got_toks != ref_tokens) {
                    traffic_errors.fetch_add(1U, std::memory_order_relaxed);
                    return;
                }
                completed_reqs.fetch_add(1ULL, std::memory_order_release);
            }
        });
        // Declared after fx and traffic_thread so ASSERT_* early returns always stop + join before
        // destroying the thread or engine (zero std::terminate()).
        ThreadJoinGuard traffic_guard{&stop_traffic, &traffic_thread};

        auto wait_for_progress = [&](uint64_t min_delta) {
            const uint64_t target = completed_reqs.load(std::memory_order_acquire) + min_delta;
            const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
            while (completed_reqs.load(std::memory_order_acquire) < target &&
                   traffic_errors.load(std::memory_order_acquire) == 0U &&
                   monotonic_ms() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            EXPECT_GE(completed_reqs.load(std::memory_order_acquire), target);
        };

        wait_for_progress(2ULL);

        struct ReconfigStep {
            uint32_t max_batch;
            uint32_t max_ctx;
            uint32_t flags;
            uint32_t expected_pc_enabled;
        };
        const std::array<ReconfigStep, 6U> steps = {{
            {4U, 16384U, WARP_MODEL_FLAG_NONE, 1U},
            {4U, 4096U, WARP_MODEL_FLAG_NONE, 1U},
            {2U, 4096U, WARP_MODEL_FLAG_NONE, 1U},
            {2U, 4096U, WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE, 0U},
            {4U, 4096U, WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE, 0U},
            {4U, 8192U, WARP_MODEL_FLAG_NONE, 1U},
        }};

        for (const ReconfigStep& s : steps) {
            const warp_model_config_t cfg =
                make_model_cfg("gemma4-reconfig", nullptr, s.max_batch, s.max_ctx, s.flags,
                               WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_AUTO, 512U, 16U);
            warp_model_load_result_t rres{};
            rres.struct_size = static_cast<uint32_t>(sizeof(rres));
            ASSERT_EQ(warp_model_load(eng, &cfg, &rres), WARP_OK);
            EXPECT_EQ(rres.feasible, 1U);
            EXPECT_EQ(rres.max_batch, s.max_batch);
            EXPECT_EQ(rres.max_context_tokens, s.max_ctx);

            const std::vector<warp_model_info_t> cur = query_models(eng);
            const warp_model_info_t* info = find_model(cur, "gemma4-reconfig");
            ASSERT_NE(info, nullptr);
            EXPECT_EQ(info->max_batch, s.max_batch);
            EXPECT_EQ(info->max_context_tokens, s.max_ctx);
            EXPECT_EQ(info->prefix_cache_enabled, s.expected_pc_enabled);

            wait_for_progress(1ULL);
        }

        stop_traffic.store(true, std::memory_order_release);
        traffic_thread.join();

        EXPECT_EQ(traffic_errors.load(), 0U);
        EXPECT_GE(completed_reqs.load(), 8ULL);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);

        // Inject pre-flight infeasible reconfigs (persistent scratch > 24 MiB AND VRAM budget
        // overflow sized dynamically for 16-96 GB GPUs) and verify atomic rejection.
        const std::vector<warp_model_info_t> before_fail_models = query_models(eng);
        const warp_model_info_t* before_fail_info =
            find_model(before_fail_models, "gemma4-reconfig");
        ASSERT_NE(before_fail_info, nullptr);
        const warp_model_info_t saved_info = *before_fail_info;
        const warp_engine_metrics_t m_before_fail = query_metrics(eng);
        const OverbudgetVramShape ov = pick_overbudget_vram_shape(prober.vram_usable_bytes);

        {
            const warp_model_config_t bad_scratch_cfg =
                make_model_cfg("gemma4-reconfig", nullptr, 128U, 262144U, WARP_MODEL_FLAG_NONE,
                               WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_AUTO, 512U, 16U);
            warp_model_load_result_t fres{};
            fres.struct_size = static_cast<uint32_t>(sizeof(fres));
            EXPECT_EQ(warp_model_load(eng, &bad_scratch_cfg, &fres), WARP_REFUSED_CAPACITY);
            EXPECT_EQ(fres.feasible, 0U);
            EXPECT_EQ(fres.feasibility.infeasible_reason,
                      static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH));
        }
        {
            const warp_model_config_t bad_vram_cfg =
                make_model_cfg("gemma4-reconfig", nullptr, ov.max_batch, ov.max_context_tokens,
                               WARP_MODEL_FLAG_NONE, WARP_MODEL_PRIORITY_AUTO,
                               WARP_TARGET_RESIDENCY_AUTO, ov.max_chunk_tokens, 16U);
            warp_model_load_result_t fres{};
            fres.struct_size = static_cast<uint32_t>(sizeof(fres));
            EXPECT_EQ(warp_model_load(eng, &bad_vram_cfg, &fres), WARP_REFUSED_CAPACITY);
            EXPECT_EQ(fres.feasible, 0U);
            EXPECT_EQ(fres.feasibility.infeasible_reason,
                      static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
            EXPECT_GT(fres.feasibility.vram_deficit_bytes, 0ULL);
        }

        const std::vector<warp_model_info_t> after_fail_models = query_models(eng);
        const warp_model_info_t* after_fail_info = find_model(after_fail_models, "gemma4-reconfig");
        ASSERT_NE(after_fail_info, nullptr);
        EXPECT_EQ(after_fail_info->max_batch, saved_info.max_batch);
        EXPECT_EQ(after_fail_info->max_context_tokens, saved_info.max_context_tokens);
        EXPECT_EQ(after_fail_info->vram_kv_budget_bytes, saved_info.vram_kv_budget_bytes);
        EXPECT_EQ(after_fail_info->prefix_cache_enabled, saved_info.prefix_cache_enabled);

        const warp_engine_metrics_t m_after_fail = query_metrics(eng);
        EXPECT_EQ(m_after_fail.vram_reservoir_used_bytes, m_before_fail.vram_reservoir_used_bytes);
        EXPECT_EQ(m_after_fail.vram_cuda_graphs_reserved_bytes,
                  m_before_fail.vram_cuda_graphs_reserved_bytes);

        // Final bit-exact decode and zero-leak unload verification.
        const std::vector<int32_t> final_tokens = run_greedy_generate(
            eng, fx.event_fd, "gemma4-reconfig", 999ULL, kShortGenPrompt, kReconfigTokens);
        EXPECT_EQ(final_tokens, ref_tokens);

        ASSERT_EQ(warp_model_set_residency(eng, "gemma4-reconfig", WARP_RESIDENCY_UNLOADED),
                  WARP_OK);
        const warp_engine_metrics_t m_unloaded = query_metrics(eng);
        EXPECT_EQ(m_unloaded.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);
        EXPECT_EQ(m_unloaded.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_unloaded.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(m_unloaded.kv_global_live_blocks, 0ULL);
    }

    // Genuine mid-reconfigure GPU failure + rollback AFTER entering DRAINING_FOR_RECONFIG:
    // co-load gemma4-rb + pplx-victim under a tight 12.5 GiB arena budget, stall gemma4-rb in
    // DRAINING_FOR_RECONFIG with a planned expansion that requires parking idle pplx-victim,
    // make pplx-victim busy while draining, finish draining gemma4-rb so
    // execute_reconfig_transition fails and invokes restore_state_after_failed_transition().
    {
        const warp_prober_result_t tight_prober =
            make_tight_arena_prober(prober, (12ULL * kGiB) + (512ULL * kMiB));
        LiveEngineFixture rb_fx =
            create_live_engine(tight_prober, kDefaultStagingPoolBytes, /*spsc_cap=*/8U);
        ASSERT_NE(rb_fx.engine, nullptr);
        warp_engine_t* rb_eng = rb_fx.engine.get();
        const warp_engine_metrics_t m_rb_empty = query_metrics(rb_eng);

        const warp_model_config_t rb_gemma_cfg =
            make_model_cfg("gemma4-rb", mxfp8_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
                           WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
        const warp_model_config_t rb_pplx_cfg = make_model_cfg(
            "pplx-victim", pplx_str.c_str(), 1U, 4096U, WARP_MODEL_FLAG_NONE,
            WARP_MODEL_PRIORITY_P0_SYSTEM1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 0U, 0U);
        ASSERT_EQ(warp_model_load(rb_eng, &rb_gemma_cfg, nullptr), WARP_OK);
        ASSERT_EQ(warp_model_load(rb_eng, &rb_pplx_cfg, nullptr), WARP_OK);

        const std::vector<int32_t> rb_ref_tokens =
            run_greedy_generate(rb_eng, rb_fx.event_fd, "gemma4-rb", 1100ULL, kShortGenPrompt, 6U);
        ASSERT_EQ(rb_ref_tokens.size(), 6U);
        std::vector<float> pplx_ref_logits;
        run_pplx_classify(rb_eng, rb_fx.event_fd, "pplx-victim", 1103ULL, pplx_ref_logits);

        // Select an in-place expansion of gemma4-rb that is feasible ONLY by parking pplx-victim.
        uint32_t expand_ctx = 0U;
        for (const uint32_t ctx : {49152U, 32768U, 24576U, 16384U}) {
            const warp_model_config_t dry_exp =
                make_model_cfg("gemma4-rb", nullptr, 4U, ctx, WARP_MODEL_FLAG_DRY_RUN,
                               WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_AUTO, 512U, 16U);
            warp_model_load_result_t dry_res{};
            dry_res.struct_size = static_cast<uint32_t>(sizeof(dry_res));
            if (warp_model_load(rb_eng, &dry_exp, &dry_res) == WARP_OK && dry_res.feasible == 1U &&
                dry_res.feasibility.models_to_park_count >= 1U) {
                expand_ctx = ctx;
                break;
            }
        }
        ASSERT_GT(expand_ctx, 0U) << "Could not find an expansion context requiring victim parking";

        const std::vector<warp_model_info_t> rb_models_before = query_models(rb_eng);
        const warp_model_info_t* rb_info_before = find_model(rb_models_before, "gemma4-rb");
        ASSERT_NE(rb_info_before, nullptr);
        const warp_model_info_t saved_rb_info = *rb_info_before;
        const warp_engine_metrics_t m_rb_before = query_metrics(rb_eng);

        // 1) Start an active decode on gemma4-rb and pause draining until the 8-slot SPSC ring
        //    stalls on lossless backpressure (worker sleeping with wake_on_submit=false).
        constexpr uint64_t kDrainReqId = 1101ULL;
        constexpr uint64_t kVictimReqId = 1102ULL;
        const warp_request_t drain_req =
            make_greedy_gen_req(kDrainReqId, "gemma4-rb", kShortGenPrompt, 24U, true);
        ASSERT_EQ(warp_submit(rb_eng, &drain_req), WARP_OK);

        {
            const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
            while (query_metrics(rb_eng).spsc_backpressure_stalls == 0ULL &&
                   monotonic_ms() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            ASSERT_GT(query_metrics(rb_eng).spsc_backpressure_stalls, 0ULL);
        }

        // 2) Launch the in-place expansion while pplx-victim is idle so
        //    handle_existing_model_reconfig plans to park pplx-victim and enters
        //    DRAINING_FOR_RECONFIG.
        const warp_model_config_t expand_cfg =
            make_model_cfg("gemma4-rb", nullptr, 4U, expand_ctx, WARP_MODEL_FLAG_NONE,
                           WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_AUTO, 512U, 16U);
        warp_model_load_result_t rb_res{};
        rb_res.struct_size = static_cast<uint32_t>(sizeof(rb_res));
        warp_status_t rb_status = WARP_OK;

        std::thread reconfig_thread(
            [&]() { rb_status = warp_model_load(rb_eng, &expand_cfg, &rb_res); });
        struct ReconfigRollbackGuard {
            warp_engine_t* eng = nullptr;
            uint64_t cancel_req_id = 0ULL;
            std::thread* thread = nullptr;

            ~ReconfigRollbackGuard() noexcept {
                if (thread != nullptr && thread->joinable()) {
                    if (eng != nullptr) {
                        (void)warp_cancel(eng, cancel_req_id);
                    }
                    thread->join();
                }
            }
        } reconfig_guard{rb_eng, kDrainReqId, &reconfig_thread};

        // Wait until gemma4-rb's lock-free admission slot confirms DRAINING_FOR_RECONFIG
        // (returning WARP_ERR_BUSY rather than WARP_REFUSED_CAPACITY).
        {
            const warp_request_t probe_req =
                make_greedy_gen_req(1199ULL, "gemma4-rb", kShortGenPrompt, 1U, true);
            const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
            bool entered_draining = false;
            while (monotonic_ms() < deadline) {
                if (warp_submit(rb_eng, &probe_req) == WARP_ERR_BUSY) {
                    entered_draining = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            ASSERT_TRUE(entered_draining) << "gemma4-rb did not enter DRAINING_FOR_RECONFIG";
        }

        // Wait for one fresh backpressure tick so worker just entered its 50 ms sleep with
        // wake_on_submit=false, then atomically mark pplx-victim busy (in_flight=1) and cancel
        // kDrainReqId so Step 1b executes execute_reconfig_transition before Step 4 classify!
        {
            const uint64_t stalls_after_drain = query_metrics(rb_eng).spsc_backpressure_stalls;
            const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
            while (query_metrics(rb_eng).spsc_backpressure_stalls <= stalls_after_drain &&
                   monotonic_ms() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            ASSERT_GT(query_metrics(rb_eng).spsc_backpressure_stalls, stalls_after_drain);
        }

        warp_staging_lease_t victim_lease{};
        ASSERT_NO_FATAL_FAILURE(prepare_pplx_classify_lease(rb_eng, victim_lease));
        const warp_request_t victim_req =
            make_pplx_classify_req(kVictimReqId, "pplx-victim", victim_lease.handle);
        ASSERT_EQ(warp_submit(rb_eng, &victim_req), WARP_OK);
        ASSERT_EQ(warp_cancel(rb_eng, kDrainReqId), WARP_OK);

        reconfig_thread.join();
        EXPECT_EQ(rb_status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(rb_res.feasible, 0U);
        EXPECT_EQ(rb_res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));

        // 3) Drain both kDrainReqId (cancelled) and kVictimReqId (bit-exact classify).
        std::vector<float> victim_logits(2U * kPplxReadoutClasses,
                                         std::numeric_limits<float>::quiet_NaN());
        bool drain_done = false;
        bool victim_done = false;
        uint32_t victim_seen = 0U;
        {
            const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
            std::array<warp_event_t, 16U> batch{};
            while ((!drain_done || !victim_done) && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                ASSERT_EQ(warp_drain_events(rb_eng, WARP_PIPELINE_A, batch.data(),
                                            static_cast<uint32_t>(batch.size()), &got),
                          WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(rb_fx.event_fd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    const warp_event_t& ev = batch[i];
                    if (ev.request_id == kDrainReqId) {
                        if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            drain_done = true;
                        }
                    } else if (ev.request_id == kVictimReqId) {
                        EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                        EXPECT_EQ(ev.event_kind, static_cast<uint8_t>(WARP_EVENT_CLASSIFY));
                        if (ev.output_slab_data != nullptr && ev.step_index < 2U) {
                            std::memcpy(victim_logits.data() +
                                            (ev.step_index * kPplxReadoutClasses),
                                        ev.output_slab_data, kPplxReadoutClasses * sizeof(float));
                        }
                        ++victim_seen;
                        if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            victim_done = true;
                        }
                    }
                    if (ev.output_slab_handle != 0ULL) {
                        EXPECT_EQ(warp_output_release(rb_eng, ev.output_slab_handle), WARP_OK);
                    }
                }
            }
        }
        ASSERT_TRUE(drain_done);
        ASSERT_TRUE(victim_done);
        ASSERT_EQ(victim_seen, 2U);
        EXPECT_EQ(std::memcmp(victim_logits.data(), pplx_ref_logits.data(),
                              pplx_ref_logits.size() * sizeof(float)),
                  0);

        // 4) Verify restore_state_after_failed_transition() restored VRAM_ACTIVE, exact prior
        //    config, 0 leaked reservoir pages, and bit-exact decode afterward.
        const std::vector<warp_model_info_t> rb_models_after = query_models(rb_eng);
        const warp_model_info_t* rb_info_after = find_model(rb_models_after, "gemma4-rb");
        const warp_model_info_t* rb_vic_after = find_model(rb_models_after, "pplx-victim");
        ASSERT_NE(rb_info_after, nullptr);
        ASSERT_NE(rb_vic_after, nullptr);
        EXPECT_EQ(rb_info_after->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(rb_info_after->max_batch, saved_rb_info.max_batch);
        EXPECT_EQ(rb_info_after->max_context_tokens, saved_rb_info.max_context_tokens);
        EXPECT_EQ(rb_info_after->vram_kv_budget_bytes, saved_rb_info.vram_kv_budget_bytes);
        EXPECT_EQ(rb_info_after->prefix_cache_enabled, saved_rb_info.prefix_cache_enabled);
        EXPECT_EQ(rb_vic_after->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

        const warp_engine_metrics_t m_rb_after = query_metrics(rb_eng);
        EXPECT_EQ(m_rb_after.vram_weights_bytes, m_rb_before.vram_weights_bytes);
        EXPECT_EQ(m_rb_after.vram_reservoir_used_bytes,
                  m_rb_after.vram_scratch_bytes + m_rb_after.vram_weights_bytes +
                      rb_info_after->vram_vision_bytes + m_rb_after.vram_kv_bytes);

        const std::vector<int32_t> rb_post_tokens =
            run_greedy_generate(rb_eng, rb_fx.event_fd, "gemma4-rb", 1104ULL, kShortGenPrompt, 6U);
        EXPECT_EQ(rb_post_tokens, rb_ref_tokens);

        const warp_engine_metrics_t m_rb_pre_unload = query_metrics(rb_eng);
        const uint64_t rb_res_total =
            m_rb_pre_unload.vram_reservoir_used_bytes + m_rb_pre_unload.vram_reservoir_free_bytes;
        ASSERT_EQ(warp_model_set_residency(rb_eng, "gemma4-rb", WARP_RESIDENCY_UNLOADED), WARP_OK);
        ASSERT_EQ(warp_model_set_residency(rb_eng, "pplx-victim", WARP_RESIDENCY_UNLOADED),
                  WARP_OK);
        const warp_engine_metrics_t m_rb_unloaded = query_metrics(rb_eng);
        EXPECT_EQ(m_rb_unloaded.vram_reservoir_used_bytes, m_rb_empty.vram_reservoir_used_bytes);
        EXPECT_EQ(m_rb_unloaded.vram_reservoir_used_bytes + m_rb_unloaded.vram_reservoir_free_bytes,
                  rb_res_total);
        EXPECT_EQ(m_rb_unloaded.vram_cuda_graphs_reserved_bytes, 0ULL);
        EXPECT_EQ(m_rb_unloaded.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(m_rb_unloaded.kv_global_live_blocks, 0ULL);
    }
}

// =========================================================================
// 6. Synchronous WARP_REFUSED_CAPACITY Preserves In-Use Prefix Cache Blocks
// =========================================================================
TEST(MemoryGovernorGpuTest, SynchronousRefusedCapacityPreservesInUsePrefixCache) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;

    const warp_prober_result_t& prober = cached_gpu_prober();
    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    const std::string mxfp8_str = mxfp8_path.string();
    constexpr uint32_t kBatchCap = 2U;
    const warp_model_config_t cfg =
        make_model_cfg("gemma4-prefix", mxfp8_str.c_str(), kBatchCap, 4096U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    ASSERT_EQ(warp_model_load(eng, &cfg, nullptr), WARP_OK);

    // Build a 132-token prompt (>= 2 full 64-token Prefix Cache super-blocks).
    std::vector<int32_t> shared_prefix(132U);
    shared_prefix[0] = 2;
    for (size_t i = 1U; i < shared_prefix.size(); ++i) {
        shared_prefix[i] = 1000 + static_cast<int32_t>(i);
    }

    // 1) Warm up Prefix Cache and verify live cached super-blocks exist.
    (void)run_greedy_generate(eng, fx.event_fd, "gemma4-prefix", 700ULL, shared_prefix, 4U);
    const warp_engine_metrics_t m_warm = query_metrics(eng);
    EXPECT_GT(m_warm.kv_swa_live_blocks, 0ULL);
    EXPECT_GT(m_warm.kv_global_live_blocks, 0ULL);

    // 2) Saturate active requests up to max_batch (all sharing the cached prefix) and wait until
    //    at least 1 token event arrives for BOTH r0 (701) and r1 (702), confirming both have
    //    pinned Prefix Cache blocks on the worker thread before injecting excess submits.
    std::vector<int32_t> req_prompt_a = shared_prefix;
    req_prompt_a.push_back(2001);
    std::vector<int32_t> req_prompt_b = shared_prefix;
    req_prompt_b.push_back(2002);

    const warp_request_t r0 = make_greedy_gen_req(701ULL, "gemma4-prefix", req_prompt_a, 16U, true);
    const warp_request_t r1 = make_greedy_gen_req(702ULL, "gemma4-prefix", req_prompt_b, 16U, true);
    ASSERT_EQ(warp_submit(eng, &r0), WARP_OK);
    ASSERT_EQ(warp_submit(eng, &r1), WARP_OK);

    uint32_t finished_cnt = 0U;
    bool saw_r0_token = false;
    bool saw_r1_token = false;
    {
        const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
        std::array<warp_event_t, 16U> batch{};
        while ((!saw_r0_token || !saw_r1_token) && monotonic_ms() < deadline) {
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                        static_cast<uint32_t>(batch.size()), &got),
                      WARP_OK);
            if (got == 0U) {
                (void)poll_event_fd(fx.event_fd, 200);
                continue;
            }
            for (uint32_t i = 0U; i < got; ++i) {
                const warp_event_t& ev = batch[i];
                if (ev.output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
                }
                if (ev.request_id == 701ULL || ev.request_id == 702ULL) {
                    EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                    if (ev.event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
                        if (ev.request_id == 701ULL) {
                            saw_r0_token = true;
                        } else {
                            saw_r1_token = true;
                        }
                    }
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        ++finished_cnt;
                    }
                }
            }
        }
    }
    ASSERT_TRUE(saw_r0_token && saw_r1_token)
        << "Both saturated requests must emit at least 1 token to pin Prefix Cache blocks";
    ASSERT_EQ(finished_cnt, 0U) << "Saturated requests finished before excess refusal test";

    // 3) Submit 4 excess requests -> MUST fail immediately and synchronously with
    //    WARP_REFUSED_CAPACITY and increment refused_capacity_total.
    const uint64_t refused_before = query_metrics(eng).refused_capacity_total;
    constexpr uint32_t kExcessCount = 4U;
    for (uint32_t i = 0U; i < kExcessCount; ++i) {
        const warp_request_t excess =
            make_greedy_gen_req(710ULL + i, "gemma4-prefix", req_prompt_a, 16U, true);
        const auto t0 = std::chrono::steady_clock::now();
        EXPECT_EQ(warp_submit(eng, &excess), WARP_REFUSED_CAPACITY);
        const auto t1 = std::chrono::steady_clock::now();
        const double reject_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        EXPECT_LT(reject_ms, 50.0) << "WARP_REFUSED_CAPACITY rejection was not synchronous";
    }

    const warp_engine_metrics_t m_refused = query_metrics(eng);
    EXPECT_EQ(m_refused.refused_capacity_total, refused_before + kExcessCount);

    // 4) Drain both saturated requests to completion and verify both hit the Prefix Cache.
    const uint64_t deadline = monotonic_ms() + kWaitTimeoutMs;
    std::array<warp_event_t, 32U> batch{};
    while (finished_cnt < kBatchCap && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        ASSERT_EQ(warp_drain_events(eng, WARP_PIPELINE_A, batch.data(),
                                    static_cast<uint32_t>(batch.size()), &got),
                  WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(fx.event_fd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = batch[i];
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
            if (ev.request_id == 701ULL || ev.request_id == 702ULL) {
                EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    ++finished_cnt;
                }
            }
        }
    }
    ASSERT_EQ(finished_cnt, kBatchCap);

    const warp_engine_metrics_t m_after_sat = query_metrics(eng);
    EXPECT_GE(m_after_sat.prefix_cache_hits, m_warm.prefix_cache_hits + kBatchCap);
    EXPECT_GE(m_after_sat.prefix_cache_hit_tokens, m_warm.prefix_cache_hit_tokens + 256ULL);
    EXPECT_GT(m_after_sat.kv_swa_live_blocks, 0ULL);
    EXPECT_GT(m_after_sat.kv_global_live_blocks, 0ULL);

    // 5) Follow-up request with the same shared prefix must still hit all 128 cached tokens
    //    (proving zero eviction of in-use Prefix Cache blocks under capacity refusal).
    std::vector<int32_t> followup_prompt = shared_prefix;
    followup_prompt.push_back(2003);
    (void)run_greedy_generate(eng, fx.event_fd, "gemma4-prefix", 720ULL, followup_prompt, 4U);
    const warp_engine_metrics_t m_followup = query_metrics(eng);
    EXPECT_GE(m_followup.prefix_cache_hits, m_after_sat.prefix_cache_hits + 1ULL);
    EXPECT_GE(m_followup.prefix_cache_hit_tokens, m_after_sat.prefix_cache_hit_tokens + 128ULL);
}

// =========================================================================
// 7. KV Codec & Speculative Rejection on GPU (Gemma 4 & pplx-decider:4b)
// =========================================================================
TEST(MemoryGovernorGpuTest, KvCodecAndSpeculativeRejectionOnGpu) {
    const std::filesystem::path mxfp8_path = gemma_mxfp8_path();
    const std::filesystem::path pplx_path = pplx_warp_path();
    ASSERT_TRUE(file_readable(mxfp8_path)) << "Missing " << mxfp8_path;
    ASSERT_TRUE(file_readable(pplx_path)) << "Missing " << pplx_path;

    const warp_prober_result_t& prober = cached_gpu_prober();
    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    struct ModelCase {
        const char* id;
        std::string path;
        uint32_t batch;
        uint32_t ctx;
        bool supports_mtp;
        bool supports_suffix;
    };
    const std::filesystem::path bf16_path = gemma_tied_bf16_path();
    ASSERT_TRUE(file_readable(bf16_path)) << "Missing " << bf16_path;
    const std::array<ModelCase, 3U> models = {{
        {"gemma4-mxfp8-mtp-test", mxfp8_path.string(), 2U, 4096U, true, true},
        {"gemma4-bf16-nomtp-test", bf16_path.string(), 2U, 4096U, false, false},
        {"pplx-codec-test", pplx_path.string(), 1U, 4096U, false, false},
    }};

    for (const ModelCase& mc : models) {
        SCOPED_TRACE(mc.id);
        for (const uint32_t mode_flag : {WARP_MODEL_FLAG_NONE, WARP_MODEL_FLAG_DRY_RUN}) {
            // Unsupported KV codecs: INT8 and NVFP4_FWHT256 -> WARP_ERR_INVALID_ARG.
            for (const warp_kv_codec_t bad_codec :
                 {WARP_KV_CODEC_INT8, WARP_KV_CODEC_NVFP4_FWHT256}) {
                warp_model_config_t cfg =
                    make_model_cfg(mc.id, mc.path.c_str(), mc.batch, mc.ctx, mode_flag);
                cfg.kv_codec = static_cast<uint32_t>(bad_codec);
                warp_model_load_result_t res{};
                res.struct_size = static_cast<uint32_t>(sizeof(res));
                EXPECT_EQ(warp_model_load(eng, &cfg, &res), WARP_ERR_INVALID_ARG);
                EXPECT_EQ(res.feasible, 0U);
                EXPECT_EQ(res.feasibility.infeasible_reason,
                          static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC));
                EXPECT_EQ(res.feasibility.recommended_kv_codec,
                          static_cast<uint32_t>(WARP_KV_CODEC_BF16));
            }

            // Speculative modes: unsupported modes fail with WARP_ERR_UNSUPPORTED (both live &
            // dry_run); supported modes succeed cleanly under DRY_RUN without mutating state.
            for (const warp_speculative_mode_t spec_mode :
                 {WARP_SPECULATIVE_ENABLED, WARP_SPECULATIVE_SUFFIX_ONLY}) {
                const bool supported =
                    (spec_mode == WARP_SPECULATIVE_ENABLED) ? mc.supports_mtp : mc.supports_suffix;
                if (supported && mode_flag != WARP_MODEL_FLAG_DRY_RUN) {
                    continue;
                }
                warp_model_config_t cfg =
                    make_model_cfg(mc.id, mc.path.c_str(), mc.batch, mc.ctx, mode_flag);
                cfg.speculative = static_cast<uint32_t>(spec_mode);
                warp_model_load_result_t res{};
                res.struct_size = static_cast<uint32_t>(sizeof(res));
                if (supported) {
                    EXPECT_EQ(warp_model_load(eng, &cfg, &res), WARP_OK);
                    EXPECT_EQ(res.feasible, 1U);
                    EXPECT_EQ(res.speculative, static_cast<uint32_t>(spec_mode));
                } else {
                    EXPECT_EQ(warp_model_load(eng, &cfg, &res), WARP_ERR_UNSUPPORTED);
                    EXPECT_EQ(res.feasible, 0U);
                    EXPECT_EQ(res.feasibility.infeasible_reason,
                              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE));
                }
            }
        }

        // Valid BF16 + DISABLED dry_run succeeds cleanly.
        warp_model_config_t good_dry =
            make_model_cfg(mc.id, mc.path.c_str(), mc.batch, mc.ctx, WARP_MODEL_FLAG_DRY_RUN);
        good_dry.kv_codec = static_cast<uint32_t>(WARP_KV_CODEC_BF16);
        good_dry.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
        warp_model_load_result_t good_res{};
        good_res.struct_size = static_cast<uint32_t>(sizeof(good_res));
        EXPECT_EQ(warp_model_load(eng, &good_dry, &good_res), WARP_OK);
        EXPECT_EQ(good_res.feasible, 1U);
        EXPECT_EQ(good_res.kv_codec, static_cast<uint32_t>(WARP_KV_CODEC_BF16));
        EXPECT_EQ(good_res.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED));
    }

    // No models were actually loaded by any rejected load or dry_run.
    EXPECT_TRUE(query_models(eng).empty());
}

// =========================================================================
// 8. Live GPU MoeArena Tail Retraction under ScopedEncoderBorrow + Async Promotion
// =========================================================================
TEST(MemoryGovernorGpuTest, LiveMoeArenaTailRetractionScopedEncoderBorrowAndAsyncPromotion) {
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;

    struct StreamGuard {
        cudaStream_t stream = nullptr;
        ~StreamGuard() noexcept {
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
            }
        }
    };
    StreamGuard compute_s{};
    StreamGuard copy_s{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&compute_s.stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&copy_s.stream, cudaStreamNonBlocking), cudaSuccess);
    auto* const vmm_compute_stream = reinterpret_cast<VmmStreamHandle>(compute_s.stream);
    auto* const vmm_copy_stream = reinterpret_cast<VmmStreamHandle>(copy_s.stream);

    StreamQuiescer quiescer(*ops_out.value);
    ASSERT_EQ(quiescer.register_stream(vmm_compute_stream), WARP_OK);
    ASSERT_EQ(quiescer.register_stream(vmm_copy_stream), WARP_OK);

    // 14 usable 2 MiB pages + 1 shared PROT_READ Zero-Page = 15 max pages.
    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 15ULL;
    res_cfg.init_stream = vmm_compute_stream;
    auto res_out = PhysicalPageReservoir::create(*ops_out.value, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    PhysicalPageReservoir& reservoir = **res_out.value;

    constexpr uint32_t kLayers = 2U;
    constexpr uint32_t kExperts = 4U;
    constexpr uint32_t kTotalExperts = kLayers * kExperts;
    constexpr uint64_t kBlobStride = 3346432ULL; // 817 * 4096 B (1.5957 x 2 MiB)
    constexpr size_t kHostMirrorBytes = static_cast<size_t>(kTotalExperts) * kBlobStride;

    struct PinnedHostGuard {
        std::byte* ptr = nullptr;
        ~PinnedHostGuard() noexcept {
            if (ptr != nullptr) {
                (void)cudaFreeHost(ptr);
            }
        }
    };
    PinnedHostGuard host_mirror{};
    ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&host_mirror.ptr), kHostMirrorBytes,
                            cudaHostAllocDefault),
              cudaSuccess);
    for (uint32_t e = 0U; e < kTotalExperts; ++e) {
        const auto tag = static_cast<uint8_t>(((e * 23U + 11U) | 1U) & 0xFFU);
        std::memset(host_mirror.ptr + (static_cast<size_t>(e) * kBlobStride), tag, kBlobStride);
    }

    {
        auto scratch_out =
            ScratchArena::create(reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 8ULL * kVmmPageBytes,
                                                    .persistent_bytes = 64ULL * 1024ULL});
        ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
        ScratchArena scratch = std::move(*scratch_out.value);

        auto d_slot_handle =
            ScopedPersistentScratch::allocate(scratch, kTotalExperts * sizeof(int32_t), 256U);
        ASSERT_TRUE(d_slot_handle.ok()) << d_slot_handle.error;
        const VmmDevicePtr d_slot_va = d_slot_handle.value->va();
        // Sentinel pre-fill device slot table with 0x7F before seeding.
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(d_slot_va)), 0x7F,
                                  kTotalExperts * sizeof(int32_t), compute_s.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = kLayers;
        moe_cfg.num_experts = kExperts;
        moe_cfg.blob_stride_bytes = kBlobStride;
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        moe_cfg.host_experts_base = host_mirror.ptr;
        moe_cfg.host_experts_bytes = kHostMirrorBytes;
        moe_cfg.d_expert_slot_va = d_slot_va;
        moe_cfg.min_pages = 2U;
        moe_cfg.default_compute_stream = vmm_compute_stream;
        moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

        auto moe_out = MoeArena::create(reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        MoeArena& moe = **moe_out.value;
        const VmmDevicePtr immutable_moe_va = moe.virtual_arena().base_va();

        // Seed 7 pages -> cap_slots(7) = 4 slots; slot 3 straddles 6 * 2 MiB!
        const std::vector<float> prof = {40.0F, 5.0F, 80.0F, 20.0F, 1.0F, 60.0F, 10.0F, 100.0F};
        ASSERT_EQ(moe.seed_from_profile(prof, 7U, vmm_copy_stream, vmm_compute_stream), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(copy_s.stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(moe.stats().hot_expert_count, 4U);

        // Populate 2 reclaimable KvArena pages (2 slab + 7 MoE + 2 KV = 11/14 pages in use).
        auto kv_out = KvArena::create(reservoir, quiescer,
                                      KvArenaConfig{.va_capacity_bytes = 4ULL * kVmmPageBytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB});
        ASSERT_TRUE(kv_out.ok()) << kv_out.error;
        KvArena kv = std::move(*kv_out.value);
        std::vector<uint32_t> kv_blocks;
        kv_blocks.reserve(64U);
        for (int i = 0; i < 64; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok()) << blk.error;
            kv_blocks.push_back(*blk.value);
        }
        for (const uint32_t b : kv_blocks) {
            ASSERT_EQ(kv.release_block(b), WARP_OK);
        }
        ASSERT_EQ(kv.mapped_pages(), 2U);
        ASSERT_EQ(reservoir.in_use_pages(), 11U);

        // Register both elastic arenas under the same model (":va_kv" < ":va_moe" alphabetically).
        MemoryGovernorCore gov;
        ASSERT_EQ(gov.register_arena(moe.make_governor_descriptor("gpu-m:va_moe", "gpu-m")),
                  WARP_OK);
        GovernorArenaDescriptor kv_desc{};
        kv_desc.arena_id = "gpu-m:va_kv";
        kv_desc.owner_model_id = "gpu-m";
        kv_desc.accounting_class = ArenaAccountingClass::VramElasticKv;
        kv_desc.callbacks.mapped_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaimable_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaim_pages_fn = [&kv](size_t max_p) {
            auto r = kv.reclaim_empty_pages(max_p);
            return r.ok() ? *r.value : 0U;
        };
        ASSERT_EQ(gov.register_arena(std::move(kv_desc)), WARP_OK);

        size_t observed_deficit = 0U;
        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            observed_deficit = needed_pages;
            const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(needed_pages);
            return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });

        auto verify_slot_bytes = [&](size_t slot, uint32_t flat_expert) {
            std::vector<std::byte> readback(kBlobStride, std::byte{0xA5}); // Sentinel pre-fill
            const VmmDevicePtr src = moe.slot_va(slot);
            ASSERT_EQ(cudaMemcpyAsync(readback.data(),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(src)),
                                      kBlobStride, cudaMemcpyDeviceToHost, compute_s.stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);
            EXPECT_EQ(
                std::memcmp(readback.data(),
                            host_mirror.ptr + (static_cast<size_t>(flat_expert) * kBlobStride),
                            kBlobStride),
                0);
        };

        auto read_device_slots = [&]() {
            std::vector<int32_t> host_slots(kTotalExperts, 0x7F7F7F7F); // Sentinel pre-fill
            EXPECT_EQ(
                cudaMemcpyAsync(host_slots.data(),
                                reinterpret_cast<const void*>(static_cast<uintptr_t>(d_slot_va)),
                                kTotalExperts * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                compute_s.stream),
                cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);
            return host_slots;
        };

        verify_slot_bytes(0U, 7U);
        EXPECT_EQ(read_device_slots(), moe.snapshot_slot_table());

        // Borrow 6 pages when 3 are available -> deficit == 3 -> MemoryGovernor reclaims 3 pages
        // strictly from VramElasticMoE (7 -> 4 pages; cap_slots(4) = 2), leaving KV untouched!
        {
            auto borrow = ScopedEncoderBorrow::acquire(scratch, 0U, 6U);
            ASSERT_TRUE(borrow.ok()) << borrow.error;
            EXPECT_EQ(observed_deficit, 3U);
            EXPECT_EQ(moe.virtual_arena().base_va(), immutable_moe_va);
            const MoeArenaStats moe_stats = moe.stats();
            EXPECT_EQ(moe_stats.mapped_pages, 4U);
            EXPECT_EQ(moe_stats.slot_capacity, 2U);
            EXPECT_EQ(moe_stats.hot_expert_count, 2U);
            EXPECT_EQ(kv.mapped_pages(), 2U); // Strictly untouched!
            EXPECT_EQ(scratch.encoder_mapped_pages(), 6U);
            EXPECT_EQ(gov.reconcile_vram_accounting().moe.vram_bytes, 4ULL * kVmmPageBytes);

            // Verify borrowed encoder memory is writable RW VRAM.
            ASSERT_EQ(cudaMemsetAsync(
                          reinterpret_cast<void*>(static_cast<uintptr_t>(borrow.value->base_va())),
                          0x3C, static_cast<size_t>(borrow.value->size_bytes()), compute_s.stream),
                      cudaSuccess);
            std::vector<std::byte> enc_check(4096U, std::byte{0xA5});
            ASSERT_EQ(cudaMemcpyAsync(enc_check.data(),
                                      reinterpret_cast<const void*>(
                                          static_cast<uintptr_t>(borrow.value->base_va())),
                                      enc_check.size(), cudaMemcpyDeviceToHost, compute_s.stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);
            EXPECT_EQ(enc_check.front(), std::byte{0x3C});
            EXPECT_EQ(enc_check.back(), std::byte{0x3C});

            // Surviving hot slot 0 is intact and device slot table reflects tail evictions (-1).
            verify_slot_bytes(0U, 7U);
            const std::vector<int32_t> dev_slots = read_device_slots();
            EXPECT_EQ(dev_slots, moe.snapshot_slot_table());
            EXPECT_EQ(dev_slots[0], -1);
            EXPECT_EQ(dev_slots[5], -1);
            EXPECT_EQ(dev_slots[7], 0);
        }

        // Borrow scope exited -> 100% of encoder pages returned to reservoir!
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(reservoir.in_use_pages(), 8U); // 2 slab + 4 MoE + 2 KV

        // Re-expand VA_MoE tail 4 -> 7 pages and promote 2 cold experts asynchronously on
        // copy_stream using real cudaEvent_t + quiesced step-boundary commit on compute_stream!
        ASSERT_EQ(moe.expand_tail_pages(7U), WARP_OK);
        const std::array<uint32_t, 8> promo_acts = {0U, 0U, 0U, 500U, 0U, 400U, 0U, 0U};
        ASSERT_EQ(moe.record_activations(promo_acts), WARP_OK);

        const auto sub = moe.submit_pending_promotions(vmm_copy_stream, vmm_compute_stream);
        ASSERT_TRUE(sub.ok()) << sub.error;
        EXPECT_EQ(*sub.value, 2U);
        ASSERT_EQ(cudaStreamSynchronize(copy_s.stream), cudaSuccess);

        const auto committed = moe.poll_and_commit_promotions(vmm_compute_stream);
        ASSERT_TRUE(committed.ok()) << committed.error;
        EXPECT_EQ(*committed.value, 2U);
        const MoeArenaStats after_stats = moe.stats();
        EXPECT_EQ(after_stats.in_flight_promotion_count, 0U);
        EXPECT_EQ(after_stats.hot_expert_count, 4U);
        EXPECT_EQ(moe.virtual_arena().base_va(), immutable_moe_va);
        ASSERT_EQ(cudaStreamSynchronize(compute_s.stream), cudaSuccess);

        // Verify promoted experts (flat 3 -> slot 2, flat 5 -> slot 3) landed bit-exact on GPU!
        EXPECT_EQ(moe.expert_slot(0U, 3U), 2);
        EXPECT_EQ(moe.expert_slot(1U, 1U), 3);
        EXPECT_EQ(read_device_slots(), moe.snapshot_slot_table());
        verify_slot_bytes(2U, 3U);
        verify_slot_bytes(3U, 5U);

        ASSERT_EQ(gov.unregister_arena("gpu-m:va_moe"), WARP_OK);
        ASSERT_EQ(gov.unregister_arena("gpu-m:va_kv"), WARP_OK);
    }

    EXPECT_EQ(reservoir.in_use_pages(), 0U);
    ASSERT_EQ(quiescer.unregister_stream(vmm_copy_stream), WARP_OK);
    ASSERT_EQ(quiescer.unregister_stream(vmm_compute_stream), WARP_OK);
}

// =========================================================================
// Phase 16: Gemma 4 26B Hybrid MoE + VA_MoE Governor, Live Reconfig, & Metrics
// =========================================================================
TEST(MemoryGovernorGpuTest, Gemma4_26bHybridGovernorReconfigParkAndMetrics) {
    const std::filesystem::path path26b = gemma26b_warp_path();
    if (!file_readable(path26b)) {
        GTEST_SKIP() << "Missing " << path26b;
    }

    const warp_prober_result_t& prober = cached_gpu_prober();

    warp_feasibility_model_spec_t spec26b{};
    spec26b.struct_size = static_cast<uint32_t>(sizeof(spec26b));
    ASSERT_EQ(warp_feasibility_inspect_path(path26b.c_str(), &spec26b), WARP_OK);
    ASSERT_EQ(spec26b.arch_id, 2U);
    ASSERT_EQ(spec26b.moe_layers, 30U);
    ASSERT_EQ(spec26b.moe_num_experts, 128U);
    ASSERT_GT(spec26b.vram_experts_bytes, 0ULL);

    LiveEngineFixture fx = create_live_engine(prober);
    ASSERT_NE(fx.engine, nullptr);
    warp_engine_t* eng = fx.engine.get();

    const std::string path_str = path26b.string();
    const uint64_t initial_moe_budget = 6ULL * kGiB;
    const uint64_t shrunk_moe_budget = 4ULL * kGiB;

    warp_model_config_t cfg =
        make_model_cfg("gemma4:26b", path_str.c_str(), 1U, 2048U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_P1, WARP_TARGET_RESIDENCY_VRAM_ACTIVE, 512U, 16U);
    cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_AUTO);
    cfg.moe_vram_budget_bytes = initial_moe_budget;

    warp_model_load_result_t lres{};
    lres.struct_size = static_cast<uint32_t>(sizeof(lres));
    ASSERT_EQ(warp_model_load(eng, &cfg, &lres), WARP_OK);
    ASSERT_EQ(lres.feasible, 1U);
    EXPECT_EQ(lres.profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(lres.feasibility.vram_moe_budget_bytes, initial_moe_budget);
    EXPECT_EQ(lres.vram_weights_bytes, lres.feasibility.vram_weights_bytes);

    std::vector<warp_model_info_t> models = query_models(eng);
    const warp_model_info_t* info = find_model(models, "gemma4:26b");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info->vram_weights_bytes, lres.feasibility.vram_weights_bytes);
    EXPECT_EQ(info->vram_moe_bytes, initial_moe_budget);
    EXPECT_GT(info->moe_hot_experts, 0U);
    EXPECT_EQ(info->moe_total_experts, 3840U);
    const uint32_t hot_at_6g = info->moe_hot_experts;

    // Run greedy decode and verify MoE + speculative engine telemetry counters.
    const std::vector<int32_t> toks_initial =
        run_greedy_generate(eng, fx.event_fd, "gemma4:26b", 1601ULL, kShortGenPrompt, 8U);
    ASSERT_EQ(toks_initial.size(), 8U);

    const warp_engine_metrics_t m_initial = query_metrics(eng);
    EXPECT_EQ(m_initial.vram_moe_bytes, initial_moe_budget);
    EXPECT_GT(m_initial.moe_gpu_time_us + m_initial.moe_cpu_time_us, 0ULL);
    EXPECT_GT(m_initial.moe_cold_experts_total, 0ULL);
    if (spec26b.vram_drafter_bytes > 0ULL) {
        EXPECT_EQ(info->speculative, static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED));
        EXPECT_GT(m_initial.spec_verify_steps_total, 0ULL);
    }

    // Live reconfigure: disable speculation (unmaps drafter) and shrink VA_MoE 6 GiB -> 4 GiB.
    warp_model_config_t reconf = cfg;
    reconf.model_path = nullptr;
    reconf.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
    reconf.moe_vram_budget_bytes = shrunk_moe_budget;
    warp_model_load_result_t rres{};
    rres.struct_size = static_cast<uint32_t>(sizeof(rres));
    ASSERT_EQ(warp_model_load(eng, &reconf, &rres), WARP_OK);
    EXPECT_EQ(rres.feasible, 1U);
    EXPECT_EQ(rres.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED));
    EXPECT_EQ(rres.vram_weights_bytes, spec26b.vram_weights_bytes);
    EXPECT_EQ(rres.feasibility.vram_moe_budget_bytes, shrunk_moe_budget);

    models = query_models(eng);
    info = find_model(models, "gemma4:26b");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->speculative, static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED));
    EXPECT_EQ(info->vram_weights_bytes, spec26b.vram_weights_bytes);
    EXPECT_EQ(info->vram_moe_bytes, shrunk_moe_budget);
    EXPECT_LT(info->moe_hot_experts, hot_at_6g);
    EXPECT_EQ(query_metrics(eng).vram_moe_bytes, shrunk_moe_budget);

    const std::vector<int32_t> toks_before_park =
        run_greedy_generate(eng, fx.event_fd, "gemma4:26b", 1602ULL, kShortGenPrompt, 4U);
    ASSERT_EQ(toks_before_park.size(), 4U);

    // Park: VA_MoE retracts to 0 B with ZERO double-parking into HostMlocked.
    ASSERT_EQ(warp_model_set_residency(eng, "gemma4:26b", WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    models = query_models(eng);
    info = find_model(models, "gemma4:26b");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(info->vram_weights_bytes, 0ULL);
    EXPECT_EQ(info->vram_moe_bytes, 0ULL);
    EXPECT_EQ(info->moe_hot_experts, 0U);
    EXPECT_EQ(info->host_parked_bytes, spec26b.vram_weights_bytes);
    EXPECT_EQ(query_metrics(eng).vram_moe_bytes, 0ULL);

    // Unpark: restores fixed weights + 4 GiB VA_MoE and produces identical greedy tokens.
    ASSERT_EQ(warp_model_set_residency(eng, "gemma4:26b", WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    models = query_models(eng);
    info = find_model(models, "gemma4:26b");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(info->vram_weights_bytes, spec26b.vram_weights_bytes);
    EXPECT_EQ(info->vram_moe_bytes, shrunk_moe_budget);
    EXPECT_GT(info->moe_hot_experts, 0U);
    EXPECT_EQ(query_metrics(eng).vram_moe_bytes, shrunk_moe_budget);

    const std::vector<int32_t> toks_after_unpark =
        run_greedy_generate(eng, fx.event_fd, "gemma4:26b", 1603ULL, kShortGenPrompt, 4U);
    EXPECT_EQ(toks_after_unpark, toks_before_park);

    ASSERT_EQ(warp_model_set_residency(eng, "gemma4:26b", WARP_RESIDENCY_UNLOADED), WARP_OK);
    const warp_engine_metrics_t m_unloaded = query_metrics(eng);
    EXPECT_EQ(m_unloaded.vram_weights_bytes, 0ULL);
    EXPECT_EQ(m_unloaded.vram_moe_bytes, 0ULL);
    EXPECT_EQ(m_unloaded.vram_kv_bytes, 0ULL);
}

} // namespace
} // namespace warp::core
