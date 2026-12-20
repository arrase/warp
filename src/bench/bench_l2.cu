#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "gemma4_12b/gemma4_12b_config.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::cuda_check;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;

inline constexpr int kL2MaxBatch = 4;
inline constexpr int kL2MaxContextTokens = 36864;
inline constexpr int kL2EvalMicroBatch = 16;
inline constexpr int kL2DecodePromptLen = 128;
inline constexpr int kL2CachedPrefixLen = 3968; // 62 * 64 aligned prefix super-blocks
inline constexpr int kL2CachedSuffixLen = 128;
inline constexpr double kL2GraphHitsSlaPct = 99.0;
inline constexpr float kL2EosSuppressBias = -1000.0F;
inline constexpr int32_t kSafeTokenPoolStart = 1000;
inline constexpr size_t kSafeTokenPoolSize = 4096U;

struct DecodeWorkload {
    std::string_view key;
    int gen_tokens = 0;
    int batch_size = 1;
};

struct PrefillWorkload {
    std::string_view key;
    int prompt_len = 0;
};

constexpr auto kPrefillWorkloads = std::to_array<PrefillWorkload>({
    {.key = "pp512", .prompt_len = 512},
    {.key = "pp4096", .prompt_len = 4096},
    {.key = "pp32768", .prompt_len = 32768},
});

constexpr auto kDecodeWorkloads = std::to_array<DecodeWorkload>({
    {.key = "tg128_b1", .gen_tokens = 128, .batch_size = 1},
    {.key = "tg128_b2", .gen_tokens = 128, .batch_size = 2},
    {.key = "tg128_b4", .gen_tokens = 128, .batch_size = 4},
    {.key = "tg512_b1", .gen_tokens = 512, .batch_size = 1},
    {.key = "tg512_b2", .gen_tokens = 512, .batch_size = 2},
    {.key = "tg512_b4", .gen_tokens = 512, .batch_size = 4},
});

void check_status(warp_status_t st, std::string_view context) {
    if (st != WARP_OK) {
        throw BenchError(
            std::format("{} failed: {} ({})", context, warp_status_name(st), static_cast<int>(st)));
    }
}

scheduler::SwaPagingMode parse_swa_paging(std::string_view mode) {
    if (mode.empty() || mode == "dynamic") {
        return scheduler::SwaPagingMode::DynamicLinear;
    }
    if (mode == "ring") {
        return scheduler::SwaPagingMode::StaticRingCow;
    }
    throw std::invalid_argument(std::format("unsupported swa_paging '{}'", mode));
}

scheduler::SamplingTailMode parse_sampling_tail(std::string_view mode) {
    if (mode.empty() || mode == "fused-post") {
        return scheduler::SamplingTailMode::FusedPostGraph;
    }
    if (mode == "fused-in") {
        return scheduler::SamplingTailMode::FusedInGraph;
    }
    if (mode == "split-in") {
        return scheduler::SamplingTailMode::SplitInGraph;
    }
    if (mode == "split-post") {
        return scheduler::SamplingTailMode::SplitPostGraph;
    }
    throw std::invalid_argument(std::format("unsupported sampling_tail '{}'", mode));
}

scheduler::DecodeStagingMode parse_staging_mode(std::string_view mode) {
    if (mode.empty() || mode == "sync") {
        return scheduler::DecodeStagingMode::Sync;
    }
    if (mode == "overlap") {
        return scheduler::DecodeStagingMode::DoubleBufferedOverlap;
    }
    throw std::invalid_argument(std::format("unsupported staging_mode '{}'", mode));
}

std::vector<int32_t> build_safe_token_pool(int32_t vocab_size,
                                           const sampling::ReasoningDialect& dialect) {
    std::unordered_set<int32_t> forbidden;
    if (dialect.bos_token_id >= 0) {
        forbidden.insert(dialect.bos_token_id);
    }
    if (dialect.pad_token_id >= 0) {
        forbidden.insert(dialect.pad_token_id);
    }
    for (const int32_t id : dialect.eos_token_ids) {
        forbidden.insert(id);
    }
    for (const int32_t id : dialect.suppress_token_ids) {
        forbidden.insert(id);
    }
    for (const int32_t id : dialect.thought_start_seq) {
        forbidden.insert(id);
    }
    for (const int32_t id : dialect.thought_end_seq) {
        forbidden.insert(id);
    }
    for (const int32_t id : dialect.tool_call_start_seq) {
        forbidden.insert(id);
    }

    std::vector<int32_t> pool;
    pool.reserve(kSafeTokenPoolSize);
    const int32_t start = (vocab_size > kSafeTokenPoolStart + 256) ? kSafeTokenPoolStart : 3;
    for (int32_t id = start; id < vocab_size && pool.size() < kSafeTokenPoolSize; ++id) {
        if (!forbidden.contains(id)) {
            pool.push_back(id);
        }
    }
    if (pool.empty()) {
        throw BenchError("failed to construct safe benchmark token pool from vocabulary");
    }
    return pool;
}

uint64_t mix_seed(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

std::vector<int32_t> make_prompt_tokens(const std::vector<int32_t>& pool, int32_t bos_token_id,
                                        int length, uint64_t seed) {
    std::vector<int32_t> tokens(static_cast<size_t>(length));
    tokens[0] = (bos_token_id >= 0) ? bos_token_id : pool[0];
    const uint64_t base = mix_seed(seed);
    for (int i = 1; i < length; ++i) {
        const uint64_t h = mix_seed(base + static_cast<uint64_t>(i));
        tokens[static_cast<size_t>(i)] = pool[static_cast<size_t>(h % pool.size())];
    }
    return tokens;
}

std::vector<int32_t> make_suffix_tokens(const std::vector<int32_t>& pool, int length,
                                        uint64_t seed) {
    std::vector<int32_t> tokens(static_cast<size_t>(length));
    const uint64_t base = mix_seed(seed ^ 0xA5A5A5A55A5A5A5AULL);
    for (int i = 0; i < length; ++i) {
        const uint64_t h = mix_seed(base + static_cast<uint64_t>(i));
        tokens[static_cast<size_t>(i)] = pool[static_cast<size_t>(h % pool.size())];
    }
    return tokens;
}

std::vector<sampling::LogitBiasEntry>
build_eos_suppress_bias(const sampling::ReasoningDialect& dialect, int32_t vocab_size) {
    std::unordered_set<int32_t> seen;
    std::vector<sampling::LogitBiasEntry> bias;
    bias.reserve(dialect.eos_token_ids.size());
    for (const int32_t id : dialect.eos_token_ids) {
        if (id >= 0 && id < vocab_size && seen.insert(id).second) {
            bias.push_back(sampling::LogitBiasEntry{
                .token_id = id,
                .bias = kL2EosSuppressBias,
            });
        }
    }
    return bias;
}

uint64_t compute_avg_active_kv_bytes_per_seq(const models::gemma4_12b::Gemma4_12bConfig& cfg,
                                             int prompt_len, int decode_steps) noexcept {
    if (decode_steps <= 0) {
        return 0ULL;
    }
    const uint64_t swa_bpt = static_cast<uint64_t>(cfg.num_swa_layers) * 2ULL *
                             static_cast<uint64_t>(cfg.num_key_value_heads) *
                             static_cast<uint64_t>(cfg.head_dim) * sizeof(uint16_t);
    const uint64_t global_planes = cfg.attention_k_eq_v ? 1ULL : 2ULL;
    const uint64_t global_bpt = static_cast<uint64_t>(cfg.num_global_layers) * global_planes *
                                static_cast<uint64_t>(cfg.num_global_key_value_heads) *
                                static_cast<uint64_t>(cfg.global_head_dim) * sizeof(uint16_t);

    uint64_t total_swa_tokens = 0ULL;
    uint64_t total_global_tokens = 0ULL;
    for (int step = 0; step < decode_steps; ++step) {
        const int kv_len = prompt_len + 1 + step;
        total_swa_tokens += static_cast<uint64_t>(std::min(kv_len, cfg.sliding_window));
        total_global_tokens += static_cast<uint64_t>(kv_len);
    }
    const uint64_t total_kv_bytes =
        (total_swa_tokens * swa_bpt) + (total_global_tokens * global_bpt);
    return total_kv_bytes / static_cast<uint64_t>(decode_steps);
}

BenchCase make_l2_case(std::string id, std::string metric, std::string unit, std::string direction,
                       const BenchStats& stats, const CaseTelemetry& telemetry,
                       double pinned_ram_peak_mib, std::optional<double> sla_limit = std::nullopt,
                       std::optional<double> mbu_pct = std::nullopt) {
    BenchCase bench_case;
    bench_case.id = std::move(id);
    bench_case.level = "L2";
    bench_case.suite = "engine";
    bench_case.metric = std::move(metric);
    bench_case.unit = std::move(unit);
    bench_case.direction = std::move(direction);
    bench_case.stats = stats;
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = pinned_ram_peak_mib;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.sla_limit = sla_limit;
    bench_case.mbu_pct = mbu_pct;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

double current_pinned_peak_mib() noexcept {
    return static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
}

struct L2BenchRuntime {
    const GpuBenchContext& ctx;
    scheduler::PipeAEngineFacade& engine;
    const models::gemma4_12b::Gemma4_12bConfig& model_cfg;
    const std::vector<int32_t>& token_pool;
    const std::vector<sampling::LogitBiasEntry>& eos_suppress_bias;
    double gddr7_bw_gbs = 0.0;
    int warmup = kDefaultL2Warmup;
    int iters = kDefaultL2Iters;
    uint64_t next_request_id = 1ULL;
};

void run_prefill_case(L2BenchRuntime& rt, int prompt_len, std::vector<BenchCase>& out_cases) {
    const std::vector<int32_t> prompt =
        make_prompt_tokens(rt.token_pool, rt.engine.dialect().bos_token_id, prompt_len,
                           static_cast<uint64_t>(prompt_len));

    auto run_once = [&](bool verify_cold) -> double {
        check_status(rt.engine.clear_cache(), "clear_cache");
        const scheduler::EngineMetrics before = rt.engine.metrics();

        scheduler::GenerationRequest req{};
        req.request_id = rt.next_request_id++;
        req.prompt_tokens = prompt;
        req.max_new_tokens = 1;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = false;

        int emitted = 0;
        const auto t0 = std::chrono::steady_clock::now();
        check_status(rt.engine.submit(req), "submit(prefill)");
        check_status(rt.engine.run_until_idle([&](const scheduler::StepEvent& ev) {
            check_status(ev.status, "prefill StepEvent");
            ++emitted;
        }),
                     "run_until_idle(prefill)");
        const auto t1 = std::chrono::steady_clock::now();

        if (emitted != 1) {
            throw BenchError(
                std::format("pp{} expected 1 emitted token, got {}", prompt_len, emitted));
        }
        if (verify_cold) {
            const scheduler::EngineMetrics after = rt.engine.metrics();
            if (after.prefix_cache_hit_tokens != before.prefix_cache_hit_tokens) {
                throw BenchError(
                    std::format("pp{} expected cold prefill with 0 prefix cache hits", prompt_len));
            }
        }
        return std::chrono::duration<double>(t1 - t0).count();
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_once(false);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 prefill");

    std::vector<double> tok_s_samples;
    std::vector<double> ttft_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    ttft_samples.reserve(static_cast<size_t>(rt.iters));

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const double elapsed_sec = run_once(true);
        window.sample_peak();
        ttft_samples.push_back(elapsed_sec * 1e3);
        tok_s_samples.push_back(static_cast<double>(prompt_len) / std::max(elapsed_sec, 1e-12));
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib();
    check_status(rt.engine.clear_cache(), "clear_cache");

    out_cases.push_back(make_l2_case(std::format("l2_pp{}_tok_s", prompt_len), "prefill_throughput",
                                     "tok/s", "higher_is_better", compute_stats(tok_s_samples),
                                     telemetry, pinned_mib));
    out_cases.push_back(make_l2_case(std::format("l2_pp{}_ttft_ms", prompt_len), "ttft", "ms",
                                     "lower_is_better", compute_stats(ttft_samples), telemetry,
                                     pinned_mib));
}

void run_cached_prefill_case(L2BenchRuntime& rt, std::vector<BenchCase>& out_cases) {
    check_status(rt.engine.clear_cache(), "clear_cache");
    const std::vector<int32_t> shared_prefix = make_prompt_tokens(
        rt.token_pool, rt.engine.dialect().bos_token_id, kL2CachedPrefixLen, 0xC4C4E001ULL);

    auto make_prompt = [&](uint64_t suffix_seed) {
        std::vector<int32_t> prompt = shared_prefix;
        const std::vector<int32_t> suffix =
            make_suffix_tokens(rt.token_pool, kL2CachedSuffixLen, suffix_seed);
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        return prompt;
    };

    // Prime the 4096-token prefix once (keeping Prefix Cache populated).
    {
        scheduler::GenerationRequest prime_req{};
        prime_req.request_id = rt.next_request_id++;
        prime_req.prompt_tokens = make_prompt(0ULL);
        prime_req.max_new_tokens = 1;
        prime_req.sampling.temperature = 0.0F;
        prime_req.reasoning.enable_thinking = false;
        check_status(rt.engine.submit(prime_req), "submit(pp4096_cached prime)");
        check_status(rt.engine.run_until_idle([](const scheduler::StepEvent& ev) {
            check_status(ev.status, "pp4096_cached prime StepEvent");
        }),
                     "run_until_idle(pp4096_cached prime)");
    }

    auto run_cached_once = [&](uint64_t suffix_seed) -> double {
        const scheduler::EngineMetrics before = rt.engine.metrics();
        scheduler::GenerationRequest req{};
        req.request_id = rt.next_request_id++;
        req.prompt_tokens = make_prompt(suffix_seed);
        req.max_new_tokens = 1;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = false;

        int emitted = 0;
        const auto t0 = std::chrono::steady_clock::now();
        check_status(rt.engine.submit(req), "submit(pp4096_cached)");
        check_status(rt.engine.run_until_idle([&](const scheduler::StepEvent& ev) {
            check_status(ev.status, "pp4096_cached StepEvent");
            ++emitted;
        }),
                     "run_until_idle(pp4096_cached)");
        const auto t1 = std::chrono::steady_clock::now();

        const scheduler::EngineMetrics after = rt.engine.metrics();
        const uint64_t hit_tokens = after.prefix_cache_hit_tokens - before.prefix_cache_hit_tokens;
        if (emitted != 1) {
            throw BenchError(
                std::format("pp4096_cached expected 1 emitted token, got {}", emitted));
        }
        if (hit_tokens == 0ULL) {
            throw BenchError("pp4096_cached expected prefix_hit_tokens > 0, got 0");
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    uint64_t suffix_seed = 1ULL;
    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_cached_once(suffix_seed++);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 cached prefill");

    std::vector<double> ttft_samples;
    ttft_samples.reserve(static_cast<size_t>(rt.iters));
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        ttft_samples.push_back(run_cached_once(suffix_seed++));
        window.sample_peak();
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib();
    check_status(rt.engine.clear_cache(), "clear_cache");

    out_cases.push_back(make_l2_case("l2_pp4096_cached_ttft_ms", "ttft_cached", "ms",
                                     "lower_is_better", compute_stats(ttft_samples), telemetry,
                                     pinned_mib));
}

struct DecodePassStats {
    double tok_s = 0.0;
    double graph_hits_pct = 0.0;
};

void run_decode_case(L2BenchRuntime& rt, const DecodeWorkload& workload,
                     std::vector<BenchCase>& out_cases) {
    const int gen_tokens = workload.gen_tokens;
    const int batch_size = workload.batch_size;

    // Give each concurrent sequence a distinct prompt so B > 1 exercises independent KV histories.
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
        const uint64_t seed =
            0xDEC0DE00ULL + (static_cast<uint64_t>(gen_tokens) << 8U) + static_cast<uint64_t>(b);
        prompts.push_back(make_prompt_tokens(rt.token_pool, rt.engine.dialect().bos_token_id,
                                             kL2DecodePromptLen, seed));
    }

    auto run_pass = [&](std::vector<double>* itl_out) -> DecodePassStats {
        check_status(rt.engine.clear_cache(), "clear_cache");
        for (int b = 0; b < batch_size; ++b) {
            scheduler::GenerationRequest req{};
            req.request_id = rt.next_request_id++;
            req.prompt_tokens = prompts[static_cast<size_t>(b)];
            // Prefill emits 1 token (TTFT); gen_tokens additional steps run in sustained decode.
            req.max_new_tokens = gen_tokens + 1;
            req.sampling.temperature = 0.0F;
            req.sampling.logit_bias = rt.eos_suppress_bias;
            req.reasoning.enable_thinking = false;
            check_status(rt.engine.submit(req), "submit(decode)");
        }

        const scheduler::EngineMetrics prefill_before = rt.engine.metrics();
        int prefill_emitted = 0;
        while (prefill_emitted < batch_size) {
            check_status(rt.engine.step([&](const scheduler::StepEvent& ev) {
                check_status(ev.status, "decode-prefill StepEvent");
                if (ev.is_finished) {
                    throw BenchError("decode request finished prematurely during prefill");
                }
                ++prefill_emitted;
            }),
                         "step(decode prefill)");
        }

        const scheduler::EngineMetrics dec_before = rt.engine.metrics();
        if (dec_before.decode_steps != prefill_before.decode_steps) {
            throw BenchError("unexpected decode steps observed during prefill setup phase");
        }

        int decode_emitted = 0;
        int finished_count = 0;
        const auto t_dec_start = std::chrono::steady_clock::now();
        while (finished_count < batch_size) {
            int step_events = 0;
            const auto t_step0 = std::chrono::steady_clock::now();
            check_status(rt.engine.step([&](const scheduler::StepEvent& ev) {
                check_status(ev.status, "decode StepEvent");
                ++step_events;
                ++decode_emitted;
                if (ev.is_finished) {
                    ++finished_count;
                }
            }),
                         "step(decode)");
            const auto t_step1 = std::chrono::steady_clock::now();

            if (step_events != batch_size) {
                throw BenchError(std::format("{} expected {} events per decode step, got {}",
                                             workload.key, batch_size, step_events));
            }
            if (itl_out != nullptr) {
                itl_out->push_back(
                    std::chrono::duration<double, std::milli>(t_step1 - t_step0).count());
            }
        }
        const auto t_dec_end = std::chrono::steady_clock::now();
        const scheduler::EngineMetrics dec_after = rt.engine.metrics();

        const uint64_t decode_steps = dec_after.decode_steps - dec_before.decode_steps;
        if (decode_steps != static_cast<uint64_t>(gen_tokens) ||
            decode_emitted != (gen_tokens * batch_size)) {
            throw BenchError(std::format("{} expected {} decode steps ({} tokens), got {} ({})",
                                         workload.key, gen_tokens, gen_tokens * batch_size,
                                         decode_steps, decode_emitted));
        }

        const double dec_sec = std::chrono::duration<double>(t_dec_end - t_dec_start).count();
        const double tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12);
        const uint64_t graph_launches = dec_after.graph_launches - dec_before.graph_launches;
        const uint64_t eager_launches =
            dec_after.eager_decode_launches - dec_before.eager_decode_launches;
        const uint64_t total_launches = graph_launches + eager_launches;
        const double graph_hits_pct = (total_launches > 0ULL)
                                          ? (100.0 * static_cast<double>(graph_launches) /
                                             static_cast<double>(total_launches))
                                          : 0.0;
        return DecodePassStats{.tok_s = tok_s, .graph_hits_pct = graph_hits_pct};
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 decode");

    std::vector<double> tok_s_samples;
    std::vector<double> itl_samples;
    std::vector<double> graph_hits_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(gen_tokens));
    graph_hits_samples.reserve(static_cast<size_t>(rt.iters));

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const DecodePassStats pass = run_pass(&itl_samples);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        graph_hits_samples.push_back(pass.graph_hits_pct);
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib();
    check_status(rt.engine.clear_cache(), "clear_cache");

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    const scheduler::EngineModelInfo& info = rt.engine.model_info();
    const uint64_t active_kv_bytes_per_seq =
        compute_avg_active_kv_bytes_per_seq(rt.model_cfg, kL2DecodePromptLen, gen_tokens);
    const double mbu_pct = compute_l2_decode_mbu_pct(tok_s_stats.p50, rt.gddr7_bw_gbs,
                                                     info.active_weight_bytes_per_token,
                                                     active_kv_bytes_per_seq, batch_size);

    out_cases.push_back(make_l2_case(std::format("l2_tg{}_b{}_tok_s", gen_tokens, batch_size),
                                     "decode_throughput", "tok/s", "higher_is_better", tok_s_stats,
                                     telemetry, pinned_mib, std::nullopt, mbu_pct));
    out_cases.push_back(make_l2_case(std::format("l2_tg{}_b{}_itl_ms", gen_tokens, batch_size),
                                     "itl", "ms", "lower_is_better", itl_stats, telemetry,
                                     pinned_mib));

    if (gen_tokens == 512 && batch_size == 1) {
        const double ceiling_tok_s = compute_decode_ceiling_tok_s(
            rt.gddr7_bw_gbs, info.active_weight_bytes_per_token + active_kv_bytes_per_seq);
        out_cases.push_back(make_l2_case("l2_tg512_b1_decode_ceiling_tok_s", "decode_ceiling",
                                         "tok/s", "higher_is_better",
                                         compute_stats({ceiling_tok_s}), telemetry, pinned_mib));
        out_cases.push_back(make_l2_case("l2_tg512_b1_graph_hits_pct", "graph_hits", "%",
                                         "higher_is_better", compute_stats(graph_hits_samples),
                                         telemetry, pinned_mib, kL2GraphHitsSlaPct));
    }
}

} // namespace

BenchResult run_l2_bench(const BenchCliOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL2Iters) {
        throw std::invalid_argument("L2 benchmarks require iters >= 5");
    }
    if (options.model_id != "gemma4:12b-it-qat") {
        throw std::invalid_argument(std::format("unsupported L2 model '{}'", options.model_id));
    }
    if (options.file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }
    if (options.chunk_size <= 0) {
        throw std::invalid_argument("chunk_size must be > 0");
    }

    const scheduler::SwaPagingMode swa_paging = parse_swa_paging(options.swa_paging);
    const scheduler::SamplingTailMode sampling_tail = parse_sampling_tail(options.sampling_tail);
    const scheduler::DecodeStagingMode staging_mode = parse_staging_mode(options.staging_mode);

    const auto filter_res = parse_l2_case_filter(options.case_filter);
    if (!filter_res.ok()) {
        throw std::invalid_argument(filter_res.error);
    }
    const std::vector<std::string>& selected_cases = *filter_res.value;
    auto is_enabled = [&](std::string_view key) noexcept {
        return selected_cases.empty() ||
               std::ranges::find(selected_cases, key) != selected_cases.end();
    };

    const std::filesystem::path warp_path(options.file_path);
    auto opened = WarpFile::open(warp_path);
    if (!opened.ok()) {
        throw BenchError(
            std::format("failed to open .warp file '{}': {}", options.file_path, opened.error));
    }
    const WarpFile& warp_file = *opened.value;
    const std::string model_sha256 = warp_file.header_sha256_hex();

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        throw BenchError(std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        throw BenchError(std::format("failed to load .warp tokenizer: {}", vocab_res.error));
    }
    auto cfg_res = models::gemma4_12b::parse_gemma4_12b_config(*meta_res.value, *vocab_res.value);
    if (!cfg_res.ok()) {
        throw BenchError(std::format("failed to parse Gemma 4 12B config: {}", cfg_res.error));
    }
    const models::gemma4_12b::Gemma4_12bConfig model_cfg = std::move(*cfg_res.value);

    // Probe live GPU roofline and snapshot pre-model VRAM baseline before engine creation.
    GpuBenchContext ctx(options.device_index);
    PinnedHostMemory::global(ctx.probe_res.max_pinned_ram_budget_bytes).reset_peak();

    models::gemma4_12b::Gemma4_12bOptions engine_opts{};
    engine_opts.warp_path = warp_path;
    engine_opts.device_index = options.device_index;
    engine_opts.force_tied_bf16_lm_head = options.tied_bf16_lm_head;
    engine_opts.scheduler = scheduler::SchedulerConfig{
        .max_batch = kL2MaxBatch,
        .max_context_tokens = kL2MaxContextTokens,
        .max_chunk_tokens = options.chunk_size,
        .eval_lm_head_micro_batch = kL2EvalMicroBatch,
        .enable_prefix_cache = true,
        .enable_cuda_graphs = true,
        .swa_paging_mode = swa_paging,
        .staging_mode = staging_mode,
        .sampling_tail_mode = sampling_tail,
    };

    auto engine_res = models::gemma4_12b::create_gemma4_12b_engine(engine_opts);
    if (!engine_res.ok()) {
        throw BenchError(std::format("create_gemma4_12b_engine failed: {}", engine_res.error));
    }
    std::unique_ptr<scheduler::PipeAEngineFacade> engine = std::move(*engine_res.value);

    BenchResult result = ctx.make_result();
    result.model_id = engine->model_info().model_id;
    result.model_sha256 = model_sha256;

    const std::vector<int32_t> token_pool =
        build_safe_token_pool(engine->model_info().vocab_size, engine->dialect());
    const std::vector<sampling::LogitBiasEntry> eos_suppress_bias =
        build_eos_suppress_bias(engine->dialect(), engine->model_info().vocab_size);

    L2BenchRuntime rt{
        .ctx = ctx,
        .engine = *engine,
        .model_cfg = model_cfg,
        .token_pool = token_pool,
        .eos_suppress_bias = eos_suppress_bias,
        .gddr7_bw_gbs = result.prober_roofline->gddr7_bw_gbs,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    for (const PrefillWorkload& prefill : kPrefillWorkloads) {
        if (is_enabled(prefill.key)) {
            run_prefill_case(rt, prefill.prompt_len, result.cases);
        }
    }
    if (is_enabled("pp4096_cached")) {
        run_cached_prefill_case(rt, result.cases);
    }
    for (const DecodeWorkload& decode : kDecodeWorkloads) {
        if (is_enabled(decode.key)) {
            run_decode_case(rt, decode, result.cases);
        }
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
