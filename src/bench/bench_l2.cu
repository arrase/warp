#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "warp.h"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_runtime.h>
#include <llguidance.h>
#include <poll.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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
inline constexpr int kL2Gemma26bMaxBatch = 2;
inline constexpr int kL2MaxContextTokens = 36864;
inline constexpr int kL2ChunkSize = 512;
inline constexpr int kL2EvalMicroBatch = 16;
inline constexpr int kL2DecodePromptLen = 128;
inline constexpr int kL2CachedPrefixLen = 3968; // 62 * 64 aligned prefix super-blocks
inline constexpr int kL2CachedSuffixLen = 128;
inline constexpr int kL2LlgTargetTokens = 128;
inline constexpr int kL2LlgMinTokens = 64;
inline constexpr int kL2SpecGenTokens = 256;
inline constexpr uint64_t kSpecBurstWindowNs =
    500'000ULL; // 0.5 ms groups tokens from 1 verify step
inline constexpr uint32_t kL2HotReconfigBaseBatch = 4U;
inline constexpr uint32_t kL2HotReconfigAltBatch = 2U;
inline constexpr uint32_t kL2HotReconfigBaseCtx = 8192U;
inline constexpr uint32_t kL2HotReconfigExpandCtx = 16384U;
inline constexpr int kL2HotReconfigVerifyPromptLen = 64;
inline constexpr uint32_t kL2HotReconfigVerifyGenTokens = 8U;
inline constexpr double kL2GraphHitsSlaPct = 99.0;
inline constexpr float kL2EosSuppressBias = -1000.0F;
inline constexpr int32_t kSafeTokenPoolStart = 1000;
inline constexpr size_t kSafeTokenPoolSize = 4096U;
inline constexpr int kEventPollTimeoutMs = 120000;
inline constexpr uint32_t kDrainBatchCap = 64U;
inline constexpr uint32_t kPplxL2MaxContextTokens = 32768U;
inline constexpr uint32_t kPplxReadoutClasses = 255U;
inline constexpr int32_t kPplxSeparatorTokenId = 248061;
inline constexpr int32_t kPplxMarkerTokenId = 248062;
inline constexpr int kPplxMinShortWarmup = 3;
inline constexpr int kPplxMinShortIters = 15;
inline constexpr int kPplxMultiQuestions = 8;
inline constexpr int kPplxMultiCtxTokens = 512;
inline constexpr int kPplxMultiQuestionTokens = 64;
inline constexpr int kPplxCoexistGenPromptLen = 128;
inline constexpr int kPplxCoexistGenTokens = 64;
inline constexpr uint32_t kPplxCoexistMaxContext = 4096U;
inline constexpr uint32_t kL2MediaImageWidth = 960U;
inline constexpr uint32_t kL2MediaImageHeight = 672U;
inline constexpr uint32_t kL2MediaImageSoftTokens = 280U;
inline constexpr uint32_t kL2MediaAudio30sSamples = 480000U;
inline constexpr uint32_t kL2MediaAudio30sSoftTokens = 750U;
inline constexpr int kL2MediaPrefixTextTokens = 8;
inline constexpr int kL2MediaMidTextTokens = 4;
inline constexpr int kL2MediaSuffixTextTokens = 8;
inline constexpr uint32_t kEmbg2MaxBatch = 64U;
inline constexpr uint32_t kEmbg2MaxContext = 2048U;
inline constexpr uint32_t kEmbg2EmbedDim = 768U;
inline constexpr double kEmbg2P0UltraSlaMs = 2.0;
inline constexpr int kEmbg2MinShortWarmup = 3;
inline constexpr int kEmbg2MinShortIters = 20;
inline constexpr int kEmbg2MinBatchIters = 10;
inline constexpr int kEmbg2MinCoexistIters = 16;
inline constexpr uint32_t kEmbg2AudioMelBins = 128U;
inline constexpr uint32_t kEmbg2AudioMel1s = 99U;
inline constexpr uint32_t kEmbg2AudioMel10s = 999U;
inline constexpr uint32_t kEmbg2AudioMel30s = 2999U;
inline constexpr int kEmbg2CoexistGenPromptLen = 128;
inline constexpr uint32_t kEmbg2CoexistGenTokens = 24U;
inline constexpr uint32_t kEmbg2CoexistChunkTokens = 256U;
inline constexpr uint64_t kEmbg2CoexistPipeAReqBase = 0x10000000ULL;
inline constexpr uint32_t kQwen4Vision4096Side = 1024U;
inline constexpr uint32_t kQwen4Vision4096SoftTokens = 1024U;
inline constexpr uint32_t kQwen4Vision65536Side = 4096U;
inline constexpr uint32_t kQwen4Vision65536SoftTokens = 16384U;
inline constexpr int kQwen4Ctx32kPromptLen = 32768;
inline constexpr int kQwen4Ctx32kGenTokens = 128;

struct DecodeWorkload {
    std::string_view key;
    int gen_tokens = 0;
    int batch_size = 1;
};

struct PrefillWorkload {
    std::string_view key;
    int prompt_len = 0;
};

struct LlgWorkload {
    std::string_view key;
    const char* grammar_kind = nullptr;
    std::string_view prompt_marked;
    std::string_view grammar;
    std::string_view speedup_ref_key = {};
    bool emit_spec_extras = false;
};

struct CorpusDecodeWorkload {
    std::string_view key;
    int gen_tokens = kL2SpecGenTokens;
    int batch_size = 1;
    std::array<std::string_view, 2U> prompts_marked{};
    bool speculative_on = false;
    std::string_view speedup_ref_key = {};
};

constexpr std::string_view kL2ProsePrompt =
    "\xFF<bos>\xFF<|turn>user\n"
    "Write a thorough systems engineering technical note explaining how virtual memory management "
    "with 2 MiB physical page pools, paged KV caches, and radix prefix trees reduces memory "
    "fragmentation and improves time-to-first-token in modern LLM inference engines. Cover virtual "
    "address reservation, copy-on-write block sharing, sliding-window ring buffers, and cache "
    "eviction policies in clear, structured paragraphs.\xFF<turn|>\n"
    "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";

constexpr std::string_view kL2CodePrompt0 =
    "\xFF<bos>\xFF<|turn>user\n"
    "Implement a complete, self-contained C++20 lock-free single-producer single-consumer (SPSC) "
    "ring buffer template class SpscRing<T, Capacity> with cache-line-aligned head and tail "
    "atomics, acquire/release memory ordering, try_push, try_pop, try_push_batch, try_pop_batch, "
    "and a concise unit test verifying FIFO ordering and wraparound behavior.\xFF<turn|>\n"
    "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";

constexpr std::string_view kL2CodePrompt1 =
    "\xFF<bos>\xFF<|turn>user\n"
    "Implement a clean Python 3.12 async HTTP client and token-bucket rate limiter using asyncio "
    "with exponential backoff, jitter, per-endpoint concurrency semaphores, structured latency "
    "percentile tracking (p50, p95, p99), and complete type annotations.\xFF<turn|>\n"
    "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";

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

constexpr std::string_view kL2LlgJsonPrompt =
    "\xFF<bos>\xFF<|turn>user\n"
    "Output a JSON catalog of 5 European cities with country, population_k, and nested weather "
    "(temp_c, condition).\xFF<turn|>\n"
    "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";

constexpr std::string_view kL2LlgJsonSchema =
    R"({"type":"object","properties":{"region":{"type":"string","minLength":3,"maxLength":32},)"
    R"("cities":{"type":"array","minItems":4,"maxItems":6,"items":{"type":"object","properties":{)"
    R"("name":{"type":"string","minLength":2,"maxLength":24},)"
    R"("country":{"type":"string","minLength":2,"maxLength":24},)"
    R"("population_k":{"type":"integer","minimum":100,"maximum":20000},)"
    R"("weather":{"type":"object","properties":{)"
    R"("temp_c":{"type":"integer","minimum":-30,"maximum":50},)"
    R"("condition":{"type":"string","enum":["sunny","cloudy","rainy","windy"]}},)"
    R"("required":["temp_c","condition"],"additionalProperties":false}},)"
    R"("required":["name","country","population_k","weather"],"additionalProperties":false}}},)"
    R"("required":["region","cities"],"additionalProperties":false})";

constexpr std::string_view kL2LlgToolsPrompt =
    "\xFF<bos>\xFF<|turn>system\n"
    "\xFF<|tool>declaration:search_flights{description:\xFF<|\"|>Search flights between two "
    "cities\xFF<|\"|>,parameters:{properties:{cabin:{description:\xFF<|\"|>Cabin "
    "class\xFF<|\"|>,enum:[\xFF<|\"|>economy\xFF<|\"|>,\xFF<|\"|>business\xFF<|\"|>,"
    "\xFF<|\"|>first\xFF<|\"|>],type:\xFF<|\"|>STRING\xFF<|\"|>},date:{description:"
    "\xFF<|\"|>Travel date\xFF<|\"|>,type:\xFF<|\"|>STRING\xFF<|\"|>},destination:{description:"
    "\xFF<|\"|>Destination city\xFF<|\"|>,type:\xFF<|\"|>STRING\xFF<|\"|>},origin:{description:"
    "\xFF<|\"|>Origin city\xFF<|\"|>,type:\xFF<|\"|>STRING\xFF<|\"|>},passengers:{description:"
    "\xFF<|\"|>Passenger count\xFF<|\"|>,type:\xFF<|\"|>INTEGER\xFF<|\"|>}},required:["
    "\xFF<|\"|>cabin\xFF<|\"|>,\xFF<|\"|>date\xFF<|\"|>,\xFF<|\"|>destination\xFF<|\"|>,"
    "\xFF<|\"|>origin\xFF<|\"|>,\xFF<|\"|>passengers\xFF<|\"|>],type:\xFF<|\"|>OBJECT\xFF<|\"|>}}"
    "\xFF<tool|>"
    "\xFF<|tool>declaration:book_hotel{description:\xFF<|\"|>Book a hotel stay\xFF<|\"|>,"
    "parameters:{properties:{check_in:{description:\xFF<|\"|>Check-in date\xFF<|\"|>,type:"
    "\xFF<|\"|>STRING\xFF<|\"|>},city:{description:\xFF<|\"|>Hotel city\xFF<|\"|>,type:"
    "\xFF<|\"|>STRING\xFF<|\"|>},guests:{description:\xFF<|\"|>Guest count\xFF<|\"|>,type:"
    "\xFF<|\"|>INTEGER\xFF<|\"|>},nights:{description:\xFF<|\"|>Night count\xFF<|\"|>,type:"
    "\xFF<|\"|>INTEGER\xFF<|\"|>},wifi:{description:\xFF<|\"|>Require wifi\xFF<|\"|>,type:"
    "\xFF<|\"|>BOOLEAN\xFF<|\"|>}},required:[\xFF<|\"|>check_in\xFF<|\"|>,\xFF<|\"|>city\xFF<|\"|>,"
    "\xFF<|\"|>guests\xFF<|\"|>,\xFF<|\"|>nights\xFF<|\"|>,\xFF<|\"|>wifi\xFF<|\"|>],type:"
    "\xFF<|\"|>OBJECT\xFF<|\"|>}}\xFF<tool|>\xFF<turn|>\n"
    "\xFF<|turn>user\n"
    "Plan a 3-city business trip across Madrid, Paris, and Berlin: emit flight searches and hotel "
    "bookings for the legs.\xFF<turn|>\n"
    "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";

constexpr std::string_view kL2LlgToolsLark =
    "start: tool_call{3,4}\n"
    "tool_call: flight_call | hotel_call\n"
    "flight_call: <[48]> \"call:search_flights{cabin:\" cabin \",date:\" raw_str "
    "\",destination:\" raw_str \",origin:\" raw_str \",passengers:\" INT \"}\" <[49]>\n"
    "hotel_call: <[48]> \"call:book_hotel{check_in:\" raw_str \",city:\" raw_str "
    "\",guests:\" INT \",nights:\" INT \",wifi:\" BOOL \"}\" <[49]>\n"
    "cabin: <[52]> CABIN_VAL <[52]>\n"
    "raw_str: <[52]> RAW_TEXT <[52]>\n"
    "CABIN_VAL: \"economy\" | \"business\" | \"first\"\n"
    "RAW_TEXT: /(.|\\n){1,64}/\n"
    "INT: /[1-9][0-9]{0,2}/\n"
    "BOOL: \"true\" | \"false\"\n";

constexpr auto kLlgWorkloads = std::to_array<LlgWorkload>({
    {
        .key = "tg128_b1_llg_json",
        .grammar_kind = "json_schema",
        .prompt_marked = kL2LlgJsonPrompt,
        .grammar = kL2LlgJsonSchema,
    },
    {
        .key = "tg128_b1_llg_tools",
        .grammar_kind = "lark",
        .prompt_marked = kL2LlgToolsPrompt,
        .grammar = kL2LlgToolsLark,
    },
});

constexpr auto kGemma26bDecodeWorkloads = std::to_array<DecodeWorkload>({
    {.key = "tg128_b1", .gen_tokens = 128, .batch_size = 1},
    {.key = "tg128_b2", .gen_tokens = 128, .batch_size = 2},
});

constexpr auto kSpecCorpusOffWorkloads = std::to_array<CorpusDecodeWorkload>({
    {
        .key = "tg256_b1_prose_off",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2ProsePrompt, {}},
        .speculative_on = false,
    },
    {
        .key = "tg256_b1_code_off",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2CodePrompt0, {}},
        .speculative_on = false,
    },
});

constexpr auto kSpecCorpusOnWorkloads12b = std::to_array<CorpusDecodeWorkload>({
    {
        .key = "tg256_b1_prose_mtp",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2ProsePrompt, {}},
        .speculative_on = true,
        .speedup_ref_key = "tg256_b1_prose_off",
    },
    {
        .key = "tg256_b1_code_mtp",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2CodePrompt0, {}},
        .speculative_on = true,
        .speedup_ref_key = "tg256_b1_code_off",
    },
});

constexpr auto kSpecCorpusOnWorkloads26b = std::to_array<CorpusDecodeWorkload>({
    {
        .key = "tg256_b1_prose_mtp",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2ProsePrompt, {}},
        .speculative_on = true,
        .speedup_ref_key = "tg256_b1_prose_off",
    },
    {
        .key = "tg256_b1_code_mtp",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 1,
        .prompts_marked = {kL2CodePrompt0, {}},
        .speculative_on = true,
        .speedup_ref_key = "tg256_b1_code_off",
    },
    {
        .key = "tg256_b2_code_mtp",
        .gen_tokens = kL2SpecGenTokens,
        .batch_size = 2,
        .prompts_marked = {kL2CodePrompt0, kL2CodePrompt1},
        .speculative_on = true,
    },
});

constexpr LlgWorkload kLlgJsonOffWorkload{
    .key = "tg128_b1_llg_json_off",
    .grammar_kind = "json_schema",
    .prompt_marked = kL2LlgJsonPrompt,
    .grammar = kL2LlgJsonSchema,
    .emit_spec_extras = true,
};

constexpr LlgWorkload kLlgJsonMtpWorkload12b{
    .key = "tg128_b1_llg_json_mtp",
    .grammar_kind = "json_schema",
    .prompt_marked = kL2LlgJsonPrompt,
    .grammar = kL2LlgJsonSchema,
    .speedup_ref_key = "tg128_b1_llg_json",
    .emit_spec_extras = true,
};

constexpr LlgWorkload kLlgJsonMtpWorkload26b{
    .key = "tg128_b1_llg_json_mtp",
    .grammar_kind = "json_schema",
    .prompt_marked = kL2LlgJsonPrompt,
    .grammar = kL2LlgJsonSchema,
    .speedup_ref_key = "tg128_b1_llg_json_off",
    .emit_spec_extras = true,
};

struct WarpEngineDeleter {
    void operator()(warp_engine_t* engine) const noexcept { (void)warp_engine_destroy(engine); }
};
using UniqueWarpEngine = std::unique_ptr<warp_engine_t, WarpEngineDeleter>;

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

struct LlgMatcherDeleter {
    void operator()(LlgMatcher* matcher) const noexcept { llg_free_matcher(matcher); }
};
using UniqueLlgMatcher = std::unique_ptr<LlgMatcher, LlgMatcherDeleter>;

void check_status(warp_status_t st, std::string_view context) {
    if (st != WARP_OK) {
        throw BenchError(std::format("{} failed: {} ({})", context, warp_status_message(st),
                                     static_cast<int>(st)));
    }
}

[[nodiscard]] warp_engine_metrics_t query_metrics(warp_engine_t* engine) {
    warp_engine_metrics_t m{};
    m.struct_size = sizeof(warp_engine_metrics_t);
    check_status(warp_engine_metrics(engine, &m), "warp_engine_metrics");
    return m;
}

[[nodiscard]] double current_pinned_peak_mib(warp_engine_t* engine) {
    return static_cast<double>(query_metrics(engine).pinned_ram_peak_bytes) / kBytesPerMib;
}

[[nodiscard]] warp_model_info_t query_model_info_by_id(warp_engine_t* engine,
                                                       std::string_view target_id) {
    std::array<warp_model_info_t, 8U> infos{};
    for (warp_model_info_t& info : infos) {
        info.struct_size = sizeof(warp_model_info_t);
    }
    uint32_t count = 0U;
    check_status(
        warp_models_query(engine, infos.data(), static_cast<uint32_t>(infos.size()), &count),
        "warp_models_query");
    for (uint32_t i = 0U; i < count; ++i) {
        if (std::string_view(infos[i].model_id) == target_id) {
            return infos[i];
        }
    }
    throw BenchError(std::format("warp_models_query did not find model '{}'", target_id));
}

[[nodiscard]] uint64_t sat_sub_u64_local(uint64_t a, uint64_t b) noexcept {
    return (a >= b) ? (a - b) : 0ULL;
}

struct MetricsDeltaAccumulator {
    uint64_t spec_draft_tokens = 0ULL;
    uint64_t spec_accepted_tokens = 0ULL;
    uint64_t spec_verify_steps = 0ULL;
    uint64_t spec_suffix_hits = 0ULL;
    uint64_t spec_drafter_time_us = 0ULL;
    uint64_t moe_gpu_time_us = 0ULL;
    uint64_t moe_cpu_time_us = 0ULL;
    uint64_t moe_cold_experts = 0ULL;
    uint64_t gdn_snapshots_evacuated = 0ULL;
    uint64_t gdn_snapshots_restored = 0ULL;
    uint64_t gdn_snapshots_evicted = 0ULL;

    void add_delta(const warp_engine_metrics_t& before,
                   const warp_engine_metrics_t& after) noexcept {
        spec_draft_tokens +=
            sat_sub_u64_local(after.spec_draft_tokens_total, before.spec_draft_tokens_total);
        spec_accepted_tokens +=
            sat_sub_u64_local(after.spec_accepted_tokens_total, before.spec_accepted_tokens_total);
        spec_verify_steps +=
            sat_sub_u64_local(after.spec_verify_steps_total, before.spec_verify_steps_total);
        spec_suffix_hits +=
            sat_sub_u64_local(after.spec_suffix_hits_total, before.spec_suffix_hits_total);
        spec_drafter_time_us +=
            sat_sub_u64_local(after.spec_drafter_time_us, before.spec_drafter_time_us);
        moe_gpu_time_us += sat_sub_u64_local(after.moe_gpu_time_us, before.moe_gpu_time_us);
        moe_cpu_time_us += sat_sub_u64_local(after.moe_cpu_time_us, before.moe_cpu_time_us);
        moe_cold_experts +=
            sat_sub_u64_local(after.moe_cold_experts_total, before.moe_cold_experts_total);
        gdn_snapshots_evacuated += sat_sub_u64_local(after.gdn_snapshots_evacuated_total,
                                                     before.gdn_snapshots_evacuated_total);
        gdn_snapshots_restored += sat_sub_u64_local(after.gdn_snapshots_restored_total,
                                                    before.gdn_snapshots_restored_total);
        gdn_snapshots_evicted += sat_sub_u64_local(after.gdn_snapshots_evicted_total,
                                                   before.gdn_snapshots_evicted_total);
    }
};

struct RequestBurstItlTracker {
    uint64_t prev_burst_end_ns = 0ULL;
    uint64_t burst_start_ns = 0ULL;
    uint64_t burst_end_ns = 0ULL;
    int burst_count = 0;

    void on_prefill_token(uint64_t ts_ns) noexcept {
        prev_burst_end_ns = ts_ns;
        burst_start_ns = 0ULL;
        burst_end_ns = 0ULL;
        burst_count = 0;
    }

    void flush(std::vector<double>* itl_out) {
        if (burst_count <= 0) {
            return;
        }
        const double dt_ms = (burst_end_ns > prev_burst_end_ns)
                                 ? (static_cast<double>(burst_end_ns - prev_burst_end_ns) / 1e6)
                                 : 1e-6;
        if (itl_out != nullptr) {
            const double per_tok_ms = dt_ms / static_cast<double>(burst_count);
            for (int i = 0; i < burst_count; ++i) {
                itl_out->push_back(per_tok_ms);
            }
        }
        prev_burst_end_ns = burst_end_ns;
        burst_count = 0;
    }

    void on_decode_token(uint64_t ts_ns, std::vector<double>* itl_out) {
        if (burst_count == 0) {
            burst_start_ns = ts_ns;
            burst_end_ns = ts_ns;
            burst_count = 1;
            return;
        }
        if (ts_ns <= burst_start_ns + kSpecBurstWindowNs) {
            burst_end_ns = std::max(burst_end_ns, ts_ns);
            ++burst_count;
            return;
        }
        flush(itl_out);
        burst_start_ns = ts_ns;
        burst_end_ns = ts_ns;
        burst_count = 1;
    }
};

[[nodiscard]] bool read_i32_field(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

void read_i32_list(const nlohmann::json& obj, std::string_view key, std::vector<int32_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return;
    }
    if (it->is_number_integer()) {
        out.push_back(static_cast<int32_t>(it->get<int64_t>()));
        return;
    }
    if (!it->is_array()) {
        return;
    }
    out.reserve(it->size());
    for (const nlohmann::json& item : *it) {
        if (item.is_number_integer()) {
            out.push_back(static_cast<int32_t>(item.get<int64_t>()));
        }
    }
}

struct L2MetaInfo {
    int32_t bos_token_id = -1;
    int32_t pad_token_id = -1;
    int32_t boi_token_id = -1;
    int32_t image_token_id = -1;
    int32_t eoi_token_id = -1;
    int32_t boa_token_id = -1;
    int32_t audio_token_id = -1;
    int32_t eoa_token_id = -1;
    std::vector<int32_t> eos_token_ids;
    std::vector<int32_t> suppress_token_ids;
    std::unordered_set<int32_t> special_token_ids;
    int sliding_window = 0;
    uint64_t swa_bytes_per_token = 0ULL;
    int qsa_topk_tokens = 0;
    uint64_t qsa_indexer_bytes_per_token = 0ULL;
};

[[nodiscard]] L2MetaInfo parse_l2_meta_info(std::string_view meta_json_text,
                                            std::string_view tokenizer_json_text) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        throw BenchError("failed to parse .warp meta JSON object");
    }
    const auto hf_it = meta.find("hf_config");
    if (hf_it == meta.end() || !hf_it->is_object()) {
        throw BenchError(".warp meta missing hf_config object");
    }
    const nlohmann::json& hf_cfg = *hf_it;
    const nlohmann::json& text_cfg =
        (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
            ? hf_cfg["text_config"]
            : hf_cfg;
    const nlohmann::json empty_obj = nlohmann::json::object();
    const nlohmann::json& gen_cfg =
        (meta.contains("generation_config") && meta["generation_config"].is_object())
            ? meta["generation_config"]
            : empty_obj;

    L2MetaInfo info{};
    if (!read_i32_field(gen_cfg, "bos_token_id", info.bos_token_id)) {
        (void)read_i32_field(text_cfg, "bos_token_id", info.bos_token_id);
    }
    if (!read_i32_field(gen_cfg, "pad_token_id", info.pad_token_id)) {
        (void)read_i32_field(text_cfg, "pad_token_id", info.pad_token_id);
    }
    read_i32_list(gen_cfg, "eos_token_id", info.eos_token_ids);
    if (info.eos_token_ids.empty()) {
        read_i32_list(text_cfg, "eos_token_id", info.eos_token_ids);
    }
    read_i32_list(gen_cfg, "suppress_tokens", info.suppress_token_ids);

    if (const auto vis_it = meta.find("vision_config");
        vis_it != meta.end() && vis_it->is_object()) {
        if (!read_i32_field(*vis_it, "boi_token_id", info.boi_token_id)) {
            (void)read_i32_field(*vis_it, "vision_start_token_id", info.boi_token_id);
        }
        (void)read_i32_field(*vis_it, "image_token_id", info.image_token_id);
        if (!read_i32_field(*vis_it, "eoi_token_id", info.eoi_token_id)) {
            (void)read_i32_field(*vis_it, "vision_end_token_id", info.eoi_token_id);
        }
    }
    if (info.boi_token_id < 0) {
        (void)read_i32_field(hf_cfg, "vision_start_token_id", info.boi_token_id);
    }
    if (info.image_token_id < 0) {
        (void)read_i32_field(hf_cfg, "image_token_id", info.image_token_id);
    }
    if (info.eoi_token_id < 0) {
        (void)read_i32_field(hf_cfg, "vision_end_token_id", info.eoi_token_id);
    }
    if (const auto aud_it = meta.find("audio_config");
        aud_it != meta.end() && aud_it->is_object()) {
        (void)read_i32_field(*aud_it, "boa_token_id", info.boa_token_id);
        (void)read_i32_field(*aud_it, "audio_token_id", info.audio_token_id);
        (void)read_i32_field(*aud_it, "eoa_token_id", info.eoa_token_id);
    }

    int32_t sliding_window = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    if (read_i32_field(text_cfg, "sliding_window", sliding_window) && sliding_window > 0 &&
        read_i32_field(text_cfg, "num_key_value_heads", num_kv_heads) && num_kv_heads > 0 &&
        read_i32_field(text_cfg, "head_dim", head_dim) && head_dim > 0) {
        uint64_t swa_layers = 0ULL;
        if (const auto lt_it = text_cfg.find("layer_types");
            lt_it != text_cfg.end() && lt_it->is_array()) {
            for (const nlohmann::json& entry : *lt_it) {
                if (entry.is_string() && entry.get<std::string_view>() == "sliding_attention") {
                    ++swa_layers;
                }
            }
        }
        info.sliding_window = sliding_window;
        info.swa_bytes_per_token = swa_layers * 2ULL * static_cast<uint64_t>(num_kv_heads) *
                                   static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
    }

    int32_t idx_budget = 0;
    int32_t idx_compress = 0;
    int32_t idx_kv_heads = 0;
    int32_t idx_head_dim = 0;
    if (read_i32_field(text_cfg, "indexer_budget", idx_budget) && idx_budget > 0 &&
        read_i32_field(text_cfg, "indexer_compress_ratio", idx_compress) && idx_compress > 0 &&
        read_i32_field(text_cfg, "indexer_kv_heads", idx_kv_heads) && idx_kv_heads > 0 &&
        read_i32_field(text_cfg, "indexer_head_dim", idx_head_dim) && idx_head_dim > 0) {
        uint64_t qsa_layers = 0ULL;
        if (const auto lt_it = text_cfg.find("layer_types");
            lt_it != text_cfg.end() && lt_it->is_array()) {
            for (const nlohmann::json& entry : *lt_it) {
                if (entry.is_string()) {
                    const std::string_view kind = entry.get<std::string_view>();
                    if (kind == "full_attention" || kind == "indexed_attention") {
                        ++qsa_layers;
                    }
                }
            }
        }
        info.qsa_topk_tokens = idx_budget;
        const uint64_t group_bytes = static_cast<uint64_t>(idx_kv_heads) *
                                     static_cast<uint64_t>(idx_head_dim) * sizeof(uint16_t);
        info.qsa_indexer_bytes_per_token =
            qsa_layers * (group_bytes / static_cast<uint64_t>(idx_compress));
    }

    const bool is_tiktoken = meta.contains("tokenizer_format") &&
                             meta["tokenizer_format"].is_string() &&
                             meta["tokenizer_format"].get_ref<const std::string&>() == "tiktoken";
    if (is_tiktoken) {
        if (const auto tc_it = meta.find("tokenizer_config");
            tc_it != meta.end() && tc_it->is_object()) {
            if (const auto atd_it = tc_it->find("added_tokens_decoder");
                atd_it != tc_it->end() && atd_it->is_object()) {
                for (const auto& [id_str, item] : atd_it->items()) {
                    if (!item.is_object() || !item.value("special", false)) {
                        continue;
                    }
                    int32_t id = -1;
                    const char* begin = id_str.data();
                    const char* end = begin + id_str.size();
                    const auto [ptr, ec] = std::from_chars(begin, end, id);
                    if (ec == std::errc{} && ptr == end && id >= 0) {
                        info.special_token_ids.insert(id);
                    }
                }
            }
        }
        return info;
    }

    const nlohmann::json tok_doc = nlohmann::json::parse(tokenizer_json_text, nullptr, false);
    if (tok_doc.is_discarded() || !tok_doc.is_object()) {
        throw BenchError("failed to parse .warp tokenizer JSON object");
    }
    if (const auto added_it = tok_doc.find("added_tokens");
        added_it != tok_doc.end() && added_it->is_array()) {
        for (const nlohmann::json& item : *added_it) {
            if (item.is_object() && item.value("special", false) && item.contains("id") &&
                item["id"].is_number_integer()) {
                info.special_token_ids.insert(static_cast<int32_t>(item["id"].get<int64_t>()));
            }
        }
    }
    return info;
}

[[nodiscard]] bool is_byte_fallback_piece(std::string_view piece, uint8_t& out_byte) noexcept {
    if (piece.size() != 6U || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>') {
        return false;
    }
    auto hex_val = [](char ch) noexcept -> int {
        if (ch >= '0' && ch <= '9') {
            return ch - '0';
        }
        if (ch >= 'A' && ch <= 'F') {
            return 10 + (ch - 'A');
        }
        if (ch >= 'a' && ch <= 'f') {
            return 10 + (ch - 'a');
        }
        return -1;
    };
    const int hi = hex_val(piece[3]);
    const int lo = hex_val(piece[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

// Read-only longest-match tokenizer over WarpVocabTable so LlgTokenizerInitV2::tokenize_fn is
// canonical (enabling llg_matcher_compute_ff_tokens) while TokTrie handles 0xFF special tokens.
class GreedyVocabTokenizer {
  public:
    GreedyVocabTokenizer(const WarpVocabTable& vocab,
                         const std::unordered_set<int32_t>& special_ids) {
        byte_tokens_.fill(0U);
        const size_t vocab_size = vocab.vocab_size();
        piece_map_.reserve(vocab_size);
        for (size_t id = 0U; id < vocab_size; ++id) {
            const auto i32_id = static_cast<int32_t>(id);
            if (special_ids.contains(i32_id)) {
                continue;
            }
            const std::string_view raw = vocab.raw_piece(i32_id);
            if (raw.empty()) {
                continue;
            }
            uint8_t byte_val = 0U;
            if (is_byte_fallback_piece(raw, byte_val)) {
                byte_tokens_[byte_val] = static_cast<uint32_t>(id);
                continue;
            }
            std::string decoded = vocab.decode_piece(i32_id);
            if (!decoded.empty()) {
                if (decoded.size() == 1U) {
                    byte_tokens_[static_cast<uint8_t>(decoded[0])] = static_cast<uint32_t>(id);
                }
                max_piece_len_ = std::max(max_piece_len_, decoded.size());
                piece_map_.try_emplace(std::move(decoded), static_cast<uint32_t>(id));
            }
        }
    }

    [[nodiscard]] std::vector<int32_t> encode_bytes(std::string_view text) const {
        const auto* ptr = reinterpret_cast<const uint8_t*>(text.data());
        const size_t n = tokenize_cb(this, ptr, text.size(), nullptr, 0U);
        std::vector<uint32_t> raw(n);
        (void)tokenize_cb(this, ptr, text.size(), raw.data(), raw.size());
        std::vector<int32_t> out(n);
        for (size_t i = 0U; i < n; ++i) {
            out[i] = static_cast<int32_t>(raw[i]);
        }
        return out;
    }

    static size_t tokenize_cb(const void* user_data, const uint8_t* input, size_t input_len,
                              uint32_t* out_tokens, size_t out_cap) noexcept {
        const auto* self = static_cast<const GreedyVocabTokenizer*>(user_data);
        size_t count = 0U;
        size_t pos = 0U;
        while (pos < input_len) {
            uint32_t tok = self->byte_tokens_[input[pos]];
            size_t step = 1U;
            const size_t max_len = std::min(input_len - pos, self->max_piece_len_);
            for (size_t len = max_len; len >= 1U; --len) {
                const std::string_view cand(reinterpret_cast<const char*>(input + pos), len);
                if (const auto it = self->piece_map_.find(cand); it != self->piece_map_.end()) {
                    tok = it->second;
                    step = len;
                    break;
                }
            }
            if (out_tokens != nullptr && count < out_cap) {
                out_tokens[count] = tok;
            }
            ++count;
            pos += step;
        }
        return count;
    }

  private:
    StringMap<uint32_t> piece_map_;
    std::array<uint32_t, 256> byte_tokens_{};
    size_t max_piece_len_ = 1U;
};

[[nodiscard]] UniqueLlgTokenizer build_llg_tokenizer(const std::string& tokenizer_json,
                                                     uint32_t vocab_size,
                                                     const L2MetaInfo& meta_info,
                                                     const GreedyVocabTokenizer& greedy_tok) {
    uint32_t primary_eos = 106U;
    std::vector<LlgToken> extra_eos;
    if (!meta_info.eos_token_ids.empty()) {
        // Prefer turn-end token (106) as primary EOS when present, placing other EOS IDs in extra.
        if (std::ranges::find(meta_info.eos_token_ids, 106) != meta_info.eos_token_ids.end()) {
            primary_eos = 106U;
        } else {
            primary_eos = static_cast<uint32_t>(meta_info.eos_token_ids.front());
        }
        for (const int32_t id : meta_info.eos_token_ids) {
            if (id >= 0 && static_cast<uint32_t>(id) != primary_eos) {
                extra_eos.push_back(static_cast<LlgToken>(id));
            }
        }
    }

    LlgTokenizerInitV2 init{};
    init.struct_size = sizeof(LlgTokenizerInitV2);
    init.vocab_size = vocab_size;
    init.tok_eos = primary_eos;
    init.tokenizer_json = tokenizer_json.c_str();
    init.tokenize_fn = &GreedyVocabTokenizer::tokenize_cb;
    init.tokenize_user_data = &greedy_tok;
    init.use_approximate_greedy_tokenize_fn = false;
    init.tok_eos_extra = extra_eos.empty() ? nullptr : extra_eos.data();
    init.tok_eos_extra_count = static_cast<uint32_t>(extra_eos.size());

    std::array<char, 512> err_buf{};
    LlgTokenizer* tok = llg_new_tokenizer_v2(&init, err_buf.data(), err_buf.size());
    if (tok == nullptr) {
        throw BenchError(std::format("llg_new_tokenizer_v2 failed: {}", err_buf.data()));
    }
    return UniqueLlgTokenizer(tok);
}

[[nodiscard]] UniqueLlgMatcher make_llg_matcher(const LlgTokenizer* tok, const char* kind,
                                                std::string_view grammar) {
    LlgConstraintInit init{};
    llg_constraint_init_set_defaults(&init, tok);
    init.log_stderr_level = 0U;
    init.log_buffer_level = 0U;
    const std::string grammar_str(grammar);
    UniqueLlgMatcher matcher(llg_new_matcher(&init, kind, grammar_str.c_str()));
    if (!matcher || llg_matcher_is_error(matcher.get())) {
        const char* err = matcher ? llg_matcher_get_error(matcher.get()) : "null matcher";
        throw BenchError(std::format("llg_new_matcher({}) failed: {}", kind,
                                     err != nullptr ? err : "unknown error"));
    }
    return matcher;
}

[[nodiscard]] std::vector<int32_t> encode_marked_prompt(const LlgTokenizer* tok,
                                                        std::string_view marked_text) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(marked_text.data());
    const size_t n = llg_tokenize_bytes_marker(tok, bytes, marked_text.size(), nullptr, 0U);
    if (n == 0U) {
        throw BenchError("llg_tokenize_bytes_marker produced 0 tokens");
    }
    std::vector<uint32_t> raw(n);
    const size_t written =
        llg_tokenize_bytes_marker(tok, bytes, marked_text.size(), raw.data(), raw.size());
    if (written != n) {
        throw BenchError("llg_tokenize_bytes_marker length mismatch");
    }
    std::vector<int32_t> out(n);
    for (size_t i = 0U; i < n; ++i) {
        out[i] = static_cast<int32_t>(raw[i]);
    }
    return out;
}

[[nodiscard]] std::vector<int32_t> build_safe_token_pool(uint32_t vocab_size,
                                                         const L2MetaInfo& meta_info) {
    std::unordered_set<int32_t> forbidden = meta_info.special_token_ids;
    if (meta_info.bos_token_id >= 0) {
        forbidden.insert(meta_info.bos_token_id);
    }
    if (meta_info.pad_token_id >= 0) {
        forbidden.insert(meta_info.pad_token_id);
    }
    for (const int32_t id : meta_info.eos_token_ids) {
        forbidden.insert(id);
    }
    for (const int32_t id : meta_info.suppress_token_ids) {
        forbidden.insert(id);
    }

    const auto vocab_i32 = static_cast<int32_t>(vocab_size);
    std::vector<int32_t> pool;
    pool.reserve(kSafeTokenPoolSize);
    const int32_t start = (vocab_i32 > kSafeTokenPoolStart + 256) ? kSafeTokenPoolStart : 3;
    for (int32_t id = start; id < vocab_i32 && pool.size() < kSafeTokenPoolSize; ++id) {
        if (!forbidden.contains(id)) {
            pool.push_back(id);
        }
    }
    if (pool.empty()) {
        throw BenchError("failed to construct safe benchmark token pool from vocabulary");
    }
    return pool;
}

[[nodiscard]] std::vector<warp_logit_bias_t> build_eos_suppress_bias(const L2MetaInfo& meta_info,
                                                                     uint32_t vocab_size) {
    const auto vocab_i32 = static_cast<int32_t>(vocab_size);
    std::unordered_set<int32_t> seen;
    std::vector<warp_logit_bias_t> bias;
    bias.reserve(meta_info.eos_token_ids.size());
    for (const int32_t id : meta_info.eos_token_ids) {
        if (id >= 0 && id < vocab_i32 && seen.insert(id).second) {
            bias.push_back(warp_logit_bias_t{
                .token_id = id,
                .bias = kL2EosSuppressBias,
            });
        }
    }
    return bias;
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

[[nodiscard]] uint64_t compute_avg_active_kv_bytes_per_seq(const warp_model_info_t& model_info,
                                                           const L2MetaInfo& meta_info,
                                                           int prompt_len,
                                                           int decode_steps) noexcept {
    if (decode_steps <= 0) {
        return 0ULL;
    }
    const uint64_t global_bpt = model_info.kv_bytes_per_token_per_seq;
    const bool has_swa = (model_info.swa_active_kv_bytes_per_seq > 0ULL &&
                          meta_info.sliding_window > 0 && meta_info.swa_bytes_per_token > 0ULL);
    const uint64_t swa_bpt = has_swa ? meta_info.swa_bytes_per_token : 0ULL;

    const bool is_qsa =
        (meta_info.qsa_topk_tokens > 0 && meta_info.qsa_indexer_bytes_per_token > 0ULL);
    const uint64_t qsa_idx_bpt = is_qsa ? meta_info.qsa_indexer_bytes_per_token : 0ULL;
    const uint64_t qsa_sel_bpt =
        (is_qsa && global_bpt > qsa_idx_bpt) ? (global_bpt - qsa_idx_bpt) : global_bpt;

    uint64_t total_swa_tokens = 0ULL;
    uint64_t total_global_tokens = 0ULL;
    uint64_t total_qsa_selected_tokens = 0ULL;
    for (int step = 0; step < decode_steps; ++step) {
        const int kv_len = prompt_len + 1 + step;
        if (has_swa) {
            total_swa_tokens += static_cast<uint64_t>(std::min(kv_len, meta_info.sliding_window));
        }
        total_global_tokens += static_cast<uint64_t>(kv_len);
        if (is_qsa) {
            total_qsa_selected_tokens +=
                static_cast<uint64_t>(std::min(kv_len, meta_info.qsa_topk_tokens));
        }
    }
    const uint64_t total_kv_bytes =
        is_qsa ? ((total_global_tokens * qsa_idx_bpt) + (total_qsa_selected_tokens * qsa_sel_bpt))
               : ((total_swa_tokens * swa_bpt) + (total_global_tokens * global_bpt));
    return total_kv_bytes / static_cast<uint64_t>(decode_steps);
}

BenchCase make_l2_case(std::string id, std::string metric, std::string unit, std::string direction,
                       const BenchStats& stats, const CaseTelemetry& telemetry,
                       double pinned_ram_peak_mib, std::optional<double> sla_limit = std::nullopt,
                       std::optional<double> mbu_pct = std::nullopt, BenchExtraMap extras = {}) {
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
    bench_case.extras = std::move(extras);
    return bench_case;
}

struct BatchSlabGuard {
    warp_engine_t* engine = nullptr;
    const warp_event_t* events = nullptr;
    uint32_t count = 0U;
    uint32_t next = 0U;

    BatchSlabGuard(warp_engine_t* eng, const warp_event_t* evs, uint32_t n) noexcept
        : engine(eng), events(evs), count(n) {}

    ~BatchSlabGuard() noexcept {
        for (uint32_t i = next; i < count; ++i) {
            if (events[i].output_slab_handle != 0ULL) {
                (void)warp_output_release(engine, events[i].output_slab_handle);
            }
        }
    }

    BatchSlabGuard(const BatchSlabGuard&) = delete;
    BatchSlabGuard& operator=(const BatchSlabGuard&) = delete;
};

template <typename IsDone, typename Handler>
void drain_pipeline_events_until(warp_engine_t* engine, warp_pipeline_t pipeline, int event_fd,
                                 IsDone&& is_done, Handler&& on_event) {
    std::array<warp_event_t, kDrainBatchCap> events{};
    while (!is_done()) {
        uint32_t count = 0U;
        check_status(warp_drain_events(engine, pipeline, events.data(),
                                       static_cast<uint32_t>(events.size()), &count),
                     "warp_drain_events");
        if (count == 0U) {
            pollfd pfd{.fd = event_fd, .events = POLLIN, .revents = 0};
            const int rc = ::poll(&pfd, 1, kEventPollTimeoutMs);
            if (rc < 0 && errno == EINTR) {
                continue;
            }
            if (rc <= 0) {
                throw BenchError(
                    std::format("poll(event_fd) failed or timed out (rc={}, errno={})", rc, errno));
            }
            const auto revents = static_cast<unsigned>(pfd.revents);
            const auto err_mask = static_cast<unsigned>(POLLERR) | static_cast<unsigned>(POLLHUP) |
                                  static_cast<unsigned>(POLLNVAL);
            if ((revents & err_mask) != 0U) {
                throw BenchError(
                    std::format("poll(event_fd) reported error revents=0x{:x}", revents));
            }
            uint64_t val = 0ULL;
            while (true) {
                const ssize_t n = ::read(event_fd, &val, sizeof(val));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EAGAIN || errno == EWOULDBLOCK) {
                        break;
                    }
                    throw BenchError(std::format("read(event_fd) failed (errno={})", errno));
                }
                if (n == 0) {
                    break;
                }
            }
            continue;
        }
        BatchSlabGuard slab_guard(engine, events.data(), count);
        for (uint32_t i = 0U; i < count; ++i) {
            const warp_event_t& ev = events[i];
            on_event(ev);
            slab_guard.next = i + 1U;
            if (ev.output_slab_handle != 0ULL) {
                check_status(warp_output_release(engine, ev.output_slab_handle),
                             "warp_output_release");
            }
        }
    }
}

template <typename IsDone, typename Handler>
void drain_events_until(warp_engine_t* engine, int event_fd, IsDone&& is_done, Handler&& on_event) {
    drain_pipeline_events_until(engine, WARP_PIPELINE_A, event_fd, std::forward<IsDone>(is_done),
                                std::forward<Handler>(on_event));
}

struct L2BenchRuntime {
    const GpuBenchContext& ctx;
    warp_engine_t* engine = nullptr;
    int event_fd = -1;
    warp_model_info_t model_info{};
    const L2MetaInfo& meta_info;
    const std::vector<int32_t>& token_pool;
    const std::vector<warp_logit_bias_t>& eos_suppress_bias;
    const LlgTokenizer* llg_tokenizer = nullptr;
    double gddr7_bw_gbs = 0.0;
    int warmup = kDefaultL2Warmup;
    int iters = kDefaultL2Iters;
    bool is_moe = false;
    bool is_qwen4 = false;
    warp_speculative_mode_t requested_speculative = WARP_SPECULATIVE_DISABLED;
    uint64_t next_request_id = 1ULL;
    StringMap<double> case_p50_tok_s;
};

[[nodiscard]] std::string kv_codec_label(uint32_t kv_codec) {
    switch (static_cast<warp_kv_codec_t>(kv_codec)) {
    case WARP_KV_CODEC_BF16:
        return "bf16";
    case WARP_KV_CODEC_INT8:
        return "int8";
    case WARP_KV_CODEC_NVFP4_FWHT256:
        return "nvfp4_fwht256";
    case WARP_KV_CODEC_AUTO:
        break;
    }
    return "auto";
}

[[nodiscard]] std::string ple_placement_label(uint32_t placement) {
    switch (static_cast<warp_ple_placement_t>(placement)) {
    case WARP_PLE_PLACEMENT_NVME_IOURING:
        return "nvme_iouring";
    case WARP_PLE_PLACEMENT_HOST_RAM:
        return "host_ram";
    case WARP_PLE_PLACEMENT_AUTO:
        break;
    }
    return "auto";
}

[[nodiscard]] BenchExtraMap
build_l2_case_extras(L2BenchRuntime& rt, const MetricsDeltaAccumulator& acc, bool include_spec,
                     std::optional<double> net_speedup_vs_off = std::nullopt) {
    BenchExtraMap extras;
    if (include_spec) {
        const double verify_denom =
            static_cast<double>(std::max<uint64_t>(1ULL, acc.spec_verify_steps));
        const double draft_denom =
            static_cast<double>(std::max<uint64_t>(1ULL, acc.spec_draft_tokens));
        const double accepted_drafts_per_step =
            (acc.spec_verify_steps > 0ULL)
                ? (static_cast<double>(acc.spec_accepted_tokens) / verify_denom)
                : 0.0;
        const double mean_accepted_per_step = 1.0 + accepted_drafts_per_step;
        const double spec_acceptance_rate =
            (acc.spec_draft_tokens > 0ULL)
                ? (static_cast<double>(acc.spec_accepted_tokens) / draft_denom)
                : 0.0;
        const double spec_suffix_hit_rate =
            (acc.spec_verify_steps > 0ULL)
                ? (static_cast<double>(acc.spec_suffix_hits) / verify_denom)
                : 0.0;
        const double drafter_ms_per_step =
            (acc.spec_verify_steps > 0ULL)
                ? ((static_cast<double>(acc.spec_drafter_time_us) / 1000.0) / verify_denom)
                : 0.0;

        extras.emplace("mean_accepted_per_step", mean_accepted_per_step);
        extras.emplace("accepted_drafts_per_step", accepted_drafts_per_step);
        extras.emplace("tokens_per_verify_step", mean_accepted_per_step);
        extras.emplace("spec_acceptance_rate", spec_acceptance_rate);
        extras.emplace("spec_suffix_hit_rate", spec_suffix_hit_rate);
        extras.emplace("drafter_ms_per_step", drafter_ms_per_step);
        extras.emplace("spec_verify_steps", acc.spec_verify_steps);
        extras.emplace("spec_draft_tokens", acc.spec_draft_tokens);
        extras.emplace("spec_accepted_tokens", acc.spec_accepted_tokens);
        if (net_speedup_vs_off.has_value() && std::isfinite(*net_speedup_vs_off) &&
            *net_speedup_vs_off > 0.0) {
            extras.emplace("net_speedup_vs_off", *net_speedup_vs_off);
        }
    }

    if (rt.is_moe) {
        rt.model_info = query_model_info_by_id(rt.engine, rt.model_info.model_id);
        const uint64_t total_moe_us = acc.moe_gpu_time_us + acc.moe_cpu_time_us;
        double moe_gpu_pct = 0.0;
        double moe_cpu_pct = 0.0;
        if (total_moe_us > 0ULL) {
            moe_gpu_pct = 100.0 * static_cast<double>(acc.moe_gpu_time_us) /
                          static_cast<double>(total_moe_us);
            moe_cpu_pct = 100.0 * static_cast<double>(acc.moe_cpu_time_us) /
                          static_cast<double>(total_moe_us);
        } else if (rt.model_info.profile == static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT) ||
                   (rt.model_info.moe_total_experts > 0U &&
                    rt.model_info.moe_hot_experts >= rt.model_info.moe_total_experts)) {
            moe_gpu_pct = 100.0;
        }
        extras.emplace("moe_gpu_pct", moe_gpu_pct);
        extras.emplace("moe_cpu_pct", moe_cpu_pct);
        extras.emplace("moe_hot_experts", static_cast<uint64_t>(rt.model_info.moe_hot_experts));
        extras.emplace("moe_total_experts", static_cast<uint64_t>(rt.model_info.moe_total_experts));
        extras.emplace("vram_moe_mib",
                       static_cast<double>(rt.model_info.vram_moe_bytes) / kBytesPerMib);
        extras.emplace("moe_cold_experts", acc.moe_cold_experts);
        extras.emplace(
            "profile",
            std::string(rt.model_info.profile == static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT)
                            ? "FULL_RESIDENT"
                            : "HYBRID_ELASTIC"));
    }

    if (rt.is_qwen4) {
        if (!rt.is_moe) {
            rt.model_info = query_model_info_by_id(rt.engine, rt.model_info.model_id);
        }
        const warp_engine_metrics_t snap = query_metrics(rt.engine);
        extras.emplace("vram_gdn_bytes", rt.model_info.vram_gdn_bytes);
        extras.emplace("pinned_gdn_snapshot_bytes", snap.gdn_snapshots_pinned_bytes);
        extras.emplace("host_ple_bytes", rt.model_info.host_ple_bytes);
        extras.emplace("gdn_snapshots_evacuated", acc.gdn_snapshots_evacuated);
        extras.emplace("gdn_snapshots_restored", acc.gdn_snapshots_restored);
        extras.emplace("gdn_snapshots_live", snap.gdn_snapshots_live);
        extras.emplace("gdn_snapshots_evicted", acc.gdn_snapshots_evicted);
        extras.emplace("kv_codec", kv_codec_label(rt.model_info.kv_codec));
        extras.emplace("ple_placement", ple_placement_label(rt.model_info.ple_placement));
    }
    return extras;
}

void apply_l2_speculative_mode(L2BenchRuntime& rt, const BenchCliOptions& options,
                               uint32_t max_batch, uint32_t max_context,
                               warp_speculative_mode_t target_mode) {
    if (rt.requested_speculative == target_mode && rt.model_info.max_batch == max_batch &&
        rt.model_info.max_context_tokens == max_context) {
        return;
    }
    check_status(warp_cache_clear(rt.engine, rt.model_info.model_id), "warp_cache_clear");

    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(warp_model_config_t);
    cfg.flags = options.l2_policy.tied_bf16_lm_head ? WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD
                                                    : WARP_MODEL_FLAG_NONE;
    cfg.model_id = rt.model_info.model_id;
    cfg.model_path = nullptr;
    cfg.max_batch = max_batch;
    cfg.max_context_tokens = max_context;
    cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
    cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    cfg.speculative = static_cast<uint32_t>(target_mode);
    cfg.moe_vram_budget_bytes = options.moe_vram_budget_bytes;
    check_status(warp_model_load(rt.engine, &cfg, nullptr), "warp_model_load(speculative)");

    rt.model_info = query_model_info_by_id(rt.engine, rt.model_info.model_id);
    rt.requested_speculative = target_mode;
}

[[nodiscard]] warp_request_t make_base_gen_request(const L2BenchRuntime& rt, uint64_t req_id,
                                                   const std::vector<int32_t>& prompt,
                                                   uint32_t max_new_tokens) noexcept {
    warp_request_t req{};
    req.struct_size = sizeof(warp_request_t);
    req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
    req.request_id = req_id;
    req.model_id = rt.model_info.model_id;
    req.prompt_tokens = prompt.data();
    req.prompt_token_count = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = max_new_tokens;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
    req.flags = WARP_REQ_FLAG_NONE;
    req.temperature = 0.0F;
    req.top_p = 1.0F;
    return req;
}

void run_prefill_case(L2BenchRuntime& rt, int prompt_len, std::vector<BenchCase>& out_cases) {
    const std::vector<int32_t> prompt = make_prompt_tokens(
        rt.token_pool, rt.meta_info.bos_token_id, prompt_len, static_cast<uint64_t>(prompt_len));

    auto run_once = [&](bool verify_cold, MetricsDeltaAccumulator* acc) -> double {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        const uint64_t req_id = rt.next_request_id++;
        const warp_request_t req = make_base_gen_request(rt, req_id, prompt, 1U);

        int emitted = 0;
        bool finished = false;
        const auto t0 = std::chrono::steady_clock::now();
        check_status(warp_submit(rt.engine, &req), "warp_submit(prefill)");
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "prefill warp_event_t");
                ++emitted;
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            });
        const auto t1 = std::chrono::steady_clock::now();

        if (emitted != 1) {
            throw BenchError(
                std::format("pp{} expected 1 emitted token, got {}", prompt_len, emitted));
        }
        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (verify_cold && after.prefix_cache_hit_tokens != before.prefix_cache_hit_tokens) {
            throw BenchError(
                std::format("pp{} expected cold prefill with 0 prefix cache hits", prompt_len));
        }
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        return std::chrono::duration<double>(t1 - t0).count();
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_once(false, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 prefill");

    std::vector<double> tok_s_samples;
    std::vector<double> ttft_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    ttft_samples.reserve(static_cast<size_t>(rt.iters));
    MetricsDeltaAccumulator acc{};

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const double elapsed_sec = run_once(true, &acc);
        window.sample_peak();
        ttft_samples.push_back(elapsed_sec * 1e3);
        tok_s_samples.push_back(static_cast<double>(prompt_len) / std::max(elapsed_sec, 1e-12));
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    const BenchExtraMap extras = (rt.is_moe || rt.is_qwen4)
                                     ? build_l2_case_extras(rt, acc, /*include_spec=*/false)
                                     : BenchExtraMap{};
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    out_cases.push_back(make_l2_case(std::format("l2_pp{}_tok_s", prompt_len), "prefill_throughput",
                                     "tok/s", "higher_is_better", compute_stats(tok_s_samples),
                                     telemetry, pinned_mib, std::nullopt, std::nullopt, extras));
    out_cases.push_back(make_l2_case(std::format("l2_pp{}_ttft_ms", prompt_len), "ttft", "ms",
                                     "lower_is_better", compute_stats(ttft_samples), telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, extras));
}

void run_cached_prefill_case(L2BenchRuntime& rt, std::vector<BenchCase>& out_cases) {
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
    const std::vector<int32_t> shared_prefix = make_prompt_tokens(
        rt.token_pool, rt.meta_info.bos_token_id, kL2CachedPrefixLen, 0xC4C4E001ULL);

    auto make_prompt = [&](uint64_t suffix_seed) {
        std::vector<int32_t> prompt = shared_prefix;
        const std::vector<int32_t> suffix =
            make_suffix_tokens(rt.token_pool, kL2CachedSuffixLen, suffix_seed);
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        return prompt;
    };

    // Prime the 4096-token prefix once (keeping Prefix Cache populated).
    {
        const std::vector<int32_t> prime_prompt = make_prompt(0ULL);
        const warp_request_t prime_req =
            make_base_gen_request(rt, rt.next_request_id++, prime_prompt, 1U);
        bool finished = false;
        check_status(warp_submit(rt.engine, &prime_req), "warp_submit(pp4096_cached prime)");
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "pp4096_cached prime event");
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            });
    }

    auto run_cached_once = [&](uint64_t suffix_seed, MetricsDeltaAccumulator* acc) -> double {
        const warp_engine_metrics_t before = query_metrics(rt.engine);
        const std::vector<int32_t> prompt = make_prompt(suffix_seed);
        const warp_request_t req = make_base_gen_request(rt, rt.next_request_id++, prompt, 1U);

        int emitted = 0;
        bool finished = false;
        const auto t0 = std::chrono::steady_clock::now();
        check_status(warp_submit(rt.engine, &req), "warp_submit(pp4096_cached)");
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "pp4096_cached event");
                ++emitted;
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            });
        const auto t1 = std::chrono::steady_clock::now();

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        const uint64_t hit_tokens = after.prefix_cache_hit_tokens - before.prefix_cache_hit_tokens;
        if (emitted != 1) {
            throw BenchError(
                std::format("pp4096_cached expected 1 emitted token, got {}", emitted));
        }
        if (hit_tokens == 0ULL) {
            throw BenchError("pp4096_cached expected prefix_hit_tokens > 0, got 0");
        }
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    uint64_t suffix_seed = 1ULL;
    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_cached_once(suffix_seed++, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 cached prefill");

    std::vector<double> ttft_samples;
    ttft_samples.reserve(static_cast<size_t>(rt.iters));
    MetricsDeltaAccumulator acc{};
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        ttft_samples.push_back(run_cached_once(suffix_seed++, &acc));
        window.sample_peak();
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    const BenchExtraMap extras = (rt.is_moe || rt.is_qwen4)
                                     ? build_l2_case_extras(rt, acc, /*include_spec=*/false)
                                     : BenchExtraMap{};
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    out_cases.push_back(make_l2_case("l2_pp4096_cached_ttft_ms", "ttft_cached", "ms",
                                     "lower_is_better", compute_stats(ttft_samples), telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, extras));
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
        prompts.push_back(
            make_prompt_tokens(rt.token_pool, rt.meta_info.bos_token_id, kL2DecodePromptLen, seed));
    }

    auto run_pass = [&](std::vector<double>* itl_out,
                        MetricsDeltaAccumulator* acc) -> DecodePassStats {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        for (int b = 0; b < batch_size; ++b) {
            warp_request_t req =
                make_base_gen_request(rt, rt.next_request_id++, prompts[static_cast<size_t>(b)],
                                      static_cast<uint32_t>(gen_tokens + 1));
            if (!rt.eos_suppress_bias.empty()) {
                req.logit_biases = rt.eos_suppress_bias.data();
                req.logit_bias_count = static_cast<uint32_t>(rt.eos_suppress_bias.size());
            }
            check_status(warp_submit(rt.engine, &req), "warp_submit(decode)");
        }

        int prefill_emitted = 0;
        int decode_emitted = 0;
        int finished_count = 0;
        uint64_t t_dec_start_ns = 0ULL;
        std::vector<int> step_counts(static_cast<size_t>(gen_tokens + 1), 0);
        std::vector<uint64_t> step_max_ts(static_cast<size_t>(gen_tokens + 1), 0ULL);

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished_count >= batch_size; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "decode warp_event_t");
                if (ev.step_index == 0U) {
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        throw BenchError("decode request finished prematurely during prefill");
                    }
                    ++prefill_emitted;
                    if (prefill_emitted == batch_size) {
                        t_dec_start_ns = ev.timestamp_ns;
                    }
                } else {
                    if (ev.step_index > static_cast<uint32_t>(gen_tokens)) {
                        throw BenchError(std::format("{} unexpected step_index {} > {}",
                                                     workload.key, ev.step_index, gen_tokens));
                    }
                    ++decode_emitted;
                    step_counts[ev.step_index] += 1;
                    step_max_ts[ev.step_index] =
                        std::max(step_max_ts[ev.step_index], ev.timestamp_ns);
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        ++finished_count;
                    }
                }
            });

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        const uint64_t decode_steps = after.decode_steps - before.decode_steps;
        if (prefill_emitted != batch_size || decode_steps != static_cast<uint64_t>(gen_tokens) ||
            decode_emitted != (gen_tokens * batch_size)) {
            throw BenchError(std::format("{} expected {} decode steps ({} tokens), got {} ({})",
                                         workload.key, gen_tokens, gen_tokens * batch_size,
                                         decode_steps, decode_emitted));
        }

        uint64_t prev_ts = t_dec_start_ns;
        for (int s = 1; s <= gen_tokens; ++s) {
            const auto su = static_cast<size_t>(s);
            if (step_counts[su] != batch_size) {
                throw BenchError(std::format("{} step {} expected {} events, got {}", workload.key,
                                             s, batch_size, step_counts[su]));
            }
            const uint64_t ts = step_max_ts[su];
            if (itl_out != nullptr) {
                const double itl_ms =
                    (ts > prev_ts) ? (static_cast<double>(ts - prev_ts) / 1e6) : 1e-6;
                itl_out->push_back(itl_ms);
            }
            prev_ts = ts;
        }

        const uint64_t t_dec_end_ns = step_max_ts[static_cast<size_t>(gen_tokens)];
        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        const double tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12);
        const uint64_t graph_launches = after.graph_launches - before.graph_launches;
        const uint64_t eager_launches = after.eager_decode_launches - before.eager_decode_launches;
        const uint64_t total_launches = graph_launches + eager_launches;
        const double graph_hits_pct = (total_launches > 0ULL)
                                          ? (100.0 * static_cast<double>(graph_launches) /
                                             static_cast<double>(total_launches))
                                          : 0.0;
        return DecodePassStats{.tok_s = tok_s, .graph_hits_pct = graph_hits_pct};
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 decode");

    std::vector<double> tok_s_samples;
    std::vector<double> itl_samples;
    std::vector<double> graph_hits_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(gen_tokens));
    graph_hits_samples.reserve(static_cast<size_t>(rt.iters));
    MetricsDeltaAccumulator acc{};

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const DecodePassStats pass = run_pass(&itl_samples, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        graph_hits_samples.push_back(pass.graph_hits_pct);
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    const BenchExtraMap extras = (rt.is_moe || rt.is_qwen4)
                                     ? build_l2_case_extras(rt, acc, /*include_spec=*/false)
                                     : BenchExtraMap{};
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    rt.case_p50_tok_s[std::string(workload.key)] = tok_s_stats.p50;
    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, kL2DecodePromptLen, gen_tokens);
    const double mbu_pct = compute_l2_decode_mbu_pct(tok_s_stats.p50, rt.gddr7_bw_gbs,
                                                     rt.model_info.active_weight_bytes_per_token,
                                                     active_kv_bytes_per_seq, batch_size);

    out_cases.push_back(make_l2_case(std::format("l2_tg{}_b{}_tok_s", gen_tokens, batch_size),
                                     "decode_throughput", "tok/s", "higher_is_better", tok_s_stats,
                                     telemetry, pinned_mib, std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_tg{}_b{}_itl_ms", gen_tokens, batch_size),
                                     "itl", "ms", "lower_is_better", itl_stats, telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, extras));

    if (gen_tokens == 512 && batch_size == 1) {
        const double ceiling_tok_s = compute_decode_ceiling_tok_s(
            rt.gddr7_bw_gbs, rt.model_info.active_weight_bytes_per_token + active_kv_bytes_per_seq);
        const std::optional<double> graph_sla =
            (!rt.is_qwen4) ? std::optional<double>(kL2GraphHitsSlaPct) : std::nullopt;
        out_cases.push_back(make_l2_case("l2_tg512_b1_decode_ceiling_tok_s", "decode_ceiling",
                                         "tok/s", "higher_is_better",
                                         compute_stats({ceiling_tok_s}), telemetry, pinned_mib));
        out_cases.push_back(make_l2_case("l2_tg512_b1_graph_hits_pct", "graph_hits", "%",
                                         "higher_is_better", compute_stats(graph_hits_samples),
                                         telemetry, pinned_mib, graph_sla, std::nullopt, extras));
    }
}

struct CorpusPassStats {
    double tok_s = 0.0;
    double steps_per_sec = 0.0;
};

void run_corpus_decode_case(L2BenchRuntime& rt, const CorpusDecodeWorkload& workload,
                            std::vector<BenchCase>& out_cases) {
    if (rt.llg_tokenizer == nullptr) {
        throw BenchError("LlgTokenizer not initialized for corpus decode L2 case");
    }
    const int gen_tokens = workload.gen_tokens;
    const int batch_size = workload.batch_size;
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<size_t>(batch_size));
    int avg_prompt_len = 0;
    for (int b = 0; b < batch_size; ++b) {
        prompts.push_back(encode_marked_prompt(rt.llg_tokenizer,
                                               workload.prompts_marked[static_cast<size_t>(b)]));
        avg_prompt_len += static_cast<int>(prompts.back().size());
    }
    avg_prompt_len = std::max(1, avg_prompt_len / batch_size);

    auto run_pass = [&](std::vector<double>* itl_out,
                        MetricsDeltaAccumulator* acc) -> CorpusPassStats {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        std::vector<uint64_t> req_ids;
        req_ids.reserve(static_cast<size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) {
            const uint64_t req_id = rt.next_request_id++;
            req_ids.push_back(req_id);
            warp_request_t req = make_base_gen_request(rt, req_id, prompts[static_cast<size_t>(b)],
                                                       static_cast<uint32_t>(gen_tokens + 1));
            if (!rt.eos_suppress_bias.empty()) {
                req.logit_biases = rt.eos_suppress_bias.data();
                req.logit_bias_count = static_cast<uint32_t>(rt.eos_suppress_bias.size());
            }
            check_status(warp_submit(rt.engine, &req), "warp_submit(corpus_decode)");
        }

        auto find_slot = [&](uint64_t req_id) -> size_t {
            for (size_t i = 0U; i < req_ids.size(); ++i) {
                if (req_ids[i] == req_id) {
                    return i;
                }
            }
            throw BenchError(
                std::format("{} received event for unexpected req_id {}", workload.key, req_id));
        };

        int prefill_emitted = 0;
        int decode_emitted = 0;
        int finished_count = 0;
        uint64_t t_dec_start_ns = 0ULL;
        uint64_t t_dec_end_ns = 0ULL;
        std::vector<int> per_req_decode(static_cast<size_t>(batch_size), 0);
        std::vector<RequestBurstItlTracker> trackers(static_cast<size_t>(batch_size));

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished_count >= batch_size; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "corpus decode warp_event_t");
                const size_t slot = find_slot(ev.request_id);
                const bool is_fin = (ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U;
                if (ev.step_index == 0U) {
                    if (is_fin) {
                        throw BenchError(
                            std::format("{} finished prematurely during prefill", workload.key));
                    }
                    ++prefill_emitted;
                    trackers[slot].on_prefill_token(ev.timestamp_ns);
                    if (prefill_emitted == batch_size) {
                        t_dec_start_ns = ev.timestamp_ns;
                        t_dec_end_ns = ev.timestamp_ns;
                        for (RequestBurstItlTracker& tr : trackers) {
                            tr.on_prefill_token(t_dec_start_ns);
                        }
                    }
                } else if (ev.token_id >= 0) {
                    ++decode_emitted;
                    ++per_req_decode[slot];
                    t_dec_end_ns = std::max(t_dec_end_ns, ev.timestamp_ns);
                    trackers[slot].on_decode_token(ev.timestamp_ns, itl_out);
                }
                if (is_fin) {
                    trackers[slot].flush(itl_out);
                    ++finished_count;
                }
            });

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }

        if (prefill_emitted != batch_size || decode_emitted != (gen_tokens * batch_size)) {
            throw BenchError(std::format("{} expected {} decode tokens across B={}, got {}",
                                         workload.key, gen_tokens * batch_size, batch_size,
                                         decode_emitted));
        }
        for (int b = 0; b < batch_size; ++b) {
            if (per_req_decode[static_cast<size_t>(b)] != gen_tokens) {
                throw BenchError(std::format("{} slot {} expected {} decode tokens, got {}",
                                             workload.key, b, gen_tokens,
                                             per_req_decode[static_cast<size_t>(b)]));
            }
        }
        const uint64_t decode_steps = sat_sub_u64_local(after.decode_steps, before.decode_steps);
        if (!workload.speculative_on && decode_steps != static_cast<uint64_t>(gen_tokens)) {
            throw BenchError(std::format("{} expected {} decode steps with speculation off, got {}",
                                         workload.key, gen_tokens, decode_steps));
        }

        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        return CorpusPassStats{
            .tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12),
            .steps_per_sec = static_cast<double>(decode_steps) / std::max(dec_sec, 1e-12),
        };
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 corpus decode");

    std::vector<double> tok_s_samples;
    std::vector<double> steps_per_sec_samples;
    std::vector<double> itl_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    steps_per_sec_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(gen_tokens) *
                        static_cast<size_t>(batch_size));
    MetricsDeltaAccumulator acc{};

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const CorpusPassStats pass = run_pass(&itl_samples, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        if (pass.steps_per_sec > 0.0) {
            steps_per_sec_samples.push_back(pass.steps_per_sec);
        }
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    rt.case_p50_tok_s[std::string(workload.key)] = tok_s_stats.p50;

    std::optional<double> speedup_vs_off;
    if (!workload.speedup_ref_key.empty()) {
        if (const auto it = rt.case_p50_tok_s.find(workload.speedup_ref_key);
            it != rt.case_p50_tok_s.end() && it->second > 0.0) {
            speedup_vs_off = tok_s_stats.p50 / it->second;
        }
    }

    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, avg_prompt_len, gen_tokens);
    std::optional<double> mbu_pct;
    if (!steps_per_sec_samples.empty()) {
        const BenchStats steps_stats = compute_stats(steps_per_sec_samples);
        if (steps_stats.p50 > 0.0) {
            mbu_pct = compute_l2_decode_mbu_pct(
                steps_stats.p50 * static_cast<double>(batch_size), rt.gddr7_bw_gbs,
                rt.model_info.active_weight_bytes_per_token, active_kv_bytes_per_seq, batch_size);
        }
    }

    const BenchExtraMap extras =
        build_l2_case_extras(rt, acc, /*include_spec=*/true, speedup_vs_off);

    out_cases.push_back(make_l2_case(std::format("l2_{}_tok_s", workload.key), "decode_throughput",
                                     "tok/s", "higher_is_better", tok_s_stats, telemetry,
                                     pinned_mib, std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_itl_ms", workload.key), "itl", "ms",
                                     "lower_is_better", itl_stats, telemetry, pinned_mib,
                                     std::nullopt, std::nullopt, extras));
}

struct LlgPassStats {
    double tok_s = 0.0;
    double steps_per_sec = 0.0;
    double cpu_us_per_tok = 0.0;
    int decode_emitted = 0;
};

void run_llg_decode_case(L2BenchRuntime& rt, const LlgWorkload& workload,
                         std::vector<BenchCase>& out_cases) {
    if (rt.llg_tokenizer == nullptr) {
        throw BenchError("LlgTokenizer not initialized for constrained L2 case");
    }
    const std::vector<int32_t> prompt =
        encode_marked_prompt(rt.llg_tokenizer, workload.prompt_marked);

    auto run_pass = [&](std::vector<double>* itl_out, bool measure_cpu,
                        MetricsDeltaAccumulator* acc) -> LlgPassStats {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        UniqueLlgMatcher matcher =
            make_llg_matcher(rt.llg_tokenizer, workload.grammar_kind, workload.grammar);
        warp_request_t req = make_base_gen_request(rt, rt.next_request_id++, prompt,
                                                   static_cast<uint32_t>(kL2LlgTargetTokens + 1));
        req.grammar_matcher = matcher.get();
        check_status(warp_submit(rt.engine, &req), "warp_submit(llg)");
        (void)matcher.release(); // Ownership transferred on WARP_OK.

        bool finished = false;
        int decode_emitted = 0;
        int tokens_in_step = 0;
        uint64_t t_dec_start_ns = 0ULL;
        uint64_t prev_step_ns = 0ULL;
        uint64_t t_dec_end_ns = 0ULL;
        const bool use_burst_itl = workload.emit_spec_extras;
        RequestBurstItlTracker burst_tracker{};

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "llg warp_event_t");
                const bool is_fin = (ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U;
                const bool is_forced = (ev.flags & WARP_EVENT_FLAG_FORCED) != 0U;
                if (ev.step_index == 0U) {
                    t_dec_start_ns = ev.timestamp_ns;
                    prev_step_ns = ev.timestamp_ns;
                    t_dec_end_ns = ev.timestamp_ns;
                    burst_tracker.on_prefill_token(ev.timestamp_ns);
                } else if (ev.token_id >= 0) {
                    ++decode_emitted;
                    t_dec_end_ns = ev.timestamp_ns;
                    if (use_burst_itl) {
                        burst_tracker.on_decode_token(ev.timestamp_ns, itl_out);
                    } else {
                        ++tokens_in_step;
                        if (!is_forced || is_fin) {
                            const double step_ms =
                                (ev.timestamp_ns > prev_step_ns)
                                    ? (static_cast<double>(ev.timestamp_ns - prev_step_ns) / 1e6)
                                    : 1e-6;
                            if (itl_out != nullptr) {
                                itl_out->push_back(step_ms / static_cast<double>(tokens_in_step));
                            }
                            prev_step_ns = ev.timestamp_ns;
                            tokens_in_step = 0;
                        }
                    }
                }
                if (is_fin) {
                    if (use_burst_itl) {
                        burst_tracker.flush(itl_out);
                    }
                    finished = true;
                }
            });

        if (decode_emitted < kL2LlgMinTokens) {
            throw BenchError(std::format("{} emitted only {} decode tokens (minimum {} required)",
                                         workload.key, decode_emitted, kL2LlgMinTokens));
        }

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        const bool llg_ran = (after.llg_validate_count > before.llg_validate_count) ||
                             (after.llg_mask_count > before.llg_mask_count);
        if (!llg_ran) {
            throw BenchError(
                std::format("{} reported zero llguidance validate/mask activity", workload.key));
        }

        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        const double tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12);
        const uint64_t decode_steps = sat_sub_u64_local(after.decode_steps, before.decode_steps);
        const double steps_per_sec = static_cast<double>(decode_steps) / std::max(dec_sec, 1e-12);

        double cpu_us = 0.0;
        if (measure_cpu) {
            if (after.llg_validate_p50_ns == 0ULL) {
                throw BenchError(
                    std::format("{} reported zero llguidance CPU latency", workload.key));
            }
            cpu_us = static_cast<double>(after.llg_validate_p50_ns) / 1000.0;
        }
        return LlgPassStats{
            .tok_s = tok_s,
            .steps_per_sec = steps_per_sec,
            .cpu_us_per_tok = cpu_us,
            .decode_emitted = decode_emitted,
        };
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr, false, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 llguidance decode");

    std::vector<double> tok_s_samples;
    std::vector<double> steps_per_sec_samples;
    std::vector<double> itl_samples;
    std::vector<double> cpu_us_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    steps_per_sec_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(kL2LlgTargetTokens));
    cpu_us_samples.reserve(static_cast<size_t>(rt.iters));
    MetricsDeltaAccumulator acc{};

    int last_decode_emitted = kL2LlgTargetTokens;
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const LlgPassStats pass = run_pass(&itl_samples, true, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        if (pass.steps_per_sec > 0.0) {
            steps_per_sec_samples.push_back(pass.steps_per_sec);
        }
        cpu_us_samples.push_back(pass.cpu_us_per_tok);
        last_decode_emitted = pass.decode_emitted;
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    const BenchStats cpu_us_stats = compute_stats(cpu_us_samples);
    rt.case_p50_tok_s[std::string(workload.key)] = tok_s_stats.p50;

    std::optional<double> speedup_vs_off;
    if (!workload.speedup_ref_key.empty()) {
        if (const auto it = rt.case_p50_tok_s.find(workload.speedup_ref_key);
            it != rt.case_p50_tok_s.end() && it->second > 0.0) {
            speedup_vs_off = tok_s_stats.p50 / it->second;
        }
    }

    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, static_cast<int>(prompt.size()), last_decode_emitted);
    std::optional<double> mbu_pct;
    if (!steps_per_sec_samples.empty()) {
        const BenchStats steps_stats = compute_stats(steps_per_sec_samples);
        if (steps_stats.p50 > 0.0) {
            mbu_pct = compute_l2_decode_mbu_pct(steps_stats.p50, rt.gddr7_bw_gbs,
                                                rt.model_info.active_weight_bytes_per_token,
                                                active_kv_bytes_per_seq, 1);
        }
    }

    const BenchExtraMap extras =
        (workload.emit_spec_extras || rt.is_moe)
            ? build_l2_case_extras(rt, acc, workload.emit_spec_extras, speedup_vs_off)
            : BenchExtraMap{};

    out_cases.push_back(make_l2_case(std::format("l2_{}_tok_s", workload.key), "decode_throughput",
                                     "tok/s", "higher_is_better", tok_s_stats, telemetry,
                                     pinned_mib, std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_itl_ms", workload.key), "itl", "ms",
                                     "lower_is_better", itl_stats, telemetry, pinned_mib,
                                     std::nullopt, std::nullopt, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_cpu_us", workload.key), "llg_cpu_overhead",
                                     "us/tok", "lower_is_better", cpu_us_stats, telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, extras));
}

void run_hot_reconfig_case(L2BenchRuntime& rt, bool tied_bf16_lm_head,
                           std::vector<BenchCase>& out_cases) {
    const uint32_t base_flags =
        tied_bf16_lm_head ? WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD : WARP_MODEL_FLAG_NONE;
    const std::vector<int32_t> verify_prompt = make_prompt_tokens(
        rt.token_pool, rt.meta_info.bos_token_id, kL2HotReconfigVerifyPromptLen, 0x4E0C0F16ULL);

    auto apply_reconfig = [&](uint32_t batch, uint32_t max_ctx) -> double {
        warp_model_config_t cfg{};
        cfg.struct_size = sizeof(warp_model_config_t);
        cfg.flags = base_flags;
        cfg.model_id = rt.model_info.model_id;
        cfg.model_path = nullptr;
        cfg.max_batch = batch;
        cfg.max_context_tokens = max_ctx;
        cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
        cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
        cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
        cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);

        warp_model_load_result_t load_res{};
        load_res.struct_size = sizeof(warp_model_load_result_t);

        const auto t0 = std::chrono::steady_clock::now();
        check_status(warp_model_load(rt.engine, &cfg, &load_res), "warp_model_load(hot_reconfig)");
        const auto t1 = std::chrono::steady_clock::now();

        if (load_res.feasible == 0U || load_res.max_batch != batch ||
            load_res.max_context_tokens != max_ctx) {
            throw BenchError(
                std::format("hot_reconfig result mismatch (expected B={}, ctx={}, got B={}, "
                            "ctx={}, feasible={})",
                            batch, max_ctx, load_res.max_batch, load_res.max_context_tokens,
                            load_res.feasible));
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto run_greedy_verify = [&]() -> std::vector<int32_t> {
        warp_request_t req = make_base_gen_request(rt, rt.next_request_id++, verify_prompt,
                                                   kL2HotReconfigVerifyGenTokens);
        if (!rt.eos_suppress_bias.empty()) {
            req.logit_biases = rt.eos_suppress_bias.data();
            req.logit_bias_count = static_cast<uint32_t>(rt.eos_suppress_bias.size());
        }
        std::vector<int32_t> tokens;
        tokens.reserve(kL2HotReconfigVerifyGenTokens);
        bool finished = false;
        check_status(warp_submit(rt.engine, &req), "warp_submit(hot_reconfig verify)");
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "hot_reconfig verify event");
                if (ev.token_id >= 0) {
                    tokens.push_back(ev.token_id);
                }
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            });
        if (tokens.size() != kL2HotReconfigVerifyGenTokens) {
            throw BenchError(std::format("hot_reconfig verify expected {} tokens, got {}",
                                         kL2HotReconfigVerifyGenTokens, tokens.size()));
        }
        return tokens;
    };

    // Align to B=4, ctx=8192, capture reference greedy decode, and record empty-KV reservoir floor.
    check_status(warp_cache_clear(rt.engine, rt.model_info.model_id), "warp_cache_clear");
    (void)apply_reconfig(kL2HotReconfigBaseBatch, kL2HotReconfigBaseCtx);
    const std::vector<int32_t> golden_tokens = run_greedy_verify();
    check_status(warp_cache_clear(rt.engine, rt.model_info.model_id), "warp_cache_clear");
    const uint64_t baseline_reservoir_used = query_metrics(rt.engine).vram_reservoir_used_bytes;

    struct Transition {
        uint32_t batch;
        uint32_t max_ctx;
    };
    constexpr auto kTransitions = std::to_array<Transition>({
        {.batch = kL2HotReconfigBaseBatch, .max_ctx = kL2HotReconfigExpandCtx},
        {.batch = kL2HotReconfigBaseBatch, .max_ctx = kL2HotReconfigBaseCtx},
        {.batch = kL2HotReconfigAltBatch, .max_ctx = kL2HotReconfigBaseCtx},
        {.batch = kL2HotReconfigBaseBatch, .max_ctx = kL2HotReconfigBaseCtx},
    });

    auto run_cycle = [&](std::vector<double>* samples_out, BenchSampleWindow* window) {
        // Warm prefix cache and active decode graph before transitioning.
        if (run_greedy_verify() != golden_tokens) {
            throw BenchError("hot_reconfig pre-cycle greedy decode diverged from golden");
        }
        for (const Transition& tr : kTransitions) {
            const double pause_ms = apply_reconfig(tr.batch, tr.max_ctx);
            if (samples_out != nullptr) {
                samples_out->push_back(pause_ms);
            }
            if (run_greedy_verify() != golden_tokens) {
                throw BenchError(std::format(
                    "hot_reconfig post-transition (B={}, ctx={}) greedy decode diverged", tr.batch,
                    tr.max_ctx));
            }
        }
        if (window != nullptr) {
            window->sample_peak();
        }
        check_status(warp_cache_clear(rt.engine, rt.model_info.model_id), "warp_cache_clear");
        const uint64_t used_after = query_metrics(rt.engine).vram_reservoir_used_bytes;
        if (used_after != baseline_reservoir_used) {
            throw BenchError(
                std::format("hot_reconfig leaked reservoir pages: before={} B, after={} B",
                            baseline_reservoir_used, used_after));
        }
    };

    for (int i = 0; i < rt.warmup; ++i) {
        run_cycle(nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 hot_reconfig");

    std::vector<double> pause_samples;
    pause_samples.reserve(static_cast<size_t>(rt.iters) * kTransitions.size());
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        run_cycle(&pause_samples, &window);
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);

    out_cases.push_back(make_l2_case("l2_hot_reconfig_pause_ms", "hot_reconfig_pause", "ms",
                                     "lower_is_better", compute_stats(pause_samples), telemetry,
                                     pinned_mib));
    rt.model_info = query_model_info_by_id(rt.engine, rt.model_info.model_id);
    rt.requested_speculative = WARP_SPECULATIVE_DISABLED;
}

struct StagingLeaseGuard {
    warp_engine_t* engine = nullptr;
    uint64_t handle = 0ULL;

    StagingLeaseGuard(warp_engine_t* eng, uint64_t lease_handle) noexcept
        : engine(eng), handle(lease_handle) {}
    ~StagingLeaseGuard() noexcept {
        if (engine != nullptr && handle != 0ULL) {
            (void)warp_staging_release(engine, handle);
        }
    }

    void dismiss() noexcept { handle = 0ULL; }

    StagingLeaseGuard(const StagingLeaseGuard&) = delete;
    StagingLeaseGuard& operator=(const StagingLeaseGuard&) = delete;
    StagingLeaseGuard(StagingLeaseGuard&&) = delete;
    StagingLeaseGuard& operator=(StagingLeaseGuard&&) = delete;
};

struct L2MediaItem {
    uint32_t kind = WARP_MEDIA_IMAGE_RGB8;
    uint32_t token_offset = 0U;
    uint32_t token_count = 0U;
    uint32_t dim0 = 0U;
    uint32_t dim1 = 0U;
    uint32_t dim2 = 0U;
    std::span<const std::byte> bytes;
};

struct L2MultimodalPrompt {
    std::vector<int32_t> tokens;
    std::vector<L2MediaItem> items;
    uint32_t total_soft_tokens = 0U;
    bool has_image = false;
    bool has_audio = false;
};

[[nodiscard]] std::vector<std::byte> make_l2_media_rgb8(uint32_t width, uint32_t height) {
    const size_t total_bytes =
        static_cast<size_t>(width) * static_cast<size_t>(height) * size_t{3U};
    std::vector<std::byte> out(total_bytes);
    auto* const ptr = reinterpret_cast<uint8_t*>(out.data());
    for (uint32_t y = 0U; y < height; ++y) {
        for (uint32_t x = 0U; x < width; ++x) {
            const size_t off =
                (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                size_t{3U};
            ptr[off + 0U] = static_cast<uint8_t>((x * 7U + y * 13U) & 0xFFU);
            ptr[off + 1U] = static_cast<uint8_t>((x * 11U + y * 5U + 64U) & 0xFFU);
            ptr[off + 2U] = static_cast<uint8_t>((x * 3U + y * 17U + 128U) & 0xFFU);
        }
    }
    return out;
}

[[nodiscard]] std::vector<std::byte> make_l2_media_pcm16k(uint32_t num_samples) {
    std::vector<std::byte> out(static_cast<size_t>(num_samples) * sizeof(float));
    auto* const ptr = reinterpret_cast<float*>(out.data());
    constexpr float kTwoPi = 6.283185307179586F;
    for (uint32_t i = 0U; i < num_samples; ++i) {
        const float t = static_cast<float>(i) / 16000.0F;
        ptr[i] = (0.35F * std::sin(kTwoPi * 220.0F * t)) + (0.15F * std::sin(kTwoPi * 440.0F * t));
    }
    return out;
}

[[nodiscard]] L2MultimodalPrompt build_l2_multimodal_prompt(const L2BenchRuntime& rt,
                                                            bool with_image, bool with_audio,
                                                            const std::vector<std::byte>& rgb8,
                                                            const std::vector<std::byte>& pcm16k) {
    L2MultimodalPrompt out{};
    out.has_image = with_image;
    out.has_audio = with_audio;

    const std::vector<int32_t> prefix = make_prompt_tokens(rt.token_pool, rt.meta_info.bos_token_id,
                                                           kL2MediaPrefixTextTokens, 0x4D4D0001ULL);
    out.tokens.insert(out.tokens.end(), prefix.begin(), prefix.end());

    if (with_image) {
        if (rt.meta_info.boi_token_id < 0 || rt.meta_info.image_token_id < 0 ||
            rt.meta_info.eoi_token_id < 0) {
            throw BenchError("multimodal L2 image case requires vision_config token IDs in meta");
        }
        out.tokens.push_back(rt.meta_info.boi_token_id);
        const auto tok_offset = static_cast<uint32_t>(out.tokens.size());
        out.tokens.insert(out.tokens.end(), kL2MediaImageSoftTokens, rt.meta_info.image_token_id);
        out.tokens.push_back(rt.meta_info.eoi_token_id);
        out.items.push_back(L2MediaItem{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = tok_offset,
            .token_count = kL2MediaImageSoftTokens,
            .dim0 = kL2MediaImageHeight,
            .dim1 = kL2MediaImageWidth,
            .dim2 = 3U,
            .bytes = rgb8,
        });
        out.total_soft_tokens += kL2MediaImageSoftTokens;
    }

    if (with_image && with_audio) {
        const std::vector<int32_t> mid =
            make_suffix_tokens(rt.token_pool, kL2MediaMidTextTokens, 0x4D4D0002ULL);
        out.tokens.insert(out.tokens.end(), mid.begin(), mid.end());
    }

    if (with_audio) {
        if (rt.meta_info.boa_token_id < 0 || rt.meta_info.audio_token_id < 0 ||
            rt.meta_info.eoa_token_id < 0) {
            throw BenchError("multimodal L2 audio case requires audio_config token IDs in meta");
        }
        out.tokens.push_back(rt.meta_info.boa_token_id);
        const auto tok_offset = static_cast<uint32_t>(out.tokens.size());
        out.tokens.insert(out.tokens.end(), kL2MediaAudio30sSoftTokens,
                          rt.meta_info.audio_token_id);
        out.tokens.push_back(rt.meta_info.eoa_token_id);
        out.items.push_back(L2MediaItem{
            .kind = WARP_MEDIA_AUDIO_PCM16K,
            .token_offset = tok_offset,
            .token_count = kL2MediaAudio30sSoftTokens,
            .dim0 = kL2MediaAudio30sSamples,
            .dim1 = 1U,
            .dim2 = static_cast<uint32_t>(sizeof(float)),
            .bytes = pcm16k,
        });
        out.total_soft_tokens += kL2MediaAudio30sSoftTokens;
    }

    const std::vector<int32_t> suffix =
        make_suffix_tokens(rt.token_pool, kL2MediaSuffixTextTokens, 0x4D4D0003ULL);
    out.tokens.insert(out.tokens.end(), suffix.begin(), suffix.end());
    return out;
}

void submit_multimodal_l2_request(warp_engine_t* engine, const char* model_id, uint64_t req_id,
                                  const L2MultimodalPrompt& mm_prompt, uint64_t hash_seed) {
    const uint64_t tok_off = sizeof(warp_media_payload_header_t);
    const uint64_t tok_bytes = static_cast<uint64_t>(mm_prompt.tokens.size()) * sizeof(int32_t);
    const uint64_t items_off = (tok_off + tok_bytes + 7ULL) & ~7ULL;
    const uint64_t items_bytes =
        static_cast<uint64_t>(mm_prompt.items.size()) * sizeof(warp_media_item_desc_t);
    uint64_t cursor = (items_off + items_bytes + 63ULL) & ~63ULL;
    std::vector<uint64_t> item_offsets;
    item_offsets.reserve(mm_prompt.items.size());
    for (const L2MediaItem& item : mm_prompt.items) {
        item_offsets.push_back(cursor);
        cursor = (cursor + static_cast<uint64_t>(item.bytes.size()) + 63ULL) & ~63ULL;
    }

    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(warp_staging_lease_t);
    check_status(warp_staging_acquire(engine, cursor, &lease), "warp_staging_acquire(multimodal)");
    StagingLeaseGuard lease_guard(engine, lease.handle);

    auto* const base = static_cast<std::byte*>(lease.data);
    warp_media_payload_header_t hdr{};
    hdr.struct_size = sizeof(warp_media_payload_header_t);
    hdr.magic = WARP_MEDIA_PAYLOAD_MAGIC;
    hdr.token_count = static_cast<uint32_t>(mm_prompt.tokens.size());
    hdr.item_count = static_cast<uint32_t>(mm_prompt.items.size());
    hdr.tokens_byte_offset = static_cast<uint32_t>(tok_off);
    hdr.items_byte_offset = static_cast<uint32_t>(items_off);
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, mm_prompt.tokens.data(), static_cast<size_t>(tok_bytes));

    for (size_t i = 0U; i < mm_prompt.items.size(); ++i) {
        const L2MediaItem& item = mm_prompt.items[i];
        warp_media_item_desc_t desc{};
        desc.kind = item.kind;
        desc.token_offset = item.token_offset;
        desc.token_count = item.token_count;
        desc.dim0 = item.dim0;
        desc.dim1 = item.dim1;
        desc.dim2 = item.dim2;
        desc.byte_offset = item_offsets[i];
        desc.byte_length = static_cast<uint64_t>(item.bytes.size());
        desc.content_hash_lo = mix_seed(hash_seed + (i * 2ULL) + 1ULL);
        desc.content_hash_hi = mix_seed((hash_seed << 8U) ^ (i + 17ULL));
        std::memcpy(base + items_off + (i * sizeof(desc)), &desc, sizeof(desc));
        std::memcpy(base + item_offsets[i], item.bytes.data(), item.bytes.size());
    }

    warp_request_t req{};
    req.struct_size = sizeof(warp_request_t);
    req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
    req.request_id = req_id;
    req.model_id = model_id;
    req.prompt_tokens = reinterpret_cast<const int32_t*>(base + tok_off);
    req.prompt_token_count = hdr.token_count;
    req.staging_lease_handle = lease.handle;
    req.max_new_tokens = 1U;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
    req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
    req.temperature = 0.0F;
    req.top_p = 1.0F;
    check_status(warp_submit(engine, &req), "warp_submit(multimodal)");
    lease_guard.dismiss();
}

void run_multimodal_prefill_case(L2BenchRuntime& rt, std::string_view key,
                                 const L2MultimodalPrompt& mm_prompt,
                                 std::vector<BenchCase>& out_cases) {
    uint64_t hash_seed = 0x51500001ULL;
    auto run_once = [&](bool verify_cold, uint64_t* vis_us_acc, uint64_t* aud_us_acc) -> double {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        const uint64_t req_id = rt.next_request_id++;
        int emitted = 0;
        bool finished = false;
        const auto t0 = std::chrono::steady_clock::now();
        submit_multimodal_l2_request(rt.engine, rt.model_info.model_id, req_id, mm_prompt,
                                     hash_seed++);
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "multimodal warp_event_t");
                ++emitted;
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = true;
                }
            });
        const auto t1 = std::chrono::steady_clock::now();

        if (emitted != 1) {
            throw BenchError(std::format("{} expected 1 emitted token, got {}", key, emitted));
        }
        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (verify_cold && after.prefix_cache_hit_tokens != before.prefix_cache_hit_tokens) {
            throw BenchError(std::format("{} expected cold prefill with 0 prefix cache hits", key));
        }
        if (mm_prompt.has_image && after.vision_images_total <= before.vision_images_total) {
            throw BenchError(std::format("{} expected vision_images_total to advance", key));
        }
        if (mm_prompt.has_audio && after.audio_clips_total <= before.audio_clips_total) {
            throw BenchError(std::format("{} expected audio_clips_total to advance", key));
        }
        if (vis_us_acc != nullptr) {
            *vis_us_acc +=
                sat_sub_u64_local(after.vision_encode_time_us, before.vision_encode_time_us);
        }
        if (aud_us_acc != nullptr) {
            *aud_us_acc +=
                sat_sub_u64_local(after.audio_encode_time_us, before.audio_encode_time_us);
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_once(false, nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 multimodal prefill");

    std::vector<double> ttft_samples;
    ttft_samples.reserve(static_cast<size_t>(rt.iters));
    uint64_t total_vis_us = 0ULL;
    uint64_t total_aud_us = 0ULL;

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        ttft_samples.push_back(run_once(true, &total_vis_us, &total_aud_us));
        window.sample_peak();
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    BenchExtraMap extras;
    extras.emplace("prompt_tokens", static_cast<uint64_t>(mm_prompt.tokens.size()));
    extras.emplace("media_soft_tokens", static_cast<uint64_t>(mm_prompt.total_soft_tokens));
    if (total_vis_us > 0ULL) {
        extras.emplace("vision_encode_ms_per_req", (static_cast<double>(total_vis_us) / 1000.0) /
                                                       static_cast<double>(rt.iters));
    }
    if (total_aud_us > 0ULL) {
        extras.emplace("audio_encode_ms_per_req", (static_cast<double>(total_aud_us) / 1000.0) /
                                                      static_cast<double>(rt.iters));
    }

    out_cases.push_back(make_l2_case(std::format("l2_{}_ttft_ms", key), "ttft_multimodal", "ms",
                                     "lower_is_better", compute_stats(ttft_samples), telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, std::move(extras)));
}

struct ScopedModelUnload {
    warp_engine_t* engine = nullptr;
    std::string model_id;

    ScopedModelUnload(warp_engine_t* eng, std::string id) noexcept
        : engine(eng), model_id(std::move(id)) {}
    ~ScopedModelUnload() noexcept {
        if (engine != nullptr && !model_id.empty()) {
            (void)warp_model_set_residency(engine, model_id.c_str(), WARP_RESIDENCY_UNLOADED);
        }
    }

    ScopedModelUnload(const ScopedModelUnload&) = delete;
    ScopedModelUnload& operator=(const ScopedModelUnload&) = delete;
    ScopedModelUnload(ScopedModelUnload&&) = delete;
    ScopedModelUnload& operator=(ScopedModelUnload&&) = delete;
};

struct ClassifyPayloadSpec {
    warp_classify_mode_t mode = WARP_CLASSIFY_MODE_SEPARATE;
    std::vector<int32_t> tokens;
    std::vector<int32_t> seq_offsets;
    std::vector<int32_t> seg_lengths;
    std::vector<int32_t> markers;
};

struct PplxL2Runtime {
    const GpuBenchContext& ctx;
    warp_engine_t* engine = nullptr;
    int event_fd = -1;
    warp_model_info_t model_info{};
    std::vector<int32_t> token_pool;
    double gddr7_bw_gbs = 0.0;
    int warmup = kDefaultL2Warmup;
    int iters = kDefaultL2Iters;
    uint64_t next_request_id = 1ULL;
};

[[nodiscard]] int64_t current_ru_majflt() noexcept {
    rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0;
    }
    return static_cast<int64_t>(ru.ru_majflt);
}

[[nodiscard]] ClassifyPayloadSpec
build_single_separate_payload(const std::vector<int32_t>& token_pool, uint32_t vocab_size,
                              int total_tokens, uint64_t seed) {
    ClassifyPayloadSpec spec{};
    spec.mode = WARP_CLASSIFY_MODE_SEPARATE;
    spec.tokens = make_suffix_tokens(token_pool, total_tokens, seed);
    const auto vocab_i32 = static_cast<int32_t>(vocab_size);
    if (total_tokens >= 4 && kPplxSeparatorTokenId < vocab_i32) {
        spec.tokens[static_cast<size_t>(total_tokens / 2)] = kPplxSeparatorTokenId;
    }
    if (kPplxMarkerTokenId < vocab_i32) {
        spec.tokens.back() = kPplxMarkerTokenId;
    }
    spec.seq_offsets = {0, total_tokens};
    spec.markers = {total_tokens - 1};
    return spec;
}

[[nodiscard]] ClassifyPayloadSpec
build_multi_separate_payload(const std::vector<int32_t>& token_pool, uint32_t vocab_size,
                             int num_questions, int ctx_tokens, int q_tokens, uint64_t seed) {
    const auto vocab_i32 = static_cast<int32_t>(vocab_size);
    std::vector<int32_t> ctx = make_suffix_tokens(token_pool, ctx_tokens, seed);
    if (kPplxSeparatorTokenId < vocab_i32) {
        ctx.back() = kPplxSeparatorTokenId;
    }

    ClassifyPayloadSpec spec{};
    spec.mode = WARP_CLASSIFY_MODE_SEPARATE;
    const int seq_len = ctx_tokens + q_tokens;
    spec.tokens.reserve(static_cast<size_t>(num_questions) * static_cast<size_t>(seq_len));
    spec.seq_offsets.reserve(static_cast<size_t>(num_questions) + 1U);
    spec.markers.reserve(static_cast<size_t>(num_questions));
    spec.seq_offsets.push_back(0);

    for (int q = 0; q < num_questions; ++q) {
        std::vector<int32_t> q_chunk =
            make_suffix_tokens(token_pool, q_tokens, seed + 100ULL + static_cast<uint64_t>(q));
        if (kPplxMarkerTokenId < vocab_i32) {
            q_chunk.back() = kPplxMarkerTokenId;
        }
        spec.tokens.insert(spec.tokens.end(), ctx.begin(), ctx.end());
        spec.tokens.insert(spec.tokens.end(), q_chunk.begin(), q_chunk.end());
        const auto end_off = static_cast<int32_t>(spec.tokens.size());
        spec.seq_offsets.push_back(end_off);
        spec.markers.push_back(end_off - 1);
    }
    return spec;
}

[[nodiscard]] ClassifyPayloadSpec
build_multi_isolated_payload(const std::vector<int32_t>& token_pool, uint32_t vocab_size,
                             int num_questions, int ctx_tokens, int q_tokens, uint64_t seed) {
    const auto vocab_i32 = static_cast<int32_t>(vocab_size);
    std::vector<int32_t> ctx = make_suffix_tokens(token_pool, ctx_tokens, seed);
    if (kPplxSeparatorTokenId < vocab_i32) {
        ctx.back() = kPplxSeparatorTokenId;
    }

    ClassifyPayloadSpec spec{};
    spec.mode = WARP_CLASSIFY_MODE_ISOLATED;
    spec.tokens.reserve(static_cast<size_t>(ctx_tokens) +
                        (static_cast<size_t>(num_questions) * static_cast<size_t>(q_tokens)));
    spec.tokens.insert(spec.tokens.end(), ctx.begin(), ctx.end());
    spec.seq_offsets = {0, num_questions + 1};
    spec.seg_lengths.reserve(static_cast<size_t>(num_questions) + 1U);
    spec.seg_lengths.push_back(ctx_tokens);
    spec.markers.reserve(static_cast<size_t>(num_questions));

    for (int q = 0; q < num_questions; ++q) {
        std::vector<int32_t> q_chunk =
            make_suffix_tokens(token_pool, q_tokens, seed + 100ULL + static_cast<uint64_t>(q));
        if (kPplxMarkerTokenId < vocab_i32) {
            q_chunk.back() = kPplxMarkerTokenId;
        }
        spec.tokens.insert(spec.tokens.end(), q_chunk.begin(), q_chunk.end());
        spec.seg_lengths.push_back(q_tokens);
        spec.markers.push_back(static_cast<int32_t>(spec.tokens.size()) - 1);
    }
    return spec;
}

void submit_classify_payload(warp_engine_t* engine, const char* model_id, uint64_t req_id,
                             const ClassifyPayloadSpec& spec) {
    const uint32_t tok_off = static_cast<uint32_t>(sizeof(warp_classify_payload_header_t));
    const uint32_t tok_bytes = static_cast<uint32_t>(spec.tokens.size() * sizeof(int32_t));
    const uint32_t seq_off = tok_off + tok_bytes;
    const uint32_t seq_bytes = static_cast<uint32_t>(spec.seq_offsets.size() * sizeof(int32_t));
    const uint32_t seg_bytes = static_cast<uint32_t>(spec.seg_lengths.size() * sizeof(int32_t));
    const uint32_t seg_off = (seg_bytes > 0U) ? (seq_off + seq_bytes) : 0U;
    const uint32_t mrk_off = seq_off + seq_bytes + seg_bytes;
    const uint32_t mrk_bytes = static_cast<uint32_t>(spec.markers.size() * sizeof(int32_t));
    const uint64_t total_bytes = static_cast<uint64_t>(mrk_off) + static_cast<uint64_t>(mrk_bytes);

    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(warp_staging_lease_t);
    check_status(warp_staging_acquire(engine, total_bytes, &lease), "warp_staging_acquire");
    StagingLeaseGuard lease_guard(engine, lease.handle);

    warp_classify_payload_header_t hdr{};
    hdr.struct_size = sizeof(warp_classify_payload_header_t);
    hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
    hdr.mode = static_cast<uint32_t>(spec.mode);
    hdr.total_tokens = static_cast<uint32_t>(spec.tokens.size());
    hdr.num_questions = static_cast<uint32_t>(spec.markers.size());
    hdr.num_seqs_or_units = static_cast<uint32_t>(spec.seq_offsets.size() - 1U);
    hdr.num_segments = static_cast<uint32_t>(spec.seg_lengths.size());
    hdr.tokens_byte_offset = tok_off;
    hdr.seq_offsets_byte_offset = seq_off;
    hdr.seg_lengths_byte_offset = seg_off;
    hdr.markers_byte_offset = mrk_off;
    hdr.reserved = 0U;

    auto* base = static_cast<std::byte*>(lease.data);
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, spec.tokens.data(), tok_bytes);
    std::memcpy(base + seq_off, spec.seq_offsets.data(), seq_bytes);
    if (seg_bytes > 0U) {
        std::memcpy(base + seg_off, spec.seg_lengths.data(), seg_bytes);
    }
    std::memcpy(base + mrk_off, spec.markers.data(), mrk_bytes);

    warp_request_t req{};
    req.struct_size = sizeof(warp_request_t);
    req.task_kind = static_cast<uint32_t>(WARP_TASK_CLASSIFY);
    req.request_id = req_id;
    req.model_id = model_id;
    req.prompt_tokens = nullptr;
    req.prompt_token_count = hdr.total_tokens;
    req.staging_lease_handle = lease.handle;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P0_SYSTEM1);
    check_status(warp_submit(engine, &req), "warp_submit(classify)");
    lease_guard.dismiss();
}

void validate_classify_event(const warp_event_t& ev, std::string_view label) {
    check_status(static_cast<warp_status_t>(ev.status), label);
    if (ev.event_kind != static_cast<uint8_t>(WARP_EVENT_CLASSIFY) ||
        ev.output_slab_kind != static_cast<uint8_t>(WARP_SLAB_CLASSIFY) ||
        ev.aux_u32 != kPplxReadoutClasses ||
        ev.output_slab_bytes != (kPplxReadoutClasses * sizeof(float)) ||
        ev.output_slab_data == nullptr) {
        throw BenchError(std::format("{} received malformed WARP_EVENT_CLASSIFY", label));
    }
    const auto* logits = static_cast<const float*>(ev.output_slab_data);
    for (uint32_t c = 0U; c < kPplxReadoutClasses; ++c) {
        if (!std::isfinite(logits[c])) {
            throw BenchError(std::format("{} emitted non-finite readout logit", label));
        }
    }
}

[[nodiscard]] double run_classify_once(PplxL2Runtime& rt, const ClassifyPayloadSpec& spec,
                                       std::string_view label) {
    const uint64_t req_id = rt.next_request_id++;
    uint32_t seen_questions = 0U;
    bool finished = false;

    const auto t0 = std::chrono::steady_clock::now();
    submit_classify_payload(rt.engine, rt.model_info.model_id, req_id, spec);
    drain_events_until(
        rt.engine, rt.event_fd, [&]() { return finished; },
        [&](const warp_event_t& ev) {
            if (ev.request_id != req_id) {
                throw BenchError(std::format("{} received event for unexpected req_id {}", label,
                                             ev.request_id));
            }
            validate_classify_event(ev, label);
            ++seen_questions;
            if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                finished = true;
            }
        });
    const auto t1 = std::chrono::steady_clock::now();

    if (seen_questions != static_cast<uint32_t>(spec.markers.size())) {
        throw BenchError(std::format("{} expected {} classify events, got {}", label,
                                     spec.markers.size(), seen_questions));
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct PplxCaseEmitSpec {
    std::string_view key;
    std::string_view throughput_suffix;
    std::string_view throughput_metric;
    std::string_view throughput_unit;
    int min_warmup = kDefaultL2Warmup;
    int min_iters = kDefaultL2Iters;
    bool report_mbu = false;
    bool has_short_sla = false;
    bool is_m32_sla = false;
};

void run_pplx_classify_case(PplxL2Runtime& rt, const PplxCaseEmitSpec& emit,
                            const ClassifyPayloadSpec& spec, std::vector<BenchCase>& out_cases) {
    const int warmup = std::max(rt.warmup, emit.min_warmup);
    const int iters = std::max(rt.iters, emit.min_iters);
    for (int i = 0; i < warmup; ++i) {
        (void)run_classify_once(rt, spec, emit.key);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 classify");

    std::vector<double> lat_ms_samples;
    std::vector<double> rate_samples;
    lat_ms_samples.reserve(static_cast<size_t>(iters));
    rate_samples.reserve(static_cast<size_t>(iters));
    const double rate_numerator =
        (emit.throughput_unit == "q/s") ? static_cast<double>(spec.markers.size()) : 1.0;

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < iters; ++i) {
        const double ms = run_classify_once(rt, spec, emit.key);
        window.sample_peak();
        lat_ms_samples.push_back(ms);
        rate_samples.push_back((rate_numerator * 1000.0) / std::max(ms, 1e-9));
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);

    const BenchStats lat_stats = compute_stats(lat_ms_samples);
    std::optional<double> sla_limit;
    if (emit.has_short_sla) {
        sla_limit = compute_pplx_short_classify_sla_ms(rt.ctx.probe_res.tier, rt.gddr7_bw_gbs,
                                                       emit.is_m32_sla);
    }
    std::optional<double> mbu_pct;
    if (emit.report_mbu) {
        const double mbu = compute_l2_classify_mbu_pct(lat_stats.p50, rt.gddr7_bw_gbs,
                                                       rt.model_info.active_weight_bytes_per_token);
        if (mbu > 0.0) {
            mbu_pct = mbu;
        }
    }

    out_cases.push_back(make_l2_case(std::format("l2_{}_latency_ms", emit.key), "classify_latency",
                                     "ms", "lower_is_better", lat_stats, telemetry, pinned_mib,
                                     sla_limit, mbu_pct));
    if (!emit.throughput_suffix.empty()) {
        out_cases.push_back(make_l2_case(std::format("l2_{}_{}", emit.key, emit.throughput_suffix),
                                         std::string(emit.throughput_metric),
                                         std::string(emit.throughput_unit), "higher_is_better",
                                         compute_stats(rate_samples), telemetry, pinned_mib));
    }
}

void run_pplx_ram_parking_case(PplxL2Runtime& rt, std::vector<BenchCase>& out_cases) {
    auto run_cycle = [&](double& park_ms, double& unpark_ms) {
        const auto t_park0 = std::chrono::steady_clock::now();
        check_status(
            warp_model_set_residency(rt.engine, rt.model_info.model_id, WARP_RESIDENCY_RAM_PARKED),
            "warp_model_set_residency(RAM_PARKED)");
        const auto t_park1 = std::chrono::steady_clock::now();
        park_ms = std::chrono::duration<double, std::milli>(t_park1 - t_park0).count();

        const warp_model_info_t parked_info =
            query_model_info_by_id(rt.engine, rt.model_info.model_id);
        if (parked_info.residency != static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED) ||
            parked_info.vram_weights_bytes != 0ULL) {
            throw BenchError("ram_parking expected RAM_PARKED with 0 VRAM weight bytes");
        }
        const bool is_mlocked = (parked_info.is_mlocked != 0U);
        const int64_t majflt_before = current_ru_majflt();

        const auto t_unpark0 = std::chrono::steady_clock::now();
        check_status(
            warp_model_set_residency(rt.engine, rt.model_info.model_id, WARP_RESIDENCY_VRAM_ACTIVE),
            "warp_model_set_residency(VRAM_ACTIVE)");
        const auto t_unpark1 = std::chrono::steady_clock::now();
        unpark_ms = std::chrono::duration<double, std::milli>(t_unpark1 - t_unpark0).count();

        const int64_t majflt_delta = current_ru_majflt() - majflt_before;
        const warp_model_info_t active_info =
            query_model_info_by_id(rt.engine, rt.model_info.model_id);
        if (active_info.residency != static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE) ||
            active_info.host_mlocked_bytes != 0ULL) {
            throw BenchError("ram_parking expected VRAM_ACTIVE with 0 host_mlocked_bytes");
        }
        if (is_mlocked && majflt_delta > 0) {
            throw BenchError(std::format(
                "ram_parking unpark incurred {} major page faults while mlocked", majflt_delta));
        }
    };

    for (int i = 0; i < rt.warmup; ++i) {
        double p = 0.0;
        double u = 0.0;
        run_cycle(p, u);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 ram_parking");

    std::vector<double> park_samples;
    std::vector<double> unpark_samples;
    park_samples.reserve(static_cast<size_t>(rt.iters));
    unpark_samples.reserve(static_cast<size_t>(rt.iters));

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        double p = 0.0;
        double u = 0.0;
        run_cycle(p, u);
        window.sample_peak();
        park_samples.push_back(p);
        unpark_samples.push_back(u);
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);

    // Post-unpark sanity pass verifying reloaded weights produce finite readout logits.
    const ClassifyPayloadSpec sanity_spec =
        build_single_separate_payload(rt.token_pool, rt.model_info.vocab_size, 32, 0xFACE0001ULL);
    (void)run_classify_once(rt, sanity_spec, "ram_parking_verify");

    out_cases.push_back(make_l2_case("l2_ram_parking_park_ms", "ram_parking_park", "ms",
                                     "lower_is_better", compute_stats(park_samples), telemetry,
                                     pinned_mib));
    out_cases.push_back(make_l2_case("l2_ram_parking_unpark_ms", "ram_parking_unpark", "ms",
                                     "lower_is_better", compute_stats(unpark_samples), telemetry,
                                     pinned_mib));
}

void run_pplx_coexist_case(PplxL2Runtime& rt, const std::string& coexist_file_path,
                           bool tied_bf16_lm_head, std::vector<BenchCase>& out_cases) {
    auto opened = WarpFile::open(std::filesystem::path(coexist_file_path));
    if (!opened.ok()) {
        throw BenchError(std::format("failed to open coexist .warp file '{}': {}",
                                     coexist_file_path, opened.error));
    }
    auto meta_res = opened.value->read_section_text("meta");
    if (!meta_res.ok()) {
        throw BenchError(
            std::format("failed to read coexist .warp meta section: {}", meta_res.error));
    }
    auto tok_res = opened.value->read_section_text("tokenizer");
    if (!tok_res.ok()) {
        throw BenchError(
            std::format("failed to read coexist .warp tokenizer section: {}", tok_res.error));
    }
    const L2MetaInfo coexist_meta = parse_l2_meta_info(*meta_res.value, *tok_res.value);
    const std::string coexist_id =
        extract_meta_model_id(*meta_res.value).value_or("gemma4:12b-it-qat");

    warp_model_config_t coexist_cfg{};
    coexist_cfg.struct_size = sizeof(warp_model_config_t);
    coexist_cfg.flags =
        tied_bf16_lm_head ? WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD : WARP_MODEL_FLAG_NONE;
    coexist_cfg.model_id = coexist_id.c_str();
    coexist_cfg.model_path = coexist_file_path.c_str();
    coexist_cfg.max_batch = 1U;
    coexist_cfg.max_context_tokens = kPplxCoexistMaxContext;
    coexist_cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
    coexist_cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    coexist_cfg.target_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
    check_status(warp_model_load(rt.engine, &coexist_cfg, nullptr), "warp_model_load(coexist)");
    const ScopedModelUnload unload_guard(rt.engine, coexist_id);

    const warp_model_info_t coexist_info = query_model_info_by_id(rt.engine, coexist_id);
    const std::vector<int32_t> coexist_pool =
        build_safe_token_pool(coexist_info.vocab_size, coexist_meta);
    const std::vector<warp_logit_bias_t> coexist_eos_bias =
        build_eos_suppress_bias(coexist_meta, coexist_info.vocab_size);
    const std::vector<int32_t> gen_prompt = make_prompt_tokens(
        coexist_pool, coexist_meta.bos_token_id, kPplxCoexistGenPromptLen, 0xC0E41570ULL);
    const ClassifyPayloadSpec cls_spec =
        build_single_separate_payload(rt.token_pool, rt.model_info.vocab_size, 82, 0xC0E41571ULL);

    auto run_once = [&]() -> double {
        check_status(warp_cache_clear(rt.engine, coexist_id.c_str()), "warp_cache_clear(coexist)");
        const uint64_t gen_id = rt.next_request_id++;
        warp_request_t gen_req{};
        gen_req.struct_size = sizeof(warp_request_t);
        gen_req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
        gen_req.request_id = gen_id;
        gen_req.model_id = coexist_id.c_str();
        gen_req.prompt_tokens = gen_prompt.data();
        gen_req.prompt_token_count = static_cast<uint32_t>(gen_prompt.size());
        gen_req.max_new_tokens = static_cast<uint32_t>(kPplxCoexistGenTokens);
        gen_req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
        gen_req.temperature = 0.0F;
        gen_req.top_p = 1.0F;
        if (!coexist_eos_bias.empty()) {
            gen_req.logit_biases = coexist_eos_bias.data();
            gen_req.logit_bias_count = static_cast<uint32_t>(coexist_eos_bias.size());
        }
        check_status(warp_submit(rt.engine, &gen_req), "warp_submit(coexist gen)");

        bool gen_prefilled = false;
        bool gen_finished = false;
        struct ScopedRequestCancel {
            warp_engine_t* engine = nullptr;
            uint64_t request_id = 0ULL;
            bool active = false;

            ScopedRequestCancel(warp_engine_t* eng, uint64_t id) noexcept
                : engine(eng), request_id(id), active(true) {}
            ~ScopedRequestCancel() noexcept {
                if (active && engine != nullptr) {
                    (void)warp_cancel(engine, request_id);
                }
            }

            ScopedRequestCancel(const ScopedRequestCancel&) = delete;
            ScopedRequestCancel& operator=(const ScopedRequestCancel&) = delete;
            ScopedRequestCancel(ScopedRequestCancel&&) = delete;
            ScopedRequestCancel& operator=(ScopedRequestCancel&&) = delete;
        };
        ScopedRequestCancel gen_cancel_guard(rt.engine, gen_id);

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return gen_prefilled || gen_finished; },
            [&](const warp_event_t& ev) {
                if (ev.request_id != gen_id) {
                    return;
                }
                check_status(static_cast<warp_status_t>(ev.status), "coexist gen prefill event");
                gen_prefilled = true;
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    gen_finished = true;
                    gen_cancel_guard.active = false;
                }
            });

        const uint64_t cls_id = rt.next_request_id++;
        bool cls_finished = false;
        const auto t0 = std::chrono::steady_clock::now();
        submit_classify_payload(rt.engine, rt.model_info.model_id, cls_id, cls_spec);
        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return cls_finished; },
            [&](const warp_event_t& ev) {
                if (ev.request_id == cls_id) {
                    validate_classify_event(ev, "coexist_12b_pplx");
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        cls_finished = true;
                    }
                } else if (ev.request_id == gen_id) {
                    check_status(static_cast<warp_status_t>(ev.status), "coexist gen decode event");
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        gen_finished = true;
                        gen_cancel_guard.active = false;
                    }
                }
            });
        const auto t1 = std::chrono::steady_clock::now();

        if (!gen_finished) {
            gen_cancel_guard.active = false;
            const warp_status_t cst = warp_cancel(rt.engine, gen_id);
            if (cst != WARP_OK && cst != WARP_ERR_NOT_FOUND) {
                check_status(cst, "warp_cancel(coexist gen)");
            }
            drain_events_until(
                rt.engine, rt.event_fd, [&]() { return gen_finished; },
                [&](const warp_event_t& ev) {
                    if (ev.request_id != gen_id) {
                        return;
                    }
                    const auto st = static_cast<warp_status_t>(ev.status);
                    if (st != WARP_OK && st != WARP_ERR_CANCELLED) {
                        check_status(st, "coexist gen cancel drain");
                    }
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        gen_finished = true;
                    }
                });
        }

        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_once();
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 coexist_12b_pplx");

    std::vector<double> lat_samples;
    std::vector<double> rate_samples;
    lat_samples.reserve(static_cast<size_t>(rt.iters));
    rate_samples.reserve(static_cast<size_t>(rt.iters));

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const double ms = run_once();
        window.sample_peak();
        lat_samples.push_back(ms);
        rate_samples.push_back(1000.0 / std::max(ms, 1e-9));
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);

    out_cases.push_back(make_l2_case("l2_coexist_12b_pplx_latency_ms", "classify_coexist_latency",
                                     "ms", "lower_is_better", compute_stats(lat_samples), telemetry,
                                     pinned_mib));
    out_cases.push_back(make_l2_case("l2_coexist_12b_pplx_req_s", "classify_coexist_throughput",
                                     "req/s", "higher_is_better", compute_stats(rate_samples),
                                     telemetry, pinned_mib));
}

BenchResult run_pplx_l2_bench(const BenchCliOptions& options,
                              const std::vector<std::string>& selected_cases) {
    auto is_enabled = [&](std::string_view key) noexcept {
        return selected_cases.empty() ||
               std::ranges::find(selected_cases, key) != selected_cases.end();
    };

    auto opened = WarpFile::open(std::filesystem::path(options.file_path));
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
    auto tok_json_res = warp_file.read_section_text("tokenizer");
    if (!tok_json_res.ok()) {
        throw BenchError(
            std::format("failed to read .warp tokenizer section: {}", tok_json_res.error));
    }
    const L2MetaInfo meta_info = parse_l2_meta_info(*meta_res.value, *tok_json_res.value);

    GpuBenchContext ctx(options.device_index);

    warp_engine_options_t engine_opts{};
    engine_opts.struct_size = sizeof(warp_engine_options_t);
    engine_opts.device_index = options.device_index;
    engine_opts.preprobed_result = &ctx.probe_res;

    warp_engine_t* raw_engine = nullptr;
    check_status(warp_engine_create(&engine_opts, &raw_engine), "warp_engine_create");
    const UniqueWarpEngine engine(raw_engine);

    int event_fd = -1;
    check_status(warp_engine_event_fd(engine.get(), WARP_PIPELINE_A, &event_fd),
                 "warp_engine_event_fd");

    warp_model_config_t model_cfg{};
    model_cfg.struct_size = sizeof(warp_model_config_t);
    model_cfg.flags = WARP_MODEL_FLAG_NONE;
    model_cfg.model_id = options.model_id.c_str();
    model_cfg.model_path = options.file_path.c_str();
    model_cfg.max_batch = 1U;
    model_cfg.max_context_tokens = kPplxL2MaxContextTokens;
    model_cfg.target_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
    check_status(warp_model_load(engine.get(), &model_cfg, nullptr), "warp_model_load");

    const warp_model_info_t model_info = query_model_info_by_id(engine.get(), options.model_id);

    BenchResult result = ctx.make_result();
    result.model_id = std::string(model_info.model_id);
    result.model_sha256 = model_sha256;

    PplxL2Runtime rt{
        .ctx = ctx,
        .engine = engine.get(),
        .event_fd = event_fd,
        .model_info = model_info,
        .token_pool = build_safe_token_pool(model_info.vocab_size, meta_info),
        .gddr7_bw_gbs = result.prober_roofline->gddr7_bw_gbs,
        .warmup = options.warmup,
        .iters = options.iters,
        .next_request_id = 1ULL,
    };

    if (is_enabled("classify_short_m32")) {
        const ClassifyPayloadSpec spec =
            build_single_separate_payload(rt.token_pool, model_info.vocab_size, 32, 0x1001ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_short_m32",
                                   .throughput_suffix = "req_s",
                                   .throughput_metric = "classify_throughput",
                                   .throughput_unit = "req/s",
                                   .min_warmup = kPplxMinShortWarmup,
                                   .min_iters = kPplxMinShortIters,
                                   .report_mbu = true,
                                   .has_short_sla = true,
                                   .is_m32_sla = true,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_short_noul")) {
        const ClassifyPayloadSpec spec =
            build_single_separate_payload(rt.token_pool, model_info.vocab_size, 82, 0x1002ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_short_noul",
                                   .throughput_suffix = "req_s",
                                   .throughput_metric = "classify_throughput",
                                   .throughput_unit = "req/s",
                                   .min_warmup = kPplxMinShortWarmup,
                                   .min_iters = kPplxMinShortIters,
                                   .report_mbu = true,
                                   .has_short_sla = true,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_choice_4")) {
        const ClassifyPayloadSpec spec =
            build_single_separate_payload(rt.token_pool, model_info.vocab_size, 117, 0x1003ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_choice_4",
                                   .throughput_suffix = "req_s",
                                   .throughput_metric = "classify_throughput",
                                   .throughput_unit = "req/s",
                                   .min_warmup = kPplxMinShortWarmup,
                                   .min_iters = kPplxMinShortIters,
                                   .report_mbu = false,
                                   .has_short_sla = false,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_opts_255")) {
        const ClassifyPayloadSpec spec =
            build_single_separate_payload(rt.token_pool, model_info.vocab_size, 2048, 0x1004ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_opts_255",
                                   .throughput_suffix = "req_s",
                                   .throughput_metric = "classify_throughput",
                                   .throughput_unit = "req/s",
                                   .min_warmup = kDefaultL2Warmup,
                                   .min_iters = kDefaultL2Iters,
                                   .report_mbu = false,
                                   .has_short_sla = false,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_multi_sep")) {
        const ClassifyPayloadSpec spec =
            build_multi_separate_payload(rt.token_pool, model_info.vocab_size, kPplxMultiQuestions,
                                         kPplxMultiCtxTokens, kPplxMultiQuestionTokens, 0x1005ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_multi_sep",
                                   .throughput_suffix = "q_s",
                                   .throughput_metric = "classify_question_throughput",
                                   .throughput_unit = "q/s",
                                   .min_warmup = kDefaultL2Warmup,
                                   .min_iters = kDefaultL2Iters,
                                   .report_mbu = false,
                                   .has_short_sla = false,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_multi_iso")) {
        const ClassifyPayloadSpec spec =
            build_multi_isolated_payload(rt.token_pool, model_info.vocab_size, kPplxMultiQuestions,
                                         kPplxMultiCtxTokens, kPplxMultiQuestionTokens, 0x1005ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_multi_iso",
                                   .throughput_suffix = "q_s",
                                   .throughput_metric = "classify_question_throughput",
                                   .throughput_unit = "q/s",
                                   .min_warmup = kDefaultL2Warmup,
                                   .min_iters = kDefaultL2Iters,
                                   .report_mbu = false,
                                   .has_short_sla = false,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("classify_ctx_4096")) {
        const ClassifyPayloadSpec spec =
            build_single_separate_payload(rt.token_pool, model_info.vocab_size, 4096, 0x1006ULL);
        run_pplx_classify_case(rt,
                               PplxCaseEmitSpec{
                                   .key = "classify_ctx_4096",
                                   .throughput_suffix = "",
                                   .throughput_metric = "",
                                   .throughput_unit = "",
                                   .min_warmup = kDefaultL2Warmup,
                                   .min_iters = kDefaultL2Iters,
                                   .report_mbu = false,
                                   .has_short_sla = false,
                                   .is_m32_sla = false,
                               },
                               spec, result.cases);
    }
    if (is_enabled("ram_parking")) {
        run_pplx_ram_parking_case(rt, result.cases);
    }
    if (!options.l2_policy.coexist_file_path.empty() && is_enabled("coexist_12b_pplx")) {
        run_pplx_coexist_case(rt, options.l2_policy.coexist_file_path,
                              options.l2_policy.tied_bf16_lm_head, result.cases);
    }

    finalize_result_telemetry(result);
    return result;
}

// ---- Pipeline B EmbeddingGemma-2 L2 benchmark ----

struct Embgemma2L2Runtime {
    const GpuBenchContext& ctx;
    warp_engine_t* engine = nullptr;
    int event_fd_a = -1;
    int event_fd_b = -1;
    warp_model_info_t model_info{};
    const L2MetaInfo& meta_info;
    std::vector<int32_t> token_pool;
    int warmup = kDefaultL2Warmup;
    int iters = kDefaultL2Iters;
    uint64_t next_request_id = 1ULL;
};

struct EmbedPayloadSpec {
    std::vector<int32_t> tokens;
    std::vector<uint32_t> seq_offsets;
    std::vector<L2MediaItem> items;
    std::vector<uint32_t> item_seq_indices;
    uint32_t total_soft_tokens = 0U;
    bool has_image = false;
    bool has_audio = false;
};

[[nodiscard]] std::vector<std::byte> make_l2_media_mel128(uint32_t mel_frames) {
    const size_t total_floats = static_cast<size_t>(mel_frames) * size_t{kEmbg2AudioMelBins};
    std::vector<std::byte> out(total_floats * sizeof(float));
    auto* const ptr = reinterpret_cast<float*>(out.data());
    for (uint32_t f = 0U; f < mel_frames; ++f) {
        for (uint32_t b = 0U; b < kEmbg2AudioMelBins; ++b) {
            const float v = -4.0F + (2.5F * std::sin((0.031F * static_cast<float>(f)) +
                                                     (0.11F * static_cast<float>(b))));
            ptr[(static_cast<size_t>(f) * size_t{kEmbg2AudioMelBins}) + static_cast<size_t>(b)] = v;
        }
    }
    return out;
}

[[nodiscard]] EmbedPayloadSpec build_embed_text_payload(const Embgemma2L2Runtime& rt,
                                                        uint32_t batch_size, int seq_len,
                                                        uint64_t seed) {
    EmbedPayloadSpec spec{};
    spec.tokens.reserve(static_cast<size_t>(batch_size) * static_cast<size_t>(seq_len));
    spec.seq_offsets.reserve(static_cast<size_t>(batch_size) + 1U);
    spec.seq_offsets.push_back(0U);
    for (uint32_t b = 0U; b < batch_size; ++b) {
        const std::vector<int32_t> seq = make_prompt_tokens(
            rt.token_pool, rt.meta_info.bos_token_id, seq_len, seed + static_cast<uint64_t>(b));
        spec.tokens.insert(spec.tokens.end(), seq.begin(), seq.end());
        spec.seq_offsets.push_back(static_cast<uint32_t>(spec.tokens.size()));
    }
    return spec;
}

[[nodiscard]] EmbedPayloadSpec
build_embed_multimodal_payload(const Embgemma2L2Runtime& rt, bool with_image, uint32_t mel_frames,
                               const std::vector<std::byte>& rgb8,
                               const std::vector<std::byte>& mel128) {
    EmbedPayloadSpec spec{};
    spec.has_image = with_image;
    spec.has_audio = (mel_frames > 0U);

    const std::vector<int32_t> prefix = make_prompt_tokens(rt.token_pool, rt.meta_info.bos_token_id,
                                                           kL2MediaPrefixTextTokens, 0xE24D0001ULL);
    spec.tokens.insert(spec.tokens.end(), prefix.begin(), prefix.end());

    if (with_image) {
        if (rt.meta_info.boi_token_id < 0 || rt.meta_info.image_token_id < 0 ||
            rt.meta_info.eoi_token_id < 0) {
            throw BenchError("embeddinggemma-2 image case requires vision_config token IDs");
        }
        spec.tokens.push_back(rt.meta_info.boi_token_id);
        const auto tok_off = static_cast<uint32_t>(spec.tokens.size());
        spec.tokens.insert(spec.tokens.end(), kL2MediaImageSoftTokens, rt.meta_info.image_token_id);
        spec.tokens.push_back(rt.meta_info.eoi_token_id);
        spec.items.push_back(L2MediaItem{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = tok_off,
            .token_count = kL2MediaImageSoftTokens,
            .dim0 = kL2MediaImageHeight,
            .dim1 = kL2MediaImageWidth,
            .dim2 = 3U,
            .bytes = rgb8,
        });
        spec.item_seq_indices.push_back(0U);
        spec.total_soft_tokens += kL2MediaImageSoftTokens;
    }

    if (with_image && mel_frames > 0U) {
        const std::vector<int32_t> mid =
            make_suffix_tokens(rt.token_pool, kL2MediaMidTextTokens, 0xE24D0002ULL);
        spec.tokens.insert(spec.tokens.end(), mid.begin(), mid.end());
    }

    if (mel_frames > 0U) {
        if (rt.meta_info.boa_token_id < 0 || rt.meta_info.audio_token_id < 0 ||
            rt.meta_info.eoa_token_id < 0) {
            throw BenchError("embeddinggemma-2 audio case requires audio_config token IDs");
        }
        const uint32_t soft_tokens = (mel_frames + 3U) / 4U;
        spec.tokens.push_back(rt.meta_info.boa_token_id);
        const auto tok_off = static_cast<uint32_t>(spec.tokens.size());
        spec.tokens.insert(spec.tokens.end(), soft_tokens, rt.meta_info.audio_token_id);
        spec.tokens.push_back(rt.meta_info.eoa_token_id);
        spec.items.push_back(L2MediaItem{
            .kind = WARP_MEDIA_AUDIO_MEL128,
            .token_offset = tok_off,
            .token_count = soft_tokens,
            .dim0 = mel_frames,
            .dim1 = kEmbg2AudioMelBins,
            .dim2 = static_cast<uint32_t>(sizeof(float)),
            .bytes = mel128,
        });
        spec.item_seq_indices.push_back(0U);
        spec.total_soft_tokens += soft_tokens;
    }

    const std::vector<int32_t> suffix =
        make_suffix_tokens(rt.token_pool, kL2MediaSuffixTextTokens, 0xE24D0003ULL);
    spec.tokens.insert(spec.tokens.end(), suffix.begin(), suffix.end());
    spec.seq_offsets = {0U, static_cast<uint32_t>(spec.tokens.size())};
    return spec;
}

void submit_embed_payload(warp_engine_t* engine, const char* model_id, uint64_t req_id,
                          const EmbedPayloadSpec& spec, uint32_t dimensions, uint64_t hash_seed) {
    const uint32_t batch_size = static_cast<uint32_t>(spec.seq_offsets.size() - 1U);
    uint64_t cursor = sizeof(warp_embed_payload_header_t);

    const auto tok_off = static_cast<uint32_t>(cursor);
    const uint64_t tok_bytes = static_cast<uint64_t>(spec.tokens.size()) * sizeof(int32_t);
    cursor += tok_bytes;

    const auto off_off = static_cast<uint32_t>(cursor);
    const uint64_t off_bytes = static_cast<uint64_t>(spec.seq_offsets.size()) * sizeof(uint32_t);
    cursor += off_bytes;

    uint32_t items_off = 0U;
    uint32_t seq_idx_off = 0U;
    std::vector<uint64_t> item_byte_offsets;
    if (!spec.items.empty()) {
        cursor = round_up_u64(cursor, alignof(warp_media_item_desc_t));
        items_off = static_cast<uint32_t>(cursor);
        cursor += static_cast<uint64_t>(spec.items.size()) * sizeof(warp_media_item_desc_t);

        cursor = round_up_u64(cursor, alignof(uint32_t));
        seq_idx_off = static_cast<uint32_t>(cursor);
        cursor += static_cast<uint64_t>(spec.item_seq_indices.size()) * sizeof(uint32_t);

        item_byte_offsets.reserve(spec.items.size());
        for (const L2MediaItem& item : spec.items) {
            cursor = round_up_u64(cursor, 64ULL);
            item_byte_offsets.push_back(cursor);
            cursor += static_cast<uint64_t>(item.bytes.size());
        }
    }

    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(warp_staging_lease_t);
    check_status(warp_staging_acquire(engine, cursor, &lease), "warp_staging_acquire(embed)");
    StagingLeaseGuard lease_guard(engine, lease.handle);

    auto* const base = static_cast<std::byte*>(lease.data);
    warp_embed_payload_header_t hdr{};
    hdr.struct_size = sizeof(warp_embed_payload_header_t);
    hdr.magic = WARP_EMBED_PAYLOAD_MAGIC;
    hdr.batch_size = batch_size;
    hdr.total_tokens = static_cast<uint32_t>(spec.tokens.size());
    hdr.item_count = static_cast<uint32_t>(spec.items.size());
    hdr.tokens_byte_offset = tok_off;
    hdr.seq_offsets_byte_offset = off_off;
    hdr.items_byte_offset = items_off;
    hdr.item_seq_indices_byte_offset = seq_idx_off;
    hdr.total_payload_bytes = cursor;

    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, spec.tokens.data(), static_cast<size_t>(tok_bytes));
    std::memcpy(base + off_off, spec.seq_offsets.data(), static_cast<size_t>(off_bytes));

    if (!spec.items.empty()) {
        std::memcpy(base + seq_idx_off, spec.item_seq_indices.data(),
                    spec.item_seq_indices.size() * sizeof(uint32_t));
        for (size_t i = 0U; i < spec.items.size(); ++i) {
            const L2MediaItem& item = spec.items[i];
            warp_media_item_desc_t desc{};
            desc.kind = item.kind;
            desc.token_offset = item.token_offset;
            desc.token_count = item.token_count;
            desc.dim0 = item.dim0;
            desc.dim1 = item.dim1;
            desc.dim2 = item.dim2;
            desc.byte_offset = item_byte_offsets[i];
            desc.byte_length = static_cast<uint64_t>(item.bytes.size());
            desc.content_hash_lo = mix_seed(hash_seed + (i * 2ULL) + 1ULL);
            desc.content_hash_hi = mix_seed((hash_seed << 8U) ^ (i + 17ULL));
            std::memcpy(base + items_off + (i * sizeof(desc)), &desc, sizeof(desc));
            std::memcpy(base + item_byte_offsets[i], item.bytes.data(), item.bytes.size());
        }
    }

    warp_request_t req{};
    req.struct_size = sizeof(warp_request_t);
    req.task_kind = static_cast<uint32_t>(WARP_TASK_EMBED);
    req.request_id = req_id;
    req.model_id = model_id;
    req.prompt_tokens = nullptr;
    req.prompt_token_count = 0U;
    req.staging_lease_handle = lease.handle;
    req.priority = static_cast<uint32_t>(WARP_PRIORITY_P0_ULTRA);
    req.flags = WARP_REQ_FLAG_NONE;
    req.embed_dimensions = dimensions;
    check_status(warp_submit(engine, &req), "warp_submit(embed)");
    lease_guard.dismiss();
}

void validate_unit_embedding_f32(std::span<const float> vec, std::string_view label) {
    double sum_sq = 0.0;
    for (const float v : vec) {
        if (!std::isfinite(v)) {
            throw BenchError(std::format("{} emitted non-finite embedding value", label));
        }
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(sum_sq);
    if (std::abs(norm - 1.0) > 1e-3) {
        throw BenchError(std::format("{} embedding L2 norm {} outside 1.0 +/- 1e-3", label, norm));
    }
}

[[nodiscard]] double run_embed_once(Embgemma2L2Runtime& rt, const EmbedPayloadSpec& spec,
                                    std::string_view label, uint64_t hash_seed) {
    const uint32_t expected_batch = static_cast<uint32_t>(spec.seq_offsets.size() - 1U);
    const uint32_t expected_dim =
        (rt.model_info.embedding_dim > 0U) ? rt.model_info.embedding_dim : kEmbg2EmbedDim;
    const uint64_t req_id = rt.next_request_id++;

    uint32_t seen_items = 0U;
    bool finished = false;
    std::vector<float> last_vec(expected_dim, 0.0F);

    const auto t0 = std::chrono::steady_clock::now();
    submit_embed_payload(rt.engine, rt.model_info.model_id, req_id, spec, expected_dim, hash_seed);
    drain_pipeline_events_until(
        rt.engine, WARP_PIPELINE_B, rt.event_fd_b, [&]() { return finished; },
        [&](const warp_event_t& ev) {
            if (ev.request_id != req_id) {
                throw BenchError(std::format("{} received event for unexpected req_id {}", label,
                                             ev.request_id));
            }
            check_status(static_cast<warp_status_t>(ev.status), label);
            if (ev.event_kind != static_cast<uint8_t>(WARP_EVENT_EMBED) ||
                ev.output_slab_kind != static_cast<uint8_t>(WARP_SLAB_EMBED) ||
                ev.aux_u32 != expected_dim ||
                ev.output_slab_bytes != (expected_dim * sizeof(float)) ||
                ev.output_slab_data == nullptr) {
                throw BenchError(std::format("{} received malformed WARP_EVENT_EMBED", label));
            }
            ++seen_items;
            if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                std::memcpy(last_vec.data(), ev.output_slab_data, ev.output_slab_bytes);
                finished = true;
            }
        });
    const auto t1 = std::chrono::steady_clock::now();

    if (seen_items != expected_batch) {
        throw BenchError(
            std::format("{} expected {} embed events, got {}", label, expected_batch, seen_items));
    }
    validate_unit_embedding_f32(last_vec, label);
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void run_embg2_text_latency_case(Embgemma2L2Runtime& rt, std::string_view case_id, int seq_len,
                                 std::optional<double> sla_limit,
                                 std::vector<BenchCase>& out_cases) {
    const EmbedPayloadSpec spec =
        build_embed_text_payload(rt, 1U, seq_len, 0xE27E0000ULL + static_cast<uint64_t>(seq_len));
    const int warmup = std::max(rt.warmup, kEmbg2MinShortWarmup);
    const int iters = std::max(rt.iters, kEmbg2MinShortIters);

    for (int i = 0; i < warmup; ++i) {
        (void)run_embed_once(rt, spec, case_id, 0x100ULL + static_cast<uint64_t>(i));
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 embed text latency");

    const warp_engine_metrics_t before = query_metrics(rt.engine);
    std::vector<double> lat_samples;
    lat_samples.reserve(static_cast<size_t>(iters));
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < iters; ++i) {
        lat_samples.push_back(
            run_embed_once(rt, spec, case_id, 0x200ULL + static_cast<uint64_t>(i)));
        window.sample_peak();
    }
    const CaseTelemetry telemetry = window.finish();
    const warp_engine_metrics_t after = query_metrics(rt.engine);
    const double pinned_mib = static_cast<double>(after.pinned_ram_peak_bytes) / kBytesPerMib;

    BenchExtraMap extras;
    extras.emplace("batch_size", uint64_t{1ULL});
    extras.emplace("seq_len", static_cast<uint64_t>(seq_len));
    extras.emplace("embed_graph_launches",
                   sat_sub_u64_local(after.embed_graph_launches, before.embed_graph_launches));
    extras.emplace("embed_eager_launches",
                   sat_sub_u64_local(after.embed_eager_launches, before.embed_eager_launches));

    out_cases.push_back(make_l2_case(std::string(case_id), "embed_latency", "ms", "lower_is_better",
                                     compute_stats(lat_samples), telemetry, pinned_mib, sla_limit,
                                     std::nullopt, std::move(extras)));
}

void run_embg2_text_throughput_case(Embgemma2L2Runtime& rt, std::string_view case_id,
                                    uint32_t batch_size, int seq_len,
                                    std::vector<BenchCase>& out_cases) {
    const EmbedPayloadSpec spec = build_embed_text_payload(
        rt, batch_size, seq_len, 0xE2BA0000ULL + static_cast<uint64_t>(batch_size));
    const int warmup = std::max(rt.warmup, kDefaultL2Warmup);
    const int iters = std::max(rt.iters, kEmbg2MinBatchIters);

    for (int i = 0; i < warmup; ++i) {
        (void)run_embed_once(rt, spec, case_id, 0x300ULL + static_cast<uint64_t>(i));
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 embed text throughput");

    std::vector<double> lat_samples;
    std::vector<double> emb_s_samples;
    lat_samples.reserve(static_cast<size_t>(iters));
    emb_s_samples.reserve(static_cast<size_t>(iters));
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < iters; ++i) {
        const double ms = run_embed_once(rt, spec, case_id, 0x400ULL + static_cast<uint64_t>(i));
        window.sample_peak();
        lat_samples.push_back(ms);
        emb_s_samples.push_back((static_cast<double>(batch_size) * 1000.0) / std::max(ms, 1e-9));
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);

    BenchExtraMap extras;
    extras.emplace("batch_size", static_cast<uint64_t>(batch_size));
    extras.emplace("seq_len", static_cast<uint64_t>(seq_len));
    extras.emplace("latency_p50_ms", compute_stats(lat_samples).p50);

    out_cases.push_back(make_l2_case(std::string(case_id), "embed_throughput", "emb/s",
                                     "higher_is_better", compute_stats(emb_s_samples), telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, std::move(extras)));
}

void run_embg2_multimodal_case(Embgemma2L2Runtime& rt, std::string_view case_id,
                               std::string_view metric, const EmbedPayloadSpec& spec,
                               uint32_t mel_frames, std::vector<BenchCase>& out_cases) {
    uint64_t hash_seed = 0xE2900001ULL;
    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_embed_once(rt, spec, case_id, hash_seed++);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before L2 embed multimodal");

    const warp_engine_metrics_t before = query_metrics(rt.engine);
    std::vector<double> lat_samples;
    lat_samples.reserve(static_cast<size_t>(rt.iters));
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        lat_samples.push_back(run_embed_once(rt, spec, case_id, hash_seed++));
        window.sample_peak();
    }
    const CaseTelemetry telemetry = window.finish();
    const warp_engine_metrics_t after = query_metrics(rt.engine);
    const double pinned_mib = static_cast<double>(after.pinned_ram_peak_bytes) / kBytesPerMib;

    if (spec.has_image && after.vision_images_total <= before.vision_images_total) {
        throw BenchError(std::format("{} expected vision_images_total to advance", case_id));
    }
    if (spec.has_audio && after.audio_clips_total <= before.audio_clips_total) {
        throw BenchError(std::format("{} expected audio_clips_total to advance", case_id));
    }

    BenchExtraMap extras;
    extras.emplace("prompt_tokens", static_cast<uint64_t>(spec.tokens.size()));
    extras.emplace("media_soft_tokens", static_cast<uint64_t>(spec.total_soft_tokens));
    if (spec.has_image) {
        extras.emplace("image_width", static_cast<uint64_t>(kL2MediaImageWidth));
        extras.emplace("image_height", static_cast<uint64_t>(kL2MediaImageHeight));
        const uint64_t vis_us =
            sat_sub_u64_local(after.vision_encode_time_us, before.vision_encode_time_us);
        extras.emplace("vision_encode_ms_per_req",
                       (static_cast<double>(vis_us) / 1000.0) / static_cast<double>(rt.iters));
    }
    if (spec.has_audio) {
        extras.emplace("mel_frames", static_cast<uint64_t>(mel_frames));
        const uint64_t aud_us =
            sat_sub_u64_local(after.audio_encode_time_us, before.audio_encode_time_us);
        extras.emplace("audio_encode_ms_per_req",
                       (static_cast<double>(aud_us) / 1000.0) / static_cast<double>(rt.iters));
    }
    extras.emplace("encoder_borrow_count",
                   sat_sub_u64_local(after.encoder_borrow_count, before.encoder_borrow_count));
    extras.emplace("encoder_borrow_time_us",
                   sat_sub_u64_local(after.encoder_borrow_time_us, before.encoder_borrow_time_us));

    out_cases.push_back(make_l2_case(std::string(case_id), std::string(metric), "ms",
                                     "lower_is_better", compute_stats(lat_samples), telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, std::move(extras)));
}

void run_embg2_coexist_case(Embgemma2L2Runtime& rt, const std::string& coexist_file_path,
                            bool tied_bf16_lm_head, std::vector<BenchCase>& out_cases) {
    auto opened = WarpFile::open(std::filesystem::path(coexist_file_path));
    if (!opened.ok()) {
        throw BenchError(std::format("failed to open coexist .warp file '{}': {}",
                                     coexist_file_path, opened.error));
    }
    auto meta_res = opened.value->read_section_text("meta");
    if (!meta_res.ok()) {
        throw BenchError(
            std::format("failed to read coexist .warp meta section: {}", meta_res.error));
    }
    auto tok_res = opened.value->read_section_text("tokenizer");
    if (!tok_res.ok()) {
        throw BenchError(
            std::format("failed to read coexist .warp tokenizer section: {}", tok_res.error));
    }
    const L2MetaInfo coexist_meta = parse_l2_meta_info(*meta_res.value, *tok_res.value);
    const std::string coexist_id =
        extract_meta_model_id(*meta_res.value).value_or("gemma4:12b-it-qat");

    warp_model_config_t coexist_cfg{};
    coexist_cfg.struct_size = sizeof(warp_model_config_t);
    coexist_cfg.flags =
        tied_bf16_lm_head ? WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD : WARP_MODEL_FLAG_NONE;
    coexist_cfg.model_id = coexist_id.c_str();
    coexist_cfg.model_path = coexist_file_path.c_str();
    coexist_cfg.max_batch = 1U;
    coexist_cfg.max_context_tokens = kPplxCoexistMaxContext;
    coexist_cfg.max_chunk_tokens = kEmbg2CoexistChunkTokens;
    coexist_cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    coexist_cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    coexist_cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
    coexist_cfg.vision_mode = static_cast<uint32_t>(WARP_VISION_MODE_DISABLED);
    coexist_cfg.audio_mode = static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED);
    check_status(warp_model_load(rt.engine, &coexist_cfg, nullptr), "warp_model_load(coexist)");
    const ScopedModelUnload unload_guard(rt.engine, coexist_id);

    const warp_model_info_t coexist_info = query_model_info_by_id(rt.engine, coexist_id);
    const std::vector<int32_t> coexist_pool =
        build_safe_token_pool(coexist_info.vocab_size, coexist_meta);
    const std::vector<warp_logit_bias_t> coexist_eos_bias =
        build_eos_suppress_bias(coexist_meta, coexist_info.vocab_size);
    const std::vector<int32_t> gen_prompt = make_prompt_tokens(
        coexist_pool, coexist_meta.bos_token_id, kEmbg2CoexistGenPromptLen, 0xC0E4E201ULL);

    const EmbedPayloadSpec embed_spec = build_embed_text_payload(rt, 1U, 32, 0xC0E4E202ULL);
    // Prime bucket_m=32 CUDA Graph before starting background Pipeline A saturation.
    (void)run_embed_once(rt, embed_spec, "coexist_p0_ultra_prime", 0x500ULL);

    std::atomic<bool> stop_pipe_a{false};
    std::atomic<uint64_t> pipe_a_tokens{0ULL};
    std::atomic<int> pipe_a_err{0};

    struct ScopedThreadJoin {
        std::atomic<bool>* stop = nullptr;
        std::thread* thr = nullptr;

        ScopedThreadJoin(std::atomic<bool>* s, std::thread* t) noexcept : stop(s), thr(t) {}
        ~ScopedThreadJoin() noexcept {
            if (stop != nullptr) {
                stop->store(true, std::memory_order_release);
            }
            if (thr != nullptr && thr->joinable()) {
                thr->join();
            }
        }

        ScopedThreadJoin(const ScopedThreadJoin&) = delete;
        ScopedThreadJoin& operator=(const ScopedThreadJoin&) = delete;
        ScopedThreadJoin(ScopedThreadJoin&&) = delete;
        ScopedThreadJoin& operator=(ScopedThreadJoin&&) = delete;
    };

    std::thread pipe_a_thread([&]() {
        uint64_t next_gen_id = kEmbg2CoexistPipeAReqBase;
        while (!stop_pipe_a.load(std::memory_order_acquire) &&
               pipe_a_err.load(std::memory_order_acquire) == 0) {
            const uint64_t req_id = next_gen_id++;
            warp_request_t req{};
            req.struct_size = sizeof(warp_request_t);
            req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
            req.request_id = req_id;
            req.model_id = coexist_id.c_str();
            req.prompt_tokens = gen_prompt.data();
            req.prompt_token_count = static_cast<uint32_t>(gen_prompt.size());
            req.max_new_tokens = kEmbg2CoexistGenTokens;
            req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
            req.temperature = 0.0F;
            req.top_p = 1.0F;
            if (!coexist_eos_bias.empty()) {
                req.logit_biases = coexist_eos_bias.data();
                req.logit_bias_count = static_cast<uint32_t>(coexist_eos_bias.size());
            }
            if (const warp_status_t st = warp_submit(rt.engine, &req); st != WARP_OK) {
                if (st == WARP_REFUSED_CAPACITY || st == WARP_ERR_BUSY) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                pipe_a_err.store(static_cast<int>(st), std::memory_order_release);
                break;
            }

            bool finished = false;
            bool cancel_sent = false;
            while (!finished) {
                if (!cancel_sent && stop_pipe_a.load(std::memory_order_acquire)) {
                    (void)warp_cancel(rt.engine, req_id);
                    cancel_sent = true;
                }
                std::array<warp_event_t, 32U> evs{};
                uint32_t got = 0U;
                const warp_status_t dst =
                    warp_drain_events(rt.engine, WARP_PIPELINE_A, evs.data(),
                                      static_cast<uint32_t>(evs.size()), &got);
                if (dst != WARP_OK) {
                    pipe_a_err.store(static_cast<int>(dst), std::memory_order_release);
                    return;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (evs[i].output_slab_handle != 0ULL) {
                        (void)warp_output_release(rt.engine, evs[i].output_slab_handle);
                    }
                    const auto ev_st = static_cast<warp_status_t>(evs[i].status);
                    if (ev_st != WARP_OK && ev_st != WARP_ERR_CANCELLED) {
                        pipe_a_err.store(static_cast<int>(ev_st), std::memory_order_release);
                    }
                    if (evs[i].event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
                        pipe_a_tokens.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    if (evs[i].request_id == req_id &&
                        (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = true;
                    }
                }
                if (!finished && got == 0U) {
                    pollfd pfd{.fd = rt.event_fd_a, .events = POLLIN, .revents = 0};
                    if (::poll(&pfd, 1, 10) > 0) {
                        uint64_t val = 0ULL;
                        while (::read(rt.event_fd_a, &val, sizeof(val)) > 0) {
                        }
                    }
                }
            }
        }
    });
    const ScopedThreadJoin join_guard(&stop_pipe_a, &pipe_a_thread);

    const auto active_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (pipe_a_tokens.load(std::memory_order_relaxed) < 8ULL &&
           pipe_a_err.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < active_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (const int err = pipe_a_err.load(std::memory_order_acquire); err != 0) {
        throw BenchError(std::format("coexist Pipeline A saturation failed with status {}", err));
    }
    if (pipe_a_tokens.load(std::memory_order_relaxed) == 0ULL) {
        throw BenchError("coexist Pipeline A produced 0 tokens before deadline");
    }

    const int warmup = std::max(rt.warmup, kEmbg2MinShortWarmup);
    const int iters = std::max(rt.iters, kEmbg2MinCoexistIters);
    uint64_t hash_seed = 0x600ULL;
    for (int i = 0; i < warmup; ++i) {
        (void)run_embed_once(rt, embed_spec, "coexist_p0_ultra_b1_s32", hash_seed++);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }

    const warp_engine_metrics_t before = query_metrics(rt.engine);
    std::vector<double> lat_samples;
    lat_samples.reserve(static_cast<size_t>(iters));
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < iters; ++i) {
        lat_samples.push_back(
            run_embed_once(rt, embed_spec, "coexist_p0_ultra_b1_s32", hash_seed++));
        window.sample_peak();
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    const CaseTelemetry telemetry = window.finish();
    const warp_engine_metrics_t after = query_metrics(rt.engine);

    stop_pipe_a.store(true, std::memory_order_release);
    pipe_a_thread.join();
    if (const int err = pipe_a_err.load(std::memory_order_acquire); err != 0) {
        throw BenchError(std::format("coexist Pipeline A saturation encountered status {}", err));
    }

    const double pinned_mib = static_cast<double>(after.pinned_ram_peak_bytes) / kBytesPerMib;
    BenchExtraMap extras;
    extras.emplace("pipe_a_preempt_yields", sat_sub_u64_local(after.pipe_a_preempt_yields_total,
                                                              before.pipe_a_preempt_yields_total));
    extras.emplace("green_ctx_active", after.green_ctx_active);
    extras.emplace("pipe_a_tokens", pipe_a_tokens.load(std::memory_order_relaxed));
    extras.emplace("coexist_model_id", coexist_id);

    out_cases.push_back(make_l2_case("l2_coexist_p0_ultra_b1_s32_ms",
                                     "embed_coexist_p0_ultra_latency", "ms", "lower_is_better",
                                     compute_stats(lat_samples), telemetry, pinned_mib,
                                     kEmbg2P0UltraSlaMs, std::nullopt, std::move(extras)));
}

BenchResult run_l2_embeddinggemma2(const BenchCliOptions& options,
                                   const std::vector<std::string>& selected_cases) {
    auto is_enabled = [&](std::string_view key) noexcept {
        return selected_cases.empty() ||
               std::ranges::find(selected_cases, key) != selected_cases.end();
    };

    auto opened = WarpFile::open(std::filesystem::path(options.file_path));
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
    auto tok_json_res = warp_file.read_section_text("tokenizer");
    if (!tok_json_res.ok()) {
        throw BenchError(
            std::format("failed to read .warp tokenizer section: {}", tok_json_res.error));
    }
    const L2MetaInfo meta_info = parse_l2_meta_info(*meta_res.value, *tok_json_res.value);
    const std::string canonical_model_id =
        extract_meta_model_id(*meta_res.value).value_or(options.model_id);

    GpuBenchContext ctx(options.device_index);

    warp_engine_options_t engine_opts{};
    engine_opts.struct_size = sizeof(warp_engine_options_t);
    engine_opts.device_index = options.device_index;
    if (!options.l2_policy.coexist_file_path.empty() && ctx.probe_res.green_ctx_enabled != 0U) {
        engine_opts.flags = WARP_ENGINE_FLAG_ENABLE_GREEN_CTX;
    }
    engine_opts.preprobed_result = &ctx.probe_res;

    warp_engine_t* raw_engine = nullptr;
    check_status(warp_engine_create(&engine_opts, &raw_engine), "warp_engine_create");
    const UniqueWarpEngine engine(raw_engine);

    int event_fd_a = -1;
    int event_fd_b = -1;
    check_status(warp_engine_event_fd(engine.get(), WARP_PIPELINE_A, &event_fd_a),
                 "warp_engine_event_fd(A)");
    check_status(warp_engine_event_fd(engine.get(), WARP_PIPELINE_B, &event_fd_b),
                 "warp_engine_event_fd(B)");

    warp_model_config_t model_cfg{};
    model_cfg.struct_size = sizeof(warp_model_config_t);
    model_cfg.flags = WARP_MODEL_FLAG_NONE;
    model_cfg.model_id = canonical_model_id.c_str();
    model_cfg.model_path = options.file_path.c_str();
    model_cfg.max_batch = kEmbg2MaxBatch;
    model_cfg.max_context_tokens = kEmbg2MaxContext;
    model_cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    model_cfg.vision_mode = static_cast<uint32_t>(WARP_VISION_MODE_AUTO);
    model_cfg.audio_mode = static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO);
    check_status(warp_model_load(engine.get(), &model_cfg, nullptr),
                 "warp_model_load(embeddinggemma-2)");

    const warp_model_info_t model_info = query_model_info_by_id(engine.get(), canonical_model_id);

    BenchResult result = ctx.make_result();
    result.model_id = canonical_model_id;
    result.model_sha256 = model_sha256;

    Embgemma2L2Runtime rt{
        .ctx = ctx,
        .engine = engine.get(),
        .event_fd_a = event_fd_a,
        .event_fd_b = event_fd_b,
        .model_info = model_info,
        .meta_info = meta_info,
        .token_pool = build_safe_token_pool(model_info.vocab_size, meta_info),
        .warmup = options.warmup,
        .iters = options.iters,
        .next_request_id = 1ULL,
    };

    if (is_enabled("embed_text_b1_s32")) {
        run_embg2_text_latency_case(rt, "l2_embed_text_b1_s32_ms", 32, kEmbg2P0UltraSlaMs,
                                    result.cases);
    }
    if (is_enabled("embed_text_b1_s128")) {
        run_embg2_text_latency_case(rt, "l2_embed_text_b1_s128_ms", 128, std::nullopt,
                                    result.cases);
    }
    if (is_enabled("embed_text_b1_s512")) {
        run_embg2_text_latency_case(rt, "l2_embed_text_b1_s512_ms", 512, std::nullopt,
                                    result.cases);
    }
    if (is_enabled("embed_text_b8_s64")) {
        run_embg2_text_throughput_case(rt, "l2_embed_text_b8_s64_emb_s", 8U, 64, result.cases);
    }
    if (is_enabled("embed_text_b32_s64")) {
        run_embg2_text_throughput_case(rt, "l2_embed_text_b32_s64_emb_s", 32U, 64, result.cases);
    }
    if (is_enabled("embed_text_b64_s64")) {
        run_embg2_text_throughput_case(rt, "l2_embed_text_b64_s64_emb_s", 64U, 64, result.cases);
    }

    const bool has_vision = (model_info.has_vision != 0U);
    const bool has_audio = (model_info.has_audio != 0U);
    const bool want_img = is_enabled("embed_image_1img");
    const bool want_a1 = is_enabled("embed_audio_1s");
    const bool want_a10 = is_enabled("embed_audio_10s");
    const bool want_a30 = is_enabled("embed_audio_30s");
    const bool want_tri = is_enabled("embed_trimodal_e2e");

    if (!selected_cases.empty()) {
        if ((want_img || want_tri) && !has_vision) {
            throw BenchError("embeddinggemma-2 image/trimodal cases require vision section");
        }
        if ((want_a1 || want_a10 || want_a30 || want_tri) && !has_audio) {
            throw BenchError("embeddinggemma-2 audio/trimodal cases require audio section");
        }
    }

    const std::vector<std::byte> rgb8 =
        (has_vision && (want_img || want_tri))
            ? make_l2_media_rgb8(kL2MediaImageWidth, kL2MediaImageHeight)
            : std::vector<std::byte>{};
    const std::vector<std::byte> mel_30s = (has_audio && (want_a30 || want_tri))
                                               ? make_l2_media_mel128(kEmbg2AudioMel30s)
                                               : std::vector<std::byte>{};

    if (has_vision && want_img) {
        const EmbedPayloadSpec spec =
            build_embed_multimodal_payload(rt, true, 0U, rgb8, std::vector<std::byte>{});
        run_embg2_multimodal_case(rt, "l2_embed_image_1img_ms", "embed_image_latency", spec, 0U,
                                  result.cases);
    }
    if (has_audio && want_a1) {
        const std::vector<std::byte> mel_1s = make_l2_media_mel128(kEmbg2AudioMel1s);
        const EmbedPayloadSpec spec =
            build_embed_multimodal_payload(rt, false, kEmbg2AudioMel1s, rgb8, mel_1s);
        run_embg2_multimodal_case(rt, "l2_embed_audio_1s_ms", "embed_audio_latency", spec,
                                  kEmbg2AudioMel1s, result.cases);
    }
    if (has_audio && want_a10) {
        const std::vector<std::byte> mel_10s = make_l2_media_mel128(kEmbg2AudioMel10s);
        const EmbedPayloadSpec spec =
            build_embed_multimodal_payload(rt, false, kEmbg2AudioMel10s, rgb8, mel_10s);
        run_embg2_multimodal_case(rt, "l2_embed_audio_10s_ms", "embed_audio_latency", spec,
                                  kEmbg2AudioMel10s, result.cases);
    }
    if (has_audio && want_a30) {
        const EmbedPayloadSpec spec =
            build_embed_multimodal_payload(rt, false, kEmbg2AudioMel30s, rgb8, mel_30s);
        run_embg2_multimodal_case(rt, "l2_embed_audio_30s_ms", "embed_audio_latency", spec,
                                  kEmbg2AudioMel30s, result.cases);
    }
    if (has_vision && has_audio && want_tri) {
        const EmbedPayloadSpec spec =
            build_embed_multimodal_payload(rt, true, kEmbg2AudioMel30s, rgb8, mel_30s);
        run_embg2_multimodal_case(rt, "l2_embed_trimodal_e2e_ms", "embed_trimodal_latency", spec,
                                  kEmbg2AudioMel30s, result.cases);
    }
    if (!options.l2_policy.coexist_file_path.empty() && is_enabled("coexist_p0_ultra_b1_s32")) {
        run_embg2_coexist_case(rt, options.l2_policy.coexist_file_path,
                               options.l2_policy.tied_bf16_lm_head, result.cases);
    }

    const warp_engine_metrics_t final_m = query_metrics(engine.get());
    if (final_m.staging_leases_live != 0ULL || final_m.output_slabs_live != 0ULL) {
        throw BenchError(std::format(
            "embeddinggemma-2 L2 teardown detected leaked handles (staging_leases_live={}, "
            "output_slabs_live={})",
            final_m.staging_leases_live, final_m.output_slabs_live));
    }

    finalize_result_telemetry(result);
    return result;
}

// ---- Pipeline A Qwen4-35B-A3B L2 benchmark ----

[[nodiscard]] L2MultimodalPrompt build_qwen4_vision_prompt(const L2BenchRuntime& rt, uint32_t width,
                                                           uint32_t height, uint32_t soft_tokens,
                                                           const std::vector<std::byte>& rgb8) {
    if (rt.meta_info.boi_token_id < 0 || rt.meta_info.image_token_id < 0 ||
        rt.meta_info.eoi_token_id < 0) {
        throw BenchError("qwen4 vision L2 case requires vision_config token IDs in meta");
    }
    L2MultimodalPrompt out{};
    out.has_image = true;

    const std::vector<int32_t> prefix = make_prompt_tokens(rt.token_pool, rt.meta_info.bos_token_id,
                                                           kL2MediaPrefixTextTokens, 0x94710001ULL);
    out.tokens.insert(out.tokens.end(), prefix.begin(), prefix.end());
    out.tokens.push_back(rt.meta_info.boi_token_id);
    const auto tok_offset = static_cast<uint32_t>(out.tokens.size());
    out.tokens.insert(out.tokens.end(), soft_tokens, rt.meta_info.image_token_id);
    out.tokens.push_back(rt.meta_info.eoi_token_id);
    const std::vector<int32_t> suffix =
        make_suffix_tokens(rt.token_pool, kL2MediaSuffixTextTokens, 0x94710002ULL);
    out.tokens.insert(out.tokens.end(), suffix.begin(), suffix.end());

    out.items.push_back(L2MediaItem{
        .kind = WARP_MEDIA_IMAGE_RGB8,
        .token_offset = tok_offset,
        .token_count = soft_tokens,
        .dim0 = height,
        .dim1 = width,
        .dim2 = 3U,
        .bytes = rgb8,
    });
    out.total_soft_tokens = soft_tokens;
    return out;
}

[[nodiscard]] std::vector<int32_t> build_qwen4_chat_prompt_with_vocab(const WarpVocabTable& vocab,
                                                                      const L2MetaInfo& meta_info,
                                                                      std::string_view user_body,
                                                                      bool close_empty_think) {
    const GreedyVocabTokenizer tokenizer(vocab, meta_info.special_token_ids);

    auto append_special = [&](std::vector<int32_t>& dst, std::string_view tag, int32_t fallback) {
        if (const auto id = vocab.find_token_id(tag); id.has_value()) {
            dst.push_back(*id);
        } else if (fallback >= 0) {
            dst.push_back(fallback);
        }
    };
    auto append_text = [&](std::vector<int32_t>& dst, std::string_view text) {
        const std::vector<int32_t> ids = tokenizer.encode_bytes(text);
        dst.insert(dst.end(), ids.begin(), ids.end());
    };

    std::vector<int32_t> prompt;
    append_special(prompt, "<|im_start|>", 248045);
    append_text(prompt, "user\n");
    append_text(prompt, user_body);
    append_special(prompt, "<|im_end|>", 248046);
    append_text(prompt, "\n");
    append_special(prompt, "<|im_start|>", 248045);
    append_text(prompt, "assistant\n");
    append_special(prompt, "<think>", 248068);
    if (close_empty_think) {
        append_text(prompt, "\n\n");
        append_special(prompt, "</think>", 248069);
        append_text(prompt, "\n\n");
    } else {
        append_text(prompt, "\n");
    }
    return prompt;
}

[[nodiscard]] std::vector<std::vector<int32_t>>
build_qwen4_prose_prompts(const WarpVocabTable& vocab, const L2MetaInfo& meta_info, int count) {
    static constexpr auto kProseWords = std::to_array<std::string_view>({
        "alpha",  "amber",  "anchor", "apple",  "arch",    "arrow",   "atlas",   "autumn",
        "badge",  "basin",  "beacon", "birch",  "blade",   "bloom",   "boulder", "bridge",
        "brook",  "cabin",  "canyon", "cedar",  "chalk",   "cider",   "cliff",   "cloud",
        "clover", "cobalt", "comet",  "copper", "coral",   "crane",   "creek",   "crystal",
        "delta",  "dune",   "echo",   "ember",  "falcon",  "fern",    "fjord",   "flint",
        "forest", "forge",  "frost",  "galaxy", "glacier", "granite", "harbor",  "horizon",
        "indigo", "island", "ivory",  "jasper", "juniper", "kernel",  "lagoon",  "lantern",
        "laurel", "linen",  "lotus",  "magnet", "maple",   "marble",  "meadow",  "mercury",
    });
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<size_t>(std::max(count, 1)));
    for (int p = 0; p < std::max(count, 1); ++p) {
        const size_t nonce = static_cast<size_t>(p + 1);
        std::string body = std::format(
            "Session {:06d} stream 0. Write a detailed, uninterrupted technical monograph covering "
            "distributed consensus protocols, log-structured storage engines, GPU memory "
            "hierarchies, and optimizing compiler passes. Continue writing thorough paragraphs "
            "without summarizing or stopping early.\nReference terms:",
            nonce);
        const size_t n_words = kProseWords.size();
        const size_t offset = (nonce * 17U) % n_words;
        for (size_t i = 0U; i < 76U; ++i) {
            body.push_back(' ');
            body.append(kProseWords[(offset + (i * 5U)) % n_words]);
        }
        body.push_back('.');
        prompts.push_back(build_qwen4_chat_prompt_with_vocab(vocab, meta_info, body,
                                                             /*close_empty_think=*/false));
    }
    return prompts;
}

[[nodiscard]] std::vector<int32_t> build_qwen4_dflash2_prose_prompt(const WarpVocabTable& vocab,
                                                                    const L2MetaInfo& meta_info) {
    return build_qwen4_chat_prompt_with_vocab(
        vocab, meta_info,
        "Write a thorough systems engineering technical note explaining how virtual memory "
        "management with 2 MiB physical page pools, paged KV caches, and radix prefix trees "
        "reduces memory fragmentation and improves time-to-first-token in modern LLM inference "
        "engines. Cover virtual address reservation, copy-on-write block sharing, sliding-window "
        "ring buffers, and cache eviction policies in clear, structured paragraphs.",
        /*close_empty_think=*/true);
}

[[nodiscard]] std::vector<int32_t> build_qwen4_suffix_code_prompt(const WarpVocabTable& vocab,
                                                                  const L2MetaInfo& meta_info) {
    return build_qwen4_chat_prompt_with_vocab(
        vocab, meta_info,
        "Implement a complete, self-contained C++20 lock-free single-producer single-consumer "
        "(SPSC) ring buffer template class SpscRing<T, Capacity> with cache-line-aligned head and "
        "tail atomics, acquire/release memory ordering, try_push, try_pop, try_push_batch, "
        "try_pop_batch, and a concise unit test verifying FIFO ordering and wraparound behavior.",
        /*close_empty_think=*/true);
}

[[nodiscard]] std::vector<int32_t> build_qwen4_code_prompt_1(const WarpVocabTable& vocab,
                                                             const L2MetaInfo& meta_info) {
    return build_qwen4_chat_prompt_with_vocab(
        vocab, meta_info,
        "Implement a clean Python 3.12 async HTTP client and token-bucket rate limiter using "
        "asyncio with exponential backoff, jitter, per-endpoint concurrency semaphores, "
        "structured latency percentile tracking (p50, p95, p99), and complete type annotations.",
        /*close_empty_think=*/true);
}

[[nodiscard]] std::vector<int32_t> build_qwen4_llg_json_prompt(const WarpVocabTable& vocab,
                                                               const L2MetaInfo& meta_info) {
    return build_qwen4_chat_prompt_with_vocab(
        vocab, meta_info,
        "Output a compact single-line JSON catalog (no indentation or newlines) of 5 European "
        "cities with region, country, population_k, and nested weather (temp_c, condition).",
        /*close_empty_think=*/true);
}

[[nodiscard]] UniqueLlgTokenizer
build_qwen4_llg_tokenizer(const WarpVocabTable& vocab, std::string_view meta_json_text,
                          const L2MetaInfo& meta_info,
                          std::optional<GreedyVocabTokenizer>& greedy_tok_out) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        throw BenchError("failed to parse Qwen4 .warp meta JSON for llguidance");
    }

    std::unordered_set<int32_t> added_ids = meta_info.special_token_ids;
    if (const auto tc_it = meta.find("tokenizer_config");
        tc_it != meta.end() && tc_it->is_object()) {
        if (const auto atd_it = tc_it->find("added_tokens_decoder");
            atd_it != tc_it->end() && atd_it->is_object()) {
            for (const auto& [id_str, item] : atd_it->items()) {
                if (!item.is_object()) {
                    continue;
                }
                int32_t id = -1;
                const char* beg = id_str.data();
                const char* end = beg + id_str.size();
                const auto [ptr, ec] = std::from_chars(beg, end, id);
                if (ec == std::errc{} && ptr == end && id >= 0) {
                    added_ids.insert(id);
                }
            }
        }
    }

    const size_t vocab_size = vocab.vocab_size();
    std::vector<uint32_t> token_lens;
    std::vector<uint8_t> token_bytes;
    token_lens.reserve(vocab_size);
    token_bytes.reserve(vocab_size * 6U);
    for (size_t id = 0U; id < vocab_size; ++id) {
        const auto i32_id = static_cast<int32_t>(id);
        const std::string_view raw = vocab.raw_piece(i32_id);
        if (raw.empty()) {
            token_lens.push_back(0U);
            continue;
        }
        if (added_ids.contains(i32_id)) {
            token_bytes.push_back(0xFFU);
            token_bytes.insert(token_bytes.end(), raw.begin(), raw.end());
            token_lens.push_back(static_cast<uint32_t>(raw.size() + 1U));
        } else {
            token_bytes.insert(token_bytes.end(), raw.begin(), raw.end());
            token_lens.push_back(static_cast<uint32_t>(raw.size()));
        }
    }

    greedy_tok_out.emplace(vocab, added_ids);

    uint32_t primary_eos = 248046U;
    if (const auto im_end = vocab.find_token_id("<|im_end|>"); im_end.has_value() && *im_end >= 0) {
        primary_eos = static_cast<uint32_t>(*im_end);
    } else if (!meta_info.eos_token_ids.empty() && meta_info.eos_token_ids.front() >= 0) {
        primary_eos = static_cast<uint32_t>(meta_info.eos_token_ids.front());
    }
    std::vector<LlgToken> extra_eos;
    auto add_extra_eos = [&](int32_t id) {
        if (id < 0 || static_cast<uint32_t>(id) == primary_eos) {
            return;
        }
        const auto tok = static_cast<LlgToken>(id);
        if (std::ranges::find(extra_eos, tok) == extra_eos.end()) {
            extra_eos.push_back(tok);
        }
    };
    for (const int32_t id : meta_info.eos_token_ids) {
        add_extra_eos(id);
    }
    if (const auto eot = vocab.find_token_id("<|endoftext|>"); eot.has_value()) {
        add_extra_eos(*eot);
    }

    LlgTokenizerInitV2 init{};
    init.struct_size = sizeof(LlgTokenizerInitV2);
    init.vocab_size = static_cast<uint32_t>(vocab_size);
    init.tok_eos = primary_eos;
    init.token_lens = token_lens.data();
    init.token_bytes = token_bytes.data();
    init.tokenizer_json = nullptr;
    init.tokenize_fn = &GreedyVocabTokenizer::tokenize_cb;
    init.tokenize_user_data = &(*greedy_tok_out);
    init.use_approximate_greedy_tokenize_fn = false;
    init.tok_eos_extra = extra_eos.empty() ? nullptr : extra_eos.data();
    init.tok_eos_extra_count = static_cast<uint32_t>(extra_eos.size());

    std::array<char, 512U> err_buf{};
    LlgTokenizer* tok = llg_new_tokenizer_v2(&init, err_buf.data(), err_buf.size());
    if (tok == nullptr) {
        throw BenchError(std::format("llg_new_tokenizer_v2(qwen4) failed: {}", err_buf.data()));
    }
    return UniqueLlgTokenizer(tok);
}

[[nodiscard]] std::optional<double>
find_speedup_vs_off(const L2BenchRuntime& rt, double tok_s_p50,
                    std::span<const std::string_view> ref_keys) noexcept {
    for (const std::string_view ref_key : ref_keys) {
        if (const auto it = rt.case_p50_tok_s.find(ref_key);
            it != rt.case_p50_tok_s.end() && it->second > 0.0) {
            return tok_s_p50 / it->second;
        }
    }
    return std::nullopt;
}

void run_qwen4_dflash2_decode_case(L2BenchRuntime& rt, std::string_view key,
                                   std::span<const std::vector<int32_t>> slot_prompts,
                                   int gen_tokens,
                                   std::span<const std::string_view> speedup_ref_keys,
                                   std::vector<BenchCase>& out_cases) {
    if (slot_prompts.empty()) {
        throw BenchError(std::format("{} requires at least one prompt", key));
    }
    const int batch_size = static_cast<int>(slot_prompts.size());
    int avg_prompt_len = 0;
    for (const std::vector<int32_t>& p : slot_prompts) {
        avg_prompt_len += static_cast<int>(p.size());
    }
    avg_prompt_len = std::max(1, avg_prompt_len / batch_size);

    auto run_pass = [&](std::vector<double>* itl_out,
                        MetricsDeltaAccumulator* acc) -> CorpusPassStats {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        std::vector<uint64_t> req_ids;
        req_ids.reserve(static_cast<size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) {
            const uint64_t req_id = rt.next_request_id++;
            req_ids.push_back(req_id);
            warp_request_t req =
                make_base_gen_request(rt, req_id, slot_prompts[static_cast<size_t>(b)],
                                      static_cast<uint32_t>(gen_tokens + 1));
            if (!rt.eos_suppress_bias.empty()) {
                req.logit_biases = rt.eos_suppress_bias.data();
                req.logit_bias_count = static_cast<uint32_t>(rt.eos_suppress_bias.size());
            }
            check_status(warp_submit(rt.engine, &req), "warp_submit(qwen4_dflash2)");
        }

        auto find_slot = [&](uint64_t req_id) -> size_t {
            for (size_t i = 0U; i < req_ids.size(); ++i) {
                if (req_ids[i] == req_id) {
                    return i;
                }
            }
            throw BenchError(
                std::format("{} received event for unexpected req_id {}", key, req_id));
        };

        int prefill_emitted = 0;
        int decode_emitted = 0;
        int finished_count = 0;
        uint64_t t_dec_start_ns = 0ULL;
        uint64_t t_dec_end_ns = 0ULL;
        std::vector<int> per_req_decode(static_cast<size_t>(batch_size), 0);
        std::vector<RequestBurstItlTracker> trackers(static_cast<size_t>(batch_size));

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished_count >= batch_size; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status),
                             "qwen4 dflash2 decode warp_event_t");
                const size_t slot = find_slot(ev.request_id);
                const bool is_fin = (ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U;
                if (ev.step_index == 0U) {
                    if (is_fin) {
                        throw BenchError(
                            std::format("{} finished prematurely during prefill", key));
                    }
                    ++prefill_emitted;
                    trackers[slot].on_prefill_token(ev.timestamp_ns);
                    if (prefill_emitted == batch_size) {
                        t_dec_start_ns = ev.timestamp_ns;
                        t_dec_end_ns = ev.timestamp_ns;
                        for (RequestBurstItlTracker& tr : trackers) {
                            tr.on_prefill_token(t_dec_start_ns);
                        }
                    }
                } else if (ev.token_id >= 0) {
                    ++decode_emitted;
                    ++per_req_decode[slot];
                    t_dec_end_ns = std::max(t_dec_end_ns, ev.timestamp_ns);
                    trackers[slot].on_decode_token(ev.timestamp_ns, itl_out);
                }
                if (is_fin) {
                    trackers[slot].flush(itl_out);
                    ++finished_count;
                }
            });

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        if (prefill_emitted != batch_size || decode_emitted != (gen_tokens * batch_size)) {
            throw BenchError(std::format("{} expected {} decode tokens across B={}, got {}", key,
                                         gen_tokens * batch_size, batch_size, decode_emitted));
        }
        for (int b = 0; b < batch_size; ++b) {
            if (per_req_decode[static_cast<size_t>(b)] != gen_tokens) {
                throw BenchError(std::format("{} slot {} expected {} decode tokens, got {}", key, b,
                                             gen_tokens, per_req_decode[static_cast<size_t>(b)]));
            }
        }
        const uint64_t decode_steps = sat_sub_u64_local(after.decode_steps, before.decode_steps);
        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        return CorpusPassStats{
            .tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12),
            .steps_per_sec = static_cast<double>(decode_steps) / std::max(dec_sec, 1e-12),
        };
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before Qwen4 DFlash 2 L2 decode");

    std::vector<double> tok_s_samples;
    std::vector<double> steps_per_sec_samples;
    std::vector<double> itl_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    steps_per_sec_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(gen_tokens) *
                        static_cast<size_t>(batch_size));
    MetricsDeltaAccumulator acc{};

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const CorpusPassStats pass = run_pass(&itl_samples, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        if (pass.steps_per_sec > 0.0) {
            steps_per_sec_samples.push_back(pass.steps_per_sec);
        }
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    if (acc.spec_verify_steps == 0ULL || acc.spec_draft_tokens == 0ULL) {
        throw BenchError(
            std::format("{} expected non-zero DFlash 2 verify steps and draft tokens", key));
    }

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    rt.case_p50_tok_s[std::string(key)] = tok_s_stats.p50;

    const std::optional<double> speedup_vs_off =
        find_speedup_vs_off(rt, tok_s_stats.p50, speedup_ref_keys);
    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, avg_prompt_len, gen_tokens);
    std::optional<double> mbu_pct;
    if (!steps_per_sec_samples.empty()) {
        const BenchStats steps_stats = compute_stats(steps_per_sec_samples);
        if (steps_stats.p50 > 0.0) {
            mbu_pct = compute_l2_decode_mbu_pct(
                steps_stats.p50 * static_cast<double>(batch_size), rt.gddr7_bw_gbs,
                rt.model_info.active_weight_bytes_per_token, active_kv_bytes_per_seq, batch_size);
        }
    }

    BenchExtraMap extras = build_l2_case_extras(rt, acc, /*include_spec=*/true, speedup_vs_off);
    extras.emplace("prompt_tokens", static_cast<uint64_t>(avg_prompt_len));
    extras.emplace("batch_size", static_cast<uint64_t>(batch_size));

    out_cases.push_back(make_l2_case(std::format("l2_{}_tok_s", key), "decode_throughput", "tok/s",
                                     "higher_is_better", tok_s_stats, telemetry, pinned_mib,
                                     std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_itl_ms", key), "itl", "ms",
                                     "lower_is_better", itl_stats, telemetry, pinned_mib,
                                     std::nullopt, std::nullopt, extras));
}

void verify_qwen4_llg_json_output(const LlgTokenizer* llg_tok, const WarpVocabTable& vocab,
                                  const L2MetaInfo& meta_info,
                                  std::span<const int32_t> emitted_tokens, std::string_view label) {
    UniqueLlgMatcher oracle = make_llg_matcher(llg_tok, "json_schema", kL2LlgJsonSchema);
    const size_t mask_bytes = llg_matcher_get_mask_byte_size(oracle.get());
    std::vector<uint32_t> mask_words(mask_bytes / sizeof(uint32_t), 0U);
    const size_t vocab_size = vocab.vocab_size();

    for (size_t i = 0U; i < emitted_tokens.size(); ++i) {
        if (llg_matcher_is_stopped(oracle.get())) {
            break;
        }
        const int32_t tok = emitted_tokens[i];
        if (tok < 0 || static_cast<size_t>(tok) >= vocab_size) {
            throw BenchError(
                std::format("{} emitted out-of-range token {} at step {}", label, tok, i));
        }
        if (llg_matcher_compute_mask_into(oracle.get(), mask_words.data(), mask_bytes) != 0) {
            throw BenchError(std::format("{} oracle compute_mask failed at step {}", label, i));
        }
        const auto utok = static_cast<uint32_t>(tok);
        const bool allowed = ((mask_words[utok >> 5U] >> (utok & 31U)) & 1U) != 0U;
        if (!allowed) {
            throw BenchError(
                std::format("{} leaked grammar-forbidden token {} at step {}", label, tok, i));
        }
        if (llg_matcher_consume_token(oracle.get(), utok) != 0) {
            throw BenchError(
                std::format("{} oracle consume_token rejected token {} at step {}", label, tok, i));
        }
    }

    std::unordered_set<int32_t> eos_set(meta_info.eos_token_ids.begin(),
                                        meta_info.eos_token_ids.end());
    if (const auto im_end = vocab.find_token_id("<|im_end|>"); im_end.has_value()) {
        eos_set.insert(*im_end);
    }
    if (const auto eot = vocab.find_token_id("<|endoftext|>"); eot.has_value()) {
        eos_set.insert(*eot);
    }
    std::vector<int32_t> trimmed;
    trimmed.reserve(emitted_tokens.size());
    for (const int32_t tok : emitted_tokens) {
        if (eos_set.contains(tok)) {
            break;
        }
        trimmed.push_back(tok);
    }
    const std::string decoded = vocab.decode_tokens(trimmed);
    const nlohmann::json parsed = nlohmann::json::parse(decoded, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        throw BenchError(
            std::format("{} failed to parse emitted output as valid JSON object (stopped={}): '{}'",
                        label, llg_matcher_is_stopped(oracle.get()), decoded.substr(0U, 200U)));
    }
}

void run_qwen4_llg_dflash2_case(L2BenchRuntime& rt, const WarpVocabTable& vocab,
                                const std::vector<int32_t>& prompt,
                                std::span<const std::string_view> speedup_ref_keys,
                                std::vector<BenchCase>& out_cases) {
    constexpr std::string_view kKey = "tg256_b1_llg_dflash2";
    if (rt.llg_tokenizer == nullptr) {
        throw BenchError("LlgTokenizer not initialized for Qwen4 DFlash 2 constrained case");
    }

    auto run_pass = [&](std::vector<double>* itl_out, bool measure_cpu,
                        MetricsDeltaAccumulator* acc) -> LlgPassStats {
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        UniqueLlgMatcher matcher =
            make_llg_matcher(rt.llg_tokenizer, "json_schema", kL2LlgJsonSchema);
        warp_request_t req = make_base_gen_request(rt, rt.next_request_id++, prompt,
                                                   static_cast<uint32_t>(kL2SpecGenTokens + 1));
        req.grammar_matcher = matcher.get();
        check_status(warp_submit(rt.engine, &req), "warp_submit(qwen4_llg_dflash2)");
        (void)matcher.release(); // Ownership transferred on WARP_OK.

        bool finished = false;
        int decode_emitted = 0;
        uint64_t t_dec_start_ns = 0ULL;
        uint64_t t_dec_end_ns = 0ULL;
        RequestBurstItlTracker burst_tracker{};
        std::vector<int32_t> emitted_tokens;
        emitted_tokens.reserve(static_cast<size_t>(kL2SpecGenTokens + 1));

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status),
                             "qwen4 llg dflash2 warp_event_t");
                const bool is_fin = (ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U;
                if (ev.token_id >= 0) {
                    emitted_tokens.push_back(ev.token_id);
                }
                if (ev.step_index == 0U) {
                    t_dec_start_ns = ev.timestamp_ns;
                    t_dec_end_ns = ev.timestamp_ns;
                    burst_tracker.on_prefill_token(ev.timestamp_ns);
                } else if (ev.token_id >= 0) {
                    ++decode_emitted;
                    t_dec_end_ns = ev.timestamp_ns;
                    burst_tracker.on_decode_token(ev.timestamp_ns, itl_out);
                }
                if (is_fin) {
                    burst_tracker.flush(itl_out);
                    finished = true;
                }
            });

        if (decode_emitted < kL2LlgMinTokens) {
            throw BenchError(std::format("{} emitted only {} decode tokens (minimum {} required)",
                                         kKey, decode_emitted, kL2LlgMinTokens));
        }

        verify_qwen4_llg_json_output(rt.llg_tokenizer, vocab, rt.meta_info, emitted_tokens, kKey);

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        const bool llg_ran = (after.llg_validate_count > before.llg_validate_count) ||
                             (after.llg_mask_count > before.llg_mask_count);
        if (!llg_ran) {
            throw BenchError(
                std::format("{} reported zero llguidance validate/mask activity", kKey));
        }

        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        const double tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12);
        const uint64_t decode_steps = sat_sub_u64_local(after.decode_steps, before.decode_steps);
        const double steps_per_sec = static_cast<double>(decode_steps) / std::max(dec_sec, 1e-12);

        double cpu_us = 0.0;
        if (measure_cpu) {
            if (after.llg_validate_p50_ns == 0ULL) {
                throw BenchError(std::format("{} reported zero llguidance CPU latency", kKey));
            }
            cpu_us = static_cast<double>(after.llg_validate_p50_ns) / 1000.0;
        }
        return LlgPassStats{
            .tok_s = tok_s,
            .steps_per_sec = steps_per_sec,
            .cpu_us_per_tok = cpu_us,
            .decode_emitted = decode_emitted,
        };
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(nullptr, false, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before Qwen4 LLG DFlash 2 decode");

    std::vector<double> tok_s_samples;
    std::vector<double> steps_per_sec_samples;
    std::vector<double> itl_samples;
    std::vector<double> cpu_us_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    steps_per_sec_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(kL2SpecGenTokens));
    cpu_us_samples.reserve(static_cast<size_t>(rt.iters));
    MetricsDeltaAccumulator acc{};

    int last_decode_emitted = kL2SpecGenTokens;
    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const LlgPassStats pass = run_pass(&itl_samples, true, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        if (pass.steps_per_sec > 0.0) {
            steps_per_sec_samples.push_back(pass.steps_per_sec);
        }
        cpu_us_samples.push_back(pass.cpu_us_per_tok);
        last_decode_emitted = pass.decode_emitted;
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    if (acc.spec_verify_steps == 0ULL || acc.spec_draft_tokens == 0ULL) {
        throw BenchError(
            std::format("{} expected non-zero DFlash 2 verify steps and draft tokens", kKey));
    }

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    const BenchStats cpu_us_stats = compute_stats(cpu_us_samples);
    rt.case_p50_tok_s[std::string(kKey)] = tok_s_stats.p50;

    const std::optional<double> speedup_vs_off =
        find_speedup_vs_off(rt, tok_s_stats.p50, speedup_ref_keys);
    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, static_cast<int>(prompt.size()), last_decode_emitted);
    std::optional<double> mbu_pct;
    if (!steps_per_sec_samples.empty()) {
        const BenchStats steps_stats = compute_stats(steps_per_sec_samples);
        if (steps_stats.p50 > 0.0) {
            mbu_pct = compute_l2_decode_mbu_pct(steps_stats.p50, rt.gddr7_bw_gbs,
                                                rt.model_info.active_weight_bytes_per_token,
                                                active_kv_bytes_per_seq, 1);
        }
    }

    BenchExtraMap extras = build_l2_case_extras(rt, acc, /*include_spec=*/true, speedup_vs_off);
    extras.emplace("prompt_tokens", static_cast<uint64_t>(prompt.size()));
    extras.emplace("batch_size", uint64_t{1ULL});

    out_cases.push_back(make_l2_case(std::format("l2_{}_tok_s", kKey), "decode_throughput", "tok/s",
                                     "higher_is_better", tok_s_stats, telemetry, pinned_mib,
                                     std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_itl_ms", kKey), "itl", "ms",
                                     "lower_is_better", itl_stats, telemetry, pinned_mib,
                                     std::nullopt, std::nullopt, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_cpu_us", kKey), "llg_cpu_overhead",
                                     "us/tok", "lower_is_better", cpu_us_stats, telemetry,
                                     pinned_mib, std::nullopt, std::nullopt, extras));
}

void run_qwen4_custom_decode_case(L2BenchRuntime& rt, std::string_view case_prefix,
                                  std::span<const std::vector<int32_t>> prompts, int gen_tokens,
                                  bool include_spec, std::vector<BenchCase>& out_cases) {
    if (prompts.empty()) {
        throw BenchError(std::format("{} requires at least one prompt", case_prefix));
    }
    auto run_pass = [&](size_t pass_idx, std::vector<double>* itl_out,
                        MetricsDeltaAccumulator* acc) -> CorpusPassStats {
        const std::vector<int32_t>& prompt = prompts[pass_idx % prompts.size()];
        check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");
        const warp_engine_metrics_t before = query_metrics(rt.engine);

        const uint64_t req_id = rt.next_request_id++;
        warp_request_t req =
            make_base_gen_request(rt, req_id, prompt, static_cast<uint32_t>(gen_tokens + 1));
        if (!rt.eos_suppress_bias.empty()) {
            req.logit_biases = rt.eos_suppress_bias.data();
            req.logit_bias_count = static_cast<uint32_t>(rt.eos_suppress_bias.size());
        }
        check_status(warp_submit(rt.engine, &req), "warp_submit(qwen4_decode)");

        int prefill_emitted = 0;
        int decode_emitted = 0;
        bool finished = false;
        uint64_t t_dec_start_ns = 0ULL;
        uint64_t t_dec_end_ns = 0ULL;
        RequestBurstItlTracker tracker{};

        drain_events_until(
            rt.engine, rt.event_fd, [&]() { return finished; },
            [&](const warp_event_t& ev) {
                check_status(static_cast<warp_status_t>(ev.status), "qwen4 decode warp_event_t");
                const bool is_fin = (ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U;
                if (ev.step_index == 0U) {
                    if (is_fin) {
                        throw BenchError(
                            std::format("{} finished prematurely during prefill", case_prefix));
                    }
                    ++prefill_emitted;
                    t_dec_start_ns = ev.timestamp_ns;
                    t_dec_end_ns = ev.timestamp_ns;
                    tracker.on_prefill_token(ev.timestamp_ns);
                } else if (ev.token_id >= 0) {
                    ++decode_emitted;
                    t_dec_end_ns = std::max(t_dec_end_ns, ev.timestamp_ns);
                    tracker.on_decode_token(ev.timestamp_ns, itl_out);
                }
                if (is_fin) {
                    tracker.flush(itl_out);
                    finished = true;
                }
            });

        const warp_engine_metrics_t after = query_metrics(rt.engine);
        if (acc != nullptr) {
            acc->add_delta(before, after);
        }
        if (prefill_emitted != 1 || decode_emitted != gen_tokens) {
            throw BenchError(std::format("{} expected {} decode tokens, got {}", case_prefix,
                                         gen_tokens, decode_emitted));
        }
        const uint64_t decode_steps = sat_sub_u64_local(after.decode_steps, before.decode_steps);
        const double dec_sec = (t_dec_end_ns > t_dec_start_ns)
                                   ? (static_cast<double>(t_dec_end_ns - t_dec_start_ns) / 1e9)
                                   : 1e-12;
        return CorpusPassStats{
            .tok_s = static_cast<double>(decode_emitted) / std::max(dec_sec, 1e-12),
            .steps_per_sec = static_cast<double>(decode_steps) / std::max(dec_sec, 1e-12),
        };
    };

    for (int i = 0; i < rt.warmup; ++i) {
        (void)run_pass(static_cast<size_t>(i), nullptr, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before Qwen4 L2 decode");

    std::vector<double> tok_s_samples;
    std::vector<double> steps_per_sec_samples;
    std::vector<double> itl_samples;
    tok_s_samples.reserve(static_cast<size_t>(rt.iters));
    steps_per_sec_samples.reserve(static_cast<size_t>(rt.iters));
    itl_samples.reserve(static_cast<size_t>(rt.iters) * static_cast<size_t>(gen_tokens));
    MetricsDeltaAccumulator acc{};

    BenchSampleWindow window(rt.ctx);
    for (int i = 0; i < rt.iters; ++i) {
        const CorpusPassStats pass =
            run_pass(static_cast<size_t>(rt.warmup + i), &itl_samples, &acc);
        window.sample_peak();
        tok_s_samples.push_back(pass.tok_s);
        if (pass.steps_per_sec > 0.0) {
            steps_per_sec_samples.push_back(pass.steps_per_sec);
        }
    }
    const CaseTelemetry telemetry = window.finish();
    const double pinned_mib = current_pinned_peak_mib(rt.engine);
    BenchExtraMap extras = build_l2_case_extras(rt, acc, include_spec);
    extras.emplace("prompt_tokens", static_cast<uint64_t>(prompts.front().size()));
    check_status(warp_cache_clear(rt.engine, nullptr), "warp_cache_clear");

    const BenchStats tok_s_stats = compute_stats(tok_s_samples);
    const BenchStats itl_stats = compute_stats(itl_samples);
    rt.case_p50_tok_s[std::string(case_prefix)] = tok_s_stats.p50;
    const uint64_t active_kv_bytes_per_seq = compute_avg_active_kv_bytes_per_seq(
        rt.model_info, rt.meta_info, static_cast<int>(prompts.front().size()), gen_tokens);
    std::optional<double> mbu_pct;
    if (!steps_per_sec_samples.empty()) {
        const BenchStats steps_stats = compute_stats(steps_per_sec_samples);
        if (steps_stats.p50 > 0.0) {
            mbu_pct = compute_l2_decode_mbu_pct(steps_stats.p50, rt.gddr7_bw_gbs,
                                                rt.model_info.active_weight_bytes_per_token,
                                                active_kv_bytes_per_seq, 1);
        }
    }

    out_cases.push_back(make_l2_case(std::format("l2_{}_tok_s", case_prefix), "decode_throughput",
                                     "tok/s", "higher_is_better", tok_s_stats, telemetry,
                                     pinned_mib, std::nullopt, mbu_pct, extras));
    out_cases.push_back(make_l2_case(std::format("l2_{}_itl_ms", case_prefix), "itl", "ms",
                                     "lower_is_better", itl_stats, telemetry, pinned_mib,
                                     std::nullopt, std::nullopt, extras));
}

void reconfigure_qwen4_c_abi(L2BenchRuntime& rt, const BenchCliOptions& options, uint32_t max_batch,
                             uint32_t max_context, warp_kv_codec_t kv_codec,
                             warp_speculative_mode_t speculative, warp_vision_mode_t vision_mode) {
    check_status(warp_cache_clear(rt.engine, rt.model_info.model_id), "warp_cache_clear");

    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(warp_model_config_t);
    cfg.flags = WARP_MODEL_FLAG_NONE;
    cfg.model_id = rt.model_info.model_id;
    cfg.model_path = nullptr;
    cfg.max_batch = max_batch;
    cfg.max_context_tokens = max_context;
    cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
    cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    cfg.kv_codec = static_cast<uint32_t>(kv_codec);
    cfg.speculative = static_cast<uint32_t>(speculative);
    cfg.vision_mode = static_cast<uint32_t>(vision_mode);
    cfg.ple_placement = static_cast<uint32_t>(options.l2_policy.ple_placement);
    cfg.moe_vram_budget_bytes = options.moe_vram_budget_bytes;
    check_status(warp_model_load(rt.engine, &cfg, nullptr), "warp_model_load(qwen4 reconfig)");

    rt.model_info = query_model_info_by_id(rt.engine, rt.model_info.model_id);
    rt.requested_speculative = speculative;
}

BenchResult run_l2_qwen4(const BenchCliOptions& options,
                         const std::vector<std::string>& selected_cases) {
    auto has_case = [&](std::string_view key) noexcept {
        return std::ranges::find(selected_cases, key) != selected_cases.end();
    };
    const bool explicit_filter = !selected_cases.empty();
    auto is_canonical = [&](std::string_view key) noexcept {
        return !explicit_filter || has_case(key);
    };

    const bool want_pp4096 = is_canonical("pp4096");
    const bool want_pp4096_cached = is_canonical("pp4096_cached");
    const bool want_tg128_prose = is_canonical("tg128_b1_prose");
    const bool want_tg512_b1 = is_canonical("tg512_b1");
    const bool want_tg512_b2 = is_canonical("tg512_b2");
    const bool want_tg512_b4 = is_canonical("tg512_b4");
    const bool want_tg512_nvfp4 = is_canonical("tg512_b1_nvfp4");
    const bool want_ctx32k = is_canonical("ctx_32k_tg128");
    const bool want_vis4k = is_canonical("vision_4096_ttft");
    const bool want_vis65k = is_canonical("vision_65536_ttft");
    const bool want_suffix =
        has_case("tg256_b1_code_suffix") || (!explicit_filter && options.speculative_explicit &&
                                             (options.speculative == WARP_SPECULATIVE_SUFFIX_ONLY ||
                                              options.speculative == WARP_SPECULATIVE_ENABLED));

    const std::filesystem::path warp_path(options.file_path);
    auto opened = WarpFile::open(warp_path);
    if (!opened.ok()) {
        throw BenchError(
            std::format("failed to open .warp file '{}': {}", options.file_path, opened.error));
    }
    const WarpFile& warp_file = *opened.value;
    const std::string model_sha256 = warp_file.header_sha256_hex();

    const bool has_dflash2_drafter = (warp_file.find_section("drafter/dflash2") != nullptr) &&
                                     (warp_file.find_section("drafter/vocab") != nullptr);
    const bool run_default_dflash2 = has_dflash2_drafter &&
                                     (options.speculative != WARP_SPECULATIVE_DISABLED) &&
                                     (options.speculative != WARP_SPECULATIVE_SUFFIX_ONLY);
    auto is_dflash2_case = [&](std::string_view key) noexcept {
        return explicit_filter ? has_case(key) : run_default_dflash2;
    };
    const bool want_dflash2_prose = is_dflash2_case("tg256_b1_prose_dflash2");
    const bool want_dflash2_code_b1 = is_dflash2_case("tg256_b1_code_dflash2");
    const bool want_dflash2_code_b2 = is_dflash2_case("tg256_b2_code_dflash2");
    const bool want_dflash2_llg = is_dflash2_case("tg256_b1_llg_dflash2");
    const bool any_dflash2 =
        want_dflash2_prose || want_dflash2_code_b1 || want_dflash2_code_b2 || want_dflash2_llg;
    if (any_dflash2 && !has_dflash2_drafter) {
        throw BenchError("qwen4 DFlash 2 L2 cases require a .warp file with 'drafter/dflash2' and "
                         "'drafter/vocab' sections");
    }
    if (any_dflash2 && options.speculative_explicit &&
        (options.speculative == WARP_SPECULATIVE_DISABLED ||
         options.speculative == WARP_SPECULATIVE_SUFFIX_ONLY)) {
        throw BenchError(
            "qwen4 DFlash 2 L2 cases cannot run with --speculative disabled or suffix_only");
    }

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        throw BenchError(std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto tok_res = warp_file.read_section_text("tokenizer");
    if (!tok_res.ok()) {
        throw BenchError(std::format("failed to read .warp tokenizer section: {}", tok_res.error));
    }
    const L2MetaInfo meta_info = parse_l2_meta_info(*meta_res.value, *tok_res.value);
    const std::string canonical_model_id =
        extract_meta_model_id(*meta_res.value).value_or(options.model_id);
    const auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        throw BenchError(
            std::format("failed to load Qwen4 vocab via load_from_warp: {}", vocab_res.error));
    }
    const WarpVocabTable& vocab = *vocab_res.value;
    const auto vocab_size = static_cast<uint32_t>(vocab.vocab_size());
    const std::vector<int32_t> token_pool = build_safe_token_pool(vocab_size, meta_info);
    const std::vector<warp_logit_bias_t> eos_suppress_bias =
        build_eos_suppress_bias(meta_info, vocab_size);

    GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = canonical_model_id;
    result.model_sha256 = model_sha256;
    const double gddr7_bw_gbs = result.prober_roofline->gddr7_bw_gbs;

    // Declared BEFORE engine so reverse-order destruction ALWAYS destroys engine (joining the
    // worker and freeing all LlgMatcher*s) before destroying llg_tokenizer and greedy_tok.
    std::optional<GreedyVocabTokenizer> greedy_tok;
    UniqueLlgTokenizer llg_tokenizer;
    if (want_dflash2_llg) {
        llg_tokenizer = build_qwen4_llg_tokenizer(vocab, *meta_res.value, meta_info, greedy_tok);
    }

    warp_engine_options_t engine_opts{};
    engine_opts.struct_size = sizeof(warp_engine_options_t);
    engine_opts.device_index = options.device_index;
    engine_opts.preprobed_result = &ctx.probe_res;

    warp_engine_t* raw_engine = nullptr;
    check_status(warp_engine_create(&engine_opts, &raw_engine), "warp_engine_create");
    const UniqueWarpEngine engine(raw_engine);

    int event_fd = -1;
    check_status(warp_engine_event_fd(engine.get(), WARP_PIPELINE_A, &event_fd),
                 "warp_engine_event_fd");

    const uint32_t load_max_batch =
        want_tg512_b4 ? 4U : ((want_tg512_b2 || want_dflash2_code_b2) ? 2U : 1U);
    const uint32_t load_max_context = (want_ctx32k || want_vis65k)
                                          ? static_cast<uint32_t>(kL2MaxContextTokens)
                                          : kL2HotReconfigBaseCtx;
    const warp_kv_codec_t base_kv_codec = (options.l2_policy.kv_codec != WARP_KV_CODEC_AUTO)
                                              ? options.l2_policy.kv_codec
                                              : WARP_KV_CODEC_INT8;
    const warp_vision_mode_t load_vision_mode =
        (want_vis4k || want_vis65k) ? WARP_VISION_MODE_AUTO : WARP_VISION_MODE_DISABLED;

    warp_model_config_t model_cfg{};
    model_cfg.struct_size = sizeof(warp_model_config_t);
    model_cfg.flags = WARP_MODEL_FLAG_NONE;
    model_cfg.model_id = canonical_model_id.c_str();
    model_cfg.model_path = options.file_path.c_str();
    model_cfg.max_batch = load_max_batch;
    model_cfg.max_context_tokens = load_max_context;
    model_cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
    model_cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    model_cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    model_cfg.kv_codec = static_cast<uint32_t>(base_kv_codec);
    model_cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
    model_cfg.vision_mode = static_cast<uint32_t>(load_vision_mode);
    model_cfg.ple_placement = static_cast<uint32_t>(options.l2_policy.ple_placement);
    model_cfg.moe_vram_budget_bytes = options.moe_vram_budget_bytes;
    check_status(warp_model_load(engine.get(), &model_cfg, nullptr), "warp_model_load(qwen4)");

    const warp_model_info_t model_info = query_model_info_by_id(engine.get(), canonical_model_id);
    L2BenchRuntime rt{
        .ctx = ctx,
        .engine = engine.get(),
        .event_fd = event_fd,
        .model_info = model_info,
        .meta_info = meta_info,
        .token_pool = token_pool,
        .eos_suppress_bias = eos_suppress_bias,
        .llg_tokenizer = llg_tokenizer.get(),
        .gddr7_bw_gbs = gddr7_bw_gbs,
        .warmup = options.warmup,
        .iters = options.iters,
        .is_moe = (model_info.moe_total_experts > 0U),
        .is_qwen4 = true,
        .requested_speculative = WARP_SPECULATIVE_DISABLED,
        .next_request_id = 1ULL,
        .case_p50_tok_s = {},
    };

    if (want_pp4096) {
        run_prefill_case(rt, 4096, result.cases);
    }
    if (want_pp4096_cached) {
        run_cached_prefill_case(rt, result.cases);
    }
    if (want_tg128_prose) {
        const std::vector<std::vector<int32_t>> prose_prompts =
            build_qwen4_prose_prompts(vocab, meta_info, rt.warmup + rt.iters);
        run_qwen4_custom_decode_case(rt, "tg128_b1_prose", prose_prompts, 128,
                                     /*include_spec=*/false, result.cases);
    }
    if (want_tg512_b1) {
        run_decode_case(rt, DecodeWorkload{.key = "tg512_b1", .gen_tokens = 512, .batch_size = 1},
                        result.cases);
    }
    if (want_tg512_b2) {
        run_decode_case(rt, DecodeWorkload{.key = "tg512_b2", .gen_tokens = 512, .batch_size = 2},
                        result.cases);
    }
    if (want_tg512_b4) {
        run_decode_case(rt, DecodeWorkload{.key = "tg512_b4", .gen_tokens = 512, .batch_size = 4},
                        result.cases);
    }
    if (want_ctx32k) {
        const std::array<std::vector<int32_t>, 1U> prompt_32k{make_prompt_tokens(
            rt.token_pool, rt.meta_info.bos_token_id, kQwen4Ctx32kPromptLen, 0x32768001ULL)};
        run_qwen4_custom_decode_case(rt, "ctx_32k_tg128", prompt_32k, kQwen4Ctx32kGenTokens,
                                     /*include_spec=*/false, result.cases);
    }

    const bool has_vision = (rt.model_info.has_vision != 0U);
    if (explicit_filter && (want_vis4k || want_vis65k) && !has_vision) {
        throw BenchError(
            "qwen4 vision L2 cases (vision_4096_ttft, vision_65536_ttft) require a multimodal "
            ".warp file with a vision section");
    }
    if (has_vision && want_vis4k) {
        const std::vector<std::byte> rgb4k =
            make_l2_media_rgb8(kQwen4Vision4096Side, kQwen4Vision4096Side);
        const L2MultimodalPrompt p = build_qwen4_vision_prompt(
            rt, kQwen4Vision4096Side, kQwen4Vision4096Side, kQwen4Vision4096SoftTokens, rgb4k);
        run_multimodal_prefill_case(rt, "vision_4096", p, result.cases);
        BenchExtraMap& ex = result.cases.back().extras;
        ex.emplace("patches", uint64_t{4096ULL});
        ex.emplace("image_width", static_cast<uint64_t>(kQwen4Vision4096Side));
        ex.emplace("image_height", static_cast<uint64_t>(kQwen4Vision4096Side));
        ex.emplace("vram_gdn_bytes", rt.model_info.vram_gdn_bytes);
        ex.emplace("host_ple_bytes", rt.model_info.host_ple_bytes);
    }
    if (has_vision && want_vis65k) {
        const std::vector<std::byte> rgb65k =
            make_l2_media_rgb8(kQwen4Vision65536Side, kQwen4Vision65536Side);
        const L2MultimodalPrompt p = build_qwen4_vision_prompt(
            rt, kQwen4Vision65536Side, kQwen4Vision65536Side, kQwen4Vision65536SoftTokens, rgb65k);
        run_multimodal_prefill_case(rt, "vision_65536", p, result.cases);
        BenchExtraMap& ex = result.cases.back().extras;
        ex.emplace("patches", uint64_t{65536ULL});
        ex.emplace("image_width", static_cast<uint64_t>(kQwen4Vision65536Side));
        ex.emplace("image_height", static_cast<uint64_t>(kQwen4Vision65536Side));
        ex.emplace("vram_gdn_bytes", rt.model_info.vram_gdn_bytes);
        ex.emplace("host_ple_bytes", rt.model_info.host_ple_bytes);
    }

    if (want_tg512_nvfp4) {
        reconfigure_qwen4_c_abi(rt, options, 1U, load_max_context, WARP_KV_CODEC_NVFP4_FWHT256,
                                WARP_SPECULATIVE_DISABLED, WARP_VISION_MODE_DISABLED);
        const std::array<std::vector<int32_t>, 1U> prompt{make_prompt_tokens(
            rt.token_pool, rt.meta_info.bos_token_id, kL2DecodePromptLen, 0xDEC0DE44ULL)};
        run_qwen4_custom_decode_case(rt, "tg512_b1_nvfp4", prompt, 512,
                                     /*include_spec=*/false, result.cases);
    }

    if (want_suffix) {
        reconfigure_qwen4_c_abi(rt, options, 1U, kL2HotReconfigBaseCtx, base_kv_codec,
                                WARP_SPECULATIVE_SUFFIX_ONLY, WARP_VISION_MODE_DISABLED);
        const std::array<std::vector<int32_t>, 1U> code_prompt{
            build_qwen4_suffix_code_prompt(vocab, meta_info)};
        run_qwen4_custom_decode_case(rt, "tg256_b1_code_suffix", code_prompt, kL2SpecGenTokens,
                                     /*include_spec=*/true, result.cases);
    }

    if (any_dflash2) {
        const uint32_t dflash2_batch = want_dflash2_code_b2 ? 2U : 1U;
        reconfigure_qwen4_c_abi(rt, options, dflash2_batch, kL2HotReconfigBaseCtx, base_kv_codec,
                                WARP_SPECULATIVE_ENABLED, WARP_VISION_MODE_DISABLED);

        constexpr auto kProseRefs = std::to_array<std::string_view>({"tg128_b1_prose", "tg512_b1"});
        constexpr auto kCodeB1Refs =
            std::to_array<std::string_view>({"tg512_b1", "tg128_b1_prose"});
        constexpr auto kCodeB2Refs = std::to_array<std::string_view>({"tg512_b2"});

        if (want_dflash2_prose) {
            const std::array<std::vector<int32_t>, 1U> prose_slots{
                build_qwen4_dflash2_prose_prompt(vocab, meta_info)};
            run_qwen4_dflash2_decode_case(rt, "tg256_b1_prose_dflash2", prose_slots,
                                          kL2SpecGenTokens, kProseRefs, result.cases);
        }
        if (want_dflash2_code_b1) {
            const std::array<std::vector<int32_t>, 1U> code_b1_slots{
                build_qwen4_suffix_code_prompt(vocab, meta_info)};
            run_qwen4_dflash2_decode_case(rt, "tg256_b1_code_dflash2", code_b1_slots,
                                          kL2SpecGenTokens, kCodeB1Refs, result.cases);
        }
        if (want_dflash2_code_b2) {
            const std::array<std::vector<int32_t>, 2U> code_b2_slots{
                build_qwen4_suffix_code_prompt(vocab, meta_info),
                build_qwen4_code_prompt_1(vocab, meta_info),
            };
            run_qwen4_dflash2_decode_case(rt, "tg256_b2_code_dflash2", code_b2_slots,
                                          kL2SpecGenTokens, kCodeB2Refs, result.cases);
        }
        if (want_dflash2_llg) {
            const std::vector<int32_t> json_prompt = build_qwen4_llg_json_prompt(vocab, meta_info);
            run_qwen4_llg_dflash2_case(rt, vocab, json_prompt, kCodeB1Refs, result.cases);
        }
    }

    finalize_result_telemetry(result);
    return result;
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
    const bool is_embg2 = is_embeddinggemma2_model_id(options.model_id);
    if (options.model_id != "gemma4:12b-it-qat" && options.model_id != "gemma4:26b-a4b-it-qat" &&
        options.model_id != "pplx-decider:4b" && options.model_id != "qwen4:35b-a3b" && !is_embg2) {
        throw std::invalid_argument(std::format("unsupported L2 model '{}'", options.model_id));
    }
    if (options.file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }

    const auto filter_res = parse_l2_case_filter(options.case_filter, options.model_id);
    if (!filter_res.ok()) {
        throw std::invalid_argument(filter_res.error);
    }
    const std::vector<std::string>& selected_cases = *filter_res.value;
    if (options.model_id == "pplx-decider:4b") {
        if (options.l2_policy.coexist_file_path.empty() &&
            std::ranges::find(selected_cases, "coexist_12b_pplx") != selected_cases.end()) {
            throw std::invalid_argument(
                "--cases 'coexist_12b_pplx' requires --coexist-file <path.warp>");
        }
        return run_pplx_l2_bench(options, selected_cases);
    }
    if (is_embg2) {
        if (options.l2_policy.coexist_file_path.empty() &&
            std::ranges::find(selected_cases, "coexist_p0_ultra_b1_s32") != selected_cases.end()) {
            throw std::invalid_argument(
                "--cases 'coexist_p0_ultra_b1_s32' requires --coexist-file <path.warp>");
        }
        return run_l2_embeddinggemma2(options, selected_cases);
    }
    if (options.model_id == "qwen4:35b-a3b") {
        if (!options.l2_policy.coexist_file_path.empty()) {
            throw std::invalid_argument(
                "--coexist-file is only accepted for --model pplx-decider:4b or embeddinggemma-2");
        }
        return run_l2_qwen4(options, selected_cases);
    }
    if (!options.l2_policy.coexist_file_path.empty()) {
        throw std::invalid_argument(
            "--coexist-file is only accepted for --model pplx-decider:4b or embeddinggemma-2");
    }

    const bool is_26b = (options.model_id == "gemma4:26b-a4b-it-qat");
    const std::filesystem::path warp_path(options.file_path);
    auto opened = WarpFile::open(warp_path);
    if (!opened.ok()) {
        throw BenchError(
            std::format("failed to open .warp file '{}': {}", options.file_path, opened.error));
    }
    const WarpFile& warp_file = *opened.value;
    const std::string model_sha256 = warp_file.header_sha256_hex();
    const bool has_mtp_drafter = (warp_file.find_section("drafter/mtp") != nullptr);

    auto is_enabled = [&](std::string_view key) noexcept {
        return selected_cases.empty() ||
               std::ranges::find(selected_cases, key) != selected_cases.end();
    };

    // Preserve 100% of v0.2 gemma4:12b-it-qat baseline cases unchanged unless MTP is present
    // or explicitly enabled; on 26b run speculative cases by default unless --speculative disabled.
    const bool run_default_spec_12b =
        (options.speculative != WARP_SPECULATIVE_DISABLED) &&
        (has_mtp_drafter ||
         (options.speculative_explicit && options.speculative != WARP_SPECULATIVE_AUTO));
    const bool run_default_spec_26b =
        !(options.speculative_explicit && options.speculative == WARP_SPECULATIVE_DISABLED);
    auto is_spec_case_enabled = [&](std::string_view key) noexcept {
        if (!selected_cases.empty()) {
            return std::ranges::find(selected_cases, key) != selected_cases.end();
        }
        return is_26b ? run_default_spec_26b : run_default_spec_12b;
    };

    const warp_speculative_mode_t mtp_on_mode = [&]() noexcept {
        if (options.speculative_explicit) {
            if (options.speculative == WARP_SPECULATIVE_AUTO) {
                return has_mtp_drafter ? WARP_SPECULATIVE_ENABLED : WARP_SPECULATIVE_AUTO;
            }
            return options.speculative;
        }
        return has_mtp_drafter ? WARP_SPECULATIVE_ENABLED : WARP_SPECULATIVE_AUTO;
    }();

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        throw BenchError(std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto tok_json_res = warp_file.read_section_text("tokenizer");
    if (!tok_json_res.ok()) {
        throw BenchError(
            std::format("failed to read .warp tokenizer section: {}", tok_json_res.error));
    }
    const L2MetaInfo meta_info = parse_l2_meta_info(*meta_res.value, *tok_json_res.value);

    // Probe live GPU roofline and snapshot pre-model VRAM baseline before engine creation.
    GpuBenchContext ctx(options.device_index);

    // Declared BEFORE engine so reverse-order destruction ALWAYS destroys engine (joining the
    // worker and freeing all LlgMatcher*s) before destroying llg_tokenizer and greedy_tok.
    std::optional<GreedyVocabTokenizer> greedy_tok;
    UniqueLlgTokenizer llg_tokenizer;

    warp_engine_options_t engine_opts{};
    engine_opts.struct_size = sizeof(warp_engine_options_t);
    engine_opts.device_index = options.device_index;
    engine_opts.preprobed_result = &ctx.probe_res;

    warp_engine_t* raw_engine = nullptr;
    check_status(warp_engine_create(&engine_opts, &raw_engine), "warp_engine_create");
    const UniqueWarpEngine engine(raw_engine);

    int event_fd = -1;
    check_status(warp_engine_event_fd(engine.get(), WARP_PIPELINE_A, &event_fd),
                 "warp_engine_event_fd");

    const bool hot_reconfig_only =
        (!is_26b && selected_cases.size() == 1U && selected_cases[0] == "hot_reconfig");
    const uint32_t load_max_batch =
        static_cast<uint32_t>(is_26b ? kL2Gemma26bMaxBatch : kL2MaxBatch);
    const uint32_t load_max_context = (hot_reconfig_only || (is_26b && !is_enabled("pp32768")))
                                          ? kL2HotReconfigBaseCtx
                                          : static_cast<uint32_t>(kL2MaxContextTokens);

    // Always start with speculative=DISABLED so drafter/mtp uses 0 B VRAM during non-MTP cases.
    warp_model_config_t model_cfg{};
    model_cfg.struct_size = sizeof(warp_model_config_t);
    model_cfg.flags = options.l2_policy.tied_bf16_lm_head ? WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD
                                                          : WARP_MODEL_FLAG_NONE;
    model_cfg.model_id = options.model_id.c_str();
    model_cfg.model_path = options.file_path.c_str();
    model_cfg.max_batch = load_max_batch;
    model_cfg.max_context_tokens = load_max_context;
    model_cfg.max_chunk_tokens = static_cast<uint32_t>(kL2ChunkSize);
    model_cfg.eval_lm_head_micro_batch = static_cast<uint32_t>(kL2EvalMicroBatch);
    model_cfg.target_residency = static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
    model_cfg.speculative = static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
    model_cfg.moe_vram_budget_bytes = options.moe_vram_budget_bytes;
    check_status(warp_model_load(engine.get(), &model_cfg, nullptr), "warp_model_load");

    const warp_model_info_t model_info = query_model_info_by_id(engine.get(), options.model_id);

    const bool any_spec_off =
        std::ranges::any_of(kSpecCorpusOffWorkloads, [&](const CorpusDecodeWorkload& w) {
            return is_spec_case_enabled(w.key);
        });
    const bool any_spec_on =
        is_26b ? std::ranges::any_of(
                     kSpecCorpusOnWorkloads26b,
                     [&](const CorpusDecodeWorkload& w) { return is_spec_case_enabled(w.key); })
               : std::ranges::any_of(kSpecCorpusOnWorkloads12b, [&](const CorpusDecodeWorkload& w) {
                     return is_spec_case_enabled(w.key);
                 });
    const bool llg_json_off_enabled = is_26b && is_enabled(kLlgJsonOffWorkload.key);
    const bool llg_json_mtp_enabled = is_spec_case_enabled("tg128_b1_llg_json_mtp");
    const bool need_tokenizer =
        any_spec_off || any_spec_on || llg_json_off_enabled || llg_json_mtp_enabled ||
        (!is_26b && std::ranges::any_of(kLlgWorkloads,
                                        [&](const LlgWorkload& w) { return is_enabled(w.key); }));
    if (need_tokenizer) {
        auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
        if (!vocab_res.ok()) {
            throw BenchError(std::format("failed to parse .warp tokenizer: {}", vocab_res.error));
        }
        greedy_tok.emplace(*vocab_res.value, meta_info.special_token_ids);
        llg_tokenizer =
            build_llg_tokenizer(*tok_json_res.value, model_info.vocab_size, meta_info, *greedy_tok);
    }

    BenchResult result = ctx.make_result();
    result.model_id = std::string(model_info.model_id);
    result.model_sha256 = model_sha256;

    const std::vector<int32_t> token_pool = build_safe_token_pool(model_info.vocab_size, meta_info);
    const std::vector<warp_logit_bias_t> eos_suppress_bias =
        build_eos_suppress_bias(meta_info, model_info.vocab_size);

    L2BenchRuntime rt{
        .ctx = ctx,
        .engine = engine.get(),
        .event_fd = event_fd,
        .model_info = model_info,
        .meta_info = meta_info,
        .token_pool = token_pool,
        .eos_suppress_bias = eos_suppress_bias,
        .llg_tokenizer = llg_tokenizer.get(),
        .gddr7_bw_gbs = result.prober_roofline->gddr7_bw_gbs,
        .warmup = options.warmup,
        .iters = options.iters,
        .is_moe = (model_info.moe_total_experts > 0U),
        .requested_speculative = WARP_SPECULATIVE_DISABLED,
        .next_request_id = 1ULL,
        .case_p50_tok_s = {},
    };

    // 1) Non-speculative prefill, cached prefill, baseline decode, and baseline llguidance cases.
    for (const PrefillWorkload& prefill : kPrefillWorkloads) {
        if (is_enabled(prefill.key)) {
            run_prefill_case(rt, prefill.prompt_len, result.cases);
        }
    }
    if (is_enabled("pp4096_cached")) {
        run_cached_prefill_case(rt, result.cases);
    }
    if (is_26b) {
        for (const DecodeWorkload& decode : kGemma26bDecodeWorkloads) {
            if (is_enabled(decode.key)) {
                run_decode_case(rt, decode, result.cases);
            }
        }
    } else {
        for (const DecodeWorkload& decode : kDecodeWorkloads) {
            if (is_enabled(decode.key)) {
                run_decode_case(rt, decode, result.cases);
            }
        }
        for (const LlgWorkload& llg_case : kLlgWorkloads) {
            if (is_enabled(llg_case.key)) {
                run_llg_decode_case(rt, llg_case, result.cases);
            }
        }
        if (is_enabled("hot_reconfig")) {
            run_hot_reconfig_case(rt, options.l2_policy.tied_bf16_lm_head, result.cases);
        }

        const bool has_trimodal = (rt.model_info.has_vision != 0U && rt.model_info.has_audio != 0U);
        const bool want_pp_image = is_enabled("pp_image");
        const bool want_pp_audio = is_enabled("pp_audio_30s");
        const bool want_pp_trimodal = is_enabled("pp_trimodal");
        const bool any_trimodal_wanted = want_pp_image || want_pp_audio || want_pp_trimodal;
        if (!selected_cases.empty() && any_trimodal_wanted && !has_trimodal) {
            throw BenchError(
                "trimodal L2 cases (pp_image, pp_audio_30s, pp_trimodal) require a multimodal "
                ".warp file with both vision and audio");
        }
        if (has_trimodal && any_trimodal_wanted) {
            const std::vector<std::byte> rgb8 =
                (want_pp_image || want_pp_trimodal)
                    ? make_l2_media_rgb8(kL2MediaImageWidth, kL2MediaImageHeight)
                    : std::vector<std::byte>{};
            const std::vector<std::byte> pcm16k =
                (want_pp_audio || want_pp_trimodal) ? make_l2_media_pcm16k(kL2MediaAudio30sSamples)
                                                    : std::vector<std::byte>{};
            if (want_pp_image) {
                const L2MultimodalPrompt p =
                    build_l2_multimodal_prompt(rt, true, false, rgb8, pcm16k);
                run_multimodal_prefill_case(rt, "pp_image", p, result.cases);
            }
            if (want_pp_audio) {
                const L2MultimodalPrompt p =
                    build_l2_multimodal_prompt(rt, false, true, rgb8, pcm16k);
                run_multimodal_prefill_case(rt, "pp_audio_30s", p, result.cases);
            }
            if (want_pp_trimodal) {
                const L2MultimodalPrompt p =
                    build_l2_multimodal_prompt(rt, true, true, rgb8, pcm16k);
                run_multimodal_prefill_case(rt, "pp_trimodal", p, result.cases);
            }
        }
    }

    const uint32_t spec_ctx =
        std::min<uint32_t>(rt.model_info.max_context_tokens, kL2HotReconfigBaseCtx);

    // 2) Speculative OFF reference prose/code/JSON cases (still speculative=DISABLED).
    if ((any_spec_off || llg_json_off_enabled) && (any_spec_on || llg_json_mtp_enabled)) {
        apply_l2_speculative_mode(rt, options, load_max_batch, spec_ctx, WARP_SPECULATIVE_DISABLED);
    }
    for (const CorpusDecodeWorkload& w : kSpecCorpusOffWorkloads) {
        if (is_spec_case_enabled(w.key)) {
            run_corpus_decode_case(rt, w, result.cases);
        }
    }
    if (llg_json_off_enabled) {
        run_llg_decode_case(rt, kLlgJsonOffWorkload, result.cases);
    }

    // 3) In-place speculative enablement + MTP QAT / SuffixDrafter prose/code/JSON cases.
    if (any_spec_on || llg_json_mtp_enabled) {
        apply_l2_speculative_mode(rt, options, load_max_batch, spec_ctx, mtp_on_mode);
        if (is_26b) {
            for (const CorpusDecodeWorkload& w : kSpecCorpusOnWorkloads26b) {
                if (is_spec_case_enabled(w.key)) {
                    run_corpus_decode_case(rt, w, result.cases);
                }
            }
            if (llg_json_mtp_enabled) {
                run_llg_decode_case(rt, kLlgJsonMtpWorkload26b, result.cases);
            }
        } else {
            for (const CorpusDecodeWorkload& w : kSpecCorpusOnWorkloads12b) {
                if (is_spec_case_enabled(w.key)) {
                    run_corpus_decode_case(rt, w, result.cases);
                }
            }
            if (llg_json_mtp_enabled) {
                run_llg_decode_case(rt, kLlgJsonMtpWorkload12b, result.cases);
            }
        }
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
