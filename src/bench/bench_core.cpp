#include "bench.hpp"
#include "git_sha.hpp"
#include "warp/byte_size_parse.hpp"
#include "warp/cpu_isa.hpp"
#include "warp/host_memory.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace warp {
namespace {

double percentile(const std::vector<double>& sorted, double p) noexcept {
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

template <typename T> nlohmann::json nullable_json(const std::optional<T>& opt) {
    if (opt.has_value()) {
        return *opt;
    }
    return nullptr;
}

void append_indented_json(std::string& out, const nlohmann::json& value) {
    const std::string dumped = value.dump(2);
    for (const char ch : dumped) {
        out.push_back(ch);
        if (ch == '\n') {
            out.append("  ");
        }
    }
}

void append_compact_cases_json(std::string& out, const std::vector<nlohmann::json>& cases_json) {
    if (cases_json.empty()) {
        out.append("[]");
        return;
    }
    out.append("[\n");
    for (size_t i = 0; i < cases_json.size(); ++i) {
        out.append("    ");
        out.append(cases_json[i].dump());
        if (i + 1U < cases_json.size()) {
            out.push_back(',');
        }
        out.push_back('\n');
    }
    out.append("  ]");
}

std::string format_bench_result_json(const nlohmann::json& root,
                                     const std::vector<nlohmann::json>& cases_json) {
    std::string out = "{\n";
    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it != root.begin()) {
            out.append(",\n");
        }
        out.append("  ");
        out.append(nlohmann::json(it.key()).dump());
        out.append(": ");
        if (it.key() == "cases") {
            append_compact_cases_json(out, cases_json);
        } else {
            append_indented_json(out, it.value());
        }
    }
    out.append("\n}");
    return out;
}

} // namespace

BenchStats compute_stats(const std::vector<double>& samples) {
    if (samples.empty()) {
        throw std::invalid_argument("compute_stats requires at least one sample");
    }
    if (!std::ranges::all_of(samples, [](double v) { return std::isfinite(v); })) {
        throw std::invalid_argument("compute_stats requires finite samples");
    }

    std::vector<double> sorted = samples;
    std::ranges::sort(sorted);

    const double p25 = percentile(sorted, 0.25);
    const double p75 = percentile(sorted, 0.75);

    BenchStats stats;
    stats.min = sorted.front();
    stats.p50 = percentile(sorted, 0.50);
    stats.p95 = percentile(sorted, 0.95);
    stats.p99 = percentile(sorted, 0.99);
    stats.iqr = p75 - p25;
    return stats;
}

std::string to_json(const BenchResult& result) {
    uint64_t combined_reasons = result.clocks_event_reasons;
    std::vector<nlohmann::json> cases_json;
    cases_json.reserve(result.cases.size());

    for (const auto& c : result.cases) {
        nlohmann::json telemetry_json = nullptr;
        if (c.telemetry.has_value()) {
            const auto& t = *c.telemetry;
            combined_reasons |= t.clocks_event_reasons;
            telemetry_json = nlohmann::json{
                {"sm_clock_mhz_before", t.sm_clock_mhz_before},
                {"sm_clock_mhz_after", t.sm_clock_mhz_after},
                {"mem_clock_mhz_before", t.mem_clock_mhz_before},
                {"mem_clock_mhz_after", t.mem_clock_mhz_after},
                {"power_w_before", t.power_w_before},
                {"power_w_after", t.power_w_after},
                {"temp_c_before", t.temp_c_before},
                {"temp_c_after", t.temp_c_after},
                {"clocks_event_reasons", t.clocks_event_reasons},
            };
        }

        nlohmann::json case_obj{
            {"id", c.id},
            {"level", c.level},
            {"suite", c.suite},
            {"metric", c.metric},
            {"unit", c.unit},
            {"direction", c.direction},
            {"p50", c.stats.p50},
            {"p95", c.stats.p95},
            {"p99", c.stats.p99},
            {"min", c.stats.min},
            {"iqr", c.stats.iqr},
            {"vram_peak_mib", c.vram_peak_mib},
            {"pinned_ram_peak_mib", c.pinned_ram_peak_mib},
            {"rss_peak_mib", c.rss_peak_mib},
            {"sla_limit", nullable_json(c.sla_limit)},
            {"mbu_pct", nullable_json(c.mbu_pct)},
            {"mfu_pct", nullable_json(c.mfu_pct)},
            {"ddr_bw_pct", nullable_json(c.ddr_bw_pct)},
            {"telemetry", std::move(telemetry_json)},
        };
        if (!c.extras.empty()) {
            nlohmann::json extras_obj = nlohmann::json::object();
            for (const auto& [k, v] : c.extras) {
                std::visit([&](const auto& val) { extras_obj[k] = val; }, v);
            }
            case_obj["extras"] = std::move(extras_obj);
        }
        cases_json.push_back(std::move(case_obj));
    }

    nlohmann::json roofline_json = nullptr;
    if (result.prober_roofline.has_value()) {
        const ProberRoofline& r = *result.prober_roofline;
        roofline_json = nlohmann::json{
            {"gddr7_bw_gbs", r.gddr7_bw_gbs},   {"ddr_bw_gbs", r.ddr_bw_gbs},
            {"pcie_h2d_gbs", r.pcie_h2d_gbs},   {"pcie_d2h_gbs", r.pcie_d2h_gbs},
            {"bf16_tflops", r.bf16_tflops},     {"fp8_tflops", r.fp8_tflops},
            {"int8_tops", r.int8_tops},         {"nvfp4_tflops", r.nvfp4_tflops},
            {"sm_clock_mhz", r.sm_clock_mhz},   {"l2_cache_bytes", r.l2_cache_bytes},
            {"cpu_llc_bytes", r.cpu_llc_bytes}, {"probe_duration_ms", r.probe_duration_ms},
        };
    }

    const nlohmann::json root{
        {"schema_version", result.schema_version},
        {"git_sha", result.git_sha},
        {"build_type", result.build_type},
        {"cuda_version", result.cuda_version},
        {"driver_version", result.driver_version},
        {"gpu_name", result.gpu_name},
        {"gpu_slug", result.gpu_slug},
        {"sm_count", result.sm_count},
        {"vram_usable_mib", result.vram_usable_mib},
        {"cpu_model", result.cpu_model},
        {"cpu_isa", result.cpu_isa},
        {"prober_roofline", std::move(roofline_json)},
        {"throttled", result.throttled || is_throttled(combined_reasons)},
        {"clocks_event_reasons", combined_reasons},
        {"model_id", nullable_json(result.model_id)},
        {"model_sha256", nullable_json(result.model_sha256)},
        {"cases", nullptr},
    };

    return format_bench_result_json(root, cases_json);
}

std::string_view build_git_sha() noexcept {
    return WARP_GIT_SHA;
}

std::string_view build_type_name() noexcept {
    return WARP_BUILD_TYPE;
}

std::string_view detect_host_cpu_isa() noexcept {
    return cpu_isa_name(detect_cpu_isa());
}

double rss_peak_mib() noexcept {
    rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0.0;
    }
    // On Linux, ru_maxrss is reported in KiB.
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

namespace {

bool parse_cli_int(std::string_view text, int& out) noexcept {
    if (text.empty()) {
        return false;
    }
    int value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = value;
    return true;
}

struct ParsedFlagUsage {
    bool saw_io_mib = false;
    bool saw_threads = false;
    bool saw_warmup = false;
    bool saw_iters = false;
    bool saw_cases = false;
    bool saw_l2_knob = false;
};

struct StringFlagSpec {
    std::string_view name;
    std::string BenchCliOptions::* target = nullptr;
    std::string_view error_msg;
};

struct IntFlagSpec {
    std::string_view name;
    int BenchCliOptions::* target = nullptr;
    std::string_view error_msg;
    bool ParsedFlagUsage::* seen_flag = nullptr;
};

constexpr auto kL2GemmaValidCases = std::to_array<std::string_view>({
    "pp512",
    "pp4096",
    "pp32768",
    "pp4096_cached",
    "tg128_b1",
    "tg128_b2",
    "tg128_b4",
    "tg512_b1",
    "tg512_b2",
    "tg512_b4",
    "tg128_b1_llg_json",
    "tg128_b1_llg_tools",
    "hot_reconfig",
    "pp_image",
    "pp_audio_30s",
    "pp_trimodal",
    "tg256_b1_prose_off",
    "tg256_b1_prose_mtp",
    "tg256_b1_code_off",
    "tg256_b1_code_mtp",
    "tg128_b1_llg_json_mtp",
});

constexpr auto kL2Gemma26bValidCases = std::to_array<std::string_view>({
    "pp512",
    "pp4096",
    "pp32768",
    "pp4096_cached",
    "tg128_b1",
    "tg128_b2",
    "tg256_b1_prose_off",
    "tg256_b1_prose_mtp",
    "tg256_b1_code_off",
    "tg256_b1_code_mtp",
    "tg256_b2_code_mtp",
    "tg128_b1_llg_json_off",
    "tg128_b1_llg_json_mtp",
});

constexpr auto kL2PplxValidCases = std::to_array<std::string_view>({
    "classify_short_m32",
    "classify_short_noul",
    "classify_choice_4",
    "classify_opts_255",
    "classify_multi_sep",
    "classify_multi_iso",
    "classify_ctx_4096",
    "ram_parking",
    "coexist_12b_pplx",
});

constexpr auto kL1Embgemma2ValidCases = std::to_array<std::string_view>({
    "vit_embed2_vram_1img",
    "vit_embed2_enc_region_1img",
    "conformer_audio_vram_1s",
    "conformer_audio_vram_10s",
    "conformer_audio_vram_30s",
    "conformer_audio_enc_region_30s",
    "conformer_attn_12x24_30s",
    "attn_nonpaged_swa512_hd256_b1_s512",
    "attn_nonpaged_splitd_hd512_b1_s512",
});

constexpr auto kL1Qwen4PrimsValidCases = std::to_array<std::string_view>({
    "qsa_nvfp4_4k",      "qsa_nvfp4_32k",      "qsa_nvfp4_128k",      "qsa_nvfp4_1m",
    "qsa_nvfp4_nt8_4k",  "qsa_nvfp4_nt8_128k", "qsa_int8_4k",         "qsa_int8_32k",
    "qsa_int8_128k",     "qsa_int8_1m",        "qsa_int8_nt8_4k",     "qsa_int8_nt8_128k",
    "hc_combine_mix_t1", "hc_combine_mix_t8",  "hc_combine_mix_t512", "hc_combine_mix_t4096",
    "ple_iouring_nt1",   "ple_iouring_nt8",    "ple_iouring_m512",    "ple_aspm_30ms",
    "ple_overlap_nt1",   "ple_overlap_nt8",
});

constexpr auto kL1QwenViTValidCases = std::to_array<std::string_view>({
    "baseline",
    "coexist",
    "qwen_patch_rows_65536",
    "qwen_vit_vram_256",
    "qwen_vit_vram_4096",
    "qwen_vit_vram_16384",
    "qwen_vit_vram_65536",
    "qwen_vit_enc_region_256",
    "qwen_vit_enc_region_4096",
    "qwen_vit_enc_region_16384",
    "qwen_vit_enc_region_65536",
    "qwen_vit_coexist_256",
    "qwen_vit_coexist_4096",
    "qwen_vit_coexist_16384",
    "qwen_vit_coexist_65536",
});

constexpr auto kL1Dflash2ValidCases = std::to_array<std::string_view>({
    "dflash2_pack_tap_b1",
    "dflash2_dyn_conv2_b1",
    "dflash2_ring_attn_b1_ctx256",
    "dflash2_ring_attn_b1_ctx2048",
    "dflash2_head_topk_b1",
    "dflash2_candidate_path_b1",
    "dflash2_commit_draft_graph_b1_ctx256",
    "dflash2_commit_draft_graph_b1_ctx2048",
    "dflash2_commit_draft_graph_b2_ctx256",
});

constexpr auto kL2Embgemma2ValidCases = std::to_array<std::string_view>({
    "embed_text_b1_s32",
    "embed_text_b1_s128",
    "embed_text_b1_s512",
    "embed_text_b8_s64",
    "embed_text_b32_s64",
    "embed_text_b64_s64",
    "embed_image_1img",
    "embed_audio_1s",
    "embed_audio_10s",
    "embed_audio_30s",
    "embed_trimodal_e2e",
    "coexist_p0_ultra_b1_s32",
});

constexpr auto kL2Qwen4ValidCases = std::to_array<std::string_view>({
    "pp4096",
    "pp4096_cached",
    "tg128_b1_prose",
    "tg512_b1",
    "tg512_b2",
    "tg512_b4",
    "tg512_b1_nvfp4",
    "ctx_32k_tg128",
    "vision_4096_ttft",
    "vision_65536_ttft",
    "tg256_b1_code_suffix",
    "tg256_b1_prose_dflash2",
    "tg256_b1_code_dflash2",
    "tg256_b2_code_dflash2",
    "tg256_b1_llg_dflash2",
});

constexpr auto kStringFlags = std::to_array<StringFlagSpec>({
    {
        .name = "--level",
        .target = &BenchCliOptions::level,
        .error_msg = "--level requires a non-empty value",
    },
    {
        .name = "--suite",
        .target = &BenchCliOptions::suite,
        .error_msg = "--suite requires a non-empty value",
    },
    {
        .name = "--model",
        .target = &BenchCliOptions::model_id,
        .error_msg = "--model requires a non-empty model id",
    },
    {
        .name = "--file",
        .target = &BenchCliOptions::file_path,
        .error_msg = "--file requires a non-empty file path",
    },
    {
        .name = "--embed-file",
        .target = &BenchCliOptions::embed_file_path,
        .error_msg = "--embed-file requires a non-empty file path",
    },
    {
        .name = "--reference",
        .target = &BenchCliOptions::reference_path,
        .error_msg = "--reference requires a non-empty file path",
    },
    {
        .name = "--output",
        .target = &BenchCliOptions::output_path,
        .error_msg = "--output requires a non-empty file path",
    },
    {
        .name = "--cases",
        .target = &BenchCliOptions::case_filter,
        .error_msg = "--cases requires a non-empty comma-separated list",
    },
    {
        .name = "--case",
        .target = &BenchCliOptions::case_filter,
        .error_msg = "--case requires a non-empty comma-separated list",
    },
    {
        .name = "--case-filter",
        .target = &BenchCliOptions::case_filter,
        .error_msg = "--case-filter requires a non-empty comma-separated list",
    },
});

constexpr auto kIntFlags = std::to_array<IntFlagSpec>({
    {
        .name = "--device",
        .target = &BenchCliOptions::device_index,
        .error_msg = "--device requires an integer value",
    },
    {
        .name = "--io-mib",
        .target = &BenchCliOptions::io_mib,
        .error_msg = "--io-mib requires an integer value",
        .seen_flag = &ParsedFlagUsage::saw_io_mib,
    },
    {
        .name = "--threads",
        .target = &BenchCliOptions::threads,
        .error_msg = "--threads requires an integer value",
        .seen_flag = &ParsedFlagUsage::saw_threads,
    },
    {
        .name = "--warmup",
        .target = &BenchCliOptions::warmup,
        .error_msg = "--warmup requires an integer value",
        .seen_flag = &ParsedFlagUsage::saw_warmup,
    },
    {
        .name = "--iters",
        .target = &BenchCliOptions::iters,
        .error_msg = "--iters requires an integer value",
        .seen_flag = &ParsedFlagUsage::saw_iters,
    },
});

bool consume_non_empty_string(std::span<const std::string_view> args, size_t& index,
                              std::string_view error_msg, std::string& out, std::string& error) {
    if (index >= args.size() || args[index].empty()) {
        error = error_msg;
        return false;
    }
    out = args[index];
    ++index;
    return true;
}

bool consume_int_value(std::span<const std::string_view> args, size_t& index,
                       std::string_view error_msg, int& out, std::string& error) {
    if (index >= args.size() || !parse_cli_int(args[index], out)) {
        error = error_msg;
        return false;
    }
    ++index;
    return true;
}

bool is_case_filter_flag(std::string_view arg) noexcept {
    return arg == "--cases" || arg == "--case" || arg == "--case-filter";
}

void normalize_level_value(std::string& level) {
    if (level == "L1") {
        level = "l1";
    } else if (level == "L2") {
        level = "l2";
    }
}

bool parse_speculative_flag(std::span<const std::string_view> args, size_t& index,
                            BenchCliParseResult& result, ParsedFlagUsage& usage) {
    std::string raw;
    if (!consume_non_empty_string(
            args, index, "--speculative requires a mode (auto|enabled|suffix_only|disabled)", raw,
            result.error)) {
        return false;
    }
    const auto parsed = parse_bench_speculative_mode(raw);
    if (!parsed.has_value()) {
        result.error = std::format(
            "invalid --speculative '{}' (expected auto|enabled|suffix_only|disabled)", raw);
        return false;
    }
    result.options.speculative = *parsed;
    result.options.speculative_explicit = true;
    usage.saw_l2_knob = true;
    return true;
}

bool parse_moe_vram_budget_flag(std::span<const std::string_view> args, size_t& index,
                                BenchCliParseResult& result, ParsedFlagUsage& usage) {
    std::string raw;
    if (!consume_non_empty_string(args, index,
                                  "--moe-vram-budget requires integer bytes or KiB/MiB/GiB suffix",
                                  raw, result.error)) {
        return false;
    }
    const auto parsed = parse_bench_byte_size(raw);
    if (!parsed.has_value()) {
        result.error = std::format(
            "invalid --moe-vram-budget '{}' (expected integer bytes or KiB/MiB/GiB)", raw);
        return false;
    }
    result.options.moe_vram_budget_bytes = *parsed;
    usage.saw_l2_knob = true;
    return true;
}

bool parse_coexist_file_flag(std::span<const std::string_view> args, size_t& index,
                             BenchCliParseResult& result, ParsedFlagUsage& usage) {
    if (!consume_non_empty_string(args, index, "--coexist-file requires a non-empty file path",
                                  result.options.l2_policy.coexist_file_path, result.error)) {
        return false;
    }
    usage.saw_l2_knob = true;
    return true;
}

bool parse_kv_codec_flag(std::span<const std::string_view> args, size_t& index,
                         BenchCliParseResult& result, ParsedFlagUsage& usage) {
    std::string raw;
    if (!consume_non_empty_string(args, index,
                                  "--kv-codec requires a mode (auto|bf16|int8|nvfp4_fwht256)", raw,
                                  result.error)) {
        return false;
    }
    const auto parsed = parse_bench_kv_codec(raw);
    if (!parsed.has_value()) {
        result.error =
            std::format("invalid --kv-codec '{}' (expected auto|bf16|int8|nvfp4_fwht256)", raw);
        return false;
    }
    result.options.l2_policy.kv_codec = *parsed;
    usage.saw_l2_knob = true;
    return true;
}

bool parse_ple_placement_flag(std::span<const std::string_view> args, size_t& index,
                              BenchCliParseResult& result, ParsedFlagUsage& usage) {
    std::string raw;
    if (!consume_non_empty_string(args, index,
                                  "--ple-placement requires a mode (auto|nvme_iouring|host_ram)",
                                  raw, result.error)) {
        return false;
    }
    const auto parsed = parse_bench_ple_placement(raw);
    if (!parsed.has_value()) {
        result.error =
            std::format("invalid --ple-placement '{}' (expected auto|nvme_iouring|host_ram)", raw);
        return false;
    }
    result.options.l2_policy.ple_placement = *parsed;
    usage.saw_l2_knob = true;
    return true;
}

bool parse_value_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                      BenchCliParseResult& result, ParsedFlagUsage& usage) {
    if (arg == "--coexist-file") {
        return parse_coexist_file_flag(args, index, result, usage);
    }
    if (arg == "--speculative") {
        return parse_speculative_flag(args, index, result, usage);
    }
    if (arg == "--moe-vram-budget") {
        return parse_moe_vram_budget_flag(args, index, result, usage);
    }
    if (arg == "--kv-codec") {
        return parse_kv_codec_flag(args, index, result, usage);
    }
    if (arg == "--ple-placement") {
        return parse_ple_placement_flag(args, index, result, usage);
    }
    if (const auto* const it = std::ranges::find(kStringFlags, arg, &StringFlagSpec::name);
        it != kStringFlags.end()) {
        if (!consume_non_empty_string(args, index, it->error_msg, result.options.*it->target,
                                      result.error)) {
            return false;
        }
        if (arg == "--level") {
            normalize_level_value(result.options.level);
        } else if (is_case_filter_flag(arg)) {
            usage.saw_cases = true;
        }
        return true;
    }
    if (const auto* const it = std::ranges::find(kIntFlags, arg, &IntFlagSpec::name);
        it != kIntFlags.end()) {
        if (!consume_int_value(args, index, it->error_msg, result.options.*it->target,
                               result.error)) {
            return false;
        }
        if (it->seen_flag != nullptr) {
            usage.*it->seen_flag = true;
        }
        return true;
    }
    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
}

std::string validate_l1_suite(const BenchCliOptions& options) {
    if (options.suite == "io" || options.suite == "gemm_ref" || options.suite == "gemm_int4" ||
        options.suite == "gemm_sm120a" || options.suite == "vision" ||
        options.suite == "unified_embedder" || options.suite == "embgemma2_encoders" ||
        options.suite == "qwen_vit" || options.suite == "dflash2") {
        if (options.file_path.empty()) {
            return std::format("--file <path.warp> is required for --level l1 --suite {}",
                               options.suite);
        }
        return {};
    }
    if (options.suite == "qwen4_prims") {
        return {};
    }
    if (options.suite == "prober" || options.suite == "vmm" || options.suite == "attn" ||
        options.suite == "gdn" || options.suite == "moe_gpu" || options.suite == "moe_cpu") {
        if (!options.file_path.empty()) {
            return std::format("--file is not accepted for --level l1 --suite {}", options.suite);
        }
        return {};
    }
    return std::format("unsupported --suite '{}' for level 'l1' (expected 'io', 'prober', "
                       "'gemm_ref', 'gemm_int4', 'gemm_sm120a', 'vmm', 'attn', 'gdn', "
                       "'moe_gpu', 'moe_cpu', 'vision', 'unified_embedder', "
                       "'embgemma2_encoders', 'qwen4_prims', 'qwen_vit', or 'dflash2')",
                       options.suite);
}

std::string validate_l2_options(const BenchCliOptions& options, const ParsedFlagUsage& usage) {
    if (options.suite != "engine") {
        return std::format("unsupported --suite '{}' for level 'l2' (expected 'engine')",
                           options.suite);
    }
    if (options.model_id.empty()) {
        return "--model <id> is required for --level l2";
    }
    const bool is_embg2 = is_embeddinggemma2_model_id(options.model_id);
    if (options.model_id != "gemma4:12b-it-qat" && options.model_id != "gemma4:26b-a4b-it-qat" &&
        options.model_id != "pplx-decider:4b" && options.model_id != "qwen4:35b-a3b" && !is_embg2) {
        return std::format("unsupported --model '{}' for --level l2 (expected 'gemma4:12b-it-qat', "
                           "'gemma4:26b-a4b-it-qat', 'pplx-decider:4b', 'qwen4:35b-a3b', "
                           "'embeddinggemma-2', or 'embeddinggemma-2:latest')",
                           options.model_id);
    }
    if (options.file_path.empty()) {
        return "--file <path.warp> is required for --level l2";
    }
    if (!options.l2_policy.coexist_file_path.empty() && options.model_id != "pplx-decider:4b" &&
        !is_embg2) {
        return "--coexist-file is only accepted for --level l2 --model pplx-decider:4b or "
               "embeddinggemma-2";
    }
    if (usage.saw_io_mib || usage.saw_threads || !options.reference_path.empty() ||
        !options.embed_file_path.empty()) {
        return "--io-mib, --threads, --reference, and --embed-file are not accepted for --level l2";
    }
    const auto parsed_cases = parse_l2_case_filter(options.case_filter, options.model_id);
    if (!parsed_cases.ok()) {
        return parsed_cases.error;
    }
    if (options.l2_policy.coexist_file_path.empty()) {
        if (std::ranges::find(*parsed_cases.value, "coexist_12b_pplx") !=
            parsed_cases.value->end()) {
            return "--cases 'coexist_12b_pplx' requires --coexist-file <path.warp>";
        }
        if (std::ranges::find(*parsed_cases.value, "coexist_p0_ultra_b1_s32") !=
            parsed_cases.value->end()) {
            return "--cases 'coexist_p0_ultra_b1_s32' requires --coexist-file <path.warp>";
        }
    }
    return {};
}

std::string validate_l1_case_filter(const BenchCliOptions& options, bool saw_cases) {
    if (!saw_cases) {
        return {};
    }
    if (options.suite == "embgemma2_encoders") {
        const auto parsed = parse_l1_embgemma2_case_filter(options.case_filter);
        return parsed.ok() ? std::string{} : parsed.error;
    }
    if (options.suite == "qwen4_prims") {
        const auto parsed = parse_l1_qwen4_prims_case_filter(options.case_filter);
        return parsed.ok() ? std::string{} : parsed.error;
    }
    if (options.suite == "qwen_vit") {
        const auto parsed = parse_l1_qwen_vit_case_filter(options.case_filter);
        return parsed.ok() ? std::string{} : parsed.error;
    }
    if (options.suite == "dflash2") {
        const auto parsed = parse_l1_dflash2_case_filter(options.case_filter);
        return parsed.ok() ? std::string{} : parsed.error;
    }
    return "--cases / --case / --case-filter is only accepted for --level l2 or --level l1 "
           "--suite embgemma2_encoders|qwen4_prims|qwen_vit|dflash2";
}

std::string validate_l1_options(const BenchCliOptions& options, const ParsedFlagUsage& usage,
                                bool has_l2_flags) {
    if (options.suite.empty()) {
        return "--level and --suite must both be specified";
    }
    if (has_l2_flags) {
        return "--model and L2 benchmark flags are only accepted for --level l2";
    }
    if (std::string err = validate_l1_suite(options); !err.empty()) {
        return err;
    }
    if (std::string err = validate_l1_case_filter(options, usage.saw_cases); !err.empty()) {
        return err;
    }
    if (options.suite != "io" && (usage.saw_io_mib || usage.saw_threads)) {
        return "--io-mib and --threads are only accepted for --level l1 --suite io";
    }
    if (options.suite != "gemm_int4" && options.suite != "gemm_sm120a" &&
        !options.reference_path.empty()) {
        return "--reference is only accepted for --level l1 --suite gemm_int4 or gemm_sm120a";
    }
    if (options.suite != "qwen_vit" && !options.embed_file_path.empty()) {
        return "--embed-file is only accepted for --level l1 --suite qwen_vit";
    }
    if (options.suite != "qwen_vit" || !options.embed_file_path.empty() || !usage.saw_cases) {
        return {};
    }
    const auto parsed = parse_l1_qwen_vit_case_filter(options.case_filter);
    if (!parsed.ok()) {
        return {};
    }
    for (const std::string& c : *parsed.value) {
        if (c == "coexist" || c.starts_with("qwen_vit_coexist_")) {
            return std::format("--cases '{}' requires --embed-file <path.warp>", c);
        }
    }
    return {};
}

std::string validate_mode_options(const BenchCliOptions& options, const ParsedFlagUsage& usage) {
    const bool has_l2_flags = !options.model_id.empty() || usage.saw_l2_knob;
    const bool has_suite_flags = !options.level.empty() || !options.suite.empty() ||
                                 !options.file_path.empty() || !options.embed_file_path.empty() ||
                                 !options.reference_path.empty() || usage.saw_cases || has_l2_flags;
    if (options.self_test) {
        if (has_suite_flags || usage.saw_io_mib || usage.saw_threads) {
            return "--self-test cannot be combined with --level, --suite, --model, --file, "
                   "--embed-file, --reference, --io-mib, --threads, or L2 options";
        }
        return {};
    }
    if (!has_suite_flags) {
        return "missing mode flag; pass --self-test, --level l1 --suite "
               "<io|prober|gemm_ref|gemm_int4|gemm_sm120a|vmm|attn|gdn|moe_gpu|moe_cpu|vision|"
               "unified_embedder|embgemma2_encoders|qwen4_prims|qwen_vit|dflash2>, or --level l2 "
               "--model <id> --file <path.warp> (see --help)";
    }
    if (options.level.empty()) {
        return "--level must be specified";
    }
    if (options.level == "l2") {
        return validate_l2_options(options, usage);
    }
    if (options.level != "l1") {
        return std::format("unsupported --level '{}' (expected 'l1' or 'l2')", options.level);
    }
    return validate_l1_options(options, usage, has_l2_flags);
}

std::string validate_numeric_options(const BenchCliOptions& options) {
    if (options.device_index < 0) {
        return "--device must be >= 0";
    }
    if (options.io_mib < 0) {
        return "--io-mib must be >= 0";
    }
    if (options.threads < 0) {
        return "--threads must be >= 0";
    }
    if (options.warmup < kMinWarmupIters) {
        return std::format("--warmup must be >= {}", kMinWarmupIters);
    }
    if (const int min_iters = (options.level == "l2") ? kMinL2Iters : kMinL1Iters;
        options.iters < min_iters) {
        return std::format("--iters must be >= {}", min_iters);
    }
    return {};
}

template <typename Predicate>
std::vector<GemmShape> extract_unique_2d_shapes(const WarpTensorIndex& index, Predicate keep) {
    std::vector<GemmShape> shapes;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.shape.size() != 2U || tensor.shape[0] == 0ULL || tensor.shape[1] == 0ULL ||
            !keep(tensor)) {
            continue;
        }
        shapes.push_back(GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]});
    }
    std::ranges::sort(shapes);
    const auto dupes = std::ranges::unique(shapes);
    shapes.erase(dupes.begin(), dupes.end());
    return shapes;
}

void finalize_gemm_metrics(GemmRefMetrics& metrics, uint64_t n, uint64_t k, uint64_t m,
                           double p50_ms, double ceiling_tflops,
                           const ProberRoofline& roofline) noexcept {
    metrics.output_bytes = m * n * 2ULL;
    metrics.total_bytes = metrics.weight_bytes + metrics.scale_bytes + metrics.activation_bytes +
                          metrics.output_bytes;
    metrics.flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);

    if (std::isfinite(p50_ms) && p50_ms > 0.0) {
        if (roofline.gddr7_bw_gbs > 0.0) {
            const double achieved_gbs = static_cast<double>(metrics.total_bytes) / (p50_ms * 1e6);
            metrics.mbu_pct = (achieved_gbs / roofline.gddr7_bw_gbs) * 100.0;
        }
        if (ceiling_tflops > 0.0) {
            const double achieved_tflops = metrics.flops / (p50_ms * 1e9);
            metrics.mfu_pct = (achieved_tflops / ceiling_tflops) * 100.0;
        }
    }
}

} // namespace

std::optional<std::string> extract_meta_model_id(std::string_view meta_json) {
    const nlohmann::json parsed = nlohmann::json::parse(meta_json, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        return std::nullopt;
    }
    const auto it = parsed.find("model_id");
    if (it == parsed.end() || !it->is_string()) {
        return std::nullopt;
    }
    std::string model_id = it->get<std::string>();
    if (model_id.empty()) {
        return std::nullopt;
    }
    return model_id;
}

std::string_view gemm_ref_precision_name(GemmRefPrecision precision) noexcept {
    constexpr std::array<std::string_view, 4> kNames{"bf16", "fp8", "mxfp8", "nvfp4"};
    const auto idx = static_cast<size_t>(precision);
    return idx < kNames.size() ? kNames[idx] : std::string_view{};
}

std::vector<GemmShape> extract_gemm_ref_shapes(const WarpTensorIndex& index) {
    return extract_unique_2d_shapes(index, [](const WarpTensorDesc& tensor) {
        if (tensor.section == "dense" || tensor.section == "embeddings" ||
            tensor.section == "readout") {
            return true;
        }
        return tensor.section == "drafter/dflash2" && tensor.name.starts_with("drafter.") &&
               tensor.name.ends_with(".weight");
    });
}

GemmRefMetrics compute_gemm_ref_metrics(GemmRefPrecision precision, uint64_t n, uint64_t k,
                                        uint64_t m, double p50_ms,
                                        const ProberRoofline& roofline) noexcept {
    GemmRefMetrics metrics{};
    double ceiling_tflops = 0.0;

    switch (precision) {
    case GemmRefPrecision::BF16:
        metrics.weight_bytes = n * k * 2ULL;
        metrics.scale_bytes = 0ULL;
        metrics.activation_bytes = m * k * 2ULL;
        ceiling_tflops = roofline.bf16_tflops;
        break;
    case GemmRefPrecision::FP8:
        metrics.weight_bytes = n * k;
        metrics.scale_bytes = 2ULL * sizeof(float);
        metrics.activation_bytes = m * k;
        ceiling_tflops = roofline.fp8_tflops;
        break;
    case GemmRefPrecision::MXFP8:
        metrics.weight_bytes = n * k;
        metrics.scale_bytes = (n + m) * ceil_div_u64(k, 32ULL);
        metrics.activation_bytes = m * k;
        ceiling_tflops = roofline.fp8_tflops;
        break;
    case GemmRefPrecision::NVFP4:
        metrics.weight_bytes = ceil_div_u64(n * k, 2ULL);
        metrics.scale_bytes = (n + m) * ceil_div_u64(k, 16ULL);
        metrics.activation_bytes = ceil_div_u64(m * k, 2ULL);
        ceiling_tflops = roofline.nvfp4_tflops;
        break;
    }

    finalize_gemm_metrics(metrics, n, k, m, p50_ms, ceiling_tflops, roofline);
    return metrics;
}

std::vector<GemmShape> extract_int4_gemm_shapes(const WarpTensorIndex& index) {
    return extract_unique_2d_shapes(index, [](const WarpTensorDesc& tensor) {
        return tensor.section == "dense" && tensor.codec == WarpCodec::INT4_SYM_G32;
    });
}

std::optional<GemmShape> extract_lm_head_shape(const WarpTensorIndex& index) {
    std::optional<GemmShape> embed_tokens;
    std::optional<GemmShape> first_embedding;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.shape.size() != 2U || tensor.shape[0] == 0ULL || tensor.shape[1] == 0ULL) {
            continue;
        }
        const bool in_embeddings = (tensor.section == "embeddings");
        if (tensor.section != "dense" && !in_embeddings) {
            continue;
        }
        if (tensor.name.find("lm_head") != std::string::npos) {
            return GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]};
        }
        if (!in_embeddings) {
            continue;
        }
        if (!embed_tokens.has_value() && tensor.name.find("embed_tokens") != std::string::npos) {
            embed_tokens = GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]};
        }
        if (!first_embedding.has_value()) {
            first_embedding = GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]};
        }
    }
    return embed_tokens.has_value() ? embed_tokens : first_embedding;
}

GemmRefMetrics compute_int4_gemm_metrics(uint64_t n, uint64_t k, uint64_t m, bool w4a8_regime,
                                         double p50_ms, const ProberRoofline& roofline) noexcept {
    GemmRefMetrics metrics{};
    metrics.weight_bytes = int4_sym_g32_codes_bytes(n, k);
    metrics.scale_bytes = int4_sym_g32_scales_bytes(n, k);
    metrics.activation_bytes = m * k * 2ULL;
    const double ceiling_tflops = w4a8_regime ? roofline.int8_tops : roofline.bf16_tflops;
    finalize_gemm_metrics(metrics, n, k, m, p50_ms, ceiling_tflops, roofline);
    return metrics;
}

std::vector<GemmShape> extract_nvfp4_gemm_shapes(const WarpTensorIndex& index) {
    return extract_unique_2d_shapes(index, [](const WarpTensorDesc& tensor) {
        return tensor.section == "dense" && tensor.codec == WarpCodec::NVFP4_PLANES;
    });
}

std::vector<GemmShape> extract_fp8_gemm_shapes(const WarpTensorIndex& index) {
    return extract_unique_2d_shapes(index, [](const WarpTensorDesc& tensor) {
        return tensor.section == "dense" && tensor.codec == WarpCodec::FP8;
    });
}

std::optional<GemmShape> extract_readout_shape(const WarpTensorIndex& index) {
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section == "readout" && tensor.shape.size() == 2U && tensor.shape[0] != 0ULL &&
            tensor.shape[1] != 0ULL) {
            return GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]};
        }
    }
    return std::nullopt;
}

GemmRefMetrics compute_sm120a_nvfp4_metrics(uint64_t n, uint64_t k, uint64_t m, bool w4a16_regime,
                                            double p50_ms,
                                            const ProberRoofline& roofline) noexcept {
    GemmRefMetrics metrics{};
    metrics.weight_bytes = ceil_div_u64(n * k, 2ULL);
    metrics.scale_bytes = n * ceil_div_u64(k, kWarpNvfp4GroupSize);
    metrics.activation_bytes = m * k * 2ULL;
    const double ceiling_tflops = w4a16_regime ? roofline.bf16_tflops : roofline.nvfp4_tflops;
    finalize_gemm_metrics(metrics, n, k, m, p50_ms, ceiling_tflops, roofline);
    return metrics;
}

GemmRefMetrics compute_sm120a_fp8_metrics(uint64_t n, uint64_t k, uint64_t m, bool w8a16_regime,
                                          double p50_ms, const ProberRoofline& roofline) noexcept {
    GemmRefMetrics metrics{};
    metrics.weight_bytes = n * k;
    metrics.scale_bytes = sizeof(float);
    metrics.activation_bytes = m * k * 2ULL;
    const double ceiling_tflops = w8a16_regime ? roofline.bf16_tflops : roofline.fp8_tflops;
    finalize_gemm_metrics(metrics, n, k, m, p50_ms, ceiling_tflops, roofline);
    return metrics;
}

StringMap<double> load_gemm_ref_p50_map(const std::string& reference_path) {
    std::ifstream input(reference_path, std::ios::binary);
    if (!input) {
        throw BenchError(std::format("failed to open reference file '{}'", reference_path));
    }
    const nlohmann::json parsed = nlohmann::json::parse(input, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        throw BenchError(
            std::format("failed to parse JSON object from reference file '{}'", reference_path));
    }
    if (const auto ver_it = parsed.find("schema_version");
        ver_it == parsed.end() || !ver_it->is_number_integer() ||
        ver_it->get<int64_t>() != static_cast<int64_t>(kBenchSchemaVersion)) {
        throw BenchError("reference JSON requires integer schema_version == 1");
    }
    const auto cases_it = parsed.find("cases");
    if (cases_it == parsed.end() || !cases_it->is_array()) {
        throw BenchError("reference JSON requires a 'cases' array");
    }

    StringMap<double> result;
    result.reserve(cases_it->size());
    for (const auto& entry : *cases_it) {
        if (!entry.is_object()) {
            throw BenchError("reference JSON 'cases' entries must be objects");
        }
        const auto id_it = entry.find("id");
        const auto p50_it = entry.find("p50");
        if (id_it == entry.end() || !id_it->is_string()) {
            throw BenchError("reference JSON case missing string 'id'");
        }
        const std::string id = id_it->get<std::string>();
        if (id.empty()) {
            throw BenchError("reference JSON case 'id' must not be empty");
        }
        if (p50_it == entry.end() || !p50_it->is_number()) {
            throw BenchError(std::format("reference JSON case '{}' missing numeric 'p50'", id));
        }
        const double p50 = p50_it->get<double>();
        if (!std::isfinite(p50) || p50 <= 0.0) {
            throw BenchError(
                std::format("reference JSON case '{}' requires finite positive 'p50'", id));
        }
        if (!result.try_emplace(id, p50).second) {
            throw BenchError(std::format("reference JSON contains duplicate case id '{}'", id));
        }
    }
    return result;
}

double compute_decode_ceiling_tok_s(double gddr7_bw_gbs, uint64_t bytes_per_token) noexcept {
    if (!std::isfinite(gddr7_bw_gbs) || gddr7_bw_gbs <= 0.0 || bytes_per_token == 0ULL) {
        return 0.0;
    }
    return (gddr7_bw_gbs * 1e9) / static_cast<double>(bytes_per_token);
}

double compute_l2_decode_mbu_pct(double tok_s_total, double gddr7_bw_gbs,
                                 uint64_t active_weight_bytes, uint64_t active_kv_bytes_per_seq,
                                 int batch_size) noexcept {
    if (!std::isfinite(tok_s_total) || tok_s_total <= 0.0 || !std::isfinite(gddr7_bw_gbs) ||
        gddr7_bw_gbs <= 0.0 || batch_size <= 0 ||
        (active_weight_bytes == 0ULL && active_kv_bytes_per_seq == 0ULL)) {
        return 0.0;
    }
    const auto b = static_cast<double>(batch_size);
    const double step_bytes = static_cast<double>(active_weight_bytes) +
                              (b * static_cast<double>(active_kv_bytes_per_seq));
    const double steps_per_sec = tok_s_total / b;
    const double achieved_bw_gbs = (steps_per_sec * step_bytes) / 1e9;
    return (achieved_bw_gbs / gddr7_bw_gbs) * 100.0;
}

double compute_l2_classify_mbu_pct(double latency_p50_ms, double gddr7_bw_gbs,
                                   uint64_t active_weight_bytes) noexcept {
    if (!std::isfinite(latency_p50_ms) || latency_p50_ms <= 0.0 || !std::isfinite(gddr7_bw_gbs) ||
        gddr7_bw_gbs <= 0.0 || active_weight_bytes == 0ULL) {
        return 0.0;
    }
    const double achieved_bw_gbs =
        static_cast<double>(active_weight_bytes) / (latency_p50_ms * 1e6);
    return (achieved_bw_gbs / gddr7_bw_gbs) * 100.0;
}

double compute_pplx_short_classify_sla_ms(uint32_t tier, double gddr7_bw_gbs,
                                          bool is_m32) noexcept {
    if (tier >= static_cast<uint32_t>(WARP_TIER_32G)) {
        return 3.0;
    }
    if (std::isfinite(gddr7_bw_gbs) && gddr7_bw_gbs >= 600.0) {
        return 9.0;
    }
    // 16 GB 36-SM RTX 5060 Ti (~423 GB/s GDDR7): 2.586 GB active weights -> 6.11 ms pure BW floor
    // plus ~3.5 ms GDN/FA2/norms overhead (M=32 ~9.17 ms p95; real M=82 noul ~10.84 ms p95).
    return is_m32 ? 10.0 : 12.0;
}

bool is_embeddinggemma2_model_id(std::string_view model_id) noexcept {
    return model_id == "embeddinggemma-2" || model_id == "embeddinggemma-2:latest";
}

namespace {

Result<std::vector<std::string>>
parse_csv_case_filter(std::string_view csv, std::span<const std::string_view> valid_cases,
                      std::string_view allowed_desc) {
    std::vector<std::string> selected;
    if (csv.empty()) {
        return Result<std::vector<std::string>>::success(std::move(selected));
    }

    std::vector<uint8_t> seen(valid_cases.size(), 0U);
    size_t pos = 0U;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string_view token =
            (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (token.empty()) {
            return Result<std::vector<std::string>>::failure(
                "--cases must not contain empty entries");
        }
        const auto it = std::ranges::find(valid_cases, token);
        if (it == valid_cases.end()) {
            return Result<std::vector<std::string>>::failure(std::format(
                "unsupported --cases entry '{}' (expected subset of: {})", token, allowed_desc));
        }
        seen[static_cast<size_t>(it - valid_cases.begin())] = 1U;
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }

    for (size_t i = 0U; i < valid_cases.size(); ++i) {
        if (seen[i] != 0U) {
            selected.emplace_back(valid_cases[i]);
        }
    }
    return Result<std::vector<std::string>>::success(std::move(selected));
}

} // namespace

Result<std::vector<std::string>> parse_l1_embgemma2_case_filter(std::string_view csv) {
    constexpr std::string_view kAllowed =
        "vit_embed2_vram_1img, vit_embed2_enc_region_1img, conformer_audio_vram_1s, "
        "conformer_audio_vram_10s, conformer_audio_vram_30s, conformer_audio_enc_region_30s, "
        "conformer_attn_12x24_30s, attn_nonpaged_swa512_hd256_b1_s512, "
        "attn_nonpaged_splitd_hd512_b1_s512";
    return parse_csv_case_filter(csv, kL1Embgemma2ValidCases, kAllowed);
}

Result<std::vector<std::string>> parse_l1_qwen4_prims_case_filter(std::string_view csv) {
    constexpr std::string_view kAllowed =
        "qsa_nvfp4_{4k,32k,128k,1m}, qsa_nvfp4_nt8_{4k,128k}, qsa_int8_{4k,32k,128k,1m}, "
        "qsa_int8_nt8_{4k,128k}, hc_combine_mix_t{1,8,512,4096}, ple_iouring_{nt1,nt8,m512}, "
        "ple_aspm_30ms, ple_overlap_{nt1,nt8}";
    return parse_csv_case_filter(csv, kL1Qwen4PrimsValidCases, kAllowed);
}

Result<std::vector<std::string>> parse_l1_qwen_vit_case_filter(std::string_view csv) {
    constexpr std::string_view kAllowed =
        "baseline, coexist, qwen_patch_rows_65536, "
        "qwen_vit_{vram,enc_region,coexist}_{256,4096,16384,65536}";
    return parse_csv_case_filter(csv, kL1QwenViTValidCases, kAllowed);
}

Result<std::vector<std::string>> parse_l1_dflash2_case_filter(std::string_view csv) {
    constexpr std::string_view kAllowed =
        "dflash2_pack_tap_b1, dflash2_dyn_conv2_b1, dflash2_ring_attn_b1_ctx256, "
        "dflash2_ring_attn_b1_ctx2048, dflash2_head_topk_b1, dflash2_candidate_path_b1, "
        "dflash2_commit_draft_graph_b1_ctx256, dflash2_commit_draft_graph_b1_ctx2048, "
        "dflash2_commit_draft_graph_b2_ctx256";
    return parse_csv_case_filter(csv, kL1Dflash2ValidCases, kAllowed);
}

Result<std::vector<std::string>> parse_l2_case_filter(std::string_view csv,
                                                      std::string_view model_id) {
    std::span<const std::string_view> valid_cases;
    std::string_view allowed_desc;
    if (model_id == "gemma4:12b-it-qat") {
        valid_cases = kL2GemmaValidCases;
        allowed_desc = "pp512, pp4096, pp32768, pp4096_cached, tg128_b1, tg128_b2, tg128_b4, "
                       "tg512_b1, tg512_b2, tg512_b4, tg128_b1_llg_json, tg128_b1_llg_tools, "
                       "hot_reconfig, pp_image, pp_audio_30s, pp_trimodal, tg256_b1_prose_off, "
                       "tg256_b1_prose_mtp, tg256_b1_code_off, tg256_b1_code_mtp, "
                       "tg128_b1_llg_json_mtp";
    } else if (model_id == "gemma4:26b-a4b-it-qat") {
        valid_cases = kL2Gemma26bValidCases;
        allowed_desc = "pp512, pp4096, pp32768, pp4096_cached, tg128_b1, tg128_b2, "
                       "tg256_b1_prose_off, tg256_b1_prose_mtp, tg256_b1_code_off, "
                       "tg256_b1_code_mtp, tg256_b2_code_mtp, tg128_b1_llg_json_off, "
                       "tg128_b1_llg_json_mtp";
    } else if (model_id == "pplx-decider:4b") {
        valid_cases = kL2PplxValidCases;
        allowed_desc = "classify_short_m32, classify_short_noul, classify_choice_4, "
                       "classify_opts_255, classify_multi_sep, classify_multi_iso, "
                       "classify_ctx_4096, ram_parking, coexist_12b_pplx";
    } else if (is_embeddinggemma2_model_id(model_id)) {
        valid_cases = kL2Embgemma2ValidCases;
        allowed_desc = "embed_text_b1_s32, embed_text_b1_s128, embed_text_b1_s512, "
                       "embed_text_b8_s64, embed_text_b32_s64, embed_text_b64_s64, "
                       "embed_image_1img, embed_audio_1s, embed_audio_10s, embed_audio_30s, "
                       "embed_trimodal_e2e, coexist_p0_ultra_b1_s32";
    } else if (model_id == "qwen4:35b-a3b") {
        valid_cases = kL2Qwen4ValidCases;
        allowed_desc = "pp4096, pp4096_cached, tg128_b1_prose, tg512_b1, tg512_b2, tg512_b4, "
                       "tg512_b1_nvfp4, ctx_32k_tg128, vision_4096_ttft, vision_65536_ttft, "
                       "tg256_b1_code_suffix, tg256_b1_prose_dflash2, tg256_b1_code_dflash2, "
                       "tg256_b2_code_dflash2, tg256_b1_llg_dflash2";
    } else {
        return Result<std::vector<std::string>>::failure(
            std::format("unsupported --model '{}' for --level l2 (expected 'gemma4:12b-it-qat', "
                        "'gemma4:26b-a4b-it-qat', 'pplx-decider:4b', 'qwen4:35b-a3b', "
                        "'embeddinggemma-2', or 'embeddinggemma-2:latest')",
                        model_id));
    }

    return parse_csv_case_filter(csv, valid_cases, allowed_desc);
}

std::optional<warp_speculative_mode_t>
parse_bench_speculative_mode(std::string_view text) noexcept {
    if (text == "auto") {
        return WARP_SPECULATIVE_AUTO;
    }
    if (text == "enabled") {
        return WARP_SPECULATIVE_ENABLED;
    }
    if (text == "suffix_only" || text == "suffix-only") {
        return WARP_SPECULATIVE_SUFFIX_ONLY;
    }
    if (text == "disabled") {
        return WARP_SPECULATIVE_DISABLED;
    }
    return std::nullopt;
}

std::optional<warp_kv_codec_t> parse_bench_kv_codec(std::string_view text) noexcept {
    if (text == "auto") {
        return WARP_KV_CODEC_AUTO;
    }
    if (text == "bf16") {
        return WARP_KV_CODEC_BF16;
    }
    if (text == "int8") {
        return WARP_KV_CODEC_INT8;
    }
    if (text == "nvfp4_fwht256" || text == "nvfp4-fwht256") {
        return WARP_KV_CODEC_NVFP4_FWHT256;
    }
    return std::nullopt;
}

std::optional<warp_ple_placement_t> parse_bench_ple_placement(std::string_view text) noexcept {
    if (text == "auto") {
        return WARP_PLE_PLACEMENT_AUTO;
    }
    if (text == "nvme_iouring" || text == "nvme-iouring") {
        return WARP_PLE_PLACEMENT_NVME_IOURING;
    }
    if (text == "host_ram" || text == "host-ram") {
        return WARP_PLE_PLACEMENT_HOST_RAM;
    }
    return std::nullopt;
}

std::optional<uint64_t> parse_bench_byte_size(std::string_view text) noexcept {
    return parse_byte_size_iec(text);
}

std::string_view bench_cli_usage() noexcept {
    return "Usage:\n"
           "  warp-bench --self-test [--device <id>] [--output <path>] [--warmup <N>] [--iters "
           "<N>]\n"
           "  warp-bench --level l1 --suite io --file <path.warp> [--device <id>] [--io-mib <N>]\n"
           "             [--threads <T>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite prober [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite gemm_ref --file <path.warp> [--device <id>]\n"
           "             [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite gemm_int4 --file <path.warp> [--reference "
           "<path.json>]\n"
           "             [--device <id>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite gemm_sm120a --file <path.warp> [--reference "
           "<path.json>]\n"
           "             [--device <id>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite vmm [--device <id>] [--output <path>] [--warmup <N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite attn [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite gdn [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite moe_gpu [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite moe_cpu [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite vision --file <path.warp> [--device <id>]\n"
           "             [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite unified_embedder --file <path.warp> [--device <id>]\n"
           "             [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite embgemma2_encoders --file <path.warp> [--device <id>]\n"
           "             [--cases <csv>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite qwen4_prims [--file <path.warp>] [--device <id>]\n"
           "             [--cases <csv>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite qwen_vit --file <path.warp> [--embed-file "
           "<path.warp>]\n"
           "             [--cases <csv>] [--device <id>] [--output <path>] [--warmup <N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite dflash2 --file <path.warp> [--device <id>]\n"
           "             [--case <csv>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l2 --model <id> --file <path.warp> [--coexist-file <path.warp>]\n"
           "             [--device <id>] [--tied-bf16-lm-head] [--speculative <mode>]\n"
           "             [--kv-codec <mode>] [--ple-placement <mode>] [--moe-vram-budget <bytes>]\n"
           "             [--cases <csv>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "\n"
           "Options:\n"
           "  --self-test             Run trivial CUDA self-test benchmark and emit "
           "bench_result.v1.json\n"
           "  --level <level>         Benchmark level (supported: l1, l2)\n"
           "  --suite <suite>         Benchmark suite (l1: io, prober, gemm_ref, gemm_int4, "
           "gemm_sm120a, vmm, attn, gdn, moe_gpu, moe_cpu, vision, unified_embedder, "
           "embgemma2_encoders, qwen4_prims, qwen_vit, dflash2; l2: engine)\n"
           "  --model <id>            Model identifier for L2 (supported: gemma4:12b-it-qat, "
           "gemma4:26b-a4b-it-qat, pplx-decider:4b, qwen4:35b-a3b, embeddinggemma-2, "
           "embeddinggemma-2:latest)\n"
           "  --file <path>           Input .warp file path (required for l1 "
           "io/gemm_ref/gemm_int4/gemm_sm120a/vision/unified_embedder/embgemma2_encoders/"
           "qwen_vit/dflash2 and l2)\n"
           "  --embed-file <path>     Optional embeddinggemma-2 .warp file for L1 qwen_vit "
           "P0-Ultra "
           "coexistence\n"
           "  --coexist-file <path>   Optional secondary chat .warp file for L2 pplx-decider:4b "
           "or embeddinggemma-2 coexistence\n"
           "  --reference <path>      Optional l1_gemm_ref_<model>.json path for "
           "gemm_int4/gemm_sm120a speedup ratios\n"
           "  --device <id>           CUDA device index (default: 0)\n"
           "  --io-mib <N>            Slice size in MiB for L1 io suite (default: 512; 0 = full "
           "dense + embeddings)\n"
           "  --threads <T>           I/O worker threads for L1 io suite (default: 0 = auto)\n"
           "  --tied-bf16-lm-head     Force tied BF16 lm_head in L2 (disables MXFP8 lm_head)\n"
           "  --speculative <mode>    Speculative mode for L2 (auto | enabled | suffix_only | "
           "disabled)\n"
           "  --kv-codec <mode>       KV cache codec for L2 (auto | bf16 | int8 | nvfp4_fwht256)\n"
           "  --ple-placement <mode>  PLE Engram placement for L2 (auto | nvme_iouring | "
           "host_ram)\n"
           "  --moe-vram-budget <B>   Elastic MoE VRAM cap for L2 in bytes or KiB/MiB/GiB (0 = "
           "auto)\n"
           "  --cases <csv>           Optional workload filter (aliases: --case, --case-filter; "
           "l1 embgemma2_encoders: vit_embed2_vram_1img..attn_nonpaged_splitd_hd512_b1_s512; "
           "l1 qwen4_prims: qsa_nvfp4_4k..ple_overlap_nt8; "
           "l1 qwen_vit: baseline|coexist|qwen_patch_rows_65536|"
           "qwen_vit_{vram,enc_region,coexist}_{256,4096,16384,65536}; "
           "l1 dflash2: dflash2_pack_tap_b1..dflash2_commit_draft_graph_b2_ctx256; "
           "gemma4:12b: pp512..hot_reconfig,pp_image..pp_trimodal,"
           "tg256_b1_prose_off..tg128_b1_llg_json_mtp; "
           "gemma4:26b: pp512..tg128_b1_llg_json_mtp; "
           "pplx-decider:4b: classify_short_m32..coexist_12b_pplx; "
           "qwen4:35b-a3b: pp4096..vision_65536_ttft,tg256_b1_code_suffix,"
           "tg256_b1_prose_dflash2..tg256_b1_llg_dflash2; "
           "embeddinggemma-2: embed_text_b1_s32..coexist_p0_ultra_b1_s32)\n"
           "  --output <path>         Write JSON output to file instead of stdout\n"
           "  --warmup <N>            Warmup iterations (default: 10 for l1, 2 for l2; minimum: "
           "1)\n"
           "  --iters <N>             Measured iterations (default: 50 for l1 / min 30; default: 5 "
           "for l2 / min 5)\n"
           "  --help                  Show this help message\n";
}

BenchCliParseResult parse_bench_cli_args(std::span<const std::string_view> args) {
    BenchCliParseResult result;
    ParsedFlagUsage usage;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (arg == "--self-test") {
            result.options.self_test = true;
            continue;
        }
        if (arg == "--tied-bf16-lm-head") {
            result.options.l2_policy.tied_bf16_lm_head = true;
            usage.saw_l2_knob = true;
            continue;
        }
        if (!parse_value_flag(arg, args, index, result, usage)) {
            return result;
        }
    }

    if (result.options.level == "l2") {
        if (result.options.suite.empty()) {
            result.options.suite = "engine";
        }
        if (!usage.saw_warmup) {
            result.options.warmup = kDefaultL2Warmup;
        }
        if (!usage.saw_iters) {
            result.options.iters = kDefaultL2Iters;
        }
    }

    result.error = validate_mode_options(result.options, usage);
    if (!result.error.empty()) {
        return result;
    }
    result.error = validate_numeric_options(result.options);
    return result;
}

} // namespace warp
