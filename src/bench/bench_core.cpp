#include "bench.hpp"
#include "git_sha.hpp"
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

        cases_json.push_back(nlohmann::json{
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
        });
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

struct StringFlagSpec {
    std::string_view name;
    std::string BenchCliOptions::* target = nullptr;
    std::string_view error_msg;
};

struct IntFlagSpec {
    std::string_view name;
    int BenchCliOptions::* target = nullptr;
    std::string_view error_msg;
};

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
        .name = "--file",
        .target = &BenchCliOptions::file_path,
        .error_msg = "--file requires a non-empty file path",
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
    },
    {
        .name = "--threads",
        .target = &BenchCliOptions::threads,
        .error_msg = "--threads requires an integer value",
    },
    {
        .name = "--warmup",
        .target = &BenchCliOptions::warmup,
        .error_msg = "--warmup requires an integer value",
    },
    {
        .name = "--iters",
        .target = &BenchCliOptions::iters,
        .error_msg = "--iters requires an integer value",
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

struct ParsedFlagUsage {
    bool saw_io_mib = false;
    bool saw_threads = false;
};

bool parse_value_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                      BenchCliParseResult& result, ParsedFlagUsage& usage) {
    if (const auto* const it = std::ranges::find(kStringFlags, arg, &StringFlagSpec::name);
        it != kStringFlags.end()) {
        if (!consume_non_empty_string(args, index, it->error_msg, result.options.*it->target,
                                      result.error)) {
            return false;
        }
        if (arg == "--level" && result.options.level == "L1") {
            result.options.level = "l1";
        }
        return true;
    }
    if (const auto* const it = std::ranges::find(kIntFlags, arg, &IntFlagSpec::name);
        it != kIntFlags.end()) {
        if (!consume_int_value(args, index, it->error_msg, result.options.*it->target,
                               result.error)) {
            return false;
        }
        if (arg == "--io-mib") {
            usage.saw_io_mib = true;
        } else if (arg == "--threads") {
            usage.saw_threads = true;
        }
        return true;
    }
    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
}

std::string validate_l1_suite(const BenchCliOptions& options) {
    if (options.suite == "io" || options.suite == "gemm_ref" || options.suite == "gemm_int4") {
        if (options.file_path.empty()) {
            return std::format("--file <path.warp> is required for --level l1 --suite {}",
                               options.suite);
        }
        return {};
    }
    if (options.suite == "prober" || options.suite == "vmm" || options.suite == "attn") {
        if (!options.file_path.empty()) {
            return std::format("--file is not accepted for --level l1 --suite {}", options.suite);
        }
        return {};
    }
    return std::format("unsupported --suite '{}' for level 'l1' (expected 'io', 'prober', "
                       "'gemm_ref', 'gemm_int4', 'vmm', or 'attn')",
                       options.suite);
}

std::string validate_mode_options(const BenchCliOptions& options, const ParsedFlagUsage& usage) {
    const bool has_suite_flags = !options.level.empty() || !options.suite.empty() ||
                                 !options.file_path.empty() || !options.reference_path.empty();
    if (options.self_test) {
        if (has_suite_flags || usage.saw_io_mib || usage.saw_threads) {
            return "--self-test cannot be combined with --level, --suite, --file, --reference, "
                   "--io-mib, or --threads";
        }
        return {};
    }
    if (!has_suite_flags) {
        return "missing mode flag; pass --self-test or --level l1 --suite "
               "<io|prober|gemm_ref|gemm_int4|vmm|attn> (see --help)";
    }
    if (options.level.empty() || options.suite.empty()) {
        return "--level and --suite must both be specified";
    }
    if (options.level != "l1") {
        return std::format("unsupported --level '{}' (expected 'l1')", options.level);
    }
    if (std::string err = validate_l1_suite(options); !err.empty()) {
        return err;
    }
    if (options.suite != "io" && (usage.saw_io_mib || usage.saw_threads)) {
        return "--io-mib and --threads are only accepted for --level l1 --suite io";
    }
    if (options.suite != "gemm_int4" && !options.reference_path.empty()) {
        return "--reference is only accepted for --level l1 --suite gemm_int4";
    }
    return {};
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
    if (options.iters < kMinL1Iters) {
        return std::format("--iters must be >= {}", kMinL1Iters);
    }
    return {};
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
    std::vector<GemmShape> shapes;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if ((tensor.section != "dense" && tensor.section != "embeddings") ||
            tensor.shape.size() != 2U || tensor.shape[0] == 0ULL || tensor.shape[1] == 0ULL) {
            continue;
        }
        shapes.push_back(GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]});
    }
    std::ranges::sort(shapes);
    const auto dupes = std::ranges::unique(shapes);
    shapes.erase(dupes.begin(), dupes.end());
    return shapes;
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
    return metrics;
}

std::vector<GemmShape> extract_int4_gemm_shapes(const WarpTensorIndex& index) {
    std::vector<GemmShape> shapes;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section != "dense" || tensor.codec != WarpCodec::INT4_SYM_G32 ||
            tensor.shape.size() != 2U || tensor.shape[0] == 0ULL || tensor.shape[1] == 0ULL) {
            continue;
        }
        shapes.push_back(GemmShape{.n = tensor.shape[0], .k = tensor.shape[1]});
    }
    std::ranges::sort(shapes);
    const auto dupes = std::ranges::unique(shapes);
    shapes.erase(dupes.begin(), dupes.end());
    return shapes;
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
    metrics.output_bytes = m * n * 2ULL;
    metrics.total_bytes = metrics.weight_bytes + metrics.scale_bytes + metrics.activation_bytes +
                          metrics.output_bytes;
    metrics.flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);

    if (std::isfinite(p50_ms) && p50_ms > 0.0) {
        if (roofline.gddr7_bw_gbs > 0.0) {
            const double achieved_gbs = static_cast<double>(metrics.total_bytes) / (p50_ms * 1e6);
            metrics.mbu_pct = (achieved_gbs / roofline.gddr7_bw_gbs) * 100.0;
        }
        const double ceiling_tflops = w4a8_regime ? roofline.int8_tops : roofline.bf16_tflops;
        if (ceiling_tflops > 0.0) {
            const double achieved_tflops = metrics.flops / (p50_ms * 1e9);
            metrics.mfu_pct = (achieved_tflops / ceiling_tflops) * 100.0;
        }
    }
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
           "  warp-bench --level l1 --suite vmm [--device <id>] [--output <path>] [--warmup <N>]\n"
           "             [--iters <N>]\n"
           "  warp-bench --level l1 --suite attn [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "\n"
           "Options:\n"
           "  --self-test         Run trivial CUDA self-test benchmark and emit "
           "bench_result.v1.json\n"
           "  --level <level>     Benchmark level (supported: l1)\n"
           "  --suite <suite>     Benchmark suite (supported for l1: io, prober, gemm_ref, "
           "gemm_int4, vmm, attn)\n"
           "  --file <path>       Input .warp file path (required for l1 suites: io, gemm_ref, "
           "gemm_int4)\n"
           "  --reference <path>  Optional l1_gemm_ref.json path for gemm_int4 speedup ratios\n"
           "  --device <id>       CUDA device index (default: 0)\n"
           "  --io-mib <N>        Slice size in MiB for L1 io suite (default: 512; 0 = full "
           "dense + embeddings)\n"
           "  --threads <T>       I/O worker threads for L1 io suite (default: 0 = auto)\n"
           "  --output <path>     Write JSON output to file instead of stdout\n"
           "  --warmup <N>        Warmup iterations (default: 10, minimum: 1)\n"
           "  --iters <N>         Measured iterations (default: 50, minimum: 30)\n"
           "  --help              Show this help message\n";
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
        if (!parse_value_flag(arg, args, index, result, usage)) {
            return result;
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
