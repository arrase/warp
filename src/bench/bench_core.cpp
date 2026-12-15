#include "git_sha.hpp"
#include "warpinfer/bench.hpp"
#include "warpinfer/cpu_isa.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace warpinfer {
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
    nlohmann::json cases_json = nlohmann::json::array();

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
        {"cases", std::move(cases_json)},
    };

    return root.dump(2);
}

std::string_view build_git_sha() noexcept {
    return WARPINFER_GIT_SHA;
}

std::string_view build_type_name() noexcept {
    return WARPINFER_BUILD_TYPE;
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

bool parse_value_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                      BenchCliParseResult& result) {
    if (arg == "--level") {
        if (index >= args.size() || args[index].empty()) {
            result.error = "--level requires a non-empty value";
            return false;
        }
        result.options.level = (args[index] == "L1") ? "l1" : std::string(args[index]);
        ++index;
        return true;
    }
    if (arg == "--suite") {
        if (index >= args.size() || args[index].empty()) {
            result.error = "--suite requires a non-empty value";
            return false;
        }
        result.options.suite = std::string(args[index]);
        ++index;
        return true;
    }
    if (arg == "--file") {
        if (index >= args.size() || args[index].empty()) {
            result.error = "--file requires a non-empty file path";
            return false;
        }
        result.options.file_path = std::string(args[index]);
        ++index;
        return true;
    }
    if (arg == "--device") {
        if (index >= args.size() || !parse_cli_int(args[index], result.options.device_index)) {
            result.error = "--device requires an integer value";
            return false;
        }
        ++index;
        return true;
    }
    if (arg == "--io-mib") {
        if (index >= args.size() || !parse_cli_int(args[index], result.options.io_mib)) {
            result.error = "--io-mib requires an integer value";
            return false;
        }
        ++index;
        return true;
    }
    if (arg == "--threads") {
        if (index >= args.size() || !parse_cli_int(args[index], result.options.threads)) {
            result.error = "--threads requires an integer value";
            return false;
        }
        ++index;
        return true;
    }
    if (arg == "--output") {
        if (index >= args.size() || args[index].empty()) {
            result.error = "--output requires a non-empty file path";
            return false;
        }
        result.options.output_path = std::string(args[index]);
        ++index;
        return true;
    }
    if (arg == "--warmup") {
        if (index >= args.size() || !parse_cli_int(args[index], result.options.warmup)) {
            result.error = "--warmup requires an integer value";
            return false;
        }
        ++index;
        return true;
    }
    if (arg == "--iters") {
        if (index >= args.size() || !parse_cli_int(args[index], result.options.iters)) {
            result.error = "--iters requires an integer value";
            return false;
        }
        ++index;
        return true;
    }
    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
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

std::string_view bench_cli_usage() noexcept {
    return "Usage:\n"
           "  warp-bench --self-test [--device <id>] [--output <path>] [--warmup <N>] [--iters "
           "<N>]\n"
           "  warp-bench --level l1 --suite io --file <path.warp> [--device <id>] [--io-mib <N>]\n"
           "             [--threads <T>] [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite prober [--device <id>] [--output <path>] [--warmup "
           "<N>]\n"
           "             [--iters <N>]\n"
           "\n"
           "Options:\n"
           "  --self-test        Run trivial CUDA self-test benchmark and emit "
           "bench_result.v1.json\n"
           "  --level <level>    Benchmark level (supported: l1)\n"
           "  --suite <suite>    Benchmark suite (supported for l1: io, prober)\n"
           "  --file <path>      Input .warp file path (required for --level l1 --suite io)\n"
           "  --device <id>      CUDA device index (default: 0)\n"
           "  --io-mib <N>       Slice size in MiB for L1 io suite (default: 512; 0 = full "
           "dense + embeddings)\n"
           "  --threads <T>      I/O worker threads for L1 io suite (default: 0 = auto)\n"
           "  --output <path>    Write JSON output to file instead of stdout\n"
           "  --warmup <N>       Warmup iterations (default: 10, minimum: 1)\n"
           "  --iters <N>        Measured iterations (default: 50, minimum: 30)\n"
           "  --help             Show this help message\n";
}

BenchCliParseResult parse_bench_cli_args(std::span<const std::string_view> args) {
    BenchCliParseResult result;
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
        if (!parse_value_flag(arg, args, index, result)) {
            return result;
        }
    }

    const bool has_suite_flags = !result.options.level.empty() || !result.options.suite.empty() ||
                                 !result.options.file_path.empty();
    if (result.options.self_test && has_suite_flags) {
        result.error = "--self-test cannot be combined with --level, --suite, or --file";
        return result;
    }
    if (!result.options.self_test && !has_suite_flags) {
        result.error =
            "missing mode flag; pass --self-test or --level l1 --suite <io|prober> (see --help)";
        return result;
    }
    if (!result.options.self_test) {
        if (result.options.level.empty() || result.options.suite.empty()) {
            result.error = "--level and --suite must both be specified";
            return result;
        }
        if (result.options.level != "l1") {
            result.error =
                std::format("unsupported --level '{}' (expected 'l1')", result.options.level);
            return result;
        }
        if (result.options.suite == "io") {
            if (result.options.file_path.empty()) {
                result.error = "--file <path.warp> is required for --level l1 --suite io";
                return result;
            }
        } else if (result.options.suite == "prober") {
            if (!result.options.file_path.empty()) {
                result.error = "--file is not accepted for --level l1 --suite prober";
                return result;
            }
        } else {
            result.error =
                std::format("unsupported --suite '{}' for level 'l1' (expected 'io' or 'prober')",
                            result.options.suite);
            return result;
        }
    }
    if (result.options.device_index < 0) {
        result.error = "--device must be >= 0";
        return result;
    }
    if (result.options.io_mib < 0) {
        result.error = "--io-mib must be >= 0";
        return result;
    }
    if (result.options.threads < 0) {
        result.error = "--threads must be >= 0";
        return result;
    }
    if (result.options.warmup < kMinWarmupIters) {
        result.error = std::format("--warmup must be >= {}", kMinWarmupIters);
        return result;
    }
    if (result.options.iters < kMinL1Iters) {
        result.error = std::format("--iters must be >= {}", kMinL1Iters);
        return result;
    }
    return result;
}

} // namespace warpinfer
