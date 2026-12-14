#include "git_sha.hpp"
#include "warpinfer/bench.hpp"
#include "warpinfer/cpu_isa.hpp"

#include <dlfcn.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace warpinfer {

// Exact ABI layout of nvmlMemory_t from CUDA 13.1 nvml.h.
struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

// Exact ABI layout of nvmlProcessInfo_v2_t from CUDA 13.1 nvml.h.
struct NvmlProcessInfoV2 {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

namespace {

constexpr int kNvmlSuccess = 0;
constexpr int kNvmlErrorInsufficientSize = 7;
constexpr int kNvmlClockSm = 1;
constexpr int kNvmlClockMem = 2;
constexpr int kNvmlTemperatureGpu = 0;
constexpr unsigned int kNvmlDriverVersionBufSize = 80;
constexpr double kBytesPerMib = 1024.0 * 1024.0;

template <typename Fn> bool load_symbol(DlHandle* handle, const char* name, Fn& out) noexcept {
    const auto* sym = ::dlsym(handle, name);
    if (sym == nullptr) {
        out = nullptr;
        return false;
    }
    static_assert(sizeof(out) == sizeof(sym));
    // ISO C++20/POSIX dlsym object-to-function pointer transfer without -Wpedantic UB.
    // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
    std::memcpy(static_cast<void*>(&out), static_cast<const void*>(&sym), sizeof(out));
    return true;
}

double percentile(const std::vector<double>& sorted, double p) noexcept {
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

bool is_vendor_prefix(std::string_view token) noexcept {
    return token == "nvidia" || token == "geforce" || token == "quadro" || token == "tesla";
}

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start])) != 0) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1])) != 0) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

template <typename T> nlohmann::json nullable_json(const std::optional<T>& opt) {
    if (opt.has_value()) {
        return *opt;
    }
    return nullptr;
}

} // namespace

NvmlSession::NvmlSession(const char* library_path) noexcept {
    if (library_path == nullptr) {
        return;
    }

    handle_ = static_cast<DlHandle*>(::dlopen(library_path, RTLD_LAZY | RTLD_LOCAL));
    if (handle_ == nullptr) {
        return;
    }

    load_symbol(handle_, "nvmlInit_v2", fn_init_);
    load_symbol(handle_, "nvmlShutdown", fn_shutdown_);
    load_symbol(handle_, "nvmlSystemGetDriverVersion", fn_driver_version_);
    load_symbol(handle_, "nvmlDeviceGetHandleByPciBusId_v2", fn_device_by_pci_);
    load_symbol(handle_, "nvmlDeviceGetClockInfo", fn_clock_info_);
    load_symbol(handle_, "nvmlDeviceGetPowerUsage", fn_power_usage_);
    load_symbol(handle_, "nvmlDeviceGetTemperature", fn_temperature_);
    load_symbol(handle_, "nvmlDeviceGetCurrentClocksEventReasons", fn_clocks_event_reasons_);
    load_symbol(handle_, "nvmlDeviceGetMemoryInfo", fn_memory_info_);
    load_symbol(handle_, "nvmlDeviceGetComputeRunningProcesses_v3", fn_compute_processes_);

    if (fn_init_ == nullptr || fn_shutdown_ == nullptr || fn_init_() != kNvmlSuccess) {
        ::dlclose(handle_);
        handle_ = nullptr;
        return;
    }

    initialized_ = true;
}

NvmlSession::~NvmlSession() noexcept {
    if (initialized_ && fn_shutdown_ != nullptr) {
        fn_shutdown_();
    }
    if (handle_ != nullptr) {
        ::dlclose(handle_);
    }
}

bool NvmlSession::available() const noexcept {
    return initialized_;
}

std::string NvmlSession::driver_version() const {
    if (!initialized_ || fn_driver_version_ == nullptr) {
        return {};
    }
    std::array<char, kNvmlDriverVersionBufSize> buf{};
    if (fn_driver_version_(buf.data(), kNvmlDriverVersionBufSize) != kNvmlSuccess) {
        return {};
    }
    return {buf.data()};
}

NvmlDevice* NvmlSession::device_by_pci_bus_id(const char* pci_bus_id) const noexcept {
    if (!initialized_ || pci_bus_id == nullptr || fn_device_by_pci_ == nullptr) {
        return nullptr;
    }
    NvmlDevice* device = nullptr;
    if (fn_device_by_pci_(pci_bus_id, &device) != kNvmlSuccess) {
        return nullptr;
    }
    return device;
}

std::optional<NvmlSample> NvmlSession::sample_device(NvmlDevice* device) const noexcept {
    if (!initialized_ || device == nullptr) {
        return std::nullopt;
    }

    NvmlSample sample;

    if (fn_clock_info_ != nullptr) {
        unsigned int clock_mhz = 0;
        if (fn_clock_info_(device, kNvmlClockSm, &clock_mhz) == kNvmlSuccess) {
            sample.sm_clock_mhz = clock_mhz;
        }
        if (fn_clock_info_(device, kNvmlClockMem, &clock_mhz) == kNvmlSuccess) {
            sample.mem_clock_mhz = clock_mhz;
        }
    }

    if (fn_power_usage_ != nullptr) {
        unsigned int power_mw = 0;
        if (fn_power_usage_(device, &power_mw) == kNvmlSuccess) {
            sample.power_w = static_cast<double>(power_mw) / 1000.0;
        }
    }

    if (fn_temperature_ != nullptr) {
        unsigned int temp_c = 0;
        if (fn_temperature_(device, kNvmlTemperatureGpu, &temp_c) == kNvmlSuccess) {
            sample.temp_c = temp_c;
        }
    }

    bool reasons_ok = false;
    if (fn_clocks_event_reasons_ != nullptr) {
        unsigned long long reasons = 0;
        if (fn_clocks_event_reasons_(device, &reasons) == kNvmlSuccess) {
            sample.clocks_event_reasons = static_cast<uint64_t>(reasons);
            reasons_ok = true;
        }
    }

    if (!reasons_ok) {
        return std::nullopt;
    }
    return sample;
}

std::optional<double> NvmlSession::query_total_vram_mib(NvmlDevice* device) const noexcept {
    if (!initialized_ || device == nullptr || fn_memory_info_ == nullptr) {
        return std::nullopt;
    }
    NvmlMemory mem{};
    if (fn_memory_info_(device, &mem) != kNvmlSuccess) {
        return std::nullopt;
    }
    return static_cast<double>(mem.total) / kBytesPerMib;
}

std::optional<double> NvmlSession::current_process_vram_mib(NvmlDevice* device) const {
    if (!initialized_ || device == nullptr || fn_compute_processes_ == nullptr) {
        return std::nullopt;
    }

    unsigned int count = 16;
    std::vector<NvmlProcessInfoV2> infos(count);
    int status = kNvmlSuccess;

    // NVML updates count to the required length when returning NVML_ERROR_INSUFFICIENT_SIZE (7).
    for (int attempt = 0; attempt < 4; ++attempt) {
        status = fn_compute_processes_(device, &count, infos.data());
        if (status != kNvmlErrorInsufficientSize) {
            break;
        }
        infos.resize(static_cast<size_t>(count) + 8);
        count = static_cast<unsigned int>(infos.size());
    }

    if (status != kNvmlSuccess) {
        return std::nullopt;
    }

    const auto self_pid = static_cast<unsigned int>(::getpid());
    for (unsigned int i = 0; i < count; ++i) {
        if (infos[i].pid == self_pid && infos[i].usedGpuMemory != ~0ULL) {
            return static_cast<double>(infos[i].usedGpuMemory) / kBytesPerMib;
        }
    }
    return std::nullopt;
}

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

std::string normalize_gpu_slug(std::string_view gpu_name, double total_vram_mib) {
    if (!std::isfinite(total_vram_mib) || total_vram_mib > 1e15) {
        throw std::invalid_argument("normalize_gpu_slug requires finite total_vram_mib");
    }
    std::vector<std::string> tokens;
    std::string current;

    for (char ch : gpu_name) {
        const auto uch = static_cast<unsigned char>(ch);
        if (std::isalnum(uch) != 0) {
            current.push_back(static_cast<char>(std::tolower(uch)));
        } else if (!current.empty()) {
            tokens.push_back(std::move(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }

    size_t first = 0;
    while (first < tokens.size() && is_vendor_prefix(tokens[first])) {
        ++first;
    }

    std::string slug;
    for (size_t i = first; i < tokens.size(); ++i) {
        slug += tokens[i];
    }
    if (slug.empty()) {
        slug = "gpu";
    }

    // Physical GPU VRAM reported by CUDA/NVML is <= nominal GiB due to firmware/display carveouts.
    const auto vram_gib = static_cast<long long>(std::ceil(std::max(0.0, total_vram_mib) / 1024.0));
    slug.push_back('_');
    slug += std::to_string(vram_gib);
    slug.push_back('g');
    return slug;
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
        {"prober_roofline", nullptr},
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

std::string detect_cpu_model() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.starts_with("model name")) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                return trim_ascii(std::string_view(line).substr(colon + 1));
            }
        }
    }
    return "unknown";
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
           "  warp-bench --self-test [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "  warp-bench --level l1 --suite io --file <path.warp> [--io-mib <N>] [--threads <T>]\n"
           "             [--output <path>] [--warmup <N>] [--iters <N>]\n"
           "\n"
           "Options:\n"
           "  --self-test        Run trivial CUDA self-test benchmark and emit "
           "bench_result.v1.json\n"
           "  --level <level>    Benchmark level (supported: l1)\n"
           "  --suite <suite>    Benchmark suite (supported for l1: io)\n"
           "  --file <path>      Input .warp file path (required for --level l1 --suite io)\n"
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
            "missing mode flag; pass --self-test or --level l1 --suite io --file <path.warp> (see "
            "--help)";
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
        if (result.options.suite != "io") {
            result.error = std::format("unsupported --suite '{}' for level 'l1' (expected 'io')",
                                       result.options.suite);
            return result;
        }
        if (result.options.file_path.empty()) {
            result.error = "--file <path.warp> is required for --level l1 --suite io";
            return result;
        }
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
