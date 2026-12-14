#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace warpinfer {

inline constexpr uint32_t kBenchSchemaVersion = 1;
inline constexpr int kMinWarmupIters = 1;
inline constexpr int kMinL1Iters = 30;

// HwSlowdown (0x08) | SwThermalSlowdown (0x20) | HwThermalSlowdown (0x40) | HwPowerBrakeSlowdown (0x80).
// Explicitly excludes GpuIdle (0x01), ApplicationsClocksSetting (0x02), SwPowerCap (0x04),
// SyncBoost (0x10), and DisplayClockSetting (0x100).
inline constexpr uint64_t kNvmlThrottleMask = 0xE8ULL;

struct BenchStats {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double min = 0.0;
    double iqr = 0.0;
};

struct NvmlSample {
    uint32_t sm_clock_mhz = 0;
    uint32_t mem_clock_mhz = 0;
    double power_w = 0.0;
    uint32_t temp_c = 0;
    uint64_t clocks_event_reasons = 0;
};

struct NvmlTelemetry {
    uint32_t sm_clock_mhz_before = 0;
    uint32_t sm_clock_mhz_after = 0;
    uint32_t mem_clock_mhz_before = 0;
    uint32_t mem_clock_mhz_after = 0;
    double power_w_before = 0.0;
    double power_w_after = 0.0;
    uint32_t temp_c_before = 0;
    uint32_t temp_c_after = 0;
    uint64_t clocks_event_reasons = 0;
};

struct BenchCase {
    std::string id;
    std::string level;
    std::string suite;
    std::string metric;
    std::string unit;
    std::string direction;
    BenchStats stats;
    double vram_peak_mib = 0.0;
    double pinned_ram_peak_mib = 0.0;
    double rss_peak_mib = 0.0;
    std::optional<double> sla_limit;
    std::optional<double> mbu_pct;
    std::optional<double> mfu_pct;
    std::optional<double> ddr_bw_pct;
    std::optional<NvmlTelemetry> telemetry;
};

struct BenchResult {
    uint32_t schema_version = kBenchSchemaVersion;
    std::string git_sha;
    std::string build_type;
    std::string cuda_version;
    std::string driver_version;
    std::string gpu_name;
    std::string gpu_slug;
    int sm_count = 0;
    double vram_usable_mib = 0.0;
    std::string cpu_model;
    std::string cpu_isa;
    bool throttled = false;
    uint64_t clocks_event_reasons = 0;
    std::optional<std::string> model_id;
    std::optional<std::string> model_sha256;
    std::vector<BenchCase> cases;
};

struct DlHandle;
struct NvmlDevice;
struct NvmlMemory;
struct NvmlProcessInfoV2;

class NvmlSession {
  public:
    explicit NvmlSession(const char* library_path = "libnvidia-ml.so.1") noexcept;
    ~NvmlSession() noexcept;

    NvmlSession(const NvmlSession&) = delete;
    NvmlSession& operator=(const NvmlSession&) = delete;
    NvmlSession(NvmlSession&&) = delete;
    NvmlSession& operator=(NvmlSession&&) = delete;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] std::string driver_version() const;
    [[nodiscard]] NvmlDevice* device_by_pci_bus_id(const char* pci_bus_id) const noexcept;
    [[nodiscard]] std::optional<NvmlSample> sample_device(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<double> query_total_vram_mib(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<double> current_process_vram_mib(NvmlDevice* device) const;

  private:
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using DriverVersionFn = int (*)(char*, unsigned int);
    using DeviceByPciBusIdFn = int (*)(const char*, NvmlDevice**);
    using ClockInfoFn = int (*)(NvmlDevice*, int, unsigned int*);
    using PowerUsageFn = int (*)(NvmlDevice*, unsigned int*);
    using TemperatureFn = int (*)(NvmlDevice*, int, unsigned int*);
    using ClocksEventReasonsFn = int (*)(NvmlDevice*, unsigned long long*);
    using MemoryInfoFn = int (*)(NvmlDevice*, NvmlMemory*);
    using ComputeProcessesFn = int (*)(NvmlDevice*, unsigned int*, NvmlProcessInfoV2*);

    DlHandle* handle_ = nullptr;
    bool initialized_ = false;
    InitFn fn_init_ = nullptr;
    ShutdownFn fn_shutdown_ = nullptr;
    DriverVersionFn fn_driver_version_ = nullptr;
    DeviceByPciBusIdFn fn_device_by_pci_ = nullptr;
    ClockInfoFn fn_clock_info_ = nullptr;
    PowerUsageFn fn_power_usage_ = nullptr;
    TemperatureFn fn_temperature_ = nullptr;
    ClocksEventReasonsFn fn_clocks_event_reasons_ = nullptr;
    MemoryInfoFn fn_memory_info_ = nullptr;
    ComputeProcessesFn fn_compute_processes_ = nullptr;
};

[[nodiscard]] constexpr bool is_throttled(uint64_t clocks_event_reasons) noexcept {
    return (clocks_event_reasons & kNvmlThrottleMask) != 0;
}

[[nodiscard]] inline NvmlTelemetry make_telemetry(const NvmlSample& before,
                                                  const NvmlSample& after) noexcept {
    NvmlTelemetry t;
    t.sm_clock_mhz_before = before.sm_clock_mhz;
    t.sm_clock_mhz_after = after.sm_clock_mhz;
    t.mem_clock_mhz_before = before.mem_clock_mhz;
    t.mem_clock_mhz_after = after.mem_clock_mhz;
    t.power_w_before = before.power_w;
    t.power_w_after = after.power_w;
    t.temp_c_before = before.temp_c;
    t.temp_c_after = after.temp_c;
    t.clocks_event_reasons = before.clocks_event_reasons | after.clocks_event_reasons;
    return t;
}

[[nodiscard]] BenchStats compute_stats(const std::vector<double>& samples);
[[nodiscard]] std::string normalize_gpu_slug(std::string_view gpu_name, double total_vram_mib);

template <typename Fn>
[[nodiscard]] std::vector<double> measure_cpu_ms(int warmup, int iters, Fn&& fn) {
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < 1) {
        throw std::invalid_argument("iters must be >= 1");
    }

    for (int i = 0; i < warmup; ++i) {
        fn();
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return samples;
}

[[nodiscard]] std::string to_json(const BenchResult& result);

struct BenchCliOptions {
    bool show_help = false;
    bool self_test = false;
    std::string level;
    std::string suite;
    std::string file_path;
    int io_mib = 512;
    int threads = 0;
    std::string output_path;
    int warmup = 10;
    int iters = 50;
};

struct IoBenchOptions {
    std::string file_path;
    int io_mib = 512;
    int threads = 0;
    int warmup = 10;
    int iters = 50;
};

struct BenchCliParseResult {
    BenchCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] BenchCliParseResult parse_bench_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view bench_cli_usage() noexcept;
[[nodiscard]] std::optional<std::string> extract_meta_model_id(std::string_view meta_json);

[[nodiscard]] std::string_view build_git_sha() noexcept;
[[nodiscard]] std::string_view build_type_name() noexcept;
[[nodiscard]] std::string detect_cpu_model();
[[nodiscard]] std::string_view detect_host_cpu_isa() noexcept;
[[nodiscard]] double rss_peak_mib() noexcept;

// Implemented in bench_gpu.cu (libwarp_bench.a).
[[nodiscard]] std::vector<double> measure_gpu_ms(int warmup, int iters,
                                                 const std::function<void()>& launch_fn);
[[nodiscard]] BenchResult run_self_test(int warmup, int iters);
[[nodiscard]] BenchResult run_io_bench(const IoBenchOptions& options);

} // namespace warpinfer
