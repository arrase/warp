#include "warpinfer.h"
#include "warpinfer/cpu_topology.hpp"
#include "warpinfer/host_memory.hpp"
#include "warpinfer/nvml.hpp"
#include "warpinfer/platform.hpp"
#include "warpinfer/prober_core.hpp"
#include "warpinfer/result.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

class ScopedTempDir {
  public:
    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("warpinfer_test_prober_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    ScopedTempDir(ScopedTempDir&&) = delete;
    ScopedTempDir& operator=(ScopedTempDir&&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

void write_text_file(const std::filesystem::path& file_path, std::string_view content) {
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path());
    }
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << "failed to open " << file_path;
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(out.good()) << "failed to write " << file_path;
}

std::set<std::string> object_keys(const nlohmann::json& obj) {
    std::set<std::string> keys;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        keys.insert(it.key());
    }
    return keys;
}

bool is_ascii_ws(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

bool vmflags_line_has_token(std::string_view line, std::string_view flag_token) noexcept {
    constexpr std::string_view kPrefix = "VmFlags:";
    if (!line.starts_with(kPrefix)) {
        return false;
    }
    std::string_view rest = line.substr(kPrefix.size());
    size_t pos = 0;
    while (pos < rest.size()) {
        while (pos < rest.size() && is_ascii_ws(rest[pos])) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < rest.size() && !is_ascii_ws(rest[pos])) {
            ++pos;
        }
        if (pos > start && rest.substr(start, pos - start) == flag_token) {
            return true;
        }
    }
    return false;
}

std::optional<std::pair<uintptr_t, uintptr_t>> parse_smaps_vma_range(std::string_view line) {
    const size_t space = line.find(' ');
    const std::string_view range = (space == std::string_view::npos) ? line : line.substr(0, space);
    if (range.find(':') != std::string_view::npos) {
        return std::nullopt;
    }
    const size_t dash = range.find('-');
    if (dash == std::string_view::npos) {
        return std::nullopt;
    }
    uintptr_t start = 0;
    uintptr_t end = 0;
    const std::string_view lo = range.substr(0, dash);
    const std::string_view hi = range.substr(dash + 1U);
    if (lo.empty() || hi.empty()) {
        return std::nullopt;
    }
    const auto [p0, ec0] = std::from_chars(lo.data(), lo.data() + lo.size(), start, 16);
    const auto [p1, ec1] = std::from_chars(hi.data(), hi.data() + hi.size(), end, 16);
    if (ec0 != std::errc{} || p0 != lo.data() + lo.size() || ec1 != std::errc{} ||
        p1 != hi.data() + hi.size()) {
        return std::nullopt;
    }
    return std::pair<uintptr_t, uintptr_t>{start, end};
}

std::optional<bool> smaps_has_vmflag(const void* addr, std::string_view flag_token) {
    std::ifstream smaps("/proc/self/smaps");
    if (!smaps.is_open()) {
        return std::nullopt;
    }
    const auto target = reinterpret_cast<uintptr_t>(addr);
    bool in_target_vma = false;
    std::string line;
    while (std::getline(smaps, line)) {
        if (const auto range = parse_smaps_vma_range(line); range.has_value()) {
            in_target_vma = (target >= range->first && target < range->second);
            continue;
        }
        if (in_target_vma && line.starts_with("VmFlags:")) {
            return vmflags_line_has_token(line, flag_token);
        }
    }
    return std::nullopt;
}

void write_cache_index(const std::filesystem::path& sys_root, uint32_t cpu_id, uint32_t index,
                       std::string_view type, uint32_t level, std::string_view size,
                       std::optional<std::string_view> shared_cpu_list) {
    const auto dir = sys_root / "devices/system/cpu" / ("cpu" + std::to_string(cpu_id)) / "cache" /
                     ("index" + std::to_string(index));
    write_text_file(dir / "type", std::string(type) + "\n");
    write_text_file(dir / "level", std::to_string(level) + "\n");
    write_text_file(dir / "size", std::string(size) + "\n");
    if (shared_cpu_list.has_value()) {
        write_text_file(dir / "shared_cpu_list", std::string(*shared_cpu_list) + "\n");
    }
}

void copy_cstr_field(std::span<char> dst, std::string_view src) {
    std::memset(dst.data(), 0, dst.size());
    const size_t n = std::min(src.size(), dst.size() - 1U);
    std::memcpy(dst.data(), src.data(), n);
}

class FakeNvmlControl {
  public:
    FakeNvmlControl() : handle_(::dlopen(WARPINFER_FAKE_NVML_PATH, RTLD_LAZY | RTLD_LOCAL)) {
        if (handle_ == nullptr) {
            const char* const dl_err = ::dlerror();
            throw std::runtime_error(std::string("dlopen(fake_nvml) failed: ") +
                                     (dl_err != nullptr ? dl_err : "unknown error"));
        }
        try {
            reset = load_fn<void (*)()>("fake_nvml_reset");
            set_fail_init = load_fn<void (*)(int)>("fake_nvml_set_fail_init");
            set_mem_v2_fail = load_fn<void (*)(int)>("fake_nvml_set_mem_v2_fail");
            set_reasons_fail = load_fn<void (*)(int)>("fake_nvml_set_reasons_fail");
            set_clocks_event_reasons =
                load_fn<void (*)(unsigned long long)>("fake_nvml_set_clocks_event_reasons");
            set_compute_mode = load_fn<void (*)(int)>("fake_nvml_set_compute_mode");
            set_graphics_count = load_fn<void (*)(unsigned int)>("fake_nvml_set_graphics_count");
            set_display_active = load_fn<void (*)(unsigned int)>("fake_nvml_set_display_active");
            set_brand = load_fn<void (*)(unsigned int)>("fake_nvml_set_brand");
            get_shutdown_count = load_fn<unsigned int (*)()>("fake_nvml_get_shutdown_count");
            get_brand_calls = load_fn<unsigned int (*)()>("fake_nvml_get_brand_calls");
            get_driver_version_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_driver_version_calls");
            get_pci_lookup_calls = load_fn<unsigned int (*)()>("fake_nvml_get_pci_lookup_calls");
            get_max_clock_calls = load_fn<unsigned int (*)()>("fake_nvml_get_max_clock_calls");
            get_max_pcie_gen_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_max_pcie_gen_calls");
            get_max_pcie_width_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_max_pcie_width_calls");
        } catch (...) {
            (void)::dlclose(handle_);
            handle_ = nullptr;
            throw;
        }
        reset();
    }

    ~FakeNvmlControl() noexcept {
        if (reset != nullptr) {
            reset();
        }
        if (handle_ != nullptr) {
            (void)::dlclose(handle_);
        }
    }

    FakeNvmlControl(const FakeNvmlControl&) = delete;
    FakeNvmlControl& operator=(const FakeNvmlControl&) = delete;
    FakeNvmlControl(FakeNvmlControl&&) = delete;
    FakeNvmlControl& operator=(FakeNvmlControl&&) = delete;

    void (*reset)() = nullptr;
    void (*set_fail_init)(int) = nullptr;
    void (*set_mem_v2_fail)(int) = nullptr;
    void (*set_reasons_fail)(int) = nullptr;
    void (*set_clocks_event_reasons)(unsigned long long) = nullptr;
    void (*set_compute_mode)(int) = nullptr;
    void (*set_graphics_count)(unsigned int) = nullptr;
    void (*set_display_active)(unsigned int) = nullptr;
    void (*set_brand)(unsigned int) = nullptr;
    unsigned int (*get_shutdown_count)() = nullptr;
    unsigned int (*get_brand_calls)() = nullptr;
    unsigned int (*get_driver_version_calls)() = nullptr;
    unsigned int (*get_pci_lookup_calls)() = nullptr;
    unsigned int (*get_max_clock_calls)() = nullptr;
    unsigned int (*get_max_pcie_gen_calls)() = nullptr;
    unsigned int (*get_max_pcie_width_calls)() = nullptr;

  private:
    template <typename Fn> [[nodiscard]] Fn load_fn(const char* name) const {
        void* const sym = ::dlsym(handle_, name);
        if (sym == nullptr) {
            throw std::runtime_error(std::string("missing fake_nvml symbol: ") + name);
        }
        Fn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(sym));
        // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
        std::memcpy(static_cast<void*>(&fn), static_cast<const void*>(&sym), sizeof(fn));
        return fn;
    }

    void* handle_ = nullptr;
};

// ============================================================================
// 1. Platform promotions (result.hpp, platform.hpp, nvml.hpp)
// ============================================================================

TEST(ResultTest, SuccessAndFailureSemantics) {
    const auto ok_res = Result<int>::success(42);
    EXPECT_TRUE(ok_res.ok());
    EXPECT_TRUE(static_cast<bool>(ok_res));
    ASSERT_TRUE(ok_res.value.has_value());
    EXPECT_EQ(*ok_res.value, 42);
    EXPECT_TRUE(ok_res.error.empty());

    const auto err_res = Result<std::string>::failure("prober failed");
    EXPECT_FALSE(err_res.ok());
    EXPECT_FALSE(static_cast<bool>(err_res));
    EXPECT_FALSE(err_res.value.has_value());
    EXPECT_EQ(err_res.error, "prober failed");
}

TEST(CpuModelTest, ParsesMultiCoreTrimsWhitespaceAndHandlesMissing) {
    const std::string_view multi_core = "processor\t: 0\n"
                                        "vendor_id\t: GenuineIntel\n"
                                        "model name no colon\n"
                                        "model name\t:    \n"
                                        "model name\t:   Intel(R) Core(TM) Ultra 7 265K   \n"
                                        "\n"
                                        "processor\t: 1\n"
                                        "model name\t: Ignored Second Core\n";
    EXPECT_EQ(parse_cpu_model(multi_core), "Intel(R) Core(TM) Ultra 7 265K");
    EXPECT_EQ(parse_cpu_model("model name: AMD Ryzen 9 9950X"), "AMD Ryzen 9 9950X");
    EXPECT_EQ(parse_cpu_model("processor : 0\nvendor_id : AuthenticAMD\n"), "unknown");
    EXPECT_EQ(parse_cpu_model(""), "unknown");

    ScopedTempDir tmp;
    const auto cpuinfo_file = tmp.path() / "cpuinfo";
    write_text_file(cpuinfo_file, "processor : 0\nmodel name :  Synthetic Blackwell Host  \n");
    EXPECT_EQ(detect_cpu_model(cpuinfo_file), "Synthetic Blackwell Host");

    const auto empty_cpuinfo = tmp.path() / "empty_cpuinfo";
    write_text_file(empty_cpuinfo, "processor : 0\n");
    EXPECT_EQ(detect_cpu_model(empty_cpuinfo), "unknown");
    EXPECT_EQ(detect_cpu_model(tmp.path() / "nonexistent"), "unknown");
    EXPECT_FALSE(detect_cpu_model().empty());
}

TEST(NvmlSessionProberTest, DegradesGracefullyForAllMethodsWhenMissingOrNull) {
    for (const char* lib_path :
         std::array<const char*, 2>{nullptr, "/nonexistent/path/libnvidia-ml.so.1"}) {
        const NvmlSession session(lib_path);
        EXPECT_FALSE(session.available());
        EXPECT_TRUE(session.driver_version().empty());
        EXPECT_EQ(session.device_by_pci_bus_id("0000:01:00.0"), nullptr);
        EXPECT_EQ(session.device_by_pci_bus_id(nullptr), nullptr);
        EXPECT_FALSE(session.sample_device(nullptr).has_value());
        EXPECT_FALSE(session.query_memory_bytes(nullptr).has_value());
        EXPECT_FALSE(session.query_total_vram_mib(nullptr).has_value());
        EXPECT_FALSE(session.current_process_vram_mib(nullptr).has_value());
        EXPECT_FALSE(session.query_brand(nullptr).has_value());
        EXPECT_FALSE(session.query_display_active(nullptr).has_value());
        EXPECT_FALSE(session.query_graphics_process_count(nullptr).has_value());
        EXPECT_FALSE(session.query_max_sm_clock_mhz(nullptr).has_value());
        EXPECT_FALSE(session.query_active_sm_clock_mhz(nullptr).has_value());

        const NvmlPcieLinkInfo link = session.query_pcie_link(nullptr);
        EXPECT_EQ(link.curr_gen, 0U);
        EXPECT_EQ(link.curr_width, 0U);
        EXPECT_EQ(link.max_gen, 0U);
        EXPECT_EQ(link.max_width, 0U);
    }

    const NvmlSample before{.sm_clock_mhz = 2100U,
                            .mem_clock_mhz = 7000U,
                            .power_w = 40.0,
                            .temp_c = 45U,
                            .clocks_event_reasons = 0x04ULL};
    const NvmlSample after{.sm_clock_mhz = 2600U,
                           .mem_clock_mhz = 7001U,
                           .power_w = 180.5,
                           .temp_c = 62U,
                           .clocks_event_reasons = 0x20ULL};
    const NvmlTelemetry tel = make_telemetry(before, after);
    EXPECT_EQ(tel.sm_clock_mhz_before, 2100U);
    EXPECT_EQ(tel.sm_clock_mhz_after, 2600U);
    EXPECT_EQ(tel.clocks_event_reasons, 0x24ULL);
    EXPECT_TRUE(is_throttled(tel.clocks_event_reasons));
}

TEST(FakeNvmlSessionTest, HandlesInitFailureLifecycleCachingAndFallbacks) {
    FakeNvmlControl ctrl;

    // 1. nvmlInit_v2 failure -> unavailable session and zero shutdown calls.
    ctrl.set_fail_init(1);
    {
        const NvmlSession failed(WARPINFER_FAKE_NVML_PATH);
        EXPECT_FALSE(failed.available());
        EXPECT_TRUE(failed.driver_version().empty());
        EXPECT_EQ(failed.device_by_pci_bus_id("0000:01:00.0"), nullptr);
    }
    EXPECT_EQ(ctrl.get_shutdown_count(), 0U);

    // 2. Full lifecycle, caching, dynamic queries, fallbacks, process modes, and RAII shutdown.
    ctrl.reset();
    {
        const NvmlSession session(WARPINFER_FAKE_NVML_PATH);
        ASSERT_TRUE(session.available());
        EXPECT_EQ(ctrl.get_shutdown_count(), 0U);

        // driver_version() caches across repeated calls.
        EXPECT_EQ(session.driver_version(), "595.112.07");
        EXPECT_EQ(session.driver_version(), "595.112.07");
        EXPECT_EQ(ctrl.get_driver_version_calls(), 1U);

        // device_by_pci_bus_id() caches known device and returns nullptr for unknown/null.
        NvmlDevice* const dev = session.device_by_pci_bus_id("0000:01:00.0");
        ASSERT_NE(dev, nullptr);
        EXPECT_EQ(session.device_by_pci_bus_id("0000:01:00.0"), dev);
        EXPECT_EQ(ctrl.get_pci_lookup_calls(), 1U);
        EXPECT_EQ(session.device_by_pci_bus_id("0000:99:00.0"), nullptr);
        EXPECT_EQ(session.device_by_pci_bus_id(nullptr), nullptr);

        // sample_device(): success and reasons-query failure.
        ctrl.set_clocks_event_reasons(0x24ULL);
        const auto sample = session.sample_device(dev);
        ASSERT_TRUE(sample.has_value());
        EXPECT_EQ(sample->sm_clock_mhz, 2640U);
        EXPECT_EQ(sample->mem_clock_mhz, 14001U);
        EXPECT_DOUBLE_EQ(sample->power_w, 285.5);
        EXPECT_EQ(sample->temp_c, 62U);
        EXPECT_EQ(sample->clocks_event_reasons, 0x24ULL);

        ctrl.set_reasons_fail(1);
        EXPECT_FALSE(session.sample_device(dev).has_value());
        ctrl.set_reasons_fail(0);
        EXPECT_FALSE(session.sample_device(nullptr).has_value());

        // query_memory_bytes(): v2 success, v2->v1 fallback, and query_total_vram_mib().
        const auto mem_v2 = session.query_memory_bytes(dev);
        ASSERT_TRUE(mem_v2.has_value());
        EXPECT_EQ(mem_v2->total_bytes, 32ULL * kGiB);
        EXPECT_EQ(mem_v2->reserved_bytes, 512ULL * kMiB);
        EXPECT_EQ(mem_v2->free_bytes, 30ULL * kGiB);
        EXPECT_EQ(mem_v2->used_bytes, 1536ULL * kMiB);
        EXPECT_TRUE(mem_v2->has_reserved);
        const auto total_mib_v2 = session.query_total_vram_mib(dev);
        ASSERT_TRUE(total_mib_v2.has_value());
        EXPECT_DOUBLE_EQ(*total_mib_v2, 32.0 * 1024.0);

        ctrl.set_mem_v2_fail(1);
        const auto mem_v1 = session.query_memory_bytes(dev);
        ASSERT_TRUE(mem_v1.has_value());
        EXPECT_EQ(mem_v1->total_bytes, 32ULL * kGiB);
        EXPECT_EQ(mem_v1->reserved_bytes, 0ULL);
        EXPECT_EQ(mem_v1->free_bytes, 30ULL * kGiB);
        EXPECT_EQ(mem_v1->used_bytes, 2ULL * kGiB);
        EXPECT_FALSE(mem_v1->has_reserved);
        const auto total_mib_v1 = session.query_total_vram_mib(dev);
        ASSERT_TRUE(total_mib_v1.has_value());
        EXPECT_DOUBLE_EQ(*total_mib_v1, 32.0 * 1024.0);
        ctrl.set_mem_v2_fail(0);

        // current_process_vram_mib() for all 4 compute modes.
        ctrl.set_compute_mode(0);
        const auto proc_vram_0 = session.current_process_vram_mib(dev);
        ASSERT_TRUE(proc_vram_0.has_value());
        EXPECT_DOUBLE_EQ(*proc_vram_0, 512.0);

        ctrl.set_compute_mode(1);
        const auto proc_vram_1 = session.current_process_vram_mib(dev);
        ASSERT_TRUE(proc_vram_1.has_value());
        EXPECT_DOUBLE_EQ(*proc_vram_1, 768.0);

        ctrl.set_compute_mode(2);
        EXPECT_FALSE(session.current_process_vram_mib(dev).has_value());

        ctrl.set_compute_mode(3);
        EXPECT_FALSE(session.current_process_vram_mib(dev).has_value());

        // query_brand() caches static result across repeated calls.
        EXPECT_EQ(session.query_brand(dev), std::optional<uint32_t>(kNvmlBrandGeForce));
        ctrl.set_brand(17U);
        EXPECT_EQ(session.query_brand(dev), std::optional<uint32_t>(kNvmlBrandGeForce));
        EXPECT_EQ(ctrl.get_brand_calls(), 1U);

        // query_display_active() stays live across state changes.
        ctrl.set_display_active(0U);
        EXPECT_EQ(session.query_display_active(dev), std::optional<bool>(false));
        ctrl.set_display_active(1U);
        EXPECT_EQ(session.query_display_active(dev), std::optional<bool>(true));

        // query_graphics_process_count(): 0, 1, and 5 (NVML_ERROR_INSUFFICIENT_SIZE path).
        ctrl.set_graphics_count(0U);
        EXPECT_EQ(session.query_graphics_process_count(dev), std::optional<uint32_t>(0U));
        ctrl.set_graphics_count(1U);
        EXPECT_EQ(session.query_graphics_process_count(dev), std::optional<uint32_t>(1U));
        ctrl.set_graphics_count(5U);
        EXPECT_EQ(session.query_graphics_process_count(dev), std::optional<uint32_t>(5U));

        // query_max_sm_clock_mhz() cached vs query_active_sm_clock_mhz() live.
        EXPECT_EQ(session.query_max_sm_clock_mhz(dev), std::optional<uint32_t>(3090U));
        EXPECT_EQ(session.query_max_sm_clock_mhz(dev), std::optional<uint32_t>(3090U));
        EXPECT_EQ(ctrl.get_max_clock_calls(), 1U);
        EXPECT_EQ(session.query_active_sm_clock_mhz(dev), std::optional<uint32_t>(2640U));

        // query_pcie_link(): curr live, max gen/width cached across repeated calls.
        const NvmlPcieLinkInfo pcie1 = session.query_pcie_link(dev);
        EXPECT_EQ(pcie1.curr_gen, 5U);
        EXPECT_EQ(pcie1.curr_width, 16U);
        EXPECT_EQ(pcie1.max_gen, 5U);
        EXPECT_EQ(pcie1.max_width, 16U);

        const NvmlPcieLinkInfo pcie2 = session.query_pcie_link(dev);
        EXPECT_EQ(pcie2.curr_gen, 5U);
        EXPECT_EQ(pcie2.curr_width, 16U);
        EXPECT_EQ(pcie2.max_gen, 5U);
        EXPECT_EQ(pcie2.max_width, 16U);
        EXPECT_EQ(ctrl.get_max_pcie_gen_calls(), 1U);
        EXPECT_EQ(ctrl.get_max_pcie_width_calls(), 1U);

        // Invalid non-null device pointer exercises NVML error returns cleanly.
        int bogus_storage = 0;
        auto* const bogus_dev = static_cast<NvmlDevice*>(static_cast<void*>(&bogus_storage));
        EXPECT_FALSE(session.sample_device(bogus_dev).has_value());
        EXPECT_FALSE(session.query_memory_bytes(bogus_dev).has_value());
        EXPECT_FALSE(session.query_total_vram_mib(bogus_dev).has_value());
        EXPECT_FALSE(session.current_process_vram_mib(bogus_dev).has_value());
        EXPECT_FALSE(session.query_brand(bogus_dev).has_value());
        EXPECT_FALSE(session.query_display_active(bogus_dev).has_value());
        EXPECT_FALSE(session.query_graphics_process_count(bogus_dev).has_value());
        EXPECT_FALSE(session.query_max_sm_clock_mhz(bogus_dev).has_value());
        EXPECT_FALSE(session.query_active_sm_clock_mhz(bogus_dev).has_value());
        const NvmlPcieLinkInfo bogus_pcie = session.query_pcie_link(bogus_dev);
        EXPECT_EQ(bogus_pcie.curr_gen, 0U);
        EXPECT_EQ(bogus_pcie.curr_width, 0U);
        EXPECT_EQ(bogus_pcie.max_gen, 0U);
        EXPECT_EQ(bogus_pcie.max_width, 0U);
    }
    EXPECT_EQ(ctrl.get_shutdown_count(), 1U);
}

// ============================================================================
// 2. Host memory hygiene (host_memory.hpp)
// ============================================================================

TEST(HostMemoryMathTest, ExactSaturatingCeilAlignAndOverheadHelpers) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

    EXPECT_EQ(sat_sub_u64(10ULL, 3ULL), 7ULL);
    EXPECT_EQ(sat_sub_u64(5ULL, 5ULL), 0ULL);
    EXPECT_EQ(sat_sub_u64(3ULL, 10ULL), 0ULL);
    EXPECT_EQ(sat_sub_u64(0ULL, 1ULL), 0ULL);
    EXPECT_EQ(sat_sub_u64(kMax, 0ULL), kMax);

    EXPECT_EQ(ceil_div_u64(0ULL, 36ULL), 0ULL);
    EXPECT_EQ(ceil_div_u64(100ULL, 0ULL), 0ULL);
    EXPECT_EQ(ceil_div_u64(1ULL, 36ULL), 1ULL);
    EXPECT_EQ(ceil_div_u64(36ULL, 36ULL), 1ULL);
    EXPECT_EQ(ceil_div_u64(37ULL, 36ULL), 2ULL);
    EXPECT_EQ(ceil_div_u64(1ULL, 512ULL), 1ULL);
    EXPECT_EQ(ceil_div_u64(512ULL, 512ULL), 1ULL);
    EXPECT_EQ(ceil_div_u64(513ULL, 512ULL), 2ULL);
    EXPECT_EQ(ceil_div_u64(kMax, 1ULL), kMax);
    EXPECT_EQ(ceil_div_u64(kMax, 36ULL), ((kMax - 1ULL) / 36ULL) + 1ULL);
    EXPECT_EQ(ceil_div_u64(kMax, 512ULL), ((kMax - 1ULL) / 512ULL) + 1ULL);
    EXPECT_EQ(ceil_div_u64(kMax, kMax), 1ULL);

    EXPECT_EQ(align_up_u64(123ULL, 0ULL), 123ULL);
    EXPECT_EQ(align_up_u64(123ULL, 1ULL), 123ULL);
    EXPECT_EQ(align_up_u64(0ULL, kPageAlign4K), 0ULL);
    EXPECT_EQ(align_up_u64(kPageAlign4K, kPageAlign4K), kPageAlign4K);
    EXPECT_EQ(align_up_u64(1ULL, kPageAlign4K), kPageAlign4K);
    EXPECT_EQ(align_up_u64(kPageAlign4K + 1ULL, kPageAlign4K), 2ULL * kPageAlign4K);
    EXPECT_EQ(align_up_u64(kMax, kPageAlign4K), kMax);
    EXPECT_EQ(align_up_u64(kMax - 10ULL, kPageAlign4K), kMax);

    EXPECT_EQ(align_down_u64(123ULL, 0ULL), 123ULL);
    EXPECT_EQ(align_down_u64(123ULL, 1ULL), 123ULL);
    EXPECT_EQ(align_down_u64(0ULL, kPageAlign4K), 0ULL);
    EXPECT_EQ(align_down_u64(kPageAlign4K - 1ULL, kPageAlign4K), 0ULL);
    EXPECT_EQ(align_down_u64(kPageAlign4K, kPageAlign4K), kPageAlign4K);
    EXPECT_EQ(align_down_u64(3ULL * kMiB, kHugePageAlign2M), kHugePageAlign2M);

    EXPECT_EQ(pinned_driver_ram_overhead_bytes(0ULL), 0ULL);
    EXPECT_EQ(pinned_driver_ram_overhead_bytes(36ULL), 1ULL);
    EXPECT_EQ(pinned_driver_ram_overhead_bytes(37ULL), 2ULL);
    EXPECT_EQ(pinned_driver_ram_overhead_bytes(36ULL * kMiB), kMiB);

    EXPECT_EQ(pinned_mmu_vram_overhead_bytes(0ULL), 0ULL);
    EXPECT_EQ(pinned_mmu_vram_overhead_bytes(512ULL), 1ULL);
    EXPECT_EQ(pinned_mmu_vram_overhead_bytes(513ULL), 2ULL);
    EXPECT_EQ(pinned_mmu_vram_overhead_bytes(kGiB), 2ULL * kMiB);

    EXPECT_FALSE(cma_requires_nohugepage(0ULL));
    EXPECT_TRUE(cma_requires_nohugepage(1ULL));
    EXPECT_TRUE(cma_requires_nohugepage(2862116ULL * kKiB));
}

TEST(ProcMemInfoTest, ParsesStandardLinux7KhoZeroCmaAndMalformedFixtures) {
    // Standard fixture with both CmaTotal > 0 and CmaFree > 0.
    const auto std_info = parse_proc_meminfo("MemTotal:       32768000 kB\n"
                                             "MemFree:         8000000 kB\n"
                                             "MemAvailable:   24576000 kB\n"
                                             "CmaTotal:         524288 kB\n"
                                             "CmaFree:          262144 kB\n");
    EXPECT_TRUE(std_info.valid);
    EXPECT_EQ(std_info.mem_total_bytes, 32768000ULL * kKiB);
    EXPECT_EQ(std_info.mem_available_bytes, 24576000ULL * kKiB);
    EXPECT_EQ(std_info.cma_total_bytes, 524288ULL * kKiB);
    EXPECT_EQ(std_info.cma_free_bytes, 262144ULL * kKiB);
    EXPECT_TRUE(cma_requires_nohugepage(std_info.cma_free_bytes));

    // Critical Linux 7.0 KHO fixture: CmaTotal == 0 while CmaFree > 0.
    const auto kho_info = parse_proc_meminfo("MemTotal:       32707748 kB\n"
                                             "MemAvailable:   25100000 kB\n"
                                             "CmaTotal:              0 kB\n"
                                             "CmaFree:         2862116 kB\n");
    EXPECT_TRUE(kho_info.valid);
    EXPECT_EQ(kho_info.cma_total_bytes, 0ULL);
    EXPECT_EQ(kho_info.cma_free_bytes, 2862116ULL * kKiB);
    const auto kho_snap =
        compute_host_memory_budget(kho_info, CgroupMemoryInfo{}, 64ULL * kMiB, 0ULL);
    EXPECT_TRUE(kho_snap.cma_nohugepage_required);

    // Zero CMA fixture.
    const auto zero_cma = parse_proc_meminfo("MemTotal:       16777216 kB\n"
                                             "MemAvailable:   12582912 kB\n"
                                             "CmaTotal:              0 kB\n"
                                             "CmaFree:               0 kB\n");
    EXPECT_TRUE(zero_cma.valid);
    EXPECT_EQ(zero_cma.cma_total_bytes, 0ULL);
    EXPECT_EQ(zero_cma.cma_free_bytes, 0ULL);
    EXPECT_FALSE(cma_requires_nohugepage(zero_cma.cma_free_bytes));
    const auto zero_snap =
        compute_host_memory_budget(zero_cma, CgroupMemoryInfo{}, 64ULL * kMiB, 0ULL);
    EXPECT_FALSE(zero_snap.cma_nohugepage_required);

    // Alternate units, malformed lines, and missing MemTotal.
    const auto units_info = parse_proc_meminfo("no colon line\n"
                                               "MemTotal:   16 gB\n"
                                               "MemAvailable: 8192 mB\n"
                                               "CmaTotal:   4096 B\n"
                                               "CmaFree:    bad_unit TB\n");
    EXPECT_TRUE(units_info.valid);
    EXPECT_EQ(units_info.mem_total_bytes, 16ULL * kGiB);
    EXPECT_EQ(units_info.mem_available_bytes, 8192ULL * kMiB);
    EXPECT_EQ(units_info.cma_total_bytes, 4096ULL);
    EXPECT_EQ(units_info.cma_free_bytes, 0ULL);

    const auto invalid_info = parse_proc_meminfo("MemTotal:   \n"
                                                 "MemAvailable: not_a_number kB\n"
                                                 "CmaFree: 123\n");
    EXPECT_FALSE(invalid_info.valid);
    EXPECT_EQ(invalid_info.cma_free_bytes, 123ULL * kKiB);

    ScopedTempDir tmp;
    const auto meminfo_path = tmp.path() / "meminfo";
    write_text_file(meminfo_path, "MemTotal: 1024 kB\nMemAvailable: 512 kB\n");
    const auto file_info = read_proc_meminfo(meminfo_path);
    EXPECT_TRUE(file_info.valid);
    EXPECT_EQ(file_info.mem_total_bytes, 1024ULL * kKiB);
    EXPECT_EQ(file_info.mem_available_bytes, 512ULL * kKiB);

    EXPECT_FALSE(read_proc_meminfo(tmp.path() / "does_not_exist").valid);
}

TEST(ProcStatusVmLckTest, ParsesValidZeroMalformedAndMissingVmLck) {
    EXPECT_EQ(parse_proc_status_vmlck("Name:\twarp-probe\nVmLck:\t  12345 kB\nVmSize:\t 999 kB\n"),
              12345ULL * kKiB);
    EXPECT_EQ(parse_proc_status_vmlck("VmLck:\t       0 kB\n"), 0ULL);
    EXPECT_EQ(parse_proc_status_vmlck("VmLck:\t   garbage kB\n"), 0ULL);
    EXPECT_EQ(parse_proc_status_vmlck("line_without_colon\nVmSize:\t 100 kB\n"), 0ULL);
    EXPECT_EQ(parse_proc_status_vmlck(""), 0ULL);

    ScopedTempDir tmp;
    const auto status_path = tmp.path() / "status";
    write_text_file(status_path, "Name:\ttest\nVmLck:\t 256 kB\n");
    EXPECT_EQ(read_proc_status_vmlck(status_path), 256ULL * kKiB);
    EXPECT_EQ(read_proc_status_vmlck(tmp.path() / "missing_status"), 0ULL);
}

TEST(CgroupV2ParserTest, ParsesHierarchicalLimitsInactiveFileAndEdgeCases) {
    // Low-level text parsers.
    EXPECT_EQ(parse_cgroup_v2_relpath("0::/parent/child\n"),
              std::optional<std::string>("/parent/child"));
    EXPECT_EQ(parse_cgroup_v2_relpath("0::\n"), std::optional<std::string>("/"));
    EXPECT_EQ(parse_cgroup_v2_relpath("1:memory:/docker/abc\n2:cpu:/\n"), std::nullopt);
    EXPECT_EQ(parse_cgroup_v2_relpath(""), std::nullopt);

    EXPECT_EQ(parse_cgroup_memory_limit("max\n"), std::nullopt);
    EXPECT_EQ(parse_cgroup_memory_limit("  "), std::nullopt);
    EXPECT_EQ(parse_cgroup_memory_limit("abc"), std::nullopt);
    EXPECT_EQ(parse_cgroup_memory_limit("17179869184\n"), std::optional<uint64_t>(17179869184ULL));

    EXPECT_EQ(parse_cgroup_inactive_file("anon 100\ninactive_file 536870912\nactive_file 200\n"),
              536870912ULL);
    EXPECT_EQ(parse_cgroup_inactive_file("inactive_file bogus\n"), 0ULL);
    EXPECT_EQ(parse_cgroup_inactive_file("anon 100\n"), 0ULL);

    // 1. Multi-level ancestor hierarchy where parent is tighter than child.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/parent/child\n");
        write_text_file(root / "memory.max", "max\n");

        write_text_file(root / "parent/memory.max", std::to_string(16ULL * kGiB) + "\n");
        write_text_file(root / "parent/memory.current", std::to_string(10ULL * kGiB) + "\n");
        write_text_file(root / "parent/memory.stat",
                        "anon 1024\ninactive_file " + std::to_string(2ULL * kGiB) + "\n");

        write_text_file(root / "parent/child/memory.max", std::to_string(24ULL * kGiB) + "\n");
        write_text_file(root / "parent/child/memory.current", std::to_string(4ULL * kGiB) + "\n");
        write_text_file(root / "parent/child/memory.stat",
                        "inactive_file " + std::to_string(1ULL * kGiB) + "\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 16ULL * kGiB);
        EXPECT_EQ(cg.available_bytes, 8ULL * kGiB);
        EXPECT_EQ(cg.current_bytes, 10ULL * kGiB);
        EXPECT_EQ(cg.inactive_file_bytes, 2ULL * kGiB);
    }

    // 2. Parent has tighter limit, child has tighter available.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/parent/child\n");

        write_text_file(root / "parent/memory.max", std::to_string(16ULL * kGiB) + "\n");
        write_text_file(root / "parent/memory.current", std::to_string(2ULL * kGiB) + "\n");
        write_text_file(root / "parent/memory.stat", "inactive_file 0\n");

        write_text_file(root / "parent/child/memory.max", std::to_string(20ULL * kGiB) + "\n");
        write_text_file(root / "parent/child/memory.current", std::to_string(12ULL * kGiB) + "\n");
        write_text_file(root / "parent/child/memory.stat",
                        "inactive_file " + std::to_string(1ULL * kGiB) + "\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 16ULL * kGiB);
        EXPECT_EQ(cg.available_bytes, 9ULL * kGiB);
        EXPECT_EQ(cg.current_bytes, 12ULL * kGiB);
        EXPECT_EQ(cg.inactive_file_bytes, 1ULL * kGiB);
    }

    // 3. inactive_file > current saturates effective used to 0 (avail == limit).
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/app\n");
        write_text_file(root / "app/memory.max", std::to_string(10ULL * kGiB) + "\n");
        write_text_file(root / "app/memory.current", std::to_string(1ULL * kGiB) + "\n");
        write_text_file(root / "app/memory.stat",
                        "inactive_file " + std::to_string(3ULL * kGiB) + "\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 10ULL * kGiB);
        EXPECT_EQ(cg.available_bytes, 10ULL * kGiB);
    }

    // 4. memory.max == "max" everywhere -> cgroup_limited == false.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/parent/child\n");
        write_text_file(root / "memory.max", "max\n");
        write_text_file(root / "parent/memory.max", "max\n");
        write_text_file(root / "parent/child/memory.max", "max\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_FALSE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 0ULL);
        EXPECT_EQ(cg.available_bytes, 0ULL);
    }

    // 5. cgroupns=host mismatch (relpath absent under cgroup_root -> falls back to cgroup_root).
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/host/slice/not_mounted_here\n");
        write_text_file(root / "memory.max", std::to_string(12ULL * kGiB) + "\n");
        write_text_file(root / "memory.current", std::to_string(4ULL * kGiB) + "\n");
        write_text_file(root / "memory.stat",
                        "inactive_file " + std::to_string(1ULL * kGiB) + "\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 12ULL * kGiB);
        EXPECT_EQ(cg.available_bytes, 9ULL * kGiB);
    }

    // 6. Path traversal ("..") guard, cgroup v1, and missing files/dirs.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(tmp.path() / "escape/memory.max", std::to_string(1ULL * kGiB) + "\n");
        write_text_file(root / "memory.max", "max\n");
        write_text_file(proc_cg, "0::/../escape\n");
        EXPECT_FALSE(probe_cgroup_v2_memory(proc_cg, root).cgroup_limited);

        write_text_file(proc_cg, "1:memory:/docker/legacy\n");
        EXPECT_FALSE(probe_cgroup_v2_memory(proc_cg, root).cgroup_limited);

        EXPECT_FALSE(probe_cgroup_v2_memory(tmp.path() / "missing_cg", root).cgroup_limited);
        EXPECT_FALSE(probe_cgroup_v2_memory(proc_cg, tmp.path() / "missing_root").cgroup_limited);

        // Non-directory cgroup_root is rejected.
        EXPECT_FALSE(probe_cgroup_v2_memory(proc_cg, root / "memory.max").cgroup_limited);
    }

    // 7. Symlink escape inside cgroup_root pointing outside cgroup_root is rejected.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto outside = tmp.path() / "outside";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(outside / "memory.max", std::to_string(1ULL * kGiB) + "\n");
        write_text_file(outside / "memory.current", "0\n");
        write_text_file(root / "memory.max", "max\n");
        std::filesystem::create_directory_symlink(outside, root / "escape_link");
        write_text_file(proc_cg, "0::/escape_link\n");

        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_FALSE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 0ULL);
        EXPECT_EQ(cg.available_bytes, 0ULL);
    }

    // 8. Relative cgroup_root resolves cleanly and honors limits.
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/svc\n");
        write_text_file(root / "svc/memory.max", std::to_string(8ULL * kGiB) + "\n");
        write_text_file(root / "svc/memory.current", std::to_string(3ULL * kGiB) + "\n");
        write_text_file(root / "svc/memory.stat",
                        "inactive_file " + std::to_string(1ULL * kGiB) + "\n");

        const std::filesystem::path rel_root = std::filesystem::relative(root);
        ASSERT_TRUE(rel_root.is_relative());
        const CgroupMemoryInfo cg = probe_cgroup_v2_memory(proc_cg, rel_root);
        EXPECT_TRUE(cg.cgroup_limited);
        EXPECT_EQ(cg.limit_bytes, 8ULL * kGiB);
        EXPECT_EQ(cg.available_bytes, 6ULL * kGiB);
    }

    // 9. Limited ancestor with missing or corrupt memory.current fails closed (available == 0).
    {
        ScopedTempDir tmp;
        const auto root = tmp.path() / "cgroup";
        const auto proc_cg = tmp.path() / "proc_cgroup";
        write_text_file(proc_cg, "0::/closed\n");
        write_text_file(root / "closed/memory.max", std::to_string(10ULL * kGiB) + "\n");

        const CgroupMemoryInfo missing_cur = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(missing_cur.cgroup_limited);
        EXPECT_EQ(missing_cur.limit_bytes, 10ULL * kGiB);
        EXPECT_EQ(missing_cur.current_bytes, 10ULL * kGiB);
        EXPECT_EQ(missing_cur.available_bytes, 0ULL);

        write_text_file(root / "closed/memory.current", "corrupt_value\n");
        const CgroupMemoryInfo corrupt_cur = probe_cgroup_v2_memory(proc_cg, root);
        EXPECT_TRUE(corrupt_cur.cgroup_limited);
        EXPECT_EQ(corrupt_cur.limit_bytes, 10ULL * kGiB);
        EXPECT_EQ(corrupt_cur.current_bytes, 10ULL * kGiB);
        EXPECT_EQ(corrupt_cur.available_bytes, 0ULL);
    }

    // 10. read_small_regular_file rejects symlinks (O_NOFOLLOW), directories, and oversized files.
    {
        ScopedTempDir tmp;
        const auto regular = tmp.path() / "data.txt";
        write_text_file(regular, "0123456789");
        EXPECT_EQ(read_small_regular_file(regular, 10U), std::optional<std::string>("0123456789"));
        EXPECT_EQ(read_small_regular_file(regular, 5U), std::nullopt);
        EXPECT_EQ(read_small_regular_file(tmp.path()), std::nullopt);

        const auto sym = tmp.path() / "link.txt";
        std::filesystem::create_symlink(regular, sym);
        EXPECT_EQ(read_small_regular_file(sym), std::nullopt);
    }
}

TEST(HostMemoryBudgetTest, ComputesOsReserveClampRlimitMemlockAndLiveProbe) {
    constexpr uint64_t kInf = std::numeric_limits<uint64_t>::max();
    const CgroupMemoryInfo no_cg{};

    // Below 20 GiB -> 2 GiB OS reserve floor.
    const ProcMemInfo small_mem{.mem_total_bytes = 16ULL * kGiB,
                                .mem_available_bytes = 12ULL * kGiB,
                                .cma_total_bytes = 0ULL,
                                .cma_free_bytes = 0ULL,
                                .valid = true};
    const auto small_snap = compute_host_memory_budget(small_mem, no_cg, 4ULL * kGiB, 1ULL * kGiB);
    EXPECT_EQ(small_snap.effective_host_total_bytes, 16ULL * kGiB);
    EXPECT_EQ(small_snap.effective_host_avail_bytes, 12ULL * kGiB);
    EXPECT_EQ(small_snap.os_ram_reserve_bytes, 2ULL * kGiB);
    EXPECT_EQ(small_snap.max_pinned_ram_budget_bytes, 10ULL * kGiB);
    EXPECT_EQ(small_snap.rlimit_memlock_remaining_bytes, 3ULL * kGiB);
    EXPECT_EQ(small_snap.max_mlock_budget_bytes, 3ULL * kGiB);

    // At 32 GiB -> 3.2 GiB OS reserve (10% linear range).
    const ProcMemInfo mid_mem{.mem_total_bytes = 32ULL * kGiB,
                              .mem_available_bytes = 24ULL * kGiB,
                              .cma_total_bytes = 0ULL,
                              .cma_free_bytes = 0ULL,
                              .valid = true};
    const auto mid_snap = compute_host_memory_budget(mid_mem, no_cg, kInf, 512ULL * kMiB);
    const uint64_t expected_32g_reserve = (32ULL * kGiB) / 10ULL;
    EXPECT_EQ(mid_snap.os_ram_reserve_bytes, expected_32g_reserve);
    EXPECT_EQ(mid_snap.max_pinned_ram_budget_bytes, 24ULL * kGiB - expected_32g_reserve);
    EXPECT_EQ(mid_snap.rlimit_memlock_remaining_bytes, kInf);
    EXPECT_EQ(mid_snap.max_mlock_budget_bytes, mid_snap.max_pinned_ram_budget_bytes);

    // At 128 GiB -> 8 GiB OS reserve cap; also test VmLck > RLIMIT_MEMLOCK saturation.
    const ProcMemInfo big_mem{.mem_total_bytes = 128ULL * kGiB,
                              .mem_available_bytes = 100ULL * kGiB,
                              .cma_total_bytes = 0ULL,
                              .cma_free_bytes = 0ULL,
                              .valid = true};
    const auto big_snap = compute_host_memory_budget(big_mem, no_cg, 1ULL * kGiB, 2ULL * kGiB);
    EXPECT_EQ(big_snap.os_ram_reserve_bytes, 8ULL * kGiB);
    EXPECT_EQ(big_snap.max_pinned_ram_budget_bytes, 92ULL * kGiB);
    EXPECT_EQ(big_snap.rlimit_memlock_remaining_bytes, 0ULL);
    EXPECT_EQ(big_snap.max_mlock_budget_bytes, 0ULL);

    // Cgroup tightens effective_host_total and effective_host_avail (reducing OS reserve to 2 GiB).
    const CgroupMemoryInfo tight_cg{.cgroup_limited = true,
                                    .limit_bytes = 16ULL * kGiB,
                                    .current_bytes = 6ULL * kGiB,
                                    .inactive_file_bytes = 0ULL,
                                    .available_bytes = 10ULL * kGiB};
    const auto cg_snap = compute_host_memory_budget(big_mem, tight_cg, kInf, 0ULL);
    EXPECT_EQ(cg_snap.effective_host_total_bytes, 16ULL * kGiB);
    EXPECT_EQ(cg_snap.effective_host_avail_bytes, 10ULL * kGiB);
    EXPECT_EQ(cg_snap.os_ram_reserve_bytes, 2ULL * kGiB);
    EXPECT_EQ(cg_snap.max_pinned_ram_budget_bytes, 8ULL * kGiB);

    // Live host probe smoke check.
    const HostMemorySnapshot live = probe_host_memory();
    EXPECT_TRUE(live.meminfo.valid);
    EXPECT_GT(live.effective_host_total_bytes, 0ULL);
    EXPECT_LE(live.effective_host_avail_bytes, live.effective_host_total_bytes);
    EXPECT_GE(live.os_ram_reserve_bytes, 2ULL * kGiB);
    EXPECT_LE(live.os_ram_reserve_bytes, 8ULL * kGiB);
}

// ============================================================================
// 3. HostPinnedBudgetTracker & HostPinnedBlock (CMA/THP smaps + accounting + concurrency)
// ============================================================================

TEST(HostPinnedCmaSmapsTest, TokenMatcherAndMadvNohugepageViaProcSelfSmaps) {
    // Verify exact whitespace-delimited token matching (never substring!).
    EXPECT_TRUE(vmflags_line_has_token("VmFlags: rd wr mr mw me ac sd nh", "nh"));
    EXPECT_TRUE(vmflags_line_has_token("VmFlags: nh rd wr", "nh"));
    EXPECT_FALSE(vmflags_line_has_token("VmFlags: rd wr mr mw nhx anh", "nh"));
    EXPECT_FALSE(vmflags_line_has_token("Size: 2048 kB", "nh"));

    // 1. cma_free_bytes > 0 -> 2 MiB aligned, MADV_NOHUGEPAGE applied, smaps has "nh".
    {
        HostPinnedBudgetTracker tracker(64ULL * kMiB, 0ULL, []() { return 2862116ULL * kKiB; });
        const size_t logical = static_cast<size_t>(2ULL * kMiB + 123ULL);
        auto res = tracker.reserve(logical);
        ASSERT_TRUE(res.ok()) << res.error;
        ASSERT_EQ(res.status, WI_OK);

        const HostPinnedBlock& block = *res.block;
        EXPECT_TRUE(static_cast<bool>(block));
        EXPECT_NE(block.data(), nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(block.data()) % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(block.logical_size(), logical);
        EXPECT_EQ(block.mapped_size(), static_cast<size_t>(align_up_u64(logical, kPageAlign4K)));
        EXPECT_TRUE(block.nohugepage_applied());

        const auto has_nh = smaps_has_vmflag(block.data(), "nh");
        ASSERT_TRUE(has_nh.has_value()) << "VMA not found in /proc/self/smaps";
        EXPECT_TRUE(*has_nh);
    }

    // 2. cma_free_bytes == 0 -> nohugepage_applied == false, smaps does NOT contain "nh".
    {
        HostPinnedBudgetTracker tracker(64ULL * kMiB, 0ULL, []() { return 0ULL; });
        auto res = tracker.reserve(static_cast<size_t>(2ULL * kMiB));
        ASSERT_TRUE(res.ok()) << res.error;

        const HostPinnedBlock& block = *res.block;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(block.data()) % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(block.mapped_size(), static_cast<size_t>(2ULL * kMiB));
        EXPECT_FALSE(block.nohugepage_applied());

        const auto has_nh = smaps_has_vmflag(block.data(), "nh");
        ASSERT_TRUE(has_nh.has_value()) << "VMA not found in /proc/self/smaps";
        EXPECT_FALSE(*has_nh);
    }

    // 3. Default live CmaFreeProvider path.
    {
        HostPinnedBudgetTracker tracker(16ULL * kMiB);
        auto res = tracker.reserve(static_cast<size_t>(kPageAlign4K));
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.block->mapped_size(), static_cast<size_t>(kPageAlign4K));
    }
}

TEST(HostPinnedAccountingTest, ExactDriverAndMmuOverheadMovesAndPeakReset) {
    HostPinnedBudgetTracker tracker(64ULL * kMiB, 1ULL * kMiB, []() { return 0ULL; });
    EXPECT_EQ(tracker.host_pinned_budget_bytes(), 64ULL * kMiB);
    EXPECT_EQ(tracker.vram_mmu_budget_bytes(), 1ULL * kMiB);

    const size_t logical_a = static_cast<size_t>(1ULL * kMiB + 1ULL);
    const uint64_t mapped_a = align_up_u64(logical_a, kPageAlign4K);
    const uint64_t drv_a = pinned_driver_ram_overhead_bytes(mapped_a);
    const uint64_t mmu_a = pinned_mmu_vram_overhead_bytes(mapped_a);

    auto out_a = tracker.reserve(logical_a);
    ASSERT_TRUE(out_a.ok());
    HostPinnedBlock block_a = std::move(*out_a.block);
    EXPECT_EQ(block_a.driver_ram_overhead_bytes(), drv_a);
    EXPECT_EQ(block_a.mmu_vram_overhead_bytes(), mmu_a);
    EXPECT_EQ(tracker.active_pinned_bytes(), mapped_a);
    EXPECT_EQ(tracker.peak_pinned_bytes(), mapped_a);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), drv_a);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), mmu_a);

    const uint64_t mapped_b = 2ULL * kMiB;
    const uint64_t drv_b = pinned_driver_ram_overhead_bytes(mapped_b);
    const uint64_t mmu_b = pinned_mmu_vram_overhead_bytes(mapped_b);

    auto out_b = tracker.reserve(static_cast<size_t>(mapped_b));
    ASSERT_TRUE(out_b.ok());
    HostPinnedBlock block_b = std::move(*out_b.block);

    EXPECT_EQ(tracker.active_pinned_bytes(), mapped_a + mapped_b);
    EXPECT_EQ(tracker.peak_pinned_bytes(), mapped_a + mapped_b);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), drv_a + drv_b);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), mmu_a + mmu_b);

    // Move-construct leaves source empty and counters unchanged.
    HostPinnedBlock block_a_moved(std::move(block_a));
    EXPECT_FALSE(static_cast<bool>(block_a));
    EXPECT_EQ(block_a.data(), nullptr);
    EXPECT_EQ(block_a.mapped_size(), 0U);
    EXPECT_EQ(tracker.active_pinned_bytes(), mapped_a + mapped_b);

    // Move-assign over an active block releases its previous allocation cleanly.
    block_b = std::move(block_a_moved);
    EXPECT_FALSE(static_cast<bool>(block_a_moved));
    EXPECT_EQ(tracker.active_pinned_bytes(), mapped_a);
    EXPECT_EQ(tracker.peak_pinned_bytes(), mapped_a + mapped_b);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), drv_a);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), mmu_a);

    // reset_peak snaps peak to current active.
    tracker.reset_peak();
    EXPECT_EQ(tracker.peak_pinned_bytes(), mapped_a);

    // Final release returns all active counters strictly to zero; peak preserved until reset.
    block_b.reset();
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_pinned_bytes(), mapped_a);

    tracker.reset_peak();
    EXPECT_EQ(tracker.peak_pinned_bytes(), 0ULL);
}

TEST(HostPinnedLifetimeAndRollbackTest, BlockOutlivesTrackerAndThrowingCmaProviderRollsBack) {
    // 1. HostPinnedBlock outliving a local HostPinnedBudgetTracker (verifies shared state under
    //    ASan with zero UAF).
    HostPinnedBlock surviving_block;
    {
        HostPinnedBudgetTracker local_tracker(16ULL * kMiB, 1ULL * kMiB, []() { return 0ULL; });
        auto res = local_tracker.reserve(static_cast<size_t>(2ULL * kMiB));
        ASSERT_TRUE(res.ok()) << res.error;
        surviving_block = std::move(*res.block);
        EXPECT_EQ(local_tracker.active_pinned_bytes(), 2ULL * kMiB);
    }
    ASSERT_TRUE(static_cast<bool>(surviving_block));
    surviving_block.data()[0] = std::byte{0xAB};
    EXPECT_EQ(surviving_block.data()[0], std::byte{0xAB});
    surviving_block.reset();
    EXPECT_FALSE(static_cast<bool>(surviving_block));

    // 2. Throwing CmaFreeProvider rolls back pending counters and unmaps cleanly (LSan-clean).
    bool should_throw = true;
    const uint64_t block_size = 2ULL * kMiB;
    const uint64_t exact_host_cost = block_size + pinned_driver_ram_overhead_bytes(block_size);
    HostPinnedBudgetTracker tracker(exact_host_cost, 0ULL, [&should_throw]() -> uint64_t {
        if (should_throw) {
            throw std::runtime_error("simulated cma provider failure");
        }
        return 0ULL;
    });

    EXPECT_THROW((void)tracker.reserve(static_cast<size_t>(block_size)), std::runtime_error);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);

    should_throw = false;
    auto ok_res = tracker.reserve(static_cast<size_t>(block_size));
    ASSERT_TRUE(ok_res.ok()) << ok_res.error;
    EXPECT_EQ(tracker.active_pinned_bytes(), block_size);
    EXPECT_EQ(tracker.peak_pinned_bytes(), block_size);
    ok_res.block->reset();
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
}

TEST(HostPinnedAdmissionTest, RejectsInvalidArgsHostBudgetAndMmuBudgetWithoutMutatingCounters) {
    const uint64_t block_size = 4ULL * kMiB;
    const uint64_t block_drv = pinned_driver_ram_overhead_bytes(block_size);
    const uint64_t exact_host_cost = block_size + block_drv;

    HostPinnedBudgetTracker tracker(exact_host_cost - 1ULL, 0ULL, []() { return 0ULL; });

    // logical_size == 0 -> WI_ERR_INVALID_ARG.
    const auto zero_res = tracker.reserve(0U);
    EXPECT_FALSE(zero_res.ok());
    EXPECT_EQ(zero_res.status, WI_ERR_INVALID_ARG);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);

    // logical_size overflow -> WI_ERR_INVALID_ARG.
    const auto ovf_res = tracker.reserve(std::numeric_limits<size_t>::max());
    EXPECT_FALSE(ovf_res.ok());
    EXPECT_EQ(ovf_res.status, WI_ERR_INVALID_ARG);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);

    // Exceeds host pinned budget by 1 byte -> WI_REFUSED_CAPACITY, counters untouched.
    const auto too_big = tracker.reserve(static_cast<size_t>(block_size));
    EXPECT_FALSE(too_big.ok());
    EXPECT_EQ(too_big.status, WI_REFUSED_CAPACITY);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);

    // Raise host budget to exact cost -> first succeeds, second fails and leaves counters intact.
    tracker.set_budgets(exact_host_cost, 0ULL);
    auto first = tracker.reserve(static_cast<size_t>(block_size));
    ASSERT_TRUE(first.ok());
    const uint64_t expected_mmu = pinned_mmu_vram_overhead_bytes(block_size);

    const auto second = tracker.reserve(static_cast<size_t>(kPageAlign4K));
    EXPECT_FALSE(second.ok());
    EXPECT_EQ(second.status, WI_REFUSED_CAPACITY);
    EXPECT_EQ(tracker.active_pinned_bytes(), block_size);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), block_drv);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), expected_mmu);
    first.block->reset();

    // Optional VRAM MMU budget enforcement.
    const uint64_t mmu_2m = pinned_mmu_vram_overhead_bytes(2ULL * kMiB);
    tracker.set_budgets(64ULL * kMiB, mmu_2m);
    auto mmu_ok = tracker.reserve(static_cast<size_t>(2ULL * kMiB));
    ASSERT_TRUE(mmu_ok.ok());
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), mmu_2m);

    const auto mmu_refused = tracker.reserve(static_cast<size_t>(kPageAlign4K));
    EXPECT_FALSE(mmu_refused.ok());
    EXPECT_EQ(mmu_refused.status, WI_REFUSED_CAPACITY);
    EXPECT_EQ(tracker.active_pinned_bytes(), 2ULL * kMiB);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), mmu_2m);
}

TEST(HostPinnedConcurrencyTest, MultiThreadedReserveReleaseReturnsCleanlyToZero) {
    constexpr uint64_t kBlockSize = 64ULL * kKiB;
    const uint64_t single_cost = kBlockSize + pinned_driver_ram_overhead_bytes(kBlockSize);
    // Allow 2 concurrent reservations across 4 threads to exercise both admission and contention.
    const uint64_t host_budget = single_cost * 2ULL;

    HostPinnedBudgetTracker tracker(host_budget, 0ULL, []() { return 0ULL; });
    std::atomic<uint64_t> success_count{0};
    std::atomic<bool> budget_violated{false};

    {
        std::vector<std::jthread> threads;
        threads.reserve(4U);
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                for (int iter = 0; iter < 25; ++iter) {
                    auto outcome = tracker.reserve(static_cast<size_t>(kBlockSize));
                    if (outcome.ok()) {
                        success_count.fetch_add(1U, std::memory_order_relaxed);
                        if (tracker.active_pinned_bytes() > kBlockSize * 2ULL) {
                            budget_violated.store(true, std::memory_order_relaxed);
                        }
                        outcome.block->reset();
                    } else {
                        EXPECT_EQ(outcome.status, WI_REFUSED_CAPACITY);
                    }
                }
            });
        }
    }

    EXPECT_FALSE(budget_violated.load());
    EXPECT_GT(success_count.load(), 0ULL);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);
    EXPECT_GT(tracker.peak_pinned_bytes(), 0ULL);
    EXPECT_LE(tracker.peak_pinned_bytes(), kBlockSize * 2ULL);
}

// ============================================================================
// 4. Hybrid CPU Topology, Multi-CCD LLC, NUMA, and SSE2 DDR bench
// ============================================================================

TEST(CpuTopologyParsersTest, ParsesCpuListsAndSysfsCacheSizes) {
    EXPECT_EQ(parse_cpu_list("0-3,8,10-11\n"), (std::vector<uint32_t>{0, 1, 2, 3, 8, 10, 11}));
    EXPECT_EQ(parse_cpu_list(" 5, 2-4 , 3, 0, 2-2 "), (std::vector<uint32_t>{0, 2, 3, 4, 5}));
    EXPECT_TRUE(parse_cpu_list("").empty());
    EXPECT_TRUE(parse_cpu_list("   \t\n").empty());
    EXPECT_EQ(parse_cpu_list("abc, 1, 5-2, 7-x, 3, , 0-999999"), (std::vector<uint32_t>{1, 3}));

    EXPECT_EQ(parse_sysfs_cache_size("32K\n"), 32ULL * kKiB);
    EXPECT_EQ(parse_sysfs_cache_size("32k"), 32ULL * kKiB);
    EXPECT_EQ(parse_sysfs_cache_size("32M\n"), 32ULL * kMiB);
    EXPECT_EQ(parse_sysfs_cache_size("16m"), 16ULL * kMiB);
    EXPECT_EQ(parse_sysfs_cache_size("1G"), 1ULL * kGiB);
    EXPECT_EQ(parse_sysfs_cache_size("2g"), 2ULL * kGiB);
    EXPECT_EQ(parse_sysfs_cache_size("4096B"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size("4096b"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size("4096"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size(""), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("   "), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("M"), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("abcM"), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("99999999999999999G"), 0ULL);
}

TEST(CpuTopologyFixtureTest, HybridPmuSmtDedupAffinityAndUnderflowGuards) {
    ScopedTempDir tmp;
    const auto& sys = tmp.path();

    // 6 P-cores x 2 SMT = CPUs 0..11, 4 E-cores = CPUs 12..15.
    write_text_file(sys / "devices/system/cpu/online", "0-15\n");
    for (uint32_t core = 0; core < 6U; ++core) {
        const std::string sib =
            std::to_string(core * 2U) + "," + std::to_string(core * 2U + 1U) + "\n";
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(core * 2U)) /
                            "topology/core_cpus_list",
                        sib);
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(core * 2U + 1U)) /
                            "topology/core_cpus_list",
                        sib);
    }
    for (uint32_t cpu = 12U; cpu < 16U; ++cpu) {
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) /
                            "topology/core_cpus_list",
                        std::to_string(cpu) + "\n");
    }
    write_text_file(sys / "devices/cpu_core/cpus", "0-11\n");
    write_text_file(sys / "devices/cpu_atom/cpus", "12-13\n");
    write_text_file(sys / "devices/cpu_lowpower/cpus", "14-15\n");

    // Full affinity: 6P + 4E -> 9 workers [2,4,6,8,10,12,13,14,15].
    CpuTopologyHooks hooks;
    hooks.sys_root = sys;
    hooks.affinity_cpus =
        std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const auto full = probe_cpu_topology(hooks);
    EXPECT_EQ(full.p_cores, 6U);
    EXPECT_EQ(full.e_cores, 4U);
    EXPECT_EQ(full.physical_cores, 10U);
    EXPECT_TRUE(full.is_hybrid);
    EXPECT_EQ(full.worker_cpu_ids, (std::vector<uint32_t>{2, 4, 6, 8, 10, 12, 13, 14, 15}));

    // Affinity intersection (odd SMT threads only on P-cores 0..2 + E-cores 12,13).
    hooks.affinity_cpus = std::vector<uint32_t>{1, 3, 5, 12, 13};
    const auto odd = probe_cpu_topology(hooks);
    EXPECT_EQ(odd.p_cores, 3U);
    EXPECT_EQ(odd.e_cores, 2U);
    EXPECT_EQ(odd.physical_cores, 5U);
    EXPECT_TRUE(odd.is_hybrid);
    EXPECT_EQ(odd.worker_cpu_ids, (std::vector<uint32_t>{3, 5, 12, 13}));

    // Underflow guard: P=0, E=4 -> 3 workers (e_cores[1..3]).
    hooks.affinity_cpus = std::vector<uint32_t>{12, 13, 14, 15};
    const auto p0_e4 = probe_cpu_topology(hooks);
    EXPECT_EQ(p0_e4.p_cores, 0U);
    EXPECT_EQ(p0_e4.e_cores, 4U);
    EXPECT_EQ(p0_e4.worker_cpu_ids, (std::vector<uint32_t>{13, 14, 15}));

    // Underflow guard: P=0, E=1 -> 1 worker (e_cores[0]).
    hooks.affinity_cpus = std::vector<uint32_t>{12};
    const auto p0_e1 = probe_cpu_topology(hooks);
    EXPECT_EQ(p0_e1.p_cores, 0U);
    EXPECT_EQ(p0_e1.e_cores, 1U);
    EXPECT_EQ(p0_e1.worker_cpu_ids, (std::vector<uint32_t>{12}));

    // Underflow guard: P=1, E=0 -> 1 worker (p_cores[0]).
    hooks.affinity_cpus = std::vector<uint32_t>{0, 1};
    const auto p1_e0 = probe_cpu_topology(hooks);
    EXPECT_EQ(p1_e0.p_cores, 1U);
    EXPECT_EQ(p1_e0.e_cores, 0U);
    EXPECT_EQ(p1_e0.worker_cpu_ids, (std::vector<uint32_t>{0}));

    // Underflow guard: P=1, E=3 -> 3 workers (e_cores[0..2]).
    hooks.affinity_cpus = std::vector<uint32_t>{0, 12, 13, 14};
    const auto p1_e3 = probe_cpu_topology(hooks);
    EXPECT_EQ(p1_e3.p_cores, 1U);
    EXPECT_EQ(p1_e3.e_cores, 3U);
    EXPECT_EQ(p1_e3.worker_cpu_ids, (std::vector<uint32_t>{12, 13, 14}));
}

TEST(CpuTopologyFixtureTest, CpuidFallbackHomogeneousFallbackThreadSiblingsAndMultiCcdLlc) {
    ScopedTempDir tmp;
    const auto& sys = tmp.path();

    // 8 physical cores (0..7), no PMU sysfs, using thread_siblings_list fallback, 2 CCDs.
    write_text_file(sys / "devices/system/cpu/online", "0-7\n");
    for (uint32_t cpu = 0; cpu < 8U; ++cpu) {
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) /
                            "topology/thread_siblings_list",
                        std::to_string(cpu) + "\n");

        // Per-core L1 Data, L1 Instruction, bogus L4 Instruction (must be ignored), L2, and
        // per-CCD shared 32M L3 Unified.
        write_cache_index(sys, cpu, 0U, "Data", 1U, "32K", std::to_string(cpu));
        write_cache_index(sys, cpu, 1U, "Instruction", 1U, "32K", std::to_string(cpu));
        write_cache_index(sys, cpu, 2U, "Unified", 2U, "1M", std::to_string(cpu));
        write_cache_index(sys, cpu, 3U, "Unified", 3U, "32M", (cpu < 4U) ? "0-3" : "4-7");
        write_cache_index(sys, cpu, 4U, "Instruction", 4U, "128M", "0-7");
    }
    // Add non-index dir and incomplete index dir on cpu1 to test cache scanner resilience.
    std::filesystem::create_directories(sys / "devices/system/cpu/cpu1/cache/other_dir");
    write_text_file(sys / "devices/system/cpu/cpu1/cache/index9/type", "Unified\n");

    // 1. CPUID hybrid fallback (no PMU sysfs).
    CpuTopologyHooks cpuid_hooks;
    cpuid_hooks.sys_root = sys;
    cpuid_hooks.affinity_cpus = std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    cpuid_hooks.cpuid_has_hybrid = true;
    cpuid_hooks.cpuid_core_type_fn = [](uint32_t cpu_id) {
        return (cpu_id < 4U) ? HybridCoreType::Core : HybridCoreType::Atom;
    };
    const auto cpuid_topo = probe_cpu_topology(cpuid_hooks);
    EXPECT_EQ(cpuid_topo.p_cores, 4U);
    EXPECT_EQ(cpuid_topo.e_cores, 4U);
    EXPECT_EQ(cpuid_topo.physical_cores, 8U);
    EXPECT_TRUE(cpuid_topo.is_hybrid);
    EXPECT_EQ(cpuid_topo.worker_cpu_ids, (std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(cpuid_topo.cpu_llc_bytes, 64ULL * kMiB);
    EXPECT_EQ(cpuid_topo.numa_node_count, 1U);

    // 2. Homogeneous fallback + 2 NUMA nodes.
    write_text_file(sys / "devices/system/node/online", "0-1\n");
    CpuTopologyHooks homo_hooks;
    homo_hooks.sys_root = sys;
    homo_hooks.affinity_cpus = std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    homo_hooks.cpuid_has_hybrid = false;
    const auto homo_topo = probe_cpu_topology(homo_hooks);
    EXPECT_EQ(homo_topo.p_cores, 8U);
    EXPECT_EQ(homo_topo.e_cores, 0U);
    EXPECT_FALSE(homo_topo.is_hybrid);
    EXPECT_EQ(homo_topo.cpu_llc_bytes, 64ULL * kMiB);
    EXPECT_EQ(homo_topo.numa_node_count, 2U);

    // 3. PCI NUMA node lookup (uppercase hex normalized to lowercase, UMA -1, traversal guard).
    write_text_file(sys / "bus/pci/devices/0000:0a:00.0/numa_node", "1\n");
    write_text_file(sys / "bus/pci/devices/0000:0b:00.0/numa_node", "-1\n");
    EXPECT_EQ(read_pci_numa_node("0000:0A:00.0", sys), 1);
    EXPECT_EQ(read_pci_numa_node(" 0000:0a:00.0 ", sys), 1);
    EXPECT_EQ(read_pci_numa_node("0000:0B:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:ff:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("", sys), -1);
    EXPECT_EQ(read_pci_numa_node(".", sys), -1);
    EXPECT_EQ(read_pci_numa_node("../0000:0a:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:0a:00.0/../../etc", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:0a:00.0\\bad", sys), -1);
}

TEST(CpuTopologyFixtureTest, ExercisesLiveCpuidFallbackAndMissingSysfsFiles) {
    const CpuTopologyInfo live = probe_cpu_topology();
    ASSERT_FALSE(live.worker_cpu_ids.empty());
    const uint32_t live_cpu = live.worker_cpu_ids.front();

    // 1. Temp sysfs without PMU files and cpuid_has_hybrid == std::nullopt exercises
    //    query_cpuid_has_hybrid().
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_text_file(sys / "devices/system/cpu/online", std::to_string(live_cpu) + "\n");

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{live_cpu};
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 1U);
        EXPECT_EQ(topo.p_cores + topo.e_cores, 1U);
        EXPECT_EQ(topo.worker_cpu_ids, std::vector<uint32_t>{live_cpu});
    }

    // 2. Temp sysfs without PMU files, cpuid_has_hybrid == true, empty cpuid_core_type_fn, and
    //    affinity_cpus = {live_cpu} exercises query_cpuid_core_type_on_cpu() and
    //    ScopedAffinityRestore cleanly on any Linux x86-64 host.
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_text_file(sys / "devices/system/cpu/online", std::to_string(live_cpu) + "\n");

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{live_cpu};
        hooks.cpuid_has_hybrid = true;
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 1U);
        EXPECT_EQ(topo.p_cores + topo.e_cores, 1U);
        EXPECT_EQ(topo.worker_cpu_ids, std::vector<uint32_t>{live_cpu});
    }

    // 3. Temp sysfs missing online, topology, and shared_cpu_list (marks {cpu_id} only), plus a
    //    CPU missing cache directory altogether.
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_cache_index(sys, 1U, 3U, "Unified", 3U, "16M", std::nullopt);
        write_cache_index(sys, 2U, 3U, "Unified", 3U, "16M", std::nullopt);

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{0U, 1U, 2U, 3U};
        hooks.cpuid_has_hybrid = false;
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 4U);
        EXPECT_EQ(topo.p_cores, 4U);
        EXPECT_EQ(topo.e_cores, 0U);
        EXPECT_EQ(topo.worker_cpu_ids, (std::vector<uint32_t>{1U, 2U, 3U}));
        EXPECT_EQ(topo.cpu_llc_bytes, 32ULL * kMiB);
    }
}

TEST(CpuTopologyLiveAndDdrBenchTest, LiveProbeWorkingSetAndFastSse2DdrBench) {
    const CpuTopologyInfo live = probe_cpu_topology();
    EXPECT_GE(live.physical_cores, 1U);
    EXPECT_EQ(live.p_cores + live.e_cores, live.physical_cores);
    EXPECT_FALSE(live.worker_cpu_ids.empty());
    EXPECT_GE(live.numa_node_count, 1U);

    // compute_ddr_bench_working_set_bytes edge cases.
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 32ULL * kGiB), 96ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(16ULL * kMiB, 32ULL * kGiB), 64ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(128ULL * kMiB, 64ULL * kGiB), 256ULL * kMiB);
    EXPECT_EQ(
        compute_ddr_bench_working_set_bytes(std::numeric_limits<uint64_t>::max(), 64ULL * kGiB),
        256ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 256ULL * kMiB), 32ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 8ULL * kMiB), 0ULL);

    // Degenerate measure_cpu_ddr_bw_gbs inputs.
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs({}, 32ULL * kMiB, 32ULL * kGiB), 0.0);
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs(live.worker_cpu_ids, 32ULL * kMiB, 0ULL, 64ULL), 0.0);
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs(live.worker_cpu_ids, 32ULL * kMiB, 0ULL, 0ULL), 0.0);

    // Fast SSE2 DDR microbenchmark smoke tests exercising both single-NUMA dynamic work-stealing
    // and multi-NUMA static slice paths with small 4 MiB override (< 2 ms even under ASan).
    const size_t bench_threads = std::min<size_t>(live.worker_cpu_ids.size(), 2U);
    const std::span<const uint32_t> workers(live.worker_cpu_ids.data(), bench_threads);
    const double bw_dynamic_gbs = measure_cpu_ddr_bw_gbs(workers, 0ULL, 0ULL, 4ULL * kMiB, 1U);
    EXPECT_TRUE(std::isfinite(bw_dynamic_gbs));
    EXPECT_GT(bw_dynamic_gbs, 0.0);

    const double bw_static_gbs = measure_cpu_ddr_bw_gbs(workers, 0ULL, 0ULL, 4ULL * kMiB, 2U);
    EXPECT_TRUE(std::isfinite(bw_static_gbs));
    EXPECT_GT(bw_static_gbs, 0.0);
}

// ============================================================================
// 5. Roofline math, Desktop/Headless, Full 8-GPU 16-96 GB Tier Matrix, CLI/Formatters
// ============================================================================

TEST(RooflineAndClassificationTest, TensorBurstCeilingsAndDesktopVsHeadless) {
    // Brand + name fallback classification (telemetry only).
    EXPECT_TRUE(classify_is_geforce(kNvmlBrandGeForce, "Unknown GPU"));
    EXPECT_FALSE(classify_is_geforce(17U, "NVIDIA GeForce RTX 5090"));
    EXPECT_TRUE(classify_is_geforce(kNvmlBrandUnknown, "NVIDIA GeForce RTX 5060 Ti"));
    EXPECT_FALSE(classify_is_geforce(kNvmlBrandUnknown, "NVIDIA RTX PRO 6000"));
    EXPECT_TRUE(classify_is_geforce(std::nullopt, "NVIDIA GeForce RTX 5090"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA RTX PRO 6000"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA GeForce RTX PRO"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA Blackwell"));

    // Measured Tensor Core ceilings derived from synthetic MMA bursts (brand-agnostic).
    // Half-rate BF16 sample: 206.4 TOPS INT8, 51.6 TFLOPS BF16 over 1.5 ms.
    const auto half_rate = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 206.4e12 * 1.5e-3,
        .bf16_ops = 51.6e12 * 1.5e-3,
        .int8_ns = 1.5e6,
        .bf16_ns = 1.5e6,
    });
    EXPECT_NEAR(half_rate.bf16_tflops, 51.6, 1e-9);
    EXPECT_NEAR(half_rate.int8_tops, 206.4, 1e-9);
    EXPECT_DOUBLE_EQ(half_rate.fp8_tflops, half_rate.int8_tops);
    EXPECT_DOUBLE_EQ(half_rate.nvfp4_tflops, 2.0 * half_rate.int8_tops);
    EXPECT_NEAR(half_rate.fp8_tflops / half_rate.bf16_tflops, 4.0, 1e-12);

    // Full-rate BF16 sample: 1000.0 TOPS INT8, 500.0 TFLOPS BF16 over 2.0 ms.
    const auto full_rate = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 1000.0e12 * 2.0e-3,
        .bf16_ops = 500.0e12 * 2.0e-3,
        .int8_ns = 2.0e6,
        .bf16_ns = 2.0e6,
    });
    EXPECT_NEAR(full_rate.bf16_tflops, 500.0, 1e-9);
    EXPECT_NEAR(full_rate.int8_tops, 1000.0, 1e-9);
    EXPECT_DOUBLE_EQ(full_rate.fp8_tflops, 1000.0);
    EXPECT_DOUBLE_EQ(full_rate.nvfp4_tflops, 2000.0);
    EXPECT_NEAR(full_rate.fp8_tflops / full_rate.bf16_tflops, 2.0, 1e-12);

    // Degenerate / zero / negative samples return zero without NaN or Inf.
    const auto empty_burst = tensor_ceilings_from_bursts(TensorBurstSample{});
    EXPECT_DOUBLE_EQ(empty_burst.bf16_tflops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.nvfp4_tflops, 0.0);

    const auto partial_burst = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = -1.0,
        .bf16_ops = 100.0e9,
        .int8_ns = 1.0e6,
        .bf16_ns = 1.0e6,
    });
    EXPECT_DOUBLE_EQ(partial_burst.bf16_tflops, 100.0);
    EXPECT_DOUBLE_EQ(partial_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(partial_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(partial_burst.nvfp4_tflops, 0.0);

    const auto zero_ns_burst = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 100.0e9,
        .bf16_ops = 100.0e9,
        .int8_ns = 0.0,
        .bf16_ns = -1.0,
    });
    EXPECT_DOUBLE_EQ(zero_ns_burst.bf16_tflops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.nvfp4_tflops, 0.0);

    // Desktop vs Headless classification.
    const uint64_t total_16g = 16ULL * kGiB;
    EXPECT_TRUE(classify_is_desktop(true, 0U, total_16g, total_16g));
    EXPECT_TRUE(classify_is_desktop(false, 2U, total_16g, total_16g));
    EXPECT_FALSE(classify_is_desktop(false, 0U, total_16g, total_16g - 512ULL * kMiB));

    // NVML unavailable / PID-namespaced fallback at exact 1.1 GiB threshold.
    EXPECT_FALSE(classify_is_desktop(std::nullopt, std::nullopt, total_16g,
                                     total_16g - kDesktopVramFallbackBytes));
    EXPECT_TRUE(classify_is_desktop(std::nullopt, std::nullopt, total_16g,
                                    total_16g - kDesktopVramFallbackBytes - 1ULL));
    EXPECT_TRUE(classify_is_desktop(false, 0U, total_16g, total_16g - 1500ULL * kMiB));
    EXPECT_FALSE(classify_is_desktop(std::nullopt, std::nullopt, total_16g, total_16g + 1ULL));

    // GPU slug normalization check.
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 6000", 97887.0), "rtxpro6000_96g");
    EXPECT_THROW(
        (void)normalize_gpu_slug("NVIDIA RTX 5090", std::numeric_limits<double>::infinity()),
        std::invalid_argument);
}

struct Sm120SkuSpec {
    const char* name;
    uint32_t sm_count;
    uint64_t nominal_vram_bytes;
    uint64_t real_vram_bytes;
    wi_gpu_tier_t expected_tier;
    wi_profile_t expected_profile;
    bool expected_cpu_moe;
    uint64_t expected_cublaslt_bytes;
    uint64_t expected_nominal_graphs_bytes;
    uint64_t expected_real_graphs_bytes;
    bool expected_green_ctx;
    uint32_t expected_p0_sms;
    uint32_t expected_backfill_sms;
    uint32_t expected_p2_quantum_us;
};

class Sm120TierMatrixTest : public ::testing::TestWithParam<Sm120SkuSpec> {};

TEST_P(Sm120TierMatrixTest, VerifiesNominalRealDesktopAndHeadlessBudgets) {
    const Sm120SkuSpec& sku = GetParam();

    struct Variant {
        const char* label;
        uint64_t vram_total;
        uint64_t vram_free;
        uint64_t desktop_reserve;
        uint64_t expected_graphs;
    };

    const std::array<Variant, 4> variants{{
        {"nominal_headless", sku.nominal_vram_bytes, sku.nominal_vram_bytes - 256ULL * kMiB, 0ULL,
         sku.expected_nominal_graphs_bytes},
        {"nominal_desktop", sku.nominal_vram_bytes, sku.nominal_vram_bytes - 1536ULL * kMiB,
         512ULL * kMiB, sku.expected_nominal_graphs_bytes},
        {"real_headless", sku.real_vram_bytes, sku.real_vram_bytes - 256ULL * kMiB, 0ULL,
         sku.expected_real_graphs_bytes},
        {"real_desktop", sku.real_vram_bytes, sku.real_vram_bytes - 1536ULL * kMiB, 256ULL * kMiB,
         sku.expected_real_graphs_bytes},
    }};

    for (const auto& v : variants) {
        SCOPED_TRACE(std::string(sku.name) + "/" + v.label);

        const TierBudgetOutcome outcome =
            compute_tier_budget(TierBudgetInput{.vram_total_bytes = v.vram_total,
                                                .vram_free_bytes = v.vram_free,
                                                .desktop_reserve_bytes = v.desktop_reserve,
                                                .sm_count = sku.sm_count});
        ASSERT_TRUE(outcome.ok());
        ASSERT_EQ(outcome.status, WI_OK);
        const TierBudget& b = *outcome.budget;

        EXPECT_EQ(b.tier, sku.expected_tier);
        EXPECT_EQ(b.tier_default_profile, sku.expected_profile);
        EXPECT_EQ(b.cpu_moe_capable, sku.expected_cpu_moe);

        EXPECT_EQ(b.va_scratch_bytes, 224ULL * kMiB);
        EXPECT_EQ(b.cuda_graphs_pool_bytes, v.expected_graphs);
        EXPECT_EQ(b.cublaslt_workspaces_bytes, sku.expected_cublaslt_bytes);
        EXPECT_EQ(b.base_runtime_overhead_bytes,
                  b.va_scratch_bytes + b.cuda_graphs_pool_bytes + b.cublaslt_workspaces_bytes);

        // Every runtime overhead component must be an exact multiple of 2 MiB.
        EXPECT_EQ(b.va_scratch_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.cuda_graphs_pool_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.cublaslt_workspaces_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.base_runtime_overhead_bytes % kHugePageAlign2M, 0ULL);

        const uint64_t expected_usable = sat_sub_u64(v.vram_free, v.desktop_reserve);
        EXPECT_EQ(b.vram_usable_bytes, expected_usable);
        EXPECT_EQ(b.vram_budget_for_arenas_bytes,
                  sat_sub_u64(expected_usable, b.base_runtime_overhead_bytes));

        // Dynamic pinned MMU overhead is accounted separately on top of base_runtime_overhead.
        const uint64_t dynamic_mmu_16g = pinned_mmu_vram_overhead_bytes(16ULL * kGiB);
        EXPECT_EQ(dynamic_mmu_16g, 32ULL * kMiB);
        EXPECT_GT(b.vram_budget_for_arenas_bytes, dynamic_mmu_16g);

        EXPECT_EQ(b.green_ctx_enabled, sku.expected_green_ctx);
        EXPECT_EQ(b.green_ctx_p0_sms, sku.expected_p0_sms);
        EXPECT_EQ(b.green_ctx_backfill_sms, sku.expected_backfill_sms);
        EXPECT_EQ(b.p2_quantum_us, sku.expected_p2_quantum_us);
    }
}

INSTANTIATE_TEST_SUITE_P(All8Sm120Skus, Sm120TierMatrixTest,
                         ::testing::Values(
                             // 1. RTX 5060 Ti 16 GB (36 SMs): nominal 748 MiB = 224 + 492 + 32
                             Sm120SkuSpec{.name = "RTX_5060_Ti_16GB",
                                          .sm_count = 36U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WI_TIER_16G,
                                          .expected_profile = WI_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 32ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 0U,
                                          .expected_backfill_sms = 36U,
                                          .expected_p2_quantum_us = 700U},
                             // 2. RTX 5070 Ti 16 GB (70 SMs): nominal 780 MiB = 224 + 492 + 64
                             Sm120SkuSpec{.name = "RTX_5070_Ti_16GB",
                                          .sm_count = 70U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WI_TIER_16G,
                                          .expected_profile = WI_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 62U,
                                          .expected_p2_quantum_us = 1200U},
                             // 3. RTX 5080 16 GB (84 SMs): nominal 780 MiB = 224 + 492 + 64
                             Sm120SkuSpec{.name = "RTX_5080_16GB",
                                          .sm_count = 84U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WI_TIER_16G,
                                          .expected_profile = WI_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 76U,
                                          .expected_p2_quantum_us = 1200U},
                             // 4. RTX PRO 4000 24 GB (70 SMs): nominal 1026 MiB = 224 + 738 + 64
                             Sm120SkuSpec{.name = "RTX_PRO_4000_24GB",
                                          .sm_count = 70U,
                                          .nominal_vram_bytes = 24ULL * kGiB,
                                          .real_vram_bytes = 23040ULL * kMiB,
                                          .expected_tier = WI_TIER_24G,
                                          .expected_profile = WI_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 738ULL * kMiB,
                                          .expected_real_graphs_bytes = 692ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 62U,
                                          .expected_p2_quantum_us = 1200U},
                             // 5. RTX PRO 4500 32 GB (82 SMs): nominal 1272 MiB = 224 + 984 + 64
                             Sm120SkuSpec{.name = "RTX_PRO_4500_32GB",
                                          .sm_count = 82U,
                                          .nominal_vram_bytes = 32ULL * kGiB,
                                          .real_vram_bytes = 30720ULL * kMiB,
                                          .expected_tier = WI_TIER_32G,
                                          .expected_profile = WI_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 984ULL * kMiB,
                                          .expected_real_graphs_bytes = 922ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 74U,
                                          .expected_p2_quantum_us = 1200U},
                             // 6. RTX 5090 32 GB (170 SMs): nominal 1272 MiB = 224 + 984 + 64
                             Sm120SkuSpec{.name = "RTX_5090_32GB",
                                          .sm_count = 170U,
                                          .nominal_vram_bytes = 32ULL * kGiB,
                                          .real_vram_bytes = 32607ULL * kMiB,
                                          .expected_tier = WI_TIER_32G,
                                          .expected_profile = WI_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 984ULL * kMiB,
                                          .expected_real_graphs_bytes = 980ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 16U,
                                          .expected_backfill_sms = 154U,
                                          .expected_p2_quantum_us = 1200U},
                             // 7. RTX PRO 5000 48 GB (110 SMs): nominal 1376 MiB = 224 + 1024 + 128
                             Sm120SkuSpec{.name = "RTX_PRO_5000_48GB",
                                          .sm_count = 110U,
                                          .nominal_vram_bytes = 48ULL * kGiB,
                                          .real_vram_bytes = 46080ULL * kMiB,
                                          .expected_tier = WI_TIER_48G,
                                          .expected_profile = WI_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 128ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 1024ULL * kMiB,
                                          .expected_real_graphs_bytes = 1024ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 102U,
                                          .expected_p2_quantum_us = 1200U},
                             // 8. RTX PRO 6000 96 GB (188 SMs): nominal 1376 MiB = 224 + 1024 + 128
                             Sm120SkuSpec{.name = "RTX_PRO_6000_96GB",
                                          .sm_count = 188U,
                                          .nominal_vram_bytes = 96ULL * kGiB,
                                          .real_vram_bytes = 92160ULL * kMiB,
                                          .expected_tier = WI_TIER_96G,
                                          .expected_profile = WI_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 128ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 1024ULL * kMiB,
                                          .expected_real_graphs_bytes = 1024ULL * kMiB,
                                          .expected_green_ctx = true,
                                          .expected_p0_sms = 16U,
                                          .expected_backfill_sms = 172U,
                                          .expected_p2_quantum_us = 1200U}),
                         [](const ::testing::TestParamInfo<Sm120SkuSpec>& param_info) {
                             return std::string(param_info.param.name);
                         });

TEST(TierBudgetEdgeCasesTest, RejectsUnsupportedVramZeroSmsAndChecksBoundaries) {
    // 8 GB RTX 5060 Ti (< 12 GiB usable VRAM) -> WI_ERR_UNSUPPORTED_GPU.
    const auto gpu_8g = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 8ULL * kGiB,
                                                            .vram_free_bytes = 7ULL * kGiB,
                                                            .desktop_reserve_bytes = 0ULL,
                                                            .sm_count = 36U});
    EXPECT_FALSE(gpu_8g.ok());
    EXPECT_EQ(gpu_8g.status, WI_ERR_UNSUPPORTED_GPU);

    // 16 GB card pushed below 12 GiB by desktop_reserve -> WI_ERR_UNSUPPORTED_GPU.
    const auto below_12g = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                               .vram_free_bytes = 12ULL * kGiB,
                                                               .desktop_reserve_bytes = 1ULL,
                                                               .sm_count = 36U});
    EXPECT_FALSE(below_12g.ok());
    EXPECT_EQ(below_12g.status, WI_ERR_UNSUPPORTED_GPU);

    // sm_count == 0 -> WI_ERR_INVALID_ARG.
    const auto zero_sm = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                             .vram_free_bytes = 15ULL * kGiB,
                                                             .desktop_reserve_bytes = 0ULL,
                                                             .sm_count = 0U});
    EXPECT_FALSE(zero_sm.ok());
    EXPECT_EQ(zero_sm.status, WI_ERR_INVALID_ARG);

    // Odd SM counts align backfill_sms down to an even number.
    const auto odd_65 = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                            .vram_free_bytes = 15ULL * kGiB,
                                                            .desktop_reserve_bytes = 0ULL,
                                                            .sm_count = 65U});
    ASSERT_TRUE(odd_65.ok());
    EXPECT_EQ(odd_65.budget->green_ctx_p0_sms, 8U);
    EXPECT_EQ(odd_65.budget->green_ctx_backfill_sms, 56U);

    const auto odd_129 = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 32ULL * kGiB,
                                                             .vram_free_bytes = 30ULL * kGiB,
                                                             .desktop_reserve_bytes = 0ULL,
                                                             .sm_count = 129U});
    ASSERT_TRUE(odd_129.ok());
    EXPECT_EQ(odd_129.budget->green_ctx_p0_sms, 16U);
    EXPECT_EQ(odd_129.budget->green_ctx_backfill_sms, 112U);

    // Tier classification boundaries.
    EXPECT_EQ(classify_gpu_tier(20ULL * kGiB - 1ULL), WI_TIER_16G);
    EXPECT_EQ(classify_gpu_tier(20ULL * kGiB), WI_TIER_24G);
    EXPECT_EQ(classify_gpu_tier(28ULL * kGiB - 1ULL), WI_TIER_24G);
    EXPECT_EQ(classify_gpu_tier(28ULL * kGiB), WI_TIER_32G);
    EXPECT_EQ(classify_gpu_tier(40ULL * kGiB - 1ULL), WI_TIER_32G);
    EXPECT_EQ(classify_gpu_tier(40ULL * kGiB), WI_TIER_48G);
    EXPECT_EQ(classify_gpu_tier(72ULL * kGiB - 1ULL), WI_TIER_48G);
    EXPECT_EQ(classify_gpu_tier(72ULL * kGiB), WI_TIER_96G);
}

TEST(Gddr7BenchBufferTest, ClampsByL2AndAvailableVram) {
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 15ULL * kGiB), 128ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(96ULL * kMiB, 31ULL * kGiB), 384ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(128ULL * kMiB, 90ULL * kGiB), 512ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(200ULL * kMiB, 90ULL * kGiB), 512ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(16ULL * kMiB, 15ULL * kGiB), 128ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB + kKiB, 15ULL * kGiB), 130ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 256ULL * kMiB), 32ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 8ULL * kMiB), 0ULL);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(std::numeric_limits<uint64_t>::max(), 90ULL * kGiB),
              512ULL * kMiB);
}

TEST(ProbeCliAndFormattersTest, ParsesCliNamesAndFormatsTextAndJson) {
    const std::string_view usage = probe_cli_usage();
    EXPECT_NE(usage.find("--device"), std::string_view::npos);
    EXPECT_NE(usage.find("--skip-benchmarks"), std::string_view::npos);
    EXPECT_NE(usage.find("--json"), std::string_view::npos);
    EXPECT_NE(usage.find("--check-sla"), std::string_view::npos);
    EXPECT_NE(usage.find("--help"), std::string_view::npos);

    // Valid CLI parses.
    const auto empty_res = parse_probe_cli_args({});
    ASSERT_TRUE(empty_res.ok());
    EXPECT_EQ(empty_res.options.device_index, 0);
    EXPECT_FALSE(empty_res.options.skip_benchmarks);
    EXPECT_FALSE(empty_res.options.json);
    EXPECT_FALSE(empty_res.options.check_sla);
    EXPECT_FALSE(empty_res.options.show_help);

    const std::array<std::string_view, 1> help_args{"-h"};
    const auto help_res = parse_probe_cli_args(help_args);
    ASSERT_TRUE(help_res.ok());
    EXPECT_TRUE(help_res.options.show_help);

    const std::array<std::string_view, 5> full_args{"--device", "2", "--skip-benchmarks", "--json",
                                                    "--check-sla"};
    const auto full_res = parse_probe_cli_args(full_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.device_index, 2);
    EXPECT_TRUE(full_res.options.skip_benchmarks);
    EXPECT_TRUE(full_res.options.json);
    EXPECT_TRUE(full_res.options.check_sla);

    // Invalid CLI arguments.
    const std::array<std::string_view, 1> missing_dev{"--device"};
    EXPECT_FALSE(parse_probe_cli_args(missing_dev).ok());
    const std::array<std::string_view, 2> empty_dev{"--device", ""};
    EXPECT_FALSE(parse_probe_cli_args(empty_dev).ok());
    const std::array<std::string_view, 2> bad_dev{"--device", "abc"};
    EXPECT_FALSE(parse_probe_cli_args(bad_dev).ok());
    const std::array<std::string_view, 2> neg_dev{"--device", "-1"};
    EXPECT_FALSE(parse_probe_cli_args(neg_dev).ok());
    const std::array<std::string_view, 1> unknown_flag{"--bogus"};
    const auto bad_flag_res = parse_probe_cli_args(unknown_flag);
    EXPECT_FALSE(bad_flag_res.ok());
    EXPECT_TRUE(bad_flag_res.show_usage);

    // Enum name tables (using only UBSan-valid enum bit-range values).
    EXPECT_EQ(wi_status_name(WI_OK), "WI_OK");
    EXPECT_EQ(wi_status_name(WI_ERR_INVALID_ARG), "WI_ERR_INVALID_ARG");
    EXPECT_EQ(wi_status_name(WI_ERR_STRUCT_SIZE), "WI_ERR_STRUCT_SIZE");
    EXPECT_EQ(wi_status_name(WI_ERR_CUDA), "WI_ERR_CUDA");
    EXPECT_EQ(wi_status_name(WI_ERR_UNSUPPORTED_GPU), "WI_ERR_UNSUPPORTED_GPU");
    EXPECT_EQ(wi_status_name(WI_ERR_OUT_OF_MEMORY), "WI_ERR_OUT_OF_MEMORY");
    EXPECT_EQ(wi_status_name(WI_REFUSED_CAPACITY), "WI_REFUSED_CAPACITY");
    EXPECT_EQ(wi_status_name(WI_ERR_INTERNAL), "WI_ERR_INTERNAL");

    EXPECT_EQ(wi_tier_name(WI_TIER_UNKNOWN), "UNKNOWN");
    EXPECT_EQ(wi_tier_name(WI_TIER_16G), "16G");
    EXPECT_EQ(wi_tier_name(WI_TIER_24G), "24G");
    EXPECT_EQ(wi_tier_name(WI_TIER_32G), "32G");
    EXPECT_EQ(wi_tier_name(WI_TIER_48G), "48G");
    EXPECT_EQ(wi_tier_name(WI_TIER_96G), "96G");
    EXPECT_EQ(wi_tier_name(static_cast<wi_gpu_tier_t>(7)), "UNKNOWN");

    EXPECT_EQ(wi_profile_name(WI_PROFILE_HYBRID_ELASTIC), "HYBRID_ELASTIC");
    EXPECT_EQ(wi_profile_name(WI_PROFILE_FULL_RESIDENT), "FULL_RESIDENT");

    EXPECT_EQ(wi_cpu_isa_name(WI_CPU_ISA_SSE2), "SSE2");
    EXPECT_EQ(wi_cpu_isa_name(WI_CPU_ISA_AVX2), "AVX2");
    EXPECT_EQ(wi_cpu_isa_name(WI_CPU_ISA_AVX2_VNNI), "AVX2+VNNI");
    EXPECT_EQ(wi_cpu_isa_name(static_cast<wi_cpu_isa_t>(3)), "UNKNOWN");

    // Formatters (text + JSON) on populated result with cgroup_limited=1 & unlimited memlock.
    wi_prober_result_t res{};
    res.struct_size = static_cast<uint32_t>(sizeof(wi_prober_result_t));
    res.device_index = 0;
    copy_cstr_field(res.gpu_name, "NVIDIA GeForce RTX 5060 Ti");
    copy_cstr_field(res.gpu_slug, "rtx5060ti_16g");
    copy_cstr_field(res.pci_bus_id, "0000:01:00.0");
    copy_cstr_field(res.cuda_version, "13.1");
    copy_cstr_field(res.driver_version, "595.112.07");
    copy_cstr_field(res.cpu_model, "Intel Core Ultra 7 265K");
    res.compute_major = 12U;
    res.compute_minor = 0U;
    res.sm_count = 36U;
    res.is_geforce = 1U;
    res.is_desktop = 1U;
    res.nvml_available = 1U;
    res.gpu_numa_node = 0;
    res.numa_node_count = 1U;
    res.sm_clock_rated_mhz = 2572U;
    res.sm_clock_mhz = 2800U;
    res.nvml_max_sm_clock_mhz = 3090U;
    res.nvml_active_sm_clock_mhz = 2800U;
    res.pcie_curr_gen = 5U;
    res.pcie_curr_width = 8U;
    res.pcie_max_gen = 5U;
    res.pcie_max_width = 8U;
    res.tier = WI_TIER_16G;
    res.tier_default_profile = WI_PROFILE_HYBRID_ELASTIC;
    res.cpu_moe_capable = 1U;
    res.green_ctx_enabled = 0U;
    res.green_ctx_p0_sms = 0U;
    res.green_ctx_backfill_sms = 36U;
    res.p2_quantum_us = 700U;
    res.benchmarks_skipped = 0U;
    res.cpu_isa = WI_CPU_ISA_AVX2_VNNI;
    res.cpu_physical_cores = 10U;
    res.cpu_p_cores = 6U;
    res.cpu_e_cores = 4U;
    res.cpu_worker_count = 3U;
    res.cpu_is_hybrid = 1U;
    res.worker_cpu_ids[0] = 2U;
    res.worker_cpu_ids[1] = 4U;
    res.worker_cpu_ids[2] = 12U;
    res.cma_nohugepage_required = 1U;
    res.cgroup_limited = 1U;
    res.l2_cache_bytes = 32ULL * kMiB;
    res.vram_total_bytes = 16ULL * kGiB;
    res.vram_free_bytes = 14ULL * kGiB;
    res.vram_usable_bytes = 14ULL * kGiB;
    res.va_scratch_bytes = 224ULL * kMiB;
    res.cuda_graphs_pool_bytes = 492ULL * kMiB;
    res.cublaslt_workspaces_bytes = 32ULL * kMiB;
    res.base_runtime_overhead_bytes = 748ULL * kMiB;
    res.vram_budget_for_arenas_bytes = 14ULL * kGiB - 748ULL * kMiB;
    res.cpu_llc_bytes = 30ULL * kMiB;
    res.host_mem_total_bytes = 32ULL * kGiB;
    res.host_mem_available_bytes = 24ULL * kGiB;
    res.cma_free_bytes = 2862116ULL * kKiB;
    res.cgroup_limit_bytes = 24ULL * kGiB;
    res.cgroup_current_bytes = 6ULL * kGiB;
    res.cgroup_inactive_file_bytes = 1ULL * kGiB;
    res.cgroup_available_bytes = 19ULL * kGiB;
    res.effective_host_total_bytes = 24ULL * kGiB;
    res.effective_host_avail_bytes = 19ULL * kGiB;
    res.os_ram_reserve_bytes = (24ULL * kGiB) / 10ULL;
    res.max_pinned_ram_budget_bytes = 19ULL * kGiB - res.os_ram_reserve_bytes;
    res.rlimit_memlock_bytes = std::numeric_limits<uint64_t>::max();
    res.vm_lck_bytes = 0ULL;
    res.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    res.max_mlock_budget_bytes = res.max_pinned_ram_budget_bytes;
    res.gddr7_bw_gbs = 424.0;
    res.ddr_bw_gbs = 78.4;
    res.pcie_h2d_gbs = 26.2;
    res.pcie_d2h_gbs = 25.9;
    res.bf16_tflops = 51.6096;
    res.fp8_tflops = 206.4384;
    res.int8_tops = 206.4384;
    res.nvfp4_tflops = 412.8768;
    res.probe_duration_ms = 34.5;

    const std::string text = format_probe_result_text(res);
    EXPECT_NE(text.find("NVIDIA GeForce RTX 5060 Ti"), std::string::npos);
    EXPECT_NE(text.find("SM sustained=2800 MHz, rated=2572 MHz"), std::string::npos);
    EXPECT_NE(text.find("cgroup v2: limited=yes"), std::string::npos);
    EXPECT_NE(text.find("RLIMIT_MEMLOCK=unlimited"), std::string::npos);
    EXPECT_NE(text.find("Workers: 3 [2, 4, 12]"), std::string::npos);
    EXPECT_NE(text.find("Empirical Roofline (measured):"), std::string::npos);
    EXPECT_NE(text.find("Measured Tensor Rate: BF16=512 ops/SM/clk, INT8=2048 ops/SM/clk"),
              std::string::npos);

    const auto parsed = nlohmann::json::parse(probe_result_to_json(res));
    EXPECT_EQ(parsed.at("gpu_slug").get<std::string>(), "rtx5060ti_16g");
    EXPECT_EQ(parsed.at("sm_clock_rated_mhz").get<uint32_t>(), 2572U);
    EXPECT_EQ(parsed.at("sm_clock_mhz").get<uint32_t>(), 2800U);
    EXPECT_FALSE(parsed.contains("sm_clock_khz"));
    EXPECT_EQ(parsed.at("tier").get<std::string>(), "16G");
    EXPECT_EQ(parsed.at("tier_default_profile").get<std::string>(), "HYBRID_ELASTIC");
    EXPECT_EQ(parsed.at("cpu_isa").get<std::string>(), "AVX2+VNNI");
    EXPECT_TRUE(parsed.at("cma_nohugepage_required").get<bool>());
    EXPECT_TRUE(parsed.at("cgroup_limited").get<bool>());
    EXPECT_EQ(parsed.at("worker_cpu_ids").get<std::vector<uint32_t>>(),
              (std::vector<uint32_t>{2U, 4U, 12U}));

    ASSERT_TRUE(parsed.at("prober_roofline").is_object());
    const auto& rl_json = parsed.at("prober_roofline");
    const std::set<std::string> expected_roofline_keys{
        "gddr7_bw_gbs", "ddr_bw_gbs",     "pcie_h2d_gbs",  "pcie_d2h_gbs",
        "bf16_tflops",  "fp8_tflops",     "int8_tops",     "nvfp4_tflops",
        "sm_clock_mhz", "l2_cache_bytes", "cpu_llc_bytes", "probe_duration_ms",
    };
    EXPECT_EQ(object_keys(rl_json), expected_roofline_keys);

    const ProberRoofline rl = prober_roofline_from_result(res);
    EXPECT_DOUBLE_EQ(rl_json.at("gddr7_bw_gbs").get<double>(), rl.gddr7_bw_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("ddr_bw_gbs").get<double>(), rl.ddr_bw_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("pcie_h2d_gbs").get<double>(), rl.pcie_h2d_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("pcie_d2h_gbs").get<double>(), rl.pcie_d2h_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("bf16_tflops").get<double>(), rl.bf16_tflops);
    EXPECT_DOUBLE_EQ(rl_json.at("fp8_tflops").get<double>(), rl.fp8_tflops);
    EXPECT_DOUBLE_EQ(rl_json.at("int8_tops").get<double>(), rl.int8_tops);
    EXPECT_DOUBLE_EQ(rl_json.at("nvfp4_tflops").get<double>(), rl.nvfp4_tflops);
    EXPECT_EQ(rl_json.at("sm_clock_mhz").get<uint32_t>(), rl.sm_clock_mhz);
    EXPECT_EQ(rl_json.at("l2_cache_bytes").get<uint64_t>(), rl.l2_cache_bytes);
    EXPECT_EQ(rl_json.at("cpu_llc_bytes").get<uint64_t>(), rl.cpu_llc_bytes);
    EXPECT_DOUBLE_EQ(rl_json.at("probe_duration_ms").get<double>(), rl.probe_duration_ms);

    // Alternate formatter branches: cgroup_limited=0, benchmarks_skipped=1, 0 workers, RTX PRO,
    // Headless, finite memlock.
    wi_prober_result_t alt{};
    alt.is_geforce = 0U;
    alt.is_desktop = 0U;
    alt.nvml_available = 0U;
    alt.cpu_moe_capable = 0U;
    alt.green_ctx_enabled = 1U;
    alt.benchmarks_skipped = 1U;
    alt.cpu_is_hybrid = 0U;
    alt.cpu_worker_count = 0U;
    alt.cma_nohugepage_required = 0U;
    alt.cgroup_limited = 0U;
    alt.sm_count = 36U;
    alt.sm_clock_rated_mhz = 2617U;
    alt.sm_clock_mhz = 0U;
    alt.rlimit_memlock_bytes = 64ULL * kMiB;
    alt.rlimit_memlock_remaining_bytes = 64ULL * kMiB;
    const std::string alt_text = format_probe_result_text(alt);
    EXPECT_NE(alt_text.find("RTX PRO, Headless, NVML=no"), std::string::npos);
    EXPECT_NE(alt_text.find("SM sustained=0 MHz, rated=2617 MHz"), std::string::npos);
    EXPECT_NE(alt_text.find("Workers: 0 [none]"), std::string::npos);
    EXPECT_NE(alt_text.find("cgroup v2: limited=no"), std::string::npos);
    EXPECT_NE(alt_text.find("Empirical Roofline (benchmarks skipped):"), std::string::npos);
    EXPECT_EQ(alt_text.find("Measured Tensor Rate:"), std::string::npos);
}

TEST(ProbeCliRunnerTest, HandlesHelpInvalidArgsErrorsFormattingAndSla) {
    // 1. --help exits 0 and prints usage.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--help"};
        const int rc = run_probe_cli(
            args, [](const wi_prober_options_t*, wi_prober_result_t*) { return WI_ERR_INTERNAL; },
            out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(out.str(), probe_cli_usage());
        EXPECT_TRUE(err.str().empty());
    }

    // 2. Unknown arg exits 1 and writes error + usage to err.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--bogus"};
        const int rc = run_probe_cli(args, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("unknown argument '--bogus'"), std::string::npos);
        EXPECT_NE(err.str().find("Usage:"), std::string::npos);
    }

    // 3. Invalid --device value exits 1 and writes error without usage.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 2> args{"--device", "-1"};
        const int rc = run_probe_cli(args, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("--device must be >= 0"), std::string::npos);
        EXPECT_EQ(err.str().find("Usage:"), std::string::npos);
    }

    // 4. Null run_fn exits 1 with error.
    {
        std::ostringstream out;
        std::ostringstream err;
        const int rc = run_probe_cli({}, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("null"), std::string::npos);
    }

    // 5. Stub run_fn returning WI_ERR_UNSUPPORTED_GPU exits 1 and prints status name.
    {
        std::ostringstream out;
        std::ostringstream err;
        const int rc = run_probe_cli(
            {},
            [](const wi_prober_options_t* opts, wi_prober_result_t* res) {
                EXPECT_NE(opts, nullptr);
                EXPECT_NE(res, nullptr);
                return WI_ERR_UNSUPPORTED_GPU;
            },
            out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("WI_ERR_UNSUPPORTED_GPU"), std::string::npos);
    }

    auto make_stub = [](double duration_ms, wi_prober_options_t* captured_opts) -> ProbeRunFn {
        return
            [duration_ms, captured_opts](const wi_prober_options_t* opts, wi_prober_result_t* res) {
                if (captured_opts != nullptr && opts != nullptr) {
                    *captured_opts = *opts;
                }
                copy_cstr_field(res->gpu_name, "NVIDIA GeForce RTX 5060 Ti");
                copy_cstr_field(res->gpu_slug, "rtx5060ti_16g");
                copy_cstr_field(res->pci_bus_id, "0000:01:00.0");
                copy_cstr_field(res->cuda_version, "13.1");
                copy_cstr_field(res->driver_version, "595.112.07");
                copy_cstr_field(res->cpu_model, "Test CPU");
                res->device_index = opts->device_index;
                res->tier = WI_TIER_16G;
                res->tier_default_profile = WI_PROFILE_HYBRID_ELASTIC;
                res->cpu_isa = WI_CPU_ISA_AVX2_VNNI;
                res->benchmarks_skipped =
                    ((opts->flags & WI_PROBER_FLAG_SKIP_BENCHMARKS) != 0U) ? 1U : 0U;
                res->probe_duration_ms = duration_ms;
                return WI_OK;
            };
    };

    // 6. Stub run_fn returning WI_OK with probe_duration_ms = 42.5: text, --json, and --check-sla.
    {
        std::ostringstream out;
        std::ostringstream err;
        wi_prober_options_t captured{};
        const std::array<std::string_view, 1> args{"--check-sla"};
        const int rc = run_probe_cli(args, make_stub(42.5, &captured), out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(captured.struct_size, static_cast<uint32_t>(sizeof(wi_prober_options_t)));
        EXPECT_EQ(captured.device_index, 0);
        EXPECT_EQ(captured.flags, WI_PROBER_FLAG_NONE);
        EXPECT_NE(out.str().find("NVIDIA GeForce RTX 5060 Ti"), std::string::npos);
        EXPECT_TRUE(err.str().empty());
    }
    {
        std::ostringstream out;
        std::ostringstream err;
        wi_prober_options_t captured{};
        const std::array<std::string_view, 5> args{"--device", "2", "--skip-benchmarks", "--json",
                                                   "--check-sla"};
        const int rc = run_probe_cli(args, make_stub(42.5, &captured), out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(captured.device_index, 2);
        EXPECT_EQ(captured.flags, WI_PROBER_FLAG_SKIP_BENCHMARKS);
        EXPECT_TRUE(err.str().empty());
        const auto parsed = nlohmann::json::parse(out.str());
        EXPECT_EQ(parsed.at("device_index").get<int>(), 2);
        EXPECT_EQ(parsed.at("gpu_slug").get<std::string>(), "rtx5060ti_16g");
        EXPECT_TRUE(parsed.at("benchmarks_skipped").get<bool>());
        EXPECT_DOUBLE_EQ(parsed.at("probe_duration_ms").get<double>(), 42.5);
    }

    // 7. --check-sla fails at exact SLA boundary (150.0 ms) and above (150.5 ms).
    for (const double slow_ms : std::array<double, 2>{150.0, 150.5}) {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--check-sla"};
        const int rc = run_probe_cli(args, make_stub(slow_ms, nullptr), out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(out.str().empty());
        EXPECT_NE(err.str().find("exceeded SLA limit"), std::string::npos);
    }
}

} // namespace
} // namespace warpinfer
