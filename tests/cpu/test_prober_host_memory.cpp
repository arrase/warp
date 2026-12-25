#include "prober_test_helpers.hpp"

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/nvml.hpp"
#include "warp/platform.hpp"
#include "warp/result.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace warp {
namespace {

using prober_test::FakeNvmlControl;
using prober_test::ScopedTempDir;
using prober_test::write_text_file;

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
        const NvmlSession failed(WARP_FAKE_NVML_PATH);
        EXPECT_FALSE(failed.available());
        EXPECT_TRUE(failed.driver_version().empty());
        EXPECT_EQ(failed.device_by_pci_bus_id("0000:01:00.0"), nullptr);
    }
    EXPECT_EQ(ctrl.get_shutdown_count(), 0U);

    // 2. Full lifecycle, caching, dynamic queries, fallbacks, process modes, and RAII shutdown.
    ctrl.reset();
    {
        const NvmlSession session(WARP_FAKE_NVML_PATH);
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
        ASSERT_EQ(res.status, WARP_OK);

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

    // logical_size == 0 -> WARP_ERR_INVALID_ARG.
    const auto zero_res = tracker.reserve(0U);
    EXPECT_FALSE(zero_res.ok());
    EXPECT_EQ(zero_res.status, WARP_ERR_INVALID_ARG);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);

    // logical_size overflow -> WARP_ERR_INVALID_ARG.
    const auto ovf_res = tracker.reserve(std::numeric_limits<size_t>::max());
    EXPECT_FALSE(ovf_res.ok());
    EXPECT_EQ(ovf_res.status, WARP_ERR_INVALID_ARG);
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);

    // Exceeds host pinned budget by 1 byte -> WARP_REFUSED_CAPACITY, counters untouched.
    const auto too_big = tracker.reserve(static_cast<size_t>(block_size));
    EXPECT_FALSE(too_big.ok());
    EXPECT_EQ(too_big.status, WARP_REFUSED_CAPACITY);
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
    EXPECT_EQ(second.status, WARP_REFUSED_CAPACITY);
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
    EXPECT_EQ(mmu_refused.status, WARP_REFUSED_CAPACITY);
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
                        EXPECT_EQ(outcome.status, WARP_REFUSED_CAPACITY);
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
// 4. Unregistered HostMlocked pool (zero pinned tax, soft degradation, ordering, TSan)
// ============================================================================

struct MockMlockState {
    std::mutex mu;
    uint64_t rlimit_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t vm_lck_bytes = 0ULL;
    bool throw_on_vmlck = false;
    int mlock_errno = 0;
    size_t mlock_calls = 0U;
    size_t munlock_calls = 0U;
    size_t munmap_calls = 0U;
    const std::byte* last_mlock_addr = nullptr;
    size_t last_mlock_len = 0U;
    const std::byte* last_munlock_addr = nullptr;
    size_t last_munlock_len = 0U;
    std::byte* last_munmap_addr = nullptr;
    size_t last_munmap_len = 0U;
    std::vector<std::string> events;

    [[nodiscard]] static MockMlockState& from_ctx(HostMlockContext* ctx) noexcept {
        return *reinterpret_cast<MockMlockState*>(ctx);
    }

    [[nodiscard]] static int on_mlock(HostMlockContext* ctx, const std::byte* addr,
                                      size_t len) noexcept {
        MockMlockState& st = from_ctx(ctx);
        const std::scoped_lock lock(st.mu);
        st.mlock_calls += 1U;
        st.last_mlock_addr = addr;
        st.last_mlock_len = len;
        st.events.emplace_back("mlock");
        if (st.mlock_errno != 0) {
            errno = st.mlock_errno;
            return -1;
        }
        return 0;
    }

    [[nodiscard]] static int on_munlock(HostMlockContext* ctx, const std::byte* addr,
                                        size_t len) noexcept {
        MockMlockState& st = from_ctx(ctx);
        const std::scoped_lock lock(st.mu);
        st.munlock_calls += 1U;
        st.last_munlock_addr = addr;
        st.last_munlock_len = len;
        st.events.emplace_back("munlock");
        return 0;
    }

    [[nodiscard]] static int on_munmap(HostMlockContext* ctx, std::byte* addr,
                                       size_t len) noexcept {
        MockMlockState& st = from_ctx(ctx);
        {
            const std::scoped_lock lock(st.mu);
            st.munmap_calls += 1U;
            st.last_munmap_addr = addr;
            st.last_munmap_len = len;
            st.events.emplace_back("munmap");
        }
        return ::munmap(addr, len);
    }

    [[nodiscard]] static uint64_t on_rlimit(HostMlockContext* ctx) noexcept {
        MockMlockState& st = from_ctx(ctx);
        const std::scoped_lock lock(st.mu);
        return st.rlimit_bytes;
    }

    [[nodiscard]] static uint64_t on_vmlck(HostMlockContext* ctx) {
        MockMlockState& st = from_ctx(ctx);
        const std::scoped_lock lock(st.mu);
        if (st.throw_on_vmlck) {
            throw std::runtime_error("simulated query_vm_lck failure");
        }
        return st.vm_lck_bytes;
    }

    [[nodiscard]] HostMlockOps make_ops() noexcept {
        return HostMlockOps{
            .ctx = reinterpret_cast<HostMlockContext*>(this),
            .mlock_fn = &MockMlockState::on_mlock,
            .munlock_fn = &MockMlockState::on_munlock,
            .munmap_fn = &MockMlockState::on_munmap,
            .query_rlimit_memlock = &MockMlockState::on_rlimit,
            .query_vm_lck = &MockMlockState::on_vmlck,
        };
    }
};

TEST(HostMlockedTest, ZeroPinnedOverheadUnconditionalNohugepageAndStrictMunlockBeforeMunmap) {
    // Tight vram_mmu_budget_bytes (1 B) proves reserve_mlocked ignores VRAM MMU budget completely
    // and adds 0 B to pinned/36 and pinned/512 accounting.
    HostPinnedBudgetTracker tracker(64ULL * kMiB, 1ULL, []() { return 0ULL; });

    MockMlockState mock;
    const HostMlockOps ops = mock.make_ops();

    const size_t logical = static_cast<size_t>(2ULL * kMiB + 123ULL);
    const size_t expected_mapped = static_cast<size_t>(align_up_u64(logical, kPageAlign4K));

    auto res = tracker.reserve_mlocked(logical, &ops);
    ASSERT_TRUE(res.ok()) << res.error;
    EXPECT_EQ(res.status, WARP_OK);
    EXPECT_TRUE(res.warning.empty());

    HostMlockedBlock block = std::move(*res.block);
    EXPECT_TRUE(static_cast<bool>(block));
    EXPECT_NE(block.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(block.data()) % kHugePageAlign2M, 0ULL);
    EXPECT_EQ(block.logical_size(), logical);
    EXPECT_EQ(block.mapped_size(), expected_mapped);
    EXPECT_TRUE(block.is_mlocked());
    EXPECT_TRUE(block.nohugepage_applied());

    // Unconditional MADV_NOHUGEPAGE even when cma_free_bytes == 0.
    const auto has_nh = smaps_has_vmflag(block.data(), "nh");
    ASSERT_TRUE(has_nh.has_value()) << "VMA not found in /proc/self/smaps";
    EXPECT_TRUE(*has_nh);

    // Zero CudaPinned, zero pinned/36, zero pinned/512.
    EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_pinned_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_parked_bytes(), expected_mapped);
    EXPECT_EQ(tracker.peak_parked_bytes(), expected_mapped);
    EXPECT_EQ(tracker.active_mlocked_bytes(), expected_mapped);
    EXPECT_EQ(tracker.peak_mlocked_bytes(), expected_mapped);

    // Data read/write integrity.
    std::memset(block.data(), 0x5A, 4096U);
    EXPECT_EQ(block.data()[0], std::byte{0x5A});
    EXPECT_EQ(block.data()[4095], std::byte{0x5A});

    // Move construction preserves ownership and counters without calling munlock/munmap.
    std::byte* const expected_ptr = block.data();
    HostMlockedBlock moved(std::move(block));
    EXPECT_FALSE(static_cast<bool>(block));
    EXPECT_EQ(moved.data(), expected_ptr);
    EXPECT_EQ(mock.munlock_calls, 0U);
    EXPECT_EQ(mock.munmap_calls, 0U);

    // Move assignment into an empty target transfers ownership without teardown.
    HostMlockedBlock assigned;
    assigned = std::move(moved);
    EXPECT_FALSE(static_cast<bool>(moved));
    EXPECT_EQ(assigned.data(), expected_ptr);
    EXPECT_EQ(mock.munlock_calls, 0U);
    EXPECT_EQ(mock.munmap_calls, 0U);

    // Strict munlock-before-munmap teardown ordering red control.
    assigned.reset();
    EXPECT_FALSE(static_cast<bool>(assigned));
    ASSERT_EQ(mock.events.size(), 3U);
    EXPECT_EQ(mock.events[0], "mlock");
    EXPECT_EQ(mock.events[1], "munlock");
    EXPECT_EQ(mock.events[2], "munmap");
    EXPECT_EQ(mock.last_mlock_addr, expected_ptr);
    EXPECT_EQ(mock.last_mlock_len, expected_mapped);
    EXPECT_EQ(mock.last_munlock_addr, expected_ptr);
    EXPECT_EQ(mock.last_munlock_len, expected_mapped);
    EXPECT_EQ(mock.last_munmap_addr, expected_ptr);
    EXPECT_EQ(mock.last_munmap_len, expected_mapped);

    EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
    EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_parked_bytes(), expected_mapped);
    EXPECT_EQ(tracker.peak_mlocked_bytes(), expected_mapped);

    tracker.reset_peak();
    EXPECT_EQ(tracker.peak_parked_bytes(), 0ULL);
    EXPECT_EQ(tracker.peak_mlocked_bytes(), 0ULL);
}

TEST(HostMlockedTest, SoftDegradesOnNarrowRlimitVmLckSubtractionAndMlockErrors) {
    HostPinnedBudgetTracker tracker(64ULL * kMiB, 0ULL, []() { return 0ULL; });

    // 1. Narrow RLIMIT_MEMLOCK (8 MiB) with 12 MiB request -> soft-degrades without calling mlock.
    {
        MockMlockState mock;
        mock.rlimit_bytes = 8ULL * kMiB;
        mock.vm_lck_bytes = 0ULL;
        const HostMlockOps ops = mock.make_ops();

        auto res = tracker.reserve_mlocked(static_cast<size_t>(12ULL * kMiB), &ops);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_FALSE(res.warning.empty());
        EXPECT_FALSE(res.block->is_mlocked());
        EXPECT_TRUE(res.block->nohugepage_applied());
        EXPECT_EQ(mock.mlock_calls, 0U);
        EXPECT_EQ(tracker.active_parked_bytes(), 12ULL * kMiB);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);

        // Allocation remains readable and writable despite soft degradation.
        res.block->data()[0] = std::byte{0xC3};
        res.block->data()[(12ULL * kMiB) - 1U] = std::byte{0x3C};
        EXPECT_EQ(res.block->data()[0], std::byte{0xC3});
        EXPECT_EQ(res.block->data()[(12ULL * kMiB) - 1U], std::byte{0x3C});

        // Reset calls munmap only (never munlock when not locked).
        res.block->reset();
        ASSERT_EQ(mock.events.size(), 1U);
        EXPECT_EQ(mock.events[0], "munmap");
        EXPECT_EQ(mock.munlock_calls, 0U);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
    }

    // 2. Live VmLck subtraction: rlimit = 16 MiB, vm_lck = 10 MiB -> live_rem = 6 MiB.
    {
        MockMlockState mock;
        mock.rlimit_bytes = 16ULL * kMiB;
        mock.vm_lck_bytes = 10ULL * kMiB;
        const HostMlockOps ops = mock.make_ops();

        auto over = tracker.reserve_mlocked(static_cast<size_t>(8ULL * kMiB), &ops);
        ASSERT_TRUE(over.ok()) << over.error;
        EXPECT_FALSE(over.block->is_mlocked());
        EXPECT_FALSE(over.warning.empty());
        EXPECT_EQ(mock.mlock_calls, 0U);
        over.block->reset();

        auto fit = tracker.reserve_mlocked(static_cast<size_t>(4ULL * kMiB), &ops);
        ASSERT_TRUE(fit.ok()) << fit.error;
        EXPECT_TRUE(fit.block->is_mlocked());
        EXPECT_TRUE(fit.warning.empty());
        EXPECT_EQ(mock.mlock_calls, 1U);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 4ULL * kMiB);
        fit.block->reset();
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    }

    // 3. mlock ENOMEM and EPERM failures soft-degrade cleanly (allocation succeeds, no munlock).
    for (const int err_code : std::array<int, 2>{ENOMEM, EPERM}) {
        MockMlockState mock;
        mock.rlimit_bytes = std::numeric_limits<uint64_t>::max();
        mock.mlock_errno = err_code;
        const HostMlockOps ops = mock.make_ops();

        auto res = tracker.reserve_mlocked(static_cast<size_t>(2ULL * kMiB), &ops);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_FALSE(res.block->is_mlocked());
        EXPECT_FALSE(res.warning.empty());
        EXPECT_EQ(mock.mlock_calls, 1U);
        EXPECT_EQ(tracker.active_parked_bytes(), 2ULL * kMiB);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);

        res.block->data()[0] = std::byte{0x77};
        EXPECT_EQ(res.block->data()[0], std::byte{0x77});

        res.block->reset();
        ASSERT_EQ(mock.events.size(), 2U);
        EXPECT_EQ(mock.events[0], "mlock");
        EXPECT_EQ(mock.events[1], "munmap");
        EXPECT_EQ(mock.munlock_calls, 0U);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
    }
}

TEST(HostMlockedTest, SharedHostRamCapInvalidArgsAndConcurrentReconciliation) {
    // 1. Invalid args.
    {
        HostPinnedBudgetTracker tracker(16ULL * kMiB, 0ULL, []() { return 0ULL; });
        EXPECT_EQ(tracker.reserve_mlocked(0U).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(tracker.reserve_mlocked(std::numeric_limits<size_t>::max()).status,
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
    }

    // 2. Shared host RAM cap enforced bidirectionally between CudaPinned and HostMlocked.
    {
        const uint64_t pinned_sz = 4ULL * kMiB;
        const uint64_t pinned_cost = pinned_sz + pinned_driver_ram_overhead_bytes(pinned_sz);
        const uint64_t parked_sz = 4ULL * kMiB;
        HostPinnedBudgetTracker tracker(pinned_cost + parked_sz, 0ULL, []() { return 0ULL; });

        MockMlockState mock;
        const HostMlockOps ops = mock.make_ops();

        // CudaPinned first -> exact remaining room fits HostMlocked, +4 KiB is refused.
        auto pinned = tracker.reserve(static_cast<size_t>(pinned_sz));
        ASSERT_TRUE(pinned.ok());
        EXPECT_EQ(
            tracker.reserve_mlocked(static_cast<size_t>(parked_sz + kPageAlign4K), &ops).status,
            WARP_REFUSED_CAPACITY);
        auto parked = tracker.reserve_mlocked(static_cast<size_t>(parked_sz), &ops);
        ASSERT_TRUE(parked.ok());
        EXPECT_EQ(tracker.active_pinned_bytes(), pinned_sz);
        EXPECT_EQ(tracker.active_parked_bytes(), parked_sz);
        EXPECT_EQ(tracker.active_mlocked_bytes(), parked_sz);
        pinned.block->reset();

        // Now HostMlocked is held -> CudaPinned exceeding remaining budget is refused.
        EXPECT_EQ(tracker.reserve(static_cast<size_t>(pinned_sz + kPageAlign4K)).status,
                  WARP_REFUSED_CAPACITY);
        auto pinned_fit = tracker.reserve(static_cast<size_t>(pinned_sz));
        ASSERT_TRUE(pinned_fit.ok());
        pinned_fit.block->reset();
        parked.block->reset();
        EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    }

    // 3. Concurrent multi-threaded reserve/release across CudaPinned and HostMlocked (TSan target).
    {
        constexpr uint64_t kBlockSize = 64ULL * kKiB;
        const uint64_t pinned_cost = kBlockSize + pinned_driver_ram_overhead_bytes(kBlockSize);
        const uint64_t host_budget = pinned_cost * 3ULL;
        HostPinnedBudgetTracker tracker(host_budget, 0ULL, []() { return 0ULL; });

        MockMlockState mock;
        mock.rlimit_bytes = 2ULL * kBlockSize;
        const HostMlockOps ops = mock.make_ops();

        std::atomic<uint64_t> parked_ok{0};
        std::atomic<uint64_t> pinned_ok{0};
        {
            std::vector<std::jthread> threads;
            threads.reserve(4U);
            for (int t = 0; t < 4; ++t) {
                threads.emplace_back([&, t]() {
                    for (int iter = 0; iter < 25; ++iter) {
                        if (((t + iter) & 1) == 0) {
                            auto out =
                                tracker.reserve_mlocked(static_cast<size_t>(kBlockSize), &ops);
                            if (out.ok()) {
                                parked_ok.fetch_add(1U, std::memory_order_relaxed);
                                out.block->data()[0] = std::byte{0x11};
                                out.block->reset();
                            } else {
                                EXPECT_EQ(out.status, WARP_REFUSED_CAPACITY);
                            }
                        } else {
                            auto out = tracker.reserve(static_cast<size_t>(kBlockSize));
                            if (out.ok()) {
                                pinned_ok.fetch_add(1U, std::memory_order_relaxed);
                                out.block->data()[0] = std::byte{0x22};
                                out.block->reset();
                            } else {
                                EXPECT_EQ(out.status, WARP_REFUSED_CAPACITY);
                            }
                        }
                    }
                });
            }
        }

        EXPECT_GT(parked_ok.load(), 0ULL);
        EXPECT_GT(pinned_ok.load(), 0ULL);
        EXPECT_EQ(tracker.active_pinned_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_driver_ram_overhead_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mmu_vram_overhead_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    }
}

TEST(HostMlockedTest, MoveOverwriteSelfMoveOutlivingTrackerAndThrowingVmLckRollback) {
    // 1. Move-assignment overwriting an active locked block runs munlock -> munmap and releases
    //    accounting counters; self-move is a safe no-op.
    {
        HostPinnedBudgetTracker tracker(16ULL * kMiB, 0ULL, []() { return 0ULL; });
        MockMlockState mock;
        const HostMlockOps ops = mock.make_ops();

        auto res_a = tracker.reserve_mlocked(static_cast<size_t>(2ULL * kMiB), &ops);
        auto res_b = tracker.reserve_mlocked(static_cast<size_t>(4ULL * kMiB), &ops);
        ASSERT_TRUE(res_a.ok()) << res_a.error;
        ASSERT_TRUE(res_b.ok()) << res_b.error;

        HostMlockedBlock block_a = std::move(*res_a.block);
        HostMlockedBlock block_b = std::move(*res_b.block);
        std::byte* const ptr_a = block_a.data();
        std::byte* const ptr_b = block_b.data();
        ptr_a[0] = std::byte{0x42};

        EXPECT_EQ(tracker.active_parked_bytes(), 6ULL * kMiB);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 6ULL * kMiB);
        EXPECT_EQ(tracker.peak_parked_bytes(), 6ULL * kMiB);
        EXPECT_EQ(tracker.peak_mlocked_bytes(), 6ULL * kMiB);

        mock.events.clear();
        block_b = std::move(block_a);
        EXPECT_FALSE(static_cast<bool>(block_a));
        EXPECT_EQ(block_b.data(), ptr_a);
        EXPECT_EQ(block_b.mapped_size(), static_cast<size_t>(2ULL * kMiB));
        EXPECT_TRUE(block_b.is_mlocked());
        ASSERT_EQ(mock.events.size(), 2U);
        EXPECT_EQ(mock.events[0], "munlock");
        EXPECT_EQ(mock.events[1], "munmap");
        EXPECT_EQ(mock.last_munlock_addr, ptr_b);
        EXPECT_EQ(mock.last_munlock_len, static_cast<size_t>(4ULL * kMiB));
        EXPECT_EQ(mock.last_munmap_addr, ptr_b);
        EXPECT_EQ(mock.last_munmap_len, static_cast<size_t>(4ULL * kMiB));
        EXPECT_EQ(tracker.active_parked_bytes(), 2ULL * kMiB);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 2ULL * kMiB);

        // Self-move leaves active block, memory, and counters intact.
        mock.events.clear();
        HostMlockedBlock* const self_ptr = &block_b;
        *self_ptr = std::move(block_b);
        EXPECT_TRUE(mock.events.empty());
        EXPECT_TRUE(static_cast<bool>(block_b));
        EXPECT_EQ(block_b.data(), ptr_a);
        EXPECT_EQ(block_b.data()[0], std::byte{0x42});
        EXPECT_EQ(tracker.active_parked_bytes(), 2ULL * kMiB);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 2ULL * kMiB);

        block_b.reset();
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    }

    // 2. HostMlockedBlock outliving local HostPinnedBudgetTracker (ASan zero-UAF verification).
    {
        MockMlockState mock;
        const HostMlockOps ops = mock.make_ops();
        HostMlockedBlock surviving;
        {
            HostPinnedBudgetTracker local_tracker(16ULL * kMiB, 0ULL, []() { return 0ULL; });
            auto res = local_tracker.reserve_mlocked(static_cast<size_t>(2ULL * kMiB), &ops);
            ASSERT_TRUE(res.ok()) << res.error;
            surviving = std::move(*res.block);
            EXPECT_EQ(local_tracker.active_parked_bytes(), 2ULL * kMiB);
            EXPECT_EQ(local_tracker.active_mlocked_bytes(), 2ULL * kMiB);
        }
        ASSERT_TRUE(static_cast<bool>(surviving));
        surviving.data()[0] = std::byte{0xDE};
        EXPECT_EQ(surviving.data()[0], std::byte{0xDE});
        mock.events.clear();
        surviving.reset();
        EXPECT_FALSE(static_cast<bool>(surviving));
        ASSERT_EQ(mock.events.size(), 2U);
        EXPECT_EQ(mock.events[0], "munlock");
        EXPECT_EQ(mock.events[1], "munmap");
    }

    // 3. Throwing query_vm_lck rolls back pending parked counter and unmaps cleanly (LSan-clean).
    {
        constexpr uint64_t kBlockBytes = 2ULL * kMiB;
        HostPinnedBudgetTracker tracker(kBlockBytes, 0ULL, []() { return 0ULL; });
        MockMlockState mock;
        mock.throw_on_vmlck = true;
        const HostMlockOps ops = mock.make_ops();

        EXPECT_THROW((void)tracker.reserve_mlocked(static_cast<size_t>(kBlockBytes), &ops),
                     std::runtime_error);
        EXPECT_EQ(mock.mlock_calls, 0U);
        EXPECT_EQ(mock.munlock_calls, 0U);
        EXPECT_EQ(mock.munmap_calls, 1U);
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
        EXPECT_EQ(tracker.peak_parked_bytes(), 0ULL);

        // Exact-budget follow-up succeeds, proving pending_parked_bytes was rolled back.
        mock.throw_on_vmlck = false;
        auto recovered = tracker.reserve_mlocked(static_cast<size_t>(kBlockBytes), &ops);
        ASSERT_TRUE(recovered.ok()) << recovered.error;
        EXPECT_TRUE(recovered.block->is_mlocked());
        EXPECT_EQ(tracker.active_parked_bytes(), kBlockBytes);
        EXPECT_EQ(tracker.active_mlocked_bytes(), kBlockBytes);
        recovered.block->reset();
        EXPECT_EQ(tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(tracker.active_mlocked_bytes(), 0ULL);
    }
}

} // namespace
} // namespace warp
