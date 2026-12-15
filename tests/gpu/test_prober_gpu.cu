#include "warp.h"
#include "warp/cuda_driver_loader.hpp"
#include "warp/host_memory.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {
namespace {

__global__ void copy_mapped_bytes_kernel(const uint8_t* src, uint8_t* dst, size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = src[i];
    }
}

[[nodiscard]] warp_prober_result_t make_empty_prober_result() noexcept {
    warp_prober_result_t res{};
    res.struct_size = static_cast<uint32_t>(sizeof(warp_prober_result_t));
    return res;
}

[[nodiscard]] bool is_under_compute_sanitizer() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find("compute-sanitizer") != std::string::npos ||
            line.find("libsanitizer") != std::string::npos) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::optional<uint64_t> parse_hex_u64(std::string_view token) noexcept {
    if (token.empty()) {
        return std::nullopt;
    }
    uint64_t value = 0;
    const char* const begin = token.data();
    const char* const end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value, 16);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

[[nodiscard]] std::optional<bool> smaps_has_vmflag_nh(const void* addr) {
    const auto target = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(addr));
    std::ifstream smaps("/proc/self/smaps");
    if (!smaps.is_open()) {
        return std::nullopt;
    }

    bool in_target_vma = false;
    std::string line;
    while (std::getline(smaps, line)) {
        const std::string_view sv(line);
        const size_t space = sv.find(' ');
        const std::string_view first = (space == std::string_view::npos) ? sv : sv.substr(0, space);
        const size_t dash = first.find('-');
        if (dash != std::string_view::npos && first.find(':') == std::string_view::npos) {
            const auto start = parse_hex_u64(first.substr(0, dash));
            const auto end = parse_hex_u64(first.substr(dash + 1U));
            if (start.has_value() && end.has_value()) {
                if (in_target_vma) {
                    return std::nullopt;
                }
                in_target_vma = (target >= *start && target < *end);
                continue;
            }
        }

        if (in_target_vma && sv.starts_with("VmFlags:")) {
            std::string_view flags = sv.substr(8U);
            while (!flags.empty()) {
                while (!flags.empty() && (flags.front() == ' ' || flags.front() == '\t')) {
                    flags.remove_prefix(1U);
                }
                if (flags.empty()) {
                    break;
                }
                size_t len = 0;
                while (len < flags.size() && flags[len] != ' ' && flags[len] != '\t' &&
                       flags[len] != '\r') {
                    ++len;
                }
                if (flags.substr(0, len) == "nh") {
                    return true;
                }
                flags.remove_prefix(len);
            }
            return false;
        }
    }
    return std::nullopt;
}

void verify_common_metadata(const warp_prober_result_t& res) {
    EXPECT_EQ(res.struct_size, static_cast<uint32_t>(sizeof(warp_prober_result_t)));
    EXPECT_EQ(res.device_index, 0);
    EXPECT_NE(res.gpu_name[0], '\0');
    EXPECT_NE(res.gpu_slug[0], '\0');
    EXPECT_NE(res.pci_bus_id[0], '\0');
    EXPECT_NE(res.cuda_version[0], '\0');
    EXPECT_NE(res.driver_version[0], '\0');
    EXPECT_NE(res.cpu_model[0], '\0');

    EXPECT_EQ(res.compute_major, 12U);
    EXPECT_EQ(res.compute_minor, 0U);
    EXPECT_GT(res.sm_count, 0U);
    EXPECT_GT(res.l2_cache_bytes, 0ULL);
    EXPECT_GT(res.vram_total_bytes, 0ULL);
    EXPECT_GT(res.vram_free_bytes, 0ULL);
    EXPECT_EQ(res.desktop_reserve_bytes, 0ULL);
    EXPECT_EQ(res.vram_usable_bytes, res.vram_free_bytes);
    EXPECT_EQ(res.base_runtime_overhead_bytes % kHugePageAlign2M, 0ULL);
    EXPECT_EQ(res.va_scratch_bytes + res.cuda_graphs_pool_bytes + res.cublaslt_workspaces_bytes,
              res.base_runtime_overhead_bytes);
    EXPECT_GT(res.vram_budget_for_arenas_bytes, 0ULL);
    EXPECT_EQ(res.vram_budget_for_arenas_bytes,
              sat_sub_u64(res.vram_usable_bytes, res.base_runtime_overhead_bytes));
    EXPECT_NE(res.tier, static_cast<uint32_t>(WARP_TIER_UNKNOWN));
    EXPECT_GT(res.sm_clock_rated_mhz, 0U);

    EXPECT_GT(res.cpu_physical_cores, 0U);
    EXPECT_GE(res.cpu_worker_count, 1U);
    EXPECT_LE(res.cpu_worker_count, WARP_PROBER_MAX_WORKERS);
    std::unordered_set<uint32_t> seen_workers;
    seen_workers.reserve(res.cpu_worker_count);
    for (uint32_t i = 0; i < res.cpu_worker_count; ++i) {
        EXPECT_TRUE(seen_workers.insert(res.worker_cpu_ids[i]).second)
            << "duplicate worker CPU ID " << res.worker_cpu_ids[i];
    }
    EXPECT_GT(res.cpu_llc_bytes, 0ULL);
    EXPECT_GE(res.numa_node_count, 1U);
    EXPECT_GT(res.effective_host_total_bytes, 0ULL);
    EXPECT_GT(res.effective_host_avail_bytes, 0ULL);
    EXPECT_LE(res.max_pinned_ram_budget_bytes, res.effective_host_avail_bytes);
    EXPECT_LE(res.max_mlock_budget_bytes, res.max_pinned_ram_budget_bytes);
}

void verify_full_prober_result(const warp_prober_result_t& res, bool under_sanitizer) {
    verify_common_metadata(res);
    EXPECT_EQ(res.benchmarks_skipped, 0U);
    EXPECT_GT(res.probe_duration_ms, 0.0);
#ifdef NDEBUG
    if (!under_sanitizer) {
        EXPECT_LT(res.probe_duration_ms, kProberSlaLimitMs);
    }
#endif

    if (!under_sanitizer) {
        EXPECT_GT(res.gddr7_bw_gbs, 10.0);
    } else {
        EXPECT_GT(res.gddr7_bw_gbs, 0.0);
    }
    int mem_clock_khz = 0;
    int mem_bus_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, res.device_index) ==
            cudaSuccess &&
        cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, res.device_index) ==
            cudaSuccess &&
        mem_clock_khz > 0 && mem_bus_bits > 0) {
        const double theoretical_gbs = 2.0 * static_cast<double>(mem_clock_khz) *
                                       (static_cast<double>(mem_bus_bits) / 8.0) * 1e-6;
        EXPECT_LE(res.gddr7_bw_gbs, theoretical_gbs);
    } else {
        (void)cudaGetLastError();
    }

    EXPECT_GT(res.sm_clock_mhz, 0U);
    if (res.nvml_max_sm_clock_mhz > 0U) {
        EXPECT_LE(res.sm_clock_mhz, res.nvml_max_sm_clock_mhz);
    }

    EXPECT_GT(res.bf16_tflops, 0.0);
    EXPECT_GT(res.fp8_tflops, 0.0);
    EXPECT_GT(res.int8_tops, 0.0);
    EXPECT_GT(res.nvfp4_tflops, 0.0);
    EXPECT_DOUBLE_EQ(res.fp8_tflops, res.int8_tops);
    EXPECT_DOUBLE_EQ(res.nvfp4_tflops, 2.0 * res.int8_tops);

    if (!under_sanitizer) {
        const double sm_clk_mhz_total =
            static_cast<double>(res.sm_count) * static_cast<double>(res.sm_clock_mhz);
        const double int8_ops_per_sm_clk = (res.int8_tops * 1e6) / sm_clk_mhz_total;
        const double bf16_ops_per_sm_clk = (res.bf16_tflops * 1e6) / sm_clk_mhz_total;
        EXPECT_GE(int8_ops_per_sm_clk, 1900.0);
        EXPECT_LE(int8_ops_per_sm_clk, 2100.0);
        const bool bf16_near_512 =
            (bf16_ops_per_sm_clk >= 512.0 * 0.94) && (bf16_ops_per_sm_clk <= 512.0 * 1.06);
        const bool bf16_near_1024 =
            (bf16_ops_per_sm_clk >= 1024.0 * 0.94) && (bf16_ops_per_sm_clk <= 1024.0 * 1.06);
        EXPECT_TRUE(bf16_near_512 || bf16_near_1024)
            << "measured BF16 ops/SM/clk=" << bf16_ops_per_sm_clk;
    }

    EXPECT_GT(res.ddr_bw_gbs, 1.0);
    EXPECT_GT(res.pcie_h2d_gbs, 0.5);
    EXPECT_GT(res.pcie_d2h_gbs, 0.5);

    if (res.nvml_available != 0U) {
        EXPECT_GE(res.pcie_curr_gen, 1U);
        EXPECT_GE(res.pcie_curr_width, 1U);
        EXPECT_GE(res.pcie_max_gen, res.pcie_curr_gen);
        EXPECT_GE(res.pcie_max_width, res.pcie_curr_width);
    }
}

TEST(ProberGpuTest, FullProberRunMeetsSlaAndReportsAccurateHardware) {
    const bool under_sanitizer = is_under_compute_sanitizer();

    warp_prober_result_t warmup = make_empty_prober_result();
    ASSERT_EQ(warp_prober_run(nullptr, &warmup), WARP_OK);

    warp_prober_result_t res_null = make_empty_prober_result();
    ASSERT_EQ(warp_prober_run(nullptr, &res_null), WARP_OK);
    verify_full_prober_result(res_null, under_sanitizer);

    warp_prober_options_t explicit_opts{};
    explicit_opts.struct_size = static_cast<uint32_t>(sizeof(warp_prober_options_t));
    explicit_opts.device_index = 0;
    explicit_opts.desktop_reserve_bytes = 0ULL;
    explicit_opts.flags = WARP_PROBER_FLAG_NONE;
    explicit_opts.reserved = 0U;

    warp_prober_result_t res_explicit = make_empty_prober_result();
    ASSERT_EQ(warp_prober_run(&explicit_opts, &res_explicit), WARP_OK);
    verify_full_prober_result(res_explicit, under_sanitizer);
}

TEST(ProberGpuTest, SkipBenchmarksFastPathAllocatesZeroBuffersAndMeetsThreeMs) {
    warp_prober_options_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(warp_prober_options_t));
    opts.device_index = 0;
    opts.desktop_reserve_bytes = 0ULL;
    opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
    opts.reserved = 0U;

    for (int i = 0; i < 2; ++i) {
        warp_prober_result_t warmup = make_empty_prober_result();
        ASSERT_EQ(warp_prober_run(&opts, &warmup), WARP_OK);
    }
    EXPECT_EQ(PinnedHostMemory::global().active_pinned_bytes(), 0ULL);
    PinnedHostMemory::global().reset_peak();

    std::array<warp_prober_result_t, 3> results{
        make_empty_prober_result(),
        make_empty_prober_result(),
        make_empty_prober_result(),
    };
    std::array<warp_status_t, 3> statuses{WARP_ERR_INTERNAL, WARP_ERR_INTERNAL, WARP_ERR_INTERNAL};

    struct rusage ru_before{};
    struct rusage ru_after{};
    ASSERT_EQ(::getrusage(RUSAGE_SELF, &ru_before), 0);
    for (size_t i = 0; i < results.size(); ++i) {
        statuses[i] = warp_prober_run(&opts, &results[i]);
    }
    ASSERT_EQ(::getrusage(RUSAGE_SELF, &ru_after), 0);

    if (!is_under_compute_sanitizer()) {
        EXPECT_LE(ru_after.ru_maxrss, ru_before.ru_maxrss + 256L);
    }
    EXPECT_EQ(PinnedHostMemory::global().active_pinned_bytes(), 0ULL);
    EXPECT_EQ(PinnedHostMemory::global().peak_pinned_bytes(), 0ULL);

    std::array<double, 3> durations_ms{};
    for (size_t i = 0; i < results.size(); ++i) {
        ASSERT_EQ(statuses[i], WARP_OK);
        const warp_prober_result_t& res = results[i];
        verify_common_metadata(res);
        EXPECT_EQ(res.benchmarks_skipped, 1U);
        EXPECT_EQ(res.sm_clock_mhz, 0U);
        EXPECT_DOUBLE_EQ(res.gddr7_bw_gbs, 0.0);
        EXPECT_DOUBLE_EQ(res.ddr_bw_gbs, 0.0);
        EXPECT_DOUBLE_EQ(res.pcie_h2d_gbs, 0.0);
        EXPECT_DOUBLE_EQ(res.pcie_d2h_gbs, 0.0);
        EXPECT_DOUBLE_EQ(res.bf16_tflops, 0.0);
        EXPECT_DOUBLE_EQ(res.fp8_tflops, 0.0);
        EXPECT_DOUBLE_EQ(res.int8_tops, 0.0);
        EXPECT_DOUBLE_EQ(res.nvfp4_tflops, 0.0);
        EXPECT_GT(res.probe_duration_ms, 0.0);
        durations_ms[i] = res.probe_duration_ms;
    }

    std::sort(durations_ms.begin(), durations_ms.end());
    const double median_ms = durations_ms[1];
#ifdef NDEBUG
    if (!is_under_compute_sanitizer()) {
        EXPECT_LT(median_ms, 3.0);
    }
#else
    (void)median_ms;
#endif
}

TEST(ProberGpuTest, DesktopReserveAndValidationEdgeCases) {
    constexpr uint64_t kReserveBytes = 256ULL * kMiB;

    warp_prober_options_t reserve_opts{};
    reserve_opts.struct_size = static_cast<uint32_t>(sizeof(warp_prober_options_t));
    reserve_opts.device_index = 0;
    reserve_opts.desktop_reserve_bytes = kReserveBytes;
    reserve_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
    reserve_opts.reserved = 0U;

    warp_prober_result_t res = make_empty_prober_result();
    ASSERT_EQ(warp_prober_run(&reserve_opts, &res), WARP_OK);
    EXPECT_EQ(res.desktop_reserve_bytes, kReserveBytes);
    EXPECT_EQ(res.vram_usable_bytes, sat_sub_u64(res.vram_free_bytes, kReserveBytes));
    EXPECT_EQ(res.vram_budget_for_arenas_bytes,
              sat_sub_u64(res.vram_usable_bytes, res.base_runtime_overhead_bytes));

    warp_prober_options_t full_reserve_opts = reserve_opts;
    full_reserve_opts.desktop_reserve_bytes = res.vram_total_bytes;
    warp_prober_result_t rejected = make_empty_prober_result();
    EXPECT_EQ(warp_prober_run(&full_reserve_opts, &rejected), WARP_ERR_UNSUPPORTED_GPU);

    warp_prober_options_t bad_dev_opts = reserve_opts;
    bad_dev_opts.device_index = 999;
    bad_dev_opts.desktop_reserve_bytes = 0ULL;
    warp_prober_result_t bad_dev_res = make_empty_prober_result();
    EXPECT_EQ(warp_prober_run(&bad_dev_opts, &bad_dev_res), WARP_ERR_INVALID_ARG);

    warp_prober_options_t bad_reserved_opts = reserve_opts;
    bad_reserved_opts.desktop_reserve_bytes = 0ULL;
    bad_reserved_opts.reserved = 1U;
    warp_prober_result_t bad_reserved_res = make_empty_prober_result();
    EXPECT_EQ(warp_prober_run(&bad_reserved_opts, &bad_reserved_res), WARP_ERR_INVALID_ARG);
}

TEST(ProberGpuTest, LazyDriverApiLoaderResolvesWithoutDynamicLinkage) {
    EXPECT_NE(resolve_cuda_driver_symbol("cuDriverGetVersion"), nullptr);
    EXPECT_NE(resolve_cuda_driver_symbol("cuMemGetInfo"), nullptr);
    EXPECT_EQ(resolve_cuda_driver_symbol("cuWarpNonExistentSymbol_v999"), nullptr);

    using CuDriverGetVersionFn = int (*)(int*);
    CuDriverGetVersionFn get_version = nullptr;
    ASSERT_TRUE(resolve_cuda_driver_fn("cuDriverGetVersion", get_version));
    ASSERT_NE(get_version, nullptr);
    int driver_version = 0;
    EXPECT_EQ(get_version(&driver_version), 0);
    EXPECT_GT(driver_version, 0);
}

TEST(ProberGpuTest, PinnedHostMemoryTwoPhaseLifecycleAndAccounting) {
    constexpr size_t kBlockBytes = 4ULL * static_cast<size_t>(kMiB);
    constexpr size_t kZeroCopyTestBytes = 4096U;
    const uint64_t expected_driver_each = pinned_driver_ram_overhead_bytes(kBlockBytes);
    const uint64_t expected_mmu_each = pinned_mmu_vram_overhead_bytes(kBlockBytes);
    const uint64_t host_budget = (2ULL * (kBlockBytes + expected_driver_each)) + kMiB;
    const uint64_t mmu_budget = (2ULL * expected_mmu_each) + kKiB;
    const bool expect_nohugepage = cma_requires_nohugepage(read_proc_meminfo().cma_free_bytes);

    PinnedHostMemory manager(host_budget, mmu_budget);

    {
        auto portable_out = manager.reserve_unregistered(kBlockBytes);
        ASSERT_TRUE(portable_out.ok()) << portable_out.error;
        PinnedHostMemory::CudaPinned portable = std::move(*portable_out.block);

        EXPECT_EQ(reinterpret_cast<uintptr_t>(portable.data()) % kHugePageAlign2M, 0U);
        EXPECT_EQ(portable.nohugepage_applied(), expect_nohugepage);
        const std::optional<bool> portable_nh = smaps_has_vmflag_nh(portable.data());
        ASSERT_TRUE(portable_nh.has_value());
        EXPECT_EQ(*portable_nh, portable.nohugepage_applied());

        EXPECT_EQ(manager.active_pinned_bytes(), kBlockBytes);
        EXPECT_EQ(manager.peak_pinned_bytes(), kBlockBytes);
        EXPECT_EQ(manager.active_driver_ram_overhead_bytes(), expected_driver_each);
        EXPECT_EQ(manager.active_mmu_vram_overhead_bytes(), expected_mmu_each);

        portable.data()[0] = std::byte{0x42};
        const auto pin_portable = portable.pin_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(pin_portable.ok()) << pin_portable.error;
        EXPECT_TRUE(portable.is_registered());
        EXPECT_EQ(portable.device_ptr(), nullptr);

        auto mapped_out = manager.reserve_unregistered(kBlockBytes);
        ASSERT_TRUE(mapped_out.ok()) << mapped_out.error;
        PinnedHostMemory::CudaPinned mapped = std::move(*mapped_out.block);

        EXPECT_EQ(reinterpret_cast<uintptr_t>(mapped.data()) % kHugePageAlign2M, 0U);
        EXPECT_EQ(mapped.nohugepage_applied(), expect_nohugepage);
        const std::optional<bool> mapped_nh = smaps_has_vmflag_nh(mapped.data());
        ASSERT_TRUE(mapped_nh.has_value());
        EXPECT_EQ(*mapped_nh, mapped.nohugepage_applied());

        EXPECT_EQ(manager.active_pinned_bytes(), 2ULL * kBlockBytes);
        EXPECT_EQ(manager.peak_pinned_bytes(), 2ULL * kBlockBytes);
        EXPECT_EQ(manager.active_driver_ram_overhead_bytes(), 2ULL * expected_driver_each);
        EXPECT_EQ(manager.active_mmu_vram_overhead_bytes(), 2ULL * expected_mmu_each);

        std::vector<std::byte> pattern(kZeroCopyTestBytes);
        for (size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = static_cast<std::byte>(((i * 73U) + 17U) & 0xFFU);
        }
        std::memcpy(mapped.data(), pattern.data(), pattern.size());

        const auto pin_mapped = mapped.pin_with_cuda(HostRegisterMode::PortableMapped);
        ASSERT_TRUE(pin_mapped.ok()) << pin_mapped.error;
        EXPECT_TRUE(mapped.is_registered());
        ASSERT_NE(mapped.device_ptr(), nullptr);

        auto dev_out = CudaDeviceArena::allocate(kZeroCopyTestBytes);
        ASSERT_TRUE(dev_out.ok()) << dev_out.error;
        constexpr unsigned int kBlockThreads = 256U;
        const unsigned int grid =
            static_cast<unsigned int>((kZeroCopyTestBytes + kBlockThreads - 1U) / kBlockThreads);
        copy_mapped_bytes_kernel<<<grid, kBlockThreads>>>(
            static_cast<const uint8_t*>(mapped.device_ptr()),
            static_cast<uint8_t*>(dev_out.value->data()), kZeroCopyTestBytes);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<std::byte> readback(kZeroCopyTestBytes);
        ASSERT_EQ(cudaMemcpy(readback.data(), dev_out.value->data(), kZeroCopyTestBytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(readback.data(), pattern.data(), kZeroCopyTestBytes), 0);

        auto over_host = manager.reserve_unregistered(kBlockBytes);
        EXPECT_FALSE(over_host.ok());
        EXPECT_EQ(over_host.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(manager.active_pinned_bytes(), 2ULL * kBlockBytes);
    }

    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(manager.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(manager.active_mmu_vram_overhead_bytes(), 0ULL);
    EXPECT_EQ(manager.peak_pinned_bytes(), 2ULL * kBlockBytes);

    PinnedHostMemory mmu_tight(64ULL * kMiB, expected_mmu_each / 2ULL);
    auto over_mmu = mmu_tight.reserve_unregistered(kBlockBytes);
    EXPECT_FALSE(over_mmu.ok());
    EXPECT_EQ(over_mmu.status, WARP_REFUSED_CAPACITY);
    EXPECT_EQ(mmu_tight.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(mmu_tight.active_mmu_vram_overhead_bytes(), 0ULL);
}

TEST(ProberGpuTest, PinnedWarpArenaIntegratesWithGlobalPinnedHostMemory) {
    constexpr size_t kArenaBytes = 4ULL * static_cast<size_t>(kMiB);
    const bool expect_nohugepage = cma_requires_nohugepage(read_proc_meminfo().cma_free_bytes);

    PinnedHostMemory& global_mem = PinnedHostMemory::global();
    global_mem.reset_peak();
    EXPECT_EQ(global_mem.active_pinned_bytes(), 0ULL);

    {
        auto arena_res = PinnedWarpArena::allocate_unregistered(kArenaBytes);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        PinnedWarpArena arena = std::move(*arena_res.value);

        arena.data()[0] = std::byte{0x7F};
        const auto reg = arena.register_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(reg.ok()) << reg.error;
        EXPECT_TRUE(arena.is_registered());
        EXPECT_EQ(arena.nohugepage_applied(), expect_nohugepage);
        EXPECT_GE(global_mem.active_pinned_bytes(), kArenaBytes);
        EXPECT_GE(global_mem.peak_pinned_bytes(), kArenaBytes);
    }

    EXPECT_EQ(global_mem.active_pinned_bytes(), 0ULL);
    EXPECT_GE(global_mem.peak_pinned_bytes(), kArenaBytes);
}

} // namespace
} // namespace warp
