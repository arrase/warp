#include "warpinfer/host_memory.hpp"
#include "warpinfer/pinned_host_memory.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace warpinfer {
namespace {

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

TEST(PinnedStressGpuTest, MultiGibPinnedAllocationSmapsNohugepageAndMmuVramReconciliation) {
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

    // Warm up CUDA driver pinned-memory pools with a small 4 MiB pin/unpin cycle.
    {
        constexpr size_t kWarmupBytes = 4ULL * static_cast<size_t>(kMiB);
        PinnedHostMemory warmup_mgr(kWarmupBytes + pinned_driver_ram_overhead_bytes(kWarmupBytes) +
                                    kMiB);
        auto warmup_out = warmup_mgr.reserve_unregistered(kWarmupBytes);
        ASSERT_TRUE(warmup_out.ok()) << warmup_out.error;
        PinnedHostMemory::CudaPinned warmup = std::move(*warmup_out.block);
        for (size_t off = 0; off < warmup.mapped_size(); off += static_cast<size_t>(kPageAlign4K)) {
            warmup.data()[off] = std::byte{0x11};
        }
        const auto reg = warmup.pin_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(reg.ok()) << reg.error;
    }

    const HostMemorySnapshot host_mem = probe_host_memory();
    const uint64_t alloc_bytes =
        align_down_u64(std::min<uint64_t>(4ULL * kGiB, host_mem.effective_host_avail_bytes / 4ULL),
                       kHugePageAlign2M);
    if (alloc_bytes < 256ULL * kMiB) {
        GTEST_SKIP() << "insufficient host RAM for multi-GiB pinned stress test (clamped="
                     << alloc_bytes << " bytes)";
    }

    size_t free_before = 0;
    size_t total_vram = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total_vram), cudaSuccess);

    const uint64_t expected_driver_ram = pinned_driver_ram_overhead_bytes(alloc_bytes);
    const uint64_t expected_mmu_vram = pinned_mmu_vram_overhead_bytes(alloc_bytes);
    PinnedHostMemory manager(alloc_bytes + expected_driver_ram + kMiB);

    {
        const bool expect_nohugepage = cma_requires_nohugepage(read_proc_meminfo().cma_free_bytes);
        auto reserved = manager.reserve_unregistered(static_cast<size_t>(alloc_bytes));
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned pinned = std::move(*reserved.block);

        EXPECT_EQ(reinterpret_cast<uintptr_t>(pinned.data()) % kHugePageAlign2M, 0U);
        EXPECT_EQ(pinned.mapped_size(), static_cast<size_t>(alloc_bytes));
        EXPECT_EQ(pinned.nohugepage_applied(), expect_nohugepage);
        if (expect_nohugepage) {
            const std::optional<bool> has_nh = smaps_has_vmflag_nh(pinned.data());
            ASSERT_TRUE(has_nh.has_value());
            EXPECT_TRUE(*has_nh);
        }

        // Fault in physical 4 KiB pages before cudaHostRegister for fast post-touch pinning.
        std::byte* const base = pinned.data();
        const size_t step = static_cast<size_t>(kPageAlign4K);
        for (size_t off = 0; off < pinned.mapped_size(); off += step) {
            base[off] = static_cast<std::byte>(0x5AU);
        }

        const auto pin_res = pinned.pin_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(pin_res.ok()) << pin_res.error;
        EXPECT_TRUE(pinned.is_registered());

        EXPECT_EQ(manager.active_pinned_bytes(), alloc_bytes);
        EXPECT_EQ(manager.peak_pinned_bytes(), alloc_bytes);
        EXPECT_EQ(manager.active_driver_ram_overhead_bytes(), ceil_div_u64(alloc_bytes, 36ULL));
        EXPECT_EQ(manager.active_mmu_vram_overhead_bytes(), ceil_div_u64(alloc_bytes, 512ULL));

        size_t free_while_pinned = 0;
        size_t total_while_pinned = 0;
        ASSERT_EQ(cudaMemGetInfo(&free_while_pinned, &total_while_pinned), cudaSuccess);

        const uint64_t delta_vram = (free_before > free_while_pinned)
                                        ? static_cast<uint64_t>(free_before - free_while_pinned)
                                        : 0ULL;
        RecordProperty("alloc_bytes", std::to_string(alloc_bytes));
        RecordProperty("expected_mmu_vram_bytes", std::to_string(expected_mmu_vram));
        RecordProperty("observed_delta_vram_bytes", std::to_string(delta_vram));

        constexpr uint64_t kSlabAndCompositorTolerance = 128ULL * kMiB;
        EXPECT_LE(delta_vram, expected_mmu_vram + kSlabAndCompositorTolerance)
            << "alloc_bytes=" << alloc_bytes << " expected_mmu_vram=" << expected_mmu_vram
            << " delta_vram=" << delta_vram;
    }

    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(manager.active_driver_ram_overhead_bytes(), 0ULL);
    EXPECT_EQ(manager.active_mmu_vram_overhead_bytes(), 0ULL);
    EXPECT_EQ(manager.peak_pinned_bytes(), alloc_bytes);

    size_t free_after_release = 0;
    size_t total_after_release = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_after_release, &total_after_release), cudaSuccess);

    const uint64_t retained_vram =
        sat_sub_u64(static_cast<uint64_t>(free_before), static_cast<uint64_t>(free_after_release));
    RecordProperty("retained_vram_after_release_bytes", std::to_string(retained_vram));
    constexpr uint64_t kReleaseTolerance = 64ULL * kMiB;
    EXPECT_LE(retained_vram, kReleaseTolerance)
        << "free_before=" << free_before << " free_after_release=" << free_after_release
        << " retained_vram=" << retained_vram;
}

TEST(PinnedStressGpuTest, PinRangeMultiSliceAndTailPortableAndMapped) {
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

    constexpr size_t kSlice2M = static_cast<size_t>(kHugePageAlign2M);
    constexpr size_t kTail12K = 3U * static_cast<size_t>(kPageAlign4K);
    constexpr size_t kLogicalBytes =
        (2U * kSlice2M) + (2U * static_cast<size_t>(kPageAlign4K)) + 17U;
    constexpr size_t kExpectedMapped = (2U * kSlice2M) + kTail12K;

    PinnedHostMemory manager((32ULL * kMiB) + pinned_driver_ram_overhead_bytes(32ULL * kMiB));

    // Multi-slice Portable with a non-2MiB-multiple final tail ending at mapped_size.
    {
        auto reserved = manager.reserve_unregistered(kLogicalBytes);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned pinned = std::move(*reserved.block);
        ASSERT_EQ(pinned.mapped_size(), kExpectedMapped);

        for (size_t off = 0; off < pinned.mapped_size(); off += static_cast<size_t>(kPageAlign4K)) {
            pinned.data()[off] = std::byte{0x2AU};
        }

        EXPECT_FALSE(pinned.is_registered());
        ASSERT_TRUE(pinned.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(pinned.is_registered());
        EXPECT_EQ(pinned.device_ptr(), nullptr);

        ASSERT_TRUE(pinned.pin_range(kSlice2M, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(pinned.is_registered());

        ASSERT_TRUE(pinned.pin_range(2U * kSlice2M, kTail12K, HostRegisterMode::Portable).ok());
        EXPECT_TRUE(pinned.is_registered());
        EXPECT_EQ(pinned.device_ptr(), nullptr);
        EXPECT_FALSE(pinned.pin_with_cuda(HostRegisterMode::Portable).ok());

        PinnedHostMemory::CudaPinned moved_ctor(std::move(pinned));
        EXPECT_FALSE(pinned.is_registered());
        EXPECT_FALSE(static_cast<bool>(pinned));
        EXPECT_TRUE(moved_ctor.is_registered());

        PinnedHostMemory::CudaPinned moved_assign;
        moved_assign = std::move(moved_ctor);
        EXPECT_FALSE(moved_ctor.is_registered());
        EXPECT_TRUE(moved_assign.is_registered());
        EXPECT_EQ(moved_assign.mapped_size(), kExpectedMapped);
    }

    // Multi-slice PortableMapped preserving contiguous device_ptr == data().
    {
        auto reserved = manager.reserve_unregistered(kLogicalBytes);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned pinned = std::move(*reserved.block);
        ASSERT_EQ(pinned.mapped_size(), kExpectedMapped);

        for (size_t off = 0; off < pinned.mapped_size(); off += static_cast<size_t>(kPageAlign4K)) {
            pinned.data()[off] = std::byte{0x3CU};
        }

        ASSERT_TRUE(pinned.pin_range(0U, kSlice2M, HostRegisterMode::PortableMapped).ok());
        EXPECT_EQ(pinned.device_ptr(), pinned.data());
        EXPECT_FALSE(pinned.is_registered());

        ASSERT_TRUE(pinned.pin_range(kSlice2M, kSlice2M, HostRegisterMode::PortableMapped).ok());
        EXPECT_EQ(pinned.device_ptr(), pinned.data());
        EXPECT_FALSE(pinned.is_registered());

        ASSERT_TRUE(
            pinned.pin_range(2U * kSlice2M, kTail12K, HostRegisterMode::PortableMapped).ok());
        EXPECT_TRUE(pinned.is_registered());
        EXPECT_EQ(pinned.device_ptr(), pinned.data());

        for (const size_t check_off : {size_t{0U}, kSlice2M, 2U * kSlice2M}) {
            cudaPointerAttributes attrs{};
            ASSERT_EQ(cudaPointerGetAttributes(&attrs, pinned.data() + check_off), cudaSuccess);
            EXPECT_EQ(attrs.type, cudaMemoryTypeHost);
            EXPECT_EQ(attrs.devicePointer, pinned.data() + check_off);
        }
    }

    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(PinnedStressGpuTest, PinRangeRejectsInvalidArgsAndCleansUpPartialRegistration) {
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

    constexpr size_t kSlice2M = static_cast<size_t>(kHugePageAlign2M);
    constexpr size_t kTail12K = 3U * static_cast<size_t>(kPageAlign4K);
    constexpr size_t kMapped = (2U * kSlice2M) + kTail12K;

    PinnedHostMemory::CudaPinned empty;
    EXPECT_FALSE(empty.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
    EXPECT_FALSE(empty.pin_with_cuda(HostRegisterMode::Portable).ok());

    PinnedHostMemory manager((32ULL * kMiB) + pinned_driver_ram_overhead_bytes(32ULL * kMiB));

    {
        auto reserved = manager.reserve_unregistered(kMapped);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned pinned = std::move(*reserved.block);

        for (size_t off = 0; off < pinned.mapped_size(); off += static_cast<size_t>(kPageAlign4K)) {
            pinned.data()[off] = std::byte{0x44U};
        }

        // Zero bytes, misaligned offset, non-2MiB non-tail length, and out-of-bounds.
        EXPECT_FALSE(pinned.pin_range(0U, 0U, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(
            pinned
                .pin_range(static_cast<size_t>(kPageAlign4K), kSlice2M, HostRegisterMode::Portable)
                .ok());
        EXPECT_FALSE(
            pinned.pin_range(0U, static_cast<size_t>(kPageAlign4K), HostRegisterMode::Portable)
                .ok());
        EXPECT_FALSE(pinned.pin_range(2U * kSlice2M, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(
            pinned.pin_range(kMapped + kSlice2M, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(
            pinned
                .pin_range(kSlice2M, std::numeric_limits<size_t>::max(), HostRegisterMode::Portable)
                .ok());

        // Pin first slice, then reject overlapping ranges, mixed mode, and full pin_with_cuda.
        ASSERT_TRUE(pinned.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(pinned.is_registered());
        EXPECT_FALSE(pinned.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(pinned.pin_range(0U, 2U * kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_FALSE(pinned.pin_range(kSlice2M, kSlice2M, HostRegisterMode::PortableMapped).ok());
        EXPECT_FALSE(pinned.pin_with_cuda(HostRegisterMode::Portable).ok());

        // Explicit reset while partially registered must unregister cleanly.
        pinned.reset();
        EXPECT_FALSE(static_cast<bool>(pinned));
        EXPECT_FALSE(pinned.is_registered());
        EXPECT_EQ(pinned.device_ptr(), nullptr);
        EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    // Destructor cleanup of a partially registered block followed by a fresh full registration.
    {
        auto reserved = manager.reserve_unregistered(kMapped);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned partial = std::move(*reserved.block);
        partial.data()[0] = std::byte{0x77U};
        ASSERT_TRUE(partial.pin_range(0U, kSlice2M, HostRegisterMode::PortableMapped).ok());
        EXPECT_FALSE(partial.is_registered());
    }
    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    {
        auto reserved = manager.reserve_unregistered(kSlice2M);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned fresh = std::move(*reserved.block);
        fresh.data()[0] = std::byte{0x88U};
        ASSERT_TRUE(fresh.pin_with_cuda(HostRegisterMode::Portable).ok());
        EXPECT_TRUE(fresh.is_registered());
    }
    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(PinnedStressGpuTest, PinRangeKeepsRegisteredRangesSortedWhenPinnedOutOfOrder) {
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

    constexpr size_t kSlice2M = static_cast<size_t>(kHugePageAlign2M);
    constexpr size_t kTail12K = 3U * static_cast<size_t>(kPageAlign4K);
    constexpr size_t kMapped = (2U * kSlice2M) + kTail12K;

    PinnedHostMemory manager((32ULL * kMiB) + pinned_driver_ram_overhead_bytes(32ULL * kMiB));
    {
        auto reserved = manager.reserve_unregistered(kMapped);
        ASSERT_TRUE(reserved.ok()) << reserved.error;
        PinnedHostMemory::CudaPinned pinned = std::move(*reserved.block);
        for (size_t off = 0; off < pinned.mapped_size(); off += static_cast<size_t>(kPageAlign4K)) {
            pinned.data()[off] = std::byte{0x55U};
        }

        // Pin tail, slice 0, then slice 1 out of address order.
        ASSERT_TRUE(pinned.pin_range(2U * kSlice2M, kTail12K, HostRegisterMode::Portable).ok());
        ASSERT_TRUE(pinned.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
        ASSERT_TRUE(pinned.pin_range(kSlice2M, kSlice2M, HostRegisterMode::Portable).ok());
        EXPECT_TRUE(pinned.is_registered());

        const auto ranges = pinned.registered_ranges();
        ASSERT_EQ(ranges.size(), 3U);
        EXPECT_EQ(ranges[0].data(), pinned.data());
        EXPECT_EQ(ranges[0].size(), kSlice2M);
        EXPECT_EQ(ranges[1].data(), pinned.data() + kSlice2M);
        EXPECT_EQ(ranges[1].size(), kSlice2M);
        EXPECT_EQ(ranges[2].data(), pinned.data() + (2U * kSlice2M));
        EXPECT_EQ(ranges[2].size(), kTail12K);
    }
    EXPECT_EQ(manager.active_pinned_bytes(), 0ULL);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

} // namespace
} // namespace warpinfer
