#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/vmm_reservoir.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;
using vmm_test::move_assign;
using vmm_test::steal;
using vmm_test::VmmOp;

void expect_event_subsequence(const std::vector<std::string>& events,
                              std::span<const std::string_view> expected) {
    size_t pos = 0U;
    for (const std::string& ev : events) {
        if (pos < expected.size() && ev == expected[pos]) {
            ++pos;
        }
    }
    EXPECT_EQ(pos, expected.size()) << "missing expected event index " << pos;
}

// ============================================================================
// Positive Control: FakeVmmDriver enforces strict CUDA Driver VMM semantics
// ============================================================================

TEST(FakeVmmDriverTest, EnforcesStrictCudaVmmContractsAndGetAccess) {
    FakeVmmDriver driver;
    const VmmDriverOps ops = driver.make_ops();
    ASSERT_TRUE(ops.valid());

    VmmDevicePtr va = 0ULL;
    EXPECT_EQ(ops.mem_address_reserve(ops.ctx, 2U * kVmmPageBytes, 0U, &va), WARP_ERR_INVALID_ARG);
    ASSERT_EQ(ops.mem_address_reserve(ops.ctx, 2U * kVmmPageBytes, kVmmPageBytes, &va), WARP_OK);
    EXPECT_EQ(va % kVmmPageBytes, 0ULL);
    EXPECT_EQ(driver.reservation_size(va), 2U * kVmmPageBytes);

    VmmPhysHandle h1 = 0ULL;
    VmmPhysHandle h2 = 0ULL;
    ASSERT_EQ(ops.mem_create(ops.ctx, 0, kVmmPageBytes, &h1), WARP_OK);
    ASSERT_EQ(ops.mem_create(ops.ctx, 0, kVmmPageBytes, &h2), WARP_OK);
    EXPECT_EQ(h1, 1ULL);
    EXPECT_EQ(h2, 2ULL);

    // Reject unknown handle or outside reservation.
    EXPECT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, 999ULL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ops.mem_map(ops.ctx, va + (4ULL * kVmmPageBytes), kVmmPageBytes, 0U, h1),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, h1), WARP_OK);
    // Reject mapping over an already mapped page.
    EXPECT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, h2), WARP_ERR_CUDA);
    // Reject freeing VA while sub-range is still mapped.
    EXPECT_EQ(ops.mem_address_free(ops.ctx, va, 2U * kVmmPageBytes), WARP_ERR_CUDA);
    // Reject contiguous set_access spanning an unmapped gap (without mutating page 0).
    EXPECT_EQ(ops.mem_set_access(ops.ctx, 0, va, 2U * kVmmPageBytes, VmmAccessProt::Read),
              WARP_ERR_CUDA);

    VmmAccessProt prot = VmmAccessProt::ReadWrite;
    ASSERT_EQ(ops.mem_get_access(ops.ctx, 0, va, &prot), WARP_OK);
    EXPECT_EQ(prot, VmmAccessProt::None);
    EXPECT_EQ(driver.get_access_calls(), 1ULL);

    // Memset requires ReadWrite.
    EXPECT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, nullptr), WARP_ERR_CUDA);
    ASSERT_EQ(ops.mem_set_access(ops.ctx, 0, va, kVmmPageBytes, VmmAccessProt::Read), WARP_OK);
    EXPECT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, nullptr), WARP_ERR_CUDA);

    ASSERT_EQ(ops.mem_map(ops.ctx, va + kVmmPageBytes, kVmmPageBytes, 0U, h2), WARP_OK);
    ASSERT_EQ(ops.mem_set_access(ops.ctx, 0, va, 2U * kVmmPageBytes, VmmAccessProt::ReadWrite),
              WARP_OK);
    ASSERT_EQ(ops.mem_get_access(ops.ctx, 0, va + kVmmPageBytes, &prot), WARP_OK);
    EXPECT_EQ(prot, VmmAccessProt::ReadWrite);

    // Fault injection on mem_get_access.
    driver.inject_fault(VmmOp::MemGetAccess, 1ULL, WARP_ERR_CUDA);
    EXPECT_EQ(ops.mem_get_access(ops.ctx, 0, va, &prot), WARP_ERR_CUDA);

    // Pending zero-fill only commits on stream_synchronize.
    const VmmStreamHandle s1 = make_stream(0xA0U);
    ASSERT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, s1), WARP_OK);
    EXPECT_FALSE(driver.is_handle_zeroed(h1));
    ASSERT_EQ(ops.stream_synchronize(ops.ctx, make_stream(0xB0U)), WARP_OK);
    EXPECT_FALSE(driver.is_handle_zeroed(h1));
    ASSERT_EQ(ops.stream_synchronize(ops.ctx, s1), WARP_OK);
    EXPECT_TRUE(driver.is_handle_zeroed(h1));

    // Reject unmap size mismatch or unmapped VA.
    EXPECT_EQ(ops.mem_unmap(ops.ctx, va, 2U * kVmmPageBytes), WARP_ERR_CUDA);
    EXPECT_EQ(ops.mem_unmap(ops.ctx, va + (4ULL * kVmmPageBytes), kVmmPageBytes), WARP_ERR_CUDA);

    ASSERT_EQ(ops.mem_unmap(ops.ctx, va, kVmmPageBytes), WARP_OK);
    ASSERT_EQ(ops.mem_unmap(ops.ctx, va + kVmmPageBytes, kVmmPageBytes), WARP_OK);
    ASSERT_EQ(ops.mem_address_free(ops.ctx, va, 2U * kVmmPageBytes), WARP_OK);
    ASSERT_EQ(ops.mem_release(ops.ctx, h1), WARP_OK);
    ASSERT_EQ(ops.mem_release(ops.ctx, h2), WARP_OK);
    EXPECT_EQ(driver.reserve_calls(), 2ULL);
    EXPECT_EQ(driver.free_calls(), 2ULL);
    EXPECT_EQ(driver.create_calls(), 2ULL);
    EXPECT_EQ(driver.release_calls(), 2ULL);
    EXPECT_EQ(driver.map_calls(), 5ULL);
    EXPECT_EQ(driver.unmap_calls(), 4ULL);
    EXPECT_EQ(driver.set_access_calls(), 3ULL);
    EXPECT_EQ(driver.get_access_calls(), 3ULL);
    EXPECT_EQ(driver.memset_calls(), 3ULL);
    EXPECT_EQ(driver.sync_calls(), 2ULL);
    driver.expect_zero_leaks();
}

// ============================================================================
// 1. Granularity, alignment, overflow arithmetic, & VmmDriverOps validation
// ============================================================================

TEST(VmmArithmeticAndOpsTest, CheckedAddAndMulOverflow) {
    uint64_t out = 0ULL;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

    EXPECT_TRUE(checked_add_u64(0ULL, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_add_u64(kMax - 10ULL, 10ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_add_u64(kMax, 0ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_add_u64(0ULL, kMax, out));
    EXPECT_EQ(out, kMax);
    EXPECT_FALSE(checked_add_u64(kMax, 1ULL, out));
    EXPECT_FALSE(checked_add_u64(kMax - 5ULL, 6ULL, out));
    EXPECT_FALSE(checked_add_u64(kMax, kMax, out));

    EXPECT_TRUE(checked_mul_u64(0ULL, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(0ULL, kMax, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(kMax, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(1ULL, kMax, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_mul_u64(kMax, 1ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_mul_u64(1ULL << 32U, 1ULL << 31U, out));
    EXPECT_EQ(out, 1ULL << 63U);
    EXPECT_FALSE(checked_mul_u64(1ULL << 32U, 1ULL << 32U, out));
    EXPECT_FALSE(checked_mul_u64(kMax, 2ULL, out));
    EXPECT_FALSE(checked_mul_u64(2ULL, kMax, out));
    EXPECT_FALSE(checked_mul_u64((kMax / 3ULL) + 1ULL, 3ULL, out));
}

TEST(VmmArithmeticAndOpsTest, GranularityValidationAndRounding) {
    EXPECT_FALSE(is_valid_vmm_granularity(0U));
    EXPECT_FALSE(is_valid_vmm_granularity(3U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(4U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(64U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(kVmmPageBytes));
    EXPECT_FALSE(is_valid_vmm_granularity(3U * kMiB));
    EXPECT_FALSE(is_valid_vmm_granularity(4U * kMiB));

    // Rounding with 64 KiB granularity.
    constexpr uint64_t kGran64K = 64ULL * kKiB;
    auto r = round_up_vmm_size(0ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 0ULL);

    r = round_up_vmm_size(1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K - 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K + 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 2ULL * kGran64K);

    // 2 MiB boundary crossings with both 64 KiB and 2 MiB granularities.
    r = round_up_vmm_size(kVmmPageBytes - 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes + 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes + kGran64K);

    r = round_up_vmm_size(0ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 0ULL);

    r = round_up_vmm_size(kVmmPageBytes - 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes + 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 2ULL * kVmmPageBytes);

    // Zero granularity and overflow near UINT64_MAX.
    r = round_up_vmm_size(4096ULL, 0ULL);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WARP_ERR_INVALID_ARG);

    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t max_mult = align_down_u64(kMax, kVmmPageBytes);
    r = round_up_vmm_size(max_mult - 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, max_mult);

    r = round_up_vmm_size(max_mult, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, max_mult);

    r = round_up_vmm_size(max_mult + 1ULL, kVmmPageBytes);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WARP_ERR_INVALID_ARG);

    r = round_up_vmm_size(kMax, kVmmPageBytes);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WARP_ERR_INVALID_ARG);

    // VmmOutcome helpers.
    const auto ok_out = VmmOutcome<int>::success(42);
    EXPECT_TRUE(ok_out.ok());
    EXPECT_TRUE(static_cast<bool>(ok_out));
    EXPECT_EQ(*ok_out.value, 42);
    const auto err_out = VmmOutcome<int>::failure(WARP_ERR_CUDA, "failed");
    EXPECT_FALSE(err_out.ok());
    EXPECT_FALSE(static_cast<bool>(err_out));
    EXPECT_EQ(err_out.status, WARP_ERR_CUDA);
    EXPECT_EQ(err_out.error, "failed");
}

TEST(VmmArithmeticAndOpsTest, DriverOpsValidationAndUnsupportedGpuRejection) {
    const VmmDriverOps empty_ops;
    EXPECT_FALSE(empty_ops.valid());

    FakeVmmDriver driver;
    const VmmDriverOps full_ops = driver.make_ops();
    EXPECT_TRUE(full_ops.valid());

    // Nulling out each of the 14 required function pointers must fail valid().
    const std::array<std::function<void(VmmDriverOps&)>, 14U> clearers = {
        [](VmmDriverOps& o) { o.query_vmm_support = nullptr; },
        [](VmmDriverOps& o) { o.get_allocation_granularity = nullptr; },
        [](VmmDriverOps& o) { o.mem_get_info = nullptr; },
        [](VmmDriverOps& o) { o.mem_create = nullptr; },
        [](VmmDriverOps& o) { o.mem_release = nullptr; },
        [](VmmDriverOps& o) { o.mem_address_reserve = nullptr; },
        [](VmmDriverOps& o) { o.mem_address_free = nullptr; },
        [](VmmDriverOps& o) { o.mem_map = nullptr; },
        [](VmmDriverOps& o) { o.mem_unmap = nullptr; },
        [](VmmDriverOps& o) { o.mem_set_access = nullptr; },
        [](VmmDriverOps& o) { o.mem_get_access = nullptr; },
        [](VmmDriverOps& o) { o.mem_memset_async = nullptr; },
        [](VmmDriverOps& o) { o.mem_memcpy_h2d_async = nullptr; },
        [](VmmDriverOps& o) { o.stream_synchronize = nullptr; },
    };
    for (const auto& clear_fn : clearers) {
        VmmDriverOps broken = full_ops;
        clear_fn(broken);
        EXPECT_FALSE(broken.valid());
    }
    {
        VmmDriverOps neg_dev = full_ops;
        neg_dev.device_index = -1;
        EXPECT_FALSE(neg_dev.valid());
    }

    // Invalid ops rejected cleanly by PhysicalPageReservoir::create.
    {
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(empty_ops, cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);
    }

    // vmm_supported == false -> WARP_ERR_UNSUPPORTED_GPU.
    {
        FakeVmmDriver unsupported_drv;
        unsupported_drv.set_vmm_supported(false);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(unsupported_drv.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_UNSUPPORTED_GPU);
        unsupported_drv.expect_zero_leaks();
    }

    // Invalid granularities (0, 3 MiB, 4 MiB) -> WARP_ERR_UNSUPPORTED_GPU.
    for (const size_t bad_gran : std::array<size_t, 3U>{0U, 3U * kMiB, 4U * kMiB}) {
        FakeVmmDriver bad_gran_drv;
        bad_gran_drv.set_min_granularity(bad_gran);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(bad_gran_drv.make_ops(), cfg);
        EXPECT_FALSE(out.ok()) << "bad_gran=" << bad_gran;
        EXPECT_EQ(out.status, WARP_ERR_UNSUPPORTED_GPU) << "bad_gran=" << bad_gran;
        bad_gran_drv.expect_zero_leaks();
    }

    // Valid sub-2MiB divisor granularity (64 KiB) succeeds and is recorded.
    {
        FakeVmmDriver gran64_drv;
        gran64_drv.set_min_granularity(64U * kKiB);
        auto res = create_reservoir_or_fail(gran64_drv, 4ULL);
        ASSERT_NE(res, nullptr);
        EXPECT_EQ(res->min_granularity_bytes(), 64U * kKiB);
        res.reset();
        gran64_drv.expect_zero_leaks();
    }
}

// ============================================================================
// 2. TierBudget single-deduction & CudaGraphsPoolBudget
// ============================================================================

TEST(VmmTierBudgetAndGraphsPoolTest, SingleDeductionAcrossAllGpuTiers) {
    struct TierCase {
        uint64_t total_gib;
        uint64_t free_gib;
        uint64_t desktop_reserve;
        uint32_t sm_count;
        warp_gpu_tier_t expected_tier;
    };

    const std::array<TierCase, 5U> cases = {{
        {16ULL, 15ULL, kDesktopVramFallbackBytes, 36U, WARP_TIER_16G},
        {24ULL, 23ULL, 0ULL, 64U, WARP_TIER_24G},
        {32ULL, 31ULL, kDesktopVramFallbackBytes, 128U, WARP_TIER_32G},
        {48ULL, 47ULL, 0ULL, 144U, WARP_TIER_48G},
        {96ULL, 95ULL, 0ULL, 188U, WARP_TIER_96G},
    }};

    for (const TierCase& tc : cases) {
        const TierBudgetInput input{
            .vram_total_bytes = tc.total_gib * kGiB,
            .vram_free_bytes = tc.free_gib * kGiB,
            .desktop_reserve_bytes = tc.desktop_reserve,
            .sm_count = tc.sm_count,
        };
        const TierBudgetOutcome outcome = compute_tier_budget(input);
        ASSERT_TRUE(outcome.ok()) << "tier_gib=" << tc.total_gib;
        const TierBudget& b = *outcome.budget;
        EXPECT_EQ(b.tier, tc.expected_tier);

        const uint64_t max_pages = default_reservoir_max_pages(b);
        const uint64_t arena_pages =
            align_down_u64(b.vram_budget_for_arenas_bytes, kVmmPageBytes) / kVmmPageBytes;
        const uint64_t expected_pages = (b.va_scratch_bytes / kVmmPageBytes) + arena_pages;
        EXPECT_EQ(max_pages, expected_pages);

        // Zero double deduction: reservoir + graphs + cublaslt fits vram_usable within < 2 MiB.
        const uint64_t accounted =
            (max_pages * kVmmPageBytes) + b.cuda_graphs_pool_bytes + b.cublaslt_workspaces_bytes;
        EXPECT_LE(accounted, b.vram_usable_bytes);
        EXPECT_LT(b.vram_usable_bytes - accounted, kVmmPageBytes);

        // make_reservoir_config wires cap, desktop reserve, pinned MMU provider, and init_stream.
        const VmmStreamHandle stream = make_stream(0x55U);
        const PhysicalPageReservoirConfig cfg = make_reservoir_config(
            b, tc.desktop_reserve, []() noexcept { return 12ULL * kMiB; }, stream);
        EXPECT_EQ(cfg.max_pages, expected_pages);
        EXPECT_EQ(cfg.desktop_reserve_bytes, tc.desktop_reserve);
        EXPECT_EQ(cfg.init_stream, stream);
        ASSERT_TRUE(static_cast<bool>(cfg.pinned_mmu_vram_bytes_provider));
        EXPECT_EQ(cfg.pinned_mmu_vram_bytes_provider(), 12ULL * kMiB);
    }

    // Non-2MiB-aligned vram_budget_for_arenas_bytes rounds down without double deduction.
    TierBudget custom_budget;
    custom_budget.va_scratch_bytes = kVaScratchBytes;
    custom_budget.vram_budget_for_arenas_bytes = (10ULL * kVmmPageBytes) + (kVmmPageBytes - 1ULL);
    EXPECT_EQ(default_reservoir_max_pages(custom_budget),
              (kVaScratchBytes / kVmmPageBytes) + 10ULL);
}

TEST(VmmTierBudgetAndGraphsPoolTest, CudaGraphsPoolBudgetLifecycleErrorsAndThreads) {
    const TierBudgetOutcome tier16 = compute_tier_budget(TierBudgetInput{
        .vram_total_bytes = 16ULL * kGiB,
        .vram_free_bytes = 15ULL * kGiB,
        .desktop_reserve_bytes = kDesktopVramFallbackBytes,
        .sm_count = 36U,
    });
    ASSERT_TRUE(tier16.ok());

    auto pool = CudaGraphsPoolBudget::from_tier_budget(*tier16.budget);
    const uint64_t cap = tier16.budget->cuda_graphs_pool_bytes;
    EXPECT_EQ(pool.capacity_bytes(), cap);
    EXPECT_EQ(pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.available_bytes(), cap);
    EXPECT_EQ(pool.peak_reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.estimated_remaining_graphs(), cap / kEstimatedBytesPerGraph);

    // Reject 0-byte reserve and release.
    EXPECT_EQ(pool.try_reserve(0ULL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(0ULL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(kEstimatedBytesPerGraph), WARP_ERR_INVALID_ARG);

    // Default reserve (22 MiB) & custom reserve.
    EXPECT_EQ(pool.try_reserve(), WARP_OK);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.peak_reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.available_bytes(), cap - kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.estimated_remaining_graphs(),
              (cap - kEstimatedBytesPerGraph) / kEstimatedBytesPerGraph);

    const uint64_t rem = pool.available_bytes();
    EXPECT_EQ(pool.try_reserve(rem + 1ULL), WARP_REFUSED_CAPACITY);
    EXPECT_EQ(pool.try_reserve(std::numeric_limits<uint64_t>::max()), WARP_REFUSED_CAPACITY);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);

    // Exact fill to capacity.
    EXPECT_EQ(pool.try_reserve(rem), WARP_OK);
    EXPECT_EQ(pool.available_bytes(), 0ULL);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);
    EXPECT_EQ(pool.estimated_remaining_graphs(), 0ULL);
    EXPECT_EQ(pool.try_reserve(1ULL), WARP_REFUSED_CAPACITY);

    // Release preserves peak; underflow and double-release rejected.
    EXPECT_EQ(pool.release(rem), WARP_OK);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);
    EXPECT_EQ(pool.release(kEstimatedBytesPerGraph + 1ULL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(), WARP_OK);
    EXPECT_EQ(pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.release(), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);

    // Multi-threaded contention under std::jthread.
    CudaGraphsPoolBudget mt_pool(64ULL * kMiB);
    constexpr size_t kThreads = 8U;
    constexpr size_t kIters = 200U;
    std::atomic<uint64_t> errors{0ULL};
    {
        std::vector<std::jthread> workers;
        workers.reserve(kThreads);
        for (size_t t = 0U; t < kThreads; ++t) {
            workers.emplace_back([&mt_pool, &errors]() {
                for (size_t i = 0U; i < kIters; ++i) {
                    if (mt_pool.try_reserve(1ULL * kMiB) != WARP_OK) {
                        errors.fetch_add(1ULL);
                        continue;
                    }
                    if (mt_pool.release(1ULL * kMiB) != WARP_OK) {
                        errors.fetch_add(1ULL);
                    }
                }
            });
        }
    }
    EXPECT_EQ(errors.load(), 0ULL);
    EXPECT_EQ(mt_pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(mt_pool.available_bytes(), 64ULL * kMiB);
    EXPECT_GT(mt_pool.peak_reserved_bytes(), 0ULL);
    EXPECT_LE(mt_pool.peak_reserved_bytes(), 64ULL * kMiB);
}

// ============================================================================
// 3. PhysicalPageReservoir lifecycle, LIFO, headroom guard, & fault injection
// ============================================================================

TEST(PhysicalPageReservoirTest, ZeroPageInitSequenceAndCoherence) {
    FakeVmmDriver driver;
    const VmmStreamHandle init_stream = make_stream(0x1234U);

    {
        auto res = create_reservoir_or_fail(driver, 8ULL, 0ULL, {}, init_stream);
        ASSERT_NE(res, nullptr);

        EXPECT_NE(res->zero_page_handle(), 0ULL);
        EXPECT_EQ(res->zero_page_bytes(), kVmmPageBytes);
        EXPECT_EQ(res->max_pages(), 8ULL);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_TRUE(driver.is_handle_zeroed(res->zero_page_handle()));
        EXPECT_EQ(driver.last_memset_stream(), init_stream);
        EXPECT_EQ(driver.last_reserve_alignment(), kVmmPageBytes);
        EXPECT_EQ(driver.live_handle_count(), 1U);
        EXPECT_EQ(driver.live_reservation_count(), 0U);
        EXPECT_EQ(driver.active_mapping_count(), 0U);
        EXPECT_EQ(driver.reserve_calls(), 1ULL);
        EXPECT_EQ(driver.free_calls(), 1ULL);
        EXPECT_EQ(driver.create_calls(), 1ULL);
        EXPECT_EQ(driver.map_calls(), 1ULL);
        EXPECT_EQ(driver.unmap_calls(), 1ULL);
        EXPECT_EQ(driver.set_access_calls(), 1ULL);
        EXPECT_EQ(driver.memset_calls(), 1ULL);
        EXPECT_EQ(driver.sync_calls(), 1ULL);

        // Verify strict Reserve -> Map -> SetAccess -> Memset -> StreamSync -> Unmap -> Free order.
        const std::array<std::string_view, 7U> expected_seq = {
            "Reserve", "Map", "SetAccess", "Memset", "StreamSync", "Unmap", "Free"};
        expect_event_subsequence(driver.events(), expected_seq);

        const auto streams = driver.synced_streams();
        ASSERT_FALSE(streams.empty());
        EXPECT_EQ(streams.back(), init_stream);
    }

    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, CreateFaultInjectionAtEveryStepZeroLeaks) {
    // Reject max_pages == 0.
    {
        FakeVmmDriver driver;
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 0ULL;
        auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_REFUSED_CAPACITY);
        driver.expect_zero_leaks();
    }

    // Reject headroom failure during Zero-Page creation.
    {
        FakeVmmDriver driver;
        driver.set_vram_free_bytes(kVmmPageBytes + (10ULL * kMiB) - 1ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        cfg.desktop_reserve_bytes = 6ULL * kMiB;
        cfg.pinned_mmu_vram_bytes_provider = []() noexcept { return 4ULL * kMiB; };
        auto out = PhysicalPageReservoir::create(driver.make_ops(), std::move(cfg));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_REFUSED_CAPACITY);
        driver.expect_zero_leaks();
    }

    struct FaultCase {
        VmmOp op;
        warp_status_t status;
        const char* name;
    };

    const std::array<FaultCase, 11U> cases = {{
        {VmmOp::QueryVmmSupport, WARP_ERR_CUDA, "query_vmm_support"},
        {VmmOp::GetAllocationGranularity, WARP_ERR_CUDA, "get_allocation_granularity"},
        {VmmOp::MemGetInfo, WARP_ERR_CUDA, "mem_get_info"},
        {VmmOp::MemCreate, WARP_ERR_OUT_OF_MEMORY, "mem_create"},
        {VmmOp::MemAddressReserve, WARP_ERR_OUT_OF_MEMORY, "mem_address_reserve"},
        {VmmOp::MemMap, WARP_ERR_CUDA, "mem_map"},
        {VmmOp::MemSetAccess, WARP_ERR_CUDA, "mem_set_access"},
        {VmmOp::MemMemsetAsync, WARP_ERR_CUDA, "mem_memset_async"},
        {VmmOp::StreamSynchronize, WARP_ERR_CUDA, "stream_synchronize"},
        {VmmOp::MemUnmap, WARP_ERR_CUDA, "mem_unmap"},
        {VmmOp::MemAddressFree, WARP_ERR_CUDA, "mem_address_free"},
    }};

    for (const FaultCase& fc : cases) {
        FakeVmmDriver driver;
        driver.inject_fault(fc.op, 1ULL, fc.status);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok()) << "step=" << fc.name;
        EXPECT_EQ(out.status, fc.status) << "step=" << fc.name;
        if (fc.op == VmmOp::MemUnmap || fc.op == VmmOp::MemAddressFree) {
            // Driver refused teardown of temp VA, but Zero-Page physical handle MUST be released
            // and both teardown calls MUST have been attempted.
            EXPECT_EQ(driver.live_handle_count(), 0U) << "step=" << fc.name;
            EXPECT_GE(driver.unmap_calls(), 1ULL) << "step=" << fc.name;
            EXPECT_GE(driver.free_calls(), 1ULL) << "step=" << fc.name;
            EXPECT_EQ(driver.release_calls(), 1ULL) << "step=" << fc.name;
        } else {
            driver.expect_zero_leaks();
        }
    }
}

TEST(PhysicalPageReservoirTest, LazyCreationStaticCapSetMaxPagesAndLifo) {
    FakeVmmDriver driver;
    {
        // max_pages == 1 means only Zero-Page fits (0 allocatable pages).
        auto res1 = create_reservoir_or_fail(driver, 1ULL);
        ASSERT_NE(res1, nullptr);
        const auto fail_cap = res1->acquire_page();
        EXPECT_FALSE(fail_cap.ok());
        EXPECT_EQ(fail_cap.status, WARP_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();

    {
        // max_pages == 5 -> 4 allocatable pages (Zero-Page consumes 1).
        auto res = create_reservoir_or_fail(driver, 5ULL);
        ASSERT_NE(res, nullptr);
        const uint64_t creates_after_init = driver.create_calls();

        auto a1 = res->acquire_page();
        auto a2 = res->acquire_page();
        ASSERT_TRUE(a1.ok());
        ASSERT_TRUE(a2.ok());
        EXPECT_NE(*a1.value, *a2.value);
        EXPECT_NE(*a1.value, res->zero_page_handle());
        EXPECT_EQ(res->created_pages(), 2U);
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(driver.create_calls(), creates_after_init + 2ULL);

        // Lower cap to 3 (2 allocatable pages): 3rd acquire must be refused.
        res->set_max_pages(3ULL);
        EXPECT_EQ(res->max_pages(), 3ULL);
        const auto refused_lowered = res->acquire_page();
        EXPECT_FALSE(refused_lowered.ok());
        EXPECT_EQ(refused_lowered.status, WARP_REFUSED_CAPACITY);

        // Raise cap to 5 (4 allocatable pages): 3rd & 4th succeed, 5th refused.
        res->set_max_pages(5ULL);
        auto a3 = res->acquire_page();
        auto a4 = res->acquire_page();
        ASSERT_TRUE(a3.ok());
        ASSERT_TRUE(a4.ok());
        EXPECT_EQ(res->created_pages(), 4U);
        EXPECT_EQ(res->in_use_pages(), 4U);

        const auto refused_cap = res->acquire_page();
        EXPECT_FALSE(refused_cap.ok());
        EXPECT_EQ(refused_cap.status, WARP_REFUSED_CAPACITY);

        // TLB-warm LIFO ordering without calling mem_release.
        const uint64_t releases_before = driver.release_calls();
        const uint64_t creates_before = driver.create_calls();
        EXPECT_EQ(res->release_page(*a1.value), WARP_OK);
        EXPECT_EQ(res->release_page(*a2.value), WARP_OK);
        EXPECT_EQ(res->release_page(*a3.value), WARP_OK);
        EXPECT_EQ(res->release_page(*a4.value), WARP_OK);
        EXPECT_EQ(driver.release_calls(), releases_before);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        // Must pop in exact LIFO order: a4, a3, a2, a1, with zero new mem_create calls.
        auto r4 = res->acquire_page();
        auto r3 = res->acquire_page();
        auto r2 = res->acquire_page();
        auto r1 = res->acquire_page();
        ASSERT_TRUE(r4.ok() && r3.ok() && r2.ok() && r1.ok());
        EXPECT_EQ(*r4.value, *a4.value);
        EXPECT_EQ(*r3.value, *a3.value);
        EXPECT_EQ(*r2.value, *a2.value);
        EXPECT_EQ(*r1.value, *a1.value);
        EXPECT_EQ(driver.create_calls(), creates_before);

        EXPECT_EQ(res->release_page(*r1.value), WARP_OK);
        EXPECT_EQ(res->release_page(*r2.value), WARP_OK);
        EXPECT_EQ(res->release_page(*r3.value), WARP_OK);
        EXPECT_EQ(res->release_page(*r4.value), WARP_OK);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, LiveHeadroomGuardOverflowAndDriverErrors) {
    FakeVmmDriver driver;
    std::atomic<uint64_t> pinned_mmu_bytes{10ULL * kMiB};
    constexpr uint64_t kDesktopReserve = 100ULL * kMiB;

    {
        auto res = create_reservoir_or_fail(
            driver, 16ULL, kDesktopReserve,
            [&pinned_mmu_bytes]() noexcept { return pinned_mmu_bytes.load(); });
        ASSERT_NE(res, nullptr);

        // Required free = 2 MiB + 100 MiB + 10 MiB = 112 MiB.
        driver.set_vram_free_bytes((112ULL * kMiB) - 1ULL);
        const uint64_t creates_before = driver.create_calls();
        auto fail_low = res->acquire_page();
        EXPECT_FALSE(fail_low.ok());
        EXPECT_EQ(fail_low.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(driver.create_calls(), creates_before);

        // Exact boundary passes.
        driver.set_vram_free_bytes(112ULL * kMiB);
        auto ok_exact = res->acquire_page();
        ASSERT_TRUE(ok_exact.ok());
        EXPECT_EQ(res->release_page(*ok_exact.value), WARP_OK);

        // Growing dynamic pinned MMU provider triggers headroom refusal on next create.
        driver.set_vram_free_bytes(130ULL * kMiB);
        auto p1 = res->acquire_page();
        ASSERT_TRUE(p1.ok());
        pinned_mmu_bytes.store(30ULL * kMiB);
        auto fail_pinned = res->acquire_page();
        EXPECT_FALSE(fail_pinned.ok());
        EXPECT_EQ(fail_pinned.status, WARP_REFUSED_CAPACITY);

        // Overflow in 2 MiB + desktop_reserve + pinned_mmu_bytes -> WARP_REFUSED_CAPACITY.
        pinned_mmu_bytes.store(std::numeric_limits<uint64_t>::max() - (50ULL * kMiB));
        driver.set_vram_free_bytes(std::numeric_limits<uint64_t>::max());
        auto fail_overflow = res->acquire_page();
        EXPECT_FALSE(fail_overflow.ok());
        EXPECT_EQ(fail_overflow.status, WARP_REFUSED_CAPACITY);

        // Driver error on mem_get_info and mem_create propagates cleanly.
        pinned_mmu_bytes.store(0ULL);
        driver.set_vram_free_bytes(10ULL * kGiB);
        driver.inject_fault(VmmOp::MemGetInfo, 1ULL, WARP_ERR_CUDA);
        auto fail_info = res->acquire_page();
        EXPECT_FALSE(fail_info.ok());
        EXPECT_EQ(fail_info.status, WARP_ERR_CUDA);

        driver.inject_fault(VmmOp::MemCreate, 1ULL, WARP_ERR_OUT_OF_MEMORY);
        auto fail_create = res->acquire_page();
        EXPECT_FALSE(fail_create.ok());
        EXPECT_EQ(fail_create.status, WARP_ERR_OUT_OF_MEMORY);

        EXPECT_EQ(res->release_page(*p1.value), WARP_OK);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, ReservePagesTrimColdestFirstAndFaultMidLoop) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 8ULL, 100ULL * kMiB);
        ASSERT_NE(res, nullptr);

        // Reserve 0 is a no-op; reserve > (max_pages - 1) fails capacity.
        EXPECT_EQ(res->reserve_pages(0U), WARP_OK);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->reserve_pages(8U), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(res->created_pages(), 0U);

        // Normal reserve_pages(4) + idempotent smaller reserve_pages(2).
        EXPECT_EQ(res->reserve_pages(4U), WARP_OK);
        EXPECT_EQ(res->created_pages(), 4U);
        EXPECT_EQ(res->free_pool_pages(), 4U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->reserve_pages(2U), WARP_OK);
        EXPECT_EQ(res->created_pages(), 4U);

        // Mid-loop headroom failure during reserve_pages(7): allows only 1 more page then refuses.
        driver.set_vram_free_bytes((100ULL * kMiB) + (2ULL * kVmmPageBytes) - 1ULL);
        EXPECT_EQ(res->reserve_pages(7U), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(res->created_pages(), 5U);
        EXPECT_EQ(res->free_pool_pages(), 5U);

        // Drain all 5 and trim to 0 so we can test exact LIFO coldest-first eviction.
        driver.set_vram_free_bytes(10ULL * kGiB);
        EXPECT_EQ(res->trim_free_pool(0U), WARP_OK);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 0U);

        auto h1 = res->acquire_page();
        auto h2 = res->acquire_page();
        auto h3 = res->acquire_page();
        auto h4 = res->acquire_page();
        ASSERT_TRUE(h1.ok() && h2.ok() && h3.ok() && h4.ok());
        EXPECT_EQ(res->release_page(*h1.value), WARP_OK); // coldest
        EXPECT_EQ(res->release_page(*h2.value), WARP_OK);
        EXPECT_EQ(res->release_page(*h3.value), WARP_OK);
        EXPECT_EQ(res->release_page(*h4.value), WARP_OK); // hottest LIFO top

        // trim_free_pool(2) releases coldest h1, h2 and keeps warm top h3, h4.
        EXPECT_EQ(res->trim_free_pool(2U), WARP_OK);
        EXPECT_EQ(res->created_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);
        EXPECT_FALSE(driver.is_handle_live(*h1.value));
        EXPECT_FALSE(driver.is_handle_live(*h2.value));
        EXPECT_TRUE(driver.is_handle_live(*h3.value));
        EXPECT_TRUE(driver.is_handle_live(*h4.value));

        // Trim above current free pool is a no-op.
        EXPECT_EQ(res->trim_free_pool(10U), WARP_OK);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        // Verify warm LIFO top is preserved (h4 then h3).
        auto top1 = res->acquire_page();
        auto top2 = res->acquire_page();
        ASSERT_TRUE(top1.ok() && top2.ok());
        EXPECT_EQ(*top1.value, *h4.value);
        EXPECT_EQ(*top2.value, *h3.value);

        // Acquire 2 more and release all 4 to test mem_release fault mid-trim.
        auto h5 = res->acquire_page();
        auto h6 = res->acquire_page();
        ASSERT_TRUE(h5.ok() && h6.ok());
        EXPECT_EQ(res->release_page(*top2.value), WARP_OK);
        EXPECT_EQ(res->release_page(*top1.value), WARP_OK);
        EXPECT_EQ(res->release_page(*h5.value), WARP_OK);
        EXPECT_EQ(res->release_page(*h6.value), WARP_OK);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        driver.inject_fault(VmmOp::MemRelease, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(res->trim_free_pool(0U), WARP_ERR_CUDA);
        // 1st handle released, 2nd failed -> 3 remain live in free_pool_ (+ 1 Zero-Page).
        EXPECT_EQ(res->free_pool_pages(), 3U);
        EXPECT_EQ(res->created_pages(), 3U);
        EXPECT_EQ(driver.live_handle_count(), 4U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, RejectsInvalidDoubleZeroAndUnknownReleases) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);

        EXPECT_EQ(res->release_page(0ULL), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(res->release_page(res->zero_page_handle()), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(res->release_page(999999ULL), WARP_ERR_INVALID_ARG);

        auto h = res->acquire_page();
        ASSERT_TRUE(h.ok());
        EXPECT_EQ(res->release_page(*h.value), WARP_OK);
        // Double release must fail deterministically.
        EXPECT_EQ(res->release_page(*h.value), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, MultithreadedAcquireReleaseContention) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 33ULL);
        ASSERT_NE(res, nullptr);

        constexpr size_t kThreads = 8U;
        constexpr size_t kIters = 100U;
        std::atomic<uint64_t> errors{0ULL};
        {
            std::vector<std::jthread> workers;
            workers.reserve(kThreads);
            for (size_t t = 0U; t < kThreads; ++t) {
                workers.emplace_back([&res, &errors, t]() {
                    for (size_t i = 0U; i < kIters; ++i) {
                        const size_t batch = (i + t) % 3U + 1U;
                        std::vector<VmmPhysHandle> held;
                        held.reserve(batch);
                        for (size_t b = 0U; b < batch; ++b) {
                            auto out = res->acquire_page();
                            if (!out.ok() || *out.value == 0ULL ||
                                *out.value == res->zero_page_handle()) {
                                errors.fetch_add(1ULL);
                                break;
                            }
                            held.push_back(*out.value);
                        }
                        for (const VmmPhysHandle h : held) {
                            if (res->release_page(h) != WARP_OK) {
                                errors.fetch_add(1ULL);
                            }
                        }
                    }
                });
            }
        }
        EXPECT_EQ(errors.load(), 0ULL);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), res->created_pages());
        EXPECT_LE(res->created_pages(), 32U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, InvalidDriverReturnValuesZeroLeaks) {
    // zero_handle == 0 returned by mem_create -> WARP_ERR_INTERNAL, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_create_handle(0ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // temp_va == 0 returned by mem_address_reserve -> WARP_ERR_INTERNAL, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_reserve_va(0ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // Misaligned temp_va returned by mem_address_reserve -> WARP_ERR_INTERNAL, freed, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_reserve_va(0x1000001000ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // acquire_page rejects null handle and handle colliding with zero_page_handle.
    {
        FakeVmmDriver driver;
        {
            auto res = create_reservoir_or_fail(driver, 4ULL);
            ASSERT_NE(res, nullptr);

            driver.override_next_create_handle(0ULL);
            const auto null_h = res->acquire_page();
            EXPECT_FALSE(null_h.ok());
            EXPECT_EQ(null_h.status, WARP_ERR_INTERNAL);

            driver.override_next_create_handle(res->zero_page_handle());
            const auto zero_h = res->acquire_page();
            EXPECT_FALSE(zero_h.ok());
            EXPECT_EQ(zero_h.status, WARP_ERR_INTERNAL);
            EXPECT_EQ(res->created_pages(), 0U);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }
}

TEST(PhysicalPageReservoirTest, LoweredMaxPagesEnforcedWithFreePool) {
    // Regression (Major #3): lowered set_max_pages must cap in-use pages even when free_pool_ is
    // non-empty (both cap = 2 and cap = 0).
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);

        std::array<VmmPhysHandle, 4U> pages{};
        for (VmmPhysHandle& h : pages) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            h = *out.value;
        }
        for (const VmmPhysHandle h : pages) {
            ASSERT_EQ(res->release_page(h), WARP_OK);
        }
        ASSERT_EQ(res->free_pool_pages(), 4U);
        ASSERT_EQ(res->in_use_pages(), 0U);

        // Lower cap to 3 (allocatable cap = 2): 2 acquires succeed, 3rd MUST be refused even
        // though 2 idle pages remain in free_pool_.
        res->set_max_pages(3ULL);
        const auto a1 = res->acquire_page();
        const auto a2 = res->acquire_page();
        ASSERT_TRUE(a1.ok());
        ASSERT_TRUE(a2.ok());
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        const auto refused = res->acquire_page();
        EXPECT_FALSE(refused.ok());
        EXPECT_EQ(refused.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        ASSERT_EQ(res->release_page(*a1.value), WARP_OK);
        ASSERT_EQ(res->release_page(*a2.value), WARP_OK);
        ASSERT_EQ(res->free_pool_pages(), 4U);
        ASSERT_EQ(res->in_use_pages(), 0U);

        // Lower cap to 1 (allocatable cap = 0) and 0: must refuse immediately with idle pages.
        res->set_max_pages(1ULL);
        const auto refused_cap1 = res->acquire_page();
        EXPECT_FALSE(refused_cap1.ok());
        EXPECT_EQ(refused_cap1.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        res->set_max_pages(0ULL);
        const auto refused_cap0 = res->acquire_page();
        EXPECT_FALSE(refused_cap0.ok());
        EXPECT_EQ(refused_cap0.status, WARP_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, HandleSetBackwardShiftEraseStress) {
    // HandleSet backward-shift erase stress: insert 32+ handles, erase alternating/colliding
    // handles, verify contains/double-release rejection, and re-insert across multiple rounds.
    FakeVmmDriver driver;
    {
        constexpr size_t kInitialHandles = 32U;
        constexpr size_t kPeakHandles = 48U;
        auto res = create_reservoir_or_fail(driver, kPeakHandles + 1ULL);
        ASSERT_NE(res, nullptr);

        std::vector<VmmPhysHandle> handles;
        handles.reserve(kPeakHandles);
        std::unordered_set<VmmPhysHandle> active;
        active.reserve(kPeakHandles);

        for (size_t i = 0U; i < kInitialHandles; ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
            handles.push_back(*out.value);
        }
        EXPECT_EQ(res->in_use_pages(), kInitialHandles);

        // Erase alternating (even) handles to trigger backward-shift across probe clusters.
        for (size_t i = 0U; i < kInitialHandles; i += 2U) {
            ASSERT_EQ(res->release_page(handles[i]), WARP_OK);
            active.erase(handles[i]);
        }
        EXPECT_EQ(res->in_use_pages(), kInitialHandles / 2U);

        // Erased handles must fail double-release; unknown handles also rejected.
        for (size_t i = 0U; i < kInitialHandles; i += 2U) {
            EXPECT_EQ(res->release_page(handles[i]), WARP_ERR_INVALID_ARG);
        }
        EXPECT_EQ(res->release_page(0xDEADBEEFULL), WARP_ERR_INVALID_ARG);

        // Re-insert the 16 released handles + grow to 48 (triggers rehash + new clusters).
        for (size_t i = 0U; i < kPeakHandles - (kInitialHandles / 2U); ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
        }
        EXPECT_EQ(res->in_use_pages(), kPeakHandles);
        EXPECT_EQ(active.size(), kPeakHandles);

        // Release in reverse order, interleaved with re-acquires, then drain completely.
        const std::vector<VmmPhysHandle> ordered(active.begin(), active.end());
        for (size_t i = ordered.size(); i-- > 0U;) {
            if ((i % 3U) != 0U) {
                ASSERT_EQ(res->release_page(ordered[i]), WARP_OK);
                active.erase(ordered[i]);
                EXPECT_EQ(res->release_page(ordered[i]), WARP_ERR_INVALID_ARG);
            }
        }
        const size_t freed_now = kPeakHandles - active.size();
        for (size_t i = 0U; i < freed_now; ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
        }
        EXPECT_EQ(res->in_use_pages(), kPeakHandles);

        for (const VmmPhysHandle h : active) {
            ASSERT_EQ(res->release_page(h), WARP_OK);
        }
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const VmmPhysHandle h : active) {
            EXPECT_EQ(res->release_page(h), WARP_ERR_INVALID_ARG);
        }
    }
    driver.expect_zero_leaks();
}

// ============================================================================
// 4. StreamQuiescer
// ============================================================================

TEST(StreamQuiescerTest, RegistrationSyncFailureAbortAndNullOps) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());

    EXPECT_EQ(quiescer.registered_stream_count(), 0U);

    // Quiesce with 0 registered streams invokes fn without driver sync calls.
    bool ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WARP_OK;
    }),
              WARP_OK);
    EXPECT_TRUE(ran);
    EXPECT_EQ(driver.sync_calls(), 0ULL);

    const VmmStreamHandle s1 = make_stream(0x10U);
    const VmmStreamHandle s2 = make_stream(0x20U);
    EXPECT_EQ(quiescer.register_stream(nullptr), WARP_OK);
    EXPECT_EQ(quiescer.register_stream(s1), WARP_OK);
    EXPECT_EQ(quiescer.register_stream(s2), WARP_OK);
    EXPECT_EQ(quiescer.registered_stream_count(), 3U);

    // Reject duplicate registrations and unknown unregistrations.
    EXPECT_EQ(quiescer.register_stream(nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.register_stream(s1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.unregister_stream(make_stream(0x99U)), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.registered_stream_count(), 3U);

    EXPECT_EQ(quiescer.unregister_stream(s1), WARP_OK);
    EXPECT_EQ(quiescer.unregister_stream(s1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.registered_stream_count(), 2U);

    // Quiesce syncs remaining streams (nullptr and s2) and runs fn.
    driver.clear_synced_streams();
    ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WARP_OK;
    }),
              WARP_OK);
    EXPECT_TRUE(ran);
    const auto synced = driver.synced_streams();
    ASSERT_EQ(synced.size(), 2U);
    EXPECT_EQ(synced[0], nullptr);
    EXPECT_EQ(synced[1], s2);

    // Failure on stream_synchronize #2 aborts immediately without calling fn.
    driver.inject_fault(VmmOp::StreamSynchronize, 2ULL, WARP_ERR_CUDA);
    ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WARP_OK;
    }),
              WARP_ERR_CUDA);
    EXPECT_FALSE(ran);

    // Null ops stream_synchronize fails cleanly without running fn.
    StreamQuiescer bad_quiescer(VmmDriverOps{});
    EXPECT_EQ(bad_quiescer.register_stream(s1), WARP_OK);
    ran = false;
    EXPECT_EQ(bad_quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WARP_OK;
    }),
              WARP_ERR_INTERNAL);
    EXPECT_FALSE(ran);
}

TEST(StreamQuiescerTest, ExecutionGuardAndQuiesceMutualExclusionDeterministic) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x42U)), WARP_OK);

    // Default-constructed and moved ExecutionGuard ownership.
    {
        const StreamQuiescer::ExecutionGuard empty_guard;
        EXPECT_FALSE(empty_guard.owns_lock());

        auto g1 = quiescer.acquire_execution_guard();
        EXPECT_TRUE(g1.owns_lock());
        auto g2 = steal(g1);
        EXPECT_FALSE(g1.owns_lock());
        EXPECT_TRUE(g2.owns_lock());

        StreamQuiescer::ExecutionGuard g3;
        move_assign(g3, g2);
        EXPECT_FALSE(g2.owns_lock());
        EXPECT_TRUE(g3.owns_lock());
    }

    // Direction 1: Multiple shared ExecutionGuards coexist and block quiesce_and_run.
    {
        std::latch guards_held(2);
        std::latch release_guards(1);
        std::latch quiescer_started(1);
        std::atomic<bool> guards_released{false};
        std::atomic<bool> quiesce_entered{false};
        std::atomic<bool> saw_guards_released{false};

        std::jthread holder1([&quiescer, &guards_held, &release_guards]() {
            const auto g = quiescer.acquire_execution_guard();
            guards_held.count_down();
            release_guards.wait();
        });
        std::jthread holder2([&quiescer, &guards_held, &release_guards]() {
            const auto g = quiescer.acquire_execution_guard();
            guards_held.count_down();
            release_guards.wait();
        });

        // Both shared guards acquired concurrently without deadlocking each other.
        guards_held.wait();

        std::jthread quiesce_thread([&quiescer, &quiescer_started, &guards_released,
                                     &quiesce_entered, &saw_guards_released]() {
            quiescer_started.count_down();
            const warp_status_t st = quiescer.quiesce_and_run(
                [&guards_released, &quiesce_entered, &saw_guards_released]() {
                    saw_guards_released.store(guards_released.load());
                    quiesce_entered.store(true);
                    return WARP_OK;
                });
            EXPECT_EQ(st, WARP_OK);
        });

        quiescer_started.wait();
        EXPECT_FALSE(quiesce_entered.load());
        guards_released.store(true);
        release_guards.count_down();
        holder1.join();
        holder2.join();
        quiesce_thread.join();

        EXPECT_TRUE(quiesce_entered.load());
        EXPECT_TRUE(saw_guards_released.load());
    }

    // Direction 2: Active quiesce_and_run (unique_lock) blocks new ExecutionGuards until done.
    {
        std::latch in_quiesce(1);
        std::latch allow_quiesce_exit(1);
        std::latch launcher_started(1);
        std::atomic<bool> quiesce_finished{false};
        std::atomic<bool> guard_acquired{false};
        std::atomic<bool> saw_quiesce_finished{false};

        std::jthread quiesce_thread([&quiescer, &in_quiesce, &allow_quiesce_exit,
                                     &quiesce_finished]() {
            const warp_status_t st =
                quiescer.quiesce_and_run([&in_quiesce, &allow_quiesce_exit, &quiesce_finished]() {
                    in_quiesce.count_down();
                    allow_quiesce_exit.wait();
                    quiesce_finished.store(true);
                    return WARP_OK;
                });
            EXPECT_EQ(st, WARP_OK);
        });

        in_quiesce.wait();

        std::jthread launcher_thread([&quiescer, &launcher_started, &quiesce_finished,
                                      &guard_acquired, &saw_quiesce_finished]() {
            launcher_started.count_down();
            const auto guard = quiescer.acquire_execution_guard();
            EXPECT_TRUE(guard.owns_lock());
            saw_quiesce_finished.store(quiesce_finished.load());
            guard_acquired.store(true);
        });

        launcher_started.wait();
        EXPECT_FALSE(guard_acquired.load());
        allow_quiesce_exit.count_down();
        quiesce_thread.join();
        launcher_thread.join();

        EXPECT_TRUE(guard_acquired.load());
        EXPECT_TRUE(saw_quiesce_finished.load());
    }
}

} // namespace
} // namespace warp
