#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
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

VirtualArenaConfig make_arena_cfg(uint64_t virtual_bytes, size_t trailing_guard_pages = 1U,
                                  std::vector<size_t> internal_guard_pages = {}) {
    return VirtualArenaConfig{.virtual_bytes = virtual_bytes,
                              .trailing_guard_pages = trailing_guard_pages,
                              .internal_guard_pages = std::move(internal_guard_pages)};
}

// ============================================================================
// 5. VirtualArena transitions, fault injection, rollback, & poisoned state
// ============================================================================

TEST(VirtualArenaTest, CreationLayoutContiguousSetAccessAndInvalidConfigs) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    auto res = create_reservoir_or_fail(driver, 16ULL);
    ASSERT_NE(res, nullptr);

    // Invalid configurations rejected without leaking.
    {
        auto out = VirtualArena::create(*res, quiescer, VirtualArenaConfig{});
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(kVmmPageBytes + 4096ULL, 1U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(kVmmPageBytes, 0U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);

        out = VirtualArena::create(
            *res, quiescer,
            make_arena_cfg(align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes),
                           2U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes, 1U, {2U}));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer,
                                   make_arena_cfg(4ULL * kVmmPageBytes, 1U, {1U, 1U}));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);
    }

    // Valid arena with internal + trailing guard pages issues 1 contiguous mem_set_access(Read).
    {
        const uint64_t set_access_before = driver.set_access_calls();
        auto out =
            VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes, 2U, {1U}));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        EXPECT_TRUE(arena.valid());
        EXPECT_TRUE(static_cast<bool>(arena));
        EXPECT_EQ(driver.last_reserve_alignment(), kVmmPageBytes);
        EXPECT_EQ(driver.set_access_calls(), set_access_before + 1ULL);
        EXPECT_EQ(arena.usable_pages(), 4U);
        EXPECT_EQ(arena.usable_bytes(), 4U * kVmmPageBytes);
        EXPECT_EQ(arena.trailing_guard_pages(), 2U);
        EXPECT_EQ(arena.total_pages(), 6U);
        EXPECT_EQ(arena.reserved_bytes(), 6U * kVmmPageBytes);
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.poison_status(), WARP_OK);

        EXPECT_FALSE(arena.is_guard_page(0U));
        EXPECT_TRUE(arena.is_guard_page(1U));
        EXPECT_FALSE(arena.is_guard_page(2U));
        EXPECT_FALSE(arena.is_guard_page(3U));
        EXPECT_TRUE(arena.is_guard_page(4U));
        EXPECT_TRUE(arena.is_guard_page(5U));
        EXPECT_FALSE(arena.is_guard_page(6U));

        for (size_t i = 0U; i < arena.total_pages(); ++i) {
            const VmmDevicePtr expected_va = arena.base_va() + (i * kVmmPageBytes);
            EXPECT_EQ(arena.page_va(i), expected_va);
            const auto checked = arena.checked_page_va(i);
            ASSERT_TRUE(checked.ok());
            EXPECT_EQ(*checked.value, expected_va);
            EXPECT_FALSE(arena.is_page_mapped(i));
            EXPECT_EQ(driver.mapping_handle(expected_va), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(expected_va), VmmAccessProt::Read);
        }
        EXPECT_EQ(arena.page_va(6U), 0ULL);
        EXPECT_EQ(arena.page_handle(6U), 0ULL);
        EXPECT_FALSE(arena.checked_page_va(6U).ok());
    }

    res.reset();
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, CreationFaultInjectionZeroLeaks) {
    struct CreateFault {
        VmmOp op;
        uint64_t call_num;
        const char* label;
    };

    const std::array<CreateFault, 4U> faults = {{
        {VmmOp::MemAddressReserve, 1ULL, "reserve"},
        {VmmOp::MemMap, 1ULL, "map_slot_0"},
        {VmmOp::MemMap, 3ULL, "map_slot_2"},
        {VmmOp::MemSetAccess, 1ULL, "set_access"},
    }};

    for (const CreateFault& f : faults) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(f.op, f.call_num, WARP_ERR_CUDA);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok()) << f.label;
            EXPECT_EQ(out.status, WARP_ERR_CUDA) << f.label;
            EXPECT_EQ(driver.live_reservation_count(), 0U) << f.label;
            EXPECT_EQ(driver.active_mapping_count(), 0U) << f.label;
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, HappyPathTransitionsOrder) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        ASSERT_EQ(res->reserve_pages(4U), WARP_OK);

        auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        const std::vector<std::string> exact_transition = {"StreamSync", "Unmap", "Map",
                                                           "SetAccess"};

        // Zero -> RW.
        driver.clear_events();
        ASSERT_EQ(arena.map_page(0U), WARP_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        EXPECT_TRUE(arena.is_page_mapped(0U));
        EXPECT_EQ(arena.mapped_pages(), 1U);
        const VmmPhysHandle handle_a = arena.page_handle(0U);
        EXPECT_NE(handle_a, 0ULL);
        EXPECT_NE(handle_a, res->zero_page_handle());
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), handle_a);
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::ReadWrite);

        // RW_A -> RW_B (acquires B before releasing A so handle_B != handle_A).
        driver.clear_events();
        ASSERT_EQ(arena.replace_page(0U), WARP_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        const VmmPhysHandle handle_b = arena.page_handle(0U);
        EXPECT_NE(handle_b, 0ULL);
        EXPECT_NE(handle_b, res->zero_page_handle());
        EXPECT_NE(handle_b, handle_a);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), handle_b);
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(res->in_use_pages(), 1U);

        // RW -> Zero.
        driver.clear_events();
        ASSERT_EQ(arena.unmap_page(0U), WARP_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        EXPECT_FALSE(arena.is_page_mapped(0U));
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

        // Batched map_range and unsorted map_pages under single quiesce each.
        const uint64_t sync_before = driver.sync_calls();
        ASSERT_EQ(arena.map_range(1U, 2U), WARP_OK);
        EXPECT_EQ(driver.sync_calls(), sync_before + 1ULL);
        EXPECT_EQ(arena.mapped_pages(), 2U);
        EXPECT_TRUE(arena.is_page_mapped(1U));
        EXPECT_TRUE(arena.is_page_mapped(2U));

        const std::array<size_t, 2U> sparse = {3U, 0U};
        ASSERT_EQ(arena.map_pages(sparse), WARP_OK);
        EXPECT_EQ(driver.sync_calls(), sync_before + 2ULL);
        EXPECT_EQ(arena.mapped_pages(), 4U);

        ASSERT_EQ(arena.unmap_pages(sparse), WARP_OK);
        EXPECT_EQ(arena.mapped_pages(), 2U);
        ASSERT_EQ(arena.unmap_range(1U, 2U), WARP_OK);
        EXPECT_EQ(arena.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, RecoverableMapFaultRollback) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        // Multi-page MemCreate fault on 3rd page returns first 2 pages to LIFO without quiesce.
        driver.inject_fault(VmmOp::MemCreate, 3ULL, WARP_ERR_OUT_OF_MEMORY);
        const uint64_t sync_before = driver.sync_calls();
        const std::array<size_t, 3U> batch = {0U, 1U, 2U};
        EXPECT_EQ(arena.map_pages(batch), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(driver.sync_calls(), sync_before);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        // StreamSynchronize fault during map_pages and map_range releases all acquired handles.
        driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_range(0U, 3U), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        // MemUnmap fault during map_page keeps ZeroPageRead, not poisoned.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_page(0U), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_FALSE(arena.is_page_mapped(0U));
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

        // MemMap fault during map_pages rolls back slot 0 and returns all handles.
        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const size_t idx : batch) {
            EXPECT_FALSE(arena.is_page_mapped(idx));
            EXPECT_EQ(driver.mapping_handle(arena.page_va(idx)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(idx)), VmmAccessProt::Read);
        }

        // MemSetAccess fault during map_page rolls back to ZeroPageRead.
        driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_page(1U), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_FALSE(arena.is_page_mapped(1U));
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(1U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(1U)), VmmAccessProt::Read);

        // Mid-batch MemMap fault on 2nd page rolls back prefix cleanly in both map_pages &
        // map_range.
        driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(arena.map_range(0U, 3U), WARP_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const size_t idx : batch) {
            EXPECT_FALSE(arena.is_page_mapped(idx));
            EXPECT_EQ(driver.mapping_handle(arena.page_va(idx)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(idx)), VmmAccessProt::Read);
        }
    }
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, TerminalPoisonedRollbackPaths) {
    enum class RollbackFailKind : uint8_t {
        MapThenRollbackMapZero,
        MapThenRollbackSetAccessRead,
        SetAccessThenRollbackUnmap,
        SetAccessThenRollbackMapZero,
        SetAccessThenRollbackSetAccessRead,
    };

    for (const RollbackFailKind kind :
         std::array<RollbackFailKind, 5U>{RollbackFailKind::MapThenRollbackMapZero,
                                          RollbackFailKind::MapThenRollbackSetAccessRead,
                                          RollbackFailKind::SetAccessThenRollbackUnmap,
                                          RollbackFailKind::SetAccessThenRollbackMapZero,
                                          RollbackFailKind::SetAccessThenRollbackSetAccessRead}) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);

            switch (kind) {
            case RollbackFailKind::MapThenRollbackMapZero:
                driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
                driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_INTERNAL);
                break;
            case RollbackFailKind::MapThenRollbackSetAccessRead:
                driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackUnmap:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
                driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackMapZero:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
                driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackSetAccessRead:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
                driver.inject_fault(VmmOp::MemSetAccess, 2ULL, WARP_ERR_INTERNAL);
                break;
            }

            EXPECT_EQ(arena.map_page(0U), WARP_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WARP_ERR_CUDA);

            // Poisoned arena must reject all subsequent operations with the original error.
            const uint64_t unmaps_before = driver.unmap_calls();
            EXPECT_EQ(arena.map_page(1U), WARP_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_EQ(arena.map_range(0U, 1U), WARP_ERR_CUDA);
            EXPECT_EQ(arena.unmap_range(0U, 1U), WARP_ERR_CUDA);
            EXPECT_EQ(driver.unmap_calls(), unmaps_before);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, MultiPagePrefixRollbackPreservesOriginalError) {
    // Regression (Major #4): page 0 maps OK, page 1 fails with WARP_ERR_CUDA, page 0 prefix rollback
    // fails with a distinct error (WARP_ERR_OUT_OF_MEMORY) -> map_pages/map_range MUST return
    // WARP_ERR_CUDA AND record poison_status() == WARP_ERR_CUDA (never overwriting with OOM).
    enum class PrefixRollbackStep : uint8_t {
        RollbackUnmap,
        RollbackMapZero,
        RollbackSetAccessRead,
    };

    for (const bool use_range : std::array<bool, 2U>{false, true}) {
        for (const PrefixRollbackStep step : std::array<PrefixRollbackStep, 3U>{
                 PrefixRollbackStep::RollbackUnmap, PrefixRollbackStep::RollbackMapZero,
                 PrefixRollbackStep::RollbackSetAccessRead}) {
            FakeVmmDriver driver;
            StreamQuiescer quiescer(driver.make_ops());
            {
                auto res = create_reservoir_or_fail(driver, 8ULL);
                ASSERT_NE(res, nullptr);
                auto out =
                    VirtualArena::create(*res, quiescer, make_arena_cfg(3ULL * kVmmPageBytes));
                ASSERT_TRUE(out.ok());
                VirtualArena arena = std::move(*out.value);

                // Page 0 maps OK (MemMap #1); page 1 fails (MemMap #2) with WARP_ERR_CUDA and rolls
                // back slot 1 cleanly (MemMap #3, MemSetAccess #2). Then page 0 prefix rollback
                // fails with distinct WARP_ERR_OUT_OF_MEMORY.
                driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
                switch (step) {
                case PrefixRollbackStep::RollbackUnmap:
                    driver.inject_fault(VmmOp::MemUnmap, 3ULL, WARP_ERR_OUT_OF_MEMORY);
                    break;
                case PrefixRollbackStep::RollbackMapZero:
                    driver.inject_fault(VmmOp::MemMap, 4ULL, WARP_ERR_OUT_OF_MEMORY);
                    break;
                case PrefixRollbackStep::RollbackSetAccessRead:
                    driver.inject_fault(VmmOp::MemSetAccess, 3ULL, WARP_ERR_OUT_OF_MEMORY);
                    break;
                }

                const std::array<size_t, 3U> batch = {0U, 1U, 2U};
                const warp_status_t st =
                    use_range ? arena.map_range(0U, 3U) : arena.map_pages(batch);
                EXPECT_EQ(st, WARP_ERR_CUDA);
                EXPECT_TRUE(arena.is_poisoned());
                EXPECT_EQ(arena.poison_status(), WARP_ERR_CUDA);
            }
            driver.expect_zero_leaks();
        }
    }
}

TEST(VirtualArenaTest, InvalidDriverBaseVaUnsortedDuplicatesAndResetSyncFault) {
    // Driver returning base_va == 0, misaligned base_va, or overflowing base_va -> WARP_ERR_INTERNAL
    // with zero leaks.
    const std::array<VmmDevicePtr, 3U> bad_vas = {
        0ULL,
        0x1000001000ULL,
        align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes),
    };
    for (const VmmDevicePtr bad_va : bad_vas) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.override_next_reserve_va(bad_va);
            const auto out =
                VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok()) << "bad_va=" << bad_va;
            EXPECT_EQ(out.status, WARP_ERR_INTERNAL) << "bad_va=" << bad_va;
        }
        driver.expect_zero_leaks();
    }

    // Unsorted valid indices + unsorted non-adjacent duplicate indices + reset() fallback when
    // stream_synchronize faults during teardown.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x88U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);

            // Unsorted non-adjacent duplicates rejected cleanly.
            const std::array<size_t, 3U> unsorted_dup = {2U, 0U, 2U};
            EXPECT_EQ(arena.map_pages(unsorted_dup), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(arena.mapped_pages(), 0U);

            // Unsorted valid batch succeeds and unmaps in unsorted order cleanly.
            const std::array<size_t, 4U> unsorted_valid = {3U, 0U, 2U, 1U};
            ASSERT_EQ(arena.map_pages(unsorted_valid), WARP_OK);
            EXPECT_EQ(arena.mapped_pages(), 4U);
            EXPECT_EQ(arena.unmap_pages(unsorted_dup), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(arena.mapped_pages(), 4U);
            const std::array<size_t, 4U> unsorted_unmap = {2U, 0U, 3U, 1U};
            ASSERT_EQ(arena.unmap_pages(unsorted_unmap), WARP_OK);
            EXPECT_EQ(arena.mapped_pages(), 0U);

            // reset() when stream_synchronize faults during teardown must still unmap & free all.
            ASSERT_EQ(arena.map_page(1U), WARP_OK);
            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
            arena.reset();
            EXPECT_FALSE(arena.valid());
            EXPECT_EQ(res->in_use_pages(), 0U);
            EXPECT_EQ(driver.live_reservation_count(), 0U);
            EXPECT_EQ(driver.active_mapping_count(), 0U);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, UnmapAndReplaceFaultInjectionAndPoisonedTeardown) {
    // Unmap faults: StreamSync & MemUnmap keep PhysicalRw; MemMap & MemSetAccess poison.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x3U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WARP_OK);
            const VmmPhysHandle h0 = arena.page_handle(0U);

            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_TRUE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.page_handle(0U), h0);

            driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_TRUE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // Fault on MemMap(Zero) during unmap_page poisons arena and returns physical handle.
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_INTERNAL);
            EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_INTERNAL);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WARP_ERR_INTERNAL);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }

    // Unmap fault on MemSetAccess(Read) -> terminal poisoned, teardown zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WARP_OK);

            driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WARP_ERR_CUDA);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }

    // replace_page faults at every step: Create, Sync, Unmap, Map, SetAccess, and rollback fail.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x4U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WARP_OK);
            const VmmPhysHandle h0 = arena.page_handle(0U);

            // MemCreate fails (free pool is empty).
            driver.inject_fault(VmmOp::MemCreate, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);

            // StreamSynchronize fails -> keeps h0, returns acquired B to pool.
            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // MemUnmap fails -> keeps h0, returns B to pool.
            driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // MemMap(B) fails -> rolls back to ZeroPageRead, both A and B returned to pool.
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_FALSE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.mapped_pages(), 0U);
            EXPECT_EQ(res->in_use_pages(), 0U);
            EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

            // Re-map and fail MemSetAccess(RW) -> rolls back to ZeroPageRead cleanly.
            ASSERT_EQ(arena.map_page(0U), WARP_OK);
            driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_FALSE(arena.is_page_mapped(0U));
            EXPECT_EQ(res->in_use_pages(), 0U);

            // Re-map and fail both MemMap(B) and rollback MemMap(Zero) -> terminal poisoned.
            ASSERT_EQ(arena.map_page(0U), WARP_OK);
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
            driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_INTERNAL);
            EXPECT_EQ(arena.replace_page(0U), WARP_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WARP_ERR_CUDA);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, NegativeControlsAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out = VirtualArena::create(*res, quiescer,
                                        VirtualArenaConfig{.virtual_bytes = 4ULL * kVmmPageBytes,
                                                           .trailing_guard_pages = 1U,
                                                           .internal_guard_pages = {2U}});
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        // Guard pages (internal 2, trailing 4) and out-of-range page (5) rejected.
        EXPECT_EQ(arena.map_page(2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_page(4U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_page(5U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(4U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(5U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(5U), WARP_ERR_INVALID_ARG);

        // Ranges crossing guard or overflowing rejected.
        EXPECT_EQ(arena.map_range(1U, 2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_range(3U, 2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_range(std::numeric_limits<size_t>::max(), 2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_range(std::numeric_limits<size_t>::max(), 2U), WARP_ERR_INVALID_ARG);

        // Empty batch/range is a valid no-op.
        EXPECT_EQ(arena.map_pages({}), WARP_OK);
        EXPECT_EQ(arena.unmap_pages({}), WARP_OK);
        EXPECT_EQ(arena.map_range(0U, 0U), WARP_OK);
        EXPECT_EQ(arena.unmap_range(0U, 0U), WARP_OK);

        // Duplicate indices in batch rejected.
        const std::array<size_t, 2U> dup = {0U, 0U};
        EXPECT_EQ(arena.map_pages(dup), WARP_ERR_INVALID_ARG);

        // Map already-mapped and double-unmap rejected.
        ASSERT_EQ(arena.map_page(0U), WARP_OK);
        EXPECT_EQ(arena.map_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_pages(dup), WARP_ERR_INVALID_ARG);
        ASSERT_EQ(arena.unmap_page(0U), WARP_OK);
        EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_INVALID_ARG);

        // Move constructor and move assignment (including overwriting a live arena).
        ASSERT_EQ(arena.map_page(1U), WARP_OK);
        const VmmDevicePtr orig_va = arena.base_va();
        VirtualArena moved_ctor(steal(arena));
        EXPECT_FALSE(arena.valid());
        EXPECT_EQ(arena.base_va(), 0ULL);
        EXPECT_EQ(arena.map_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(moved_ctor.valid());
        EXPECT_EQ(moved_ctor.base_va(), orig_va);
        EXPECT_EQ(moved_ctor.mapped_pages(), 1U);

        auto out2 = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
        ASSERT_TRUE(out2.ok());
        VirtualArena target = std::move(*out2.value);
        ASSERT_EQ(target.map_page(0U), WARP_OK);
        EXPECT_EQ(res->in_use_pages(), 2U);

        move_assign(target, moved_ctor);
        EXPECT_FALSE(moved_ctor.valid());
        EXPECT_TRUE(target.valid());
        EXPECT_EQ(target.base_va(), orig_va);
        EXPECT_EQ(target.mapped_pages(), 1U);
        EXPECT_EQ(res->in_use_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp
