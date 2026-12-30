#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace warp {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;
using vmm_test::move_assign;
using vmm_test::steal;
using vmm_test::VmmOp;

// ============================================================================
// 1. Partitioned ScratchArena: Persistent Slice Coalescing & Transient Isolation
// ============================================================================

TEST(VmmCoreScratchPartitionTest, Default224MiBSlabPartitions8MiBPersistentAnd216MiBTransient) {
    EXPECT_EQ(kDefaultPersistentScratchBytes, 8ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(kHighVramPersistentScratchBytes, 24ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(default_persistent_scratch_bytes_for_vram(32ULL * 1024ULL * 1024ULL * 1024ULL),
              kDefaultPersistentScratchBytes);
    EXPECT_EQ(default_persistent_scratch_bytes_for_vram(kHighVramPersistentThresholdBytes - 1ULL),
              kDefaultPersistentScratchBytes);
    EXPECT_EQ(default_persistent_scratch_bytes_for_vram(kHighVramPersistentThresholdBytes),
              kHighVramPersistentScratchBytes);
    EXPECT_EQ(default_persistent_scratch_bytes_for_vram(96ULL * 1024ULL * 1024ULL * 1024ULL),
              kHighVramPersistentScratchBytes);

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 128ULL);
        ASSERT_NE(res, nullptr);

        auto out = ScratchArena::create(*res, quiescer);
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);

        EXPECT_EQ(scratch.slab_bytes(), kVaScratchBytes);
        EXPECT_EQ(scratch.slab_bytes() - scratch.transient_bytes(), kDefaultPersistentScratchBytes);
        EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);
        EXPECT_EQ(scratch.persistent_free_bytes(), kDefaultPersistentScratchBytes);
        EXPECT_EQ(scratch.transient_base_va(),
                  scratch.slab_base_va() + kDefaultPersistentScratchBytes);
        EXPECT_EQ(scratch.transient_bytes(), kVaScratchBytes - kDefaultPersistentScratchBytes);
        EXPECT_EQ(scratch.used_bytes(), 0ULL);
        EXPECT_EQ(scratch.remaining_bytes(), kVaScratchBytes - kDefaultPersistentScratchBytes);
        scratch.reset_arena();

        auto high_out = ScratchArena::create(
            *res, quiescer,
            ScratchArenaConfig{.slab_bytes = kVaScratchBytes,
                               .encoder_region_bytes = kVmmDefaultEncoderRegionBytes,
                               .persistent_bytes = kHighVramPersistentScratchBytes});
        ASSERT_TRUE(high_out.ok()) << high_out.error;
        EXPECT_EQ(high_out.value->persistent_free_bytes(), kHighVramPersistentScratchBytes);
        EXPECT_EQ(high_out.value->transient_bytes(),
                  kVaScratchBytes - kHighVramPersistentScratchBytes);

        // Invalid persistent_bytes configs rejected cleanly.
        EXPECT_EQ(ScratchArena::create(*res, quiescer,
                                       ScratchArenaConfig{
                                           .slab_bytes = 4ULL * kVmmPageBytes,
                                           .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                           .persistent_bytes = 4ULL * kVmmPageBytes,
                                       })
                      .status,
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(ScratchArena::create(*res, quiescer,
                                       ScratchArenaConfig{
                                           .slab_bytes = 4ULL * kVmmPageBytes,
                                           .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                           .persistent_bytes = 5ULL * kVmmPageBytes,
                                       })
                      .status,
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(ScratchArena::create(*res, quiescer,
                                       ScratchArenaConfig{
                                           .slab_bytes = 4ULL * kVmmPageBytes,
                                           .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                           .persistent_bytes = 128ULL,
                                       })
                      .status,
                  WARP_ERR_INVALID_ARG);
    }
    driver.expect_zero_leaks();
}

TEST(VmmCoreScratchPartitionTest, PersistentCoalescingAcrossAllFreeOrdersAndScopedHandles) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        constexpr uint64_t kPersistBytes = kVmmPageBytes;
        auto out = ScratchArena::create(*res, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 4ULL * kVmmPageBytes,
                                            .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                            .persistent_bytes = kPersistBytes,
                                        });
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);

        // Invalid alloc_persistent arguments rejected without mutating state.
        EXPECT_FALSE(scratch.alloc_persistent(0U, 256U).ok());
        EXPECT_FALSE(scratch.alloc_persistent(256U, 0U).ok());
        EXPECT_FALSE(scratch.alloc_persistent(256U, 3U).ok());
        EXPECT_FALSE(scratch.alloc_persistent(256U, 2U * kVmmPageBytes).ok());
        EXPECT_FALSE(scratch.alloc_persistent(kPersistBytes + 1U, 256U).ok());
        EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);

        // Allocate A (512 KiB), B (512 KiB @ 4 KiB align), C (1 MiB) and free in all orders to
        // verify left, right, and both-side coalescing restore full 2 MiB contiguous capacity.
        const std::array<std::array<int, 3>, 6> free_orders{{
            {0, 1, 2},
            {0, 2, 1},
            {1, 0, 2},
            {1, 2, 0},
            {2, 0, 1},
            {2, 1, 0},
        }};

        for (const auto& order : free_orders) {
            const auto a = scratch.alloc_persistent(512U * 1024U, 256U);
            const auto b = scratch.alloc_persistent(512U * 1024U, 4096U);
            const auto c = scratch.alloc_persistent(1024U * 1024U, 256U);
            ASSERT_TRUE(a.ok() && b.ok() && c.ok());

            const std::array<uint64_t, 3> vas{*a.value, *b.value, *c.value};
            EXPECT_EQ(vas[0], scratch.slab_base_va());
            EXPECT_EQ(vas[1] % 4096ULL, 0ULL);
            EXPECT_GE(vas[1], vas[0] + (512ULL * 1024ULL));
            EXPECT_GE(vas[2], vas[1] + (512ULL * 1024ULL));
            EXPECT_EQ(scratch.persistent_used_bytes(), kPersistBytes);
            EXPECT_EQ(scratch.persistent_free_bytes(), 0ULL);

            // Capacity full -> next allocation fails.
            EXPECT_FALSE(scratch.alloc_persistent(256U, 256U).ok());

            for (const int idx : order) {
                scratch.free_persistent(vas[static_cast<size_t>(idx)]);
            }
            EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);
            EXPECT_EQ(scratch.persistent_free_bytes(), kPersistBytes);

            // Full 2 MiB single contiguous allocation proves complete coalescing.
            const auto full = scratch.alloc_persistent(kPersistBytes, 256U);
            ASSERT_TRUE(full.ok()) << full.error;
            EXPECT_EQ(*full.value, scratch.slab_base_va());
            scratch.free_persistent(*full.value);
            EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);
        }

        // Prefix alignment padding is preserved and coalesced back on free.
        {
            const auto unaligned_end = scratch.alloc_persistent(128U, 1U);
            ASSERT_TRUE(unaligned_end.ok());
            const auto aligned_4k = scratch.alloc_persistent(4096U, 4096U);
            ASSERT_TRUE(aligned_4k.ok());
            EXPECT_EQ(*aligned_4k.value % 4096ULL, 0ULL);
            EXPECT_EQ(scratch.persistent_used_bytes(), 128ULL + 4096ULL);

            scratch.free_persistent(*unaligned_end.value);
            scratch.free_persistent(*aligned_4k.value);
            EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);

            const auto full = scratch.alloc_persistent(kPersistBytes, 256U);
            ASSERT_TRUE(full.ok());
            scratch.free_persistent(*full.value);
        }

        // Unknown / zero / double-free VA calls are safe no-ops.
        scratch.free_persistent(0ULL);
        scratch.free_persistent(scratch.slab_base_va() + 12345ULL);

        // RAII ScopedPersistentScratch / ScratchPersistentHandle move & arbitrary unload order.
        {
            auto h1 = ScratchPersistentHandle::allocate(scratch, 256U * 1024U, 256U);
            auto h2 = ScopedPersistentScratch::allocate(scratch, 512U * 1024U, 256U);
            ASSERT_TRUE(h1.ok() && h2.ok());
            EXPECT_EQ(scratch.persistent_used_bytes(), 768ULL * 1024ULL);

            ScopedPersistentScratch h1_moved(steal(*h1.value));
            EXPECT_FALSE(h1.value->valid());
            EXPECT_TRUE(h1_moved.valid());
            EXPECT_EQ(scratch.persistent_used_bytes(), 768ULL * 1024ULL);

            // Move-assign over active handle frees previous allocation first.
            move_assign(*h2.value, h1_moved);
            EXPECT_FALSE(h1_moved.valid());
            EXPECT_EQ(scratch.persistent_used_bytes(), 256ULL * 1024ULL);
        }
        EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);
        EXPECT_EQ(scratch.persistent_free_bytes(), kPersistBytes);
    }
    driver.expect_zero_leaks();
}

TEST(VmmCoreScratchPartitionTest, PersistentSliceIsolatedFromResetAllAndTransientMarks) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        constexpr uint64_t kPersistBytes = 2ULL * kVmmPageBytes;
        constexpr uint64_t kSlabBytes = 6ULL * kVmmPageBytes;
        auto out = ScratchArena::create(*res, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = kSlabBytes,
                                            .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                            .persistent_bytes = kPersistBytes,
                                        });
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);

        auto p_handle = ScopedPersistentScratch::allocate(scratch, 1024U * 1024U, 256U);
        ASSERT_TRUE(p_handle.ok()) << p_handle.error;
        const uint64_t persist_va = p_handle.value->va();
        EXPECT_GE(persist_va, scratch.slab_base_va());
        EXPECT_LE(persist_va + p_handle.value->size_bytes(), scratch.transient_base_va());

        // Transient allocations live strictly in [transient_base_va(), slab_base_va() + slab).
        const ScratchMark m = scratch.mark();
        const auto t1 = scratch.alloc(1024ULL * 1024ULL, 256ULL);
        const auto t2 = scratch.alloc(2ULL * 1024ULL * 1024ULL, 4096ULL);
        ASSERT_TRUE(t1.ok() && t2.ok());
        EXPECT_EQ(t1.value->va, scratch.transient_base_va());
        EXPECT_GE(t2.value->va, scratch.transient_base_va() + (1024ULL * 1024ULL));
        EXPECT_LE(t2.value->va + t2.value->size_bytes, scratch.slab_base_va() + kSlabBytes);

        // Over-capacity against transient_bytes (not full slab_bytes) rejected cleanly.
        EXPECT_EQ(scratch.alloc(scratch.remaining_bytes() + 1ULL, 1ULL).status,
                  WARP_REFUSED_CAPACITY);

        // reset(mark) and reset_all() wipe ONLY transient state, never persistent state.
        ASSERT_EQ(scratch.reset(m), WARP_OK);
        EXPECT_EQ(scratch.used_bytes(), 0ULL);
        EXPECT_EQ(scratch.remaining_bytes(), kSlabBytes - kPersistBytes);
        EXPECT_EQ(scratch.persistent_used_bytes(), 1024ULL * 1024ULL);

        ASSERT_TRUE(scratch.alloc(4096ULL, 256ULL).ok());
        scratch.reset_all();
        EXPECT_EQ(scratch.used_bytes(), 0ULL);
        EXPECT_EQ(scratch.remaining_bytes(), kSlabBytes - kPersistBytes);
        EXPECT_EQ(scratch.persistent_used_bytes(), 1024ULL * 1024ULL);

        p_handle.value->reset();
        EXPECT_EQ(scratch.persistent_used_bytes(), 0ULL);
    }
    driver.expect_zero_leaks();
}

// ============================================================================
// 2. ScopedEncoderBorrow: Success, Move Semantics, and OOM Rollback (0 Leaks)
// ============================================================================

TEST(VmmCoreScopedEncoderBorrowTest, SuccessMoveAndOomRollbackZeroLeaks) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x61U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 12ULL);
        ASSERT_NE(res, nullptr);

        auto out = ScratchArena::create(*res, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 4ULL * kVmmPageBytes,
                                            .encoder_region_bytes = 8ULL * kVmmPageBytes,
                                            .persistent_bytes = 2ULL * kVmmPageBytes,
                                        });
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);
        ASSERT_EQ(res->in_use_pages(), 4U);
        ASSERT_EQ(scratch.encoder_mapped_pages(), 0U);

        // 1. Success + move-construct + move-assign + RAII unmap back to Zero-Page RO.
        {
            auto borrow_a = ScopedEncoderBorrow::acquire(scratch, 1U, 3U);
            ASSERT_TRUE(borrow_a.ok()) << borrow_a.error;
            EXPECT_TRUE(borrow_a.value->valid());
            EXPECT_EQ(borrow_a.value->rel_start_page(), 1U);
            EXPECT_EQ(borrow_a.value->page_count(), 3U);
            EXPECT_EQ(borrow_a.value->size_bytes(), 3ULL * kVmmPageBytes);
            EXPECT_EQ(borrow_a.value->base_va(), scratch.encoder_base_va() + kVmmPageBytes);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);
            EXPECT_EQ(res->in_use_pages(), 7U);
            EXPECT_EQ(driver.mapping_prot(borrow_a.value->base_va()), VmmAccessProt::ReadWrite);

            ScopedEncoderBorrow moved(steal(*borrow_a.value));
            EXPECT_FALSE(borrow_a.value->valid());
            EXPECT_EQ(borrow_a.value->base_va(), 0ULL);
            EXPECT_TRUE(moved.valid());
            EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);

            auto borrow_b = ScopedEncoderBorrow::acquire(scratch, 5U, 2U);
            ASSERT_TRUE(borrow_b.ok()) << borrow_b.error;
            EXPECT_EQ(scratch.encoder_mapped_pages(), 5U);
            EXPECT_EQ(res->in_use_pages(), 9U);

            // Move-assign releases borrow_b's [5..7) range before taking moved's [1..4).
            move_assign(*borrow_b.value, moved);
            EXPECT_FALSE(moved.valid());
            EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);
            EXPECT_EQ(res->in_use_pages(), 7U);
            EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + (5ULL * kVmmPageBytes)),
                      VmmAccessProt::Read);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + kVmmPageBytes),
                  VmmAccessProt::Read);

        // 2. Negative / OOM rollback: reservoir capacity exhausted mid-range -> 0 leaked pages.
        // Reservoir has 12 max pages (4 used by slab -> 8 available); asking for 9 > encoder (8)
        // returns INVALID_ARG; shrink reservoir to 6 pages (only 2 free) and request 4 pages.
        res->set_max_pages(6ULL);
        auto cap_fail = ScopedEncoderBorrow::acquire(scratch, 0U, 4U);
        EXPECT_FALSE(cap_fail.ok());
        EXPECT_EQ(cap_fail.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);

        // 3. Negative / mid-range driver OOM fault (MemMap fails on 2nd page) -> full rollback to
        // Zero-Page RO with 0 leaked pages and clean recovery afterward.
        res->set_max_pages(12ULL);
        driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_OUT_OF_MEMORY);
        auto oom_fail = ScopedEncoderBorrow::acquire(scratch, 0U, 4U);
        EXPECT_FALSE(oom_fail.ok());
        EXPECT_EQ(oom_fail.status, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va()), VmmAccessProt::Read);

        // Clean recovery after OOM rollback.
        {
            auto recovered = ScopedEncoderBorrow::acquire(scratch, 0U, 4U);
            ASSERT_TRUE(recovered.ok()) << recovered.error;
            EXPECT_EQ(scratch.encoder_mapped_pages(), 4U);
            EXPECT_EQ(res->in_use_pages(), 8U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);

        // 4. Invalid range arguments rejected cleanly.
        EXPECT_EQ(ScopedEncoderBorrow::acquire(scratch, 0U, 0U).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(ScopedEncoderBorrow::acquire(scratch, 8U, 1U).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);

        // 5. Auto-allocated ScopedEncoderBorrow::acquire_auto picks disjoint ranges and rolls back
        // reservations cleanly on failure.
        {
            auto auto_a = ScopedEncoderBorrow::acquire_auto(scratch, 3U);
            ASSERT_TRUE(auto_a.ok()) << auto_a.error;
            EXPECT_EQ(auto_a.value->rel_start_page(), 0U);
            EXPECT_EQ(auto_a.value->page_count(), 3U);
            EXPECT_EQ(auto_a.value->base_va(), scratch.encoder_base_va());

            auto auto_b = ScopedEncoderBorrow::acquire_auto(scratch, 2U);
            ASSERT_TRUE(auto_b.ok()) << auto_b.error;
            EXPECT_EQ(auto_b.value->rel_start_page(), 3U);
            EXPECT_EQ(auto_b.value->page_count(), 2U);
            EXPECT_EQ(auto_b.value->base_va(), scratch.encoder_base_va() + (3ULL * kVmmPageBytes));
            EXPECT_EQ(scratch.encoder_mapped_pages(), 5U);

            // Exceeding remaining contiguous slots fails without leaking reservations.
            EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 4U).status, WARP_REFUSED_CAPACITY);
            EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 0U).status, WARP_ERR_INVALID_ARG);
            EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 9U).status, WARP_ERR_INVALID_ARG);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 5U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp
