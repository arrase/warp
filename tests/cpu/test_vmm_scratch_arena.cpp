#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>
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

ScratchArenaConfig make_scratch_cfg(uint64_t slab_bytes,
                                    uint64_t encoder_region_bytes = kVmmDefaultEncoderRegionBytes) {
    return ScratchArenaConfig{.slab_bytes = slab_bytes,
                              .encoder_region_bytes = encoder_region_bytes};
}

// ============================================================================
// 7. ScratchArena & ScratchSlice
// ============================================================================

TEST(ScratchArenaTest, DefaultLayoutZeroPhysicalEncoderAtRestAndInvalidConfigs) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 160ULL);
        ASSERT_NE(res, nullptr);

        // Invalid configs rejected cleanly.
        EXPECT_FALSE(ScratchArena::create(*res, quiescer, make_scratch_cfg(0ULL)).ok());
        EXPECT_FALSE(
            ScratchArena::create(*res, quiescer, make_scratch_cfg(kVmmPageBytes + 1ULL)).ok());
        EXPECT_FALSE(ScratchArena::create(*res, quiescer,
                                          make_scratch_cfg(kVmmPageBytes, kVmmPageBytes + 64ULL))
                         .ok());
        const uint64_t max_aligned =
            align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes);
        EXPECT_FALSE(ScratchArena::create(*res, quiescer,
                                          make_scratch_cfg(max_aligned, 2ULL * kVmmPageBytes))
                         .ok());

        // Default: 224 MiB Slab (112 pages) | 2 MiB Guard | 2 GiB Encoder (0 phys) | 2 MiB Guard.
        auto out = ScratchArena::create(*res, quiescer);
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        EXPECT_TRUE(scratch.valid());
        EXPECT_EQ(scratch.slab_pages(), 112U);
        EXPECT_EQ(scratch.slab_bytes(), kVaScratchBytes);
        EXPECT_EQ(scratch.encoder_total_pages(), kVmmDefaultEncoderRegionBytes / kVmmPageBytes);
        EXPECT_EQ(scratch.encoder_region_bytes(), kVmmDefaultEncoderRegionBytes);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 112U);
        EXPECT_EQ(res->in_use_pages(), 112U);

        // Exact contiguous VA layout.
        EXPECT_EQ(scratch.internal_guard_va(), scratch.slab_base_va() + scratch.slab_bytes());
        EXPECT_EQ(scratch.encoder_base_va(), scratch.internal_guard_va() + kVmmPageBytes);
        EXPECT_EQ(scratch.trailing_guard_va(),
                  scratch.encoder_base_va() + scratch.encoder_region_bytes());

        // Verify protections: slab RW, internal guard RO, encoder RO at rest, trailing guard RO.
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va() + (111ULL * kVmmPageBytes)),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_handle(scratch.internal_guard_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.internal_guard_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(scratch.encoder_base_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(scratch.trailing_guard_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.trailing_guard_va()), VmmAccessProt::Read);
    }
    driver.expect_zero_leaks();

    // Create failure mid-slab (insufficient capacity / driver fault) leaves zero leaks.
    {
        FakeVmmDriver small_drv;
        StreamQuiescer small_q(small_drv.make_ops());
        {
            auto small_res = create_reservoir_or_fail(small_drv, 3ULL);
            ASSERT_NE(small_res, nullptr);
            auto cap_fail = ScratchArena::create(
                *small_res, small_q,
                ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                   .encoder_region_bytes = 2ULL * kVmmPageBytes});
            EXPECT_FALSE(cap_fail.ok());
            EXPECT_EQ(cap_fail.status, WARP_REFUSED_CAPACITY);
            EXPECT_EQ(small_res->in_use_pages(), 0U);
        }
        small_drv.expect_zero_leaks();
    }
}

TEST(ScratchArenaTest, LinearBumpMarkAllocatorAndScratchSlice) {
    // ScratchSlice standalone validation, overlaps, and subslice edge cases.
    {
        const ScratchSlice empty;
        EXPECT_FALSE(empty.valid());
        EXPECT_FALSE(empty.subslice(0ULL, 16ULL).ok());

        const ScratchSlice a{.va = 0x10000ULL, .offset_bytes = 0ULL, .size_bytes = 256ULL};
        const ScratchSlice b{.va = 0x10100ULL, .offset_bytes = 256ULL, .size_bytes = 256ULL};
        const ScratchSlice c{.va = 0x10080ULL, .offset_bytes = 128ULL, .size_bytes = 256ULL};
        const ScratchSlice other_arena{
            .va = 0x20000ULL, .offset_bytes = 0ULL, .size_bytes = 256ULL};
        const ScratchSlice overflow_va{.va = std::numeric_limits<uint64_t>::max() - 16ULL,
                                       .offset_bytes = 0ULL,
                                       .size_bytes = 128ULL};
        EXPECT_TRUE(a.valid());
        EXPECT_FALSE(a.overlaps(b));
        EXPECT_FALSE(b.overlaps(a));
        EXPECT_TRUE(a.overlaps(c));
        EXPECT_TRUE(c.overlaps(a));
        EXPECT_FALSE(a.overlaps(empty));
        EXPECT_FALSE(a.overlaps(other_arena));
        EXPECT_FALSE(other_arena.overlaps(a));
        EXPECT_FALSE(a.overlaps(overflow_va));

        const auto sub = a.subslice(64ULL, 192ULL);
        ASSERT_TRUE(sub.ok());
        EXPECT_EQ(sub.value->va, 0x10040ULL);
        EXPECT_EQ(sub.value->offset_bytes, 64ULL);
        EXPECT_EQ(sub.value->size_bytes, 192ULL);
        EXPECT_TRUE(a.overlaps(*sub.value));

        EXPECT_EQ(a.subslice(0ULL, 0ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(257ULL, 1ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(128ULL, 129ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(std::numeric_limits<uint64_t>::max(), 16ULL).status,
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(overflow_va.subslice(32ULL, 16ULL).status, WARP_ERR_INVALID_ARG);
        const ScratchSlice overflow_off{.va = 0x10000ULL,
                                        .offset_bytes =
                                            std::numeric_limits<uint64_t>::max() - 16ULL,
                                        .size_bytes = 128ULL};
        EXPECT_EQ(overflow_off.subslice(32ULL, 16ULL).status, WARP_ERR_INVALID_ARG);
    }

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 4ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        // Alignment and disjointness checks.
        const auto s1 = scratch.alloc(13ULL, 1ULL);
        const auto s2 = scratch.alloc(100ULL, 16ULL);
        const auto s3 = scratch.alloc(500ULL); // default align = 256
        const auto s4 = scratch.alloc(1024ULL, 4096ULL);
        ASSERT_TRUE(s1.ok() && s2.ok() && s3.ok() && s4.ok());
        EXPECT_EQ(s2.value->offset_bytes % 16ULL, 0ULL);
        EXPECT_EQ(s3.value->offset_bytes % 256ULL, 0ULL);
        EXPECT_EQ(s4.value->offset_bytes % 4096ULL, 0ULL);
        EXPECT_EQ(s4.value->va, scratch.slab_base_va() + s4.value->offset_bytes);
        EXPECT_FALSE(s1.value->overlaps(*s2.value));
        EXPECT_FALSE(s2.value->overlaps(*s3.value));
        EXPECT_FALSE(s3.value->overlaps(*s4.value));
        EXPECT_EQ(scratch.remaining_bytes(), scratch.slab_bytes() - scratch.used_bytes());

        // Nested LIFO marks, double-reset, outer unwind invalidating inner mark, and forged mark.
        const ScratchMark m_outer = scratch.mark();
        ASSERT_TRUE(scratch.alloc(4096ULL, 256ULL).ok());
        const ScratchMark m_inner = scratch.mark();
        ASSERT_TRUE(scratch.alloc(8192ULL, 256ULL).ok());
        const uint64_t peak_after_inner = scratch.peak_used_bytes();
        EXPECT_EQ(peak_after_inner, scratch.used_bytes());

        // Forged and tampered marks rejected.
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = 0ULL, .token = 0ULL}),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = 0ULL, .token = 999999ULL}),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = m_inner.offset_bytes + 1ULL,
                                            .token = m_inner.token}),
                  WARP_ERR_INVALID_ARG);

        // Outer mark unwind succeeds, pops inner mark, preserves peak.
        ASSERT_EQ(scratch.reset(m_outer), WARP_OK);
        EXPECT_EQ(scratch.used_bytes(), m_outer.offset_bytes);
        EXPECT_EQ(scratch.peak_used_bytes(), peak_after_inner);

        // Stale inner mark and double reset of outer mark rejected.
        EXPECT_EQ(scratch.reset(m_inner), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(m_outer), WARP_ERR_INVALID_ARG);

        // reset_all unwinds to 0, invalidates active marks, preserves peak.
        const ScratchMark m_before_all = scratch.mark();
        scratch.reset_all();
        EXPECT_EQ(scratch.used_bytes(), 0ULL);
        EXPECT_EQ(scratch.peak_used_bytes(), peak_after_inner);
        EXPECT_EQ(scratch.reset(m_before_all), WARP_ERR_INVALID_ARG);

        // Invalid alloc arguments (including align > kVmmPageBytes), overflow, and over-capacity.
        EXPECT_EQ(scratch.alloc(0ULL, 256ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 0ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 3ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 300ULL).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(1024ULL, 2ULL * kVmmPageBytes).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 1ULL << 63U).status, WARP_ERR_INVALID_ARG);

        // Exact kVmmPageBytes alignment is valid because slab_base_va() is 2 MiB-aligned.
        const auto page_aligned = scratch.alloc(1024ULL, kVmmPageBytes);
        ASSERT_TRUE(page_aligned.ok());
        EXPECT_EQ(page_aligned.value->va % kVmmPageBytes, 0ULL);
        scratch.reset_all();

        EXPECT_EQ(scratch.alloc(scratch.slab_bytes() + 1ULL, 256ULL).status, WARP_REFUSED_CAPACITY);
        ASSERT_TRUE(scratch.alloc(1ULL, 1ULL).ok());
        const auto overflow_bytes = scratch.alloc(std::numeric_limits<uint64_t>::max(), 256ULL);
        EXPECT_FALSE(overflow_bytes.ok());
        EXPECT_EQ(overflow_bytes.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(scratch.alloc(scratch.remaining_bytes() + 1ULL, 1ULL).status,
                  WARP_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, EncoderRegionMappingReplaceSlabPageAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x50U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 6ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        // Map and unmap encoder page ranges.
        ASSERT_EQ(scratch.map_encoder_range(1U, 3U), WARP_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 7U);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + kVmmPageBytes),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + (3ULL * kVmmPageBytes)),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.internal_guard_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(scratch.trailing_guard_va()), VmmAccessProt::Read);

        // Bounds, zero page_count, overflow, and double-map/unmap rejections.
        EXPECT_EQ(scratch.map_encoder_range(0U, 0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(1U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(6U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(5U, 2U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(std::numeric_limits<size_t>::max(), 1U),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(6U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(std::numeric_limits<size_t>::max(), 2U),
                  WARP_ERR_INVALID_ARG);

        // Fault injection during unmap_encoder_range keeps encoder_mapped_pages accurate.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(scratch.unmap_encoder_range(1U, 2U), WARP_ERR_CUDA);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);

        ASSERT_EQ(scratch.unmap_encoder_range(1U, 2U), WARP_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 1U);
        ASSERT_EQ(scratch.unmap_encoder_range(3U, 1U), WARP_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 4U);

        // replace_slab_page valid + out-of-slab rejection.
        const VmmPhysHandle old_slab0 = scratch.virtual_arena().page_handle(0U);
        ASSERT_EQ(scratch.replace_slab_page(0U), WARP_OK);
        EXPECT_NE(scratch.virtual_arena().page_handle(0U), old_slab0);
        EXPECT_EQ(scratch.replace_slab_page(4U), WARP_ERR_INVALID_ARG);

        // Move constructor, move assignment, moved-from reset(mark), and reset_arena().
        const ScratchMark m_before_move = scratch.mark();
        const VmmDevicePtr orig_va = scratch.slab_base_va();
        ScratchArena moved(steal(scratch));
        EXPECT_FALSE(scratch.valid());
        EXPECT_FALSE(scratch.alloc(256ULL).ok());
        EXPECT_EQ(scratch.reset(m_before_move), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(0U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.replace_slab_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(moved.valid());
        EXPECT_EQ(moved.slab_base_va(), orig_va);
        EXPECT_EQ(moved.reset(m_before_move), WARP_OK);

        ScratchArena assigned;
        move_assign(assigned, moved);
        EXPECT_FALSE(moved.valid());
        EXPECT_TRUE(assigned.valid());
        assigned.reset_arena();
        EXPECT_FALSE(assigned.valid());
        EXPECT_EQ(res->in_use_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, ReplaceSlabPageRollbackBlocksAllOperations) {
    // Regression (Critical #2): MemMap failure during replace_slab_page(0) rolls slab page 0 back
    // to ZeroPageRead (not poisoned). All subsequent operations must fail with that exact fault
    // status rather than handing out slices backed by the read-only Zero-Page.
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x51U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 2ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        ASSERT_TRUE(scratch.alloc(256ULL).ok());
        const ScratchMark saved_mark = scratch.mark();
        ASSERT_EQ(scratch.map_encoder_range(0U, 1U), WARP_OK);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(0U), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_FALSE(scratch.virtual_arena().is_poisoned());
        EXPECT_FALSE(scratch.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(driver.mapping_handle(scratch.slab_base_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va()), VmmAccessProt::Read);

        const auto alloc_out = scratch.alloc(256ULL);
        EXPECT_FALSE(alloc_out.ok());
        EXPECT_EQ(alloc_out.status, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.reset(saved_mark), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.map_encoder_range(1U, 1U), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(1U), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(0U), WARP_ERR_OUT_OF_MEMORY);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, PostPoisonEnforcementCreateFailureAndCrossArenaOverlaps) {
    // ScratchArena::create VA reserve failure -> returns driver error with zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(VmmOp::MemAddressReserve, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            const auto out = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok());
            EXPECT_EQ(out.status, WARP_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }

    // Cross-arena ScratchSlice::overlaps (same offset_bytes, disjoint VAs -> false) + Regression
    // (Major #5): post-poison enforcement across all ScratchArena operations + mark() == {0, 0}.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out_a = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            auto out_b = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            ASSERT_TRUE(out_a.ok());
            ASSERT_TRUE(out_b.ok());
            ScratchArena scratch_a = std::move(*out_a.value);
            ScratchArena scratch_b = std::move(*out_b.value);

            const auto slice_a = scratch_a.alloc(256ULL);
            const auto slice_b = scratch_b.alloc(256ULL);
            ASSERT_TRUE(slice_a.ok() && slice_b.ok());
            EXPECT_EQ(slice_a.value->offset_bytes, slice_b.value->offset_bytes);
            EXPECT_NE(slice_a.value->va, slice_b.value->va);
            EXPECT_FALSE(slice_a.value->overlaps(*slice_b.value));
            EXPECT_FALSE(slice_b.value->overlaps(*slice_a.value));

            const ScratchMark saved_mark = scratch_a.mark();
            ASSERT_EQ(scratch_a.map_encoder_range(0U, 1U), WARP_OK);
            const uint64_t used_before = scratch_a.used_bytes();

            // Poison scratch_a via encoder unmap MemMap(Zero) fault (slab remains RW).
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(scratch_a.unmap_encoder_range(0U, 1U), WARP_ERR_OUT_OF_MEMORY);
            ASSERT_TRUE(scratch_a.virtual_arena().is_poisoned());
            ASSERT_EQ(scratch_a.virtual_arena().poison_status(), WARP_ERR_OUT_OF_MEMORY);

            const warp_status_t expected = scratch_a.virtual_arena().poison_status();
            const auto alloc_out = scratch_a.alloc(256ULL);
            EXPECT_FALSE(alloc_out.ok());
            EXPECT_EQ(alloc_out.status, expected);

            const ScratchMark poisoned_mark = scratch_a.mark();
            EXPECT_EQ(poisoned_mark.offset_bytes, 0ULL);
            EXPECT_EQ(poisoned_mark.token, 0ULL);
            EXPECT_EQ(scratch_a.used_bytes(), used_before);

            EXPECT_EQ(scratch_a.reset(saved_mark), expected);
            EXPECT_EQ(scratch_a.used_bytes(), used_before);
            EXPECT_EQ(scratch_a.map_encoder_range(1U, 1U), expected);
            EXPECT_EQ(scratch_a.unmap_encoder_range(0U, 1U), expected);
            EXPECT_EQ(scratch_a.replace_slab_page(0U), expected);
        }
        driver.expect_zero_leaks();
    }
}

TEST(ScratchArenaTest, ConcurrentEncoderBorrowAutoDisjointRangesAndReleaseCallbackOutsideMutex) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x52U)), WARP_OK);
    {
        // 4 slab pages + 32 encoder pages; reservoir holds all 36 usable pages + 1 Zero-Page.
        auto res = create_reservoir_or_fail(driver, 40ULL);
        ASSERT_NE(res, nullptr);
        std::atomic<size_t> total_released_pages{0U};
        std::atomic<size_t> release_callback_calls{0U};
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 32ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);

        scratch.set_encoder_borrow_release_callback([&](size_t released_pages) {
            // Re-entering scratch.encoder_mapped_pages() proves encoder_mu_ is NOT held across
            // the release callback (zero self-deadlock / lock-order inversion).
            (void)scratch.encoder_mapped_pages();
            total_released_pages.fetch_add(released_pages, std::memory_order_relaxed);
            release_callback_calls.fetch_add(1U, std::memory_order_relaxed);
        });

        // Track active page ranges across all worker threads to verify strict disjointness.
        std::mutex check_mu;
        std::vector<uint8_t> active_pages(scratch.encoder_total_pages(), 0U);
        std::atomic<bool> overlap_detected{false};
        std::atomic<size_t> expected_released_pages{0U};

        constexpr size_t kThreads = 4U;
        constexpr size_t kItersPerThread = 40U;
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (size_t t = 0U; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t iter = 0U; iter < kItersPerThread; ++iter) {
                    const size_t pages = ((t + iter) % 3U) + 1U; // 1..3 pages (max 12 concurrent)
                    auto borrow = ScopedEncoderBorrow::acquire_auto(scratch, pages);
                    ASSERT_TRUE(borrow.ok()) << borrow.error;
                    const size_t start = borrow.value->rel_start_page();
                    EXPECT_EQ(borrow.value->base_va(),
                              scratch.encoder_base_va() +
                                  (static_cast<uint64_t>(start) * kVmmPageBytes));

                    {
                        const std::scoped_lock lk(check_mu);
                        for (size_t p = 0U; p < pages; ++p) {
                            if (active_pages[start + p] != 0U) {
                                overlap_detected.store(true, std::memory_order_relaxed);
                            }
                            active_pages[start + p] = 1U;
                        }
                    }

                    std::this_thread::yield();

                    {
                        const std::scoped_lock lk(check_mu);
                        for (size_t p = 0U; p < pages; ++p) {
                            active_pages[start + p] = 0U;
                        }
                    }
                    expected_released_pages.fetch_add(pages, std::memory_order_relaxed);
                }
            });
        }

        for (std::thread& th : workers) {
            th.join();
        }

        EXPECT_FALSE(overlap_detected.load());
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 4U);
        EXPECT_EQ(release_callback_calls.load(), kThreads * kItersPerThread);
        EXPECT_EQ(total_released_pages.load(), expected_released_pages.load());
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, EncoderBorrowNegativeControlsOverlapExceedCapacityAndOomRollback) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x53U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        std::atomic<size_t> release_calls{0U};
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 6ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(out.ok()) << out.error;
        ScratchArena scratch = std::move(*out.value);

        scratch.set_encoder_borrow_release_callback(
            [&](size_t /*released*/) { release_calls.fetch_add(1U, std::memory_order_relaxed); });

        // Red-control 1: requesting 0 or > encoder_total_pages() fails without leaking slots.
        EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 0U).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 7U).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(release_calls.load(), 0U);

        // Red-control 2: overlapping explicit map_encoder_range against active acquire_auto fails.
        {
            auto borrow = ScopedEncoderBorrow::acquire_auto(scratch, 3U);
            ASSERT_TRUE(borrow.ok()) << borrow.error;
            ASSERT_EQ(borrow.value->rel_start_page(), 0U);

            EXPECT_EQ(scratch.map_encoder_range(0U, 1U), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(scratch.map_encoder_range(2U, 2U), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);

            // Fragment remaining VA: reserve [4, 5), leaving [3, 4) and [5, 6) free.
            ASSERT_EQ(scratch.map_encoder_range(4U, 1U), WARP_OK);
            // Asking for 2 contiguous pages must fail with WARP_REFUSED_CAPACITY (no leak).
            EXPECT_EQ(ScopedEncoderBorrow::acquire_auto(scratch, 2U).status, WARP_REFUSED_CAPACITY);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 4U);

            // Asking for 1 page succeeds in the interior hole at page 3.
            auto hole_borrow = ScopedEncoderBorrow::acquire_auto(scratch, 1U);
            ASSERT_TRUE(hole_borrow.ok()) << hole_borrow.error;
            EXPECT_EQ(hole_borrow.value->rel_start_page(), 3U);

            ASSERT_EQ(scratch.unmap_encoder_range(4U, 1U), WARP_OK);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);

        // Red-control 3: driver OOM during acquire_auto releases page reservation cleanly so the
        // full 6-page EncoderRegion can be acquired immediately afterward.
        driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_OUT_OF_MEMORY);
        auto oom_borrow = ScopedEncoderBorrow::acquire_auto(scratch, 6U);
        EXPECT_EQ(oom_borrow.status, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);

        auto full_borrow = ScopedEncoderBorrow::acquire_auto(scratch, 6U);
        ASSERT_TRUE(full_borrow.ok()) << full_borrow.error;
        EXPECT_EQ(full_borrow.value->rel_start_page(), 0U);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 6U);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, ConcurrentSlabAllocAndEncoderBorrowFaultsAreTsanRaceFree) {
    // 1. Concurrent lock-free slab alloc/mark/reset/alloc_persistent (Pipeline A) alongside
    //    EncoderRegion borrow/unmap + terminal poison transition (Pipeline B).
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x54U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out = ScratchArena::create(
                *res, quiescer,
                ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                   .encoder_region_bytes = 4ULL * kVmmPageBytes,
                                   .persistent_bytes = 64ULL * 1024ULL});
            ASSERT_TRUE(out.ok()) << out.error;
            ScratchArena scratch = std::move(*out.value);

            std::atomic<bool> started{false};
            std::atomic<bool> observed_poison{false};
            std::thread slab_thread([&]() {
                started.store(true, std::memory_order_release);
                for (;;) {
                    const ScratchMark m = scratch.mark();
                    const auto sl = scratch.alloc(1024ULL);
                    if (!sl.ok()) {
                        EXPECT_EQ(sl.status, WARP_ERR_OUT_OF_MEMORY);
                        observed_poison.store(true, std::memory_order_release);
                        break;
                    }
                    const warp_status_t rst = scratch.reset(m);
                    if (rst != WARP_OK) {
                        EXPECT_EQ(rst, WARP_ERR_OUT_OF_MEMORY);
                        observed_poison.store(true, std::memory_order_release);
                        break;
                    }
                    const auto p = scratch.alloc_persistent(256U);
                    if (p.ok()) {
                        scratch.free_persistent(*p.value);
                    } else {
                        observed_poison.store(true, std::memory_order_release);
                        break;
                    }
                }
            });

            while (!started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            for (int i = 0; i < 20; ++i) {
                auto b = ScopedEncoderBorrow::acquire_auto(scratch, 2U);
                ASSERT_TRUE(b.ok()) << b.error;
                std::this_thread::yield();
            }

            // Trigger arena poisoning on encoder unmap while slab_thread is active.
            ASSERT_EQ(scratch.map_encoder_range(0U, 1U), WARP_OK);
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WARP_ERR_OUT_OF_MEMORY);
            ASSERT_TRUE(scratch.virtual_arena().is_poisoned());

            slab_thread.join();
            EXPECT_TRUE(observed_poison.load(std::memory_order_acquire));
        }
        driver.expect_zero_leaks();
    }

    // 2. Concurrent lock-free slab alloc/mark/reset alongside replace_slab_page fault
    //    updating atomic slab_fault_status.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x55U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out = ScratchArena::create(
                *res, quiescer,
                ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                   .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                   .persistent_bytes = 0ULL});
            ASSERT_TRUE(out.ok()) << out.error;
            ScratchArena scratch = std::move(*out.value);

            std::atomic<bool> started{false};
            std::atomic<bool> observed_fault{false};
            std::thread slab_thread([&]() {
                started.store(true, std::memory_order_release);
                for (;;) {
                    const ScratchMark m = scratch.mark();
                    const auto sl = scratch.alloc(512ULL);
                    if (!sl.ok()) {
                        EXPECT_EQ(sl.status, WARP_ERR_OUT_OF_MEMORY);
                        observed_fault.store(true, std::memory_order_release);
                        break;
                    }
                    if (const warp_status_t rst = scratch.reset(m); rst != WARP_OK) {
                        EXPECT_EQ(rst, WARP_ERR_OUT_OF_MEMORY);
                        observed_fault.store(true, std::memory_order_release);
                        break;
                    }
                }
            });

            while (!started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(scratch.replace_slab_page(0U), WARP_ERR_OUT_OF_MEMORY);

            slab_thread.join();
            EXPECT_TRUE(observed_fault.load(std::memory_order_acquire));
        }
        driver.expect_zero_leaks();
    }
}

} // namespace
} // namespace warp
