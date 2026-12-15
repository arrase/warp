#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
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

KvArenaConfig make_kv_cfg(uint64_t va_capacity_bytes, uint32_t sub_block_bytes = kKvSubBlock64KiB,
                          std::optional<size_t> max_pages = std::nullopt) {
    return KvArenaConfig{.va_capacity_bytes = va_capacity_bytes,
                         .sub_block_bytes = sub_block_bytes,
                         .max_pages = max_pages};
}

// ============================================================================
// 6. KvArena / KvPageTable parameterized over {16 KiB, 32 KiB, 64 KiB}
// ============================================================================

class KvArenaParamTest : public ::testing::TestWithParam<uint32_t> {};

TEST_P(KvArenaParamTest, AntiPinningPackingHotPathSeparationAndRefCount) {
    const uint32_t sub_block_bytes = GetParam();
    const uint32_t expected_bpp = static_cast<uint32_t>(kVmmPageBytes / sub_block_bytes);

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x10U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, sub_block_bytes));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        EXPECT_TRUE(kv.valid());
        EXPECT_EQ(kv.sub_block_bytes(), sub_block_bytes);
        EXPECT_EQ(kv.blocks_per_page(), expected_bpp);
        EXPECT_EQ(kv.total_virtual_pages(), 4U);
        EXPECT_EQ(kv.total_blocks(), 4U * expected_bpp);
        EXPECT_EQ(kv.guard_block_id(), 4U * expected_bpp);
        EXPECT_EQ(kv.guard_page_va(), kv.base_va() + (4ULL * kVmmPageBytes));

        const auto guard_va = kv.block_va(kv.guard_block_id());
        ASSERT_TRUE(guard_va.ok());
        EXPECT_EQ(*guard_va.value, kv.guard_page_va());
        EXPECT_FALSE(kv.block_va(kv.guard_block_id() + 1U).ok());

        // Fill page 0, page 1, and 1 block in page 2.
        std::vector<uint32_t> allocated;
        allocated.reserve((2U * expected_bpp) + 1U);
        for (uint32_t i = 0U; i < (2U * expected_bpp) + 1U; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok()) << "i=" << i;
            const auto va = kv.block_va(*blk.value);
            ASSERT_TRUE(va.ok());
            const uint64_t expected_va =
                kv.base_va() + (static_cast<uint64_t>(*blk.value) * sub_block_bytes);
            EXPECT_EQ(*va.value, expected_va);
            allocated.push_back(*blk.value);
        }
        EXPECT_EQ(kv.mapped_pages(), 3U);
        EXPECT_EQ(kv.page_live_blocks(0U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(1U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(2U), 1U);

        // Hot-path separation: retain/release/acquire on mapped pages never unmap or quiesce.
        const uint64_t unmaps_before = driver.unmap_calls();
        const uint64_t syncs_before = driver.sync_calls();

        // Prefix Cache ref_count transitions on block 0.
        const uint32_t b0 = allocated[0];
        EXPECT_EQ(kv.ref_count(b0), 1U);
        EXPECT_EQ(kv.retain_block(b0), WARP_OK);
        EXPECT_EQ(kv.retain_block(b0), WARP_OK);
        EXPECT_EQ(kv.ref_count(b0), 3U);
        EXPECT_EQ(kv.release_block(b0), WARP_OK);
        EXPECT_EQ(kv.release_block(b0), WARP_OK);
        EXPECT_EQ(kv.ref_count(b0), 1U);

        // Free 2 blocks in page 0 (slot 5 and slot B-1), 1 in page 1, and the sole block in page 2.
        const uint32_t p0_slot_a = allocated[5];
        const uint32_t p0_slot_b = allocated[expected_bpp - 1U];
        const uint32_t p1_slot = allocated[expected_bpp + 3U];
        const uint32_t p2_slot = allocated[2U * expected_bpp];
        ASSERT_EQ(kv.release_block(p0_slot_a), WARP_OK);
        ASSERT_EQ(kv.release_block(p0_slot_b), WARP_OK);
        ASSERT_EQ(kv.release_block(p1_slot), WARP_OK);
        ASSERT_EQ(kv.release_block(p2_slot), WARP_OK);
        EXPECT_EQ(kv.page_live_blocks(2U), 0U);

        // Double-free, retain-on-freed, guard_block_id, and OOB must fail with WARP_ERR_INVALID_ARG.
        EXPECT_EQ(kv.release_block(p2_slot), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.retain_block(p2_slot), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.release_block(kv.guard_block_id()), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.retain_block(kv.guard_block_id()), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.release_block(std::numeric_limits<uint32_t>::max()), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.ref_count(kv.guard_block_id()), 0U);
        EXPECT_EQ(kv.page_live_blocks(kv.total_virtual_pages()), 0U);
        EXPECT_EQ(kv.page_occupancy_mask(kv.total_virtual_pages()),
                  (std::array<uint64_t, 2U>{0ULL, 0ULL}));

        // Anti-pinning packing: next 2 blocks pack page 0, 3rd packs page 1 (NOT page 2!).
        auto r1 = kv.acquire_block();
        auto r2 = kv.acquire_block();
        auto r3 = kv.acquire_block();
        ASSERT_TRUE(r1.ok() && r2.ok() && r3.ok());
        EXPECT_EQ(*r1.value / expected_bpp, 0U);
        EXPECT_EQ(*r2.value / expected_bpp, 0U);
        EXPECT_EQ(*r3.value / expected_bpp, 1U);
        EXPECT_EQ(kv.page_live_blocks(0U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(1U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(2U), 0U);

        const auto mask0 = kv.page_occupancy_mask(0U);
        const uint32_t pop0 =
            static_cast<uint32_t>(std::popcount(mask0[0]) + std::popcount(mask0[1]));
        EXPECT_EQ(pop0, expected_bpp);

        // Zero unmaps and zero quiesces during all hot-path operations above!
        EXPECT_EQ(driver.unmap_calls(), unmaps_before);
        EXPECT_EQ(driver.sync_calls(), syncs_before);

        // Tail page 2 is empty and cleanly reclaimable.
        const auto reclaimed = kv.reclaim_empty_pages();
        ASSERT_TRUE(reclaimed.ok());
        EXPECT_EQ(*reclaimed.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 2U);
    }
    driver.expect_zero_leaks();
}

TEST_P(KvArenaParamTest, TailFirstBatchedReclaimFaultSyncUploadMaxPagesAndReplace) {
    const uint32_t sub_block_bytes = GetParam();
    const uint32_t bpp = static_cast<uint32_t>(kVmmPageBytes / sub_block_bytes);

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x20U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        auto out = KvArena::create(*res, quiescer,
                                   KvArenaConfig{.va_capacity_bytes = 4ULL * kVmmPageBytes,
                                                 .sub_block_bytes = sub_block_bytes,
                                                 .max_pages = 2U});
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);
        EXPECT_EQ(kv.max_pages(), 2U);

        // Fill 2 pages, then hit max_pages == 2 capacity limit.
        std::vector<uint32_t> blocks;
        blocks.reserve(4U * bpp);
        for (uint32_t i = 0U; i < 2U * bpp; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        const auto over_cap = kv.acquire_block();
        EXPECT_FALSE(over_cap.ok());
        EXPECT_EQ(over_cap.status, WARP_REFUSED_CAPACITY);

        // Raise max_pages to 4 and map pages 2 & 3.
        kv.set_max_pages(4U);
        EXPECT_EQ(kv.max_pages(), 4U);
        for (uint32_t i = 0U; i < 2U * bpp; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        EXPECT_EQ(kv.mapped_pages(), 4U);

        // upload_block_table_async: valid live blocks + guard sentinel copied byte-for-byte.
        const VmmDevicePtr dst_va = 0x5000000000ULL;
        const VmmStreamHandle copy_stream = make_stream(0x77U);
        const std::array<uint32_t, 4U> table = {blocks[0], blocks[bpp], blocks[0],
                                                kv.guard_block_id()};
        const uint64_t h2d_before = driver.memcpy_h2d_calls();
        ASSERT_EQ(kv.upload_block_table_async(dst_va, 4U, table, copy_stream), WARP_OK);
        EXPECT_EQ(driver.memcpy_h2d_calls(), h2d_before + 1ULL);
        EXPECT_EQ(driver.last_memcpy_stream(), copy_stream);
        const auto copied = driver.h2d_copy_at(dst_va);
        ASSERT_TRUE(copied.has_value());
        ASSERT_EQ(copied->size(), table.size() * sizeof(uint32_t));
        std::array<uint32_t, 4U> decoded{};
        std::memcpy(decoded.data(), copied->data(), copied->size());
        EXPECT_EQ(decoded, table);

        // Empty table upload is OK; invalid arguments, overflow, freed/OOB IDs, & fault rejected.
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, {}, copy_stream), WARP_OK);
        EXPECT_EQ(kv.upload_block_table_async(0ULL, 4U, table, copy_stream), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 3U, table, copy_stream),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(std::numeric_limits<uint64_t>::max() - 4ULL, 4U,
                                              table, copy_stream),
                  WARP_ERR_INVALID_ARG);
        const std::array<uint32_t, 1U> bad_id = {kv.guard_block_id() + 1U};
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, bad_id, copy_stream),
                  WARP_ERR_INVALID_ARG);

        driver.inject_fault(VmmOp::MemMemcpyH2dAsync, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, table, copy_stream), WARP_ERR_CUDA);

        // Replace mapped page 1; invalid page index rejected.
        const VmmPhysHandle old_p1 = kv.virtual_arena().page_handle(1U);
        ASSERT_EQ(kv.replace_mapped_page(1U), WARP_OK);
        EXPECT_NE(kv.virtual_arena().page_handle(1U), old_p1);
        EXPECT_EQ(kv.replace_mapped_page(4U), WARP_ERR_INVALID_ARG);

        // Release all blocks in pages 0, 2, 3 and keep 1 live block in page 1.
        for (uint32_t b : blocks) {
            if (b != blocks[bpp]) {
                ASSERT_EQ(kv.release_block(b), WARP_OK);
            }
        }
        // Uploading table containing a freed block must fail.
        const std::array<uint32_t, 1U> freed_id = {blocks[0]};
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, freed_id, copy_stream),
                  WARP_ERR_INVALID_ARG);

        // reclaim_empty_pages(0) is a no-op with 0 syncs.
        const uint64_t syncs0 = driver.sync_calls();
        const auto zero_rec = kv.reclaim_empty_pages(0U);
        ASSERT_TRUE(zero_rec.ok());
        EXPECT_EQ(*zero_rec.value, 0U);
        EXPECT_EQ(driver.sync_calls(), syncs0);

        // Tail-first batched reclaim with max_pages == 2 reclaims pages 3 and 2 under 1 quiesce.
        const auto rec2 = kv.reclaim_empty_pages(2U);
        ASSERT_TRUE(rec2.ok());
        EXPECT_EQ(*rec2.value, 2U);
        EXPECT_EQ(driver.sync_calls(), syncs0 + 1ULL);
        EXPECT_EQ(kv.mapped_pages(), 2U);
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(3U));
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(2U));
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(1U));

        // Unmapped page cannot be replaced.
        EXPECT_EQ(kv.replace_mapped_page(2U), WARP_ERR_INVALID_ARG);

        // Fault injection on reclaim_empty_pages syncs metadata cleanly so page 0 remains usable.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
        const auto rec_fail = kv.reclaim_empty_pages();
        EXPECT_FALSE(rec_fail.ok());
        EXPECT_EQ(rec_fail.status, WARP_ERR_CUDA);
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));

        // Page 0 is still synced as mapped & free -> acquires without extra map!
        auto reuse = kv.acquire_block();
        ASSERT_TRUE(reuse.ok());
        EXPECT_EQ(*reuse.value / bpp, 0U);
        ASSERT_EQ(kv.release_block(*reuse.value), WARP_OK);

        // Now reclaim page 0 cleanly, then verify 0-empty no-op.
        const auto rec1 = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec1.ok());
        EXPECT_EQ(*rec1.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 1U);

        const uint64_t syncs_empty = driver.sync_calls();
        const auto rec_none = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_none.ok());
        EXPECT_EQ(*rec_none.value, 0U);
        EXPECT_EQ(driver.sync_calls(), syncs_empty);

        // Free last live block, reclaim, then test live set_max_pages(0) & acquire fault recovery.
        ASSERT_EQ(kv.release_block(blocks[bpp]), WARP_OK);
        const auto rec_last = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_last.ok());
        EXPECT_EQ(*rec_last.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 0U);

        kv.set_max_pages(0U);
        const auto cap0 = kv.acquire_block();
        EXPECT_FALSE(cap0.ok());
        EXPECT_EQ(cap0.status, WARP_REFUSED_CAPACITY);

        kv.set_max_pages(2U);
        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
        const auto map_fail = kv.acquire_block();
        EXPECT_FALSE(map_fail.ok());
        EXPECT_EQ(map_fail.status, WARP_ERR_CUDA);
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(kv.live_blocks(), 0U);

        // Retry after transient map fault succeeds cleanly.
        const auto retry_ok = kv.acquire_block();
        ASSERT_TRUE(retry_ok.ok());
        EXPECT_EQ(kv.mapped_pages(), 1U);
        EXPECT_EQ(kv.live_blocks(), 1U);
    }
    driver.expect_zero_leaks();
}

INSTANTIATE_TEST_SUITE_P(SubBlockSizes, KvArenaParamTest,
                         ::testing::Values(kKvSubBlock16KiB, kKvSubBlock32KiB, kKvSubBlock64KiB));

TEST(KvArenaTest, InvalidConfigsMultiArenaSharingMultiWordBitsetAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 150ULL);
        ASSERT_NE(res, nullptr);

        // Invalid sub_block_bytes, zero/misaligned VA capacity, and total_blocks overflow.
        const std::array<uint32_t, 5U> bad_sub_blocks = {0U, 8U * 1024U, 24U * 1024U, 128U * 1024U,
                                                         static_cast<uint32_t>(kVmmPageBytes)};
        for (const uint32_t bad_sb : bad_sub_blocks) {
            auto out = KvArena::create(*res, quiescer, make_kv_cfg(2ULL * kVmmPageBytes, bad_sb));
            EXPECT_FALSE(out.ok()) << "bad_sb=" << bad_sb;
            EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG) << "bad_sb=" << bad_sb;
        }

        auto bad_zero = KvArena::create(*res, quiescer, make_kv_cfg(0ULL));
        EXPECT_FALSE(bad_zero.ok());
        EXPECT_EQ(bad_zero.status, WARP_ERR_INVALID_ARG);

        auto bad_align = KvArena::create(*res, quiescer, make_kv_cfg(kVmmPageBytes + 4096ULL));
        EXPECT_FALSE(bad_align.ok());
        EXPECT_EQ(bad_align.status, WARP_ERR_INVALID_ARG);

        // 16 KiB sub-blocks = 128/page -> 2^25 pages = 64 TiB -> total_blocks == 2^32 (overflow).
        const uint64_t overflow_va_16k = (1ULL << 25U) * kVmmPageBytes;
        const uint64_t reserves_before = driver.reserve_calls();
        auto bad_overflow =
            KvArena::create(*res, quiescer, make_kv_cfg(overflow_va_16k, kKvSubBlock16KiB));
        EXPECT_FALSE(bad_overflow.ok());
        EXPECT_EQ(bad_overflow.status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(driver.reserve_calls(), reserves_before);

        // Two independent KvArenas (64 KiB SWA + 16 KiB Global) sharing one PhysicalPageReservoir.
        auto swa_out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        auto glob_out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock16KiB));
        ASSERT_TRUE(swa_out.ok());
        ASSERT_TRUE(glob_out.ok());
        KvArena swa = std::move(*swa_out.value);
        KvArena glob = std::move(*glob_out.value);
        EXPECT_NE(swa.base_va(), glob.base_va());

        auto s_blk = swa.acquire_block();
        auto g_blk = glob.acquire_block();
        ASSERT_TRUE(s_blk.ok() && g_blk.ok());
        EXPECT_EQ(res->in_use_pages(), 2U);

        // Move ctor & move assign + moved-from rejection.
        KvArena swa_moved(steal(swa));
        EXPECT_FALSE(swa.valid());
        EXPECT_FALSE(swa.acquire_block().ok());
        EXPECT_EQ(swa.retain_block(0U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swa.release_block(0U), WARP_ERR_INVALID_ARG);
        EXPECT_FALSE(swa.reclaim_empty_pages().ok());
        EXPECT_EQ(swa.upload_block_table_async(0x1000ULL, 1U, {}), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swa.replace_mapped_page(0U), WARP_ERR_INVALID_ARG);
        EXPECT_FALSE(swa.block_va(0U).ok());
        EXPECT_TRUE(swa_moved.valid());
        EXPECT_EQ(swa_moved.live_blocks(), 1U);

        move_assign(glob, swa_moved);
        EXPECT_FALSE(swa_moved.valid());
        EXPECT_EQ(res->in_use_pages(), 1U);
        glob.reset();
        EXPECT_FALSE(glob.valid());
        EXPECT_EQ(res->in_use_pages(), 0U);

        // Multi-word TwoLevelBitset exercise (> 128 virtual pages: 3 words in bitset!).
        constexpr size_t kManyPages = 130U;
        auto big_out = KvArena::create(*res, quiescer,
                                       make_kv_cfg(kManyPages * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(big_out.ok());
        KvArena big = std::move(*big_out.value);
        constexpr uint32_t kBpp64K = 32U;

        std::vector<uint32_t> many_ids;
        many_ids.reserve(kManyPages * kBpp64K);
        for (size_t i = 0U; i < kManyPages * kBpp64K; ++i) {
            auto blk = big.acquire_block();
            ASSERT_TRUE(blk.ok());
            many_ids.push_back(*blk.value);
        }
        EXPECT_EQ(big.mapped_pages(), kManyPages);

        // Free one slot in word 1 (page 70) and word 2 (page 129): acquire must pick page 70 first.
        ASSERT_EQ(big.release_block(many_ids[(70U * kBpp64K) + 3U]), WARP_OK);
        ASSERT_EQ(big.release_block(many_ids[(129U * kBpp64K) + 1U]), WARP_OK);
        auto picked = big.acquire_block();
        ASSERT_TRUE(picked.ok());
        EXPECT_EQ(*picked.value / kBpp64K, 70U);

        // Free all blocks in pages 64..129 and reclaim them (clears summary bits 1 and 2).
        for (size_t p = 64U; p < kManyPages; ++p) {
            for (uint32_t s = 0U; s < kBpp64K; ++s) {
                const uint32_t id = static_cast<uint32_t>((p * kBpp64K) + s);
                if (big.ref_count(id) > 0U) {
                    ASSERT_EQ(big.release_block(id), WARP_OK);
                }
            }
        }
        const auto rec_tail = big.reclaim_empty_pages();
        ASSERT_TRUE(rec_tail.ok());
        EXPECT_EQ(*rec_tail.value, kManyPages - 64U);
        EXPECT_EQ(big.mapped_pages(), 64U);

        // Mid-batch reclaim fault (page 1 unmaps, page 0 MemUnmap fails -> metadata synced).
        for (size_t p = 0U; p < 64U; ++p) {
            for (uint32_t s = 0U; s < kBpp64K; ++s) {
                ASSERT_EQ(big.release_block(static_cast<uint32_t>((p * kBpp64K) + s)), WARP_OK);
            }
        }
        driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
        const auto mid_fail = big.reclaim_empty_pages(3U);
        EXPECT_FALSE(mid_fail.ok());
        EXPECT_EQ(mid_fail.status, WARP_ERR_CUDA);
        EXPECT_EQ(big.mapped_pages(), 63U);
        const auto rec_rest = big.reclaim_empty_pages();
        ASSERT_TRUE(rec_rest.ok());
        EXPECT_EQ(*rec_rest.value, 63U);
        EXPECT_EQ(big.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, ReplaceMappedPageRollbackWithLiveBlocksAndReuse) {
    // Regression (Critical #1): MemMap failure during replace_mapped_page rolls slot 0 back to
    // ZeroPageRead (not poisoned). Live blocks on unmapped page 0 must be rejected by retain_block
    // and upload_block_table_async (never allowing GPU writes to RO Zero-Page), and once released
    // page 0 must return to unmapped_pages_ so it is cleanly reused rather than stranded.
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        const auto blk = kv.acquire_block();
        ASSERT_TRUE(blk.ok());
        const uint32_t b = *blk.value;
        ASSERT_EQ(b / kv.blocks_per_page(), 0U);
        ASSERT_EQ(kv.mapped_pages(), 1U);
        ASSERT_EQ(kv.live_blocks(), 1U);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WARP_ERR_CUDA);
        EXPECT_FALSE(kv.virtual_arena().is_poisoned());
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(kv.virtual_arena().page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(kv.virtual_arena().page_va(0U)), VmmAccessProt::Read);

        const std::array<uint32_t, 1U> tbl = {b};
        EXPECT_EQ(kv.retain_block(b), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, tbl, make_stream(0x77U)),
                  WARP_ERR_INVALID_ARG);

        EXPECT_EQ(kv.release_block(b), WARP_OK);
        EXPECT_EQ(kv.live_blocks(), 0U);
        EXPECT_EQ(kv.page_live_blocks(0U), 0U);
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        // Re-acquiring must reuse page 0 cleanly (not permanently stranded).
        const auto reacquired = kv.acquire_block();
        ASSERT_TRUE(reacquired.ok());
        EXPECT_EQ(*reacquired.value / kv.blocks_per_page(), 0U);
        EXPECT_EQ(kv.mapped_pages(), 1U);
        EXPECT_EQ(kv.live_blocks(), 1U);
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(kv.retain_block(*reacquired.value), WARP_OK);
        const std::array<uint32_t, 1U> ok_tbl = {*reacquired.value};
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, ok_tbl, make_stream(0x77U)),
                  WARP_OK);

        // Also test rollback when page 0 is mapped with 0 live blocks (must clear
        // empty_mapped_pages_ and immediately return page 0 to unmapped_pages_).
        ASSERT_EQ(kv.release_block(*reacquired.value), WARP_OK);
        ASSERT_EQ(kv.release_block(*reacquired.value), WARP_OK);
        ASSERT_EQ(kv.live_blocks(), 0U);
        ASSERT_EQ(kv.mapped_pages(), 1U);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WARP_ERR_CUDA);
        EXPECT_FALSE(kv.virtual_arena().is_poisoned());
        EXPECT_EQ(kv.mapped_pages(), 0U);
        const auto rec_empty = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_empty.ok());
        EXPECT_EQ(*rec_empty.value, 0U);
        const auto reuse_empty = kv.acquire_block();
        ASSERT_TRUE(reuse_empty.ok());
        EXPECT_EQ(*reuse_empty.value / kv.blocks_per_page(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, PostPoisonEnforcementRejectsAllOperations) {
    // Regression (Major #5): once the underlying VirtualArena is poisoned, every mutating or
    // GPU-facing KvArena entry point must deterministically return arena.poison_status().
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        // Fill page 0 and acquire 1 live block on page 1 so page 1 remains mapped & valid prior
        // to poisoning page 0.
        for (uint32_t i = 0U; i < kv.blocks_per_page(); ++i) {
            ASSERT_TRUE(kv.acquire_block().ok());
        }
        const auto p1_blk = kv.acquire_block();
        ASSERT_TRUE(p1_blk.ok());
        const uint32_t b1 = *p1_blk.value;
        ASSERT_EQ(b1 / kv.blocks_per_page(), 1U);

        // Poison underlying arena with WARP_ERR_OUT_OF_MEMORY via replace_mapped_page(0).
        driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
        driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WARP_ERR_OUT_OF_MEMORY);
        ASSERT_TRUE(kv.virtual_arena().is_poisoned());
        ASSERT_EQ(kv.virtual_arena().poison_status(), WARP_ERR_OUT_OF_MEMORY);

        const warp_status_t expected = kv.virtual_arena().poison_status();
        const auto acq = kv.acquire_block();
        EXPECT_FALSE(acq.ok());
        EXPECT_EQ(acq.status, expected);
        EXPECT_EQ(kv.retain_block(b1), expected);
        EXPECT_EQ(kv.release_block(b1), expected);
        const auto rec = kv.reclaim_empty_pages();
        EXPECT_FALSE(rec.ok());
        EXPECT_EQ(rec.status, expected);
        const std::array<uint32_t, 1U> tbl = {b1};
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, tbl), expected);
        EXPECT_EQ(kv.replace_mapped_page(1U), expected);
        EXPECT_EQ(kv.replace_mapped_page(0U), expected);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, VirtualCapacityExhaustionCreateFailureAndMultiWordTailFirstReclaim) {
    // KvArena::create propagates VA reservation failures with zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(VmmOp::MemAddressReserve, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            const auto out = KvArena::create(*res, quiescer, make_kv_cfg(2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok());
            EXPECT_EQ(out.status, WARP_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }

    // Virtual capacity exhaustion when max_pages exceeds total_virtual_pages.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out = KvArena::create(*res, quiescer,
                                       make_kv_cfg(2ULL * kVmmPageBytes, kKvSubBlock64KiB));
            ASSERT_TRUE(out.ok());
            KvArena kv = std::move(*out.value);
            kv.set_max_pages(kv.total_virtual_pages() + 4U);

            for (uint32_t i = 0U; i < kv.total_blocks(); ++i) {
                ASSERT_TRUE(kv.acquire_block().ok());
            }
            const auto exhausted = kv.acquire_block();
            EXPECT_FALSE(exhausted.ok());
            EXPECT_EQ(exhausted.status, WARP_REFUSED_CAPACITY);
        }
        driver.expect_zero_leaks();
    }

    // Multi-word & multi-summary TwoLevelBitset exercise (4098 pages = 65 data words, 2 summary
    // words): verifies find_first_set and O(k) tail-first find_last_set_below across word AND
    // summary boundaries.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            constexpr size_t kSummarySpanPages = 4098U;
            constexpr uint32_t kBpp64K = 32U;
            auto res = create_reservoir_or_fail(driver, kSummarySpanPages + 2ULL);
            ASSERT_NE(res, nullptr);

            auto out = KvArena::create(
                *res, quiescer, make_kv_cfg(kSummarySpanPages * kVmmPageBytes, kKvSubBlock64KiB));
            ASSERT_TRUE(out.ok());
            KvArena kv = std::move(*out.value);

            for (size_t i = 0U; i < kSummarySpanPages * kBpp64K; ++i) {
                ASSERT_TRUE(kv.acquire_block().ok());
            }
            ASSERT_EQ(kv.mapped_pages(), kSummarySpanPages);

            // Free 1 slot in word 1 (page 70, summary 0) and word 64 (page 4097, summary 1).
            ASSERT_EQ(kv.release_block(static_cast<uint32_t>((70U * kBpp64K) + 2U)), WARP_OK);
            ASSERT_EQ(kv.release_block(static_cast<uint32_t>((4097U * kBpp64K) + 1U)), WARP_OK);
            const auto first_pick = kv.acquire_block();
            ASSERT_TRUE(first_pick.ok());
            EXPECT_EQ(*first_pick.value / kBpp64K, 70U);
            const auto second_pick = kv.acquire_block();
            ASSERT_TRUE(second_pick.ok());
            EXPECT_EQ(*second_pick.value / kBpp64K, 4097U);

            // Empty sparse pages across words 0, 1, 2, 63 (summary 0) and word 64 (summary 1).
            const std::array<size_t, 6U> sparse_empty = {5U, 64U, 129U, 4095U, 4096U, 4097U};
            for (const size_t p : sparse_empty) {
                for (uint32_t s = 0U; s < kBpp64K; ++s) {
                    ASSERT_EQ(kv.release_block(static_cast<uint32_t>((p * kBpp64K) + s)), WARP_OK);
                }
            }

            // Reclaim 2 at a time and verify strict tail-first order across summary/word bounds.
            const auto batch1 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch1.ok());
            EXPECT_EQ(*batch1.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4097U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4096U));
            EXPECT_TRUE(kv.virtual_arena().is_page_mapped(4095U));

            const auto batch2 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch2.ok());
            EXPECT_EQ(*batch2.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4095U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(129U));
            EXPECT_TRUE(kv.virtual_arena().is_page_mapped(64U));

            const auto batch3 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch3.ok());
            EXPECT_EQ(*batch3.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(64U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(5U));

            const auto batch4 = kv.reclaim_empty_pages();
            ASSERT_TRUE(batch4.ok());
            EXPECT_EQ(*batch4.value, 0U);
            EXPECT_EQ(kv.mapped_pages(), kSummarySpanPages - sparse_empty.size());
        }
        driver.expect_zero_leaks();
    }
}

} // namespace
} // namespace warp
