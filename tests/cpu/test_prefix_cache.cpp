#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;

std::vector<int32_t> make_token_seq(int length, int32_t seed = 100) {
    std::vector<int32_t> tokens(static_cast<size_t>(length));
    for (int i = 0; i < length; ++i) {
        tokens[static_cast<size_t>(i)] = seed + i;
    }
    return tokens;
}

KvArena make_arena_or_fail(PhysicalPageReservoir& res, StreamQuiescer& quiescer, size_t pages,
                           uint32_t sub_block_bytes = kKvSubBlock64KiB) {
    auto out = KvArena::create(res, quiescer,
                               KvArenaConfig{.va_capacity_bytes = pages * kVmmPageBytes,
                                             .sub_block_bytes = sub_block_bytes,
                                             .max_pages = pages});
    EXPECT_TRUE(out.ok());
    return std::move(*out.value);
}

TEST(PrefixCacheTest, ExactHitsReuseRefCountsAndZeroLeaks) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x10U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 8U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 2;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;

        PrefixCache cache(cfg, swa_arena, global_arena);
        EXPECT_EQ(cache.align_tokens(), 64);
        EXPECT_EQ(cache.swa_blocks_per_super(), 8);
        EXPECT_EQ(cache.global_blocks_per_super(), 1);
        EXPECT_EQ(cache.swa_ring_blocks(), 192);

        // Request A: 512 tokens, fresh miss -> allocate -> publish -> release.
        const std::vector<int32_t> prompt_a = make_token_seq(512, 1000);
        SequenceKvState seq_a{};
        EXPECT_EQ(cache.lookup_and_pin(prompt_a, seq_a), 0);
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 512), WARP_OK);

        // While seq_a is live, every published block has ref_count == 2 (seq + cache).
        for (uint32_t id : seq_a.global_block_tables[0]) {
            EXPECT_EQ(global_arena.ref_count(id), 2U);
        }
        ASSERT_EQ(seq_a.swa_block_tables[0].size(), 192U);
        for (size_t b = 0U; b < 64U; ++b) {
            EXPECT_EQ(swa_arena.ref_count(seq_a.swa_block_tables[0][b]), 2U);
        }
        for (size_t b = 64U; b < 192U; ++b) {
            EXPECT_EQ(seq_a.swa_block_tables[0][b], swa_arena.guard_block_id());
        }

        const std::vector<uint32_t> expected_global_prefix(
            seq_a.global_block_tables[0].begin(), seq_a.global_block_tables[0].begin() + 4);
        const std::vector<uint32_t> expected_swa_prefix(seq_a.swa_block_tables[0].begin(),
                                                        seq_a.swa_block_tables[0].begin() + 32);

        cache.release_sequence(seq_a);
        const PrefixCacheStats after_a = cache.stats();
        EXPECT_EQ(after_a.global_cached_groups, 8U);
        EXPECT_EQ(after_a.global_lru_groups, 8U);
        EXPECT_EQ(after_a.global_pinned_groups, 0U);
        EXPECT_EQ(after_a.swa_cached_groups, 8U);
        EXPECT_EQ(after_a.swa_lru_groups, 8U);
        EXPECT_EQ(after_a.swa_pinned_groups, 0U);

        // Request B shares first 256 tokens with A and diverges at token 256 (total 384).
        std::vector<int32_t> prompt_b = make_token_seq(384, 1000);
        for (int i = 256; i < 384; ++i) {
            prompt_b[static_cast<size_t>(i)] = 90000 + i;
        }
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(prompt_b, seq_b), 256);

        // Physical block IDs for [0, 256) match A's cached blocks and have ref_count == 2.
        ASSERT_EQ(seq_b.global_block_tables[0].size(), 4U);
        EXPECT_EQ(seq_b.global_block_tables[0], expected_global_prefix);
        ASSERT_EQ(seq_b.swa_block_tables[0].size(), 192U);
        for (size_t b = 0U; b < 32U; ++b) {
            EXPECT_EQ(seq_b.swa_block_tables[0][b], expected_swa_prefix[b]);
        }
        for (size_t b = 32U; b < 192U; ++b) {
            EXPECT_EQ(seq_b.swa_block_tables[0][b], swa_arena.guard_block_id());
        }
        for (uint32_t id : seq_b.global_block_tables[0]) {
            EXPECT_EQ(global_arena.ref_count(id), 2U);
        }

        // Allocate tail [256, 384): fresh blocks have ref_count == 1.
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 256, 128), WARP_OK);
        EXPECT_EQ(global_arena.ref_count(seq_b.global_block_tables[0][4]), 1U);
        EXPECT_EQ(global_arena.ref_count(seq_b.global_block_tables[0][5]), 1U);

        cache.release_sequence(seq_b);
        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
        EXPECT_EQ(swa_arena.mapped_pages(), 0U);
        EXPECT_EQ(global_arena.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, RedControl1MidPrefixSwaHoleNeverAccepted) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x11U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 2;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;

        PrefixCache cache(cfg, swa_arena, global_arena);

        // Request A (len = 4096) executes chunk-by-chunk (C = 512) through the 1536-token SWA
        // ring, leaving only the trailing window resident when published at 4096.
        const std::vector<int32_t> prompt_a = make_token_seq(4096, 5000);
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.lookup_and_pin(prompt_a, seq_a), 0);
        for (int pos = 0; pos < 4096; pos += 512) {
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, pos, 512), WARP_OK);
        }
        // Publish at 4096: Global caches [0..4096), SWA caches only live window [3072..4096).
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 4096), WARP_OK);
        cache.release_sequence(seq_a);

        EXPECT_EQ(cache.stats().global_cached_groups, 64U);
        EXPECT_EQ(cache.stats().swa_cached_groups, 16U); // [3072..4096) = 16 super-blocks

        // Red control 1A: Request B shares [0..2048) with A and branches at 2048.
        // Global matches [0..2048), but SWA blocks [0..3072) are NOT resident -> MUST NOT hit 2048!
        std::vector<int32_t> prompt_b(prompt_a.begin(), prompt_a.begin() + 2560);
        for (int i = 2048; i < 2560; ++i) {
            prompt_b[static_cast<size_t>(i)] = 700000 + i;
        }
        SequenceKvState seq_b{};
        const int hit_b = cache.lookup_and_pin(prompt_b, seq_b);
        EXPECT_EQ(hit_b, 0);
        cache.release_sequence(seq_b);

        // Request C extends A past 4096 (len = 4200): SWA [3072..4096) IS intact -> hits 4096!
        std::vector<int32_t> prompt_c = prompt_a;
        for (int i = 0; i < 104; ++i) {
            prompt_c.push_back(800000 + i);
        }
        SequenceKvState seq_c{};
        const int hit_c = cache.lookup_and_pin(prompt_c, seq_c);
        EXPECT_EQ(hit_c, 4096);
        // Live SWA logical blocks [384..512) map to ring slots [0..128); unused ring slots
        // [128..192) MUST be filled with guard_block_id().
        ASSERT_EQ(seq_c.swa_block_tables[0].size(), 192U);
        for (size_t b = 0U; b < 128U; ++b) {
            EXPECT_NE(seq_c.swa_block_tables[0][b], swa_arena.guard_block_id());
            EXPECT_EQ(seq_c.swa_ring_logical_blocks[b], static_cast<int32_t>(384U + b));
        }
        for (size_t b = 128U; b < 192U; ++b) {
            EXPECT_EQ(seq_c.swa_block_tables[0][b], swa_arena.guard_block_id());
        }
        cache.release_sequence(seq_c);

        // Red control 1B: Backoff to largest intact SWA boundary when mid-prefix SWA hole exists.
        // Publish [0..2048) incrementally so SWA has [0..2048), then evict 1 SWA super-block from
        // the middle via LRU ordering.
        cache.clear();
        const std::vector<int32_t> prompt_d = make_token_seq(2048, 20000);
        SequenceKvState seq_d{};
        for (int pos = 0; pos < 2048; pos += 64) {
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_d, pos, 64), WARP_OK);
            ASSERT_EQ(cache.publish_prefix_blocks(seq_d, prompt_d, pos + 64), WARP_OK);
        }
        cache.release_sequence(seq_d);
        ASSERT_EQ(cache.stats().global_cached_groups, 32U);
        ASSERT_EQ(cache.stats().swa_cached_groups, 32U);

        // Pin super-blocks [0..16) via a 1088-token request so LRU back contains super-block 16+.
        std::vector<int32_t> pin_first_1024(prompt_d.begin(), prompt_d.begin() + 1088);
        pin_first_1024[1087] = 999999;
        SequenceKvState seq_pin{};
        ASSERT_EQ(cache.lookup_and_pin(pin_first_1024, seq_pin), 1024);

        // Evict one SWA entry (must evict from [16..31], creating a hole above 1024).
        ASSERT_TRUE(cache.evict_one_swa());
        cache.release_sequence(seq_pin);

        // Now Request E has full 2048+64 tokens: Global matches 2048, but [1024..2048) has a hole!
        // Right-to-left scan MUST reject 2048 and back off strictly below the hole (<= 1024).
        std::vector<int32_t> prompt_e = prompt_d;
        for (int i = 0; i < 64; ++i) {
            prompt_e.push_back(550000 + i);
        }
        SequenceKvState seq_e{};
        const int hit_e = cache.lookup_and_pin(prompt_e, seq_e);
        EXPECT_LT(hit_e, 2048);
        EXPECT_GE(hit_e, 1024);
        // Every live SWA block in [max(0, hit_e - 1023), hit_e) must map to a valid ring slot.
        const int live_start_block = std::max(0, hit_e - 1023) / 8;
        const int hit_end_block = hit_e / 8;
        for (int b = live_start_block; b < hit_end_block; ++b) {
            const auto ring_slot = static_cast<size_t>(b % cache.swa_ring_blocks());
            EXPECT_NE(seq_e.swa_block_tables[0][ring_slot], swa_arena.guard_block_id());
            EXPECT_EQ(seq_e.swa_ring_logical_blocks[ring_slot], b);
        }
        cache.release_sequence(seq_e);
        cache.clear();
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, RedControl2ExactHitStarvationClampedToNMinus1) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x12U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 6U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 4U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.enabled = true;

        PrefixCache cache(cfg, swa_arena, global_arena);

        const std::vector<int32_t> prompt_512 = make_token_seq(512, 42);
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_512, 512), WARP_OK);
        cache.release_sequence(seq_a);

        // Identical 512-token prompt MUST clamp L_hit <= 512 - 1, aligned down to 64 -> 448.
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(prompt_512, seq_b), 448);
        cache.release_sequence(seq_b);

        // Exact single super-block (64 tokens) MUST return 0 (never 64).
        const std::vector<int32_t> prompt_64(prompt_512.begin(), prompt_512.begin() + 64);
        SequenceKvState seq_c{};
        EXPECT_EQ(cache.lookup_and_pin(prompt_64, seq_c), 0);
        cache.release_sequence(seq_c);

        // 65 tokens MUST hit 64 (leaving 1 unprefilled final token).
        const std::vector<int32_t> prompt_65(prompt_512.begin(), prompt_512.begin() + 65);
        SequenceKvState seq_d{};
        EXPECT_EQ(cache.lookup_and_pin(prompt_65, seq_d), 64);
        cache.release_sequence(seq_d);

        cache.clear();
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, StaticRingCowProtectsSharedPrefixAndReusesPrivateBlocks) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x14U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536; // 192 ring blocks
        cfg.enabled = true;

        PrefixCache cache(cfg, swa_arena, global_arena);
        EXPECT_EQ(cache.swa_ring_blocks(), 192);

        // Request A caches prefix [0..512) (ring slots 0..63).
        const std::vector<int32_t> prompt_a = make_token_seq(512, 700);
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 512), WARP_OK);
        const uint32_t cached_slot0_id = seq_a.swa_block_tables[0][0];
        cache.release_sequence(seq_a);
        EXPECT_EQ(swa_arena.ref_count(cached_slot0_id), 1U);

        // Request B hits prefix [0..448) (ring slots 0..55 shared, ref_count == 2).
        std::vector<int32_t> prompt_b(prompt_a.begin(), prompt_a.end());
        SequenceKvState seq_b{};
        ASSERT_EQ(cache.lookup_and_pin(prompt_b, seq_b), 448);
        ASSERT_EQ(seq_b.swa_block_tables[0][0], cached_slot0_id);
        EXPECT_EQ(swa_arena.ref_count(cached_slot0_id), 2U);

        // Advance seq_b through [448..1536) (filling private ring slots 56..191).
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 448, 1536 - 448), WARP_OK);
        const uint32_t private_slot64_id = seq_b.swa_block_tables[0][64];
        EXPECT_EQ(swa_arena.ref_count(private_slot64_id), 1U);
        EXPECT_EQ(seq_b.cow_reallocations, 0U);

        // Wrap around to token 1536 (logical block 192 -> ring slot 0, currently shared!).
        // CoW MUST allocate a fresh block and leave cached_slot0_id untouched in cache!
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 1536, 8), WARP_OK);
        EXPECT_EQ(seq_b.cow_reallocations, 1U);
        EXPECT_NE(seq_b.swa_block_tables[0][0], cached_slot0_id);
        EXPECT_EQ(swa_arena.ref_count(cached_slot0_id), 1U); // still owned intact by cache
        EXPECT_EQ(swa_arena.ref_count(seq_b.swa_block_tables[0][0]), 1U);

        // Wrap around over private ring slot 64 (logical block 256 -> pos 2048):
        // ref_count == 1 -> MUST reuse private_slot64_id in-place with zero CoW!
        const uint64_t cow_before_private_wrap = seq_b.cow_reallocations;
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 2048, 8), WARP_OK);
        EXPECT_EQ(seq_b.cow_reallocations, cow_before_private_wrap);
        EXPECT_EQ(seq_b.swa_block_tables[0][64], private_slot64_id);

        cache.release_sequence(seq_b);
        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, EvictionPrefersSwaBeforeGlobalAndRollsBackOnCapacityExhaustion) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x15U)), WARP_OK);
    {
        // Tight reservoir: 1 Zero-Page + 2 data pages shared between SWA (32 blk/pg) and Global.
        auto res = create_reservoir_or_fail(driver, 3ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 2U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 2U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.enabled = true;

        PrefixCache cache(cfg, swa_arena, global_arena);

        // Request A fills 1 page of SWA (256 tokens = 32 SWA blocks = 1 full 2 MiB page)
        // and 4 Global blocks (1 mapped page -> total 2/2 reservoir pages used!).
        const std::vector<int32_t> prompt_a = make_token_seq(256, 10);
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 256), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 256), WARP_OK);
        cache.release_sequence(seq_a);

        // Request B needs fresh SWA blocks -> must evict SWA LRU BEFORE touching Global LRU!
        SequenceKvState seq_b{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 0, 64), WARP_OK);
        const PrefixCacheStats st = cache.stats();
        EXPECT_GT(st.swa_evictions, 0U);
        EXPECT_EQ(st.global_evictions, 0U);

        // Attempt an impossible allocation (1024 tokens = 128 SWA blocks > 2 physical pages,
        // while staying within the 1536-token ring capacity): must fail cleanly with
        // WARP_REFUSED_CAPACITY and leak 0 blocks!
        const size_t swa_live_before = swa_arena.live_blocks();
        const size_t global_live_before = global_arena.live_blocks();
        SequenceKvState seq_oom{};
        EXPECT_EQ(cache.allocate_blocks_for_range(seq_oom, 0, 1024), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(cache.allocate_blocks_for_range(seq_oom, 0, 3000), WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(seq_oom.global_block_tables.empty() || seq_oom.global_block_tables[0].empty());
        // Live blocks <= before (some LRU may have been evicted while trying to satisfy request).
        EXPECT_LE(swa_arena.live_blocks(), swa_live_before);
        EXPECT_LE(global_arena.live_blocks(), global_live_before);

        cache.release_sequence(seq_b);
        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, StaticRingRejectsStraddlingChunkWhenTooTightAndAcceptsWithStraddleMargin) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x16U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        // Tight 1536-token ring (192 blocks) aliases live window block 0 on unaligned chunk
        // [1030, 1542) (live_start_pos = 7 -> block 0, last_pos = 1541 -> block 192 -> 193 blocks).
        PrefixCacheConfig tight_cfg{};
        tight_cfg.swa_layers = 1;
        tight_cfg.global_layers = 1;
        tight_cfg.swa_window_size = 1024;
        tight_cfg.swa_block_tokens = 8;
        tight_cfg.global_block_tokens = 64;
        tight_cfg.swa_ring_capacity_tokens = 1536;
        tight_cfg.enabled = true;

        PrefixCache tight_cache(tight_cfg, swa_arena, global_arena);
        SequenceKvState seq_tight{};
        EXPECT_EQ(tight_cache.allocate_blocks_for_range(seq_tight, 1030, 512),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(tight_cache.allocate_blocks_for_range(seq_tight, 1030, 511),
                  WARP_ERR_INVALID_ARG);
        tight_cache.release_sequence(seq_tight);

        // Sizing with +(swa_block_tokens - 1) rounded up to align_tokens (64) gives 1600 (200 blk).
        PrefixCacheConfig safe_cfg = tight_cfg;
        const int min_ring = (safe_cfg.swa_window_size - 1) + 512 + (safe_cfg.swa_block_tokens - 1);
        safe_cfg.swa_ring_capacity_tokens = ((min_ring + 63) / 64) * 64;
        EXPECT_EQ(safe_cfg.swa_ring_capacity_tokens, 1600);

        PrefixCache safe_cache(safe_cfg, swa_arena, global_arena);
        SequenceKvState seq_safe{};
        EXPECT_EQ(safe_cache.allocate_blocks_for_range(seq_safe, 1030, 512), WARP_OK);
        EXPECT_EQ(safe_cache.allocate_blocks_for_range(seq_safe, 1030, 511), WARP_OK);
        safe_cache.release_sequence(seq_safe);
        safe_cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, CrossArenaReclaimsEmptyPeerPagesBeforeEvictionWithEmptyLrus) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x17U)), WARP_OK);
    {
        // Tight reservoir: 1 Zero-Page + 2 data pages shared between SWA and Global (32 blk/page).
        auto res = create_reservoir_or_fail(driver, 3ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 2U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 2U);

        // Direction 1: Global arena holds 1 empty mapped page (both LRUs empty).
        // SWA allocation requiring both data pages (64 blocks = 512 tokens) must reclaim Global.
        {
            auto gblk = global_arena.acquire_block();
            ASSERT_TRUE(gblk.ok());
            ASSERT_EQ(global_arena.release_block(*gblk.value), WARP_OK);
            ASSERT_EQ(global_arena.live_blocks(), 0U);
            ASSERT_EQ(global_arena.mapped_pages(), 1U);

            PrefixCacheConfig swa_only{};
            swa_only.swa_layers = 1;
            swa_only.global_layers = 0;
            swa_only.swa_window_size = 1024;
            swa_only.swa_block_tokens = 8;
            swa_only.global_block_tokens = 64;
            swa_only.swa_ring_capacity_tokens = 1600;
            swa_only.enabled = false;

            PrefixCache cache(swa_only, swa_arena, global_arena);
            EXPECT_EQ(cache.stats().swa_lru_groups, 0U);
            EXPECT_EQ(cache.stats().global_lru_groups, 0U);

            SequenceKvState seq{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq, 0, 512), WARP_OK);
            EXPECT_EQ(global_arena.mapped_pages(), 0U);
            EXPECT_EQ(swa_arena.mapped_pages(), 2U);
            cache.release_sequence(seq);
        }

        // Direction 2: SWA arena holds 2 empty mapped pages (both LRUs empty).
        // Global allocation requiring both data pages (64 blocks = 4096 tokens) must reclaim SWA.
        {
            ASSERT_EQ(swa_arena.live_blocks(), 0U);
            ASSERT_EQ(swa_arena.mapped_pages(), 2U);

            PrefixCacheConfig global_only{};
            global_only.swa_layers = 0;
            global_only.global_layers = 1;
            global_only.swa_window_size = 1024;
            global_only.swa_block_tokens = 8;
            global_only.global_block_tokens = 64;
            global_only.enabled = false;

            PrefixCache cache(global_only, swa_arena, global_arena);
            EXPECT_EQ(cache.stats().swa_lru_groups, 0U);
            EXPECT_EQ(cache.stats().global_lru_groups, 0U);

            SequenceKvState seq{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq, 0, 4096), WARP_OK);
            EXPECT_EQ(swa_arena.mapped_pages(), 0U);
            EXPECT_EQ(global_arena.mapped_pages(), 2U);
            cache.release_sequence(seq);
            cache.clear();
        }

        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp::scheduler
