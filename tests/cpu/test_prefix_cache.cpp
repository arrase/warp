#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <numeric>
#include <unordered_set>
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

        PrefixCache cache(cfg, &swa_arena, &global_arena);
        EXPECT_EQ(cache.align_tokens(), 64);
        EXPECT_EQ(cache.geometry().swa_blocks_per_super, 8);
        EXPECT_EQ(cache.geometry().global_blocks_per_super, 1);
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

        PrefixCache cache(cfg, &swa_arena, &global_arena);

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

        PrefixCache cache(cfg, &swa_arena, &global_arena);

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

        PrefixCache cache(cfg, &swa_arena, &global_arena);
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

        PrefixCache cache(cfg, &swa_arena, &global_arena);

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

        PrefixCache tight_cache(tight_cfg, &swa_arena, &global_arena);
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

        PrefixCache safe_cache(safe_cfg, &swa_arena, &global_arena);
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

            PrefixCache cache(swa_only, &swa_arena, &global_arena);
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

            PrefixCache cache(global_only, &swa_arena, &global_arena);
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

TEST(PrefixCacheTest, SetEnabledReconfigureAndPinnedVsUnpinnedAccounting) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x18U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 8U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;

        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Prompt A (256 tokens -> 4 super-blocks = 32 SWA blocks = 1 full page, 4 Global blocks).
        // Prompt B (256 tokens, disjoint -> 4 super-blocks = 32 SWA blocks = 2nd full page, 4 Global).
        const std::vector<int32_t> prompt_a = make_token_seq(256, 100);
        const std::vector<int32_t> prompt_b = make_token_seq(256, 5000);
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 256), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 256), WARP_OK);
        cache.release_sequence(seq_a);

        SequenceKvState seq_b{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 0, 256), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_b, prompt_b, 256), WARP_OK);
        cache.release_sequence(seq_b);

        EXPECT_EQ(swa_arena.mapped_pages(), 2U);
        EXPECT_EQ(global_arena.mapped_pages(), 1U);
        EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 64U);
        EXPECT_EQ(cache.reclaimable_unpinned_global_blocks(), 8U);
        EXPECT_EQ(cache.reclaimable_unpinned_blocks(), 72U);
        EXPECT_EQ(cache.stats().swa_pinned_blocks, 0U);
        EXPECT_EQ(cache.stats().global_pinned_blocks, 0U);
        EXPECT_EQ(cache.stats().pinned_blocks, 0U);
        EXPECT_EQ(cache.reclaimable_unpinned_pages(), 3U);

        // Pin prompt A's first 192 tokens (3 super-blocks = 24 SWA blocks on page 0, 3 Global on
        // page 0). SWA page 0 has pinned blocks (NOT reclaimable); SWA page 1 is 100% unpinned
        // (1 reclaimable page); Global page 0 mixes pinned + unpinned (NOT reclaimable).
        SequenceKvState seq_pin{};
        ASSERT_EQ(cache.lookup_and_pin(prompt_a, seq_pin), 192);
        EXPECT_EQ(cache.stats().swa_pinned_blocks, 24U);
        EXPECT_EQ(cache.stats().global_pinned_blocks, 3U);
        EXPECT_EQ(cache.stats().pinned_blocks, 27U);
        EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 40U);
        EXPECT_EQ(cache.reclaimable_unpinned_global_blocks(), 5U);
        EXPECT_EQ(cache.reclaimable_unpinned_pages(), 1U);

        // Red control: reconfigure while entries are pinned MUST fail with WARP_ERR_BUSY.
        EXPECT_EQ(cache.reconfigure(cfg), WARP_ERR_BUSY);

        // Disabling PrefixCache evicts unpinned LRU and reclaims SWA page 1, keeping pinned intact.
        cache.set_enabled(false);
        EXPECT_FALSE(cache.config().enabled);
        EXPECT_EQ(swa_arena.mapped_pages(), 1U);
        EXPECT_EQ(cache.stats().pinned_blocks, 27U);
        EXPECT_EQ(cache.reclaimable_unpinned_blocks(), 0U);

        // Release pinned sequence -> its blocks return to LRU, then clear/reconfigure succeeds.
        cache.release_sequence(seq_pin);
        cache.clear();
        EXPECT_EQ(swa_arena.mapped_pages(), 0U);
        EXPECT_EQ(global_arena.mapped_pages(), 0U);

        PrefixCacheConfig updated = cfg;
        updated.swa_ring_capacity_tokens = 1600;
        updated.enabled = true;
        ASSERT_EQ(cache.reconfigure(updated), WARP_OK);
        EXPECT_EQ(cache.swa_ring_blocks(), 200);
        EXPECT_TRUE(cache.config().enabled);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, EvictUntilPagesAtMostAndEvictUnpinnedPagesSwaFirst) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x19U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 8U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 8; // 8 global blocks per super-block -> 4 super-blocks = 1 full page
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;

        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Publish 4 disjoint 256-token prompts: each fills 1 SWA page (32 blocks) + 1 Global page
        // (32 blocks) -> 4 mapped SWA pages and 4 mapped Global pages.
        std::vector<std::vector<int32_t>> prompts;
        for (int p = 0; p < 4; ++p) {
            prompts.push_back(make_token_seq(256, 10000 + (p * 1000)));
            SequenceKvState seq{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq, 0, 256), WARP_OK);
            ASSERT_EQ(cache.publish_prefix_blocks(seq, prompts.back(), 256), WARP_OK);
            cache.release_sequence(seq);
        }
        ASSERT_EQ(swa_arena.mapped_pages(), 4U);
        ASSERT_EQ(global_arena.mapped_pages(), 4U);

        // Shrink both arenas via evict_until_pages_at_most(2, 3) -> single batched quiesce per
        // arena, preserving the remaining warm LRU entries!
        const uint64_t syncs_before = driver.sync_calls();
        const size_t reclaimed = cache.evict_until_pages_at_most(2U, 3U);
        EXPECT_EQ(reclaimed, 3U); // 2 SWA + 1 Global
        EXPECT_EQ(swa_arena.mapped_pages(), 2U);
        EXPECT_EQ(global_arena.mapped_pages(), 3U);
        EXPECT_LE(driver.sync_calls() - syncs_before, 2ULL);
        EXPECT_GT(cache.stats().swa_lru_groups, 0U);
        EXPECT_GT(cache.stats().global_lru_groups, 0U);

        // Pin one remaining prompt's prefix so its pages cannot be evicted.
        SequenceKvState pinned{};
        const int hit = cache.lookup_and_pin(prompts.back(), pinned);
        ASSERT_EQ(hit, 192);
        const size_t pinned_before = cache.stats().pinned_blocks;
        ASSERT_GT(pinned_before, 0U);

        // Ask evict_unpinned_pages(3) -> evicts SWA-first then Global, never touching pinned!
        const uint64_t swa_ev_before = cache.stats().swa_evictions;
        const size_t got = cache.evict_unpinned_pages(3U);
        EXPECT_EQ(got, 3U); // 1 remaining unpinned SWA page + 2 unpinned Global pages
        EXPECT_GT(cache.stats().swa_evictions, swa_ev_before);
        EXPECT_EQ(cache.stats().pinned_blocks, pinned_before);
        EXPECT_EQ(swa_arena.mapped_pages(), 1U);
        EXPECT_EQ(global_arena.mapped_pages(), 1U);

        cache.release_sequence(pinned);
        cache.clear();
        EXPECT_EQ(swa_arena.mapped_pages(), 0U);
        EXPECT_EQ(global_arena.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, KvArenaShrinkToMaxPagesAndScratchEncoderBorrowReclaimCallback) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1AU)), WARP_OK);
    {
        // Tight reservoir: 1 Zero-Page + 4 physical data pages (2 slab + 2 shared KV/Encoder).
        auto res = create_reservoir_or_fail(driver, 5ULL);
        ASSERT_NE(res, nullptr);

        auto scratch_out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 4ULL * kVmmPageBytes});
        ASSERT_TRUE(scratch_out.ok());
        ScratchArena scratch = std::move(*scratch_out.value);

        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 4U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 4U);

        // set_max_pages clamps to total_virtual_pages().
        swa_arena.set_max_pages(999U);
        EXPECT_EQ(swa_arena.max_pages(), swa_arena.total_virtual_pages());

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 0;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;
        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Fill the remaining 2 reservoir pages with unpinned SWA PrefixCache entries.
        const std::vector<int32_t> p1 = make_token_seq(256, 100);
        const std::vector<int32_t> p2 = make_token_seq(256, 5000);
        SequenceKvState s1{};
        ASSERT_EQ(cache.allocate_blocks_for_range(s1, 0, 256), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(s1, p1, 256), WARP_OK);
        cache.release_sequence(s1);

        SequenceKvState s2{};
        ASSERT_EQ(cache.allocate_blocks_for_range(s2, 0, 256), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(s2, p2, 256), WARP_OK);
        cache.release_sequence(s2);
        ASSERT_EQ(swa_arena.mapped_pages(), 2U);

        // Red control: shrink_to_max_pages(1) fails with WARP_ERR_BUSY while 2 pages hold blocks,
        // leaving max_pages() unchanged!
        const size_t max_before = swa_arena.max_pages();
        EXPECT_EQ(swa_arena.shrink_to_max_pages(1U), WARP_ERR_BUSY);
        EXPECT_EQ(swa_arena.max_pages(), max_before);

        // Wire ScratchArena's encoder borrow reclaim callback to evict unpinned KV pages on OOM.
        uint32_t reclaim_cb_calls = 0U;
        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            ++reclaim_cb_calls;
            const size_t freed = cache.evict_unpinned_pages(needed_pages);
            return (freed > 0U) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });

        // Reservoir is currently 100% full (2 slab + 2 SWA KV = 4/4). Acquiring 2 encoder pages
        // triggers callback once, reclaims 2 unpinned SWA KV pages, and succeeds cleanly!
        {
            auto borrow = ScopedEncoderBorrow::acquire(scratch, 0U, 2U);
            ASSERT_TRUE(borrow.ok());
            EXPECT_EQ(reclaim_cb_calls, 1U);
            EXPECT_EQ(swa_arena.mapped_pages(), 0U);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 2U);
        }
        // Scope exit returned 100% of encoder pages; shrink_to_max_pages(1) now succeeds!
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(swa_arena.shrink_to_max_pages(1U), WARP_OK);
        EXPECT_EQ(swa_arena.max_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, ReclaimableUnpinnedBlocksExcludeRefCountGt1AfterWrapAndPartialCow) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1BU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        // Case 1: Wrapped SWA ring partially CoWs 1 of 8 blocks in super-block 0, unpinning
        // super-block 0 while the active sequence still holds ref_count == 2 on blocks [1..7].
        {
            PrefixCacheConfig cfg{};
            cfg.swa_layers = 1;
            cfg.global_layers = 1;
            cfg.swa_window_size = 1024;
            cfg.swa_block_tokens = 8;
            cfg.global_block_tokens = 64;
            cfg.swa_ring_capacity_tokens = 1536; // 192 ring blocks
            cfg.enabled = true;

            PrefixCache cache(cfg, &swa_arena, &global_arena);

            // Cache [0..512): 8 super-blocks = 64 SWA blocks, 8 Global blocks.
            const std::vector<int32_t> prompt_a = make_token_seq(512, 3000);
            SequenceKvState seq_a{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
            ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 512), WARP_OK);
            const std::vector<uint32_t> super0_swa(seq_a.swa_block_tables[0].begin(),
                                                   seq_a.swa_block_tables[0].begin() + 8);
            cache.release_sequence(seq_a);

            ASSERT_EQ(cache.reclaimable_unpinned_swa_blocks(), 64U);
            ASSERT_EQ(cache.reclaimable_unpinned_global_blocks(), 8U);

            // Seq B pins super-blocks [0..6] (448 tokens = 56 SWA blocks); super-block 7 (8 SWA
            // blocks) remains unpinned with ref_count == 1.
            SequenceKvState seq_b{};
            ASSERT_EQ(cache.lookup_and_pin(prompt_a, seq_b), 448);
            EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 8U);
            EXPECT_EQ(cache.reclaimable_unpinned_global_blocks(), 1U);

            // Advance through [448..1536) (private ring slots 56..191).
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 448, 1536 - 448), WARP_OK);
            EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 8U);

            // Wrap 1 SWA block (pos 1536 -> ring slot 0): unpins super-block 0 and CoWs ONLY
            // block 0; blocks [1..7] stay ref_count == 2 in seq_b and MUST NOT be counted!
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 1536, 8), WARP_OK);
            EXPECT_EQ(cache.stats().swa_pinned_groups, 6U);
            EXPECT_EQ(cache.stats().swa_lru_groups, 2U);
            EXPECT_EQ(swa_arena.ref_count(super0_swa[0]), 1U);
            for (size_t j = 1U; j < 8U; ++j) {
                EXPECT_EQ(swa_arena.ref_count(super0_swa[j]), 2U);
            }
            EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 9U);

            // Advance 2 more SWA blocks (ring slots 1 and 2): 2 more super-block 0 blocks drop to
            // ref_count == 1, while [3..7] remain ref_count == 2.
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 1544, 16), WARP_OK);
            EXPECT_EQ(swa_arena.ref_count(super0_swa[1]), 1U);
            EXPECT_EQ(swa_arena.ref_count(super0_swa[2]), 1U);
            for (size_t j = 3U; j < 8U; ++j) {
                EXPECT_EQ(swa_arena.ref_count(super0_swa[j]), 2U);
            }
            EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 11U);

            // Evicting both unpinned LRU entries drops live_blocks by exactly 11 (not 16), leaving
            // seq_b's 5 remaining shared blocks alive at ref_count == 1.
            const size_t live_before_evict = swa_arena.live_blocks();
            ASSERT_TRUE(cache.evict_one_swa());
            ASSERT_TRUE(cache.evict_one_swa());
            EXPECT_EQ(live_before_evict - swa_arena.live_blocks(), 11U);
            for (size_t j = 3U; j < 8U; ++j) {
                EXPECT_EQ(swa_arena.ref_count(super0_swa[j]), 1U);
            }

            cache.release_sequence(seq_b);
            cache.clear();
            EXPECT_EQ(swa_arena.live_blocks(), 0U);
            EXPECT_EQ(global_arena.live_blocks(), 0U);
        }

        // Case 2: Partial Global CoW inside a multi-block Global super-block unpins the super-block
        // while its remaining Global blocks still have ref_count == 2 in the active sequence.
        {
            PrefixCacheConfig cfg{};
            cfg.swa_layers = 1;
            cfg.global_layers = 1;
            cfg.swa_window_size = 1024;
            cfg.swa_block_tokens = 24;
            cfg.global_block_tokens = 16; // align_tokens = lcm(24, 16) = 48 -> 3 global blk/super
            cfg.swa_ring_capacity_tokens = 1536;
            cfg.enabled = true;

            PrefixCache cache(cfg, &swa_arena, &global_arena);
            ASSERT_EQ(cache.align_tokens(), 48);
            ASSERT_EQ(cache.geometry().global_blocks_per_super, 3);

            const std::vector<int32_t> prompt = make_token_seq(96, 9000);
            SequenceKvState seq_a{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 96), WARP_OK);
            ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt, 96), WARP_OK);
            const std::vector<uint32_t> super0_global(seq_a.global_block_tables[0].begin(),
                                                      seq_a.global_block_tables[0].begin() + 3);
            cache.release_sequence(seq_a);

            // Seq B pins super-block 0 (48 tokens = 3 Global blocks); super-block 1 (3 Global
            // blocks) remains unpinned with ref_count == 1.
            SequenceKvState seq_b{};
            ASSERT_EQ(cache.lookup_and_pin(prompt, seq_b), 48);
            EXPECT_EQ(cache.reclaimable_unpinned_global_blocks(), 3U);

            // CoW ONLY Global block 0 [0..16): unpins super-block 0 while blocks 1 and 2 stay at
            // ref_count == 2 in seq_b!
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 0, 16), WARP_OK);
            EXPECT_EQ(cache.stats().global_pinned_groups, 0U);
            EXPECT_EQ(cache.stats().global_lru_groups, 2U);
            EXPECT_EQ(global_arena.ref_count(super0_global[0]), 1U);
            EXPECT_EQ(global_arena.ref_count(super0_global[1]), 2U);
            EXPECT_EQ(global_arena.ref_count(super0_global[2]), 2U);
            EXPECT_EQ(cache.reclaimable_unpinned_global_blocks(), 4U);

            cache.release_sequence(seq_b);
            cache.clear();
            EXPECT_EQ(swa_arena.live_blocks(), 0U);
            EXPECT_EQ(global_arena.live_blocks(), 0U);
        }
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, SpeculativeRollbackZeroPartialFullCancelAndBoundaries) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1CU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 2;
        cfg.global_layers = 2;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1600;
        cfg.enabled = true;

        PrefixCache cache(cfg, &swa_arena, &global_arena);
        EXPECT_TRUE(cache.supports_speculative_nt(8));

        // Base sequence of 63 tokens: 1 Global block/layer (2 live) and 8 SWA blocks/layer (16).
        SequenceKvState seq{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq, 0, 63), WARP_OK);
        const size_t pre_swa_63 = swa_arena.live_blocks();
        const size_t pre_glob_63 = global_arena.live_blocks();
        ASSERT_EQ(pre_swa_63, 16U);
        ASSERT_EQ(pre_glob_63, 2U);

        // 1. 0% acceptance crossing both Global (64) and SWA (64 = block 8) boundaries:
        //    base=63, nt=8 (spec=71) -> commits only pos 63 (committed=64).
        SpeculativeKvSnapshot snap{};
        ASSERT_EQ(cache.allocate_speculative_range(seq, 63, 8, snap), WARP_OK);
        EXPECT_TRUE(snap.active);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_63 + 2U);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_63 + 2U);

        ASSERT_EQ(cache.rollback_range(seq, snap, 64), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_63);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_63);
        for (size_t l = 0U; l < 2U; ++l) {
            EXPECT_EQ(seq.global_block_tables[l].size(), 1U);
            EXPECT_EQ(seq.swa_block_tables[l][8], swa_arena.guard_block_id());
        }
        EXPECT_EQ(seq.swa_ring_logical_blocks[8], -1);

        // 2. Full cancellation at exact 64-token boundary (base=64, nt=8 -> committed=64).
        ASSERT_EQ(cache.allocate_speculative_range(seq, 64, 8, snap), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_63 + 2U);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_63 + 2U);

        ASSERT_EQ(cache.rollback_range(seq, snap, 64), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_63);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_63);
        for (size_t l = 0U; l < 2U; ++l) {
            EXPECT_EQ(seq.global_block_tables[l].size(), 1U);
            EXPECT_EQ(seq.swa_block_tables[l][8], swa_arena.guard_block_id());
        }
        EXPECT_EQ(seq.swa_ring_logical_blocks[8], -1);

        // Advance to 124 tokens: 2 Global blocks/layer (4 live), 16 SWA blocks/layer (32 live).
        ASSERT_EQ(cache.allocate_blocks_for_range(seq, 64, 60), WARP_OK);
        const size_t pre_swa_124 = swa_arena.live_blocks();
        const size_t pre_glob_124 = global_arena.live_blocks();
        ASSERT_EQ(pre_swa_124, 32U);
        ASSERT_EQ(pre_glob_124, 4U);

        // 3. Partial acceptance staying within block boundary (base=124, nt=8 -> committed=127):
        //    rolls back both newly allocated Global block 2 and SWA block 16.
        ASSERT_EQ(cache.allocate_speculative_range(seq, 124, 8, snap), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_124 + 2U);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_124 + 2U);

        ASSERT_EQ(cache.rollback_range(seq, snap, 127), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_124);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_124);
        EXPECT_EQ(seq.swa_ring_logical_blocks[16], -1);

        // Publish invariant: publishing up to committed_kv_len=127 caches only super-block 0
        // ([0..64)), never incomplete super-block 1 ([64..128)).
        const std::vector<int32_t> tokens_137 = make_token_seq(137, 2000);
        ASSERT_EQ(cache.publish_prefix_blocks(seq, tokens_137, 127), WARP_OK);
        EXPECT_EQ(cache.stats().global_cached_groups, 1U);
        EXPECT_EQ(cache.stats().swa_cached_groups, 1U);

        // 4. Partial acceptance crossing boundary (base=127, nt=8 -> committed=129):
        //    keeps Global block 2 and SWA block 16.
        ASSERT_EQ(cache.allocate_speculative_range(seq, 127, 8, snap), WARP_OK);
        ASSERT_EQ(cache.rollback_range(seq, snap, 129), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), pre_swa_124 + 2U);
        EXPECT_EQ(global_arena.live_blocks(), pre_glob_124 + 2U);
        EXPECT_EQ(seq.swa_ring_logical_blocks[16], 16);

        // 5. 100% acceptance (base=129, nt=8 -> committed=137): exact no-op.
        ASSERT_EQ(cache.allocate_speculative_range(seq, 129, 8, snap), WARP_OK);
        const size_t swa_137 = swa_arena.live_blocks();
        const size_t glob_137 = global_arena.live_blocks();
        ASSERT_EQ(cache.rollback_range(seq, snap, 137), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), swa_137);
        EXPECT_EQ(global_arena.live_blocks(), glob_137);

        cache.release_sequence(seq);
        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, SpeculativeRollbackAcrossSwaRingWrapPrivateAndCow) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1DU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 32U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 2;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1600; // 200 ring blocks
        cfg.enabled = true;

        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Subtest A: SWA ring wrap over private blocks (ref_count == 1) at pos >= 1600.
        {
            SequenceKvState seq{};
            for (int pos = 0; pos < 1536; pos += 512) {
                ASSERT_EQ(cache.allocate_blocks_for_range(seq, pos, 512), WARP_OK);
            }
            ASSERT_EQ(cache.allocate_blocks_for_range(seq, 1536, 63), WARP_OK);
            ASSERT_EQ(seq.swa_ring_logical_blocks[0], 0);
            const uint32_t priv_l0 = seq.swa_block_tables[0][0];
            const uint32_t priv_l1 = seq.swa_block_tables[1][0];
            const size_t pre_swa_live = swa_arena.live_blocks();
            const size_t pre_glob_live = global_arena.live_blocks();

            SpeculativeKvSnapshot snap{};
            ASSERT_EQ(cache.allocate_speculative_range(seq, 1599, 8, snap), WARP_OK);
            EXPECT_EQ(seq.swa_ring_logical_blocks[0], 200);
            EXPECT_EQ(seq.swa_block_tables[0][0], priv_l0);
            EXPECT_EQ(seq.swa_block_tables[1][0], priv_l1);
            EXPECT_EQ(swa_arena.live_blocks(), pre_swa_live);
            EXPECT_EQ(global_arena.live_blocks(), pre_glob_live + 1U);

            // 0% acceptance (committed=1600): rolls back logical block 200 & Global block 25.
            ASSERT_EQ(cache.rollback_range(seq, snap, 1600), WARP_OK);
            EXPECT_EQ(seq.swa_ring_logical_blocks[0], -1);
            EXPECT_EQ(seq.swa_block_tables[0][0], priv_l0);
            EXPECT_EQ(seq.swa_block_tables[1][0], priv_l1);
            EXPECT_EQ(swa_arena.live_blocks(), pre_swa_live);
            EXPECT_EQ(global_arena.live_blocks(), pre_glob_live);

            // Subsequent speculative step at 1600 reuses priv_l0/priv_l1 cleanly.
            ASSERT_EQ(cache.allocate_speculative_range(seq, 1600, 8, snap), WARP_OK);
            EXPECT_EQ(seq.swa_block_tables[0][0], priv_l0);
            EXPECT_EQ(seq.swa_block_tables[1][0], priv_l1);
            EXPECT_EQ(seq.swa_ring_logical_blocks[0], 200);
            ASSERT_EQ(cache.rollback_range(seq, snap, 1608), WARP_OK);

            cache.release_sequence(seq);
            EXPECT_EQ(swa_arena.live_blocks(), 0U);
            EXPECT_EQ(global_arena.live_blocks(), 0U);
        }

        // Subtest B: SWA ring wrap triggering CoW over shared cached prefix blocks.
        {
            const std::vector<int32_t> prompt_a = make_token_seq(512, 7000);
            SequenceKvState seq_a{};
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
            ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_a, 512), WARP_OK);
            const uint32_t cached_l0 = seq_a.swa_block_tables[0][0];
            const uint32_t cached_l1 = seq_a.swa_block_tables[1][0];
            cache.release_sequence(seq_a);

            SequenceKvState seq_b{};
            ASSERT_EQ(cache.lookup_and_pin(prompt_a, seq_b), 448);
            ASSERT_EQ(seq_b.swa_block_tables[0][0], cached_l0);
            ASSERT_EQ(seq_b.swa_block_tables[1][0], cached_l1);
            EXPECT_EQ(swa_arena.ref_count(cached_l0), 2U);

            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 448, 512), WARP_OK);
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 960, 512), WARP_OK);
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_b, 1472, 127), WARP_OK);
            const size_t pre_swa_live = swa_arena.live_blocks();
            const size_t pre_glob_live = global_arena.live_blocks();

            // Speculative [1599, 1607) wraps ring slot 0 -> CoW allocates 2 fresh SWA blocks.
            SpeculativeKvSnapshot snap{};
            ASSERT_EQ(cache.allocate_speculative_range(seq_b, 1599, 8, snap), WARP_OK);
            EXPECT_EQ(seq_b.cow_reallocations, 2ULL);
            EXPECT_NE(seq_b.swa_block_tables[0][0], cached_l0);
            EXPECT_NE(seq_b.swa_block_tables[1][0], cached_l1);
            EXPECT_EQ(swa_arena.ref_count(cached_l0), 1U);
            EXPECT_EQ(swa_arena.ref_count(cached_l1), 1U);
            EXPECT_EQ(swa_arena.live_blocks(), pre_swa_live + 2U);
            EXPECT_EQ(global_arena.live_blocks(), pre_glob_live + 1U);

            // 0% acceptance (committed=1600): frees the CoW SWA blocks + Global block 25,
            // restores exact pre-spec live counts, and leaves cached prefix intact!
            ASSERT_EQ(cache.rollback_range(seq_b, snap, 1600), WARP_OK);
            EXPECT_EQ(swa_arena.live_blocks(), pre_swa_live);
            EXPECT_EQ(global_arena.live_blocks(), pre_glob_live);
            EXPECT_EQ(seq_b.swa_block_tables[0][0], swa_arena.guard_block_id());
            EXPECT_EQ(seq_b.swa_block_tables[1][0], swa_arena.guard_block_id());
            EXPECT_EQ(seq_b.swa_ring_logical_blocks[0], -1);
            EXPECT_EQ(swa_arena.ref_count(cached_l0), 1U);
            EXPECT_EQ(swa_arena.ref_count(cached_l1), 1U);

            // New request C still hits cached prefix [0..448) with untouched physical blocks!
            SequenceKvState seq_c{};
            EXPECT_EQ(cache.lookup_and_pin(prompt_a, seq_c), 448);
            EXPECT_EQ(seq_c.swa_block_tables[0][0], cached_l0);
            EXPECT_EQ(seq_c.swa_block_tables[1][0], cached_l1);

            cache.release_sequence(seq_c);
            cache.release_sequence(seq_b);
            cache.clear();
            EXPECT_EQ(swa_arena.live_blocks(), 0U);
            EXPECT_EQ(global_arena.live_blocks(), 0U);
        }
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, RedControlSpeculativeSwaRingAntiOverwriteInvariant) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1EU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        // Red control: ring capacity 1032 < swa_window_size(1024) + nt(8) + swa_block_tokens(8)
        // == 1040 MUST be rejected deterministically with WARP_ERR_INVALID_ARG!
        PrefixCacheConfig tight_cfg{};
        tight_cfg.swa_layers = 1;
        tight_cfg.global_layers = 1;
        tight_cfg.swa_window_size = 1024;
        tight_cfg.swa_block_tokens = 8;
        tight_cfg.global_block_tokens = 64;
        tight_cfg.swa_ring_capacity_tokens = 1032;
        tight_cfg.enabled = true;

        PrefixCache tight_cache(tight_cfg, &swa_arena, &global_arena);
        EXPECT_TRUE(tight_cache.supports_speculative_nt(1));
        EXPECT_FALSE(tight_cache.supports_speculative_nt(2));
        EXPECT_FALSE(tight_cache.supports_speculative_nt(8));

        SequenceKvState seq{};
        SpeculativeKvSnapshot snap{};
        EXPECT_EQ(tight_cache.allocate_speculative_range(seq, 0, 8, snap), WARP_ERR_INVALID_ARG);
        EXPECT_FALSE(snap.active);
        EXPECT_EQ(tight_cache.allocate_speculative_range(seq, 1024, 8, snap), WARP_ERR_INVALID_ARG);
        EXPECT_FALSE(snap.active);
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);

        // Invalid rollback bounds also rejected cleanly.
        EXPECT_EQ(tight_cache.rollback_range(seq, snap, 1), WARP_ERR_INVALID_ARG);

        // Safe ring at exact minimum (1040 == 1024 + 8 + 8) accepts nt == 8 cleanly.
        PrefixCacheConfig min_safe_cfg = tight_cfg;
        min_safe_cfg.swa_ring_capacity_tokens = 1040;
        PrefixCache safe_cache(min_safe_cfg, &swa_arena, &global_arena);
        EXPECT_TRUE(safe_cache.supports_speculative_nt(8));
        ASSERT_EQ(safe_cache.allocate_speculative_range(seq, 1024, 8, snap), WARP_OK);
        EXPECT_TRUE(snap.active);
        EXPECT_EQ(safe_cache.rollback_range(seq, snap, 1023), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(safe_cache.rollback_range(seq, snap, 1033), WARP_ERR_INVALID_ARG);
        ASSERT_EQ(safe_cache.rollback_range(seq, snap, 1024), WARP_OK);
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);

        safe_cache.release_sequence(seq);
        safe_cache.clear();
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, MultimodalContentHashPreventsCrossImageCollisionAndHitsIdenticalImage) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1FU)), WARP_OK);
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
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;
        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Bit-identical compatibility: empty media_spans or non-overlapping spans produce the
        // exact same super-block hash as the legacy 2-argument overload.
        const std::vector<int32_t> block0 = make_token_seq(64, 500);
        const PrefixHash seed{.lo = 0x243F6A8885A308D3ULL, .hi = 0x13198A2E03707344ULL};
        const PrefixHash legacy_h = hash_prefix_super_block(seed, block0);
        EXPECT_EQ(hash_prefix_super_block(seed, block0, 0, {}), legacy_h);
        const std::array<MediaSpanDesc, 1U> later_span = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 128,
            .token_count = 280,
            .content_hash_lo = 0xAAAABBBBCCCCDDDDULL,
            .content_hash_hi = 0x1111222233334444ULL,
        }};
        EXPECT_EQ(hash_prefix_super_block(seed, block0, 0, later_span), legacy_h);

        // Case 1: Identical token sequence [255999, 258880 * 280, 258882, ...] starting at pos 0
        // (span [1, 281) overlaps super-block 0 [0, 64)).
        std::vector<int32_t> img_prompt(384, 777);
        img_prompt[0] = 255999;
        for (size_t i = 1U; i <= 280U; ++i) {
            img_prompt[i] = 258880;
        }
        img_prompt[281] = 258882;

        const std::array<MediaSpanDesc, 1U> image_a = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 1,
            .token_count = 280,
            .content_hash_lo = 0x1122334455667788ULL,
            .content_hash_hi = 0x99AABBCCDDEEFF00ULL,
        }};
        std::array<MediaSpanDesc, 1U> image_b = image_a;
        image_b[0].content_hash_lo ^= 1ULL;
        std::array<MediaSpanDesc, 1U> image_c = image_a;
        image_c[0].content_hash_hi ^= 1ULL;

        SequenceKvState seq_a{};
        ASSERT_EQ(cache.lookup_and_pin(img_prompt, seq_a, image_a), 0);
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 384), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, img_prompt, 384, image_a), WARP_OK);
        const std::vector<uint32_t> expected_global(seq_a.global_block_tables[0].begin(),
                                                    seq_a.global_block_tables[0].begin() + 5);
        cache.release_sequence(seq_a);

        // Negative collision red control: distinct image hashes with IDENTICAL tokens MUST miss!
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(img_prompt, seq_b, image_b), 0);
        cache.release_sequence(seq_b);

        SequenceKvState seq_c{};
        EXPECT_EQ(cache.lookup_and_pin(img_prompt, seq_c, image_c), 0);
        cache.release_sequence(seq_c);

        // Negative domain-separation check: text-only prompt with literal placeholder tokens MUST
        // miss cached image blocks!
        SequenceKvState seq_text{};
        EXPECT_EQ(cache.lookup_and_pin(img_prompt, seq_text), 0);
        cache.release_sequence(seq_text);

        // Positive hit: identical image hash + identical tokens hits 320 (aligned <= 383, >= 281).
        SequenceKvState seq_hit{};
        EXPECT_EQ(cache.lookup_and_pin(img_prompt, seq_hit, image_a), 320);
        EXPECT_EQ(seq_hit.global_block_tables[0], expected_global);
        for (uint32_t id : seq_hit.global_block_tables[0]) {
            EXPECT_EQ(global_arena.ref_count(id), 2U);
        }
        cache.release_sequence(seq_hit);

        // Case 2: Shared text prefix [0..100) before image [101..381) (total 512 tokens).
        // Distinct image MUST hit ONLY text-only super-block [0..64) and miss [64..128)+!
        cache.clear();
        std::vector<int32_t> prefixed = make_token_seq(512, 1000);
        prefixed[100] = 255999;
        for (size_t i = 101U; i < 381U; ++i) {
            prefixed[i] = 258880;
        }
        prefixed[381] = 258882;
        const std::array<MediaSpanDesc, 1U> pref_img_a = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 101,
            .token_count = 280,
            .content_hash_lo = 0xDEADBEEFCAFEBABEULL,
            .content_hash_hi = 0x0123456789ABCDEFULL,
        }};
        std::array<MediaSpanDesc, 1U> pref_img_b = pref_img_a;
        pref_img_b[0].content_hash_lo ^= 0x80ULL;

        SequenceKvState p_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(p_a, 0, 512), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(p_a, prefixed, 512, pref_img_a), WARP_OK);
        cache.release_sequence(p_a);

        SequenceKvState p_b{};
        EXPECT_EQ(cache.lookup_and_pin(prefixed, p_b, pref_img_b), 64);
        cache.release_sequence(p_b);

        SequenceKvState p_same{};
        EXPECT_EQ(cache.lookup_and_pin(prefixed, p_same, pref_img_a), 448);
        cache.release_sequence(p_same);

        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, MultimodalPartialHitClampsCleanlyToSpanStartAligned64) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1EU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 24U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;
        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // Case 1: Span [100, 380) published inside a 512-token prompt. A 381-token query has
        // raw max_super = (381 - 1) / 64 = 5 (320 tokens), which lands strictly inside [100, 380)
        // and MUST clamp down to floor(100 / 64) * 64 == 64.
        const std::vector<int32_t> prompt_512 = make_token_seq(512, 2000);
        const std::array<MediaSpanDesc, 1U> span_100 = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 100,
            .token_count = 280,
            .content_hash_lo = 0xAA01ULL,
            .content_hash_hi = 0xBB02ULL,
        }};
        SequenceKvState seq_a{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
        // Mid-span publish_upto=256 also clamps to 64 (never publishes incomplete span).
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_512, 256, span_100), WARP_OK);
        EXPECT_EQ(cache.stats().global_cached_groups, 1U);
        // Full publish at 512 (>= 380) publishes all 8 super-blocks.
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt_512, 512, span_100), WARP_OK);
        EXPECT_EQ(cache.stats().global_cached_groups, 8U);
        cache.release_sequence(seq_a);

        const std::vector<int32_t> query_381(prompt_512.begin(), prompt_512.begin() + 381);
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(query_381, seq_b, span_100), 64);
        ASSERT_EQ(seq_b.global_block_tables[0].size(), 1U);
        cache.release_sequence(seq_b);

        // Case 2: Span [10, 290) starting inside super-block 0 clamps mid-span hit down to 0.
        cache.clear();
        const std::vector<int32_t> prompt_384 = make_token_seq(384, 3000);
        const std::array<MediaSpanDesc, 1U> span_10 = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 10,
            .token_count = 280,
            .content_hash_lo = 0xCC03ULL,
            .content_hash_hi = 0xDD04ULL,
        }};
        SequenceKvState seq_c{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_c, 0, 384), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_c, prompt_384, 384, span_10), WARP_OK);
        cache.release_sequence(seq_c);

        const std::vector<int32_t> query_291(prompt_384.begin(), prompt_384.begin() + 291);
        SequenceKvState seq_d{};
        EXPECT_EQ(cache.lookup_and_pin(query_291, seq_d, span_10), 0);
        cache.release_sequence(seq_d);

        // Case 3: Span [128, 408) aligned on 64-token boundary clamps 384 cleanly to 128.
        cache.clear();
        const std::vector<int32_t> prompt_aligned = make_token_seq(512, 4000);
        const std::array<MediaSpanDesc, 1U> span_128 = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 128,
            .token_count = 280,
            .content_hash_lo = 0xEE05ULL,
            .content_hash_hi = 0xFF06ULL,
        }};
        SequenceKvState seq_e{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_e, 0, 512), WARP_OK);
        ASSERT_EQ(cache.publish_prefix_blocks(seq_e, prompt_aligned, 512, span_128), WARP_OK);
        cache.release_sequence(seq_e);

        const std::vector<int32_t> query_409(prompt_aligned.begin(), prompt_aligned.begin() + 409);
        SequenceKvState seq_f{};
        EXPECT_EQ(cache.lookup_and_pin(query_409, seq_f, span_128), 128);
        cache.release_sequence(seq_f);

        // Case 4: Span clamping interacts safely with SWA live-window eviction (never pins a
        // clamped boundary whose trailing SWA window was evicted).
        cache.clear();
        const std::vector<int32_t> prompt_2048 = make_token_seq(2048, 8000);
        const std::array<MediaSpanDesc, 1U> span_1200 = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 1200,
            .token_count = 280,
            .content_hash_lo = 0x1234ULL,
            .content_hash_hi = 0x5678ULL,
        }};
        SequenceKvState seq_long{};
        for (int pos = 0; pos < 2048; pos += 512) {
            ASSERT_EQ(cache.allocate_blocks_for_range(seq_long, pos, 512), WARP_OK);
        }
        // Only trailing SWA window [1024..2048) is resident in SWA cache.
        ASSERT_EQ(cache.publish_prefix_blocks(seq_long, prompt_2048, 2048, span_1200), WARP_OK);
        cache.release_sequence(seq_long);

        // Query 1481 tokens: raw match 1472 falls inside [1200, 1480) -> clamps to 1152, whose
        // SWA window needs [129..1152) (not resident) -> MUST back off safely to 0!
        const std::vector<int32_t> query_1481(prompt_2048.begin(), prompt_2048.begin() + 1481);
        SequenceKvState seq_clamped_swa{};
        EXPECT_EQ(cache.lookup_and_pin(query_1481, seq_clamped_swa, span_1200), 0);
        cache.release_sequence(seq_clamped_swa);

        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, CausalAudio750TokenContentHashNonCollisionReuseAndPartialClamping) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa_arena = make_arena_or_fail(*res, quiescer, 32U);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 16U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 1;
        cfg.global_layers = 1;
        cfg.swa_window_size = 1024;
        cfg.swa_block_tokens = 8;
        cfg.global_block_tokens = 64;
        cfg.swa_ring_capacity_tokens = 1536;
        cfg.enabled = true;
        PrefixCache cache(cfg, &swa_arena, &global_arena);

        // 960-token prompt with a 750-token (30 s) causal audio span [100, 850) crossing 12
        // super-blocks of 64 tokens ([64, 128) .. [832, 896)).
        std::vector<int32_t> prompt(960U, 500);
        for (size_t i = 0U; i < 99U; ++i) {
            prompt[i] = static_cast<int32_t>(1000U + i);
        }
        prompt[99] = 256000; // <|audio>
        for (size_t i = 100U; i < 850U; ++i) {
            prompt[i] = 258881; // <|audio|>
        }
        prompt[850] = 258883; // <audio|>

        const std::array<MediaSpanDesc, 1U> clip_a = {MediaSpanDesc{
            .kind = WARP_MEDIA_AUDIO_PCM16K,
            .token_offset = 100,
            .token_count = 750,
            .dim0 = 480000U,
            .dim1 = 1U,
            .dim2 = 4U,
            .content_hash_lo = 0x1020304050607080ULL,
            .content_hash_hi = 0x90A0B0C0D0E0F001ULL,
        }};
        std::array<MediaSpanDesc, 1U> clip_b = clip_a;
        clip_b[0].content_hash_lo ^= 1ULL;
        std::array<MediaSpanDesc, 1U> clip_c = clip_a;
        clip_c[0].content_hash_hi ^= 1ULL;
        std::array<MediaSpanDesc, 1U> wrong_kind = clip_a;
        wrong_kind[0].kind = WARP_MEDIA_IMAGE_RGB8;

        SequenceKvState seq_a{};
        ASSERT_EQ(cache.lookup_and_pin(prompt, seq_a, clip_a), 0);
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 512), WARP_OK);
        // Chunk 1 publish (512 tokens, mid-clip) MUST clamp down to 64 (1 super-block).
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt, 512, clip_a), WARP_OK);
        EXPECT_EQ(cache.stats().global_cached_groups, 1U);

        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 512, 448), WARP_OK);
        // Chunk 2 publish (960 tokens, past clip end 850) publishes all 15 super-blocks.
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt, 960, clip_a), WARP_OK);
        EXPECT_EQ(cache.stats().global_cached_groups, 15U);
        cache.release_sequence(seq_a);

        // Distinct audio clips with identical placeholder token IDs MUST NOT collide past [0, 64)!
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_b, clip_b), 64);
        cache.release_sequence(seq_b);

        SequenceKvState seq_c{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_c, clip_c), 64);
        cache.release_sequence(seq_c);

        // Modality domain separation: same hash with IMAGE kind MUST NOT hit AUDIO blocks!
        SequenceKvState seq_kind{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_kind, wrong_kind), 64);
        cache.release_sequence(seq_kind);

        // Turn 2 with identical 750-token clip + follow-up text hits full cached prefix (960)!
        std::vector<int32_t> turn2 = prompt;
        turn2.resize(1024U, 999);
        SequenceKvState seq_t2{};
        EXPECT_EQ(cache.lookup_and_pin(turn2, seq_t2, clip_a), 960);
        cache.release_sequence(seq_t2);

        // Partial mid-clip query (851 tokens -> raw max_super = 13 -> 832 inside [100, 850))
        // MUST clamp cleanly down to floor(100 / 64) * 64 == 64 (no mid-clip split!).
        const std::vector<int32_t> mid_query(prompt.begin(), prompt.begin() + 851);
        SequenceKvState seq_mid{};
        EXPECT_EQ(cache.lookup_and_pin(mid_query, seq_mid, clip_a), 64);
        cache.release_sequence(seq_mid);

        cache.clear();
        EXPECT_EQ(swa_arena.live_blocks(), 0U);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, ZeroSwaNullableArenaAndDynamicGlobalBlockTokensReconfigure) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x22U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 0;
        cfg.global_layers = 2;
        cfg.swa_window_size = 0;
        cfg.swa_block_tokens = 0;
        cfg.global_block_tokens = 56;
        cfg.swa_ring_capacity_tokens = 0;
        cfg.enabled = true;

        PrefixCache cache(cfg, nullptr, &global_arena);
        EXPECT_EQ(cache.swa_arena(), nullptr);
        EXPECT_EQ(cache.global_arena(), &global_arena);
        EXPECT_EQ(cache.align_tokens(), 56);
        EXPECT_EQ(cache.swa_ring_blocks(), 0);
        EXPECT_EQ(cache.geometry().swa_blocks_per_super, 0);
        EXPECT_EQ(cache.geometry().global_blocks_per_super, 1);
        EXPECT_TRUE(cache.supports_speculative_nt(8));
        EXPECT_FALSE(cache.evict_one_swa());
        EXPECT_EQ(cache.reclaimable_unpinned_swa_blocks(), 0U);

        const std::vector<int32_t> prompt = make_token_seq(200, 5000);
        SequenceKvState seq_a{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_a), 0);
        EXPECT_FALSE(seq_a.matched_prefix_hash.has_value());
        ASSERT_EQ(cache.allocate_blocks_for_range(seq_a, 0, 168), WARP_OK);

        PublishedPrefixInfo pub{};
        ASSERT_EQ(cache.publish_prefix_blocks(seq_a, prompt, 168, {}, &pub), WARP_OK);
        EXPECT_TRUE(pub.valid);
        EXPECT_EQ(pub.published_tokens, 168);
        EXPECT_EQ(cache.stats().global_cached_groups, 3U);
        EXPECT_EQ(cache.stats().swa_cached_groups, 0U);
        cache.release_sequence(seq_a);

        // Warm lookup hits all 168 aligned tokens and records matched_prefix_hash.
        SequenceKvState seq_b{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_b), 168);
        ASSERT_TRUE(seq_b.matched_prefix_hash.has_value());
        EXPECT_EQ(*seq_b.matched_prefix_hash, pub.hash);

        // Speculative allocate + partial rollback works cleanly with swa_arena == nullptr.
        SpeculativeKvSnapshot snap{};
        ASSERT_EQ(cache.allocate_speculative_range(seq_b, 168, 4, snap), WARP_OK);
        ASSERT_EQ(cache.rollback_range(seq_b, snap, 170), WARP_OK);
        cache.release_sequence(seq_b);
        EXPECT_FALSE(seq_b.matched_prefix_hash.has_value());

        EXPECT_TRUE(cache.evict_one_global());
        EXPECT_EQ(cache.evict_until_pages_at_most(0U, 0U), 1U);
        EXPECT_EQ(cache.evict_unpinned_pages(1U), 0U);
        cache.clear();
        EXPECT_EQ(global_arena.live_blocks(), 0U);

        // Dynamic KV codec reconfigure (e.g., 56 -> 96 tokens per global block) succeeds.
        PrefixCacheConfig reconf = cfg;
        reconf.global_block_tokens = 96;
        ASSERT_EQ(cache.reconfigure(reconf), WARP_OK);
        EXPECT_EQ(cache.align_tokens(), 96);

        // Red control: requesting swa_layers > 0 when swa_arena == nullptr MUST fail cleanly.
        PrefixCacheConfig bad_reconf = reconf;
        bad_reconf.swa_layers = 1;
        bad_reconf.swa_block_tokens = 8;
        EXPECT_EQ(cache.reconfigure(bad_reconf), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(cache.config().swa_layers, 0);
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, CausalVisionAllowsMidSpanPublishAndAspectRatioSeparatesHashes) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x23U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        // 1) Aspect-ratio (dim0, dim1) hash separation on identical tokens & content hashes.
        const std::vector<int32_t> img_prompt = make_token_seq(192, 7000);
        const std::array<MediaSpanDesc, 1U> square_span = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 16,
            .token_count = 64,
            .dim0 = 256U,
            .dim1 = 256U,
            .dim2 = 3U,
            .content_hash_lo = 0x1122334455667788ULL,
            .content_hash_hi = 0x8877665544332211ULL,
        }};
        std::array<MediaSpanDesc, 1U> wide_span = square_span;
        wide_span[0].dim0 = 128U;
        wide_span[0].dim1 = 512U;

        const PrefixHash h_square = hash_prefix_super_block(
            PrefixHash{}, std::span<const int32_t>(img_prompt.data(), 64U), 0, square_span);
        const PrefixHash h_wide = hash_prefix_super_block(
            PrefixHash{}, std::span<const int32_t>(img_prompt.data(), 64U), 0, wide_span);
        EXPECT_NE(h_square, h_wide);

        PrefixCacheConfig causal_cfg{};
        causal_cfg.swa_layers = 0;
        causal_cfg.global_layers = 1;
        causal_cfg.global_block_tokens = 64;
        causal_cfg.enabled = true;
        causal_cfg.vision_is_causal = true;

        PrefixCache causal_cache(causal_cfg, nullptr, &global_arena);
        SequenceKvState seq_sq{};
        ASSERT_EQ(causal_cache.allocate_blocks_for_range(seq_sq, 0, 128), WARP_OK);
        ASSERT_EQ(causal_cache.publish_prefix_blocks(seq_sq, img_prompt, 128, square_span),
                  WARP_OK);
        causal_cache.release_sequence(seq_sq);

        // Same prompt & same content hash but different (dim0, dim1) MUST NOT hit!
        SequenceKvState seq_wide{};
        EXPECT_EQ(causal_cache.lookup_and_pin(img_prompt, seq_wide, wide_span), 0);
        causal_cache.release_sequence(seq_wide);

        // Original (dim0, dim1) hits cleanly.
        SequenceKvState seq_sq_hit{};
        EXPECT_EQ(causal_cache.lookup_and_pin(img_prompt, seq_sq_hit, square_span), 128);
        causal_cache.release_sequence(seq_sq_hit);
        causal_cache.clear();

        // 2) vision_is_causal = true publishes & hits strictly inside an image span without
        //    clamping back to span.token_offset.
        const std::vector<int32_t> long_prompt = make_token_seq(512, 9000);
        const std::array<MediaSpanDesc, 1U> big_img = {MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 32,
            .token_count = 384,
            .dim0 = 512U,
            .dim1 = 768U,
            .dim2 = 3U,
            .content_hash_lo = 0xAABBCCDDULL,
            .content_hash_hi = 0xEEFF0011ULL,
        }};

        SequenceKvState seq_c{};
        ASSERT_EQ(causal_cache.allocate_blocks_for_range(seq_c, 0, 256), WARP_OK);
        PublishedPrefixInfo mid_pub{};
        ASSERT_EQ(causal_cache.publish_prefix_blocks(seq_c, long_prompt, 256, big_img, &mid_pub),
                  WARP_OK);
        EXPECT_TRUE(mid_pub.valid);
        EXPECT_EQ(mid_pub.published_tokens, 256);
        EXPECT_EQ(causal_cache.stats().global_cached_groups, 4U);
        causal_cache.release_sequence(seq_c);

        const std::vector<int32_t> mid_query(long_prompt.begin(), long_prompt.begin() + 300);
        SequenceKvState seq_c_hit{};
        EXPECT_EQ(causal_cache.lookup_and_pin(mid_query, seq_c_hit, big_img), 256);
        causal_cache.release_sequence(seq_c_hit);
        causal_cache.clear();

        // Red control: vision_is_causal = false MUST still clamp mid-image publish & lookup to 0.
        PrefixCacheConfig bidir_cfg = causal_cfg;
        bidir_cfg.vision_is_causal = false;
        PrefixCache bidir_cache(bidir_cfg, nullptr, &global_arena);

        SequenceKvState seq_b{};
        ASSERT_EQ(bidir_cache.allocate_blocks_for_range(seq_b, 0, 256), WARP_OK);
        PublishedPrefixInfo bidir_mid_pub{};
        ASSERT_EQ(
            bidir_cache.publish_prefix_blocks(seq_b, long_prompt, 256, big_img, &bidir_mid_pub),
            WARP_OK);
        EXPECT_FALSE(bidir_mid_pub.valid);
        EXPECT_EQ(bidir_cache.stats().global_cached_groups, 0U);
        ASSERT_EQ(bidir_cache.allocate_blocks_for_range(seq_b, 256, 256), WARP_OK);
        ASSERT_EQ(bidir_cache.publish_prefix_blocks(seq_b, long_prompt, 512, big_img), WARP_OK);
        bidir_cache.release_sequence(seq_b);

        SequenceKvState seq_b_hit{};
        EXPECT_EQ(bidir_cache.lookup_and_pin(mid_query, seq_b_hit, big_img), 0);
        bidir_cache.release_sequence(seq_b_hit);
        bidir_cache.clear();
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(PrefixCacheTest, RecurrentSnapshotIntersectionAndEvictionCallbacks) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x24U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena global_arena = make_arena_or_fail(*res, quiescer, 8U);

        std::unordered_set<PrefixHash, PrefixHashHasher> live_snapshots;
        std::vector<PrefixHash> evicted_hashes;

        PrefixCacheConfig cfg{};
        cfg.swa_layers = 0;
        cfg.global_layers = 1;
        cfg.global_block_tokens = 64;
        cfg.enabled = true;
        cfg.require_recurrent_snapshot = true;
        cfg.snapshot_ops.has_snapshot = [&](PrefixHash h) { return live_snapshots.contains(h); };
        cfg.snapshot_ops.on_evicted = [&](PrefixHash h) {
            evicted_hashes.push_back(h);
            live_snapshots.erase(h);
        };

        PrefixCache cache(cfg, nullptr, &global_arena);

        const std::vector<int32_t> prompt = make_token_seq(300, 12000);
        SequenceKvState seq{};
        ASSERT_EQ(cache.allocate_blocks_for_range(seq, 0, 256), WARP_OK);

        std::array<PrefixHash, 4U> super_hashes{};
        for (int i = 0; i < 4; ++i) {
            const int upto = (i + 1) * 64;
            PublishedPrefixInfo pub{};
            ASSERT_EQ(cache.publish_prefix_blocks(seq, prompt, upto, {}, &pub), WARP_OK);
            ASSERT_TRUE(pub.valid);
            EXPECT_EQ(pub.published_tokens, upto);
            super_hashes[static_cast<size_t>(i)] = pub.hash;
        }
        cache.release_sequence(seq);
        EXPECT_EQ(cache.stats().global_cached_groups, 4U);

        // Only snapshots for 64 and 128 tokens are resident -> MUST back off from 256 to 128!
        live_snapshots.insert(super_hashes[0]);
        live_snapshots.insert(super_hashes[1]);
        SequenceKvState seq_partial{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_partial), 128);
        ASSERT_TRUE(seq_partial.matched_prefix_hash.has_value());
        EXPECT_EQ(*seq_partial.matched_prefix_hash, super_hashes[1]);
        cache.release_sequence(seq_partial);

        // Red control: if ALL recurrent snapshots are missing, KV blocks MUST NOT produce a hit.
        live_snapshots.clear();
        SequenceKvState seq_none{};
        EXPECT_EQ(cache.lookup_and_pin(prompt, seq_none), 0);
        EXPECT_FALSE(seq_none.matched_prefix_hash.has_value());
        cache.release_sequence(seq_none);

        // Eviction callbacks fire deterministically on evict_one_global() and clear().
        for (const PrefixHash& h : super_hashes) {
            live_snapshots.insert(h);
        }
        ASSERT_TRUE(cache.evict_one_global());
        EXPECT_EQ(evicted_hashes.size(), 1U);
        EXPECT_EQ(live_snapshots.size(), 3U);

        cache.clear();
        EXPECT_EQ(evicted_hashes.size(), 4U);
        EXPECT_TRUE(live_snapshots.empty());
        EXPECT_EQ(global_arena.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp::scheduler
