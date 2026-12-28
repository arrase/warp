#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

AttnLayerConfig make_gemma4_swa_cfg(KvStorageLayout layout = KvStorageLayout::UnifiedKV,
                                    int ring_capacity_tokens = 1536, int max_chunk_tokens = 512) {
    return AttnLayerConfig{
        .n_head = 16,
        .n_kv = 8,
        .head_dim = 256,
        .window_size = 1024,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = layout,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = ring_capacity_tokens,
        .max_chunk_tokens = max_chunk_tokens,
    };
}

AttnLayerConfig make_gemma4_global_cfg(int n_kv, uint32_t sub_block_bytes) {
    return AttnLayerConfig{
        .n_head = 16,
        .n_kv = n_kv,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = sub_block_bytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
}

double brute_force_active_flops(int n_head, int head_dim, int q_len, int q_offset, int kv_len,
                                int window_size) {
    int64_t pairs = 0LL;
    for (int i = 0; i < q_len; ++i) {
        const int64_t p = static_cast<int64_t>(q_offset) + static_cast<int64_t>(i);
        const int64_t k_lo =
            (window_size > 0) ? std::max<int64_t>(0LL, p - static_cast<int64_t>(window_size) + 1LL)
                              : 0LL;
        const int64_t k_hi = std::min<int64_t>(p, static_cast<int64_t>(kv_len) - 1LL);
        if (k_hi >= k_lo) {
            pairs += (k_hi - k_lo + 1LL);
        }
    }
    return 4.0 * static_cast<double>(n_head) * static_cast<double>(head_dim) *
           static_cast<double>(pairs);
}

TEST(AttnCoreTest, SupportedPhase06HeadDims) {
    for (const int hd : {64, 128, 256, 512}) {
        EXPECT_TRUE(is_supported_phase06_head_dim(hd)) << "hd=" << hd;
    }
    for (const int hd : {-64, 0, 16, 32, 72, 80, 96, 192, 384, 1024}) {
        EXPECT_FALSE(is_supported_phase06_head_dim(hd)) << "hd=" << hd;
    }

    // Pure geometry math stays clean for non-power-of-2 multiples of 16 (e.g., HD=80).
    const AttnLayerConfig hd80_cfg{
        .n_head = 8,
        .n_kv = 4,
        .head_dim = 80,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = KvStorageLayout::SplitKV,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    EXPECT_EQ(validate_attn_layer_config(hd80_cfg), WARP_OK);
    KvBlockGeometry geom{};
    ASSERT_EQ(compute_kv_block_geometry(hd80_cfg, geom), WARP_OK);
    EXPECT_EQ(geom.bytes_per_token_kv, 640U);
    EXPECT_EQ(geom.bytes_per_token_total, 1280U);
    EXPECT_EQ(geom.block_tokens, 102);
    EXPECT_EQ(geom.block_ids_per_logical_block, 2);
}

TEST(AttnCoreTest, ValidateLayerConfigMatrixAndRejections) {
    const AttnLayerConfig base_swa = make_gemma4_swa_cfg();
    EXPECT_EQ(validate_attn_layer_config(base_swa), WARP_OK);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_global_cfg(1, kKvSubBlock16KiB)), WARP_OK);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_global_cfg(2, kKvSubBlock32KiB)), WARP_OK);

    // Invalid head_dim.
    for (const int bad_hd : {-16, 0, 15, 72, 100, 255}) {
        AttnLayerConfig cfg = base_swa;
        cfg.head_dim = bad_hd;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG) << "hd=" << bad_hd;
    }

    // Invalid n_head / n_kv / G > 16.
    {
        AttnLayerConfig cfg = base_swa;
        cfg.n_head = 0;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = base_swa;
        cfg.n_kv = 0;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = base_swa;
        cfg.n_kv = 3;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
        cfg.n_head = kAttnMaxGroupSize + 1;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
        cfg.n_head = 32;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }

    // Invalid attn_scale.
    for (const float bad_scale :
         {0.0F, -1.0F, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        AttnLayerConfig cfg = base_swa;
        cfg.attn_scale = bad_scale;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }

    // Invalid sub_block_bytes (including 128 KiB rejection).
    for (const uint32_t bad_sb : {0U, 8U * 1024U, 48U * 1024U, 128U * 1024U, 256U * 1024U}) {
        AttnLayerConfig cfg = base_swa;
        cfg.sub_block_bytes = bad_sb;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG) << "sb=" << bad_sb;
    }

    // k_eq_v <-> kv_layout mismatches and unknown enum value.
    {
        AttnLayerConfig cfg = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
        cfg.kv_layout = KvStorageLayout::UnifiedKV;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
        cfg.kv_layout = KvStorageLayout::SplitKV;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = base_swa;
        cfg.kv_layout = KvStorageLayout::VOnly;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = base_swa;
        cfg.kv_layout = static_cast<KvStorageLayout>(99U);
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }

    // Sub-block too small to hold even 1 token (16 KV * 512 HD * 2 B = 16 KiB > 8 KiB half-block).
    {
        const AttnLayerConfig too_small{
            .n_head = 16,
            .n_kv = 16,
            .head_dim = 512,
            .window_size = 0,
            .attn_scale = 1.0F,
            .k_eq_v = false,
            .kv_layout = KvStorageLayout::UnifiedKV,
            .sub_block_bytes = kKvSubBlock16KiB,
            .ring_capacity_tokens = 0,
            .max_chunk_tokens = 1,
        };
        EXPECT_EQ(validate_attn_layer_config(too_small), WARP_ERR_INVALID_ARG);
    }

    // SWA ring-overwrite invariant: ring_capacity_tokens >= W - 1 + max_chunk_tokens and aligned to
    // block_tokens.
    for (const int bad_ring : {-8, 1024, 1528, 1534, 1535, 1540}) {
        AttnLayerConfig cfg = make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, bad_ring, 512);
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG) << "ring=" << bad_ring;
    }
    EXPECT_EQ(
        validate_attn_layer_config(make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1536, 512)),
        WARP_OK);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_swa_cfg(KvStorageLayout::SplitKV, 1536, 512)),
              WARP_OK);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1024, 1)),
              WARP_OK);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1016, 1)),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_attn_layer_config(make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 0, 512)),
              WARP_OK);

    // Negative window_size, non-positive max_chunk_tokens, and ring_capacity_tokens on global
    // layer.
    {
        AttnLayerConfig cfg = base_swa;
        cfg.window_size = -1;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = base_swa;
        cfg.max_chunk_tokens = 0;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig cfg = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
        cfg.ring_capacity_tokens = 1024;
        EXPECT_EQ(validate_attn_layer_config(cfg), WARP_ERR_INVALID_ARG);
    }

    // Invalid config clears output structs cleanly.
    KvBlockGeometry geom{.bytes_per_token_kv = 123U, .block_tokens = 7};
    AttnLayerConfig bad = base_swa;
    bad.head_dim = 0;
    EXPECT_EQ(compute_kv_block_geometry(bad, geom), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geom.bytes_per_token_kv, 0U);
    EXPECT_EQ(geom.block_tokens, 0);
}

TEST(AttnCoreTest, KvBlockGeometryGemma4Layouts) {
    // Gate A locked defaults (RTX 5060 Ti sm_120).
    EXPECT_EQ(kDefaultSwaKvLayout, KvStorageLayout::UnifiedKV);
    EXPECT_EQ(kDefaultSwaSubBlockBytes, kKvSubBlock64KiB);
    EXPECT_EQ(kDefaultGlobalKvLayout, KvStorageLayout::VOnly);
    EXPECT_EQ(kDefaultGlobalSubBlockBytes, kKvSubBlock64KiB);
    {
        const AttnLayerConfig default_cfg{};
        EXPECT_EQ(default_cfg.kv_layout, kDefaultSwaKvLayout);
        EXPECT_EQ(default_cfg.sub_block_bytes, kDefaultSwaSubBlockBytes);
    }

    // 12b SWA UnifiedKV @ 64 KiB -> 8 tok/blk, 32 KiB K + 32 KiB V.
    {
        KvBlockGeometry geom{};
        ASSERT_EQ(compute_kv_block_geometry(make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV), geom),
                  WARP_OK);
        EXPECT_EQ(geom.bytes_per_token_kv, 4096U);
        EXPECT_EQ(geom.bytes_per_token_total, 8192U);
        EXPECT_EQ(geom.block_tokens, 8);
        EXPECT_EQ(geom.block_ids_per_logical_block, 1);
        EXPECT_EQ(geom.k_plane_bytes, 32768U);
        EXPECT_EQ(geom.v_plane_offset_bytes, 32768U);
    }

    // 12b SWA SplitKV @ 64 KiB -> 16 tok/blk, 2 sub-block IDs per logical block.
    {
        KvBlockGeometry geom{};
        ASSERT_EQ(compute_kv_block_geometry(make_gemma4_swa_cfg(KvStorageLayout::SplitKV), geom),
                  WARP_OK);
        EXPECT_EQ(geom.bytes_per_token_kv, 4096U);
        EXPECT_EQ(geom.bytes_per_token_total, 8192U);
        EXPECT_EQ(geom.block_tokens, 16);
        EXPECT_EQ(geom.block_ids_per_logical_block, 2);
        EXPECT_EQ(geom.k_plane_bytes, 65536U);
        EXPECT_EQ(geom.v_plane_offset_bytes, 0U);
    }

    // 12b Global VOnly @ 16/32/64 KiB -> 16/32/64 tok/blk.
    for (const auto& [sb, expected_toks] : std::array<std::pair<uint32_t, int>, 3>{
             std::pair{kKvSubBlock16KiB, 16}, std::pair{kKvSubBlock32KiB, 32},
             std::pair{kKvSubBlock64KiB, 64}}) {
        KvBlockGeometry geom{};
        ASSERT_EQ(compute_kv_block_geometry(make_gemma4_global_cfg(1, sb), geom), WARP_OK);
        EXPECT_EQ(geom.bytes_per_token_kv, 1024U);
        EXPECT_EQ(geom.bytes_per_token_total, 1024U);
        EXPECT_EQ(geom.block_tokens, expected_toks);
        EXPECT_EQ(geom.block_ids_per_logical_block, 1);
        EXPECT_EQ(geom.k_plane_bytes, 0U);
        EXPECT_EQ(geom.v_plane_offset_bytes, 0U);
    }

    // 26b Global VOnly @ 32/64 KiB -> 16/32 tok/blk.
    for (const auto& [sb, expected_toks] : std::array<std::pair<uint32_t, int>, 2>{
             std::pair{kKvSubBlock32KiB, 16}, std::pair{kKvSubBlock64KiB, 32}}) {
        KvBlockGeometry geom{};
        ASSERT_EQ(compute_kv_block_geometry(make_gemma4_global_cfg(2, sb), geom), WARP_OK);
        EXPECT_EQ(geom.bytes_per_token_kv, 2048U);
        EXPECT_EQ(geom.bytes_per_token_total, 2048U);
        EXPECT_EQ(geom.block_tokens, expected_toks);
        EXPECT_EQ(geom.block_ids_per_logical_block, 1);
        EXPECT_EQ(geom.k_plane_bytes, 0U);
        EXPECT_EQ(geom.v_plane_offset_bytes, 0U);
    }
}

TEST(AttnCoreTest, ResolveKvSlotWrapAroundAndZeroOverwriteDuringChunkedPrefill) {
    const AttnLayerConfig swa_unified = make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1536, 512);

    struct ExpectedSlot {
        int32_t pos;
        int32_t ring_pos;
        int32_t blk;
        int32_t tok;
        uint32_t k_off;
        uint32_t v_off;
    };
    constexpr std::array<ExpectedSlot, 7> kCases = {{
        {.pos = 0, .ring_pos = 0, .blk = 0, .tok = 0, .k_off = 0U, .v_off = 32768U},
        {.pos = 1023, .ring_pos = 1023, .blk = 127, .tok = 7, .k_off = 28672U, .v_off = 61440U},
        {.pos = 1024, .ring_pos = 1024, .blk = 128, .tok = 0, .k_off = 0U, .v_off = 32768U},
        {.pos = 1025, .ring_pos = 1025, .blk = 128, .tok = 1, .k_off = 4096U, .v_off = 36864U},
        {.pos = 1535, .ring_pos = 1535, .blk = 191, .tok = 7, .k_off = 28672U, .v_off = 61440U},
        {.pos = 1536, .ring_pos = 0, .blk = 0, .tok = 0, .k_off = 0U, .v_off = 32768U},
        {.pos = 4096, .ring_pos = 1024, .blk = 128, .tok = 0, .k_off = 0U, .v_off = 32768U},
    }};
    for (const auto& tc : kCases) {
        KvSlotLocation loc{};
        ASSERT_EQ(resolve_kv_slot(swa_unified, tc.pos, loc), WARP_OK) << "pos=" << tc.pos;
        EXPECT_EQ(loc.logical_pos, tc.pos);
        EXPECT_EQ(loc.ring_pos, tc.ring_pos);
        EXPECT_EQ(loc.logical_block_idx, tc.blk);
        EXPECT_EQ(loc.tok_in_block, tc.tok);
        EXPECT_EQ(loc.k_byte_offset, tc.k_off);
        EXPECT_EQ(loc.v_byte_offset, tc.v_off);
    }

    // Verify chunk [pos0, pos0 + 512) never collides with live keys [pos0 - 1023, pos0).
    for (const int32_t pos0 : {1024, 1536, 2048, 3584, 4096}) {
        std::set<int32_t> live_ring_slots;
        for (int32_t k = pos0 - 1023; k < pos0; ++k) {
            KvSlotLocation loc{};
            ASSERT_EQ(resolve_kv_slot(swa_unified, k, loc), WARP_OK);
            live_ring_slots.insert(loc.ring_pos);
        }
        for (int32_t q = pos0; q < pos0 + 512; ++q) {
            KvSlotLocation loc{};
            ASSERT_EQ(resolve_kv_slot(swa_unified, q, loc), WARP_OK);
            EXPECT_FALSE(live_ring_slots.contains(loc.ring_pos))
                << "overwrite collision at pos0=" << pos0 << " q=" << q;
        }
    }

    // SplitKV decode ring (ring = 1024, block_tokens = 16).
    const AttnLayerConfig swa_split = make_gemma4_swa_cfg(KvStorageLayout::SplitKV, 1024, 1);
    {
        KvSlotLocation loc{};
        ASSERT_EQ(resolve_kv_slot(swa_split, 1023, loc), WARP_OK);
        EXPECT_EQ(loc.ring_pos, 1023);
        EXPECT_EQ(loc.logical_block_idx, 63);
        EXPECT_EQ(loc.tok_in_block, 15);
        EXPECT_EQ(loc.k_byte_offset, 61440U);
        EXPECT_EQ(loc.v_byte_offset, 61440U);

        ASSERT_EQ(resolve_kv_slot(swa_split, 1024, loc), WARP_OK);
        EXPECT_EQ(loc.ring_pos, 0);
        EXPECT_EQ(loc.logical_block_idx, 0);
        EXPECT_EQ(loc.tok_in_block, 0);
        EXPECT_EQ(loc.k_byte_offset, 0U);
        EXPECT_EQ(loc.v_byte_offset, 0U);
    }

    // Global VOnly linear indexing (ring = 0, block_tokens = 16).
    const AttnLayerConfig global_12b = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
    {
        KvSlotLocation loc{};
        ASSERT_EQ(resolve_kv_slot(global_12b, 262143, loc), WARP_OK);
        EXPECT_EQ(loc.logical_pos, 262143);
        EXPECT_EQ(loc.ring_pos, 262143);
        EXPECT_EQ(loc.logical_block_idx, 16383);
        EXPECT_EQ(loc.tok_in_block, 15);
        EXPECT_EQ(loc.k_byte_offset, 0U);
        EXPECT_EQ(loc.v_byte_offset, 15U * 1024U);
    }

    // Negative position rejected and output cleared.
    {
        KvSlotLocation loc{.logical_pos = 99, .v_byte_offset = 4096U};
        EXPECT_EQ(resolve_kv_slot(swa_unified, -1, loc), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(loc.logical_pos, 0);
        EXPECT_EQ(loc.v_byte_offset, 0U);
    }
}

TEST(AttnCoreTest, ActiveKvLenAndSplitKvDeterminism) {
    EXPECT_EQ(compute_active_kv_len(0, 0), 0);
    EXPECT_EQ(compute_active_kv_len(-10, 1024), 0);
    EXPECT_EQ(compute_active_kv_len(512, 0), 512);
    EXPECT_EQ(compute_active_kv_len(512, 1024), 512);
    EXPECT_EQ(compute_active_kv_len(1024, 1024), 1024);
    EXPECT_EQ(compute_active_kv_len(32768, 1024), 1024);
    EXPECT_EQ(compute_active_kv_len(32768, 0), 32768);

    // Invalid args and short active_kv_len <= min_kv_per_split return 1.
    EXPECT_EQ(choose_attn_split_kv(0, 8, 36), 1);
    EXPECT_EQ(choose_attn_split_kv(1024, 0, 36), 1);
    EXPECT_EQ(choose_attn_split_kv(1024, 8, 0), 1);
    EXPECT_EQ(choose_attn_split_kv(1024, 8, 36, 0), 1);
    EXPECT_EQ(choose_attn_split_kv(256, 1, 36), 1);
    EXPECT_EQ(choose_attn_split_kv(255, 8, 36), 1);

    // Key RTX 5060 Ti (36 SMs) operating points.
    EXPECT_EQ(choose_attn_split_kv(1024, 8, 36), 4);
    const int global_12b_32k = choose_attn_split_kv(32768, 1, 36);
    EXPECT_GE(global_12b_32k, 36);
    EXPECT_LE(global_12b_32k, 72);
    EXPECT_EQ(choose_attn_split_kv(32768, 2, 36), 36);

    // High-SM GPU (170 SMs) caps cleanly at kAttnMaxSplitsCap (128).
    EXPECT_EQ(choose_attn_split_kv(131072, 1, 170), kAttnMaxSplitsCap);
    EXPECT_EQ(
        choose_attn_split_kv(std::numeric_limits<int>::max(), 1, std::numeric_limits<int>::max()),
        kAttnMaxSplitsCap);

    // Monotonicity with increasing active_kv_len.
    int prev = 1;
    for (const int kv : {1, 256, 512, 1024, 4096, 32768, 131072, 262144}) {
        const int cur = choose_attn_split_kv(kv, 1, 36);
        EXPECT_GE(cur, prev) << "kv=" << kv;
        EXPECT_LE(cur, kAttnMaxSplitsCap) << "kv=" << kv;
        prev = cur;
    }

    // Strict B / NT independence across total_rows.
    const int expected_splits = choose_attn_split_kv(32768, 1, 36);
    for (const int total_rows : {1, 2, 4, 8, 16, 64}) {
        const AttnSplitKvPlan plan = plan_attn_decode_scratch(total_rows, 16, 512, 32768, 1, 36);
        EXPECT_EQ(plan.num_splits, expected_splits) << "total_rows=" << total_rows;
    }
}

TEST(AttnCoreTest, DecodeScratchAlignmentAndOverflowGuards) {
    // num_splits == 1 requires 0 scratch bytes.
    {
        const AttnSplitKvPlan plan = plan_attn_decode_scratch(8, 16, 256, 256, 8, 36);
        EXPECT_EQ(plan.num_splits, 1);
        EXPECT_EQ(plan.partial_o_offset, 0U);
        EXPECT_EQ(plan.partial_lse_offset, 0U);
        EXPECT_EQ(plan.total_scratch_bytes, 0U);
        EXPECT_EQ(attn_decode_scratch_bytes(8, 16, 256, 256, 8, 36), 0U);
    }

    // SWA W=1024: 4 splits -> exact 256 B aligned slices.
    {
        const AttnSplitKvPlan plan = plan_attn_decode_scratch(1, 16, 256, 1024, 8, 36);
        EXPECT_EQ(plan.num_splits, 4);
        EXPECT_EQ(plan.partial_o_offset, 0U);
        EXPECT_EQ(plan.partial_lse_offset, 65536U);
        EXPECT_EQ(plan.total_scratch_bytes, 65792U);
        EXPECT_EQ(plan.partial_lse_offset % kAttnScratchAlignBytes, 0U);
        EXPECT_EQ(plan.total_scratch_bytes % kAttnScratchAlignBytes, 0U);
        EXPECT_EQ(attn_decode_scratch_bytes(1, 16, 256, 1024, 8, 36), plan.total_scratch_bytes);
    }

    // Irregular row count forces non-trivial 256 B padding on partial_lse.
    {
        const AttnSplitKvPlan plan = plan_attn_decode_scratch(3, 1, 64, 1024, 1, 36);
        EXPECT_EQ(plan.num_splits, 4);
        // partial_o = 3 * 1 * 4 * 64 * 4 = 3072 B (already multiple of 256).
        // partial_lse = 3 * 1 * 4 * 4 = 48 B -> aligned up to 256 B.
        EXPECT_EQ(plan.partial_o_offset, 0U);
        EXPECT_EQ(plan.partial_lse_offset, 3072U);
        EXPECT_EQ(plan.total_scratch_bytes, 3328U);
        EXPECT_EQ(plan.partial_lse_offset % kAttnScratchAlignBytes, 0U);
        EXPECT_EQ(plan.total_scratch_bytes % kAttnScratchAlignBytes, 0U);
    }

    // Invalid parameters and size_t overflow guards: num_splits == 0, min_kv_per_split == 0,
    // scratch == 0.
    const auto expect_invalid_plan = [](const AttnSplitKvPlan& plan) {
        EXPECT_EQ(plan.num_splits, 0);
        EXPECT_EQ(plan.min_kv_per_split, 0);
        EXPECT_EQ(plan.partial_o_offset, 0U);
        EXPECT_EQ(plan.partial_lse_offset, 0U);
        EXPECT_EQ(plan.total_scratch_bytes, 0U);
    };
    expect_invalid_plan(plan_attn_decode_scratch(0, 16, 512, 32768, 1, 36));
    expect_invalid_plan(plan_attn_decode_scratch(1, 0, 512, 32768, 1, 36));
    expect_invalid_plan(plan_attn_decode_scratch(1, 16, 0, 32768, 1, 36));
    expect_invalid_plan(plan_attn_decode_scratch(1, 16, 512, 0, 1, 36));
    expect_invalid_plan(plan_attn_decode_scratch(1, 16, 512, 32768, 0, 36));
    expect_invalid_plan(plan_attn_decode_scratch(1, 16, 512, 32768, 1, 0));
    expect_invalid_plan(plan_attn_decode_scratch(1, 16, 512, 32768, 1, 36, 0));
    expect_invalid_plan(plan_attn_decode_scratch(
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 512, 32768, 1, 36));
    EXPECT_EQ(attn_decode_scratch_bytes(0, 16, 512, 32768, 1, 36), 0U);
    EXPECT_EQ(attn_decode_scratch_bytes(std::numeric_limits<int>::max(),
                                        std::numeric_limits<int>::max(), 512, 32768, 1, 36),
              0U);
}

TEST(AttnCoreTest, LongContextVramBudget12bAnd26b) {
    const AttnLayerConfig swa_decode = make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1024, 1);
    const AttnLayerConfig swa_chunked = make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 1536, 512);
    const AttnLayerConfig global_12b = make_gemma4_global_cfg(1, kKvSubBlock16KiB);
    const AttnLayerConfig global_26b = make_gemma4_global_cfg(2, kKvSubBlock32KiB);

    // gemma4:12b-it-qat (40L SWA + 8L Global 1KV VOnly): ~1.08 GiB @ 100K, ~1.84 GiB @ 200K.
    const uint64_t kv_12b_100k =
        estimate_model_kv_bytes(40, swa_decode, 8, global_12b, 100000LL, 1);
    const uint64_t kv_12b_200k =
        estimate_model_kv_bytes(40, swa_decode, 8, global_12b, 200000LL, 1);
    EXPECT_EQ(kv_12b_100k % kVmmPageBytes, 0ULL);
    EXPECT_EQ(kv_12b_200k % kVmmPageBytes, 0ULL);
    EXPECT_NEAR(static_cast<double>(kv_12b_100k) / static_cast<double>(kGiB), 1.08, 0.02);
    EXPECT_NEAR(static_cast<double>(kv_12b_200k) / static_cast<double>(kGiB), 1.84, 0.02);

    // Static chunked-prefill ring (1536 slots = 480 MiB SWA) keeps 110K-212K inside 1.33-2.13 GiB.
    const uint64_t kv_12b_chunk_110k =
        estimate_model_kv_bytes(40, swa_chunked, 8, global_12b, 110LL * 1024LL, 1);
    const uint64_t kv_12b_chunk_212k =
        estimate_model_kv_bytes(40, swa_chunked, 8, global_12b, 212LL * 1024LL, 1);
    EXPECT_NEAR(static_cast<double>(kv_12b_chunk_110k) / static_cast<double>(kGiB), 1.33, 0.02);
    EXPECT_NEAR(static_cast<double>(kv_12b_chunk_212k) / static_cast<double>(kGiB), 2.13, 0.02);

    // gemma4:26b-a4b-it-qat (25L SWA + 5L Global 2KV VOnly): ~1.15 GiB @ 100K, ~2.10 GiB @ 200K.
    const uint64_t kv_26b_100k =
        estimate_model_kv_bytes(25, swa_decode, 5, global_26b, 100000LL, 1);
    const uint64_t kv_26b_200k =
        estimate_model_kv_bytes(25, swa_decode, 5, global_26b, 200000LL, 1);
    EXPECT_EQ(kv_26b_100k % kVmmPageBytes, 0ULL);
    EXPECT_EQ(kv_26b_200k % kVmmPageBytes, 0ULL);
    EXPECT_NEAR(static_cast<double>(kv_26b_100k) / static_cast<double>(kGiB), 1.15, 0.02);
    EXPECT_NEAR(static_cast<double>(kv_26b_200k) / static_cast<double>(kGiB), 2.10, 0.02);

    // Dynamic linear paging on SWA (ring_capacity_tokens == 0): when context_tokens > cap_tokens,
    // an unaligned window can straddle 1 extra partial block: ceil_div(cap_tokens + block_tokens -
    // 1, block_tokens). For W=1024, max_chunk=1, block_tokens=8, 64 KiB sub-blocks:
    //   context <= 1024 -> 128 blocks/layer -> 40 layers = 320 MiB;
    //   context >  1024 -> 129 blocks/layer -> 40 layers = 322.5 MiB -> 324 MiB (2 MiB aligned).
    const AttnLayerConfig swa_linear_decode = make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 0, 1);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_linear_decode, 0, AttnLayerConfig{}, 1024LL, 1),
              320ULL * kMiB);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_linear_decode, 0, AttnLayerConfig{}, 1025LL, 1),
              324ULL * kMiB);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_linear_decode, 0, AttnLayerConfig{}, 100000LL, 1),
              324ULL * kMiB);
    // Chunked dynamic SWA: cap_tokens = 1023 + 512 = 1535 -> 192 blocks at 1535 (12 MiB for 1L),
    // 193 blocks when context > 1535 (12.0625 MiB -> 14 MiB for 1L).
    const AttnLayerConfig swa_linear_chunk =
        make_gemma4_swa_cfg(KvStorageLayout::UnifiedKV, 0, 512);
    EXPECT_EQ(estimate_model_kv_bytes(1, swa_linear_chunk, 0, AttnLayerConfig{}, 1535LL, 1),
              12ULL * kMiB);
    EXPECT_EQ(estimate_model_kv_bytes(1, swa_linear_chunk, 0, AttnLayerConfig{}, 2000LL, 1),
              14ULL * kMiB);

    // Single-group models and invalid / overflow guards.
    EXPECT_EQ(estimate_model_kv_bytes(0, AttnLayerConfig{}, 8, global_12b, 16384LL, 1),
              128ULL * kMiB);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_decode, 0, AttnLayerConfig{}, 16384LL, 1),
              320ULL * kMiB);
    EXPECT_EQ(estimate_model_kv_bytes(0, swa_decode, 0, global_12b, 100000LL, 1), 0ULL);
    EXPECT_EQ(estimate_model_kv_bytes(-1, swa_decode, 8, global_12b, 100000LL, 1), 0ULL);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_decode, 8, global_12b, 0LL, 1), 0ULL);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_decode, 8, global_12b, 100000LL, 0), 0ULL);
    EXPECT_EQ(estimate_model_kv_bytes(40, AttnLayerConfig{}, 8, global_12b, 100000LL, 1), 0ULL);
    EXPECT_EQ(estimate_model_kv_bytes(40, swa_decode, 8, global_12b,
                                      std::numeric_limits<int64_t>::max(), 1),
              0ULL);
}

TEST(AttnCoreTest, ActiveFlopsAndDecodeActiveBytes) {
    struct FlopCase {
        int n_head;
        int head_dim;
        int q_len;
        int q_offset;
        int kv_len;
        int window_size;
    };
    constexpr std::array<FlopCase, 11> kFlopCases = {{
        // Full causal prefill.
        {.n_head = 16,
         .head_dim = 512,
         .q_len = 512,
         .q_offset = 0,
         .kv_len = 512,
         .window_size = 0},
        // Chunked causal prefill.
        {.n_head = 16,
         .head_dim = 512,
         .q_len = 512,
         .q_offset = 32256,
         .kv_len = 32768,
         .window_size = 0},
        // Full SWA prefill crossing W=1024.
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 4096,
         .q_offset = 0,
         .kv_len = 4096,
         .window_size = 1024},
        // Chunked SWA prefill inside steady window.
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 512,
         .q_offset = 32256,
         .kv_len = 32768,
         .window_size = 1024},
        // Decode M=1 SWA before and after window saturation.
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 1,
         .q_offset = 500,
         .kv_len = 501,
         .window_size = 1024},
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 1,
         .q_offset = 2000,
         .kv_len = 2001,
         .window_size = 1024},
        // MTP q_only decoupled q_pos >= kv_len (both causal and SWA).
        {.n_head = 16,
         .head_dim = 512,
         .q_len = 4,
         .q_offset = 100,
         .kv_len = 96,
         .window_size = 0},
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 8,
         .q_offset = 1020,
         .kv_len = 1000,
         .window_size = 1024},
        // W > kv_len spanning ramp, flat, and tail decay pieces.
        {.n_head = 8, .head_dim = 128, .q_len = 50, .q_offset = 0, .kv_len = 10, .window_size = 20},
        // W < kv_len spanning ramp, flat, and tail decay pieces.
        {.n_head = 8, .head_dim = 128, .q_len = 50, .q_offset = 0, .kv_len = 20, .window_size = 10},
        // Query completely past kv_len + window_size - 2 -> 0 unmasked pairs.
        {.n_head = 16,
         .head_dim = 256,
         .q_len = 4,
         .q_offset = 2000,
         .kv_len = 10,
         .window_size = 1024},
    }};
    for (const auto& tc : kFlopCases) {
        const double actual = attn_active_flops(tc.n_head, tc.head_dim, tc.q_len, tc.q_offset,
                                                tc.kv_len, tc.window_size);
        const double expected = brute_force_active_flops(tc.n_head, tc.head_dim, tc.q_len,
                                                         tc.q_offset, tc.kv_len, tc.window_size);
        EXPECT_DOUBLE_EQ(actual, expected);
    }

    // Invalid args return 0.0.
    EXPECT_DOUBLE_EQ(attn_active_flops(0, 256, 1, 0, 1, 0), 0.0);
    EXPECT_DOUBLE_EQ(attn_active_flops(16, 0, 1, 0, 1, 0), 0.0);
    EXPECT_DOUBLE_EQ(attn_active_flops(16, 256, 0, 0, 1, 0), 0.0);
    EXPECT_DOUBLE_EQ(attn_active_flops(16, 256, 1, -1, 1, 0), 0.0);
    EXPECT_DOUBLE_EQ(attn_active_flops(16, 256, 1, 0, 0, 0), 0.0);
    EXPECT_DOUBLE_EQ(attn_active_flops(16, 256, 1, 0, 1, -1), 0.0);

    // Active bytes during M=1 decode.
    // SWA 16Q/8KV HD=256 W=1024 at kv_len=4096 (K+V): 16 KiB (Q+O) + 8 MiB (KV).
    EXPECT_EQ(attn_decode_active_bytes(16, 8, 256, 4096, 1024, false),
              (16ULL * kKiB) + (8ULL * kMiB));
    // Global 12b 16Q/1KV HD=512 at kv_len=32768 (V-only): 32 KiB (Q+O) + 32 MiB (V).
    EXPECT_EQ(attn_decode_active_bytes(16, 1, 512, 32768, 0, true),
              (32ULL * kKiB) + (32ULL * kMiB));
    // Global 12b without k_eq_v (K+V): 32 KiB (Q+O) + 64 MiB (K+V).
    EXPECT_EQ(attn_decode_active_bytes(16, 1, 512, 32768, 0, false),
              (32ULL * kKiB) + (64ULL * kMiB));
    // Global 26b 16Q/2KV HD=512 at kv_len=32768 (V-only): 32 KiB (Q+O) + 64 MiB (V).
    EXPECT_EQ(attn_decode_active_bytes(16, 2, 512, 32768, 0, true),
              (32ULL * kKiB) + (64ULL * kMiB));

    // Invalid args and overflow guard.
    EXPECT_EQ(attn_decode_active_bytes(0, 1, 512, 1024, 0, true), 0ULL);
    EXPECT_EQ(attn_decode_active_bytes(16, 0, 512, 1024, 0, true), 0ULL);
    EXPECT_EQ(attn_decode_active_bytes(16, 1, 0, 1024, 0, true), 0ULL);
    EXPECT_EQ(attn_decode_active_bytes(16, 1, 512, 0, 0, true), 0ULL);
    EXPECT_EQ(attn_decode_active_bytes(16, 1, 512, 1024, -1, true), 0ULL);
    EXPECT_EQ(attn_decode_active_bytes(16, std::numeric_limits<int>::max(),
                                       std::numeric_limits<int>::max(),
                                       std::numeric_limits<int>::max(), 0, false),
              0ULL);
}

TEST(AttnCoreTest, NonPagedConfigAndCuSeqlensValidation) {
    for (const int hd : {64, 80, 256, 512}) {
        EXPECT_TRUE(is_supported_phase11_nonpaged_head_dim(hd)) << "hd=" << hd;
    }
    for (const int hd : {-256, 0, 32, 72, 96, 128}) {
        EXPECT_FALSE(is_supported_phase11_nonpaged_head_dim(hd)) << "hd=" << hd;
    }

    // Non-paged unpadded store epilogue support matrix.
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(64, 0));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(64, 64));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(64, 72));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(80, 0));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(80, 80));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(80, 72));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(80, 64));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(80, 88));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(80, -1));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(256, 0));
    EXPECT_TRUE(is_supported_nonpaged_unpad_head_dim(256, 256));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(256, 72));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(128, 0));
    EXPECT_FALSE(is_supported_nonpaged_unpad_head_dim(72, 72));

    const AttnNonPagedConfig base{
        .n_head = 16,
        .n_kv = 4,
        .head_dim = 256,
        .attn_scale = 0.0625F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    EXPECT_EQ(validate_attn_nonpaged_config(base), WARP_OK);

    const AttnNonPagedConfig hd80_unit_scale{
        .n_head = 16,
        .n_kv = 16,
        .head_dim = 80,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    EXPECT_EQ(validate_attn_nonpaged_config(hd80_unit_scale), WARP_OK);

    const AttnNonPagedConfig hd64_cfg{
        .n_head = 12,
        .n_kv = 12,
        .head_dim = 64,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    EXPECT_EQ(validate_attn_nonpaged_config(hd64_cfg), WARP_OK);

    AttnNonPagedConfig iso = base;
    iso.mask = AttnNonPagedMask::IsolatedQuestions;
    EXPECT_EQ(validate_attn_nonpaged_config(iso), WARP_OK);

    for (const int bad_hd : {-16, 0, 15, 72, 255}) {
        AttnNonPagedConfig cfg = base;
        cfg.head_dim = bad_hd;
        EXPECT_EQ(validate_attn_nonpaged_config(cfg), WARP_ERR_INVALID_ARG);
    }
    for (const std::pair<int, int> bad_heads :
         std::array<std::pair<int, int>, 5U>{{{0, 4}, {16, 0}, {16, 3}, {17, 1}, {32, 1}}}) {
        AttnNonPagedConfig cfg = base;
        cfg.n_head = bad_heads.first;
        cfg.n_kv = bad_heads.second;
        EXPECT_EQ(validate_attn_nonpaged_config(cfg), WARP_ERR_INVALID_ARG);
    }
    for (const float bad_scale :
         {0.0F, -0.0625F, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        AttnNonPagedConfig cfg = base;
        cfg.attn_scale = bad_scale;
        EXPECT_EQ(validate_attn_nonpaged_config(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnNonPagedConfig cfg = base;
        cfg.mask = static_cast<AttnNonPagedMask>(99U);
        EXPECT_EQ(validate_attn_nonpaged_config(cfg), WARP_ERR_INVALID_ARG);
    }

    // Valid cu_seqlens: symmetric, prune_last, and chunked with empty Q sequences.
    const std::array<int32_t, 4> cu_k{0, 21, 56, 73};
    const std::array<int32_t, 4> cu_q_prune{0, 1, 2, 3};
    const std::array<int32_t, 4> cu_q_chunk{0, 0, 12, 12};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_k, cu_k, 73, 73), WARP_OK);
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_q_prune, cu_k, 3, 73), WARP_OK);
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_q_chunk, cu_k, 12, 73), WARP_OK);

    // Invalid cu_seqlens cases.
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_k, cu_k, 0, 73), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_k, cu_k, 73, 0), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 1> too_short{0};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(too_short, too_short, 0, 0), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 3> mismatch{0, 21, 73};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(mismatch, cu_k, 73, 73), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 4> bad_start{1, 21, 56, 73};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(bad_start, cu_k, 73, 73), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 4> bad_end{0, 21, 56, 72};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(bad_end, cu_k, 73, 73), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 4> non_mono_q{0, 30, 20, 73};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(non_mono_q, cu_k, 73, 73), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 4> non_mono_k{0, 40, 30, 73};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_q_prune, non_mono_k, 3, 73), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 4> empty_k_seq{0, 21, 21, 73};
    EXPECT_EQ(validate_nonpaged_cu_seqlens(cu_q_prune, empty_k_seq, 3, 73), WARP_ERR_INVALID_ARG);
}

TEST(AttnCoreTest, NonPagedVarlenTilePlannerAndFlops) {
    // Multi-sequence full-Q with sequences spanning >1 tile (Br=64).
    const std::array<int32_t, 4> cu_k{0, 130, 150, 220};
    std::vector<AttnNonPagedQTileDesc> tiles;
    ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_k, cu_k, 220, 220, tiles), WARP_OK);
    // Seq 0 (130): 64 + 64 + 2 = 3 tiles; Seq 1 (20): 1 tile; Seq 2 (70): 64 + 6 = 2 tiles.
    ASSERT_EQ(tiles.size(), 6U);
    EXPECT_EQ(tiles[0].q_row_start, 0);
    EXPECT_EQ(tiles[0].q_row_count, 64);
    EXPECT_EQ(tiles[0].span0_k_beg, 0);
    EXPECT_EQ(tiles[0].span0_k_end, 130);
    EXPECT_EQ(tiles[0].span1_k_beg, 0);
    EXPECT_EQ(tiles[0].span1_k_end, 0);
    EXPECT_EQ(tiles[2].q_row_start, 128);
    EXPECT_EQ(tiles[2].q_row_count, 2);
    EXPECT_EQ(tiles[3].q_row_start, 130);
    EXPECT_EQ(tiles[3].q_row_count, 20);
    EXPECT_EQ(tiles[3].span0_k_beg, 130);
    EXPECT_EQ(tiles[3].span0_k_end, 150);
    EXPECT_EQ(tiles[5].q_row_start, 214);
    EXPECT_EQ(tiles[5].q_row_count, 6);
    EXPECT_EQ(tiles[5].span0_k_beg, 150);
    EXPECT_EQ(tiles[5].span0_k_end, 220);

    const double flops_full = attn_nonpaged_varlen_active_flops(16, 256, cu_k, cu_k, 220, 220);
    const double expected_full =
        4.0 * 16.0 * 256.0 * ((130.0 * 130.0) + (20.0 * 20.0) + (70.0 * 70.0));
    EXPECT_DOUBLE_EQ(flops_full, expected_full);
    EXPECT_DOUBLE_EQ(attn_nonpaged_tiles_active_flops(16, 256, tiles), expected_full);

    // Asymmetric prune_last + Q-chunking with empty Q sequence skipped cleanly.
    const std::array<int32_t, 4> cu_q_chunk{0, 0, 1, 3};
    ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_q_chunk, cu_k, 3, 220, tiles), WARP_OK);
    ASSERT_EQ(tiles.size(), 2U);
    EXPECT_EQ(tiles[0].q_row_start, 0);
    EXPECT_EQ(tiles[0].q_row_count, 1);
    EXPECT_EQ(tiles[0].span0_k_beg, 130);
    EXPECT_EQ(tiles[0].span0_k_end, 150);
    EXPECT_EQ(tiles[1].q_row_start, 1);
    EXPECT_EQ(tiles[1].q_row_count, 2);
    EXPECT_EQ(tiles[1].span0_k_beg, 150);
    EXPECT_EQ(tiles[1].span0_k_end, 220);
    EXPECT_DOUBLE_EQ(attn_nonpaged_varlen_active_flops(16, 256, cu_q_chunk, cu_k, 3, 220),
                     attn_nonpaged_tiles_active_flops(16, 256, tiles));

    // Overflow-safe append_span_tiles when tile_br == INT32_MAX (no signed overflow under UBSan).
    ASSERT_EQ(
        build_nonpaged_varlen_q_tiles(cu_k, cu_k, 220, 220, tiles, std::numeric_limits<int>::max()),
        WARP_OK);
    ASSERT_EQ(tiles.size(), 3U);
    EXPECT_EQ(tiles[0].q_row_start, 0);
    EXPECT_EQ(tiles[0].q_row_count, 130);
    EXPECT_EQ(tiles[1].q_row_start, 130);
    EXPECT_EQ(tiles[1].q_row_count, 20);
    EXPECT_EQ(tiles[2].q_row_start, 150);
    EXPECT_EQ(tiles[2].q_row_count, 70);
    EXPECT_DOUBLE_EQ(attn_nonpaged_tiles_active_flops(16, 256, tiles), expected_full);

    // Negative cases clear tiles_out cleanly and reject negative span starts in FLOP helper.
    EXPECT_EQ(build_nonpaged_varlen_q_tiles(cu_k, cu_k, 220, 220, tiles, 0), WARP_ERR_INVALID_ARG);
    EXPECT_TRUE(tiles.empty());
    EXPECT_DOUBLE_EQ(attn_nonpaged_varlen_active_flops(0, 256, cu_k, cu_k, 220, 220), 0.0);
    EXPECT_DOUBLE_EQ(attn_nonpaged_varlen_active_flops(16, 256, cu_k, cu_k, 219, 220), 0.0);
    const std::array<AttnNonPagedQTileDesc, 1> bad_span0_tile{AttnNonPagedQTileDesc{
        .q_row_start = 0,
        .q_row_count = 4,
        .span0_k_beg = -1,
        .span0_k_end = 10,
        .span1_k_beg = 0,
        .span1_k_end = 0,
    }};
    EXPECT_DOUBLE_EQ(attn_nonpaged_tiles_active_flops(16, 256, bad_span0_tile), 0.0);
    const std::array<AttnNonPagedQTileDesc, 1> bad_span1_tile{AttnNonPagedQTileDesc{
        .q_row_start = 0,
        .q_row_count = 4,
        .span0_k_beg = 0,
        .span0_k_end = 10,
        .span1_k_beg = -5,
        .span1_k_end = 10,
    }};
    EXPECT_DOUBLE_EQ(attn_nonpaged_tiles_active_flops(16, 256, bad_span1_tile), 0.0);
}

TEST(AttnCoreTest, IsolatedQuestionsTilePlannerFullPruneAndChunked) {
    // 2 units matching phase11_gdn_ref: unit0=(25, 11, 13) [49], unit1=(19, 9, 15, 7) [50].
    const std::array<int32_t, 3> unit_offs{0, 3, 7};
    const std::array<int32_t, 7> seg_lens{25, 11, 13, 19, 9, 15, 7};
    constexpr int kTotalK = 99;

    // 1. Full-Q tiles.
    std::vector<AttnNonPagedQTileDesc> tiles;
    ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, {}, tiles), WARP_OK);
    ASSERT_EQ(tiles.size(), 7U);

    // unit0 STATE [0, 25) -> [0, 49)
    EXPECT_EQ(tiles[0].q_row_start, 0);
    EXPECT_EQ(tiles[0].q_row_count, 25);
    EXPECT_EQ(tiles[0].span0_k_beg, 0);
    EXPECT_EQ(tiles[0].span0_k_end, 49);
    EXPECT_EQ(tiles[0].span1_k_beg, 0);
    EXPECT_EQ(tiles[0].span1_k_end, 0);

    // unit0 Q0 [25, 36) -> merged [0, 36)
    EXPECT_EQ(tiles[1].q_row_start, 25);
    EXPECT_EQ(tiles[1].q_row_count, 11);
    EXPECT_EQ(tiles[1].span0_k_beg, 0);
    EXPECT_EQ(tiles[1].span0_k_end, 36);
    EXPECT_EQ(tiles[1].span1_k_beg, 0);
    EXPECT_EQ(tiles[1].span1_k_end, 0);

    // unit0 Q1 [36, 49) -> [0, 25) U [36, 49)
    EXPECT_EQ(tiles[2].q_row_start, 36);
    EXPECT_EQ(tiles[2].q_row_count, 13);
    EXPECT_EQ(tiles[2].span0_k_beg, 0);
    EXPECT_EQ(tiles[2].span0_k_end, 25);
    EXPECT_EQ(tiles[2].span1_k_beg, 36);
    EXPECT_EQ(tiles[2].span1_k_end, 49);

    // unit1 STATE [49, 68) -> [49, 99)
    EXPECT_EQ(tiles[3].q_row_start, 49);
    EXPECT_EQ(tiles[3].q_row_count, 19);
    EXPECT_EQ(tiles[3].span0_k_beg, 49);
    EXPECT_EQ(tiles[3].span0_k_end, 99);
    EXPECT_EQ(tiles[3].span1_k_beg, 0);
    EXPECT_EQ(tiles[3].span1_k_end, 0);

    // unit1 Q0 [68, 77) -> merged [49, 77)
    EXPECT_EQ(tiles[4].span0_k_beg, 49);
    EXPECT_EQ(tiles[4].span0_k_end, 77);
    EXPECT_EQ(tiles[4].span1_k_end, 0);

    // unit1 Q1 [77, 92) -> [49, 68) U [77, 92)
    EXPECT_EQ(tiles[5].span0_k_beg, 49);
    EXPECT_EQ(tiles[5].span0_k_end, 68);
    EXPECT_EQ(tiles[5].span1_k_beg, 77);
    EXPECT_EQ(tiles[5].span1_k_end, 92);

    // unit1 Q2 [92, 99) -> [49, 68) U [92, 99)
    EXPECT_EQ(tiles[6].span0_k_beg, 49);
    EXPECT_EQ(tiles[6].span0_k_end, 68);
    EXPECT_EQ(tiles[6].span1_k_beg, 92);
    EXPECT_EQ(tiles[6].span1_k_end, 99);

    const double flops_full = attn_isolated_active_flops(16, 256, unit_offs, seg_lens, kTotalK);
    const double expected_pairs = (25.0 * 49.0) + (11.0 * 36.0) + (13.0 * 38.0) + (19.0 * 50.0) +
                                  (9.0 * 28.0) + (15.0 * 34.0) + (7.0 * 26.0);
    EXPECT_DOUBLE_EQ(flops_full, 4.0 * 16.0 * 256.0 * expected_pairs);
    EXPECT_DOUBLE_EQ(attn_nonpaged_tiles_active_flops(16, 256, tiles), flops_full);

    // 2. Marker-only prune_last.
    const std::array<int32_t, 5> markers{35, 48, 76, 91, 98};
    std::vector<AttnNonPagedQTileDesc> prune_tiles;
    ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, markers, prune_tiles),
              WARP_OK);
    ASSERT_EQ(prune_tiles.size(), 5U);
    EXPECT_EQ(prune_tiles[0].q_row_start, 0);
    EXPECT_EQ(prune_tiles[0].q_row_count, 1);
    EXPECT_EQ(prune_tiles[0].span0_k_beg, 0);
    EXPECT_EQ(prune_tiles[0].span0_k_end, 36);
    EXPECT_EQ(prune_tiles[1].span0_k_beg, 0);
    EXPECT_EQ(prune_tiles[1].span0_k_end, 25);
    EXPECT_EQ(prune_tiles[1].span1_k_beg, 36);
    EXPECT_EQ(prune_tiles[1].span1_k_end, 49);
    EXPECT_EQ(prune_tiles[4].q_row_start, 4);
    EXPECT_EQ(prune_tiles[4].span0_k_beg, 49);
    EXPECT_EQ(prune_tiles[4].span0_k_end, 68);
    EXPECT_EQ(prune_tiles[4].span1_k_beg, 92);
    EXPECT_EQ(prune_tiles[4].span1_k_end, 99);
    EXPECT_DOUBLE_EQ(attn_isolated_active_flops(16, 256, unit_offs, seg_lens, kTotalK, markers),
                     attn_nonpaged_tiles_active_flops(16, 256, prune_tiles));

    // 3. Q-chunking slice straddling segments coalesces adjacent rows up to tile_br.
    std::vector<int32_t> chunk_offs(30U);
    std::iota(chunk_offs.begin(), chunk_offs.end(),
              20); // [20, 50): 5 state + 11 Q0 + 13 Q1 + 1 u1.state
    std::vector<AttnNonPagedQTileDesc> chunk_tiles;
    ASSERT_EQ(
        build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, chunk_offs, chunk_tiles, 8),
        WARP_OK);
    // 5 -> [5]; 11 -> [8, 3]; 13 -> [8, 5]; 1 -> [1] => 6 tiles total.
    ASSERT_EQ(chunk_tiles.size(), 6U);
    EXPECT_EQ(chunk_tiles[0].q_row_start, 0);
    EXPECT_EQ(chunk_tiles[0].q_row_count, 5);
    EXPECT_EQ(chunk_tiles[0].span0_k_end, 49);
    EXPECT_EQ(chunk_tiles[1].q_row_start, 5);
    EXPECT_EQ(chunk_tiles[1].q_row_count, 8);
    EXPECT_EQ(chunk_tiles[1].span0_k_end, 36);
    EXPECT_EQ(chunk_tiles[5].q_row_start, 29);
    EXPECT_EQ(chunk_tiles[5].q_row_count, 1);
    EXPECT_EQ(chunk_tiles[5].span0_k_beg, 49);
    EXPECT_EQ(chunk_tiles[5].span0_k_end, 99);
    EXPECT_DOUBLE_EQ(attn_isolated_active_flops(16, 256, unit_offs, seg_lens, kTotalK, chunk_offs),
                     attn_nonpaged_tiles_active_flops(16, 256, chunk_tiles));

    // 4. Single-segment isolated unit (STATE-only, 0 questions) + INT32_MAX tile_br.
    {
        const std::array<int32_t, 2> state_only_units{0, 1};
        const std::array<int32_t, 1> state_only_segs{17};
        std::vector<AttnNonPagedQTileDesc> state_tiles;
        ASSERT_EQ(build_isolated_questions_q_tiles(state_only_units, state_only_segs, 17, {},
                                                   state_tiles, std::numeric_limits<int>::max()),
                  WARP_OK);
        ASSERT_EQ(state_tiles.size(), 1U);
        EXPECT_EQ(state_tiles[0].q_row_start, 0);
        EXPECT_EQ(state_tiles[0].q_row_count, 17);
        EXPECT_EQ(state_tiles[0].span0_k_beg, 0);
        EXPECT_EQ(state_tiles[0].span0_k_end, 17);
        EXPECT_EQ(state_tiles[0].span1_k_beg, 0);
        EXPECT_EQ(state_tiles[0].span1_k_end, 0);
        EXPECT_DOUBLE_EQ(attn_isolated_active_flops(16, 256, state_only_units, state_only_segs, 17),
                         attn_nonpaged_tiles_active_flops(16, 256, state_tiles));
    }

    // 5. Multiple markers within the same segment coalesce cleanly and honor tile_br cap.
    {
        const std::array<int32_t, 5> same_seg_markers{37, 41, 48, 93, 98};
        std::vector<AttnNonPagedQTileDesc> multi_tiles;
        ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, same_seg_markers,
                                                   multi_tiles),
                  WARP_OK);
        ASSERT_EQ(multi_tiles.size(), 2U);
        EXPECT_EQ(multi_tiles[0].q_row_start, 0);
        EXPECT_EQ(multi_tiles[0].q_row_count, 3);
        EXPECT_EQ(multi_tiles[0].span0_k_beg, 0);
        EXPECT_EQ(multi_tiles[0].span0_k_end, 25);
        EXPECT_EQ(multi_tiles[0].span1_k_beg, 36);
        EXPECT_EQ(multi_tiles[0].span1_k_end, 49);
        EXPECT_EQ(multi_tiles[1].q_row_start, 3);
        EXPECT_EQ(multi_tiles[1].q_row_count, 2);
        EXPECT_EQ(multi_tiles[1].span0_k_beg, 49);
        EXPECT_EQ(multi_tiles[1].span0_k_end, 68);
        EXPECT_EQ(multi_tiles[1].span1_k_beg, 92);
        EXPECT_EQ(multi_tiles[1].span1_k_end, 99);
        EXPECT_DOUBLE_EQ(
            attn_isolated_active_flops(16, 256, unit_offs, seg_lens, kTotalK, same_seg_markers),
            attn_nonpaged_tiles_active_flops(16, 256, multi_tiles));

        ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, same_seg_markers,
                                                   multi_tiles, 2),
                  WARP_OK);
        ASSERT_EQ(multi_tiles.size(), 3U);
        EXPECT_EQ(multi_tiles[0].q_row_start, 0);
        EXPECT_EQ(multi_tiles[0].q_row_count, 2);
        EXPECT_EQ(multi_tiles[1].q_row_start, 2);
        EXPECT_EQ(multi_tiles[1].q_row_count, 1);
        EXPECT_EQ(multi_tiles[2].q_row_start, 3);
        EXPECT_EQ(multi_tiles[2].q_row_count, 2);
    }

    // 6. Negative cases: non-monotonic/empty unit offsets, non-positive segment, sum mismatch,
    // out-of-range q.
    const std::array<int32_t, 3> bad_empty_unit{0, 0, 7};
    EXPECT_EQ(build_isolated_questions_q_tiles(bad_empty_unit, seg_lens, kTotalK, {}, tiles),
              WARP_ERR_INVALID_ARG);
    EXPECT_TRUE(tiles.empty());

    const std::array<int32_t, 4> bad_non_mono_units{0, 5, 3, 7};
    EXPECT_EQ(build_isolated_questions_q_tiles(bad_non_mono_units, seg_lens, kTotalK, {}, tiles),
              WARP_ERR_INVALID_ARG);
    EXPECT_TRUE(tiles.empty());
    EXPECT_DOUBLE_EQ(attn_isolated_active_flops(16, 256, bad_non_mono_units, seg_lens, kTotalK),
                     0.0);

    const std::array<int32_t, 7> bad_zero_seg{25, 0, 13, 19, 9, 15, 7};
    EXPECT_EQ(build_isolated_questions_q_tiles(unit_offs, bad_zero_seg, 88, {}, tiles),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK + 1, {}, tiles),
              WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 2> bad_q_neg{-1, 5};
    EXPECT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, bad_q_neg, tiles),
              WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 2> bad_q_oob{5, kTotalK};
    EXPECT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kTotalK, bad_q_oob, tiles),
              WARP_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(attn_isolated_active_flops(16, 256, unit_offs, seg_lens, kTotalK, bad_q_oob),
                     0.0);
}

TEST(AttnCoreTest, NonPagedTileOffsetSliceValidation) {
    const std::array<int32_t, 4> cu_seqlens{0, 630, 1260, 3780};
    std::vector<AttnNonPagedQTileDesc> tiles;
    ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_seqlens, cu_seqlens, 3780, 3780, tiles), WARP_OK);
    // 630 -> 10 tiles, 630 -> 10 tiles, 2520 -> 40 tiles => 60 tiles total.
    ASSERT_EQ(tiles.size(), 60U);
    const auto total_tiles = static_cast<int>(tiles.size());

    // Cooperative sub-range slicing conserves exact active FLOPs.
    constexpr std::array<std::pair<int, int>, 3> kSlices{{{0, 13}, {13, 24}, {37, 23}}};
    double sliced_flops = 0.0;
    for (const auto& [offset, count] : kSlices) {
        EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, offset, count), WARP_OK);
        const std::span<const AttnNonPagedQTileDesc> sub(tiles.data() + offset,
                                                         static_cast<size_t>(count));
        sliced_flops += attn_nonpaged_tiles_active_flops(16, 80, sub);
    }
    EXPECT_DOUBLE_EQ(sliced_flops, attn_nonpaged_tiles_active_flops(16, 80, tiles));

    // Boundary and negative / overflow rejections.
    EXPECT_EQ(validate_nonpaged_tile_slice(0, 0, 1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(-1, 0, 1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, -1, 1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, 0, 0), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, 0, -4), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, total_tiles, 1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, total_tiles - 1, 2), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_nonpaged_tile_slice(total_tiles, 1, std::numeric_limits<int>::max()),
              WARP_ERR_INVALID_ARG);
}

TEST(AttnCoreTest, AttnBidirSpanValidation) {
    static_assert(sizeof(AttnBidirSpan) == 8U);

    // Empty spans are valid for any non-negative kv_len.
    EXPECT_EQ(validate_attn_bidir_spans({}, 0), WARP_OK);
    EXPECT_EQ(validate_attn_bidir_spans({}, 1024), WARP_OK);
    EXPECT_EQ(validate_attn_bidir_spans({}, -1), WARP_ERR_INVALID_ARG);

    // Single image span, multi-image separated spans, and adjacent disjoint spans.
    const std::array<AttnBidirSpan, 1> single{{{20, 300}}};
    EXPECT_EQ(validate_attn_bidir_spans(single, 300), WARP_OK);
    EXPECT_EQ(validate_attn_bidir_spans(single, 512), WARP_OK);
    EXPECT_EQ(validate_attn_bidir_spans(single, 299), WARP_ERR_INVALID_ARG);

    const std::array<AttnBidirSpan, 2> multi{{{15, 295}, {335, 615}}};
    EXPECT_EQ(validate_attn_bidir_spans(multi, 640), WARP_OK);

    const std::array<AttnBidirSpan, 2> adjacent{{{0, 64}, {64, 128}}};
    EXPECT_EQ(validate_attn_bidir_spans(adjacent, 128), WARP_OK);

    // Negative red-controls: negative start, empty, inverted, overlapping, unsorted, past kv_len.
    const std::array<AttnBidirSpan, 1> neg_start{{{-1, 10}}};
    EXPECT_EQ(validate_attn_bidir_spans(neg_start, 64), WARP_ERR_INVALID_ARG);

    const std::array<AttnBidirSpan, 1> empty_span{{{10, 10}}};
    EXPECT_EQ(validate_attn_bidir_spans(empty_span, 64), WARP_ERR_INVALID_ARG);

    const std::array<AttnBidirSpan, 1> inverted_span{{{20, 10}}};
    EXPECT_EQ(validate_attn_bidir_spans(inverted_span, 64), WARP_ERR_INVALID_ARG);

    const std::array<AttnBidirSpan, 2> overlapping{{{10, 50}, {49, 80}}};
    EXPECT_EQ(validate_attn_bidir_spans(overlapping, 128), WARP_ERR_INVALID_ARG);

    const std::array<AttnBidirSpan, 2> unsorted{{{50, 80}, {10, 40}}};
    EXPECT_EQ(validate_attn_bidir_spans(unsorted, 128), WARP_ERR_INVALID_ARG);
}

} // namespace
} // namespace warp::attn
