#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <utility>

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
    EXPECT_EQ(kDefaultGlobal12bSubBlockBytes, kKvSubBlock64KiB);
    EXPECT_EQ(kDefaultGlobal26bSubBlockBytes, kKvSubBlock64KiB);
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

} // namespace
} // namespace warp::attn
