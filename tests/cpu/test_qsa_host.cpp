#include "warp/qsa/qsa.hpp"
#include "warp/qsa/qsa_types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace warp::qsa {
namespace {

struct ByteInterval {
    uint32_t begin = 0U;
    uint32_t end = 0U;
};

void verify_plane_intervals_disjoint_and_aligned(const QsaConfig& cfg,
                                                 const QsaKvBlockGeometry& geom) {
    EXPECT_EQ(geom.sub_block_bytes, cfg.sub_block_bytes);
    EXPECT_EQ(geom.block_ids_per_logical_block, 1U);
    EXPECT_GT(geom.groups_per_kv_block, 0U);
    EXPECT_EQ(geom.tokens_per_kv_block, geom.groups_per_kv_block * cfg.indexer_compress_ratio);
    EXPECT_LE(geom.used_bytes_per_block, geom.sub_block_bytes);

    std::vector<ByteInterval> intervals;
    const uint32_t t = geom.tokens_per_kv_block;
    const uint32_t g = geom.groups_per_kv_block;

    const auto push_plane = [&](uint32_t offset, uint32_t size) {
        if (size == 0U) {
            return;
        }
        EXPECT_EQ(offset % kQsaPlaneAlignBytes, 0U);
        EXPECT_LE(offset + size, geom.used_bytes_per_block);
        intervals.push_back(ByteInterval{.begin = offset, .end = offset + size});
    };

    push_plane(geom.k_codes_offset, t * geom.k_code_bytes_per_token);
    push_plane(geom.v_codes_offset, t * geom.k_code_bytes_per_token);
    push_plane(geom.k_scales_offset, t * geom.k_scale_bytes_per_token);
    push_plane(geom.v_scales_offset, t * geom.k_scale_bytes_per_token);
    push_plane(geom.k_global_scales_offset, t * geom.k_global_scale_bytes_per_token);
    push_plane(geom.v_global_scales_offset, t * geom.k_global_scale_bytes_per_token);
    push_plane(geom.indexer_k_offset, g * geom.indexer_k_bytes_per_group);

    std::ranges::sort(intervals, {}, &ByteInterval::begin);
    for (size_t i = 1U; i < intervals.size(); ++i) {
        EXPECT_LE(intervals[i - 1U].end, intervals[i].begin)
            << "Overlapping intra-block planes at index " << i;
    }
    ASSERT_FALSE(intervals.empty());
    EXPECT_EQ(intervals.back().end, geom.used_bytes_per_block);

    // Verify maximality: G + 1 groups must exceed sub_block_bytes.
    const uint64_t min_bytes_per_group =
        (static_cast<uint64_t>(cfg.indexer_compress_ratio) * geom.kv_bytes_per_token) +
        geom.indexer_k_bytes_per_group;
    EXPECT_GT((static_cast<uint64_t>(g) + 1ULL) * min_bytes_per_group,
              static_cast<uint64_t>(geom.sub_block_bytes));
}

TEST(QsaHostTest, DefaultConfigAndValidationNegativeControls) {
    const QsaConfig cfg{};
    EXPECT_EQ(validate_qsa_config(cfg), WARP_OK);

    EXPECT_EQ(cfg.num_q_heads, 16U);
    EXPECT_EQ(cfg.num_kv_heads, 2U);
    EXPECT_EQ(cfg.head_dim, 256U);
    EXPECT_EQ(cfg.rotary_dim, 64U);
    EXPECT_EQ(cfg.mrope_section[0], 11U);
    EXPECT_EQ(cfg.mrope_section[1], 11U);
    EXPECT_EQ(cfg.mrope_section[2], 10U);
    EXPECT_FLOAT_EQ(cfg.rope_theta, 10000000.0F);
    EXPECT_TRUE(cfg.mrope_interleaved);
    EXPECT_FLOAT_EQ(cfg.attn_scale, 0.0625F);
    EXPECT_FLOAT_EQ(cfg.rms_norm_eps, 1.0e-6F);
    EXPECT_EQ(cfg.indexer_q_heads, 4U);
    EXPECT_EQ(cfg.indexer_kv_heads, 1U);
    EXPECT_EQ(cfg.indexer_head_dim, 128U);
    EXPECT_EQ(cfg.indexer_budget, kQsaDefaultBudgetTokens);
    EXPECT_EQ(cfg.indexer_compress_ratio, kQsaDefaultCompressRatio);
    EXPECT_EQ(cfg.kv_codec, QsaKvCodec::Nvfp4Fwht256);
    EXPECT_EQ(cfg.sub_block_bytes, kKvSubBlock64KiB);
    EXPECT_EQ(kQsaDefaultIndexerQTile, 16U);

    const auto expect_invalid = [](const QsaConfig& bad) {
        EXPECT_EQ(validate_qsa_config(bad), WARP_ERR_INVALID_ARG);
        QsaKvBlockGeometry geom{.tokens_per_kv_block = 77U, .used_bytes_per_block = 999U};
        EXPECT_EQ(compute_qsa_kv_block_geometry(bad, geom), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(geom.tokens_per_kv_block, 0U);
        EXPECT_EQ(geom.used_bytes_per_block, 0U);
    };

    // rotary_dim > indexer_head_dim
    {
        QsaConfig bad = cfg;
        bad.rotary_dim = 144U;
        bad.mrope_section[0] = 24U;
        bad.mrope_section[1] = 24U;
        bad.mrope_section[2] = 24U;
        expect_invalid(bad);
    }
    // rotary_dim != 2 * sum(mrope_section)
    {
        QsaConfig bad = cfg;
        bad.mrope_section[2] = 9U;
        expect_invalid(bad);
    }
    // Interleaved mrope_section out of rotary_pairs bounds
    {
        QsaConfig bad = cfg;
        bad.mrope_section[0] = 10U;
        bad.mrope_section[1] = 12U; // 1 + 3*11 = 34 >= 32
        bad.mrope_section[2] = 10U;
        expect_invalid(bad);
        bad.mrope_interleaved = false;
        EXPECT_EQ(validate_qsa_config(bad), WARP_OK);
    }
    // indexer_kv_heads != 1
    {
        QsaConfig bad = cfg;
        bad.indexer_kv_heads = 2U;
        expect_invalid(bad);
    }
    // indexer_budget not divisible by indexer_compress_ratio
    {
        QsaConfig bad = cfg;
        bad.indexer_budget = 2050U;
        expect_invalid(bad);
    }
    // num_q_heads not divisible by num_kv_heads
    {
        QsaConfig bad = cfg;
        bad.num_q_heads = 15U;
        expect_invalid(bad);
    }
    // Invalid sub_block_bytes
    for (const uint32_t bad_blk : {0U, 8192U, 49152U, 131072U}) {
        QsaConfig bad = cfg;
        bad.sub_block_bytes = bad_blk;
        expect_invalid(bad);
    }
    // Invalid head_dim for NVFP4+FWHT256 (must be 256)
    {
        QsaConfig bad = cfg;
        bad.kv_codec = QsaKvCodec::Nvfp4Fwht256;
        bad.head_dim = 128U;
        expect_invalid(bad);
    }
    // Invalid non-finite or non-positive scalar parameters
    for (const float bad_f : {
             0.0F,
             -1.0F,
             std::numeric_limits<float>::quiet_NaN(),
             std::numeric_limits<float>::infinity(),
         }) {
        QsaConfig bad_theta = cfg;
        bad_theta.rope_theta = bad_f;
        expect_invalid(bad_theta);

        QsaConfig bad_scale = cfg;
        bad_scale.attn_scale = bad_f;
        expect_invalid(bad_scale);

        QsaConfig bad_eps = cfg;
        bad_eps.rms_norm_eps = bad_f;
        expect_invalid(bad_eps);
    }
    // Invalid enum encoding
    {
        QsaConfig bad = cfg;
        bad.kv_codec = std::bit_cast<QsaKvCodec>(uint8_t{99U});
        expect_invalid(bad);
    }
}

TEST(QsaHostTest, CCodecConversions) {
    QsaKvCodec codec = QsaKvCodec::Nvfp4Fwht256;
    EXPECT_TRUE(qsa_kv_codec_from_c(WARP_KV_CODEC_INT8, codec));
    EXPECT_EQ(codec, QsaKvCodec::Int8);
    EXPECT_EQ(qsa_kv_codec_to_c(codec), WARP_KV_CODEC_INT8);

    EXPECT_TRUE(qsa_kv_codec_from_c(WARP_KV_CODEC_NVFP4_FWHT256, codec));
    EXPECT_EQ(codec, QsaKvCodec::Nvfp4Fwht256);
    EXPECT_EQ(qsa_kv_codec_to_c(codec), WARP_KV_CODEC_NVFP4_FWHT256);

    EXPECT_FALSE(qsa_kv_codec_from_c(WARP_KV_CODEC_AUTO, codec));
    EXPECT_FALSE(qsa_kv_codec_from_c(WARP_KV_CODEC_BF16, codec));
}

TEST(QsaHostTest, UnifiedSubBlockGeometryAllCombosZeroOverlap) {
    constexpr std::array<QsaKvCodec, 2> kCodecs = {
        QsaKvCodec::Int8,
        QsaKvCodec::Nvfp4Fwht256,
    };
    constexpr std::array<uint32_t, 3> kSubBlocks = {
        kKvSubBlock16KiB,
        kKvSubBlock32KiB,
        kKvSubBlock64KiB,
    };

    for (const QsaKvCodec codec : kCodecs) {
        for (const uint32_t sub_block : kSubBlocks) {
            QsaConfig cfg{};
            cfg.kv_codec = codec;
            cfg.sub_block_bytes = sub_block;

            QsaKvBlockGeometry geom{};
            ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);
            verify_plane_intervals_disjoint_and_aligned(cfg, geom);

            // Spot-check first and last token of block 0 plus first token of block 1.
            QsaKvTokenLocation loc_first{};
            ASSERT_EQ(resolve_qsa_kv_token(cfg, 0U, loc_first), WARP_OK);
            EXPECT_EQ(loc_first.logical_block_idx, 0U);
            EXPECT_EQ(loc_first.tok_in_block, 0U);
            EXPECT_EQ(loc_first.group_in_block, 0U);
            EXPECT_EQ(loc_first.tok_in_group, 0U);
            EXPECT_EQ(loc_first.k_codes_byte_offset, geom.k_codes_offset);
            EXPECT_EQ(loc_first.v_codes_byte_offset, geom.v_codes_offset);
            EXPECT_EQ(loc_first.indexer_k_byte_offset, geom.indexer_k_offset);

            const uint32_t last_in_blk0 = geom.tokens_per_kv_block - 1U;
            QsaKvTokenLocation loc_last{};
            ASSERT_EQ(resolve_qsa_kv_token(cfg, last_in_blk0, loc_last), WARP_OK);
            EXPECT_EQ(loc_last.logical_block_idx, 0U);
            EXPECT_EQ(loc_last.tok_in_block, last_in_blk0);
            EXPECT_EQ(loc_last.group_in_block, geom.groups_per_kv_block - 1U);
            EXPECT_EQ(loc_last.tok_in_group, cfg.indexer_compress_ratio - 1U);
            EXPECT_LE(loc_last.k_codes_byte_offset + geom.k_code_bytes_per_token,
                      geom.v_codes_offset);
            EXPECT_LE(loc_last.v_codes_byte_offset + geom.k_code_bytes_per_token,
                      geom.k_scales_offset);

            QsaKvTokenLocation loc_blk1{};
            ASSERT_EQ(resolve_qsa_kv_token(cfg, geom.tokens_per_kv_block, loc_blk1), WARP_OK);
            EXPECT_EQ(loc_blk1.logical_block_idx, 1U);
            EXPECT_EQ(loc_blk1.tok_in_block, 0U);
            EXPECT_EQ(loc_blk1.group_in_block, 0U);
            EXPECT_EQ(loc_blk1.tok_in_group, 0U);
        }
    }
}

TEST(QsaHostTest, Exact64KiBGeometryAnd1MVramBudgets) {
    constexpr uint64_t kCtx1M = 1048576ULL;
    constexpr uint32_t kNumQsaLayers = 10U;
    constexpr double kInt8MaxGiB = 11.82;
    constexpr double kNvfp4MaxGiB = 7.13;

    // 1. INT8 (group-32 FP16 scales) + BF16 Indexer K @ 64 KiB
    {
        QsaConfig cfg{};
        cfg.kv_codec = QsaKvCodec::Int8;

        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);
        EXPECT_EQ(geom.kv_bytes_per_token, 1088U);
        EXPECT_EQ(geom.k_code_bytes_per_token, 512U);
        EXPECT_EQ(geom.k_scale_bytes_per_token, 32U);
        EXPECT_EQ(geom.k_global_scale_bytes_per_token, 0U);
        EXPECT_EQ(geom.indexer_k_bytes_per_group, 256U);
        EXPECT_EQ(geom.groups_per_kv_block, 14U);
        EXPECT_EQ(geom.tokens_per_kv_block, 56U);
        EXPECT_EQ(geom.k_codes_offset, 0U);
        EXPECT_EQ(geom.v_codes_offset, 28672U);
        EXPECT_EQ(geom.k_scales_offset, 57344U);
        EXPECT_EQ(geom.v_scales_offset, 59136U);
        EXPECT_EQ(geom.k_global_scales_offset, 0U);
        EXPECT_EQ(geom.v_global_scales_offset, 0U);
        EXPECT_EQ(geom.indexer_k_offset, 60928U);
        EXPECT_EQ(geom.used_bytes_per_block, 64512U);

        EXPECT_EQ(compute_qsa_kv_blocks_for_tokens(cfg, kCtx1M), 18725ULL);
        const uint64_t pages = compute_qsa_kv_vmm_pages(cfg, kNumQsaLayers, kCtx1M, 1U);
        const uint64_t bytes = compute_qsa_kv_vram_bytes(cfg, kNumQsaLayers, kCtx1M, 1U);
        EXPECT_EQ(pages, 5852ULL);
        EXPECT_EQ(bytes, pages * kVmmPageBytes);
        EXPECT_EQ(bytes % kVmmPageBytes, 0ULL);
        const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
        EXPECT_LT(gib, kInt8MaxGiB);
    }

    // 2. NVFP4 + FWHT256 + BF16 Indexer K @ 64 KiB
    {
        QsaConfig cfg{};
        cfg.kv_codec = QsaKvCodec::Nvfp4Fwht256;

        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);
        EXPECT_EQ(geom.kv_bytes_per_token, 592U);
        EXPECT_EQ(geom.k_code_bytes_per_token, 256U);
        EXPECT_EQ(geom.k_scale_bytes_per_token, 32U);
        EXPECT_EQ(geom.k_global_scale_bytes_per_token, 8U);
        EXPECT_EQ(geom.indexer_k_bytes_per_group, 256U);
        EXPECT_EQ(geom.groups_per_kv_block, 24U);
        EXPECT_EQ(geom.tokens_per_kv_block, 96U);
        EXPECT_EQ(geom.k_codes_offset, 0U);
        EXPECT_EQ(geom.v_codes_offset, 24576U);
        EXPECT_EQ(geom.k_scales_offset, 49152U);
        EXPECT_EQ(geom.v_scales_offset, 52224U);
        EXPECT_EQ(geom.k_global_scales_offset, 55296U);
        EXPECT_EQ(geom.v_global_scales_offset, 56064U);
        EXPECT_EQ(geom.indexer_k_offset, 56832U);
        EXPECT_EQ(geom.used_bytes_per_block, 62976U);

        EXPECT_EQ(compute_qsa_kv_blocks_for_tokens(cfg, kCtx1M), 10923ULL);
        const uint64_t pages = compute_qsa_kv_vmm_pages(cfg, kNumQsaLayers, kCtx1M, 1U);
        const uint64_t bytes = compute_qsa_kv_vram_bytes(cfg, kNumQsaLayers, kCtx1M, 1U);
        EXPECT_EQ(pages, 3414ULL);
        EXPECT_EQ(bytes, pages * kVmmPageBytes);
        const double gib = static_cast<double>(bytes) / static_cast<double>(kGiB);
        EXPECT_LT(gib, kNvfp4MaxGiB);
    }

    // 3. Zero / overflow guards
    const QsaConfig cfg{};
    EXPECT_EQ(compute_qsa_kv_blocks_for_tokens(cfg, 0ULL), 0ULL);
    EXPECT_EQ(compute_qsa_kv_vmm_pages(cfg, 0U, kCtx1M, 1U), 0ULL);
    EXPECT_EQ(compute_qsa_kv_vmm_pages(cfg, kNumQsaLayers, 0ULL, 1U), 0ULL);
    EXPECT_EQ(compute_qsa_kv_vmm_pages(cfg, kNumQsaLayers, kCtx1M, 0U), 0ULL);
    EXPECT_EQ(compute_qsa_kv_vram_bytes(cfg, kNumQsaLayers, std::numeric_limits<uint64_t>::max(),
                                        1000000U),
              0ULL);
}

TEST(QsaHostTest, ScratchPlanFitsWithinVaScratchAt1MContext) {
    const QsaConfig cfg{};
    constexpr uint32_t kCtx1M = 1048576U;
    constexpr uint32_t kSmCount36 = 36U;
    constexpr uint32_t kSmCount170 = 170U;
    constexpr size_t kTransientVaScratchBytes = 216ULL * kMiB;

    const auto check_phase_disjoint = [](const std::vector<std::pair<size_t, size_t>>& raw_slices,
                                         size_t total_bytes) {
        std::vector<std::pair<size_t, size_t>> slices;
        for (const auto& [off, sz] : raw_slices) {
            if (sz == 0U) {
                continue;
            }
            EXPECT_EQ(off % kQsaScratchAlignBytes, 0U);
            EXPECT_EQ(sz % kQsaScratchAlignBytes, 0U);
            EXPECT_LE(off + sz, total_bytes);
            slices.emplace_back(off, off + sz);
        }
        std::ranges::sort(slices);
        for (size_t i = 1U; i < slices.size(); ++i) {
            EXPECT_LE(slices[i - 1U].second, slices[i].first);
        }
    };

    const auto check_plan = [&](uint32_t q_len, uint32_t max_kv_len, uint32_t sm_count,
                                uint32_t q_tile, QsaScratchPlan& plan) {
        ASSERT_EQ(plan_qsa_scratch(cfg, q_len, max_kv_len, sm_count, plan, q_tile), WARP_OK);
        EXPECT_EQ(compute_qsa_scratch_bytes(cfg, q_len, max_kv_len, sm_count, q_tile),
                  plan.total_scratch_bytes);
        EXPECT_EQ(plan.indexer_q_tile, std::min(q_len, q_tile));
        EXPECT_EQ(plan.max_groups, max_kv_len / cfg.indexer_compress_ratio);
        EXPECT_EQ(plan.max_selected_tokens, kQsaDefaultMaxSelectedTokens);
        EXPECT_EQ(plan.total_scratch_bytes % kQsaScratchAlignBytes, 0U);
        EXPECT_EQ(plan.stage_union_offset % kQsaScratchAlignBytes, 0U);
        EXPECT_LT(plan.total_scratch_bytes, kVaScratchBytes);

        // Persistent per-call outputs occupy [0 .. stage_union_offset).
        EXPECT_EQ(plan.selected_indices_offset, 0U);
        EXPECT_EQ(plan.selected_counts_offset, plan.selected_indices_bytes);
        EXPECT_EQ(plan.stage_union_offset,
                  plan.selected_counts_offset + plan.selected_counts_bytes);

        // Phase 1 (Indexer) and Phase 2 (Sparse-Attn split-KV) overlay at stage_union_offset.
        const size_t phase1_bytes = plan.indexer_scores_bytes + plan.topk_scratch_bytes;
        const size_t phase2_bytes = plan.partial_o_bytes + plan.partial_lse_bytes;
        EXPECT_EQ(plan.total_scratch_bytes,
                  plan.stage_union_offset + std::max(phase1_bytes, phase2_bytes));

        if (plan.max_groups > 0U) {
            EXPECT_EQ(plan.topk_q_tile, std::min(plan.indexer_q_tile, kQsaMaxTopkConcurrentRows));
            EXPECT_EQ(plan.indexer_scores_offset, plan.stage_union_offset);
            EXPECT_EQ(plan.topk_scratch_offset,
                      plan.stage_union_offset + plan.indexer_scores_bytes);
            EXPECT_EQ(plan.topk_scratch_bytes,
                      static_cast<size_t>(plan.topk_q_tile) * plan.topk_row_stride_bytes);
            // Single-buffer radix top-k capacity: >= max_groups * sizeof(uint32_t) per row.
            const size_t min_radix_per_row =
                static_cast<size_t>(plan.max_groups) * sizeof(uint32_t);
            EXPECT_GE(plan.topk_row_stride_bytes, min_radix_per_row);
            EXPECT_EQ(plan.topk_scratch_bytes,
                      static_cast<size_t>(plan.topk_q_tile) * plan.topk_row_stride_bytes);
        } else {
            EXPECT_EQ(plan.topk_q_tile, 0U);
            EXPECT_EQ(plan.topk_row_stride_bytes, 0U);
            EXPECT_EQ(plan.indexer_scores_offset, 0U);
            EXPECT_EQ(plan.topk_scratch_offset, 0U);
        }

        if (plan.num_splits > 1U) {
            EXPECT_EQ(plan.partial_o_offset, plan.stage_union_offset);
            EXPECT_EQ(plan.partial_lse_offset, plan.stage_union_offset + plan.partial_o_bytes);
        } else {
            EXPECT_EQ(plan.partial_o_offset, 0U);
            EXPECT_EQ(plan.partial_lse_offset, 0U);
        }

        // Verify strict 256 B alignment and disjointness within Phase 1 and within Phase 2.
        check_phase_disjoint(
            {
                {plan.selected_indices_offset, plan.selected_indices_bytes},
                {plan.selected_counts_offset, plan.selected_counts_bytes},
                {plan.indexer_scores_offset, plan.indexer_scores_bytes},
                {plan.topk_scratch_offset, plan.topk_scratch_bytes},
            },
            plan.total_scratch_bytes);
        check_phase_disjoint(
            {
                {plan.selected_indices_offset, plan.selected_indices_bytes},
                {plan.selected_counts_offset, plan.selected_counts_bytes},
                {plan.partial_o_offset, plan.partial_o_bytes},
                {plan.partial_lse_offset, plan.partial_lse_bytes},
            },
            plan.total_scratch_bytes);
    };

    // Decode (q_len=1), Verify (q_len=8), and Chunked Prefill (q_len=512) at 1M ctx across Q tiles
    for (const uint32_t q_tile : {16U, 32U, 64U}) {
        QsaScratchPlan p_dec{};
        QsaScratchPlan p_ver{};
        QsaScratchPlan p_pre{};
        QsaScratchPlan p_big_gpu{};
        check_plan(1U, kCtx1M, kSmCount36, q_tile, p_dec);
        check_plan(8U, kCtx1M, kSmCount36, q_tile, p_ver);
        check_plan(512U, kCtx1M, kSmCount36, q_tile, p_pre);
        check_plan(512U, kCtx1M, kSmCount170, q_tile, p_big_gpu);

        // B/NT-invariant split-KV: identical split factor for q_len=1, q_len=8, and q_len=512.
        EXPECT_EQ(p_dec.num_splits, 8U);
        EXPECT_EQ(p_ver.num_splits, 8U);
        EXPECT_EQ(p_pre.num_splits, 8U);
        EXPECT_EQ(p_big_gpu.num_splits, 8U);

        if (q_tile == kQsaDefaultIndexerQTile) {
            // Default q_tile = 16: < 70 MiB, leaving > 145 MiB of 216 MiB transient VA_Scratch.
            EXPECT_LT(p_pre.total_scratch_bytes, 70ULL * kMiB);
            EXPECT_GT(kTransientVaScratchBytes - p_pre.total_scratch_bytes, 145ULL * kMiB);
        }
        if (q_tile == 64U) {
            // q_tile = 64: overlaid footprint <= 140 MiB (down from 196.4 MiB un-overlaid).
            EXPECT_LE(p_pre.total_scratch_bytes, 140ULL * kMiB);
        }
    }

    // Small context (< compress_ratio): 0 complete groups, num_splits == 1, no partial O/LSE.
    QsaScratchPlan p_tiny{};
    check_plan(3U, 3U, kSmCount36, 32U, p_tiny);
    EXPECT_EQ(p_tiny.max_groups, 0U);
    EXPECT_EQ(p_tiny.indexer_scores_bytes, 0U);
    EXPECT_EQ(p_tiny.topk_scratch_bytes, 0U);
    EXPECT_EQ(p_tiny.num_splits, 1U);
    EXPECT_EQ(p_tiny.partial_o_bytes, 0U);
    EXPECT_EQ(p_tiny.partial_lse_bytes, 0U);
    EXPECT_GT(p_tiny.selected_indices_bytes, 0U);

    // Invalid args return 0 / WARP_ERR_INVALID_ARG.
    QsaScratchPlan bad_plan{};
    EXPECT_EQ(plan_qsa_scratch(cfg, 0U, kCtx1M, kSmCount36, bad_plan), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(plan_qsa_scratch(cfg, 1U, 0U, kSmCount36, bad_plan), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(plan_qsa_scratch(cfg, 1U, kCtx1M, 0U, bad_plan), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(plan_qsa_scratch(cfg, 1U, kCtx1M, kSmCount36, bad_plan, 0U), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_qsa_scratch_bytes(cfg, 0U, kCtx1M, kSmCount36), 0U);
}

TEST(QsaHostTest, TailStateLayoutAndSizing) {
    const QsaConfig cfg{};
    QsaTailStateLayout layout{};
    ASSERT_EQ(compute_qsa_tail_state_layout(cfg, layout), WARP_OK);

    EXPECT_EQ(layout.max_tail_tokens, kQsaMaxTailTokens);
    EXPECT_EQ(layout.rollback_staging_tokens, kQsaMaxTailTokens + kQsaMaxSpecWindow);
    EXPECT_EQ(layout.token_entry_floats, 192U); // 128 (k) + 32 (cos) + 32 (sin)
    EXPECT_EQ(layout.token_entry_bytes, 768U);
    EXPECT_EQ(layout.header_offset, 0U);
    EXPECT_EQ(layout.live_tail_offset, 16U);
    EXPECT_EQ(layout.live_tail_offset % kQsaPlaneAlignBytes, 0U);
    EXPECT_EQ(layout.rollback_staging_offset, 16U + (3U * 768U));
    EXPECT_EQ(layout.rollback_staging_offset % kQsaPlaneAlignBytes, 0U);
    // Raw = 16 + 3*768 + 11*768 = 10,768 -> aligned up to 256 B = 11,008 B.
    EXPECT_EQ(layout.bytes_per_slot_layer, 11008U);
    EXPECT_EQ(layout.bytes_per_slot_layer % kQsaScratchAlignBytes, 0U);

    EXPECT_EQ(compute_qsa_tail_state_bytes(cfg, 1U), 11008U);
    EXPECT_EQ(compute_qsa_tail_state_bytes(cfg, 16U, 10U), 16U * 10U * 11008U);

    // Invalid args
    EXPECT_EQ(compute_qsa_tail_state_layout(cfg, layout, 0U), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_qsa_tail_state_layout(cfg, layout, kQsaMaxSpecWindow + 1U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_qsa_tail_state_bytes(cfg, 0U), 0U);
    EXPECT_EQ(compute_qsa_tail_state_bytes(cfg, 4U, 0U), 0U);
}

TEST(QsaHostTest, GroupPlanVerifyBoundariesAndRollbackInvariance) {
    constexpr uint32_t kRatio = kQsaDefaultCompressRatio;
    constexpr uint32_t kBudget = kQsaDefaultBudgetTokens;

    // Concrete boundary crossing test: past_kv_len=2 (tail=2), NT=8 -> crosses groups 0 and 1.
    QsaGroupPlan plan{};
    ASSERT_EQ(compute_qsa_group_plan(2U, 8U, kRatio, kBudget, plan), WARP_OK);
    EXPECT_EQ(plan.new_kv_len, 10U);
    EXPECT_EQ(plan.initial_complete_groups, 0U);
    EXPECT_EQ(plan.initial_tail_len, 2U);
    EXPECT_EQ(plan.final_complete_groups, 2U);
    EXPECT_EQ(plan.final_tail_len, 2U);
    EXPECT_EQ(plan.newly_completed_groups, 2U);
    EXPECT_EQ(plan.topk_groups, kQsaDefaultTopKGroups);
    EXPECT_EQ(plan.max_selected_tokens, kQsaDefaultMaxSelectedTokens);
    EXPECT_FALSE(plan.prefix_group_aligned);

    std::vector<QsaVerifyQueryBoundary> bounds;
    ASSERT_EQ(compute_qsa_verify_boundaries(2U, 8U, kRatio, kBudget, bounds), WARP_OK);
    ASSERT_EQ(bounds.size(), 8U);
    // Query 0 (pos=2): 0 groups + 3 tail [0..2]
    EXPECT_EQ(bounds[0].q_pos, 2U);
    EXPECT_EQ(bounds[0].eligible_complete_groups, 0U);
    EXPECT_EQ(bounds[0].tail_start_pos, 0U);
    EXPECT_EQ(bounds[0].tail_count, 3U);
    EXPECT_FALSE(bounds[0].completes_group);
    EXPECT_EQ(bounds[0].total_selected_tokens, 3U);
    // Query 1 (pos=3): completes group 0, tail=0
    EXPECT_EQ(bounds[1].q_pos, 3U);
    EXPECT_EQ(bounds[1].eligible_complete_groups, 1U);
    EXPECT_EQ(bounds[1].tail_count, 0U);
    EXPECT_TRUE(bounds[1].completes_group);
    EXPECT_EQ(bounds[1].completed_group_idx, 0U);
    EXPECT_EQ(bounds[1].total_selected_tokens, 4U);
    // Query 5 (pos=7): completes group 1, tail=0
    EXPECT_EQ(bounds[5].q_pos, 7U);
    EXPECT_EQ(bounds[5].eligible_complete_groups, 2U);
    EXPECT_EQ(bounds[5].tail_count, 0U);
    EXPECT_TRUE(bounds[5].completes_group);
    EXPECT_EQ(bounds[5].completed_group_idx, 1U);
    // Query 7 (pos=9): 2 groups + 2 tail [8..9]
    EXPECT_EQ(bounds[7].q_pos, 9U);
    EXPECT_EQ(bounds[7].tail_start_pos, 8U);
    EXPECT_EQ(bounds[7].tail_count, 2U);

    // Compact selected_indices invariant when kv_len < budget: tail tokens sit immediately after
    // complete groups within [0 .. total_selected_tokens), so split-KV over
    // active_selected = min(max_kv_len, max_selected) never skips tail tokens.
    for (const auto& b : bounds) {
        const uint32_t kv_len = b.q_pos + 1U;
        EXPECT_EQ(b.total_selected_tokens, (b.selected_complete_groups * kRatio) + b.tail_count);
        EXPECT_EQ(b.total_selected_tokens, kv_len);
        EXPECT_LE(b.total_selected_tokens, std::min(kv_len, plan.max_selected_tokens));
        EXPECT_EQ(b.total_selected_tokens + b.pad_tokens, plan.max_selected_tokens);
    }

    // Budget saturation beyond 2,048 tokens: up to 2,051 attended tokens (2,048 + 3 tail).
    ASSERT_EQ(compute_qsa_verify_boundaries(4094U, 4U, kRatio, kBudget, bounds), WARP_OK);
    EXPECT_EQ(bounds[0].q_pos, 4094U);
    EXPECT_EQ(bounds[0].eligible_complete_groups, 1023U);
    EXPECT_EQ(bounds[0].selected_complete_groups, 512U);
    EXPECT_EQ(bounds[0].tail_start_pos, 4092U);
    EXPECT_EQ(bounds[0].tail_count, 3U);
    EXPECT_EQ(bounds[0].total_selected_tokens, 2051U);
    EXPECT_EQ(bounds[0].pad_tokens, 0U);

    EXPECT_EQ(bounds[1].q_pos, 4095U);
    EXPECT_EQ(bounds[1].eligible_complete_groups, 1024U);
    EXPECT_EQ(bounds[1].selected_complete_groups, 512U);
    EXPECT_EQ(bounds[1].tail_count, 0U);
    EXPECT_TRUE(bounds[1].completes_group);
    EXPECT_EQ(bounds[1].completed_group_idx, 1023U);
    EXPECT_EQ(bounds[1].total_selected_tokens, 2048U);
    EXPECT_EQ(bounds[1].pad_tokens, 3U);

    // Exhaustive rollback invariance across all initial tails (0..3), NT (1..8), accept (0..NT).
    constexpr uint32_t kBaseGroups = 250U;
    for (uint32_t init_tail = 0U; init_tail < kRatio; ++init_tail) {
        const uint32_t past_kv = (kBaseGroups * kRatio) + init_tail;
        for (uint32_t nt = 1U; nt <= kQsaMaxSpecWindow; ++nt) {
            std::vector<QsaVerifyQueryBoundary> verify_b;
            ASSERT_EQ(compute_qsa_verify_boundaries(past_kv, nt, kRatio, kBudget, verify_b),
                      WARP_OK);
            ASSERT_EQ(verify_b.size(), nt);

            // Simulate staging buffer containing exact token positions [past_kv - init_tail ..
            // past_kv + nt - 1].
            std::vector<uint32_t> staging_positions;
            for (uint32_t p = past_kv - init_tail; p < past_kv + nt; ++p) {
                staging_positions.push_back(p);
            }

            for (uint32_t accept = 0U; accept <= nt; ++accept) {
                QsaRollbackState rb{};
                ASSERT_EQ(compute_qsa_rollback_state(past_kv, nt, accept, kRatio, rb), WARP_OK);

                const uint32_t expected_kv = past_kv + accept;
                EXPECT_EQ(rb.committed_kv_len, expected_kv);
                EXPECT_EQ(rb.committed_complete_groups, expected_kv / kRatio);
                EXPECT_EQ(rb.committed_tail_len, expected_kv % kRatio);
                EXPECT_EQ(rb.rolled_back_tokens, nt - accept);
                EXPECT_EQ(rb.tail_token_start_pos, rb.committed_complete_groups * kRatio);

                // Every restored tail token from staging must match exact causal positions.
                ASSERT_LE(rb.staging_tail_start_idx + rb.committed_tail_len,
                          staging_positions.size());
                for (uint32_t t = 0U; t < rb.committed_tail_len; ++t) {
                    EXPECT_EQ(staging_positions[rb.staging_tail_start_idx + t],
                              rb.tail_token_start_pos + t);
                }

                // Equivalence to incremental single-token decode of `accept` steps.
                if (accept > 0U) {
                    QsaGroupPlan direct{};
                    ASSERT_EQ(compute_qsa_group_plan(past_kv, accept, kRatio, kBudget, direct),
                              WARP_OK);
                    EXPECT_EQ(rb.committed_complete_groups, direct.final_complete_groups);
                    EXPECT_EQ(rb.committed_tail_len, direct.final_tail_len);
                } else {
                    EXPECT_EQ(rb.staging_tail_start_idx, 0U);
                    EXPECT_EQ(rb.committed_tail_len, init_tail);
                }
            }
        }
    }

    // Rollback invalid inputs
    QsaRollbackState bad_rb{};
    EXPECT_EQ(compute_qsa_rollback_state(10U, 0U, 0U, kRatio, bad_rb), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_qsa_rollback_state(10U, kQsaMaxSpecWindow + 1U, 0U, kRatio, bad_rb),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_qsa_rollback_state(10U, 4U, 5U, kRatio, bad_rb), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        compute_qsa_rollback_state(std::numeric_limits<uint32_t>::max(), 1U, 0U, kRatio, bad_rb),
        WARP_ERR_INVALID_ARG);
}

TEST(QsaHostTest, PrefixCacheAlignmentAndQOffset) {
    QsaConfig nvfp4_cfg{};
    nvfp4_cfg.kv_codec = QsaKvCodec::Nvfp4Fwht256; // 96 tokens/block = 24 groups
    EXPECT_TRUE(is_qsa_prefix_aligned(nvfp4_cfg, 0ULL));
    EXPECT_TRUE(is_qsa_prefix_aligned(nvfp4_cfg, 96ULL));
    EXPECT_TRUE(is_qsa_prefix_aligned(nvfp4_cfg, 9600ULL));
    EXPECT_FALSE(is_qsa_prefix_aligned(nvfp4_cfg, 4ULL));
    EXPECT_FALSE(is_qsa_prefix_aligned(nvfp4_cfg, 95ULL));
    EXPECT_FALSE(is_qsa_prefix_aligned(nvfp4_cfg, 97ULL));

    QsaConfig int8_cfg{};
    int8_cfg.kv_codec = QsaKvCodec::Int8; // 56 tokens/block = 14 groups
    EXPECT_TRUE(is_qsa_prefix_aligned(int8_cfg, 56ULL));
    EXPECT_TRUE(is_qsa_prefix_aligned(int8_cfg, 560ULL));
    EXPECT_FALSE(is_qsa_prefix_aligned(int8_cfg, 64ULL));

    // PrefixCache hit at q_offset = 192 (2 NVFP4 blocks): initial tail is guaranteed 0.
    QsaGroupPlan plan{};
    ASSERT_EQ(compute_qsa_group_plan(192U, 512U, nvfp4_cfg.indexer_compress_ratio,
                                     nvfp4_cfg.indexer_budget, plan),
              WARP_OK);
    EXPECT_TRUE(plan.prefix_group_aligned);
    EXPECT_EQ(plan.initial_complete_groups, 48U);
    EXPECT_EQ(plan.initial_tail_len, 0U);
    EXPECT_EQ(plan.newly_completed_groups, 128U);
    EXPECT_EQ(plan.final_tail_len, 0U);
}

TEST(QsaHostTest, MropeInvFreqAndAxisMap) {
    const QsaConfig cfg{};
    std::vector<float> inv_freq;
    ASSERT_EQ(compute_mrope_inv_freq(cfg, inv_freq), WARP_OK);
    ASSERT_EQ(inv_freq.size(), 32U);

    EXPECT_FLOAT_EQ(inv_freq[0], 1.0F);
    for (size_t i = 0U; i < inv_freq.size(); ++i) {
        const double expected = std::pow(10000000.0, (-2.0 * static_cast<double>(i)) / 64.0);
        EXPECT_NEAR(inv_freq[i], static_cast<float>(expected), 1.0e-7F);
        if (i > 0U) {
            EXPECT_LT(inv_freq[i], inv_freq[i - 1U]);
        }
    }

    // Interleaved [11, 11, 10] axis assignment:
    // T = 0,3,6,...,30 (11); H = 1,4,7,...,31 (11); W = 2,5,8,...,29 (10).
    std::vector<uint8_t> axis_map;
    ASSERT_EQ(compute_mrope_axis_map(cfg, axis_map), WARP_OK);
    ASSERT_EQ(axis_map.size(), 32U);

    std::array<uint32_t, 3> counts = {0U, 0U, 0U};
    for (size_t i = 0U; i < axis_map.size(); ++i) {
        ASSERT_LT(axis_map[i], 3U);
        counts[axis_map[i]] += 1U;
        if (i < 30U) {
            EXPECT_EQ(axis_map[i], static_cast<uint8_t>(i % 3U));
        }
    }
    EXPECT_EQ(axis_map[30], 0U);
    EXPECT_EQ(axis_map[31], 1U);
    EXPECT_EQ(counts[0], 11U);
    EXPECT_EQ(counts[1], 11U);
    EXPECT_EQ(counts[2], 10U);

    // Non-interleaved contiguous [11, 11, 10]
    QsaConfig contig_cfg = cfg;
    contig_cfg.mrope_interleaved = false;
    ASSERT_EQ(compute_mrope_axis_map(contig_cfg, axis_map), WARP_OK);
    ASSERT_EQ(axis_map.size(), 32U);
    for (size_t i = 0U; i < 11U; ++i) {
        EXPECT_EQ(axis_map[i], 0U);
    }
    for (size_t i = 11U; i < 22U; ++i) {
        EXPECT_EQ(axis_map[i], 1U);
    }
    for (size_t i = 22U; i < 32U; ++i) {
        EXPECT_EQ(axis_map[i], 2U);
    }
}

} // namespace
} // namespace warp::qsa
