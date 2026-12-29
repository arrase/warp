#include "warp/hc/hc.hpp"
#include "warp/hc/hc_types.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace warp::hc {
namespace {

TEST(HcHostTest, DefaultsAndGpuMetaPodInvariants) {
    static_assert(sizeof(LayerTapGpuMeta) == 16U);
    static_assert(alignof(LayerTapGpuMeta) == 16U);
    static_assert(std::is_trivially_copyable_v<LayerTapGpuMeta>);

    const HcConfig hc{};
    EXPECT_EQ(hc.hc_count, 4U);
    EXPECT_EQ(hc.hidden_size, 2048U);
    EXPECT_EQ(hc.hc_lowrank, 256U);
    EXPECT_FLOAT_EQ(hc.rms_norm_eps, 1.0e-6F);
    EXPECT_EQ(hc.small_m_max_tokens, 4U);

    const LayerTapConfig tap{};
    EXPECT_EQ(tap.num_tap_layers, 5U);
    EXPECT_EQ(tap.hidden_size, 2048U);
    EXPECT_EQ(tap.prefill_lane_capacity, 2048U);
    EXPECT_EQ(tap.decode_lane_capacity, 64U);
    EXPECT_EQ(tap.tap_layers[0], 20U);
    EXPECT_EQ(tap.tap_layers[1], 24U);
    EXPECT_EQ(tap.tap_layers[2], 28U);
    EXPECT_EQ(tap.tap_layers[3], 32U);
    EXPECT_EQ(tap.tap_layers[4], 36U);

    const LayerTapGpuMeta meta{};
    EXPECT_EQ(meta.min_pos, 0);
    EXPECT_EQ(meta.ctx_rows, 0);
    EXPECT_EQ(meta.prefill_len, 0);
    EXPECT_EQ(meta.decode_rows, 0);
}

TEST(HcHostTest, ValidateHcConfigAndLowrankParameterization) {
    const HcConfig base{};
    EXPECT_EQ(validate_hc_config(base), WARP_OK);

    for (const uint32_t lowrank : {64U, 256U, 320U}) {
        HcConfig cfg = base;
        cfg.hc_lowrank = lowrank;
        EXPECT_EQ(validate_hc_config(cfg), WARP_OK) << "lowrank=" << lowrank;
    }

    {
        HcConfig cfg = base;
        cfg.hc_count = 1U;
        cfg.small_m_max_tokens = 0U;
        EXPECT_EQ(validate_hc_config(cfg), WARP_OK);
    }
    {
        HcConfig cfg = base;
        cfg.hc_count = kHcMaxStreams;
        EXPECT_EQ(validate_hc_config(cfg), WARP_OK);
    }

    const auto expect_invalid = [](const HcConfig& bad) {
        EXPECT_EQ(validate_hc_config(bad), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(compute_hc_stream_bytes(bad, 8LL), 0U);
        HcScratchPlan plan{.total_bytes = 512U};
        EXPECT_EQ(compute_hc_scratch_plan(bad, 8LL, false, plan), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(plan.total_bytes, 0U);
    };

    {
        HcConfig bad = base;
        bad.hc_count = 0U;
        expect_invalid(bad);
    }
    {
        HcConfig bad = base;
        bad.hc_count = kHcMaxStreams + 1U;
        expect_invalid(bad);
    }
    {
        HcConfig bad = base;
        bad.hidden_size = 0U;
        expect_invalid(bad);
    }
    {
        HcConfig bad = base;
        bad.hidden_size = 13U;
        expect_invalid(bad);
    }
    {
        HcConfig bad = base;
        bad.hc_count = 4U;
        bad.hidden_size = 0x40000000U;
        expect_invalid(bad);
    }
    {
        HcConfig bad = base;
        bad.hc_lowrank = 0U;
        expect_invalid(bad);
    }
    const std::array<float, 5U> bad_eps_values = {
        0.0F,
        -1.0e-6F,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (const float bad_eps : bad_eps_values) {
        HcConfig bad = base;
        bad.rms_norm_eps = bad_eps;
        expect_invalid(bad);
    }
}

TEST(HcHostTest, StreamBytes64BitNoSigned32BitOverflow) {
    constexpr size_t kTwoGiB = size_t{1} << 31U;
    constexpr size_t kFourGiB = size_t{1} << 32U;
    constexpr auto kMaxInt32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());

    const HcConfig cfg{};

    // 4 * 2048 * 2 = 16,384 B/token (BF16).
    EXPECT_EQ(compute_hc_stream_bytes(cfg, 1LL), 16384U);

    // T = 131,072: BF16 reaches 2 GiB (2^31 > INT32_MAX); T = 262,144 reaches 4 GiB (> UINT32_MAX).
    const size_t bf16_128k = compute_hc_stream_bytes(cfg, 131072LL);
    const size_t bf16_256k = compute_hc_stream_bytes(cfg, 262144LL);
    EXPECT_EQ(bf16_128k, kTwoGiB);
    EXPECT_GT(bf16_128k, kMaxInt32);
    EXPECT_GT(compute_hc_stream_bytes(cfg, 131073LL), kTwoGiB);
    EXPECT_EQ(bf16_256k, kFourGiB);
    EXPECT_GT(bf16_256k, static_cast<size_t>(std::numeric_limits<uint32_t>::max()));

    // Invalid token counts and multiplication overflow return 0.
    EXPECT_EQ(compute_hc_stream_bytes(cfg, 0LL), 0U);
    EXPECT_EQ(compute_hc_stream_bytes(cfg, -4LL), 0U);
    EXPECT_EQ(compute_hc_stream_bytes(cfg, std::numeric_limits<int64_t>::max()), 0U);
}

TEST(HcHostTest, ScratchPlanDisjointAcrossTokenCountsAndLowranks) {
    constexpr std::array<int64_t, 10U> kTokenCounts = {
        1LL, 8LL, 129LL, 512LL, 2048LL, 2049LL, 4096LL, 8192LL, 65536LL, 131072LL,
    };

    for (const uint32_t lowrank : {256U, 320U}) {
        HcConfig cfg{};
        cfg.hc_lowrank = lowrank;

        for (const int64_t tokens : kTokenCounts) {
            for (const bool with_pong : {false, true}) {
                for (const bool with_quant : {false, true}) {
                    HcScratchPlan plan{};
                    ASSERT_EQ(compute_hc_scratch_plan(cfg, tokens, with_pong, plan, with_quant),
                              WARP_OK)
                        << "lowrank=" << lowrank << " tokens=" << tokens
                        << " with_pong=" << with_pong << " with_quant=" << with_quant;
                    EXPECT_EQ(verify_hc_scratch_disjoint(plan), WARP_OK);

                    const auto t = static_cast<size_t>(tokens);
                    EXPECT_EQ(plan.hyper_normed_bytes, t * 4U * 2048U * sizeof(uint16_t));
                    EXPECT_EQ(plan.mix_down_bytes, t * lowrank * sizeof(uint16_t));
                    EXPECT_EQ(plan.mix_up_bytes, t * 4U * 2048U * sizeof(uint16_t));
                    EXPECT_EQ(plan.injection_weights_bytes, t * 4U * sizeof(float));
                    EXPECT_EQ(plan.block_input_bytes, t * 2048U * sizeof(uint16_t));
                    if (with_pong) {
                        EXPECT_EQ(plan.hyper_pong_bytes, compute_hc_stream_bytes(cfg, tokens));
                        EXPECT_GT(plan.hyper_pong_offset, plan.block_input_offset);
                    } else {
                        EXPECT_EQ(plan.hyper_pong_offset, 0U);
                        EXPECT_EQ(plan.hyper_pong_bytes, 0U);
                    }
                    if (with_quant) {
                        constexpr size_t kHcHidden = size_t{4} * size_t{2048};
                        EXPECT_EQ(plan.quant_act_bytes, t * kHcHidden);
                        EXPECT_EQ(plan.quant_scales_bytes, kHcScratchAlignBytes + 1024U);
                        EXPECT_GT(plan.quant_act_offset, plan.block_input_offset);
                        EXPECT_GT(plan.quant_scales_offset, plan.quant_act_offset);
                    } else {
                        EXPECT_EQ(plan.quant_act_offset, 0U);
                        EXPECT_EQ(plan.quant_act_bytes, 0U);
                        EXPECT_EQ(plan.quant_scales_offset, 0U);
                        EXPECT_EQ(plan.quant_scales_bytes, 0U);
                    }
                    EXPECT_EQ(plan.total_bytes % kHcScratchAlignBytes, 0U);
                }
            }
        }
    }

    // Verify FP8 quant_act sizing when hc_lowrank > hc_hidden.
    {
        HcConfig narrow_cfg{};
        narrow_cfg.hc_count = 1U;
        narrow_cfg.hidden_size = 128U;
        narrow_cfg.hc_lowrank = 320U; // > hc_hidden = 128
        HcScratchPlan p_narrow{};
        ASSERT_EQ(compute_hc_scratch_plan(narrow_cfg, 5LL, false, p_narrow, true), WARP_OK);
        EXPECT_EQ(verify_hc_scratch_disjoint(p_narrow), WARP_OK);
        EXPECT_EQ(p_narrow.quant_act_bytes, 5U * 320U);
        EXPECT_EQ(p_narrow.quant_scales_bytes, kHcScratchAlignBytes + 1024U);
    }

    // Parameterized hc_lowrank=320 increases mix_down_bytes strictly by T * 64 * 2 over 256.
    HcConfig cfg_256{};
    cfg_256.hc_lowrank = 256U;
    HcConfig cfg_320{};
    cfg_320.hc_lowrank = 320U;
    HcScratchPlan plan_256{};
    HcScratchPlan plan_320{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg_256, 2049LL, false, plan_256), WARP_OK);
    ASSERT_EQ(compute_hc_scratch_plan(cfg_320, 2049LL, false, plan_320), WARP_OK);
    EXPECT_EQ(plan_320.mix_down_bytes - plan_256.mix_down_bytes,
              size_t{2049} * size_t{64} * sizeof(uint16_t));

    // At T = 131,072, offsets cleanly exceed 2^31 and total_bytes exceeds 2^32.
    HcScratchPlan plan_128k{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg_256, 131072LL, true, plan_128k), WARP_OK);
    EXPECT_GT(plan_128k.mix_up_offset, size_t{1} << 31U);
    EXPECT_GT(plan_128k.total_bytes, size_t{1} << 32U);

    // Invalid token count or overflow zeros output.
    HcScratchPlan bad_plan{.total_bytes = 256U};
    EXPECT_EQ(compute_hc_scratch_plan(cfg_256, 0LL, false, bad_plan), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad_plan.total_bytes, 0U);

    bad_plan.total_bytes = 256U;
    EXPECT_EQ(compute_hc_scratch_plan(cfg_256, -10LL, true, bad_plan), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad_plan.total_bytes, 0U);

    bad_plan.total_bytes = 256U;
    EXPECT_EQ(
        compute_hc_scratch_plan(cfg_256, std::numeric_limits<int64_t>::max(), false, bad_plan),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad_plan.total_bytes, 0U);
}

TEST(HcHostTest, VerifyHcScratchDisjointRedControls) {
    const HcConfig cfg{};
    HcScratchPlan valid{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg, 2049LL, true, valid), WARP_OK);
    ASSERT_EQ(verify_hc_scratch_disjoint(valid), WARP_OK);

    // Empty / default plan rejected.
    EXPECT_EQ(verify_hc_scratch_disjoint(HcScratchPlan{}), WARP_ERR_INVALID_ARG);

    // Simulated fixed-2048 stride tail aliasing (mix_down starts inside hyper_normed).
    {
        HcScratchPlan aliased = valid;
        aliased.mix_down_offset =
            aliased.hyper_normed_offset + (size_t{2048} * size_t{4} * size_t{2048} * size_t{2});
        EXPECT_EQ(verify_hc_scratch_disjoint(aliased), WARP_ERR_INVALID_ARG);
    }
    // Identical offsets for distinct buffers.
    {
        HcScratchPlan overlap = valid;
        overlap.mix_up_offset = overlap.hyper_normed_offset;
        EXPECT_EQ(verify_hc_scratch_disjoint(overlap), WARP_ERR_INVALID_ARG);
    }
    // Optional hyper_pong overlapping block_input.
    {
        HcScratchPlan overlap = valid;
        overlap.hyper_pong_offset = overlap.block_input_offset;
        EXPECT_EQ(verify_hc_scratch_disjoint(overlap), WARP_ERR_INVALID_ARG);
    }
    // Misaligned slice offset.
    {
        HcScratchPlan misaligned = valid;
        misaligned.injection_weights_offset += 128U;
        EXPECT_EQ(verify_hc_scratch_disjoint(misaligned), WARP_ERR_INVALID_ARG);
    }
    // Slice running past total_bytes.
    {
        HcScratchPlan truncated = valid;
        truncated.total_bytes -= kHcScratchAlignBytes;
        EXPECT_EQ(verify_hc_scratch_disjoint(truncated), WARP_ERR_INVALID_ARG);
    }
    // Non-256 B aligned total_bytes.
    {
        HcScratchPlan bad_total = valid;
        bad_total.total_bytes += 64U;
        EXPECT_EQ(verify_hc_scratch_disjoint(bad_total), WARP_ERR_INVALID_ARG);
    }
    // Offset + bytes overflow.
    {
        HcScratchPlan overflowed = valid;
        overflowed.block_input_offset =
            std::numeric_limits<size_t>::max() - (kHcScratchAlignBytes - 1U);
        EXPECT_EQ(verify_hc_scratch_disjoint(overflowed), WARP_ERR_INVALID_ARG);
    }
    // Zero required slice bytes.
    {
        HcScratchPlan zero_slice = valid;
        zero_slice.block_input_bytes = 0U;
        EXPECT_EQ(verify_hc_scratch_disjoint(zero_slice), WARP_ERR_INVALID_ARG);
    }
    // Dangling non-zero offset for absent hyper_pong.
    {
        HcScratchPlan dangling_pong = valid;
        dangling_pong.hyper_pong_bytes = 0U;
        EXPECT_EQ(verify_hc_scratch_disjoint(dangling_pong), WARP_ERR_INVALID_ARG);
    }

    // Quantization scratch red controls: overlap, misalignment, dangling offset, unpaired slices.
    HcScratchPlan valid_q{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg, 2049LL, true, valid_q, true), WARP_OK);
    ASSERT_EQ(verify_hc_scratch_disjoint(valid_q), WARP_OK);
    {
        HcScratchPlan overlap_q = valid_q;
        overlap_q.quant_scales_offset = overlap_q.quant_act_offset;
        EXPECT_EQ(verify_hc_scratch_disjoint(overlap_q), WARP_ERR_INVALID_ARG);
    }
    {
        HcScratchPlan misaligned_q = valid_q;
        misaligned_q.quant_act_offset += 128U;
        EXPECT_EQ(verify_hc_scratch_disjoint(misaligned_q), WARP_ERR_INVALID_ARG);
    }
    {
        HcScratchPlan unpaired_q = valid_q;
        unpaired_q.quant_scales_bytes = 0U;
        unpaired_q.quant_scales_offset = 0U;
        EXPECT_EQ(verify_hc_scratch_disjoint(unpaired_q), WARP_ERR_INVALID_ARG);
    }
    {
        HcScratchPlan dangling_q = valid_q;
        dangling_q.quant_act_bytes = 0U;
        dangling_q.quant_scales_bytes = 0U;
        EXPECT_EQ(verify_hc_scratch_disjoint(dangling_q), WARP_ERR_INVALID_ARG);
    }
}

TEST(HcHostTest, LayerTapLayoutSlotMappingAndSliceOffsets) {
    const LayerTapConfig cfg{};
    EXPECT_EQ(validate_layer_tap_config(cfg), WARP_OK);

    LayerTapLayout layout{};
    ASSERT_EQ(compute_layer_tap_layout(cfg, layout), WARP_OK);
    // 5 * 2048 * 2048 * 2 = 41,943,040 B (40 MiB); 5 * 64 * 2048 * 2 = 1,310,720 B (1.25 MiB).
    EXPECT_EQ(layout.prefill_lane_offset, 0U);
    EXPECT_EQ(layout.prefill_lane_bytes, 41943040U);
    EXPECT_EQ(layout.decode_lane_offset, 41943040U);
    EXPECT_EQ(layout.decode_lane_bytes, 1310720U);
    EXPECT_EQ(layout.meta_offset, 43253760U);
    EXPECT_EQ(layout.total_bytes, 43254016U);
    EXPECT_EQ(layout.prefill_lane_offset % kHcScratchAlignBytes, 0U);
    EXPECT_EQ(layout.decode_lane_offset % kHcScratchAlignBytes, 0U);
    EXPECT_EQ(layout.meta_offset % kHcScratchAlignBytes, 0U);
    EXPECT_EQ(layout.total_bytes % kHcScratchAlignBytes, 0U);
    EXPECT_GE(layout.decode_lane_offset, layout.prefill_lane_offset + layout.prefill_lane_bytes);
    EXPECT_GE(layout.meta_offset, layout.decode_lane_offset + layout.decode_lane_bytes);
    EXPECT_GE(layout.total_bytes, layout.meta_offset + sizeof(LayerTapGpuMeta));

    // Tap slot lookup across active and inactive layers (including trailing zero entries).
    EXPECT_EQ(find_tap_slot(cfg, 20U), 0);
    EXPECT_EQ(find_tap_slot(cfg, 24U), 1);
    EXPECT_EQ(find_tap_slot(cfg, 28U), 2);
    EXPECT_EQ(find_tap_slot(cfg, 32U), 3);
    EXPECT_EQ(find_tap_slot(cfg, 36U), 4);
    for (const uint32_t non_tapped : {0U, 1U, 19U, 21U, 35U, 37U, 39U, 100U}) {
        EXPECT_EQ(find_tap_slot(cfg, non_tapped), -1) << "layer=" << non_tapped;
    }

    // Exact BF16 slice offsets across prefill_lane and decode_lane.
    constexpr int64_t kRowBytes = 2048LL * static_cast<int64_t>(sizeof(uint16_t));
    constexpr int64_t kPrefillSlotStride = 2048LL * kRowBytes;
    constexpr int64_t kDecodeSlotStride = 64LL * kRowBytes;

    for (uint32_t slot = 0U; slot < cfg.num_tap_layers; ++slot) {
        const int64_t p_first = layer_tap_slice_offset_bytes(cfg, LayerTapLane::Prefill, slot, 0LL);
        const int64_t p_last =
            layer_tap_slice_offset_bytes(cfg, LayerTapLane::Prefill, slot, 2047LL);
        EXPECT_EQ(p_first, static_cast<int64_t>(slot) * kPrefillSlotStride);
        EXPECT_EQ(p_last, p_first + (2047LL * kRowBytes));
        EXPECT_LE(p_last + kRowBytes, static_cast<int64_t>(layout.decode_lane_offset));

        const int64_t d_first = layer_tap_slice_offset_bytes(cfg, LayerTapLane::Decode, slot, 0LL);
        const int64_t d_last = layer_tap_slice_offset_bytes(cfg, LayerTapLane::Decode, slot, 63LL);
        EXPECT_EQ(d_first, static_cast<int64_t>(layout.decode_lane_offset) +
                               (static_cast<int64_t>(slot) * kDecodeSlotStride));
        EXPECT_EQ(d_last, d_first + (63LL * kRowBytes));
        EXPECT_LE(d_last + kRowBytes, static_cast<int64_t>(layout.meta_offset));
    }

    // Large 64-bit prefill lane capacity (> 2^32 bytes total) has zero 32-bit offset overflow.
    LayerTapConfig large_cfg = cfg;
    large_cfg.prefill_lane_capacity = 262144U; // 5 * 262144 * 4096 = 5 GiB
    LayerTapLayout large_layout{};
    ASSERT_EQ(compute_layer_tap_layout(large_cfg, large_layout), WARP_OK);
    EXPECT_EQ(large_layout.prefill_lane_bytes, size_t{5} << 30U);
    const int64_t large_decode_off =
        layer_tap_slice_offset_bytes(large_cfg, LayerTapLane::Decode, 4U, 63LL);
    EXPECT_GT(large_decode_off, static_cast<int64_t>(size_t{5} << 30U));
    EXPECT_EQ(large_decode_off + kRowBytes, static_cast<int64_t>(large_layout.meta_offset));

    // Invalid slice arguments return -1.
    EXPECT_EQ(layer_tap_slice_offset_bytes(cfg, LayerTapLane::Prefill, 5U, 0LL), -1LL);
    EXPECT_EQ(layer_tap_slice_offset_bytes(cfg, LayerTapLane::Prefill, 0U, -1LL), -1LL);
    EXPECT_EQ(layer_tap_slice_offset_bytes(cfg, LayerTapLane::Prefill, 0U, 2048LL), -1LL);
    EXPECT_EQ(layer_tap_slice_offset_bytes(cfg, LayerTapLane::Decode, 0U, 64LL), -1LL);
    EXPECT_EQ(layer_tap_slice_offset_bytes(cfg, std::bit_cast<LayerTapLane>(uint8_t{99U}), 0U, 0LL),
              -1LL);
}

TEST(HcHostTest, ValidateLayerTapConfigRejections) {
    const LayerTapConfig base{};
    const auto expect_invalid = [](const LayerTapConfig& bad) {
        EXPECT_EQ(validate_layer_tap_config(bad), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(find_tap_slot(bad, 20U), -1);
        EXPECT_EQ(layer_tap_slice_offset_bytes(bad, LayerTapLane::Prefill, 0U, 0LL), -1LL);
        LayerTapLayout out{.total_bytes = 512U};
        EXPECT_EQ(compute_layer_tap_layout(bad, out), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(out.total_bytes, 0U);
    };

    {
        LayerTapConfig bad = base;
        bad.num_tap_layers = 0U;
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.num_tap_layers = kLayerTapMaxLayers + 1U;
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.tap_layers = {20U, 24U, 24U, 32U, 36U, 0U, 0U, 0U};
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.tap_layers = {20U, 28U, 24U, 32U, 36U, 0U, 0U, 0U};
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.hidden_size = 0U;
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.hidden_size = 12U;
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.prefill_lane_capacity = 0U;
        expect_invalid(bad);
    }
    {
        LayerTapConfig bad = base;
        bad.decode_lane_capacity = 0U;
        expect_invalid(bad);
    }
}

} // namespace
} // namespace warp::hc
