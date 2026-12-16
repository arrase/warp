#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/pdl_state.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace warp::kernels {
namespace {

void verify_rope_table_accuracy(int head_dim, int rotary_pairs, double theta, int64_t max_pos) {
    const size_t lo_n = rope_lo_floats(rotary_pairs);
    const size_t hi_n = rope_hi_floats(rotary_pairs, max_pos);
    ASSERT_EQ(lo_n, static_cast<size_t>(kRopeLoEntries) * static_cast<size_t>(rotary_pairs) * 2U);
    const int64_t expected_hi_rows = ((max_pos - 1LL) / kRopeLoEntries) + 1LL;
    ASSERT_EQ(hi_n, static_cast<size_t>(expected_hi_rows) * static_cast<size_t>(rotary_pairs) * 2U);

    std::vector<float> lo(lo_n, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> hi(hi_n, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(build_rope_table(head_dim, rotary_pairs, theta, max_pos, lo, hi), WARP_OK);

    constexpr std::array<int64_t, 8> kTestPositions = {
        0LL, 1LL, 255LL, 256LL, 4095LL, 65535LL, 131071LL, 262143LL,
    };
    const auto rp = static_cast<size_t>(rotary_pairs);
    const auto hd_f64 = static_cast<double>(head_dim);

    double max_err = 0.0;
    for (const int64_t pos : kTestPositions) {
        if (pos >= max_pos) {
            continue;
        }
        const auto upos = static_cast<size_t>(pos);
        const size_t lo_row = upos & 255U;
        const size_t hi_row = upos >> 8U;

        for (int i = 0; i < rotary_pairs; ++i) {
            const auto col = static_cast<size_t>(i);
            const size_t lo_off = ((lo_row * rp) + col) * 2U;
            const size_t hi_off = ((hi_row * rp) + col) * 2U;

            const float lo_c = lo[lo_off];
            const float lo_s = lo[lo_off + 1U];
            const float hi_c = hi[hi_off];
            const float hi_s = hi[hi_off + 1U];

            const float c = std::fma(hi_c, lo_c, -(hi_s * lo_s));
            const float s = std::fma(hi_s, lo_c, hi_c * lo_s);

            const double inv_freq = std::pow(theta, (-2.0 * static_cast<double>(i)) / hd_f64);
            const double angle = static_cast<double>(pos) * inv_freq;
            const double ref_c = std::cos(angle);
            const double ref_s = std::sin(angle);

            max_err = std::max(max_err, std::fabs(static_cast<double>(c) - ref_c));
            max_err = std::max(max_err, std::fabs(static_cast<double>(s) - ref_s));
        }
    }

    EXPECT_LE(max_err, 2.0e-7);
}

TEST(KernelsHostTest, RopeTableSwaHd256Accuracy) {
    verify_rope_table_accuracy(256, 128, 10000.0, 262144LL);
}

TEST(KernelsHostTest, RopeTableProportionalGlobalHd512Accuracy) {
    verify_rope_table_accuracy(512, 64, 1000000.0, 262144LL);

    // Explicitly verify proportional RoPE uses full head_dim=512 in inv_freq denominator,
    // NOT 2*rotary_pairs=128.
    std::vector<float> lo(rope_lo_floats(64));
    std::vector<float> hi(rope_hi_floats(64, 256LL));
    ASSERT_EQ(build_rope_table(512, 64, 1000000.0, 256LL, lo, hi), WARP_OK);

    constexpr size_t kIdxPos1Pair32 = ((size_t{1} * size_t{64}) + size_t{32}) * size_t{2};
    const double expected_freq = std::pow(1000000.0, -64.0 / 512.0);
    const double wrong_freq = std::pow(1000000.0, -64.0 / 128.0);
    EXPECT_NEAR(static_cast<double>(lo[kIdxPos1Pair32]), std::cos(expected_freq), 1.0e-6);
    EXPECT_NEAR(static_cast<double>(lo[kIdxPos1Pair32 + 1U]), std::sin(expected_freq), 1.0e-6);
    EXPECT_GT(std::fabs(static_cast<double>(lo[kIdxPos1Pair32 + 1U]) - std::sin(wrong_freq)), 0.1);
}

TEST(KernelsHostTest, RopeTableSizesAndZeroPairs) {
    EXPECT_EQ(rope_lo_floats(0), 0U);
    EXPECT_EQ(rope_lo_floats(-4), 0U);
    EXPECT_EQ(rope_hi_floats(0, 1024LL), 0U);
    EXPECT_EQ(rope_hi_floats(64, 0LL), 0U);
    EXPECT_EQ(rope_hi_floats(64, -1LL), 0U);
    EXPECT_EQ(rope_hi_floats(64, 1LL), 64U * 2U);
    EXPECT_EQ(rope_hi_floats(64, 256LL), 64U * 2U);
    EXPECT_EQ(rope_hi_floats(64, 257LL), 2U * 64U * 2U);

    std::span<float> empty_span;
    EXPECT_EQ(build_rope_table(256, 0, 10000.0, 1024LL, empty_span, empty_span), WARP_OK);
}

TEST(KernelsHostTest, RopeTableRejectsInvalidArgs) {
    std::vector<float> lo(rope_lo_floats(64));
    std::vector<float> hi(rope_hi_floats(64, 512LL));

    EXPECT_EQ(build_rope_table(0, 64, 10000.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(-256, 64, 10000.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(255, 64, 10000.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(128, -1, 10000.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(128, 65, 10000.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, 0.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, -100.0, 512LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, std::numeric_limits<double>::quiet_NaN(), 512LL, lo, hi),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, std::numeric_limits<double>::infinity(), 512LL, lo, hi),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, 1000000.0, 0LL, lo, hi), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(build_rope_table(512, 64, 1000000.0, -10LL, lo, hi), WARP_ERR_INVALID_ARG);

    // Wrong span sizes (short or oversized).
    EXPECT_EQ(
        build_rope_table(512, 64, 1000000.0, 512LL, std::span(lo).subspan(0U, lo.size() - 1U), hi),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        build_rope_table(512, 64, 1000000.0, 512LL, lo, std::span(hi).subspan(0U, hi.size() - 1U)),
        WARP_ERR_INVALID_ARG);
    std::vector<float> big_lo(lo.size() + 2U);
    EXPECT_EQ(build_rope_table(512, 64, 1000000.0, 512LL, big_lo, hi), WARP_ERR_INVALID_ARG);
}

TEST(KernelsHostTest, PdlStateTransitionsAndNesting) {
    EXPECT_FALSE(warp::pdl_consume_launch_flag());
    {
        const warp::PdlScope scope;
        EXPECT_TRUE(warp::pdl_thread_state().active);
        EXPECT_TRUE(warp::pdl_thread_state().first_plain);
        EXPECT_FALSE(warp::pdl_consume_launch_flag());
        EXPECT_FALSE(warp::pdl_thread_state().first_plain);
        EXPECT_TRUE(warp::pdl_consume_launch_flag());
        EXPECT_TRUE(warp::pdl_consume_launch_flag());

        warp::pdl_mark_plain_boundary();
        EXPECT_TRUE(warp::pdl_thread_state().first_plain);
        EXPECT_FALSE(warp::pdl_consume_launch_flag());
        EXPECT_TRUE(warp::pdl_consume_launch_flag());
    }
    EXPECT_FALSE(warp::pdl_thread_state().active);
    EXPECT_FALSE(warp::pdl_consume_launch_flag());
}

TEST(KernelsHostTest, Int4CalibrationDefaultsAndRegimeSelection) {
    const Int4GemmCalibration cal = default_int4_gemm_calibration(36);
    EXPECT_EQ(cal.sm_count, 36);
    EXPECT_EQ(cal.m_switch, kDefaultInt4MSwitch);

    EXPECT_EQ(select_int4_gemm_regime(cal, 1LL, 3840LL, 4096LL), Int4GemmRegime::DecodeW4A16);
    EXPECT_EQ(select_int4_gemm_regime(cal, cal.m_switch - 1LL, 30720LL, 3840LL),
              Int4GemmRegime::DecodeW4A16);
    EXPECT_EQ(select_int4_gemm_regime(cal, cal.m_switch, 30720LL, 3840LL),
              Int4GemmRegime::PrefillW4A8);
    EXPECT_EQ(select_int4_gemm_regime(cal, 512LL, 3840LL, 15360LL), Int4GemmRegime::PrefillW4A8);

    const Int4GemmCalibration custom{.sm_count = 170, .m_switch = 32LL};
    EXPECT_EQ(select_int4_gemm_regime(custom, 31LL, 3840LL, 8192LL), Int4GemmRegime::DecodeW4A16);
    EXPECT_EQ(select_int4_gemm_regime(custom, 32LL, 3840LL, 8192LL), Int4GemmRegime::PrefillW4A8);
}

TEST(KernelsHostTest, Int4CalibrationFromRooflinePerSku) {
    // Half-rate BF16 GeForce SKUs (INT8/BF16 = 4.0x >= 3.0) keep m_switch = 17.
    const Int4GemmCalibration rtx5060ti = calibrate_int4_gemm_from_roofline(36, 47.4, 189.6);
    EXPECT_EQ(rtx5060ti.sm_count, 36);
    EXPECT_EQ(rtx5060ti.m_switch, kDefaultInt4MSwitch);

    const Int4GemmCalibration rtx5090 = calibrate_int4_gemm_from_roofline(170, 209.5, 838.0);
    EXPECT_EQ(rtx5090.sm_count, 170);
    EXPECT_EQ(rtx5090.m_switch, kDefaultInt4MSwitch);

    // Full-rate BF16 Blackwell workstation SKUs (INT8/BF16 ~2.0x < 3.0) raise m_switch to 33.
    const Int4GemmCalibration rtx_pro = calibrate_int4_gemm_from_roofline(188, 500.0, 1000.0);
    EXPECT_EQ(rtx_pro.sm_count, 188);
    EXPECT_EQ(rtx_pro.m_switch, kFullRateBf16Int4MSwitch);
    EXPECT_EQ(select_int4_gemm_regime(rtx_pro, 32LL, 3840LL, 8192LL), Int4GemmRegime::DecodeW4A16);
    EXPECT_EQ(select_int4_gemm_regime(rtx_pro, 33LL, 3840LL, 8192LL), Int4GemmRegime::PrefillW4A8);

    // Exact 3.0 boundary stays at default (17); strictly below 3.0 switches to 33.
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(140, 100.0, 300.0).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(140, 100.0, 299.9).m_switch,
              kFullRateBf16Int4MSwitch);

    // Non-positive and non-finite throughput inputs safely fall back to kDefaultInt4MSwitch.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, 0.0, 189.6).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, 47.4, 0.0).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, -47.4, 189.6).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, 47.4, -189.6).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, kNan, 189.6).m_switch, kDefaultInt4MSwitch);
    EXPECT_EQ(calibrate_int4_gemm_from_roofline(36, 47.4, kInf).m_switch, kDefaultInt4MSwitch);
}

TEST(KernelsHostTest, W4A16SplitKHeuristicAndMIndependence) {
    // Invalid inputs safely fall back to 1.
    EXPECT_EQ(choose_w4a16_split_k(0LL, 4096LL, 36), 1);
    EXPECT_EQ(choose_w4a16_split_k(3840LL, 0LL, 36), 1);
    EXPECT_EQ(choose_w4a16_split_k(96LL, 4096LL, 36), 1);
    EXPECT_EQ(choose_w4a16_split_k(3840LL, 48LL, 36), 1);
    EXPECT_EQ(choose_w4a16_split_k(1024LL, 8192LL, 0), 1);
    EXPECT_EQ(choose_w4a16_split_k(1024LL, 8192LL, -4), 1);

    // All 6 Gemma 4 dense shapes saturate 36 SMs (tiles >= 36) -> ks == 1.
    constexpr std::array<std::pair<int64_t, int64_t>, 6> kGemma4Shapes = {
        std::pair{3840LL, 4096LL}, std::pair{3840LL, 8192LL}, std::pair{3840LL, 15360LL},
        std::pair{8192LL, 3840LL}, std::pair{8704LL, 3840LL}, std::pair{30720LL, 3840LL},
    };
    for (const auto& [n, k] : kGemma4Shapes) {
        EXPECT_EQ(choose_w4a16_split_k(n, k, 36), 1) << "n=" << n << " k=" << k;
        EXPECT_EQ(w4a16_decode_scratch_bytes(8LL, n, k, 36), 0U) << "n=" << n << " k=" << k;
    }

    // Small K (< 8 chunks of 256) never splits even when tiles < sm_count.
    EXPECT_EQ(choose_w4a16_split_k(1024LL, 32LL, 36), 1);
    EXPECT_EQ(choose_w4a16_split_k(1024LL, 1792LL, 36), 1);

    // Small-N on 36 SMs splits cleanly, including non-256-aligned K with >= 8 chunks.
    const int ks_small_n = choose_w4a16_split_k(1024LL, 8192LL, 36);
    EXPECT_GT(ks_small_n, 1);
    EXPECT_LE(ks_small_n, 6);
    EXPECT_GT(choose_w4a16_split_k(1024LL, 2080LL, 36), 1);

    // High-SM GPU (170 SMs, RTX 5090): small/medium-N Gemma 4 shapes split; 30720x3840 does not.
    EXPECT_GT(choose_w4a16_split_k(3840LL, 4096LL, 170), 1);
    EXPECT_GT(choose_w4a16_split_k(3840LL, 8192LL, 170), 1);
    EXPECT_GT(choose_w4a16_split_k(3840LL, 15360LL, 170), 1);
    EXPECT_GT(choose_w4a16_split_k(8192LL, 3840LL, 170), 1);
    EXPECT_EQ(choose_w4a16_split_k(30720LL, 3840LL, 170), 1);

    // Scratch size is exact 256 B-aligned ks * m * n * sizeof(float) (ks never depends on m).
    for (const int64_t m : {1LL, 2LL, 7LL, 16LL, 32LL}) {
        const size_t raw =
            static_cast<size_t>(ks_small_n) * static_cast<size_t>(m) * 1024U * sizeof(float);
        const size_t expected =
            ((raw + kInt4ScratchAlignBytes - 1U) / kInt4ScratchAlignBytes) * kInt4ScratchAlignBytes;
        EXPECT_EQ(w4a16_decode_scratch_bytes(m, 1024LL, 8192LL, 36), expected);
    }
}

TEST(KernelsHostTest, Int4ScratchSizesAndOverflowGuards) {
    // W4A8 scratch layout alignment and exact offsets.
    const W4A8ScratchLayout lay_small = w4a8_scratch_layout(17LL, 32LL);
    EXPECT_EQ(lay_small.codes_offset, 0U);
    EXPECT_EQ(lay_small.scales_offset, 768U); // align_up_256(17 * 32 = 544) = 768
    EXPECT_EQ(lay_small.total_bytes, 1024U);  // 768 + align_up_256(17 * 4 = 68 -> 256) = 1024
    EXPECT_EQ(lay_small.scales_offset % kInt4ScratchAlignBytes, 0U);
    EXPECT_EQ(lay_small.total_bytes % kInt4ScratchAlignBytes, 0U);

    const W4A8ScratchLayout lay_bad = w4a8_scratch_layout(16LL, 48LL);
    EXPECT_EQ(lay_bad.total_bytes, 0U);
    EXPECT_EQ(w4a8_scratch_layout(0LL, 64LL).total_bytes, 0U);
    EXPECT_EQ(w4a8_scratch_layout(std::numeric_limits<int64_t>::max(), 64LL).total_bytes, 0U);

    // Invalid / overflow guards for w4a16_decode_scratch_bytes and int4_gemm_scratch_bytes.
    EXPECT_EQ(w4a16_decode_scratch_bytes(0LL, 1024LL, 8192LL, 36), 0U);
    EXPECT_EQ(w4a16_decode_scratch_bytes(4LL, 1024LL, 8192LL, 0), 0U);
    EXPECT_EQ(w4a16_decode_scratch_bytes(std::numeric_limits<int64_t>::max(), 1024LL, 8192LL, 36),
              0U);

    const Int4GemmCalibration cal36 = default_int4_gemm_calibration(36);
    EXPECT_EQ(int4_gemm_scratch_bytes(cal36, 0LL, 3840LL, 4096LL), 0U);
    EXPECT_EQ(int4_gemm_scratch_bytes(cal36, 4LL, 3840LL, 48LL), 0U);
    EXPECT_EQ(int4_gemm_scratch_bytes(Int4GemmCalibration{.sm_count = 0, .m_switch = 17LL}, 4LL,
                                      3840LL, 4096LL),
              0U);
    EXPECT_EQ(int4_gemm_scratch_bytes(Int4GemmCalibration{.sm_count = 36, .m_switch = 0LL}, 4LL,
                                      3840LL, 4096LL),
              0U);

    // Regime-aware scratch sizing: decode vs prefill.
    EXPECT_EQ(int4_gemm_scratch_bytes(cal36, cal36.m_switch - 1LL, 3840LL, 4096LL), 0U);
    EXPECT_EQ(int4_gemm_scratch_bytes(cal36, cal36.m_switch - 1LL, 1024LL, 8192LL),
              w4a16_decode_scratch_bytes(cal36.m_switch - 1LL, 1024LL, 8192LL, 36));
    EXPECT_EQ(int4_gemm_scratch_bytes(cal36, cal36.m_switch, 3840LL, 4096LL),
              w4a8_scratch_layout(cal36.m_switch, 4096LL).total_bytes);
}

} // namespace
} // namespace warp::kernels
