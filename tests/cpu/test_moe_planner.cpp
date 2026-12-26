#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace warp::kernels {
namespace {

TEST(MoePlannerTest, GeometryValidation) {
    const MoeLayerGeometry int4_geom{
        .hidden_size = 2816LL,
        .intermediate_size = 704LL,
        .num_experts = 128,
        .top_k = 8,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };
    EXPECT_TRUE(is_valid_moe_geometry(int4_geom));

    const MoeLayerGeometry nvfp4_geom{
        .hidden_size = 2048LL,
        .intermediate_size = 512LL,
        .num_experts = 256,
        .top_k = 8,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };
    EXPECT_TRUE(is_valid_moe_geometry(nvfp4_geom));

    // Misaligned dimensions per codec.
    MoeLayerGeometry bad = int4_geom;
    bad.hidden_size = 2800LL;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.intermediate_size = 700LL;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = nvfp4_geom;
    bad.hidden_size = 2112LL; // multiple of 64 but not 128
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = nvfp4_geom;
    bad.intermediate_size = 576LL; // multiple of 64 but not 128
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    // Unsupported codecs.
    for (const WarpCodec c :
         {WarpCodec::BF16, WarpCodec::F16, WarpCodec::F32, WarpCodec::MXFP8, WarpCodec::FP8}) {
        bad = int4_geom;
        bad.codec = c;
        EXPECT_FALSE(is_valid_moe_geometry(bad));
    }

    // Invalid expert / top_k / eps bounds.
    bad = int4_geom;
    bad.num_experts = 0;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.num_experts = kMoeMaxExperts + 1;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.top_k = 0;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.top_k = kMoeMaxTopK + 1;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.num_experts = 4;
    bad.top_k = 5;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.router_rms_eps = -1.0e-6F;
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.router_rms_eps = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.router_rms_eps = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    // Invalid activation and router policy enum values.
    bad = int4_geom;
    bad.activation = static_cast<MoeActivation>(99U);
    EXPECT_FALSE(is_valid_moe_geometry(bad));

    bad = int4_geom;
    bad.router_policy = static_cast<MoeRouterPolicy>(99U);
    EXPECT_FALSE(is_valid_moe_geometry(bad));
}

TEST(MoePlannerTest, CalibrationDefaultsRooflineAndRegimeSelection) {
    const MoeDispatchCalibration def36 = default_moe_dispatch_calibration(36);
    EXPECT_EQ(def36.sm_count, 36);
    EXPECT_EQ(def36.m_e_switch_int4, kMoeDefaultMSwitchInt4);
    EXPECT_EQ(def36.m_e_switch_nvfp4, kMoeDefaultMSwitchNvfp4);
    EXPECT_EQ(def36.prefill_block_m, kMoeDefaultPrefillBlockM);

    // Half-rate BF16 SKU (ratio 4.0 >= 3.0) keeps 17; full-rate BF16 workstation (2.0 < 3.0)
    // raises INT4 threshold to 33.
    const MoeDispatchCalibration half_rate = calibrate_moe_dispatch_from_roofline(36, 47.4, 189.6);
    EXPECT_EQ(half_rate.sm_count, 36);
    EXPECT_EQ(half_rate.m_e_switch_int4, kDefaultInt4MSwitch);
    EXPECT_EQ(half_rate.m_e_switch_nvfp4, kMoeDefaultMSwitchNvfp4);

    const MoeDispatchCalibration full_rate =
        calibrate_moe_dispatch_from_roofline(188, 500.0, 1000.0);
    EXPECT_EQ(full_rate.sm_count, 188);
    EXPECT_EQ(full_rate.m_e_switch_int4, kFullRateBf16Int4MSwitch);
    EXPECT_EQ(full_rate.m_e_switch_nvfp4, kMoeDefaultMSwitchNvfp4);

    // Non-positive or non-finite inputs safely fall back to defaults.
    EXPECT_EQ(calibrate_moe_dispatch_from_roofline(36, 0.0, 189.6).m_e_switch_int4,
              kDefaultInt4MSwitch);
    EXPECT_EQ(
        calibrate_moe_dispatch_from_roofline(36, std::numeric_limits<double>::quiet_NaN(), 189.6)
            .m_e_switch_int4,
        kDefaultInt4MSwitch);

    // Per-codec threshold & regime selection.
    EXPECT_EQ(moe_m_e_switch(def36, WarpCodec::INT4_SYM_G32), 17LL);
    EXPECT_EQ(moe_m_e_switch(def36, WarpCodec::NVFP4_PLANES), 17LL);
    EXPECT_EQ(moe_m_e_switch(def36, WarpCodec::BF16), 0LL);

    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::INT4_SYM_G32, 1LL),
              MoeExpertRegime::DecodeTile);
    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::INT4_SYM_G32, 16LL),
              MoeExpertRegime::DecodeTile);
    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::INT4_SYM_G32, 17LL),
              MoeExpertRegime::PrefillGrouped);
    EXPECT_EQ(select_moe_expert_regime(full_rate, WarpCodec::INT4_SYM_G32, 32LL),
              MoeExpertRegime::DecodeTile);
    EXPECT_EQ(select_moe_expert_regime(full_rate, WarpCodec::INT4_SYM_G32, 33LL),
              MoeExpertRegime::PrefillGrouped);
    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::NVFP4_PLANES, 16LL),
              MoeExpertRegime::DecodeTile);
    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::NVFP4_PLANES, 17LL),
              MoeExpertRegime::PrefillGrouped);
    EXPECT_EQ(select_moe_expert_regime(def36, WarpCodec::BF16, 128LL), MoeExpertRegime::DecodeTile);
}

TEST(MoePlannerTest, MoeTileSplitKParityAndMIndependence) {
    // Parity with dense W4A16 split-K planners keyed strictly by (codec, n, k, sm_count).
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, 1408LL, 2816LL, 36),
              choose_w4a16_split_k(1408LL, 2816LL, 36));
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, 2816LL, 704LL, 36),
              choose_w4a16_split_k(2816LL, 704LL, 36));
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, 1024LL, 2048LL, 36),
              choose_nvfp4_w4a16_split_k(1024LL, 2048LL, 36));
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, 2048LL, 512LL, 36),
              choose_nvfp4_w4a16_split_k(2048LL, 512LL, 36));

    // Gate+up narrow-N shapes split cleanly on 36 SMs; short-K down projections do not split.
    const int ks_int4_gu = choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, 1408LL, 2816LL, 36);
    EXPECT_GT(ks_int4_gu, 1);
    EXPECT_LE(ks_int4_gu, 6);
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, 2816LL, 704LL, 36), 1);

    const int ks_nvfp4_gu = choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, 1024LL, 2048LL, 36);
    EXPECT_GT(ks_nvfp4_gu, 1);
    EXPECT_LE(ks_nvfp4_gu, 6);
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, 2048LL, 512LL, 36), 1);

    // Scratch bytes scale strictly with total_pairs using the M-independent ks.
    for (const int64_t pairs : {8LL, 16LL, 32LL, 64LL}) {
        const size_t raw =
            static_cast<size_t>(ks_int4_gu) * static_cast<size_t>(pairs) * 1408U * sizeof(float);
        const size_t expected =
            ((raw + kMoeScratchAlignBytes - 1U) / kMoeScratchAlignBytes) * kMoeScratchAlignBytes;
        EXPECT_EQ(
            moe_tile_split_k_scratch_bytes(WarpCodec::INT4_SYM_G32, pairs, 1408LL, 2816LL, 36),
            expected);
        EXPECT_EQ(moe_tile_split_k_scratch_bytes(WarpCodec::INT4_SYM_G32, pairs, 2816LL, 704LL, 36),
                  0U);
    }

    // Invalid inputs / overflow guards.
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::BF16, 1408LL, 2816LL, 36), 1);
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::INT4_SYM_G32, 1400LL, 2816LL, 36), 1);
    EXPECT_EQ(choose_moe_tile_split_k(WarpCodec::NVFP4_PLANES, 1024LL, 2048LL, 0), 1);
    EXPECT_EQ(moe_tile_split_k_scratch_bytes(WarpCodec::INT4_SYM_G32, 0LL, 1408LL, 2816LL, 36), 0U);
    EXPECT_EQ(moe_tile_split_k_scratch_bytes(
                  WarpCodec::INT4_SYM_G32, std::numeric_limits<int64_t>::max(), 1408LL, 2816LL, 36),
              0U);
}

TEST(MoePlannerTest, AlignMaxBlocksScratchLayoutAndWorkspaceBinding) {
    // Exact tight worst-case block counts across decode, small-E, and prefill regimes.
    EXPECT_EQ(moe_max_m_blocks(1LL, 128, 8, 64), 8LL);
    EXPECT_EQ(moe_max_padded_tokens(1LL, 128, 8, 64), 512LL);

    EXPECT_EQ(moe_max_m_blocks(100LL, 2, 1, 64), 3LL);
    EXPECT_EQ(moe_max_padded_tokens(100LL, 2, 1, 64), 192LL);

    EXPECT_EQ(moe_max_m_blocks(130LL, 2, 1, 64), 4LL);
    EXPECT_EQ(moe_max_padded_tokens(130LL, 2, 1, 64), 256LL);

    EXPECT_EQ(moe_max_m_blocks(512LL, 128, 8, 64), 190LL); // (4096 - 128)/64 + 128
    EXPECT_EQ(moe_max_m_blocks(512LL, 256, 8, 64), 316LL); // (4096 - 256)/64 + 256

    // Invalid inputs / overflow guards.
    EXPECT_EQ(moe_max_m_blocks(0LL, 128, 8, 64), 0LL);
    EXPECT_EQ(moe_max_m_blocks(8LL, 0, 8, 64), 0LL);
    EXPECT_EQ(moe_max_m_blocks(8LL, kMoeMaxExperts + 1, 8, 64), 0LL);
    EXPECT_EQ(moe_max_m_blocks(8LL, 128, 0, 64), 0LL);
    EXPECT_EQ(moe_max_m_blocks(8LL, 4, 5, 64), 0LL);
    EXPECT_EQ(moe_max_m_blocks(8LL, 128, 8, 0), 0LL);
    EXPECT_EQ(moe_max_m_blocks(std::numeric_limits<int64_t>::max(), 128, 8, 64), 0LL);
    EXPECT_EQ(moe_align_scratch_layout(0LL, 128, 8, 64).total_bytes, 0U);
    EXPECT_EQ(moe_align_scratch_layout(std::numeric_limits<int64_t>::max(), 128, 8, 64).total_bytes,
              0U);

    // Full 256 B alignment and strict non-overlapping ordering for prefill layout.
    const MoeAlignScratchLayout lay = moe_align_scratch_layout(512LL, 256, 8, 64);
    ASSERT_GT(lay.total_bytes, 0U);
    EXPECT_EQ(lay.max_m_blocks, 316LL);
    EXPECT_EQ(lay.max_padded_tokens, 316LL * 64LL);
    EXPECT_EQ(lay.sorted_token_ids_offset, 0U);

    const std::array<size_t, 14U> offsets = {
        lay.sorted_token_ids_offset,       lay.expert_ids_offset,
        lay.expert_offsets_offset,         lay.expert_counts_offset,
        lay.num_tokens_post_padded_offset, lay.num_m_blocks_offset,
        lay.tile_expert_ids_offset,        lay.tile_m_offsets_offset,
        lay.tile_m_counts_offset,          lay.small_expert_ids_offset,
        lay.large_expert_ids_offset,       lay.num_small_experts_offset,
        lay.num_large_experts_offset,      lay.total_bytes,
    };
    const std::array<size_t, 13U> min_spans = {
        static_cast<size_t>(lay.max_padded_tokens) * sizeof(int32_t),
        static_cast<size_t>(lay.max_m_blocks) * sizeof(int32_t),
        (256U + 1U) * sizeof(int32_t),
        256U * sizeof(int32_t),
        sizeof(int32_t),
        sizeof(int32_t),
        static_cast<size_t>(lay.max_m_blocks) * sizeof(int32_t),
        static_cast<size_t>(lay.max_m_blocks) * sizeof(int32_t),
        static_cast<size_t>(lay.max_m_blocks) * sizeof(int32_t),
        256U * sizeof(int32_t),
        256U * sizeof(int32_t),
        sizeof(int32_t),
        sizeof(int32_t),
    };
    for (size_t i = 0U; i < offsets.size(); ++i) {
        EXPECT_EQ(offsets[i] % kMoeScratchAlignBytes, 0U) << "offset index " << i;
    }
    for (size_t i = 0U; i < min_spans.size(); ++i) {
        EXPECT_GE(offsets[i + 1U] - offsets[i], min_spans[i]) << "slice index " << i;
    }

    // Bind into an aligned backing buffer and verify pointer arithmetic + negative guards.
    std::vector<uint8_t> raw_storage(lay.total_bytes + kMoeScratchAlignBytes, 0U);
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_storage.data());
    const uintptr_t aligned_addr =
        (raw_addr + kMoeScratchAlignBytes - 1U) & ~(kMoeScratchAlignBytes - 1U);
    auto* aligned_ptr = reinterpret_cast<uint8_t*>(aligned_addr);

    const MoeAlignWorkspace ws = bind_moe_align_workspace(aligned_ptr, lay.total_bytes, lay);
    ASSERT_NE(ws.sorted_token_ids, nullptr);
    EXPECT_EQ(ws.max_m_blocks, lay.max_m_blocks);
    EXPECT_EQ(ws.max_padded_tokens, lay.max_padded_tokens);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.sorted_token_ids),
              aligned_ptr + lay.sorted_token_ids_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.expert_ids), aligned_ptr + lay.expert_ids_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.expert_offsets),
              aligned_ptr + lay.expert_offsets_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.expert_counts), aligned_ptr + lay.expert_counts_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_num_tokens_post_padded),
              aligned_ptr + lay.num_tokens_post_padded_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_num_m_blocks), aligned_ptr + lay.num_m_blocks_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_tile_expert_ids),
              aligned_ptr + lay.tile_expert_ids_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_tile_m_offsets),
              aligned_ptr + lay.tile_m_offsets_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_tile_m_counts),
              aligned_ptr + lay.tile_m_counts_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_small_expert_ids),
              aligned_ptr + lay.small_expert_ids_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_large_expert_ids),
              aligned_ptr + lay.large_expert_ids_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_num_small_experts),
              aligned_ptr + lay.num_small_experts_offset);
    EXPECT_EQ(reinterpret_cast<uint8_t*>(ws.d_num_large_experts),
              aligned_ptr + lay.num_large_experts_offset);

    // Negative controls on binding.
    EXPECT_EQ(bind_moe_align_workspace(nullptr, lay.total_bytes, lay).sorted_token_ids, nullptr);
    EXPECT_EQ(bind_moe_align_workspace(aligned_ptr + 16U, lay.total_bytes, lay).sorted_token_ids,
              nullptr);
    EXPECT_EQ(bind_moe_align_workspace(aligned_ptr, lay.total_bytes - 1U, lay).sorted_token_ids,
              nullptr);
    EXPECT_EQ(bind_moe_align_workspace(aligned_ptr, lay.total_bytes, MoeAlignScratchLayout{})
                  .sorted_token_ids,
              nullptr);
}

TEST(MoePlannerTest, RouterScratchLayoutAndColdWorklistPod) {
    const MoeLayerGeometry prenorm_geom{
        .hidden_size = 2816LL,
        .intermediate_size = 704LL,
        .num_experts = 128,
        .top_k = 8,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };
    const MoeRouterScratchLayout prenorm_bf16 =
        moe_router_scratch_layout(16LL, prenorm_geom, false);
    EXPECT_EQ(prenorm_bf16.normed_offset, 0U);
    EXPECT_EQ(prenorm_bf16.logits_offset, 16U * 2816U * sizeof(uint16_t));
    EXPECT_EQ(prenorm_bf16.logits_offset % kMoeScratchAlignBytes, 0U);
    EXPECT_EQ(prenorm_bf16.total_bytes,
              prenorm_bf16.logits_offset + (16U * 128U * sizeof(uint16_t)));

    const MoeRouterScratchLayout prenorm_f32 = moe_router_scratch_layout(16LL, prenorm_geom, true);
    EXPECT_EQ(prenorm_f32.logits_offset, prenorm_bf16.logits_offset);
    EXPECT_EQ(prenorm_f32.total_bytes, prenorm_f32.logits_offset + (16U * 128U * sizeof(float)));

    const MoeLayerGeometry softmax_geom{
        .hidden_size = 2048LL,
        .intermediate_size = 512LL,
        .num_experts = 256,
        .top_k = 8,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };
    const MoeRouterScratchLayout softmax_bf16 = moe_router_scratch_layout(8LL, softmax_geom, false);
    EXPECT_EQ(softmax_bf16.normed_offset, 0U);
    EXPECT_EQ(softmax_bf16.logits_offset, 0U);
    EXPECT_EQ(softmax_bf16.total_bytes, 8U * 256U * sizeof(uint16_t));

    EXPECT_EQ(moe_router_scratch_layout(0LL, prenorm_geom).total_bytes, 0U);
    EXPECT_EQ(
        moe_router_scratch_layout(std::numeric_limits<int64_t>::max(), prenorm_geom).total_bytes,
        0U);

    // Verify CpuColdWorklist default POD state and layout constants.
    const CpuColdWorklist wl{};
    EXPECT_EQ(wl.num_cold_experts, 0U);
    EXPECT_EQ(wl.num_tokens, 0U);
    EXPECT_EQ(wl.reserved[0], 0U);
    EXPECT_EQ(wl.reserved[1], 0U);
    EXPECT_EQ(wl.entries[0].expert_id, 0);
    EXPECT_EQ(wl.entries[0].token_count, 0U);
    EXPECT_EQ(sizeof(CpuColdExpertEntry), 96U);
    EXPECT_EQ(sizeof(CpuColdWorklist), 12304U);
}

TEST(MoePlannerTest, GateDDispatchModeAndScratchLayouts) {
    const MoeLayerGeometry int4_geom{
        .hidden_size = 2816LL,
        .intermediate_size = 704LL,
        .num_experts = 128,
        .top_k = 8,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };
    const MoeLayerGeometry nvfp4_geom{
        .hidden_size = 2048LL,
        .intermediate_size = 512LL,
        .num_experts = 256,
        .top_k = 8,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = 1.0e-6F,
    };

    const MoeDispatchCalibration cal36 = default_moe_dispatch_calibration(36);
    EXPECT_EQ(cal36.hybrid_min_avg_me, kMoeDefaultHybridMinAvgMe);
    EXPECT_EQ(cal36.grouped_min_avg_me, kMoeDefaultGroupedMinAvgMe);

    // INT4_SYM_G32 (E=128, top_k=8): M<=32 TileOnly, M in {64, 128} HybridSplit, M>=256 GroupedOnly.
    for (const int64_t m : {1LL, 2LL, 4LL, 8LL, 16LL, 32LL}) {
        EXPECT_EQ(select_moe_dispatch_mode(m, int4_geom, cal36), MoeDispatchMode::TileOnly)
            << "INT4 m=" << m;
    }
    EXPECT_EQ(select_moe_dispatch_mode(64LL, int4_geom, cal36), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(128LL, int4_geom, cal36), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(256LL, int4_geom, cal36), MoeDispatchMode::GroupedOnly);
    EXPECT_EQ(select_moe_dispatch_mode(512LL, int4_geom, cal36), MoeDispatchMode::GroupedOnly);

    // NVFP4_PLANES (E=256, top_k=8): M<=64 TileOnly, M in {128, 256} HybridSplit, M>=512 GroupedOnly.
    for (const int64_t m : {1LL, 2LL, 4LL, 8LL, 16LL, 32LL, 64LL}) {
        EXPECT_EQ(select_moe_dispatch_mode(m, nvfp4_geom, cal36), MoeDispatchMode::TileOnly)
            << "NVFP4 m=" << m;
    }
    EXPECT_EQ(select_moe_dispatch_mode(128LL, nvfp4_geom, cal36), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(256LL, nvfp4_geom, cal36), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(512LL, nvfp4_geom, cal36), MoeDispatchMode::GroupedOnly);

    // Full-rate BF16 workstation SKU shifts INT4 transition up 2x while keeping NVFP4 unchanged.
    const MoeDispatchCalibration full_rate =
        calibrate_moe_dispatch_from_roofline(188, 500.0, 1000.0);
    EXPECT_EQ(select_moe_dispatch_mode(64LL, int4_geom, full_rate), MoeDispatchMode::TileOnly);
    EXPECT_EQ(select_moe_dispatch_mode(128LL, int4_geom, full_rate), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(256LL, int4_geom, full_rate), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(512LL, int4_geom, full_rate), MoeDispatchMode::GroupedOnly);
    EXPECT_EQ(select_moe_dispatch_mode(128LL, nvfp4_geom, full_rate), MoeDispatchMode::HybridSplit);
    EXPECT_EQ(select_moe_dispatch_mode(512LL, nvfp4_geom, full_rate), MoeDispatchMode::GroupedOnly);

    // Overflow boundary checks for select_moe_dispatch_mode (must never invert under extreme values).
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
    {
        MoeDispatchCalibration extreme = cal36;
        extreme.hybrid_min_avg_me = kI64Max;
        extreme.grouped_min_avg_me = kI64Max;
        EXPECT_EQ(select_moe_dispatch_mode(256LL, int4_geom, extreme), MoeDispatchMode::TileOnly);
        EXPECT_EQ(select_moe_dispatch_mode(kI64Max, int4_geom, extreme), MoeDispatchMode::TileOnly);

        MoeLayerGeometry eq_ke_geom = int4_geom;
        eq_ke_geom.num_experts = 8;
        eq_ke_geom.top_k = 8;
        EXPECT_EQ(select_moe_dispatch_mode(kI64Max, eq_ke_geom, extreme),
                  MoeDispatchMode::GroupedOnly);
    }
    {
        MoeDispatchCalibration high_grouped = cal36;
        high_grouped.hybrid_min_avg_me = 4LL;
        high_grouped.grouped_min_avg_me = kI64Max;
        EXPECT_EQ(select_moe_dispatch_mode(256LL, int4_geom, high_grouped),
                  MoeDispatchMode::HybridSplit);
        EXPECT_EQ(select_moe_dispatch_mode(kI64Max, int4_geom, high_grouped),
                  MoeDispatchMode::HybridSplit);
    }
    EXPECT_EQ(select_moe_dispatch_mode(kI64Max, int4_geom, cal36), MoeDispatchMode::GroupedOnly);
    EXPECT_EQ(select_moe_dispatch_mode(kI64Max, nvfp4_geom, cal36), MoeDispatchMode::GroupedOnly);

    // Scratch layout alignment, mode-specific active slices, and negative guards.
    for (const int64_t m : {8LL, 128LL, 256LL}) {
        const MoeInt4DispatchScratchLayout l =
            moe_int4_dispatch_scratch_layout(m, int4_geom, cal36);
        ASSERT_GT(l.total_bytes, 0U);
        EXPECT_EQ(l.block_m, kMoeDefaultPrefillBlockM);
        EXPECT_EQ(l.align_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l.slot_out_bf16_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l.compute_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l.total_bytes % kMoeScratchAlignBytes, 0U);
        if (l.mode == MoeDispatchMode::TileOnly) {
            EXPECT_GT(l.tile.total_bytes, 0U);
            EXPECT_EQ(l.grouped.total_bytes, 0U);
        } else if (l.mode == MoeDispatchMode::GroupedOnly) {
            EXPECT_EQ(l.tile.total_bytes, 0U);
            EXPECT_GT(l.grouped.total_bytes, 0U);
        } else {
            EXPECT_GT(l.tile.total_bytes, 0U);
            EXPECT_GT(l.grouped.total_bytes, 0U);
        }
    }

    for (const int64_t m : {8LL, 128LL, 512LL}) {
        const MoeNvfp4DispatchScratchLayout l_c1 =
            moe_nvfp4_dispatch_scratch_layout(m, nvfp4_geom, cal36, 0.0F);
        const MoeNvfp4DispatchScratchLayout l_c2 =
            moe_nvfp4_dispatch_scratch_layout(m, nvfp4_geom, cal36, 0.03125F);
        ASSERT_GT(l_c1.total_bytes, 0U);
        ASSERT_GT(l_c2.total_bytes, 0U);
        EXPECT_EQ(l_c1.block_m, kMoeDefaultPrefillBlockM);
        EXPECT_EQ(l_c2.block_m, kMoeDefaultPrefillBlockM);
        EXPECT_EQ(l_c1.grouped_mode, MoeNvfp4GroupedMode::Bf16Intermediate);
        EXPECT_EQ(l_c2.grouped_mode, MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
        EXPECT_EQ(l_c1.align_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l_c1.slot_out_bf16_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l_c1.compute_offset % kMoeScratchAlignBytes, 0U);
        EXPECT_EQ(l_c1.total_bytes % kMoeScratchAlignBytes, 0U);
        if (l_c2.mode == MoeDispatchMode::GroupedOnly) {
            EXPECT_EQ(l_c2.tile.total_bytes, 0U);
            EXPECT_LT(l_c2.grouped.total_bytes, l_c1.grouped.total_bytes);
        }
    }

    EXPECT_EQ(moe_int4_dispatch_scratch_layout(0LL, int4_geom, cal36).total_bytes, 0U);
    EXPECT_EQ(moe_int4_dispatch_scratch_layout(8LL, nvfp4_geom, cal36).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(8LL, int4_geom, cal36, 0.0F).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(8LL, nvfp4_geom, cal36, -1.0F).total_bytes, 0U);
}

} // namespace
} // namespace warp::kernels
