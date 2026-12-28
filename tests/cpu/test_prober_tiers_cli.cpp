#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/nvml.hpp"
#include "warp/prober_core.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace warp {
namespace {

std::set<std::string> object_keys(const nlohmann::json& obj) {
    std::set<std::string> keys;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        keys.insert(it.key());
    }
    return keys;
}

void copy_cstr_field(std::span<char> dst, std::string_view src) {
    std::memset(dst.data(), 0, dst.size());
    const size_t n = std::min(src.size(), dst.size() - 1U);
    std::memcpy(dst.data(), src.data(), n);
}

// ============================================================================
// Roofline math, Desktop/Headless, Full 8-GPU 16-96 GB Tier Matrix, CLI/Formatters
// ============================================================================

TEST(RooflineAndClassificationTest, TensorBurstCeilingsAndDesktopVsHeadless) {
    // Brand + name fallback classification (telemetry only).
    EXPECT_TRUE(classify_is_geforce(kNvmlBrandGeForce, "Unknown GPU"));
    EXPECT_FALSE(classify_is_geforce(17U, "NVIDIA GeForce RTX 5090"));
    EXPECT_TRUE(classify_is_geforce(kNvmlBrandUnknown, "NVIDIA GeForce RTX 5060 Ti"));
    EXPECT_FALSE(classify_is_geforce(kNvmlBrandUnknown, "NVIDIA RTX PRO 6000"));
    EXPECT_TRUE(classify_is_geforce(std::nullopt, "NVIDIA GeForce RTX 5090"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA RTX PRO 6000"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA GeForce RTX PRO"));
    EXPECT_FALSE(classify_is_geforce(std::nullopt, "NVIDIA Blackwell"));

    // Measured Tensor Core ceilings derived from synthetic MMA bursts (brand-agnostic).
    // Half-rate BF16 sample: 206.4 TOPS INT8, 51.6 TFLOPS BF16 over 1.5 ms.
    const auto half_rate = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 206.4e12 * 1.5e-3,
        .bf16_ops = 51.6e12 * 1.5e-3,
        .int8_ns = 1.5e6,
        .bf16_ns = 1.5e6,
    });
    EXPECT_NEAR(half_rate.bf16_tflops, 51.6, 1e-9);
    EXPECT_NEAR(half_rate.int8_tops, 206.4, 1e-9);
    EXPECT_DOUBLE_EQ(half_rate.fp8_tflops, half_rate.int8_tops);
    EXPECT_DOUBLE_EQ(half_rate.nvfp4_tflops, 2.0 * half_rate.int8_tops);
    EXPECT_NEAR(half_rate.fp8_tflops / half_rate.bf16_tflops, 4.0, 1e-12);

    // Full-rate BF16 sample: 1000.0 TOPS INT8, 500.0 TFLOPS BF16 over 2.0 ms.
    const auto full_rate = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 1000.0e12 * 2.0e-3,
        .bf16_ops = 500.0e12 * 2.0e-3,
        .int8_ns = 2.0e6,
        .bf16_ns = 2.0e6,
    });
    EXPECT_NEAR(full_rate.bf16_tflops, 500.0, 1e-9);
    EXPECT_NEAR(full_rate.int8_tops, 1000.0, 1e-9);
    EXPECT_DOUBLE_EQ(full_rate.fp8_tflops, 1000.0);
    EXPECT_DOUBLE_EQ(full_rate.nvfp4_tflops, 2000.0);
    EXPECT_NEAR(full_rate.fp8_tflops / full_rate.bf16_tflops, 2.0, 1e-12);

    // Degenerate / zero / negative samples return zero without NaN or Inf.
    const auto empty_burst = tensor_ceilings_from_bursts(TensorBurstSample{});
    EXPECT_DOUBLE_EQ(empty_burst.bf16_tflops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(empty_burst.nvfp4_tflops, 0.0);

    const auto partial_burst = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = -1.0,
        .bf16_ops = 100.0e9,
        .int8_ns = 1.0e6,
        .bf16_ns = 1.0e6,
    });
    EXPECT_DOUBLE_EQ(partial_burst.bf16_tflops, 100.0);
    EXPECT_DOUBLE_EQ(partial_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(partial_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(partial_burst.nvfp4_tflops, 0.0);

    const auto zero_ns_burst = tensor_ceilings_from_bursts(TensorBurstSample{
        .int8_ops = 100.0e9,
        .bf16_ops = 100.0e9,
        .int8_ns = 0.0,
        .bf16_ns = -1.0,
    });
    EXPECT_DOUBLE_EQ(zero_ns_burst.bf16_tflops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.int8_tops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.fp8_tflops, 0.0);
    EXPECT_DOUBLE_EQ(zero_ns_burst.nvfp4_tflops, 0.0);

    // Desktop vs Headless classification.
    const uint64_t total_16g = 16ULL * kGiB;
    EXPECT_TRUE(classify_is_desktop(true, 0U, total_16g, total_16g));
    EXPECT_TRUE(classify_is_desktop(false, 2U, total_16g, total_16g));
    EXPECT_FALSE(classify_is_desktop(false, 0U, total_16g, total_16g - 512ULL * kMiB));

    // NVML unavailable / PID-namespaced fallback at exact 1.1 GiB threshold.
    EXPECT_FALSE(classify_is_desktop(std::nullopt, std::nullopt, total_16g,
                                     total_16g - kDesktopVramFallbackBytes));
    EXPECT_TRUE(classify_is_desktop(std::nullopt, std::nullopt, total_16g,
                                    total_16g - kDesktopVramFallbackBytes - 1ULL));
    EXPECT_TRUE(classify_is_desktop(false, 0U, total_16g, total_16g - 1500ULL * kMiB));
    EXPECT_FALSE(classify_is_desktop(std::nullopt, std::nullopt, total_16g, total_16g + 1ULL));

    // GPU slug normalization check.
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 6000", 97887.0), "rtxpro6000_96g");
    EXPECT_THROW(
        (void)normalize_gpu_slug("NVIDIA RTX 5090", std::numeric_limits<double>::infinity()),
        std::invalid_argument);
}

struct Sm120SkuSpec {
    const char* name;
    uint32_t sm_count;
    uint64_t nominal_vram_bytes;
    uint64_t real_vram_bytes;
    warp_gpu_tier_t expected_tier;
    warp_profile_t expected_profile;
    bool expected_cpu_moe;
    uint64_t expected_cublaslt_bytes;
    uint64_t expected_nominal_graphs_bytes;
    uint64_t expected_real_graphs_bytes;
    bool expected_green_ctx;
    uint32_t expected_p0_sms;
    uint32_t expected_backfill_sms;
    uint32_t expected_p2_quantum_us;
};

class Sm120TierMatrixTest : public ::testing::TestWithParam<Sm120SkuSpec> {};

TEST_P(Sm120TierMatrixTest, VerifiesNominalRealDesktopAndHeadlessBudgets) {
    const Sm120SkuSpec& sku = GetParam();

    struct Variant {
        const char* label;
        uint64_t vram_total;
        uint64_t vram_free;
        uint64_t desktop_reserve;
        uint64_t expected_graphs;
    };

    const std::array<Variant, 4> variants{{
        {"nominal_headless", sku.nominal_vram_bytes, sku.nominal_vram_bytes - 256ULL * kMiB, 0ULL,
         sku.expected_nominal_graphs_bytes},
        {"nominal_desktop", sku.nominal_vram_bytes, sku.nominal_vram_bytes - 1536ULL * kMiB,
         512ULL * kMiB, sku.expected_nominal_graphs_bytes},
        {"real_headless", sku.real_vram_bytes, sku.real_vram_bytes - 256ULL * kMiB, 0ULL,
         sku.expected_real_graphs_bytes},
        {"real_desktop", sku.real_vram_bytes, sku.real_vram_bytes - 1536ULL * kMiB, 256ULL * kMiB,
         sku.expected_real_graphs_bytes},
    }};

    for (const auto& v : variants) {
        SCOPED_TRACE(std::string(sku.name) + "/" + v.label);

        const TierBudgetOutcome outcome =
            compute_tier_budget(TierBudgetInput{.vram_total_bytes = v.vram_total,
                                                .vram_free_bytes = v.vram_free,
                                                .desktop_reserve_bytes = v.desktop_reserve,
                                                .sm_count = sku.sm_count});
        ASSERT_TRUE(outcome.ok());
        ASSERT_EQ(outcome.status, WARP_OK);
        const TierBudget& b = *outcome.budget;

        EXPECT_EQ(b.tier, sku.expected_tier);
        EXPECT_EQ(b.tier_default_profile, sku.expected_profile);
        EXPECT_EQ(b.cpu_moe_capable, sku.expected_cpu_moe);

        EXPECT_EQ(b.va_scratch_bytes, 224ULL * kMiB);
        EXPECT_EQ(b.cuda_graphs_pool_bytes, v.expected_graphs);
        EXPECT_EQ(b.cublaslt_workspaces_bytes, sku.expected_cublaslt_bytes);
        EXPECT_EQ(b.base_runtime_overhead_bytes,
                  b.va_scratch_bytes + b.cuda_graphs_pool_bytes + b.cublaslt_workspaces_bytes);

        // Every runtime overhead component must be an exact multiple of 2 MiB.
        EXPECT_EQ(b.va_scratch_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.cuda_graphs_pool_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.cublaslt_workspaces_bytes % kHugePageAlign2M, 0ULL);
        EXPECT_EQ(b.base_runtime_overhead_bytes % kHugePageAlign2M, 0ULL);

        const uint64_t expected_usable = sat_sub_u64(v.vram_free, v.desktop_reserve);
        EXPECT_EQ(b.vram_usable_bytes, expected_usable);
        EXPECT_EQ(b.vram_budget_for_arenas_bytes,
                  sat_sub_u64(expected_usable, b.base_runtime_overhead_bytes));

        // Dynamic pinned MMU overhead is accounted separately on top of base_runtime_overhead.
        const uint64_t dynamic_mmu_16g = pinned_mmu_vram_overhead_bytes(16ULL * kGiB);
        EXPECT_EQ(dynamic_mmu_16g, 32ULL * kMiB);
        EXPECT_GT(b.vram_budget_for_arenas_bytes, dynamic_mmu_16g);

        EXPECT_EQ(b.green_ctx_enabled, sku.expected_green_ctx);
        EXPECT_EQ(b.green_ctx_p0_sms, sku.expected_p0_sms);
        EXPECT_EQ(b.green_ctx_backfill_sms, sku.expected_backfill_sms);
        EXPECT_EQ(b.p2_quantum_us, sku.expected_p2_quantum_us);
    }
}

INSTANTIATE_TEST_SUITE_P(All8Sm120Skus, Sm120TierMatrixTest,
                         ::testing::Values(
                             // 1. RTX 5060 Ti 16 GB (36 SMs): nominal 748 MiB = 224 + 492 + 32
                             Sm120SkuSpec{.name = "RTX_5060_Ti_16GB",
                                          .sm_count = 36U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WARP_TIER_16G,
                                          .expected_profile = WARP_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 32ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 0U,
                                          .expected_backfill_sms = 36U,
                                          .expected_p2_quantum_us = 700U},
                             // 2. RTX 5070 Ti 16 GB (70 SMs): nominal 780 MiB = 224 + 492 + 64
                             Sm120SkuSpec{.name = "RTX_5070_Ti_16GB",
                                          .sm_count = 70U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WARP_TIER_16G,
                                          .expected_profile = WARP_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 62U,
                                          .expected_p2_quantum_us = 1200U},
                             // 3. RTX 5080 16 GB (84 SMs): nominal 780 MiB = 224 + 492 + 64
                             Sm120SkuSpec{.name = "RTX_5080_16GB",
                                          .sm_count = 84U,
                                          .nominal_vram_bytes = 16ULL * kGiB,
                                          .real_vram_bytes = 15852ULL * kMiB,
                                          .expected_tier = WARP_TIER_16G,
                                          .expected_profile = WARP_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 492ULL * kMiB,
                                          .expected_real_graphs_bytes = 476ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 76U,
                                          .expected_p2_quantum_us = 1200U},
                             // 4. RTX PRO 4000 24 GB (70 SMs): nominal 1026 MiB = 224 + 738 + 64
                             Sm120SkuSpec{.name = "RTX_PRO_4000_24GB",
                                          .sm_count = 70U,
                                          .nominal_vram_bytes = 24ULL * kGiB,
                                          .real_vram_bytes = 23040ULL * kMiB,
                                          .expected_tier = WARP_TIER_24G,
                                          .expected_profile = WARP_PROFILE_HYBRID_ELASTIC,
                                          .expected_cpu_moe = true,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 738ULL * kMiB,
                                          .expected_real_graphs_bytes = 692ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 62U,
                                          .expected_p2_quantum_us = 1200U},
                             // 5. RTX PRO 4500 32 GB (82 SMs): nominal 1272 MiB = 224 + 984 + 64
                             Sm120SkuSpec{.name = "RTX_PRO_4500_32GB",
                                          .sm_count = 82U,
                                          .nominal_vram_bytes = 32ULL * kGiB,
                                          .real_vram_bytes = 30720ULL * kMiB,
                                          .expected_tier = WARP_TIER_32G,
                                          .expected_profile = WARP_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 984ULL * kMiB,
                                          .expected_real_graphs_bytes = 922ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 74U,
                                          .expected_p2_quantum_us = 1200U},
                             // 6. RTX 5090 32 GB (170 SMs): nominal 1272 MiB = 224 + 984 + 64
                             Sm120SkuSpec{.name = "RTX_5090_32GB",
                                          .sm_count = 170U,
                                          .nominal_vram_bytes = 32ULL * kGiB,
                                          .real_vram_bytes = 32607ULL * kMiB,
                                          .expected_tier = WARP_TIER_32G,
                                          .expected_profile = WARP_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 64ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 984ULL * kMiB,
                                          .expected_real_graphs_bytes = 980ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 16U,
                                          .expected_backfill_sms = 154U,
                                          .expected_p2_quantum_us = 1200U},
                             // 7. RTX PRO 5000 48 GB (110 SMs): nominal 1376 MiB = 224 + 1024 + 128
                             Sm120SkuSpec{.name = "RTX_PRO_5000_48GB",
                                          .sm_count = 110U,
                                          .nominal_vram_bytes = 48ULL * kGiB,
                                          .real_vram_bytes = 46080ULL * kMiB,
                                          .expected_tier = WARP_TIER_48G,
                                          .expected_profile = WARP_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 128ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 1024ULL * kMiB,
                                          .expected_real_graphs_bytes = 1024ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 8U,
                                          .expected_backfill_sms = 102U,
                                          .expected_p2_quantum_us = 1200U},
                             // 8. RTX PRO 6000 96 GB (188 SMs): nominal 1376 MiB = 224 + 1024 + 128
                             Sm120SkuSpec{.name = "RTX_PRO_6000_96GB",
                                          .sm_count = 188U,
                                          .nominal_vram_bytes = 96ULL * kGiB,
                                          .real_vram_bytes = 92160ULL * kMiB,
                                          .expected_tier = WARP_TIER_96G,
                                          .expected_profile = WARP_PROFILE_FULL_RESIDENT,
                                          .expected_cpu_moe = false,
                                          .expected_cublaslt_bytes = 128ULL * kMiB,
                                          .expected_nominal_graphs_bytes = 1024ULL * kMiB,
                                          .expected_real_graphs_bytes = 1024ULL * kMiB,
                                          .expected_green_ctx = false,
                                          .expected_p0_sms = 16U,
                                          .expected_backfill_sms = 172U,
                                          .expected_p2_quantum_us = 1200U}),
                         [](const ::testing::TestParamInfo<Sm120SkuSpec>& param_info) {
                             return std::string(param_info.param.name);
                         });

TEST(TierBudgetEdgeCasesTest, RejectsUnsupportedVramZeroSmsAndChecksBoundaries) {
    // 8 GB RTX 5060 Ti (< 12 GiB usable VRAM) -> WARP_ERR_UNSUPPORTED_GPU.
    const auto gpu_8g = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 8ULL * kGiB,
                                                            .vram_free_bytes = 7ULL * kGiB,
                                                            .desktop_reserve_bytes = 0ULL,
                                                            .sm_count = 36U});
    EXPECT_FALSE(gpu_8g.ok());
    EXPECT_EQ(gpu_8g.status, WARP_ERR_UNSUPPORTED_GPU);

    // 16 GB card pushed below 12 GiB by desktop_reserve -> WARP_ERR_UNSUPPORTED_GPU.
    const auto below_12g = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                               .vram_free_bytes = 12ULL * kGiB,
                                                               .desktop_reserve_bytes = 1ULL,
                                                               .sm_count = 36U});
    EXPECT_FALSE(below_12g.ok());
    EXPECT_EQ(below_12g.status, WARP_ERR_UNSUPPORTED_GPU);

    // sm_count == 0 -> WARP_ERR_INVALID_ARG.
    const auto zero_sm = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                             .vram_free_bytes = 15ULL * kGiB,
                                                             .desktop_reserve_bytes = 0ULL,
                                                             .sm_count = 0U});
    EXPECT_FALSE(zero_sm.ok());
    EXPECT_EQ(zero_sm.status, WARP_ERR_INVALID_ARG);

    // Odd SM counts align backfill_sms down to an even number.
    const auto odd_65 = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 16ULL * kGiB,
                                                            .vram_free_bytes = 15ULL * kGiB,
                                                            .desktop_reserve_bytes = 0ULL,
                                                            .sm_count = 65U});
    ASSERT_TRUE(odd_65.ok());
    EXPECT_EQ(odd_65.budget->green_ctx_p0_sms, 8U);
    EXPECT_EQ(odd_65.budget->green_ctx_backfill_sms, 56U);

    const auto odd_129 = compute_tier_budget(TierBudgetInput{.vram_total_bytes = 32ULL * kGiB,
                                                             .vram_free_bytes = 30ULL * kGiB,
                                                             .desktop_reserve_bytes = 0ULL,
                                                             .sm_count = 129U});
    ASSERT_TRUE(odd_129.ok());
    EXPECT_EQ(odd_129.budget->green_ctx_p0_sms, 16U);
    EXPECT_EQ(odd_129.budget->green_ctx_backfill_sms, 112U);

    // Tier classification boundaries.
    EXPECT_EQ(classify_gpu_tier(20ULL * kGiB - 1ULL), WARP_TIER_16G);
    EXPECT_EQ(classify_gpu_tier(20ULL * kGiB), WARP_TIER_24G);
    EXPECT_EQ(classify_gpu_tier(28ULL * kGiB - 1ULL), WARP_TIER_24G);
    EXPECT_EQ(classify_gpu_tier(28ULL * kGiB), WARP_TIER_32G);
    EXPECT_EQ(classify_gpu_tier(40ULL * kGiB - 1ULL), WARP_TIER_32G);
    EXPECT_EQ(classify_gpu_tier(40ULL * kGiB), WARP_TIER_48G);
    EXPECT_EQ(classify_gpu_tier(72ULL * kGiB - 1ULL), WARP_TIER_48G);
    EXPECT_EQ(classify_gpu_tier(72ULL * kGiB), WARP_TIER_96G);
}

TEST(Gddr7BenchBufferTest, ClampsByL2AndAvailableVram) {
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 15ULL * kGiB), 128ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(96ULL * kMiB, 31ULL * kGiB), 384ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(128ULL * kMiB, 90ULL * kGiB), 512ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(200ULL * kMiB, 90ULL * kGiB), 512ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(16ULL * kMiB, 15ULL * kGiB), 128ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB + kKiB, 15ULL * kGiB), 130ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 256ULL * kMiB), 32ULL * kMiB);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(32ULL * kMiB, 8ULL * kMiB), 0ULL);
    EXPECT_EQ(compute_gddr7_bench_buffer_bytes(std::numeric_limits<uint64_t>::max(), 90ULL * kGiB),
              512ULL * kMiB);
}

TEST(ProbeCliAndFormattersTest, ParsesCliNamesAndFormatsTextAndJson) {
    const std::string_view usage = probe_cli_usage();
    EXPECT_NE(usage.find("--device"), std::string_view::npos);
    EXPECT_NE(usage.find("--skip-benchmarks"), std::string_view::npos);
    EXPECT_NE(usage.find("--json"), std::string_view::npos);
    EXPECT_NE(usage.find("--check-sla"), std::string_view::npos);
    EXPECT_NE(usage.find("--help"), std::string_view::npos);

    // Valid CLI parses.
    const auto empty_res = parse_probe_cli_args({});
    ASSERT_TRUE(empty_res.ok());
    EXPECT_EQ(empty_res.options.device_index, 0);
    EXPECT_FALSE(empty_res.options.skip_benchmarks);
    EXPECT_FALSE(empty_res.options.json);
    EXPECT_FALSE(empty_res.options.check_sla);
    EXPECT_FALSE(empty_res.options.show_help);

    const std::array<std::string_view, 1> help_args{"-h"};
    const auto help_res = parse_probe_cli_args(help_args);
    ASSERT_TRUE(help_res.ok());
    EXPECT_TRUE(help_res.options.show_help);

    const std::array<std::string_view, 5> full_args{"--device", "2", "--skip-benchmarks", "--json",
                                                    "--check-sla"};
    const auto full_res = parse_probe_cli_args(full_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.device_index, 2);
    EXPECT_TRUE(full_res.options.skip_benchmarks);
    EXPECT_TRUE(full_res.options.json);
    EXPECT_TRUE(full_res.options.check_sla);

    // Invalid CLI arguments.
    const std::array<std::string_view, 1> missing_dev{"--device"};
    EXPECT_FALSE(parse_probe_cli_args(missing_dev).ok());
    const std::array<std::string_view, 2> empty_dev{"--device", ""};
    EXPECT_FALSE(parse_probe_cli_args(empty_dev).ok());
    const std::array<std::string_view, 2> bad_dev{"--device", "abc"};
    EXPECT_FALSE(parse_probe_cli_args(bad_dev).ok());
    const std::array<std::string_view, 2> neg_dev{"--device", "-1"};
    EXPECT_FALSE(parse_probe_cli_args(neg_dev).ok());
    const std::array<std::string_view, 1> unknown_flag{"--bogus"};
    const auto bad_flag_res = parse_probe_cli_args(unknown_flag);
    EXPECT_FALSE(bad_flag_res.ok());
    EXPECT_TRUE(bad_flag_res.show_usage);

    // Enum name tables (using only UBSan-valid enum bit-range values).
    EXPECT_EQ(warp_status_name(WARP_OK), "WARP_OK");
    EXPECT_EQ(warp_status_name(WARP_ERR_INVALID_ARG), "WARP_ERR_INVALID_ARG");
    EXPECT_EQ(warp_status_name(WARP_ERR_STRUCT_SIZE), "WARP_ERR_STRUCT_SIZE");
    EXPECT_EQ(warp_status_name(WARP_ERR_CUDA), "WARP_ERR_CUDA");
    EXPECT_EQ(warp_status_name(WARP_ERR_UNSUPPORTED_GPU), "WARP_ERR_UNSUPPORTED_GPU");
    EXPECT_EQ(warp_status_name(WARP_ERR_OUT_OF_MEMORY), "WARP_ERR_OUT_OF_MEMORY");
    EXPECT_EQ(warp_status_name(WARP_REFUSED_CAPACITY), "WARP_REFUSED_CAPACITY");
    EXPECT_EQ(warp_status_name(WARP_ERR_INTERNAL), "WARP_ERR_INTERNAL");

    EXPECT_EQ(warp_tier_name(WARP_TIER_UNKNOWN), "UNKNOWN");
    EXPECT_EQ(warp_tier_name(WARP_TIER_16G), "16G");
    EXPECT_EQ(warp_tier_name(WARP_TIER_24G), "24G");
    EXPECT_EQ(warp_tier_name(WARP_TIER_32G), "32G");
    EXPECT_EQ(warp_tier_name(WARP_TIER_48G), "48G");
    EXPECT_EQ(warp_tier_name(WARP_TIER_96G), "96G");
    EXPECT_EQ(warp_tier_name(static_cast<warp_gpu_tier_t>(7)), "UNKNOWN");

    EXPECT_EQ(warp_profile_name(WARP_PROFILE_HYBRID_ELASTIC), "HYBRID_ELASTIC");
    EXPECT_EQ(warp_profile_name(WARP_PROFILE_FULL_RESIDENT), "FULL_RESIDENT");

    EXPECT_EQ(warp_cpu_isa_name(WARP_CPU_ISA_SSE2), "SSE2");
    EXPECT_EQ(warp_cpu_isa_name(WARP_CPU_ISA_AVX2), "AVX2");
    EXPECT_EQ(warp_cpu_isa_name(WARP_CPU_ISA_AVX2_VNNI), "AVX2+VNNI");
    EXPECT_EQ(warp_cpu_isa_name(static_cast<warp_cpu_isa_t>(3)), "UNKNOWN");

    // Formatters (text + JSON) on populated result with cgroup_limited=1 & unlimited memlock.
    warp_prober_result_t res{};
    res.struct_size = static_cast<uint32_t>(sizeof(warp_prober_result_t));
    res.device_index = 0;
    copy_cstr_field(res.gpu_name, "NVIDIA GeForce RTX 5060 Ti");
    copy_cstr_field(res.gpu_slug, "rtx5060ti_16g");
    copy_cstr_field(res.pci_bus_id, "0000:01:00.0");
    copy_cstr_field(res.cuda_version, "13.1");
    copy_cstr_field(res.driver_version, "595.112.07");
    copy_cstr_field(res.cpu_model, "Intel Core Ultra 7 265K");
    res.compute_major = 12U;
    res.compute_minor = 0U;
    res.sm_count = 36U;
    res.is_geforce = 1U;
    res.is_desktop = 1U;
    res.nvml_available = 1U;
    res.gpu_numa_node = 0;
    res.numa_node_count = 1U;
    res.sm_clock_rated_mhz = 2572U;
    res.sm_clock_mhz = 2800U;
    res.nvml_max_sm_clock_mhz = 3090U;
    res.nvml_active_sm_clock_mhz = 2800U;
    res.pcie_curr_gen = 5U;
    res.pcie_curr_width = 8U;
    res.pcie_max_gen = 5U;
    res.pcie_max_width = 8U;
    res.tier = WARP_TIER_16G;
    res.tier_default_profile = WARP_PROFILE_HYBRID_ELASTIC;
    res.cpu_moe_capable = 1U;
    res.green_ctx_enabled = 0U;
    res.green_ctx_p0_sms = 0U;
    res.green_ctx_backfill_sms = 36U;
    res.p2_quantum_us = 700U;
    res.benchmarks_skipped = 0U;
    res.cpu_isa = WARP_CPU_ISA_AVX2_VNNI;
    res.cpu_physical_cores = 10U;
    res.cpu_p_cores = 6U;
    res.cpu_e_cores = 4U;
    res.cpu_worker_count = 3U;
    res.cpu_is_hybrid = 1U;
    res.worker_cpu_ids[0] = 2U;
    res.worker_cpu_ids[1] = 4U;
    res.worker_cpu_ids[2] = 12U;
    res.cma_nohugepage_required = 1U;
    res.cgroup_limited = 1U;
    res.l2_cache_bytes = 32ULL * kMiB;
    res.vram_total_bytes = 16ULL * kGiB;
    res.vram_free_bytes = 14ULL * kGiB;
    res.vram_usable_bytes = 14ULL * kGiB;
    res.va_scratch_bytes = 224ULL * kMiB;
    res.cuda_graphs_pool_bytes = 492ULL * kMiB;
    res.cublaslt_workspaces_bytes = 32ULL * kMiB;
    res.base_runtime_overhead_bytes = 748ULL * kMiB;
    res.vram_budget_for_arenas_bytes = 14ULL * kGiB - 748ULL * kMiB;
    res.cpu_llc_bytes = 30ULL * kMiB;
    res.host_mem_total_bytes = 32ULL * kGiB;
    res.host_mem_available_bytes = 24ULL * kGiB;
    res.cma_free_bytes = 2862116ULL * kKiB;
    res.cgroup_limit_bytes = 24ULL * kGiB;
    res.cgroup_current_bytes = 6ULL * kGiB;
    res.cgroup_inactive_file_bytes = 1ULL * kGiB;
    res.cgroup_available_bytes = 19ULL * kGiB;
    res.effective_host_total_bytes = 24ULL * kGiB;
    res.effective_host_avail_bytes = 19ULL * kGiB;
    res.os_ram_reserve_bytes = (24ULL * kGiB) / 10ULL;
    res.max_pinned_ram_budget_bytes = 19ULL * kGiB - res.os_ram_reserve_bytes;
    res.rlimit_memlock_bytes = std::numeric_limits<uint64_t>::max();
    res.vm_lck_bytes = 0ULL;
    res.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    res.max_mlock_budget_bytes = res.max_pinned_ram_budget_bytes;
    res.gddr7_bw_gbs = 424.0;
    res.ddr_bw_gbs = 78.4;
    res.pcie_h2d_gbs = 26.2;
    res.pcie_d2h_gbs = 25.9;
    res.bf16_tflops = 51.6096;
    res.fp8_tflops = 206.4384;
    res.int8_tops = 206.4384;
    res.nvfp4_tflops = 412.8768;
    res.probe_duration_ms = 34.5;

    const std::string text = format_probe_result_text(res);
    EXPECT_NE(text.find("NVIDIA GeForce RTX 5060 Ti"), std::string::npos);
    EXPECT_NE(text.find("SM sustained=2800 MHz, rated=2572 MHz"), std::string::npos);
    EXPECT_NE(text.find("cgroup v2: limited=yes"), std::string::npos);
    EXPECT_NE(text.find("RLIMIT_MEMLOCK=unlimited"), std::string::npos);
    EXPECT_NE(text.find("Workers: 3 [2, 4, 12]"), std::string::npos);
    EXPECT_NE(text.find("Empirical Roofline (measured):"), std::string::npos);
    EXPECT_NE(text.find("Measured Tensor Rate: BF16=512 ops/SM/clk, INT8=2048 ops/SM/clk"),
              std::string::npos);

    const auto parsed = nlohmann::json::parse(probe_result_to_json(res));
    EXPECT_EQ(parsed.at("gpu_slug").get<std::string>(), "rtx5060ti_16g");
    EXPECT_EQ(parsed.at("sm_clock_rated_mhz").get<uint32_t>(), 2572U);
    EXPECT_EQ(parsed.at("sm_clock_mhz").get<uint32_t>(), 2800U);
    EXPECT_FALSE(parsed.contains("sm_clock_khz"));
    EXPECT_EQ(parsed.at("tier").get<std::string>(), "16G");
    EXPECT_EQ(parsed.at("tier_default_profile").get<std::string>(), "HYBRID_ELASTIC");
    EXPECT_EQ(parsed.at("cpu_isa").get<std::string>(), "AVX2+VNNI");
    EXPECT_TRUE(parsed.at("cma_nohugepage_required").get<bool>());
    EXPECT_TRUE(parsed.at("cgroup_limited").get<bool>());
    EXPECT_EQ(parsed.at("worker_cpu_ids").get<std::vector<uint32_t>>(),
              (std::vector<uint32_t>{2U, 4U, 12U}));

    ASSERT_TRUE(parsed.at("prober_roofline").is_object());
    const auto& rl_json = parsed.at("prober_roofline");
    const std::set<std::string> expected_roofline_keys{
        "gddr7_bw_gbs", "ddr_bw_gbs",     "pcie_h2d_gbs",  "pcie_d2h_gbs",
        "bf16_tflops",  "fp8_tflops",     "int8_tops",     "nvfp4_tflops",
        "sm_clock_mhz", "l2_cache_bytes", "cpu_llc_bytes", "probe_duration_ms",
    };
    EXPECT_EQ(object_keys(rl_json), expected_roofline_keys);

    const ProberRoofline rl = prober_roofline_from_result(res);
    EXPECT_DOUBLE_EQ(rl_json.at("gddr7_bw_gbs").get<double>(), rl.gddr7_bw_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("ddr_bw_gbs").get<double>(), rl.ddr_bw_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("pcie_h2d_gbs").get<double>(), rl.pcie_h2d_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("pcie_d2h_gbs").get<double>(), rl.pcie_d2h_gbs);
    EXPECT_DOUBLE_EQ(rl_json.at("bf16_tflops").get<double>(), rl.bf16_tflops);
    EXPECT_DOUBLE_EQ(rl_json.at("fp8_tflops").get<double>(), rl.fp8_tflops);
    EXPECT_DOUBLE_EQ(rl_json.at("int8_tops").get<double>(), rl.int8_tops);
    EXPECT_DOUBLE_EQ(rl_json.at("nvfp4_tflops").get<double>(), rl.nvfp4_tflops);
    EXPECT_EQ(rl_json.at("sm_clock_mhz").get<uint32_t>(), rl.sm_clock_mhz);
    EXPECT_EQ(rl_json.at("l2_cache_bytes").get<uint64_t>(), rl.l2_cache_bytes);
    EXPECT_EQ(rl_json.at("cpu_llc_bytes").get<uint64_t>(), rl.cpu_llc_bytes);
    EXPECT_DOUBLE_EQ(rl_json.at("probe_duration_ms").get<double>(), rl.probe_duration_ms);

    // Alternate formatter branches: cgroup_limited=0, benchmarks_skipped=1, 0 workers, RTX PRO,
    // Headless, finite memlock.
    warp_prober_result_t alt{};
    alt.is_geforce = 0U;
    alt.is_desktop = 0U;
    alt.nvml_available = 0U;
    alt.cpu_moe_capable = 0U;
    alt.green_ctx_enabled = 1U;
    alt.benchmarks_skipped = 1U;
    alt.cpu_is_hybrid = 0U;
    alt.cpu_worker_count = 0U;
    alt.cma_nohugepage_required = 0U;
    alt.cgroup_limited = 0U;
    alt.sm_count = 36U;
    alt.sm_clock_rated_mhz = 2617U;
    alt.sm_clock_mhz = 0U;
    alt.rlimit_memlock_bytes = 64ULL * kMiB;
    alt.rlimit_memlock_remaining_bytes = 64ULL * kMiB;
    const std::string alt_text = format_probe_result_text(alt);
    EXPECT_NE(alt_text.find("RTX PRO, Headless, NVML=no"), std::string::npos);
    EXPECT_NE(alt_text.find("SM sustained=0 MHz, rated=2617 MHz"), std::string::npos);
    EXPECT_NE(alt_text.find("Workers: 0 [none]"), std::string::npos);
    EXPECT_NE(alt_text.find("cgroup v2: limited=no"), std::string::npos);
    EXPECT_NE(alt_text.find("Empirical Roofline (benchmarks skipped):"), std::string::npos);
    EXPECT_EQ(alt_text.find("Measured Tensor Rate:"), std::string::npos);
}

TEST(ProbeCliRunnerTest, HandlesHelpInvalidArgsErrorsFormattingAndSla) {
    // 1. --help exits 0 and prints usage.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--help"};
        const int rc = run_probe_cli(
            args,
            [](const warp_prober_options_t*, warp_prober_result_t*) { return WARP_ERR_INTERNAL; },
            out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(out.str(), probe_cli_usage());
        EXPECT_TRUE(err.str().empty());
    }

    // 2. Unknown arg exits 1 and writes error + usage to err.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--bogus"};
        const int rc = run_probe_cli(args, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("unknown argument '--bogus'"), std::string::npos);
        EXPECT_NE(err.str().find("Usage:"), std::string::npos);
    }

    // 3. Invalid --device value exits 1 and writes error without usage.
    {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 2> args{"--device", "-1"};
        const int rc = run_probe_cli(args, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("--device must be >= 0"), std::string::npos);
        EXPECT_EQ(err.str().find("Usage:"), std::string::npos);
    }

    // 4. Null run_fn exits 1 with error.
    {
        std::ostringstream out;
        std::ostringstream err;
        const int rc = run_probe_cli({}, ProbeRunFn{}, out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("null"), std::string::npos);
    }

    // 5. Stub run_fn returning WARP_ERR_UNSUPPORTED_GPU exits 1 and prints status name.
    {
        std::ostringstream out;
        std::ostringstream err;
        const int rc = run_probe_cli(
            {},
            [](const warp_prober_options_t* opts, warp_prober_result_t* res) {
                EXPECT_NE(opts, nullptr);
                EXPECT_NE(res, nullptr);
                return WARP_ERR_UNSUPPORTED_GPU;
            },
            out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(err.str().find("WARP_ERR_UNSUPPORTED_GPU"), std::string::npos);
    }

    auto make_stub = [](double duration_ms, warp_prober_options_t* captured_opts) -> ProbeRunFn {
        return [duration_ms, captured_opts](const warp_prober_options_t* opts,
                                            warp_prober_result_t* res) {
            if (captured_opts != nullptr && opts != nullptr) {
                *captured_opts = *opts;
            }
            copy_cstr_field(res->gpu_name, "NVIDIA GeForce RTX 5060 Ti");
            copy_cstr_field(res->gpu_slug, "rtx5060ti_16g");
            copy_cstr_field(res->pci_bus_id, "0000:01:00.0");
            copy_cstr_field(res->cuda_version, "13.1");
            copy_cstr_field(res->driver_version, "595.112.07");
            copy_cstr_field(res->cpu_model, "Test CPU");
            res->device_index = opts->device_index;
            res->tier = WARP_TIER_16G;
            res->tier_default_profile = WARP_PROFILE_HYBRID_ELASTIC;
            res->cpu_isa = WARP_CPU_ISA_AVX2_VNNI;
            res->benchmarks_skipped =
                ((opts->flags & WARP_PROBER_FLAG_SKIP_BENCHMARKS) != 0U) ? 1U : 0U;
            res->probe_duration_ms = duration_ms;
            return WARP_OK;
        };
    };

    // 6. Stub run_fn returning WARP_OK with probe_duration_ms = 42.5: text, --json, and --check-sla.
    {
        std::ostringstream out;
        std::ostringstream err;
        warp_prober_options_t captured{};
        const std::array<std::string_view, 1> args{"--check-sla"};
        const int rc = run_probe_cli(args, make_stub(42.5, &captured), out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(captured.struct_size, static_cast<uint32_t>(sizeof(warp_prober_options_t)));
        EXPECT_EQ(captured.device_index, 0);
        EXPECT_EQ(captured.flags, WARP_PROBER_FLAG_NONE);
        EXPECT_NE(out.str().find("NVIDIA GeForce RTX 5060 Ti"), std::string::npos);
        EXPECT_TRUE(err.str().empty());
    }
    {
        std::ostringstream out;
        std::ostringstream err;
        warp_prober_options_t captured{};
        const std::array<std::string_view, 5> args{"--device", "2", "--skip-benchmarks", "--json",
                                                   "--check-sla"};
        const int rc = run_probe_cli(args, make_stub(42.5, &captured), out, err);
        EXPECT_EQ(rc, 0);
        EXPECT_EQ(captured.device_index, 2);
        EXPECT_EQ(captured.flags, WARP_PROBER_FLAG_SKIP_BENCHMARKS);
        EXPECT_TRUE(err.str().empty());
        const auto parsed = nlohmann::json::parse(out.str());
        EXPECT_EQ(parsed.at("device_index").get<int>(), 2);
        EXPECT_EQ(parsed.at("gpu_slug").get<std::string>(), "rtx5060ti_16g");
        EXPECT_TRUE(parsed.at("benchmarks_skipped").get<bool>());
        EXPECT_DOUBLE_EQ(parsed.at("probe_duration_ms").get<double>(), 42.5);
    }

    // 7. --check-sla fails at exact SLA boundary (150.0 ms) and above (150.5 ms).
    for (const double slow_ms : std::array<double, 2>{150.0, 150.5}) {
        std::ostringstream out;
        std::ostringstream err;
        const std::array<std::string_view, 1> args{"--check-sla"};
        const int rc = run_probe_cli(args, make_stub(slow_ms, nullptr), out, err);
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(out.str().empty());
        EXPECT_NE(err.str().find("exceeded SLA limit"), std::string::npos);
    }
}

} // namespace
} // namespace warp
