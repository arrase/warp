#include "warpinfer/bench.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace warpinfer {
namespace {

TEST(BenchGpuTest, SelfTestProducesValidResultAndTelemetryOnHardware) {
    const BenchResult result = run_self_test(10, 50);

    EXPECT_EQ(result.schema_version, 1U);
    EXPECT_FALSE(result.git_sha.empty());
    EXPECT_FALSE(result.cuda_version.empty());
    EXPECT_FALSE(result.driver_version.empty());
    EXPECT_FALSE(result.gpu_name.empty());
    EXPECT_FALSE(result.gpu_slug.empty());
    const size_t underscore = result.gpu_slug.rfind('_');
    ASSERT_NE(underscore, std::string::npos);
    ASSERT_GT(result.gpu_slug.size(), underscore + 2);
    ASSERT_EQ(result.gpu_slug.back(), 'g');
    const int slug_gib =
        std::stoi(result.gpu_slug.substr(underscore + 1, result.gpu_slug.size() - underscore - 2));
    EXPECT_GT(slug_gib, 0);
    if (result.gpu_name == "NVIDIA GeForce RTX 5060 Ti") {
        EXPECT_EQ(result.gpu_slug, "rtx5060ti_16g");
    }
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.cpu_model.empty());
    EXPECT_FALSE(result.cpu_isa.empty());

    ASSERT_EQ(result.cases.size(), 1U);
    const BenchCase& c = result.cases[0];
    EXPECT_EQ(c.id, "self_test_kernel_latency");
    EXPECT_EQ(c.level, "L1");
    EXPECT_EQ(c.suite, "self_test");
    EXPECT_EQ(c.metric, "kernel_latency");
    EXPECT_EQ(c.unit, "ms");
    EXPECT_EQ(c.direction, "lower_is_better");
    EXPECT_GT(c.stats.min, 0.0);
    EXPECT_LE(c.stats.min, c.stats.p50);
    EXPECT_LE(c.stats.p50, c.stats.p95);
    EXPECT_LE(c.stats.p95, c.stats.p99);
    EXPECT_GE(c.stats.iqr, 0.0);
    EXPECT_GT(c.vram_peak_mib, 0.0);
    EXPECT_DOUBLE_EQ(c.pinned_ram_peak_mib, 0.0);
    EXPECT_GT(c.rss_peak_mib, 0.0);

    ASSERT_TRUE(c.telemetry.has_value());
    EXPECT_GT(c.telemetry->sm_clock_mhz_before, 0U);
    EXPECT_GT(c.telemetry->sm_clock_mhz_after, 0U);
    EXPECT_GT(c.telemetry->mem_clock_mhz_before, 0U);
    EXPECT_GT(c.telemetry->mem_clock_mhz_after, 0U);
    EXPECT_GT(c.telemetry->temp_c_before, 0U);
    EXPECT_GT(c.telemetry->temp_c_after, 0U);
    EXPECT_EQ(result.clocks_event_reasons, c.telemetry->clocks_event_reasons);
    EXPECT_EQ(result.throttled, is_throttled(result.clocks_event_reasons));

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    EXPECT_FALSE(j.at("gpu_name").get<std::string>().empty());
    EXPECT_EQ(j.at("gpu_slug").get<std::string>(), result.gpu_slug);
    EXPECT_FALSE(j.at("driver_version").get<std::string>().empty());
    EXPECT_FALSE(j.at("cuda_version").get<std::string>().empty());
    EXPECT_GT(j.at("sm_count").get<int>(), 0);
    EXPECT_GT(j.at("vram_usable_mib").get<double>(), 0.0);
    EXPECT_TRUE(j.at("prober_roofline").is_null());
    EXPECT_TRUE(j.at("model_id").is_null());
    EXPECT_TRUE(j.at("model_sha256").is_null());

    ASSERT_TRUE(j.at("cases").is_array());
    ASSERT_EQ(j.at("cases").size(), 1U);
    const auto& jc = j.at("cases").at(0);
    EXPECT_LE(jc.at("min").get<double>(), jc.at("p50").get<double>());
    EXPECT_LE(jc.at("p50").get<double>(), jc.at("p95").get<double>());
    EXPECT_LE(jc.at("p95").get<double>(), jc.at("p99").get<double>());
    EXPECT_GE(jc.at("iqr").get<double>(), 0.0);
    EXPECT_GT(jc.at("rss_peak_mib").get<double>(), 0.0);
    ASSERT_TRUE(jc.at("telemetry").is_object());
    EXPECT_GT(jc.at("telemetry").at("sm_clock_mhz_after").get<uint32_t>(), 0U);
    EXPECT_GT(jc.at("telemetry").at("mem_clock_mhz_after").get<uint32_t>(), 0U);
    EXPECT_GT(jc.at("telemetry").at("temp_c_after").get<uint32_t>(), 0U);
}

TEST(BenchGpuTest, RejectsInvalidWarmupOrL1IterationCount) {
    EXPECT_THROW((void)run_self_test(0, 30), std::invalid_argument);
    EXPECT_THROW((void)run_self_test(1, 29), std::invalid_argument);
}

} // namespace
} // namespace warpinfer
