#include "warpinfer/bench.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace warpinfer {
namespace {

std::set<std::string> object_keys(const nlohmann::json& obj) {
    std::set<std::string> keys;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        keys.insert(it.key());
    }
    return keys;
}

TEST(BenchStatsTest, ComputesExactLinearInterpolationOnUnsortedSamples) {
    const std::vector<double> samples{5.0, 1.0, 4.0, 2.0, 3.0};
    const BenchStats stats = compute_stats(samples);

    EXPECT_DOUBLE_EQ(stats.min, 1.0);
    EXPECT_DOUBLE_EQ(stats.p50, 3.0);
    EXPECT_NEAR(stats.p95, 4.8, 1e-12);
    EXPECT_NEAR(stats.p99, 4.96, 1e-12);
    EXPECT_DOUBLE_EQ(stats.iqr, 2.0);
}

TEST(BenchStatsTest, ComputesExactPercentilesForHundredOneElements) {
    std::vector<double> samples;
    samples.reserve(101);
    for (int i = 100; i >= 0; --i) {
        samples.push_back(static_cast<double>(i));
    }
    const BenchStats stats = compute_stats(samples);

    EXPECT_DOUBLE_EQ(stats.min, 0.0);
    EXPECT_DOUBLE_EQ(stats.p50, 50.0);
    EXPECT_DOUBLE_EQ(stats.p95, 95.0);
    EXPECT_DOUBLE_EQ(stats.p99, 99.0);
    EXPECT_DOUBLE_EQ(stats.iqr, 50.0);
}

TEST(BenchStatsTest, HandlesSingleSampleAndRejectsEmpty) {
    const BenchStats single = compute_stats({42.5});
    EXPECT_DOUBLE_EQ(single.min, 42.5);
    EXPECT_DOUBLE_EQ(single.p50, 42.5);
    EXPECT_DOUBLE_EQ(single.p95, 42.5);
    EXPECT_DOUBLE_EQ(single.p99, 42.5);
    EXPECT_DOUBLE_EQ(single.iqr, 0.0);

    EXPECT_THROW((void)compute_stats({}), std::invalid_argument);
}

TEST(GpuSlugTest, NormalizesTargetBlackwellAndVendorPrefixedNames) {
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 16311.0), "rtx5060ti_16g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 15846.75), "rtx5060ti_16g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5090", 32607.0), "rtx5090_32g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 6000", 97887.0), "rtxpro6000_96g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 4000", 24576.0), "rtxpro4000_24g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA Quadro RTX 6000", 24576.0), "rtx6000_24g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA Tesla H100", 81920.0), "h100_80g");
}

TEST(ThrottleMaskTest, MatchesExactHardwareAndThermalSlowdownBitsOnly) {
    EXPECT_EQ(kNvmlThrottleMask, 0xE8ULL);

    EXPECT_TRUE(is_throttled(0x08ULL));
    EXPECT_TRUE(is_throttled(0x20ULL));
    EXPECT_TRUE(is_throttled(0x40ULL));
    EXPECT_TRUE(is_throttled(0x80ULL));
    EXPECT_TRUE(is_throttled(0xE8ULL));
    EXPECT_TRUE(is_throttled(0x04ULL | 0x20ULL));

    EXPECT_FALSE(is_throttled(0x0ULL));
    EXPECT_FALSE(is_throttled(0x01ULL));
    EXPECT_FALSE(is_throttled(0x02ULL));
    EXPECT_FALSE(is_throttled(0x04ULL));
    EXPECT_FALSE(is_throttled(0x10ULL));
    EXPECT_FALSE(is_throttled(0x100ULL));
    EXPECT_FALSE(is_throttled(0x107ULL));
    EXPECT_FALSE(is_throttled(0x117ULL));
}

TEST(NvmlSessionTest, DegradesCleanlyWhenLibraryIsMissing) {
    NvmlSession session("/nonexistent/libnvidia-ml.so.1");
    EXPECT_FALSE(session.available());
    EXPECT_TRUE(session.driver_version().empty());
    EXPECT_EQ(session.device_by_pci_bus_id("0000:01:00.0"), nullptr);
    EXPECT_FALSE(session.sample_device(nullptr).has_value());
    EXPECT_FALSE(session.query_total_vram_mib(nullptr).has_value());
    EXPECT_FALSE(session.current_process_vram_mib(nullptr).has_value());
}

TEST(MeasureCpuTest, ExecutesWarmupAndMeasuredIterations) {
    int calls = 0;
    volatile uint64_t sink = 0;
    const auto samples = measure_cpu_ms(3, 10, [&]() {
        ++calls;
        uint64_t acc = 0;
        for (int i = 0; i < 1000; ++i) {
            acc += static_cast<uint64_t>(i);
        }
        sink = acc;
    });

    EXPECT_EQ(calls, 13);
    ASSERT_EQ(samples.size(), 10U);
    for (double ms : samples) {
        EXPECT_GE(ms, 0.0);
    }
    const uint64_t final_sink = sink;
    EXPECT_GT(final_sink, 0ULL);

    EXPECT_THROW((void)measure_cpu_ms(0, 5, [] {}), std::invalid_argument);
    EXPECT_THROW((void)measure_cpu_ms(1, 0, [] {}), std::invalid_argument);
}

BenchResult make_sample_bench_result() {
    BenchResult result;
    result.git_sha = "deadbeef";
    result.build_type = "Release";
    result.cuda_version = "13.1";
    result.driver_version = "595.112.07";
    result.gpu_name = "NVIDIA GeForce RTX 5060 Ti";
    result.gpu_slug = "rtx5060ti_16g";
    result.sm_count = 36;
    result.vram_usable_mib = 14800.5;
    result.cpu_model = "Test CPU";
    result.cpu_isa = "AVX2+VNNI";

    BenchCase case_unthrottled;
    case_unthrottled.id = "case_a";
    case_unthrottled.level = "L1";
    case_unthrottled.suite = "self_test";
    case_unthrottled.metric = "kernel_latency";
    case_unthrottled.unit = "ms";
    case_unthrottled.direction = "lower_is_better";
    case_unthrottled.stats = BenchStats{1.2, 1.4, 1.5, 1.0, 0.2};
    case_unthrottled.vram_peak_mib = 128.0;
    case_unthrottled.pinned_ram_peak_mib = 0.0;
    case_unthrottled.rss_peak_mib = 64.0;
    case_unthrottled.telemetry = NvmlTelemetry{
        2400U, 2600U, 7000U, 7001U, 25.5, 45.2, 42U, 46U, 0x04ULL,
    };

    BenchCase case_no_telemetry;
    case_no_telemetry.id = "case_b";
    case_no_telemetry.level = "L2";
    case_no_telemetry.suite = "engine";
    case_no_telemetry.metric = "throughput";
    case_no_telemetry.unit = "tok/s";
    case_no_telemetry.direction = "higher_is_better";
    case_no_telemetry.stats = BenchStats{150.0, 155.0, 158.0, 145.0, 4.0};
    case_no_telemetry.vram_peak_mib = 2048.0;
    case_no_telemetry.pinned_ram_peak_mib = 0.0;
    case_no_telemetry.rss_peak_mib = 512.0;
    case_no_telemetry.sla_limit = 100.0;
    case_no_telemetry.mbu_pct = 78.5;
    case_no_telemetry.mfu_pct = 42.0;
    case_no_telemetry.ddr_bw_pct = 65.0;

    result.cases.push_back(case_unthrottled);
    result.cases.push_back(case_no_telemetry);
    return result;
}

TEST(JsonSchemaTest, SerializesExactV1RootMetadata) {
    const BenchResult result = make_sample_bench_result();
    const auto j = nlohmann::json::parse(to_json(result));

    const std::set<std::string> expected_root_keys{
        "schema_version", "git_sha",         "build_type", "cuda_version",         "driver_version",
        "gpu_name",       "gpu_slug",        "sm_count",   "vram_usable_mib",      "cpu_model",
        "cpu_isa",        "prober_roofline", "throttled",  "clocks_event_reasons", "model_id",
        "model_sha256",   "cases",
    };
    EXPECT_EQ(object_keys(j), expected_root_keys);

    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    EXPECT_EQ(j.at("git_sha").get<std::string>(), "deadbeef");
    EXPECT_EQ(j.at("build_type").get<std::string>(), "Release");
    EXPECT_EQ(j.at("cuda_version").get<std::string>(), "13.1");
    EXPECT_EQ(j.at("driver_version").get<std::string>(), "595.112.07");
    EXPECT_EQ(j.at("gpu_name").get<std::string>(), "NVIDIA GeForce RTX 5060 Ti");
    EXPECT_EQ(j.at("gpu_slug").get<std::string>(), "rtx5060ti_16g");
    EXPECT_EQ(j.at("sm_count").get<int>(), 36);
    EXPECT_DOUBLE_EQ(j.at("vram_usable_mib").get<double>(), 14800.5);
    EXPECT_EQ(j.at("cpu_model").get<std::string>(), "Test CPU");
    EXPECT_EQ(j.at("cpu_isa").get<std::string>(), "AVX2+VNNI");
    EXPECT_TRUE(j.at("prober_roofline").is_null());
    EXPECT_FALSE(j.at("throttled").get<bool>());
    EXPECT_EQ(j.at("clocks_event_reasons").get<uint64_t>(), 0x04ULL);
    EXPECT_TRUE(j.at("model_id").is_null());
    EXPECT_TRUE(j.at("model_sha256").is_null());
}

TEST(JsonSchemaTest, SerializesExactV1CasesNullablesAndThrottleDerivation) {
    BenchResult result = make_sample_bench_result();
    const auto j = nlohmann::json::parse(to_json(result));
    ASSERT_EQ(j.at("cases").size(), 2U);

    const std::set<std::string> expected_case_keys{
        "id",
        "level",
        "suite",
        "metric",
        "unit",
        "direction",
        "p50",
        "p95",
        "p99",
        "min",
        "iqr",
        "vram_peak_mib",
        "pinned_ram_peak_mib",
        "rss_peak_mib",
        "sla_limit",
        "mbu_pct",
        "mfu_pct",
        "ddr_bw_pct",
        "telemetry",
    };
    const auto& c0 = j.at("cases").at(0);
    EXPECT_EQ(object_keys(c0), expected_case_keys);
    EXPECT_TRUE(c0.at("sla_limit").is_null());
    EXPECT_TRUE(c0.at("mbu_pct").is_null());
    EXPECT_TRUE(c0.at("mfu_pct").is_null());
    EXPECT_TRUE(c0.at("ddr_bw_pct").is_null());
    ASSERT_TRUE(c0.at("telemetry").is_object());

    const std::set<std::string> expected_telemetry_keys{
        "sm_clock_mhz_before", "sm_clock_mhz_after", "mem_clock_mhz_before",
        "mem_clock_mhz_after", "power_w_before",     "power_w_after",
        "temp_c_before",       "temp_c_after",       "clocks_event_reasons",
    };
    EXPECT_EQ(object_keys(c0.at("telemetry")), expected_telemetry_keys);
    EXPECT_EQ(c0.at("telemetry").at("sm_clock_mhz_before").get<uint32_t>(), 2400U);
    EXPECT_EQ(c0.at("telemetry").at("sm_clock_mhz_after").get<uint32_t>(), 2600U);
    EXPECT_EQ(c0.at("telemetry").at("clocks_event_reasons").get<uint64_t>(), 0x04ULL);

    const auto& c1 = j.at("cases").at(1);
    EXPECT_EQ(object_keys(c1), expected_case_keys);
    EXPECT_DOUBLE_EQ(c1.at("sla_limit").get<double>(), 100.0);
    EXPECT_DOUBLE_EQ(c1.at("mbu_pct").get<double>(), 78.5);
    EXPECT_DOUBLE_EQ(c1.at("mfu_pct").get<double>(), 42.0);
    EXPECT_DOUBLE_EQ(c1.at("ddr_bw_pct").get<double>(), 65.0);
    EXPECT_TRUE(c1.at("telemetry").is_null());

    // Inject thermal slowdown bit on second case and verify bitwise OR + throttled derivation.
    result.model_id = "gemma4:12b-it-qat";
    result.model_sha256 = "0123456789abcdef";
    result.cases[1].telemetry = NvmlTelemetry{
        2000U, 1800U, 7000U, 7000U, 150.0, 140.0, 82U, 85U, 0x20ULL,
    };

    const auto j_throttled = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j_throttled.at("clocks_event_reasons").get<uint64_t>(), 0x24ULL);
    EXPECT_TRUE(j_throttled.at("throttled").get<bool>());
    EXPECT_EQ(j_throttled.at("model_id").get<std::string>(), "gemma4:12b-it-qat");
    EXPECT_EQ(j_throttled.at("model_sha256").get<std::string>(), "0123456789abcdef");

    // Preserve explicit result.throttled = true even when clocks_event_reasons has no throttle bits.
    BenchResult explicit_throttled;
    explicit_throttled.throttled = true;
    const auto j_explicit = nlohmann::json::parse(to_json(explicit_throttled));
    EXPECT_TRUE(j_explicit.at("throttled").get<bool>());
    EXPECT_EQ(j_explicit.at("clocks_event_reasons").get<uint64_t>(), 0ULL);
}

TEST(HostMetadataTest, ReportsCpuModelIsaAndRssWithoutGpu) {
    EXPECT_FALSE(detect_cpu_model().empty());
    EXPECT_FALSE(detect_host_cpu_isa().empty());
    EXPECT_GT(rss_peak_mib(), 0.0);
}

} // namespace
} // namespace warpinfer
