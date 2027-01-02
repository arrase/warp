#include "bench.hpp"
#include "llc_flush.hpp"
#include "warp/cublaslt.hpp"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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

TEST(BenchStatsTest, RejectsNonFiniteSamples) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)compute_stats({1.0, nan, 3.0}), std::invalid_argument);
    EXPECT_THROW((void)compute_stats({1.0, inf, 3.0}), std::invalid_argument);
    EXPECT_THROW((void)compute_stats({1.0, -inf, 3.0}), std::invalid_argument);
}

TEST(GpuSlugTest, NormalizesTargetBlackwellAndVendorPrefixedNames) {
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 8151.0), "rtx5060ti_8g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 16311.0), "rtx5060ti_16g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 15846.75), "rtx5060ti_16g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA GeForce RTX 5090", 32607.0), "rtx5090_32g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 6000", 97887.0), "rtxpro6000_96g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA RTX PRO 4000", 24576.0), "rtxpro4000_24g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA Quadro RTX 6000", 24576.0), "rtx6000_24g");
    EXPECT_EQ(normalize_gpu_slug("NVIDIA Tesla H100", 81920.0), "h100_80g");
}

TEST(GpuSlugTest, RejectsNonFiniteOrOutOfRangeVram) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", inf),
                 std::invalid_argument);
    EXPECT_THROW((void)normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", -inf),
                 std::invalid_argument);
    EXPECT_THROW((void)normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", nan),
                 std::invalid_argument);
    EXPECT_THROW((void)normalize_gpu_slug("NVIDIA GeForce RTX 5060 Ti", 1e16),
                 std::invalid_argument);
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

TEST(MeasureCpuTest, ExecutesWarmupAndMeasuredIterations) {
    int calls = 0;
    volatile uint64_t sink = 0;
    const auto samples = measure_cpu_ms(3, 10, [&] {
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
    case_unthrottled.stats = BenchStats{.p50 = 1.2, .p95 = 1.4, .p99 = 1.5, .min = 1.0, .iqr = 0.2};
    case_unthrottled.vram_peak_mib = 128.0;
    case_unthrottled.pinned_ram_peak_mib = 0.0;
    case_unthrottled.rss_peak_mib = 64.0;
    case_unthrottled.telemetry = NvmlTelemetry{
        .sm_clock_mhz_before = 2400U,
        .sm_clock_mhz_after = 2600U,
        .mem_clock_mhz_before = 7000U,
        .mem_clock_mhz_after = 7001U,
        .power_w_before = 25.5,
        .power_w_after = 45.2,
        .temp_c_before = 42U,
        .temp_c_after = 46U,
        .clocks_event_reasons = 0x04ULL,
    };

    BenchCase case_no_telemetry;
    case_no_telemetry.id = "case_b";
    case_no_telemetry.level = "L2";
    case_no_telemetry.suite = "engine";
    case_no_telemetry.metric = "throughput";
    case_no_telemetry.unit = "tok/s";
    case_no_telemetry.direction = "higher_is_better";
    case_no_telemetry.stats =
        BenchStats{.p50 = 150.0, .p95 = 155.0, .p99 = 158.0, .min = 145.0, .iqr = 4.0};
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
        .sm_clock_mhz_before = 2000U,
        .sm_clock_mhz_after = 1800U,
        .mem_clock_mhz_before = 7000U,
        .mem_clock_mhz_after = 7000U,
        .power_w_before = 150.0,
        .power_w_after = 140.0,
        .temp_c_before = 82U,
        .temp_c_after = 85U,
        .clocks_event_reasons = 0x20ULL,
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

TEST(JsonSchemaTest, SerializesPopulatedProberRooflineWithFrozenKeys) {
    BenchResult result = make_sample_bench_result();
    const auto j_unset = nlohmann::json::parse(to_json(result));
    EXPECT_TRUE(j_unset.at("prober_roofline").is_null());

    result.prober_roofline = ProberRoofline{
        .gddr7_bw_gbs = 448.5,
        .ddr_bw_gbs = 68.2,
        .pcie_h2d_gbs = 24.1,
        .pcie_d2h_gbs = 23.8,
        .bf16_tflops = 47.4,
        .fp8_tflops = 189.6,
        .int8_tops = 189.6,
        .nvfp4_tflops = 379.2,
        .sm_clock_mhz = 2572U,
        .l2_cache_bytes = 33554432ULL,
        .cpu_llc_bytes = 31457280ULL,
        .probe_duration_ms = 28.4,
    };

    const auto j = nlohmann::json::parse(to_json(result));
    ASSERT_TRUE(j.at("prober_roofline").is_object());

    const std::set<std::string> expected_roofline_keys{
        "gddr7_bw_gbs", "ddr_bw_gbs",     "pcie_h2d_gbs",  "pcie_d2h_gbs",
        "bf16_tflops",  "fp8_tflops",     "int8_tops",     "nvfp4_tflops",
        "sm_clock_mhz", "l2_cache_bytes", "cpu_llc_bytes", "probe_duration_ms",
    };
    const auto& jr = j.at("prober_roofline");
    EXPECT_EQ(object_keys(jr), expected_roofline_keys);
    EXPECT_DOUBLE_EQ(jr.at("gddr7_bw_gbs").get<double>(), 448.5);
    EXPECT_DOUBLE_EQ(jr.at("ddr_bw_gbs").get<double>(), 68.2);
    EXPECT_DOUBLE_EQ(jr.at("pcie_h2d_gbs").get<double>(), 24.1);
    EXPECT_DOUBLE_EQ(jr.at("pcie_d2h_gbs").get<double>(), 23.8);
    EXPECT_DOUBLE_EQ(jr.at("bf16_tflops").get<double>(), 47.4);
    EXPECT_DOUBLE_EQ(jr.at("fp8_tflops").get<double>(), 189.6);
    EXPECT_DOUBLE_EQ(jr.at("int8_tops").get<double>(), 189.6);
    EXPECT_DOUBLE_EQ(jr.at("nvfp4_tflops").get<double>(), 379.2);
    EXPECT_EQ(jr.at("sm_clock_mhz").get<uint32_t>(), 2572U);
    EXPECT_EQ(jr.at("l2_cache_bytes").get<uint64_t>(), 33554432ULL);
    EXPECT_EQ(jr.at("cpu_llc_bytes").get<uint64_t>(), 31457280ULL);
    EXPECT_DOUBLE_EQ(jr.at("probe_duration_ms").get<double>(), 28.4);
}

TEST(JsonSchemaTest, FormatsEachCaseOnSingleCompactLineAndEmptyCasesInline) {
    const BenchResult result = make_sample_bench_result();
    const std::string json_text = to_json(result);
    const auto parsed = nlohmann::json::parse(json_text);
    ASSERT_EQ(parsed.at("cases").size(), 2U);

    std::istringstream stream(json_text);
    std::string line;
    bool in_cases = false;
    std::vector<std::string> case_lines;
    while (std::getline(stream, line)) {
        if (line == "  \"cases\": [") {
            in_cases = true;
            continue;
        }
        if (in_cases) {
            if (line == "  ],") {
                break;
            }
            case_lines.push_back(line);
        }
    }

    ASSERT_TRUE(in_cases);
    ASSERT_EQ(case_lines.size(), 2U);
    EXPECT_TRUE(case_lines[0].starts_with("    {"));
    EXPECT_TRUE(case_lines[0].ends_with("},"));
    EXPECT_TRUE(case_lines[1].starts_with("    {"));
    EXPECT_TRUE(case_lines[1].ends_with('}'));
    EXPECT_EQ(nlohmann::json::parse(case_lines[0].substr(4U, case_lines[0].size() - 5U)),
              parsed.at("cases").at(0));
    EXPECT_EQ(nlohmann::json::parse(case_lines[1].substr(4U)), parsed.at("cases").at(1));

    const std::string empty_text = to_json(BenchResult{});
    const auto parsed_empty = nlohmann::json::parse(empty_text);
    ASSERT_TRUE(parsed_empty.at("cases").empty());
    EXPECT_NE(empty_text.find("  \"cases\": [],\n"), std::string::npos);
}

TEST(HostMetadataTest, ReportsCpuModelIsaBuildInfoAndRssWithoutGpu) {
    EXPECT_FALSE(detect_cpu_model().empty());
    EXPECT_FALSE(detect_host_cpu_isa().empty());
    EXPECT_FALSE(build_git_sha().empty());
    EXPECT_FALSE(build_type_name().empty());
    EXPECT_GT(rss_peak_mib(), 0.0);
    EXPECT_EQ(normalize_gpu_slug("NVIDIA", 0.0), "gpu_0g");
}

TEST(NvmlSessionTest, DegradesGracefullyWhenLibraryUnavailableOrNull) {
    const NvmlSession null_session(nullptr);
    EXPECT_FALSE(null_session.available());
    EXPECT_TRUE(null_session.driver_version().empty());
    EXPECT_EQ(null_session.device_by_pci_bus_id("0000:01:00.0"), nullptr);
    EXPECT_FALSE(null_session.sample_device(nullptr).has_value());
    EXPECT_FALSE(null_session.query_total_vram_mib(nullptr).has_value());
    EXPECT_FALSE(null_session.current_process_vram_mib(nullptr).has_value());

    const NvmlSession missing_session("/nonexistent/libnvidia-ml.so.1");
    EXPECT_FALSE(missing_session.available());
}

TEST(BenchCliTest, ParsesValidFlagsAndHelp) {
    EXPECT_FALSE(bench_cli_usage().empty());

    const std::vector<std::string_view> help_args{"--help"};
    const auto help_res = parse_bench_cli_args(help_args);
    ASSERT_TRUE(help_res.ok());
    EXPECT_TRUE(help_res.options.show_help);

    const std::vector<std::string_view> full_args{
        "--self-test", "--output", "/tmp/out.json", "--warmup", "3", "--iters", "40",
    };
    const auto full_res = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_FALSE(full_res.options.show_help);
    EXPECT_TRUE(full_res.options.self_test);
    EXPECT_EQ(full_res.options.output_path, "/tmp/out.json");
    EXPECT_EQ(full_res.options.warmup, 3);
    EXPECT_EQ(full_res.options.iters, 40);
}

TEST(BenchCliTest, RejectsInvalidOrMissingFlags) {
    const std::vector<std::string_view> empty_args{};
    EXPECT_FALSE(parse_bench_cli_args(empty_args).ok());

    const std::vector<std::string_view> bad_flag{"--unknown"};
    const auto bad_flag_res = parse_bench_cli_args(bad_flag);
    EXPECT_FALSE(bad_flag_res.ok());
    EXPECT_TRUE(bad_flag_res.show_usage);

    const std::vector<std::string_view> empty_output{"--self-test", "--output", ""};
    EXPECT_FALSE(parse_bench_cli_args(empty_output).ok());

    const std::vector<std::string_view> bad_warmup{"--self-test", "--warmup", "abc"};
    EXPECT_FALSE(parse_bench_cli_args(bad_warmup).ok());

    const std::vector<std::string_view> low_warmup{"--self-test", "--warmup", "0"};
    EXPECT_FALSE(parse_bench_cli_args(low_warmup).ok());

    const std::vector<std::string_view> bad_iters{"--self-test", "--iters", ""};
    EXPECT_FALSE(parse_bench_cli_args(bad_iters).ok());

    const std::vector<std::string_view> low_iters{"--self-test", "--iters", "10"};
    EXPECT_FALSE(parse_bench_cli_args(low_iters).ok());
}

TEST(BenchCliTest, ParsesL1IoSuiteFlagsAndNormalizesLevel) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("--level"), std::string_view::npos);
    EXPECT_NE(usage.find("--suite"), std::string_view::npos);
    EXPECT_NE(usage.find("--file"), std::string_view::npos);
    EXPECT_NE(usage.find("--io-mib"), std::string_view::npos);
    EXPECT_NE(usage.find("--threads"), std::string_view::npos);

    const std::vector<std::string_view> default_io_args{
        "--level", "l1", "--suite", "io", "--file", "/tmp/model.warp",
    };
    const auto default_res = parse_bench_cli_args(default_io_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "io");
    EXPECT_EQ(default_res.options.file_path, "/tmp/model.warp");
    EXPECT_EQ(default_res.options.io_mib, 512);
    EXPECT_EQ(default_res.options.threads, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> upper_level_args{
        "--level", "L1", "--suite", "io", "--file", "/tmp/model.warp",
    };
    const auto upper_res = parse_bench_cli_args(upper_level_args);
    ASSERT_TRUE(upper_res.ok());
    EXPECT_EQ(upper_res.options.level, "l1");

    const std::vector<std::string_view> full_io_args{
        "--level",  "l1", "--suite",   "io", "--file",   "/tmp/model.warp",
        "--io-mib", "0",  "--threads", "4",  "--output", "/tmp/io.json",
        "--warmup", "2",  "--iters",   "35",
    };
    const auto full_res = parse_bench_cli_args(full_io_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_FALSE(full_res.options.self_test);
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "io");
    EXPECT_EQ(full_res.options.file_path, "/tmp/model.warp");
    EXPECT_EQ(full_res.options.io_mib, 0);
    EXPECT_EQ(full_res.options.threads, 4);
    EXPECT_EQ(full_res.options.output_path, "/tmp/io.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidL1IoSuiteCombinations) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "io"},
        {"--level", "l1", "--suite", "io", "--file", ""},
        {"--level", "l1", "--suite", "io", "--file"},
        {"--level", "l1", "--file", "/tmp/a.warp"},
        {"--suite", "io", "--file", "/tmp/a.warp"},
        {"--file", "/tmp/a.warp"},
        {"--level", "l2", "--suite", "io", "--file", "/tmp/a.warp"},
        {"--level", "", "--suite", "io", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "gemm", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "", "--file", "/tmp/a.warp"},
        {"--self-test", "--level", "l1"},
        {"--self-test", "--suite", "io"},
        {"--self-test", "--file", "/tmp/a.warp"},
        {"--self-test", "--io-mib", "64"},
        {"--self-test", "--threads", "2"},
        {"--self-test", "--level", "l1", "--suite", "io", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--io-mib", "-1"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--io-mib", "abc"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--io-mib"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--threads", "-1"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--threads", "xyz"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--threads"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--warmup", "0"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--iters", "29"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1ProberSuiteAndDeviceFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("prober"), std::string_view::npos);
    EXPECT_NE(usage.find("--device"), std::string_view::npos);

    const std::vector<std::string_view> default_prober_args{"--level", "l1", "--suite", "prober"};
    const auto default_res = parse_bench_cli_args(default_prober_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "prober");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_prober_args{
        "--level",          "L1",       "--suite", "prober",  "--device", "0", "--output",
        "/tmp/prober.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_prober_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "prober");
    EXPECT_EQ(full_res.options.device_index, 0);
    EXPECT_EQ(full_res.options.output_path, "/tmp/prober.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);

    const std::vector<std::string_view> self_test_device{"--self-test", "--device", "1"};
    const auto st_res = parse_bench_cli_args(self_test_device);
    ASSERT_TRUE(st_res.ok());
    EXPECT_TRUE(st_res.options.self_test);
    EXPECT_EQ(st_res.options.device_index, 1);

    const std::vector<std::string_view> io_device{
        "--level", "l1", "--suite", "io", "--file", "/tmp/model.warp", "--device", "2",
    };
    const auto io_res = parse_bench_cli_args(io_device);
    ASSERT_TRUE(io_res.ok());
    EXPECT_EQ(io_res.options.device_index, 2);
}

TEST(BenchCliTest, RejectsInvalidProberSuiteAndDeviceFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "prober", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "prober", "--device", "-1"},
        {"--level", "l1", "--suite", "prober", "--device", "abc"},
        {"--level", "l1", "--suite", "prober", "--device", ""},
        {"--level", "l1", "--suite", "prober", "--device"},
        {"--self-test", "--device", "-1"},
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--device", "-1"},
        {"--device", "0"},
        {"--level", "l1", "--suite", "prober", "--warmup", "0"},
        {"--level", "l1", "--suite", "prober", "--iters", "29"},
        {"--level", "l1", "--suite", "prober", "--io-mib", "64"},
        {"--level", "l1", "--suite", "prober", "--threads", "2"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1VmmSuiteAndDeviceFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("vmm"), std::string_view::npos);

    const std::vector<std::string_view> default_vmm_args{"--level", "l1", "--suite", "vmm"};
    const auto default_res = parse_bench_cli_args(default_vmm_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "vmm");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_vmm_args{
        "--level",       "L1",       "--suite", "vmm",     "--device", "1", "--output",
        "/tmp/vmm.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_vmm_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "vmm");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/vmm.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidVmmSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "vmm", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "vmm", "--device", "-1"},
        {"--level", "l1", "--suite", "vmm", "--device", "abc"},
        {"--level", "l1", "--suite", "vmm", "--device", ""},
        {"--level", "l1", "--suite", "vmm", "--device"},
        {"--level", "l1", "--suite", "vmm", "--warmup", "0"},
        {"--level", "l1", "--suite", "vmm", "--iters", "29"},
        {"--level", "l1", "--suite", "vmm", "--io-mib", "64"},
        {"--level", "l1", "--suite", "vmm", "--threads", "2"},
        {"--self-test", "--suite", "vmm"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1AttnSuiteAndDeviceFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("attn"), std::string_view::npos);

    const std::vector<std::string_view> default_attn_args{"--level", "l1", "--suite", "attn"};
    const auto default_res = parse_bench_cli_args(default_attn_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "attn");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_attn_args{
        "--level",        "L1",       "--suite", "attn",    "--device", "1", "--output",
        "/tmp/attn.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_attn_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "attn");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/attn.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidAttnSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "attn", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "attn", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "attn", "--device", "-1"},
        {"--level", "l1", "--suite", "attn", "--device", "abc"},
        {"--level", "l1", "--suite", "attn", "--device", ""},
        {"--level", "l1", "--suite", "attn", "--device"},
        {"--level", "l1", "--suite", "attn", "--warmup", "0"},
        {"--level", "l1", "--suite", "attn", "--iters", "29"},
        {"--level", "l1", "--suite", "attn", "--io-mib", "64"},
        {"--level", "l1", "--suite", "attn", "--threads", "2"},
        {"--self-test", "--suite", "attn"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1GdnSuiteAndDeviceFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("gdn"), std::string_view::npos);

    const std::vector<std::string_view> default_gdn_args{"--level", "l1", "--suite", "gdn"};
    const auto default_res = parse_bench_cli_args(default_gdn_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "gdn");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_gdn_args{
        "--level",       "L1",       "--suite", "gdn",     "--device", "1", "--output",
        "/tmp/gdn.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_gdn_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "gdn");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/gdn.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidGdnSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "gdn", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "gdn", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "gdn", "--device", "-1"},
        {"--level", "l1", "--suite", "gdn", "--device", "abc"},
        {"--level", "l1", "--suite", "gdn", "--device", ""},
        {"--level", "l1", "--suite", "gdn", "--device"},
        {"--level", "l1", "--suite", "gdn", "--warmup", "0"},
        {"--level", "l1", "--suite", "gdn", "--iters", "29"},
        {"--level", "l1", "--suite", "gdn", "--io-mib", "64"},
        {"--level", "l1", "--suite", "gdn", "--threads", "2"},
        {"--self-test", "--suite", "gdn"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1MoeGpuSuiteAndDeviceFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("moe_gpu"), std::string_view::npos);

    const std::vector<std::string_view> default_moe_args{"--level", "l1", "--suite", "moe_gpu"};
    const auto default_res = parse_bench_cli_args(default_moe_args);
    ASSERT_TRUE(default_res.ok());
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "moe_gpu");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_moe_args{
        "--level",           "L1",       "--suite", "moe_gpu", "--device", "1", "--output",
        "/tmp/moe_gpu.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_moe_args);
    ASSERT_TRUE(full_res.ok());
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "moe_gpu");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/moe_gpu.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidMoeGpuSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "moe_gpu", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "moe_gpu", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "moe_gpu", "--device", "-1"},
        {"--level", "l1", "--suite", "moe_gpu", "--device", "abc"},
        {"--level", "l1", "--suite", "moe_gpu", "--device", ""},
        {"--level", "l1", "--suite", "moe_gpu", "--device"},
        {"--level", "l1", "--suite", "moe_gpu", "--warmup", "0"},
        {"--level", "l1", "--suite", "moe_gpu", "--iters", "29"},
        {"--level", "l1", "--suite", "moe_gpu", "--io-mib", "64"},
        {"--level", "l1", "--suite", "moe_gpu", "--threads", "2"},
        {"--self-test", "--suite", "moe_gpu"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(MetaModelIdTest, ExtractsStringModelIdOrReturnsNullopt) {
    EXPECT_EQ(extract_meta_model_id(R"({"schema_version":1,"model_id":"gemma4:12b-it-qat"})"),
              std::optional<std::string>("gemma4:12b-it-qat"));
    EXPECT_EQ(extract_meta_model_id(R"({"schema_version":1})"), std::nullopt);
    EXPECT_EQ(extract_meta_model_id(R"({"model_id":""})"), std::nullopt);
    EXPECT_EQ(extract_meta_model_id(R"({"model_id":123})"), std::nullopt);
    EXPECT_EQ(extract_meta_model_id(R"({"model_id":null})"), std::nullopt);
    EXPECT_EQ(extract_meta_model_id("not json"), std::nullopt);
    EXPECT_EQ(extract_meta_model_id("[]"), std::nullopt);
}

TEST(BenchCliTest, ParsesL1GemmRefSuiteAndRejectsMissingFile) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("gemm_ref"), std::string_view::npos);

    const std::vector<std::string_view> valid_args{
        "--level",         "L1",       "--suite", "gemm_ref", "--file",
        "/tmp/model.warp", "--device", "1",       "--output", "/tmp/gemm.json",
        "--warmup",        "3",        "--iters", "32",
    };
    const auto parsed = parse_bench_cli_args(valid_args);
    ASSERT_TRUE(parsed.ok());
    EXPECT_EQ(parsed.options.level, "l1");
    EXPECT_EQ(parsed.options.suite, "gemm_ref");
    EXPECT_EQ(parsed.options.file_path, "/tmp/model.warp");
    EXPECT_EQ(parsed.options.device_index, 1);
    EXPECT_EQ(parsed.options.output_path, "/tmp/gemm.json");
    EXPECT_EQ(parsed.options.warmup, 3);
    EXPECT_EQ(parsed.options.iters, 32);

    const std::vector<std::string_view> missing_file{"--level", "l1", "--suite", "gemm_ref"};
    EXPECT_FALSE(parse_bench_cli_args(missing_file).ok());

    const std::vector<std::string_view> gemm_ref_io_mib{
        "--level", "l1", "--suite", "gemm_ref", "--file", "/tmp/model.warp", "--io-mib", "64",
    };
    EXPECT_FALSE(parse_bench_cli_args(gemm_ref_io_mib).ok());

    const std::vector<std::string_view> gemm_ref_threads{
        "--level", "l1", "--suite", "gemm_ref", "--file", "/tmp/model.warp", "--threads", "2",
    };
    EXPECT_FALSE(parse_bench_cli_args(gemm_ref_threads).ok());
}

TEST(GemmRefCoreTest, ExtractsUniqueSorted2DShapesFromDenseEmbeddingsAndReadout) {
    auto make_desc = [](std::string name, std::string section, std::vector<uint64_t> shape) {
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::move(section);
        d.shape = std::move(shape);
        return d;
    };
    WarpTensorIndex index;
    index.tensors = {
        make_desc("norm.weight", "dense", {3840ULL}),
        make_desc("qkv.0", "dense", {6144ULL, 3840ULL}),
        make_desc("qkv.1", "dense", {6144ULL, 3840ULL}),
        make_desc("mlp.up", "dense", {30720ULL, 3840ULL}),
        make_desc("embed", "embeddings", {262144ULL, 3840ULL}),
        make_desc("readout.weight", "readout", {255ULL, 2560ULL}),
        make_desc("readout.dup", "readout", {255ULL, 2560ULL}),
        make_desc("readout.1d", "readout", {255ULL}),
        make_desc("experts.0", "experts", {4096ULL, 4096ULL}),
        make_desc("zero.dim", "dense", {0ULL, 3840ULL}),
        make_desc("cube.3d", "dense", {8ULL, 64ULL, 64ULL}),
    };

    const std::vector<GemmShape> shapes = extract_gemm_ref_shapes(index);
    const std::vector<GemmShape> expected{
        GemmShape{.n = 255ULL, .k = 2560ULL},
        GemmShape{.n = 6144ULL, .k = 3840ULL},
        GemmShape{.n = 30720ULL, .k = 3840ULL},
        GemmShape{.n = 262144ULL, .k = 3840ULL},
    };
    EXPECT_EQ(shapes, expected);
}

TEST(GemmRefCoreTest, ComputesExactBytesMbuAndMfuAcrossAllPrecisions) {
    EXPECT_EQ(gemm_ref_precision_name(GemmRefPrecision::BF16), "bf16");
    EXPECT_EQ(gemm_ref_precision_name(GemmRefPrecision::FP8), "fp8");
    EXPECT_EQ(gemm_ref_precision_name(GemmRefPrecision::MXFP8), "mxfp8");
    EXPECT_EQ(gemm_ref_precision_name(GemmRefPrecision::NVFP4), "nvfp4");
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    EXPECT_TRUE(gemm_ref_precision_name(static_cast<GemmRefPrecision>(99)).empty());

    const ProberRoofline roofline{
        .gddr7_bw_gbs = 424.0,
        .bf16_tflops = 50.0,
        .fp8_tflops = 200.0,
        .nvfp4_tflops = 400.0,
    };

    // BF16: W = 2*N*K, scale = 0, X = 2*M*K, Y = 2*M*N.
    const GemmRefMetrics bf16 =
        compute_gemm_ref_metrics(GemmRefPrecision::BF16, 1024ULL, 512ULL, 16ULL, 0.5, roofline);
    EXPECT_EQ(bf16.weight_bytes, 1024ULL * 512ULL * 2ULL);
    EXPECT_EQ(bf16.scale_bytes, 0ULL);
    EXPECT_EQ(bf16.activation_bytes, 16ULL * 512ULL * 2ULL);
    EXPECT_EQ(bf16.output_bytes, 16ULL * 1024ULL * 2ULL);
    EXPECT_EQ(bf16.total_bytes, bf16.weight_bytes + bf16.activation_bytes + bf16.output_bytes);
    EXPECT_DOUBLE_EQ(bf16.flops, 2.0 * 16.0 * 1024.0 * 512.0);
    ASSERT_TRUE(bf16.mbu_pct.has_value());
    ASSERT_TRUE(bf16.mfu_pct.has_value());
    EXPECT_NEAR(*bf16.mbu_pct,
                (static_cast<double>(bf16.total_bytes) / (0.5 * 1e6)) / 424.0 * 100.0, 1e-9);
    EXPECT_NEAR(*bf16.mfu_pct, (bf16.flops / (0.5 * 1e9)) / 50.0 * 100.0, 1e-9);

    // FP8 per-tensor: W = N*K, scale = 8, X = M*K, Y = 2*M*N.
    const GemmRefMetrics fp8 =
        compute_gemm_ref_metrics(GemmRefPrecision::FP8, 1024ULL, 512ULL, 32ULL, 0.25, roofline);
    EXPECT_EQ(fp8.weight_bytes, 1024ULL * 512ULL);
    EXPECT_EQ(fp8.scale_bytes, 8ULL);
    EXPECT_EQ(fp8.activation_bytes, 32ULL * 512ULL);
    EXPECT_EQ(fp8.output_bytes, 32ULL * 1024ULL * 2ULL);
    ASSERT_TRUE(fp8.mfu_pct.has_value());
    EXPECT_NEAR(*fp8.mfu_pct, (fp8.flops / (0.25 * 1e9)) / 200.0 * 100.0, 1e-9);

    // MXFP8 VEC32: scale = (N + M) * (K / 32).
    const GemmRefMetrics mxfp8 =
        compute_gemm_ref_metrics(GemmRefPrecision::MXFP8, 1024ULL, 512ULL, 32ULL, 0.25, roofline);
    EXPECT_EQ(mxfp8.weight_bytes, 1024ULL * 512ULL);
    EXPECT_EQ(mxfp8.scale_bytes, (1024ULL + 32ULL) * (512ULL / 32ULL));
    EXPECT_EQ(mxfp8.activation_bytes, 32ULL * 512ULL);
    EXPECT_EQ(mxfp8.output_bytes, 32ULL * 1024ULL * 2ULL);
    ASSERT_TRUE(mxfp8.mfu_pct.has_value());
    EXPECT_NEAR(*mxfp8.mfu_pct, (mxfp8.flops / (0.25 * 1e9)) / 200.0 * 100.0, 1e-9);

    // NVFP4 VEC16: W = N*K/2, scale = (N + M) * (K / 16), X = M*K/2, Y = 2*M*N.
    const GemmRefMetrics nvfp4 =
        compute_gemm_ref_metrics(GemmRefPrecision::NVFP4, 1024ULL, 512ULL, 64ULL, 0.1, roofline);
    EXPECT_EQ(nvfp4.weight_bytes, (1024ULL * 512ULL) / 2ULL);
    EXPECT_EQ(nvfp4.scale_bytes, (1024ULL + 64ULL) * (512ULL / 16ULL));
    EXPECT_EQ(nvfp4.activation_bytes, (64ULL * 512ULL) / 2ULL);
    EXPECT_EQ(nvfp4.output_bytes, 64ULL * 1024ULL * 2ULL);
    ASSERT_TRUE(nvfp4.mfu_pct.has_value());
    EXPECT_NEAR(*nvfp4.mfu_pct, (nvfp4.flops / (0.1 * 1e9)) / 400.0 * 100.0, 1e-9);

    // Non-positive latency or zero roofline returns nullopt ratios.
    const GemmRefMetrics zero_ms =
        compute_gemm_ref_metrics(GemmRefPrecision::BF16, 128ULL, 128ULL, 1ULL, 0.0, roofline);
    EXPECT_FALSE(zero_ms.mbu_pct.has_value());
    EXPECT_FALSE(zero_ms.mfu_pct.has_value());

    const GemmRefMetrics zero_roof = compute_gemm_ref_metrics(GemmRefPrecision::BF16, 128ULL,
                                                              128ULL, 1ULL, 1.0, ProberRoofline{});
    EXPECT_FALSE(zero_roof.mbu_pct.has_value());
    EXPECT_FALSE(zero_roof.mfu_pct.has_value());

    // Unaligned dimensions use ceiling division so block scales and packed nibbles are never
    // undercounted.
    const GemmRefMetrics unaligned_mxfp8 =
        compute_gemm_ref_metrics(GemmRefPrecision::MXFP8, 3ULL, 17ULL, 1ULL, 1.0, roofline);
    EXPECT_EQ(unaligned_mxfp8.weight_bytes, 51ULL);
    EXPECT_EQ(unaligned_mxfp8.scale_bytes, 4ULL);
    EXPECT_EQ(unaligned_mxfp8.activation_bytes, 17ULL);

    const GemmRefMetrics unaligned_nvfp4 =
        compute_gemm_ref_metrics(GemmRefPrecision::NVFP4, 3ULL, 17ULL, 1ULL, 1.0, roofline);
    EXPECT_EQ(unaligned_nvfp4.weight_bytes, 26ULL);
    EXPECT_EQ(unaligned_nvfp4.scale_bytes, 8ULL);
    EXPECT_EQ(unaligned_nvfp4.activation_bytes, 9ULL);
}

TEST(BenchCliTest, ParsesL1GemmInt4SuiteAndReferenceFlag) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("gemm_int4"), std::string_view::npos);
    EXPECT_NE(usage.find("--reference"), std::string_view::npos);

    const std::vector<std::string_view> minimal_args{
        "--level", "L1", "--suite", "gemm_int4", "--file", "/tmp/model.warp",
    };
    const auto minimal = parse_bench_cli_args(minimal_args);
    ASSERT_TRUE(minimal.ok());
    EXPECT_EQ(minimal.options.level, "l1");
    EXPECT_EQ(minimal.options.suite, "gemm_int4");
    EXPECT_EQ(minimal.options.file_path, "/tmp/model.warp");
    EXPECT_TRUE(minimal.options.reference_path.empty());

    const std::vector<std::string_view> full_args{
        "--level",     "l1",
        "--suite",     "gemm_int4",
        "--file",      "/tmp/model.warp",
        "--reference", "/tmp/l1_gemm_ref.json",
        "--device",    "1",
        "--output",    "/tmp/int4.json",
        "--warmup",    "2",
        "--iters",     "35",
    };
    const auto full = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full.ok());
    EXPECT_EQ(full.options.level, "l1");
    EXPECT_EQ(full.options.suite, "gemm_int4");
    EXPECT_EQ(full.options.file_path, "/tmp/model.warp");
    EXPECT_EQ(full.options.reference_path, "/tmp/l1_gemm_ref.json");
    EXPECT_EQ(full.options.device_index, 1);
    EXPECT_EQ(full.options.output_path, "/tmp/int4.json");
    EXPECT_EQ(full.options.warmup, 2);
    EXPECT_EQ(full.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidGemmInt4AndReferenceCombinations) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "gemm_int4"},
        {"--level", "l1", "--suite", "gemm_int4", "--file", ""},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--reference"},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--reference", ""},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--io-mib", "64"},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--threads", "2"},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--warmup", "0"},
        {"--level", "l1", "--suite", "gemm_int4", "--file", "/tmp/a.warp", "--iters", "29"},
        {
            "--level",
            "l1",
            "--suite",
            "gemm_ref",
            "--file",
            "/tmp/a.warp",
            "--reference",
            "/tmp/r",
        },
        {"--level", "l1", "--suite", "io", "--file", "/tmp/a.warp", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "prober", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "vmm", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "attn", "--reference", "/tmp/r.json"},
        {"--self-test", "--reference", "/tmp/r.json"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(GemmInt4CoreTest, ExtractsUniqueSortedDenseInt4ShapesOnly) {
    auto make_desc = [](std::string name, std::string section, WarpCodec codec,
                        std::vector<uint64_t> shape) {
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::move(section);
        d.codec = codec;
        d.shape = std::move(shape);
        return d;
    };

    WarpTensorIndex index;
    index.tensors = {
        make_desc("norm.weight", "dense", WarpCodec::BF16, {3840ULL}),
        make_desc("bf16.proj", "dense", WarpCodec::BF16, {4096ULL, 3840ULL}),
        make_desc("gate_up.0", "dense", WarpCodec::INT4_SYM_G32, {30720ULL, 3840ULL}),
        make_desc("qkv.0", "dense", WarpCodec::INT4_SYM_G32, {8192ULL, 3840ULL}),
        make_desc("qkv.1", "dense", WarpCodec::INT4_SYM_G32, {8192ULL, 3840ULL}),
        make_desc("o_proj.0", "dense", WarpCodec::INT4_SYM_G32, {3840ULL, 4096ULL}),
        make_desc("embed", "embeddings", WarpCodec::INT4_SYM_G32, {262144ULL, 3840ULL}),
        make_desc("expert.0", "experts", WarpCodec::INT4_SYM_G32, {4096ULL, 4096ULL}),
        make_desc("zero.dim", "dense", WarpCodec::INT4_SYM_G32, {0ULL, 3840ULL}),
        make_desc("cube.3d", "dense", WarpCodec::INT4_SYM_G32, {8ULL, 64ULL, 64ULL}),
    };

    const std::vector<GemmShape> expected{
        GemmShape{.n = 3840ULL, .k = 4096ULL},
        GemmShape{.n = 8192ULL, .k = 3840ULL},
        GemmShape{.n = 30720ULL, .k = 3840ULL},
    };
    EXPECT_EQ(extract_int4_gemm_shapes(index), expected);
}

TEST(GemmInt4CoreTest, ExtractsLmHeadShapeWithPrecedence) {
    auto make_desc = [](std::string name, std::string section, std::vector<uint64_t> shape) {
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::move(section);
        d.shape = std::move(shape);
        return d;
    };

    // Empty / non-embedding dense tensors return nullopt.
    WarpTensorIndex empty_index;
    empty_index.tensors = {
        make_desc("layers.0.qkv.weight", "dense", {8192ULL, 3840ULL}),
        make_desc("experts.lm_head.weight", "experts", {128ULL, 64ULL}),
        make_desc("bad.1d", "embeddings", {3840ULL}),
        make_desc("bad.zero", "embeddings", {0ULL, 3840ULL}),
    };
    EXPECT_EQ(extract_lm_head_shape(empty_index), std::nullopt);

    // Falls back to first 2D embeddings tensor when neither lm_head nor embed_tokens exists.
    WarpTensorIndex fallback_index;
    fallback_index.tensors = {
        make_desc("vocab.table", "embeddings", {65536ULL, 2048ULL}),
        make_desc("vocab.aux", "embeddings", {1024ULL, 2048ULL}),
    };
    EXPECT_EQ(extract_lm_head_shape(fallback_index), (GemmShape{.n = 65536ULL, .k = 2048ULL}));

    // Prefers embed_tokens over earlier generic embeddings tensor.
    WarpTensorIndex tied_index;
    tied_index.tensors = {
        make_desc("vocab.aux", "embeddings", {1024ULL, 3840ULL}),
        make_desc("model.language_model.embed_tokens.weight", "embeddings", {262144ULL, 3840ULL}),
    };
    EXPECT_EQ(extract_lm_head_shape(tied_index), (GemmShape{.n = 262144ULL, .k = 3840ULL}));

    // Explicit lm_head in dense or embeddings overrides embed_tokens.
    WarpTensorIndex untied_index = tied_index;
    untied_index.tensors.push_back(
        make_desc("model.lm_head.weight", "dense", {262144ULL, 4096ULL}));
    EXPECT_EQ(extract_lm_head_shape(untied_index), (GemmShape{.n = 262144ULL, .k = 4096ULL}));
}

TEST(GemmInt4CoreTest, ComputesExactInt4MetricsForW4A16AndW4A8Regimes) {
    const ProberRoofline roofline{
        .gddr7_bw_gbs = 422.8,
        .bf16_tflops = 51.8,
        .int8_tops = 207.1,
    };

    // Decode W4A16 (M=1): MFU compares against bf16_tflops.
    const GemmRefMetrics decode =
        compute_int4_gemm_metrics(30720ULL, 3840ULL, 1ULL, false, 0.16, roofline);
    EXPECT_EQ(decode.weight_bytes, 30720ULL * (3840ULL / 2ULL));
    EXPECT_EQ(decode.scale_bytes, 30720ULL * (3840ULL / 32ULL) * 2ULL);
    EXPECT_EQ(decode.activation_bytes, 1ULL * 3840ULL * 2ULL);
    EXPECT_EQ(decode.output_bytes, 1ULL * 30720ULL * 2ULL);
    EXPECT_EQ(decode.total_bytes, decode.weight_bytes + decode.scale_bytes +
                                      decode.activation_bytes + decode.output_bytes);
    EXPECT_DOUBLE_EQ(decode.flops, 2.0 * 1.0 * 30720.0 * 3840.0);
    ASSERT_TRUE(decode.mbu_pct.has_value());
    ASSERT_TRUE(decode.mfu_pct.has_value());
    EXPECT_NEAR(*decode.mbu_pct,
                (static_cast<double>(decode.total_bytes) / (0.16 * 1e6)) / 422.8 * 100.0, 1e-9);
    EXPECT_NEAR(*decode.mfu_pct, (decode.flops / (0.16 * 1e9)) / 51.8 * 100.0, 1e-9);

    // Prefill W4A8 (M=512): MFU compares against int8_tops.
    const GemmRefMetrics prefill =
        compute_int4_gemm_metrics(30720ULL, 3840ULL, 512ULL, true, 1.15, roofline);
    EXPECT_EQ(prefill.weight_bytes, 30720ULL * (3840ULL / 2ULL));
    EXPECT_EQ(prefill.scale_bytes, 30720ULL * (3840ULL / 32ULL) * 2ULL);
    EXPECT_EQ(prefill.activation_bytes, 512ULL * 3840ULL * 2ULL);
    EXPECT_EQ(prefill.output_bytes, 512ULL * 30720ULL * 2ULL);
    ASSERT_TRUE(prefill.mbu_pct.has_value());
    ASSERT_TRUE(prefill.mfu_pct.has_value());
    EXPECT_NEAR(*prefill.mfu_pct, (prefill.flops / (1.15 * 1e9)) / 207.1 * 100.0, 1e-9);

    // Non-positive/non-finite latency or zero roofline produces nullopt ratios.
    const GemmRefMetrics zero_ms =
        compute_int4_gemm_metrics(3840ULL, 4096ULL, 1ULL, false, 0.0, roofline);
    EXPECT_FALSE(zero_ms.mbu_pct.has_value());
    EXPECT_FALSE(zero_ms.mfu_pct.has_value());

    const GemmRefMetrics nan_ms = compute_int4_gemm_metrics(
        3840ULL, 4096ULL, 1ULL, true, std::numeric_limits<double>::quiet_NaN(), roofline);
    EXPECT_FALSE(nan_ms.mbu_pct.has_value());
    EXPECT_FALSE(nan_ms.mfu_pct.has_value());

    const GemmRefMetrics zero_roof =
        compute_int4_gemm_metrics(3840ULL, 4096ULL, 1ULL, true, 1.0, ProberRoofline{});
    EXPECT_FALSE(zero_roof.mbu_pct.has_value());
    EXPECT_FALSE(zero_roof.mfu_pct.has_value());
}

class ScopedTempFile {
  public:
    ScopedTempFile(std::string_view tag, std::string_view content)
        : path_(std::filesystem::temp_directory_path() /
                ("warp_test_bench_" + std::string(tag) + "_" + std::to_string(::getpid()) +
                 ".json")) {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    ~ScopedTempFile() noexcept {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;
    ScopedTempFile(ScopedTempFile&&) = delete;
    ScopedTempFile& operator=(ScopedTempFile&&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

TEST(GemmInt4CoreTest, LoadsGemmRefP50MapAndRejectsMalformedInputs) {
    const ScopedTempFile valid(
        "ref_valid",
        R"({"schema_version":1,"cases":[{"id":"gemm_ref_bf16_n3840_k4096_m1","p50":0.085},{"id":"gemm_ref_fp8_n30720_k3840_m512","p50":0.62}]})");
    const auto loaded = load_gemm_ref_p50_map(valid.path().string());
    ASSERT_EQ(loaded.size(), 2U);
    EXPECT_DOUBLE_EQ(loaded.at("gemm_ref_bf16_n3840_k4096_m1"), 0.085);
    EXPECT_DOUBLE_EQ(loaded.at("gemm_ref_fp8_n30720_k3840_m512"), 0.62);

    EXPECT_THROW((void)load_gemm_ref_p50_map("/nonexistent/warp_l1_gemm_ref.json"),
                 std::runtime_error);

    const std::vector<std::pair<const char*, const char*>> invalid_payloads{
        {"malformed", "{not json"},
        {"non_object", "[]"},
        {"bad_ver", R"({"schema_version":2,"cases":[]})"},
        {"float_ver", R"({"schema_version":1.0,"cases":[]})"},
        {"missing_cases", R"({"schema_version":1})"},
        {"non_array_cases", R"({"schema_version":1,"cases":{}})"},
        {"non_obj_case", R"({"schema_version":1,"cases":[123]})"},
        {"empty_id", R"({"schema_version":1,"cases":[{"id":"","p50":1.0}]})"},
        {"missing_p50", R"({"schema_version":1,"cases":[{"id":"a"}]})"},
        {"zero_p50", R"({"schema_version":1,"cases":[{"id":"a","p50":0.0}]})"},
        {"dup_id", R"({"schema_version":1,"cases":[{"id":"a","p50":1},{"id":"a","p50":2}]})"},
    };
    for (const auto& [tag, payload] : invalid_payloads) {
        const ScopedTempFile bad(tag, payload);
        EXPECT_THROW((void)load_gemm_ref_p50_map(bad.path().string()), std::runtime_error)
            << "payload tag: " << tag;
    }
}

class FakeCublasLtControl {
  public:
    FakeCublasLtControl() : handle_(::dlopen(WARP_FAKE_CUBLASLT_PATH, RTLD_LAZY | RTLD_LOCAL)) {
        if (handle_ == nullptr) {
            const char* const dl_err = ::dlerror();
            throw std::runtime_error(std::string("dlopen(fake_cublaslt) failed: ") +
                                     (dl_err != nullptr ? dl_err : "unknown error"));
        }
        try {
            reset = load_fn<void (*)()>("fake_cublaslt_reset");
            set_fail_create = load_fn<void (*)(int)>("fake_cublaslt_set_fail_create");
            get_total_calls = load_fn<unsigned int (*)()>("fake_cublaslt_get_total_calls");
            get_matmul_calls = load_fn<unsigned int (*)()>("fake_cublaslt_get_matmul_calls");
        } catch (...) {
            (void)::dlclose(handle_);
            handle_ = nullptr;
            throw;
        }
        reset();
    }

    ~FakeCublasLtControl() noexcept {
        if (reset != nullptr) {
            reset();
        }
        if (handle_ != nullptr) {
            (void)::dlclose(handle_);
        }
    }

    FakeCublasLtControl(const FakeCublasLtControl&) = delete;
    FakeCublasLtControl& operator=(const FakeCublasLtControl&) = delete;
    FakeCublasLtControl(FakeCublasLtControl&&) = delete;
    FakeCublasLtControl& operator=(FakeCublasLtControl&&) = delete;

    void (*reset)() = nullptr;
    void (*set_fail_create)(int) = nullptr;
    unsigned int (*get_total_calls)() = nullptr;
    unsigned int (*get_matmul_calls)() = nullptr;

  private:
    template <typename Fn> [[nodiscard]] Fn load_fn(const char* name) const {
        void* const sym = ::dlsym(handle_, name);
        if (sym == nullptr) {
            throw std::runtime_error(std::string("missing fake_cublaslt symbol: ") + name);
        }
        Fn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(sym));
        // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
        std::memcpy(static_cast<void*>(&fn), static_cast<const void*>(&sym), sizeof(fn));
        return fn;
    }

    void* handle_ = nullptr;
};

TEST(CublasLtSessionTest, HandlesMissingLibraryMissingSymbolsAndUnavailableCalls) {
    const std::array<const char*, 3> bad_paths = {
        nullptr,
        "/nonexistent/libcublasLt.so.13",
        WARP_FAKE_NVML_PATH,
    };

    for (const char* path : bad_paths) {
        const CublasLtSession session(path);
        EXPECT_FALSE(session.available());
        cublasLtHandle_t handle = nullptr;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layout = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        std::array<cublasLtMatmulHeuristicResult_t, 1> heuristics{};
        int found = 99;
        const float alpha = 1.0F;
        const float beta = 0.0F;
        const cublasOperation_t trans = CUBLAS_OP_N;
        const size_t ws = 0U;

        const CublasLtHeuristicRequest heur_req{
            .handle = handle,
            .op_desc = desc,
            .a_desc = layout,
            .b_desc = layout,
            .c_desc = layout,
            .d_desc = layout,
            .pref = pref,
        };
        const CublasLtMatmulArgs matmul_args{
            .handle = handle,
            .compute_desc = desc,
            .alpha = std::as_bytes(std::span<const float, 1>(&alpha, 1U)).data(),
            .a = nullptr,
            .a_desc = layout,
            .b = nullptr,
            .b_desc = layout,
            .beta = std::as_bytes(std::span<const float, 1>(&beta, 1U)).data(),
            .c = nullptr,
            .c_desc = layout,
            .d = nullptr,
            .d_desc = layout,
            .algo = &heuristics[0].algo,
            .workspace = nullptr,
            .workspace_size_in_bytes = 0U,
            .stream = nullptr,
        };

        EXPECT_EQ(session.create(&handle), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_desc_destroy(desc), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, trans),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matrix_layout_create(&layout, CUDA_R_16BF, 16, 16, 16),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matrix_layout_destroy(layout), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_preference_create(&pref), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_preference_destroy(pref), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_preference_set_attribute(
                      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ws),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_algo_get_heuristic(heur_req, heuristics, found),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(found, 0);
        EXPECT_EQ(session.matmul(matmul_args), CUBLAS_STATUS_NOT_INITIALIZED);
    }

    // Exercise default shared() singleton without assuming libcublasLt.so.13 is present on CPU CI.
    (void)CublasLtSession::shared().available();
    const CublasLtSession default_opened;
    EXPECT_EQ(default_opened.available(), CublasLtSession::shared().available());
}

TEST(CublasLtSessionTest, ExercisesAllEntryPointsWithFakeLibrary) {
    FakeCublasLtControl ctrl;

    const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
    ASSERT_TRUE(session.available());

    ctrl.set_fail_create(1);
    cublasLtHandle_t failed_handle = nullptr;
    EXPECT_EQ(session.create(&failed_handle), CUBLAS_STATUS_NOT_INITIALIZED);
    ctrl.set_fail_create(0);

    cublasLtHandle_t handle = nullptr;
    ASSERT_EQ(session.create(&handle), CUBLAS_STATUS_SUCCESS);
    ASSERT_NE(handle, nullptr);

    cublasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(session.matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
              CUBLAS_STATUS_SUCCESS);
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    ASSERT_EQ(session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, trans_a),
              CUBLAS_STATUS_SUCCESS);

    cublasLtMatrixLayout_t layout = nullptr;
    ASSERT_EQ(session.matrix_layout_create(&layout, CUDA_R_16BF, 64, 32, 64),
              CUBLAS_STATUS_SUCCESS);

    cublasLtMatmulPreference_t pref = nullptr;
    ASSERT_EQ(session.matmul_preference_create(&pref), CUBLAS_STATUS_SUCCESS);
    const size_t max_ws = 1024U;
    ASSERT_EQ(session.matmul_preference_set_attribute(
                  pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, max_ws),
              CUBLAS_STATUS_SUCCESS);

    std::array<cublasLtMatmulHeuristicResult_t, 1> heuristics{};
    int found = 0;
    const CublasLtHeuristicRequest heur_req{
        .handle = handle,
        .op_desc = desc,
        .a_desc = layout,
        .b_desc = layout,
        .c_desc = layout,
        .d_desc = layout,
        .pref = pref,
    };
    ASSERT_EQ(session.matmul_algo_get_heuristic(heur_req, heuristics, found),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(found, 1);
    EXPECT_EQ(heuristics[0].algo.data[0], 42ULL);

    int empty_found = 7;
    EXPECT_EQ(session.matmul_algo_get_heuristic(
                  heur_req, std::span<cublasLtMatmulHeuristicResult_t>{}, empty_found),
              CUBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(empty_found, 0);

    const float alpha = 1.0F;
    const float beta = 0.0F;
    const CublasLtMatmulArgs matmul_args{
        .handle = handle,
        .compute_desc = desc,
        .alpha = std::as_bytes(std::span<const float, 1>(&alpha, 1U)).data(),
        .a = nullptr,
        .a_desc = layout,
        .b = nullptr,
        .b_desc = layout,
        .beta = std::as_bytes(std::span<const float, 1>(&beta, 1U)).data(),
        .c = nullptr,
        .c_desc = layout,
        .d = nullptr,
        .d_desc = layout,
        .algo = &heuristics[0].algo,
        .workspace = nullptr,
        .workspace_size_in_bytes = 0U,
        .stream = nullptr,
    };
    ASSERT_EQ(session.matmul(matmul_args), CUBLAS_STATUS_SUCCESS);

    EXPECT_EQ(session.matmul_preference_destroy(pref), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.matrix_layout_destroy(layout), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.matmul_desc_destroy(desc), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_SUCCESS);

    EXPECT_EQ(ctrl.get_matmul_calls(), 1U);
    EXPECT_EQ(ctrl.get_total_calls(), 13U);
}

TEST(BenchCliTest, ParsesL2EngineFlagsAndDefaults) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("--model"), std::string_view::npos);
    EXPECT_NE(usage.find("--tied-bf16-lm-head"), std::string_view::npos);
    EXPECT_NE(usage.find("--cases"), std::string_view::npos);

    const std::vector<std::string_view> minimal_args{
        "--level", "L2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/gemma4.warp",
    };
    const auto minimal = parse_bench_cli_args(minimal_args);
    ASSERT_TRUE(minimal.ok()) << minimal.error;
    EXPECT_EQ(minimal.options.level, "l2");
    EXPECT_EQ(minimal.options.suite, "engine");
    EXPECT_EQ(minimal.options.model_id, "gemma4:12b-it-qat");
    EXPECT_EQ(minimal.options.file_path, "/tmp/gemma4.warp");
    EXPECT_EQ(minimal.options.warmup, kDefaultL2Warmup);
    EXPECT_EQ(minimal.options.iters, kDefaultL2Iters);
    EXPECT_FALSE(minimal.options.l2_policy.tied_bf16_lm_head);
    EXPECT_TRUE(minimal.options.case_filter.empty());

    const std::vector<std::string_view> full_args{
        "--level",
        "l2",
        "--suite",
        "engine",
        "--model",
        "gemma4:12b-it-qat",
        "--file",
        "/tmp/gemma4.warp",
        "--device",
        "1",
        "--tied-bf16-lm-head",
        "--cases",
        "tg512_b1,pp4096,pp4096_cached",
        "--output",
        "/tmp/l2.json",
        "--warmup",
        "1",
        "--iters",
        "5",
    };
    const auto full = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full.ok()) << full.error;
    EXPECT_EQ(full.options.level, "l2");
    EXPECT_EQ(full.options.suite, "engine");
    EXPECT_EQ(full.options.model_id, "gemma4:12b-it-qat");
    EXPECT_EQ(full.options.file_path, "/tmp/gemma4.warp");
    EXPECT_EQ(full.options.device_index, 1);
    EXPECT_TRUE(full.options.l2_policy.tied_bf16_lm_head);
    EXPECT_EQ(full.options.case_filter, "tg512_b1,pp4096,pp4096_cached");
    EXPECT_EQ(full.options.output_path, "/tmp/l2.json");
    EXPECT_EQ(full.options.warmup, 1);
    EXPECT_EQ(full.options.iters, 5);
}

TEST(BenchCliTest, RejectsInvalidL2AndCrossLevelFlagCombinations) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l2"},
        {"--level", "l2", "--file", "/tmp/a.warp"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat"},
        {"--level", "l2", "--model", "unknown:model", "--file", "/tmp/a.warp"},
        {"--level", "l2", "--model", "", "--file", "/tmp/a.warp"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", ""},
        {"--level", "l2", "--suite", "io", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--iters", "4"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--warmup", "0"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--io-mib",
         "256"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--threads",
         "4"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--reference",
         "/tmp/r.json"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--cases", ""},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--cases",
         "pp512,bogus"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp", "--cases",
         "pp512,,tg128_b1"},
        {"--level", "l1", "--suite", "prober", "--model", "gemma4:12b-it-qat"},
        {"--level", "l1", "--suite", "prober", "--tied-bf16-lm-head"},
        {"--level", "l1", "--suite", "prober", "--cases", "pp512"},
        {"--self-test", "--model", "gemma4:12b-it-qat"},
        {"--self-test", "--tied-bf16-lm-head"},
        {"--model", "gemma4:12b-it-qat", "--file", "/tmp/a.warp"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(L2BenchCoreTest, ParsesAndCanonicalizesCaseFilterCsv) {
    const auto all = parse_l2_case_filter("");
    ASSERT_TRUE(all.ok());
    EXPECT_TRUE(all.value->empty());

    const auto subset = parse_l2_case_filter("tg512_b1,pp4096,tg512_b1,pp4096_cached");
    ASSERT_TRUE(subset.ok()) << subset.error;
    const std::vector<std::string> expected{"pp4096", "pp4096_cached", "tg512_b1"};
    EXPECT_EQ(*subset.value, expected);

    const auto llg_subset =
        parse_l2_case_filter("hot_reconfig,tg128_b1_llg_tools,tg128_b1_llg_json");
    ASSERT_TRUE(llg_subset.ok()) << llg_subset.error;
    const std::vector<std::string> expected_llg{"tg128_b1_llg_json", "tg128_b1_llg_tools",
                                                "hot_reconfig"};
    EXPECT_EQ(*llg_subset.value, expected_llg);

    EXPECT_FALSE(parse_l2_case_filter("pp512,").ok());
    EXPECT_FALSE(parse_l2_case_filter(",pp512").ok());
    EXPECT_FALSE(parse_l2_case_filter("pp131072").ok());
}

TEST(L2BenchCoreTest, ComputesExactDecodeCeilingAndBatchedMbuPct) {
    constexpr double kBwGbs = 422.8;
    constexpr uint64_t kWeightBytes = 7'170'000'000ULL;
    constexpr uint64_t kKvBytesPerSeq = 130'000'000ULL;
    constexpr uint64_t kB1Bytes = kWeightBytes + kKvBytesPerSeq;

    const double b1_ceiling = compute_decode_ceiling_tok_s(kBwGbs, kB1Bytes);
    EXPECT_NEAR(b1_ceiling, (kBwGbs * 1e9) / static_cast<double>(kB1Bytes), 1e-9);

    // At B=1, running at the roofline ceiling yields exactly 100% MBU.
    EXPECT_NEAR(compute_l2_decode_mbu_pct(b1_ceiling, kBwGbs, kWeightBytes, kKvBytesPerSeq, 1),
                100.0, 1e-9);
    // Half of ceiling yields 50% MBU.
    EXPECT_NEAR(
        compute_l2_decode_mbu_pct(b1_ceiling * 0.5, kBwGbs, kWeightBytes, kKvBytesPerSeq, 1), 50.0,
        1e-9);

    // At B=4, weights are read once per step while KV is read once per sequence:
    // step_bytes = W + 4*KV, max total tok/s = 4 * (BW / step_bytes).
    const double b4_step_bytes =
        static_cast<double>(kWeightBytes) + (4.0 * static_cast<double>(kKvBytesPerSeq));
    const double b4_max_tok_s = 4.0 * ((kBwGbs * 1e9) / b4_step_bytes);
    EXPECT_NEAR(compute_l2_decode_mbu_pct(b4_max_tok_s, kBwGbs, kWeightBytes, kKvBytesPerSeq, 4),
                100.0, 1e-9);
    EXPECT_NEAR(
        compute_l2_decode_mbu_pct(b4_max_tok_s * 0.8, kBwGbs, kWeightBytes, kKvBytesPerSeq, 4),
        80.0, 1e-9);

    // Non-positive or non-finite inputs return 0.0 cleanly.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_DOUBLE_EQ(compute_decode_ceiling_tok_s(0.0, kB1Bytes), 0.0);
    EXPECT_DOUBLE_EQ(compute_decode_ceiling_tok_s(-1.0, kB1Bytes), 0.0);
    EXPECT_DOUBLE_EQ(compute_decode_ceiling_tok_s(nan, kB1Bytes), 0.0);
    EXPECT_DOUBLE_EQ(compute_decode_ceiling_tok_s(kBwGbs, 0ULL), 0.0);

    EXPECT_DOUBLE_EQ(compute_l2_decode_mbu_pct(0.0, kBwGbs, kWeightBytes, kKvBytesPerSeq, 1), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_decode_mbu_pct(nan, kBwGbs, kWeightBytes, kKvBytesPerSeq, 1), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_decode_mbu_pct(50.0, 0.0, kWeightBytes, kKvBytesPerSeq, 1), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_decode_mbu_pct(50.0, kBwGbs, kWeightBytes, kKvBytesPerSeq, 0), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_decode_mbu_pct(50.0, kBwGbs, 0ULL, 0ULL, 1), 0.0);
}

TEST(GemmSm120aCoreTest, ExtractsUniqueSortedNvfp4Fp8AndReadoutShapes) {
    auto make_desc = [](std::string name, std::string section, WarpCodec codec,
                        std::vector<uint64_t> shape) {
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::move(section);
        d.codec = codec;
        d.shape = std::move(shape);
        return d;
    };

    WarpTensorIndex index;
    index.tensors = {
        make_desc("norm.weight", "dense", WarpCodec::BF16, {2560ULL}),
        make_desc("in_proj_a", "dense", WarpCodec::BF16, {32ULL, 2560ULL}),
        make_desc("mlp.gate_up.0", "dense", WarpCodec::NVFP4_PLANES, {18432ULL, 2560ULL}),
        make_desc("mlp.down.0", "dense", WarpCodec::NVFP4_PLANES, {2560ULL, 9216ULL}),
        make_desc("mlp.gate_up.1", "dense", WarpCodec::NVFP4_PLANES, {18432ULL, 2560ULL}),
        make_desc("expert.nvfp4", "experts", WarpCodec::NVFP4_PLANES, {4096ULL, 2560ULL}),
        make_desc("zero.nvfp4", "dense", WarpCodec::NVFP4_PLANES, {0ULL, 2560ULL}),
        make_desc("gdn.qkv.0", "dense", WarpCodec::FP8, {8192ULL, 2560ULL}),
        make_desc("attn.q.0", "dense", WarpCodec::FP8, {4096ULL, 2560ULL}),
        make_desc("attn.q.1", "dense", WarpCodec::FP8, {4096ULL, 2560ULL}),
        make_desc("attn.o.0", "dense", WarpCodec::FP8, {2560ULL, 4096ULL}),
        make_desc("embed.fp8", "embeddings", WarpCodec::FP8, {248320ULL, 2560ULL}),
        make_desc("cube.fp8", "dense", WarpCodec::FP8, {2ULL, 64ULL, 64ULL}),
        make_desc("readout.1d", "readout", WarpCodec::BF16, {255ULL}),
        make_desc("readout.zero", "readout", WarpCodec::BF16, {0ULL, 2560ULL}),
        make_desc("readout.weight", "readout", WarpCodec::BF16, {255ULL, 2560ULL}),
        make_desc("readout.aux", "readout", WarpCodec::BF16, {128ULL, 2560ULL}),
    };

    const std::vector<GemmShape> expected_nvfp4{
        GemmShape{.n = 2560ULL, .k = 9216ULL},
        GemmShape{.n = 18432ULL, .k = 2560ULL},
    };
    EXPECT_EQ(extract_nvfp4_gemm_shapes(index), expected_nvfp4);

    const std::vector<GemmShape> expected_fp8{
        GemmShape{.n = 2560ULL, .k = 4096ULL},
        GemmShape{.n = 4096ULL, .k = 2560ULL},
        GemmShape{.n = 8192ULL, .k = 2560ULL},
    };
    EXPECT_EQ(extract_fp8_gemm_shapes(index), expected_fp8);

    EXPECT_EQ(extract_readout_shape(index), (GemmShape{.n = 255ULL, .k = 2560ULL}));

    WarpTensorIndex no_readout;
    no_readout.tensors = {
        make_desc("dense.readout", "dense", WarpCodec::BF16, {255ULL, 2560ULL}),
        make_desc("readout.bad_1d", "readout", WarpCodec::BF16, {2560ULL}),
        make_desc("readout.bad_zero", "readout", WarpCodec::BF16, {255ULL, 0ULL}),
    };
    EXPECT_EQ(extract_readout_shape(no_readout), std::nullopt);
}

TEST(GemmSm120aCoreTest, ComputesExactNvfp4AndFp8MetricsAcrossRegimes) {
    const ProberRoofline roofline{
        .gddr7_bw_gbs = 422.8,
        .bf16_tflops = 51.8,
        .fp8_tflops = 207.1,
        .nvfp4_tflops = 414.2,
    };

    // NVFP4 W4A16 (decode/narrow-M): MFU compares against bf16_tflops.
    const GemmRefMetrics nvfp4_w4a16 =
        compute_sm120a_nvfp4_metrics(18432ULL, 2560ULL, 8ULL, true, 0.08, roofline);
    EXPECT_EQ(nvfp4_w4a16.weight_bytes, (18432ULL * 2560ULL) / 2ULL);
    EXPECT_EQ(nvfp4_w4a16.scale_bytes, 18432ULL * (2560ULL / 16ULL));
    EXPECT_EQ(nvfp4_w4a16.activation_bytes, 8ULL * 2560ULL * 2ULL);
    EXPECT_EQ(nvfp4_w4a16.output_bytes, 8ULL * 18432ULL * 2ULL);
    EXPECT_EQ(nvfp4_w4a16.total_bytes, nvfp4_w4a16.weight_bytes + nvfp4_w4a16.scale_bytes +
                                           nvfp4_w4a16.activation_bytes + nvfp4_w4a16.output_bytes);
    EXPECT_DOUBLE_EQ(nvfp4_w4a16.flops, 2.0 * 8.0 * 18432.0 * 2560.0);
    ASSERT_TRUE(nvfp4_w4a16.mbu_pct.has_value());
    ASSERT_TRUE(nvfp4_w4a16.mfu_pct.has_value());
    EXPECT_NEAR(*nvfp4_w4a16.mbu_pct,
                (static_cast<double>(nvfp4_w4a16.total_bytes) / (0.08 * 1e6)) / 422.8 * 100.0,
                1e-9);
    EXPECT_NEAR(*nvfp4_w4a16.mfu_pct, (nvfp4_w4a16.flops / (0.08 * 1e9)) / 51.8 * 100.0, 1e-9);

    // NVFP4 W4A4 (prefill): MFU compares against nvfp4_tflops.
    const GemmRefMetrics nvfp4_w4a4 =
        compute_sm120a_nvfp4_metrics(18432ULL, 2560ULL, 512ULL, false, 0.25, roofline);
    EXPECT_EQ(nvfp4_w4a4.weight_bytes, (18432ULL * 2560ULL) / 2ULL);
    EXPECT_EQ(nvfp4_w4a4.scale_bytes, 18432ULL * (2560ULL / 16ULL));
    EXPECT_EQ(nvfp4_w4a4.activation_bytes, 512ULL * 2560ULL * 2ULL);
    EXPECT_EQ(nvfp4_w4a4.output_bytes, 512ULL * 18432ULL * 2ULL);
    ASSERT_TRUE(nvfp4_w4a4.mfu_pct.has_value());
    EXPECT_NEAR(*nvfp4_w4a4.mfu_pct, (nvfp4_w4a4.flops / (0.25 * 1e9)) / 414.2 * 100.0, 1e-9);

    // Unaligned NVFP4 dimensions use ceiling division.
    const GemmRefMetrics unaligned_nvfp4 =
        compute_sm120a_nvfp4_metrics(3ULL, 17ULL, 1ULL, false, 1.0, roofline);
    EXPECT_EQ(unaligned_nvfp4.weight_bytes, 26ULL);
    EXPECT_EQ(unaligned_nvfp4.scale_bytes, 6ULL);
    EXPECT_EQ(unaligned_nvfp4.activation_bytes, 34ULL);
    EXPECT_EQ(unaligned_nvfp4.output_bytes, 6ULL);

    // FP8 W8A16 (decode/narrow-M): MFU compares against bf16_tflops.
    const GemmRefMetrics fp8_w8a16 =
        compute_sm120a_fp8_metrics(8192ULL, 2560ULL, 4ULL, true, 0.06, roofline);
    EXPECT_EQ(fp8_w8a16.weight_bytes, 8192ULL * 2560ULL);
    EXPECT_EQ(fp8_w8a16.scale_bytes, sizeof(float));
    EXPECT_EQ(fp8_w8a16.activation_bytes, 4ULL * 2560ULL * 2ULL);
    EXPECT_EQ(fp8_w8a16.output_bytes, 4ULL * 8192ULL * 2ULL);
    EXPECT_EQ(fp8_w8a16.total_bytes, fp8_w8a16.weight_bytes + fp8_w8a16.scale_bytes +
                                         fp8_w8a16.activation_bytes + fp8_w8a16.output_bytes);
    EXPECT_DOUBLE_EQ(fp8_w8a16.flops, 2.0 * 4.0 * 8192.0 * 2560.0);
    ASSERT_TRUE(fp8_w8a16.mbu_pct.has_value());
    ASSERT_TRUE(fp8_w8a16.mfu_pct.has_value());
    EXPECT_NEAR(*fp8_w8a16.mbu_pct,
                (static_cast<double>(fp8_w8a16.total_bytes) / (0.06 * 1e6)) / 422.8 * 100.0, 1e-9);
    EXPECT_NEAR(*fp8_w8a16.mfu_pct, (fp8_w8a16.flops / (0.06 * 1e9)) / 51.8 * 100.0, 1e-9);

    // FP8 W8A8 (prefill): MFU compares against fp8_tflops.
    const GemmRefMetrics fp8_w8a8 =
        compute_sm120a_fp8_metrics(8192ULL, 2560ULL, 512ULL, false, 0.2, roofline);
    ASSERT_TRUE(fp8_w8a8.mfu_pct.has_value());
    EXPECT_NEAR(*fp8_w8a8.mfu_pct, (fp8_w8a8.flops / (0.2 * 1e9)) / 207.1 * 100.0, 1e-9);

    // Non-positive/non-finite latency or zero roofline produces nullopt ratios.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(compute_sm120a_nvfp4_metrics(2560ULL, 9216ULL, 1ULL, true, 0.0, roofline)
                     .mbu_pct.has_value());
    EXPECT_FALSE(compute_sm120a_nvfp4_metrics(2560ULL, 9216ULL, 1ULL, false, nan, roofline)
                     .mfu_pct.has_value());
    EXPECT_FALSE(compute_sm120a_nvfp4_metrics(2560ULL, 9216ULL, 1ULL, false, 1.0, ProberRoofline{})
                     .mfu_pct.has_value());
    EXPECT_FALSE(compute_sm120a_fp8_metrics(4096ULL, 2560ULL, 1ULL, true, 0.0, roofline)
                     .mbu_pct.has_value());
    EXPECT_FALSE(compute_sm120a_fp8_metrics(4096ULL, 2560ULL, 1ULL, false, nan, roofline)
                     .mfu_pct.has_value());
    EXPECT_FALSE(compute_sm120a_fp8_metrics(4096ULL, 2560ULL, 1ULL, false, 1.0, ProberRoofline{})
                     .mfu_pct.has_value());
}

TEST(BenchCliTest, ParsesL1GemmSm120aSuiteAndReferenceFlag) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("gemm_sm120a"), std::string_view::npos);

    const std::vector<std::string_view> minimal_args{
        "--level", "L1", "--suite", "gemm_sm120a", "--file", "/tmp/pplx.warp",
    };
    const auto minimal = parse_bench_cli_args(minimal_args);
    ASSERT_TRUE(minimal.ok()) << minimal.error;
    EXPECT_EQ(minimal.options.level, "l1");
    EXPECT_EQ(minimal.options.suite, "gemm_sm120a");
    EXPECT_EQ(minimal.options.file_path, "/tmp/pplx.warp");
    EXPECT_TRUE(minimal.options.reference_path.empty());

    const std::vector<std::string_view> full_args{
        "--level",     "l1",
        "--suite",     "gemm_sm120a",
        "--file",      "/tmp/pplx.warp",
        "--reference", "/tmp/l1_gemm_ref_pplx_decider_4b.json",
        "--device",    "1",
        "--output",    "/tmp/sm120a.json",
        "--warmup",    "2",
        "--iters",     "35",
    };
    const auto full = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full.ok()) << full.error;
    EXPECT_EQ(full.options.level, "l1");
    EXPECT_EQ(full.options.suite, "gemm_sm120a");
    EXPECT_EQ(full.options.file_path, "/tmp/pplx.warp");
    EXPECT_EQ(full.options.reference_path, "/tmp/l1_gemm_ref_pplx_decider_4b.json");
    EXPECT_EQ(full.options.device_index, 1);
    EXPECT_EQ(full.options.output_path, "/tmp/sm120a.json");
    EXPECT_EQ(full.options.warmup, 2);
    EXPECT_EQ(full.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidGemmSm120aCombinations) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "gemm_sm120a"},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", ""},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--reference"},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--reference", ""},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--io-mib", "64"},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--threads", "2"},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--warmup", "0"},
        {"--level", "l1", "--suite", "gemm_sm120a", "--file", "/tmp/a.warp", "--iters", "29"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL2PplxDeciderFlagsCoexistFileAndCaseFilters) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("pplx-decider:4b"), std::string_view::npos);
    EXPECT_NE(usage.find("--coexist-file"), std::string_view::npos);

    const std::vector<std::string_view> minimal_args{
        "--level", "L2", "--model", "pplx-decider:4b", "--file", "/tmp/pplx.warp",
    };
    const auto minimal = parse_bench_cli_args(minimal_args);
    ASSERT_TRUE(minimal.ok()) << minimal.error;
    EXPECT_EQ(minimal.options.level, "l2");
    EXPECT_EQ(minimal.options.suite, "engine");
    EXPECT_EQ(minimal.options.model_id, "pplx-decider:4b");
    EXPECT_EQ(minimal.options.file_path, "/tmp/pplx.warp");
    EXPECT_TRUE(minimal.options.l2_policy.coexist_file_path.empty());
    EXPECT_EQ(minimal.options.warmup, kDefaultL2Warmup);
    EXPECT_EQ(minimal.options.iters, kDefaultL2Iters);

    const std::vector<std::string_view> full_args{
        "--level",        "l2",
        "--model",        "pplx-decider:4b",
        "--file",         "/tmp/pplx.warp",
        "--coexist-file", "/tmp/gemma4.warp",
        "--cases",        "ram_parking,classify_short_m32,coexist_12b_pplx",
        "--output",       "/tmp/l2_pplx.json",
        "--warmup",       "2",
        "--iters",        "5",
    };
    const auto full = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full.ok()) << full.error;
    EXPECT_EQ(full.options.model_id, "pplx-decider:4b");
    EXPECT_EQ(full.options.l2_policy.coexist_file_path, "/tmp/gemma4.warp");
    EXPECT_EQ(full.options.case_filter, "ram_parking,classify_short_m32,coexist_12b_pplx");

    const std::vector<std::vector<std::string_view>> invalid_pplx_cases{
        {"--level", "l2", "--model", "pplx-decider:4b", "--file", "/tmp/pplx.warp", "--cases",
         "pp512"},
        {"--level", "l2", "--model", "pplx-decider:4b", "--file", "/tmp/pplx.warp", "--cases",
         "coexist_12b_pplx"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/gemma4.warp",
         "--coexist-file", "/tmp/pplx.warp"},
        {"--level", "l2", "--model", "gemma4:12b-it-qat", "--file", "/tmp/gemma4.warp", "--cases",
         "classify_short_m32"},
        {"--level", "l2", "--model", "pplx-decider:4b", "--file", "/tmp/pplx.warp",
         "--coexist-file", ""},
        {"--level", "l1", "--suite", "prober", "--coexist-file", "/tmp/gemma4.warp"},
        {"--self-test", "--coexist-file", "/tmp/gemma4.warp"},
    };
    for (const auto& args : invalid_pplx_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(L2BenchCoreTest, ParsesPplxCaseFilterAndComputesClassifyMbuAndSla) {
    const auto all = parse_l2_case_filter("", "pplx-decider:4b");
    ASSERT_TRUE(all.ok());
    EXPECT_TRUE(all.value->empty());

    const auto subset = parse_l2_case_filter(
        "ram_parking,classify_multi_iso,classify_short_m32,classify_multi_iso,classify_short_noul",
        "pplx-decider:4b");
    ASSERT_TRUE(subset.ok()) << subset.error;
    const std::vector<std::string> expected{
        "classify_short_m32",
        "classify_short_noul",
        "classify_multi_iso",
        "ram_parking",
    };
    EXPECT_EQ(*subset.value, expected);

    EXPECT_FALSE(parse_l2_case_filter("pp512", "pplx-decider:4b").ok());
    EXPECT_FALSE(parse_l2_case_filter("classify_short_m32", "gemma4:12b-it-qat").ok());
    EXPECT_FALSE(parse_l2_case_filter("classify_short_m32", "unknown:model").ok());

    // Classify MBU%: active_weight_bytes / (p50_ms * 1e6) / gddr7_bw_gbs * 100.
    constexpr uint64_t kPplxWeights = 2'585'356'288ULL;
    constexpr double kBw5060Ti = 423.0;
    const double floor_ms = static_cast<double>(kPplxWeights) / (kBw5060Ti * 1e6);
    EXPECT_NEAR(compute_l2_classify_mbu_pct(floor_ms, kBw5060Ti, kPplxWeights), 100.0, 1e-9);
    EXPECT_NEAR(compute_l2_classify_mbu_pct(floor_ms * 2.0, kBw5060Ti, kPplxWeights), 50.0, 1e-9);
    EXPECT_DOUBLE_EQ(compute_l2_classify_mbu_pct(0.0, kBw5060Ti, kPplxWeights), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_classify_mbu_pct(10.0, 0.0, kPplxWeights), 0.0);
    EXPECT_DOUBLE_EQ(compute_l2_classify_mbu_pct(10.0, kBw5060Ti, 0ULL), 0.0);

    // Tier-aware P0-System1 short classify SLA limits.
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_32G), 1792.0, false),
        3.0);
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_96G), 1792.0, true),
        3.0);
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_16G), 896.0, false),
        9.0);
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_24G), 672.0, true), 9.0);
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_16G), 423.0, true),
        10.0);
    EXPECT_DOUBLE_EQ(
        compute_pplx_short_classify_sla_ms(static_cast<uint32_t>(WARP_TIER_16G), 423.0, false),
        12.0);
}

TEST(LlcFlushTest, DefaultConstructedAndSizedBuffersFlushCleanly) {
    LlcFlush empty;
    EXPECT_FALSE(empty.valid());
    EXPECT_EQ(empty.bytes(), 0U);
    EXPECT_EQ(empty.sink(), 0ULL);
    empty.flush();
    EXPECT_EQ(empty.sink(), 0ULL);

    constexpr uint64_t kSmallLlcBytes = 8ULL * 1024ULL * 1024ULL;
    LlcFlush small_flusher(kSmallLlcBytes);
    EXPECT_TRUE(small_flusher.valid());
    EXPECT_GE(small_flusher.bytes(), LlcFlush::kMinFlushBytes);
    EXPECT_GT(small_flusher.bytes(), 2ULL * kSmallLlcBytes);
    EXPECT_EQ(small_flusher.sink(), 0ULL);

    small_flusher.flush();
    const uint64_t sink_after_first = small_flusher.sink();
    EXPECT_EQ(sink_after_first,
              static_cast<uint64_t>(small_flusher.bytes() / LlcFlush::kCacheLineBytes));
    small_flusher.flush();
    EXPECT_EQ(small_flusher.sink(), sink_after_first * 3ULL);

    constexpr uint64_t kLargeLlcBytes = 20ULL * 1024ULL * 1024ULL;
    LlcFlush large_flusher(kLargeLlcBytes);
    EXPECT_TRUE(large_flusher.valid());
    EXPECT_GE(large_flusher.bytes(), LlcFlush::kMinFlushBytes);
    EXPECT_GT(large_flusher.bytes(), 2ULL * kLargeLlcBytes);
    large_flusher.flush();
    EXPECT_GT(large_flusher.sink(), 0ULL);

    EXPECT_THROW((void)LlcFlush(std::numeric_limits<uint64_t>::max()), std::overflow_error);
}

TEST(BenchCliTest, ParsesL1MoeCpuSuiteFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("moe_cpu"), std::string_view::npos);
    EXPECT_EQ(usage.find("gate_a1"), std::string_view::npos);

    const std::vector<std::string_view> default_args{"--level", "l1", "--suite", "moe_cpu"};
    const auto default_res = parse_bench_cli_args(default_args);
    ASSERT_TRUE(default_res.ok()) << default_res.error;
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "moe_cpu");
    EXPECT_TRUE(default_res.options.file_path.empty());
    EXPECT_TRUE(default_res.options.case_filter.empty());
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_args{
        "--level",           "L1",       "--suite", "moe_cpu", "--device", "1", "--output",
        "/tmp/moe_cpu.json", "--warmup", "2",       "--iters", "35",
    };
    const auto full_res = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full_res.ok()) << full_res.error;
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "moe_cpu");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/moe_cpu.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidMoeCpuSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "moe_cpu", "--file", "/tmp/a.warp"},
        {"--level", "l1", "--suite", "moe_cpu", "--reference", "/tmp/r.json"},
        {"--level", "l1", "--suite", "moe_cpu", "--cases", ""},
        {"--level", "l1", "--suite", "moe_cpu", "--cases", "gates"},
        {"--level", "l1", "--suite", "moe_cpu", "--cases", "gate_a1"},
        {"--level", "l1", "--suite", "moe_cpu", "--io-mib", "64"},
        {"--level", "l1", "--suite", "moe_cpu", "--threads", "2"},
        {"--level", "l1", "--suite", "moe_cpu", "--warmup", "0"},
        {"--level", "l1", "--suite", "moe_cpu", "--iters", "29"},
        {"--level", "l1", "--suite", "moe_cpu", "--device", "-1"},
        {"--level", "l1", "--suite", "moe_gpu", "--cases", "gates"},
        {"--self-test", "--suite", "moe_cpu"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1VisionSuiteFlags) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("vision"), std::string_view::npos);

    const std::vector<std::string_view> default_args{
        "--level", "l1", "--suite", "vision", "--file", "/tmp/gemma4_26b_vision.warp",
    };
    const auto default_res = parse_bench_cli_args(default_args);
    ASSERT_TRUE(default_res.ok()) << default_res.error;
    EXPECT_FALSE(default_res.options.show_help);
    EXPECT_FALSE(default_res.options.self_test);
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "vision");
    EXPECT_EQ(default_res.options.file_path, "/tmp/gemma4_26b_vision.warp");
    EXPECT_EQ(default_res.options.device_index, 0);
    EXPECT_EQ(default_res.options.warmup, 10);
    EXPECT_EQ(default_res.options.iters, 50);

    const std::vector<std::string_view> full_args{
        "--level",  "L1",
        "--suite",  "vision",
        "--file",   "/tmp/gemma4_26b_vision.warp",
        "--device", "1",
        "--output", "/tmp/l1_vision.json",
        "--warmup", "2",
        "--iters",  "35",
    };
    const auto full_res = parse_bench_cli_args(full_args);
    ASSERT_TRUE(full_res.ok()) << full_res.error;
    EXPECT_EQ(full_res.options.level, "l1");
    EXPECT_EQ(full_res.options.suite, "vision");
    EXPECT_EQ(full_res.options.file_path, "/tmp/gemma4_26b_vision.warp");
    EXPECT_EQ(full_res.options.device_index, 1);
    EXPECT_EQ(full_res.options.output_path, "/tmp/l1_vision.json");
    EXPECT_EQ(full_res.options.warmup, 2);
    EXPECT_EQ(full_res.options.iters, 35);
}

TEST(BenchCliTest, RejectsInvalidVisionSuiteFlags) {
    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "vision"},
        {"--level", "l1", "--suite", "vision", "--file", ""},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--reference",
         "/tmp/r.json"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--io-mib", "64"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--threads", "2"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--warmup", "0"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--iters", "29"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp", "--device", "-1"},
        {"--self-test", "--suite", "vision"},
        {"--self-test", "--level", "l1", "--suite", "vision", "--file", "/tmp/a.warp"},
    };

    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesByteSizesAndL2PolicyFlags) {
    EXPECT_EQ(parse_bench_byte_size("0"), 0ULL);
    EXPECT_EQ(parse_bench_byte_size("4096"), 4096ULL);
    EXPECT_EQ(parse_bench_byte_size("  16 KiB\t"), 16ULL * 1024ULL);
    EXPECT_EQ(parse_bench_byte_size("512MiB"), 512ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(parse_bench_byte_size("6gib"), 6ULL * 1024ULL * 1024ULL * 1024ULL);

    for (const std::string_view bad : std::array<std::string_view, 7>{
             "", "   ", "GiB", "-1", "8TB", "1.5GiB", "999999999999999999999GiB"}) {
        EXPECT_FALSE(parse_bench_byte_size(bad).has_value()) << bad;
    }

    const std::vector<std::string_view> valid_args{
        "--level",
        "L2",
        "--model",
        "gemma4:26b-a4b-it-qat",
        "--file",
        "/tmp/26b.warp",
        "--speculative",
        "suffix_only",
        "--moe-vram-budget",
        "4GiB",
    };
    const auto valid_res = parse_bench_cli_args(valid_args);
    ASSERT_TRUE(valid_res.ok()) << valid_res.error;
    EXPECT_EQ(valid_res.options.speculative, WARP_SPECULATIVE_SUFFIX_ONLY);
    EXPECT_TRUE(valid_res.options.speculative_explicit);
    EXPECT_EQ(valid_res.options.moe_vram_budget_bytes, 4ULL * 1024ULL * 1024ULL * 1024ULL);

    const std::vector<std::vector<std::string_view>> invalid_args{
        {"--level", "l2", "--model", "gemma4:26b-a4b-it-qat", "--file", "/tmp/26b.warp",
         "--speculative", "invalid"},
        {"--level", "l2", "--model", "gemma4:26b-a4b-it-qat", "--file", "/tmp/26b.warp",
         "--moe-vram-budget", "8TB"},
        {"--level", "l1", "--suite", "prober", "--moe-vram-budget", "4GiB"},
    };
    for (const auto& args : invalid_args) {
        EXPECT_FALSE(parse_bench_cli_args(args).ok());
    }

    BenchCase bench_case;
    bench_case.extras.emplace("profile", std::string("HYBRID_ELASTIC"));
    EXPECT_TRUE(bench_case.extras.contains(std::string_view("profile")));
}

TEST(BenchCliTest, ParsesL1Embgemma2EncodersSuiteAndCaseFilters) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("embgemma2_encoders"), std::string_view::npos);
    EXPECT_NE(usage.find("--case-filter"), std::string_view::npos);

    const std::vector<std::string_view> default_args{
        "--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/embeddinggemma-2.warp",
    };
    const auto default_res = parse_bench_cli_args(default_args);
    ASSERT_TRUE(default_res.ok()) << default_res.error;
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "embgemma2_encoders");
    EXPECT_EQ(default_res.options.file_path, "/tmp/embeddinggemma-2.warp");
    EXPECT_TRUE(default_res.options.case_filter.empty());

    const std::vector<std::string_view> filtered_args{
        "--level",       "L1",
        "--suite",       "embgemma2_encoders",
        "--file",        "/tmp/embeddinggemma-2.warp",
        "--case-filter", "attn_nonpaged_splitd_hd512_b1_s512,vit_embed2_vram_1img",
        "--output",      "/tmp/l1_embgemma2_encoders.json",
        "--warmup",      "2",
        "--iters",       "35",
    };
    const auto filtered_res = parse_bench_cli_args(filtered_args);
    ASSERT_TRUE(filtered_res.ok()) << filtered_res.error;
    EXPECT_EQ(filtered_res.options.case_filter,
              "attn_nonpaged_splitd_hd512_b1_s512,vit_embed2_vram_1img");

    const auto canon = parse_l1_embgemma2_case_filter(
        "conformer_attn_12x24_30s,vit_embed2_vram_1img,conformer_attn_12x24_30s");
    ASSERT_TRUE(canon.ok()) << canon.error;
    const std::vector<std::string> expected{"vit_embed2_vram_1img", "conformer_attn_12x24_30s"};
    EXPECT_EQ(*canon.value, expected);

    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "embgemma2_encoders"},
        {"--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/e.warp", "--cases",
         "bogus"},
        {"--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/e.warp", "--case-filter",
         ""},
        {"--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/e.warp", "--reference",
         "/tmp/r.json"},
        {"--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/e.warp", "--io-mib",
         "64"},
        {"--level", "l1", "--suite", "embgemma2_encoders", "--file", "/tmp/e.warp", "--threads",
         "2"},
        {"--level", "l1", "--suite", "vision", "--file", "/tmp/v.warp", "--case-filter",
         "vit_embed2_vram_1img"},
    };
    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL2EmbeddingGemma2FlagsCoexistFileAndCaseFilters) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("embeddinggemma-2"), std::string_view::npos);
    EXPECT_NE(usage.find("embeddinggemma-2:latest"), std::string_view::npos);

    EXPECT_TRUE(is_embeddinggemma2_model_id("embeddinggemma-2"));
    EXPECT_TRUE(is_embeddinggemma2_model_id("embeddinggemma-2:latest"));
    EXPECT_FALSE(is_embeddinggemma2_model_id("gemma4:12b-it-qat"));

    for (const std::string_view model :
         std::array<std::string_view, 2U>{"embeddinggemma-2", "embeddinggemma-2:latest"}) {
        const std::vector<std::string_view> minimal_args{
            "--level", "L2", "--model", model, "--file", "/tmp/embeddinggemma-2.warp",
        };
        const auto minimal = parse_bench_cli_args(minimal_args);
        ASSERT_TRUE(minimal.ok()) << minimal.error;
        EXPECT_EQ(minimal.options.level, "l2");
        EXPECT_EQ(minimal.options.suite, "engine");
        EXPECT_EQ(minimal.options.model_id, model);
        EXPECT_EQ(minimal.options.warmup, kDefaultL2Warmup);
        EXPECT_EQ(minimal.options.iters, kDefaultL2Iters);

        const std::vector<std::string_view> coexist_args{
            "--level",        "l2",
            "--model",        model,
            "--file",         "/tmp/embeddinggemma-2.warp",
            "--coexist-file", "/tmp/gemma4_12b.warp",
            "--case-filter",  "coexist_p0_ultra_b1_s32,embed_text_b1_s32",
        };
        const auto coexist = parse_bench_cli_args(coexist_args);
        ASSERT_TRUE(coexist.ok()) << coexist.error;
        EXPECT_EQ(coexist.options.l2_policy.coexist_file_path, "/tmp/gemma4_12b.warp");

        const auto subset = parse_l2_case_filter(
            "embed_trimodal_e2e,embed_text_b1_s32,embed_audio_30s,embed_text_b1_s32", model);
        ASSERT_TRUE(subset.ok()) << subset.error;
        const std::vector<std::string> expected{"embed_text_b1_s32", "embed_audio_30s",
                                                "embed_trimodal_e2e"};
        EXPECT_EQ(*subset.value, expected);
    }

    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l2", "--model", "embeddinggemma-2", "--file", "/tmp/e.warp", "--cases",
         "coexist_p0_ultra_b1_s32"},
        {"--level", "l2", "--model", "embeddinggemma-2:latest", "--file", "/tmp/e.warp",
         "--case-filter", "coexist_p0_ultra_b1_s32"},
        {"--level", "l2", "--model", "embeddinggemma-2", "--file", "/tmp/e.warp", "--cases",
         "pp512"},
        {"--level", "l2", "--model", "embeddinggemma-2:latest", "--file", "/tmp/e.warp",
         "--coexist-file", ""},
    };
    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(BenchCliTest, ParsesL1Qwen4PrimsSuiteAndRejectsPrunedAbGates) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("qwen4_prims"), std::string_view::npos);
    EXPECT_EQ(usage.find("ab_gate_"), std::string_view::npos);

    const std::vector<std::string_view> default_args{"--level", "l1", "--suite", "qwen4_prims"};
    const auto default_res = parse_bench_cli_args(default_args);
    ASSERT_TRUE(default_res.ok()) << default_res.error;
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "qwen4_prims");

    const std::vector<std::string_view> filtered_args{
        "--level",
        "l1",
        "--suite",
        "qwen4_prims",
        "--cases",
        "ple_overlap_nt1,qsa_nvfp4_4k,qsa_nvfp4_nt8_128k,hc_combine_mix_t1,ple_aspm_30ms",
    };
    const auto filtered_res = parse_bench_cli_args(filtered_args);
    ASSERT_TRUE(filtered_res.ok()) << filtered_res.error;

    const auto canon =
        parse_l1_qwen4_prims_case_filter("ple_overlap_nt1,qsa_nvfp4_4k,ple_aspm_30ms,qsa_nvfp4_4k");
    ASSERT_TRUE(canon.ok()) << canon.error;
    const std::vector<std::string> expected{"qsa_nvfp4_4k", "ple_aspm_30ms", "ple_overlap_nt1"};
    EXPECT_EQ(*canon.value, expected);

    for (const std::string_view pruned : {"ab_gate_a", "ab_gate_b", "ab_gate_c", "ab_gate_d",
                                          "ab_gate_e", "ple_aspm_idle500ms", "qsa_nvfp4_4k_nt8"}) {
        const std::vector<std::string_view> bad{
            "--level", "l1", "--suite", "qwen4_prims", "--cases", pruned,
        };
        EXPECT_FALSE(parse_bench_cli_args(bad).ok()) << pruned;
    }
}

TEST(BenchCliTest, ParsesL2Qwen4SuiteAndRejectsPrunedAbGates) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("qwen4:35b-a3b"), std::string_view::npos);
    EXPECT_EQ(usage.find("gate_c"), std::string_view::npos);
    EXPECT_EQ(usage.find("gate_d"), std::string_view::npos);

    const std::vector<std::string_view> canonical_args{
        "--level", "l2",
        "--model", "qwen4:35b-a3b",
        "--file",  "/tmp/qwen4.warp",
        "--cases", "tg512_b1,pp4096,pp4096_cached,tg256_b1_code_suffix,vision_4096_ttft",
    };
    const auto parsed = parse_bench_cli_args(canonical_args);
    ASSERT_TRUE(parsed.ok()) << parsed.error;

    const auto canon =
        parse_l2_case_filter("tg512_b1,pp4096,tg512_b1,tg256_b1_code_suffix", "qwen4:35b-a3b");
    ASSERT_TRUE(canon.ok()) << canon.error;
    const std::vector<std::string> expected{"pp4096", "tg512_b1", "tg256_b1_code_suffix"};
    EXPECT_EQ(*canon.value, expected);

    for (const std::string_view pruned :
         {"gate_c", "gate_c3_uva_vs_h2d", "gate_c2_graphlets_vs_eager", "gate_d",
          "gate_d1_subblock_vs_exact_qsa_tail", "gate_d2_async_vs_sync_d2h"}) {
        const std::vector<std::string_view> bad{
            "--level",         "l2",      "--model", "qwen4:35b-a3b", "--file",
            "/tmp/qwen4.warp", "--cases", pruned,
        };
        EXPECT_FALSE(parse_bench_cli_args(bad).ok()) << pruned;
    }
}

TEST(BenchCliTest, ParsesL1Dflash2SuiteAndCaseFilters) {
    const std::string_view usage = bench_cli_usage();
    EXPECT_NE(usage.find("dflash2"), std::string_view::npos);
    EXPECT_NE(usage.find("--case"), std::string_view::npos);

    const std::vector<std::string_view> default_args{
        "--level", "l1", "--suite", "dflash2", "--file", "/tmp/qwen4_dflash2.warp",
    };
    const auto default_res = parse_bench_cli_args(default_args);
    ASSERT_TRUE(default_res.ok()) << default_res.error;
    EXPECT_EQ(default_res.options.level, "l1");
    EXPECT_EQ(default_res.options.suite, "dflash2");
    EXPECT_EQ(default_res.options.file_path, "/tmp/qwen4_dflash2.warp");
    EXPECT_TRUE(default_res.options.case_filter.empty());

    const std::vector<std::string_view> filtered_args{
        "--level",  "L1",
        "--suite",  "dflash2",
        "--file",   "/tmp/qwen4_dflash2.warp",
        "--case",   "dflash2_commit_draft_graph_b2_ctx256,dflash2_pack_tap_b1,dflash2_head_topk_b1",
        "--output", "/tmp/l1_dflash2.json",
        "--warmup", "2",
        "--iters",  "35",
    };
    const auto filtered_res = parse_bench_cli_args(filtered_args);
    ASSERT_TRUE(filtered_res.ok()) << filtered_res.error;
    EXPECT_EQ(filtered_res.options.level, "l1");
    EXPECT_EQ(filtered_res.options.suite, "dflash2");
    EXPECT_EQ(filtered_res.options.case_filter,
              "dflash2_commit_draft_graph_b2_ctx256,dflash2_pack_tap_b1,dflash2_head_topk_b1");
    EXPECT_EQ(filtered_res.options.output_path, "/tmp/l1_dflash2.json");
    EXPECT_EQ(filtered_res.options.warmup, 2);
    EXPECT_EQ(filtered_res.options.iters, 35);

    const auto canon =
        parse_l1_dflash2_case_filter("dflash2_commit_draft_graph_b1_ctx2048,dflash2_pack_tap_b1,"
                                     "dflash2_commit_draft_graph_b1_ctx2048,dflash2_dyn_conv2_b1");
    ASSERT_TRUE(canon.ok()) << canon.error;
    const std::vector<std::string> expected{
        "dflash2_pack_tap_b1",
        "dflash2_dyn_conv2_b1",
        "dflash2_commit_draft_graph_b1_ctx2048",
    };
    EXPECT_EQ(*canon.value, expected);

    const std::vector<std::vector<std::string_view>> invalid_cases{
        {"--level", "l1", "--suite", "dflash2"},
        {"--level", "l1", "--suite", "dflash2", "--file", ""},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--case", ""},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--case", "bogus_case"},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--reference", "/tmp/r"},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--io-mib", "64"},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--threads", "2"},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--warmup", "0"},
        {"--level", "l1", "--suite", "dflash2", "--file", "/tmp/q.warp", "--iters", "29"},
    };
    for (const auto& args : invalid_cases) {
        const auto res = parse_bench_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_FALSE(res.error.empty());
    }
}

TEST(GemmRefCoreTest, ExtractsDflash2BodyAndSmallMShapesExcludingCodebooks) {
    auto make_desc = [](std::string name, std::string section, std::vector<uint64_t> shape) {
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::move(section);
        d.shape = std::move(shape);
        return d;
    };

    WarpTensorIndex index;
    index.tensors = {
        make_desc("model.language_model.layers.0.o_proj.weight", "dense", {2048ULL, 2048ULL}),
        make_desc("drafter.dflash2.fc.weight", "drafter/dflash2", {2048ULL, 10240ULL}),
        make_desc("drafter.dflash2.hidden_norm.weight", "drafter/dflash2", {2048ULL}),
        make_desc("drafter.dflash2.candidate_selector.hidden_projection.weight", "drafter/dflash2",
                  {256ULL, 2048ULL}),
        make_desc("drafter.dflash2.candidate_selector.predecessor_codebook", "drafter/dflash2",
                  {248320ULL, 256ULL}),
        make_desc("drafter.dflash2.candidate_selector.successor_codebook", "drafter/dflash2",
                  {248320ULL, 256ULL}),
        make_desc("drafter.dflash2.layers.0.attention_conv.base_kernel", "drafter/dflash2",
                  {2ULL, 2ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.attention_conv.kernel_projection.weight",
                  "drafter/dflash2", {512ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.mlp_conv.kernel_projection.weight", "drafter/dflash2",
                  {512ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.self_attn.qkv_proj.weight", "drafter/dflash2",
                  {2560ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.self_attn.o_proj.weight", "drafter/dflash2",
                  {2048ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.mlp.gate_up_proj.weight", "drafter/dflash2",
                  {12288ULL, 2048ULL}),
        make_desc("drafter.dflash2.layers.0.mlp.down_proj.weight", "drafter/dflash2",
                  {2048ULL, 6144ULL}),
        make_desc("drafter.dflash2.layers.1.mlp.down_proj.weight", "drafter/dflash2",
                  {2048ULL, 6144ULL}),
        make_desc("other.non_drafter.weight", "drafter/dflash2", {999ULL, 999ULL}),
    };

    const std::vector<GemmShape> expected{
        GemmShape{.n = 256ULL, .k = 2048ULL},   GemmShape{.n = 512ULL, .k = 2048ULL},
        GemmShape{.n = 2048ULL, .k = 2048ULL},  GemmShape{.n = 2048ULL, .k = 6144ULL},
        GemmShape{.n = 2048ULL, .k = 10240ULL}, GemmShape{.n = 2560ULL, .k = 2048ULL},
        GemmShape{.n = 12288ULL, .k = 2048ULL},
    };
    EXPECT_EQ(extract_gemm_ref_shapes(index), expected);
}

TEST(L2BenchCoreTest, ParsesQwen4Dflash2CaseFilters) {
    const std::vector<std::string_view> args{
        "--level",
        "l2",
        "--model",
        "qwen4:35b-a3b",
        "--file",
        "/tmp/qwen4_dflash2.warp",
        "--cases",
        "tg256_b1_llg_dflash2,tg256_b1_prose_dflash2,tg256_b2_code_dflash2,tg256_b1_code_dflash2",
    };
    const auto parsed = parse_bench_cli_args(args);
    ASSERT_TRUE(parsed.ok()) << parsed.error;

    const auto canon =
        parse_l2_case_filter("tg256_b1_llg_dflash2,tg256_b1_prose_dflash2,tg256_b1_prose_dflash2,"
                             "tg256_b2_code_dflash2,tg256_b1_code_dflash2",
                             "qwen4:35b-a3b");
    ASSERT_TRUE(canon.ok()) << canon.error;
    const std::vector<std::string> expected{
        "tg256_b1_prose_dflash2",
        "tg256_b1_code_dflash2",
        "tg256_b2_code_dflash2",
        "tg256_b1_llg_dflash2",
    };
    EXPECT_EQ(*canon.value, expected);

    EXPECT_FALSE(parse_l2_case_filter("tg256_b1_prose_dflash2", "gemma4:12b-it-qat").ok());
    EXPECT_FALSE(parse_l2_case_filter("tg256_b1_llg_dflash2", "gemma4:26b-a4b-it-qat").ok());
}

} // namespace
} // namespace warp
