#include "bench.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace warp {
namespace {

[[nodiscard]] std::filesystem::path mxfp8_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path gemma4_26b_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

TEST(BenchL2GpuTest, RejectsInvalidOptionsAndMissingWarpFile) {
    BenchCliOptions bad_iters{};
    bad_iters.level = "l2";
    bad_iters.suite = "engine";
    bad_iters.model_id = "gemma4:12b-it-qat";
    bad_iters.file_path = "/tmp/nonexistent.warp";
    bad_iters.warmup = 1;
    bad_iters.iters = kMinL2Iters - 1;
    EXPECT_THROW((void)run_l2_bench(bad_iters), std::invalid_argument);

    BenchCliOptions bad_model = bad_iters;
    bad_model.iters = kMinL2Iters;
    bad_model.model_id = "unsupported:model";
    EXPECT_THROW((void)run_l2_bench(bad_model), std::invalid_argument);

    BenchCliOptions bad_cases = bad_iters;
    bad_cases.iters = kMinL2Iters;
    bad_cases.case_filter = "pp512,not_a_case";
    EXPECT_THROW((void)run_l2_bench(bad_cases), std::invalid_argument);

    BenchCliOptions missing_file = bad_iters;
    missing_file.iters = kMinL2Iters;
    missing_file.file_path = "/nonexistent/warp_bench_l2_missing.warp";
    EXPECT_THROW((void)run_l2_bench(missing_file), BenchError);
}

TEST(BenchL2GpuTest, SmokeRunsCAbiPp512Tg128B1AndConstrainedLlgCases) {
    const std::filesystem::path warp_path = mxfp8_warp_path();
    ASSERT_TRUE(std::filesystem::exists(warp_path)) << "missing " << warp_path;

    BenchCliOptions opts{};
    opts.level = "l2";
    opts.suite = "engine";
    opts.model_id = "gemma4:12b-it-qat";
    opts.file_path = warp_path.string();
    opts.device_index = 0;
    opts.warmup = 1;
    opts.iters = kMinL2Iters;
    opts.case_filter = "pp512,tg128_b1,tg128_b1_llg_json,tg128_b1_llg_tools";

    const BenchResult result = run_l2_bench(opts);

    EXPECT_EQ(result.schema_version, kBenchSchemaVersion);
    EXPECT_FALSE(result.gpu_slug.empty());
    ASSERT_TRUE(result.prober_roofline.has_value());
    EXPECT_GT(result.prober_roofline->gddr7_bw_gbs, 0.0);
    EXPECT_GT(result.prober_roofline->sm_clock_mhz, 0U);
    EXPECT_GT(result.prober_roofline->l2_cache_bytes, 0ULL);
    ASSERT_TRUE(result.model_id.has_value());
    EXPECT_EQ(*result.model_id, "gemma4:12b-it-qat");
    ASSERT_TRUE(result.model_sha256.has_value());
    EXPECT_EQ(result.model_sha256->size(), 64U);

    ASSERT_EQ(result.cases.size(), 10U);
    std::unordered_map<std::string_view, const BenchCase*> by_id;
    for (const BenchCase& bench_case : result.cases) {
        EXPECT_EQ(bench_case.level, "L2");
        EXPECT_EQ(bench_case.suite, "engine");
        EXPECT_TRUE(std::isfinite(bench_case.stats.p50));
        EXPECT_GT(bench_case.stats.p50, 0.0) << bench_case.id;
        EXPECT_GT(bench_case.stats.p95, 0.0) << bench_case.id;
        EXPECT_GT(bench_case.stats.p99, 0.0) << bench_case.id;
        EXPECT_GT(bench_case.stats.min, 0.0) << bench_case.id;
        EXPECT_GE(bench_case.stats.iqr, 0.0) << bench_case.id;
        EXPECT_GT(bench_case.vram_peak_mib, 0.0) << bench_case.id;
        EXPECT_GT(bench_case.rss_peak_mib, 0.0) << bench_case.id;
        by_id.emplace(bench_case.id, &bench_case);
    }

    ASSERT_TRUE(by_id.contains("l2_pp512_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_pp512_ttft_ms"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_itl_ms"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_json_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_json_itl_ms"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_json_cpu_us"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_tools_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_tools_itl_ms"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_tools_cpu_us"));

    EXPECT_EQ(by_id.at("l2_pp512_tok_s")->metric, "prefill_throughput");
    EXPECT_EQ(by_id.at("l2_pp512_tok_s")->unit, "tok/s");
    EXPECT_EQ(by_id.at("l2_pp512_tok_s")->direction, "higher_is_better");

    EXPECT_EQ(by_id.at("l2_pp512_ttft_ms")->metric, "ttft");
    EXPECT_EQ(by_id.at("l2_pp512_ttft_ms")->unit, "ms");
    EXPECT_EQ(by_id.at("l2_pp512_ttft_ms")->direction, "lower_is_better");

    const BenchCase& tg_tok_s = *by_id.at("l2_tg128_b1_tok_s");
    EXPECT_EQ(tg_tok_s.metric, "decode_throughput");
    EXPECT_EQ(tg_tok_s.unit, "tok/s");
    EXPECT_EQ(tg_tok_s.direction, "higher_is_better");
    ASSERT_TRUE(tg_tok_s.mbu_pct.has_value());
    EXPECT_GT(*tg_tok_s.mbu_pct, 0.0);
    EXPECT_LE(*tg_tok_s.mbu_pct, 100.0);

    EXPECT_EQ(by_id.at("l2_tg128_b1_itl_ms")->metric, "itl");
    EXPECT_EQ(by_id.at("l2_tg128_b1_itl_ms")->unit, "ms");
    EXPECT_EQ(by_id.at("l2_tg128_b1_itl_ms")->direction, "lower_is_better");

    for (const std::string_view prefix :
         {std::string_view("l2_tg128_b1_llg_json"), std::string_view("l2_tg128_b1_llg_tools")}) {
        const std::string tok_id = std::string(prefix) + "_tok_s";
        const std::string itl_id = std::string(prefix) + "_itl_ms";
        const std::string cpu_id = std::string(prefix) + "_cpu_us";

        EXPECT_EQ(by_id.at(tok_id)->metric, "decode_throughput");
        EXPECT_EQ(by_id.at(tok_id)->unit, "tok/s");
        EXPECT_EQ(by_id.at(tok_id)->direction, "higher_is_better");
        ASSERT_TRUE(by_id.at(tok_id)->mbu_pct.has_value());
        EXPECT_GT(*by_id.at(tok_id)->mbu_pct, 0.0);
        EXPECT_LE(*by_id.at(tok_id)->mbu_pct, 100.0);

        EXPECT_EQ(by_id.at(itl_id)->metric, "itl");
        EXPECT_EQ(by_id.at(itl_id)->unit, "ms");
        EXPECT_EQ(by_id.at(itl_id)->direction, "lower_is_better");

        EXPECT_EQ(by_id.at(cpu_id)->metric, "llg_cpu_overhead");
        EXPECT_EQ(by_id.at(cpu_id)->unit, "us/tok");
        EXPECT_EQ(by_id.at(cpu_id)->direction, "lower_is_better");
    }

    const std::string json_text = to_json(result);
    const nlohmann::json parsed = nlohmann::json::parse(json_text);
    EXPECT_TRUE(parsed.is_object());
    EXPECT_EQ(parsed.at("schema_version").get<uint32_t>(), kBenchSchemaVersion);
    EXPECT_EQ(parsed.at("model_id").get<std::string>(), "gemma4:12b-it-qat");
    EXPECT_TRUE(parsed.at("prober_roofline").is_object());
    ASSERT_TRUE(parsed.at("cases").is_array());
    EXPECT_EQ(parsed.at("cases").size(), 10U);
    // Preserve exact v0.2 baseline schema (no unexpected extras on baseline 12B cases).
    for (const auto& c : parsed.at("cases")) {
        EXPECT_FALSE(c.contains("extras"));
    }
}

TEST(BenchL2GpuTest, ParsesGemma4_26bAndSpeculativeCliOptions) {
    const std::array<std::string_view, 12> args{
        "--level",
        "l2",
        "--model",
        "gemma4:26b-a4b-it-qat",
        "--file",
        "/tmp/26b.warp",
        "--speculative",
        "suffix_only",
        "--moe-vram-budget",
        "6GiB",
        "--cases",
        "tg256_b1_prose_mtp,pp512,tg128_b1_llg_json_off",
    };
    const BenchCliParseResult parsed = parse_bench_cli_args(args);
    ASSERT_TRUE(parsed.ok()) << parsed.error;
    EXPECT_EQ(parsed.options.model_id, "gemma4:26b-a4b-it-qat");
    EXPECT_EQ(parsed.options.speculative, WARP_SPECULATIVE_SUFFIX_ONLY);
    EXPECT_TRUE(parsed.options.speculative_explicit);
    EXPECT_EQ(parsed.options.moe_vram_budget_bytes, 6ULL * 1024ULL * 1024ULL * 1024ULL);

    const auto filter = parse_l2_case_filter(parsed.options.case_filter, "gemma4:26b-a4b-it-qat");
    ASSERT_TRUE(filter.ok()) << filter.error;
    EXPECT_EQ(*filter.value,
              (std::vector<std::string>{"pp512", "tg256_b1_prose_mtp", "tg128_b1_llg_json_off"}));

    // Negative controls on --speculative and --moe-vram-budget.
    const std::array<std::string_view, 8> bad_spec{
        "--level",       "l2",    "--model", "gemma4:26b-a4b-it-qat", "--file", "/tmp/26b.warp",
        "--speculative", "bogus",
    };
    EXPECT_FALSE(parse_bench_cli_args(bad_spec).ok());

    const std::array<std::string_view, 8> bad_budget{
        "--level",           "l2",  "--model", "gemma4:26b-a4b-it-qat", "--file", "/tmp/26b.warp",
        "--moe-vram-budget", "8TB",
    };
    EXPECT_FALSE(parse_bench_cli_args(bad_budget).ok());
}

TEST(BenchL2GpuTest, SmokeRunsGemma4_26bHybridAndSpeculativeCases) {
    const std::filesystem::path warp_path = gemma4_26b_warp_path();
    if (!std::filesystem::exists(warp_path)) {
        GTEST_SKIP() << "missing " << warp_path;
    }

    BenchCliOptions opts{};
    opts.level = "l2";
    opts.suite = "engine";
    opts.model_id = "gemma4:26b-a4b-it-qat";
    opts.file_path = warp_path.string();
    opts.device_index = 0;
    opts.warmup = 1;
    opts.iters = kMinL2Iters;
    opts.moe_vram_budget_bytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
    opts.case_filter = "pp512,tg128_b1,tg256_b1_prose_off,tg256_b1_prose_mtp,"
                       "tg128_b1_llg_json_off,tg128_b1_llg_json_mtp";

    const BenchResult result = run_l2_bench(opts);

    EXPECT_EQ(result.schema_version, kBenchSchemaVersion);
    ASSERT_TRUE(result.model_id.has_value());
    EXPECT_EQ(*result.model_id, "gemma4:26b-a4b-it-qat");
    ASSERT_EQ(result.cases.size(), 14U);

    const std::string json_text = to_json(result);
    const nlohmann::json parsed = nlohmann::json::parse(json_text);
    ASSERT_TRUE(parsed.at("cases").is_array());
    ASSERT_EQ(parsed.at("cases").size(), 14U);

    std::unordered_map<std::string, nlohmann::json> by_id;
    for (const auto& c : parsed.at("cases")) {
        const std::string id = c.at("id").get<std::string>();
        EXPECT_EQ(c.at("level").get<std::string>(), "L2");
        EXPECT_GT(c.at("p50").get<double>(), 0.0) << id;
        ASSERT_TRUE(c.contains("extras")) << id;
        const auto& ex = c.at("extras");
        EXPECT_TRUE(ex.contains("moe_gpu_pct")) << id;
        EXPECT_TRUE(ex.contains("moe_cpu_pct")) << id;
        EXPECT_GT(ex.at("moe_hot_experts").get<uint64_t>(), 0ULL) << id;
        EXPECT_GT(ex.at("moe_total_experts").get<uint64_t>(), 0ULL) << id;
        EXPECT_GT(ex.at("vram_moe_mib").get<double>(), 0.0) << id;
        EXPECT_LE(ex.at("vram_moe_mib").get<double>(), 6144.0 + 1.0) << id;
        by_id.emplace(id, c);
    }

    ASSERT_TRUE(by_id.contains("l2_pp512_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg256_b1_prose_off_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg256_b1_prose_mtp_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_json_off_tok_s"));
    ASSERT_TRUE(by_id.contains("l2_tg128_b1_llg_json_mtp_tok_s"));

    const auto& tg_b1 = by_id.at("l2_tg128_b1_tok_s");
    ASSERT_FALSE(tg_b1.at("mbu_pct").is_null());
    EXPECT_GT(tg_b1.at("mbu_pct").get<double>(), 0.0);

    for (const std::string& id : {std::string("l2_tg256_b1_prose_mtp_tok_s"),
                                  std::string("l2_tg128_b1_llg_json_mtp_tok_s")}) {
        const auto& ex = by_id.at(id).at("extras");
        EXPECT_GE(ex.at("mean_accepted_per_step").get<double>(), 1.0) << id;
        EXPECT_GE(ex.at("spec_acceptance_rate").get<double>(), 0.0) << id;
        EXPECT_LE(ex.at("spec_acceptance_rate").get<double>(), 1.0) << id;
        EXPECT_GE(ex.at("spec_suffix_hit_rate").get<double>(), 0.0) << id;
        EXPECT_GE(ex.at("drafter_ms_per_step").get<double>(), 0.0) << id;
        EXPECT_TRUE(ex.contains("net_speedup_vs_off")) << id;
        EXPECT_GT(ex.at("net_speedup_vs_off").get<double>(), 0.0) << id;
    }
}

} // namespace
} // namespace warp
