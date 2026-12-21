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
}

} // namespace
} // namespace warp
