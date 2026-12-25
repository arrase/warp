#include "bench.hpp"
#include "l2_flush.hpp"
#include "warp/hash.hpp"
#include "warp/warp_format.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

struct ScopedTempFile {
    std::filesystem::path path;

    explicit ScopedTempFile(std::filesystem::path file_path) : path(std::move(file_path)) {}

    ~ScopedTempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

struct ExpectedIoCase {
    std::string_view id;
    std::string_view metric;
    std::string_view unit;
    std::string_view direction;
    std::optional<double> sla_limit;
    double pinned_ram_peak_mib;
};

void write_patterned_section(WarpWriter& writer, std::string_view name, uint32_t alignment,
                             uint64_t total_bytes, uint8_t seed) {
    ASSERT_TRUE(writer.begin_section(name, alignment).ok());
    constexpr size_t kChunkBytes = 256U * 1024U;
    std::vector<std::byte> chunk(kChunkBytes);
    for (size_t i = 0; i < chunk.size(); ++i) {
        chunk[i] = static_cast<std::byte>((i + seed) & 0xFFU);
    }
    uint64_t remaining = total_bytes;
    while (remaining > 0ULL) {
        const auto to_write = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        ASSERT_TRUE(writer.write_chunk(std::span<const std::byte>(chunk.data(), to_write)).ok());
        remaining -= to_write;
    }
    ASSERT_TRUE(writer.end_section().ok());
}

std::string write_synthetic_warp(const std::filesystem::path& path, std::string_view model_id,
                                 uint64_t embeddings_bytes, uint64_t dense_bytes) {
    auto created = WarpWriter::create(path, WarpArchId::GEMMA4_UNIFIED);
    if (!created.ok()) {
        throw std::runtime_error("WarpWriter::create failed: " + created.error);
    }
    WarpWriter writer = std::move(*created.value);

    const std::string meta_json =
        std::string(R"({"schema_version":1,"model_id":")") + std::string(model_id) + R"("})";
    const auto meta_span = std::as_bytes(std::span<const char>(meta_json.data(), meta_json.size()));
    auto meta_res = writer.write_section("meta", kWarpAlign4K, meta_span);
    if (!meta_res.ok()) {
        throw std::runtime_error("write_section(meta) failed: " + meta_res.error);
    }

    if (embeddings_bytes > 0ULL) {
        write_patterned_section(writer, "embeddings", kWarpAlign2M, embeddings_bytes, 0x11U);
    }
    write_patterned_section(writer, "dense", kWarpAlign2M, dense_bytes, 0x5AU);

    auto summary = writer.finalize();
    if (!summary.ok()) {
        throw std::runtime_error("WarpWriter::finalize failed: " + summary.error);
    }
    return bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(summary.value->header_sha256)));
}

bool probe_direct_io_supported(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    alignas(kWarpAlign4K) std::array<std::byte, kWarpAlign4K> probe_buf{};
    const ssize_t got = ::pread(fd, probe_buf.data(), probe_buf.size(), 0);
    ::close(fd);
    return got == static_cast<ssize_t>(probe_buf.size());
}

std::set<std::string> object_keys(const nlohmann::json& obj) {
    std::set<std::string> keys;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        keys.insert(it.key());
    }
    return keys;
}

#ifdef NDEBUG
[[nodiscard]] bool is_under_compute_sanitizer() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find("compute-sanitizer") != std::string::npos ||
            line.find("libsanitizer") != std::string::npos) {
            return true;
        }
    }
    return false;
}
#endif

void assert_valid_prober_roofline(const std::optional<ProberRoofline>& roofline) {
    ASSERT_TRUE(roofline.has_value());
    EXPECT_GT(roofline->gddr7_bw_gbs, 0.0);
    EXPECT_GT(roofline->ddr_bw_gbs, 0.0);
    EXPECT_GT(roofline->pcie_h2d_gbs, 0.0);
    EXPECT_GT(roofline->pcie_d2h_gbs, 0.0);
    EXPECT_GT(roofline->bf16_tflops, 0.0);
    EXPECT_GT(roofline->fp8_tflops, 0.0);
    EXPECT_GT(roofline->int8_tops, 0.0);
    EXPECT_GT(roofline->nvfp4_tflops, 0.0);
    EXPECT_GT(roofline->sm_clock_mhz, 0U);
    EXPECT_GT(roofline->l2_cache_bytes, 0ULL);
    EXPECT_GT(roofline->cpu_llc_bytes, 0ULL);
    EXPECT_GT(roofline->probe_duration_ms, 0.0);
#ifdef NDEBUG
    if (!is_under_compute_sanitizer()) {
        EXPECT_LT(roofline->probe_duration_ms, kProberSlaLimitMs);
    }
#endif
}

void assert_valid_prober_roofline_json(const nlohmann::json& jr) {
    ASSERT_TRUE(jr.is_object());
    const std::set<std::string> expected_keys{
        "gddr7_bw_gbs", "ddr_bw_gbs",     "pcie_h2d_gbs",  "pcie_d2h_gbs",
        "bf16_tflops",  "fp8_tflops",     "int8_tops",     "nvfp4_tflops",
        "sm_clock_mhz", "l2_cache_bytes", "cpu_llc_bytes", "probe_duration_ms",
    };
    EXPECT_EQ(object_keys(jr), expected_keys);
    EXPECT_GT(jr.at("gddr7_bw_gbs").get<double>(), 0.0);
    EXPECT_GT(jr.at("ddr_bw_gbs").get<double>(), 0.0);
    EXPECT_GT(jr.at("pcie_h2d_gbs").get<double>(), 0.0);
    EXPECT_GT(jr.at("pcie_d2h_gbs").get<double>(), 0.0);
    EXPECT_GT(jr.at("bf16_tflops").get<double>(), 0.0);
    EXPECT_GT(jr.at("fp8_tflops").get<double>(), 0.0);
    EXPECT_GT(jr.at("int8_tops").get<double>(), 0.0);
    EXPECT_GT(jr.at("nvfp4_tflops").get<double>(), 0.0);
    EXPECT_GT(jr.at("sm_clock_mhz").get<uint32_t>(), 0U);
    EXPECT_GT(jr.at("l2_cache_bytes").get<uint64_t>(), 0ULL);
    EXPECT_GT(jr.at("cpu_llc_bytes").get<uint64_t>(), 0ULL);
    EXPECT_GT(jr.at("probe_duration_ms").get<double>(), 0.0);
#ifdef NDEBUG
    if (!is_under_compute_sanitizer()) {
        EXPECT_LT(jr.at("probe_duration_ms").get<double>(), kProberSlaLimitMs);
    }
#endif
}

void assert_valid_io_result(const BenchResult& result, std::string_view expected_model_id,
                            std::string_view expected_sha256, double expected_pinned_mib) {
    EXPECT_EQ(result.schema_version, 1U);
    EXPECT_FALSE(result.git_sha.empty());
    EXPECT_FALSE(result.cuda_version.empty());
    EXPECT_FALSE(result.driver_version.empty());
    EXPECT_FALSE(result.gpu_name.empty());
    EXPECT_FALSE(result.gpu_slug.empty());
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.cpu_model.empty());
    EXPECT_FALSE(result.cpu_isa.empty());
    assert_valid_prober_roofline(result.prober_roofline);
    ASSERT_TRUE(result.model_id.has_value());
    EXPECT_EQ(*result.model_id, expected_model_id);
    ASSERT_TRUE(result.model_sha256.has_value());
    EXPECT_EQ(*result.model_sha256, expected_sha256);
    EXPECT_TRUE(is_valid_sha256_hex(*result.model_sha256));
    EXPECT_EQ(result.throttled, is_throttled(result.clocks_event_reasons));

    const std::array<ExpectedIoCase, 6> expected{{
        {"io_warp_open_latency", "warp_open_latency", "ms", "lower_is_better", 0.1, 0.0},
        {"io_odirect_post_register_bw", "odirect_post_register_bw", "GB/s", "higher_is_better",
         std::nullopt, expected_pinned_mib},
        {"io_odirect_pre_register_bw", "odirect_pre_register_bw", "GB/s", "higher_is_better",
         std::nullopt, expected_pinned_mib},
        {"io_pread_post_register_bw", "pread_post_register_bw", "GB/s", "higher_is_better",
         std::nullopt, expected_pinned_mib},
        {"io_post_vs_pre_register_speedup", "post_vs_pre_register_speedup", "x", "higher_is_better",
         std::nullopt, expected_pinned_mib},
        {"io_vram_stream_bw", "vram_stream_bw", "GB/s", "higher_is_better", std::nullopt, 0.0},
    }};

    ASSERT_EQ(result.cases.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const BenchCase& c = result.cases[i];
        const ExpectedIoCase& exp = expected[i];
        EXPECT_EQ(c.id, exp.id);
        EXPECT_EQ(c.level, "L1");
        EXPECT_EQ(c.suite, "io");
        EXPECT_EQ(c.metric, exp.metric);
        EXPECT_EQ(c.unit, exp.unit);
        EXPECT_EQ(c.direction, exp.direction);
        EXPECT_EQ(c.sla_limit, exp.sla_limit);
        EXPECT_DOUBLE_EQ(c.pinned_ram_peak_mib, exp.pinned_ram_peak_mib);
        EXPECT_GT(c.stats.min, 0.0);
        EXPECT_LE(c.stats.min, c.stats.p50);
        EXPECT_LE(c.stats.p50, c.stats.p95);
        EXPECT_LE(c.stats.p95, c.stats.p99);
        EXPECT_GE(c.stats.iqr, 0.0);
        EXPECT_GE(c.vram_peak_mib, 0.0);
        EXPECT_GT(c.rss_peak_mib, 0.0);
        ASSERT_TRUE(c.telemetry.has_value());
        EXPECT_GT(c.telemetry->sm_clock_mhz_after, 0U);
        EXPECT_GT(c.telemetry->mem_clock_mhz_after, 0U);
        EXPECT_GT(c.telemetry->temp_c_after, 0U);
    }

#ifdef NDEBUG
    if (!is_under_compute_sanitizer()) {
        EXPECT_LT(result.cases[0].stats.p95, 0.1);
    }
#endif
}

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
    EXPECT_GT(underscore, 0U);
    ASSERT_GT(result.gpu_slug.size(), underscore + 2);
    ASSERT_EQ(result.gpu_slug.back(), 'g');
    const int slug_gib =
        std::stoi(result.gpu_slug.substr(underscore + 1, result.gpu_slug.size() - underscore - 2));
    EXPECT_GT(slug_gib, 0);
    EXPECT_GE(static_cast<double>(slug_gib) * 1024.0, result.vram_usable_mib);
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.cpu_model.empty());
    EXPECT_FALSE(result.cpu_isa.empty());
    assert_valid_prober_roofline(result.prober_roofline);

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
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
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
    EXPECT_THROW((void)run_self_test(1, 30, -1), std::invalid_argument);
}

TEST(BenchGpuTest, ProberBenchEmitsSlaCaseAndPopulatedRoofline) {
    const BenchResult result =
        run_prober_bench(ProberBenchOptions{.device_index = 0, .warmup = 1, .iters = 30});

    EXPECT_EQ(result.schema_version, 1U);
    EXPECT_FALSE(result.git_sha.empty());
    EXPECT_FALSE(result.cuda_version.empty());
    EXPECT_FALSE(result.driver_version.empty());
    EXPECT_FALSE(result.gpu_name.empty());
    EXPECT_FALSE(result.gpu_slug.empty());
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.cpu_model.empty());
    EXPECT_FALSE(result.cpu_isa.empty());
    EXPECT_FALSE(result.model_id.has_value());
    EXPECT_FALSE(result.model_sha256.has_value());
    assert_valid_prober_roofline(result.prober_roofline);

    ASSERT_EQ(result.cases.size(), 1U);
    const BenchCase& c = result.cases[0];
    EXPECT_EQ(c.id, "prober_run_latency");
    EXPECT_EQ(c.level, "L1");
    EXPECT_EQ(c.suite, "prober");
    EXPECT_EQ(c.metric, "prober_run_latency");
    EXPECT_EQ(c.unit, "ms");
    EXPECT_EQ(c.direction, "lower_is_better");
    ASSERT_TRUE(c.sla_limit.has_value());
    EXPECT_DOUBLE_EQ(*c.sla_limit, kProberSlaLimitMs);
    EXPECT_GT(c.stats.min, 0.0);
    EXPECT_LE(c.stats.min, c.stats.p50);
    EXPECT_LE(c.stats.p50, c.stats.p95);
    EXPECT_LE(c.stats.p95, c.stats.p99);
    EXPECT_GE(c.stats.iqr, 0.0);
#ifdef NDEBUG
    if (!is_under_compute_sanitizer()) {
        EXPECT_LT(c.stats.p95, kProberSlaLimitMs);
    }
#endif
    EXPECT_GE(c.vram_peak_mib, 0.0);
    EXPECT_GE(c.pinned_ram_peak_mib, 16.0);
    EXPECT_GT(c.rss_peak_mib, 0.0);
    ASSERT_TRUE(c.telemetry.has_value());
    EXPECT_GT(c.telemetry->sm_clock_mhz_after, 0U);
    EXPECT_GT(c.telemetry->mem_clock_mhz_after, 0U);
    EXPECT_GT(c.telemetry->temp_c_after, 0U);
    EXPECT_EQ(result.throttled, is_throttled(result.clocks_event_reasons));

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
    EXPECT_TRUE(j.at("model_id").is_null());
    EXPECT_TRUE(j.at("model_sha256").is_null());
    ASSERT_TRUE(j.at("cases").is_array());
    ASSERT_EQ(j.at("cases").size(), 1U);
    const auto& jc = j.at("cases").at(0);
    EXPECT_EQ(jc.at("id").get<std::string>(), "prober_run_latency");
    EXPECT_EQ(jc.at("level").get<std::string>(), "L1");
    EXPECT_EQ(jc.at("suite").get<std::string>(), "prober");
    EXPECT_EQ(jc.at("unit").get<std::string>(), "ms");
    EXPECT_EQ(jc.at("direction").get<std::string>(), "lower_is_better");
    EXPECT_DOUBLE_EQ(jc.at("sla_limit").get<double>(), kProberSlaLimitMs);
    EXPECT_GE(jc.at("pinned_ram_peak_mib").get<double>(), 16.0);
}

TEST(BenchGpuTest, ProberBenchRejectsInvalidOptions) {
    EXPECT_THROW(
        (void)run_prober_bench(ProberBenchOptions{.device_index = -1, .warmup = 1, .iters = 30}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_prober_bench(ProberBenchOptions{.device_index = 0, .warmup = 0, .iters = 30}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_prober_bench(ProberBenchOptions{.device_index = 0, .warmup = 1, .iters = 29}),
        std::invalid_argument);
}

TEST(BenchGpuTest, VmmBenchEmitsThreeMicrosecondCases) {
    const BenchResult result =
        run_vmm_bench(VmmBenchOptions{.device_index = 0, .warmup = 1, .iters = 30});

    EXPECT_EQ(result.schema_version, 1U);
    EXPECT_FALSE(result.git_sha.empty());
    EXPECT_FALSE(result.cuda_version.empty());
    EXPECT_FALSE(result.driver_version.empty());
    EXPECT_FALSE(result.gpu_name.empty());
    EXPECT_FALSE(result.gpu_slug.empty());
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.cpu_model.empty());
    EXPECT_FALSE(result.cpu_isa.empty());
    EXPECT_FALSE(result.model_id.has_value());
    EXPECT_FALSE(result.model_sha256.has_value());
    assert_valid_prober_roofline(result.prober_roofline);
    EXPECT_EQ(result.throttled, is_throttled(result.clocks_event_reasons));

    const std::array<std::string_view, 3> expected_ids{
        "vmm_unmap_2m",
        "vmm_map_set_access_2m",
        "vmm_remap_2m",
    };
    ASSERT_EQ(result.cases.size(), expected_ids.size());
    for (size_t i = 0; i < expected_ids.size(); ++i) {
        const BenchCase& c = result.cases[i];
        EXPECT_EQ(c.id, expected_ids[i]);
        EXPECT_EQ(c.level, "L1");
        EXPECT_EQ(c.suite, "vmm");
        EXPECT_EQ(c.metric, expected_ids[i]);
        EXPECT_EQ(c.unit, "us");
        EXPECT_EQ(c.direction, "lower_is_better");
        EXPECT_FALSE(c.sla_limit.has_value());
        EXPECT_FALSE(c.mbu_pct.has_value());
        EXPECT_FALSE(c.mfu_pct.has_value());
        EXPECT_FALSE(c.ddr_bw_pct.has_value());
        EXPECT_GT(c.stats.min, 0.0);
        EXPECT_LE(c.stats.min, c.stats.p50);
        EXPECT_LE(c.stats.p50, c.stats.p95);
        EXPECT_LE(c.stats.p95, c.stats.p99);
        EXPECT_GE(c.stats.iqr, 0.0);
        EXPECT_GT(c.vram_peak_mib, 0.0);
        EXPECT_DOUBLE_EQ(c.pinned_ram_peak_mib, 0.0);
        EXPECT_GT(c.rss_peak_mib, 0.0);
        ASSERT_TRUE(c.telemetry.has_value());
        EXPECT_GT(c.telemetry->sm_clock_mhz_after, 0U);
        EXPECT_GT(c.telemetry->mem_clock_mhz_after, 0U);
        EXPECT_GT(c.telemetry->temp_c_after, 0U);
    }

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
    EXPECT_TRUE(j.at("model_id").is_null());
    EXPECT_TRUE(j.at("model_sha256").is_null());
    ASSERT_TRUE(j.at("cases").is_array());
    ASSERT_EQ(j.at("cases").size(), expected_ids.size());
    for (size_t i = 0; i < expected_ids.size(); ++i) {
        const auto& jc = j.at("cases").at(i);
        EXPECT_EQ(jc.at("id").get<std::string>(), expected_ids[i]);
        EXPECT_EQ(jc.at("level").get<std::string>(), "L1");
        EXPECT_EQ(jc.at("suite").get<std::string>(), "vmm");
        EXPECT_EQ(jc.at("metric").get<std::string>(), expected_ids[i]);
        EXPECT_EQ(jc.at("unit").get<std::string>(), "us");
        EXPECT_EQ(jc.at("direction").get<std::string>(), "lower_is_better");
        EXPECT_TRUE(jc.at("sla_limit").is_null());
        EXPECT_GT(jc.at("min").get<double>(), 0.0);
        EXPECT_LE(jc.at("min").get<double>(), jc.at("p50").get<double>());
        EXPECT_LE(jc.at("p50").get<double>(), jc.at("p95").get<double>());
        EXPECT_LE(jc.at("p95").get<double>(), jc.at("p99").get<double>());
        EXPECT_GE(jc.at("iqr").get<double>(), 0.0);
        EXPECT_GT(jc.at("vram_peak_mib").get<double>(), 0.0);
        EXPECT_DOUBLE_EQ(jc.at("pinned_ram_peak_mib").get<double>(), 0.0);
        ASSERT_TRUE(jc.at("telemetry").is_object());
    }
}

TEST(BenchGpuTest, VmmBenchRejectsInvalidOptions) {
    EXPECT_THROW((void)run_vmm_bench(VmmBenchOptions{.device_index = -1, .warmup = 1, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_vmm_bench(VmmBenchOptions{.device_index = 0, .warmup = 0, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_vmm_bench(VmmBenchOptions{.device_index = 0, .warmup = 1, .iters = 29}),
                 std::invalid_argument);
}

TEST(BenchGpuTest, IoBenchRunsSixCasesAndSerializesV1Json) {
    const ScopedTempFile tmp(std::filesystem::current_path() /
                             (".test_bench_io_slice_" + std::to_string(::getpid()) + ".warp"));
    constexpr uint64_t kFourMib = 4ULL * 1024ULL * 1024ULL;
    const std::string expected_sha256 =
        write_synthetic_warp(tmp.path, "synthetic:io-slice", 0ULL, kFourMib);
    if (!probe_direct_io_supported(tmp.path)) {
        GTEST_SKIP() << "current_path() does not support O_DIRECT";
    }

    const BenchResult result = run_io_bench(IoBenchOptions{
        .file_path = tmp.path.string(),
        .io_mib = 2,
        .threads = 2,
        .warmup = 1,
        .iters = 30,
    });

    assert_valid_io_result(result, "synthetic:io-slice", expected_sha256, 2.0);

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
    EXPECT_EQ(j.at("model_id").get<std::string>(), "synthetic:io-slice");
    EXPECT_EQ(j.at("model_sha256").get<std::string>(), expected_sha256);
    ASSERT_TRUE(j.at("cases").is_array());
    ASSERT_EQ(j.at("cases").size(), 6U);
    EXPECT_DOUBLE_EQ(j.at("cases").at(0).at("sla_limit").get<double>(), 0.1);
    EXPECT_DOUBLE_EQ(j.at("cases").at(0).at("pinned_ram_peak_mib").get<double>(), 0.0);
    for (size_t i = 1; i < 6U; ++i) {
        const auto& jc = j.at("cases").at(i);
        EXPECT_TRUE(jc.at("sla_limit").is_null());
        const double expected_case_pinned_mib = (i == 5U) ? 0.0 : 2.0;
        EXPECT_DOUBLE_EQ(jc.at("pinned_ram_peak_mib").get<double>(), expected_case_pinned_mib);
        EXPECT_LE(jc.at("min").get<double>(), jc.at("p50").get<double>());
        EXPECT_LE(jc.at("p50").get<double>(), jc.at("p95").get<double>());
        EXPECT_LE(jc.at("p95").get<double>(), jc.at("p99").get<double>());
    }
    EXPECT_EQ(j.at("cases").at(5).at("id").get<std::string>(), "io_vram_stream_bw");
    EXPECT_GT(j.at("cases").at(5).at("vram_peak_mib").get<double>(), 0.0);
}

TEST(BenchGpuTest, IoBenchSupportsFullArenaModeZeroMib) {
    const ScopedTempFile tmp(std::filesystem::current_path() /
                             (".test_bench_io_full_" + std::to_string(::getpid()) + ".warp"));
    constexpr uint64_t kTwoMib = 2ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kFourMib = 4ULL * 1024ULL * 1024ULL;
    const std::string expected_sha256 =
        write_synthetic_warp(tmp.path, "synthetic:io-full", kTwoMib, kFourMib);
    if (!probe_direct_io_supported(tmp.path)) {
        GTEST_SKIP() << "current_path() does not support O_DIRECT";
    }

    const BenchResult result = run_io_bench(IoBenchOptions{
        .file_path = tmp.path.string(),
        .io_mib = 0,
        .threads = 0,
        .warmup = 1,
        .iters = 30,
    });

    assert_valid_io_result(result, "synthetic:io-full", expected_sha256, 6.0);
}

TEST(BenchGpuTest, IoBenchAlignsOddIoMibToTwoMib) {
    EXPECT_EQ(IoBenchOptions{}.iters, 50);

    const ScopedTempFile tmp(std::filesystem::current_path() /
                             (".test_bench_io_odd_" + std::to_string(::getpid()) + ".warp"));
    constexpr uint64_t kFourMib = 4ULL * 1024ULL * 1024ULL;
    const std::string expected_sha256 =
        write_synthetic_warp(tmp.path, "synthetic:io-odd", 0ULL, kFourMib);
    if (!probe_direct_io_supported(tmp.path)) {
        GTEST_SKIP() << "current_path() does not support O_DIRECT";
    }

    const BenchResult result = run_io_bench(IoBenchOptions{
        .file_path = tmp.path.string(),
        .io_mib = 3,
        .threads = 2,
        .warmup = 1,
        .iters = 30,
    });

    assert_valid_io_result(result, "synthetic:io-odd", expected_sha256, 2.0);
}

TEST(BenchGpuTest, IoBenchRejectsInvalidOptions) {
    EXPECT_THROW((void)run_io_bench(IoBenchOptions{.file_path = "", .warmup = 1, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_io_bench(
                     IoBenchOptions{.file_path = "/tmp/missing.warp", .warmup = 0, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_io_bench(
                     IoBenchOptions{.file_path = "/tmp/missing.warp", .warmup = 1, .iters = 29}),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)run_io_bench(IoBenchOptions{
            .file_path = "/tmp/missing.warp", .device_index = -1, .warmup = 1, .iters = 30}),
        std::invalid_argument);
    EXPECT_THROW((void)run_io_bench(IoBenchOptions{
                     .file_path = "/tmp/missing.warp", .io_mib = -1, .warmup = 1, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_io_bench(IoBenchOptions{
                     .file_path = "/tmp/missing.warp", .threads = -1, .warmup = 1, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)run_io_bench(IoBenchOptions{
            .file_path = "/nonexistent/warp_missing_io_bench.warp", .warmup = 1, .iters = 30}),
        std::runtime_error);
}

TEST(BenchGpuTest, IoBenchRejectsDirectIoFallbackOnTmpfs) {
    if (!std::filesystem::is_directory("/dev/shm")) {
        GTEST_SKIP() << "/dev/shm is unavailable";
    }
    const ScopedTempFile tmp(std::filesystem::path("/dev/shm") /
                             (".test_bench_io_tmpfs_" + std::to_string(::getpid()) + ".warp"));
    constexpr uint64_t kTwoMib = 2ULL * 1024ULL * 1024ULL;
    (void)write_synthetic_warp(tmp.path, "synthetic:io-tmpfs", 0ULL, kTwoMib);

    if (probe_direct_io_supported(tmp.path)) {
        GTEST_SKIP() << "/dev/shm supports O_DIRECT on this kernel";
    }

    EXPECT_THROW((void)run_io_bench(IoBenchOptions{
                     .file_path = tmp.path.string(),
                     .io_mib = 2,
                     .threads = 1,
                     .warmup = 1,
                     .iters = 30,
                 }),
                 std::runtime_error);
}

std::string write_synthetic_gemm_warp(const std::filesystem::path& path, std::string_view model_id,
                                      uint64_t n, uint64_t k) {
    auto created = WarpWriter::create(path, WarpArchId::GEMMA4_UNIFIED);
    if (!created.ok()) {
        throw std::runtime_error("WarpWriter::create failed: " + created.error);
    }
    WarpWriter writer = std::move(*created.value);

    const std::string meta_json =
        std::string(R"({"schema_version":1,"model_id":")") + std::string(model_id) + R"("})";
    const auto meta_span = std::as_bytes(std::span<const char>(meta_json.data(), meta_json.size()));
    auto meta_res = writer.write_section("meta", kWarpAlign4K, meta_span);
    if (!meta_res.ok()) {
        throw std::runtime_error("write_section(meta) failed: " + meta_res.error);
    }

    const uint64_t dense_bytes = n * k * 2ULL;
    WarpTensorIndex index;
    WarpTensorDesc desc;
    desc.name = "layer0.proj.weight";
    desc.section = "dense";
    desc.codec = WarpCodec::BF16;
    desc.shape = {n, k};
    desc.data_offset = 0ULL;
    desc.data_size = dense_bytes;
    index.tensors.push_back(std::move(desc));
    const std::string index_json = serialize_tensor_index(index);
    const auto index_span =
        std::as_bytes(std::span<const char>(index_json.data(), index_json.size()));
    auto idx_res = writer.write_section("tensors.index", kWarpAlign4K, index_span);
    if (!idx_res.ok()) {
        throw std::runtime_error("write_section(tensors.index) failed: " + idx_res.error);
    }

    write_patterned_section(writer, "dense", kWarpAlign2M, dense_bytes, 0x3CU);

    auto summary = writer.finalize();
    if (!summary.ok()) {
        throw std::runtime_error("WarpWriter::finalize failed: " + summary.error);
    }
    return bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(summary.value->header_sha256)));
}

TEST(BenchGpuTest, L2FlushAllocatesMovesAndFlushesCleanly) {
    L2Flush empty;
    EXPECT_FALSE(empty.valid());
    EXPECT_EQ(empty.bytes(), 0U);
    EXPECT_EQ(empty.flush(), cudaErrorInvalidValue);

    L2Flush min_flush(0ULL);
    EXPECT_TRUE(min_flush.valid());
    EXPECT_EQ(min_flush.bytes(), L2Flush::kMinFlushBytes);
    EXPECT_EQ(min_flush.flush(), cudaSuccess);

    L2Flush moved(std::move(min_flush));
    EXPECT_TRUE(moved.valid());
    EXPECT_FALSE(min_flush.valid());
    EXPECT_EQ(moved.flush(), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_THROW((void)L2Flush(std::numeric_limits<uint64_t>::max()), std::overflow_error);
}

TEST(BenchGpuTest, GemmRefBenchRunsAllFourPrecisionsOnSyntheticWarp) {
    const ScopedTempFile tmp(std::filesystem::current_path() /
                             (".test_bench_gemm_ref_" + std::to_string(::getpid()) + ".warp"));
    const std::string expected_sha256 =
        write_synthetic_gemm_warp(tmp.path, "synthetic:gemm-ref", 128ULL, 128ULL);

    const BenchResult result = run_gemm_ref_bench(GemmRefBenchOptions{
        .file_path = tmp.path.string(),
        .device_index = 0,
        .warmup = 1,
        .iters = 30,
        .m_values = {1ULL, 32ULL},
    });

    EXPECT_EQ(result.schema_version, 1U);
    assert_valid_prober_roofline(result.prober_roofline);
    ASSERT_TRUE(result.model_id.has_value());
    EXPECT_EQ(*result.model_id, "synthetic:gemm-ref");
    ASSERT_TRUE(result.model_sha256.has_value());
    EXPECT_EQ(*result.model_sha256, expected_sha256);

    const std::set<std::string> expected_ids{
        "gemm_ref_bf16_n128_k128_m1",  "gemm_ref_bf16_n128_k128_m32",
        "gemm_ref_fp8_n128_k128_m1",   "gemm_ref_fp8_n128_k128_m32",
        "gemm_ref_mxfp8_n128_k128_m1", "gemm_ref_mxfp8_n128_k128_m32",
        "gemm_ref_nvfp4_n128_k128_m1", "gemm_ref_nvfp4_n128_k128_m32",
    };
    ASSERT_EQ(result.cases.size(), expected_ids.size());

    std::set<std::string> seen_ids;
    for (const BenchCase& c : result.cases) {
        seen_ids.insert(c.id);
        EXPECT_EQ(c.level, "L1");
        EXPECT_EQ(c.suite, "gemm_ref");
        EXPECT_EQ(c.metric, "gemm_latency");
        EXPECT_EQ(c.unit, "ms");
        EXPECT_EQ(c.direction, "lower_is_better");
        EXPECT_GT(c.stats.min, 0.0);
        EXPECT_LE(c.stats.min, c.stats.p50);
        EXPECT_LE(c.stats.p50, c.stats.p95);
        EXPECT_LE(c.stats.p95, c.stats.p99);
        EXPECT_GE(c.stats.iqr, 0.0);
        ASSERT_TRUE(c.mbu_pct.has_value());
        EXPECT_GT(*c.mbu_pct, 0.0);
        ASSERT_TRUE(c.mfu_pct.has_value());
        EXPECT_GT(*c.mfu_pct, 0.0);
        EXPECT_GT(c.vram_peak_mib, 0.0);
        EXPECT_DOUBLE_EQ(c.pinned_ram_peak_mib, 0.0);
        EXPECT_GT(c.rss_peak_mib, 0.0);
        ASSERT_TRUE(c.telemetry.has_value());
    }
    EXPECT_EQ(seen_ids, expected_ids);
}

TEST(BenchGpuTest, GemmRefBenchRejectsInvalidOptions) {
    EXPECT_THROW((void)run_gemm_ref_bench(GemmRefBenchOptions{
                     .file_path = "", .warmup = 1, .iters = 30, .m_values = {}}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_gemm_ref_bench(GemmRefBenchOptions{.file_path = "/tmp/missing.warp",
                                                              .device_index = -1,
                                                              .warmup = 1,
                                                              .iters = 30,
                                                              .m_values = {}}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_gemm_ref_bench(GemmRefBenchOptions{
                     .file_path = "/tmp/missing.warp", .warmup = 0, .iters = 30, .m_values = {}}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_gemm_ref_bench(GemmRefBenchOptions{
                     .file_path = "/tmp/missing.warp", .warmup = 1, .iters = 29, .m_values = {}}),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)run_gemm_ref_bench(GemmRefBenchOptions{
            .file_path = "/tmp/missing.warp", .warmup = 1, .iters = 30, .m_values = {0ULL}}),
        std::invalid_argument);
    const uint64_t too_large_m = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;
    EXPECT_THROW(
        (void)run_gemm_ref_bench(GemmRefBenchOptions{
            .file_path = "/tmp/missing.warp", .warmup = 1, .iters = 30, .m_values = {too_large_m}}),
        std::invalid_argument);
}

std::string write_synthetic_sm120a_warp(const std::filesystem::path& path,
                                        std::string_view model_id) {
    auto created = WarpWriter::create(path, WarpArchId::QWEN3_5);
    if (!created.ok()) {
        throw std::runtime_error("WarpWriter::create failed: " + created.error);
    }
    WarpWriter writer = std::move(*created.value);

    const std::string meta_json =
        std::string(R"({"schema_version":1,"model_id":")") + std::string(model_id) + R"("})";
    const auto meta_span = std::as_bytes(std::span<const char>(meta_json.data(), meta_json.size()));
    if (auto res = writer.write_section("meta", kWarpAlign4K, meta_span); !res.ok()) {
        throw std::runtime_error("write_section(meta) failed: " + res.error);
    }

    constexpr uint64_t kHidden = 128ULL;
    constexpr uint64_t kFfn = 128ULL;
    constexpr uint64_t kGateUpN = 2ULL * kFfn;
    constexpr uint64_t kFp8N = 128ULL;
    constexpr uint64_t kReadoutN = 64ULL;

    std::vector<std::byte> readout_buf(static_cast<size_t>(kReadoutN * kHidden * 2ULL),
                                       std::byte{0x3CU});

    std::vector<std::byte> dense_buf;
    auto append_aligned = [&](uint64_t bytes, uint8_t fill) -> uint64_t {
        const uint64_t aligned = round_up_u64(dense_buf.size(), kWarpPlaneAlign);
        dense_buf.resize(static_cast<size_t>(aligned + bytes), std::byte{0});
        std::fill(dense_buf.begin() + static_cast<std::ptrdiff_t>(aligned), dense_buf.end(),
                  static_cast<std::byte>(fill));
        return aligned;
    };

    WarpTensorIndex index;

    // 1. BF16 readout [64, 128] in ALIGN_4K readout section.
    {
        WarpTensorDesc d;
        d.name = "readout.weight";
        d.section = "readout";
        d.codec = WarpCodec::BF16;
        d.shape = {kReadoutN, kHidden};
        d.data_offset = 0ULL;
        d.data_size = readout_buf.size();
        index.tensors.push_back(std::move(d));
    }

    // 2. BF16 1D input_layernorm [128] in dense.
    {
        const uint64_t bytes = kHidden * 2ULL;
        WarpTensorDesc d;
        d.name = "layers.0.input_layernorm.weight";
        d.section = "dense";
        d.codec = WarpCodec::BF16;
        d.shape = {kHidden};
        d.data_offset = append_aligned(bytes, 0x3CU);
        d.data_size = bytes;
        index.tensors.push_back(std::move(d));
    }

    // 3. NVFP4_PLANES gate_up_proj [256, 128].
    {
        const uint64_t codes_bytes = warp_nvfp4_codes_bytes(kGateUpN, kHidden);
        const uint64_t scales_bytes = warp_nvfp4_scale_bytes(kGateUpN, kHidden);
        WarpTensorDesc d;
        d.name = "layers.0.mlp.gate_up_proj.weight";
        d.section = "dense";
        d.codec = WarpCodec::NVFP4_PLANES;
        d.shape = {kGateUpN, kHidden};
        d.data_offset = append_aligned(codes_bytes, 0x22U);
        d.data_size = codes_bytes;
        d.scales_offset = append_aligned(scales_bytes, kWarpNvfp4ScaleUnit);
        d.scales_size = scales_bytes;
        d.scales_dtype = std::string(kWarpNvfp4ScalesDtype);
        d.scale_layout = std::string(kWarpNvfp4ScaleLayout);
        d.codes_layout = std::string(kWarpNvfp4CodesLayout);
        d.group_size = kWarpNvfp4GroupSize;
        d.global_scale = 0.01F;
        index.tensors.push_back(std::move(d));
    }

    // 4. NVFP4_PLANES down_proj [128, 128].
    {
        const uint64_t codes_bytes = warp_nvfp4_codes_bytes(kHidden, kFfn);
        const uint64_t scales_bytes = warp_nvfp4_scale_bytes(kHidden, kFfn);
        WarpTensorDesc d;
        d.name = "layers.0.mlp.down_proj.weight";
        d.section = "dense";
        d.codec = WarpCodec::NVFP4_PLANES;
        d.shape = {kHidden, kFfn};
        d.data_offset = append_aligned(codes_bytes, 0x33U);
        d.data_size = codes_bytes;
        d.scales_offset = append_aligned(scales_bytes, kWarpNvfp4ScaleUnit);
        d.scales_size = scales_bytes;
        d.scales_dtype = std::string(kWarpNvfp4ScalesDtype);
        d.scale_layout = std::string(kWarpNvfp4ScaleLayout);
        d.codes_layout = std::string(kWarpNvfp4CodesLayout);
        d.group_size = kWarpNvfp4GroupSize;
        d.global_scale = 0.01F;
        index.tensors.push_back(std::move(d));
    }

    // 5. FP8 attention projection [128, 128].
    {
        const uint64_t codes_bytes = kFp8N * kHidden;
        WarpTensorDesc d;
        d.name = "layers.0.self_attn.q_proj.weight";
        d.section = "dense";
        d.codec = WarpCodec::FP8;
        d.shape = {kFp8N, kHidden};
        d.data_offset = append_aligned(codes_bytes, 0x22U);
        d.data_size = codes_bytes;
        d.scales_dtype = std::string(kWarpFp8ScalesDtype);
        d.global_scale = 0.01F;
        index.tensors.push_back(std::move(d));
    }

    const std::string index_json = serialize_tensor_index(index);
    const auto index_span =
        std::as_bytes(std::span<const char>(index_json.data(), index_json.size()));
    if (auto res = writer.write_section("tensors.index", kWarpAlign4K, index_span); !res.ok()) {
        throw std::runtime_error("write_section(tensors.index) failed: " + res.error);
    }
    if (auto res = writer.write_section("readout", kWarpAlign4K, readout_buf); !res.ok()) {
        throw std::runtime_error("write_section(readout) failed: " + res.error);
    }
    if (auto res = writer.write_section("dense", kWarpAlign2M, dense_buf); !res.ok()) {
        throw std::runtime_error("write_section(dense) failed: " + res.error);
    }

    auto summary = writer.finalize();
    if (!summary.ok()) {
        throw std::runtime_error("WarpWriter::finalize failed: " + summary.error);
    }
    return bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(summary.value->header_sha256)));
}

TEST(BenchGpuTest, GemmSm120aBenchRunsAllSectionsOnSyntheticQwen35Warp) {
    const ScopedTempFile tmp_warp(
        std::filesystem::current_path() /
        (".test_bench_gemm_sm120a_" + std::to_string(::getpid()) + ".warp"));
    const ScopedTempFile tmp_ref(
        std::filesystem::current_path() /
        (".test_bench_gemm_sm120a_ref_" + std::to_string(::getpid()) + ".json"));

    const std::string expected_sha256 =
        write_synthetic_sm120a_warp(tmp_warp.path, "synthetic:gemm-sm120a");

    {
        std::ofstream ref_out(tmp_ref.path, std::ios::binary | std::ios::trunc);
        ref_out << R"({"schema_version":1,"cases":[)"
                << R"({"id":"gemm_ref_nvfp4_n256_k128_m1","p50":0.05},)"
                << R"({"id":"gemm_ref_nvfp4_n256_k128_m64","p50":0.06},)"
                << R"({"id":"gemm_ref_fp8_n128_k128_m1","p50":0.04},)"
                << R"({"id":"gemm_ref_bf16_n64_k128_m1","p50":0.03}]})";
    }

    const BenchResult result = run_gemm_sm120a_bench(GemmSm120aBenchOptions{
        .file_path = tmp_warp.path.string(),
        .reference_path = tmp_ref.path.string(),
        .device_index = 0,
        .warmup = 1,
        .iters = 30,
        .m_values = {1ULL, 64ULL},
    });

    EXPECT_EQ(result.schema_version, 1U);
    assert_valid_prober_roofline(result.prober_roofline);
    ASSERT_TRUE(result.model_id.has_value());
    EXPECT_EQ(*result.model_id, "synthetic:gemm-sm120a");
    ASSERT_TRUE(result.model_sha256.has_value());
    EXPECT_EQ(*result.model_sha256, expected_sha256);
    ASSERT_FALSE(result.cases.empty());

    std::set<std::string> seen_ids;
    for (const BenchCase& c : result.cases) {
        EXPECT_TRUE(seen_ids.insert(c.id).second) << "duplicate case id: " << c.id;
        EXPECT_EQ(c.level, "L1");
        EXPECT_EQ(c.suite, "gemm_sm120a");
        if (c.unit == "ms") {
            EXPECT_EQ(c.direction, "lower_is_better") << "case: " << c.id;
            ASSERT_TRUE(c.mbu_pct.has_value()) << "case: " << c.id;
            EXPECT_GT(*c.mbu_pct, 0.0) << "case: " << c.id;
        } else {
            EXPECT_EQ(c.unit, "x") << "case: " << c.id;
            EXPECT_EQ(c.direction, "higher_is_better") << "case: " << c.id;
        }
        EXPECT_GT(c.stats.min, 0.0);
        EXPECT_LE(c.stats.min, c.stats.p50);
        EXPECT_LE(c.stats.p50, c.stats.p95);
        EXPECT_LE(c.stats.p95, c.stats.p99);
        EXPECT_GE(c.stats.iqr, 0.0);
        EXPECT_GT(c.vram_peak_mib, 0.0);
        EXPECT_DOUBLE_EQ(c.pinned_ram_peak_mib, 0.0);
        EXPECT_GT(c.rss_peak_mib, 0.0);
        ASSERT_TRUE(c.telemetry.has_value());
    }

    // Verify all 6 benchmark families + reference ratios were emitted.
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_nvfp4_n256_k128_m1"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_nvfp4_n256_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_nvfp4_vs_ref_n256_k128_m1"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_nvfp4_vs_ref_n256_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_fp8_n128_k128_m1"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_fp8_n128_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_fp8_vs_ref_n128_k128_m1"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_mlp_unfused_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_mlp_fused_dyn_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_mlp_fused_dyn_speedup_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_mlp_fused_static_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_mlp_fused_static_speedup_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_rmsnorm_act_fp8_dyn_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_rmsnorm_act_fp8_static_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_rmsnorm_act_nvfp4_dyn_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_rmsnorm_act_nvfp4_static_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_pdl_mlp_graph_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_readout_bf16_n64_k128_m1"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_readout_bf16_n64_k128_m64"));
    EXPECT_TRUE(seen_ids.contains("gemm_sm120a_readout_bf16_vs_ref_n64_k128_m1"));

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
    EXPECT_EQ(j.at("model_id").get<std::string>(), "synthetic:gemm-sm120a");
    EXPECT_EQ(j.at("model_sha256").get<std::string>(), expected_sha256);
    EXPECT_EQ(j.at("cases").size(), result.cases.size());
}

TEST(BenchGpuTest, GemmSm120aBenchRejectsInvalidOptions) {
    EXPECT_THROW(
        (void)run_gemm_sm120a_bench(GemmSm120aBenchOptions{
            .file_path = "", .reference_path = "", .warmup = 1, .iters = 30, .m_values = {}}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_gemm_sm120a_bench(GemmSm120aBenchOptions{.file_path = "/tmp/missing.warp",
                                                           .reference_path = "",
                                                           .device_index = -1,
                                                           .warmup = 1,
                                                           .iters = 30,
                                                           .m_values = {}}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_gemm_sm120a_bench(GemmSm120aBenchOptions{.file_path = "/tmp/missing.warp",
                                                           .reference_path = "",
                                                           .warmup = 0,
                                                           .iters = 30,
                                                           .m_values = {}}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_gemm_sm120a_bench(GemmSm120aBenchOptions{.file_path = "/tmp/missing.warp",
                                                           .reference_path = "",
                                                           .warmup = 1,
                                                           .iters = 29,
                                                           .m_values = {}}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)run_gemm_sm120a_bench(GemmSm120aBenchOptions{.file_path = "/tmp/missing.warp",
                                                           .reference_path = "",
                                                           .warmup = 1,
                                                           .iters = 30,
                                                           .m_values = {0ULL}}),
        std::invalid_argument);
}

TEST(BenchGpuTest, GdnBenchEmitsAllCasesAndValidatesRoofline) {
    const BenchResult result =
        run_gdn_bench(GdnBenchOptions{.device_index = 0, .warmup = 1, .iters = 30});

    EXPECT_EQ(result.schema_version, 1U);
    EXPECT_FALSE(result.git_sha.empty());
    EXPECT_FALSE(result.cuda_version.empty());
    EXPECT_FALSE(result.driver_version.empty());
    EXPECT_FALSE(result.gpu_name.empty());
    EXPECT_FALSE(result.gpu_slug.empty());
    EXPECT_GT(result.sm_count, 0);
    EXPECT_GT(result.vram_usable_mib, 0.0);
    EXPECT_FALSE(result.model_id.has_value());
    EXPECT_FALSE(result.model_sha256.has_value());
    assert_valid_prober_roofline(result.prober_roofline);
    EXPECT_EQ(result.throttled, is_throttled(result.clocks_event_reasons));

    const std::array<std::pair<std::string_view, std::string_view>, 13> expected{{
        {"gdn_silu_prefill_512", "ms"},
        {"gdn_silu_prefill_4k", "ms"},
        {"gdn_silu_prefill_32k", "ms"},
        {"gdn_silu_prefill_isolated_2k_q32", "ms"},
        {"gdn_sigmoid_prefill_4k", "ms"},
        {"gdn_silu_decode_b1", "us"},
        {"gdn_sigmoid_decode_b1", "us"},
        {"gdn_silu_decode_b4", "us"},
        {"gdn_verify_nt8_b1", "us"},
        {"gdn_commit_replay_k8_b1", "us"},
        {"gdn_commit_replay_k8_b4", "us"},
        {"gdn_snapshot_d2h_30l", "us"},
        {"gdn_snapshot_h2d_30l", "us"},
    }};
    ASSERT_EQ(result.cases.size(), expected.size());
    for (size_t i = 0U; i < expected.size(); ++i) {
        const BenchCase& c = result.cases[i];
        EXPECT_EQ(c.id, expected[i].first);
        EXPECT_EQ(c.level, "L1");
        EXPECT_EQ(c.suite, "gdn");
        EXPECT_EQ(c.unit, expected[i].second);
        EXPECT_EQ(c.direction, "lower_is_better");
        EXPECT_GT(c.stats.min, 0.0) << "case: " << c.id;
        EXPECT_LE(c.stats.min, c.stats.p50) << "case: " << c.id;
        EXPECT_LE(c.stats.p50, c.stats.p95) << "case: " << c.id;
        EXPECT_LE(c.stats.p95, c.stats.p99) << "case: " << c.id;
        EXPECT_GE(c.stats.iqr, 0.0) << "case: " << c.id;
        EXPECT_GT(c.vram_peak_mib, 0.0) << "case: " << c.id;
        EXPECT_GT(c.rss_peak_mib, 0.0) << "case: " << c.id;
        ASSERT_TRUE(c.telemetry.has_value()) << "case: " << c.id;

        if (i < 5U) {
            ASSERT_TRUE(c.mfu_pct.has_value()) << "case: " << c.id;
            EXPECT_GT(*c.mfu_pct, 0.0) << "case: " << c.id;
        } else if (i < 11U) {
            ASSERT_TRUE(c.mbu_pct.has_value()) << "case: " << c.id;
            EXPECT_GT(*c.mbu_pct, 0.0) << "case: " << c.id;
        } else {
            EXPECT_GT(c.pinned_ram_peak_mib, 60.0) << "case: " << c.id;
        }
    }

    const auto j = nlohmann::json::parse(to_json(result));
    EXPECT_EQ(j.at("schema_version").get<uint32_t>(), 1U);
    assert_valid_prober_roofline_json(j.at("prober_roofline"));
    EXPECT_TRUE(j.at("model_id").is_null());
    EXPECT_TRUE(j.at("model_sha256").is_null());
    EXPECT_EQ(j.at("cases").size(), expected.size());
}

TEST(BenchGpuTest, GdnBenchRejectsInvalidOptions) {
    EXPECT_THROW((void)run_gdn_bench(GdnBenchOptions{.device_index = -1, .warmup = 1, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_gdn_bench(GdnBenchOptions{.device_index = 0, .warmup = 0, .iters = 30}),
                 std::invalid_argument);
    EXPECT_THROW((void)run_gdn_bench(GdnBenchOptions{.device_index = 0, .warmup = 1, .iters = 29}),
                 std::invalid_argument);
}

} // namespace
} // namespace warp
