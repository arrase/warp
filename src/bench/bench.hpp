#pragma once

#include "warp.h"
#include "warp/nvml.hpp"
#include "warp/platform.hpp"
#include "warp/prober_core.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <chrono>
#include <compare>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace warp {

inline constexpr uint32_t kBenchSchemaVersion = 1;
inline constexpr int kMinWarmupIters = 1;
inline constexpr int kMinL1Iters = 30;
inline constexpr int kMinL2Iters = 5;
inline constexpr int kDefaultL2Warmup = 2;
inline constexpr int kDefaultL2Iters = 5;

class BenchError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct BenchStats {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double min = 0.0;
    double iqr = 0.0;
};

using BenchExtraValue = std::variant<double, uint64_t, std::string>;
using BenchExtraMap = std::map<std::string, BenchExtraValue, std::less<>>;

struct BenchCase {
    std::string id;
    std::string level;
    std::string suite;
    std::string metric;
    std::string unit;
    std::string direction;
    BenchStats stats;
    double vram_peak_mib = 0.0;
    double pinned_ram_peak_mib = 0.0;
    double rss_peak_mib = 0.0;
    std::optional<double> sla_limit;
    std::optional<double> mbu_pct;
    std::optional<double> mfu_pct;
    std::optional<double> ddr_bw_pct;
    std::optional<NvmlTelemetry> telemetry;
    BenchExtraMap extras;
};

struct BenchResult {
    uint32_t schema_version = kBenchSchemaVersion;
    std::string git_sha;
    std::string build_type;
    std::string cuda_version;
    std::string driver_version;
    std::string gpu_name;
    std::string gpu_slug;
    int sm_count = 0;
    double vram_usable_mib = 0.0;
    std::string cpu_model;
    std::string cpu_isa;
    std::optional<ProberRoofline> prober_roofline;
    bool throttled = false;
    uint64_t clocks_event_reasons = 0;
    std::optional<std::string> model_id;
    std::optional<std::string> model_sha256;
    std::vector<BenchCase> cases;
};

[[nodiscard]] BenchStats compute_stats(const std::vector<double>& samples);

template <typename Fn>
[[nodiscard]] std::vector<double> measure_cpu_ms(int warmup, int iters, Fn&& fn) {
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < 1) {
        throw std::invalid_argument("iters must be >= 1");
    }

    for (int i = 0; i < warmup; ++i) {
        fn();
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return samples;
}

[[nodiscard]] std::string to_json(const BenchResult& result);

struct BenchCliOptions {
    struct L2PolicyOptions {
        std::string coexist_file_path;
        bool tied_bf16_lm_head = false;
        warp_kv_codec_t kv_codec = WARP_KV_CODEC_AUTO;
        warp_ple_placement_t ple_placement = WARP_PLE_PLACEMENT_AUTO;
    };

    bool show_help = false;
    bool self_test = false;
    std::string level;
    std::string suite;
    std::string model_id;
    std::string file_path;
    std::string embed_file_path;
    std::string reference_path;
    int device_index = 0;
    int io_mib = 512;
    int threads = 0;
    std::string output_path;
    int warmup = 10;
    int iters = 50;
    std::string case_filter;
    warp_speculative_mode_t speculative = WARP_SPECULATIVE_AUTO;
    bool speculative_explicit = false;
    uint64_t moe_vram_budget_bytes = 0ULL;
    L2PolicyOptions l2_policy{};
};

struct IoBenchOptions {
    std::string file_path;
    int device_index = 0;
    int io_mib = 512;
    int threads = 0;
    int warmup = 10;
    int iters = 50;
};

struct ProberBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct VmmBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct AttnBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct GdnBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct MoeGpuBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct MoeCpuBenchOptions {
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct GemmShape {
    uint64_t n = 0;
    uint64_t k = 0;

    [[nodiscard]] auto operator<=>(const GemmShape&) const noexcept = default;
};

enum class GemmRefPrecision : uint8_t {
    BF16,
    FP8,
    MXFP8,
    NVFP4,
};

struct GemmRefMetrics {
    uint64_t weight_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t total_bytes = 0;
    double flops = 0.0;
    std::optional<double> mbu_pct;
    std::optional<double> mfu_pct;
};

struct GemmRefBenchOptions {
    std::string file_path;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
    std::vector<uint64_t> m_values;
};

struct GemmInt4BenchOptions {
    std::string file_path;
    std::string reference_path;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
    std::vector<uint64_t> m_values;
};

struct GemmSm120aBenchOptions {
    std::string file_path;
    std::string reference_path;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
    std::vector<uint64_t> m_values;
};

struct VisionBenchOptions {
    std::string file_path;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct UnifiedEmbedderBenchOptions {
    std::string file_path;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct Embgemma2EncodersBenchOptions {
    std::string file_path;
    std::string case_filter;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct Qwen4PrimsBenchOptions {
    std::string file_path;
    std::string case_filter;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct QwenViTBenchOptions {
    std::string file_path;
    std::string embed_file_path;
    std::string case_filter;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct Dflash2BenchOptions {
    std::string file_path;
    std::string case_filter;
    int device_index = 0;
    int warmup = 10;
    int iters = 50;
};

struct BenchCliParseResult {
    BenchCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] BenchCliParseResult parse_bench_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view bench_cli_usage() noexcept;
[[nodiscard]] std::optional<warp_speculative_mode_t>
parse_bench_speculative_mode(std::string_view text) noexcept;
[[nodiscard]] std::optional<warp_kv_codec_t> parse_bench_kv_codec(std::string_view text) noexcept;
[[nodiscard]] std::optional<warp_ple_placement_t>
parse_bench_ple_placement(std::string_view text) noexcept;
[[nodiscard]] std::optional<uint64_t> parse_bench_byte_size(std::string_view text) noexcept;
[[nodiscard]] std::optional<std::string> extract_meta_model_id(std::string_view meta_json);
[[nodiscard]] std::string_view gemm_ref_precision_name(GemmRefPrecision precision) noexcept;
[[nodiscard]] std::vector<GemmShape> extract_gemm_ref_shapes(const WarpTensorIndex& index);
[[nodiscard]] GemmRefMetrics compute_gemm_ref_metrics(GemmRefPrecision precision, uint64_t n,
                                                      uint64_t k, uint64_t m, double p50_ms,
                                                      const ProberRoofline& roofline) noexcept;
[[nodiscard]] std::vector<GemmShape> extract_int4_gemm_shapes(const WarpTensorIndex& index);
[[nodiscard]] std::optional<GemmShape> extract_lm_head_shape(const WarpTensorIndex& index);
[[nodiscard]] GemmRefMetrics compute_int4_gemm_metrics(uint64_t n, uint64_t k, uint64_t m,
                                                       bool w4a8_regime, double p50_ms,
                                                       const ProberRoofline& roofline) noexcept;
[[nodiscard]] std::vector<GemmShape> extract_nvfp4_gemm_shapes(const WarpTensorIndex& index);
[[nodiscard]] std::vector<GemmShape> extract_fp8_gemm_shapes(const WarpTensorIndex& index);
[[nodiscard]] std::optional<GemmShape> extract_readout_shape(const WarpTensorIndex& index);
[[nodiscard]] GemmRefMetrics compute_sm120a_nvfp4_metrics(uint64_t n, uint64_t k, uint64_t m,
                                                          bool w4a16_regime, double p50_ms,
                                                          const ProberRoofline& roofline) noexcept;
[[nodiscard]] GemmRefMetrics compute_sm120a_fp8_metrics(uint64_t n, uint64_t k, uint64_t m,
                                                        bool w8a16_regime, double p50_ms,
                                                        const ProberRoofline& roofline) noexcept;
[[nodiscard]] StringMap<double> load_gemm_ref_p50_map(const std::string& reference_path);
[[nodiscard]] double compute_decode_ceiling_tok_s(double gddr7_bw_gbs,
                                                  uint64_t bytes_per_token) noexcept;
[[nodiscard]] double compute_l2_decode_mbu_pct(double tok_s_total, double gddr7_bw_gbs,
                                               uint64_t active_weight_bytes,
                                               uint64_t active_kv_bytes_per_seq,
                                               int batch_size) noexcept;
[[nodiscard]] double compute_l2_classify_mbu_pct(double latency_p50_ms, double gddr7_bw_gbs,
                                                 uint64_t active_weight_bytes) noexcept;
[[nodiscard]] double compute_pplx_short_classify_sla_ms(uint32_t tier, double gddr7_bw_gbs,
                                                        bool is_m32) noexcept;
[[nodiscard]] bool is_embeddinggemma2_model_id(std::string_view model_id) noexcept;
[[nodiscard]] Result<std::vector<std::string>> parse_l1_embgemma2_case_filter(std::string_view csv);
[[nodiscard]] Result<std::vector<std::string>>
parse_l1_qwen4_prims_case_filter(std::string_view csv);
[[nodiscard]] Result<std::vector<std::string>> parse_l1_qwen_vit_case_filter(std::string_view csv);
[[nodiscard]] Result<std::vector<std::string>> parse_l1_dflash2_case_filter(std::string_view csv);
[[nodiscard]] Result<std::vector<std::string>>
parse_l2_case_filter(std::string_view csv, std::string_view model_id = "gemma4:12b-it-qat");

[[nodiscard]] std::string_view build_git_sha() noexcept;
[[nodiscard]] std::string_view build_type_name() noexcept;
[[nodiscard]] std::string_view detect_host_cpu_isa() noexcept;
[[nodiscard]] double rss_peak_mib() noexcept;

[[nodiscard]] std::vector<double> measure_gpu_ms(int warmup, int iters,
                                                 const std::function<void()>& launch_fn);
[[nodiscard]] BenchResult run_self_test(int warmup, int iters, int device_index = 0);
[[nodiscard]] BenchResult run_io_bench(const IoBenchOptions& options);
[[nodiscard]] BenchResult run_prober_bench(const ProberBenchOptions& options);
[[nodiscard]] BenchResult run_vmm_bench(const VmmBenchOptions& options);
[[nodiscard]] BenchResult run_attn_bench(const AttnBenchOptions& options);
[[nodiscard]] BenchResult run_gdn_bench(const GdnBenchOptions& options);
[[nodiscard]] BenchResult run_moe_gpu_bench(const MoeGpuBenchOptions& options);
[[nodiscard]] BenchResult run_moe_cpu_bench(const MoeCpuBenchOptions& options);
[[nodiscard]] BenchResult run_gemm_ref_bench(const GemmRefBenchOptions& options);
[[nodiscard]] BenchResult run_gemm_int4_bench(const GemmInt4BenchOptions& options);
[[nodiscard]] BenchResult run_gemm_sm120a_bench(const GemmSm120aBenchOptions& options);
[[nodiscard]] BenchResult run_vision_bench(const VisionBenchOptions& options);
[[nodiscard]] BenchResult run_unified_embedder_bench(const UnifiedEmbedderBenchOptions& options);
[[nodiscard]] BenchResult
run_embgemma2_encoders_bench(const Embgemma2EncodersBenchOptions& options);
[[nodiscard]] BenchResult run_qwen4_prims_bench(const Qwen4PrimsBenchOptions& options);
[[nodiscard]] BenchResult run_qwen_vit_bench(const QwenViTBenchOptions& options);
[[nodiscard]] BenchResult run_dflash2_bench(const Dflash2BenchOptions& options);
[[nodiscard]] BenchResult run_l2_bench(const BenchCliOptions& options);

} // namespace warp
