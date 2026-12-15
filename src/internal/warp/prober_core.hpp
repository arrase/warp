#pragma once

#include "warp.h"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace warp {

inline constexpr uint64_t kDesktopVramFallbackBytes =
    (11ULL * 1024ULL * 1024ULL * 1024ULL) / 10ULL; // 1.1 GiB (1,181,116,006 B)
inline constexpr uint64_t kMinUsableVramBytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kVaScratchBytes = 224ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kCudaGraphsMinBytes = 320ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kCudaGraphsMaxBytes = 1024ULL * 1024ULL * 1024ULL;
inline constexpr double kProberSlaLimitMs = 150.0;

struct ProberRoofline {
    double gddr7_bw_gbs = 0.0;
    double ddr_bw_gbs = 0.0;
    double pcie_h2d_gbs = 0.0;
    double pcie_d2h_gbs = 0.0;
    double bf16_tflops = 0.0;
    double fp8_tflops = 0.0;
    double int8_tops = 0.0;
    double nvfp4_tflops = 0.0;
    uint32_t sm_clock_mhz = 0;
    uint64_t l2_cache_bytes = 0;
    uint64_t cpu_llc_bytes = 0;
    double probe_duration_ms = 0.0;
};

struct TensorCoreCeilings {
    double bf16_tflops = 0.0;
    double fp8_tflops = 0.0;
    double int8_tops = 0.0;
    double nvfp4_tflops = 0.0;
};

struct TensorBurstSample {
    double int8_ops = 0.0;
    double bf16_ops = 0.0;
    double int8_ns = 0.0;
    double bf16_ns = 0.0;
};

struct TierBudgetInput {
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    uint64_t desktop_reserve_bytes = 0;
    uint32_t sm_count = 0;
};

struct TierBudget {
    warp_gpu_tier_t tier = WARP_TIER_UNKNOWN;
    warp_profile_t tier_default_profile = WARP_PROFILE_HYBRID_ELASTIC;
    bool cpu_moe_capable = false;
    uint64_t vram_usable_bytes = 0;
    uint64_t va_scratch_bytes = 0;
    uint64_t cuda_graphs_pool_bytes = 0;
    uint64_t cublaslt_workspaces_bytes = 0;
    uint64_t base_runtime_overhead_bytes = 0;
    uint64_t vram_budget_for_arenas_bytes = 0;
    bool green_ctx_enabled = false;
    uint32_t green_ctx_p0_sms = 0;
    uint32_t green_ctx_backfill_sms = 0;
    uint32_t p2_quantum_us = 700;
};

struct TierBudgetOutcome {
    std::optional<TierBudget> budget;
    warp_status_t status = WARP_OK;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK && budget.has_value(); }
};

struct ProbeCliOptions {
    int32_t device_index = 0;
    bool skip_benchmarks = false;
    bool json = false;
    bool check_sla = false;
    bool show_help = false;
};

struct ProbeCliParseResult {
    ProbeCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] bool classify_is_geforce(std::optional<uint32_t> nvml_brand,
                                       std::string_view gpu_name) noexcept;
[[nodiscard]] std::string normalize_gpu_slug(std::string_view gpu_name, double total_vram_mib);
[[nodiscard]] TensorCoreCeilings
tensor_ceilings_from_bursts(const TensorBurstSample& sample) noexcept;
[[nodiscard]] bool classify_is_desktop(std::optional<bool> nvml_display_active,
                                       std::optional<uint32_t> nvml_graphics_procs,
                                       uint64_t vram_total_bytes,
                                       uint64_t vram_free_bytes) noexcept;
[[nodiscard]] ProberRoofline prober_roofline_from_result(const warp_prober_result_t& res) noexcept;

[[nodiscard]] warp_gpu_tier_t classify_gpu_tier(uint64_t vram_total_bytes) noexcept;
[[nodiscard]] TierBudgetOutcome compute_tier_budget(const TierBudgetInput& input) noexcept;
[[nodiscard]] uint64_t compute_gddr7_bench_buffer_bytes(uint64_t l2_cache_bytes,
                                                        uint64_t vram_free_bytes) noexcept;

[[nodiscard]] std::string_view warp_status_name(warp_status_t status) noexcept;
[[nodiscard]] std::string_view warp_tier_name(warp_gpu_tier_t tier) noexcept;
[[nodiscard]] std::string_view warp_profile_name(warp_profile_t profile) noexcept;
[[nodiscard]] std::string_view warp_cpu_isa_name(warp_cpu_isa_t isa) noexcept;

using ProbeRunFn =
    std::function<warp_status_t(const warp_prober_options_t*, warp_prober_result_t*)>;

[[nodiscard]] ProbeCliParseResult parse_probe_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view probe_cli_usage() noexcept;
[[nodiscard]] std::string format_probe_result_text(const warp_prober_result_t& res);
[[nodiscard]] std::string probe_result_to_json(const warp_prober_result_t& res);
[[nodiscard]] int run_probe_cli(std::span<const std::string_view> args, const ProbeRunFn& run_fn,
                                std::ostream& out, std::ostream& err);

} // namespace warp
