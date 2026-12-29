#include "warp/prober_core.hpp"

#include "warp/host_memory.hpp"
#include "warp/nvml.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

constexpr uint32_t kUnknownNvmlBrand = 0U;

constexpr uint64_t kTier20GiB = 20ULL * kGiB;
constexpr uint64_t kTier28GiB = 28ULL * kGiB;
constexpr uint64_t kTier40GiB = 40ULL * kGiB;
constexpr uint64_t kTier72GiB = 72ULL * kGiB;

constexpr uint64_t kCublasLtSingleBytes = 32ULL * kMiB;
constexpr uint64_t kCublasLtDualStandardBytes = 64ULL * kMiB;
constexpr uint64_t kCublasLtDualLargeBytes = 128ULL * kMiB;

constexpr uint64_t kGddr7BenchMinBytes = 128ULL * kMiB;
constexpr uint64_t kGddr7BenchMaxBytes = 512ULL * kMiB;

constexpr uint32_t kGreenCtxSmallSmThreshold = 64U;
constexpr uint32_t kGreenCtxLargeSmThreshold = 128U;
constexpr uint32_t kGreenCtxSmallP0Sms = 8U;
constexpr uint32_t kGreenCtxLargeP0Sms = 16U;
constexpr uint32_t kP2QuantumLowSmUs = 700U;
constexpr uint32_t kP2QuantumHighSmUs = 1200U;

// sm_120 hardware tensor-core rate ratios relative to INT8 (m16n8k32):
// FP8 block_scale matches INT8 (1.0x) and NVFP4 runs at 2.0x INT8.
constexpr double kSm120Fp8ToInt8Ratio = 1.0;
constexpr double kSm120Nvfp4ToInt8Ratio = 2.0;

[[nodiscard]] double burst_rate_tops(double ops, double elapsed_ns) noexcept {
    return (ops > 0.0 && elapsed_ns > 0.0) ? ((ops / elapsed_ns) * 1e-3) : 0.0;
}

[[nodiscard]] double bytes_to_mib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(kMiB);
}

[[nodiscard]] double bytes_to_gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(kGiB);
}

[[nodiscard]] std::string_view bounded_cstr(std::span<const char> buf) noexcept {
    const std::string_view full(buf.data(), buf.size());
    const size_t nul = full.find('\0');
    return (nul == std::string_view::npos) ? full : full.substr(0, nul);
}

[[nodiscard]] std::string format_bytes_or_unlimited(uint64_t bytes) {
    if (bytes == std::numeric_limits<uint64_t>::max()) {
        return "unlimited";
    }
    return std::format("{:.2f} GiB", bytes_to_gib(bytes));
}

[[nodiscard]] std::string format_worker_ids(std::span<const uint32_t> ids) {
    if (ids.empty()) {
        return "none";
    }
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(ids[i]);
    }
    return out;
}

[[nodiscard]] bool parse_cli_int32(std::string_view text, int32_t& out) noexcept {
    if (text.empty()) {
        return false;
    }
    int32_t value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = value;
    return true;
}

[[nodiscard]] bool is_vendor_prefix(std::string_view token) noexcept {
    return token == "nvidia" || token == "geforce" || token == "quadro" || token == "tesla";
}

[[nodiscard]] bool apply_bool_flag(std::string_view arg, ProbeCliOptions& options) noexcept {
    if (arg == "--skip-benchmarks") {
        options.skip_benchmarks = true;
        return true;
    }
    if (arg == "--json") {
        options.json = true;
        return true;
    }
    if (arg == "--check-sla") {
        options.check_sla = true;
        return true;
    }
    return false;
}

[[nodiscard]] bool parse_device_flag(std::span<const std::string_view> args, size_t& index,
                                     ProbeCliParseResult& result) {
    int32_t device = 0;
    if (index >= args.size() || !parse_cli_int32(args[index], device)) {
        result.error = "--device requires an integer value";
        return false;
    }
    if (device < 0) {
        result.error = "--device must be >= 0";
        return false;
    }
    result.options.device_index = device;
    ++index;
    return true;
}

[[nodiscard]] nlohmann::json make_roofline_json(const warp_prober_result_t& res) {
    const ProberRoofline roofline = prober_roofline_from_result(res);
    return {
        {"gddr7_bw_gbs", roofline.gddr7_bw_gbs},
        {"ddr_bw_gbs", roofline.ddr_bw_gbs},
        {"pcie_h2d_gbs", roofline.pcie_h2d_gbs},
        {"pcie_d2h_gbs", roofline.pcie_d2h_gbs},
        {"bf16_tflops", roofline.bf16_tflops},
        {"fp8_tflops", roofline.fp8_tflops},
        {"int8_tops", roofline.int8_tops},
        {"nvfp4_tflops", roofline.nvfp4_tflops},
        {"sm_clock_mhz", roofline.sm_clock_mhz},
        {"l2_cache_bytes", roofline.l2_cache_bytes},
        {"cpu_llc_bytes", roofline.cpu_llc_bytes},
        {"probe_duration_ms", roofline.probe_duration_ms},
    };
}

void append_gpu_json(nlohmann::json& root, const warp_prober_result_t& res) {
    root["device_index"] = res.device_index;
    root["gpu_name"] = std::string(bounded_cstr(res.gpu_name));
    root["gpu_slug"] = std::string(bounded_cstr(res.gpu_slug));
    root["pci_bus_id"] = std::string(bounded_cstr(res.pci_bus_id));
    root["cuda_version"] = std::string(bounded_cstr(res.cuda_version));
    root["driver_version"] = std::string(bounded_cstr(res.driver_version));
    root["compute_major"] = res.compute_major;
    root["compute_minor"] = res.compute_minor;
    root["sm_count"] = res.sm_count;
    root["is_geforce"] = res.is_geforce != 0U;
    root["is_desktop"] = res.is_desktop != 0U;
    root["nvml_available"] = res.nvml_available != 0U;
    root["gpu_numa_node"] = res.gpu_numa_node;
    root["sm_clock_rated_mhz"] = res.sm_clock_rated_mhz;
    root["sm_clock_mhz"] = res.sm_clock_mhz;
    root["nvml_max_sm_clock_mhz"] = res.nvml_max_sm_clock_mhz;
    root["nvml_active_sm_clock_mhz"] = res.nvml_active_sm_clock_mhz;
    root["pcie_curr_gen"] = res.pcie_curr_gen;
    root["pcie_curr_width"] = res.pcie_curr_width;
    root["pcie_max_gen"] = res.pcie_max_gen;
    root["pcie_max_width"] = res.pcie_max_width;
    root["l2_cache_bytes"] = res.l2_cache_bytes;
}

void append_budget_json(nlohmann::json& root, const warp_prober_result_t& res) {
    root["tier"] = warp_tier_name(static_cast<warp_gpu_tier_t>(res.tier));
    root["tier_default_profile"] =
        warp_profile_name(static_cast<warp_profile_t>(res.tier_default_profile));
    root["cpu_moe_capable"] = res.cpu_moe_capable != 0U;
    root["green_ctx_enabled"] = res.green_ctx_enabled != 0U;
    root["green_ctx_p0_sms"] = res.green_ctx_p0_sms;
    root["green_ctx_backfill_sms"] = res.green_ctx_backfill_sms;
    root["p2_quantum_us"] = res.p2_quantum_us;
    root["vram_total_bytes"] = res.vram_total_bytes;
    root["vram_free_bytes"] = res.vram_free_bytes;
    root["vram_usable_bytes"] = res.vram_usable_bytes;
    root["desktop_reserve_bytes"] = res.desktop_reserve_bytes;
    root["va_scratch_bytes"] = res.va_scratch_bytes;
    root["cuda_graphs_pool_bytes"] = res.cuda_graphs_pool_bytes;
    root["cublaslt_workspaces_bytes"] = res.cublaslt_workspaces_bytes;
    root["base_runtime_overhead_bytes"] = res.base_runtime_overhead_bytes;
    root["vram_budget_for_arenas_bytes"] = res.vram_budget_for_arenas_bytes;
}

void append_cpu_json(nlohmann::json& root, const warp_prober_result_t& res) {
    const size_t worker_count =
        std::min<size_t>(res.cpu_worker_count, static_cast<size_t>(WARP_PROBER_MAX_WORKERS));
    nlohmann::json worker_ids = nlohmann::json::array();
    for (size_t i = 0; i < worker_count; ++i) {
        worker_ids.push_back(res.worker_cpu_ids[i]);
    }
    root["cpu_model"] = std::string(bounded_cstr(res.cpu_model));
    root["numa_node_count"] = res.numa_node_count;
    root["cpu_isa"] = warp_cpu_isa_name(static_cast<warp_cpu_isa_t>(res.cpu_isa));
    root["cpu_physical_cores"] = res.cpu_physical_cores;
    root["cpu_p_cores"] = res.cpu_p_cores;
    root["cpu_e_cores"] = res.cpu_e_cores;
    root["cpu_worker_count"] = res.cpu_worker_count;
    root["cpu_is_hybrid"] = res.cpu_is_hybrid != 0U;
    root["worker_cpu_ids"] = std::move(worker_ids);
    root["cpu_llc_bytes"] = res.cpu_llc_bytes;
}

void append_host_memory_json(nlohmann::json& root, const warp_prober_result_t& res) {
    root["cma_nohugepage_required"] = res.cma_nohugepage_required != 0U;
    root["cgroup_limited"] = res.cgroup_limited != 0U;
    root["host_mem_total_bytes"] = res.host_mem_total_bytes;
    root["host_mem_available_bytes"] = res.host_mem_available_bytes;
    root["cma_total_bytes"] = res.cma_total_bytes;
    root["cma_free_bytes"] = res.cma_free_bytes;
    root["cgroup_limit_bytes"] = res.cgroup_limit_bytes;
    root["cgroup_current_bytes"] = res.cgroup_current_bytes;
    root["cgroup_inactive_file_bytes"] = res.cgroup_inactive_file_bytes;
    root["cgroup_available_bytes"] = res.cgroup_available_bytes;
    root["effective_host_total_bytes"] = res.effective_host_total_bytes;
    root["effective_host_avail_bytes"] = res.effective_host_avail_bytes;
    root["os_ram_reserve_bytes"] = res.os_ram_reserve_bytes;
    root["max_pinned_ram_budget_bytes"] = res.max_pinned_ram_budget_bytes;
    root["rlimit_memlock_bytes"] = res.rlimit_memlock_bytes;
    root["vm_lck_bytes"] = res.vm_lck_bytes;
    root["rlimit_memlock_remaining_bytes"] = res.rlimit_memlock_remaining_bytes;
    root["max_mlock_budget_bytes"] = res.max_mlock_budget_bytes;
}

void append_host_and_roofline_text(std::string& out, const warp_prober_result_t& res) {
    if (res.cgroup_limited != 0U) {
        out += std::format(
            "  cgroup v2: limited=yes (limit={:.2f} GiB, current={:.2f} GiB, "
            "inactive_file={:.2f} GiB, available={:.2f} GiB)\n",
            bytes_to_gib(res.cgroup_limit_bytes), bytes_to_gib(res.cgroup_current_bytes),
            bytes_to_gib(res.cgroup_inactive_file_bytes), bytes_to_gib(res.cgroup_available_bytes));
    } else {
        out += "  cgroup v2: limited=no\n";
    }

    out += std::format(
        "  Effective RAM: total={:.2f} GiB, available={:.2f} GiB, OS reserve={:.2f} GiB\n"
        "  Pinned RAM Budget: {:.2f} GiB\n"
        "  Memlock: RLIMIT_MEMLOCK={}, VmLck={:.2f} MiB, remaining={}, max mlock budget={:.2f} "
        "GiB\n"
        "\n"
        "Empirical Roofline ({}):\n"
        "  Bandwidth: GDDR7={:.1f} GB/s, DDR={:.1f} GB/s, PCIe H2D={:.1f} GB/s, PCIe D2H={:.1f} "
        "GB/s\n"
        "  sm_120 Tensor Cores: BF16={:.1f} TFLOPS, FP8={:.1f} TFLOPS, INT8={:.1f} TOPS, "
        "NVFP4={:.1f} TFLOPS\n",
        bytes_to_gib(res.effective_host_total_bytes), bytes_to_gib(res.effective_host_avail_bytes),
        bytes_to_gib(res.os_ram_reserve_bytes), bytes_to_gib(res.max_pinned_ram_budget_bytes),
        format_bytes_or_unlimited(res.rlimit_memlock_bytes), bytes_to_mib(res.vm_lck_bytes),
        format_bytes_or_unlimited(res.rlimit_memlock_remaining_bytes),
        bytes_to_gib(res.max_mlock_budget_bytes),
        (res.benchmarks_skipped != 0U) ? "benchmarks skipped" : "measured", res.gddr7_bw_gbs,
        res.ddr_bw_gbs, res.pcie_h2d_gbs, res.pcie_d2h_gbs, res.bf16_tflops, res.fp8_tflops,
        res.int8_tops, res.nvfp4_tflops);

    if (res.sm_count > 0U && res.sm_clock_mhz > 0U) {
        const double sm_clk_mhz_total =
            static_cast<double>(res.sm_count) * static_cast<double>(res.sm_clock_mhz);
        const double bf16_ops_per_sm_clk = (res.bf16_tflops * 1e6) / sm_clk_mhz_total;
        const double int8_ops_per_sm_clk = (res.int8_tops * 1e6) / sm_clk_mhz_total;
        out +=
            std::format("  Measured Tensor Rate: BF16={:.0f} ops/SM/clk, INT8={:.0f} ops/SM/clk\n",
                        bf16_ops_per_sm_clk, int8_ops_per_sm_clk);
    }

    out += std::format("  Probe Duration: {:.2f} ms (SLA < {:.1f} ms)\n", res.probe_duration_ms,
                       kProberSlaLimitMs);
}

} // namespace

bool classify_is_geforce(std::optional<uint32_t> nvml_brand, std::string_view gpu_name) noexcept {
    if (nvml_brand.has_value() && *nvml_brand != kUnknownNvmlBrand) {
        return *nvml_brand == kNvmlBrandGeForce;
    }
    return gpu_name.find("GeForce") != std::string_view::npos &&
           gpu_name.find("RTX PRO") == std::string_view::npos;
}

std::string normalize_gpu_slug(std::string_view gpu_name, double total_vram_mib) {
    if (!std::isfinite(total_vram_mib) || total_vram_mib > 1e15) {
        throw std::invalid_argument("normalize_gpu_slug requires finite total_vram_mib");
    }
    std::vector<std::string> tokens;
    std::string current;

    for (char ch : gpu_name) {
        const auto uch = static_cast<unsigned char>(ch);
        if (std::isalnum(uch) != 0) {
            current.push_back(static_cast<char>(std::tolower(uch)));
        } else if (!current.empty()) {
            tokens.push_back(std::move(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }

    size_t first = 0;
    while (first < tokens.size() && is_vendor_prefix(tokens[first])) {
        ++first;
    }

    std::string slug;
    for (size_t i = first; i < tokens.size(); ++i) {
        slug += tokens[i];
    }
    if (slug.empty()) {
        slug = "gpu";
    }

    // Physical GPU VRAM reported by CUDA/NVML is <= nominal GiB due to firmware/display carveouts.
    const auto vram_gib = static_cast<long long>(std::ceil(std::max(0.0, total_vram_mib) / 1024.0));
    slug.push_back('_');
    slug += std::to_string(vram_gib);
    slug.push_back('g');
    return slug;
}

TensorCoreCeilings tensor_ceilings_from_bursts(const TensorBurstSample& sample) noexcept {
    TensorCoreCeilings ceilings;
    ceilings.bf16_tflops = burst_rate_tops(sample.bf16_ops, sample.bf16_ns);
    ceilings.int8_tops = burst_rate_tops(sample.int8_ops, sample.int8_ns);
    ceilings.fp8_tflops = ceilings.int8_tops * kSm120Fp8ToInt8Ratio;
    ceilings.nvfp4_tflops = ceilings.int8_tops * kSm120Nvfp4ToInt8Ratio;
    return ceilings;
}

bool classify_is_desktop(std::optional<bool> nvml_display_active,
                         std::optional<uint32_t> nvml_graphics_procs, uint64_t vram_total_bytes,
                         uint64_t vram_free_bytes) noexcept {
    if (nvml_display_active.value_or(false) || nvml_graphics_procs.value_or(0U) > 0U) {
        return true;
    }
    return (vram_total_bytes > vram_free_bytes) &&
           ((vram_total_bytes - vram_free_bytes) > kDesktopVramFallbackBytes);
}

ProberRoofline prober_roofline_from_result(const warp_prober_result_t& res) noexcept {
    ProberRoofline roofline;
    roofline.gddr7_bw_gbs = res.gddr7_bw_gbs;
    roofline.ddr_bw_gbs = res.ddr_bw_gbs;
    roofline.pcie_h2d_gbs = res.pcie_h2d_gbs;
    roofline.pcie_d2h_gbs = res.pcie_d2h_gbs;
    roofline.bf16_tflops = res.bf16_tflops;
    roofline.fp8_tflops = res.fp8_tflops;
    roofline.int8_tops = res.int8_tops;
    roofline.nvfp4_tflops = res.nvfp4_tflops;
    roofline.sm_clock_mhz = res.sm_clock_mhz;
    roofline.l2_cache_bytes = res.l2_cache_bytes;
    roofline.cpu_llc_bytes = res.cpu_llc_bytes;
    roofline.probe_duration_ms = res.probe_duration_ms;
    return roofline;
}

warp_gpu_tier_t classify_gpu_tier(uint64_t vram_total_bytes) noexcept {
    if (vram_total_bytes < kTier20GiB) {
        return WARP_TIER_16G;
    }
    if (vram_total_bytes < kTier28GiB) {
        return WARP_TIER_24G;
    }
    if (vram_total_bytes < kTier40GiB) {
        return WARP_TIER_32G;
    }
    if (vram_total_bytes < kTier72GiB) {
        return WARP_TIER_48G;
    }
    return WARP_TIER_96G;
}

TierBudgetOutcome compute_tier_budget(const TierBudgetInput& input) noexcept {
    if (input.sm_count == 0U) {
        return {.budget = std::nullopt, .status = WARP_ERR_INVALID_ARG};
    }

    const uint64_t vram_usable_bytes =
        sat_sub_u64(input.vram_free_bytes, input.desktop_reserve_bytes);
    if (vram_usable_bytes < kMinUsableVramBytes) {
        return {.budget = std::nullopt, .status = WARP_ERR_UNSUPPORTED_GPU};
    }

    const warp_gpu_tier_t tier = classify_gpu_tier(input.vram_total_bytes);

    const uint64_t three_pct = (input.vram_total_bytes / 100ULL) * 3ULL +
                               ((input.vram_total_bytes % 100ULL) * 3ULL) / 100ULL;
    const uint64_t cuda_graphs_pool_bytes = align_up_u64(
        std::clamp(three_pct, kCudaGraphsMinBytes, kCudaGraphsMaxBytes), kHugePageAlign2M);

    uint64_t cublaslt_workspaces_bytes = kCublasLtSingleBytes;
    if (input.sm_count >= kGreenCtxSmallSmThreshold) {
        cublaslt_workspaces_bytes =
            (tier >= WARP_TIER_48G) ? kCublasLtDualLargeBytes : kCublasLtDualStandardBytes;
    }

    const uint64_t base_runtime_overhead_bytes =
        kVaScratchBytes + cuda_graphs_pool_bytes + cublaslt_workspaces_bytes;

    TierBudget budget;
    budget.tier = tier;
    const bool is_small_tier = (tier == WARP_TIER_16G || tier == WARP_TIER_24G);
    budget.tier_default_profile =
        is_small_tier ? WARP_PROFILE_HYBRID_ELASTIC : WARP_PROFILE_FULL_RESIDENT;
    budget.cpu_moe_capable = is_small_tier;
    budget.vram_usable_bytes = vram_usable_bytes;
    budget.va_scratch_bytes = kVaScratchBytes;
    budget.cuda_graphs_pool_bytes = cuda_graphs_pool_bytes;
    budget.cublaslt_workspaces_bytes = cublaslt_workspaces_bytes;
    budget.base_runtime_overhead_bytes = base_runtime_overhead_bytes;
    budget.vram_budget_for_arenas_bytes =
        sat_sub_u64(vram_usable_bytes, base_runtime_overhead_bytes);

    // Green Contexts remain disabled by default until empirically validated on real >= 64 SM
    // silicon (opt-in via WARP_ENGINE_FLAG_ENABLE_GREEN_CTX); retain SM partition & dual
    // cuBLASLt workspace sizing so opt-in runs have full reserved headroom.
    budget.green_ctx_enabled = false;
    if (input.sm_count < kGreenCtxSmallSmThreshold) {
        budget.green_ctx_p0_sms = 0U;
        budget.green_ctx_backfill_sms = input.sm_count;
        budget.p2_quantum_us = kP2QuantumLowSmUs;
    } else if (input.sm_count < kGreenCtxLargeSmThreshold) {
        budget.green_ctx_p0_sms = kGreenCtxSmallP0Sms;
        budget.green_ctx_backfill_sms = (input.sm_count - kGreenCtxSmallP0Sms) & ~1U;
        budget.p2_quantum_us = kP2QuantumHighSmUs;
    } else {
        budget.green_ctx_p0_sms = kGreenCtxLargeP0Sms;
        budget.green_ctx_backfill_sms = (input.sm_count - kGreenCtxLargeP0Sms) & ~1U;
        budget.p2_quantum_us = kP2QuantumHighSmUs;
    }

    return {.budget = budget, .status = WARP_OK};
}

uint64_t compute_gddr7_bench_buffer_bytes(uint64_t l2_cache_bytes,
                                          uint64_t vram_free_bytes) noexcept {
    const uint64_t cap =
        std::min(kGddr7BenchMaxBytes, align_down_u64(vram_free_bytes / 8ULL, kHugePageAlign2M));
    if (cap < kHugePageAlign2M) {
        return 0ULL;
    }
    const uint64_t lo = std::min(kGddr7BenchMinBytes, cap);
    const uint64_t target = (l2_cache_bytes >= (cap / 4ULL))
                                ? cap
                                : align_up_u64(l2_cache_bytes * 4ULL, kHugePageAlign2M);
    return std::clamp(target, lo, cap);
}

std::string_view warp_status_name(warp_status_t status) noexcept {
    switch (status) {
    case WARP_OK:
        return "WARP_OK";
    case WARP_ERR_INVALID_ARG:
        return "WARP_ERR_INVALID_ARG";
    case WARP_ERR_STRUCT_SIZE:
        return "WARP_ERR_STRUCT_SIZE";
    case WARP_ERR_CUDA:
        return "WARP_ERR_CUDA";
    case WARP_ERR_UNSUPPORTED_GPU:
        return "WARP_ERR_UNSUPPORTED_GPU";
    case WARP_ERR_OUT_OF_MEMORY:
        return "WARP_ERR_OUT_OF_MEMORY";
    case WARP_REFUSED_CAPACITY:
        return "WARP_REFUSED_CAPACITY";
    case WARP_ERR_INTERNAL:
        return "WARP_ERR_INTERNAL";
    case WARP_ERR_NOT_FOUND:
        return "WARP_ERR_NOT_FOUND";
    case WARP_ERR_UNSUPPORTED:
        return "WARP_ERR_UNSUPPORTED";
    case WARP_ERR_CANCELLED:
        return "WARP_ERR_CANCELLED";
    case WARP_ERR_GRAMMAR:
        return "WARP_ERR_GRAMMAR";
    case WARP_ERR_BUSY:
        return "WARP_ERR_BUSY";
    case WARP_ERR_IO:
        return "WARP_ERR_IO";
    case WARP_ERR_FORMAT:
        return "WARP_ERR_FORMAT";
    case WARP_ERR_INVALID_HANDLE:
        return "WARP_ERR_INVALID_HANDLE";
    }
    return "WARP_ERR_UNKNOWN";
}

std::string_view warp_tier_name(warp_gpu_tier_t tier) noexcept {
    switch (tier) {
    case WARP_TIER_UNKNOWN:
        return "UNKNOWN";
    case WARP_TIER_16G:
        return "16G";
    case WARP_TIER_24G:
        return "24G";
    case WARP_TIER_32G:
        return "32G";
    case WARP_TIER_48G:
        return "48G";
    case WARP_TIER_96G:
        return "96G";
    }
    return "UNKNOWN";
}

std::string_view warp_profile_name(warp_profile_t profile) noexcept {
    switch (profile) {
    case WARP_PROFILE_HYBRID_ELASTIC:
        return "HYBRID_ELASTIC";
    case WARP_PROFILE_FULL_RESIDENT:
        return "FULL_RESIDENT";
    }
    return "UNKNOWN";
}

std::string_view warp_cpu_isa_name(warp_cpu_isa_t isa) noexcept {
    switch (isa) {
    case WARP_CPU_ISA_SSE2:
        return "SSE2";
    case WARP_CPU_ISA_AVX2:
        return "AVX2";
    case WARP_CPU_ISA_AVX2_VNNI:
        return "AVX2+VNNI";
    }
    return "UNKNOWN";
}

std::string_view probe_cli_usage() noexcept {
    return "Usage:\n"
           "  warp-probe [--device <id>] [--skip-benchmarks] [--json] [--check-sla] [--help]\n"
           "\n"
           "Options:\n"
           "  --device <id>      CUDA device index to probe (default: 0)\n"
           "  --skip-benchmarks  Skip GDDR7/DDR/PCIe microbenchmarks (metadata-only fast path)\n"
           "  --json             Emit structured JSON output instead of human-readable text\n"
           "  --check-sla        Exit non-zero if probe_duration_ms >= 150.0 ms\n"
           "  --help, -h         Show this help message\n";
}

ProbeCliParseResult parse_probe_cli_args(std::span<const std::string_view> args) {
    ProbeCliParseResult result;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (apply_bool_flag(arg, result.options)) {
            continue;
        }
        if (arg == "--device") {
            if (!parse_device_flag(args, index, result)) {
                return result;
            }
            continue;
        }
        result.error = std::format("unknown argument '{}'", arg);
        result.show_usage = true;
        return result;
    }
    return result;
}

std::string format_probe_result_text(const warp_prober_result_t& res) {
    const size_t worker_count =
        std::min<size_t>(res.cpu_worker_count, static_cast<size_t>(WARP_PROBER_MAX_WORKERS));
    const std::span<const uint32_t> workers(res.worker_cpu_ids, worker_count);

    std::string out;
    out += std::format(
        "GPU [{}]: {} ({}) [pci={}, cc=sm_{}{}, SMs={}, {}, {}, NVML={}]\n"
        "  Versions: CUDA {}, Driver {}\n"
        "  Clocks: SM sustained={} MHz, rated={} MHz (NVML max={} MHz, active={} MHz), L2={:.1f} "
        "MiB\n"
        "  PCIe: Gen{} x{} (max Gen{} x{}), GPU NUMA node={}\n"
        "\n"
        "VRAM & Tier Budget:\n"
        "  Tier: {}, Default Profile: {}, CPU MoE Capable: {}\n"
        "  VRAM: total={:.2f} GiB, free={:.2f} GiB, desktop_reserve={:.2f} GiB, usable={:.2f} GiB\n"
        "  Base Runtime Overhead: {:.0f} MiB ({:.3f} GiB) [VA_Scratch={:.0f} MiB, "
        "CUDA Graphs={:.0f} MiB, cuBLASLt={:.0f} MiB]\n"
        "  VRAM Budget for Arenas: {:.2f} GiB\n"
        "  Green Contexts: enabled={}, P0 SMs={}, Backfill SMs={}, P2 Quantum={} us\n"
        "\n"
        "CPU Topology & ISA:\n"
        "  Model: {}\n"
        "  ISA: {}, Topology: {} ({} physical cores: {}P + {}E)\n"
        "  Workers: {} [{}]\n"
        "  CPU LLC: {:.1f} MiB, NUMA Nodes: {}\n"
        "\n"
        "Host Memory Hygiene:\n"
        "  Host RAM: total={:.2f} GiB, available={:.2f} GiB\n"
        "  CMA: total={:.2f} GiB, free={:.2f} GiB, MADV_NOHUGEPAGE={}\n",
        res.device_index, bounded_cstr(res.gpu_name), bounded_cstr(res.gpu_slug),
        bounded_cstr(res.pci_bus_id), res.compute_major, res.compute_minor, res.sm_count,
        (res.is_geforce != 0U) ? "GeForce" : "RTX PRO",
        (res.is_desktop != 0U) ? "Desktop" : "Headless", (res.nvml_available != 0U) ? "yes" : "no",
        bounded_cstr(res.cuda_version), bounded_cstr(res.driver_version), res.sm_clock_mhz,
        res.sm_clock_rated_mhz, res.nvml_max_sm_clock_mhz, res.nvml_active_sm_clock_mhz,
        bytes_to_mib(res.l2_cache_bytes), res.pcie_curr_gen, res.pcie_curr_width, res.pcie_max_gen,
        res.pcie_max_width, res.gpu_numa_node,
        warp_tier_name(static_cast<warp_gpu_tier_t>(res.tier)),
        warp_profile_name(static_cast<warp_profile_t>(res.tier_default_profile)),
        (res.cpu_moe_capable != 0U) ? "yes" : "no", bytes_to_gib(res.vram_total_bytes),
        bytes_to_gib(res.vram_free_bytes), bytes_to_gib(res.desktop_reserve_bytes),
        bytes_to_gib(res.vram_usable_bytes), bytes_to_mib(res.base_runtime_overhead_bytes),
        bytes_to_gib(res.base_runtime_overhead_bytes), bytes_to_mib(res.va_scratch_bytes),
        bytes_to_mib(res.cuda_graphs_pool_bytes), bytes_to_mib(res.cublaslt_workspaces_bytes),
        bytes_to_gib(res.vram_budget_for_arenas_bytes),
        (res.green_ctx_enabled != 0U) ? "yes" : "no", res.green_ctx_p0_sms,
        res.green_ctx_backfill_sms, res.p2_quantum_us, bounded_cstr(res.cpu_model),
        warp_cpu_isa_name(static_cast<warp_cpu_isa_t>(res.cpu_isa)),
        (res.cpu_is_hybrid != 0U) ? "Hybrid" : "Homogeneous", res.cpu_physical_cores,
        res.cpu_p_cores, res.cpu_e_cores, res.cpu_worker_count, format_worker_ids(workers),
        bytes_to_mib(res.cpu_llc_bytes), res.numa_node_count,
        bytes_to_gib(res.host_mem_total_bytes), bytes_to_gib(res.host_mem_available_bytes),
        bytes_to_gib(res.cma_total_bytes), bytes_to_gib(res.cma_free_bytes),
        (res.cma_nohugepage_required != 0U) ? "required" : "not required");

    append_host_and_roofline_text(out, res);
    return out;
}

std::string probe_result_to_json(const warp_prober_result_t& res) {
    nlohmann::json root = nlohmann::json::object();
    append_gpu_json(root, res);
    append_budget_json(root, res);
    append_cpu_json(root, res);
    append_host_memory_json(root, res);
    root["benchmarks_skipped"] = res.benchmarks_skipped != 0U;
    root["probe_duration_ms"] = res.probe_duration_ms;
    root["prober_roofline"] = make_roofline_json(res);
    return root.dump(2);
}

int run_probe_cli(std::span<const std::string_view> args, const ProbeRunFn& run_fn,
                  std::ostream& out, std::ostream& err) {
    const ProbeCliParseResult parsed = parse_probe_cli_args(args);
    if (!parsed.ok()) {
        err << "error: " << parsed.error << '\n';
        if (parsed.show_usage) {
            err << probe_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        out << probe_cli_usage();
        return 0;
    }
    if (!run_fn) {
        err << "error: prober runner callback is null\n";
        return 1;
    }

    warp_prober_options_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(opts));
    opts.device_index = parsed.options.device_index;
    opts.flags =
        parsed.options.skip_benchmarks ? WARP_PROBER_FLAG_SKIP_BENCHMARKS : WARP_PROBER_FLAG_NONE;

    warp_prober_result_t result{};
    result.struct_size = static_cast<uint32_t>(sizeof(result));

    if (const warp_status_t status = run_fn(&opts, &result); status != WARP_OK) {
        err << "error: warp_prober_run failed with " << warp_status_name(status) << " ("
            << static_cast<int>(status) << ")\n";
        return 1;
    }

    if (parsed.options.json) {
        out << probe_result_to_json(result) << '\n';
    } else {
        out << format_probe_result_text(result);
    }

    if (parsed.options.check_sla && result.probe_duration_ms >= kProberSlaLimitMs) {
        err << "error: probe duration " << result.probe_duration_ms << " ms exceeded SLA limit "
            << kProberSlaLimitMs << " ms\n";
        return 1;
    }
    return 0;
}

} // namespace warp
