#pragma once

#include "warpinfer.h"
#include "warpinfer/bench.hpp"
#include "warpinfer/nvml.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace warpinfer::bench_detail {

inline constexpr double kBytesPerMib = 1024.0 * 1024.0;

inline void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

struct ScopedCudaEvent {
    cudaEvent_t event = nullptr;

    ScopedCudaEvent() { cuda_check(cudaEventCreate(&event), "cudaEventCreate"); }

    ~ScopedCudaEvent() {
        if (event != nullptr) {
            (void)cudaEventDestroy(event);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct GpuBenchContext {
    wi_prober_result_t probe_res{};
    size_t free_before = 0;
    size_t total_bytes = 0;
    const NvmlSession& nvml = NvmlSession::shared();
    NvmlDevice* nvml_device = nullptr;

    explicit GpuBenchContext(int device_index = 0) {
        // Run hardware prober before snapshotting baseline free VRAM so its temporary staging
        // buffers are freed before free_before is captured.
        const wi_prober_options_t probe_opts{
            static_cast<uint32_t>(sizeof(wi_prober_options_t)),
            static_cast<int32_t>(device_index),
            0ULL,
            WI_PROBER_FLAG_NONE,
            0U,
        };
        probe_res.struct_size = static_cast<uint32_t>(sizeof(wi_prober_result_t));
        const wi_status_t probe_status = wi_prober_run(&probe_opts, &probe_res);
        if (probe_status != WI_OK) {
            throw std::runtime_error(std::string("wi_prober_run failed: ") +
                                     std::string(wi_status_name(probe_status)));
        }

        cuda_check(cudaSetDevice(device_index), "cudaSetDevice");
        cuda_check(cudaMemGetInfo(&free_before, &total_bytes), "cudaMemGetInfo");
        nvml_device = nvml.device_by_pci_bus_id(probe_res.pci_bus_id);
    }

    [[nodiscard]] BenchResult make_result() const {
        BenchResult result;
        result.schema_version = kBenchSchemaVersion;
        result.git_sha = std::string(build_git_sha());
        result.build_type = std::string(build_type_name());
        result.cuda_version = probe_res.cuda_version;
        result.driver_version = probe_res.driver_version;
        result.gpu_name = probe_res.gpu_name;
        result.gpu_slug = probe_res.gpu_slug;
        result.sm_count = static_cast<int>(probe_res.sm_count);
        result.vram_usable_mib = static_cast<double>(free_before) / kBytesPerMib;
        result.cpu_model = probe_res.cpu_model;
        result.cpu_isa = std::string(wi_cpu_isa_name(static_cast<wi_cpu_isa_t>(probe_res.cpu_isa)));
        result.prober_roofline = prober_roofline_from_result(probe_res);
        return result;
    }
};

inline double compute_vram_peak_mib(size_t free_baseline, size_t min_free_observed,
                                    const std::optional<double>& vram_nvml_before,
                                    const std::optional<double>& vram_nvml_after) noexcept {
    if (vram_nvml_before.has_value() || vram_nvml_after.has_value()) {
        return std::max(vram_nvml_before.value_or(0.0), vram_nvml_after.value_or(0.0));
    }
    const size_t delta_bytes =
        (free_baseline > min_free_observed) ? (free_baseline - min_free_observed) : 0;
    return static_cast<double>(delta_bytes) / kBytesPerMib;
}

inline void finalize_result_telemetry(BenchResult& result) noexcept {
    uint64_t combined_reasons = result.clocks_event_reasons;
    for (const BenchCase& bench_case : result.cases) {
        if (bench_case.telemetry.has_value()) {
            combined_reasons |= bench_case.telemetry->clocks_event_reasons;
        }
    }
    result.clocks_event_reasons = combined_reasons;
    result.throttled = result.throttled || is_throttled(combined_reasons);
}

struct CaseTelemetry {
    double vram_peak_mib = 0.0;
    double rss_peak_mib = 0.0;
    std::optional<NvmlTelemetry> telemetry;
};

struct BenchSampleWindow {
    const GpuBenchContext& ctx;
    std::optional<NvmlSample> nvml_before;
    std::optional<double> max_vram_nvml_;
    size_t min_free_observed_ = 0;

    explicit BenchSampleWindow(const GpuBenchContext& bench_ctx)
        : ctx(bench_ctx), nvml_before(ctx.nvml.sample_device(ctx.nvml_device)),
          max_vram_nvml_(ctx.nvml.current_process_vram_mib(ctx.nvml_device)) {
        size_t total_dummy = 0;
        cuda_check(cudaMemGetInfo(&min_free_observed_, &total_dummy), "cudaMemGetInfo");
    }

    BenchSampleWindow(const BenchSampleWindow&) = delete;
    BenchSampleWindow& operator=(const BenchSampleWindow&) = delete;

    void sample_peak() {
        size_t free_now = 0;
        size_t total_dummy = 0;
        cuda_check(cudaMemGetInfo(&free_now, &total_dummy), "cudaMemGetInfo");
        min_free_observed_ = std::min(min_free_observed_, free_now);

        if (const auto nvml_now = ctx.nvml.current_process_vram_mib(ctx.nvml_device);
            nvml_now.has_value()) {
            max_vram_nvml_ =
                max_vram_nvml_.has_value() ? std::max(*max_vram_nvml_, *nvml_now) : *nvml_now;
        }
    }

    [[nodiscard]] CaseTelemetry finish() const {
        const auto nvml_after = ctx.nvml.sample_device(ctx.nvml_device);
        const auto vram_nvml_after = ctx.nvml.current_process_vram_mib(ctx.nvml_device);
        size_t free_after_case = 0;
        size_t total_dummy = 0;
        cuda_check(cudaMemGetInfo(&free_after_case, &total_dummy), "cudaMemGetInfo");

        CaseTelemetry out;
        out.vram_peak_mib =
            compute_vram_peak_mib(ctx.free_before, std::min(min_free_observed_, free_after_case),
                                  max_vram_nvml_, vram_nvml_after);
        out.rss_peak_mib = rss_peak_mib();
        if (nvml_before.has_value() && nvml_after.has_value()) {
            out.telemetry = make_telemetry(*nvml_before, *nvml_after);
        }
        return out;
    }
};

} // namespace warpinfer::bench_detail
