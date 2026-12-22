#pragma once

#include "bench.hpp"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/nvml.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::bench_detail {

inline constexpr double kBytesPerMib = 1024.0 * 1024.0;

inline void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

inline void warp_check(warp_status_t status, const char* context) {
    if (status != WARP_OK) {
        throw std::runtime_error(std::string(context) + ": " +
                                 std::string(warp_status_name(status)));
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

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;
};

struct ScopedDeviceMem {
    void* ptr = nullptr;
    size_t bytes = 0U;

    ScopedDeviceMem() = default;

    explicit ScopedDeviceMem(size_t alloc_bytes) : bytes(alloc_bytes) {
        if (bytes > 0U) {
            cuda_check(cudaMalloc(&ptr, bytes), "cudaMalloc");
        }
    }

    ~ScopedDeviceMem() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    ScopedDeviceMem(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem& operator=(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem(ScopedDeviceMem&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr;
        other.bytes = 0U;
    }
    ScopedDeviceMem& operator=(ScopedDeviceMem&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) {
                (void)cudaFree(ptr);
            }
            ptr = other.ptr;
            bytes = other.bytes;
            other.ptr = nullptr;
            other.bytes = 0U;
        }
        return *this;
    }
};

struct ScopedCudaGraph {
    cudaGraph_t graph = nullptr;

    ScopedCudaGraph() = default;
    ~ScopedCudaGraph() {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }

    ScopedCudaGraph(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph& operator=(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph(ScopedCudaGraph&&) = delete;
    ScopedCudaGraph& operator=(ScopedCudaGraph&&) = delete;
};

struct ScopedCudaGraphExec {
    cudaGraphExec_t exec = nullptr;

    ScopedCudaGraphExec() = default;
    ~ScopedCudaGraphExec() {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
    }

    ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec(ScopedCudaGraphExec&&) = delete;
    ScopedCudaGraphExec& operator=(ScopedCudaGraphExec&&) = delete;
};

struct ScopedStreamCapture {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit ScopedStreamCapture(cudaStream_t s) : stream(s) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "cudaStreamBeginCapture");
        active = true;
    }
    ~ScopedStreamCapture() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(stream, &abandoned) == cudaSuccess && abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
    }
    ScopedStreamCapture(const ScopedStreamCapture&) = delete;
    ScopedStreamCapture& operator=(const ScopedStreamCapture&) = delete;
    ScopedStreamCapture(ScopedStreamCapture&&) = delete;
    ScopedStreamCapture& operator=(ScopedStreamCapture&&) = delete;

    void end(cudaGraph_t* graph_out) {
        active = false;
        cuda_check(cudaStreamEndCapture(stream, graph_out), "cudaStreamEndCapture");
    }
};

// Pins the current thread to a single P-core for microsecond CPU/ioctl benchmarks so hybrid P/E
// migration and idle frequency scaling do not skew latency measurements.
class ScopedCpuPin {
  public:
    explicit ScopedCpuPin(const warp_prober_result_t& probe) noexcept {
        // worker_cpu_ids[0] is only a P-core when >=2 P-cores exist (1 reserved + >=1 worker)
        // or in a homogeneous 1-P-core-only cpuset; 1 P-core + >=1 E-core puts an E-core first.
        const bool first_worker_is_p_core =
            (probe.cpu_p_cores >= 2U) || (probe.cpu_p_cores == 1U && probe.cpu_e_cores == 0U);
        if (!first_worker_is_p_core || probe.cpu_worker_count == 0U) {
            return;
        }
        const uint32_t cpu_id = probe.worker_cpu_ids[0];
        if (cpu_id >= static_cast<uint32_t>(CPU_SETSIZE)) {
            return;
        }
        CPU_ZERO(&saved_);
        if (::pthread_getaffinity_np(::pthread_self(), sizeof(saved_), &saved_) != 0) {
            return;
        }
        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(cpu_id, &target);
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(target), &target) == 0) {
            restored_ = true;
        }
    }

    ~ScopedCpuPin() noexcept {
        if (restored_) {
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(saved_), &saved_);
        }
    }

    ScopedCpuPin(const ScopedCpuPin&) = delete;
    ScopedCpuPin& operator=(const ScopedCpuPin&) = delete;
    ScopedCpuPin(ScopedCpuPin&&) = delete;
    ScopedCpuPin& operator=(ScopedCpuPin&&) = delete;

  private:
    cpu_set_t saved_{};
    bool restored_ = false;
};

struct GpuBenchContext {
    warp_prober_result_t probe_res{};
    size_t free_before = 0;
    size_t total_bytes = 0;
    const NvmlSession& nvml = NvmlSession::shared();
    NvmlDevice* nvml_device = nullptr;

    explicit GpuBenchContext(int device_index = 0) {
        // Run hardware prober before snapshotting baseline free VRAM so its temporary staging
        // buffers are freed before free_before is captured.
        const warp_prober_options_t probe_opts{
            static_cast<uint32_t>(sizeof(warp_prober_options_t)),
            static_cast<int32_t>(device_index),
            0ULL,
            WARP_PROBER_FLAG_NONE,
            0U,
        };
        probe_res.struct_size = static_cast<uint32_t>(sizeof(warp_prober_result_t));
        const warp_status_t probe_status = warp_prober_run(&probe_opts, &probe_res);
        if (probe_status != WARP_OK) {
            throw std::runtime_error(std::string("warp_prober_run failed: ") +
                                     std::string(warp_status_name(probe_status)));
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
        result.cpu_isa =
            std::string(warp_cpu_isa_name(static_cast<warp_cpu_isa_t>(probe_res.cpu_isa)));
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

void fill_bf16_device(__nv_bfloat16* dst, size_t count, float low, float span, uint32_t seed,
                      cudaStream_t stream);
void fill_f32_device(float* dst, size_t count, float low, float span, uint32_t seed,
                     cudaStream_t stream);

struct L1TimingEnv {
    const GpuBenchContext& ctx;
    L2Flush& l2_flush;
    cudaStream_t stream = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    int warmup = 10;
    int iters = 50;
};

inline std::optional<double> compute_bw_mbu_pct(uint64_t bytes, double p50_ms,
                                                const ProberRoofline& roofline) noexcept {
    if (p50_ms <= 0.0 || roofline.gddr7_bw_gbs <= 0.0) {
        return std::nullopt;
    }
    return ((static_cast<double>(bytes) / (p50_ms * 1e6)) / roofline.gddr7_bw_gbs) * 100.0;
}

inline BenchCase make_l1_bench_case(std::string_view suite, std::string id, std::string metric,
                                    std::string unit, std::string direction,
                                    const BenchStats& stats, const CaseTelemetry& telemetry,
                                    std::optional<double> mbu_pct = std::nullopt,
                                    std::optional<double> mfu_pct = std::nullopt) {
    BenchCase bench_case;
    bench_case.id = std::move(id);
    bench_case.level = "L1";
    bench_case.suite = std::string(suite);
    bench_case.metric = std::move(metric);
    bench_case.unit = std::move(unit);
    bench_case.direction = std::move(direction);
    bench_case.stats = stats;
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = 0.0;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.mbu_pct = mbu_pct;
    bench_case.mfu_pct = mfu_pct;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

inline BenchCase make_ref_speedup_case(std::string_view suite, std::string id, std::string metric,
                                       double ref_p50_ms, const std::vector<double>& sample_ms,
                                       const CaseTelemetry& telemetry) {
    std::vector<double> ratios;
    ratios.reserve(sample_ms.size());
    for (const double ms : sample_ms) {
        if (ms <= 0.0) {
            throw std::runtime_error("non-positive sample latency while computing speedup for " +
                                     id);
        }
        ratios.push_back(ref_p50_ms / ms);
    }
    return make_l1_bench_case(suite, std::move(id), std::move(metric), "x", "higher_is_better",
                              compute_stats(ratios), telemetry);
}

inline BenchCase make_paired_speedup_case(std::string_view suite, std::string id,
                                          std::string metric,
                                          const std::vector<double>& baseline_ms,
                                          const std::vector<double>& candidate_ms,
                                          const CaseTelemetry& telemetry) {
    std::vector<double> ratios;
    ratios.reserve(baseline_ms.size());
    for (size_t i = 0U; i < baseline_ms.size(); ++i) {
        if (candidate_ms[i] <= 0.0) {
            throw std::runtime_error("non-positive candidate latency for " + id);
        }
        ratios.push_back(baseline_ms[i] / candidate_ms[i]);
    }
    return make_l1_bench_case(suite, std::move(id), std::move(metric), "x", "higher_is_better",
                              compute_stats(ratios), telemetry);
}

template <typename Fn>
inline double time_single_launch_ms(const L1TimingEnv& env, bool flush_l2, Fn&& fn) {
    if (flush_l2) {
        cuda_check(env.l2_flush.flush(env.stream), "L2Flush::flush");
    }
    cuda_check(cudaEventRecord(env.start_event, env.stream), "cudaEventRecord(start)");
    fn();
    cuda_check(cudaEventRecord(env.stop_event, env.stream), "cudaEventRecord(stop)");
    cuda_check(cudaEventSynchronize(env.stop_event), "cudaEventSynchronize");
    float elapsed_ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&elapsed_ms, env.start_event, env.stop_event),
               "cudaEventElapsedTime");
    return static_cast<double>(elapsed_ms);
}

template <typename Fn>
inline std::vector<double> measure_timed_case(const L1TimingEnv& env, bool flush_l2, Fn&& fn,
                                              CaseTelemetry& telemetry_out) {
    BenchSampleWindow window(env.ctx);
    for (int i = 0; i < env.warmup; ++i) {
        fn();
    }
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(warmup)");

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(env.iters));
    for (int i = 0; i < env.iters; ++i) {
        samples.push_back(time_single_launch_ms(env, flush_l2, fn));
        if (i == 0 || (i + 1) == env.iters) {
            window.sample_peak();
        }
    }
    telemetry_out = window.finish();
    return samples;
}

template <typename BaselineFn, typename CandidateFn>
inline void
measure_interleaved_ab(const L1TimingEnv& env, bool flush_l2, BaselineFn&& baseline_fn,
                       CandidateFn&& candidate_fn, std::vector<double>& baseline_samples,
                       std::vector<double>& candidate_samples, CaseTelemetry& telemetry_out) {
    BenchSampleWindow window(env.ctx);
    for (int i = 0; i < env.warmup; ++i) {
        baseline_fn();
        candidate_fn();
    }
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(warmup)");

    baseline_samples.clear();
    candidate_samples.clear();
    baseline_samples.reserve(static_cast<size_t>(env.iters));
    candidate_samples.reserve(static_cast<size_t>(env.iters));

    for (int i = 0; i < env.iters; ++i) {
        if ((i % 2) == 0) {
            baseline_samples.push_back(time_single_launch_ms(env, flush_l2, baseline_fn));
            candidate_samples.push_back(time_single_launch_ms(env, flush_l2, candidate_fn));
        } else {
            candidate_samples.push_back(time_single_launch_ms(env, flush_l2, candidate_fn));
            baseline_samples.push_back(time_single_launch_ms(env, flush_l2, baseline_fn));
        }
        if (i == 0 || (i + 1) == env.iters) {
            window.sample_peak();
        }
    }
    telemetry_out = window.finish();
}

template <typename RecordFn>
inline void capture_pdl_graph(cudaStream_t stream, bool enable_pdl, RecordFn&& record_fn,
                              ScopedCudaGraphExec& exec_out) {
    ScopedCudaGraph graph;
    ScopedStreamCapture capture(stream);
    if (enable_pdl) {
        const PdlScope pdl_scope;
        record_fn();
    } else {
        record_fn();
    }
    capture.end(&graph.graph);
    cuda_check(cudaGraphInstantiate(&exec_out.exec, graph.graph, 0ULL), "cudaGraphInstantiate");
}

struct OpenedBenchWarp {
    WarpFile file;
    std::optional<std::string> model_id;
    WarpTensorIndex index;
};

inline void validate_l1_gemm_options(int device_index, int warmup, int iters,
                                     const std::string& file_path,
                                     std::span<const uint64_t> m_values) {
    if (device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }
    if (file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }
    const auto max_m = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    for (const uint64_t m : m_values) {
        if (m == 0ULL || m > max_m) {
            throw std::invalid_argument("m_values entries must be in [1, INT32_MAX]");
        }
    }
}

inline OpenedBenchWarp open_bench_warp(const std::string& file_path) {
    auto opened = WarpFile::open(std::filesystem::path(file_path));
    if (!opened.ok()) {
        throw std::runtime_error("failed to open .warp file '" + file_path + "': " + opened.error);
    }
    WarpFile file = std::move(*opened.value);

    std::optional<std::string> model_id;
    if (file.find_section("meta") != nullptr) {
        auto meta_text = file.read_section_text("meta");
        if (meta_text.ok()) {
            model_id = extract_meta_model_id(*meta_text.value);
        }
    }

    auto index_res = file.load_tensor_index();
    if (!index_res.ok()) {
        throw std::runtime_error("failed to load tensors.index: " + index_res.error);
    }
    return OpenedBenchWarp{
        .file = std::move(file),
        .model_id = std::move(model_id),
        .index = std::move(*index_res.value),
    };
}

} // namespace warp::bench_detail
