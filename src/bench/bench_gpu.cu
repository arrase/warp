#include "warpinfer/bench.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace warpinfer {

namespace {

constexpr double kBytesPerMib = 1024.0 * 1024.0;
constexpr size_t kSelfTestBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kSelfTestElems = kSelfTestBytes / sizeof(float);
constexpr unsigned int kSelfTestBlockSize = 256;

void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

std::string format_cuda_version(int encoded_version) {
    const int major = encoded_version / 1000;
    const int minor = (encoded_version % 1000) / 10;
    return std::to_string(major) + "." + std::to_string(minor);
}

struct ScopedCudaEvent {
    cudaEvent_t event = nullptr;

    ScopedCudaEvent() { cuda_check(cudaEventCreate(&event), "cudaEventCreate"); }

    ~ScopedCudaEvent() {
        if (event != nullptr) {
            cudaEventDestroy(event);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct ScopedCudaBuffer {
    float* ptr = nullptr;

    explicit ScopedCudaBuffer(size_t bytes) { cuda_check(cudaMalloc(&ptr, bytes), "cudaMalloc"); }

    ~ScopedCudaBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    ScopedCudaBuffer(const ScopedCudaBuffer&) = delete;
    ScopedCudaBuffer& operator=(const ScopedCudaBuffer&) = delete;
};

__global__ void self_test_fma_kernel(float* data, size_t count, float scale, float bias) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        data[idx] = fmaf(data[idx], scale, bias);
    }
}

} // namespace

std::vector<double> measure_gpu_ms(int warmup, int iters, const std::function<void()>& launch_fn) {
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < kMinL1Iters) {
        throw std::invalid_argument("L1 GPU benchmarks require iters >= 30");
    }

    ScopedCudaEvent start;
    ScopedCudaEvent stop;

    for (int i = 0; i < warmup; ++i) {
        launch_fn();
        cuda_check(cudaGetLastError(), "warmup kernel launch");
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after warmup");

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        cuda_check(cudaEventRecord(start.event, nullptr), "cudaEventRecord(start)");
        launch_fn();
        cuda_check(cudaGetLastError(), "measured kernel launch");
        cuda_check(cudaEventRecord(stop.event, nullptr), "cudaEventRecord(stop)");
        cuda_check(cudaEventSynchronize(stop.event), "cudaEventSynchronize");

        float elapsed_ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&elapsed_ms, start.event, stop.event),
                   "cudaEventElapsedTime");
        samples.push_back(static_cast<double>(elapsed_ms));
    }
    return samples;
}

BenchResult run_self_test(int warmup, int iters) {
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < kMinL1Iters) {
        throw std::invalid_argument("L1 GPU benchmarks require iters >= 30");
    }

    int device_id = 0;
    cuda_check(cudaGetDevice(&device_id), "cudaGetDevice");

    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");

    char pci_bus_id[64]{};
    cuda_check(cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), device_id),
               "cudaDeviceGetPCIBusId");

    int runtime_version = 0;
    cuda_check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");

    // Establish primary CUDA context before measuring usable free VRAM and buffer delta.
    size_t free_before = 0;
    size_t total_bytes = 0;
    cuda_check(cudaMemGetInfo(&free_before, &total_bytes), "cudaMemGetInfo");
    size_t min_free_observed = free_before;

    NvmlSession nvml;
    NvmlDevice* nvml_device = nvml.device_by_pci_bus_id(pci_bus_id);

    std::string driver_version = nvml.driver_version();
    if (driver_version.empty()) {
        int driver_ver = 0;
        cuda_check(cudaDriverGetVersion(&driver_ver), "cudaDriverGetVersion");
        driver_version = format_cuda_version(driver_ver);
    }

    ScopedCudaBuffer buffer(kSelfTestBytes);
    cuda_check(cudaMemset(buffer.ptr, 0, kSelfTestBytes), "cudaMemset");

    size_t free_after_alloc = 0;
    cuda_check(cudaMemGetInfo(&free_after_alloc, &total_bytes), "cudaMemGetInfo");
    min_free_observed = std::min(min_free_observed, free_after_alloc);

    const auto nvml_before = nvml.sample_device(nvml_device);
    const auto vram_nvml_before = nvml.current_process_vram_mib(nvml_device);

    const unsigned int grid_size =
        static_cast<unsigned int>((kSelfTestElems + kSelfTestBlockSize - 1) / kSelfTestBlockSize);
    const auto samples = measure_gpu_ms(warmup, iters, [&]() {
        // Contraction mapping (|scale| < 1) keeps values finite for arbitrary iteration counts.
        self_test_fma_kernel<<<grid_size, kSelfTestBlockSize>>>(buffer.ptr, kSelfTestElems, 0.9999f,
                                                                0.001f);
    });

    const auto nvml_after = nvml.sample_device(nvml_device);
    const auto vram_nvml_after = nvml.current_process_vram_mib(nvml_device);

    size_t free_after_run = 0;
    cuda_check(cudaMemGetInfo(&free_after_run, &total_bytes), "cudaMemGetInfo");
    min_free_observed = std::min(min_free_observed, free_after_run);

    double vram_peak_mib = 0.0;
    if (vram_nvml_before.has_value() || vram_nvml_after.has_value()) {
        vram_peak_mib = std::max(vram_nvml_before.value_or(0.0), vram_nvml_after.value_or(0.0));
    } else {
        const size_t delta_bytes =
            (free_before > min_free_observed) ? (free_before - min_free_observed) : 0;
        vram_peak_mib = static_cast<double>(delta_bytes) / kBytesPerMib;
    }

    BenchCase bench_case;
    bench_case.id = "self_test_kernel_latency";
    bench_case.level = "L1";
    bench_case.suite = "self_test";
    bench_case.metric = "kernel_latency";
    bench_case.unit = "ms";
    bench_case.direction = "lower_is_better";
    bench_case.stats = compute_stats(samples);
    bench_case.vram_peak_mib = vram_peak_mib;
    bench_case.pinned_ram_peak_mib = 0.0;
    bench_case.rss_peak_mib = rss_peak_mib();
    if (nvml_before.has_value() && nvml_after.has_value()) {
        bench_case.telemetry = make_telemetry(*nvml_before, *nvml_after);
    }

    const auto nvml_total_vram_mib = nvml.query_total_vram_mib(nvml_device);
    const double total_vram_mib =
        nvml_total_vram_mib.value_or(static_cast<double>(prop.totalGlobalMem) / kBytesPerMib);
    const uint64_t root_reasons =
        bench_case.telemetry.has_value() ? bench_case.telemetry->clocks_event_reasons : 0ULL;

    BenchResult result;
    result.schema_version = kBenchSchemaVersion;
    result.git_sha = std::string(build_git_sha());
    result.build_type = std::string(build_type_name());
    result.cuda_version = format_cuda_version(runtime_version);
    result.driver_version = std::move(driver_version);
    result.gpu_name = prop.name;
    result.gpu_slug = normalize_gpu_slug(prop.name, total_vram_mib);
    result.sm_count = prop.multiProcessorCount;
    result.vram_usable_mib = static_cast<double>(free_before) / kBytesPerMib;
    result.cpu_model = detect_cpu_model();
    result.cpu_isa = std::string(detect_host_cpu_isa());
    result.clocks_event_reasons = root_reasons;
    result.throttled = is_throttled(root_reasons);
    result.cases.push_back(std::move(bench_case));
    return result;
}

} // namespace warpinfer
