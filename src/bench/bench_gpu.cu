#include "warpinfer.h"
#include "warpinfer/bench.hpp"
#include "warpinfer/pinned_host_memory.hpp"
#include "warpinfer/warp_format.hpp"
#include "warpinfer/warp_loader.hpp"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

constexpr double kBytesPerMib = 1024.0 * 1024.0;
constexpr double kBytesPerGb = 1e9;
constexpr double kWarpOpenSlaMs = 0.1;
constexpr size_t kSelfTestBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kSelfTestElems = kSelfTestBytes / sizeof(float);
constexpr unsigned int kSelfTestBlockSize = 256;

void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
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

double compute_vram_peak_mib(size_t free_baseline, size_t min_free_observed,
                             const std::optional<double>& vram_nvml_before,
                             const std::optional<double>& vram_nvml_after) noexcept {
    if (vram_nvml_before.has_value() || vram_nvml_after.has_value()) {
        return std::max(vram_nvml_before.value_or(0.0), vram_nvml_after.value_or(0.0));
    }
    const size_t delta_bytes =
        (free_baseline > min_free_observed) ? (free_baseline - min_free_observed) : 0;
    return static_cast<double>(delta_bytes) / kBytesPerMib;
}

void finalize_result_telemetry(BenchResult& result) noexcept {
    uint64_t combined_reasons = result.clocks_event_reasons;
    for (const BenchCase& bench_case : result.cases) {
        if (bench_case.telemetry.has_value()) {
            combined_reasons |= bench_case.telemetry->clocks_event_reasons;
        }
    }
    result.clocks_event_reasons = combined_reasons;
    result.throttled = result.throttled || is_throttled(combined_reasons);
}

struct ByteRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

const SectionEntry* find_largest_section(const WarpFile& file) noexcept {
    const SectionEntry* largest = nullptr;
    for (const SectionEntry& sec : file.sections()) {
        if (largest == nullptr || sec.stored_size > largest->stored_size) {
            largest = &sec;
        }
    }
    return largest;
}

std::vector<ByteRange> select_io_ranges(const WarpFile& file, int io_mib) {
    std::vector<ByteRange> ranges;
    if (io_mib == 0) {
        if (const SectionEntry* embeddings = file.find_section("embeddings");
            embeddings != nullptr) {
            ranges.push_back(
                ByteRange{.offset = embeddings->offset, .bytes = embeddings->stored_size});
        }
        if (const SectionEntry* dense = file.find_section("dense"); dense != nullptr) {
            ranges.push_back(ByteRange{.offset = dense->offset, .bytes = dense->stored_size});
        }
        if (ranges.empty()) {
            if (const SectionEntry* largest = find_largest_section(file); largest != nullptr) {
                ranges.push_back(
                    ByteRange{.offset = largest->offset, .bytes = largest->stored_size});
            }
        }
        return ranges;
    }

    const SectionEntry* target = file.find_section("dense");
    if (target == nullptr) {
        target = find_largest_section(file);
    }
    if (target == nullptr) {
        return ranges;
    }

    constexpr uint64_t kAlign2M = kWarpAlign2M;
    const uint64_t requested = static_cast<uint64_t>(io_mib) * 1024ULL * 1024ULL;
    uint64_t slice = target->stored_size;
    if (target->stored_size >= kAlign2M) {
        const uint64_t max_aligned = (target->stored_size / kAlign2M) * kAlign2M;
        const uint64_t req_aligned = (requested / kAlign2M) * kAlign2M;
        slice = std::clamp(req_aligned, kAlign2M, max_aligned);
    }
    ranges.push_back(ByteRange{.offset = target->offset, .bytes = slice});
    return ranges;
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

BenchCase make_io_case(std::string id, std::string metric, std::string unit, std::string direction,
                       std::optional<double> sla_limit, double pinned_ram_peak_mib,
                       const std::vector<double>& samples, const CaseTelemetry& telemetry) {
    BenchCase bench_case;
    bench_case.id = std::move(id);
    bench_case.level = "L1";
    bench_case.suite = "io";
    bench_case.metric = std::move(metric);
    bench_case.unit = std::move(unit);
    bench_case.direction = std::move(direction);
    bench_case.stats = compute_stats(samples);
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = pinned_ram_peak_mib;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.sla_limit = sla_limit;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

void stream_ranges_once(const WarpFile& file, const std::vector<ByteRange>& ranges,
                        WarpVramStreamer& streamer, CudaDeviceArena& vram_arena) {
    for (const ByteRange& range : ranges) {
        auto stats = streamer.stream_range_into(file, range.offset, range.bytes, range.bytes,
                                                vram_arena.data(), vram_arena.size());
        if (!stats.ok()) {
            throw std::runtime_error("WarpVramStreamer::stream_range_into failed: " + stats.error);
        }
        if (!stats.value->used_direct_io) {
            throw std::runtime_error(
                "O_DIRECT VRAM stream fell back to buffered I/O; --suite io requires a filesystem "
                "supporting O_DIRECT");
        }
    }
}

BenchCase run_io_vram_stream_case(const GpuBenchContext& ctx, const WarpFile& file,
                                  const std::vector<ByteRange>& ranges, uint64_t total_bytes,
                                  uint64_t max_range_bytes, const IoBenchOptions& options) {
    auto vram_res = CudaDeviceArena::allocate(static_cast<size_t>(max_range_bytes));
    if (!vram_res.ok()) {
        throw std::runtime_error("CudaDeviceArena::allocate failed: " + vram_res.error);
    }
    CudaDeviceArena vram_arena = std::move(*vram_res.value);

    auto streamer_res = WarpVramStreamer::create(VramStreamOptions{
        .num_threads = static_cast<size_t>(options.threads),
        .read_mode = WarpReadMode::DirectWithFallback,
    });
    if (!streamer_res.ok()) {
        throw std::runtime_error("WarpVramStreamer::create failed: " + streamer_res.error);
    }
    WarpVramStreamer streamer = std::move(*streamer_res.value);

    auto advise_dontneed = [&]() noexcept {
        for (const ByteRange& range : ranges) {
            file.advise_dontneed(range.offset, range.bytes);
        }
    };

    BenchSampleWindow window(ctx);
    for (int i = 0; i < options.warmup; ++i) {
        advise_dontneed();
        stream_ranges_once(file, ranges, streamer, vram_arena);
    }

    PinnedHostMemory::global().reset_peak();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        advise_dontneed();
        const auto t0 = std::chrono::steady_clock::now();
        stream_ranges_once(file, ranges, streamer, vram_arena);
        const auto t1 = std::chrono::steady_clock::now();
        window.sample_peak();
        const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        samples.push_back((static_cast<double>(total_bytes) / kBytesPerGb) /
                          std::max(elapsed_sec, 1e-12));
    }

    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    const CaseTelemetry telemetry = window.finish();
    advise_dontneed();

    return make_io_case("io_vram_stream_bw", "vram_stream_bw", "GB/s", "higher_is_better",
                        std::nullopt, pinned_mib, samples, telemetry);
}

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

BenchResult run_self_test(int warmup, int iters, int device_index) {
    if (device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (iters < kMinL1Iters) {
        throw std::invalid_argument("L1 GPU benchmarks require iters >= 30");
    }

    GpuBenchContext ctx(device_index);
    PinnedHostMemory::global().reset_peak();
    size_t min_free_observed = ctx.free_before;
    size_t total_bytes = ctx.total_bytes;

    ScopedCudaBuffer buffer(kSelfTestBytes);
    cuda_check(cudaMemset(buffer.ptr, 0, kSelfTestBytes), "cudaMemset");

    size_t free_after_alloc = 0;
    cuda_check(cudaMemGetInfo(&free_after_alloc, &total_bytes), "cudaMemGetInfo");
    min_free_observed = std::min(min_free_observed, free_after_alloc);

    const auto nvml_before = ctx.nvml.sample_device(ctx.nvml_device);
    const auto vram_nvml_before = ctx.nvml.current_process_vram_mib(ctx.nvml_device);

    const unsigned int grid_size =
        static_cast<unsigned int>((kSelfTestElems + kSelfTestBlockSize - 1) / kSelfTestBlockSize);
    const auto samples = measure_gpu_ms(warmup, iters, [&]() {
        // Contraction mapping (|scale| < 1) keeps values finite for arbitrary iteration counts.
        self_test_fma_kernel<<<grid_size, kSelfTestBlockSize>>>(buffer.ptr, kSelfTestElems, 0.9999f,
                                                                0.001f);
    });

    const auto nvml_after = ctx.nvml.sample_device(ctx.nvml_device);
    const auto vram_nvml_after = ctx.nvml.current_process_vram_mib(ctx.nvml_device);

    size_t free_after_run = 0;
    cuda_check(cudaMemGetInfo(&free_after_run, &total_bytes), "cudaMemGetInfo");
    min_free_observed = std::min(min_free_observed, free_after_run);

    BenchCase bench_case;
    bench_case.id = "self_test_kernel_latency";
    bench_case.level = "L1";
    bench_case.suite = "self_test";
    bench_case.metric = "kernel_latency";
    bench_case.unit = "ms";
    bench_case.direction = "lower_is_better";
    bench_case.stats = compute_stats(samples);
    bench_case.vram_peak_mib = compute_vram_peak_mib(ctx.free_before, min_free_observed,
                                                     vram_nvml_before, vram_nvml_after);
    bench_case.pinned_ram_peak_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    bench_case.rss_peak_mib = rss_peak_mib();
    if (nvml_before.has_value() && nvml_after.has_value()) {
        bench_case.telemetry = make_telemetry(*nvml_before, *nvml_after);
    }

    BenchResult result = ctx.make_result();
    result.cases.push_back(std::move(bench_case));
    finalize_result_telemetry(result);
    return result;
}

BenchResult run_io_bench(const IoBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }
    if (options.io_mib < 0) {
        throw std::invalid_argument("io_mib must be >= 0");
    }
    if (options.threads < 0) {
        throw std::invalid_argument("threads must be >= 0");
    }
    if (options.file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }

    const std::filesystem::path warp_path(options.file_path);
    auto opened = WarpFile::open(warp_path);
    if (!opened.ok()) {
        throw std::runtime_error("failed to open .warp file '" + options.file_path +
                                 "': " + opened.error);
    }
    const WarpFile& file = *opened.value;

    std::optional<std::string> model_id;
    if (file.find_section("meta") != nullptr) {
        auto meta_text = file.read_section_text("meta");
        if (meta_text.ok()) {
            model_id = extract_meta_model_id(*meta_text.value);
        }
    }

    const std::vector<ByteRange> ranges = select_io_ranges(file, options.io_mib);
    uint64_t total_bytes = 0;
    uint64_t max_range_bytes = 0;
    for (const ByteRange& range : ranges) {
        total_bytes += range.bytes;
        max_range_bytes = std::max(max_range_bytes, range.bytes);
    }
    if (total_bytes == 0ULL) {
        throw std::runtime_error("selected .warp benchmark range is empty");
    }

    GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = std::move(model_id);
    result.model_sha256 = file.header_sha256_hex();
    result.cases.reserve(6U);

    // Flush dirty pages so POSIX_FADV_DONTNEED actually evicts freshly written files.
    (void)::fdatasync(file.buffered_fd());

    auto advise_ranges_dontneed = [&]() noexcept {
        for (const ByteRange& range : ranges) {
            file.advise_dontneed(range.offset, range.bytes);
        }
    };

    auto run_load_iter = [&](const PinnedLoadOptions& load_opts,
                             BenchSampleWindow* window = nullptr) -> double {
        advise_ranges_dontneed();
        std::vector<PinnedWarpArena> arenas;
        arenas.reserve(ranges.size());

        const auto t0 = std::chrono::steady_clock::now();
        for (const ByteRange& range : ranges) {
            auto loaded = PinnedWarpLoader::load_range(file, range.offset, range.bytes, load_opts);
            if (!loaded.ok()) {
                throw std::runtime_error("PinnedWarpLoader::load_range failed: " + loaded.error);
            }
            if (load_opts.read_mode == WarpReadMode::DirectWithFallback &&
                !loaded.value->read_stats().used_direct_io) {
                throw std::runtime_error(
                    "O_DIRECT read fell back to buffered I/O; --suite io requires a filesystem "
                    "supporting O_DIRECT");
            }
            arenas.push_back(std::move(*loaded.value));
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (window != nullptr) {
            window->sample_peak();
        }

        const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        return (static_cast<double>(total_bytes) / kBytesPerGb) / std::max(elapsed_sec, 1e-12);
    };

    const auto num_threads = static_cast<size_t>(options.threads);

    {
        PinnedHostMemory::global().reset_peak();
        const BenchSampleWindow window(ctx);
        for (int i = 0; i < options.warmup; ++i) {
            auto reopened = WarpFile::open(warp_path);
            if (!reopened.ok()) {
                throw std::runtime_error("WarpFile::open failed: " + reopened.error);
            }
        }
        std::vector<double> open_samples;
        open_samples.reserve(static_cast<size_t>(options.iters));
        for (int i = 0; i < options.iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto reopened = WarpFile::open(warp_path);
            const auto t1 = std::chrono::steady_clock::now();
            if (!reopened.ok()) {
                throw std::runtime_error("WarpFile::open failed: " + reopened.error);
            }
            open_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double open_pinned_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
        result.cases.push_back(make_io_case("io_warp_open_latency", "warp_open_latency", "ms",
                                            "lower_is_better", kWarpOpenSlaMs, open_pinned_mib,
                                            open_samples, window.finish()));
    }

    const PinnedLoadOptions odirect_post_opts{
        .num_threads = num_threads,
        .register_mode = HostRegisterMode::Portable,
        .register_order = RegisterOrder::PostRead,
        .read_mode = WarpReadMode::DirectWithFallback,
    };
    const PinnedLoadOptions odirect_pre_opts{
        .num_threads = num_threads,
        .register_mode = HostRegisterMode::Portable,
        .register_order = RegisterOrder::PreRead,
        .read_mode = WarpReadMode::DirectWithFallback,
    };
    const PinnedLoadOptions pread_post_opts{
        .num_threads = num_threads,
        .register_mode = HostRegisterMode::Portable,
        .register_order = RegisterOrder::PostRead,
        .read_mode = WarpReadMode::BufferedOnly,
    };

    std::vector<double> post_bw;
    std::vector<double> pre_bw;
    std::vector<double> pread_bw;
    std::vector<double> speedups;
    double io_pinned_mib = 0.0;
    CaseTelemetry io_telemetry;
    {
        BenchSampleWindow window(ctx);
        for (int i = 0; i < options.warmup; ++i) {
            (void)run_load_iter(odirect_post_opts);
            (void)run_load_iter(odirect_pre_opts);
            (void)run_load_iter(pread_post_opts);
        }

        PinnedHostMemory::global().reset_peak();

        const auto iters = static_cast<size_t>(options.iters);
        post_bw.reserve(iters);
        pre_bw.reserve(iters);
        pread_bw.reserve(iters);
        speedups.reserve(iters);
        for (int i = 0; i < options.iters; ++i) {
            double post_sample = 0.0;
            double pre_sample = 0.0;
            double pread_sample = 0.0;
            switch (i % 3) {
            case 0:
                post_sample = run_load_iter(odirect_post_opts, &window);
                pre_sample = run_load_iter(odirect_pre_opts, &window);
                pread_sample = run_load_iter(pread_post_opts, &window);
                break;
            case 1:
                pre_sample = run_load_iter(odirect_pre_opts, &window);
                pread_sample = run_load_iter(pread_post_opts, &window);
                post_sample = run_load_iter(odirect_post_opts, &window);
                break;
            default:
                pread_sample = run_load_iter(pread_post_opts, &window);
                post_sample = run_load_iter(odirect_post_opts, &window);
                pre_sample = run_load_iter(odirect_pre_opts, &window);
                break;
            }
            post_bw.push_back(post_sample);
            pre_bw.push_back(pre_sample);
            pread_bw.push_back(pread_sample);
            speedups.push_back(post_sample / pre_sample);
        }
        io_pinned_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
        io_telemetry = window.finish();
        advise_ranges_dontneed();
    }

    result.cases.push_back(make_io_case("io_odirect_post_register_bw", "odirect_post_register_bw",
                                        "GB/s", "higher_is_better", std::nullopt, io_pinned_mib,
                                        post_bw, io_telemetry));
    result.cases.push_back(make_io_case("io_odirect_pre_register_bw", "odirect_pre_register_bw",
                                        "GB/s", "higher_is_better", std::nullopt, io_pinned_mib,
                                        pre_bw, io_telemetry));
    result.cases.push_back(make_io_case("io_pread_post_register_bw", "pread_post_register_bw",
                                        "GB/s", "higher_is_better", std::nullopt, io_pinned_mib,
                                        pread_bw, io_telemetry));
    result.cases.push_back(make_io_case("io_post_vs_pre_register_speedup",
                                        "post_vs_pre_register_speedup", "x", "higher_is_better",
                                        std::nullopt, io_pinned_mib, speedups, io_telemetry));
    result.cases.push_back(
        run_io_vram_stream_case(ctx, file, ranges, total_bytes, max_range_bytes, options));

    finalize_result_telemetry(result);
    return result;
}

BenchResult run_prober_bench(const ProberBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }

    GpuBenchContext ctx(options.device_index);
    PinnedHostMemory::global().reset_peak();
    BenchSampleWindow window(ctx);

    const wi_prober_options_t probe_opts{
        static_cast<uint32_t>(sizeof(wi_prober_options_t)),
        static_cast<int32_t>(options.device_index),
        0ULL,
        WI_PROBER_FLAG_NONE,
        0U,
    };
    wi_prober_result_t probe_res{};

    for (int i = 0; i < options.warmup; ++i) {
        probe_res.struct_size = static_cast<uint32_t>(sizeof(wi_prober_result_t));
        const wi_status_t status = wi_prober_run(&probe_opts, &probe_res);
        if (status != WI_OK) {
            throw std::runtime_error(std::string("wi_prober_run warmup failed: ") +
                                     std::string(wi_status_name(status)));
        }
    }

    PinnedHostMemory::global().reset_peak();

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        probe_res.struct_size = static_cast<uint32_t>(sizeof(wi_prober_result_t));
        const auto t0 = std::chrono::steady_clock::now();
        const wi_status_t status = wi_prober_run(&probe_opts, &probe_res);
        const auto t1 = std::chrono::steady_clock::now();
        if (status != WI_OK) {
            throw std::runtime_error(std::string("wi_prober_run failed: ") +
                                     std::string(wi_status_name(status)));
        }
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (i == 0 || (i + 1) == options.iters) {
            window.sample_peak();
        }
    }

    const CaseTelemetry telemetry = window.finish();

    BenchCase bench_case;
    bench_case.id = "prober_run_latency";
    bench_case.level = "L1";
    bench_case.suite = "prober";
    bench_case.metric = "prober_run_latency";
    bench_case.unit = "ms";
    bench_case.direction = "lower_is_better";
    bench_case.stats = compute_stats(samples);
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.sla_limit = kProberSlaLimitMs;
    bench_case.telemetry = telemetry.telemetry;

    BenchResult result = ctx.make_result();
    result.cases.push_back(std::move(bench_case));
    finalize_result_telemetry(result);
    return result;
}

} // namespace warpinfer
