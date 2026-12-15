#include "warpinfer.h"
#include "warpinfer/cpu_isa.hpp"
#include "warpinfer/cpu_topology.hpp"
#include "warpinfer/cuda_driver_loader.hpp"
#include "warpinfer/host_memory.hpp"
#include "warpinfer/nvml.hpp"
#include "warpinfer/pinned_host_memory.hpp"
#include "warpinfer/platform.hpp"
#include "warpinfer/prober_core.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

namespace {

static_assert(sizeof(wi_prober_options_t) == 24U);
static_assert(alignof(wi_prober_options_t) == 8U);
static_assert(std::is_standard_layout_v<wi_prober_options_t> &&
              std::is_trivially_copyable_v<wi_prober_options_t>);
static_assert(sizeof(wi_prober_result_t) == 1992U);
static_assert(alignof(wi_prober_result_t) == 8U);
static_assert(std::is_standard_layout_v<wi_prober_result_t> &&
              std::is_trivially_copyable_v<wi_prober_result_t>);

constexpr size_t kPcieBenchBytes = 16ULL * 1024ULL * 1024ULL;
constexpr unsigned int kGddr7BlockThreads = 256U;
constexpr size_t kGddr7WarmupPasses = 4U;
constexpr size_t kGddr7TimedPasses = 5U;
constexpr size_t kPcieTimedPasses = 3U;
constexpr size_t kPcieEventsPerDir = kPcieTimedPasses + 1U;
constexpr size_t kBenchEventCount = kPcieEventsPerDir * 2U;
static_assert(kBenchEventCount >= kGddr7TimedPasses + 1U);

template <size_t N> void copy_cstr(char (&dst)[N], std::string_view src) noexcept {
    static_assert(N > 0U);
    const size_t len = std::min(src.size(), N - 1U);
    if (len > 0U) {
        std::memcpy(dst, src.data(), len);
    }
    dst[len] = '\0';
}

[[nodiscard]] constexpr double tier_nominal_gib(wi_gpu_tier_t tier) noexcept {
    switch (tier) {
    case WI_TIER_16G:
        return 16.0;
    case WI_TIER_24G:
        return 24.0;
    case WI_TIER_32G:
        return 32.0;
    case WI_TIER_48G:
        return 48.0;
    case WI_TIER_96G:
        return 96.0;
    case WI_TIER_UNKNOWN:
        break;
    }
    return 0.0;
}

wi_cpu_isa_t to_wi_cpu_isa(warpinfer::CpuIsa isa) noexcept {
    switch (isa) {
    case warpinfer::CpuIsa::SSE2:
        return WI_CPU_ISA_SSE2;
    case warpinfer::CpuIsa::AVX2:
        return WI_CPU_ISA_AVX2;
    case warpinfer::CpuIsa::AVX2_VNNI:
        return WI_CPU_ISA_AVX2_VNNI;
    }
    return WI_CPU_ISA_SSE2;
}

struct DriverNameFns {
    using CuDeviceGetFn = int (*)(int*, int);
    using CuDeviceGetNameFn = int (*)(char*, int, int);

    CuDeviceGetFn device_get = nullptr;
    CuDeviceGetNameFn device_get_name = nullptr;

    DriverNameFns() noexcept {
        (void)warpinfer::resolve_cuda_driver_fn("cuDeviceGet", device_get);
        (void)warpinfer::resolve_cuda_driver_fn("cuDeviceGetName", device_get_name);
    }
};

[[nodiscard]] bool query_gpu_name(int device_index,
                                  std::array<char, WI_PROBER_NAME_BUF_SIZE>& out_name) noexcept {
    static const DriverNameFns fns;
    if (fns.device_get != nullptr && fns.device_get_name != nullptr) {
        int cu_dev = 0;
        if (fns.device_get(&cu_dev, device_index) == 0 &&
            fns.device_get_name(out_name.data(), static_cast<int>(out_name.size()), cu_dev) == 0) {
            out_name.back() = '\0';
            return true;
        }
        return false;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_index) != cudaSuccess) {
        return false;
    }
    const size_t len = std::min(std::strlen(prop.name), out_name.size() - 1U);
    if (len > 0U) {
        std::memcpy(out_name.data(), prop.name, len);
    }
    out_name[len] = '\0';
    return true;
}

class ScopedDeviceBuffer {
  public:
    ScopedDeviceBuffer() noexcept = default;
    ~ScopedDeviceBuffer() noexcept { reset(); }

    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer(ScopedDeviceBuffer&&) = delete;
    ScopedDeviceBuffer& operator=(ScopedDeviceBuffer&&) = delete;

    [[nodiscard]] cudaError_t allocate(size_t bytes) noexcept {
        reset();
        return cudaMalloc(&ptr_, bytes);
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
        }
    }

    [[nodiscard]] void* get() const noexcept { return ptr_; }

  private:
    void* ptr_ = nullptr;
};

class ScopedCudaStream {
  public:
    ScopedCudaStream() noexcept = default;
    ~ScopedCudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    [[nodiscard]] cudaError_t create() noexcept {
        return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

  private:
    cudaStream_t stream_ = nullptr;
};

class ScopedCudaEvent {
  public:
    ScopedCudaEvent() noexcept = default;
    ~ScopedCudaEvent() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent(ScopedCudaEvent&&) = delete;
    ScopedCudaEvent& operator=(ScopedCudaEvent&&) = delete;

    [[nodiscard]] cudaError_t create() noexcept { return cudaEventCreate(&event_); }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

  private:
    cudaEvent_t event_ = nullptr;
};

class StreamSyncOnUnwind {
  public:
    explicit StreamSyncOnUnwind(cudaStream_t stream) noexcept : stream_(stream) {}
    ~StreamSyncOnUnwind() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamSynchronize(stream_);
        }
    }

    StreamSyncOnUnwind(const StreamSyncOnUnwind&) = delete;
    StreamSyncOnUnwind& operator=(const StreamSyncOnUnwind&) = delete;
    StreamSyncOnUnwind(StreamSyncOnUnwind&&) = delete;
    StreamSyncOnUnwind& operator=(StreamSyncOnUnwind&&) = delete;

    void dismiss() noexcept { stream_ = nullptr; }

  private:
    cudaStream_t stream_ = nullptr;
};

__global__ void __launch_bounds__(256, 6)
    gddr7_copy_u256_kernel(const ulonglong4_32a* __restrict__ src, ulonglong4_32a* __restrict__ dst,
                           uint32_t count) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t unroll_stride = stride * 2U;
    uint32_t i = tid;
    for (; i + stride < count; i += unroll_stride) {
        const ulonglong4_32a v0 = src[i];
        const ulonglong4_32a v1 = src[i + stride];
        dst[i] = v0;
        dst[i + stride] = v1;
    }
    for (; i < count; i += stride) {
        dst[i] = src[i];
    }
}

template <size_t Passes>
[[nodiscard]] wi_status_t compute_event_median_bw(const ScopedCudaEvent* events,
                                                  double transfer_bytes,
                                                  double& out_bw_gbs) noexcept {
    std::array<float, Passes> times_ms{};
    for (size_t k = 0; k < Passes; ++k) {
        if (cudaEventElapsedTime(&times_ms[k], events[k].get(), events[k + 1U].get()) !=
            cudaSuccess) {
            return WI_ERR_CUDA;
        }
    }
    std::sort(times_ms.begin(), times_ms.end());
    const double median_ms = static_cast<double>(times_ms[Passes / 2U]);
    out_bw_gbs = (median_ms > 0.0) ? (transfer_bytes / (median_ms * 1e-3) / 1e9) : 0.0;
    return WI_OK;
}

[[nodiscard]] wi_status_t
measure_gddr7_bw(ScopedDeviceBuffer& dev_src, uint64_t gddr7_bytes, uint32_t sm_count,
                 cudaStream_t stream, const std::array<ScopedCudaEvent, kBenchEventCount>& events,
                 double& out_bw_gbs) noexcept {
    if (gddr7_bytes == 0ULL) {
        out_bw_gbs = 0.0;
        return WI_OK;
    }

    const auto alloc_bytes = static_cast<size_t>(gddr7_bytes);
    ScopedDeviceBuffer dev_dst;
    if (dev_src.allocate(alloc_bytes) != cudaSuccess ||
        dev_dst.allocate(alloc_bytes) != cudaSuccess) {
        return WI_ERR_CUDA;
    }

    if (cudaMemsetAsync(dev_src.get(), 0x5A, alloc_bytes, stream) != cudaSuccess) {
        return WI_ERR_CUDA;
    }

    static_assert(sizeof(ulonglong4_32a) == 32U && alignof(ulonglong4_32a) == 32U);
    const auto count = static_cast<uint32_t>(alloc_bytes / sizeof(ulonglong4_32a));
    const uint32_t blocks_needed = (count + kGddr7BlockThreads - 1U) / kGddr7BlockThreads;
    int blocks_per_sm = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, gddr7_copy_u256_kernel,
                                                      static_cast<int>(kGddr7BlockThreads),
                                                      0U) != cudaSuccess) {
        (void)cudaGetLastError();
        blocks_per_sm = 1;
    }
    const uint32_t full_wave_grid =
        std::max(1U, sm_count * static_cast<uint32_t>(std::max(blocks_per_sm, 1)));
    const uint32_t grid = std::max(1U, std::min(blocks_needed, full_wave_grid));

    const auto* src_u256 = static_cast<const ulonglong4_32a*>(dev_src.get());
    auto* dst_u256 = static_cast<ulonglong4_32a*>(dev_dst.get());

    for (size_t i = 0; i < kGddr7WarmupPasses; ++i) {
        gddr7_copy_u256_kernel<<<grid, kGddr7BlockThreads, 0, stream>>>(src_u256, dst_u256, count);
        if (cudaGetLastError() != cudaSuccess) {
            return WI_ERR_CUDA;
        }
    }

    if (cudaEventRecord(events[0].get(), stream) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    for (size_t k = 0; k < kGddr7TimedPasses; ++k) {
        gddr7_copy_u256_kernel<<<grid, kGddr7BlockThreads, 0, stream>>>(src_u256, dst_u256, count);
        if (cudaGetLastError() != cudaSuccess ||
            cudaEventRecord(events[k + 1U].get(), stream) != cudaSuccess) {
            return WI_ERR_CUDA;
        }
    }
    if (cudaEventSynchronize(events[kGddr7TimedPasses].get()) != cudaSuccess) {
        return WI_ERR_CUDA;
    }

    return compute_event_median_bw<kGddr7TimedPasses>(
        events.data(), 2.0 * static_cast<double>(gddr7_bytes), out_bw_gbs);
}

[[nodiscard]] wi_status_t
measure_pcie_bw(void* dev_ptr, void* host_ptr, size_t bytes, cudaStream_t stream,
                const std::array<ScopedCudaEvent, kBenchEventCount>& events, double& out_h2d_gbs,
                double& out_d2h_gbs) noexcept {
    if (cudaMemcpyAsync(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaEventRecord(events[0].get(), stream) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    for (size_t k = 0; k < kPcieTimedPasses; ++k) {
        if (cudaMemcpyAsync(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, stream) !=
                cudaSuccess ||
            cudaEventRecord(events[k + 1U].get(), stream) != cudaSuccess) {
            return WI_ERR_CUDA;
        }
    }

    if (cudaMemcpyAsync(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(events[kPcieEventsPerDir].get(), stream) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    for (size_t k = 0; k < kPcieTimedPasses; ++k) {
        if (cudaMemcpyAsync(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, stream) !=
                cudaSuccess ||
            cudaEventRecord(events[kPcieEventsPerDir + k + 1U].get(), stream) != cudaSuccess) {
            return WI_ERR_CUDA;
        }
    }

    if (cudaEventSynchronize(events[kBenchEventCount - 1U].get()) != cudaSuccess) {
        return WI_ERR_CUDA;
    }

    const auto transfer_bytes = static_cast<double>(bytes);
    if (const wi_status_t h2d_status =
            compute_event_median_bw<kPcieTimedPasses>(events.data(), transfer_bytes, out_h2d_gbs);
        h2d_status != WI_OK) {
        return h2d_status;
    }
    return compute_event_median_bw<kPcieTimedPasses>(events.data() + kPcieEventsPerDir,
                                                     transfer_bytes, out_d2h_gbs);
}

[[nodiscard]] wi_status_t run_prober_impl(const wi_prober_options_t* opts,
                                          wi_prober_result_t* out) {
    // Step 0: C-ABI validation strictly before touching CUDA.
    if (out == nullptr) {
        return WI_ERR_INVALID_ARG;
    }
    if (out->struct_size != sizeof(wi_prober_result_t)) {
        return WI_ERR_STRUCT_SIZE;
    }

    int32_t device_index = 0;
    uint64_t desktop_reserve_bytes = 0ULL;
    uint32_t flags = WI_PROBER_FLAG_NONE;
    if (opts != nullptr) {
        if (opts->struct_size != sizeof(wi_prober_options_t)) {
            return WI_ERR_STRUCT_SIZE;
        }
        if ((opts->flags & ~WI_PROBER_FLAG_SKIP_BENCHMARKS) != 0U) {
            return WI_ERR_INVALID_ARG;
        }
        if (opts->reserved != 0U) {
            return WI_ERR_INVALID_ARG;
        }
        if (opts->device_index < 0) {
            return WI_ERR_INVALID_ARG;
        }
        device_index = opts->device_index;
        desktop_reserve_bytes = opts->desktop_reserve_bytes;
        flags = opts->flags;
    }

    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<uint32_t>(sizeof(wi_prober_result_t));

    // Step 1: Pre-timer CUDA primary context & cached NVML device initialization.
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return WI_ERR_CUDA;
    }
    if (device_index >= dev_count) {
        return WI_ERR_INVALID_ARG;
    }
    if (cudaSetDevice(device_index) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    if (cudaFree(nullptr) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    std::array<char, WI_PROBER_PCI_BUS_ID_SIZE> pci_bus_id{};
    if (cudaDeviceGetPCIBusId(pci_bus_id.data(), static_cast<int>(pci_bus_id.size()),
                              device_index) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    const warpinfer::NvmlSession& nvml = warpinfer::NvmlSession::shared();
    warpinfer::NvmlDevice* const nvml_dev = nvml.device_by_pci_bus_id(pci_bus_id.data());

    // Step 2: Start post-context timer and introspect GPU + Host.
    const auto t0 = std::chrono::steady_clock::now();

    int cc_major = 0;
    int cc_minor = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_index) !=
            cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device_index) !=
            cudaSuccess) {
        return WI_ERR_CUDA;
    }
    if (cc_major != 12 || cc_minor != 0) {
        return WI_ERR_UNSUPPORTED_GPU;
    }

    int sm_count_raw = 0;
    if (cudaDeviceGetAttribute(&sm_count_raw, cudaDevAttrMultiProcessorCount, device_index) !=
            cudaSuccess ||
        sm_count_raw <= 0) {
        return WI_ERR_CUDA;
    }
    const auto sm_count = static_cast<uint32_t>(sm_count_raw);

    int clock_khz_raw = 0;
    if (cudaDeviceGetAttribute(&clock_khz_raw, cudaDevAttrClockRate, device_index) != cudaSuccess ||
        clock_khz_raw < 0) {
        return WI_ERR_CUDA;
    }
    const auto sm_clock_khz = static_cast<uint32_t>(clock_khz_raw);
    const uint32_t sm_clock_mhz = sm_clock_khz / 1000U;

    int l2_cache_raw = 0;
    if (cudaDeviceGetAttribute(&l2_cache_raw, cudaDevAttrL2CacheSize, device_index) !=
        cudaSuccess) {
        return WI_ERR_CUDA;
    }
    const uint64_t l2_cache_bytes = (l2_cache_raw > 0) ? static_cast<uint64_t>(l2_cache_raw) : 0ULL;

    int host_numa_id = -1;
    if (cudaDeviceGetAttribute(&host_numa_id, cudaDevAttrHostNumaId, device_index) != cudaSuccess) {
        (void)cudaGetLastError();
        host_numa_id = -1;
    }
    const int32_t gpu_numa_node = (host_numa_id >= 0)
                                      ? static_cast<int32_t>(host_numa_id)
                                      : warpinfer::read_pci_numa_node(pci_bus_id.data());

    std::array<char, WI_PROBER_NAME_BUF_SIZE> gpu_name{};
    if (!query_gpu_name(device_index, gpu_name)) {
        return WI_ERR_CUDA;
    }

    size_t vram_free_raw = 0;
    size_t vram_total_raw = 0;
    if (cudaMemGetInfo(&vram_free_raw, &vram_total_raw) != cudaSuccess) {
        return WI_ERR_CUDA;
    }
    const auto vram_free_bytes = static_cast<uint64_t>(vram_free_raw);
    const auto vram_total_bytes = static_cast<uint64_t>(vram_total_raw);

    int runtime_ver = 0;
    if (cudaRuntimeGetVersion(&runtime_ver) != cudaSuccess) {
        return WI_ERR_CUDA;
    }

    const bool nvml_available = nvml.available() && (nvml_dev != nullptr);

    const std::string nvml_driver_version = nvml.driver_version();
    int driver_ver = 0;
    if (nvml_driver_version.empty()) {
        if (cudaDriverGetVersion(&driver_ver) != cudaSuccess) {
            (void)cudaGetLastError();
            driver_ver = 0;
        }
    }

    const auto nvml_brand = nvml.query_brand(nvml_dev);
    const auto nvml_display_active = nvml.query_display_active(nvml_dev);
    const auto nvml_gfx_procs = nvml_display_active.value_or(false)
                                    ? std::nullopt
                                    : nvml.query_graphics_process_count(nvml_dev);
    const auto nvml_max_sm_clock = nvml.query_max_sm_clock_mhz(nvml_dev);
    std::optional<uint32_t> nvml_active_sm_clock;

    const bool is_geforce = warpinfer::classify_is_geforce(nvml_brand, gpu_name.data());
    const bool is_desktop = warpinfer::classify_is_desktop(nvml_display_active, nvml_gfx_procs,
                                                           vram_total_bytes, vram_free_bytes);

    const warpinfer::TierBudgetOutcome tier_outcome =
        warpinfer::compute_tier_budget(warpinfer::TierBudgetInput{
            .vram_total_bytes = vram_total_bytes,
            .vram_free_bytes = vram_free_bytes,
            .desktop_reserve_bytes = desktop_reserve_bytes,
            .sm_count = sm_count,
        });
    if (!tier_outcome.ok()) {
        return tier_outcome.status;
    }
    const warpinfer::TierBudget& tier_budget = *tier_outcome.budget;

    const warpinfer::TensorCoreCeilings ceilings =
        warpinfer::compute_sm120_tensor_ceilings(sm_count, sm_clock_khz, is_geforce);

    const double total_vram_mib_for_slug = tier_nominal_gib(tier_budget.tier) * 1024.0;
    const std::string gpu_slug =
        warpinfer::normalize_gpu_slug(gpu_name.data(), total_vram_mib_for_slug);

    const warpinfer::CpuTopologyInfo topo = warpinfer::probe_cpu_topology();
    const warpinfer::CpuIsa cpu_isa = warpinfer::detect_cpu_isa();
    const std::string cpu_model = warpinfer::detect_cpu_model();
    const warpinfer::HostMemorySnapshot host_mem = warpinfer::probe_host_memory();

    // Step 3: Two-stage empirical microbenchmarks or <2 ms metadata-only skip path.
    const bool skip_benchmarks = (flags & WI_PROBER_FLAG_SKIP_BENCHMARKS) != 0U;
    double gddr7_bw_gbs = 0.0;
    double ddr_bw_gbs = 0.0;
    double pcie_h2d_gbs = 0.0;
    double pcie_d2h_gbs = 0.0;
    warpinfer::NvmlPcieLinkInfo pcie_link{};

    if (skip_benchmarks) {
        pcie_link = nvml.query_pcie_link(nvml_dev);
        nvml_active_sm_clock = nvml.query_active_sm_clock_mhz(nvml_dev);
    } else {
        ScopedCudaStream stream;
        std::array<ScopedCudaEvent, kBenchEventCount> events;
        if (stream.create() != cudaSuccess) {
            return WI_ERR_CUDA;
        }
        for (ScopedCudaEvent& ev : events) {
            if (ev.create() != cudaSuccess) {
                return WI_ERR_CUDA;
            }
        }

        const uint64_t gddr7_bytes =
            warpinfer::compute_gddr7_bench_buffer_bytes(l2_cache_bytes, vram_free_bytes);
        ScopedDeviceBuffer dev_src;

        // Stage 1 (CONCURRENT): GDDR7 SM 256-bit D2D copy || Host CPU SSE2 DDR scan.
        std::exception_ptr ddr_exception;
        wi_status_t gddr7_status = WI_OK;
        {
            std::jthread ddr_thread([&]() noexcept {
                try {
                    ddr_bw_gbs = warpinfer::measure_cpu_ddr_bw_gbs(
                        topo.worker_cpu_ids, topo.cpu_llc_bytes,
                        host_mem.effective_host_avail_bytes, 0ULL, topo.numa_node_count);
                } catch (...) {
                    ddr_exception = std::current_exception();
                }
            });

            gddr7_status = measure_gddr7_bw(dev_src, gddr7_bytes, sm_count, stream.get(), events,
                                            gddr7_bw_gbs);
        }
        if (ddr_exception) {
            std::rethrow_exception(ddr_exception);
        }
        if (gddr7_status != WI_OK) {
            return gddr7_status;
        }

        // Stage 2 (SEQUENTIAL after Stage 1): PCIe H2D & D2H (16 MiB).
        if (dev_src.get() == nullptr || gddr7_bytes < kPcieBenchBytes) {
            if (dev_src.allocate(kPcieBenchBytes) != cudaSuccess) {
                return WI_ERR_CUDA;
            }
        }

        auto host_outcome =
            warpinfer::PinnedHostMemory::global(host_mem.max_pinned_ram_budget_bytes)
                .reserve_unregistered(kPcieBenchBytes);
        if (!host_outcome.ok()) {
            return host_outcome.status;
        }
        warpinfer::PinnedHostMemory::CudaPinned host_buf = std::move(*host_outcome.block);
        StreamSyncOnUnwind sync_before_unpin(stream.get());

        // Let cudaHostRegister populate and pin the MADV_NOHUGEPAGE 4 KiB pages in one kernel pass.
        if (const warpinfer::Result<bool> pin_res =
                host_buf.pin_with_cuda(warpinfer::HostRegisterMode::Portable);
            !pin_res.ok()) {
            return WI_ERR_CUDA;
        }

        if (const wi_status_t pcie_status =
                measure_pcie_bw(dev_src.get(), host_buf.data(), kPcieBenchBytes, stream.get(),
                                events, pcie_h2d_gbs, pcie_d2h_gbs);
            pcie_status != WI_OK) {
            return pcie_status;
        }
        sync_before_unpin.dismiss();

        // Query active PCIe link and SM clock while link/GPU are awake post-transfer.
        pcie_link = nvml.query_pcie_link(nvml_dev);
        nvml_active_sm_clock = nvml.query_active_sm_clock_mhz(nvml_dev);
    }

    // Step 4: Populate flat C99 result struct.
    out->device_index = device_index;
    copy_cstr(out->gpu_name, gpu_name.data());
    copy_cstr(out->gpu_slug, gpu_slug);
    copy_cstr(out->pci_bus_id, pci_bus_id.data());
    (void)std::snprintf(out->cuda_version, sizeof(out->cuda_version), "%d.%d", runtime_ver / 1000,
                        (runtime_ver % 1000) / 10);
    if (!nvml_driver_version.empty()) {
        copy_cstr(out->driver_version, nvml_driver_version);
    } else if (driver_ver > 0) {
        (void)std::snprintf(out->driver_version, sizeof(out->driver_version), "%d.%d",
                            driver_ver / 1000, (driver_ver % 1000) / 10);
    }
    copy_cstr(out->cpu_model, cpu_model);

    out->compute_major = static_cast<uint32_t>(cc_major);
    out->compute_minor = static_cast<uint32_t>(cc_minor);
    out->sm_count = sm_count;
    out->is_geforce = is_geforce ? 1U : 0U;
    out->is_desktop = is_desktop ? 1U : 0U;
    out->nvml_available = nvml_available ? 1U : 0U;
    out->gpu_numa_node = gpu_numa_node;
    out->numa_node_count = topo.numa_node_count;
    out->sm_clock_khz = sm_clock_khz;
    out->sm_clock_mhz = sm_clock_mhz;
    out->nvml_max_sm_clock_mhz = nvml_max_sm_clock.value_or(0U);
    out->nvml_active_sm_clock_mhz = nvml_active_sm_clock.value_or(0U);
    out->pcie_curr_gen = pcie_link.curr_gen;
    out->pcie_curr_width = pcie_link.curr_width;
    out->pcie_max_gen = pcie_link.max_gen;
    out->pcie_max_width = pcie_link.max_width;

    out->tier = static_cast<uint32_t>(tier_budget.tier);
    out->tier_default_profile = static_cast<uint32_t>(tier_budget.tier_default_profile);
    out->cpu_moe_capable = tier_budget.cpu_moe_capable ? 1U : 0U;
    out->green_ctx_enabled = tier_budget.green_ctx_enabled ? 1U : 0U;
    out->green_ctx_p0_sms = tier_budget.green_ctx_p0_sms;
    out->green_ctx_backfill_sms = tier_budget.green_ctx_backfill_sms;
    out->p2_quantum_us = tier_budget.p2_quantum_us;
    out->benchmarks_skipped = skip_benchmarks ? 1U : 0U;

    out->cpu_isa = static_cast<uint32_t>(to_wi_cpu_isa(cpu_isa));
    out->cpu_physical_cores = topo.physical_cores;
    out->cpu_p_cores = topo.p_cores;
    out->cpu_e_cores = topo.e_cores;
    const size_t worker_count =
        std::min<size_t>(topo.worker_cpu_ids.size(), static_cast<size_t>(WI_PROBER_MAX_WORKERS));
    out->cpu_worker_count = static_cast<uint32_t>(worker_count);
    out->cpu_is_hybrid = topo.is_hybrid ? 1U : 0U;
    for (size_t i = 0; i < worker_count; ++i) {
        out->worker_cpu_ids[i] = topo.worker_cpu_ids[i];
    }

    out->cma_nohugepage_required = host_mem.cma_nohugepage_required ? 1U : 0U;
    out->cgroup_limited = host_mem.cgroup.cgroup_limited ? 1U : 0U;
    out->l2_cache_bytes = l2_cache_bytes;
    out->vram_total_bytes = vram_total_bytes;
    out->vram_free_bytes = vram_free_bytes;
    out->vram_usable_bytes = tier_budget.vram_usable_bytes;
    out->desktop_reserve_bytes = desktop_reserve_bytes;
    out->va_scratch_bytes = tier_budget.va_scratch_bytes;
    out->cuda_graphs_pool_bytes = tier_budget.cuda_graphs_pool_bytes;
    out->cublaslt_workspaces_bytes = tier_budget.cublaslt_workspaces_bytes;
    out->base_runtime_overhead_bytes = tier_budget.base_runtime_overhead_bytes;
    out->vram_budget_for_arenas_bytes = tier_budget.vram_budget_for_arenas_bytes;
    out->cpu_llc_bytes = topo.cpu_llc_bytes;

    out->host_mem_total_bytes = host_mem.meminfo.mem_total_bytes;
    out->host_mem_available_bytes = host_mem.meminfo.mem_available_bytes;
    out->cma_total_bytes = host_mem.meminfo.cma_total_bytes;
    out->cma_free_bytes = host_mem.meminfo.cma_free_bytes;
    out->cgroup_limit_bytes = host_mem.cgroup.limit_bytes;
    out->cgroup_current_bytes = host_mem.cgroup.current_bytes;
    out->cgroup_inactive_file_bytes = host_mem.cgroup.inactive_file_bytes;
    out->cgroup_available_bytes = host_mem.cgroup.available_bytes;
    out->effective_host_total_bytes = host_mem.effective_host_total_bytes;
    out->effective_host_avail_bytes = host_mem.effective_host_avail_bytes;
    out->os_ram_reserve_bytes = host_mem.os_ram_reserve_bytes;
    out->max_pinned_ram_budget_bytes = host_mem.max_pinned_ram_budget_bytes;
    out->rlimit_memlock_bytes = host_mem.rlimit_memlock_bytes;
    out->vm_lck_bytes = host_mem.vm_lck_bytes;
    out->rlimit_memlock_remaining_bytes = host_mem.rlimit_memlock_remaining_bytes;
    out->max_mlock_budget_bytes = host_mem.max_mlock_budget_bytes;

    out->gddr7_bw_gbs = gddr7_bw_gbs;
    out->ddr_bw_gbs = ddr_bw_gbs;
    out->pcie_h2d_gbs = pcie_h2d_gbs;
    out->pcie_d2h_gbs = pcie_d2h_gbs;
    out->bf16_tflops = ceilings.bf16_tflops;
    out->fp8_tflops = ceilings.fp8_tflops;
    out->int8_tops = ceilings.int8_tops;
    out->nvfp4_tflops = ceilings.nvfp4_tflops;

    const auto t1 = std::chrono::steady_clock::now();
    out->probe_duration_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return WI_OK;
}

} // namespace

extern "C" wi_status_t wi_prober_run(const wi_prober_options_t* opts,
                                     wi_prober_result_t* out) noexcept {
    try {
        return run_prober_impl(opts, out);
    } catch (const std::bad_alloc&) {
        return WI_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WI_ERR_INTERNAL;
    }
}
