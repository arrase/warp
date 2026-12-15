#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "warpinfer.h"
#include "warpinfer/pinned_host_memory.hpp"
#include "warpinfer/vmm.hpp"
#include "warpinfer/vmm_arenas.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::cuda_check;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::ScopedCpuPin;

constexpr uint64_t kVmmBenchMaxPages = 8ULL;
constexpr auto kVmmWarmupMinDuration = std::chrono::milliseconds(100);

std::string format_vmm_error(wi_status_t status, const std::string& detail) {
    return detail.empty() ? std::string(wi_status_name(status)) : detail;
}

void vmm_check(wi_status_t status, const char* context) {
    if (status != WI_OK) {
        throw std::runtime_error(std::string(context) +
                                 " failed: " + std::string(wi_status_name(status)));
    }
}

class ScopedCudaStream {
  public:
    ScopedCudaStream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }

    ~ScopedCudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    [[nodiscard]] VmmStreamHandle handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(stream_);
    }

  private:
    cudaStream_t stream_ = nullptr;
};

class ScopedStreamRegistration {
  public:
    ScopedStreamRegistration(StreamQuiescer& quiescer, VmmStreamHandle stream)
        : quiescer_(quiescer), stream_(stream) {
        vmm_check(quiescer_.register_stream(stream_), "StreamQuiescer::register_stream");
    }

    ~ScopedStreamRegistration() noexcept { (void)quiescer_.unregister_stream(stream_); }

    ScopedStreamRegistration(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration& operator=(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration(ScopedStreamRegistration&&) = delete;
    ScopedStreamRegistration& operator=(ScopedStreamRegistration&&) = delete;

  private:
    StreamQuiescer& quiescer_;
    VmmStreamHandle stream_ = nullptr;
};

class ScopedRawVmmSlot {
  public:
    ScopedRawVmmSlot(const VmmDriverOps& ops, PhysicalPageReservoir& reservoir)
        : ops_(ops), reservoir_(reservoir) {
        vmm_check(ops_.mem_address_reserve(ops_.ctx, kVmmPageBytes, kVmmPageBytes, &va_),
                  "cuMemAddressReserve");
        auto phys_res = reservoir_.acquire_page();
        if (!phys_res.ok()) {
            (void)ops_.mem_address_free(ops_.ctx, va_, kVmmPageBytes);
            va_ = 0ULL;
            throw std::runtime_error("PhysicalPageReservoir::acquire_page failed: " +
                                     format_vmm_error(phys_res.status, phys_res.error));
        }
        phys_ = *phys_res.value;
    }

    ~ScopedRawVmmSlot() noexcept {
        if (va_ != 0ULL) {
            if (mapped_) {
                (void)ops_.mem_unmap(ops_.ctx, va_, kVmmPageBytes);
                mapped_ = false;
            }
            (void)ops_.mem_address_free(ops_.ctx, va_, kVmmPageBytes);
            va_ = 0ULL;
        }
        if (phys_ != 0ULL) {
            (void)reservoir_.release_page(phys_);
            phys_ = 0ULL;
        }
    }

    ScopedRawVmmSlot(const ScopedRawVmmSlot&) = delete;
    ScopedRawVmmSlot& operator=(const ScopedRawVmmSlot&) = delete;
    ScopedRawVmmSlot(ScopedRawVmmSlot&&) = delete;
    ScopedRawVmmSlot& operator=(ScopedRawVmmSlot&&) = delete;

    void map_rw() { vmm_check(raw_map_and_set_access(), "cuMemMap+cuMemSetAccess"); }

    void unmap() { vmm_check(raw_unmap(), "cuMemUnmap"); }

    [[nodiscard]] wi_status_t raw_map_and_set_access() noexcept {
        if (const wi_status_t map_st = ops_.mem_map(ops_.ctx, va_, kVmmPageBytes, 0U, phys_);
            map_st != WI_OK) {
            return map_st;
        }
        mapped_ = true;
        return ops_.mem_set_access(ops_.ctx, ops_.device_index, va_, kVmmPageBytes,
                                   VmmAccessProt::ReadWrite);
    }

    [[nodiscard]] wi_status_t raw_unmap() noexcept {
        const wi_status_t unmap_st = ops_.mem_unmap(ops_.ctx, va_, kVmmPageBytes);
        if (unmap_st == WI_OK) {
            mapped_ = false;
        }
        return unmap_st;
    }

  private:
    const VmmDriverOps& ops_;
    PhysicalPageReservoir& reservoir_;
    VmmDevicePtr va_ = 0ULL;
    VmmPhysHandle phys_ = 0ULL;
    bool mapped_ = false;
};

BenchCase make_vmm_case(std::string id, const std::vector<double>& samples,
                        double pinned_ram_peak_mib, const CaseTelemetry& telemetry) {
    BenchCase bench_case;
    bench_case.id = std::move(id);
    bench_case.level = "L1";
    bench_case.suite = "vmm";
    bench_case.metric = bench_case.id;
    bench_case.unit = "us";
    bench_case.direction = "lower_is_better";
    bench_case.stats = compute_stats(samples);
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = pinned_ram_peak_mib;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.sla_limit = std::nullopt;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

BenchCase run_vmm_unmap_case(const GpuBenchContext& ctx, const VmmDriverOps& ops,
                             PhysicalPageReservoir& reservoir, const VmmBenchOptions& options) {
    ScopedRawVmmSlot slot(ops, reservoir);
    slot.map_rw();

    BenchSampleWindow window(ctx);
    const auto warmup_deadline = std::chrono::steady_clock::now() + kVmmWarmupMinDuration;
    for (int i = 0; i < options.warmup || std::chrono::steady_clock::now() < warmup_deadline; ++i) {
        slot.unmap();
        slot.map_rw();
    }

    PinnedHostMemory::global().reset_peak();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const wi_status_t st = slot.raw_unmap();
        const auto t1 = std::chrono::steady_clock::now();
        vmm_check(st, "cuMemUnmap");
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        slot.map_rw();
    }
    window.sample_peak();

    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    const CaseTelemetry telemetry = window.finish();
    return make_vmm_case("vmm_unmap_2m", samples, pinned_mib, telemetry);
}

BenchCase run_vmm_map_set_access_case(const GpuBenchContext& ctx, const VmmDriverOps& ops,
                                      PhysicalPageReservoir& reservoir,
                                      const VmmBenchOptions& options) {
    ScopedRawVmmSlot slot(ops, reservoir);

    BenchSampleWindow window(ctx);
    const auto warmup_deadline = std::chrono::steady_clock::now() + kVmmWarmupMinDuration;
    for (int i = 0; i < options.warmup || std::chrono::steady_clock::now() < warmup_deadline; ++i) {
        slot.map_rw();
        slot.unmap();
    }

    PinnedHostMemory::global().reset_peak();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const wi_status_t st = slot.raw_map_and_set_access();
        const auto t1 = std::chrono::steady_clock::now();
        vmm_check(st, "cuMemMap+cuMemSetAccess");
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if ((i + 1) == options.iters) {
            window.sample_peak();
        }
        slot.unmap();
    }

    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    const CaseTelemetry telemetry = window.finish();
    return make_vmm_case("vmm_map_set_access_2m", samples, pinned_mib, telemetry);
}

BenchCase run_vmm_remap_case(const GpuBenchContext& ctx, PhysicalPageReservoir& reservoir,
                             StreamQuiescer& quiescer, const VmmBenchOptions& options) {
    const VirtualArenaConfig arena_cfg{
        .virtual_bytes = kVmmPageBytes,
        .trailing_guard_pages = 1U,
        .internal_guard_pages = {},
    };
    auto arena_res = VirtualArena::create(reservoir, quiescer, arena_cfg);
    if (!arena_res.ok()) {
        throw std::runtime_error("VirtualArena::create failed: " +
                                 format_vmm_error(arena_res.status, arena_res.error));
    }
    VirtualArena arena = std::move(*arena_res.value);
    vmm_check(arena.map_page(0U), "VirtualArena::map_page");
    // Pre-warm a second physical page in the LIFO pool so replace_page(0) benchmarks steady-state
    // TLB-warm remapping (Quiesce -> Unmap(A) -> Map(B) -> SetAccess(RW)) without cuMemCreate.
    vmm_check(reservoir.reserve_pages(2U), "PhysicalPageReservoir::reserve_pages");

    BenchSampleWindow window(ctx);
    const auto warmup_deadline = std::chrono::steady_clock::now() + kVmmWarmupMinDuration;
    for (int i = 0; i < options.warmup || std::chrono::steady_clock::now() < warmup_deadline; ++i) {
        vmm_check(arena.replace_page(0U), "VirtualArena::replace_page");
    }

    PinnedHostMemory::global().reset_peak();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const wi_status_t st = arena.replace_page(0U);
        const auto t1 = std::chrono::steady_clock::now();
        vmm_check(st, "VirtualArena::replace_page");
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    window.sample_peak();

    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    const CaseTelemetry telemetry = window.finish();
    return make_vmm_case("vmm_remap_2m", samples, pinned_mib, telemetry);
}

} // namespace

BenchResult run_vmm_bench(const VmmBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }

    const GpuBenchContext ctx(options.device_index);
    const ScopedCpuPin cpu_pin(ctx.probe_res);
    BenchResult result = ctx.make_result();
    result.cases.reserve(3U);

    auto ops_res = make_cuda_vmm_driver_ops(options.device_index);
    if (!ops_res.ok()) {
        throw std::runtime_error("make_cuda_vmm_driver_ops failed: " +
                                 format_vmm_error(ops_res.status, ops_res.error));
    }
    const VmmDriverOps ops = *ops_res.value;

    const ScopedCudaStream stream;
    const PhysicalPageReservoirConfig reservoir_cfg{
        .max_pages = kVmmBenchMaxPages,
        .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
        .pinned_mmu_vram_bytes_provider = {},
        .init_stream = stream.handle(),
    };
    auto reservoir_res = PhysicalPageReservoir::create(ops, reservoir_cfg);
    if (!reservoir_res.ok()) {
        throw std::runtime_error("PhysicalPageReservoir::create failed: " +
                                 format_vmm_error(reservoir_res.status, reservoir_res.error));
    }
    const std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*reservoir_res.value);

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration stream_reg(quiescer, stream.handle());

    result.cases.push_back(run_vmm_unmap_case(ctx, ops, *reservoir, options));
    result.cases.push_back(run_vmm_map_set_access_case(ctx, ops, *reservoir, options));
    result.cases.push_back(run_vmm_remap_case(ctx, *reservoir, quiescer, options));

    finalize_result_telemetry(result);
    return result;
}

} // namespace warpinfer
