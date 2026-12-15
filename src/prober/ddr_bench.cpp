#include "warpinfer/cpu_topology.hpp"

#include "warpinfer/host_memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>
#include <pthread.h>
#include <sched.h>
#include <span>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace warpinfer {
namespace {

constexpr uint64_t kMinWorkingSetBytes = 64ULL * kMiB;
constexpr uint64_t kMaxWorkingSetBytes = 256ULL * kMiB;
constexpr size_t kChunkBytes = 128U;
constexpr size_t kDynamicChunkBytes = static_cast<size_t>(kMiB);
constexpr size_t kMinDynamicBytesPerWorker = 2U * kDynamicChunkBytes;
constexpr size_t kTimedPasses = 4U;

class ScopedMmap {
  public:
    explicit ScopedMmap(size_t size_bytes) noexcept : size_(size_bytes) {
        if (size_bytes == 0U) {
            return;
        }
        void* const mapped =
            ::mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            ptr_ = static_cast<std::byte*>(mapped);
        }
    }

    ~ScopedMmap() noexcept {
        if (ptr_ != nullptr) {
            (void)::munmap(ptr_, size_);
        }
    }

    ScopedMmap(const ScopedMmap&) = delete;
    ScopedMmap& operator=(const ScopedMmap&) = delete;
    ScopedMmap(ScopedMmap&&) = delete;
    ScopedMmap& operator=(ScopedMmap&&) = delete;

    [[nodiscard]] bool valid() const noexcept { return ptr_ != nullptr; }
    [[nodiscard]] std::byte* data() const noexcept { return ptr_; }

  private:
    std::byte* ptr_ = nullptr;
    size_t size_ = 0U;
};

void pin_current_thread(uint32_t cpu_id) noexcept {
    if (cpu_id < static_cast<uint32_t>(CPU_SETSIZE)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        return;
    }

    const size_t num_cpus = static_cast<size_t>(cpu_id) + 1U;
    cpu_set_t* set = CPU_ALLOC(num_cpus);
    if (set == nullptr) {
        return;
    }
    const size_t set_bytes = CPU_ALLOC_SIZE(num_cpus);
    CPU_ZERO_S(set_bytes, set);
    CPU_SET_S(cpu_id, set_bytes, set);
    (void)::pthread_setaffinity_np(::pthread_self(), set_bytes, set);
    CPU_FREE(set);
}

__m128i load_vec128(const std::byte* ptr) noexcept {
    __m128i vec{};
    std::memcpy(&vec, ptr, sizeof(vec));
    return vec;
}

uint64_t stream_read_sse2(const std::byte* ptr, size_t num_bytes) noexcept {
    constexpr size_t kVecBytes = sizeof(__m128i);
    __m128i acc0 = _mm_setzero_si128();
    __m128i acc1 = _mm_setzero_si128();
    __m128i acc2 = _mm_setzero_si128();
    __m128i acc3 = _mm_setzero_si128();

    for (size_t off = 0; off + kChunkBytes <= num_bytes; off += kChunkBytes) {
        acc0 = _mm_xor_si128(acc0, load_vec128(ptr + off));
        acc1 = _mm_xor_si128(acc1, load_vec128(ptr + off + kVecBytes));
        acc2 = _mm_xor_si128(acc2, load_vec128(ptr + off + (2U * kVecBytes)));
        acc3 = _mm_xor_si128(acc3, load_vec128(ptr + off + (3U * kVecBytes)));
        acc0 = _mm_xor_si128(acc0, load_vec128(ptr + off + (4U * kVecBytes)));
        acc1 = _mm_xor_si128(acc1, load_vec128(ptr + off + (5U * kVecBytes)));
        acc2 = _mm_xor_si128(acc2, load_vec128(ptr + off + (6U * kVecBytes)));
        acc3 = _mm_xor_si128(acc3, load_vec128(ptr + off + (7U * kVecBytes)));
    }

    const __m128i combined = _mm_xor_si128(_mm_xor_si128(acc0, acc1), _mm_xor_si128(acc2, acc3));
    const auto hi = _mm_srli_si128(combined, 8);
    const __m128i folded = _mm_xor_si128(combined, hi);
    return static_cast<uint64_t>(_mm_cvtsi128_si64(folded));
}

inline void do_not_optimize(uint64_t value) noexcept {
    __asm__ __volatile__("" : : "r"(value) : "memory");
}

struct WorkerSlice {
    size_t offset = 0U;
    size_t size = 0U;
};

struct WorkerPartition {
    std::vector<WorkerSlice> slices;
    size_t total_bytes = 0U;
};

WorkerPartition build_worker_slices(size_t num_workers, size_t total_units, size_t granularity) {
    const size_t base_units = total_units / num_workers;
    const size_t remainder_units = total_units % num_workers;
    WorkerPartition partition;
    partition.slices.resize(num_workers);
    size_t running_offset = 0U;
    for (size_t i = 0; i < num_workers; ++i) {
        const size_t slice_size = (base_units + (i < remainder_units ? 1U : 0U)) * granularity;
        partition.slices[i] = WorkerSlice{.offset = running_offset, .size = slice_size};
        running_offset += slice_size;
    }
    partition.total_bytes = running_offset;
    return partition;
}

void first_touch_range(std::byte* base_bytes, size_t offset, size_t size, size_t seed) noexcept {
    constexpr auto kPageBytes = static_cast<size_t>(kPageAlign4K);
    std::byte* const slice_bytes = base_bytes + offset;
    for (size_t off = 0; off < size; off += kPageBytes) {
        const auto pattern = static_cast<uint64_t>(offset + off + seed + 1U);
        std::memcpy(slice_bytes + off, &pattern, sizeof(pattern));
    }
}

struct PhaseTimer {
    PhaseTimer(std::array<double, kTimedPasses>& durations,
               std::atomic<size_t>* chunk_cursor) noexcept
        : pass_durations_s(&durations), next_chunk(chunk_cursor) {}

    std::array<double, kTimedPasses>* pass_durations_s = nullptr;
    std::atomic<size_t>* next_chunk = nullptr;
    std::chrono::steady_clock::time_point pass_start;
    size_t barrier_phase = 0U;

    void operator()() noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (barrier_phase >= 2U && barrier_phase < 2U + kTimedPasses) {
            (*pass_durations_s)[barrier_phase - 2U] =
                std::chrono::duration<double>(now - pass_start).count();
        }
        if (barrier_phase >= 1U && barrier_phase < 1U + kTimedPasses) {
            pass_start = now;
        }
        if (next_chunk != nullptr && barrier_phase < 1U + kTimedPasses) {
            next_chunk->store(0U);
        }
        ++barrier_phase;
    }
};

template <typename CompletionFn>
void run_static_ddr_worker(size_t idx, uint32_t cpu_id, WorkerSlice slice, std::byte* base_bytes,
                           std::barrier<CompletionFn>& sync_point) {
    pin_current_thread(cpu_id);
    first_touch_range(base_bytes, slice.offset, slice.size, idx);

    const std::byte* const slice_bytes = base_bytes + slice.offset;

    sync_point.arrive_and_wait();
    do_not_optimize(stream_read_sse2(slice_bytes, slice.size));
    sync_point.arrive_and_wait();

    for (size_t pass = 0; pass < kTimedPasses; ++pass) {
        do_not_optimize(stream_read_sse2(slice_bytes, slice.size));
        sync_point.arrive_and_wait();
    }
}

uint64_t scan_dynamic_pass(const std::byte* base_bytes, size_t chunk_count,
                           std::atomic<size_t>& next_chunk) noexcept {
    uint64_t acc = 0ULL;
    for (;;) {
        const size_t chunk = next_chunk.fetch_add(1U);
        if (chunk >= chunk_count) {
            break;
        }
        acc ^= stream_read_sse2(base_bytes + (chunk * kDynamicChunkBytes), kDynamicChunkBytes);
    }
    return acc;
}

struct DynamicDdrContext {
    size_t chunk_count = 0U;
    std::atomic<size_t> touch_cursor{0U};
    std::atomic<size_t> pass_cursor{0U};
    std::byte* base_bytes = nullptr;
};

template <typename CompletionFn>
void run_dynamic_ddr_worker(size_t idx, uint32_t cpu_id, DynamicDdrContext& ctx,
                            std::barrier<CompletionFn>& sync_point) {
    pin_current_thread(cpu_id);

    for (;;) {
        const size_t chunk = ctx.touch_cursor.fetch_add(1U);
        if (chunk >= ctx.chunk_count) {
            break;
        }
        first_touch_range(ctx.base_bytes, chunk * kDynamicChunkBytes, kDynamicChunkBytes, idx);
    }

    sync_point.arrive_and_wait();
    do_not_optimize(scan_dynamic_pass(ctx.base_bytes, ctx.chunk_count, ctx.pass_cursor));
    sync_point.arrive_and_wait();

    for (size_t pass = 0; pass < kTimedPasses; ++pass) {
        do_not_optimize(scan_dynamic_pass(ctx.base_bytes, ctx.chunk_count, ctx.pass_cursor));
        sync_point.arrive_and_wait();
    }
}

template <typename CompletionFn> class BarrierDropGuard {
  public:
    BarrierDropGuard(std::barrier<CompletionFn>& sync_point, size_t total) noexcept
        : sync_point_(&sync_point), total_(total) {}

    ~BarrierDropGuard() noexcept {
        if (sync_point_ == nullptr) {
            return;
        }
        for (size_t remaining = spawned_; remaining < total_; ++remaining) {
            sync_point_->arrive_and_drop();
        }
    }

    BarrierDropGuard(const BarrierDropGuard&) = delete;
    BarrierDropGuard& operator=(const BarrierDropGuard&) = delete;
    BarrierDropGuard(BarrierDropGuard&&) = delete;
    BarrierDropGuard& operator=(BarrierDropGuard&&) = delete;

    void mark_spawned() noexcept { ++spawned_; }
    void dismiss() noexcept { sync_point_ = nullptr; }

  private:
    std::barrier<CompletionFn>* sync_point_ = nullptr;
    size_t spawned_ = 0U;
    size_t total_ = 0U;
};

template <typename SpawnFn, typename CompletionFn>
void run_worker_pool(size_t num_workers, std::barrier<CompletionFn>& sync_point,
                     SpawnFn&& spawn_worker) {
    std::vector<std::jthread> workers;
    workers.reserve(num_workers);
    BarrierDropGuard drop_guard(sync_point, num_workers);
    for (size_t idx = 0; idx < num_workers; ++idx) {
        workers.emplace_back(spawn_worker(idx));
        drop_guard.mark_spawned();
    }
    drop_guard.dismiss();
}

} // namespace

uint64_t compute_ddr_bench_working_set_bytes(uint64_t cpu_llc_bytes,
                                             uint64_t effective_host_avail_bytes) noexcept {
    const uint64_t upper = std::min(
        kMaxWorkingSetBytes, align_down_u64(effective_host_avail_bytes / 8ULL, kHugePageAlign2M));
    if (upper < kHugePageAlign2M) {
        return 0ULL;
    }
    const uint64_t lo = std::min(kMinWorkingSetBytes, upper);
    const uint64_t target = (cpu_llc_bytes > kMaxWorkingSetBytes / 3ULL)
                                ? kMaxWorkingSetBytes
                                : align_up_u64(cpu_llc_bytes * 3ULL, kHugePageAlign2M);
    return std::clamp(target, lo, upper);
}

double measure_cpu_ddr_bw_gbs(std::span<const uint32_t> worker_cpu_ids, uint64_t cpu_llc_bytes,
                              uint64_t effective_host_avail_bytes,
                              uint64_t working_set_override_bytes, uint32_t numa_node_count) {
    if (worker_cpu_ids.empty()) {
        return 0.0;
    }

    const uint64_t working_set_bytes =
        (working_set_override_bytes > 0ULL)
            ? working_set_override_bytes
            : compute_ddr_bench_working_set_bytes(cpu_llc_bytes, effective_host_avail_bytes);
    if (working_set_bytes < kChunkBytes) {
        return 0.0;
    }

    const size_t num_workers = worker_cpu_ids.size();
    const auto alloc_bytes = static_cast<size_t>(working_set_bytes);
    const bool use_dynamic_chunks = numa_node_count <= 1U && num_workers > 1U &&
                                    alloc_bytes >= num_workers * kMinDynamicBytesPerWorker;

    ScopedMmap mapping(alloc_bytes);
    if (!mapping.valid()) {
        return 0.0;
    }

    std::byte* const base_bytes = mapping.data();
    std::array<double, kTimedPasses> pass_durations_s{};
    size_t measured_bytes = 0U;

    if (use_dynamic_chunks) {
        const size_t chunk_count = alloc_bytes / kDynamicChunkBytes;
        measured_bytes = chunk_count * kDynamicChunkBytes;
        DynamicDdrContext ctx{
            .chunk_count = chunk_count,
            .base_bytes = base_bytes,
        };
        std::barrier<PhaseTimer> sync_point(static_cast<std::ptrdiff_t>(num_workers),
                                            PhaseTimer(pass_durations_s, &ctx.pass_cursor));
        run_worker_pool(num_workers, sync_point, [worker_cpu_ids, &ctx, &sync_point](size_t idx) {
            const uint32_t cpu_id = worker_cpu_ids[idx];
            return [&ctx, &sync_point, idx, cpu_id] {
                run_dynamic_ddr_worker(idx, cpu_id, ctx, sync_point);
            };
        });
    } else {
        constexpr auto kPageBytes = static_cast<size_t>(kPageAlign4K);
        const size_t granularity =
            (alloc_bytes >= num_workers * kPageBytes) ? kPageBytes : kChunkBytes;
        const size_t total_units = alloc_bytes / granularity;
        if (total_units == 0U) {
            return 0.0;
        }
        const WorkerPartition partition =
            build_worker_slices(num_workers, total_units, granularity);
        measured_bytes = partition.total_bytes;
        std::barrier<PhaseTimer> sync_point(static_cast<std::ptrdiff_t>(num_workers),
                                            PhaseTimer(pass_durations_s, nullptr));
        run_worker_pool(num_workers, sync_point,
                        [worker_cpu_ids, &partition, base_bytes, &sync_point](size_t idx) {
                            const uint32_t cpu_id = worker_cpu_ids[idx];
                            const WorkerSlice slice = partition.slices[idx];
                            return [base_bytes, &sync_point, idx, cpu_id, slice] {
                                run_static_ddr_worker(idx, cpu_id, slice, base_bytes, sync_point);
                            };
                        });
    }

    std::ranges::sort(pass_durations_s);
    const double median_s = (pass_durations_s[1] + pass_durations_s[2]) * 0.5;
    if (median_s <= 0.0) {
        return 0.0;
    }
    return (static_cast<double>(measured_bytes) / median_s) / 1e9;
}

} // namespace warpinfer
