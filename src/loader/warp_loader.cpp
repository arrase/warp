#include "warpinfer/warp_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

std::string cuda_error_msg(std::string_view context, cudaError_t err) {
    return std::string(context) + ": " + cudaGetErrorString(err);
}

size_t default_stream_threads() noexcept {
    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0U) {
        return 4U;
    }
    return static_cast<size_t>(std::clamp(hw, 1U, 8U));
}

std::byte* align_ptr_up(void* raw, size_t alignment) noexcept {
    const auto base_addr = reinterpret_cast<uintptr_t>(raw);
    const auto aligned_addr = static_cast<uintptr_t>(round_up_u64(base_addr, alignment));
    return static_cast<std::byte*>(raw) + static_cast<size_t>(aligned_addr - base_addr);
}

// Double-buffered pinned staging state (1 non-blocking stream, 2 events, 2 4 KiB-aligned slots).
struct StagingWorkerState {
    cudaStream_t stream = nullptr;
    std::array<cudaEvent_t, 2> events{nullptr, nullptr};
    std::array<void*, 2> raw_slots{nullptr, nullptr};
    std::array<std::byte*, 2> aligned_slots{nullptr, nullptr};

    StagingWorkerState() = default;
    ~StagingWorkerState() { reset(); }

    StagingWorkerState(const StagingWorkerState&) = delete;
    StagingWorkerState& operator=(const StagingWorkerState&) = delete;

    StagingWorkerState(StagingWorkerState&& other) noexcept
        : stream(other.stream), events(other.events), raw_slots(other.raw_slots),
          aligned_slots(other.aligned_slots) {
        other.stream = nullptr;
        other.events.fill(nullptr);
        other.raw_slots.fill(nullptr);
        other.aligned_slots.fill(nullptr);
    }

    StagingWorkerState& operator=(StagingWorkerState&& other) noexcept {
        if (this != &other) {
            reset();
            stream = other.stream;
            events = other.events;
            raw_slots = other.raw_slots;
            aligned_slots = other.aligned_slots;
            other.stream = nullptr;
            other.events.fill(nullptr);
            other.raw_slots.fill(nullptr);
            other.aligned_slots.fill(nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        for (void*& slot : raw_slots) {
            if (slot != nullptr) {
                (void)cudaFreeHost(slot);
                slot = nullptr;
            }
        }
        aligned_slots.fill(nullptr);
        for (cudaEvent_t& ev : events) {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    [[nodiscard]] static Result<StagingWorkerState> create(size_t slot_bytes,
                                                           size_t num_slots = 2U) {
        if (slot_bytes == 0U || num_slots == 0U || num_slots > 2U ||
            slot_bytes > std::numeric_limits<size_t>::max() - kWarpAlign4K) {
            return Result<StagingWorkerState>::failure("invalid staging slot_bytes");
        }
        StagingWorkerState state;
        const cudaError_t s_err = cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking);
        if (s_err != cudaSuccess) {
            return Result<StagingWorkerState>::failure(
                cuda_error_msg("cudaStreamCreateWithFlags failed", s_err));
        }
        for (size_t s = 0; s < num_slots; ++s) {
            const cudaError_t e_err =
                cudaEventCreateWithFlags(&state.events[s], cudaEventDisableTiming);
            if (e_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    cuda_error_msg("cudaEventCreateWithFlags failed", e_err));
            }
            void* raw = nullptr;
            const cudaError_t h_err = cudaHostAlloc(&raw, slot_bytes, cudaHostAllocPortable);
            if (h_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    cuda_error_msg("cudaHostAlloc failed", h_err));
            }
            if ((reinterpret_cast<uintptr_t>(raw) % kWarpAlign4K) == 0U) {
                state.raw_slots[s] = raw;
                state.aligned_slots[s] = static_cast<std::byte*>(raw);
            } else {
                (void)cudaFreeHost(raw);
                void* fallback_raw = nullptr;
                const cudaError_t fb_err =
                    cudaHostAlloc(&fallback_raw, slot_bytes + kWarpAlign4K, cudaHostAllocPortable);
                if (fb_err != cudaSuccess) {
                    return Result<StagingWorkerState>::failure(
                        cuda_error_msg("cudaHostAlloc failed", fb_err));
                }
                state.raw_slots[s] = fallback_raw;
                state.aligned_slots[s] = align_ptr_up(fallback_raw, kWarpAlign4K);
            }
        }
        return Result<StagingWorkerState>::success(std::move(state));
    }
};

constexpr size_t kHostCopyTaskBytes = 8ULL * 1024ULL * 1024ULL;

struct PlannedTensor {
    const TensorInfo* info = nullptr;
    std::span<const std::byte> src_bytes;
    size_t shard_index = 0;
    TensorPlacement placement = TensorPlacement::Skip;
    uint64_t arena_offset = 0;
};

struct StagedTensorPlan {
    std::vector<PlannedTensor> tensors;
    uint64_t vram_total = 0;
    uint64_t portable_total = 0;
    uint64_t mapped_total = 0;
    uint64_t max_vram_tensor_bytes = 0;
    StagedSafetensorsStats stats{};
};

struct HostCopyTask {
    const std::byte* src = nullptr;
    std::byte* dst = nullptr;
    size_t len = 0;
    size_t host_tensor_idx = 0;
};

bool advance_arena_offset(uint64_t& running_total, uint64_t tensor_bytes,
                          uint64_t& out_offset) noexcept {
    if (running_total > std::numeric_limits<uint64_t>::max() - (kWarpPlaneAlign - 1ULL)) {
        return false;
    }
    const uint64_t aligned = round_up_u64(running_total, kWarpPlaneAlign);
    if (tensor_bytes > std::numeric_limits<uint64_t>::max() - aligned) {
        return false;
    }
    out_offset = aligned;
    running_total = aligned + tensor_bytes;
    return true;
}

Result<StagedTensorPlan> plan_staged_tensors(const SafetensorsCheckpoint& checkpoint,
                                             const TensorPlacementFn& route) {
    StagedTensorPlan plan;
    const auto& names = checkpoint.tensor_names();
    plan.tensors.reserve(names.size());

    for (const std::string& name : names) {
        const TensorInfo* info = checkpoint.find(name);
        if (info == nullptr) {
            return Result<StagedTensorPlan>::failure("tensor missing in checkpoint: '" + name +
                                                     "'");
        }
        const TensorPlacement placement = route(*info);
        if (placement == TensorPlacement::Skip) {
            plan.stats.skipped_tensors += 1U;
            plan.stats.skipped_bytes += info->nbytes;
            continue;
        }
        auto bytes_res = checkpoint.tensor_bytes(name);
        if (!bytes_res.ok()) {
            return Result<StagedTensorPlan>::failure(std::move(bytes_res.error));
        }
        plan.tensors.push_back(PlannedTensor{
            .info = info,
            .src_bytes = *bytes_res.value,
            .shard_index = checkpoint.tensor_shard_index(name),
            .placement = placement,
            .arena_offset = 0U,
        });
    }

    std::ranges::sort(plan.tensors, [](const PlannedTensor& a, const PlannedTensor& b) {
        if (a.shard_index != b.shard_index) {
            return a.shard_index < b.shard_index;
        }
        if (a.info->data_offset != b.info->data_offset) {
            return a.info->data_offset < b.info->data_offset;
        }
        return a.info->name < b.info->name;
    });

    for (PlannedTensor& item : plan.tensors) {
        switch (item.placement) {
        case TensorPlacement::Vram:
            if (!advance_arena_offset(plan.vram_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("VRAM arena size overflow");
            }
            plan.max_vram_tensor_bytes = std::max(plan.max_vram_tensor_bytes, item.info->nbytes);
            plan.stats.vram_tensors += 1U;
            plan.stats.vram_bytes += item.info->nbytes;
            break;
        case TensorPlacement::PinnedHostPortable:
            if (!advance_arena_offset(plan.portable_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("PinnedHostPortable arena size overflow");
            }
            plan.stats.pinned_portable_tensors += 1U;
            plan.stats.pinned_portable_bytes += item.info->nbytes;
            break;
        case TensorPlacement::PinnedHostMapped:
            if (!advance_arena_offset(plan.mapped_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("PinnedHostMapped arena size overflow");
            }
            plan.stats.pinned_mapped_tensors += 1U;
            plan.stats.pinned_mapped_bytes += item.info->nbytes;
            break;
        case TensorPlacement::Skip:
            break;
        }
    }

    return Result<StagedTensorPlan>::success(std::move(plan));
}

Result<bool> stream_vram_tensors(const SafetensorsCheckpoint& checkpoint,
                                 std::span<const PlannedTensor> planned,
                                 uint64_t max_vram_tensor_bytes, size_t staging_slot_bytes,
                                 bool advise_dontneed, void* vram_base, size_t& madvise_calls) {
    std::optional<StagingWorkerState> worker;
    size_t vram_slot_bytes = 0;
    size_t num_slots = 1U;

    if (max_vram_tensor_bytes > 0U) {
        vram_slot_bytes =
            static_cast<size_t>(std::min<uint64_t>(staging_slot_bytes, max_vram_tensor_bytes));
        uint64_t total_chunks = 0;
        for (const PlannedTensor& item : planned) {
            if (item.placement == TensorPlacement::Vram && !item.src_bytes.empty()) {
                total_chunks += (item.src_bytes.size() + vram_slot_bytes - 1ULL) / vram_slot_bytes;
                if (total_chunks >= 2ULL) {
                    break;
                }
            }
        }
        num_slots = (total_chunks <= 1ULL) ? 1U : 2U;
        auto worker_res = StagingWorkerState::create(vram_slot_bytes, num_slots);
        if (!worker_res.ok()) {
            return Result<bool>::failure(std::move(worker_res.error));
        }
        worker.emplace(std::move(*worker_res.value));
    }

    std::array<bool, 2> pending{false, false};
    size_t turn = 0;

    for (const PlannedTensor& item : planned) {
        if (item.placement != TensorPlacement::Vram) {
            continue;
        }

        if (!item.src_bytes.empty()) {
            auto* const dst_vram = static_cast<std::byte*>(vram_base) + item.arena_offset;
            uint64_t copied = 0;
            while (copied < item.src_bytes.size()) {
                const size_t s = turn;
                if (num_slots > 1U) {
                    turn ^= 1U;
                }

                if (pending[s]) {
                    const cudaError_t ev_err = cudaEventSynchronize(worker->events[s]);
                    if (ev_err != cudaSuccess) {
                        return Result<bool>::failure(
                            cuda_error_msg("cudaEventSynchronize failed", ev_err));
                    }
                    pending[s] = false;
                }

                const auto chunk = static_cast<size_t>(
                    std::min<uint64_t>(vram_slot_bytes, item.src_bytes.size() - copied));
                std::memcpy(worker->aligned_slots[s], item.src_bytes.data() + copied, chunk);

                const cudaError_t copy_err =
                    cudaMemcpyAsync(dst_vram + copied, worker->aligned_slots[s], chunk,
                                    cudaMemcpyHostToDevice, worker->stream);
                if (copy_err != cudaSuccess) {
                    return Result<bool>::failure(
                        cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
                }
                const cudaError_t rec_err = cudaEventRecord(worker->events[s], worker->stream);
                if (rec_err != cudaSuccess) {
                    return Result<bool>::failure(cuda_error_msg("cudaEventRecord failed", rec_err));
                }
                pending[s] = true;
                copied += chunk;
            }
        }

        if (advise_dontneed) {
            checkpoint.advise_dontneed(item.info->name);
            madvise_calls += 1U;
        }
    }

    if (worker.has_value()) {
        const cudaError_t sync_err = cudaStreamSynchronize(worker->stream);
        if (sync_err != cudaSuccess) {
            return Result<bool>::failure(cuda_error_msg("cudaStreamSynchronize failed", sync_err));
        }
    }

    return Result<bool>::success(true);
}

void copy_host_arena_parallel(const SafetensorsCheckpoint& checkpoint,
                              std::span<const PlannedTensor> planned, std::byte* portable_base,
                              std::byte* mapped_base, bool advise_dontneed, size_t& madvise_calls) {
    std::vector<const PlannedTensor*> host_tensors;
    host_tensors.reserve(planned.size());
    for (const PlannedTensor& item : planned) {
        if (item.placement == TensorPlacement::PinnedHostPortable ||
            item.placement == TensorPlacement::PinnedHostMapped) {
            host_tensors.push_back(&item);
        }
    }
    if (host_tensors.empty()) {
        return;
    }

    std::unique_ptr<std::atomic<size_t>[]> remaining;
    if (advise_dontneed) {
        remaining = std::make_unique<std::atomic<size_t>[]>(host_tensors.size());
    }

    std::vector<HostCopyTask> tasks;
    tasks.reserve(host_tensors.size());

    for (size_t t = 0; t < host_tensors.size(); ++t) {
        const PlannedTensor& item = *host_tensors[t];
        if (item.src_bytes.empty()) {
            if (advise_dontneed) {
                checkpoint.advise_dontneed(item.info->name);
            }
            continue;
        }
        std::byte* const dst_base =
            (item.placement == TensorPlacement::PinnedHostPortable) ? portable_base : mapped_base;
        const size_t nbytes = item.src_bytes.size();
        size_t chunks = 0;
        for (size_t off = 0; off < nbytes;) {
            const size_t chunk = std::min<size_t>(kHostCopyTaskBytes, nbytes - off);
            tasks.push_back(HostCopyTask{
                .src = item.src_bytes.data() + off,
                .dst = dst_base + item.arena_offset + off,
                .len = chunk,
                .host_tensor_idx = t,
            });
            off += chunk;
            chunks += 1U;
        }
        if (remaining) {
            remaining[t].store(chunks, std::memory_order_relaxed);
        }
    }

    if (!tasks.empty()) {
        const size_t num_workers = std::min<size_t>(default_stream_threads(), tasks.size());
        std::atomic<size_t> next_task{0};

        auto run_worker = [&] {
            for (;;) {
                const size_t idx = next_task.fetch_add(1U, std::memory_order_relaxed);
                if (idx >= tasks.size()) {
                    break;
                }
                const HostCopyTask& task = tasks[idx];
                std::memcpy(task.dst, task.src, task.len);
                if (advise_dontneed && remaining[task.host_tensor_idx].fetch_sub(
                                           1U, std::memory_order_acq_rel) == 1U) {
                    checkpoint.advise_dontneed(host_tensors[task.host_tensor_idx]->info->name);
                }
            }
        };

        if (num_workers == 1U) {
            run_worker();
        } else {
            std::vector<std::jthread> pool;
            pool.reserve(num_workers - 1U);
            for (size_t i = 1; i < num_workers; ++i) {
                pool.emplace_back(run_worker);
            }
            run_worker();
        }
    }

    if (advise_dontneed) {
        madvise_calls += host_tensors.size();
    }
}

void build_staged_views(std::span<const PlannedTensor> planned, StagedSafetensorsResult& result) {
    result.tensors.reserve(planned.size());
    for (const PlannedTensor& item : planned) {
        StagedTensorView view;
        view.name = item.info->name;
        view.dtype = item.info->dtype;
        view.shape = item.info->shape;
        view.nbytes = item.info->nbytes;
        view.placement = item.placement;
        view.arena_offset = item.arena_offset;

        switch (item.placement) {
        case TensorPlacement::Vram:
            if (result.vram_arena.data() != nullptr) {
                view.device_ptr =
                    static_cast<std::byte*>(result.vram_arena.data()) + item.arena_offset;
            }
            break;
        case TensorPlacement::PinnedHostPortable:
            if (result.pinned_portable_arena.data() != nullptr) {
                view.host_ptr = result.pinned_portable_arena.data() + item.arena_offset;
            }
            break;
        case TensorPlacement::PinnedHostMapped:
            if (result.pinned_mapped_arena.data() != nullptr) {
                view.host_ptr = result.pinned_mapped_arena.data() + item.arena_offset;
            }
            if (result.pinned_mapped_arena.device_ptr() != nullptr) {
                view.device_ptr = static_cast<std::byte*>(result.pinned_mapped_arena.device_ptr()) +
                                  item.arena_offset;
            }
            break;
        case TensorPlacement::Skip:
            break;
        }

        result.tensors.emplace(item.info->name, std::move(view));
    }
}

Result<bool> validate_stream_range_args(const WarpFile& file, uint64_t file_offset,
                                        uint64_t copy_bytes, uint64_t aligned_read_bytes,
                                        const void* dst_vram, size_t dst_capacity,
                                        const VramStreamOptions& opts) {
    if (file.buffered_fd() < 0) {
        return Result<bool>::failure("WarpFile is not open");
    }
    if (copy_bytes == 0U) {
        return Result<bool>::failure("stream_range copy_bytes must be > 0");
    }
    if (dst_vram == nullptr) {
        return Result<bool>::failure("stream_range dst_vram is null");
    }
    if (copy_bytes > dst_capacity) {
        return Result<bool>::failure("stream_range copy_bytes exceeds dst_capacity");
    }
    if (aligned_read_bytes < copy_bytes) {
        return Result<bool>::failure("stream_range aligned_read_bytes < copy_bytes");
    }
    if ((aligned_read_bytes % kWarpAlign4K) != 0ULL || (file_offset % kWarpAlign4K) != 0ULL) {
        return Result<bool>::failure(
            "stream_range file_offset and aligned_read_bytes must be 4096-byte aligned");
    }
    if (file_offset > file.file_size() || aligned_read_bytes > file.file_size() - file_offset) {
        return Result<bool>::failure("stream_range extends past end of .warp file");
    }
    if (opts.slot_bytes < kWarpAlign4K || (opts.slot_bytes % kWarpAlign4K) != 0U) {
        return Result<bool>::failure("stream_range slot_bytes must be a positive multiple of 4096");
    }
    return Result<bool>::success(true);
}

struct VramStreamSharedState {
    const WarpFile* file = nullptr;
    std::byte* dst_bytes = nullptr;
    uint64_t file_offset = 0;
    uint64_t copy_bytes = 0;
    uint64_t aligned_read_bytes = 0;
    uint64_t slot_bytes = 0;
    uint64_t num_chunks = 0;
    size_t slots_per_worker = 1;
    int device_id = 0;
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;

    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> any_direct{false};
    std::atomic<bool> any_fallback{false};
    std::mutex err_mu;
    std::string err_msg;

    void record_error(std::string msg) {
        std::scoped_lock lock(err_mu);
        if (err_msg.empty()) {
            err_msg = std::move(msg);
        }
        failed.store(true, std::memory_order_relaxed);
    }
};

void run_vram_stream_worker(VramStreamSharedState& shared, StagingWorkerState& state) {
    const cudaError_t set_err = cudaSetDevice(shared.device_id);
    if (set_err != cudaSuccess) {
        shared.record_error(cuda_error_msg("cudaSetDevice failed in streamer worker", set_err));
        return;
    }

    bool local_used_direct = false;
    bool local_fell_back = false;
    std::array<bool, 2> pending{false, false};
    size_t turn = 0;

    for (;;) {
        if (shared.failed.load(std::memory_order_relaxed)) {
            break;
        }
        const uint64_t chunk_idx = shared.next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
        if (chunk_idx >= shared.num_chunks) {
            break;
        }

        const size_t s = turn;
        if (shared.slots_per_worker > 1U) {
            turn ^= 1U;
        }

        if (pending[s]) {
            const cudaError_t ev_err = cudaEventSynchronize(state.events[s]);
            if (ev_err != cudaSuccess) {
                shared.record_error(cuda_error_msg("cudaEventSynchronize failed", ev_err));
                break;
            }
            pending[s] = false;
        }

        const uint64_t rel = chunk_idx * shared.slot_bytes;
        const uint64_t read_len =
            std::min<uint64_t>(shared.slot_bytes, shared.aligned_read_bytes - rel);
        const uint64_t xfer_len = (rel < shared.copy_bytes)
                                      ? std::min<uint64_t>(read_len, shared.copy_bytes - rel)
                                      : 0ULL;

        auto read_res = shared.file->read_chunk_into(shared.file_offset + rel, read_len,
                                                     state.aligned_slots[s], shared.read_mode);
        if (!read_res.ok()) {
            shared.record_error(std::move(read_res.error));
            break;
        }
        local_used_direct = local_used_direct || read_res.value->used_direct_io;
        local_fell_back = local_fell_back || read_res.value->fell_back_to_buffered;

        if (xfer_len > 0U) {
            const cudaError_t copy_err = cudaMemcpyAsync(
                shared.dst_bytes + rel, state.aligned_slots[s], static_cast<size_t>(xfer_len),
                cudaMemcpyHostToDevice, state.stream);
            if (copy_err != cudaSuccess) {
                shared.record_error(cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
                break;
            }
            const cudaError_t rec_err = cudaEventRecord(state.events[s], state.stream);
            if (rec_err != cudaSuccess) {
                shared.record_error(cuda_error_msg("cudaEventRecord failed", rec_err));
                break;
            }
            pending[s] = true;
        }
    }

    if (local_used_direct) {
        shared.any_direct.store(true, std::memory_order_relaxed);
    }
    if (local_fell_back) {
        shared.any_fallback.store(true, std::memory_order_relaxed);
    }

    const cudaError_t sync_err = cudaStreamSynchronize(state.stream);
    if (sync_err != cudaSuccess) {
        shared.record_error(cuda_error_msg("cudaStreamSynchronize failed", sync_err));
    }
}

} // namespace

// ---- PinnedWarpArena ----

PinnedWarpArena::~PinnedWarpArena() {
    reset();
}

PinnedWarpArena::PinnedWarpArena(PinnedWarpArena&& other) noexcept
    : ptr_(other.ptr_), logical_size_(other.logical_size_), mapped_size_(other.mapped_size_),
      device_ptr_(other.device_ptr_), registered_(other.registered_),
      read_stats_(other.read_stats_) {
    other.ptr_ = nullptr;
    other.logical_size_ = 0;
    other.mapped_size_ = 0;
    other.device_ptr_ = nullptr;
    other.registered_ = false;
    other.read_stats_ = WarpReadStats{};
}

PinnedWarpArena& PinnedWarpArena::operator=(PinnedWarpArena&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        logical_size_ = other.logical_size_;
        mapped_size_ = other.mapped_size_;
        device_ptr_ = other.device_ptr_;
        registered_ = other.registered_;
        read_stats_ = other.read_stats_;
        other.ptr_ = nullptr;
        other.logical_size_ = 0;
        other.mapped_size_ = 0;
        other.device_ptr_ = nullptr;
        other.registered_ = false;
        other.read_stats_ = WarpReadStats{};
    }
    return *this;
}

void PinnedWarpArena::reset() noexcept {
    if (registered_ && ptr_ != nullptr) {
        (void)cudaHostUnregister(ptr_);
    }
    if (ptr_ != nullptr) {
        (void)::munmap(ptr_, mapped_size_);
    }
    ptr_ = nullptr;
    logical_size_ = 0;
    mapped_size_ = 0;
    device_ptr_ = nullptr;
    registered_ = false;
    read_stats_ = WarpReadStats{};
}

Result<PinnedWarpArena> PinnedWarpArena::allocate_unregistered(size_t logical_size) {
    if (logical_size == 0U) {
        return Result<PinnedWarpArena>::failure("PinnedWarpArena logical_size must be > 0");
    }
    if (logical_size > std::numeric_limits<size_t>::max() - kWarpAlign2M - kWarpAlign4K) {
        return Result<PinnedWarpArena>::failure("PinnedWarpArena logical_size overflow");
    }

    const auto mapped_size = static_cast<size_t>(round_up_u64(logical_size, kWarpAlign4K));
    const size_t reserve_size = mapped_size + kWarpAlign2M;

    void* const raw =
        ::mmap(nullptr, reserve_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return Result<PinnedWarpArena>::failure(std::string("mmap failed for PinnedWarpArena: ") +
                                                std::strerror(errno));
    }

    const auto base_addr = reinterpret_cast<uintptr_t>(raw);
    const auto aligned_addr = static_cast<uintptr_t>(round_up_u64(base_addr, kWarpAlign2M));
    const auto prefix = static_cast<size_t>(aligned_addr - base_addr);
    const size_t suffix = reserve_size - prefix - mapped_size;

    auto* const base_bytes = static_cast<std::byte*>(raw);
    std::byte* const aligned_ptr = base_bytes + prefix;

    if (prefix > 0U) {
        (void)::munmap(base_bytes, prefix);
    }
    if (suffix > 0U) {
        (void)::munmap(aligned_ptr + mapped_size, suffix);
    }

    PinnedWarpArena arena;
    arena.ptr_ = aligned_ptr;
    arena.logical_size_ = logical_size;
    arena.mapped_size_ = mapped_size;
    return Result<PinnedWarpArena>::success(std::move(arena));
}

Result<bool> PinnedWarpArena::register_with_cuda(HostRegisterMode mode) {
    if (ptr_ == nullptr || mapped_size_ == 0U) {
        return Result<bool>::failure("cannot register empty PinnedWarpArena with CUDA");
    }
    if (registered_) {
        return Result<bool>::failure("PinnedWarpArena is already registered with CUDA");
    }

    unsigned int flags = cudaHostRegisterPortable;
    if (mode == HostRegisterMode::PortableMapped) {
        flags |= cudaHostRegisterMapped;
    }

    const cudaError_t reg_err = cudaHostRegister(ptr_, mapped_size_, flags);
    if (reg_err != cudaSuccess) {
        return Result<bool>::failure(cuda_error_msg("cudaHostRegister failed", reg_err));
    }

    if (mode == HostRegisterMode::PortableMapped) {
        void* dev_ptr = nullptr;
        const cudaError_t dev_err = cudaHostGetDevicePointer(&dev_ptr, ptr_, 0U);
        if (dev_err != cudaSuccess) {
            (void)cudaHostUnregister(ptr_);
            return Result<bool>::failure(
                cuda_error_msg("cudaHostGetDevicePointer failed", dev_err));
        }
        device_ptr_ = dev_ptr;
    }

    registered_ = true;
    return Result<bool>::success(true);
}

// ---- PinnedWarpLoader ----

Result<PinnedWarpArena> PinnedWarpLoader::load_range(const WarpFile& file, uint64_t file_offset,
                                                     uint64_t logical_bytes,
                                                     const PinnedLoadOptions& opts) {
    if (logical_bytes == 0U) {
        return Result<PinnedWarpArena>::failure("load_range logical_bytes must be > 0");
    }
    if ((file_offset % kWarpAlign4K) != 0ULL) {
        return Result<PinnedWarpArena>::failure("load_range file_offset must be 4096-byte aligned");
    }
    if (logical_bytes > std::numeric_limits<uint64_t>::max() - (kWarpAlign4K - 1ULL)) {
        return Result<PinnedWarpArena>::failure("load_range logical_bytes overflow");
    }

    const uint64_t read_len = round_up_u64(logical_bytes, kWarpAlign4K);
    if (file_offset > file.file_size() || read_len > file.file_size() - file_offset) {
        return Result<PinnedWarpArena>::failure("load_range extends past end of .warp file");
    }

    auto arena_res = PinnedWarpArena::allocate_unregistered(static_cast<size_t>(logical_bytes));
    if (!arena_res.ok()) {
        return Result<PinnedWarpArena>::failure(std::move(arena_res.error));
    }
    PinnedWarpArena arena = std::move(*arena_res.value);

    if (opts.register_order == RegisterOrder::PreRead) {
        auto reg_res = arena.register_with_cuda(opts.register_mode);
        if (!reg_res.ok()) {
            return Result<PinnedWarpArena>::failure(std::move(reg_res.error));
        }
        auto read_res = file.read_range_into(file_offset, read_len, arena.data(), opts.num_threads,
                                             opts.read_mode);
        if (!read_res.ok()) {
            return Result<PinnedWarpArena>::failure(std::move(read_res.error));
        }
        arena.set_read_stats(*read_res.value);
        return Result<PinnedWarpArena>::success(std::move(arena));
    }

    auto read_res =
        file.read_range_into(file_offset, read_len, arena.data(), opts.num_threads, opts.read_mode);
    if (!read_res.ok()) {
        return Result<PinnedWarpArena>::failure(std::move(read_res.error));
    }
    auto reg_res = arena.register_with_cuda(opts.register_mode);
    if (!reg_res.ok()) {
        return Result<PinnedWarpArena>::failure(std::move(reg_res.error));
    }
    arena.set_read_stats(*read_res.value);
    return Result<PinnedWarpArena>::success(std::move(arena));
}

Result<PinnedWarpArena> PinnedWarpLoader::load_section(const WarpFile& file,
                                                       std::string_view section_name,
                                                       const PinnedLoadOptions& opts) {
    const SectionEntry* sec = file.find_section(section_name);
    if (sec == nullptr) {
        return Result<PinnedWarpArena>::failure("section not found: '" + std::string(section_name) +
                                                "'");
    }
    return load_range(file, sec->offset, sec->size, opts);
}

// ---- WarpVramStreamer ----

Result<WarpReadStats> WarpVramStreamer::stream_range(const WarpFile& file, uint64_t file_offset,
                                                     uint64_t copy_bytes,
                                                     uint64_t aligned_read_bytes, void* dst_vram,
                                                     size_t dst_capacity,
                                                     const VramStreamOptions& opts) {
    if (auto valid = validate_stream_range_args(file, file_offset, copy_bytes, aligned_read_bytes,
                                                dst_vram, dst_capacity, opts);
        !valid.ok()) {
        return Result<WarpReadStats>::failure(std::move(valid.error));
    }

    int device_id = 0;
    const cudaError_t dev_err = cudaGetDevice(&device_id);
    if (dev_err != cudaSuccess) {
        return Result<WarpReadStats>::failure(cuda_error_msg("cudaGetDevice failed", dev_err));
    }

    if (opts.read_mode == WarpReadMode::DirectWithFallback) {
        file.prepare_direct_io();
    }

    const uint64_t slot_bytes = std::min<uint64_t>(opts.slot_bytes, aligned_read_bytes);
    const uint64_t num_chunks = (aligned_read_bytes + slot_bytes - 1ULL) / slot_bytes;
    const size_t requested_threads =
        (opts.num_threads == 0U) ? default_stream_threads() : opts.num_threads;
    const size_t slots_per_worker = (num_chunks == 1ULL) ? 1U : 2U;
    const auto num_workers = static_cast<size_t>(
        std::min<uint64_t>(requested_threads, std::max<uint64_t>(1ULL, num_chunks / 2ULL)));

    std::vector<StagingWorkerState> workers;
    workers.reserve(num_workers);
    for (size_t w = 0; w < num_workers; ++w) {
        auto state = StagingWorkerState::create(static_cast<size_t>(slot_bytes), slots_per_worker);
        if (!state.ok()) {
            return Result<WarpReadStats>::failure(std::move(state.error));
        }
        workers.push_back(std::move(*state.value));
    }

    VramStreamSharedState shared;
    shared.file = &file;
    shared.dst_bytes = static_cast<std::byte*>(dst_vram);
    shared.file_offset = file_offset;
    shared.copy_bytes = copy_bytes;
    shared.aligned_read_bytes = aligned_read_bytes;
    shared.slot_bytes = slot_bytes;
    shared.num_chunks = num_chunks;
    shared.slots_per_worker = slots_per_worker;
    shared.device_id = device_id;
    shared.read_mode = opts.read_mode;

    if (num_workers == 1U) {
        run_vram_stream_worker(shared, workers[0]);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(num_workers - 1U);
        for (size_t i = 1; i < num_workers; ++i) {
            pool.emplace_back(run_vram_stream_worker, std::ref(shared), std::ref(workers[i]));
        }
        run_vram_stream_worker(shared, workers[0]);
    }

    if (shared.failed.load(std::memory_order_relaxed)) {
        return Result<WarpReadStats>::failure(std::move(shared.err_msg));
    }

    WarpReadStats stats;
    stats.bytes_read = aligned_read_bytes;
    stats.fell_back_to_buffered = shared.any_fallback.load(std::memory_order_relaxed);
    stats.used_direct_io =
        shared.any_direct.load(std::memory_order_relaxed) && !stats.fell_back_to_buffered;
    return Result<WarpReadStats>::success(stats);
}

Result<WarpReadStats> WarpVramStreamer::stream_section(const WarpFile& file,
                                                       std::string_view section_name,
                                                       void* dst_vram, size_t dst_capacity,
                                                       const VramStreamOptions& opts) {
    const SectionEntry* sec = file.find_section(section_name);
    if (sec == nullptr) {
        return Result<WarpReadStats>::failure("section not found: '" + std::string(section_name) +
                                              "'");
    }
    return stream_range(file, sec->offset, sec->size, sec->stored_size, dst_vram, dst_capacity,
                        opts);
}

// ---- CudaDeviceArena ----

CudaDeviceArena::~CudaDeviceArena() {
    reset();
}

CudaDeviceArena::CudaDeviceArena(CudaDeviceArena&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
}

CudaDeviceArena& CudaDeviceArena::operator=(CudaDeviceArena&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void CudaDeviceArena::reset() noexcept {
    if (ptr_ != nullptr) {
        (void)cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
}

Result<CudaDeviceArena> CudaDeviceArena::allocate(size_t bytes) {
    if (bytes == 0U) {
        return Result<CudaDeviceArena>::failure("CudaDeviceArena size must be > 0");
    }
    void* dev_ptr = nullptr;
    const cudaError_t err = cudaMalloc(&dev_ptr, bytes);
    if (err != cudaSuccess) {
        return Result<CudaDeviceArena>::failure(cuda_error_msg("cudaMalloc failed", err));
    }
    CudaDeviceArena arena;
    arena.ptr_ = dev_ptr;
    arena.size_ = bytes;
    return Result<CudaDeviceArena>::success(std::move(arena));
}

// ---- StagedSafetensorsResult ----

const StagedTensorView* StagedSafetensorsResult::find(std::string_view name) const noexcept {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        return nullptr;
    }
    return &it->second;
}

// ---- SafetensorsCudaStaging ----

Result<StagedSafetensorsResult>
SafetensorsCudaStaging::load(const SafetensorsCheckpoint& checkpoint,
                             const TensorPlacementFn& route,
                             const SafetensorsStagingOptions& opts) {
    if (opts.staging_slot_bytes < kWarpAlign4K) {
        return Result<StagedSafetensorsResult>::failure(
            "SafetensorsCudaStaging staging_slot_bytes must be >= 4096");
    }
    if (!route) {
        return Result<StagedSafetensorsResult>::failure(
            "SafetensorsCudaStaging route callback must be callable");
    }

    auto plan_res = plan_staged_tensors(checkpoint, route);
    if (!plan_res.ok()) {
        return Result<StagedSafetensorsResult>::failure(std::move(plan_res.error));
    }
    const StagedTensorPlan plan = std::move(*plan_res.value);

    StagedSafetensorsResult result;
    result.stats = plan.stats;

    if (plan.vram_total > 0U) {
        auto vram_res = CudaDeviceArena::allocate(static_cast<size_t>(plan.vram_total));
        if (!vram_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(vram_res.error));
        }
        result.vram_arena = std::move(*vram_res.value);
    }
    if (plan.portable_total > 0U) {
        auto port_res =
            PinnedWarpArena::allocate_unregistered(static_cast<size_t>(plan.portable_total));
        if (!port_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(port_res.error));
        }
        result.pinned_portable_arena = std::move(*port_res.value);
    }
    if (plan.mapped_total > 0U) {
        auto map_res =
            PinnedWarpArena::allocate_unregistered(static_cast<size_t>(plan.mapped_total));
        if (!map_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(map_res.error));
        }
        result.pinned_mapped_arena = std::move(*map_res.value);
    }

    if (!plan.tensors.empty()) {
        checkpoint.advise_sequential();
    }

    if (plan.stats.vram_tensors > 0U) {
        auto vram_stream_res = stream_vram_tensors(
            checkpoint, plan.tensors, plan.max_vram_tensor_bytes, opts.staging_slot_bytes,
            opts.advise_dontneed, result.vram_arena.data(), result.stats.madvise_calls);
        if (!vram_stream_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(vram_stream_res.error));
        }
    }

    if (plan.stats.pinned_portable_tensors > 0U || plan.stats.pinned_mapped_tensors > 0U) {
        copy_host_arena_parallel(checkpoint, plan.tensors, result.pinned_portable_arena.data(),
                                 result.pinned_mapped_arena.data(), opts.advise_dontneed,
                                 result.stats.madvise_calls);
    }

    if (plan.portable_total > 0U) {
        auto reg_res = result.pinned_portable_arena.register_with_cuda(HostRegisterMode::Portable);
        if (!reg_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(reg_res.error));
        }
    }
    if (plan.mapped_total > 0U) {
        auto reg_res =
            result.pinned_mapped_arena.register_with_cuda(HostRegisterMode::PortableMapped);
        if (!reg_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(reg_res.error));
        }
    }

    build_staged_views(plan.tensors, result);
    return Result<StagedSafetensorsResult>::success(std::move(result));
}

} // namespace warpinfer
