#include "warpinfer/warp_loader.hpp"

#include "format_internal.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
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

std::byte* align_ptr_up(std::byte* raw, size_t alignment) noexcept {
    const auto base_addr = reinterpret_cast<uintptr_t>(raw);
    const auto aligned_addr = static_cast<uintptr_t>(round_up_u64(base_addr, alignment));
    return raw + static_cast<size_t>(aligned_addr - base_addr);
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
        if (const cudaError_t s_err =
                cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking);
            s_err != cudaSuccess) {
            return Result<StagingWorkerState>::failure(
                cuda_error_msg("cudaStreamCreateWithFlags failed", s_err));
        }
        for (size_t s = 0; s < num_slots; ++s) {
            if (const cudaError_t e_err =
                    cudaEventCreateWithFlags(&state.events[s], cudaEventDisableTiming);
                e_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    cuda_error_msg("cudaEventCreateWithFlags failed", e_err));
            }
            void* raw = nullptr;
            if (const cudaError_t h_err = cudaHostAlloc(&raw, slot_bytes, cudaHostAllocPortable);
                h_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    cuda_error_msg("cudaHostAlloc failed", h_err));
            }
            if ((reinterpret_cast<uintptr_t>(raw) % kWarpAlign4K) == 0U) {
                state.raw_slots[s] = raw;
                state.aligned_slots[s] = static_cast<std::byte*>(raw);
            } else {
                (void)cudaFreeHost(raw);
                void* fallback_raw = nullptr;
                if (const cudaError_t fb_err = cudaHostAlloc(
                        &fallback_raw, slot_bytes + kWarpAlign4K, cudaHostAllocPortable);
                    fb_err != cudaSuccess) {
                    return Result<StagingWorkerState>::failure(
                        cuda_error_msg("cudaHostAlloc failed", fb_err));
                }
                state.raw_slots[s] = fallback_raw;
                state.aligned_slots[s] =
                    align_ptr_up(static_cast<std::byte*>(fallback_raw), kWarpAlign4K);
            }
        }
        return Result<StagingWorkerState>::success(std::move(state));
    }
};

constexpr size_t kMaxVramStreamThreads = 16U;
constexpr size_t kHostCopyTaskBytes = 8ULL * 1024ULL * 1024ULL;
constexpr uint64_t kAdviseWindowBytes = 64ULL * 1024ULL * 1024ULL;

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
    StagedSafetensorsStats stats{};
};

struct HostCopyTask {
    const std::byte* src = nullptr;
    std::byte* dst = nullptr;
    size_t len = 0;
};

class DontneedRangeFlusher {
  public:
    DontneedRangeFlusher(const SafetensorsCheckpoint& checkpoint, size_t& madvise_calls,
                         uint64_t window_bytes, bool enabled) noexcept
        : checkpoint_(checkpoint), madvise_calls_(madvise_calls), window_bytes_(window_bytes),
          enabled_(enabled) {}

    void record(size_t shard, uint64_t offset, uint64_t length) noexcept {
        if (!enabled_ || length == 0U) {
            return;
        }
        const uint64_t end = offset + length;
        if (!active_) {
            shard_index_ = shard;
            range_start_ = offset;
            range_end_ = end;
            active_ = true;
        } else if (shard == shard_index_ && offset >= range_start_ && offset <= range_end_) {
            range_end_ = std::max(range_end_, end);
        } else {
            flush();
            shard_index_ = shard;
            range_start_ = offset;
            range_end_ = end;
            active_ = true;
        }

        if (window_bytes_ > 0U && (range_end_ - range_start_) >= window_bytes_) {
            flush();
        }
    }

    void flush() noexcept {
        if (!enabled_ || !active_ || range_end_ <= range_start_) {
            active_ = false;
            return;
        }
        checkpoint_.advise_dontneed_range(shard_index_, range_start_, range_end_ - range_start_);
        madvise_calls_ += 1U;
        active_ = false;
    }

  private:
    const SafetensorsCheckpoint& checkpoint_;
    size_t& madvise_calls_;
    uint64_t window_bytes_ = 0;
    bool enabled_ = false;
    bool active_ = false;
    size_t shard_index_ = 0;
    uint64_t range_start_ = 0;
    uint64_t range_end_ = 0;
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

template <typename PlacementFn>
Result<StagedTensorPlan> plan_staged_tensors(const SafetensorsCheckpoint& checkpoint,
                                             const PlacementFn& route) {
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
        using enum TensorPlacement;
        switch (item.placement) {
        case Vram:
            if (!advance_arena_offset(plan.vram_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("VRAM arena size overflow");
            }
            plan.stats.vram_tensors += 1U;
            plan.stats.vram_bytes += item.info->nbytes;
            break;
        case PinnedHostPortable:
            if (!advance_arena_offset(plan.portable_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("PinnedHostPortable arena size overflow");
            }
            plan.stats.pinned_portable_tensors += 1U;
            plan.stats.pinned_portable_bytes += item.info->nbytes;
            break;
        case PinnedHostMapped:
            if (!advance_arena_offset(plan.mapped_total, item.info->nbytes, item.arena_offset)) {
                return Result<StagedTensorPlan>::failure("PinnedHostMapped arena size overflow");
            }
            plan.stats.pinned_mapped_tensors += 1U;
            plan.stats.pinned_mapped_bytes += item.info->nbytes;
            break;
        case Skip:
            break;
        }
    }

    return Result<StagedTensorPlan>::success(std::move(plan));
}

struct VramStagingSink {
    StagingWorkerState& worker;
    std::byte* vram_base = nullptr;
    size_t slot_bytes = 0;
    size_t num_slots = 1;
    std::array<bool, 2> pending{false, false};
    size_t turn = 0;
    bool batch_open = false;
    size_t batch_slot = 0;
    uint64_t batch_arena_start = 0;
    size_t batch_len = 0;

    Result<bool> acquire_slot(size_t& out_slot) {
        const size_t s = turn;
        if (num_slots > 1U) {
            turn ^= 1U;
        }
        if (pending[s]) {
            if (const cudaError_t ev_err = cudaEventSynchronize(worker.events[s]);
                ev_err != cudaSuccess) {
                return Result<bool>::failure(cuda_error_msg("cudaEventSynchronize failed", ev_err));
            }
            pending[s] = false;
        }
        out_slot = s;
        return Result<bool>::success(true);
    }

    Result<bool> submit_slot(size_t s, uint64_t vram_offset, size_t len) {
        std::byte* const dst_vram = vram_base + vram_offset;
        if (const cudaError_t copy_err = cudaMemcpyAsync(dst_vram, worker.aligned_slots[s], len,
                                                         cudaMemcpyHostToDevice, worker.stream);
            copy_err != cudaSuccess) {
            return Result<bool>::failure(cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
        }
        if (const cudaError_t rec_err = cudaEventRecord(worker.events[s], worker.stream);
            rec_err != cudaSuccess) {
            return Result<bool>::failure(cuda_error_msg("cudaEventRecord failed", rec_err));
        }
        pending[s] = true;
        return Result<bool>::success(true);
    }

    Result<bool> flush_batch() {
        if (!batch_open) {
            return Result<bool>::success(true);
        }
        auto res = submit_slot(batch_slot, batch_arena_start, batch_len);
        batch_open = false;
        batch_len = 0;
        return res;
    }

    Result<bool> stream_large_tensor(const PlannedTensor& item, DontneedRangeFlusher& flusher) {
        uint64_t copied = 0;
        while (copied < item.src_bytes.size()) {
            size_t s = 0;
            if (auto res = acquire_slot(s); !res.ok()) {
                return res;
            }
            const auto chunk =
                static_cast<size_t>(std::min<uint64_t>(slot_bytes, item.src_bytes.size() - copied));
            std::memcpy(worker.aligned_slots[s], item.src_bytes.data() + copied, chunk);
            if (auto res = submit_slot(s, item.arena_offset + copied, chunk); !res.ok()) {
                return res;
            }
            flusher.record(item.shard_index, item.info->data_offset + copied, chunk);
            copied += chunk;
        }
        return Result<bool>::success(true);
    }

    Result<bool> append_to_batch(const PlannedTensor& item, DontneedRangeFlusher& flusher) {
        if (batch_open &&
            ((item.arena_offset + item.src_bytes.size()) - batch_arena_start) > slot_bytes) {
            if (auto res = flush_batch(); !res.ok()) {
                return res;
            }
        }
        if (!batch_open) {
            if (auto res = acquire_slot(batch_slot); !res.ok()) {
                return res;
            }
            batch_arena_start = item.arena_offset;
            batch_len = 0;
            batch_open = true;
        }

        const auto rel_offset = static_cast<size_t>(item.arena_offset - batch_arena_start);
        if (rel_offset > batch_len) {
            std::memset(worker.aligned_slots[batch_slot] + batch_len, 0, rel_offset - batch_len);
        }
        std::memcpy(worker.aligned_slots[batch_slot] + rel_offset, item.src_bytes.data(),
                    item.src_bytes.size());
        batch_len = rel_offset + item.src_bytes.size();
        flusher.record(item.shard_index, item.info->data_offset, item.src_bytes.size());

        if (batch_len == slot_bytes) {
            return flush_batch();
        }
        return Result<bool>::success(true);
    }

    Result<bool> stream_tensor(const PlannedTensor& item, DontneedRangeFlusher& flusher) {
        if (item.src_bytes.size() > slot_bytes) {
            if (auto res = flush_batch(); !res.ok()) {
                return res;
            }
            return stream_large_tensor(item, flusher);
        }
        return append_to_batch(item, flusher);
    }
};

Result<bool> stream_vram_tensors(const SafetensorsCheckpoint& checkpoint,
                                 std::span<const PlannedTensor> planned, uint64_t vram_total,
                                 size_t staging_slot_bytes, bool advise_dontneed, void* vram_base,
                                 size_t& madvise_calls) {
    if (vram_total == 0U) {
        return Result<bool>::success(true);
    }

    const auto vram_slot_bytes =
        static_cast<size_t>(std::min<uint64_t>(staging_slot_bytes, vram_total));
    const size_t num_slots = (vram_total <= vram_slot_bytes) ? 1U : 2U;
    auto worker_res = StagingWorkerState::create(vram_slot_bytes, num_slots);
    if (!worker_res.ok()) {
        return Result<bool>::failure(std::move(worker_res.error));
    }
    StagingWorkerState worker = std::move(*worker_res.value);
    VramStagingSink sink{
        .worker = worker,
        .vram_base = static_cast<std::byte*>(vram_base),
        .slot_bytes = vram_slot_bytes,
        .num_slots = num_slots,
    };
    DontneedRangeFlusher flusher(checkpoint, madvise_calls, kAdviseWindowBytes, advise_dontneed);

    for (const PlannedTensor& item : planned) {
        if (item.placement != TensorPlacement::Vram || item.src_bytes.empty()) {
            continue;
        }
        if (auto res = sink.stream_tensor(item, flusher); !res.ok()) {
            return res;
        }
    }

    if (auto res = sink.flush_batch(); !res.ok()) {
        return res;
    }
    flusher.flush();

    if (const cudaError_t sync_err = cudaStreamSynchronize(worker.stream);
        sync_err != cudaSuccess) {
        return Result<bool>::failure(cuda_error_msg("cudaStreamSynchronize failed", sync_err));
    }

    return Result<bool>::success(true);
}

std::vector<HostCopyTask> build_host_copy_tasks(std::span<const PlannedTensor* const> host_tensors,
                                                std::byte* portable_base, std::byte* mapped_base) {
    std::vector<HostCopyTask> tasks;
    tasks.reserve(host_tensors.size());

    for (const PlannedTensor* item_ptr : host_tensors) {
        const PlannedTensor& item = *item_ptr;
        if (item.src_bytes.empty()) {
            continue;
        }
        std::byte* const dst_base =
            (item.placement == TensorPlacement::PinnedHostPortable) ? portable_base : mapped_base;
        const size_t nbytes = item.src_bytes.size();
        for (size_t off = 0; off < nbytes;) {
            const size_t chunk = std::min<size_t>(kHostCopyTaskBytes, nbytes - off);
            tasks.push_back(HostCopyTask{
                .src = item.src_bytes.data() + off,
                .dst = dst_base + item.arena_offset + off,
                .len = chunk,
            });
            off += chunk;
        }
    }
    return tasks;
}

void run_host_copy_tasks(std::span<const HostCopyTask> tasks) {
    if (tasks.empty()) {
        return;
    }
    const size_t num_workers = std::min<size_t>(default_stream_threads(), tasks.size());
    std::atomic<size_t> next_task{0};

    auto run_worker = [&next_task, tasks]() noexcept {
        for (size_t idx = next_task.fetch_add(1U); idx < tasks.size();
             idx = next_task.fetch_add(1U)) {
            const HostCopyTask& task = tasks[idx];
            std::memcpy(task.dst, task.src, task.len);
        }
    };

    if (num_workers == 1U) {
        run_worker();
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(num_workers - 1U);
    for (size_t i = 1; i < num_workers; ++i) {
        pool.emplace_back(run_worker);
    }
    run_worker();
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

    const std::vector<HostCopyTask> tasks =
        build_host_copy_tasks(host_tensors, portable_base, mapped_base);
    run_host_copy_tasks(tasks);

    if (advise_dontneed) {
        DontneedRangeFlusher flusher(checkpoint, madvise_calls, 0U, true);
        for (const PlannedTensor* item_ptr : host_tensors) {
            flusher.record(item_ptr->shard_index, item_ptr->info->data_offset,
                           item_ptr->src_bytes.size());
        }
        flusher.flush();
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

        using enum TensorPlacement;
        switch (item.placement) {
        case Vram:
            if (result.vram_arena.data() != nullptr) {
                view.device_ptr =
                    static_cast<std::byte*>(result.vram_arena.data()) + item.arena_offset;
            }
            break;
        case PinnedHostPortable:
            if (result.pinned_portable_arena.data() != nullptr) {
                view.host_ptr = result.pinned_portable_arena.data() + item.arena_offset;
            }
            break;
        case PinnedHostMapped:
            if (result.pinned_mapped_arena.data() != nullptr) {
                view.host_ptr = result.pinned_mapped_arena.data() + item.arena_offset;
            }
            if (result.pinned_mapped_arena.device_ptr() != nullptr) {
                view.device_ptr = static_cast<std::byte*>(result.pinned_mapped_arena.device_ptr()) +
                                  item.arena_offset;
            }
            break;
        case Skip:
            break;
        }

        result.tensors.try_emplace(item.info->name, std::move(view));
    }
}

Result<bool> validate_stream_slot_bytes(size_t slot_bytes) {
    if (slot_bytes < kWarpAlign4K || (slot_bytes % kWarpAlign4K) != 0U) {
        return Result<bool>::failure("stream_range slot_bytes must be a positive multiple of 4096");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_stream_range_args(const WarpFile& file, uint64_t file_offset,
                                        uint64_t copy_bytes, uint64_t aligned_read_bytes,
                                        const void* dst_vram, size_t dst_capacity) {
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
    return Result<bool>::success(true);
}

struct VramStreamConfig {
    const WarpFile* file = nullptr;
    std::byte* dst_bytes = nullptr;
    std::byte* aligned_slab = nullptr;
    std::span<const cudaEvent_t> events;
    cudaStream_t stream = nullptr;
    uint64_t file_offset = 0;
    uint64_t copy_bytes = 0;
    uint64_t aligned_read_bytes = 0;
    size_t slot_bytes = 0;
    uint64_t num_chunks = 0;
    size_t slot_stride = 1;
    size_t active_slots_per_worker = 1;
    int device_id = 0;
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;
};

struct VramStreamSharedState {
    VramStreamConfig cfg;
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> any_direct{false};
    std::atomic<bool> any_fallback{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::mutex stream_mu;
    std::mutex err_mu;
    std::string err_msg;

    void record_error(std::string msg) {
        std::scoped_lock lock(err_mu);
        if (err_msg.empty()) {
            err_msg = std::move(msg);
        }
        failed.store(true);
    }
};

struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;

    explicit StreamSyncOnUnwind(cudaStream_t s) noexcept : stream(s) {}
    ~StreamSyncOnUnwind() {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncOnUnwind(const StreamSyncOnUnwind&) = delete;
    StreamSyncOnUnwind& operator=(const StreamSyncOnUnwind&) = delete;
    StreamSyncOnUnwind(StreamSyncOnUnwind&&) = delete;
    StreamSyncOnUnwind& operator=(StreamSyncOnUnwind&&) = delete;
};

struct FailWorkersOnUnwind {
    std::atomic<bool>* failed = nullptr;

    explicit FailWorkersOnUnwind(std::atomic<bool>* flag) noexcept : failed(flag) {}
    ~FailWorkersOnUnwind() {
        if (failed != nullptr) {
            failed->store(true);
        }
    }

    FailWorkersOnUnwind(const FailWorkersOnUnwind&) = delete;
    FailWorkersOnUnwind& operator=(const FailWorkersOnUnwind&) = delete;
    FailWorkersOnUnwind(FailWorkersOnUnwind&&) = delete;
    FailWorkersOnUnwind& operator=(FailWorkersOnUnwind&&) = delete;
};

bool enqueue_vram_chunk_h2d(VramStreamSharedState& shared, uint64_t rel, uint64_t xfer_len,
                            const std::byte* slot_ptr, cudaEvent_t slot_event) {
    cudaError_t copy_err = cudaSuccess;
    cudaError_t rec_err = cudaSuccess;
    {
        std::scoped_lock lock(shared.stream_mu);
        copy_err =
            cudaMemcpyAsync(shared.cfg.dst_bytes + rel, slot_ptr, static_cast<size_t>(xfer_len),
                            cudaMemcpyHostToDevice, shared.cfg.stream);
        if (copy_err == cudaSuccess) {
            rec_err = cudaEventRecord(slot_event, shared.cfg.stream);
        }
    }
    if (copy_err != cudaSuccess) {
        shared.record_error(cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
        return false;
    }
    if (rec_err != cudaSuccess) {
        shared.record_error(cuda_error_msg("cudaEventRecord failed", rec_err));
        return false;
    }
    return true;
}

bool process_vram_stream_chunk(VramStreamSharedState& shared, size_t worker_idx, uint64_t chunk_idx,
                               size_t slot_idx, std::array<bool, 2>& pending,
                               bool& local_used_direct, bool& local_fell_back) {
    const VramStreamConfig& cfg = shared.cfg;
    const size_t global_slot = (worker_idx * cfg.slot_stride) + slot_idx;
    std::byte* const slot_ptr = cfg.aligned_slab + (global_slot * cfg.slot_bytes);
    cudaEvent_t slot_event = cfg.events[global_slot];

    if (pending[slot_idx]) {
        if (const cudaError_t ev_err = cudaEventSynchronize(slot_event); ev_err != cudaSuccess) {
            shared.record_error(cuda_error_msg("cudaEventSynchronize failed", ev_err));
            return false;
        }
        pending[slot_idx] = false;
    }

    const uint64_t rel = chunk_idx * static_cast<uint64_t>(cfg.slot_bytes);
    const uint64_t read_len =
        std::min<uint64_t>(static_cast<uint64_t>(cfg.slot_bytes), cfg.aligned_read_bytes - rel);
    const uint64_t xfer_len =
        (rel < cfg.copy_bytes) ? std::min<uint64_t>(read_len, cfg.copy_bytes - rel) : 0ULL;

    auto read_res =
        cfg.file->read_chunk_into(cfg.file_offset + rel, read_len, slot_ptr, cfg.read_mode);
    if (!read_res.ok()) {
        shared.record_error(std::move(read_res.error));
        return false;
    }
    local_used_direct = local_used_direct || read_res.value->used_direct_io;
    local_fell_back = local_fell_back || read_res.value->fell_back_to_buffered;

    if (xfer_len > 0U) {
        if (!enqueue_vram_chunk_h2d(shared, rel, xfer_len, slot_ptr, slot_event)) {
            return false;
        }
        pending[slot_idx] = true;
    }
    return true;
}

void run_vram_stream_worker(VramStreamSharedState& shared, size_t worker_idx) noexcept {
    try {
        if (const cudaError_t set_err = cudaSetDevice(shared.cfg.device_id);
            set_err != cudaSuccess) {
            shared.record_error(cuda_error_msg("cudaSetDevice failed in streamer worker", set_err));
            return;
        }

        bool local_used_direct = false;
        bool local_fell_back = false;
        std::array<bool, 2> pending{false, false};
        size_t turn = 0;

        for (bool ok = true; ok && !shared.failed.load();) {
            const uint64_t chunk_idx = shared.next_chunk.fetch_add(1ULL);
            if (chunk_idx >= shared.cfg.num_chunks) {
                break;
            }
            const size_t s = turn;
            if (shared.cfg.active_slots_per_worker > 1U) {
                turn ^= 1U;
            }
            ok = process_vram_stream_chunk(shared, worker_idx, chunk_idx, s, pending,
                                           local_used_direct, local_fell_back);
        }

        if (local_used_direct) {
            shared.any_direct.store(true);
        }
        if (local_fell_back) {
            shared.any_fallback.store(true);
        }
    } catch (const std::bad_alloc&) {
        shared.fatal_err.store("vram stream worker out of memory");
        shared.failed.store(true);
    } catch (const std::exception&) {
        shared.fatal_err.store("vram stream worker threw unexpected exception");
        shared.failed.store(true);
    }
}

void dispatch_vram_stream_workers(VramStreamSharedState& shared, size_t active_workers) {
    if (active_workers == 1U) {
        run_vram_stream_worker(shared, 0U);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(active_workers - 1U);
    FailWorkersOnUnwind fail_guard(&shared.failed);
    for (size_t i = 1; i < active_workers; ++i) {
        pool.emplace_back(run_vram_stream_worker, std::ref(shared), i);
    }
    fail_guard.failed = nullptr;
    run_vram_stream_worker(shared, 0U);
}

constexpr size_t kPostReadChunkBytes = 8ULL * 1024ULL * 1024ULL;
static_assert((PinnedWarpLoader::kRegisterSliceBytes % kPostReadChunkBytes) == 0U);
static_assert((PinnedWarpLoader::kRegisterSliceBytes % kHugePageAlign2M) == 0U);

struct RegisterSlice {
    size_t offset = 0;
    size_t bytes = 0;
};

struct PostReadPipelineConfig {
    const WarpFile* file = nullptr;
    PinnedWarpArena* arena = nullptr;
    uint64_t file_offset = 0;
    uint64_t read_len = 0;
    uint64_t num_chunks = 0;
    HostRegisterMode register_mode = HostRegisterMode::Portable;
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;
    int device_id = 0;
};

struct PostReadPipelineState {
    PostReadPipelineConfig cfg;

    std::atomic<uint64_t> next_chunk{0};
    std::deque<std::atomic<size_t>> slice_remaining;
    std::atomic<bool> any_direct{false};
    std::atomic<bool> any_fallback{false};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};

    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::vector<RegisterSlice> pending;
    size_t next_pending = 0;
    bool readers_done = false;

    std::mutex err_mu;
    std::string err_msg;

    void record_error(std::string msg) {
        {
            std::scoped_lock lock(err_mu);
            if (err_msg.empty()) {
                err_msg = std::move(msg);
            }
        }
        {
            std::scoped_lock lock(queue_mu);
            failed.store(true);
        }
        queue_cv.notify_one();
    }

    void record_fatal(const char* msg, bool notify_queue) noexcept {
        fatal_err.store(msg);
        try {
            std::scoped_lock lock(queue_mu);
            failed.store(true);
        } catch (...) {
            failed.store(true);
        }
        if (notify_queue) {
            queue_cv.notify_one();
        }
    }

    void signal_readers_done() {
        {
            std::scoped_lock lock(queue_mu);
            readers_done = true;
        }
        queue_cv.notify_one();
    }
};

struct StopPipelineOnUnwind {
    PostReadPipelineState* state = nullptr;

    explicit StopPipelineOnUnwind(PostReadPipelineState* s) noexcept : state(s) {}
    ~StopPipelineOnUnwind() {
        if (state != nullptr) {
            state->failed.store(true);
            state->signal_readers_done();
        }
    }

    StopPipelineOnUnwind(const StopPipelineOnUnwind&) = delete;
    StopPipelineOnUnwind& operator=(const StopPipelineOnUnwind&) = delete;
    StopPipelineOnUnwind(StopPipelineOnUnwind&&) = delete;
    StopPipelineOnUnwind& operator=(StopPipelineOnUnwind&&) = delete;
};

int prepare_worker_buffered_fd(const PostReadPipelineConfig& cfg, int& read_fd) noexcept {
    read_fd = -1;
    if (cfg.read_mode != WarpReadMode::BufferedOnly) {
        return -1;
    }
    // Per-worker file description avoids shared file->f_ra readahead thrashing on buffered
    // pread, matching WarpFile::read_range_into().
    const int local_fd = detail::open_proc_fd(cfg.file->buffered_fd());
    read_fd = (local_fd >= 0) ? local_fd : cfg.file->buffered_fd();
    if (read_fd >= 0) {
        (void)::posix_fadvise(read_fd, static_cast<off_t>(cfg.file_offset),
                              static_cast<off_t>(cfg.read_len), POSIX_FADV_SEQUENTIAL);
    }
    return local_fd;
}

bool read_post_read_chunk(PostReadPipelineState& state, int buffered_read_fd, uint64_t rel,
                          uint64_t len, bool& local_direct, bool& local_fallback) {
    if (buffered_read_fd >= 0) {
        if (int err = 0; !detail::read_exact_pread(buffered_read_fd, state.cfg.arena->data() + rel,
                                                   len, state.cfg.file_offset + rel, err)) {
            const std::string detail_msg =
                (err != 0) ? std::generic_category().message(err) : "unexpected EOF";
            state.record_error("buffered pread failed: " + detail_msg);
            return false;
        }
        return true;
    }
    auto read_res = state.cfg.file->read_chunk_into(
        state.cfg.file_offset + rel, len, state.cfg.arena->data() + rel, state.cfg.read_mode);
    if (!read_res.ok()) {
        state.record_error(std::move(read_res.error));
        return false;
    }
    local_direct = local_direct || read_res.value->used_direct_io;
    local_fallback = local_fallback || read_res.value->fell_back_to_buffered;
    return true;
}

void run_post_read_reader(PostReadPipelineState& state) noexcept {
    try {
        constexpr uint64_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
        bool local_direct = false;
        bool local_fallback = false;
        int buffered_read_fd = -1;
        const detail::ScopedFd local_buffered_fd(
            prepare_worker_buffered_fd(state.cfg, buffered_read_fd));

        while (!state.failed.load()) {
            const uint64_t chunk_idx = state.next_chunk.fetch_add(1ULL);
            if (chunk_idx >= state.cfg.num_chunks) {
                break;
            }
            const uint64_t rel = chunk_idx * kPostReadChunkBytes;
            if (const uint64_t len =
                    std::min<uint64_t>(kPostReadChunkBytes, state.cfg.read_len - rel);
                !read_post_read_chunk(state, buffered_read_fd, rel, len, local_direct,
                                      local_fallback)) {
                return;
            }

            const auto slice_idx = static_cast<size_t>(rel / kSliceBytes);
            if (state.slice_remaining[slice_idx].fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
                const uint64_t slice_off = static_cast<uint64_t>(slice_idx) * kSliceBytes;
                const uint64_t slice_len =
                    std::min<uint64_t>(kSliceBytes, state.cfg.read_len - slice_off);
                {
                    std::scoped_lock lock(state.queue_mu);
                    state.pending.push_back(RegisterSlice{
                        .offset = static_cast<size_t>(slice_off),
                        .bytes = static_cast<size_t>(slice_len),
                    });
                }
                state.queue_cv.notify_one();
            }
        }

        if (local_direct) {
            state.any_direct.store(true);
        }
        if (local_fallback) {
            state.any_fallback.store(true);
        }
    } catch (const std::bad_alloc&) {
        state.record_fatal("post-read worker out of memory", true);
    } catch (const std::exception&) {
        state.record_fatal("post-read worker threw unexpected exception", true);
    }
}

void run_post_read_registrar(PostReadPipelineState& state) noexcept {
    try {
        if (const cudaError_t set_err = cudaSetDevice(state.cfg.device_id);
            set_err != cudaSuccess) {
            state.record_error(cuda_error_msg("cudaSetDevice failed in registrar", set_err));
            return;
        }

        for (;;) {
            RegisterSlice slice{};
            {
                std::unique_lock lock(state.queue_mu);
                state.queue_cv.wait(lock, [&state] {
                    return state.failed.load() || state.next_pending < state.pending.size() ||
                           state.readers_done;
                });
                if (state.failed.load() ||
                    (state.next_pending >= state.pending.size() && state.readers_done)) {
                    return;
                }
                slice = state.pending[state.next_pending];
                ++state.next_pending;
            }

            if (auto reg_res =
                    state.cfg.arena->pin_range(slice.offset, slice.bytes, state.cfg.register_mode);
                !reg_res.ok()) {
                state.record_error(std::move(reg_res.error));
                return;
            }
        }
    } catch (const std::bad_alloc&) {
        state.record_fatal("registrar worker out of memory", false);
    } catch (const std::exception&) {
        state.record_fatal("registrar worker threw unexpected exception", false);
    }
}

void dispatch_post_read_readers(PostReadPipelineState& state, size_t active_readers) {
    if (active_readers <= 1U) {
        run_post_read_reader(state);
        return;
    }
    std::vector<std::jthread> readers;
    readers.reserve(active_readers - 1U);
    FailWorkersOnUnwind fail_guard(&state.failed);
    for (size_t i = 1; i < active_readers; ++i) {
        readers.emplace_back(run_post_read_reader, std::ref(state));
    }
    fail_guard.failed = nullptr;
    run_post_read_reader(state);
}

Result<WarpReadStats> load_range_post_read_overlapped(const WarpFile& file, uint64_t file_offset,
                                                      uint64_t read_len, PinnedWarpArena& arena,
                                                      const PinnedLoadOptions& opts) {
    int device_id = 0;
    if (const cudaError_t dev_err = cudaGetDevice(&device_id); dev_err != cudaSuccess) {
        return Result<WarpReadStats>::failure(cuda_error_msg("cudaGetDevice failed", dev_err));
    }

    if (opts.read_mode == WarpReadMode::DirectWithFallback) {
        file.prepare_direct_io();
    }

    constexpr uint64_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
    const auto num_slices = static_cast<size_t>(((read_len - 1ULL) / kSliceBytes) + 1ULL);
    const uint64_t num_chunks = ((read_len - 1ULL) / kPostReadChunkBytes) + 1ULL;
    const size_t requested_threads =
        (opts.num_threads == 0U) ? default_stream_threads() : opts.num_threads;
    const size_t capped_threads = std::min<size_t>(requested_threads, kMaxVramStreamThreads);
    const auto active_readers =
        static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(capped_threads), num_chunks));

    PostReadPipelineState state;
    state.cfg = PostReadPipelineConfig{
        .file = &file,
        .arena = &arena,
        .file_offset = file_offset,
        .read_len = read_len,
        .num_chunks = num_chunks,
        .register_mode = opts.register_mode,
        .read_mode = opts.read_mode,
        .device_id = device_id,
    };
    state.pending.reserve(num_slices);
    for (size_t s = 0; s < num_slices; ++s) {
        const uint64_t slice_off = static_cast<uint64_t>(s) * kSliceBytes;
        const uint64_t slice_len = std::min<uint64_t>(kSliceBytes, read_len - slice_off);
        const auto chunks_in_slice =
            static_cast<size_t>(((slice_len - 1ULL) / kPostReadChunkBytes) + 1ULL);
        state.slice_remaining.emplace_back(chunks_in_slice);
    }

    {
        std::jthread registrar(run_post_read_registrar, std::ref(state));
        StopPipelineOnUnwind stop_guard(&state);
        dispatch_post_read_readers(state, active_readers);
        stop_guard.state = nullptr;
        state.signal_readers_done();
    }

    if (state.failed.load()) {
        if (!state.err_msg.empty()) {
            return Result<WarpReadStats>::failure(std::move(state.err_msg));
        }
        const char* fatal = state.fatal_err.load();
        return Result<WarpReadStats>::failure((fatal != nullptr) ? fatal
                                                                 : "post-read pipeline failed");
    }

    WarpReadStats stats;
    stats.bytes_read = read_len;
    stats.fell_back_to_buffered = state.any_fallback.load();
    stats.used_direct_io = state.any_direct.load() && !stats.fell_back_to_buffered;
    return Result<WarpReadStats>::success(stats);
}

} // namespace

// ---- PinnedWarpArena ----

Result<PinnedWarpArena> PinnedWarpArena::allocate_unregistered(size_t logical_size) {
    return allocate_unregistered(logical_size, PinnedHostMemory::global());
}

Result<PinnedWarpArena> PinnedWarpArena::allocate_unregistered(size_t logical_size,
                                                               PinnedHostMemory& manager) {
    auto reserved = manager.reserve_unregistered(logical_size);
    if (!reserved.ok()) {
        return Result<PinnedWarpArena>::failure(std::move(reserved.error));
    }
    PinnedWarpArena arena;
    arena.pinned_ = std::move(*reserved.block);
    return Result<PinnedWarpArena>::success(std::move(arena));
}

Result<bool> PinnedWarpArena::pin_range(size_t offset, size_t bytes, HostRegisterMode mode) {
    return pinned_.pin_range(offset, bytes, mode);
}

Result<bool> PinnedWarpArena::register_with_cuda(HostRegisterMode mode) {
    return pinned_.pin_with_cuda(mode);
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
        if (auto reg_res = arena.register_with_cuda(opts.register_mode); !reg_res.ok()) {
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

    if (read_len <= PinnedWarpLoader::kRegisterSliceBytes) {
        auto read_res = file.read_range_into(file_offset, read_len, arena.data(), opts.num_threads,
                                             opts.read_mode);
        if (!read_res.ok()) {
            return Result<PinnedWarpArena>::failure(std::move(read_res.error));
        }
        if (auto reg_res = arena.register_with_cuda(opts.register_mode); !reg_res.ok()) {
            return Result<PinnedWarpArena>::failure(std::move(reg_res.error));
        }
        arena.set_read_stats(*read_res.value);
        return Result<PinnedWarpArena>::success(std::move(arena));
    }

    auto stats_res = load_range_post_read_overlapped(file, file_offset, read_len, arena, opts);
    if (!stats_res.ok()) {
        return Result<PinnedWarpArena>::failure(std::move(stats_res.error));
    }
    arena.set_read_stats(*stats_res.value);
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

struct WarpVramStreamer::Impl {
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> events;
    void* raw_slab = nullptr;
    std::byte* aligned_slab = nullptr;
    size_t slot_bytes = 0;
    size_t num_workers = 0;
    size_t slots_per_worker = 0;
    int device_id = 0;
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;

    Impl() = default;
    ~Impl() { reset(); }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void reset() noexcept {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        if (raw_slab != nullptr) {
            (void)cudaFreeHost(raw_slab);
            raw_slab = nullptr;
        }
        aligned_slab = nullptr;
        for (cudaEvent_t& ev : events) {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        events.clear();
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

void WarpVramStreamer::ImplDeleter::operator()(Impl* ptr) const noexcept {
    std::default_delete<Impl>{}(ptr);
}

Result<WarpVramStreamer> WarpVramStreamer::create_pool(size_t num_workers, size_t slots_per_worker,
                                                       size_t slot_bytes, WarpReadMode read_mode) {
    if (auto valid_slot = validate_stream_slot_bytes(slot_bytes); !valid_slot.ok()) {
        return Result<WarpVramStreamer>::failure(std::move(valid_slot.error));
    }
    if (num_workers == 0U || slots_per_worker == 0U || slots_per_worker > 2U) {
        return Result<WarpVramStreamer>::failure("invalid WarpVramStreamer pool geometry");
    }

    const size_t total_slots = num_workers * slots_per_worker;
    if (slot_bytes > (std::numeric_limits<size_t>::max() - kWarpAlign4K) / total_slots) {
        return Result<WarpVramStreamer>::failure("WarpVramStreamer staging slab size overflow");
    }
    const size_t slab_bytes = total_slots * slot_bytes;

    int device_id = 0;
    if (const cudaError_t dev_err = cudaGetDevice(&device_id); dev_err != cudaSuccess) {
        return Result<WarpVramStreamer>::failure(cuda_error_msg("cudaGetDevice failed", dev_err));
    }

    auto impl = std::make_unique<Impl>();
    impl->slot_bytes = slot_bytes;
    impl->num_workers = num_workers;
    impl->slots_per_worker = slots_per_worker;
    impl->device_id = device_id;
    impl->read_mode = read_mode;

    if (const cudaError_t s_err = cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
        s_err != cudaSuccess) {
        return Result<WarpVramStreamer>::failure(
            cuda_error_msg("cudaStreamCreateWithFlags failed", s_err));
    }

    impl->events.reserve(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        cudaEvent_t ev = nullptr;
        if (const cudaError_t e_err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            e_err != cudaSuccess) {
            return Result<WarpVramStreamer>::failure(
                cuda_error_msg("cudaEventCreateWithFlags failed", e_err));
        }
        impl->events.push_back(ev);
    }

    void* raw = nullptr;
    if (const cudaError_t h_err = cudaHostAlloc(&raw, slab_bytes, cudaHostAllocPortable);
        h_err != cudaSuccess) {
        return Result<WarpVramStreamer>::failure(cuda_error_msg("cudaHostAlloc failed", h_err));
    }
    if ((reinterpret_cast<uintptr_t>(raw) % kWarpAlign4K) == 0U) {
        impl->raw_slab = raw;
        impl->aligned_slab = static_cast<std::byte*>(raw);
    } else {
        (void)cudaFreeHost(raw);
        void* fallback_raw = nullptr;
        if (const cudaError_t fb_err =
                cudaHostAlloc(&fallback_raw, slab_bytes + kWarpAlign4K, cudaHostAllocPortable);
            fb_err != cudaSuccess) {
            return Result<WarpVramStreamer>::failure(
                cuda_error_msg("cudaHostAlloc failed", fb_err));
        }
        impl->raw_slab = fallback_raw;
        impl->aligned_slab = align_ptr_up(static_cast<std::byte*>(fallback_raw), kWarpAlign4K);
    }

    WarpVramStreamer streamer;
    streamer.impl_.reset(impl.release());
    return Result<WarpVramStreamer>::success(std::move(streamer));
}

Result<WarpVramStreamer> WarpVramStreamer::create(const VramStreamOptions& opts) {
    if (auto valid_slot = validate_stream_slot_bytes(opts.slot_bytes); !valid_slot.ok()) {
        return Result<WarpVramStreamer>::failure(std::move(valid_slot.error));
    }
    const size_t requested_threads =
        (opts.num_threads == 0U) ? default_stream_threads() : opts.num_threads;
    const size_t num_workers = std::min<size_t>(requested_threads, kMaxVramStreamThreads);
    return create_pool(num_workers, 2U, opts.slot_bytes, opts.read_mode);
}

// Streams a 4 KiB-aligned .warp range into GPU VRAM via overlapped pinned staging and async H2D.
Result<WarpReadStats> WarpVramStreamer::stream_range_into(const WarpFile& file,
                                                          uint64_t file_offset, uint64_t copy_bytes,
                                                          uint64_t aligned_read_bytes,
                                                          void* dst_vram, size_t dst_capacity) {
    if (impl_ == nullptr) {
        return Result<WarpReadStats>::failure("WarpVramStreamer is not initialized");
    }
    if (auto valid = validate_stream_range_args(file, file_offset, copy_bytes, aligned_read_bytes,
                                                dst_vram, dst_capacity);
        !valid.ok()) {
        return Result<WarpReadStats>::failure(std::move(valid.error));
    }

    int current_device = 0;
    if (const cudaError_t dev_err = cudaGetDevice(&current_device); dev_err != cudaSuccess) {
        return Result<WarpReadStats>::failure(cuda_error_msg("cudaGetDevice failed", dev_err));
    }
    if (current_device != impl_->device_id) {
        return Result<WarpReadStats>::failure(
            std::format("WarpVramStreamer CUDA device mismatch (created on device {}, called on "
                        "device {})",
                        impl_->device_id, current_device));
    }

    if (impl_->read_mode == WarpReadMode::DirectWithFallback) {
        file.prepare_direct_io();
    }

    const auto slot_bytes_u64 = static_cast<uint64_t>(impl_->slot_bytes);
    const uint64_t num_chunks = ((aligned_read_bytes - 1ULL) / slot_bytes_u64) + 1ULL;
    const auto active_workers = static_cast<size_t>(
        std::min<uint64_t>(impl_->num_workers, std::max<uint64_t>(1ULL, num_chunks / 2ULL)));

    VramStreamSharedState shared;
    shared.cfg = VramStreamConfig{
        .file = &file,
        .dst_bytes = static_cast<std::byte*>(dst_vram),
        .aligned_slab = impl_->aligned_slab,
        .events = impl_->events,
        .stream = impl_->stream,
        .file_offset = file_offset,
        .copy_bytes = copy_bytes,
        .aligned_read_bytes = aligned_read_bytes,
        .slot_bytes = impl_->slot_bytes,
        .num_chunks = num_chunks,
        .slot_stride = impl_->slots_per_worker,
        .active_slots_per_worker = (num_chunks == 1ULL) ? 1U : impl_->slots_per_worker,
        .device_id = impl_->device_id,
        .read_mode = impl_->read_mode,
    };

    // Synchronize the CUDA stream on stack unwind so async H2D never reads a freed slab.
    StreamSyncOnUnwind sync_guard(impl_->stream);
    dispatch_vram_stream_workers(shared, active_workers);
    sync_guard.stream = nullptr;

    const cudaError_t sync_err = cudaStreamSynchronize(impl_->stream);
    if (shared.failed.load()) {
        if (!shared.err_msg.empty()) {
            return Result<WarpReadStats>::failure(std::move(shared.err_msg));
        }
        const char* fatal = shared.fatal_err.load();
        return Result<WarpReadStats>::failure((fatal != nullptr) ? fatal
                                                                 : "vram stream worker failed");
    }
    if (sync_err != cudaSuccess) {
        return Result<WarpReadStats>::failure(
            cuda_error_msg("cudaStreamSynchronize failed", sync_err));
    }

    WarpReadStats stats;
    stats.bytes_read = aligned_read_bytes;
    stats.fell_back_to_buffered = shared.any_fallback.load();
    stats.used_direct_io = shared.any_direct.load() && !stats.fell_back_to_buffered;
    return Result<WarpReadStats>::success(stats);
}

Result<WarpReadStats> WarpVramStreamer::stream_section_into(const WarpFile& file,
                                                            std::string_view section_name,
                                                            void* dst_vram, size_t dst_capacity) {
    if (impl_ == nullptr) {
        return Result<WarpReadStats>::failure("WarpVramStreamer is not initialized");
    }
    const SectionEntry* sec = file.find_section(section_name);
    if (sec == nullptr) {
        return Result<WarpReadStats>::failure("section not found: '" + std::string(section_name) +
                                              "'");
    }
    return stream_range_into(file, sec->offset, sec->size, sec->stored_size, dst_vram,
                             dst_capacity);
}

Result<WarpReadStats> WarpVramStreamer::stream_range(const WarpFile& file, uint64_t file_offset,
                                                     uint64_t copy_bytes,
                                                     uint64_t aligned_read_bytes, void* dst_vram,
                                                     size_t dst_capacity,
                                                     const VramStreamOptions& opts) {
    if (auto valid = validate_stream_range_args(file, file_offset, copy_bytes, aligned_read_bytes,
                                                dst_vram, dst_capacity);
        !valid.ok()) {
        return Result<WarpReadStats>::failure(std::move(valid.error));
    }
    if (auto valid_slot = validate_stream_slot_bytes(opts.slot_bytes); !valid_slot.ok()) {
        return Result<WarpReadStats>::failure(std::move(valid_slot.error));
    }

    const auto slot_bytes =
        static_cast<size_t>(std::min<uint64_t>(opts.slot_bytes, aligned_read_bytes));
    const uint64_t num_chunks =
        ((aligned_read_bytes - 1ULL) / static_cast<uint64_t>(slot_bytes)) + 1ULL;
    const size_t requested_threads =
        (opts.num_threads == 0U) ? default_stream_threads() : opts.num_threads;
    const size_t capped_threads = std::min<size_t>(requested_threads, kMaxVramStreamThreads);
    const size_t slots_per_worker = (num_chunks == 1ULL) ? 1U : 2U;
    const auto num_workers = static_cast<size_t>(
        std::min<uint64_t>(capped_threads, std::max<uint64_t>(1ULL, num_chunks / 2ULL)));

    auto streamer_res = create_pool(num_workers, slots_per_worker, slot_bytes, opts.read_mode);
    if (!streamer_res.ok()) {
        return Result<WarpReadStats>::failure(std::move(streamer_res.error));
    }
    return streamer_res.value->stream_range_into(file, file_offset, copy_bytes, aligned_read_bytes,
                                                 dst_vram, dst_capacity);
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
    if (const cudaError_t err = cudaMalloc(&dev_ptr, bytes); err != cudaSuccess) {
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
            checkpoint, plan.tensors, plan.vram_total, opts.staging_slot_bytes,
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
