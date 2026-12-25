#include "warp/warp_loader.hpp"

#include "loader_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace warp {

namespace {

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
                detail::cuda_error_msg("cudaStreamCreateWithFlags failed", s_err));
        }
        for (size_t s = 0; s < num_slots; ++s) {
            if (const cudaError_t e_err =
                    cudaEventCreateWithFlags(&state.events[s], cudaEventDisableTiming);
                e_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    detail::cuda_error_msg("cudaEventCreateWithFlags failed", e_err));
            }
            void* raw = nullptr;
            if (const cudaError_t h_err = cudaHostAlloc(&raw, slot_bytes, cudaHostAllocPortable);
                h_err != cudaSuccess) {
                return Result<StagingWorkerState>::failure(
                    detail::cuda_error_msg("cudaHostAlloc failed", h_err));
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
                        detail::cuda_error_msg("cudaHostAlloc failed", fb_err));
                }
                state.raw_slots[s] = fallback_raw;
                state.aligned_slots[s] =
                    detail::align_ptr_up(static_cast<std::byte*>(fallback_raw), kWarpAlign4K);
            }
        }
        return Result<StagingWorkerState>::success(std::move(state));
    }
};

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
                return Result<bool>::failure(
                    detail::cuda_error_msg("cudaEventSynchronize failed", ev_err));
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
            return Result<bool>::failure(
                detail::cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
        }
        if (const cudaError_t rec_err = cudaEventRecord(worker.events[s], worker.stream);
            rec_err != cudaSuccess) {
            return Result<bool>::failure(detail::cuda_error_msg("cudaEventRecord failed", rec_err));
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
        return Result<bool>::failure(
            detail::cuda_error_msg("cudaStreamSynchronize failed", sync_err));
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
    const size_t num_workers = std::min<size_t>(detail::default_stream_threads(), tasks.size());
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
            if (result.vram_base != nullptr) {
                view.device_ptr = static_cast<std::byte*>(result.vram_base) + item.arena_offset;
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

Result<bool> allocate_vram_arena(uint64_t vram_total, const ExternalVramAllocFn* external_alloc,
                                 StagedSafetensorsResult& result) {
    if (vram_total == 0U) {
        return Result<bool>::success(true);
    }
    if (external_alloc != nullptr) {
        auto ext_res = (*external_alloc)(static_cast<size_t>(vram_total));
        if (!ext_res.ok()) {
            return Result<bool>::failure(std::move(ext_res.error));
        }
        if (*ext_res.value == nullptr) {
            return Result<bool>::failure(
                "SafetensorsCudaStaging external VRAM allocator returned null pointer");
        }
        if ((std::bit_cast<uintptr_t>(*ext_res.value) % kWarpPlaneAlign) != 0U) {
            return Result<bool>::failure(
                "SafetensorsCudaStaging external VRAM pointer must be 256-byte aligned");
        }
        result.vram_base = *ext_res.value;
        return Result<bool>::success(true);
    }
    auto vram_res = CudaDeviceArena::allocate(static_cast<size_t>(vram_total));
    if (!vram_res.ok()) {
        return Result<bool>::failure(std::move(vram_res.error));
    }
    result.vram_arena = std::move(*vram_res.value);
    result.vram_base = result.vram_arena.data();
    return Result<bool>::success(true);
}

Result<bool> allocate_staging_arenas(const StagedTensorPlan& plan,
                                     const ExternalVramAllocFn* external_alloc,
                                     StagedSafetensorsResult& result) {
    if (auto vram_res = allocate_vram_arena(plan.vram_total, external_alloc, result);
        !vram_res.ok()) {
        return vram_res;
    }
    if (plan.portable_total > 0U) {
        auto port_res =
            PinnedWarpArena::allocate_unregistered(static_cast<size_t>(plan.portable_total));
        if (!port_res.ok()) {
            return Result<bool>::failure(std::move(port_res.error));
        }
        result.pinned_portable_arena = std::move(*port_res.value);
    }
    if (plan.mapped_total > 0U) {
        auto map_res =
            PinnedWarpArena::allocate_unregistered(static_cast<size_t>(plan.mapped_total));
        if (!map_res.ok()) {
            return Result<bool>::failure(std::move(map_res.error));
        }
        result.pinned_mapped_arena = std::move(*map_res.value);
    }
    return Result<bool>::success(true);
}

Result<bool> register_pinned_arenas(const StagedTensorPlan& plan, StagedSafetensorsResult& result) {
    if (plan.portable_total > 0U) {
        if (auto reg_res =
                result.pinned_portable_arena.register_with_cuda(HostRegisterMode::Portable);
            !reg_res.ok()) {
            return Result<bool>::failure(std::move(reg_res.error));
        }
    }
    if (plan.mapped_total > 0U) {
        if (auto reg_res =
                result.pinned_mapped_arena.register_with_cuda(HostRegisterMode::PortableMapped);
            !reg_res.ok()) {
            return Result<bool>::failure(std::move(reg_res.error));
        }
    }
    return Result<bool>::success(true);
}

Result<StagedSafetensorsResult> load_staged_impl(const SafetensorsCheckpoint& checkpoint,
                                                 const TensorPlacementFn& route,
                                                 const ExternalVramAllocFn* external_alloc,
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

    if (auto alloc_res = allocate_staging_arenas(plan, external_alloc, result); !alloc_res.ok()) {
        return Result<StagedSafetensorsResult>::failure(std::move(alloc_res.error));
    }

    if (!plan.tensors.empty()) {
        checkpoint.advise_sequential();
    }

    if (plan.stats.vram_tensors > 0U) {
        if (auto vram_stream_res = stream_vram_tensors(
                checkpoint, plan.tensors, plan.vram_total, opts.staging_slot_bytes,
                opts.advise_dontneed, result.vram_base, result.stats.madvise_calls);
            !vram_stream_res.ok()) {
            return Result<StagedSafetensorsResult>::failure(std::move(vram_stream_res.error));
        }
    }

    if (plan.stats.pinned_portable_tensors > 0U || plan.stats.pinned_mapped_tensors > 0U) {
        copy_host_arena_parallel(checkpoint, plan.tensors, result.pinned_portable_arena.data(),
                                 result.pinned_mapped_arena.data(), opts.advise_dontneed,
                                 result.stats.madvise_calls);
    }

    if (auto reg_res = register_pinned_arenas(plan, result); !reg_res.ok()) {
        return Result<StagedSafetensorsResult>::failure(std::move(reg_res.error));
    }

    build_staged_views(plan.tensors, result);
    return Result<StagedSafetensorsResult>::success(std::move(result));
}

} // namespace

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
    return load_staged_impl(checkpoint, route, nullptr, opts);
}

Result<StagedSafetensorsResult> SafetensorsCudaStaging::load_into_external_vram(
    const SafetensorsCheckpoint& checkpoint, const TensorPlacementFn& route,
    const ExternalVramAllocFn& alloc_vram, const SafetensorsStagingOptions& opts) {
    if (!alloc_vram) {
        return Result<StagedSafetensorsResult>::failure(
            "SafetensorsCudaStaging alloc_vram callback must be callable");
    }
    return load_staged_impl(checkpoint, route, &alloc_vram, opts);
}

} // namespace warp
