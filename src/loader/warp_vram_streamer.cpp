#include "warpinfer/warp_loader.hpp"

#include "loader_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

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
        shared.record_error(detail::cuda_error_msg("cudaMemcpyAsync H2D failed", copy_err));
        return false;
    }
    if (rec_err != cudaSuccess) {
        shared.record_error(detail::cuda_error_msg("cudaEventRecord failed", rec_err));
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
            shared.record_error(detail::cuda_error_msg("cudaEventSynchronize failed", ev_err));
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
            shared.record_error(
                detail::cuda_error_msg("cudaSetDevice failed in streamer worker", set_err));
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
    detail::FailWorkersOnUnwind fail_guard(&shared.failed);
    for (size_t i = 1; i < active_workers; ++i) {
        pool.emplace_back(run_vram_stream_worker, std::ref(shared), i);
    }
    fail_guard.failed = nullptr;
    run_vram_stream_worker(shared, 0U);
}

} // namespace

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
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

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
        return Result<WarpVramStreamer>::failure(
            detail::cuda_error_msg("cudaGetDevice failed", dev_err));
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
            detail::cuda_error_msg("cudaStreamCreateWithFlags failed", s_err));
    }

    impl->events.reserve(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        cudaEvent_t ev = nullptr;
        if (const cudaError_t e_err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            e_err != cudaSuccess) {
            return Result<WarpVramStreamer>::failure(
                detail::cuda_error_msg("cudaEventCreateWithFlags failed", e_err));
        }
        impl->events.push_back(ev);
    }

    void* raw = nullptr;
    if (const cudaError_t h_err = cudaHostAlloc(&raw, slab_bytes, cudaHostAllocPortable);
        h_err != cudaSuccess) {
        return Result<WarpVramStreamer>::failure(
            detail::cuda_error_msg("cudaHostAlloc failed", h_err));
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
                detail::cuda_error_msg("cudaHostAlloc failed", fb_err));
        }
        impl->raw_slab = fallback_raw;
        impl->aligned_slab =
            detail::align_ptr_up(static_cast<std::byte*>(fallback_raw), kWarpAlign4K);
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
        (opts.num_threads == 0U) ? detail::default_stream_threads() : opts.num_threads;
    const size_t num_workers = std::min<size_t>(requested_threads, detail::kMaxVramStreamThreads);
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
        return Result<WarpReadStats>::failure(
            detail::cuda_error_msg("cudaGetDevice failed", dev_err));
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
            detail::cuda_error_msg("cudaStreamSynchronize failed", sync_err));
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
        (opts.num_threads == 0U) ? detail::default_stream_threads() : opts.num_threads;
    const size_t capped_threads =
        std::min<size_t>(requested_threads, detail::kMaxVramStreamThreads);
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
        return Result<CudaDeviceArena>::failure(detail::cuda_error_msg("cudaMalloc failed", err));
    }
    CudaDeviceArena arena;
    arena.ptr_ = dev_ptr;
    arena.size_ = bytes;
    return Result<CudaDeviceArena>::success(std::move(arena));
}

} // namespace warpinfer
