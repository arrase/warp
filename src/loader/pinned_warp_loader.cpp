#include "warpinfer/warp_loader.hpp"

#include "format_internal.hpp"
#include "loader_internal.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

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
            state.record_error(
                detail::cuda_error_msg("cudaSetDevice failed in registrar", set_err));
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
    detail::FailWorkersOnUnwind fail_guard(&state.failed);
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
        return Result<WarpReadStats>::failure(
            detail::cuda_error_msg("cudaGetDevice failed", dev_err));
    }

    if (opts.read_mode == WarpReadMode::DirectWithFallback) {
        file.prepare_direct_io();
    }

    constexpr uint64_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
    const auto num_slices = static_cast<size_t>(((read_len - 1ULL) / kSliceBytes) + 1ULL);
    const uint64_t num_chunks = ((read_len - 1ULL) / kPostReadChunkBytes) + 1ULL;
    const size_t requested_threads =
        (opts.num_threads == 0U) ? detail::default_stream_threads() : opts.num_threads;
    const size_t capped_threads =
        std::min<size_t>(requested_threads, detail::kMaxVramStreamThreads);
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

} // namespace warpinfer
