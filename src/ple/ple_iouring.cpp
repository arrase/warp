#include "warp/ple/ple_host.hpp"

#include "warp/checked_math.hpp"
#include "warp/noexcept_mutex_lock.hpp"

#include <fcntl.h>
#include <liburing.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace warp::ple {
namespace {

constexpr uint32_t kMaxQueueDepth = 512U;

class ScopedFd {
  public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() noexcept {
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
    }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&&) = delete;
    ScopedFd& operator=(ScopedFd&&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }

  private:
    int fd_;
};

struct RealRingState final : PleIoUringRing {
    struct io_uring ring{};
    struct io_uring_cqe* last_cqe = nullptr;
};

void publish_sync_flag(std::atomic<uint32_t>* sync_flag, uint32_t sync_seq,
                       warp_status_t status) noexcept {
    if (sync_flag == nullptr) {
        return;
    }
    const uint32_t masked_seq = sync_seq & kPleSyncSeqMask;
    const uint32_t val = (status == WARP_OK) ? masked_seq : (kPleSyncAbortBit | masked_seq);
    sync_flag->store(val);
}

int real_open(PleIoUringContext* /*ctx*/, const char* path, int flags) noexcept {
    return ::open(path, flags);
}

int real_close(PleIoUringContext* /*ctx*/, int fd) noexcept {
    return ::close(fd);
}

ssize_t real_pread(PleIoUringContext* /*ctx*/, int fd, std::byte* buf, size_t count,
                   off_t offset) noexcept {
    ssize_t rc = 0;
    do {
        rc = ::pread(fd, buf, count, offset);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

int real_fadvise(PleIoUringContext* /*ctx*/, int fd, off_t offset, off_t len, int advice) noexcept {
    return ::posix_fadvise(fd, offset, len, advice);
}

int real_queue_init_params(PleIoUringContext* /*ctx*/, const PleIoRingInitParams& params,
                           std::unique_ptr<PleIoUringRing>& out_ring) {
    auto state = std::make_unique<RealRingState>();
    struct io_uring_params ring_params{};
    ring_params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;

    if (const int rc = ::io_uring_queue_init_params(params.entries, &state->ring, &ring_params);
        rc < 0) {
        return rc;
    }
    out_ring = std::move(state);
    return 0;
}

void real_queue_exit(PleIoUringContext* /*ctx*/, PleIoUringRing* ring) noexcept {
    if (ring == nullptr) {
        return;
    }
    auto* state = static_cast<RealRingState*>(ring);
    ::io_uring_queue_exit(&state->ring);
}

int real_register_files(PleIoUringContext* /*ctx*/, PleIoUringRing* ring, const int* fds,
                        uint32_t nr_files) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    return ::io_uring_register_files(&state->ring, fds, nr_files);
}

int real_register_buffers(PleIoUringContext* /*ctx*/, PleIoUringRing* ring, std::byte* const* bufs,
                          const size_t* lens, uint32_t nr_bufs) noexcept {
    constexpr size_t kMaxRegisteredBufs = static_cast<size_t>(kMaxQueueDepth) + 1U;
    if (nr_bufs == 0U || nr_bufs > kMaxRegisteredBufs) {
        return -EINVAL;
    }
    std::array<struct iovec, kMaxRegisteredBufs> iovs{};
    for (uint32_t i = 0U; i < nr_bufs; ++i) {
        iovs[i].iov_base = bufs[i];
        iovs[i].iov_len = lens[i];
    }
    auto* state = static_cast<RealRingState*>(ring);
    return ::io_uring_register_buffers(&state->ring, iovs.data(), nr_bufs);
}

int real_prep_read_fixed(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                         const PleIoReadOp& op) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    struct io_uring_sqe* sqe = ::io_uring_get_sqe(&state->ring);
    if (sqe == nullptr) {
        return -EAGAIN;
    }
    ::io_uring_prep_read_fixed(sqe, op.fd_index, op.buf, op.nbytes, op.offset,
                               static_cast<int>(op.buf_index));
    if (op.fixed_file) {
        ::io_uring_sqe_set_flags(sqe, static_cast<unsigned int>(sqe->flags) | IOSQE_FIXED_FILE);
    }
    ::io_uring_sqe_set_data64(sqe, op.user_data);
    return 0;
}

int real_prep_cancel(PleIoUringContext* /*ctx*/, PleIoUringRing* ring, uint64_t target_user_data,
                     uint64_t cancel_user_data, uint32_t flags) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    struct io_uring_sqe* sqe = ::io_uring_get_sqe(&state->ring);
    if (sqe == nullptr) {
        return -EAGAIN;
    }
    ::io_uring_prep_cancel64(sqe, target_user_data, static_cast<int>(flags));
    ::io_uring_sqe_set_data64(sqe, cancel_user_data);
    return 0;
}

int real_submit_and_wait(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                         uint32_t wait_nr) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    int rc = 0;
    do {
        rc = ::io_uring_submit_and_wait(&state->ring, wait_nr);
    } while (rc == -EINTR);
    return rc;
}

int real_peek_cqe(PleIoUringContext* /*ctx*/, PleIoUringRing* ring, PleIoCqe& out_cqe) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    struct io_uring_cqe* cqe = nullptr;
    if (const int rc = ::io_uring_peek_cqe(&state->ring, &cqe); rc < 0) {
        return rc;
    }
    state->last_cqe = cqe;
    out_cqe.user_data = cqe->user_data;
    out_cqe.res = cqe->res;
    out_cqe.flags = cqe->flags;
    return 0;
}

void real_cqe_seen(PleIoUringContext* /*ctx*/, PleIoUringRing* ring) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    if (state->last_cqe != nullptr) {
        ::io_uring_cqe_seen(&state->ring, state->last_cqe);
        state->last_cqe = nullptr;
    }
}

} // namespace

PleIoUringOps default_ple_iouring_ops() noexcept {
    return PleIoUringOps{
        .ctx = nullptr,
        .open_fn = &real_open,
        .close_fn = &real_close,
        .pread_fn = &real_pread,
        .fadvise_fn = &real_fadvise,
        .queue_init_params_fn = &real_queue_init_params,
        .queue_exit_fn = &real_queue_exit,
        .register_files_fn = &real_register_files,
        .register_buffers_fn = &real_register_buffers,
        .prep_read_fixed_fn = &real_prep_read_fixed,
        .prep_cancel_fn = &real_prep_cancel,
        .submit_and_wait_fn = &real_submit_and_wait,
        .peek_cqe_fn = &real_peek_cqe,
        .cqe_seen_fn = &real_cqe_seen,
    };
}

PleIoUringEngine::~PleIoUringEngine() noexcept {
    close();
}

namespace {

[[nodiscard]] PleIoUringOps resolve_ple_iouring_ops(const PleIoUringOps* ops) noexcept {
    const PleIoUringOps defaults = default_ple_iouring_ops();
    PleIoUringOps resolved = (ops != nullptr) ? *ops : defaults;
    if (resolved.open_fn == nullptr) {
        resolved.open_fn = defaults.open_fn;
    }
    if (resolved.close_fn == nullptr) {
        resolved.close_fn = defaults.close_fn;
    }
    if (resolved.pread_fn == nullptr) {
        resolved.pread_fn = defaults.pread_fn;
    }
    if (resolved.fadvise_fn == nullptr) {
        resolved.fadvise_fn = defaults.fadvise_fn;
    }
    if (resolved.queue_init_params_fn == nullptr) {
        resolved.queue_init_params_fn = defaults.queue_init_params_fn;
    }
    if (resolved.queue_exit_fn == nullptr) {
        resolved.queue_exit_fn = defaults.queue_exit_fn;
    }
    if (resolved.register_files_fn == nullptr) {
        resolved.register_files_fn = defaults.register_files_fn;
    }
    if (resolved.register_buffers_fn == nullptr) {
        resolved.register_buffers_fn = defaults.register_buffers_fn;
    }
    if (resolved.prep_read_fixed_fn == nullptr) {
        resolved.prep_read_fixed_fn = defaults.prep_read_fixed_fn;
    }
    if (resolved.prep_cancel_fn == nullptr) {
        resolved.prep_cancel_fn = defaults.prep_cancel_fn;
    }
    if (resolved.submit_and_wait_fn == nullptr) {
        resolved.submit_and_wait_fn = defaults.submit_and_wait_fn;
    }
    if (resolved.peek_cqe_fn == nullptr) {
        resolved.peek_cqe_fn = defaults.peek_cqe_fn;
    }
    if (resolved.cqe_seen_fn == nullptr) {
        resolved.cqe_seen_fn = defaults.cqe_seen_fn;
    }
    return resolved;
}

} // namespace

warp_status_t PleIoUringEngine::open_backing_fd() noexcept {
    int opened_fd = ops_.open_fn(ops_.ctx, cfg_.file_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (opened_fd < 0 && errno == EINVAL) {
        counters_.direct_fallback_events.fetch_add(1ULL);
        opened_fd = ops_.open_fn(ops_.ctx, cfg_.file_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (opened_fd < 0) {
            return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
        }
        io_.direct_io = false;
        io_.use_pread_fallback = true;
    } else if (opened_fd < 0) {
        return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
    } else {
        io_.direct_io = true;
        io_.use_pread_fallback = false;
    }
    io_.fd = opened_fd;
    return WARP_OK;
}

warp_status_t PleIoUringEngine::init_uring_resources() {
    if (const int rc = ops_.queue_init_params_fn(
            ops_.ctx,
            PleIoRingInitParams{
                .entries = std::bit_ceil(std::max<uint32_t>(io_.queue_depth * 2U, 16U)),
            },
            io_.ring);
        rc < 0) {
        close();
        return (rc == -ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_IO;
    }

    const uint32_t num_bufs = io_.queue_depth + 1U;
    std::vector<std::byte*> buf_ptrs(num_bufs, nullptr);
    std::vector<size_t> buf_lens(num_bufs, kPleBounceSlotBytes);
    for (uint32_t i = 0U; i < io_.queue_depth; ++i) {
        buf_ptrs[i] = io_.bounce_pages[i].bytes.data();
    }
    buf_ptrs[io_.keepalive_buf_index] = io_.bounce_pages[io_.keepalive_buf_index].bytes.data();
    buf_lens[io_.keepalive_buf_index] = kPleKeepAliveBufBytes;

    if (const int rc = ops_.register_buffers_fn(ops_.ctx, io_.ring.get(), buf_ptrs.data(),
                                                buf_lens.data(), num_bufs);
        rc < 0) {
        close();
        return (rc == -ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_IO;
    }

    io_.fixed_file_registered =
        (ops_.register_files_fn(ops_.ctx, io_.ring.get(), &io_.fd, 1U) == 0);
    return WARP_OK;
}

warp_status_t PleIoUringEngine::open(const PleIoUringConfig& cfg, PleRowCache* row_cache,
                                     const PleIoUringOps* ops) {
    close();

    if (cfg.file_path.empty() || cfg.queue_depth == 0U || cfg.queue_depth > kMaxQueueDepth ||
        (cfg.section_file_offset % kPlePageBytes) != 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.row_count > 0ULL) {
        const uint64_t sec_bytes = compute_ple_section_bytes(cfg.row_count);
        uint64_t section_end = 0ULL;
        if (sec_bytes == 0ULL || !checked_add(cfg.section_file_offset, sec_bytes, section_end)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    ops_ = resolve_ple_iouring_ops(ops);
    row_cache_ = row_cache;
    io_.queue_depth = cfg.queue_depth;
    io_.keepalive_buf_index = cfg.queue_depth;
    counters_.cancel_requested.store(false);

    try {
        cfg_ = cfg;
        static_assert(kPleBounceSlotBytes == kPlePageBytes);
        static_assert(kPleKeepAliveBufBytes == kPlePageBytes);
        io_.bounce_pages.assign(static_cast<size_t>(io_.queue_depth) + 1U, PleAlignedPage{});
        io_.slots.assign(io_.queue_depth, detail::PleInflightSlot{});

        if (const warp_status_t fd_status = open_backing_fd(); fd_status != WARP_OK) {
            close();
            return fd_status;
        }
        return io_.use_pread_fallback ? WARP_OK : init_uring_resources();
    } catch (const std::bad_alloc&) {
        close();
        return WARP_ERR_OUT_OF_MEMORY;
    }
}

void PleIoUringEngine::teardown_ring() noexcept {
    if (io_.ring != nullptr) {
        cancel_inflight();
        ops_.queue_exit_fn(ops_.ctx, io_.ring.get());
        io_.ring.reset();
    }
    io_.fixed_file_registered = false;
    io_.keepalive_active = false;
    io_.keepalive_user_data = 0ULL;
    io_.inflight_reads = 0U;
    io_.inflight_cancels = 0U;
    io_.sync_inflight_stats(counters_);
}

uint64_t detail::PleRingRuntime::alloc_sqe_tag() noexcept {
    uint64_t tag = next_tag++;
    if ((tag & kPleCancelUserDataBit) != 0ULL || tag == 0ULL) {
        next_tag = 1ULL;
        tag = next_tag++;
    }
    return tag;
}

uint32_t detail::PleRingRuntime::find_active_slot(uint64_t user_data) const noexcept {
    for (uint32_t s = 0U; s < queue_depth; ++s) {
        if (slots[s].active && slots[s].user_data == user_data) {
            return s;
        }
    }
    return queue_depth;
}

uint32_t detail::PleRingRuntime::find_free_slot() const noexcept {
    for (uint32_t s = 0U; s < queue_depth; ++s) {
        if (!slots[s].active) {
            return s;
        }
    }
    return queue_depth;
}

void detail::PleRingRuntime::sync_inflight_stats(PleAtomicCounters& counters) const noexcept {
    counters.inflight_sqes.store(inflight_reads);
    counters.inflight_cancels.store(inflight_cancels);
}

void PleIoUringEngine::close() noexcept {
    teardown_ring();
    if (io_.fd >= 0) {
        (void)ops_.close_fn(ops_.ctx, io_.fd);
        io_.fd = -1;
    }
    std::vector<PleAlignedPage>{}.swap(io_.bounce_pages);
    io_.slots.clear();
    io_.direct_io = false;
    io_.use_pread_fallback = false;
    io_.queue_depth = 0U;
    io_.keepalive_buf_index = 0U;
}

uint32_t PleIoUringEngine::queue_inflight_cancels() noexcept {
    uint32_t queued_cancels = 0U;
    for (uint32_t s = 0U; s < io_.queue_depth; ++s) {
        if (!io_.slots[s].active) {
            continue;
        }
        if (const uint64_t cancel_tag = detail::kPleCancelUserDataBit | static_cast<uint64_t>(s);
            ops_.prep_cancel_fn(ops_.ctx, io_.ring.get(), io_.slots[s].user_data, cancel_tag, 0U) ==
            0) {
            ++io_.inflight_cancels;
            ++queued_cancels;
        }
    }
    if (io_.keepalive_active) {
        if (const uint64_t cancel_tag =
                detail::kPleCancelUserDataBit | static_cast<uint64_t>(io_.keepalive_buf_index);
            ops_.prep_cancel_fn(ops_.ctx, io_.ring.get(), io_.keepalive_user_data, cancel_tag,
                                0U) == 0) {
            ++io_.inflight_cancels;
            ++queued_cancels;
        }
    }
    io_.sync_inflight_stats(counters_);
    return queued_cancels;
}

void PleIoUringEngine::consume_cancel_cqe(const PleIoCqe& cqe) noexcept {
    if ((cqe.user_data & detail::kPleCancelUserDataBit) != 0ULL) {
        if (io_.inflight_cancels > 0U) {
            --io_.inflight_cancels;
        }
        return;
    }
    if (io_.keepalive_active && cqe.user_data == io_.keepalive_user_data) {
        io_.keepalive_active = false;
        io_.keepalive_user_data = 0ULL;
        if (io_.inflight_reads > 0U) {
            --io_.inflight_reads;
        }
        if (cqe.res == -ECANCELED) {
            counters_.cancelled_reads.fetch_add(1ULL);
        }
        return;
    }
    if (const uint32_t slot_idx = io_.find_active_slot(cqe.user_data); slot_idx < io_.queue_depth) {
        io_.slots[slot_idx].active = false;
        if (io_.inflight_reads > 0U) {
            --io_.inflight_reads;
        }
        if (cqe.res == -ECANCELED) {
            counters_.cancelled_reads.fetch_add(1ULL);
        }
    }
}

void PleIoUringEngine::cancel_inflight() noexcept {
    if (io_.ring == nullptr || (io_.inflight_reads == 0U && io_.inflight_cancels == 0U)) {
        return;
    }
    if (queue_inflight_cancels() > 0U) {
        (void)ops_.submit_and_wait_fn(ops_.ctx, io_.ring.get(), 1U);
    }

    while (io_.inflight_reads > 0U || io_.inflight_cancels > 0U) {
        PleIoCqe cqe{};
        const int peek_rc = ops_.peek_cqe_fn(ops_.ctx, io_.ring.get(), cqe);
        if (peek_rc == -EAGAIN) {
            if (ops_.submit_and_wait_fn(ops_.ctx, io_.ring.get(), 1U) < 0) {
                return;
            }
            continue;
        }
        if (peek_rc < 0) {
            return;
        }
        ops_.cqe_seen_fn(ops_.ctx, io_.ring.get());
        consume_cancel_cqe(cqe);
        io_.sync_inflight_stats(counters_);
    }
}

warp_status_t PleIoUringEngine::switch_to_buffered_pread() noexcept {
    teardown_ring();
    if (io_.fd >= 0) {
        (void)ops_.close_fn(ops_.ctx, io_.fd);
        io_.fd = -1;
    }
    const int reopened = ops_.open_fn(ops_.ctx, cfg_.file_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (reopened < 0) {
        return WARP_ERR_IO;
    }
    io_.fd = reopened;
    io_.direct_io = false;
    io_.use_pread_fallback = true;
    counters_.direct_fallback_events.fetch_add(1ULL);
    return WARP_OK;
}

void detail::PleBatchDedupScratch::scatter_completed(
    uint32_t miss_idx, std::span<const std::byte, kPleRowBytes> row_data, PleRowCache* row_cache,
    uint8_t* dst_rows_72b) noexcept {
    PleUniqueMiss& miss = unique_misses[miss_idx];
    if (row_cache != nullptr) {
        std::array<uint8_t, kPleRowBytes> row_u8{};
        std::memcpy(row_u8.data(), row_data.data(), kPleRowBytes);
        row_cache->insert(miss.row_id, row_u8);
    }
    int32_t out_idx = miss.first_out_idx;
    while (out_idx >= 0) {
        std::memcpy(dst_rows_72b + (static_cast<size_t>(out_idx) * kPleRowBytes), row_data.data(),
                    kPleRowBytes);
        out_idx = next_out_idx[static_cast<size_t>(out_idx)];
    }
    miss.completed = true;
}

warp_status_t PleIoUringEngine::pread_exact_span(const PleDiskReadSpan& span,
                                                 std::byte* buf) noexcept {
    uint32_t done = 0U;
    uint32_t retries = 0U;
    while (done < span.read_bytes) {
        if (counters_.cancel_requested.load()) {
            return WARP_ERR_CANCELLED;
        }
        const uint32_t remaining = span.read_bytes - done;
        const auto off = static_cast<off_t>(span.aligned_offset + static_cast<uint64_t>(done));
        const ssize_t n = ops_.pread_fn(ops_.ctx, io_.fd, buf + done, remaining, off);
        if (n < 0) {
            return (errno == ECANCELED) ? WARP_ERR_CANCELLED : WARP_ERR_IO;
        }
        if (n == 0) {
            return WARP_ERR_IO;
        }
        done += static_cast<uint32_t>(n);
        if (done < span.read_bytes) {
            if (retries >= kMaxShortReadRetries) {
                return WARP_ERR_IO;
            }
            ++retries;
            counters_.short_read_retries.fetch_add(1ULL);
        }
    }

    (void)ops_.fadvise_fn(ops_.ctx, io_.fd, static_cast<off_t>(span.aligned_offset),
                          static_cast<off_t>(done), POSIX_FADV_DONTNEED);
    return WARP_OK;
}

warp_status_t PleIoUringEngine::fetch_misses_via_pread(uint8_t* dst_rows_72b) noexcept {
    std::byte* const buf = io_.bounce_pages[0U].bytes.data();
    for (uint32_t m = 0U; m < static_cast<uint32_t>(batch_.unique_misses.size()); ++m) {
        if (batch_.unique_misses[m].completed) {
            continue;
        }
        if (counters_.cancel_requested.load()) {
            return WARP_ERR_CANCELLED;
        }
        const PleDiskReadSpan span =
            compute_ple_disk_read_span(cfg_.section_file_offset, batch_.unique_misses[m].row_id);
        counters_.disk_reads_issued.fetch_add(1ULL);
        if (const warp_status_t st = pread_exact_span(span, buf); st != WARP_OK) {
            return st;
        }
        batch_.scatter_completed(
            m, std::span<const std::byte, kPleRowBytes>{buf + span.intra_offset, kPleRowBytes},
            row_cache_, dst_rows_72b);
    }
    return WARP_OK;
}

warp_status_t PleIoUringEngine::submit_uring_slot(uint32_t slot_idx) noexcept {
    detail::PleInflightSlot& slot = io_.slots[slot_idx];
    if (const PleIoReadOp op{
            .fd_index = io_.fixed_file_registered ? 0 : io_.fd,
            .fixed_file = io_.fixed_file_registered,
            .buf = io_.bounce_pages[slot_idx].bytes.data(),
            .nbytes = slot.span.read_bytes,
            .offset = slot.span.aligned_offset,
            .buf_index = static_cast<uint16_t>(slot_idx),
            .user_data = slot.user_data,
        };
        ops_.prep_read_fixed_fn(ops_.ctx, io_.ring.get(), op) < 0) {
        return WARP_ERR_IO;
    }
    slot.active = true;
    ++io_.inflight_reads;
    io_.sync_inflight_stats(counters_);
    return WARP_OK;
}

warp_status_t PleIoUringEngine::fill_uring_sqes(uint32_t& next_miss,
                                                uint32_t total_misses) noexcept {
    while (next_miss < total_misses && io_.inflight_reads < io_.queue_depth) {
        if (batch_.unique_misses[next_miss].completed) {
            ++next_miss;
            continue;
        }
        const uint32_t free_slot = io_.find_free_slot();
        if (free_slot == io_.queue_depth) {
            return WARP_OK;
        }

        detail::PleInflightSlot& slot = io_.slots[free_slot];
        slot.miss_idx = next_miss;
        slot.span = compute_ple_disk_read_span(cfg_.section_file_offset,
                                               batch_.unique_misses[next_miss].row_id);
        slot.user_data = io_.alloc_sqe_tag();

        counters_.disk_reads_issued.fetch_add(1ULL);
        if (const warp_status_t sub_st = submit_uring_slot(free_slot); sub_st != WARP_OK) {
            return sub_st;
        }
        ++next_miss;
    }
    return WARP_OK;
}

namespace {

void record_uring_cqe_error(int32_t res, bool direct_io, std::atomic<uint64_t>& cancelled_reads,
                            warp_status_t& first_error, bool& need_direct_fallback) noexcept {
    if (res == -EINVAL && direct_io) {
        need_direct_fallback = true;
        return;
    }
    if (res == -ECANCELED) {
        cancelled_reads.fetch_add(1ULL);
        if (first_error == WARP_OK) {
            first_error = WARP_ERR_CANCELLED;
        }
        return;
    }
    if (first_error == WARP_OK) {
        first_error = WARP_ERR_IO;
    }
}

} // namespace

void PleIoUringEngine::handle_uring_cqe(const PleIoCqe& cqe, uint8_t* dst_rows_72b,
                                        warp_status_t& first_error,
                                        bool& need_direct_fallback) noexcept {
    const uint32_t slot_idx = io_.find_active_slot(cqe.user_data);
    if (slot_idx == io_.queue_depth) {
        return;
    }

    detail::PleInflightSlot& slot = io_.slots[slot_idx];
    slot.active = false;
    --io_.inflight_reads;
    io_.sync_inflight_stats(counters_);

    if (cqe.res < 0) {
        record_uring_cqe_error(cqe.res, io_.direct_io, counters_.cancelled_reads, first_error,
                               need_direct_fallback);
        return;
    }
    // PagePacked56Per4K reads a single aligned 4 KiB page under O_DIRECT; any EOF or
    // short read (< 4096 B) fails deterministically.
    if (std::cmp_less(cqe.res, slot.span.read_bytes)) {
        if (first_error == WARP_OK && !need_direct_fallback) {
            first_error = WARP_ERR_IO;
        }
        return;
    }

    const std::byte* const row_ptr =
        io_.bounce_pages[slot_idx].bytes.data() + slot.span.intra_offset;
    batch_.scatter_completed(slot.miss_idx,
                             std::span<const std::byte, kPleRowBytes>{row_ptr, kPleRowBytes},
                             row_cache_, dst_rows_72b);
}

void PleIoUringEngine::drain_ready_cqes(uint8_t* dst_rows_72b, warp_status_t& first_error,
                                        bool& need_direct_fallback) noexcept {
    while (io_.inflight_reads > 0U) {
        PleIoCqe cqe{};
        const int peek_rc = ops_.peek_cqe_fn(ops_.ctx, io_.ring.get(), cqe);
        if (peek_rc == -EAGAIN) {
            return;
        }
        if (peek_rc < 0) {
            first_error = WARP_ERR_IO;
            return;
        }
        ops_.cqe_seen_fn(ops_.ctx, io_.ring.get());
        handle_uring_cqe(cqe, dst_rows_72b, first_error, need_direct_fallback);
    }
}

warp_status_t PleIoUringEngine::fetch_misses_via_uring(uint8_t* dst_rows_72b) noexcept {
    const auto total_misses = static_cast<uint32_t>(batch_.unique_misses.size());
    uint32_t next_miss = 0U;
    warp_status_t first_error = WARP_OK;
    bool need_direct_fallback = false;

    while ((next_miss < total_misses || io_.inflight_reads > 0U) && first_error == WARP_OK &&
           !need_direct_fallback) {
        if (counters_.cancel_requested.load()) {
            first_error = WARP_ERR_CANCELLED;
            continue;
        }
        first_error = fill_uring_sqes(next_miss, total_misses);
        if (first_error != WARP_OK) {
            continue;
        }
        if (io_.inflight_reads == 0U) {
            break;
        }

        // Wait on wait_nr = 1 so short-read retries, -EIO sibling cancellation, and cancel_all()
        // wake up immediately on the first CQE while drain_ready_cqes() drains all ready CQEs.
        if (ops_.submit_and_wait_fn(ops_.ctx, io_.ring.get(), 1U) < 0) {
            first_error = WARP_ERR_IO;
            continue;
        }
        drain_ready_cqes(dst_rows_72b, first_error, need_direct_fallback);
    }

    if (need_direct_fallback) {
        if (switch_to_buffered_pread() != WARP_OK) {
            return WARP_ERR_IO;
        }
        return fetch_misses_via_pread(dst_rows_72b);
    }

    if (first_error != WARP_OK) {
        cancel_inflight();
        return first_error;
    }
    return WARP_OK;
}

void detail::PleBatchDedupScratch::reset(size_t num_rows) {
    unique_misses.clear();
    unique_misses.reserve(num_rows);
    next_out_idx.assign(num_rows, -1);

    // num_rows <= kPleMaxBatchRows (2^20) guarantees 2 * num_rows <= 2^21 and load factor <= 0.5.
    if (const size_t min_table = std::max<size_t>(256U, std::bit_ceil(num_rows * 2U));
        dedup_table.size() < min_table) {
        dedup_table.assign(min_table, PleDedupEntry{});
        dedup_gen = 1U;
        return;
    }
    ++dedup_gen;
    if (dedup_gen == 0U) {
        for (PleDedupEntry& entry : dedup_table) {
            entry.gen = 0U;
        }
        dedup_gen = 1U;
    }
}

void PleIoUringEngine::collect_batch_misses(std::span<const uint64_t> row_ids,
                                            uint8_t* dst_rows_72b) {
    const size_t table_mask = batch_.dedup_table.size() - 1U;
    uint64_t hits = 0ULL;
    uint64_t dedups = 0ULL;
    for (size_t i = 0U; i < row_ids.size(); ++i) {
        const uint64_t row_id = row_ids[i];
        if (uint8_t* const out_ptr = dst_rows_72b + (i * kPleRowBytes);
            row_cache_ != nullptr &&
            row_cache_->lookup(row_id, std::span<uint8_t, kPleRowBytes>{out_ptr, kPleRowBytes})) {
            ++hits;
            continue;
        }

        size_t pos = static_cast<size_t>((row_id * kPleSplitMixGamma) >> 32U) & table_mask;
        while (batch_.dedup_table[pos].gen == batch_.dedup_gen &&
               batch_.dedup_table[pos].row_id != row_id) {
            pos = (pos + 1U) & table_mask;
        }
        if (batch_.dedup_table[pos].gen == batch_.dedup_gen) {
            const uint32_t miss_idx = batch_.dedup_table[pos].miss_idx;
            batch_.next_out_idx[i] = batch_.unique_misses[miss_idx].first_out_idx;
            batch_.unique_misses[miss_idx].first_out_idx = static_cast<int32_t>(i);
            ++dedups;
        } else {
            const auto miss_idx = static_cast<uint32_t>(batch_.unique_misses.size());
            batch_.dedup_table[pos] = detail::PleDedupEntry{
                .row_id = row_id,
                .miss_idx = miss_idx,
                .gen = batch_.dedup_gen,
            };
            batch_.unique_misses.push_back(detail::PleUniqueMiss{
                .row_id = row_id,
                .first_out_idx = static_cast<int32_t>(i),
                .completed = false,
            });
        }
    }

    if (hits > 0ULL) {
        counters_.cache_hits.fetch_add(hits);
    }
    if (dedups > 0ULL) {
        counters_.batch_dedup_hits.fetch_add(dedups);
    }
}

warp_status_t PleIoUringEngine::fetch_rows(const uint64_t* row_ids, size_t num_rows,
                                           uint8_t* dst_rows_72b, std::atomic<uint32_t>* sync_flag,
                                           uint32_t sync_seq) {
    if (io_.fd < 0) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_HANDLE);
        return WARP_ERR_INVALID_HANDLE;
    }
    if (num_rows == 0U) {
        publish_sync_flag(sync_flag, sync_seq, WARP_OK);
        return WARP_OK;
    }
    if (row_ids == nullptr || dst_rows_72b == nullptr || num_rows > kPleMaxBatchRows) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_ARG);
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg_.row_count > 0ULL &&
        std::ranges::any_of(std::span{row_ids, num_rows},
                            [limit = cfg_.row_count](uint64_t id) { return id >= limit; })) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_ARG);
        return WARP_ERR_INVALID_ARG;
    }
    if (counters_.cancel_requested.load()) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_CANCELLED);
        return WARP_ERR_CANCELLED;
    }

    counters_.batches_submitted.fetch_add(1ULL);
    counters_.rows_requested.fetch_add(num_rows);

    batch_.reset(num_rows);
    collect_batch_misses(std::span{row_ids, num_rows}, dst_rows_72b);

    warp_status_t status = WARP_OK;
    if (!batch_.unique_misses.empty()) {
        status = io_.use_pread_fallback ? fetch_misses_via_pread(dst_rows_72b)
                                        : fetch_misses_via_uring(dst_rows_72b);
    }

    publish_sync_flag(sync_flag, sync_seq, status);
    return status;
}

warp_status_t PleIoUringEngine::run_keepalive_via_uring(std::byte* ka_buf, uint64_t offset,
                                                        bool& fell_back_to_pread) noexcept {
    fell_back_to_pread = false;
    const uint64_t tag = io_.alloc_sqe_tag();
    if (const PleIoReadOp op{
            .fd_index = io_.fixed_file_registered ? 0 : io_.fd,
            .fixed_file = io_.fixed_file_registered,
            .buf = ka_buf,
            .nbytes = kPlePageBytes,
            .offset = offset,
            .buf_index = static_cast<uint16_t>(io_.keepalive_buf_index),
            .user_data = tag,
        };
        ops_.prep_read_fixed_fn(ops_.ctx, io_.ring.get(), op) < 0) {
        return WARP_ERR_IO;
    }
    io_.keepalive_user_data = tag;
    io_.keepalive_active = true;
    ++io_.inflight_reads;
    io_.sync_inflight_stats(counters_);

    if (ops_.submit_and_wait_fn(ops_.ctx, io_.ring.get(), 1U) < 0) {
        cancel_inflight();
        return WARP_ERR_IO;
    }
    PleIoCqe cqe{};
    if (ops_.peek_cqe_fn(ops_.ctx, io_.ring.get(), cqe) < 0) {
        cancel_inflight();
        return WARP_ERR_IO;
    }
    ops_.cqe_seen_fn(ops_.ctx, io_.ring.get());
    if (cqe.user_data != tag) {
        cancel_inflight();
        return WARP_ERR_IO;
    }
    io_.keepalive_active = false;
    io_.keepalive_user_data = 0ULL;
    if (io_.inflight_reads > 0U) {
        --io_.inflight_reads;
    }
    io_.sync_inflight_stats(counters_);

    if (cqe.res == -EINVAL && io_.direct_io) {
        if (switch_to_buffered_pread() != WARP_OK) {
            return WARP_ERR_IO;
        }
        fell_back_to_pread = true;
        return WARP_OK;
    }
    if (cqe.res == -ECANCELED) {
        counters_.cancelled_reads.fetch_add(1ULL);
        return WARP_ERR_CANCELLED;
    }
    if (cqe.res < 0) {
        return WARP_ERR_IO;
    }
    counters_.keepalive_pulses.fetch_add(1ULL);
    return WARP_OK;
}

warp_status_t PleIoUringEngine::run_keepalive_pulse() noexcept {
    if (io_.fd < 0 || io_.bounce_pages.empty()) {
        return WARP_ERR_INVALID_HANDLE;
    }

    std::byte* const ka_buf = io_.bounce_pages[io_.keepalive_buf_index].bytes.data();
    const uint64_t offset = cfg_.section_file_offset & ~static_cast<uint64_t>(kPlePageBytes - 1U);

    if (!io_.use_pread_fallback && io_.ring != nullptr) {
        bool fell_back = false;
        if (const warp_status_t st = run_keepalive_via_uring(ka_buf, offset, fell_back);
            !fell_back) {
            return st;
        }
    }

    const ssize_t n =
        ops_.pread_fn(ops_.ctx, io_.fd, ka_buf, kPlePageBytes, static_cast<off_t>(offset));
    if (n < 0) {
        return (errno == ECANCELED) ? WARP_ERR_CANCELLED : WARP_ERR_IO;
    }
    (void)ops_.fadvise_fn(ops_.ctx, io_.fd, static_cast<off_t>(offset),
                          static_cast<off_t>(n > 0 ? n : static_cast<ssize_t>(kPlePageBytes)),
                          POSIX_FADV_DONTNEED);
    counters_.keepalive_pulses.fetch_add(1ULL);
    return WARP_OK;
}

PleIoStats PleIoUringEngine::stats() const noexcept {
    return PleIoStats{
        .batches_submitted = counters_.batches_submitted.load(),
        .rows_requested = counters_.rows_requested.load(),
        .cache_hits = counters_.cache_hits.load(),
        .batch_dedup_hits = counters_.batch_dedup_hits.load(),
        .disk_reads_issued = counters_.disk_reads_issued.load(),
        .short_read_retries = counters_.short_read_retries.load(),
        .direct_fallback_events = counters_.direct_fallback_events.load(),
        .cancelled_reads = counters_.cancelled_reads.load(),
        .keepalive_pulses = counters_.keepalive_pulses.load(),
        .inflight_sqes = counters_.inflight_sqes.load(),
        .inflight_cancels = counters_.inflight_cancels.load(),
    };
}

// ============================================================================
// PleIoWorker (dedicated single-issuer std::jthread)
// ============================================================================

PleIoWorker::~PleIoWorker() noexcept {
    close();
}

warp_status_t PleIoWorker::open(const PleIoUringConfig& cfg, PleRowCache* row_cache,
                                const PleIoUringOps* ops) {
    close();

    {
        std::unique_lock lock(mu_);
        done_cv_.wait(lock, [this] { return active_waiters_ == 0U; });
        init_done_ = false;
        init_status_ = WARP_ERR_INVALID_HANDLE;
        running_ = false;
        stop_requested_ = false;
        cancelling_ = false;
        keepalive_interval_ms_ = cfg.keepalive_interval_ms;
        queue_.clear();
        completed_.clear();
        active_job_id_ = 0ULL;
        active_job_tracked_ = false;
        worker_busy_ = false;
    }

    thread_ = std::jthread([this, cfg, row_cache, ops] { worker_main(cfg, row_cache, ops); });

    warp_status_t st = WARP_ERR_INVALID_HANDLE;
    {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [this] { return init_done_; });
        st = init_status_;
    }

    if (st != WARP_OK) {
        if (thread_.joinable()) {
            thread_.join();
        }
        return st;
    }
    return WARP_OK;
}

void PleIoWorker::close() noexcept {
    {
        const NoexceptMutexLock lock(mu_);
        if (!running_ && !thread_.joinable()) {
            return;
        }
        stop_requested_ = true;
        engine_.request_cancel();
    }
    cv_.notify_all();
    done_cv_.notify_all();

    if (thread_.joinable()) {
        thread_.join();
    }

    {
        const NoexceptMutexLock lock(mu_);
        running_ = false;
        stop_requested_ = false;
        cancelling_ = false;
        queue_.clear();
        // Retain completed_ (including cancelled entries) until the next open() so concurrent or
        // trailing wait_job() callers reliably observe WARP_ERR_CANCELLED.
        active_job_id_ = 0ULL;
        active_job_tracked_ = false;
        worker_busy_ = false;
    }
    done_cv_.notify_all();
}

void PleIoWorker::abort_queued_jobs_locked() {
    while (!queue_.empty()) {
        Job pending = std::move(queue_.front());
        queue_.pop_front();
        publish_sync_flag(pending.sync_flag, pending.sync_seq, WARP_ERR_CANCELLED);
        if (pending.track_completion) {
            completed_.push_back(CompletedJob{.id = pending.id, .status = WARP_ERR_CANCELLED});
        }
    }
}

bool PleIoWorker::wait_for_next_work(Job& out_job, bool& out_have_job, bool& out_do_keepalive) {
    out_have_job = false;
    out_do_keepalive = false;

    std::unique_lock lock(mu_);
    const auto wake_pred = [this] { return stop_requested_ || (!cancelling_ && !queue_.empty()); };
    if (keepalive_interval_ms_ > 0U) {
        const bool woken =
            cv_.wait_for(lock, std::chrono::milliseconds(keepalive_interval_ms_), wake_pred);
        out_do_keepalive = !woken && !stop_requested_ && !cancelling_ && queue_.empty();
    } else {
        cv_.wait(lock, wake_pred);
    }

    if (stop_requested_) {
        abort_queued_jobs_locked();
        running_ = false;
        done_cv_.notify_all();
        return false;
    }

    if (!cancelling_ && !queue_.empty()) {
        out_job = std::move(queue_.front());
        queue_.pop_front();
        active_job_id_ = out_job.id;
        active_job_tracked_ = out_job.track_completion;
        worker_busy_ = true;
        out_have_job = true;
    } else if (out_do_keepalive) {
        worker_busy_ = true;
    }
    return true;
}

void PleIoWorker::worker_main(const PleIoUringConfig& cfg, PleRowCache* row_cache,
                              const PleIoUringOps* ops) {
    const warp_status_t st = engine_.open(cfg, row_cache, ops);
    {
        const std::scoped_lock lock(mu_);
        init_status_ = st;
        init_done_ = true;
        running_ = (st == WARP_OK);
    }
    cv_.notify_all();

    if (st != WARP_OK) {
        return;
    }

    Job job{};
    bool have_job = false;
    bool do_keepalive = false;
    while (wait_for_next_work(job, have_job, do_keepalive)) {
        if (have_job) {
            const warp_status_t job_st =
                engine_.fetch_rows(job.row_ids.data(), job.row_ids.size(), job.dst_rows_72b,
                                   job.sync_flag, job.sync_seq);
            {
                const std::scoped_lock lock(mu_);
                active_job_id_ = 0ULL;
                active_job_tracked_ = false;
                worker_busy_ = false;
                if (job.track_completion) {
                    completed_.push_back(CompletedJob{.id = job.id, .status = job_st});
                }
            }
            done_cv_.notify_all();
        } else if (do_keepalive) {
            (void)engine_.run_keepalive_pulse();
            {
                const std::scoped_lock lock(mu_);
                worker_busy_ = false;
            }
            done_cv_.notify_all();
        }
    }

    engine_.close();
}

warp_status_t PleIoWorker::submit_async(std::span<const uint64_t> row_ids, uint8_t* dst_rows_72b,
                                        std::atomic<uint32_t>* sync_flag, uint32_t sync_seq,
                                        uint64_t* out_job_id) {
    uint64_t assigned_id = 0ULL;
    {
        const std::scoped_lock lock(mu_);
        if (!running_ || stop_requested_) {
            publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_HANDLE);
            return WARP_ERR_INVALID_HANDLE;
        }
        assigned_id = next_job_id_++;
        Job job{};
        job.id = assigned_id;
        job.row_ids.assign(row_ids.begin(), row_ids.end());
        job.dst_rows_72b = dst_rows_72b;
        job.sync_flag = sync_flag;
        job.sync_seq = sync_seq;
        job.track_completion = (out_job_id != nullptr);
        queue_.push_back(std::move(job));
    }
    if (out_job_id != nullptr) {
        *out_job_id = assigned_id;
    }
    cv_.notify_one();
    return WARP_OK;
}

warp_status_t PleIoWorker::wait_job(uint64_t job_id) {
    if (job_id == 0ULL) {
        return WARP_ERR_NOT_FOUND;
    }
    warp_status_t result = WARP_ERR_NOT_FOUND;
    bool notify_drained = false;
    {
        std::unique_lock lock(mu_);
        ++active_waiters_;
        done_cv_.wait(lock, [this, job_id, &result] {
            for (auto it = completed_.begin(); it != completed_.end(); ++it) {
                if (it->id == job_id) {
                    result = it->status;
                    completed_.erase(it);
                    return true;
                }
            }
            if (active_job_id_ == job_id && active_job_tracked_) {
                return false;
            }
            const bool in_queue = std::ranges::any_of(
                queue_, [job_id](const Job& j) { return j.id == job_id && j.track_completion; });
            return !in_queue;
        });
        --active_waiters_;
        notify_drained = (active_waiters_ == 0U);
    }
    if (notify_drained) {
        done_cv_.notify_all();
    }
    return result;
}

void PleIoWorker::cancel_all() {
    std::unique_lock lock(mu_);
    if (!running_) {
        return;
    }
    done_cv_.wait(lock, [this] { return !cancelling_; });
    if (!running_) {
        return;
    }

    cancelling_ = true;
    abort_queued_jobs_locked();
    engine_.request_cancel();
    cv_.notify_all();
    done_cv_.notify_all();

    done_cv_.wait(lock, [this] { return !worker_busy_; });
    engine_.clear_cancel();
    cancelling_ = false;
    cv_.notify_all();
    done_cv_.notify_all();
}

bool PleIoWorker::is_open() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return running_;
}

PleIoStats PleIoWorker::stats() const noexcept {
    return engine_.stats();
}

// ============================================================================
// PleHostRamTable (Host RAM backing mode for >= 60 GiB hosts)
// ============================================================================

warp_status_t PleHostRamTable::attach_external(const uint8_t* data, size_t data_bytes,
                                               uint64_t row_count) noexcept {
    reset();
    if (data == nullptr || row_count == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const uint64_t required = compute_ple_section_bytes(row_count);
        required == 0ULL || static_cast<uint64_t>(data_bytes) < required) {
        return WARP_ERR_INVALID_ARG;
    }
    base_ = std::as_bytes(std::span{data, data_bytes}).data();
    data_bytes_ = data_bytes;
    row_count_ = row_count;
    return WARP_OK;
}

warp_status_t PleHostRamTable::load_from_file(const char* path, uint64_t section_file_offset,
                                              uint64_t row_count) {
    reset();
    if (path == nullptr || row_count == 0ULL || (section_file_offset % kPlePageBytes) != 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t total_bytes = compute_ple_section_bytes(row_count);
    if (total_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    const ScopedFd fd(::open(path, O_RDONLY | O_CLOEXEC));
    if (fd.get() < 0) {
        return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
    }

    std::vector<PleAlignedPage> pages;
    try {
        pages.resize(static_cast<size_t>(total_bytes / kPlePageBytes));
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    std::byte* const raw = std::as_writable_bytes(std::span{pages}).data();

    uint64_t done = 0ULL;
    constexpr uint64_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
    while (done < total_bytes) {
        const auto chunk = static_cast<size_t>(std::min(kChunkBytes, total_bytes - done));
        const ssize_t n = real_pread(nullptr, fd.get(), raw + done, chunk,
                                     static_cast<off_t>(section_file_offset + done));
        if (n <= 0) {
            return WARP_ERR_IO;
        }
        (void)::posix_fadvise(fd.get(), static_cast<off_t>(section_file_offset + done), n,
                              POSIX_FADV_DONTNEED);
        done += static_cast<uint64_t>(n);
    }

    owned_ = std::move(pages);
    base_ = std::as_bytes(std::span{owned_}).data();
    data_bytes_ = static_cast<size_t>(total_bytes);
    row_count_ = row_count;
    return WARP_OK;
}

void PleHostRamTable::reset() noexcept {
    std::vector<PleAlignedPage>{}.swap(owned_);
    base_ = nullptr;
    data_bytes_ = 0U;
    row_count_ = 0ULL;
}

warp_status_t PleHostRamTable::fetch_rows(const uint64_t* row_ids, size_t num_rows,
                                          uint8_t* dst_rows_72b, std::atomic<uint32_t>* sync_flag,
                                          uint32_t sync_seq) const noexcept {
    if (!valid()) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_HANDLE);
        return WARP_ERR_INVALID_HANDLE;
    }
    if (num_rows == 0U) {
        publish_sync_flag(sync_flag, sync_seq, WARP_OK);
        return WARP_OK;
    }
    if (row_ids == nullptr || dst_rows_72b == nullptr) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_ARG);
        return WARP_ERR_INVALID_ARG;
    }
    for (size_t i = 0U; i < num_rows; ++i) {
        if (row_ids[i] >= row_count_) {
            publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_ARG);
            return WARP_ERR_INVALID_ARG;
        }
        const PleDiskReadSpan span = compute_ple_disk_read_span(0ULL, row_ids[i]);
        const uint64_t byte_off = span.aligned_offset + static_cast<uint64_t>(span.intra_offset);
        std::memcpy(dst_rows_72b + (i * kPleRowBytes), base_ + byte_off, kPleRowBytes);
    }
    publish_sync_flag(sync_flag, sync_seq, WARP_OK);
    return WARP_OK;
}

} // namespace warp::ple
