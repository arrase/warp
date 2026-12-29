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
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

namespace warp::ple {
namespace {

constexpr uint32_t kMaxQueueDepth = 512U;

struct RealRingState {
    struct io_uring ring{};
    struct io_uring_cqe* last_cqe = nullptr;
};

[[nodiscard]] uint32_t next_pow2_u32(uint32_t value) noexcept {
    if (value <= 1U) {
        return 1U;
    }
    uint32_t out = 1U;
    while (out < value && out < (uint32_t{1U} << 31U)) {
        out <<= 1U;
    }
    return out;
}

[[nodiscard]] void* alloc_aligned_4k_zeroed(size_t bytes) noexcept {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kPlePageBytes, bytes) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, bytes);
    return ptr;
}

void publish_sync_flag(std::atomic<uint32_t>* sync_flag, uint32_t sync_seq,
                       warp_status_t status) noexcept {
    if (sync_flag == nullptr) {
        return;
    }
    const uint32_t masked_seq = sync_seq & kPleSyncSeqMask;
    const uint32_t val = (status == WARP_OK) ? masked_seq : (kPleSyncAbortBit | masked_seq);
    sync_flag->store(val, std::memory_order_release);
}

int real_open(void* /*ctx*/, const char* path, int flags) noexcept {
    return ::open(path, flags);
}

int real_close(void* /*ctx*/, int fd) noexcept {
    return ::close(fd);
}

ssize_t real_pread(void* /*ctx*/, int fd, void* buf, size_t count, off_t offset) noexcept {
    ssize_t rc = 0;
    do {
        rc = ::pread(fd, buf, count, offset);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

int real_fadvise(void* /*ctx*/, int fd, off_t offset, off_t len, int advice) noexcept {
    return ::posix_fadvise(fd, offset, len, advice);
}

int real_queue_init_params(void* /*ctx*/, const PleIoRingInitParams& params,
                           void** out_ring) noexcept {
    if (out_ring == nullptr) {
        return -EINVAL;
    }
    auto* state = new (std::nothrow) RealRingState();
    if (state == nullptr) {
        return -ENOMEM;
    }

    struct io_uring_params ring_params{};
    ring_params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;

    const int rc = ::io_uring_queue_init_params(params.entries, &state->ring, &ring_params);
    if (rc < 0) {
        delete state;
        return rc;
    }
    *out_ring = state;
    return 0;
}

void real_queue_exit(void* /*ctx*/, void* ring) noexcept {
    if (ring == nullptr) {
        return;
    }
    auto* state = static_cast<RealRingState*>(ring);
    ::io_uring_queue_exit(&state->ring);
    delete state;
}

int real_register_files(void* /*ctx*/, void* ring, const int* fds, uint32_t nr_files) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    return ::io_uring_register_files(&state->ring, fds, nr_files);
}

int real_register_buffers(void* /*ctx*/, void* ring, void* const* bufs, const size_t* lens,
                          uint32_t nr_bufs) noexcept {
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

int real_prep_read_fixed(void* /*ctx*/, void* ring, const PleIoReadOp& op) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    struct io_uring_sqe* sqe = ::io_uring_get_sqe(&state->ring);
    if (sqe == nullptr) {
        return -EAGAIN;
    }
    ::io_uring_prep_read_fixed(sqe, op.fd_index, op.buf, op.nbytes, op.offset,
                               static_cast<int>(op.buf_index));
    if (op.fixed_file) {
        sqe->flags |= IOSQE_FIXED_FILE;
    }
    ::io_uring_sqe_set_data64(sqe, op.user_data);
    return 0;
}

int real_prep_cancel(void* /*ctx*/, void* ring, uint64_t target_user_data,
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

int real_submit_and_wait(void* /*ctx*/, void* ring, uint32_t wait_nr) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    int rc = 0;
    do {
        rc = ::io_uring_submit_and_wait(&state->ring, wait_nr);
    } while (rc == -EINTR);
    return rc;
}

int real_peek_cqe(void* /*ctx*/, void* ring, PleIoCqe& out_cqe) noexcept {
    auto* state = static_cast<RealRingState*>(ring);
    struct io_uring_cqe* cqe = nullptr;
    const int rc = ::io_uring_peek_cqe(&state->ring, &cqe);
    if (rc < 0) {
        return rc;
    }
    state->last_cqe = cqe;
    out_cqe.user_data = cqe->user_data;
    out_cqe.res = cqe->res;
    out_cqe.flags = cqe->flags;
    return 0;
}

void real_cqe_seen(void* /*ctx*/, void* ring) noexcept {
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
        direct_fallback_events_.fetch_add(1ULL, std::memory_order_relaxed);
        opened_fd = ops_.open_fn(ops_.ctx, cfg_.file_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (opened_fd < 0) {
            return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
        }
        direct_io_ = false;
        use_pread_fallback_ = true;
    } else if (opened_fd < 0) {
        return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
    } else {
        direct_io_ = true;
        use_pread_fallback_ = false;
    }
    fd_ = opened_fd;
    return WARP_OK;
}

warp_status_t PleIoUringEngine::init_uring_resources() {
    const uint32_t entries = next_pow2_u32(std::max<uint32_t>(queue_depth_ * 2U, 16U));
    const PleIoRingInitParams init_params{.entries = entries};
    int rc = ops_.queue_init_params_fn(ops_.ctx, init_params, &ring_);
    if (rc < 0) {
        close();
        return (rc == -ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_IO;
    }

    const uint32_t num_bufs = queue_depth_ + 1U;
    std::vector<void*> buf_ptrs(num_bufs, nullptr);
    std::vector<size_t> buf_lens(num_bufs, 0U);
    for (uint32_t i = 0U; i < queue_depth_; ++i) {
        buf_ptrs[i] = bounce_mem_.get() + (static_cast<size_t>(i) * kPleBounceSlotBytes);
        buf_lens[i] = kPleBounceSlotBytes;
    }
    buf_ptrs[keepalive_buf_index_] =
        bounce_mem_.get() + (static_cast<size_t>(queue_depth_) * kPleBounceSlotBytes);
    buf_lens[keepalive_buf_index_] = kPleKeepAliveBufBytes;

    rc = ops_.register_buffers_fn(ops_.ctx, ring_, buf_ptrs.data(), buf_lens.data(), num_bufs);
    if (rc < 0) {
        close();
        return (rc == -ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_IO;
    }

    rc = ops_.register_files_fn(ops_.ctx, ring_, &fd_, 1U);
    fixed_file_registered_ = (rc == 0);
    return WARP_OK;
}

warp_status_t PleIoUringEngine::open(const PleIoUringConfig& cfg, PleRowCache* row_cache,
                                     const PleIoUringOps* ops) {
    close();

    if (cfg.file_path.empty() || cfg.queue_depth == 0U || cfg.queue_depth > kMaxQueueDepth ||
        (cfg.section_file_offset % kPlePageBytes) != 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    ops_ = resolve_ple_iouring_ops(ops);
    cfg_ = cfg;
    row_cache_ = row_cache;
    queue_depth_ = cfg.queue_depth;
    keepalive_buf_index_ = cfg.queue_depth;
    cancel_requested_.store(false, std::memory_order_release);

    if (cfg.row_count > 0ULL) {
        const uint64_t sec_bytes = compute_ple_section_bytes(cfg.row_count);
        uint64_t section_end = 0ULL;
        if (sec_bytes == 0ULL || !checked_add(cfg.section_file_offset, sec_bytes, section_end)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (const warp_status_t fd_status = open_backing_fd(); fd_status != WARP_OK) {
        return fd_status;
    }

    const size_t bounce_total =
        (static_cast<size_t>(queue_depth_) * static_cast<size_t>(kPleBounceSlotBytes)) +
        static_cast<size_t>(kPleKeepAliveBufBytes);
    auto* raw_bounce = static_cast<uint8_t*>(alloc_aligned_4k_zeroed(bounce_total));
    if (raw_bounce == nullptr) {
        close();
        return WARP_ERR_OUT_OF_MEMORY;
    }
    bounce_mem_.reset(raw_bounce);
    slots_.assign(queue_depth_, InflightSlot{});

    return use_pread_fallback_ ? WARP_OK : init_uring_resources();
}

void PleIoUringEngine::teardown_ring() noexcept {
    if (ring_ != nullptr) {
        cancel_inflight();
        ops_.queue_exit_fn(ops_.ctx, ring_);
        ring_ = nullptr;
    }
    fixed_file_registered_ = false;
    keepalive_active_ = false;
    keepalive_user_data_ = 0ULL;
    inflight_reads_ = 0U;
    inflight_cancels_ = 0U;
    record_stats_inflight();
}

uint64_t PleIoUringEngine::alloc_sqe_tag() noexcept {
    uint64_t tag = next_tag_++;
    if ((tag & kCancelUserDataBit) != 0ULL || tag == 0ULL) {
        next_tag_ = 1ULL;
        tag = next_tag_++;
    }
    return tag;
}

void PleIoUringEngine::close() noexcept {
    teardown_ring();
    if (fd_ >= 0) {
        (void)ops_.close_fn(ops_.ctx, fd_);
        fd_ = -1;
    }
    bounce_mem_.reset();
    slots_.clear();
    direct_io_ = false;
    use_pread_fallback_ = false;
    queue_depth_ = 0U;
    keepalive_buf_index_ = 0U;
}

void PleIoUringEngine::record_stats_inflight() noexcept {
    inflight_sqes_stat_.store(inflight_reads_, std::memory_order_relaxed);
    inflight_cancels_stat_.store(inflight_cancels_, std::memory_order_relaxed);
}

void PleIoUringEngine::cancel_inflight() noexcept {
    if (ring_ == nullptr || (inflight_reads_ == 0U && inflight_cancels_ == 0U)) {
        return;
    }

    uint32_t queued_cancels = 0U;
    for (uint32_t s = 0U; s < queue_depth_; ++s) {
        if (!slots_[s].active) {
            continue;
        }
        const uint64_t cancel_tag = kCancelUserDataBit | static_cast<uint64_t>(s);
        const int rc = ops_.prep_cancel_fn(ops_.ctx, ring_, slots_[s].user_data, cancel_tag, 0U);
        if (rc == 0) {
            ++inflight_cancels_;
            ++queued_cancels;
        }
    }
    if (keepalive_active_) {
        const uint64_t cancel_tag =
            kCancelUserDataBit | static_cast<uint64_t>(keepalive_buf_index_);
        const int rc = ops_.prep_cancel_fn(ops_.ctx, ring_, keepalive_user_data_, cancel_tag, 0U);
        if (rc == 0) {
            ++inflight_cancels_;
            ++queued_cancels;
        }
    }
    record_stats_inflight();

    if (queued_cancels > 0U) {
        (void)ops_.submit_and_wait_fn(ops_.ctx, ring_, 1U);
    }

    while (inflight_reads_ > 0U || inflight_cancels_ > 0U) {
        PleIoCqe cqe{};
        const int peek_rc = ops_.peek_cqe_fn(ops_.ctx, ring_, cqe);
        if (peek_rc == -EAGAIN) {
            const int wait_rc = ops_.submit_and_wait_fn(ops_.ctx, ring_, 1U);
            if (wait_rc < 0) {
                break;
            }
            continue;
        }
        if (peek_rc < 0) {
            break;
        }
        ops_.cqe_seen_fn(ops_.ctx, ring_);
        if ((cqe.user_data & kCancelUserDataBit) != 0ULL) {
            if (inflight_cancels_ > 0U) {
                --inflight_cancels_;
            }
        } else if (keepalive_active_ && cqe.user_data == keepalive_user_data_) {
            keepalive_active_ = false;
            keepalive_user_data_ = 0ULL;
            if (inflight_reads_ > 0U) {
                --inflight_reads_;
            }
            if (cqe.res == -ECANCELED) {
                cancelled_reads_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        } else {
            for (uint32_t s = 0U; s < queue_depth_; ++s) {
                if (slots_[s].active && slots_[s].user_data == cqe.user_data) {
                    slots_[s].active = false;
                    if (inflight_reads_ > 0U) {
                        --inflight_reads_;
                    }
                    if (cqe.res == -ECANCELED) {
                        cancelled_reads_.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    break;
                }
            }
        }
        record_stats_inflight();
    }
}

warp_status_t PleIoUringEngine::switch_to_buffered_pread() noexcept {
    teardown_ring();
    if (fd_ >= 0) {
        (void)ops_.close_fn(ops_.ctx, fd_);
        fd_ = -1;
    }
    const int reopened = ops_.open_fn(ops_.ctx, cfg_.file_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (reopened < 0) {
        return WARP_ERR_IO;
    }
    fd_ = reopened;
    direct_io_ = false;
    use_pread_fallback_ = true;
    direct_fallback_events_.fetch_add(1ULL, std::memory_order_relaxed);
    return WARP_OK;
}

void PleIoUringEngine::scatter_completed_miss(uint32_t miss_idx, const uint8_t* row_data,
                                              uint8_t* dst_rows_72b) noexcept {
    UniqueMiss& miss = unique_misses_[miss_idx];
    if (row_cache_ != nullptr) {
        row_cache_->insert(miss.row_id,
                           std::span<const uint8_t, kPleRowBytes>{row_data, kPleRowBytes});
    }
    int32_t out_idx = miss.first_out_idx;
    while (out_idx >= 0) {
        std::memcpy(dst_rows_72b + (static_cast<size_t>(out_idx) * kPleRowBytes), row_data,
                    kPleRowBytes);
        out_idx = next_out_idx_[static_cast<size_t>(out_idx)];
    }
    miss.completed = true;
}

warp_status_t PleIoUringEngine::pread_exact_span(const PleDiskReadSpan& span, uint8_t* buf,
                                                 uint32_t& out_bytes_read) noexcept {
    out_bytes_read = 0U;
    uint32_t done = 0U;
    uint32_t retries = 0U;
    while (done < span.read_bytes) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            return WARP_ERR_CANCELLED;
        }
        const uint32_t remaining = span.read_bytes - done;
        const auto off = static_cast<off_t>(span.aligned_offset + static_cast<uint64_t>(done));
        const ssize_t n = ops_.pread_fn(ops_.ctx, fd_, buf + done, remaining, off);
        if (n < 0) {
            return (errno == ECANCELED) ? WARP_ERR_CANCELLED : WARP_ERR_IO;
        }
        if (n == 0) {
            return WARP_ERR_IO;
        }
        done += static_cast<uint32_t>(n);
        if (done >= span.read_bytes) {
            break;
        }
        if (retries >= kMaxShortReadRetries) {
            return WARP_ERR_IO;
        }
        ++retries;
        short_read_retries_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    (void)ops_.fadvise_fn(ops_.ctx, fd_, static_cast<off_t>(span.aligned_offset),
                          static_cast<off_t>(done), POSIX_FADV_DONTNEED);
    out_bytes_read = done;
    return WARP_OK;
}

warp_status_t PleIoUringEngine::fetch_misses_via_pread(uint8_t* dst_rows_72b) noexcept {
    uint8_t* const buf = bounce_mem_.get();
    for (uint32_t m = 0U; m < static_cast<uint32_t>(unique_misses_.size()); ++m) {
        if (unique_misses_[m].completed) {
            continue;
        }
        if (cancel_requested_.load(std::memory_order_acquire)) {
            return WARP_ERR_CANCELLED;
        }
        const PleDiskReadSpan span =
            compute_ple_disk_read_span(cfg_.section_file_offset, unique_misses_[m].row_id);
        disk_reads_issued_.fetch_add(1ULL, std::memory_order_relaxed);
        uint32_t bytes_read = 0U;
        const warp_status_t st = pread_exact_span(span, buf, bytes_read);
        if (st != WARP_OK) {
            return st;
        }
        scatter_completed_miss(m, buf + span.intra_offset, dst_rows_72b);
    }
    return WARP_OK;
}

warp_status_t PleIoUringEngine::fetch_misses_via_uring(uint8_t* dst_rows_72b) noexcept {
    const auto total_misses = static_cast<uint32_t>(unique_misses_.size());
    uint32_t next_miss = 0U;
    warp_status_t first_error = WARP_OK;
    bool need_direct_fallback = false;

    const auto submit_slot = [&](uint32_t slot_idx) noexcept -> warp_status_t {
        InflightSlot& slot = slots_[slot_idx];
        uint8_t* const slot_buf =
            bounce_mem_.get() + (static_cast<size_t>(slot_idx) * kPleBounceSlotBytes);
        const PleIoReadOp op{
            .fd_index = fixed_file_registered_ ? 0 : fd_,
            .fixed_file = fixed_file_registered_,
            .buf = slot_buf,
            .nbytes = slot.span.read_bytes,
            .offset = slot.span.aligned_offset,
            .buf_index = static_cast<uint16_t>(slot_idx),
            .user_data = slot.user_data,
        };
        const int rc = ops_.prep_read_fixed_fn(ops_.ctx, ring_, op);
        if (rc < 0) {
            return WARP_ERR_IO;
        }
        slot.active = true;
        ++inflight_reads_;
        record_stats_inflight();
        return WARP_OK;
    };

    while (next_miss < total_misses || inflight_reads_ > 0U) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            first_error = WARP_ERR_CANCELLED;
            break;
        }

        while (first_error == WARP_OK && !need_direct_fallback && next_miss < total_misses &&
               inflight_reads_ < queue_depth_) {
            if (unique_misses_[next_miss].completed) {
                ++next_miss;
                continue;
            }
            uint32_t free_slot = queue_depth_;
            for (uint32_t s = 0U; s < queue_depth_; ++s) {
                if (!slots_[s].active) {
                    free_slot = s;
                    break;
                }
            }
            if (free_slot == queue_depth_) {
                break;
            }

            InflightSlot& slot = slots_[free_slot];
            slot.miss_idx = next_miss;
            slot.span = compute_ple_disk_read_span(cfg_.section_file_offset,
                                                   unique_misses_[next_miss].row_id);
            slot.user_data = alloc_sqe_tag();

            disk_reads_issued_.fetch_add(1ULL, std::memory_order_relaxed);

            const warp_status_t sub_st = submit_slot(free_slot);
            if (sub_st != WARP_OK) {
                first_error = sub_st;
                break;
            }
            ++next_miss;
        }

        if (first_error != WARP_OK || need_direct_fallback) {
            break;
        }
        if (inflight_reads_ == 0U) {
            break;
        }

        // Wait on wait_nr = 1 so short-read retries, -EIO sibling cancellation, and cancel_all()
        // wake up immediately on the first CQE while the inner peek loop drains all ready CQEs.
        const int wait_rc = ops_.submit_and_wait_fn(ops_.ctx, ring_, 1U);
        if (wait_rc < 0) {
            first_error = WARP_ERR_IO;
            break;
        }

        while (inflight_reads_ > 0U) {
            PleIoCqe cqe{};
            const int peek_rc = ops_.peek_cqe_fn(ops_.ctx, ring_, cqe);
            if (peek_rc == -EAGAIN) {
                break;
            }
            if (peek_rc < 0) {
                first_error = WARP_ERR_IO;
                break;
            }
            ops_.cqe_seen_fn(ops_.ctx, ring_);

            uint32_t slot_idx = queue_depth_;
            for (uint32_t s = 0U; s < queue_depth_; ++s) {
                if (slots_[s].active && slots_[s].user_data == cqe.user_data) {
                    slot_idx = s;
                    break;
                }
            }
            if (slot_idx == queue_depth_) {
                continue;
            }

            InflightSlot& slot = slots_[slot_idx];
            slot.active = false;
            --inflight_reads_;
            record_stats_inflight();

            if (cqe.res < 0) {
                if (cqe.res == -EINVAL && direct_io_) {
                    need_direct_fallback = true;
                } else if (cqe.res == -ECANCELED) {
                    cancelled_reads_.fetch_add(1ULL, std::memory_order_relaxed);
                    if (first_error == WARP_OK) {
                        first_error = WARP_ERR_CANCELLED;
                    }
                } else if (first_error == WARP_OK) {
                    first_error = WARP_ERR_IO;
                }
                continue;
            }

            // PagePacked56Per4K reads a single aligned 4 KiB page under O_DIRECT; any EOF or
            // short read (< 4096 B) fails deterministically.
            if (std::cmp_less(cqe.res, slot.span.read_bytes)) {
                if (first_error == WARP_OK && !need_direct_fallback) {
                    first_error = WARP_ERR_IO;
                }
                continue;
            }

            const uint8_t* const slot_buf =
                bounce_mem_.get() + (static_cast<size_t>(slot_idx) * kPleBounceSlotBytes);
            scatter_completed_miss(slot.miss_idx, slot_buf + slot.span.intra_offset, dst_rows_72b);
        }

        if (first_error != WARP_OK || need_direct_fallback) {
            break;
        }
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

warp_status_t PleIoUringEngine::fetch_rows(const uint64_t* row_ids, size_t num_rows,
                                           uint8_t* dst_rows_72b, std::atomic<uint32_t>* sync_flag,
                                           uint32_t sync_seq) {
    if (fd_ < 0) {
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

    if (cfg_.row_count > 0ULL) {
        for (size_t i = 0U; i < num_rows; ++i) {
            if (row_ids[i] >= cfg_.row_count) {
                publish_sync_flag(sync_flag, sync_seq, WARP_ERR_INVALID_ARG);
                return WARP_ERR_INVALID_ARG;
            }
        }
    }

    if (cancel_requested_.load(std::memory_order_acquire)) {
        publish_sync_flag(sync_flag, sync_seq, WARP_ERR_CANCELLED);
        return WARP_ERR_CANCELLED;
    }

    batches_submitted_.fetch_add(1ULL, std::memory_order_relaxed);
    rows_requested_.fetch_add(num_rows, std::memory_order_relaxed);

    unique_misses_.clear();
    next_out_idx_.assign(num_rows, -1);

    // num_rows <= kPleMaxBatchRows (2^20) guarantees 2 * num_rows <= 2^21 and load factor <= 0.5.
    const size_t min_table = std::max<size_t>(256U, std::bit_ceil(num_rows * 2U));
    if (dedup_table_.size() < min_table) {
        dedup_table_.assign(min_table, DedupEntry{});
        dedup_gen_ = 1U;
    } else {
        ++dedup_gen_;
        if (dedup_gen_ == 0U) {
            for (DedupEntry& entry : dedup_table_) {
                entry.gen = 0U;
            }
            dedup_gen_ = 1U;
        }
    }
    const size_t table_mask = dedup_table_.size() - 1U;

    uint64_t hits = 0ULL;
    uint64_t dedups = 0ULL;
    for (size_t i = 0U; i < num_rows; ++i) {
        const uint64_t row_id = row_ids[i];
        uint8_t* const out_ptr = dst_rows_72b + (i * kPleRowBytes);
        if (row_cache_ != nullptr &&
            row_cache_->lookup(row_id, std::span<uint8_t, kPleRowBytes>{out_ptr, kPleRowBytes})) {
            ++hits;
            continue;
        }

        size_t pos = static_cast<size_t>((row_id * kPleSplitMixGamma) >> 32U) & table_mask;
        while (dedup_table_[pos].gen == dedup_gen_ && dedup_table_[pos].row_id != row_id) {
            pos = (pos + 1U) & table_mask;
        }
        if (dedup_table_[pos].gen == dedup_gen_) {
            const uint32_t miss_idx = dedup_table_[pos].miss_idx;
            next_out_idx_[i] = unique_misses_[miss_idx].first_out_idx;
            unique_misses_[miss_idx].first_out_idx = static_cast<int32_t>(i);
            ++dedups;
        } else {
            const auto miss_idx = static_cast<uint32_t>(unique_misses_.size());
            dedup_table_[pos] =
                DedupEntry{.row_id = row_id, .miss_idx = miss_idx, .gen = dedup_gen_};
            unique_misses_.push_back(UniqueMiss{
                .row_id = row_id,
                .first_out_idx = static_cast<int32_t>(i),
                .completed = false,
            });
        }
    }

    if (hits > 0ULL) {
        cache_hits_.fetch_add(hits, std::memory_order_relaxed);
    }
    if (dedups > 0ULL) {
        batch_dedup_hits_.fetch_add(dedups, std::memory_order_relaxed);
    }

    warp_status_t status = WARP_OK;
    if (!unique_misses_.empty()) {
        status = use_pread_fallback_ ? fetch_misses_via_pread(dst_rows_72b)
                                     : fetch_misses_via_uring(dst_rows_72b);
    }

    publish_sync_flag(sync_flag, sync_seq, status);
    return status;
}

warp_status_t PleIoUringEngine::run_keepalive_pulse() noexcept {
    if (fd_ < 0 || !bounce_mem_) {
        return WARP_ERR_INVALID_HANDLE;
    }

    uint8_t* const ka_buf =
        bounce_mem_.get() + (static_cast<size_t>(queue_depth_) * kPleBounceSlotBytes);
    const uint64_t offset = cfg_.section_file_offset & ~static_cast<uint64_t>(kPlePageBytes - 1U);

    if (!use_pread_fallback_ && ring_ != nullptr) {
        const uint64_t tag = alloc_sqe_tag();
        const PleIoReadOp op{
            .fd_index = fixed_file_registered_ ? 0 : fd_,
            .fixed_file = fixed_file_registered_,
            .buf = ka_buf,
            .nbytes = kPlePageBytes,
            .offset = offset,
            .buf_index = static_cast<uint16_t>(keepalive_buf_index_),
            .user_data = tag,
        };
        if (ops_.prep_read_fixed_fn(ops_.ctx, ring_, op) < 0) {
            return WARP_ERR_IO;
        }
        keepalive_user_data_ = tag;
        keepalive_active_ = true;
        ++inflight_reads_;
        record_stats_inflight();

        if (ops_.submit_and_wait_fn(ops_.ctx, ring_, 1U) < 0) {
            cancel_inflight();
            return WARP_ERR_IO;
        }
        PleIoCqe cqe{};
        const int peek_rc = ops_.peek_cqe_fn(ops_.ctx, ring_, cqe);
        if (peek_rc < 0) {
            cancel_inflight();
            return WARP_ERR_IO;
        }
        ops_.cqe_seen_fn(ops_.ctx, ring_);
        if (cqe.user_data != tag) {
            cancel_inflight();
            return WARP_ERR_IO;
        }
        keepalive_active_ = false;
        keepalive_user_data_ = 0ULL;
        if (inflight_reads_ > 0U) {
            --inflight_reads_;
        }
        record_stats_inflight();

        if (cqe.res == -EINVAL && direct_io_) {
            if (switch_to_buffered_pread() != WARP_OK) {
                return WARP_ERR_IO;
            }
        } else if (cqe.res < 0) {
            if (cqe.res == -ECANCELED) {
                cancelled_reads_.fetch_add(1ULL, std::memory_order_relaxed);
                return WARP_ERR_CANCELLED;
            }
            return WARP_ERR_IO;
        } else {
            keepalive_pulses_.fetch_add(1ULL, std::memory_order_relaxed);
            return WARP_OK;
        }
    }

    const ssize_t n =
        ops_.pread_fn(ops_.ctx, fd_, ka_buf, kPlePageBytes, static_cast<off_t>(offset));
    if (n < 0) {
        return (errno == ECANCELED) ? WARP_ERR_CANCELLED : WARP_ERR_IO;
    }
    (void)ops_.fadvise_fn(ops_.ctx, fd_, static_cast<off_t>(offset),
                          static_cast<off_t>(n > 0 ? n : static_cast<ssize_t>(kPlePageBytes)),
                          POSIX_FADV_DONTNEED);
    keepalive_pulses_.fetch_add(1ULL, std::memory_order_relaxed);
    return WARP_OK;
}

PleIoStats PleIoUringEngine::stats() const noexcept {
    return PleIoStats{
        .batches_submitted = batches_submitted_.load(std::memory_order_relaxed),
        .rows_requested = rows_requested_.load(std::memory_order_relaxed),
        .cache_hits = cache_hits_.load(std::memory_order_relaxed),
        .batch_dedup_hits = batch_dedup_hits_.load(std::memory_order_relaxed),
        .disk_reads_issued = disk_reads_issued_.load(std::memory_order_relaxed),
        .short_read_retries = short_read_retries_.load(std::memory_order_relaxed),
        .direct_fallback_events = direct_fallback_events_.load(std::memory_order_relaxed),
        .cancelled_reads = cancelled_reads_.load(std::memory_order_relaxed),
        .keepalive_pulses = keepalive_pulses_.load(std::memory_order_relaxed),
        .inflight_sqes = inflight_sqes_stat_.load(std::memory_order_relaxed),
        .inflight_cancels = inflight_cancels_stat_.load(std::memory_order_relaxed),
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

    std::unique_lock lock(mu_);
    cv_.wait(lock, [this] { return init_done_; });
    const warp_status_t st = init_status_;
    lock.unlock();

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

    while (true) {
        Job job{};
        bool have_job = false;
        bool do_keepalive = false;

        {
            std::unique_lock lock(mu_);
            const auto wake_pred = [this] {
                return stop_requested_ || (!cancelling_ && !queue_.empty());
            };
            if (keepalive_interval_ms_ > 0U) {
                const bool woken = cv_.wait_for(
                    lock, std::chrono::milliseconds(keepalive_interval_ms_), wake_pred);
                if (!woken && !stop_requested_ && !cancelling_ && queue_.empty()) {
                    do_keepalive = true;
                }
            } else {
                cv_.wait(lock, wake_pred);
            }

            if (stop_requested_) {
                while (!queue_.empty()) {
                    Job pending = std::move(queue_.front());
                    queue_.pop_front();
                    publish_sync_flag(pending.sync_flag, pending.sync_seq, WARP_ERR_CANCELLED);
                    if (pending.track_completion) {
                        completed_.push_back(
                            CompletedJob{.id = pending.id, .status = WARP_ERR_CANCELLED});
                    }
                }
                running_ = false;
                done_cv_.notify_all();
                break;
            }

            if (!cancelling_ && !queue_.empty()) {
                job = std::move(queue_.front());
                queue_.pop_front();
                active_job_id_ = job.id;
                active_job_tracked_ = job.track_completion;
                worker_busy_ = true;
                have_job = true;
            } else if (do_keepalive) {
                worker_busy_ = true;
            }
        }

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
    std::unique_lock lock(mu_);
    ++active_waiters_;
    warp_status_t result = WARP_ERR_NOT_FOUND;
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
    const bool notify_drained = (active_waiters_ == 0U);
    lock.unlock();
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
    while (!queue_.empty()) {
        Job pending = std::move(queue_.front());
        queue_.pop_front();
        publish_sync_flag(pending.sync_flag, pending.sync_seq, WARP_ERR_CANCELLED);
        if (pending.track_completion) {
            completed_.push_back(CompletedJob{.id = pending.id, .status = WARP_ERR_CANCELLED});
        }
    }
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
    const uint64_t required = compute_ple_section_bytes(row_count);
    if (required == 0ULL || static_cast<uint64_t>(data_bytes) < required) {
        return WARP_ERR_INVALID_ARG;
    }
    base_ = data;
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

    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ENOENT) ? WARP_ERR_NOT_FOUND : WARP_ERR_IO;
    }

    auto* raw = static_cast<uint8_t*>(alloc_aligned_4k_zeroed(static_cast<size_t>(total_bytes)));
    if (raw == nullptr) {
        (void)::close(fd);
        return WARP_ERR_OUT_OF_MEMORY;
    }
    std::unique_ptr<uint8_t[], FreeDeleter> guard(raw);

    uint64_t done = 0ULL;
    constexpr uint64_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
    while (done < total_bytes) {
        const size_t chunk = static_cast<size_t>(std::min(kChunkBytes, total_bytes - done));
        const ssize_t n = real_pread(nullptr, fd, raw + done, chunk,
                                     static_cast<off_t>(section_file_offset + done));
        if (n <= 0) {
            (void)::close(fd);
            return WARP_ERR_IO;
        }
        (void)::posix_fadvise(fd, static_cast<off_t>(section_file_offset + done), n,
                              POSIX_FADV_DONTNEED);
        done += static_cast<uint64_t>(n);
    }
    (void)::close(fd);

    owned_ = std::move(guard);
    base_ = owned_.get();
    data_bytes_ = static_cast<size_t>(total_bytes);
    row_count_ = row_count;
    return WARP_OK;
}

void PleHostRamTable::reset() noexcept {
    owned_.reset();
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
