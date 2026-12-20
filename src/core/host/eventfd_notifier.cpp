#include "warp/core/eventfd_notifier.hpp"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <sys/eventfd.h>
#include <unistd.h>
#include <utility>

namespace warp::core {

EventFdNotifier::EventFdNotifier(EventFdPolicy policy) noexcept : policy_(policy) {
    fd_ = ::eventfd(0U, EFD_NONBLOCK | EFD_CLOEXEC);
    if (fd_ < 0) {
        init_errno_ = errno;
    }
}

EventFdNotifier::~EventFdNotifier() noexcept {
    if (fd_ >= 0) {
        (void)::close(fd_);
        fd_ = -1;
    }
}

void EventFdNotifier::write_one() noexcept {
    if (fd_ < 0) {
        return;
    }
    const uint64_t one = 1ULL;
    while (true) {
        const ssize_t rc = ::write(fd_, &one, sizeof(one));
        if (std::cmp_equal(rc, sizeof(one))) {
            writes_total_.fetch_add(1ULL, std::memory_order_relaxed);
            return;
        }
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        // EAGAIN means the 64-bit eventfd counter is already saturated and readable.
        return;
    }
}

void EventFdNotifier::notify_after_push() noexcept {
    if (policy_ == EventFdPolicy::UnconditionalBatch) {
        write_one();
        return;
    }

    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (consumer_armed_.load(std::memory_order_relaxed) != 0U &&
        consumer_armed_.exchange(0U, std::memory_order_relaxed) != 0U) {
        write_one();
    }
}

void EventFdNotifier::force_wake() noexcept {
    write_one();
}

uint64_t EventFdNotifier::drain_fd() const noexcept {
    if (fd_ < 0) {
        return 0ULL;
    }
    uint64_t total = 0ULL;
    while (true) {
        uint64_t count = 0ULL;
        const ssize_t rc = ::read(fd_, &count, sizeof(count));
        if (std::cmp_equal(rc, sizeof(count))) {
            total += count;
            continue;
        }
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        // EAGAIN / EWOULDBLOCK indicates the descriptor is drained.
        break;
    }
    return total;
}

} // namespace warp::core
