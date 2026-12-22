#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace warp::core {

class EventFdNotifier {
  public:
    EventFdNotifier() noexcept;
    ~EventFdNotifier() noexcept;

    EventFdNotifier(const EventFdNotifier&) = delete;
    EventFdNotifier& operator=(const EventFdNotifier&) = delete;
    EventFdNotifier(EventFdNotifier&&) = delete;
    EventFdNotifier& operator=(EventFdNotifier&&) = delete;

    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    [[nodiscard]] int fd() const noexcept { return fd_; }
    [[nodiscard]] int init_errno() const noexcept { return init_errno_; }
    [[nodiscard]] uint64_t writes_total() const noexcept {
        return writes_total_.load(std::memory_order_relaxed);
    }

    // Producer-side wakeup invoked strictly after publishing into the SPSC ring.
    void notify_after_push() noexcept;

    // Unconditional wakeup for shutdown/destroy unblocking.
    void force_wake() noexcept;

    // Consumer-side Dekker arming/disarming and non-blocking eventfd drain.
    void disarm() noexcept {
        if (consumer_armed_.load(std::memory_order_relaxed) != 0U) {
            consumer_armed_.store(0U, std::memory_order_relaxed);
        }
    }

    void arm_and_fence() noexcept { consumer_armed_.store(1U, std::memory_order_seq_cst); }

    [[nodiscard]] uint64_t drain_fd() const noexcept;

  private:
    void write_one() noexcept;

    static constexpr size_t kCacheLineBytes = 64U;

    // CL 0: immutable descriptor.
    alignas(kCacheLineBytes) int fd_ = -1;
    int init_errno_ = 0;

    // CL 1: shared Dekker consumer-armed flag.
    alignas(kCacheLineBytes) std::atomic<uint32_t> consumer_armed_{0U};

    // CL 2: producer-updated syscall counter.
    alignas(kCacheLineBytes) std::atomic<uint64_t> writes_total_{0ULL};
};

} // namespace warp::core
