#pragma once

#include "warp.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace warp::core {

inline constexpr size_t kCacheLineBytes = 64U;

static_assert(sizeof(warp_event_t) == 64U && alignof(warp_event_t) == 64U,
              "warp_event_t must be exactly 64 bytes with 64-byte alignment");
static_assert(std::is_trivially_copyable_v<warp_event_t>,
              "warp_event_t must be trivially copyable for lock-free memcpy batching");

class SpscRing {
  public:
    static constexpr uint64_t kDefaultCapacity = 4096ULL;

    [[nodiscard]] static constexpr bool is_valid_capacity(uint64_t cap) noexcept {
        return cap > 0ULL && std::has_single_bit(cap);
    }

    explicit SpscRing(uint64_t capacity = kDefaultCapacity)
        : capacity_(capacity), mask_(capacity > 0ULL ? (capacity - 1ULL) : 0ULL) {
        if (!is_valid_capacity(capacity)) {
            throw std::invalid_argument("SpscRing capacity must be a non-zero power of two");
        }
        slots_ = std::make_unique<warp_event_t[]>(static_cast<size_t>(capacity));
    }

    ~SpscRing() = default;

    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;
    SpscRing(SpscRing&&) = delete;
    SpscRing& operator=(SpscRing&&) = delete;

    [[nodiscard]] uint64_t capacity() const noexcept { return capacity_; }

    // Producer-only: returns free slot count, reloading tail_cache_ only when cached space is
    // below min_needed.
    [[nodiscard]] uint64_t free_space_producer(uint64_t min_needed = 1ULL) noexcept {
        const uint64_t head = prod_.head.load(std::memory_order_relaxed);
        uint64_t free = capacity_ - (head - prod_.tail_cache);
        if (free < min_needed) {
            prod_.tail_cache = cons_.tail.load(std::memory_order_acquire);
            free = capacity_ - (head - prod_.tail_cache);
        }
        return free;
    }

    // Consumer-only: returns true when the ring is empty as observed via an acquire load of head.
    [[nodiscard]] bool empty_acquire() const noexcept {
        const uint64_t tail = cons_.tail.load(std::memory_order_relaxed);
        const uint64_t head = prod_.head.load(std::memory_order_acquire);
        return head == tail;
    }

    // Thread-safe approximate occupancy for telemetry/metrics.
    [[nodiscard]] uint64_t occupancy_approx() const noexcept {
        const uint64_t tail = cons_.tail.load(std::memory_order_acquire);
        const uint64_t head = prod_.head.load(std::memory_order_acquire);
        if (head <= tail) {
            return 0ULL;
        }
        return std::min(head - tail, capacity_);
    }

    // Producer-only: lossless single-event push; returns false when ring is full.
    [[nodiscard]] bool try_push(const warp_event_t& event) noexcept {
        const uint64_t head = prod_.head.load(std::memory_order_relaxed);
        if (capacity_ - (head - prod_.tail_cache) == 0ULL) {
            prod_.tail_cache = cons_.tail.load(std::memory_order_acquire);
            if (capacity_ - (head - prod_.tail_cache) == 0ULL) {
                return false;
            }
        }
        slots_[static_cast<size_t>(head & mask_)] = event;
        prod_.head.store(head + 1ULL, std::memory_order_release);
        return true;
    }

    // Producer-only: lossless all-or-nothing batch push with a single release store of head.
    [[nodiscard]] bool try_push_batch(std::span<const warp_event_t> events) noexcept {
        if (events.empty()) {
            return true;
        }
        const auto n = static_cast<uint64_t>(events.size());
        const uint64_t head = prod_.head.load(std::memory_order_relaxed);
        if (capacity_ - (head - prod_.tail_cache) < n) {
            prod_.tail_cache = cons_.tail.load(std::memory_order_acquire);
            if (capacity_ - (head - prod_.tail_cache) < n) {
                return false;
            }
        }

        const uint64_t start = head & mask_;
        const uint64_t first = std::min(n, capacity_ - start);
        std::memcpy(slots_.get() + start, events.data(),
                    static_cast<size_t>(first) * sizeof(warp_event_t));
        if (const uint64_t second = n - first; second > 0ULL) {
            std::memcpy(slots_.get(), events.data() + first,
                        static_cast<size_t>(second) * sizeof(warp_event_t));
        }

        prod_.head.store(head + n, std::memory_order_release);
        return true;
    }

    // Consumer-only: batch drain copying up to out.size() events in at most two memcpy calls with
    // a single release store of tail.
    [[nodiscard]] size_t drain_batch(std::span<warp_event_t> out) noexcept {
        if (out.empty()) {
            return 0U;
        }
        const uint64_t tail = cons_.tail.load(std::memory_order_relaxed);
        uint64_t avail = cons_.head_cache - tail;
        if (avail < static_cast<uint64_t>(out.size())) {
            cons_.head_cache = prod_.head.load(std::memory_order_acquire);
            avail = cons_.head_cache - tail;
        }
        if (avail == 0ULL) {
            return 0U;
        }

        const uint64_t n = std::min(avail, static_cast<uint64_t>(out.size()));
        const uint64_t start = tail & mask_;
        const uint64_t first = std::min(n, capacity_ - start);
        std::memcpy(out.data(), slots_.get() + start,
                    static_cast<size_t>(first) * sizeof(warp_event_t));
        if (const uint64_t second = n - first; second > 0ULL) {
            std::memcpy(out.data() + first, slots_.get(),
                        static_cast<size_t>(second) * sizeof(warp_event_t));
        }

        cons_.tail.store(tail + n, std::memory_order_release);
        return static_cast<size_t>(n);
    }

    // Quiescent reset (caller must guarantee no concurrent producer or consumer activity).
    void reset() noexcept {
        prod_.head.store(0ULL, std::memory_order_relaxed);
        prod_.tail_cache = 0ULL;
        cons_.tail.store(0ULL, std::memory_order_relaxed);
        cons_.head_cache = 0ULL;
    }

  private:
    struct alignas(kCacheLineBytes) ProducerState {
        std::atomic<uint64_t> head{0ULL};
        uint64_t tail_cache = 0ULL;
    };

    struct alignas(kCacheLineBytes) ConsumerState {
        std::atomic<uint64_t> tail{0ULL};
        uint64_t head_cache = 0ULL;
    };

    static_assert(sizeof(ProducerState) == kCacheLineBytes,
                  "ProducerState must occupy its own 64-byte cache line");
    static_assert(sizeof(ConsumerState) == kCacheLineBytes,
                  "ConsumerState must occupy its own 64-byte cache line");

    // CL 0: immutable ring metadata after construction.
    alignas(kCacheLineBytes) std::unique_ptr<warp_event_t[]> slots_;
    uint64_t capacity_ = 0ULL;
    uint64_t mask_ = 0ULL;

    // CL 1: producer-owned indices.
    ProducerState prod_;

    // CL 2: consumer-owned indices.
    ConsumerState cons_;
};

static_assert(alignof(SpscRing) == kCacheLineBytes, "SpscRing must be 64-byte aligned");

} // namespace warp::core
