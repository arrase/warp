#pragma once

#include "warp.h"
#include "warp/core/generational_handle.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace warp::core {

inline constexpr uint32_t kOutputSlabClass0Bytes = 512U;
inline constexpr uint32_t kOutputSlabClass1Bytes = 1024U;
inline constexpr uint32_t kOutputSlabClass2Bytes = 4096U;
inline constexpr uint32_t kOutputSlabMaxBytes = kOutputSlabClass2Bytes;
inline constexpr uint32_t kOutputSlabMaxClasses = 3U;

struct OutputSlabPoolConfig {
    uint32_t class0_slots = 512U;
    uint32_t class1_slots = 256U;
    uint32_t class2_slots = 256U;
    uint8_t class_id_base = 0U;
};

struct OutputSlabLease {
    uint64_t handle = kInvalidHandle;
    void* data = nullptr;
    uint32_t capacity_bytes = 0U;
    warp_slab_kind_t kind = WARP_SLAB_NONE;

    [[nodiscard]] bool valid() const noexcept {
        return handle != kInvalidHandle && data != nullptr;
    }
};

class OutputSlabPool {
  public:
    explicit OutputSlabPool(OutputSlabPoolConfig cfg = {});
    ~OutputSlabPool() = default;

    OutputSlabPool(const OutputSlabPool&) = delete;
    OutputSlabPool& operator=(const OutputSlabPool&) = delete;
    OutputSlabPool(OutputSlabPool&&) = delete;
    OutputSlabPool& operator=(OutputSlabPool&&) = delete;

    // Producer-only (scheduler thread): O(1) lock-free, zero-CAS slab acquire.
    [[nodiscard]] OutputSlabLease acquire(uint32_t bytes, warp_slab_kind_t kind) noexcept;

    // Producer-only: drains all returned slot indices from the lock-free MPSC return ring.
    size_t reclaim_returned() noexcept;

    // Producer-only: checks whether at least one slab is available for `bytes`, lazily reclaiming.
    [[nodiscard]] bool has_available(uint32_t bytes) noexcept;

    // Multi-producer safe (host threads): validates generational handle and recycles slab
    // lock-free.
    [[nodiscard]] warp_status_t release(uint64_t handle) noexcept;

    [[nodiscard]] bool owns_handle(uint64_t handle) const noexcept;
    [[nodiscard]] uint8_t class_id_base() const noexcept { return class_id_base_; }
    [[nodiscard]] uint64_t live_count() const noexcept;
    [[nodiscard]] uint32_t class_count() const noexcept { return class_count_; }
    [[nodiscard]] uint32_t total_slots() const noexcept { return total_slots_; }
    [[nodiscard]] uint32_t class_slot_bytes(uint8_t class_id) const noexcept;
    [[nodiscard]] uint32_t class_slot_count(uint8_t class_id) const noexcept;
    [[nodiscard]] uint64_t total_arena_bytes() const noexcept { return total_arena_bytes_; }

  private:
    static constexpr size_t kCacheLineBytes = 64U;

    struct alignas(kCacheLineBytes) CacheLineBlock {
        std::array<std::byte, kCacheLineBytes> bytes{};
    };
    static_assert(sizeof(CacheLineBlock) == kCacheLineBytes);
    static_assert((kOutputSlabClass0Bytes % kCacheLineBytes) == 0U &&
                  (kOutputSlabClass1Bytes % kCacheLineBytes) == 0U &&
                  (kOutputSlabClass2Bytes % kCacheLineBytes) == 0U);

    struct SlabClass {
        uint32_t slot_bytes = 0U;
        uint32_t slot_count = 0U;
        std::vector<CacheLineBlock> arena;
        std::vector<std::atomic<uint32_t>> generations;
        std::vector<uint32_t> free_stack;
        uint32_t free_top = 0U;
    };

    struct ReturnCell {
        std::atomic<uint64_t> seq{0ULL};
        uint32_t packed = 0U;
    };

    struct alignas(kCacheLineBytes) ReturnProducerState {
        std::atomic<uint64_t> head{0ULL};
        std::atomic<uint64_t> released_total{0ULL};
    };

    struct alignas(kCacheLineBytes) ReturnConsumerState {
        uint64_t tail = 0ULL;
        uint64_t acquired_local = 0ULL;
        std::atomic<uint64_t> acquired_total{0ULL};
    };

    [[nodiscard]] static int select_class(uint32_t bytes) noexcept;

    uint32_t class_count_ = 0U;
    uint8_t class_id_base_ = 0U;
    uint32_t total_slots_ = 0U;
    uint64_t total_arena_bytes_ = 0ULL;
    std::array<SlabClass, kOutputSlabMaxClasses> classes_;

    // Power-of-2 Vyukov bounded MPSC return ring sized >= total_slots_ (cannot overflow).
    std::vector<ReturnCell> return_ring_;
    uint64_t return_capacity_ = 0ULL;
    uint64_t return_mask_ = 0ULL;

    ReturnProducerState return_prod_; // Updated by concurrent host threads (`release`).
    ReturnConsumerState
        return_cons_; // Updated exclusively by scheduler thread (`acquire`/`reclaim`).
};

} // namespace warp::core
