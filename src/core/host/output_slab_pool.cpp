#include "warp/core/output_slab_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <new>
#include <stdexcept>

namespace warp::core {

OutputSlabPool::OutputSlabPool(OutputSlabPoolConfig cfg) : mode_(cfg.mode) {
    std::array<uint32_t, kOutputSlabMaxClasses> slot_bytes{};
    std::array<uint32_t, kOutputSlabMaxClasses> slot_counts{};

    if (mode_ == OutputSlabMode::MultiClass) {
        class_count_ = kOutputSlabMaxClasses;
        slot_bytes = {kOutputSlabClass0Bytes, kOutputSlabClass1Bytes, kOutputSlabClass2Bytes};
        slot_counts = {cfg.class0_slots, cfg.class1_slots, cfg.class2_slots};
    } else {
        class_count_ = 1U;
        const uint64_t unified_slots = static_cast<uint64_t>(cfg.class0_slots) +
                                       static_cast<uint64_t>(cfg.class1_slots) +
                                       static_cast<uint64_t>(cfg.class2_slots);
        if (unified_slots > static_cast<uint64_t>(kHandleMaxSlotIndex)) {
            throw std::invalid_argument("OutputSlabPool unified slot count exceeds 24-bit limit");
        }
        slot_bytes = {kOutputSlabClass2Bytes, 0U, 0U};
        slot_counts = {static_cast<uint32_t>(unified_slots), 0U, 0U};
    }

    uint64_t sum_slots = 0ULL;
    for (uint32_t c = 0U; c < class_count_; ++c) {
        if (slot_counts[c] > kHandleMaxSlotIndex) {
            throw std::invalid_argument("OutputSlabPool class slot count exceeds 24-bit limit");
        }
        sum_slots += slot_counts[c];
    }
    if (sum_slots == 0ULL) {
        throw std::invalid_argument("OutputSlabPool total slot count must be > 0");
    }
    total_slots_ = static_cast<uint32_t>(sum_slots);

    for (uint32_t c = 0U; c < class_count_; ++c) {
        SlabClass& cls = classes_[c];
        cls.slot_bytes = slot_bytes[c];
        cls.slot_count = slot_counts[c];
        if (cls.slot_count == 0U) {
            continue;
        }

        const size_t arena_bytes =
            static_cast<size_t>(cls.slot_count) * static_cast<size_t>(cls.slot_bytes);
        auto* const raw = static_cast<std::byte*>(
            ::operator new[](arena_bytes, std::align_val_t{kCacheLineBytes}));
        std::memset(raw, 0, arena_bytes);
        cls.arena.reset(raw);
        total_arena_bytes_ += static_cast<uint64_t>(arena_bytes);

        cls.generations = std::make_unique<std::atomic<uint32_t>[]>(cls.slot_count);
        cls.free_stack = std::make_unique<uint32_t[]>(cls.slot_count);
        for (uint32_t i = 0U; i < cls.slot_count; ++i) {
            cls.generations[i].store(0U, std::memory_order_relaxed);
            cls.free_stack[i] = (cls.slot_count - 1U) - i;
        }
        cls.free_top = cls.slot_count;
    }

    return_capacity_ = std::bit_ceil(std::max<uint64_t>(sum_slots, 2ULL));
    return_mask_ = return_capacity_ - 1ULL;
    return_ring_ = std::make_unique<ReturnCell[]>(static_cast<size_t>(return_capacity_));
    for (uint64_t i = 0ULL; i < return_capacity_; ++i) {
        return_ring_[static_cast<size_t>(i)].seq.store(i, std::memory_order_relaxed);
    }
}

int OutputSlabPool::select_class(uint32_t bytes) const noexcept {
    if (bytes == 0U || bytes > kOutputSlabMaxBytes) {
        return -1;
    }
    if (mode_ == OutputSlabMode::Unified4KiB) {
        return 0;
    }
    if (bytes <= kOutputSlabClass0Bytes) {
        return 0;
    }
    if (bytes <= kOutputSlabClass1Bytes) {
        return 1;
    }
    return 2;
}

size_t OutputSlabPool::reclaim_returned() noexcept {
    uint64_t tail = return_cons_.tail;
    size_t reclaimed = 0U;
    while (true) {
        ReturnCell& cell = return_ring_[static_cast<size_t>(tail & return_mask_)];
        if (cell.seq.load(std::memory_order_acquire) != tail + 1ULL) {
            break;
        }
        const uint32_t packed = cell.packed;
        cell.seq.store(tail + return_capacity_, std::memory_order_release);

        const auto class_id = static_cast<uint8_t>((packed >> kHandleSlotBits) & kHandleClassMask);
        const uint32_t slot_index = packed & kHandleSlotMask;
        SlabClass& cls = classes_[class_id];
        cls.free_stack[cls.free_top++] = slot_index;

        ++tail;
        ++reclaimed;
    }
    return_cons_.tail = tail;
    return reclaimed;
}

bool OutputSlabPool::has_available(uint32_t bytes) noexcept {
    const int cid = select_class(bytes);
    if (cid < 0) {
        return false;
    }
    const SlabClass& cls = classes_[static_cast<size_t>(cid)];
    if (cls.free_top > 0U) {
        return true;
    }
    (void)reclaim_returned();
    return cls.free_top > 0U;
}

OutputSlabLease OutputSlabPool::acquire(uint32_t bytes, warp_slab_kind_t kind) noexcept {
    const int cid = select_class(bytes);
    if (cid < 0) {
        return {};
    }

    SlabClass& cls = classes_[static_cast<size_t>(cid)];
    if (cls.free_top == 0U) {
        (void)reclaim_returned();
        if (cls.free_top == 0U) {
            return {};
        }
    }

    const uint32_t slot_index = cls.free_stack[--cls.free_top];
    const uint32_t prev_gen = cls.generations[slot_index].load(std::memory_order_relaxed);
    const uint32_t next_gen = next_odd_generation(prev_gen);
    cls.generations[slot_index].store(next_gen, std::memory_order_release);

    ++return_cons_.acquired_local;
    return_cons_.acquired_total.store(return_cons_.acquired_local, std::memory_order_release);

    const uint64_t handle = encode_handle(next_gen, static_cast<uint8_t>(cid), slot_index);
    std::byte* const ptr =
        cls.arena.get() + (static_cast<size_t>(slot_index) * static_cast<size_t>(cls.slot_bytes));
    return OutputSlabLease{
        .handle = handle,
        .data = ptr,
        .capacity_bytes = cls.slot_bytes,
        .kind = kind,
    };
}

warp_status_t OutputSlabPool::release(uint64_t handle) noexcept {
    if (handle == kInvalidHandle) {
        return WARP_ERR_INVALID_HANDLE;
    }
    const DecodedHandle decoded = decode_handle(handle);
    if (!is_active_generation(decoded.generation) || decoded.class_id >= class_count_) {
        return WARP_ERR_INVALID_HANDLE;
    }

    SlabClass& cls = classes_[decoded.class_id];
    if (decoded.slot_index >= cls.slot_count) {
        return WARP_ERR_INVALID_HANDLE;
    }

    if (release_atomic_slot_generation(cls.generations[decoded.slot_index], decoded.generation) !=
        WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }

    const uint64_t pos = return_prod_.head.fetch_add(1ULL, std::memory_order_relaxed);
    ReturnCell& cell = return_ring_[static_cast<size_t>(pos & return_mask_)];
    while (cell.seq.load(std::memory_order_acquire) != pos) {
        _mm_pause();
    }
    cell.packed = (static_cast<uint32_t>(decoded.class_id) << kHandleSlotBits) | decoded.slot_index;
    cell.seq.store(pos + 1ULL, std::memory_order_release);

    return_prod_.released_total.fetch_add(1ULL, std::memory_order_release);
    return WARP_OK;
}

uint64_t OutputSlabPool::live_count() const noexcept {
    const uint64_t released = return_prod_.released_total.load(std::memory_order_acquire);
    const uint64_t acquired = return_cons_.acquired_total.load(std::memory_order_acquire);
    return acquired >= released ? (acquired - released) : 0ULL;
}

uint32_t OutputSlabPool::class_slot_bytes(uint8_t class_id) const noexcept {
    if (class_id >= class_count_) {
        return 0U;
    }
    return classes_[class_id].slot_bytes;
}

uint32_t OutputSlabPool::class_slot_count(uint8_t class_id) const noexcept {
    if (class_id >= class_count_) {
        return 0U;
    }
    return classes_[class_id].slot_count;
}

} // namespace warp::core
