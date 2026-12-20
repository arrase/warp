#include "warp/core/staging_lease_pool.hpp"

#include "warp/checked_math.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

namespace warp::core {

HostStagingBacking::HostStagingBacking(uint64_t host_pinned_budget_bytes,
                                       uint64_t vram_mmu_budget_bytes,
                                       CmaFreeProvider cma_free_provider)
    : owned_tracker_(std::make_unique<HostPinnedBudgetTracker>(
          host_pinned_budget_bytes, vram_mmu_budget_bytes, std::move(cma_free_provider))),
      tracker_(owned_tracker_.get()) {}

HostStagingBacking::HostStagingBacking(HostPinnedBudgetTracker& external_tracker) noexcept
    : tracker_(&external_tracker) {}

HostStagingBacking::~HostStagingBacking() noexcept {
    release();
}

StagingBackingAllocation HostStagingBacking::allocate(uint64_t size_bytes) noexcept {
    release();
    if (tracker_ == nullptr || size_bytes == 0ULL) {
        return StagingBackingAllocation{
            .data = nullptr,
            .size_bytes = 0ULL,
            .status = WARP_ERR_INVALID_ARG,
        };
    }

    try {
        HostReserveOutcome outcome = tracker_->reserve(static_cast<size_t>(size_bytes));
        if (!outcome.ok()) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = (outcome.status != WARP_OK) ? outcome.status : WARP_ERR_INTERNAL,
            };
        }
        block_.emplace(std::move(*outcome.block));
        return StagingBackingAllocation{
            .data = block_->data(),
            .size_bytes = static_cast<uint64_t>(block_->logical_size()),
            .status = WARP_OK,
        };
    } catch (...) {
        return StagingBackingAllocation{
            .data = nullptr,
            .size_bytes = 0ULL,
            .status = WARP_ERR_OUT_OF_MEMORY,
        };
    }
}

void HostStagingBacking::release() noexcept {
    block_.reset();
}

StagingLeasePool::StagingLeasePool(StagingPoolConfig cfg, std::unique_ptr<StagingBacking> backing)
    : cfg_(cfg), backing_(std::move(backing)) {
    if (backing_ == nullptr || cfg_.max_slots == 0U || cfg_.max_slots > kHandleMaxSlotIndex ||
        cfg_.pool_bytes < kStagingAlignmentBytes) {
        init_status_ = WARP_ERR_INVALID_ARG;
        return;
    }

    const uint64_t request_bytes = align_down_u64(cfg_.pool_bytes, kStagingAlignmentBytes);
    const StagingBackingAllocation alloc = backing_->allocate(request_bytes);
    if (!alloc.ok()) {
        init_status_ = (alloc.status != WARP_OK) ? alloc.status : WARP_ERR_INTERNAL;
        return;
    }

    const auto raw_addr = std::bit_cast<uintptr_t>(alloc.data);
    const uint64_t aligned_addr = align_up_u64(raw_addr, kStagingAlignmentBytes);
    const uint64_t align_pad = aligned_addr - raw_addr;
    if (align_pad >= alloc.size_bytes) {
        backing_->release();
        init_status_ = WARP_ERR_INVALID_ARG;
        return;
    }

    const uint64_t usable = align_down_u64(alloc.size_bytes - align_pad, kStagingAlignmentBytes);
    if (usable < kStagingAlignmentBytes) {
        backing_->release();
        init_status_ = WARP_ERR_INVALID_ARG;
        return;
    }

    backing_base_ = alloc.data + static_cast<ptrdiff_t>(align_pad);
    capacity_bytes_ = usable;

    slots_.resize(cfg_.max_slots);
    free_slots_.reserve(cfg_.max_slots);
    for (uint32_t i = 0U; i < cfg_.max_slots; ++i) {
        free_slots_.push_back((cfg_.max_slots - 1U) - i);
    }

    free_extents_.reserve(static_cast<size_t>(cfg_.max_slots) + 1U);
    free_extents_.push_back(FreeExtent{.offset = 0ULL, .size = capacity_bytes_});
    init_status_ = WARP_OK;
}

StagingLeasePool::~StagingLeasePool() noexcept {
    if (backing_ != nullptr) {
        backing_->release();
    }
}

warp_status_t StagingLeasePool::acquire(uint64_t size_bytes, warp_staging_lease_t& out_lease) {
    out_lease.struct_size = sizeof(warp_staging_lease_t);
    out_lease.reserved = 0U;
    out_lease.handle = kInvalidHandle;
    out_lease.data = nullptr;
    out_lease.capacity_bytes = 0ULL;

    if (init_status_ != WARP_OK) {
        return init_status_;
    }
    if (size_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t aligned_bytes = 0ULL;
    if (!checked_align_up_pow2(size_bytes, kStagingAlignmentBytes, aligned_bytes) ||
        aligned_bytes > capacity_bytes_) {
        return WARP_REFUSED_CAPACITY;
    }

    const std::scoped_lock lock(mu_);
    if (free_slots_.empty()) {
        return WARP_REFUSED_CAPACITY;
    }

    auto fit = free_extents_.end();
    for (auto it = free_extents_.begin(); it != free_extents_.end(); ++it) {
        if (it->size >= aligned_bytes) {
            fit = it;
            break;
        }
    }
    if (fit == free_extents_.end()) {
        return WARP_REFUSED_CAPACITY;
    }

    const uint64_t offset = fit->offset;
    if (fit->size == aligned_bytes) {
        free_extents_.erase(fit);
    } else {
        fit->offset += aligned_bytes;
        fit->size -= aligned_bytes;
    }

    const uint32_t slot_index = free_slots_.back();
    free_slots_.pop_back();

    Slot& slot = slots_[slot_index];
    slot.generation = next_odd_generation(slot.generation);
    slot.state = SlotState::HostLeased;
    slot.offset = offset;
    slot.aligned_bytes = aligned_bytes;
    slot.requested_bytes = size_bytes;

    const uint64_t next_live = live_leases_.load(std::memory_order_relaxed) + 1ULL;
    const uint64_t next_used = used_bytes_.load(std::memory_order_relaxed) + aligned_bytes;
    live_leases_.store(next_live, std::memory_order_relaxed);
    used_bytes_.store(next_used, std::memory_order_relaxed);
    if (next_used > peak_used_bytes_.load(std::memory_order_relaxed)) {
        peak_used_bytes_.store(next_used, std::memory_order_relaxed);
    }

    out_lease.handle = encode_handle(slot.generation, cfg_.pool_id, slot_index);
    out_lease.data = backing_base_ + static_cast<ptrdiff_t>(offset);
    out_lease.capacity_bytes = aligned_bytes;
    return WARP_OK;
}

warp_status_t StagingLeasePool::release_from_host(uint64_t handle) {
    return release_impl(handle, SlotState::HostLeased);
}

warp_status_t StagingLeasePool::release_from_engine(uint64_t handle) {
    return release_impl(handle, SlotState::InFlightEngine);
}

warp_status_t StagingLeasePool::mark_submitted(uint64_t handle, StagingLeaseView* out_view) {
    if (init_status_ != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }
    DecodedHandle decoded{};
    if (decode_and_validate_handle(handle, cfg_.pool_id, static_cast<uint32_t>(slots_.size()),
                                   decoded) != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }

    const std::scoped_lock lock(mu_);
    Slot& slot = slots_[decoded.slot_index];
    if (slot.generation != decoded.generation || slot.state != SlotState::HostLeased) {
        return WARP_ERR_INVALID_HANDLE;
    }
    slot.state = SlotState::InFlightEngine;
    if (out_view != nullptr) {
        out_view->data = backing_base_ + static_cast<ptrdiff_t>(slot.offset);
        out_view->capacity_bytes = slot.aligned_bytes;
        out_view->requested_bytes = slot.requested_bytes;
    }
    return WARP_OK;
}

warp_status_t StagingLeasePool::revert_submitted(uint64_t handle) {
    if (init_status_ != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }
    DecodedHandle decoded{};
    if (decode_and_validate_handle(handle, cfg_.pool_id, static_cast<uint32_t>(slots_.size()),
                                   decoded) != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }

    const std::scoped_lock lock(mu_);
    Slot& slot = slots_[decoded.slot_index];
    if (slot.generation != decoded.generation || slot.state != SlotState::InFlightEngine) {
        return WARP_ERR_INVALID_HANDLE;
    }
    slot.state = SlotState::HostLeased;
    return WARP_OK;
}

std::optional<StagingLeaseView> StagingLeasePool::lookup_leased(uint64_t handle) const {
    return lookup_impl(handle, SlotState::HostLeased);
}

std::optional<StagingLeaseView> StagingLeasePool::lookup_in_flight(uint64_t handle) const {
    return lookup_impl(handle, SlotState::InFlightEngine);
}

std::optional<StagingLeaseView> StagingLeasePool::lookup_impl(uint64_t handle,
                                                              SlotState required_state) const {
    if (init_status_ != WARP_OK) {
        return std::nullopt;
    }
    DecodedHandle decoded{};
    if (decode_and_validate_handle(handle, cfg_.pool_id, static_cast<uint32_t>(slots_.size()),
                                   decoded) != WARP_OK) {
        return std::nullopt;
    }

    const std::scoped_lock lock(mu_);
    const Slot& slot = slots_[decoded.slot_index];
    if (slot.generation != decoded.generation || slot.state != required_state) {
        return std::nullopt;
    }
    return StagingLeaseView{
        .data = backing_base_ + static_cast<ptrdiff_t>(slot.offset),
        .capacity_bytes = slot.aligned_bytes,
        .requested_bytes = slot.requested_bytes,
    };
}

warp_status_t StagingLeasePool::release_impl(uint64_t handle, SlotState required_state) {
    if (init_status_ != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }
    DecodedHandle decoded{};
    if (decode_and_validate_handle(handle, cfg_.pool_id, static_cast<uint32_t>(slots_.size()),
                                   decoded) != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }

    const std::scoped_lock lock(mu_);
    Slot& slot = slots_[decoded.slot_index];
    if (slot.state != required_state) {
        return WARP_ERR_INVALID_HANDLE;
    }
    if (release_slot_generation(slot.generation, decoded.generation) != WARP_OK) {
        return WARP_ERR_INVALID_HANDLE;
    }

    const uint64_t offset = slot.offset;
    const uint64_t aligned_bytes = slot.aligned_bytes;
    slot.state = SlotState::Free;
    slot.offset = 0ULL;
    slot.aligned_bytes = 0ULL;
    slot.requested_bytes = 0ULL;

    return_extent_locked(offset, aligned_bytes);
    free_slots_.push_back(decoded.slot_index);

    live_leases_.store(sat_sub_u64(live_leases_.load(std::memory_order_relaxed), 1ULL),
                       std::memory_order_relaxed);
    used_bytes_.store(sat_sub_u64(used_bytes_.load(std::memory_order_relaxed), aligned_bytes),
                      std::memory_order_relaxed);
    return WARP_OK;
}

void StagingLeasePool::return_extent_locked(uint64_t offset, uint64_t size) {
    const auto it = std::ranges::lower_bound(free_extents_, offset, {}, &FreeExtent::offset);

    const bool merge_left =
        (it != free_extents_.begin()) && (((it - 1)->offset + (it - 1)->size) == offset);
    const bool merge_right = (it != free_extents_.end()) && ((offset + size) == it->offset);

    if (merge_left && merge_right) {
        (it - 1)->size += size + it->size;
        free_extents_.erase(it);
    } else if (merge_left) {
        (it - 1)->size += size;
    } else if (merge_right) {
        it->offset = offset;
        it->size += size;
    } else {
        free_extents_.insert(it, FreeExtent{.offset = offset, .size = size});
    }
}

} // namespace warp::core
