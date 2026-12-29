#include "warp/core/staging_lease_pool.hpp"

#include "warp/checked_math.hpp"
#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace warp::core {

HostStagingBacking::HostStagingBacking(uint64_t host_pinned_budget_bytes,
                                       uint64_t vram_mmu_budget_bytes,
                                       CmaFreeProvider cma_free_provider)
    : owned_tracker_(std::make_shared<HostPinnedBudgetTracker>(
          host_pinned_budget_bytes, vram_mmu_budget_bytes, std::move(cma_free_provider))),
      tracker_(owned_tracker_.get()) {}

HostStagingBacking::HostStagingBacking(
    std::shared_ptr<HostPinnedBudgetTracker> shared_tracker) noexcept
    : owned_tracker_(std::move(shared_tracker)), tracker_(owned_tracker_.get()) {}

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

std::unique_ptr<StagingBacking> HostStagingBacking::create_sibling() const noexcept {
    try {
        if (owned_tracker_ != nullptr) {
            return std::make_unique<HostStagingBacking>(owned_tracker_);
        }
        if (tracker_ != nullptr) {
            return std::make_unique<HostStagingBacking>(*tracker_);
        }
    } catch (...) {
        return nullptr;
    }
    return nullptr;
}

warp_status_t StagingLeasePool::allocate_slab(uint64_t request_bytes,
                                              std::unique_ptr<StagingBacking> backing,
                                              Slab& out_slab) noexcept {
    if (backing == nullptr || request_bytes < kStagingAlignmentBytes) {
        return WARP_ERR_INVALID_ARG;
    }

    const StagingBackingAllocation alloc = backing->allocate(request_bytes);
    if (!alloc.ok()) {
        return (alloc.status != WARP_OK) ? alloc.status : WARP_ERR_INTERNAL;
    }

    const auto raw_addr = std::bit_cast<uintptr_t>(alloc.data);
    const uint64_t aligned_addr = align_up_u64(raw_addr, kStagingAlignmentBytes);
    const uint64_t align_pad = aligned_addr - raw_addr;
    if (align_pad >= alloc.size_bytes) {
        backing->release();
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t usable = align_down_u64(alloc.size_bytes - align_pad, kStagingAlignmentBytes);
    if (usable < kStagingAlignmentBytes) {
        backing->release();
        return WARP_ERR_INVALID_ARG;
    }

    try {
        out_slab.free_extents.clear();
        out_slab.free_extents.push_back(FreeExtent{.offset = 0ULL, .size = usable});
    } catch (...) {
        backing->release();
        return WARP_ERR_OUT_OF_MEMORY;
    }
    out_slab.backing = std::move(backing);
    out_slab.base = alloc.data + static_cast<ptrdiff_t>(align_pad);
    out_slab.bytes = usable;
    return WARP_OK;
}

StagingLeasePool::StagingLeasePool(StagingPoolConfig cfg, std::unique_ptr<StagingBacking> backing,
                                   StagingBackingFactory backing_factory)
    : cfg_(cfg), backing_factory_(std::move(backing_factory)) {
    if (cfg_.max_slots == 0U || cfg_.max_slots > kHandleMaxSlotIndex ||
        cfg_.pool_bytes < kStagingAlignmentBytes ||
        (cfg_.max_pool_bytes != 0ULL && cfg_.max_pool_bytes < cfg_.pool_bytes)) {
        init_status_ = WARP_ERR_INVALID_ARG;
        return;
    }
    if (backing == nullptr && backing_factory_) {
        backing = backing_factory_();
    }
    if (backing == nullptr) {
        init_status_ = WARP_ERR_INVALID_ARG;
        return;
    }

    const uint64_t request_bytes = align_down_u64(cfg_.pool_bytes, kStagingAlignmentBytes);
    Slab initial_slab{};
    if (const warp_status_t st = allocate_slab(request_bytes, std::move(backing), initial_slab);
        st != WARP_OK) {
        init_status_ = st;
        return;
    }

    const uint64_t usable = initial_slab.bytes;
    max_pool_bytes_ =
        (cfg_.max_pool_bytes == 0ULL)
            ? usable
            : std::max(usable, align_down_u64(cfg_.max_pool_bytes, kStagingAlignmentBytes));
    initial_slab.free_extents.reserve(static_cast<size_t>(cfg_.max_slots) + 1U);
    slabs_.push_back(std::move(initial_slab));
    total_pool_bytes_.store(usable, std::memory_order_release);
    slab_count_.store(1U, std::memory_order_release);

    slots_.resize(cfg_.max_slots);
    free_slots_.reserve(cfg_.max_slots);
    for (uint32_t i = 0U; i < cfg_.max_slots; ++i) {
        free_slots_.push_back((cfg_.max_slots - 1U) - i);
    }
    init_status_ = WARP_OK;
}

StagingLeasePool::~StagingLeasePool() noexcept {
    while (!slabs_.empty()) {
        if (slabs_.back().backing != nullptr) {
            slabs_.back().backing->release();
        }
        slabs_.pop_back();
    }
}

warp_status_t StagingLeasePool::ensure_capacity_bytes(uint64_t required_bytes) noexcept {
    if (init_status_ != WARP_OK) {
        return init_status_;
    }
    if (required_bytes == 0ULL) {
        return WARP_OK;
    }

    uint64_t aligned_required = 0ULL;
    if (!checked_align_up_pow2(required_bytes, kStagingAlignmentBytes, aligned_required)) {
        aligned_required = max_pool_bytes_;
    }
    const uint64_t target = std::min(aligned_required, max_pool_bytes_);

    const NoexceptMutexLock lock(mu_);
    const uint64_t current = total_pool_bytes_.load(std::memory_order_relaxed);
    if (current >= target) {
        return WARP_OK;
    }

    const uint64_t delta = align_up_u64(target - current, kStagingAlignmentBytes);
    std::unique_ptr<StagingBacking> new_backing;
    try {
        if (backing_factory_) {
            new_backing = backing_factory_();
        } else if (!slabs_.empty() && slabs_.front().backing != nullptr) {
            new_backing = slabs_.front().backing->create_sibling();
        }
    } catch (...) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    if (new_backing == nullptr) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    Slab next_slab{};
    if (allocate_slab(delta, std::move(new_backing), next_slab) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    try {
        next_slab.free_extents.reserve(static_cast<size_t>(cfg_.max_slots) + 1U);
        slabs_.reserve(slabs_.size() + 1U);
    } catch (...) {
        if (next_slab.backing != nullptr) {
            next_slab.backing->release();
        }
        return WARP_ERR_OUT_OF_MEMORY;
    }

    const uint64_t added_bytes = next_slab.bytes;
    slabs_.push_back(std::move(next_slab));
    total_pool_bytes_.store(current + added_bytes, std::memory_order_release);
    slab_count_.store(slabs_.size(), std::memory_order_release);
    return WARP_OK;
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
    if (!checked_align_up_pow2(size_bytes, kStagingAlignmentBytes, aligned_bytes)) {
        return WARP_REFUSED_CAPACITY;
    }

    const std::scoped_lock lock(mu_);
    if (free_slots_.empty()) {
        return WARP_REFUSED_CAPACITY;
    }

    bool found = false;
    uint32_t fit_slab = 0U;
    size_t fit_idx = 0U;
    for (uint32_t si = 0U; si < static_cast<uint32_t>(slabs_.size()) && !found; ++si) {
        const auto& extents = slabs_[si].free_extents;
        for (size_t ei = 0U; ei < extents.size(); ++ei) {
            if (extents[ei].size >= aligned_bytes) {
                fit_slab = si;
                fit_idx = ei;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        return WARP_REFUSED_CAPACITY;
    }

    auto& extents = slabs_[fit_slab].free_extents;
    const uint64_t offset = extents[fit_idx].offset;
    if (extents[fit_idx].size == aligned_bytes) {
        extents.erase(extents.begin() + static_cast<ptrdiff_t>(fit_idx));
    } else {
        extents[fit_idx].offset += aligned_bytes;
        extents[fit_idx].size -= aligned_bytes;
    }

    const uint32_t slot_index = free_slots_.back();
    free_slots_.pop_back();

    Slot& slot = slots_[slot_index];
    slot.generation = next_odd_generation(slot.generation);
    slot.slab_index = fit_slab;
    slot.state = SlotState::HostLeased;
    slot.offset = offset;
    slot.aligned_bytes = aligned_bytes;
    slot.requested_bytes = size_bytes;

    const uint64_t next_live = live_leases_.load(std::memory_order_relaxed) + 1ULL;
    const uint64_t next_used = used_bytes_.load(std::memory_order_relaxed) + aligned_bytes;
    live_leases_.store(next_live, std::memory_order_release);
    used_bytes_.store(next_used, std::memory_order_release);
    if (next_used > peak_used_bytes_.load(std::memory_order_relaxed)) {
        peak_used_bytes_.store(next_used, std::memory_order_release);
    }

    out_lease.handle = encode_handle(slot.generation, cfg_.pool_id, slot_index);
    out_lease.data = slabs_[fit_slab].base + static_cast<ptrdiff_t>(offset);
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
        out_view->data = slabs_[slot.slab_index].base + static_cast<ptrdiff_t>(slot.offset);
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
        .data = slabs_[slot.slab_index].base + static_cast<ptrdiff_t>(slot.offset),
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

    const uint32_t slab_index = slot.slab_index;
    const uint64_t offset = slot.offset;
    const uint64_t aligned_bytes = slot.aligned_bytes;
    slot.slab_index = 0U;
    slot.state = SlotState::Free;
    slot.offset = 0ULL;
    slot.aligned_bytes = 0ULL;
    slot.requested_bytes = 0ULL;

    return_extent_locked(slabs_[slab_index].free_extents, offset, aligned_bytes);
    free_slots_.push_back(decoded.slot_index);

    live_leases_.store(sat_sub_u64(live_leases_.load(std::memory_order_relaxed), 1ULL),
                       std::memory_order_release);
    used_bytes_.store(sat_sub_u64(used_bytes_.load(std::memory_order_relaxed), aligned_bytes),
                      std::memory_order_release);
    return WARP_OK;
}

void StagingLeasePool::return_extent_locked(std::vector<FreeExtent>& free_extents, uint64_t offset,
                                            uint64_t size) {
    const auto it = std::ranges::lower_bound(free_extents, offset, {}, &FreeExtent::offset);

    const bool merge_left =
        (it != free_extents.begin()) && (((it - 1)->offset + (it - 1)->size) == offset);
    const bool merge_right = (it != free_extents.end()) && ((offset + size) == it->offset);

    if (merge_left && merge_right) {
        (it - 1)->size += size + it->size;
        free_extents.erase(it);
    } else if (merge_left) {
        (it - 1)->size += size;
    } else if (merge_right) {
        it->offset = offset;
        it->size += size;
    } else {
        free_extents.insert(it, FreeExtent{.offset = offset, .size = size});
    }
}

} // namespace warp::core
