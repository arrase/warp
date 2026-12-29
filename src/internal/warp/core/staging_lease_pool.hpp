#pragma once

#include "warp.h"
#include "warp/core/generational_handle.hpp"
#include "warp/host_memory.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace warp::core {

inline constexpr uint64_t kStagingAlignmentBytes = 64ULL;
inline constexpr uint64_t kDefaultStagingPoolBytes = 64ULL * kMiB;
inline constexpr uint32_t kDefaultStagingMaxSlots = 4096U;

struct StagingBackingAllocation {
    std::byte* data = nullptr;
    uint64_t size_bytes = 0ULL;
    warp_status_t status = WARP_OK;

    [[nodiscard]] bool ok() const noexcept {
        return status == WARP_OK && data != nullptr && size_bytes > 0ULL;
    }
};

class StagingBacking {
  public:
    virtual ~StagingBacking() = default;

    StagingBacking(const StagingBacking&) = delete;
    StagingBacking& operator=(const StagingBacking&) = delete;
    StagingBacking(StagingBacking&&) = delete;
    StagingBacking& operator=(StagingBacking&&) = delete;

    [[nodiscard]] virtual StagingBackingAllocation allocate(uint64_t size_bytes) noexcept = 0;
    virtual void release() noexcept = 0;
    [[nodiscard]] virtual std::unique_ptr<StagingBacking> create_sibling() const noexcept {
        return nullptr;
    }

  protected:
    StagingBacking() = default;
};

using StagingBackingFactory = std::function<std::unique_ptr<StagingBacking>()>;

// Pure-CPU backing implemented over Phase 03's HostPinnedBudgetTracker / HostPinnedBlock.
class HostStagingBacking final : public StagingBacking {
  public:
    explicit HostStagingBacking(uint64_t host_pinned_budget_bytes,
                                uint64_t vram_mmu_budget_bytes = 0ULL,
                                CmaFreeProvider cma_free_provider = {});
    explicit HostStagingBacking(std::shared_ptr<HostPinnedBudgetTracker> shared_tracker) noexcept;
    explicit HostStagingBacking(HostPinnedBudgetTracker& external_tracker) noexcept;
    ~HostStagingBacking() noexcept override;

    HostStagingBacking(const HostStagingBacking&) = delete;
    HostStagingBacking& operator=(const HostStagingBacking&) = delete;
    HostStagingBacking(HostStagingBacking&&) = delete;
    HostStagingBacking& operator=(HostStagingBacking&&) = delete;

    [[nodiscard]] StagingBackingAllocation allocate(uint64_t size_bytes) noexcept override;
    void release() noexcept override;
    [[nodiscard]] std::unique_ptr<StagingBacking> create_sibling() const noexcept override;

    [[nodiscard]] const HostPinnedBlock* block() const noexcept {
        return block_.has_value() ? &(*block_) : nullptr;
    }
    [[nodiscard]] const HostPinnedBudgetTracker& tracker() const noexcept { return *tracker_; }

  private:
    std::shared_ptr<HostPinnedBudgetTracker> owned_tracker_;
    HostPinnedBudgetTracker* tracker_ = nullptr;
    std::optional<HostPinnedBlock> block_;
};

struct StagingPoolConfig {
    uint64_t pool_bytes = kDefaultStagingPoolBytes;
    uint32_t max_slots = kDefaultStagingMaxSlots;
    uint8_t pool_id = 0U;
    uint64_t max_pool_bytes = 0ULL;
};

struct StagingLeaseView {
    void* data = nullptr;
    uint64_t capacity_bytes = 0ULL;
    uint64_t requested_bytes = 0ULL;
};

class StagingLeasePool {
  public:
    StagingLeasePool(StagingPoolConfig cfg, std::unique_ptr<StagingBacking> backing,
                     StagingBackingFactory backing_factory = {});
    ~StagingLeasePool() noexcept;

    StagingLeasePool(const StagingLeasePool&) = delete;
    StagingLeasePool& operator=(const StagingLeasePool&) = delete;
    StagingLeasePool(StagingLeasePool&&) = delete;
    StagingLeasePool& operator=(StagingLeasePool&&) = delete;

    [[nodiscard]] warp_status_t init_status() const noexcept { return init_status_; }
    [[nodiscard]] bool valid() const noexcept { return init_status_ == WARP_OK; }

    [[nodiscard]] warp_status_t ensure_capacity_bytes(uint64_t required_bytes) noexcept;
    [[nodiscard]] warp_status_t acquire(uint64_t size_bytes, warp_staging_lease_t& out_lease);
    [[nodiscard]] warp_status_t release_from_host(uint64_t handle);
    [[nodiscard]] warp_status_t mark_submitted(uint64_t handle,
                                               StagingLeaseView* out_view = nullptr);
    [[nodiscard]] warp_status_t revert_submitted(uint64_t handle);
    [[nodiscard]] warp_status_t release_from_engine(uint64_t handle);

    [[nodiscard]] std::optional<StagingLeaseView> lookup_leased(uint64_t handle) const;
    [[nodiscard]] std::optional<StagingLeaseView> lookup_in_flight(uint64_t handle) const;

    [[nodiscard]] uint64_t live_leases() const noexcept {
        return live_leases_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t used_bytes() const noexcept {
        return used_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t capacity_bytes() const noexcept {
        return total_pool_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t max_capacity_bytes() const noexcept { return max_pool_bytes_; }
    [[nodiscard]] uint64_t peak_used_bytes() const noexcept {
        return peak_used_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] size_t slab_count() const noexcept {
        return slab_count_.load(std::memory_order_acquire);
    }

  private:
    enum class SlotState : uint8_t {
        Free = 0,
        HostLeased = 1,
        InFlightEngine = 2,
    };

    struct FreeExtent {
        uint64_t offset = 0ULL;
        uint64_t size = 0ULL;
    };

    struct Slab {
        std::unique_ptr<StagingBacking> backing;
        std::byte* base = nullptr;
        uint64_t bytes = 0ULL;
        std::vector<FreeExtent> free_extents;
    };

    struct Slot {
        uint32_t generation = 0U;
        uint32_t slab_index = 0U;
        SlotState state = SlotState::Free;
        uint64_t offset = 0ULL;
        uint64_t aligned_bytes = 0ULL;
        uint64_t requested_bytes = 0ULL;
    };

    [[nodiscard]] static warp_status_t allocate_slab(uint64_t request_bytes,
                                                     std::unique_ptr<StagingBacking> backing,
                                                     Slab& out_slab) noexcept;
    [[nodiscard]] warp_status_t release_impl(uint64_t handle, SlotState required_state);
    [[nodiscard]] std::optional<StagingLeaseView> lookup_impl(uint64_t handle,
                                                              SlotState required_state) const;
    static void return_extent_locked(std::vector<FreeExtent>& free_extents, uint64_t offset,
                                     uint64_t size);

    StagingPoolConfig cfg_;
    StagingBackingFactory backing_factory_;
    uint64_t max_pool_bytes_ = 0ULL;
    warp_status_t init_status_ = WARP_ERR_INTERNAL;

    mutable std::mutex mu_;
    std::vector<Slab> slabs_;
    std::vector<Slot> slots_;
    std::vector<uint32_t> free_slots_;

    std::atomic<uint64_t> total_pool_bytes_{0ULL};
    std::atomic<size_t> slab_count_{0U};
    std::atomic<uint64_t> live_leases_{0ULL};
    std::atomic<uint64_t> used_bytes_{0ULL};
    std::atomic<uint64_t> peak_used_bytes_{0ULL};
};

} // namespace warp::core
