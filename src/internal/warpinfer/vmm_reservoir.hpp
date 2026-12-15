#pragma once

#include "warpinfer/vmm_types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace warpinfer {

// Non-reentrant provider returning live pinned/512 GPU MMU table overhead in bytes.
using PinnedMmuBytesProvider = std::function<uint64_t()>;

struct PhysicalPageReservoirConfig {
    uint64_t max_pages = 0ULL; // Total cap including the 1 dedicated 2 MiB Zero-Page (must be >= 1)
    uint64_t desktop_reserve_bytes = 0ULL;
    PinnedMmuBytesProvider pinned_mmu_vram_bytes_provider;
    VmmStreamHandle init_stream = nullptr;
};

[[nodiscard]] PhysicalPageReservoirConfig
make_reservoir_config(const TierBudget& budget, uint64_t desktop_reserve_bytes,
                      PinnedMmuBytesProvider pinned_mmu_provider = {},
                      VmmStreamHandle init_stream = nullptr);

// Level 1: Strictly individual 2 MiB physical page pool with TLB-warm LIFO and shared Zero-Page.
class PhysicalPageReservoir {
    struct PrivateTag {};

  public:
    PhysicalPageReservoir(PrivateTag, const VmmDriverOps& ops, PhysicalPageReservoirConfig config,
                          size_t min_granularity_bytes, VmmPhysHandle zero_page_handle) noexcept;

    [[nodiscard]] static VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>
    create(const VmmDriverOps& ops, PhysicalPageReservoirConfig config);

    ~PhysicalPageReservoir() noexcept;

    PhysicalPageReservoir(const PhysicalPageReservoir&) = delete;
    PhysicalPageReservoir& operator=(const PhysicalPageReservoir&) = delete;
    PhysicalPageReservoir(PhysicalPageReservoir&&) = delete;
    PhysicalPageReservoir& operator=(PhysicalPageReservoir&&) = delete;

    [[nodiscard]] VmmOutcome<VmmPhysHandle> acquire_page();
    [[nodiscard]] wi_status_t release_page(VmmPhysHandle handle) noexcept;
    [[nodiscard]] wi_status_t reserve_pages(size_t target_created_pages);
    void set_max_pages(uint64_t max_pages) noexcept;
    [[nodiscard]] wi_status_t trim_free_pool(size_t max_free_pages = 0U) noexcept;

    [[nodiscard]] const VmmDriverOps& ops() const noexcept { return ops_; }
    [[nodiscard]] size_t min_granularity_bytes() const noexcept { return min_granularity_bytes_; }
    [[nodiscard]] VmmPhysHandle zero_page_handle() const noexcept { return zero_page_handle_; }
    [[nodiscard]] uint64_t zero_page_bytes() const noexcept {
        return zero_page_handle_ != 0ULL ? kVmmPageBytes : 0ULL;
    }

    [[nodiscard]] uint64_t max_pages() const noexcept;
    [[nodiscard]] size_t created_pages() const noexcept;
    [[nodiscard]] size_t free_pool_pages() const noexcept;
    [[nodiscard]] size_t in_use_pages() const noexcept;

  private:
    // Flat open-addressed hash set (0 = empty, backward-shift erase -> 0 tombstones, 0 allocs on
    // warm LIFO acquire/release once pre-reserved).
    class HandleSet {
      public:
        void reserve(size_t min_elements);
        bool insert_reserved(VmmPhysHandle handle) noexcept;
        bool erase(VmmPhysHandle handle) noexcept;
        [[nodiscard]] bool contains(VmmPhysHandle handle) const noexcept;
        [[nodiscard]] size_t size() const noexcept { return count_; }

      private:
        [[nodiscard]] static size_t hash_slot(VmmPhysHandle handle, size_t mask) noexcept;
        void rehash(size_t new_capacity);

        std::vector<VmmPhysHandle> slots_;
        size_t count_ = 0U;
    };

    [[nodiscard]] wi_status_t check_live_headroom_locked() const;
    [[nodiscard]] VmmOutcome<VmmPhysHandle> create_physical_page_locked() const;

    VmmDriverOps ops_{};
    uint64_t desktop_reserve_bytes_ = 0ULL;
    PinnedMmuBytesProvider pinned_mmu_provider_;
    size_t min_granularity_bytes_ = 0U;
    VmmPhysHandle zero_page_handle_ = 0ULL;

    mutable std::mutex mu_;
    uint64_t max_pages_ = 0ULL;
    size_t created_pages_ = 0U;
    std::vector<VmmPhysHandle> free_pool_;
    HandleSet in_use_handles_;
};

} // namespace warpinfer
