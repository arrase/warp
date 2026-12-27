#pragma once

#include "warp/result.hpp"
#include "warp/vmm_reservoir.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp {

struct VirtualArenaConfig {
    uint64_t virtual_bytes = 0ULL; // Must be > 0 and multiple of 2 MiB (excludes trailing guards)
    size_t trailing_guard_pages = 1U;
    std::vector<size_t> internal_guard_pages;
};

namespace detail {

// Non-copyable, movable std::atomic<T> value wrapper so enclosing state structs remain
// Rule-of-Zero while exposing lock-free acquire/release reads across concurrent pipelines.
template <typename T> class MovableAtomic {
  public:
    constexpr MovableAtomic() noexcept = default;
    constexpr explicit MovableAtomic(T initial) noexcept : value_(initial) {}
    ~MovableAtomic() noexcept = default;

    MovableAtomic(const MovableAtomic&) = delete;
    MovableAtomic& operator=(const MovableAtomic&) = delete;

    MovableAtomic(MovableAtomic&& other) noexcept
        : value_(other.value_.exchange(T{}, std::memory_order_acq_rel)) {}

    MovableAtomic& operator=(MovableAtomic&& other) noexcept {
        if (this != &other) {
            value_.store(other.value_.exchange(T{}, std::memory_order_acq_rel),
                         std::memory_order_release);
        }
        return *this;
    }

    [[nodiscard]] T load(std::memory_order order = std::memory_order_acquire) const noexcept {
        return value_.load(order);
    }

    void store(T v, std::memory_order order = std::memory_order_release) noexcept {
        value_.store(v, order);
    }

  private:
    std::atomic<T> value_{};
};

struct VmmPageSet {
    std::span<const size_t> indices;
    size_t start_page = 0U;
    size_t count = 0U;

    [[nodiscard]] size_t size() const noexcept { return indices.empty() ? count : indices.size(); }
    [[nodiscard]] size_t operator[](size_t pos) const noexcept {
        return indices.empty() ? (start_page + pos) : indices[pos];
    }
};

// Per-slot VMM state machine backing VirtualArena (Rule-of-Zero value member).
class VmmSlotTable {
  public:
    void prepare(size_t usable_pages, size_t total_pages, std::span<const size_t> internal_guards);
    void activate(VmmDevicePtr base_va) noexcept { base_va_ = base_va; }

    [[nodiscard]] warp_status_t apply_map_locked(PhysicalPageReservoir& reservoir,
                                                 const VmmPageSet& pages,
                                                 std::span<const VmmPhysHandle> acquired) noexcept;
    [[nodiscard]] warp_status_t unmap_locked(PhysicalPageReservoir& reservoir,
                                             const VmmPageSet& pages) noexcept;
    [[nodiscard]] warp_status_t replace_locked(PhysicalPageReservoir& reservoir, size_t page_idx,
                                               VmmPhysHandle handle_b) noexcept;
    void unmap_all_locked(const VmmDriverOps& ops) noexcept;
    void release_all_handles(PhysicalPageReservoir& reservoir) noexcept;

    [[nodiscard]] bool valid() const noexcept { return base_va_ != 0ULL; }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept { return base_va_; }
    [[nodiscard]] size_t total_pages() const noexcept { return slots_.size(); }
    [[nodiscard]] size_t usable_pages() const noexcept { return usable_pages_; }
    [[nodiscard]] size_t mapped_pages() const noexcept { return mapped_pages_; }
    [[nodiscard]] bool is_poisoned() const noexcept {
        return poisoned_.load(std::memory_order_acquire);
    }
    [[nodiscard]] warp_status_t poison_status() const noexcept {
        return poison_status_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool is_guard_page(size_t page_idx) const noexcept;
    [[nodiscard]] bool is_page_mapped(size_t page_idx) const noexcept;
    [[nodiscard]] VmmPhysHandle page_handle(size_t page_idx) const noexcept;
    [[nodiscard]] VmmDevicePtr page_va(size_t page_idx) const noexcept;

  private:
    enum class SlotState : uint8_t {
        Unmapped = 0U,
        MappedNoAccess = 1U,
        ZeroPageRead = 2U,
        PhysicalRw = 3U,
    };

    struct Slot {
        VmmPhysHandle handle = 0ULL;
        SlotState state = SlotState::Unmapped;
        bool is_guard = false;
    };

    void mark_poisoned(warp_status_t err) noexcept;
    [[nodiscard]] warp_status_t rollback_slot_to_zero_locked(const PhysicalPageReservoir& reservoir,
                                                             size_t page_idx,
                                                             warp_status_t original_err) noexcept;
    [[nodiscard]] warp_status_t transition_slot_locked(const PhysicalPageReservoir& reservoir,
                                                       size_t page_idx, VmmPhysHandle target_phys,
                                                       VmmPhysHandle& out_prev_phys,
                                                       warp_status_t poison_err = WARP_OK) noexcept;
    void rollback_mapped_prefix_locked(PhysicalPageReservoir& reservoir, const VmmPageSet& pages,
                                       size_t mapped_count, warp_status_t original_err) noexcept;

    VmmDevicePtr base_va_ = 0ULL;
    size_t usable_pages_ = 0U;
    size_t mapped_pages_ = 0U;
    MovableAtomic<bool> poisoned_{false};
    MovableAtomic<warp_status_t> poison_status_{WARP_OK};
    std::vector<Slot> slots_;
};

} // namespace detail

// Level 2 substrate: 2 MiB-aligned VA reservation with PROT_READ Zero-Page guards and safe
// Quiesce -> Unmap -> Map -> SetAccess page transitions with rollback and terminal poisoned state.
class VirtualArena {
  public:
    VirtualArena() noexcept = default;
    ~VirtualArena() noexcept;

    VirtualArena(const VirtualArena&) = delete;
    VirtualArena& operator=(const VirtualArena&) = delete;
    VirtualArena(VirtualArena&& other) noexcept;
    VirtualArena& operator=(VirtualArena&& other) noexcept;

    [[nodiscard]] static VmmOutcome<VirtualArena> create(PhysicalPageReservoir& reservoir,
                                                         StreamQuiescer& quiescer,
                                                         const VirtualArenaConfig& config);

    [[nodiscard]] warp_status_t map_page(size_t page_idx);
    [[nodiscard]] warp_status_t map_pages(std::span<const size_t> page_indices);
    [[nodiscard]] warp_status_t map_range(size_t start_page, size_t page_count);

    [[nodiscard]] warp_status_t unmap_page(size_t page_idx);
    [[nodiscard]] warp_status_t unmap_pages(std::span<const size_t> page_indices);
    [[nodiscard]] warp_status_t unmap_range(size_t start_page, size_t page_count);

    // Acquires handle B before releasing handle A (defeats LIFO reuse) and transitions RW_A -> RW_B.
    [[nodiscard]] warp_status_t replace_page(size_t page_idx);

    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return slots_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept { return slots_.base_va(); }
    [[nodiscard]] size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    [[nodiscard]] size_t usable_bytes() const noexcept {
        return slots_.usable_pages() * kVmmPageBytes;
    }
    [[nodiscard]] size_t total_pages() const noexcept { return slots_.total_pages(); }
    [[nodiscard]] size_t usable_pages() const noexcept { return slots_.usable_pages(); }
    [[nodiscard]] size_t trailing_guard_pages() const noexcept { return trailing_guard_pages_; }
    [[nodiscard]] size_t mapped_pages() const noexcept { return slots_.mapped_pages(); }
    [[nodiscard]] bool is_poisoned() const noexcept { return slots_.is_poisoned(); }
    [[nodiscard]] warp_status_t poison_status() const noexcept { return slots_.poison_status(); }
    [[nodiscard]] const PhysicalPageReservoir* reservoir() const noexcept { return reservoir_; }

    [[nodiscard]] bool is_guard_page(size_t page_idx) const noexcept;
    [[nodiscard]] bool is_page_mapped(size_t page_idx) const noexcept;
    [[nodiscard]] VmmPhysHandle page_handle(size_t page_idx) const noexcept;
    [[nodiscard]] VmmDevicePtr page_va(size_t page_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> checked_page_va(size_t page_idx) const noexcept;

  private:
    PhysicalPageReservoir* reservoir_ = nullptr;
    StreamQuiescer* quiescer_ = nullptr;
    size_t reserved_bytes_ = 0U;
    size_t trailing_guard_pages_ = 0U;
    detail::VmmSlotTable slots_;
};

struct KvArenaConfig {
    uint64_t va_capacity_bytes = 0ULL;           // Must be > 0 and multiple of 2 MiB
    uint32_t sub_block_bytes = kKvSubBlock64KiB; // 16 KiB, 32 KiB, or 64 KiB
    std::optional<size_t> max_pages = std::nullopt;
};

// Level 2 VA_KV arena & anti-pinning per-page slab allocator (Prefix Cache ref_count-ready).
class KvArena {
  public:
    [[nodiscard]] static VmmOutcome<KvArena>
    create(PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer, const KvArenaConfig& config);

    // Hot-path O(1) allocation / reference counting (release_block never unmaps or quiesces).
    [[nodiscard]] VmmOutcome<uint32_t> acquire_block();
    [[nodiscard]] warp_status_t retain_block(uint32_t block_id) noexcept;
    [[nodiscard]] warp_status_t release_block(uint32_t block_id) noexcept;

    // Slow-path O(k) tail-first batched reclamation of live_blocks == 0 pages under one quiesce.
    [[nodiscard]] VmmOutcome<size_t>
    reclaim_empty_pages(size_t max_pages_to_reclaim = std::numeric_limits<size_t>::max());

    // Fixed-VA block-table H2D upload helper for CUDA Graphs (validates live IDs + guard sentinel).
    [[nodiscard]] warp_status_t
    upload_block_table_async(VmmDevicePtr fixed_dst_va, size_t dst_capacity_entries,
                             std::span<const uint32_t> block_ids,
                             VmmStreamHandle stream = nullptr) const noexcept;

    [[nodiscard]] warp_status_t replace_mapped_page(size_t page_idx);
    void set_max_pages(size_t max_pages) noexcept;
    [[nodiscard]] warp_status_t shrink_to_max_pages(size_t new_max_pages);
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return arena_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept { return arena_.base_va(); }
    [[nodiscard]] uint64_t va_capacity_bytes() const noexcept { return arena_.usable_bytes(); }
    [[nodiscard]] uint32_t sub_block_bytes() const noexcept { return state_.sub_block_bytes; }
    [[nodiscard]] uint32_t blocks_per_page() const noexcept { return state_.blocks_per_page; }
    [[nodiscard]] size_t total_virtual_pages() const noexcept { return state_.pages.size(); }
    [[nodiscard]] uint32_t total_blocks() const noexcept { return state_.total_blocks; }
    [[nodiscard]] uint32_t guard_block_id() const noexcept { return state_.total_blocks; }
    [[nodiscard]] VmmDevicePtr guard_page_va() const noexcept {
        return arena_.page_va(state_.pages.size());
    }
    [[nodiscard]] size_t max_pages() const noexcept { return state_.max_pages; }
    [[nodiscard]] size_t mapped_pages() const noexcept { return arena_.mapped_pages(); }
    [[nodiscard]] size_t live_blocks() const noexcept { return state_.live_blocks; }
    [[nodiscard]] size_t capacity_blocks() const noexcept {
        return std::min(state_.max_pages, state_.pages.size()) *
               static_cast<size_t>(state_.blocks_per_page);
    }
    [[nodiscard]] size_t free_blocks() const noexcept {
        const size_t cap = capacity_blocks();
        return cap > state_.live_blocks ? (cap - state_.live_blocks) : 0U;
    }

    [[nodiscard]] uint32_t ref_count(uint32_t block_id) const noexcept;
    [[nodiscard]] uint16_t page_live_blocks(size_t page_idx) const noexcept;
    [[nodiscard]] std::array<uint64_t, 2> page_occupancy_mask(size_t page_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> block_va(uint32_t block_id) const noexcept;
    [[nodiscard]] const VirtualArena& virtual_arena() const noexcept { return arena_; }

  private:
    struct PageMeta {
        std::array<uint64_t, 2> occupied_mask{0ULL, 0ULL};
        uint16_t live_blocks = 0U;
        bool mapped = false;
    };

    struct TwoLevelBitset {
        std::vector<uint64_t> words;
        std::vector<uint64_t> summary;

        void init(size_t num_bits, bool initial_value);
        void set(size_t idx) noexcept;
        void clear(size_t idx) noexcept;
        [[nodiscard]] std::optional<size_t> find_first_set() const noexcept;
        [[nodiscard]] std::optional<size_t> find_last_set_below(size_t limit) const noexcept;
        void clear_all() noexcept;
    };

    // Pure bookkeeping data so both State and KvArena follow the Rule of Zero.
    struct State {
        PhysicalPageReservoir* reservoir = nullptr;
        uint32_t sub_block_bytes = 0U;
        uint32_t blocks_per_page = 0U;
        uint32_t blocks_per_page_shift = 0U;
        uint32_t total_blocks = 0U;
        std::array<uint64_t, 2> valid_slot_mask{0ULL, 0ULL};
        size_t max_pages = 0U;
        size_t live_blocks = 0U;
        std::vector<PageMeta> pages;
        std::vector<uint32_t> ref_counts;
        TwoLevelBitset mapped_with_free;
        TwoLevelBitset unmapped_pages;
        TwoLevelBitset empty_mapped_pages;
    };

    [[nodiscard]] uint32_t allocate_from_page_unchecked(size_t page_idx) noexcept;

    State state_;
    VirtualArena arena_;
};

using KvPageTable = KvArena;

inline constexpr uint64_t kDefaultPersistentScratchBytes = 8ULL * 1024ULL * 1024ULL;

struct ScratchArenaConfig {
    uint64_t slab_bytes = kVaScratchBytes;
    uint64_t encoder_region_bytes = kVmmDefaultEncoderRegionBytes;
    std::optional<uint64_t> persistent_bytes = std::nullopt;
};

struct ScratchSlice {
    VmmDevicePtr va = 0ULL;
    uint64_t offset_bytes = 0ULL;
    uint64_t size_bytes = 0ULL;

    [[nodiscard]] bool valid() const noexcept { return va != 0ULL && size_bytes > 0ULL; }
    [[nodiscard]] bool overlaps(const ScratchSlice& other) const noexcept;
    [[nodiscard]] VmmOutcome<ScratchSlice> subslice(uint64_t rel_offset,
                                                    uint64_t bytes) const noexcept;
};

struct ScratchMark {
    uint64_t offset_bytes = 0ULL;
    uint64_t token = 0ULL;
};

// Level 2 VA_Scratch arena:
// [224 MiB Always-Resident RW Slab] | [2 MiB Internal Guard RO] |
// [EncoderRegion VA (default 2 GiB, 0 B physical at rest)] | [2 MiB Trailing Guard RO]
class ScratchArena {
  public:
    using EncoderBorrowReclaimFn = std::function<warp_status_t(size_t needed_pages)>;
    using EncoderBorrowReleaseFn = std::function<void(size_t released_pages)>;

    ScratchArena() noexcept = default;
    ~ScratchArena() noexcept = default;

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;
    ScratchArena(ScratchArena&& other) noexcept;
    ScratchArena& operator=(ScratchArena&& other) noexcept;

    [[nodiscard]] static VmmOutcome<ScratchArena> create(PhysicalPageReservoir& reservoir,
                                                         StreamQuiescer& quiescer,
                                                         const ScratchArenaConfig& config = {});

    void set_encoder_borrow_reclaim_callback(EncoderBorrowReclaimFn cb) noexcept;
    void set_encoder_borrow_release_callback(EncoderBorrowReleaseFn cb) noexcept;

    [[nodiscard]] VmmOutcome<ScratchSlice> alloc(uint64_t bytes, uint64_t align = 256ULL);
    [[nodiscard]] ScratchMark mark();
    [[nodiscard]] warp_status_t reset(ScratchMark mark) noexcept;
    void reset_all() noexcept;

    [[nodiscard]] Result<uint64_t> alloc_persistent(size_t bytes, size_t align = 256U);
    void free_persistent(uint64_t va) noexcept;

    [[nodiscard]] VmmOutcome<size_t> map_encoder_auto(size_t page_count);
    [[nodiscard]] warp_status_t map_encoder_range(size_t rel_start_page, size_t page_count);
    [[nodiscard]] warp_status_t unmap_encoder_range(size_t rel_start_page, size_t page_count);
    [[nodiscard]] warp_status_t replace_slab_page(size_t slab_page_idx);
    void reset_arena() noexcept;

    [[nodiscard]] bool valid() const noexcept { return arena_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr slab_base_va() const noexcept { return arena_.base_va(); }
    [[nodiscard]] uint64_t slab_bytes() const noexcept { return state_.slab_pages * kVmmPageBytes; }
    [[nodiscard]] size_t slab_pages() const noexcept { return state_.slab_pages; }
    [[nodiscard]] VmmDevicePtr persistent_base_va() const noexcept { return slab_base_va(); }
    [[nodiscard]] uint64_t persistent_bytes() const noexcept { return state_.persistent_bytes; }
    [[nodiscard]] uint64_t persistent_used_bytes() const noexcept {
        return state_.persistent_used_bytes;
    }
    [[nodiscard]] uint64_t persistent_free_bytes() const noexcept {
        return state_.persistent_bytes - state_.persistent_used_bytes;
    }
    [[nodiscard]] VmmDevicePtr transient_base_va() const noexcept {
        return slab_base_va() + state_.persistent_bytes;
    }
    [[nodiscard]] uint64_t transient_bytes() const noexcept {
        return slab_bytes() - state_.persistent_bytes;
    }
    [[nodiscard]] uint64_t used_bytes() const noexcept { return state_.cursor; }
    [[nodiscard]] uint64_t remaining_bytes() const noexcept {
        return transient_bytes() - state_.cursor;
    }
    [[nodiscard]] uint64_t peak_used_bytes() const noexcept { return state_.peak_used_bytes; }

    [[nodiscard]] VmmDevicePtr internal_guard_va() const noexcept {
        return arena_.page_va(state_.slab_pages);
    }
    [[nodiscard]] VmmDevicePtr encoder_base_va() const noexcept {
        return arena_.page_va(state_.encoder_start_page);
    }
    [[nodiscard]] uint64_t encoder_region_bytes() const noexcept {
        return state_.encoder_pages * kVmmPageBytes;
    }
    [[nodiscard]] size_t encoder_total_pages() const noexcept { return state_.encoder_pages; }
    [[nodiscard]] size_t encoder_mapped_pages() const noexcept;
    [[nodiscard]] VmmDevicePtr trailing_guard_va() const noexcept {
        return arena_.page_va(state_.encoder_start_page + state_.encoder_pages);
    }
    [[nodiscard]] const VirtualArena& virtual_arena() const noexcept { return arena_; }

  private:
    struct PersistentBlock {
        uint64_t offset = 0ULL;
        uint64_t size = 0ULL;
    };

    // Pure bookkeeping data so State follows the Rule of Zero while ScratchArena guards
    // EncoderRegion page-range reservations and VirtualArena transitions with encoder_mu_.
    struct State {
        size_t slab_pages = 0U;
        size_t encoder_start_page = 0U;
        size_t encoder_pages = 0U;
        size_t encoder_mapped_pages = 0U;
        uint64_t persistent_bytes = 0ULL;
        uint64_t persistent_used_bytes = 0ULL;
        uint64_t cursor = 0ULL;
        uint64_t peak_used_bytes = 0ULL;
        uint64_t next_mark_token = 1ULL;
        detail::MovableAtomic<warp_status_t> slab_fault_status{WARP_OK};
        std::vector<ScratchMark> active_marks;
        std::vector<PersistentBlock> persistent_free;
        std::vector<PersistentBlock> persistent_allocs;
        std::vector<uint8_t> encoder_page_in_use;
        EncoderBorrowReclaimFn encoder_borrow_reclaim_cb;
        EncoderBorrowReleaseFn encoder_borrow_release_cb;
    };

    [[nodiscard]] warp_status_t
    map_reserved_encoder_range_locked(std::unique_lock<std::mutex>& lock, size_t rel_start_page,
                                      size_t page_count);

    // Lock order: encoder_borrow_mu_ (outer, serializes borrow/reclaim/release transactions
    // across callbacks) -> encoder_mu_ (inner, guards EncoderRegion state and arena transitions).
    mutable std::mutex encoder_borrow_mu_;
    mutable std::mutex encoder_mu_;
    State state_;
    VirtualArena arena_;
};

// Move-only RAII handle for a persistent slice allocation inside ScratchArena.
class ScopedPersistentScratch {
  public:
    ScopedPersistentScratch() noexcept = default;
    ~ScopedPersistentScratch() noexcept;

    ScopedPersistentScratch(const ScopedPersistentScratch&) = delete;
    ScopedPersistentScratch& operator=(const ScopedPersistentScratch&) = delete;
    ScopedPersistentScratch(ScopedPersistentScratch&& other) noexcept;
    ScopedPersistentScratch& operator=(ScopedPersistentScratch&& other) noexcept;

    [[nodiscard]] static Result<ScopedPersistentScratch> allocate(ScratchArena& arena, size_t bytes,
                                                                  size_t align = 256U);

    void reset() noexcept;

    [[nodiscard]] uint64_t va() const noexcept { return va_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] bool valid() const noexcept { return va_ != 0ULL; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

  private:
    ScopedPersistentScratch(ScratchArena* arena, uint64_t va, size_t size_bytes) noexcept;

    ScratchArena* arena_ = nullptr;
    uint64_t va_ = 0ULL;
    size_t size_bytes_ = 0U;
};

using ScratchPersistentHandle = ScopedPersistentScratch;

// Move-only RAII borrow of transient 2 MiB VMM pages from ScratchArena's EncoderRegion.
class ScopedEncoderBorrow {
  public:
    ScopedEncoderBorrow() noexcept = default;
    ~ScopedEncoderBorrow() noexcept;

    ScopedEncoderBorrow(const ScopedEncoderBorrow&) = delete;
    ScopedEncoderBorrow& operator=(const ScopedEncoderBorrow&) = delete;
    ScopedEncoderBorrow(ScopedEncoderBorrow&& other) noexcept;
    ScopedEncoderBorrow& operator=(ScopedEncoderBorrow&& other) noexcept;

    [[nodiscard]] static VmmOutcome<ScopedEncoderBorrow>
    acquire(ScratchArena& arena, size_t rel_start_page, size_t page_count);
    [[nodiscard]] static VmmOutcome<ScopedEncoderBorrow> acquire_auto(ScratchArena& arena,
                                                                      size_t page_count);

    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return arena_ != nullptr && page_count_ > 0U; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept;
    [[nodiscard]] size_t rel_start_page() const noexcept { return rel_start_page_; }
    [[nodiscard]] size_t page_count() const noexcept { return page_count_; }
    [[nodiscard]] uint64_t size_bytes() const noexcept {
        return static_cast<uint64_t>(page_count_) * kVmmPageBytes;
    }

  private:
    ScopedEncoderBorrow(ScratchArena* arena, size_t rel_start_page, size_t page_count) noexcept;

    ScratchArena* arena_ = nullptr;
    size_t rel_start_page_ = 0U;
    size_t page_count_ = 0U;
};

} // namespace warp
