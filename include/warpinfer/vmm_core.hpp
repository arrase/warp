#pragma once

#include "warpinfer.h"
#include "warpinfer/host_memory.hpp"
#include "warpinfer/prober_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace warpinfer {

inline constexpr uint64_t kVmmPageBytes = kHugePageAlign2M;
inline constexpr uint32_t kVmmPageShift = 21U;
inline constexpr uint64_t kVmmDefaultEncoderRegionBytes = 2ULL * kGiB;
inline constexpr uint64_t kEstimatedBytesPerGraph = 22ULL * kMiB;

inline constexpr uint32_t kKvSubBlock16KiB = 16U * 1024U;
inline constexpr uint32_t kKvSubBlock32KiB = 32U * 1024U;
inline constexpr uint32_t kKvSubBlock64KiB = 64U * 1024U;

using VmmDevicePtr = uint64_t;
using VmmPhysHandle = uint64_t;

// Opaque handle tags (zero CUDA headers in core, avoids raw void* in public C++ interfaces).
struct VmmStream;
struct VmmDriverContext;
using VmmStreamHandle = VmmStream*;

enum class VmmAccessProt : uint8_t {
    None = 0U,
    Read = 1U,
    ReadWrite = 3U,
};

template <typename T> struct VmmOutcome {
    std::optional<T> value;
    wi_status_t status = WI_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return status == WI_OK && value.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    static VmmOutcome<T> success(T val) { return VmmOutcome<T>{std::move(val), WI_OK, {}}; }

    static VmmOutcome<T> failure(wi_status_t st, std::string msg = {}) {
        return VmmOutcome<T>{std::nullopt, st, std::move(msg)};
    }
};

// Overflow-checked arithmetic and granularity helpers.
[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept;
[[nodiscard]] bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept;
[[nodiscard]] bool is_valid_vmm_granularity(size_t granularity_bytes) noexcept;
[[nodiscard]] VmmOutcome<uint64_t> round_up_vmm_size(uint64_t requested_bytes,
                                                     uint64_t granularity_bytes) noexcept;
[[nodiscard]] uint64_t default_reservoir_max_pages(const TierBudget& budget) noexcept;

// Flat, injectable VMM Driver API function-pointer table (zero CUDA headers in core).
struct VmmDriverOps {
    VmmDriverContext* ctx = nullptr;
    int device_index = 0;

    wi_status_t (*query_vmm_support)(VmmDriverContext* ctx, int device,
                                     bool* out_supported) noexcept = nullptr;
    wi_status_t (*get_allocation_granularity)(VmmDriverContext* ctx, int device,
                                              size_t* out_granularity) noexcept = nullptr;
    wi_status_t (*mem_get_info)(VmmDriverContext* ctx, int device, uint64_t* out_free_bytes,
                                uint64_t* out_total_bytes) noexcept = nullptr;
    wi_status_t (*mem_create)(VmmDriverContext* ctx, int device, size_t bytes,
                              VmmPhysHandle* out_handle) noexcept = nullptr;
    wi_status_t (*mem_release)(VmmDriverContext* ctx, VmmPhysHandle handle) noexcept = nullptr;
    wi_status_t (*mem_address_reserve)(VmmDriverContext* ctx, size_t bytes, size_t alignment,
                                       VmmDevicePtr* out_va) noexcept = nullptr;
    wi_status_t (*mem_address_free)(VmmDriverContext* ctx, VmmDevicePtr va,
                                    size_t bytes) noexcept = nullptr;
    wi_status_t (*mem_map)(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes, size_t offset,
                           VmmPhysHandle handle) noexcept = nullptr;
    wi_status_t (*mem_unmap)(VmmDriverContext* ctx, VmmDevicePtr va,
                             size_t bytes) noexcept = nullptr;
    wi_status_t (*mem_set_access)(VmmDriverContext* ctx, int device, VmmDevicePtr va, size_t bytes,
                                  VmmAccessProt prot) noexcept = nullptr;
    wi_status_t (*mem_get_access)(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                  VmmAccessProt* out_prot) noexcept = nullptr;
    wi_status_t (*mem_memset_async)(VmmDriverContext* ctx, VmmDevicePtr va, int value, size_t bytes,
                                    VmmStreamHandle stream) noexcept = nullptr;
    wi_status_t (*mem_memcpy_h2d_async)(VmmDriverContext* ctx, VmmDevicePtr dst_va,
                                        const std::byte* src_host, size_t bytes,
                                        VmmStreamHandle stream) noexcept = nullptr;
    wi_status_t (*stream_synchronize)(VmmDriverContext* ctx,
                                      VmmStreamHandle stream) noexcept = nullptr;

    [[nodiscard]] bool valid() const noexcept;
};

// Upfront VRAM budget tracker for CUDA Graphs (protects headroom without calling cuMemCreate).
class CudaGraphsPoolBudget {
  public:
    explicit CudaGraphsPoolBudget(uint64_t capacity_bytes) noexcept;
    ~CudaGraphsPoolBudget() noexcept = default;

    CudaGraphsPoolBudget(const CudaGraphsPoolBudget&) = delete;
    CudaGraphsPoolBudget& operator=(const CudaGraphsPoolBudget&) = delete;
    CudaGraphsPoolBudget(CudaGraphsPoolBudget&&) = delete;
    CudaGraphsPoolBudget& operator=(CudaGraphsPoolBudget&&) = delete;

    [[nodiscard]] static CudaGraphsPoolBudget from_tier_budget(const TierBudget& budget) noexcept;

    [[nodiscard]] wi_status_t try_reserve(uint64_t bytes = kEstimatedBytesPerGraph) noexcept;
    [[nodiscard]] wi_status_t release(uint64_t bytes = kEstimatedBytesPerGraph) noexcept;

    [[nodiscard]] uint64_t capacity_bytes() const noexcept;
    [[nodiscard]] uint64_t reserved_bytes() const noexcept;
    [[nodiscard]] uint64_t available_bytes() const noexcept;
    [[nodiscard]] uint64_t peak_reserved_bytes() const noexcept;
    [[nodiscard]] uint64_t estimated_remaining_graphs() const noexcept;

  private:
    mutable std::mutex mu_;
    uint64_t capacity_bytes_ = 0ULL;
    uint64_t reserved_bytes_ = 0ULL;
    uint64_t peak_reserved_bytes_ = 0ULL;
};

// Multi-stream / Green-Context-ready execution gate and synchronizer (never cudaDeviceSynchronize).
class StreamQuiescer {
  public:
    class ExecutionGuard {
      public:
        ExecutionGuard() noexcept = default;
        explicit ExecutionGuard(std::shared_mutex& mu) : lock_(mu) {}

        [[nodiscard]] bool owns_lock() const noexcept { return lock_.owns_lock(); }

      private:
        std::shared_lock<std::shared_mutex> lock_;
    };

    explicit StreamQuiescer(const VmmDriverOps& ops) noexcept;
    ~StreamQuiescer() noexcept = default;

    StreamQuiescer(const StreamQuiescer&) = delete;
    StreamQuiescer& operator=(const StreamQuiescer&) = delete;
    StreamQuiescer(StreamQuiescer&&) = delete;
    StreamQuiescer& operator=(StreamQuiescer&&) = delete;

    [[nodiscard]] wi_status_t register_stream(VmmStreamHandle stream);
    [[nodiscard]] wi_status_t unregister_stream(VmmStreamHandle stream) noexcept;
    [[nodiscard]] size_t registered_stream_count() const noexcept;

    [[nodiscard]] ExecutionGuard acquire_execution_guard() const;

    template <typename Fn> [[nodiscard]] wi_status_t quiesce_and_run(Fn&& fn) {
        const std::unique_lock gate_lock(gate_mu_);
        const std::scoped_lock stream_lock(streams_mu_);
        if (const wi_status_t st = sync_registered_streams_locked(); st != WI_OK) {
            return st;
        }
        return std::forward<Fn>(fn)();
    }

  private:
    [[nodiscard]] wi_status_t sync_registered_streams_locked() const noexcept;

    VmmDriverOps ops_{};
    mutable std::shared_mutex gate_mu_;
    mutable std::mutex streams_mu_;
    std::vector<VmmStreamHandle> streams_;
};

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

struct VirtualArenaConfig {
    uint64_t virtual_bytes = 0ULL; // Must be > 0 and multiple of 2 MiB (excludes trailing guards)
    size_t trailing_guard_pages = 1U;
    std::vector<size_t> internal_guard_pages;
};

namespace detail {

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

    [[nodiscard]] wi_status_t apply_map_locked(PhysicalPageReservoir& reservoir,
                                               const VmmPageSet& pages,
                                               std::span<const VmmPhysHandle> acquired) noexcept;
    [[nodiscard]] wi_status_t unmap_locked(PhysicalPageReservoir& reservoir,
                                           const VmmPageSet& pages) noexcept;
    [[nodiscard]] wi_status_t replace_locked(PhysicalPageReservoir& reservoir, size_t page_idx,
                                             VmmPhysHandle handle_b) noexcept;
    void unmap_all_locked(const VmmDriverOps& ops) noexcept;
    void release_all_handles(PhysicalPageReservoir& reservoir) noexcept;

    [[nodiscard]] bool valid() const noexcept { return base_va_ != 0ULL; }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept { return base_va_; }
    [[nodiscard]] size_t total_pages() const noexcept { return slots_.size(); }
    [[nodiscard]] size_t usable_pages() const noexcept { return usable_pages_; }
    [[nodiscard]] size_t mapped_pages() const noexcept { return mapped_pages_; }
    [[nodiscard]] bool is_poisoned() const noexcept { return poisoned_; }
    [[nodiscard]] wi_status_t poison_status() const noexcept { return poison_status_; }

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

    void mark_poisoned(wi_status_t err) noexcept;
    [[nodiscard]] wi_status_t rollback_slot_to_zero_locked(const PhysicalPageReservoir& reservoir,
                                                           size_t page_idx,
                                                           wi_status_t original_err) noexcept;
    [[nodiscard]] wi_status_t transition_slot_locked(const PhysicalPageReservoir& reservoir,
                                                     size_t page_idx, VmmPhysHandle target_phys,
                                                     VmmPhysHandle& out_prev_phys,
                                                     wi_status_t poison_err = WI_OK) noexcept;
    void rollback_mapped_prefix_locked(PhysicalPageReservoir& reservoir, const VmmPageSet& pages,
                                       size_t mapped_count, wi_status_t original_err) noexcept;

    VmmDevicePtr base_va_ = 0ULL;
    size_t usable_pages_ = 0U;
    size_t mapped_pages_ = 0U;
    bool poisoned_ = false;
    wi_status_t poison_status_ = WI_OK;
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

    [[nodiscard]] wi_status_t map_page(size_t page_idx);
    [[nodiscard]] wi_status_t map_pages(std::span<const size_t> page_indices);
    [[nodiscard]] wi_status_t map_range(size_t start_page, size_t page_count);

    [[nodiscard]] wi_status_t unmap_page(size_t page_idx);
    [[nodiscard]] wi_status_t unmap_pages(std::span<const size_t> page_indices);
    [[nodiscard]] wi_status_t unmap_range(size_t start_page, size_t page_count);

    // Acquires handle B before releasing handle A (defeats LIFO reuse) and transitions RW_A -> RW_B.
    [[nodiscard]] wi_status_t replace_page(size_t page_idx);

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
    [[nodiscard]] wi_status_t poison_status() const noexcept { return slots_.poison_status(); }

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
    KvArena() noexcept = default;
    ~KvArena() noexcept;

    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;
    KvArena(KvArena&& other) noexcept;
    KvArena& operator=(KvArena&& other) noexcept;

    [[nodiscard]] static VmmOutcome<KvArena>
    create(PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer, const KvArenaConfig& config);

    // Hot-path O(1) allocation / reference counting (release_block never unmaps or quiesces).
    [[nodiscard]] VmmOutcome<uint32_t> acquire_block();
    [[nodiscard]] wi_status_t retain_block(uint32_t block_id) noexcept;
    [[nodiscard]] wi_status_t release_block(uint32_t block_id) noexcept;

    // Slow-path O(k) tail-first batched reclamation of live_blocks == 0 pages under one quiesce.
    [[nodiscard]] VmmOutcome<size_t>
    reclaim_empty_pages(size_t max_pages_to_reclaim = std::numeric_limits<size_t>::max());

    // Fixed-VA block-table H2D upload helper for CUDA Graphs (validates live IDs + guard sentinel).
    [[nodiscard]] wi_status_t
    upload_block_table_async(VmmDevicePtr fixed_dst_va, size_t dst_capacity_entries,
                             std::span<const uint32_t> block_ids,
                             VmmStreamHandle stream = nullptr) const noexcept;

    [[nodiscard]] wi_status_t replace_mapped_page(size_t page_idx);
    void set_max_pages(size_t max_pages) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return arena_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr base_va() const noexcept { return arena_.base_va(); }
    [[nodiscard]] uint64_t va_capacity_bytes() const noexcept { return arena_.usable_bytes(); }
    [[nodiscard]] uint32_t sub_block_bytes() const noexcept { return sub_block_bytes_; }
    [[nodiscard]] uint32_t blocks_per_page() const noexcept { return blocks_per_page_; }
    [[nodiscard]] size_t total_virtual_pages() const noexcept { return pages_.size(); }
    [[nodiscard]] uint32_t total_blocks() const noexcept { return total_blocks_; }
    [[nodiscard]] uint32_t guard_block_id() const noexcept { return total_blocks_; }
    [[nodiscard]] VmmDevicePtr guard_page_va() const noexcept {
        return arena_.page_va(pages_.size());
    }
    [[nodiscard]] size_t max_pages() const noexcept { return max_pages_; }
    [[nodiscard]] size_t mapped_pages() const noexcept { return arena_.mapped_pages(); }
    [[nodiscard]] size_t live_blocks() const noexcept { return live_blocks_; }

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

    [[nodiscard]] uint32_t allocate_from_page_unchecked(size_t page_idx) noexcept;

    PhysicalPageReservoir* reservoir_ = nullptr;
    VirtualArena arena_;
    uint32_t sub_block_bytes_ = 0U;
    uint32_t blocks_per_page_ = 0U;
    uint32_t blocks_per_page_shift_ = 0U;
    uint32_t total_blocks_ = 0U;
    std::array<uint64_t, 2> valid_slot_mask_{0ULL, 0ULL};
    size_t max_pages_ = 0U;
    size_t live_blocks_ = 0U;
    std::vector<PageMeta> pages_;
    std::vector<uint32_t> ref_counts_;
    TwoLevelBitset mapped_with_free_;
    TwoLevelBitset unmapped_pages_;
    TwoLevelBitset empty_mapped_pages_;
};

using KvPageTable = KvArena;

struct ScratchArenaConfig {
    uint64_t slab_bytes = kVaScratchBytes;
    uint64_t encoder_region_bytes = kVmmDefaultEncoderRegionBytes;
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
    ScratchArena() noexcept = default;
    ~ScratchArena() noexcept;

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;
    ScratchArena(ScratchArena&& other) noexcept;
    ScratchArena& operator=(ScratchArena&& other) noexcept;

    [[nodiscard]] static VmmOutcome<ScratchArena> create(PhysicalPageReservoir& reservoir,
                                                         StreamQuiescer& quiescer,
                                                         const ScratchArenaConfig& config = {});

    [[nodiscard]] VmmOutcome<ScratchSlice> alloc(uint64_t bytes, uint64_t align = 256ULL);
    [[nodiscard]] ScratchMark mark();
    [[nodiscard]] wi_status_t reset(ScratchMark mark) noexcept;
    void reset_all() noexcept;

    [[nodiscard]] wi_status_t map_encoder_range(size_t rel_start_page, size_t page_count);
    [[nodiscard]] wi_status_t unmap_encoder_range(size_t rel_start_page, size_t page_count);
    [[nodiscard]] wi_status_t replace_slab_page(size_t slab_page_idx);
    void reset_arena() noexcept;

    [[nodiscard]] bool valid() const noexcept { return arena_.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] VmmDevicePtr slab_base_va() const noexcept { return arena_.base_va(); }
    [[nodiscard]] uint64_t slab_bytes() const noexcept { return slab_pages_ * kVmmPageBytes; }
    [[nodiscard]] size_t slab_pages() const noexcept { return slab_pages_; }
    [[nodiscard]] uint64_t used_bytes() const noexcept { return cursor_; }
    [[nodiscard]] uint64_t remaining_bytes() const noexcept { return slab_bytes() - cursor_; }
    [[nodiscard]] uint64_t peak_used_bytes() const noexcept { return peak_used_bytes_; }

    [[nodiscard]] VmmDevicePtr internal_guard_va() const noexcept {
        return arena_.page_va(slab_pages_);
    }
    [[nodiscard]] VmmDevicePtr encoder_base_va() const noexcept {
        return arena_.page_va(encoder_start_page_);
    }
    [[nodiscard]] uint64_t encoder_region_bytes() const noexcept {
        return encoder_pages_ * kVmmPageBytes;
    }
    [[nodiscard]] size_t encoder_total_pages() const noexcept { return encoder_pages_; }
    [[nodiscard]] size_t encoder_mapped_pages() const noexcept { return encoder_mapped_pages_; }
    [[nodiscard]] VmmDevicePtr trailing_guard_va() const noexcept {
        return arena_.page_va(encoder_start_page_ + encoder_pages_);
    }
    [[nodiscard]] const VirtualArena& virtual_arena() const noexcept { return arena_; }

  private:
    [[nodiscard]] wi_status_t check_slab_ready() const noexcept;

    VirtualArena arena_;
    size_t slab_pages_ = 0U;
    size_t encoder_start_page_ = 0U;
    size_t encoder_pages_ = 0U;
    size_t encoder_mapped_pages_ = 0U;
    uint64_t cursor_ = 0ULL;
    uint64_t peak_used_bytes_ = 0ULL;
    uint64_t next_mark_token_ = 1ULL;
    wi_status_t slab_fault_status_ = WI_OK;
    std::vector<ScratchMark> active_marks_;
};

} // namespace warpinfer
