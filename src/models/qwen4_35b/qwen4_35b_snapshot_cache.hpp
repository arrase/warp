#pragma once

#include "qwen4_35b_config.hpp"
#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/ple/ple_host.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/result.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/ple/ple.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::models::qwen4_35b {

// Exact 3-plane sub-block-snapped (56 INT8 / 96 NVFP4+FWHT256) hybrid prefix snapshot geometry
// for Qwen4-35B-A3B (0 B QSA tail storage; live QSA tails are zeroed on restore):
//   Plane 1: GDN FP32 (state + conv4) across all GDN layers (62.8125 MiB = 65,863,680 B for 30L)
//   Plane 2: PLE dilated short_conv[9] BF16 (144 KiB = 147,456 B)
//   Plane 3: PLE ngram_ctx[2] (16 B) + mrope_position_delta (4 B) + published_tokens (4 B)
struct Qwen4SnapshotLayout {
    uint32_t num_gdn_layers = 0U;
    uint64_t gdn_bytes = 0ULL;
    uint64_t ple_conv_bytes = 0ULL;
    uint64_t total_payload_bytes = 0ULL;
    gdn::GdnConfig gdn_cfg{};
    ple::PleConfig ple_cfg{};
};

// Plane 3 host-side recurrent metadata stored per cached prefix snapshot.
struct Qwen4SnapshotMetadata {
    ple::PleNGramSlotState ple_ngram_state{};
    int32_t mrope_position_delta = 0;
    int32_t published_tokens = 0;

    [[nodiscard]] static constexpr Qwen4SnapshotMetadata
    initial(int64_t ple_eos_token_id) noexcept {
        return Qwen4SnapshotMetadata{
            .ple_ngram_state = ple::PleNGramSlotState::initial(ple_eos_token_id),
            .mrope_position_delta = 0,
            .published_tokens = 0,
        };
    }

    [[nodiscard]] constexpr bool operator==(const Qwen4SnapshotMetadata&) const noexcept = default;
};

// Per-slot host recurrent state with explicit zero-leak reset invariant.
struct Qwen4SlotRecurrentState {
    ple::PleNGramSlotState ple_ngram_state{};
    int32_t mrope_position_delta = 0;
    int32_t kv_len = 0;
    bool dirty = false;

    void reset(int64_t ple_eos_token_id) noexcept {
        ple_ngram_state = ple::PleNGramSlotState::initial(ple_eos_token_id);
        mrope_position_delta = 0;
        kv_len = 0;
        dirty = false;
    }

    void restore_from(const Qwen4SnapshotMetadata& snap) noexcept {
        ple_ngram_state = snap.ple_ngram_state;
        mrope_position_delta = snap.mrope_position_delta;
        kv_len = snap.published_tokens;
        dirty = true;
    }
};

struct Qwen4SnapshotPoolConfig {
    Qwen4SnapshotLayout layout{};
    uint32_t max_snapshot_slots = 0U;          // 0 disables snapshot caching cleanly
    uint64_t max_pinned_ram_budget_bytes = 0U; // 0 = no additional byte cap beyond slots
};

struct Qwen4SnapshotStats {
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t snapshots_published = 0ULL;
    uint64_t live_snapshots = 0ULL;
    uint64_t pinned_bytes_used = 0ULL;
    uint64_t pinned_bytes_capacity = 0ULL;
    uint64_t host_aux_bytes_capacity = 0ULL;
};

[[nodiscard]] inline Result<Qwen4SnapshotLayout>
compute_qwen4_snapshot_layout(const Qwen4_35bConfig& cfg) {
    if (cfg.schedule.num_gdn_layers <= 0) {
        return Result<Qwen4SnapshotLayout>::failure(
            "qwen4 snapshot layout requires positive GDN layer count");
    }
    const gdn::GdnConfig gdn_cfg = cfg.to_gdn_config();
    const ple::PleConfig ple_cfg = cfg.to_ple_config();
    const uint64_t gdn_bytes =
        gdn::gdn_snapshot_pinned_bytes(cfg.schedule.num_gdn_layers, 1, gdn_cfg);
    const uint64_t ple_bytes = ple::compute_ple_conv_state_bytes(ple_cfg, 1U);
    if (gdn_bytes == 0ULL || ple_bytes == 0ULL) {
        return Result<Qwen4SnapshotLayout>::failure(
            "invalid GDN or PLE config while computing snapshot layout");
    }

    uint64_t total_payload = 0ULL;
    if (!checked_add(gdn_bytes, ple_bytes, total_payload)) {
        return Result<Qwen4SnapshotLayout>::failure("snapshot total payload byte size overflow");
    }

    return Result<Qwen4SnapshotLayout>::success(Qwen4SnapshotLayout{
        .num_gdn_layers = static_cast<uint32_t>(cfg.schedule.num_gdn_layers),
        .gdn_bytes = gdn_bytes,
        .ple_conv_bytes = ple_bytes,
        .total_payload_bytes = total_payload,
        .gdn_cfg = gdn_cfg,
        .ple_cfg = ple_cfg,
    });
}

// Caps snapshot slots so total pinned snapshot bytes (GDN + PLE conv state) stay strictly <=
// max_pinned_ram_budget_bytes (exact 0 B drift with feasibility.cpp's pinned_gdn_snapshot_bytes).
[[nodiscard]] inline uint32_t
compute_effective_snapshot_slots(const Qwen4SnapshotLayout& layout, uint32_t requested_slots,
                                 uint64_t max_pinned_ram_budget_bytes) noexcept {
    if (requested_slots == 0U || layout.total_payload_bytes == 0ULL) {
        return 0U;
    }
    if (max_pinned_ram_budget_bytes == 0ULL) {
        return requested_slots;
    }
    const uint64_t by_budget = max_pinned_ram_budget_bytes / layout.total_payload_bytes;
    return static_cast<uint32_t>(std::min<uint64_t>(requested_slots, by_budget));
}

// Zero-allocation (post-construction) thread-safe LRU index and fixed-slab allocator shared by
// both pure-CPU host tests (TSan) and GPU Qwen4SnapshotCache.
class Qwen4SnapshotIndex {
  public:
    Qwen4SnapshotIndex() = default;

    explicit Qwen4SnapshotIndex(const Qwen4SnapshotLayout& layout, uint32_t capacity_slots)
        : layout_(layout), capacity_slots_(capacity_slots) {
        if (capacity_slots_ == 0U) {
            return;
        }
        slots_.resize(capacity_slots_);
        free_slabs_.resize(capacity_slots_);
        reset_storage_locked();

        const uint64_t min_buckets =
            std::max<uint64_t>(4ULL, static_cast<uint64_t>(capacity_slots_) * 2ULL);
        const uint64_t table_size = std::bit_ceil(min_buckets);
        table_.assign(static_cast<size_t>(table_size), kInvalidSlot);
        table_mask_ = static_cast<uint32_t>(table_size - 1ULL);
    }

    Qwen4SnapshotIndex(const Qwen4SnapshotIndex&) = delete;
    Qwen4SnapshotIndex& operator=(const Qwen4SnapshotIndex&) = delete;
    Qwen4SnapshotIndex(Qwen4SnapshotIndex&&) = delete;
    Qwen4SnapshotIndex& operator=(Qwen4SnapshotIndex&&) = delete;

    [[nodiscard]] bool has_snapshot(scheduler::PrefixHash key) const noexcept {
        const std::scoped_lock lock(mu_);
        return find_bucket_locked(key) != kInvalidSlot;
    }

    template <typename WriteSlabFn>
    [[nodiscard]] warp_status_t publish_with(scheduler::PrefixHash key,
                                             const Qwen4SnapshotMetadata& meta,
                                             WriteSlabFn&& write_slab_fn) noexcept {
        const std::scoped_lock lock(mu_);
        if (capacity_slots_ == 0U) {
            return WARP_OK;
        }

        const uint32_t existing_bucket = find_bucket_locked(key);
        const bool is_overwrite = (existing_bucket != kInvalidSlot);
        uint32_t slab_idx = kInvalidSlot;
        if (is_overwrite) {
            slab_idx = table_[existing_bucket];
        } else if (free_count_ > 0U) {
            slab_idx = free_slabs_[--free_count_];
        } else {
            slab_idx = lru_tail_;
            const uint32_t victim_bucket = find_bucket_locked(slots_[slab_idx].key);
            table_erase_at_locked(victim_bucket);
            lru_detach_locked(slab_idx);
            --live_count_;
            ++evictions_;
        }

        const warp_status_t st = write_slab_fn(slab_idx);
        if (st != WARP_OK) {
            if (is_overwrite) {
                table_erase_at_locked(existing_bucket);
                lru_detach_locked(slab_idx);
                --live_count_;
            }
            free_slabs_[free_count_++] = slab_idx;
            return st;
        }

        if (is_overwrite) {
            slots_[slab_idx].meta = meta;
            lru_detach_locked(slab_idx);
            lru_push_front_locked(slab_idx);
        } else {
            slots_[slab_idx].key = key;
            slots_[slab_idx].meta = meta;
            table_insert_locked(key, slab_idx);
            lru_push_front_locked(slab_idx);
            ++live_count_;
        }
        ++snapshots_published_;
        return WARP_OK;
    }

    template <typename ReadSlabFn>
    [[nodiscard]] warp_status_t restore_with(scheduler::PrefixHash key,
                                             Qwen4SnapshotMetadata& out_meta,
                                             ReadSlabFn&& read_slab_fn) noexcept {
        const std::scoped_lock lock(mu_);
        const uint32_t bucket = find_bucket_locked(key);
        if (bucket == kInvalidSlot) {
            out_meta = Qwen4SnapshotMetadata::initial(layout_.ple_cfg.eos_token_id);
            ++misses_;
            return WARP_ERR_NOT_FOUND;
        }

        const uint32_t slab_idx = table_[bucket];
        const warp_status_t st = read_slab_fn(slab_idx);
        if (st != WARP_OK) {
            out_meta = Qwen4SnapshotMetadata::initial(layout_.ple_cfg.eos_token_id);
            return st;
        }

        lru_detach_locked(slab_idx);
        lru_push_front_locked(slab_idx);
        out_meta = slots_[slab_idx].meta;
        ++hits_;
        return WARP_OK;
    }

    bool evict_key(scheduler::PrefixHash key) noexcept {
        const std::scoped_lock lock(mu_);
        const uint32_t bucket = find_bucket_locked(key);
        if (bucket == kInvalidSlot) {
            return false;
        }
        const uint32_t slab_idx = table_[bucket];
        table_erase_at_locked(bucket);
        lru_detach_locked(slab_idx);
        free_slabs_[free_count_++] = slab_idx;
        --live_count_;
        ++evictions_;
        return true;
    }

    template <typename DrainLockedFn> void clear_with(DrainLockedFn&& drain_locked_fn) noexcept {
        const std::scoped_lock lock(mu_);
        drain_locked_fn();
        if (capacity_slots_ == 0U) {
            return;
        }
        std::ranges::fill(table_, kInvalidSlot);
        reset_storage_locked();
    }

    void clear() noexcept {
        clear_with([]() noexcept {});
    }

    [[nodiscard]] Qwen4SnapshotStats stats() const noexcept {
        const std::scoped_lock lock(mu_);
        const auto live = static_cast<uint64_t>(live_count_);
        return Qwen4SnapshotStats{
            .hits = hits_,
            .misses = misses_,
            .evictions = evictions_,
            .snapshots_published = snapshots_published_,
            .live_snapshots = live,
            .pinned_bytes_used = live * layout_.total_payload_bytes,
            .pinned_bytes_capacity =
                static_cast<uint64_t>(capacity_slots_) * layout_.total_payload_bytes,
            .host_aux_bytes_capacity =
                static_cast<uint64_t>(capacity_slots_) * layout_.ple_conv_bytes,
        };
    }

    void fill_gdn_cache_metrics(scheduler::EngineMetrics& out) const noexcept {
        const Qwen4SnapshotStats s = stats();
        out.gdn_cache.evacuations = s.snapshots_published;
        out.gdn_cache.restores = s.hits;
        out.gdn_cache.live_snapshots = s.live_snapshots;
        out.gdn_cache.evictions = s.evictions;
        out.gdn_cache.pinned_bytes = s.pinned_bytes_used;
    }

    [[nodiscard]] uint32_t capacity_slots() const noexcept { return capacity_slots_; }
    [[nodiscard]] const Qwen4SnapshotLayout& layout() const noexcept { return layout_; }

  private:
    static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

    struct SlotNode {
        scheduler::PrefixHash key{};
        Qwen4SnapshotMetadata meta{};
        uint32_t prev = kInvalidSlot;
        uint32_t next = kInvalidSlot;
    };

    void reset_storage_locked() noexcept {
        for (SlotNode& node : slots_) {
            node.prev = kInvalidSlot;
            node.next = kInvalidSlot;
        }
        for (uint32_t i = 0U; i < capacity_slots_; ++i) {
            free_slabs_[i] = capacity_slots_ - 1U - i;
        }
        free_count_ = capacity_slots_;
        live_count_ = 0U;
        lru_head_ = kInvalidSlot;
        lru_tail_ = kInvalidSlot;
    }

    [[nodiscard]] uint32_t hash_bucket_locked(scheduler::PrefixHash key) const noexcept {
        return static_cast<uint32_t>(scheduler::PrefixHashHasher{}(key)) & table_mask_;
    }

    [[nodiscard]] uint32_t find_bucket_locked(scheduler::PrefixHash key) const noexcept {
        if (table_.empty()) {
            return kInvalidSlot;
        }
        uint32_t b = hash_bucket_locked(key);
        while (table_[b] != kInvalidSlot) {
            if (slots_[table_[b]].key == key) {
                return b;
            }
            b = (b + 1U) & table_mask_;
        }
        return kInvalidSlot;
    }

    void table_insert_locked(scheduler::PrefixHash key, uint32_t slab_idx) noexcept {
        uint32_t b = hash_bucket_locked(key);
        while (table_[b] != kInvalidSlot) {
            b = (b + 1U) & table_mask_;
        }
        table_[b] = slab_idx;
    }

    void table_erase_at_locked(uint32_t hole) noexcept {
        uint32_t cur = (hole + 1U) & table_mask_;
        while (table_[cur] != kInvalidSlot) {
            const uint32_t home = hash_bucket_locked(slots_[table_[cur]].key);
            if (((hole - home) & table_mask_) < ((cur - home) & table_mask_)) {
                table_[hole] = table_[cur];
                hole = cur;
            }
            cur = (cur + 1U) & table_mask_;
        }
        table_[hole] = kInvalidSlot;
    }

    void lru_detach_locked(uint32_t slab_idx) noexcept {
        SlotNode& node = slots_[slab_idx];
        if (node.prev != kInvalidSlot) {
            slots_[node.prev].next = node.next;
        } else {
            lru_head_ = node.next;
        }
        if (node.next != kInvalidSlot) {
            slots_[node.next].prev = node.prev;
        } else {
            lru_tail_ = node.prev;
        }
        node.prev = kInvalidSlot;
        node.next = kInvalidSlot;
    }

    void lru_push_front_locked(uint32_t slab_idx) noexcept {
        SlotNode& node = slots_[slab_idx];
        node.prev = kInvalidSlot;
        node.next = lru_head_;
        if (lru_head_ != kInvalidSlot) {
            slots_[lru_head_].prev = slab_idx;
        } else {
            lru_tail_ = slab_idx;
        }
        lru_head_ = slab_idx;
    }

    Qwen4SnapshotLayout layout_{};
    uint32_t capacity_slots_ = 0U;

    mutable std::mutex mu_;
    std::vector<SlotNode> slots_;
    std::vector<uint32_t> table_;
    uint32_t table_mask_ = 0U;
    std::vector<uint32_t> free_slabs_;
    uint32_t free_count_ = 0U;
    uint32_t live_count_ = 0U;
    uint32_t lru_head_ = kInvalidSlot;
    uint32_t lru_tail_ = kInvalidSlot;
    uint64_t hits_ = 0ULL;
    uint64_t misses_ = 0ULL;
    uint64_t evictions_ = 0ULL;
    uint64_t snapshots_published_ = 0ULL;
};

// Pure-CPU 3-plane host snapshot cache for deterministic unit & TSan verification (zero CUDA).
class Qwen4HostSnapshotCache {
  public:
    explicit Qwen4HostSnapshotCache(const Qwen4SnapshotPoolConfig& cfg)
        : index_(cfg.layout, compute_effective_snapshot_slots(cfg.layout, cfg.max_snapshot_slots,
                                                              cfg.max_pinned_ram_budget_bytes)) {
        const size_t cap = index_.capacity_slots();
        if (cap > 0U) {
            gdn_slabs_.resize(cap * static_cast<size_t>(cfg.layout.gdn_bytes));
            ple_conv_slabs_.resize(cap * static_cast<size_t>(cfg.layout.ple_conv_bytes));
        }
    }

    [[nodiscard]] bool has_snapshot(scheduler::PrefixHash key) const noexcept {
        return index_.has_snapshot(key);
    }

    [[nodiscard]] warp_status_t publish_snapshot(scheduler::PrefixHash key,
                                                 const Qwen4SnapshotMetadata& meta,
                                                 std::span<const std::byte> gdn_src,
                                                 std::span<const std::byte> ple_conv_src) {
        const Qwen4SnapshotLayout& lay = index_.layout();
        if (index_.capacity_slots() == 0U) {
            return WARP_OK;
        }
        if (gdn_src.size() != lay.gdn_bytes || ple_conv_src.size() != lay.ple_conv_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        return index_.publish_with(key, meta, [&](uint32_t slab_idx) noexcept -> warp_status_t {
            const auto idx = static_cast<size_t>(slab_idx);
            std::memcpy(gdn_slabs_.data() + (idx * static_cast<size_t>(lay.gdn_bytes)),
                        gdn_src.data(), gdn_src.size());
            std::memcpy(ple_conv_slabs_.data() + (idx * static_cast<size_t>(lay.ple_conv_bytes)),
                        ple_conv_src.data(), ple_conv_src.size());
            return WARP_OK;
        });
    }

    [[nodiscard]] warp_status_t restore_snapshot(scheduler::PrefixHash key,
                                                 Qwen4SnapshotMetadata& out_meta,
                                                 std::span<std::byte> gdn_dst,
                                                 std::span<std::byte> ple_conv_dst) {
        const Qwen4SnapshotLayout& lay = index_.layout();
        if (gdn_dst.size() != lay.gdn_bytes || ple_conv_dst.size() != lay.ple_conv_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        return index_.restore_with(key, out_meta, [&](uint32_t slab_idx) noexcept -> warp_status_t {
            const auto idx = static_cast<size_t>(slab_idx);
            std::memcpy(gdn_dst.data(),
                        gdn_slabs_.data() + (idx * static_cast<size_t>(lay.gdn_bytes)),
                        gdn_dst.size());
            std::memcpy(ple_conv_dst.data(),
                        ple_conv_slabs_.data() + (idx * static_cast<size_t>(lay.ple_conv_bytes)),
                        ple_conv_dst.size());
            return WARP_OK;
        });
    }

    bool evict_key(scheduler::PrefixHash key) noexcept { return index_.evict_key(key); }
    void clear() noexcept { index_.clear(); }
    [[nodiscard]] Qwen4SnapshotStats stats() const noexcept { return index_.stats(); }
    void fill_gdn_cache_metrics(scheduler::EngineMetrics& out) const noexcept {
        index_.fill_gdn_cache_metrics(out);
    }
    [[nodiscard]] uint32_t capacity_slots() const noexcept { return index_.capacity_slots(); }
    [[nodiscard]] const Qwen4SnapshotLayout& layout() const noexcept { return index_.layout(); }

  private:
    Qwen4SnapshotIndex index_;
    std::vector<std::byte> gdn_slabs_;
    std::vector<std::byte> ple_conv_slabs_;
};

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

struct Qwen4GpuPublishParams {
    scheduler::PrefixHash key{};
    Qwen4SnapshotMetadata meta{};
    const gdn::GdnStatePool* gdn_pool = nullptr;
    int slot_id = -1;
    const __nv_bfloat16* d_ple_conv_state = nullptr; // [hc_count * hidden_size, 9] BF16
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
};

struct Qwen4GpuRestoreParams {
    scheduler::PrefixHash key{};
    const gdn::GdnStatePool* gdn_pool = nullptr;
    int dst_slot_id = -1;
    __nv_bfloat16* d_ple_conv_state = nullptr; // [hc_count * hidden_size, 9] BF16
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
};

struct Qwen4GpuResetSlotParams {
    const gdn::GdnStatePool* gdn_pool = nullptr;
    int slot_id = -1;
    __nv_bfloat16* d_ple_conv_state = nullptr; // [hc_count * hidden_size, 9] BF16
    ple::PleConfig ple_cfg{};
    void* d_qsa_tail_states_base = nullptr; // optional [num_qsa_layers, qsa_tail_layer_stride]
    uint32_t num_qsa_layers = 0U;
    size_t qsa_tail_slot_bytes = 0U;
    size_t qsa_tail_layer_stride_bytes = 0U;
    cudaStream_t stream = nullptr;
};

// Explicitly zeros GPU recurrent state (GDN state + conv4, PLE short_conv[9], and optional QSA
// 0..3 tail states) on a fresh, aborted, cancelled, or forced-miss slot (zero-leak invariant).
[[nodiscard]] warp_status_t
reset_qwen4_slot_device_state(const Qwen4GpuResetSlotParams& params) noexcept;

// Hybrid 3-plane GPU prefix snapshot cache (GDN pinned slab + PLE short_conv[9] + PLE ngram_ctx[2]
// + mrope_position_delta; 0 B QSA tail). Uses async deferral D2H via GdnStatePool + copy_stream
// with zero device-wide sync.
class Qwen4SnapshotCache {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Qwen4SnapshotCache>>
    create(const Qwen4SnapshotPoolConfig& cfg, PinnedHostMemory* pinned_mem = nullptr);

    ~Qwen4SnapshotCache() noexcept;

    Qwen4SnapshotCache(const Qwen4SnapshotCache&) = delete;
    Qwen4SnapshotCache& operator=(const Qwen4SnapshotCache&) = delete;
    Qwen4SnapshotCache(Qwen4SnapshotCache&&) = delete;
    Qwen4SnapshotCache& operator=(Qwen4SnapshotCache&&) = delete;

    [[nodiscard]] bool has_snapshot(scheduler::PrefixHash key) const noexcept;
    [[nodiscard]] warp_status_t publish_snapshot(const Qwen4GpuPublishParams& params) noexcept;
    [[nodiscard]] warp_status_t restore_snapshot(const Qwen4GpuRestoreParams& params,
                                                 Qwen4SnapshotMetadata& out_meta) noexcept;
    bool evict_key(scheduler::PrefixHash key) noexcept;
    void clear() noexcept;

    [[nodiscard]] Qwen4SnapshotStats stats() const noexcept;
    void fill_gdn_cache_metrics(scheduler::EngineMetrics& out) const noexcept;

    [[nodiscard]] uint64_t pinned_bytes_used() const noexcept;
    [[nodiscard]] uint64_t pinned_slab_reserved_bytes() const noexcept;
    [[nodiscard]] uint32_t capacity_slots() const noexcept;
    [[nodiscard]] const Qwen4SnapshotLayout& layout() const noexcept { return index_.layout(); }

  private:
    struct PrivateTag {};

    struct SlabCudaEvents {
        cudaEvent_t d2h_done = nullptr;
        cudaEvent_t h2d_done = nullptr;
        bool d2h_pending = false;
        bool h2d_pending = false;
    };

  public:
    Qwen4SnapshotCache(PrivateTag, const Qwen4SnapshotLayout& layout, uint32_t capacity_slots);

  private:
    [[nodiscard]] warp_status_t wait_slab_idle_locked(uint32_t slab_idx) noexcept;
    void drain_all_slab_events_locked() noexcept;
    void destroy_cuda_events() noexcept;

    Qwen4SnapshotIndex index_;

    PinnedHostMemory::CudaPinned gdn_pinned_slab_{};
    PinnedHostMemory::CudaPinned aux_pinned_slab_{}; // Pinned PLE short_conv[9]
    std::vector<SlabCudaEvents> slab_events_;
    cudaEvent_t deferral_ready_event_ = nullptr;
    cudaEvent_t restore_ready_event_ = nullptr;
    cudaEvent_t last_deferral_d2h_event_ = nullptr;
};

#endif

} // namespace warp::models::qwen4_35b
