#pragma once

#include "warp.h"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_arenas.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace warp::scheduler {

[[nodiscard]] PrefixHash hash_prefix_super_block(PrefixHash parent,
                                                 std::span<const int32_t> tokens) noexcept;

[[nodiscard]] PrefixHash
hash_prefix_super_block(PrefixHash parent, std::span<const int32_t> tokens, int32_t block_start,
                        std::span<const MediaSpanDesc> media_spans) noexcept;

struct RecurrentSnapshotOps {
    std::function<bool(PrefixHash)> has_snapshot;
    std::function<void(PrefixHash)> on_evicted;
};

struct PublishedPrefixInfo {
    PrefixHash hash{};
    int published_tokens = 0;
    bool valid = false;
};

struct PrefixCacheConfig {
    int swa_layers = 0;
    int global_layers = 0;
    int swa_window_size = 1024;
    int swa_block_tokens = 8;
    int global_block_tokens = 64;
    int swa_ring_capacity_tokens = 1536;
    bool enabled = true;
    bool vision_is_causal = false;
    bool require_recurrent_snapshot = false;
    RecurrentSnapshotOps snapshot_ops{};
};

struct SequenceKvState {
    // Indexed as [layer_idx][ring_or_logical_block_idx].
    std::vector<std::vector<uint32_t>> swa_block_tables;
    std::vector<std::vector<uint32_t>> global_block_tables;

    // Logical SWA block currently occupying each static ring slot (-1 = empty).
    std::vector<int32_t> swa_ring_logical_blocks;

    // Super-block index -> pinned PrefixHash held by this sequence.
    std::vector<std::optional<PrefixHash>> pinned_global_super;
    std::vector<std::optional<PrefixHash>> pinned_swa_super;

    std::optional<PrefixHash> matched_prefix_hash;
    uint64_t cow_reallocations = 0ULL;
};

struct SpeculativeKvSnapshot {
    struct SwaSlotRecord {
        int32_t logical_block = -1;
        int32_t ring_idx = -1;
        int32_t prev_logical = -1;
        std::vector<uint32_t> prev_block_ids;
    };

    int base_kv_len = 0;
    int speculative_kv_len = 0;
    int prev_global_blocks = 0;
    bool active = false;
    std::vector<SwaSlotRecord> swa_slots;
};

struct PrefixCacheGeometry {
    int align_tokens = 64;
    int swa_blocks_per_super = 0;
    int global_blocks_per_super = 0;
    int swa_ring_blocks = 0;
};

struct PrefixCacheStats {
    size_t global_cached_groups = 0U;
    size_t global_pinned_groups = 0U;
    size_t global_lru_groups = 0U;
    size_t swa_cached_groups = 0U;
    size_t swa_pinned_groups = 0U;
    size_t swa_lru_groups = 0U;
    size_t swa_pinned_blocks = 0U;
    size_t global_pinned_blocks = 0U;
    size_t pinned_blocks = 0U;
    uint64_t swa_evictions = 0ULL;
    uint64_t global_evictions = 0ULL;
};

// Pure-CPU Dual-Group Hash-Block Intersection Prefix Cache for hybrid SWA + Global KV arenas.
class PrefixCache {
  public:
    PrefixCache(const PrefixCacheConfig& config, KvArena* swa_arena, KvArena* global_arena);
    ~PrefixCache() noexcept;

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    PrefixCache(PrefixCache&&) = delete;
    PrefixCache& operator=(PrefixCache&&) = delete;

    // Looks up largest aligned hit <= prompt_tokens.size() - 1 with intact trailing SWA window.
    // Pins matched Global and live-window SWA super-blocks into out_state.
    // Clamps any hit that falls strictly inside a MediaSpanDesc down to <= span.token_offset
    // aligned to align_tokens().
    [[nodiscard]] int lookup_and_pin(std::span<const int32_t> prompt_tokens,
                                     SequenceKvState& out_state,
                                     std::span<const MediaSpanDesc> media_spans = {});

    // Allocates physical KV blocks covering token positions [start_pos, start_pos + count).
    // Guarantees shared blocks (ref_count > 1) are never mutated in-place (Static Ring + CoW).
    [[nodiscard]] warp_status_t allocate_blocks_for_range(SequenceKvState& seq, int start_pos,
                                                          int count);

    // Returns true iff the SWA ring satisfies the speculative anti-overwrite invariant:
    // swa_ring_capacity_tokens >= swa_window_size + nt + swa_block_tokens (for swa_layers > 0 and
    // nt > 1).
    [[nodiscard]] bool supports_speculative_nt(int nt) const noexcept;

    // Captures a rollback snapshot, enforces the SWA ring anti-overwrite invariant for speculative
    // nt > 1, and allocates KV blocks for [base_kv_len, base_kv_len + nt).
    [[nodiscard]] warp_status_t allocate_speculative_range(SequenceKvState& seq, int base_kv_len,
                                                           int nt,
                                                           SpeculativeKvSnapshot& out_snapshot);

    // Transactionally rolls back uncommitted speculative KV allocations beyond `committed_kv_len`
    // (where snapshot.base_kv_len <= committed_kv_len <= snapshot.speculative_kv_len), releasing
    // every newly allocated Global and SWA block strictly beyond committed_kv_len and restoring
    // seq.swa_ring_logical_blocks cleanly across ring wraps and CoW splits.
    [[nodiscard]] warp_status_t rollback_range(SequenceKvState& seq,
                                               const SpeculativeKvSnapshot& snapshot,
                                               int committed_kv_len) noexcept;

    // Publishes completed align_tokens-aligned Global & live-window SWA super-blocks.
    // When out_published is non-null, records the highest confirmed/newly published super-block.
    [[nodiscard]] warp_status_t
    publish_prefix_blocks(SequenceKvState& seq, std::span<const int32_t> tokens, int published_upto,
                          std::span<const MediaSpanDesc> media_spans = {},
                          PublishedPrefixInfo* out_published = nullptr);

    // Releases all blocks owned by seq and unpins its cache references (moving unpinned to LRU).
    void release_sequence(SequenceKvState& seq);

    // Evicts one LRU entry (SWA evicts before Global under allocation pressure).
    bool evict_one_swa();
    bool evict_one_global();

    // Enables or disables caching; disabling evicts all unpinned entries and reclaims empty pages.
    void set_enabled(bool enabled);

    // Updates cache geometry/enabled flag while no sequences are pinned.
    [[nodiscard]] warp_status_t reconfigure(const PrefixCacheConfig& new_config);

    // Evicts minimal unpinned LRU entries until mapped pages fit <= target caps, returning
    // total reclaimed physical 2 MiB pages.
    [[nodiscard]] size_t evict_until_pages_at_most(size_t max_swa_pages, size_t max_global_pages);

    // Reclaims up to target_pages_to_reclaim physical pages from empty/unpinned entries (SWA
    // before Global), never touching pinned blocks.
    [[nodiscard]] size_t evict_unpinned_pages(size_t target_pages_to_reclaim);

    // Evicts all unpinned LRU entries and calls reclaim_empty_pages() on both arenas.
    void clear();

    [[nodiscard]] size_t reclaimable_unpinned_pages() const noexcept;
    [[nodiscard]] size_t reclaimable_unpinned_swa_blocks() const noexcept;
    [[nodiscard]] size_t reclaimable_unpinned_global_blocks() const noexcept;
    [[nodiscard]] size_t reclaimable_unpinned_blocks() const noexcept;

    [[nodiscard]] const PrefixCacheConfig& config() const noexcept { return config_; }
    [[nodiscard]] const PrefixCacheGeometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] int align_tokens() const noexcept { return geometry_.align_tokens; }
    [[nodiscard]] int swa_ring_blocks() const noexcept { return geometry_.swa_ring_blocks; }
    [[nodiscard]] PrefixCacheStats stats() const noexcept;
    [[nodiscard]] const KvArena* swa_arena() const noexcept { return swa_arena_; }
    [[nodiscard]] const KvArena* global_arena() const noexcept { return global_arena_; }

  private:
    friend struct PrefixCacheOps;

    using LruList = std::list<PrefixHash>;

    struct BlockGroupEntry {
        std::vector<uint32_t> block_ids;
        uint32_t pin_count = 0U;
        LruList::iterator lru_it;
        bool in_lru = false;
    };

    using GroupMap = std::unordered_map<PrefixHash, BlockGroupEntry, PrefixHashHasher>;

    PrefixCacheConfig config_{};
    KvArena* swa_arena_ = nullptr;
    KvArena* global_arena_ = nullptr;
    PrefixCacheGeometry geometry_{};

    GroupMap global_map_;
    LruList global_lru_;
    GroupMap swa_map_;
    LruList swa_lru_;

    uint64_t swa_evictions_ = 0ULL;
    uint64_t global_evictions_ = 0ULL;
};

} // namespace warp::scheduler
