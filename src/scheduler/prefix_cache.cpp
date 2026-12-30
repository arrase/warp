#include "warp/scheduler/prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace warp::scheduler {
namespace {

inline constexpr PrefixHash kPrefixHashSeed{
    .lo = 0x243F6A8885A308D3ULL,
    .hi = 0x13198A2E03707344ULL,
};

[[nodiscard]] uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

struct PlannedSlotAlloc {
    int layer = 0;
    int table_idx = 0;
    int prev_logical = -1;
    bool is_cow = false;
};

struct BlockRangePlan {
    int first_block = 0;
    int last_block = -1;
    std::vector<PlannedSlotAlloc> allocs;
};

[[nodiscard]] constexpr int ceil_div_nonneg(int num, int den) noexcept {
    return (num <= 0 || den <= 0) ? 0 : ((num + den - 1) / den);
}

[[nodiscard]] int compute_align_tokens(const PrefixCacheConfig& cfg) noexcept {
    if (cfg.swa_layers > 0 && cfg.global_layers > 0 && cfg.swa_block_tokens > 0 &&
        cfg.global_block_tokens > 0) {
        return std::lcm(cfg.swa_block_tokens, cfg.global_block_tokens);
    }
    if (cfg.global_layers > 0 && cfg.global_block_tokens > 0) {
        return cfg.global_block_tokens;
    }
    if (cfg.swa_layers > 0 && cfg.swa_block_tokens > 0) {
        return cfg.swa_block_tokens;
    }
    return 64;
}

[[nodiscard]] PrefixCacheGeometry compute_geometry(const PrefixCacheConfig& cfg) noexcept {
    PrefixCacheGeometry geo{};
    geo.align_tokens = compute_align_tokens(cfg);
    if (cfg.swa_layers > 0 && cfg.swa_block_tokens > 0) {
        geo.swa_blocks_per_super = geo.align_tokens / cfg.swa_block_tokens;
        if (cfg.swa_ring_capacity_tokens > 0) {
            geo.swa_ring_blocks = cfg.swa_ring_capacity_tokens / cfg.swa_block_tokens;
        }
    }
    if (cfg.global_layers > 0 && cfg.global_block_tokens > 0) {
        geo.global_blocks_per_super = geo.align_tokens / cfg.global_block_tokens;
    }
    return geo;
}

void release_block_list(KvArena& arena, std::span<const uint32_t> blocks) noexcept {
    for (const uint32_t block_id : blocks) {
        (void)arena.release_block(block_id);
    }
}

void release_non_guard_blocks(KvArena& arena, std::span<const uint32_t> blocks,
                              uint32_t guard) noexcept {
    for (const uint32_t id : blocks) {
        if (id != guard) {
            (void)arena.release_block(id);
        }
    }
}

[[nodiscard]] size_t
release_block_list_counting_emptied(KvArena& arena, std::span<const uint32_t> blocks) noexcept {
    const uint32_t bpp = arena.blocks_per_page();
    size_t newly_empty = 0U;
    for (const uint32_t block_id : blocks) {
        const size_t page_idx = (bpp > 0U) ? (static_cast<size_t>(block_id) / bpp) : 0U;
        const bool was_live = (bpp > 0U) && arena.virtual_arena().is_page_mapped(page_idx) &&
                              (arena.page_live_blocks(page_idx) > 0U);
        if (arena.release_block(block_id) == WARP_OK && was_live &&
            arena.page_live_blocks(page_idx) == 0U) {
            ++newly_empty;
        }
    }
    return newly_empty;
}

[[nodiscard]] size_t count_empty_mapped_pages(const KvArena& arena) noexcept {
    if (!arena.valid() || arena.mapped_pages() == 0U) {
        return 0U;
    }
    if (arena.live_blocks() == 0U) {
        return arena.mapped_pages();
    }
    const size_t total = arena.total_virtual_pages();
    size_t empty = 0U;
    for (size_t p = 0U; p < total; ++p) {
        if (arena.virtual_arena().is_page_mapped(p) && arena.page_live_blocks(p) == 0U) {
            ++empty;
        }
    }
    return empty;
}

[[nodiscard]] constexpr bool arena_valid(const KvArena* arena) noexcept {
    return arena != nullptr && arena->valid();
}

template <typename MapT, typename LruT>
[[nodiscard]] bool evict_one_from_lru(KvArena& arena, MapT& map, LruT& lru,
                                      uint64_t& eviction_counter, size_t& out_newly_empty,
                                      PrefixHash* out_victim = nullptr) noexcept {
    out_newly_empty = 0U;
    if (lru.empty()) {
        return false;
    }
    const PrefixHash victim = lru.back();
    lru.pop_back();
    if (const auto it = map.find(victim); it != map.end()) {
        out_newly_empty = release_block_list_counting_emptied(arena, it->second.block_ids);
        map.erase(it);
        ++eviction_counter;
        if (out_victim != nullptr) {
            *out_victim = victim;
        }
    }
    return true;
}

template <typename MapT> [[nodiscard]] size_t count_pinned_blocks(const MapT& map) noexcept {
    size_t total = 0U;
    for (const auto& [hash, entry] : map) {
        (void)hash;
        if (entry.pin_count > 0U) {
            total += entry.block_ids.size();
        }
    }
    return total;
}

template <typename MapT>
[[nodiscard]] size_t count_reclaimable_unpinned_blocks(const KvArena& arena,
                                                       const MapT& map) noexcept {
    if (!arena.valid()) {
        return 0U;
    }
    size_t total = 0U;
    for (const auto& [hash, entry] : map) {
        (void)hash;
        if (entry.pin_count != 0U) {
            continue;
        }
        for (const uint32_t id : entry.block_ids) {
            if (arena.ref_count(id) == 1U) {
                ++total;
            }
        }
    }
    return total;
}

template <typename MapT>
void tally_unpinned_blocks_in_page_range(const KvArena& arena, const MapT& map, uint32_t bpp,
                                         size_t base, size_t end,
                                         std::span<uint16_t> unpinned_per_page) noexcept {
    for (const auto& [hash, entry] : map) {
        (void)hash;
        if (entry.pin_count != 0U) {
            continue;
        }
        for (const uint32_t id : entry.block_ids) {
            const size_t p = static_cast<size_t>(id) / bpp;
            if (p >= base && p < end && arena.ref_count(id) == 1U) {
                ++unpinned_per_page[p - base];
            }
        }
    }
}

template <typename MapT>
[[nodiscard]] size_t count_reclaimable_pages_for_arena(const KvArena& arena,
                                                       const MapT& map) noexcept {
    if (!arena.valid() || arena.mapped_pages() == 0U) {
        return 0U;
    }
    if (arena.live_blocks() == 0U) {
        return arena.mapped_pages();
    }
    const uint32_t bpp = arena.blocks_per_page();
    if (bpp == 0U) {
        return 0U;
    }
    const size_t total_pages = arena.total_virtual_pages();
    constexpr size_t kChunk = 8192U;
    size_t reclaimable = 0U;
    std::array<uint16_t, kChunk> unpinned_per_page{};
    for (size_t base = 0U; base < total_pages; base += kChunk) {
        const size_t end = std::min(total_pages, base + kChunk);
        const size_t span_len = end - base;
        std::fill_n(unpinned_per_page.data(), span_len, uint16_t{0U});
        tally_unpinned_blocks_in_page_range(
            arena, map, bpp, base, end, std::span<uint16_t>(unpinned_per_page.data(), span_len));
        for (size_t i = 0U; i < span_len; ++i) {
            const size_t p = base + i;
            if (arena.virtual_arena().is_page_mapped(p) &&
                unpinned_per_page[i] >= arena.page_live_blocks(p)) {
                ++reclaimable;
            }
        }
    }
    return reclaimable;
}

[[nodiscard]] size_t
clamp_super_for_media_spans(size_t cand_super, int align_tokens,
                            std::span<const MediaSpanDesc> media_spans) noexcept {
    if (cand_super == 0U || align_tokens <= 0 || media_spans.empty()) {
        return cand_super;
    }
    const auto align64 = static_cast<int64_t>(align_tokens);
    int64_t matched = static_cast<int64_t>(cand_super) * align64;
    bool changed = true;
    while (changed && matched > 0) {
        changed = false;
        for (const MediaSpanDesc& span : media_spans) {
            if (span.token_count <= 0) {
                continue;
            }
            const auto s = static_cast<int64_t>(span.token_offset);
            const int64_t e = s + static_cast<int64_t>(span.token_count);
            if (s < matched && matched < e) {
                const int64_t clamped_super = (s > 0) ? (s / align64) : 0;
                matched = clamped_super * align64;
                changed = true;
                break;
            }
        }
    }
    return static_cast<size_t>(matched / align64);
}

[[nodiscard]] std::vector<PrefixHash>
compute_prefix_hashes(std::span<const int32_t> prompt_tokens, size_t max_super, size_t align_u,
                      std::span<const MediaSpanDesc> media_spans) {
    std::vector<PrefixHash> hashes;
    hashes.reserve(max_super);
    PrefixHash cur = kPrefixHashSeed;
    for (size_t s = 0U; s < max_super; ++s) {
        const auto block_start = static_cast<int32_t>(s * align_u);
        cur = hash_prefix_super_block(cur, prompt_tokens.subspan(s * align_u, align_u), block_start,
                                      media_spans);
        hashes.push_back(cur);
    }
    return hashes;
}

[[nodiscard]] bool retain_global_super_blocks(KvArena& arena, std::span<const uint32_t> block_ids,
                                              size_t super_idx, size_t blocks_per_super,
                                              std::vector<std::vector<uint32_t>>& tables) {
    for (size_t l = 0U; l < tables.size(); ++l) {
        for (size_t j = 0U; j < blocks_per_super; ++j) {
            const uint32_t block_id = block_ids[(l * blocks_per_super) + j];
            if (arena.retain_block(block_id) != WARP_OK) {
                return false;
            }
            tables[l][(super_idx * blocks_per_super) + j] = block_id;
        }
    }
    return true;
}

[[nodiscard]] bool retain_swa_super_blocks(KvArena& arena, std::span<const uint32_t> block_ids,
                                           size_t super_idx, size_t blocks_per_super,
                                           int ring_blocks, SequenceKvState& out_state) {
    for (size_t l = 0U; l < out_state.swa_block_tables.size(); ++l) {
        for (size_t j = 0U; j < blocks_per_super; ++j) {
            const uint32_t block_id = block_ids[(l * blocks_per_super) + j];
            if (arena.retain_block(block_id) != WARP_OK) {
                return false;
            }
            const auto logical_b = static_cast<int>((super_idx * blocks_per_super) + j);
            const auto ring_idx = static_cast<size_t>(logical_b % ring_blocks);
            out_state.swa_block_tables[l][ring_idx] = block_id;
            out_state.swa_ring_logical_blocks[ring_idx] = logical_b;
        }
    }
    return true;
}

void append_block_slot_allocs(const KvArena& arena, std::span<const std::vector<uint32_t>> tables,
                              int table_idx, int prev_logical,
                              std::vector<PlannedSlotAlloc>& allocs) {
    const uint32_t guard = arena.guard_block_id();
    const auto tu = static_cast<size_t>(table_idx);
    for (size_t l = 0U; l < tables.size(); ++l) {
        if (const uint32_t cur = (tu < tables[l].size()) ? tables[l][tu] : guard; cur == guard) {
            allocs.push_back(PlannedSlotAlloc{
                .layer = static_cast<int>(l),
                .table_idx = table_idx,
                .prev_logical = -1,
                .is_cow = false,
            });
        } else if (arena.ref_count(cur) > 1U) {
            allocs.push_back(PlannedSlotAlloc{
                .layer = static_cast<int>(l),
                .table_idx = table_idx,
                .prev_logical = prev_logical,
                .is_cow = true,
            });
        }
    }
}

[[nodiscard]] BlockRangePlan
plan_global_allocs(const PrefixCache& cache, const SequenceKvState& seq, int start_pos, int count) {
    const PrefixCacheConfig& config = cache.config();
    BlockRangePlan plan{};
    if (config.global_layers <= 0 || config.global_block_tokens <= 0 ||
        cache.global_arena() == nullptr) {
        return plan;
    }
    plan.first_block = start_pos / config.global_block_tokens;
    plan.last_block = (start_pos + count - 1) / config.global_block_tokens;
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        append_block_slot_allocs(*cache.global_arena(), seq.global_block_tables, b, b, plan.allocs);
    }
    return plan;
}

[[nodiscard]] warp_status_t plan_swa_allocs(const PrefixCache& cache, const SequenceKvState& seq,
                                            int start_pos, int count, BlockRangePlan& out_plan) {
    const PrefixCacheConfig& config = cache.config();
    const int swa_ring_blocks = cache.swa_ring_blocks();
    out_plan = BlockRangePlan{};
    if (config.swa_layers <= 0 || config.swa_block_tokens <= 0) {
        return WARP_OK;
    }
    if (cache.swa_arena() == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    out_plan.first_block = start_pos / config.swa_block_tokens;
    out_plan.last_block = (start_pos + count - 1) / config.swa_block_tokens;
    if (const int first_live_sb = std::max(0, start_pos - std::max(0, config.swa_window_size - 1)) /
                                  config.swa_block_tokens;
        swa_ring_blocks <= 0 || (out_plan.last_block - first_live_sb + 1) > swa_ring_blocks) {
        return WARP_ERR_INVALID_ARG;
    }
    for (int b = out_plan.first_block; b <= out_plan.last_block; ++b) {
        const int table_idx = b % swa_ring_blocks;
        const int prev_logical = seq.swa_ring_logical_blocks[static_cast<size_t>(table_idx)];
        append_block_slot_allocs(*cache.swa_arena(), seq.swa_block_tables, table_idx, prev_logical,
                                 out_plan.allocs);
    }
    return WARP_OK;
}

template <typename AcquireFn>
[[nodiscard]] warp_status_t acquire_block_batch(KvArena& arena, size_t count,
                                                const AcquireFn& acquire_one,
                                                std::vector<uint32_t>& out_blocks) {
    out_blocks.clear();
    out_blocks.reserve(count);
    while (out_blocks.size() < count) {
        auto blk = acquire_one();
        if (!blk.ok()) {
            release_block_list(arena, out_blocks);
            out_blocks.clear();
            return blk.status;
        }
        out_blocks.push_back(*blk.value);
    }
    return WARP_OK;
}

template <typename UnpinFn>
[[nodiscard]] uint64_t
apply_slot_allocs(KvArena& arena, std::vector<std::vector<uint32_t>>& tables, int blocks_per_super,
                  std::span<const PlannedSlotAlloc> allocs, std::span<const uint32_t> fresh_blocks,
                  const UnpinFn& unpin_super) {
    const uint32_t guard = arena.guard_block_id();
    uint64_t cow_count = 0ULL;
    for (size_t i = 0U; i < allocs.size(); ++i) {
        const PlannedSlotAlloc& alloc = allocs[i];
        uint32_t& slot =
            tables[static_cast<size_t>(alloc.layer)][static_cast<size_t>(alloc.table_idx)];
        const uint32_t old_slot = slot;
        slot = fresh_blocks[i];
        if (old_slot == guard) {
            continue;
        }
        if (alloc.prev_logical >= 0 && blocks_per_super > 0) {
            unpin_super(static_cast<size_t>(alloc.prev_logical / blocks_per_super));
        }
        (void)arena.release_block(old_slot);
        if (alloc.is_cow) {
            ++cow_count;
        }
    }
    return cow_count;
}

template <typename UnpinFn>
void commit_global_allocs(KvArena& global_arena, int global_blocks_per_super, SequenceKvState& seq,
                          const BlockRangePlan& plan, std::span<const uint32_t> fresh_global,
                          const UnpinFn& unpin_global) {
    if (plan.last_block < plan.first_block) {
        return;
    }
    const uint32_t global_guard = global_arena.guard_block_id();
    const auto required_len = static_cast<size_t>(plan.last_block) + 1U;
    for (auto& tbl : seq.global_block_tables) {
        if (tbl.size() < required_len) {
            tbl.resize(required_len, global_guard);
        }
    }
    seq.cow_reallocations +=
        apply_slot_allocs(global_arena, seq.global_block_tables, global_blocks_per_super,
                          plan.allocs, fresh_global, unpin_global);
}

template <typename UnpinFn>
void commit_swa_allocs(KvArena& swa_arena, const PrefixCacheGeometry& geometry,
                       SequenceKvState& seq, const BlockRangePlan& plan,
                       std::span<const uint32_t> fresh_swa, const UnpinFn& unpin_swa) {
    if (plan.last_block < plan.first_block) {
        return;
    }
    const int ring_blocks = geometry.swa_ring_blocks;
    const int blocks_per_super = geometry.swa_blocks_per_super;
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        if (const int prev_logical =
                seq.swa_ring_logical_blocks[static_cast<size_t>(b % ring_blocks)];
            prev_logical >= 0 && prev_logical != b && blocks_per_super > 0) {
            unpin_swa(static_cast<size_t>(prev_logical / blocks_per_super));
        }
    }
    seq.cow_reallocations += apply_slot_allocs(swa_arena, seq.swa_block_tables, blocks_per_super,
                                               plan.allocs, fresh_swa, unpin_swa);
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        seq.swa_ring_logical_blocks[static_cast<size_t>(b % ring_blocks)] = b;
    }
}

[[nodiscard]] SpeculativeKvSnapshot::SwaSlotRecord
capture_swa_slot_record(const SequenceKvState& seq, int logical_block, int ring_idx,
                        size_t swa_layers, uint32_t swa_guard) {
    const auto ru = static_cast<size_t>(ring_idx);
    SpeculativeKvSnapshot::SwaSlotRecord rec{};
    rec.logical_block = logical_block;
    rec.ring_idx = ring_idx;
    rec.prev_logical =
        (ru < seq.swa_ring_logical_blocks.size()) ? seq.swa_ring_logical_blocks[ru] : -1;
    rec.prev_block_ids.resize(swa_layers, swa_guard);
    const size_t copy_layers = std::min(swa_layers, seq.swa_block_tables.size());
    for (size_t l = 0U; l < copy_layers; ++l) {
        if (ru < seq.swa_block_tables[l].size()) {
            rec.prev_block_ids[l] = seq.swa_block_tables[l][ru];
        }
    }
    return rec;
}

void capture_swa_snapshot_slots(const PrefixCache& cache, const SequenceKvState& seq,
                                int base_kv_len, int nt,
                                std::vector<SpeculativeKvSnapshot::SwaSlotRecord>& out_slots) {
    const PrefixCacheConfig& config = cache.config();
    const int swa_ring_blocks = cache.swa_ring_blocks();
    if (config.swa_layers <= 0 || config.swa_block_tokens <= 0 || swa_ring_blocks <= 0 ||
        cache.swa_arena() == nullptr) {
        return;
    }
    const int first_swa = base_kv_len / config.swa_block_tokens;
    const int last_swa = (base_kv_len + nt - 1) / config.swa_block_tokens;
    const auto swa_layers = static_cast<size_t>(config.swa_layers);
    const uint32_t swa_guard = cache.swa_arena()->guard_block_id();
    out_slots.reserve(static_cast<size_t>(last_swa) - static_cast<size_t>(first_swa) + 1U);
    for (int b = first_swa; b <= last_swa; ++b) {
        out_slots.push_back(
            capture_swa_slot_record(seq, b, b % swa_ring_blocks, swa_layers, swa_guard));
    }
}

void rollback_global_blocks(KvArena& global_arena, SequenceKvState& seq,
                            size_t target_len) noexcept {
    const uint32_t global_guard = global_arena.guard_block_id();
    for (auto& tbl : seq.global_block_tables) {
        if (tbl.size() <= target_len) {
            continue;
        }
        release_non_guard_blocks(global_arena, std::span<const uint32_t>(tbl).subspan(target_len),
                                 global_guard);
        tbl.resize(target_len);
    }
}

void rollback_swa_slot_record(KvArena& swa_arena, SequenceKvState& seq,
                              const SpeculativeKvSnapshot::SwaSlotRecord& rec,
                              uint32_t swa_guard) noexcept {
    const auto ru = static_cast<size_t>(rec.ring_idx);
    if (ru >= seq.swa_ring_logical_blocks.size() ||
        seq.swa_ring_logical_blocks[ru] != rec.logical_block) {
        return;
    }
    for (size_t l = 0U; l < seq.swa_block_tables.size(); ++l) {
        if (ru >= seq.swa_block_tables[l].size()) {
            continue;
        }
        const uint32_t cur = seq.swa_block_tables[l][ru];
        if (const uint32_t prev =
                (l < rec.prev_block_ids.size()) ? rec.prev_block_ids[l] : swa_guard;
            cur == prev) {
            continue;
        }
        if (cur != swa_guard) {
            (void)swa_arena.release_block(cur);
        }
        seq.swa_block_tables[l][ru] = swa_guard;
    }
    seq.swa_ring_logical_blocks[ru] = -1;
}

void rollback_swa_ring_blocks(KvArena& swa_arena, SequenceKvState& seq,
                              const SpeculativeKvSnapshot& snapshot,
                              int committed_swa_blocks) noexcept {
    const uint32_t swa_guard = swa_arena.guard_block_id();
    for (const SpeculativeKvSnapshot::SwaSlotRecord& rec : snapshot.swa_slots) {
        if (rec.logical_block >= committed_swa_blocks) {
            rollback_swa_slot_record(swa_arena, seq, rec, swa_guard);
        }
    }
}

} // namespace

struct PrefixCacheOps {
    static void init_sequence_tables(const PrefixCache& cache, SequenceKvState& seq) {
        const auto swa_layers = static_cast<size_t>(std::max(0, cache.config_.swa_layers));
        const auto global_layers = static_cast<size_t>(std::max(0, cache.config_.global_layers));
        seq.global_block_tables.resize(global_layers);
        seq.swa_block_tables.resize(swa_layers);
        if (cache.geometry_.swa_ring_blocks > 0 && swa_layers > 0U && cache.swa_arena_ != nullptr) {
            const auto ring_len = static_cast<size_t>(cache.geometry_.swa_ring_blocks);
            const uint32_t swa_guard = cache.swa_arena_->guard_block_id();
            for (auto& layer_tbl : seq.swa_block_tables) {
                if (layer_tbl.size() != ring_len) {
                    layer_tbl.assign(ring_len, swa_guard);
                }
            }
            if (seq.swa_ring_logical_blocks.size() != ring_len) {
                seq.swa_ring_logical_blocks.assign(ring_len, -1);
            }
        }
    }

    static void unpin_global_super(PrefixCache& cache, SequenceKvState& seq,
                                   size_t super_idx) noexcept {
        if (super_idx >= seq.pinned_global_super.size() ||
            !seq.pinned_global_super[super_idx].has_value()) {
            return;
        }
        const PrefixHash hash = *seq.pinned_global_super[super_idx];
        seq.pinned_global_super[super_idx].reset();
        const auto it = cache.global_map_.find(hash);
        if (it == cache.global_map_.end() || it->second.pin_count == 0U) {
            return;
        }
        --it->second.pin_count;
        if (it->second.pin_count == 0U && !it->second.in_lru) {
            cache.global_lru_.push_front(hash);
            it->second.lru_it = cache.global_lru_.begin();
            it->second.in_lru = true;
        }
    }

    static void unpin_swa_super(PrefixCache& cache, SequenceKvState& seq,
                                size_t super_idx) noexcept {
        if (super_idx >= seq.pinned_swa_super.size() ||
            !seq.pinned_swa_super[super_idx].has_value()) {
            return;
        }
        const PrefixHash hash = *seq.pinned_swa_super[super_idx];
        seq.pinned_swa_super[super_idx].reset();
        const auto it = cache.swa_map_.find(hash);
        if (it == cache.swa_map_.end() || it->second.pin_count == 0U) {
            return;
        }
        --it->second.pin_count;
        if (it->second.pin_count == 0U && !it->second.in_lru) {
            cache.swa_lru_.push_front(hash);
            it->second.lru_it = cache.swa_lru_.begin();
            it->second.in_lru = true;
        }
    }

    [[nodiscard]] static VmmOutcome<uint32_t> acquire_swa_block_with_eviction(PrefixCache& cache) {
        if (cache.swa_arena_ == nullptr) {
            return VmmOutcome<uint32_t>::failure(WARP_ERR_INVALID_ARG, "swa_arena is null");
        }
        auto out = cache.swa_arena_->acquire_block();
        if (!out.ok() &&
            (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
            if (arena_valid(cache.global_arena_)) {
                (void)cache.global_arena_->reclaim_empty_pages();
            }
            out = cache.swa_arena_->acquire_block();
        }
        while (!out.ok() &&
               (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
            if (cache.evict_one_swa()) {
                out = cache.swa_arena_->acquire_block();
                if (out.ok()) {
                    return out;
                }
                (void)cache.swa_arena_->reclaim_empty_pages();
                out = cache.swa_arena_->acquire_block();
                continue;
            }
            if (cache.evict_one_global()) {
                if (arena_valid(cache.global_arena_)) {
                    (void)cache.global_arena_->reclaim_empty_pages();
                }
                out = cache.swa_arena_->acquire_block();
                continue;
            }
            break;
        }
        return out;
    }

    [[nodiscard]] static VmmOutcome<uint32_t>
    acquire_global_block_with_eviction(PrefixCache& cache) {
        if (cache.global_arena_ == nullptr) {
            return VmmOutcome<uint32_t>::failure(WARP_ERR_INVALID_ARG, "global_arena is null");
        }
        auto out = cache.global_arena_->acquire_block();
        if (!out.ok() &&
            (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
            if (arena_valid(cache.swa_arena_)) {
                (void)cache.swa_arena_->reclaim_empty_pages();
            }
            out = cache.global_arena_->acquire_block();
        }
        while (!out.ok() &&
               (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
            if (cache.evict_one_swa()) {
                if (arena_valid(cache.swa_arena_)) {
                    (void)cache.swa_arena_->reclaim_empty_pages();
                }
                out = cache.global_arena_->acquire_block();
                continue;
            }
            if (cache.evict_one_global()) {
                out = cache.global_arena_->acquire_block();
                if (out.ok()) {
                    return out;
                }
                (void)cache.global_arena_->reclaim_empty_pages();
                out = cache.global_arena_->acquire_block();
                continue;
            }
            break;
        }
        return out;
    }

    [[nodiscard]] static bool has_recurrent_snapshot(const PrefixCache& cache, PrefixHash hash) {
        if (!cache.config_.require_recurrent_snapshot) {
            return true;
        }
        if (!cache.config_.snapshot_ops.has_snapshot) {
            return false;
        }
        return cache.config_.snapshot_ops.has_snapshot(hash);
    }

    [[nodiscard]] static size_t find_swa_hit_super(const PrefixCache& cache,
                                                   std::span<const PrefixHash> hashes,
                                                   size_t full_super,
                                                   std::span<const MediaSpanDesc> media_spans) {
        std::vector swa_run(full_super, 0);
        int run = 0;
        for (size_t s = 0U; s < full_super; ++s) {
            if (cache.swa_map_.contains(hashes[s])) {
                ++run;
            } else {
                run = 0;
            }
            swa_run[s] = run;
        }
        for (size_t k = full_super; k >= 1U;) {
            if (!cache.config_.vision_is_causal) {
                const size_t clamped =
                    clamp_super_for_media_spans(k, cache.geometry_.align_tokens, media_spans);
                if (clamped == 0U) {
                    return 0U;
                }
                if (clamped < k) {
                    k = clamped;
                    continue;
                }
            }
            const int cand_tokens = static_cast<int>(k) * cache.geometry_.align_tokens;
            const int live_start_pos =
                std::max(0, cand_tokens - (cache.config_.swa_window_size - 1));
            const int first_live_super = live_start_pos / cache.geometry_.align_tokens;
            if (const int required_super = static_cast<int>(k) - first_live_super;
                swa_run[k - 1U] >= required_super &&
                has_recurrent_snapshot(cache, hashes[k - 1U])) {
                return k;
            }
            --k;
        }
        return 0U;
    }

    [[nodiscard]] static size_t find_hit_super_count(const PrefixCache& cache,
                                                     std::span<const PrefixHash> hashes,
                                                     std::span<const MediaSpanDesc> media_spans) {
        size_t full_super = hashes.size();
        if (cache.config_.global_layers > 0) {
            full_super = 0U;
            while (full_super < hashes.size() && cache.global_map_.contains(hashes[full_super])) {
                ++full_super;
            }
        }
        if (!cache.config_.vision_is_causal) {
            full_super =
                clamp_super_for_media_spans(full_super, cache.geometry_.align_tokens, media_spans);
        }
        if (full_super == 0U) {
            return 0U;
        }
        if (cache.config_.swa_layers > 0) {
            return find_swa_hit_super(cache, hashes, full_super, media_spans);
        }
        if (!cache.config_.require_recurrent_snapshot) {
            return full_super;
        }
        for (size_t k = full_super; k >= 1U;) {
            if (!cache.config_.vision_is_causal) {
                const size_t clamped =
                    clamp_super_for_media_spans(k, cache.geometry_.align_tokens, media_spans);
                if (clamped == 0U) {
                    return 0U;
                }
                if (clamped < k) {
                    k = clamped;
                    continue;
                }
            }
            if (has_recurrent_snapshot(cache, hashes[k - 1U])) {
                return k;
            }
            --k;
        }
        return 0U;
    }

    [[nodiscard]] static bool pin_global_super_blocks(PrefixCache& cache,
                                                      std::span<const PrefixHash> hashes,
                                                      size_t hit_super,
                                                      SequenceKvState& out_state) {
        if (cache.config_.global_layers <= 0) {
            return true;
        }
        if (cache.global_arena_ == nullptr) {
            return false;
        }
        const auto g_bps = static_cast<size_t>(cache.geometry_.global_blocks_per_super);
        const uint32_t global_guard = cache.global_arena_->guard_block_id();
        out_state.pinned_global_super.assign(hit_super, std::nullopt);
        for (auto& tbl : out_state.global_block_tables) {
            tbl.assign(hit_super * g_bps, global_guard);
        }
        for (size_t s = 0U; s < hit_super; ++s) {
            auto& entry = cache.global_map_.at(hashes[s]);
            if (entry.pin_count == 0U && entry.in_lru) {
                cache.global_lru_.erase(entry.lru_it);
                entry.in_lru = false;
            }
            ++entry.pin_count;
            out_state.pinned_global_super[s] = hashes[s];
            if (!retain_global_super_blocks(*cache.global_arena_, entry.block_ids, s, g_bps,
                                            out_state.global_block_tables)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static bool pin_swa_super_blocks(PrefixCache& cache,
                                                   std::span<const PrefixHash> hashes,
                                                   size_t hit_super, SequenceKvState& out_state) {
        if (cache.config_.swa_layers <= 0 || cache.geometry_.swa_ring_blocks <= 0) {
            return true;
        }
        if (cache.swa_arena_ == nullptr) {
            return false;
        }
        const auto s_bps = static_cast<size_t>(cache.geometry_.swa_blocks_per_super);
        const int hit_tokens = static_cast<int>(hit_super) * cache.geometry_.align_tokens;
        const int live_start_pos = std::max(0, hit_tokens - (cache.config_.swa_window_size - 1));
        const auto first_live_super =
            static_cast<size_t>(live_start_pos / cache.geometry_.align_tokens);

        out_state.pinned_swa_super.assign(hit_super, std::nullopt);
        for (size_t s = first_live_super; s < hit_super; ++s) {
            auto& entry = cache.swa_map_.at(hashes[s]);
            if (entry.pin_count == 0U && entry.in_lru) {
                cache.swa_lru_.erase(entry.lru_it);
                entry.in_lru = false;
            }
            ++entry.pin_count;
            out_state.pinned_swa_super[s] = hashes[s];
            if (!retain_swa_super_blocks(*cache.swa_arena_, entry.block_ids, s, s_bps,
                                         cache.geometry_.swa_ring_blocks, out_state)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static warp_status_t publish_global_super(PrefixCache& cache,
                                                            SequenceKvState& seq, int super_idx,
                                                            PrefixHash hash, bool& available_out) {
        available_out = false;
        const auto su = static_cast<size_t>(super_idx);
        if (su < seq.pinned_global_super.size() && seq.pinned_global_super[su].has_value()) {
            available_out = true;
            return WARP_OK;
        }
        if (cache.global_map_.contains(hash)) {
            available_out = true;
            return WARP_OK;
        }
        if (cache.global_arena_ == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        const auto global_layers = static_cast<size_t>(cache.config_.global_layers);
        const auto g_bps = static_cast<size_t>(cache.geometry_.global_blocks_per_super);
        const uint32_t global_guard = cache.global_arena_->guard_block_id();
        if (seq.global_block_tables.size() < global_layers) {
            return WARP_OK;
        }

        std::vector<uint32_t> block_ids;
        block_ids.reserve(global_layers * g_bps);
        for (size_t l = 0U; l < global_layers; ++l) {
            const auto& tbl = seq.global_block_tables[l];
            if (tbl.size() < (su + 1U) * g_bps) {
                return WARP_OK;
            }
            for (size_t j = 0U; j < g_bps; ++j) {
                const uint32_t id = tbl[(su * g_bps) + j];
                if (id == global_guard) {
                    return WARP_OK;
                }
                block_ids.push_back(id);
            }
        }

        for (size_t i = 0U; i < block_ids.size(); ++i) {
            if (const warp_status_t st = cache.global_arena_->retain_block(block_ids[i]);
                st != WARP_OK) {
                release_block_list(*cache.global_arena_,
                                   std::span<const uint32_t>(block_ids.data(), i));
                return st;
            }
        }

        cache.global_map_.try_emplace(hash, PrefixCache::BlockGroupEntry{
                                                .block_ids = std::move(block_ids),
                                                .pin_count = 1U,
                                                .lru_it = cache.global_lru_.end(),
                                                .in_lru = false,
                                            });
        if (seq.pinned_global_super.size() <= su) {
            seq.pinned_global_super.resize(su + 1U, std::nullopt);
        }
        seq.pinned_global_super[su] = hash;
        available_out = true;
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t publish_swa_super(PrefixCache& cache, SequenceKvState& seq,
                                                         int super_idx, PrefixHash hash,
                                                         bool& available_out) {
        available_out = false;
        const auto su = static_cast<size_t>(super_idx);
        if (su < seq.pinned_swa_super.size() && seq.pinned_swa_super[su].has_value()) {
            available_out = true;
            return WARP_OK;
        }
        if (cache.swa_map_.contains(hash)) {
            available_out = true;
            return WARP_OK;
        }
        if (cache.swa_arena_ == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        const auto swa_layers = static_cast<size_t>(cache.config_.swa_layers);
        const auto s_bps = static_cast<size_t>(cache.geometry_.swa_blocks_per_super);
        const uint32_t swa_guard = cache.swa_arena_->guard_block_id();
        if (seq.swa_block_tables.size() < swa_layers || cache.geometry_.swa_ring_blocks <= 0) {
            return WARP_OK;
        }

        std::vector<uint32_t> block_ids;
        block_ids.reserve(swa_layers * s_bps);
        for (size_t l = 0U; l < swa_layers; ++l) {
            const auto& tbl = seq.swa_block_tables[l];
            for (size_t j = 0U; j < s_bps; ++j) {
                const auto logical_b = static_cast<int>((su * s_bps) + j);
                const auto table_idx =
                    static_cast<size_t>(logical_b % cache.geometry_.swa_ring_blocks);
                if (table_idx >= seq.swa_ring_logical_blocks.size() ||
                    seq.swa_ring_logical_blocks[table_idx] != logical_b ||
                    table_idx >= tbl.size() || tbl[table_idx] == swa_guard) {
                    return WARP_OK;
                }
                block_ids.push_back(tbl[table_idx]);
            }
        }

        for (size_t i = 0U; i < block_ids.size(); ++i) {
            if (const warp_status_t st = cache.swa_arena_->retain_block(block_ids[i]);
                st != WARP_OK) {
                release_block_list(*cache.swa_arena_,
                                   std::span<const uint32_t>(block_ids.data(), i));
                return st;
            }
        }

        cache.swa_map_.try_emplace(hash, PrefixCache::BlockGroupEntry{
                                             .block_ids = std::move(block_ids),
                                             .pin_count = 1U,
                                             .lru_it = cache.swa_lru_.end(),
                                             .in_lru = false,
                                         });
        if (seq.pinned_swa_super.size() <= su) {
            seq.pinned_swa_super.resize(su + 1U, std::nullopt);
        }
        seq.pinned_swa_super[su] = hash;
        available_out = true;
        return WARP_OK;
    }
};

PrefixHash hash_prefix_super_block(PrefixHash parent, std::span<const int32_t> tokens) noexcept {
    uint64_t lo = splitmix64(parent.lo ^ 0xA0761D6478BD642FULL);
    uint64_t hi = splitmix64(parent.hi ^ 0xE7037ED1A0B428DBULL);
    for (size_t i = 0U; i < tokens.size(); ++i) {
        const auto val = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        const auto idx = static_cast<uint64_t>(i);
        lo = splitmix64(lo ^ (val + 0x9E3779B97F4A7C15ULL + (idx << 32U)));
        hi = splitmix64(hi ^ ((val * 0x94D049BB133111EBULL) ^ idx));
    }
    lo = splitmix64(lo ^ hi);
    hi = splitmix64(hi ^ lo);
    return PrefixHash{.lo = lo, .hi = hi};
}

PrefixHash hash_prefix_super_block(PrefixHash parent, std::span<const int32_t> tokens,
                                   int32_t block_start,
                                   std::span<const MediaSpanDesc> media_spans) noexcept {
    const PrefixHash base = hash_prefix_super_block(parent, tokens);
    if (media_spans.empty() || tokens.empty()) {
        return base;
    }
    const auto block_beg = static_cast<int64_t>(block_start);
    const int64_t block_end = block_beg + static_cast<int64_t>(tokens.size());
    uint64_t lo = base.lo;
    uint64_t hi = base.hi;
    bool any_overlap = false;
    for (const MediaSpanDesc& span : media_spans) {
        if (span.token_count <= 0) {
            continue;
        }
        const auto span_beg = static_cast<int64_t>(span.token_offset);
        if (const int64_t span_end = span_beg + static_cast<int64_t>(span.token_count);
            span_end <= block_beg || span_beg >= block_end) {
            continue;
        }
        any_overlap = true;
        const uint64_t meta0 = (static_cast<uint64_t>(span.kind) << 32U) ^
                               static_cast<uint64_t>(static_cast<uint32_t>(span.token_offset));
        const uint64_t meta1 =
            static_cast<uint64_t>(static_cast<uint32_t>(span.token_count)) ^ 0xD1B54A32D192ED03ULL;
        const uint64_t dims =
            (static_cast<uint64_t>(span.dim0) << 32U) ^ static_cast<uint64_t>(span.dim1);
        lo = splitmix64(lo ^ meta0 ^ span.content_hash_lo);
        hi = splitmix64(hi ^ meta1 ^ span.content_hash_hi);
        lo = splitmix64(lo ^ (span.content_hash_hi + 0x9E3779B97F4A7C15ULL) ^ dims);
        hi = splitmix64(hi ^ (span.content_hash_lo * 0x94D049BB133111EBULL) ^
                        splitmix64(dims ^ 0x9E3779B97F4A7C15ULL));
    }
    if (!any_overlap) {
        return base;
    }
    lo = splitmix64(lo ^ hi);
    hi = splitmix64(hi ^ lo);
    return PrefixHash{.lo = lo, .hi = hi};
}

PrefixCache::PrefixCache(const PrefixCacheConfig& config, KvArena* swa_arena, KvArena* global_arena)
    : config_(config), swa_arena_(swa_arena), global_arena_(global_arena),
      geometry_(compute_geometry(config)) {}

PrefixCache::~PrefixCache() noexcept {
    if (arena_valid(swa_arena_)) {
        for (const auto& [hash, entry] : swa_map_) {
            (void)hash;
            release_block_list(*swa_arena_, entry.block_ids);
        }
    }
    if (arena_valid(global_arena_)) {
        for (const auto& [hash, entry] : global_map_) {
            (void)hash;
            release_block_list(*global_arena_, entry.block_ids);
        }
    }
    swa_map_.clear();
    swa_lru_.clear();
    global_map_.clear();
    global_lru_.clear();
}

bool PrefixCache::evict_one_swa() {
    if (swa_arena_ == nullptr) {
        return false;
    }
    size_t ignored = 0U;
    return evict_one_from_lru(*swa_arena_, swa_map_, swa_lru_, swa_evictions_, ignored);
}

bool PrefixCache::evict_one_global() {
    if (global_arena_ == nullptr) {
        return false;
    }
    size_t ignored = 0U;
    PrefixHash victim{};
    const bool evicted = evict_one_from_lru(*global_arena_, global_map_, global_lru_,
                                            global_evictions_, ignored, &victim);
    if (evicted && config_.snapshot_ops.on_evicted) {
        config_.snapshot_ops.on_evicted(victim);
    }
    return evicted;
}

void PrefixCache::set_enabled(bool enabled) {
    config_.enabled = enabled;
    if (!enabled) {
        clear();
    }
}

warp_status_t PrefixCache::reconfigure(const PrefixCacheConfig& new_config) {
    if (new_config.swa_layers < 0 || new_config.global_layers < 0 ||
        (new_config.swa_layers > 0 &&
         (new_config.swa_block_tokens <= 0 || swa_arena_ == nullptr)) ||
        (new_config.global_layers > 0 &&
         (new_config.global_block_tokens <= 0 || global_arena_ == nullptr))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (swa_map_.size() != swa_lru_.size() || global_map_.size() != global_lru_.size()) {
        return WARP_ERR_BUSY;
    }
    if (const bool geometry_changed =
            (new_config.swa_layers != config_.swa_layers ||
             new_config.global_layers != config_.global_layers ||
             new_config.swa_window_size != config_.swa_window_size ||
             new_config.swa_block_tokens != config_.swa_block_tokens ||
             new_config.global_block_tokens != config_.global_block_tokens ||
             new_config.swa_ring_capacity_tokens != config_.swa_ring_capacity_tokens ||
             new_config.vision_is_causal != config_.vision_is_causal ||
             new_config.require_recurrent_snapshot != config_.require_recurrent_snapshot);
        !geometry_changed) {
        config_.snapshot_ops = new_config.snapshot_ops;
        set_enabled(new_config.enabled);
        return WARP_OK;
    }
    clear();
    config_ = new_config;
    geometry_ = compute_geometry(config_);
    return WARP_OK;
}

size_t PrefixCache::evict_until_pages_at_most(size_t max_swa_pages, size_t max_global_pages) {
    size_t total_reclaimed = 0U;
    if (arena_valid(swa_arena_) && swa_arena_->mapped_pages() > max_swa_pages) {
        const size_t need = swa_arena_->mapped_pages() - max_swa_pages;
        size_t empty = count_empty_mapped_pages(*swa_arena_);
        while (empty < need) {
            size_t newly_empty = 0U;
            if (!evict_one_from_lru(*swa_arena_, swa_map_, swa_lru_, swa_evictions_, newly_empty)) {
                break;
            }
            empty += newly_empty;
        }
        if (empty > 0U) {
            if (const auto rec = swa_arena_->reclaim_empty_pages(need); rec.ok()) {
                total_reclaimed += *rec.value;
            }
        }
    }
    if (arena_valid(global_arena_) && global_arena_->mapped_pages() > max_global_pages) {
        const size_t need = global_arena_->mapped_pages() - max_global_pages;
        size_t empty = count_empty_mapped_pages(*global_arena_);
        while (empty < need) {
            size_t newly_empty = 0U;
            PrefixHash victim{};
            if (!evict_one_from_lru(*global_arena_, global_map_, global_lru_, global_evictions_,
                                    newly_empty, &victim)) {
                break;
            }
            if (config_.snapshot_ops.on_evicted) {
                config_.snapshot_ops.on_evicted(victim);
            }
            empty += newly_empty;
        }
        if (empty > 0U) {
            if (const auto rec = global_arena_->reclaim_empty_pages(need); rec.ok()) {
                total_reclaimed += *rec.value;
            }
        }
    }
    return total_reclaimed;
}

size_t PrefixCache::evict_unpinned_pages(size_t target_pages_to_reclaim) {
    if (target_pages_to_reclaim == 0U) {
        return 0U;
    }
    size_t reclaimed = 0U;
    if (arena_valid(swa_arena_)) {
        size_t empty = count_empty_mapped_pages(*swa_arena_);
        while (empty < target_pages_to_reclaim) {
            size_t newly_empty = 0U;
            if (!evict_one_from_lru(*swa_arena_, swa_map_, swa_lru_, swa_evictions_, newly_empty)) {
                break;
            }
            empty += newly_empty;
        }
        if (empty > 0U) {
            if (const auto rec = swa_arena_->reclaim_empty_pages(target_pages_to_reclaim);
                rec.ok()) {
                reclaimed += *rec.value;
            }
        }
    }
    if (reclaimed < target_pages_to_reclaim && arena_valid(global_arena_)) {
        const size_t remaining = target_pages_to_reclaim - reclaimed;
        size_t empty = count_empty_mapped_pages(*global_arena_);
        while (empty < remaining) {
            size_t newly_empty = 0U;
            PrefixHash victim{};
            if (!evict_one_from_lru(*global_arena_, global_map_, global_lru_, global_evictions_,
                                    newly_empty, &victim)) {
                break;
            }
            if (config_.snapshot_ops.on_evicted) {
                config_.snapshot_ops.on_evicted(victim);
            }
            empty += newly_empty;
        }
        if (empty > 0U) {
            if (const auto rec = global_arena_->reclaim_empty_pages(remaining); rec.ok()) {
                reclaimed += *rec.value;
            }
        }
    }
    return reclaimed;
}

size_t PrefixCache::reclaimable_unpinned_pages() const noexcept {
    size_t total = 0U;
    if (swa_arena_ != nullptr) {
        total += count_reclaimable_pages_for_arena(*swa_arena_, swa_map_);
    }
    if (global_arena_ != nullptr) {
        total += count_reclaimable_pages_for_arena(*global_arena_, global_map_);
    }
    return total;
}

size_t PrefixCache::reclaimable_unpinned_swa_blocks() const noexcept {
    return (swa_arena_ != nullptr) ? count_reclaimable_unpinned_blocks(*swa_arena_, swa_map_) : 0U;
}

size_t PrefixCache::reclaimable_unpinned_global_blocks() const noexcept {
    return (global_arena_ != nullptr)
               ? count_reclaimable_unpinned_blocks(*global_arena_, global_map_)
               : 0U;
}

size_t PrefixCache::reclaimable_unpinned_blocks() const noexcept {
    return reclaimable_unpinned_swa_blocks() + reclaimable_unpinned_global_blocks();
}

int PrefixCache::lookup_and_pin(std::span<const int32_t> prompt_tokens, SequenceKvState& out_state,
                                std::span<const MediaSpanDesc> media_spans) {
    release_sequence(out_state);
    PrefixCacheOps::init_sequence_tables(*this, out_state);

    if (!config_.enabled || geometry_.align_tokens <= 0 ||
        prompt_tokens.size() <= static_cast<size_t>(geometry_.align_tokens)) {
        return 0;
    }

    const auto align_u = static_cast<size_t>(geometry_.align_tokens);
    const size_t max_super = (prompt_tokens.size() - 1U) / align_u;
    if (max_super == 0U) {
        return 0;
    }

    const std::vector<PrefixHash> hashes =
        compute_prefix_hashes(prompt_tokens, max_super, align_u, media_spans);
    const size_t hit_super = PrefixCacheOps::find_hit_super_count(*this, hashes, media_spans);
    if (hit_super == 0U) {
        return 0;
    }

    if (!PrefixCacheOps::pin_global_super_blocks(*this, hashes, hit_super, out_state) ||
        !PrefixCacheOps::pin_swa_super_blocks(*this, hashes, hit_super, out_state)) {
        release_sequence(out_state);
        PrefixCacheOps::init_sequence_tables(*this, out_state);
        return 0;
    }

    out_state.matched_prefix_hash = hashes[hit_super - 1U];
    return static_cast<int>(hit_super) * geometry_.align_tokens;
}

warp_status_t PrefixCache::allocate_blocks_for_range(SequenceKvState& seq, int start_pos,
                                                     int count) {
    if (start_pos < 0 || count < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return WARP_OK;
    }
    PrefixCacheOps::init_sequence_tables(*this, seq);

    if (config_.global_layers > 0 && global_arena_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const BlockRangePlan global_plan = plan_global_allocs(*this, seq, start_pos, count);
    BlockRangePlan swa_plan{};
    if (const warp_status_t st = plan_swa_allocs(*this, seq, start_pos, count, swa_plan);
        st != WARP_OK) {
        return st;
    }

    // Acquire all required blocks before mutating seq (atomic rollback on capacity exhaustion).
    std::vector<uint32_t> fresh_global;
    if (!global_plan.allocs.empty()) {
        if (const warp_status_t st = acquire_block_batch(
                *global_arena_, global_plan.allocs.size(),
                [this] { return PrefixCacheOps::acquire_global_block_with_eviction(*this); },
                fresh_global);
            st != WARP_OK) {
            return st;
        }
    }

    std::vector<uint32_t> fresh_swa;
    if (!swa_plan.allocs.empty()) {
        if (const warp_status_t st = acquire_block_batch(
                *swa_arena_, swa_plan.allocs.size(),
                [this] { return PrefixCacheOps::acquire_swa_block_with_eviction(*this); },
                fresh_swa);
            st != WARP_OK) {
            if (global_arena_ != nullptr) {
                release_block_list(*global_arena_, fresh_global);
            }
            return st;
        }
    }

    if (global_arena_ != nullptr) {
        commit_global_allocs(*global_arena_, geometry_.global_blocks_per_super, seq, global_plan,
                             fresh_global, [this, &seq](size_t super_idx) noexcept {
                                 PrefixCacheOps::unpin_global_super(*this, seq, super_idx);
                             });
    }
    if (swa_arena_ != nullptr) {
        commit_swa_allocs(*swa_arena_, geometry_, seq, swa_plan, fresh_swa,
                          [this, &seq](size_t super_idx) noexcept {
                              PrefixCacheOps::unpin_swa_super(*this, seq, super_idx);
                          });
    }

    return WARP_OK;
}

bool PrefixCache::supports_speculative_nt(int nt) const noexcept {
    if (nt < 0) {
        return false;
    }
    if (nt <= 1 || config_.swa_layers <= 0) {
        return true;
    }
    if (config_.swa_block_tokens <= 0 || geometry_.swa_ring_blocks <= 0) {
        return false;
    }
    const int64_t required = static_cast<int64_t>(std::max(0, config_.swa_window_size)) +
                             static_cast<int64_t>(nt) +
                             static_cast<int64_t>(config_.swa_block_tokens);
    const int64_t effective_ring = static_cast<int64_t>(geometry_.swa_ring_blocks) *
                                   static_cast<int64_t>(config_.swa_block_tokens);
    return static_cast<int64_t>(config_.swa_ring_capacity_tokens) >= required &&
           effective_ring >= required;
}

warp_status_t PrefixCache::allocate_speculative_range(SequenceKvState& seq, int base_kv_len, int nt,
                                                      SpeculativeKvSnapshot& out_snapshot) {
    out_snapshot = SpeculativeKvSnapshot{};
    if (base_kv_len < 0 || nt < 0 || base_kv_len > std::numeric_limits<int>::max() - nt) {
        return WARP_ERR_INVALID_ARG;
    }
    if (nt == 0) {
        out_snapshot.base_kv_len = base_kv_len;
        out_snapshot.speculative_kv_len = base_kv_len;
        out_snapshot.active = false;
        return WARP_OK;
    }
    if (!supports_speculative_nt(nt)) {
        return WARP_ERR_INVALID_ARG;
    }
    PrefixCacheOps::init_sequence_tables(*this, seq);

    SpeculativeKvSnapshot snap{};
    snap.base_kv_len = base_kv_len;
    snap.speculative_kv_len = base_kv_len + nt;
    if (config_.global_layers > 0 && !seq.global_block_tables.empty()) {
        snap.prev_global_blocks = static_cast<int>(seq.global_block_tables[0].size());
    }
    capture_swa_snapshot_slots(*this, seq, base_kv_len, nt, snap.swa_slots);

    if (const warp_status_t st = allocate_blocks_for_range(seq, base_kv_len, nt); st != WARP_OK) {
        return st;
    }

    snap.active = true;
    out_snapshot = std::move(snap);
    return WARP_OK;
}

warp_status_t PrefixCache::rollback_range(SequenceKvState& seq,
                                          const SpeculativeKvSnapshot& snapshot,
                                          int committed_kv_len) noexcept {
    if (!snapshot.active) {
        return (committed_kv_len == snapshot.base_kv_len &&
                snapshot.base_kv_len == snapshot.speculative_kv_len)
                   ? WARP_OK
                   : WARP_ERR_INVALID_ARG;
    }
    if (committed_kv_len < snapshot.base_kv_len || committed_kv_len > snapshot.speculative_kv_len) {
        return WARP_ERR_INVALID_ARG;
    }
    if (committed_kv_len == snapshot.speculative_kv_len) {
        return WARP_OK;
    }

    if (config_.global_layers > 0 && config_.global_block_tokens > 0 && global_arena_ != nullptr) {
        const int committed_global_blocks =
            ceil_div_nonneg(committed_kv_len, config_.global_block_tokens);
        const auto target_len =
            static_cast<size_t>(std::max(committed_global_blocks, snapshot.prev_global_blocks));
        rollback_global_blocks(*global_arena_, seq, target_len);
    }

    if (config_.swa_layers > 0 && config_.swa_block_tokens > 0 && geometry_.swa_ring_blocks > 0 &&
        swa_arena_ != nullptr) {
        const int committed_swa_blocks =
            ceil_div_nonneg(committed_kv_len, config_.swa_block_tokens);
        rollback_swa_ring_blocks(*swa_arena_, seq, snapshot, committed_swa_blocks);
    }

    return WARP_OK;
}

warp_status_t PrefixCache::publish_prefix_blocks(SequenceKvState& seq,
                                                 std::span<const int32_t> tokens,
                                                 int published_upto,
                                                 std::span<const MediaSpanDesc> media_spans,
                                                 PublishedPrefixInfo* out_published) {
    if (out_published != nullptr) {
        *out_published = PublishedPrefixInfo{};
    }
    if (!config_.enabled || geometry_.align_tokens <= 0 || published_upto <= 0) {
        return WARP_OK;
    }

    const int capped_tokens = std::min(published_upto, static_cast<int>(tokens.size()));
    const int raw_super = capped_tokens / geometry_.align_tokens;
    if (raw_super <= 0) {
        return WARP_OK;
    }
    const int num_super =
        config_.vision_is_causal
            ? raw_super
            : static_cast<int>(clamp_super_for_media_spans(static_cast<size_t>(raw_super),
                                                           geometry_.align_tokens, media_spans));
    if (num_super <= 0) {
        return WARP_OK;
    }

    const int aligned_tokens = num_super * geometry_.align_tokens;
    const int swa_live_start_pos = std::max(0, aligned_tokens - (config_.swa_window_size - 1));
    const int first_live_swa_super = swa_live_start_pos / geometry_.align_tokens;
    const auto align_u = static_cast<size_t>(geometry_.align_tokens);

    PrefixHash cur = kPrefixHashSeed;
    PublishedPrefixInfo last_published{};
    for (int s = 0; s < num_super; ++s) {
        const auto block_start = static_cast<int32_t>(static_cast<size_t>(s) * align_u);
        cur =
            hash_prefix_super_block(cur, tokens.subspan(static_cast<size_t>(s) * align_u, align_u),
                                    block_start, media_spans);
        bool global_avail = (config_.global_layers <= 0);
        if (config_.global_layers > 0) {
            if (const warp_status_t st =
                    PrefixCacheOps::publish_global_super(*this, seq, s, cur, global_avail);
                st != WARP_OK) {
                return st;
            }
        }
        bool swa_avail = (config_.swa_layers <= 0 || s < first_live_swa_super);
        if (config_.swa_layers > 0 && s >= first_live_swa_super) {
            if (const warp_status_t st =
                    PrefixCacheOps::publish_swa_super(*this, seq, s, cur, swa_avail);
                st != WARP_OK) {
                return st;
            }
        }
        if (global_avail && swa_avail) {
            last_published = PublishedPrefixInfo{
                .hash = cur,
                .published_tokens = (s + 1) * geometry_.align_tokens,
                .valid = true,
            };
        }
    }
    if (out_published != nullptr) {
        *out_published = last_published;
    }
    return WARP_OK;
}

void PrefixCache::release_sequence(SequenceKvState& seq) {
    seq.matched_prefix_hash.reset();
    if (global_arena_ != nullptr) {
        const uint32_t global_guard = global_arena_->guard_block_id();
        for (auto& tbl : seq.global_block_tables) {
            for (const uint32_t id : tbl) {
                if (id != global_guard) {
                    (void)global_arena_->release_block(id);
                }
            }
            tbl.clear();
        }
    }
    seq.global_block_tables.clear();

    if (swa_arena_ != nullptr) {
        const uint32_t swa_guard = swa_arena_->guard_block_id();
        for (auto& tbl : seq.swa_block_tables) {
            for (const uint32_t id : tbl) {
                if (id != swa_guard) {
                    (void)swa_arena_->release_block(id);
                }
            }
            tbl.clear();
        }
    }
    seq.swa_block_tables.clear();
    seq.swa_ring_logical_blocks.clear();

    for (size_t s = 0U; s < seq.pinned_global_super.size(); ++s) {
        PrefixCacheOps::unpin_global_super(*this, seq, s);
    }
    seq.pinned_global_super.clear();

    for (size_t s = 0U; s < seq.pinned_swa_super.size(); ++s) {
        PrefixCacheOps::unpin_swa_super(*this, seq, s);
    }
    seq.pinned_swa_super.clear();
}

void PrefixCache::clear() {
    while (!swa_lru_.empty()) {
        (void)evict_one_swa();
    }
    while (!global_lru_.empty()) {
        (void)evict_one_global();
    }
    if (arena_valid(swa_arena_)) {
        (void)swa_arena_->reclaim_empty_pages();
    }
    if (arena_valid(global_arena_)) {
        (void)global_arena_->reclaim_empty_pages();
    }
}

PrefixCacheStats PrefixCache::stats() const noexcept {
    PrefixCacheStats out{};
    out.global_cached_groups = global_map_.size();
    out.global_lru_groups = global_lru_.size();
    out.global_pinned_groups = global_map_.size() - global_lru_.size();
    out.swa_cached_groups = swa_map_.size();
    out.swa_lru_groups = swa_lru_.size();
    out.swa_pinned_groups = swa_map_.size() - swa_lru_.size();
    out.swa_pinned_blocks = count_pinned_blocks(swa_map_);
    out.global_pinned_blocks = count_pinned_blocks(global_map_);
    out.pinned_blocks = out.swa_pinned_blocks + out.global_pinned_blocks;
    out.swa_evictions = swa_evictions_;
    out.global_evictions = global_evictions_;
    return out;
}

} // namespace warp::scheduler
