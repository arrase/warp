#include "warp/scheduler/prefix_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

void release_block_list(KvArena& arena, std::span<const uint32_t> blocks) noexcept {
    for (const uint32_t block_id : blocks) {
        (void)arena.release_block(block_id);
    }
}

} // namespace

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

PrefixCache::PrefixCache(const PrefixCacheConfig& config, KvArena& swa_arena, KvArena& global_arena)
    : config_(config), swa_arena_(swa_arena), global_arena_(global_arena),
      align_tokens_(compute_align_tokens(config)) {
    if (config_.swa_layers > 0 && config_.swa_block_tokens > 0) {
        swa_blocks_per_super_ = align_tokens_ / config_.swa_block_tokens;
        if (config_.swa_paging_mode == SwaPagingMode::StaticRingCow &&
            config_.swa_ring_capacity_tokens > 0) {
            swa_ring_blocks_ = config_.swa_ring_capacity_tokens / config_.swa_block_tokens;
        }
    }
    if (config_.global_layers > 0 && config_.global_block_tokens > 0) {
        global_blocks_per_super_ = align_tokens_ / config_.global_block_tokens;
    }
}

PrefixCache::~PrefixCache() noexcept {
    if (swa_arena_.valid()) {
        for (const auto& [hash, entry] : swa_map_) {
            (void)hash;
            release_block_list(swa_arena_, entry.block_ids);
        }
    }
    if (global_arena_.valid()) {
        for (const auto& [hash, entry] : global_map_) {
            (void)hash;
            release_block_list(global_arena_, entry.block_ids);
        }
    }
    swa_map_.clear();
    swa_lru_.clear();
    global_map_.clear();
    global_lru_.clear();
}

void PrefixCache::init_sequence_tables(SequenceKvState& seq) const {
    const auto swa_layers = static_cast<size_t>(std::max(0, config_.swa_layers));
    const auto global_layers = static_cast<size_t>(std::max(0, config_.global_layers));
    seq.global_block_tables.resize(global_layers);
    seq.swa_block_tables.resize(swa_layers);
    if (config_.swa_paging_mode == SwaPagingMode::StaticRingCow && swa_ring_blocks_ > 0 &&
        swa_layers > 0U) {
        const auto ring_len = static_cast<size_t>(swa_ring_blocks_);
        const uint32_t swa_guard = swa_arena_.guard_block_id();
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

void PrefixCache::unpin_global_super(SequenceKvState& seq, size_t super_idx) noexcept {
    if (super_idx >= seq.pinned_global_super.size() ||
        !seq.pinned_global_super[super_idx].has_value()) {
        return;
    }
    const PrefixHash hash = *seq.pinned_global_super[super_idx];
    seq.pinned_global_super[super_idx].reset();
    const auto it = global_map_.find(hash);
    if (it == global_map_.end() || it->second.pin_count == 0U) {
        return;
    }
    --it->second.pin_count;
    if (it->second.pin_count == 0U && !it->second.in_lru) {
        global_lru_.push_front(hash);
        it->second.lru_it = global_lru_.begin();
        it->second.in_lru = true;
    }
}

void PrefixCache::unpin_swa_super(SequenceKvState& seq, size_t super_idx) noexcept {
    if (super_idx >= seq.pinned_swa_super.size() || !seq.pinned_swa_super[super_idx].has_value()) {
        return;
    }
    const PrefixHash hash = *seq.pinned_swa_super[super_idx];
    seq.pinned_swa_super[super_idx].reset();
    const auto it = swa_map_.find(hash);
    if (it == swa_map_.end() || it->second.pin_count == 0U) {
        return;
    }
    --it->second.pin_count;
    if (it->second.pin_count == 0U && !it->second.in_lru) {
        swa_lru_.push_front(hash);
        it->second.lru_it = swa_lru_.begin();
        it->second.in_lru = true;
    }
}

bool PrefixCache::evict_one_swa() {
    if (swa_lru_.empty()) {
        return false;
    }
    const PrefixHash victim = swa_lru_.back();
    swa_lru_.pop_back();
    const auto it = swa_map_.find(victim);
    if (it != swa_map_.end()) {
        release_block_list(swa_arena_, it->second.block_ids);
        swa_map_.erase(it);
        ++swa_evictions_;
    }
    return true;
}

bool PrefixCache::evict_one_global() {
    if (global_lru_.empty()) {
        return false;
    }
    const PrefixHash victim = global_lru_.back();
    global_lru_.pop_back();
    const auto it = global_map_.find(victim);
    if (it != global_map_.end()) {
        release_block_list(global_arena_, it->second.block_ids);
        global_map_.erase(it);
        ++global_evictions_;
    }
    return true;
}

VmmOutcome<uint32_t> PrefixCache::acquire_swa_block_with_eviction() {
    auto out = swa_arena_.acquire_block();
    while (!out.ok() &&
           (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
        if (evict_one_swa()) {
            out = swa_arena_.acquire_block();
            if (out.ok()) {
                return out;
            }
            (void)swa_arena_.reclaim_empty_pages();
            out = swa_arena_.acquire_block();
            continue;
        }
        if (evict_one_global()) {
            (void)global_arena_.reclaim_empty_pages();
            out = swa_arena_.acquire_block();
            continue;
        }
        break;
    }
    return out;
}

VmmOutcome<uint32_t> PrefixCache::acquire_global_block_with_eviction() {
    auto out = global_arena_.acquire_block();
    while (!out.ok() &&
           (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
        if (evict_one_swa()) {
            (void)swa_arena_.reclaim_empty_pages();
            out = global_arena_.acquire_block();
            continue;
        }
        if (evict_one_global()) {
            out = global_arena_.acquire_block();
            if (out.ok()) {
                return out;
            }
            (void)global_arena_.reclaim_empty_pages();
            out = global_arena_.acquire_block();
            continue;
        }
        break;
    }
    return out;
}

int PrefixCache::lookup_and_pin(std::span<const int32_t> prompt_tokens,
                                SequenceKvState& out_state) {
    release_sequence(out_state);
    init_sequence_tables(out_state);

    if (!config_.enabled || align_tokens_ <= 0 ||
        prompt_tokens.size() <= static_cast<size_t>(align_tokens_)) {
        return 0;
    }

    const auto align_u = static_cast<size_t>(align_tokens_);
    const size_t max_super = (prompt_tokens.size() - 1U) / align_u;
    if (max_super == 0U) {
        return 0;
    }

    std::vector<PrefixHash> hashes;
    hashes.reserve(max_super);
    PrefixHash cur = kPrefixHashSeed;
    for (size_t s = 0U; s < max_super; ++s) {
        cur = hash_prefix_super_block(cur, prompt_tokens.subspan(s * align_u, align_u));
        hashes.push_back(cur);
    }

    // Step 4: Global left-to-right scan for largest contiguous prefix L_full.
    size_t full_super = max_super;
    if (config_.global_layers > 0) {
        full_super = 0U;
        while (full_super < max_super && global_map_.contains(hashes[full_super])) {
            ++full_super;
        }
    }
    if (full_super == 0U) {
        return 0;
    }

    // Step 5: SWA right-to-left scan rejecting any L_hit with evicted trailing SWA holes.
    size_t hit_super = full_super;
    if (config_.swa_layers > 0) {
        std::vector<int> swa_run(full_super, 0);
        int run = 0;
        for (size_t s = 0U; s < full_super; ++s) {
            if (swa_map_.contains(hashes[s])) {
                ++run;
            } else {
                run = 0;
            }
            swa_run[s] = run;
        }
        hit_super = 0U;
        for (size_t k = full_super; k >= 1U; --k) {
            const int cand_tokens = static_cast<int>(k) * align_tokens_;
            const int live_start_pos = std::max(0, cand_tokens - (config_.swa_window_size - 1));
            const int first_live_super = live_start_pos / align_tokens_;
            const int required_super = static_cast<int>(k) - first_live_super;
            if (swa_run[k - 1U] >= required_super) {
                hit_super = k;
                break;
            }
        }
    }
    if (hit_super == 0U) {
        return 0;
    }

    const int hit_tokens = static_cast<int>(hit_super) * align_tokens_;

    // Step 6 & 7: Pin matched Global super-blocks [0, L_hit).
    if (config_.global_layers > 0) {
        const auto global_layers = static_cast<size_t>(config_.global_layers);
        const auto g_bps = static_cast<size_t>(global_blocks_per_super_);
        const uint32_t global_guard = global_arena_.guard_block_id();
        out_state.pinned_global_super.assign(hit_super, std::nullopt);
        for (size_t l = 0U; l < global_layers; ++l) {
            out_state.global_block_tables[l].assign(hit_super * g_bps, global_guard);
        }
        for (size_t s = 0U; s < hit_super; ++s) {
            auto& entry = global_map_.at(hashes[s]);
            if (entry.pin_count == 0U && entry.in_lru) {
                global_lru_.erase(entry.lru_it);
                entry.in_lru = false;
            }
            ++entry.pin_count;
            out_state.pinned_global_super[s] = hashes[s];
            for (size_t l = 0U; l < global_layers; ++l) {
                for (size_t j = 0U; j < g_bps; ++j) {
                    const uint32_t block_id = entry.block_ids[(l * g_bps) + j];
                    if (global_arena_.retain_block(block_id) != WARP_OK) {
                        release_sequence(out_state);
                        init_sequence_tables(out_state);
                        return 0;
                    }
                    out_state.global_block_tables[l][(s * g_bps) + j] = block_id;
                }
            }
        }
    }

    // Step 6 & 7: Pin matched SWA super-blocks covering [max(0, L_hit - (W - 1)), L_hit).
    if (config_.swa_layers > 0) {
        const auto swa_layers = static_cast<size_t>(config_.swa_layers);
        const auto s_bps = static_cast<size_t>(swa_blocks_per_super_);
        const int live_start_pos = std::max(0, hit_tokens - (config_.swa_window_size - 1));
        const auto first_live_super = static_cast<size_t>(live_start_pos / align_tokens_);
        const uint32_t swa_guard = swa_arena_.guard_block_id();

        out_state.pinned_swa_super.assign(hit_super, std::nullopt);
        if (config_.swa_paging_mode == SwaPagingMode::DynamicLinear) {
            for (size_t l = 0U; l < swa_layers; ++l) {
                out_state.swa_block_tables[l].assign(hit_super * s_bps, swa_guard);
            }
            out_state.swa_retired_blocks = static_cast<int>(first_live_super * s_bps);
        }

        for (size_t s = first_live_super; s < hit_super; ++s) {
            auto& entry = swa_map_.at(hashes[s]);
            if (entry.pin_count == 0U && entry.in_lru) {
                swa_lru_.erase(entry.lru_it);
                entry.in_lru = false;
            }
            ++entry.pin_count;
            out_state.pinned_swa_super[s] = hashes[s];
            for (size_t l = 0U; l < swa_layers; ++l) {
                for (size_t j = 0U; j < s_bps; ++j) {
                    const uint32_t block_id = entry.block_ids[(l * s_bps) + j];
                    if (swa_arena_.retain_block(block_id) != WARP_OK) {
                        release_sequence(out_state);
                        init_sequence_tables(out_state);
                        return 0;
                    }
                    const int logical_b = static_cast<int>((s * s_bps) + j);
                    if (config_.swa_paging_mode == SwaPagingMode::DynamicLinear) {
                        out_state.swa_block_tables[l][static_cast<size_t>(logical_b)] = block_id;
                    } else {
                        const auto ring_idx = static_cast<size_t>(logical_b % swa_ring_blocks_);
                        out_state.swa_block_tables[l][ring_idx] = block_id;
                        out_state.swa_ring_logical_blocks[ring_idx] = logical_b;
                    }
                }
            }
        }
    }

    return hit_tokens;
}

warp_status_t PrefixCache::allocate_blocks_for_range(SequenceKvState& seq, int start_pos,
                                                     int count) {
    if (start_pos < 0 || count < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return WARP_OK;
    }
    init_sequence_tables(seq);

    const uint32_t global_guard = global_arena_.guard_block_id();
    const uint32_t swa_guard = swa_arena_.guard_block_id();

    std::vector<PlannedSlotAlloc> global_allocs;
    int first_gb = 0;
    int last_gb = -1;
    if (config_.global_layers > 0 && config_.global_block_tokens > 0) {
        first_gb = start_pos / config_.global_block_tokens;
        last_gb = (start_pos + count - 1) / config_.global_block_tokens;
        for (int b = first_gb; b <= last_gb; ++b) {
            const auto bu = static_cast<size_t>(b);
            for (int l = 0; l < config_.global_layers; ++l) {
                const auto& tbl = seq.global_block_tables[static_cast<size_t>(l)];
                const uint32_t cur = (bu < tbl.size()) ? tbl[bu] : global_guard;
                if (cur == global_guard) {
                    global_allocs.push_back(PlannedSlotAlloc{
                        .layer = l,
                        .table_idx = b,
                        .prev_logical = -1,
                        .is_cow = false,
                    });
                } else if (global_arena_.ref_count(cur) > 1U) {
                    global_allocs.push_back(PlannedSlotAlloc{
                        .layer = l,
                        .table_idx = b,
                        .prev_logical = b,
                        .is_cow = true,
                    });
                }
            }
        }
    }

    std::vector<PlannedSlotAlloc> swa_allocs;
    int first_sb = 0;
    int last_sb = -1;
    if (config_.swa_layers > 0 && config_.swa_block_tokens > 0) {
        first_sb = start_pos / config_.swa_block_tokens;
        last_sb = (start_pos + count - 1) / config_.swa_block_tokens;
        if (config_.swa_paging_mode == SwaPagingMode::StaticRingCow &&
            (swa_ring_blocks_ <= 0 || (last_sb - first_sb + 1) > swa_ring_blocks_)) {
            return WARP_ERR_INVALID_ARG;
        }
        for (int b = first_sb; b <= last_sb; ++b) {
            const int table_idx = (config_.swa_paging_mode == SwaPagingMode::StaticRingCow)
                                      ? (b % swa_ring_blocks_)
                                      : b;
            const auto tu = static_cast<size_t>(table_idx);
            const int prev_logical = (config_.swa_paging_mode == SwaPagingMode::StaticRingCow)
                                         ? seq.swa_ring_logical_blocks[tu]
                                         : b;
            for (int l = 0; l < config_.swa_layers; ++l) {
                const auto& tbl = seq.swa_block_tables[static_cast<size_t>(l)];
                const uint32_t cur = (tu < tbl.size()) ? tbl[tu] : swa_guard;
                if (cur == swa_guard) {
                    swa_allocs.push_back(PlannedSlotAlloc{
                        .layer = l,
                        .table_idx = table_idx,
                        .prev_logical = prev_logical,
                        .is_cow = false,
                    });
                } else if (swa_arena_.ref_count(cur) > 1U) {
                    swa_allocs.push_back(PlannedSlotAlloc{
                        .layer = l,
                        .table_idx = table_idx,
                        .prev_logical = prev_logical,
                        .is_cow = true,
                    });
                }
            }
        }
    }

    // Acquire all required blocks before mutating seq (atomic rollback on capacity exhaustion).
    std::vector<uint32_t> fresh_global;
    fresh_global.reserve(global_allocs.size());
    for (size_t i = 0U; i < global_allocs.size(); ++i) {
        auto blk = acquire_global_block_with_eviction();
        if (!blk.ok()) {
            release_block_list(global_arena_, fresh_global);
            return blk.status;
        }
        fresh_global.push_back(*blk.value);
    }

    std::vector<uint32_t> fresh_swa;
    fresh_swa.reserve(swa_allocs.size());
    for (size_t i = 0U; i < swa_allocs.size(); ++i) {
        auto blk = acquire_swa_block_with_eviction();
        if (!blk.ok()) {
            release_block_list(swa_arena_, fresh_swa);
            release_block_list(global_arena_, fresh_global);
            return blk.status;
        }
        fresh_swa.push_back(*blk.value);
    }

    // Commit Global allocations.
    if (last_gb >= first_gb) {
        const auto required_len = static_cast<size_t>(last_gb) + 1U;
        for (auto& tbl : seq.global_block_tables) {
            if (tbl.size() < required_len) {
                tbl.resize(required_len, global_guard);
            }
        }
        for (size_t i = 0U; i < global_allocs.size(); ++i) {
            const PlannedSlotAlloc& alloc = global_allocs[i];
            uint32_t& slot = seq.global_block_tables[static_cast<size_t>(alloc.layer)]
                                                    [static_cast<size_t>(alloc.table_idx)];
            if (slot != global_guard) {
                if (alloc.prev_logical >= 0 && global_blocks_per_super_ > 0) {
                    unpin_global_super(
                        seq, static_cast<size_t>(alloc.prev_logical / global_blocks_per_super_));
                }
                (void)global_arena_.release_block(slot);
                if (alloc.is_cow) {
                    ++seq.cow_reallocations;
                }
            }
            slot = fresh_global[i];
        }
    }

    // Commit SWA allocations.
    if (last_sb >= first_sb) {
        if (config_.swa_paging_mode == SwaPagingMode::DynamicLinear) {
            const auto required_len = static_cast<size_t>(last_sb) + 1U;
            for (auto& tbl : seq.swa_block_tables) {
                if (tbl.size() < required_len) {
                    tbl.resize(required_len, swa_guard);
                }
            }
        } else {
            for (int b = first_sb; b <= last_sb; ++b) {
                const auto tu = static_cast<size_t>(b % swa_ring_blocks_);
                const int prev_logical = seq.swa_ring_logical_blocks[tu];
                if (prev_logical >= 0 && prev_logical != b && swa_blocks_per_super_ > 0) {
                    unpin_swa_super(seq, static_cast<size_t>(prev_logical / swa_blocks_per_super_));
                }
            }
        }

        for (size_t i = 0U; i < swa_allocs.size(); ++i) {
            const PlannedSlotAlloc& alloc = swa_allocs[i];
            uint32_t& slot = seq.swa_block_tables[static_cast<size_t>(alloc.layer)]
                                                 [static_cast<size_t>(alloc.table_idx)];
            if (slot != swa_guard) {
                if (alloc.prev_logical >= 0 && swa_blocks_per_super_ > 0) {
                    unpin_swa_super(
                        seq, static_cast<size_t>(alloc.prev_logical / swa_blocks_per_super_));
                }
                (void)swa_arena_.release_block(slot);
                if (alloc.is_cow) {
                    ++seq.cow_reallocations;
                }
            }
            slot = fresh_swa[i];
        }

        if (config_.swa_paging_mode == SwaPagingMode::StaticRingCow) {
            for (int b = first_sb; b <= last_sb; ++b) {
                seq.swa_ring_logical_blocks[static_cast<size_t>(b % swa_ring_blocks_)] = b;
            }
        }
    }

    return WARP_OK;
}

void PrefixCache::retire_expired_swa_blocks(SequenceKvState& seq, int current_kv_len,
                                            int active_chunk_len) {
    if (config_.swa_paging_mode != SwaPagingMode::DynamicLinear || config_.swa_layers <= 0 ||
        config_.swa_block_tokens <= 0 || seq.swa_block_tables.empty()) {
        return;
    }

    const int cutoff_pos = current_kv_len - active_chunk_len - (config_.swa_window_size - 1);
    if (cutoff_pos <= 0) {
        return;
    }
    const int retire_end_block = cutoff_pos / config_.swa_block_tokens;
    const int num_blocks = static_cast<int>(seq.swa_block_tables[0].size());
    const int clamped_end = std::min(retire_end_block, num_blocks);
    if (clamped_end <= seq.swa_retired_blocks) {
        return;
    }

    const uint32_t swa_guard = swa_arena_.guard_block_id();
    for (int b = seq.swa_retired_blocks; b < clamped_end; ++b) {
        const auto bu = static_cast<size_t>(b);
        for (auto& layer_tbl : seq.swa_block_tables) {
            if (bu < layer_tbl.size() && layer_tbl[bu] != swa_guard) {
                (void)swa_arena_.release_block(layer_tbl[bu]);
                layer_tbl[bu] = swa_guard;
            }
        }
    }
    seq.swa_retired_blocks = clamped_end;

    if (swa_blocks_per_super_ > 0) {
        const auto retired_supers = static_cast<size_t>(clamped_end / swa_blocks_per_super_);
        const size_t limit = std::min(retired_supers, seq.pinned_swa_super.size());
        for (size_t s = 0U; s < limit; ++s) {
            unpin_swa_super(seq, s);
        }
    }
}

warp_status_t PrefixCache::publish_global_super(SequenceKvState& seq, int super_idx,
                                                PrefixHash hash) {
    const auto su = static_cast<size_t>(super_idx);
    if (su < seq.pinned_global_super.size() && seq.pinned_global_super[su].has_value()) {
        return WARP_OK;
    }
    if (global_map_.contains(hash)) {
        return WARP_OK;
    }

    const auto global_layers = static_cast<size_t>(config_.global_layers);
    const auto g_bps = static_cast<size_t>(global_blocks_per_super_);
    const uint32_t global_guard = global_arena_.guard_block_id();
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
        if (const warp_status_t st = global_arena_.retain_block(block_ids[i]); st != WARP_OK) {
            release_block_list(global_arena_, std::span<const uint32_t>(block_ids.data(), i));
            return st;
        }
    }

    global_map_.emplace(hash, BlockGroupEntry{
                                  .block_ids = std::move(block_ids),
                                  .pin_count = 1U,
                                  .lru_it = global_lru_.end(),
                                  .in_lru = false,
                              });
    if (seq.pinned_global_super.size() <= su) {
        seq.pinned_global_super.resize(su + 1U, std::nullopt);
    }
    seq.pinned_global_super[su] = hash;
    return WARP_OK;
}

warp_status_t PrefixCache::publish_swa_super(SequenceKvState& seq, int super_idx, PrefixHash hash) {
    const auto su = static_cast<size_t>(super_idx);
    if (su < seq.pinned_swa_super.size() && seq.pinned_swa_super[su].has_value()) {
        return WARP_OK;
    }
    if (swa_map_.contains(hash)) {
        return WARP_OK;
    }

    const auto swa_layers = static_cast<size_t>(config_.swa_layers);
    const auto s_bps = static_cast<size_t>(swa_blocks_per_super_);
    const uint32_t swa_guard = swa_arena_.guard_block_id();
    if (seq.swa_block_tables.size() < swa_layers) {
        return WARP_OK;
    }

    std::vector<uint32_t> block_ids;
    block_ids.reserve(swa_layers * s_bps);
    for (size_t l = 0U; l < swa_layers; ++l) {
        const auto& tbl = seq.swa_block_tables[l];
        for (size_t j = 0U; j < s_bps; ++j) {
            const int logical_b = static_cast<int>((su * s_bps) + j);
            auto table_idx = static_cast<size_t>(logical_b);
            if (config_.swa_paging_mode == SwaPagingMode::StaticRingCow) {
                if (swa_ring_blocks_ <= 0) {
                    return WARP_OK;
                }
                table_idx = static_cast<size_t>(logical_b % swa_ring_blocks_);
                if (table_idx >= seq.swa_ring_logical_blocks.size() ||
                    seq.swa_ring_logical_blocks[table_idx] != logical_b) {
                    return WARP_OK;
                }
            }
            if (table_idx >= tbl.size() || tbl[table_idx] == swa_guard) {
                return WARP_OK;
            }
            block_ids.push_back(tbl[table_idx]);
        }
    }

    for (size_t i = 0U; i < block_ids.size(); ++i) {
        if (const warp_status_t st = swa_arena_.retain_block(block_ids[i]); st != WARP_OK) {
            release_block_list(swa_arena_, std::span<const uint32_t>(block_ids.data(), i));
            return st;
        }
    }

    swa_map_.emplace(hash, BlockGroupEntry{
                               .block_ids = std::move(block_ids),
                               .pin_count = 1U,
                               .lru_it = swa_lru_.end(),
                               .in_lru = false,
                           });
    if (seq.pinned_swa_super.size() <= su) {
        seq.pinned_swa_super.resize(su + 1U, std::nullopt);
    }
    seq.pinned_swa_super[su] = hash;
    return WARP_OK;
}

warp_status_t PrefixCache::publish_prefix_blocks(SequenceKvState& seq,
                                                 std::span<const int32_t> tokens,
                                                 int published_upto) {
    if (!config_.enabled || align_tokens_ <= 0 || published_upto <= 0) {
        return WARP_OK;
    }

    const int capped_tokens = std::min(published_upto, static_cast<int>(tokens.size()));
    const int num_super = capped_tokens / align_tokens_;
    if (num_super <= 0) {
        return WARP_OK;
    }

    const int aligned_tokens = num_super * align_tokens_;
    const int swa_live_start_pos = std::max(0, aligned_tokens - (config_.swa_window_size - 1));
    const int first_live_swa_super = swa_live_start_pos / align_tokens_;
    const auto align_u = static_cast<size_t>(align_tokens_);

    PrefixHash cur = kPrefixHashSeed;
    for (int s = 0; s < num_super; ++s) {
        cur =
            hash_prefix_super_block(cur, tokens.subspan(static_cast<size_t>(s) * align_u, align_u));
        if (config_.global_layers > 0) {
            if (const warp_status_t st = publish_global_super(seq, s, cur); st != WARP_OK) {
                return st;
            }
        }
        if (config_.swa_layers > 0 && s >= first_live_swa_super) {
            if (const warp_status_t st = publish_swa_super(seq, s, cur); st != WARP_OK) {
                return st;
            }
        }
    }
    return WARP_OK;
}

void PrefixCache::release_sequence(SequenceKvState& seq) {
    const uint32_t global_guard = global_arena_.guard_block_id();
    for (auto& tbl : seq.global_block_tables) {
        for (const uint32_t id : tbl) {
            if (id != global_guard) {
                (void)global_arena_.release_block(id);
            }
        }
        tbl.clear();
    }
    seq.global_block_tables.clear();

    const uint32_t swa_guard = swa_arena_.guard_block_id();
    for (auto& tbl : seq.swa_block_tables) {
        for (const uint32_t id : tbl) {
            if (id != swa_guard) {
                (void)swa_arena_.release_block(id);
            }
        }
        tbl.clear();
    }
    seq.swa_block_tables.clear();
    seq.swa_ring_logical_blocks.clear();
    seq.swa_retired_blocks = 0;

    for (size_t s = 0U; s < seq.pinned_global_super.size(); ++s) {
        unpin_global_super(seq, s);
    }
    seq.pinned_global_super.clear();

    for (size_t s = 0U; s < seq.pinned_swa_super.size(); ++s) {
        unpin_swa_super(seq, s);
    }
    seq.pinned_swa_super.clear();
}

void PrefixCache::clear() {
    while (evict_one_swa()) {
    }
    while (evict_one_global()) {
    }
    if (swa_arena_.valid()) {
        (void)swa_arena_.reclaim_empty_pages();
    }
    if (global_arena_.valid()) {
        (void)global_arena_.reclaim_empty_pages();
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
    out.swa_evictions = swa_evictions_;
    out.global_evictions = global_evictions_;
    return out;
}

} // namespace warp::scheduler
