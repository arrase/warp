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

struct BlockRangePlan {
    int first_block = 0;
    int last_block = -1;
    std::vector<PlannedSlotAlloc> allocs;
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

[[nodiscard]] std::vector<PrefixHash> compute_prefix_hashes(std::span<const int32_t> prompt_tokens,
                                                            size_t max_super, size_t align_u) {
    std::vector<PrefixHash> hashes;
    hashes.reserve(max_super);
    PrefixHash cur = kPrefixHashSeed;
    for (size_t s = 0U; s < max_super; ++s) {
        cur = hash_prefix_super_block(cur, prompt_tokens.subspan(s * align_u, align_u));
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
    if (config.global_layers <= 0 || config.global_block_tokens <= 0) {
        return plan;
    }
    plan.first_block = start_pos / config.global_block_tokens;
    plan.last_block = (start_pos + count - 1) / config.global_block_tokens;
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        append_block_slot_allocs(cache.global_arena(), seq.global_block_tables, b, b, plan.allocs);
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
        append_block_slot_allocs(cache.swa_arena(), seq.swa_block_tables, table_idx, prev_logical,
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
void commit_global_allocs(PrefixCache& cache, SequenceKvState& seq, const BlockRangePlan& plan,
                          std::span<const uint32_t> fresh_global, const UnpinFn& unpin_global) {
    if (plan.last_block < plan.first_block) {
        return;
    }
    KvArena& global_arena = cache.global_arena();
    const uint32_t global_guard = global_arena.guard_block_id();
    const auto required_len = static_cast<size_t>(plan.last_block) + 1U;
    for (auto& tbl : seq.global_block_tables) {
        if (tbl.size() < required_len) {
            tbl.resize(required_len, global_guard);
        }
    }
    seq.cow_reallocations +=
        apply_slot_allocs(global_arena, seq.global_block_tables, cache.global_blocks_per_super(),
                          plan.allocs, fresh_global, unpin_global);
}

template <typename UnpinFn>
void commit_swa_allocs(PrefixCache& cache, SequenceKvState& seq, const BlockRangePlan& plan,
                       std::span<const uint32_t> fresh_swa, const UnpinFn& unpin_swa) {
    if (plan.last_block < plan.first_block) {
        return;
    }
    const int ring_blocks = cache.swa_ring_blocks();
    const int blocks_per_super = cache.swa_blocks_per_super();
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        if (const int prev_logical =
                seq.swa_ring_logical_blocks[static_cast<size_t>(b % ring_blocks)];
            prev_logical >= 0 && prev_logical != b && blocks_per_super > 0) {
            unpin_swa(static_cast<size_t>(prev_logical / blocks_per_super));
        }
    }
    seq.cow_reallocations += apply_slot_allocs(cache.swa_arena(), seq.swa_block_tables,
                                               blocks_per_super, plan.allocs, fresh_swa, unpin_swa);
    for (int b = plan.first_block; b <= plan.last_block; ++b) {
        seq.swa_ring_logical_blocks[static_cast<size_t>(b % ring_blocks)] = b;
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
        if (config_.swa_ring_capacity_tokens > 0) {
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
    if (swa_ring_blocks_ > 0 && swa_layers > 0U) {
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
    if (const auto it = swa_map_.find(victim); it != swa_map_.end()) {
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
    if (const auto it = global_map_.find(victim); it != global_map_.end()) {
        release_block_list(global_arena_, it->second.block_ids);
        global_map_.erase(it);
        ++global_evictions_;
    }
    return true;
}

VmmOutcome<uint32_t> PrefixCache::acquire_swa_block_with_eviction() {
    auto out = swa_arena_.acquire_block();
    if (!out.ok() &&
        (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
        if (global_arena_.valid()) {
            (void)global_arena_.reclaim_empty_pages();
        }
        out = swa_arena_.acquire_block();
    }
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
    if (!out.ok() &&
        (out.status == WARP_REFUSED_CAPACITY || out.status == WARP_ERR_OUT_OF_MEMORY)) {
        if (swa_arena_.valid()) {
            (void)swa_arena_.reclaim_empty_pages();
        }
        out = global_arena_.acquire_block();
    }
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

size_t PrefixCache::find_swa_hit_super(std::span<const PrefixHash> hashes,
                                       size_t full_super) const {
    std::vector swa_run(full_super, 0);
    int run = 0;
    for (size_t s = 0U; s < full_super; ++s) {
        if (swa_map_.contains(hashes[s])) {
            ++run;
        } else {
            run = 0;
        }
        swa_run[s] = run;
    }
    for (size_t k = full_super; k >= 1U; --k) {
        const int cand_tokens = static_cast<int>(k) * align_tokens_;
        const int live_start_pos = std::max(0, cand_tokens - (config_.swa_window_size - 1));
        const int first_live_super = live_start_pos / align_tokens_;
        const int required_super = static_cast<int>(k) - first_live_super;
        if (swa_run[k - 1U] >= required_super) {
            return k;
        }
    }
    return 0U;
}

size_t PrefixCache::find_hit_super_count(std::span<const PrefixHash> hashes) const {
    size_t full_super = hashes.size();
    if (config_.global_layers > 0) {
        full_super = 0U;
        while (full_super < hashes.size() && global_map_.contains(hashes[full_super])) {
            ++full_super;
        }
    }
    if (full_super == 0U || config_.swa_layers <= 0) {
        return full_super;
    }
    return find_swa_hit_super(hashes, full_super);
}

bool PrefixCache::pin_global_super_blocks(std::span<const PrefixHash> hashes, size_t hit_super,
                                          SequenceKvState& out_state) {
    if (config_.global_layers <= 0) {
        return true;
    }
    const auto g_bps = static_cast<size_t>(global_blocks_per_super_);
    const uint32_t global_guard = global_arena_.guard_block_id();
    out_state.pinned_global_super.assign(hit_super, std::nullopt);
    for (auto& tbl : out_state.global_block_tables) {
        tbl.assign(hit_super * g_bps, global_guard);
    }
    for (size_t s = 0U; s < hit_super; ++s) {
        auto& entry = global_map_.at(hashes[s]);
        if (entry.pin_count == 0U && entry.in_lru) {
            global_lru_.erase(entry.lru_it);
            entry.in_lru = false;
        }
        ++entry.pin_count;
        out_state.pinned_global_super[s] = hashes[s];
        if (!retain_global_super_blocks(global_arena_, entry.block_ids, s, g_bps,
                                        out_state.global_block_tables)) {
            return false;
        }
    }
    return true;
}

bool PrefixCache::pin_swa_super_blocks(std::span<const PrefixHash> hashes, size_t hit_super,
                                       SequenceKvState& out_state) {
    if (config_.swa_layers <= 0 || swa_ring_blocks_ <= 0) {
        return true;
    }
    const auto s_bps = static_cast<size_t>(swa_blocks_per_super_);
    const int hit_tokens = static_cast<int>(hit_super) * align_tokens_;
    const int live_start_pos = std::max(0, hit_tokens - (config_.swa_window_size - 1));
    const auto first_live_super = static_cast<size_t>(live_start_pos / align_tokens_);

    out_state.pinned_swa_super.assign(hit_super, std::nullopt);
    for (size_t s = first_live_super; s < hit_super; ++s) {
        auto& entry = swa_map_.at(hashes[s]);
        if (entry.pin_count == 0U && entry.in_lru) {
            swa_lru_.erase(entry.lru_it);
            entry.in_lru = false;
        }
        ++entry.pin_count;
        out_state.pinned_swa_super[s] = hashes[s];
        if (!retain_swa_super_blocks(swa_arena_, entry.block_ids, s, s_bps, swa_ring_blocks_,
                                     out_state)) {
            return false;
        }
    }
    return true;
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

    const std::vector<PrefixHash> hashes = compute_prefix_hashes(prompt_tokens, max_super, align_u);
    const size_t hit_super = find_hit_super_count(hashes);
    if (hit_super == 0U) {
        return 0;
    }

    if (!pin_global_super_blocks(hashes, hit_super, out_state) ||
        !pin_swa_super_blocks(hashes, hit_super, out_state)) {
        release_sequence(out_state);
        init_sequence_tables(out_state);
        return 0;
    }

    return static_cast<int>(hit_super) * align_tokens_;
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

    const BlockRangePlan global_plan = plan_global_allocs(*this, seq, start_pos, count);
    BlockRangePlan swa_plan{};
    if (const warp_status_t st = plan_swa_allocs(*this, seq, start_pos, count, swa_plan);
        st != WARP_OK) {
        return st;
    }

    // Acquire all required blocks before mutating seq (atomic rollback on capacity exhaustion).
    std::vector<uint32_t> fresh_global;
    if (const warp_status_t st = acquire_block_batch(
            global_arena_, global_plan.allocs.size(),
            [this] { return acquire_global_block_with_eviction(); }, fresh_global);
        st != WARP_OK) {
        return st;
    }

    std::vector<uint32_t> fresh_swa;
    if (const warp_status_t st = acquire_block_batch(
            swa_arena_, swa_plan.allocs.size(),
            [this] { return acquire_swa_block_with_eviction(); }, fresh_swa);
        st != WARP_OK) {
        release_block_list(global_arena_, fresh_global);
        return st;
    }

    commit_global_allocs(
        *this, seq, global_plan, fresh_global,
        [this, &seq](size_t super_idx) noexcept { unpin_global_super(seq, super_idx); });
    commit_swa_allocs(*this, seq, swa_plan, fresh_swa,
                      [this, &seq](size_t super_idx) noexcept { unpin_swa_super(seq, super_idx); });

    return WARP_OK;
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

    global_map_.try_emplace(hash, BlockGroupEntry{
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

    if (swa_ring_blocks_ <= 0) {
        return WARP_OK;
    }

    std::vector<uint32_t> block_ids;
    block_ids.reserve(swa_layers * s_bps);
    for (size_t l = 0U; l < swa_layers; ++l) {
        const auto& tbl = seq.swa_block_tables[l];
        for (size_t j = 0U; j < s_bps; ++j) {
            const auto logical_b = static_cast<int>((su * s_bps) + j);
            const auto table_idx = static_cast<size_t>(logical_b % swa_ring_blocks_);
            if (table_idx >= seq.swa_ring_logical_blocks.size() ||
                seq.swa_ring_logical_blocks[table_idx] != logical_b || table_idx >= tbl.size() ||
                tbl[table_idx] == swa_guard) {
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

    swa_map_.try_emplace(hash, BlockGroupEntry{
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
    while (!swa_lru_.empty()) {
        (void)evict_one_swa();
    }
    while (!global_lru_.empty()) {
        (void)evict_one_global();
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
