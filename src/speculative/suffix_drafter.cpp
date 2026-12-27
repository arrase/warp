#include "warp/speculative/suffix_drafter.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace warp::speculative {
namespace {

inline constexpr uint32_t kInvalidNode = std::numeric_limits<uint32_t>::max();
inline constexpr size_t kMinTableSize = 64U;
inline constexpr size_t kMaxTreeHashCapacity = size_t{1} << 24U;

struct TreeNode {
    uint32_t visit_count = 0U;
    uint32_t total_child_visits = 0U;
    uint32_t best_child = kInvalidNode;
    uint32_t best_child_count = 0U;
    int32_t best_child_token = 0;
    uint32_t suffix_link = kInvalidNode;
};

struct EdgeBucket {
    uint32_t epoch = 0U;
    uint32_t parent = 0U;
    int32_t token = 0;
    uint32_t child = kInvalidNode;
};

[[nodiscard]] uint64_t splitmix64(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return x;
}

[[nodiscard]] uint64_t hash_edge(uint32_t parent, int32_t token) noexcept {
    const uint64_t key = (static_cast<uint64_t>(parent) << 32U) |
                         static_cast<uint64_t>(static_cast<uint32_t>(token));
    return splitmix64(key);
}

[[nodiscard]] size_t next_pow2_clamped(size_t value, size_t min_val, size_t max_val) noexcept {
    size_t cap = min_val;
    while (cap < value && cap < max_val) {
        cap <<= 1U;
    }
    return std::min(cap, max_val);
}

} // namespace

struct SuffixDrafter::SlotState {
    mutable std::mutex mu;
    bool allocated = false;
    uint64_t allocation_count = 0ULL;
    uint32_t epoch = 0U;

    // FlatSuffixTree state (allocated once per active slot).
    std::vector<TreeNode> nodes;
    std::vector<EdgeBucket> edges;
    size_t node_count = 0U;
    std::array<uint32_t, static_cast<size_t>(kMaxSuffixDepth)> active_nodes{};
    int active_len = 0;

    // Repeated-token run suppression state.
    bool has_last_token = false;
    int32_t last_token = 0;
    int repeated_run_len = 0;
    bool in_suppressed_run = false;
};

warp_status_t validate_suffix_drafter_config(const SuffixDrafterConfig& config) noexcept {
    if (config.max_depth < 2 || config.max_depth > kMaxSuffixDepth) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.min_match_len < 1 || config.min_match_len >= config.max_depth) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_spec_tokens < 1 || config.max_spec_tokens > kMaxSpecDraftTokens) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(config.max_spec_factor) || config.max_spec_factor <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(config.min_token_prob) || config.min_token_prob < 0.0F ||
        config.min_token_prob > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_seq_slots < 1) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_nodes_per_slot < 16U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_repeated_token_run < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const auto& [lo, hi] : config.ignored_token_ranges) {
        if (lo > hi) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

SuffixDrafter::SuffixDrafter(SuffixDrafterConfig config) : config_(std::move(config)) {
    slot_count_ = (config_.max_seq_slots > 0) ? static_cast<size_t>(config_.max_seq_slots) : 0U;
    const size_t target_hash = (config_.max_nodes_per_slot <= (kMaxTreeHashCapacity / 2U))
                                   ? std::max(config_.max_nodes_per_slot * 2U, kMinTableSize)
                                   : kMaxTreeHashCapacity;
    tree_hash_capacity_ = next_pow2_clamped(target_hash, kMinTableSize, kMaxTreeHashCapacity);
    if (slot_count_ > 0U) {
        slots_ = std::make_unique<SlotState[]>(slot_count_);
    }
}

SuffixDrafter::~SuffixDrafter() noexcept = default;

Result<std::unique_ptr<SuffixDrafter>> SuffixDrafter::create(SuffixDrafterConfig config) {
    if (validate_suffix_drafter_config(config) != WARP_OK) {
        return Result<std::unique_ptr<SuffixDrafter>>::failure("invalid SuffixDrafterConfig");
    }
    return Result<std::unique_ptr<SuffixDrafter>>::success(
        std::make_unique<SuffixDrafter>(std::move(config)));
}

bool SuffixDrafter::is_ignored_token(int32_t token) const noexcept {
    for (const auto& [lo, hi] : config_.ignored_token_ranges) {
        if (token >= lo && token <= hi) {
            return true;
        }
    }
    return false;
}

void SuffixDrafter::ensure_slot_allocated(SlotState& state) const {
    if (state.allocated) {
        return;
    }
    state.nodes.resize(config_.max_nodes_per_slot);
    state.edges.resize(tree_hash_capacity_);
    state.allocated = true;
    ++state.allocation_count;
    reset_slot_unlocked(state);
}

void SuffixDrafter::reset_slot_unlocked(SlotState& state) noexcept {
    ++state.epoch;
    if (state.epoch == 0U) {
        state.epoch = 1U;
        for (auto& bucket : state.edges) {
            bucket.epoch = 0U;
        }
    }
    state.node_count = 1U;
    state.nodes[0] = TreeNode{};
    state.nodes[0].suffix_link = 0U;
    state.active_nodes[0] = 0U;
    state.active_len = 1;
    state.has_last_token = false;
    state.last_token = 0;
    state.repeated_run_len = 0;
    state.in_suppressed_run = false;
}

warp_status_t SuffixDrafter::reset_slot(size_t slot) {
    if (slot >= slot_count_) {
        return WARP_ERR_INVALID_ARG;
    }
    SlotState& state = slots_[slot];
    const NoexceptMutexLock lock(state.mu);
    if (!state.allocated) {
        ensure_slot_allocated(state);
        return WARP_OK;
    }
    reset_slot_unlocked(state);
    return WARP_OK;
}

void SuffixDrafter::ingest_token_tree(SlotState& state, int32_t token) const noexcept {
    const size_t mask = state.edges.size() - 1U;
    std::array<uint32_t, static_cast<size_t>(kMaxSuffixDepth)> next_active{};
    next_active[0] = 0U;
    int next_len = 1;
    uint32_t prev_child = 0U;

    for (int d = 0; d < state.active_len; ++d) {
        const uint32_t parent = state.active_nodes[static_cast<size_t>(d)];
        uint32_t child = kInvalidNode;
        if (parent != kInvalidNode) {
            size_t idx = static_cast<size_t>(hash_edge(parent, token)) & mask;
            for (size_t probe = 0U; probe < state.edges.size(); ++probe) {
                EdgeBucket& bucket = state.edges[idx];
                if (bucket.epoch != state.epoch) {
                    if (state.node_count < config_.max_nodes_per_slot) {
                        child = static_cast<uint32_t>(state.node_count++);
                        state.nodes[child] = TreeNode{};
                        bucket.epoch = state.epoch;
                        bucket.parent = parent;
                        bucket.token = token;
                        bucket.child = child;
                    }
                    break;
                }
                if (bucket.parent == parent && bucket.token == token) {
                    child = bucket.child;
                    break;
                }
                idx = (idx + 1U) & mask;
            }

            if (child != kInvalidNode) {
                if (prev_child != kInvalidNode) {
                    state.nodes[child].suffix_link = prev_child;
                }
                TreeNode& child_node = state.nodes[child];
                TreeNode& parent_node = state.nodes[parent];
                ++child_node.visit_count;
                ++parent_node.total_child_visits;
                if (child_node.visit_count >= parent_node.best_child_count) {
                    parent_node.best_child = child;
                    parent_node.best_child_count = child_node.visit_count;
                    parent_node.best_child_token = token;
                }
            }
        }

        prev_child = child;
        if (d + 1 < config_.max_depth) {
            next_active[static_cast<size_t>(d) + 1U] = child;
            next_len = d + 2;
        }
    }

    for (int i = 0; i < next_len; ++i) {
        state.active_nodes[static_cast<size_t>(i)] = next_active[static_cast<size_t>(i)];
    }
    state.active_len = next_len;
}

warp_status_t SuffixDrafter::ingest_tokens(size_t slot, std::span<const int32_t> tokens) {
    if (slot >= slot_count_) {
        return WARP_ERR_INVALID_ARG;
    }
    if (tokens.empty()) {
        return WARP_OK;
    }
    SlotState& state = slots_[slot];
    const NoexceptMutexLock lock(state.mu);
    ensure_slot_allocated(state);

    for (const int32_t token : tokens) {
        if (is_ignored_token(token)) {
            state.active_nodes[0] = 0U;
            state.active_len = 1;
            state.has_last_token = false;
            state.repeated_run_len = 0;
            state.in_suppressed_run = false;
            continue;
        }

        if (state.has_last_token && token == state.last_token) {
            ++state.repeated_run_len;
        } else {
            if (state.in_suppressed_run) {
                state.active_nodes[0] = 0U;
                state.active_len = 1;
                state.in_suppressed_run = false;
            }
            state.has_last_token = true;
            state.last_token = token;
            state.repeated_run_len = 1;
        }

        if (config_.max_repeated_token_run > 0 &&
            state.repeated_run_len > config_.max_repeated_token_run) {
            state.in_suppressed_run = true;
            state.active_nodes[0] = 0U;
            state.active_len = 1;
            continue;
        }

        ingest_token_tree(state, token);
    }
    return WARP_OK;
}

bool SuffixDrafter::propose_tree(const SlotState& state, int max_draft_len,
                                 DraftProposal& out) const noexcept {
    const int effective_max_k =
        std::min({max_draft_len, config_.max_spec_tokens, kMaxSpecDraftTokens});
    if (effective_max_k <= 0) {
        return false;
    }

    for (int d = state.active_len - 1; d >= config_.min_match_len; --d) {
        const uint32_t matched = state.active_nodes[static_cast<size_t>(d)];
        if (matched == kInvalidNode) {
            continue;
        }
        const TreeNode& start_node = state.nodes[matched];
        if (start_node.total_child_visits == 0U || start_node.best_child == kInvalidNode) {
            continue;
        }
        const float first_prob = static_cast<float>(start_node.best_child_count) /
                                 static_cast<float>(start_node.total_child_visits);
        if (first_prob < config_.min_token_prob) {
            continue;
        }

        const double raw_cap =
            std::floor(static_cast<double>(config_.max_spec_factor) * static_cast<double>(d));
        const int draft_cap =
            static_cast<int>(std::min(static_cast<double>(effective_max_k), raw_cap));
        if (draft_cap <= 0) {
            return false;
        }

        uint32_t cur = matched;
        int cur_depth = d;
        int count = 0;
        float min_conf = 1.0F;
        while (count < draft_cap && cur != kInvalidNode) {
            if (state.nodes[cur].total_child_visits == 0U) {
                if (cur_depth == config_.max_depth &&
                    state.nodes[cur].suffix_link != kInvalidNode) {
                    cur = state.nodes[cur].suffix_link;
                    --cur_depth;
                }
                if (cur == kInvalidNode || state.nodes[cur].total_child_visits == 0U) {
                    break;
                }
            }
            const TreeNode& node = state.nodes[cur];
            if (node.best_child == kInvalidNode) {
                break;
            }
            const float prob = static_cast<float>(node.best_child_count) /
                               static_cast<float>(node.total_child_visits);
            if (prob < config_.min_token_prob) {
                break;
            }
            out.token_ids[static_cast<size_t>(count)] = node.best_child_token;
            min_conf = std::min(min_conf, prob);
            ++count;
            cur = node.best_child;
            ++cur_depth;
        }

        if (count > 0) {
            out.draft_len = count;
            out.source = DraftSource::Suffix;
            out.has_draft_probs = false;
            out.match_len = d;
            out.min_confidence = min_conf;
            return true;
        }
    }
    return false;
}

bool SuffixDrafter::propose(size_t slot, int max_draft_len, DraftProposal& out) const noexcept {
    out = DraftProposal{};
    if (slot >= slot_count_ || max_draft_len <= 0) {
        return false;
    }
    const SlotState& state = slots_[slot];
    const NoexceptMutexLock lock(state.mu);
    if (!state.allocated || state.in_suppressed_run) {
        return false;
    }
    return propose_tree(state, max_draft_len, out);
}

size_t SuffixDrafter::slot_node_count(size_t slot) const noexcept {
    if (slot >= slot_count_) {
        return 0U;
    }
    const SlotState& state = slots_[slot];
    const NoexceptMutexLock lock(state.mu);
    return state.allocated ? state.node_count : 0U;
}

uint64_t SuffixDrafter::slot_allocation_count(size_t slot) const noexcept {
    if (slot >= slot_count_) {
        return 0ULL;
    }
    const SlotState& state = slots_[slot];
    const NoexceptMutexLock lock(state.mu);
    return state.allocation_count;
}

} // namespace warp::speculative
