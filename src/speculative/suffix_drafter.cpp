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

[[nodiscard]] bool is_ignored_token(int32_t token, const SuffixDrafterConfig& config) noexcept {
    return std::ranges::any_of(config.ignored_token_ranges,
                               [token](const std::pair<int32_t, int32_t>& range) noexcept {
                                   return token >= range.first && token <= range.second;
                               });
}

} // namespace

class SuffixDrafter::SlotState {
  public:
    void reset(size_t max_nodes, size_t hash_capacity) {
        const NoexceptMutexLock lock(mu_);
        if (!allocated_) {
            ensure_allocated_unlocked(max_nodes, hash_capacity);
            return;
        }
        reset_unlocked();
    }

    void ingest_tokens(std::span<const int32_t> tokens, const SuffixDrafterConfig& config,
                       size_t hash_capacity) {
        const NoexceptMutexLock lock(mu_);
        ensure_allocated_unlocked(config.max_nodes_per_slot, hash_capacity);

        for (const int32_t token : tokens) {
            if (is_ignored_token(token, config)) {
                active_nodes_[0] = 0U;
                active_len_ = 1;
                has_last_token_ = false;
                repeated_run_len_ = 0;
                in_suppressed_run_ = false;
                continue;
            }

            if (has_last_token_ && token == last_token_) {
                ++repeated_run_len_;
            } else {
                if (in_suppressed_run_) {
                    active_nodes_[0] = 0U;
                    active_len_ = 1;
                    in_suppressed_run_ = false;
                }
                has_last_token_ = true;
                last_token_ = token;
                repeated_run_len_ = 1;
            }

            if (config.max_repeated_token_run > 0 &&
                repeated_run_len_ > config.max_repeated_token_run) {
                in_suppressed_run_ = true;
                active_nodes_[0] = 0U;
                active_len_ = 1;
                continue;
            }

            ingest_token_unlocked(token, config.max_depth, config.max_nodes_per_slot);
        }
    }

    [[nodiscard]] bool propose(int max_draft_len, const SuffixDrafterConfig& config,
                               DraftProposal& out) const noexcept {
        const NoexceptMutexLock lock(mu_);
        if (!allocated_ || in_suppressed_run_) {
            return false;
        }
        return propose_unlocked(max_draft_len, config, out);
    }

    [[nodiscard]] size_t node_count() const noexcept {
        const NoexceptMutexLock lock(mu_);
        return allocated_ ? node_count_ : 0U;
    }

    [[nodiscard]] uint64_t allocation_count() const noexcept {
        const NoexceptMutexLock lock(mu_);
        return allocation_count_;
    }

  private:
    void ensure_allocated_unlocked(size_t max_nodes, size_t hash_capacity) {
        if (allocated_) {
            return;
        }
        nodes_.resize(max_nodes);
        edges_.resize(hash_capacity);
        allocated_ = true;
        ++allocation_count_;
        reset_unlocked();
    }

    void reset_unlocked() noexcept {
        ++epoch_;
        if (epoch_ == 0U) {
            epoch_ = 1U;
            for (auto& bucket : edges_) {
                bucket.epoch = 0U;
            }
        }
        node_count_ = 1U;
        nodes_[0] = TreeNode{};
        nodes_[0].suffix_link = 0U;
        active_nodes_[0] = 0U;
        active_len_ = 1;
        has_last_token_ = false;
        last_token_ = 0;
        repeated_run_len_ = 0;
        in_suppressed_run_ = false;
    }

    [[nodiscard]] uint32_t insert_edge_unlocked(EdgeBucket& bucket, uint32_t parent, int32_t token,
                                                size_t max_nodes) noexcept {
        if (node_count_ >= max_nodes) {
            return kInvalidNode;
        }
        const auto child = static_cast<uint32_t>(node_count_++);
        nodes_[child] = TreeNode{};
        bucket = EdgeBucket{
            .epoch = epoch_,
            .parent = parent,
            .token = token,
            .child = child,
        };
        return child;
    }

    [[nodiscard]] uint32_t find_or_insert_edge_unlocked(uint32_t parent, int32_t token,
                                                        size_t max_nodes) noexcept {
        const size_t capacity = edges_.size();
        const size_t mask = capacity - 1U;
        const size_t start = static_cast<size_t>(hash_edge(parent, token)) & mask;
        for (size_t probe = 0U; probe < capacity; ++probe) {
            EdgeBucket& bucket = edges_[(start + probe) & mask];
            if (bucket.epoch == epoch_ && bucket.parent == parent && bucket.token == token) {
                return bucket.child;
            }
            if (bucket.epoch != epoch_) {
                return insert_edge_unlocked(bucket, parent, token, max_nodes);
            }
        }
        return kInvalidNode;
    }

    void record_child_visit_unlocked(uint32_t parent, uint32_t child, uint32_t prev_child,
                                     int32_t token) noexcept {
        if (prev_child != kInvalidNode) {
            nodes_[child].suffix_link = prev_child;
        }
        TreeNode& child_node = nodes_[child];
        TreeNode& parent_node = nodes_[parent];
        ++child_node.visit_count;
        ++parent_node.total_child_visits;
        if (child_node.visit_count >= parent_node.best_child_count) {
            parent_node.best_child = child;
            parent_node.best_child_count = child_node.visit_count;
            parent_node.best_child_token = token;
        }
    }

    void ingest_token_unlocked(int32_t token, int max_depth, size_t max_nodes) noexcept {
        std::array<uint32_t, static_cast<size_t>(kMaxSuffixDepth)> next_active{};
        next_active[0] = 0U;
        int next_len = 1;
        uint32_t prev_child = 0U;

        for (int d = 0; d < active_len_; ++d) {
            const uint32_t parent = active_nodes_[static_cast<size_t>(d)];
            const uint32_t child = (parent != kInvalidNode)
                                       ? find_or_insert_edge_unlocked(parent, token, max_nodes)
                                       : kInvalidNode;
            if (child != kInvalidNode) {
                record_child_visit_unlocked(parent, child, prev_child, token);
            }
            prev_child = child;
            if (d + 1 < max_depth) {
                next_active[static_cast<size_t>(d) + 1U] = child;
                next_len = d + 2;
            }
        }

        std::copy_n(next_active.begin(), static_cast<size_t>(next_len), active_nodes_.begin());
        active_len_ = next_len;
    }

    [[nodiscard]] bool step_draft_node_unlocked(uint32_t& cur, int& cur_depth,
                                                const SuffixDrafterConfig& config,
                                                int32_t& token_out,
                                                float& prob_out) const noexcept {
        if (cur == kInvalidNode) {
            return false;
        }
        if (nodes_[cur].total_child_visits == 0U && cur_depth == config.max_depth &&
            nodes_[cur].suffix_link != kInvalidNode) {
            cur = nodes_[cur].suffix_link;
            --cur_depth;
        }
        const TreeNode& node = nodes_[cur];
        if (node.total_child_visits == 0U || node.best_child == kInvalidNode) {
            return false;
        }
        const float prob =
            static_cast<float>(node.best_child_count) / static_cast<float>(node.total_child_visits);
        if (prob < config.min_token_prob) {
            return false;
        }
        token_out = node.best_child_token;
        prob_out = prob;
        cur = node.best_child;
        ++cur_depth;
        return true;
    }

    [[nodiscard]] bool collect_draft_from_match_unlocked(uint32_t matched, int match_depth,
                                                         int draft_cap,
                                                         const SuffixDrafterConfig& config,
                                                         DraftProposal& out) const noexcept {
        uint32_t cur = matched;
        int cur_depth = match_depth;
        int count = 0;
        float min_conf = 1.0F;
        while (count < draft_cap) {
            int32_t next_token = 0;
            float prob = 0.0F;
            if (!step_draft_node_unlocked(cur, cur_depth, config, next_token, prob)) {
                break;
            }
            out.token_ids[static_cast<size_t>(count)] = next_token;
            min_conf = std::min(min_conf, prob);
            ++count;
        }
        if (count == 0) {
            return false;
        }
        out.draft_len = count;
        out.source = DraftSource::Suffix;
        out.has_draft_probs = false;
        out.match_len = match_depth;
        out.min_confidence = min_conf;
        return true;
    }

    [[nodiscard]] bool propose_unlocked(int max_draft_len, const SuffixDrafterConfig& config,
                                        DraftProposal& out) const noexcept {
        const int effective_max_k =
            std::min({max_draft_len, config.max_spec_tokens, kMaxSpecDraftTokens});
        if (effective_max_k <= 0) {
            return false;
        }

        for (int d = active_len_ - 1; d >= config.min_match_len; --d) {
            const uint32_t matched = active_nodes_[static_cast<size_t>(d)];
            if (matched == kInvalidNode) {
                continue;
            }
            const TreeNode& start_node = nodes_[matched];
            if (start_node.total_child_visits == 0U || start_node.best_child == kInvalidNode) {
                continue;
            }
            if (const float first_prob = static_cast<float>(start_node.best_child_count) /
                                         static_cast<float>(start_node.total_child_visits);
                first_prob < config.min_token_prob) {
                continue;
            }

            const double raw_cap =
                std::floor(static_cast<double>(config.max_spec_factor) * static_cast<double>(d));
            const auto draft_cap =
                static_cast<int>(std::min(static_cast<double>(effective_max_k), raw_cap));
            if (draft_cap <= 0) {
                return false;
            }
            if (collect_draft_from_match_unlocked(matched, d, draft_cap, config, out)) {
                return true;
            }
        }
        return false;
    }

    mutable std::mutex mu_;
    bool allocated_ = false;
    uint64_t allocation_count_ = 0ULL;
    uint32_t epoch_ = 0U;

    // FlatSuffixTree state (allocated once per active slot).
    std::vector<TreeNode> nodes_;
    std::vector<EdgeBucket> edges_;
    size_t node_count_ = 0U;
    std::array<uint32_t, static_cast<size_t>(kMaxSuffixDepth)> active_nodes_{};
    int active_len_ = 0;

    // Repeated-token run suppression state.
    bool has_last_token_ = false;
    int32_t last_token_ = 0;
    int repeated_run_len_ = 0;
    bool in_suppressed_run_ = false;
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
    const size_t slot_count =
        (config_.max_seq_slots > 0) ? static_cast<size_t>(config_.max_seq_slots) : 0U;
    const size_t target_hash = (config_.max_nodes_per_slot <= (kMaxTreeHashCapacity / 2U))
                                   ? std::max(config_.max_nodes_per_slot * 2U, kMinTableSize)
                                   : kMaxTreeHashCapacity;
    tree_hash_capacity_ = next_pow2_clamped(target_hash, kMinTableSize, kMaxTreeHashCapacity);
    slots_.reserve(slot_count);
    for (size_t i = 0U; i < slot_count; ++i) {
        slots_.push_back(std::make_unique<SlotState>());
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

warp_status_t SuffixDrafter::reset_slot(size_t slot) const {
    if (slot >= slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    slots_[slot]->reset(config_.max_nodes_per_slot, tree_hash_capacity_);
    return WARP_OK;
}

warp_status_t SuffixDrafter::ingest_tokens(size_t slot, std::span<const int32_t> tokens) const {
    if (slot >= slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (tokens.empty()) {
        return WARP_OK;
    }
    slots_[slot]->ingest_tokens(tokens, config_, tree_hash_capacity_);
    return WARP_OK;
}

bool SuffixDrafter::propose(size_t slot, int max_draft_len, DraftProposal& out) const noexcept {
    out = DraftProposal{};
    if (slot >= slots_.size() || max_draft_len <= 0) {
        return false;
    }
    return slots_[slot]->propose(max_draft_len, config_, out);
}

size_t SuffixDrafter::slot_node_count(size_t slot) const noexcept {
    if (slot >= slots_.size()) {
        return 0U;
    }
    return slots_[slot]->node_count();
}

uint64_t SuffixDrafter::slot_allocation_count(size_t slot) const noexcept {
    if (slot >= slots_.size()) {
        return 0ULL;
    }
    return slots_[slot]->allocation_count();
}

} // namespace warp::speculative
