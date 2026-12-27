#pragma once

#include "warp.h"
#include "warp/result.hpp"
#include "warp/speculative/speculative_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace warp::speculative {

inline constexpr int kMaxSuffixDepth = 64;

struct SuffixDrafterConfig {
    int max_depth = 24;
    int min_match_len = 2;
    int max_spec_tokens = kMaxSpecDraftTokens;
    float max_spec_factor = 1.5F;
    float min_token_prob = 0.10F;
    int max_seq_slots = 64;
    size_t max_nodes_per_slot = 65536U;
    int max_repeated_token_run = 8;
    // Inclusive [lo, hi] token ID ranges ignored during ingestion (e.g. multimodal placeholders).
    std::vector<std::pair<int32_t, int32_t>> ignored_token_ranges;
};

[[nodiscard]] warp_status_t
validate_suffix_drafter_config(const SuffixDrafterConfig& config) noexcept;

// Pure-CPU, model-agnostic per-slot FlatSuffixTree drafter with O(1) epoch resets and zero
// hot-path heap allocations.
class SuffixDrafter {
  public:
    explicit SuffixDrafter(SuffixDrafterConfig config = {});
    ~SuffixDrafter() noexcept;

    SuffixDrafter(const SuffixDrafter&) = delete;
    SuffixDrafter& operator=(const SuffixDrafter&) = delete;
    SuffixDrafter(SuffixDrafter&&) = delete;
    SuffixDrafter& operator=(SuffixDrafter&&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<SuffixDrafter>> create(SuffixDrafterConfig config);

    [[nodiscard]] warp_status_t reset_slot(size_t slot);
    [[nodiscard]] warp_status_t ingest_tokens(size_t slot, std::span<const int32_t> tokens);
    [[nodiscard]] bool propose(size_t slot, int max_draft_len, DraftProposal& out) const noexcept;

    [[nodiscard]] const SuffixDrafterConfig& config() const noexcept { return config_; }
    [[nodiscard]] size_t slot_node_count(size_t slot) const noexcept;
    [[nodiscard]] uint64_t slot_allocation_count(size_t slot) const noexcept;

  private:
    struct SlotState;

    [[nodiscard]] bool is_ignored_token(int32_t token) const noexcept;
    void ensure_slot_allocated(SlotState& state) const;
    static void reset_slot_unlocked(SlotState& state) noexcept;
    void ingest_token_tree(SlotState& state, int32_t token) const noexcept;
    [[nodiscard]] bool propose_tree(const SlotState& state, int max_draft_len,
                                    DraftProposal& out) const noexcept;

    SuffixDrafterConfig config_{};
    size_t tree_hash_capacity_ = 0U;
    std::unique_ptr<SlotState[]> slots_;
    size_t slot_count_ = 0U;
};

} // namespace warp::speculative
