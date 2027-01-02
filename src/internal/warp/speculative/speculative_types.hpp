#pragma once

#include "warp.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace warp::speculative {

inline constexpr int kMaxSpecDraftTokens = 7;
inline constexpr int kMaxSpecVerifyTokens = kMaxSpecDraftTokens + 1;
inline constexpr int kMaxSpecBatchRows = 16;
inline constexpr int kMaxSpecSparseTopK = 16;

enum class DraftSource : uint8_t {
    None = 0U,
    Suffix = 1U,
    Neural = 2U,
};

enum class DraftCostModel : uint8_t {
    AutoregressiveLinear = 0U,
    FixedBlock = 1U,
};

struct DraftProposal {
    std::array<int32_t, static_cast<size_t>(kMaxSpecDraftTokens)> token_ids{};
    int draft_len = 0;
    DraftSource source = DraftSource::None;
    bool has_draft_probs = false;
    int match_len = 0;
    float min_confidence = 0.0F;
};

struct SpeculativeStepStats {
    uint64_t draft_tokens = 0ULL;
    uint64_t accepted_tokens = 0ULL;
    uint64_t verify_steps = 0ULL;
    uint64_t suffix_hits = 0ULL;
    uint64_t drafter_time_us = 0ULL;
    uint64_t grammar_mutated_windows = 0ULL;
};

// Model-agnostic lifecycle interface for GPU-backed speculative drafters.
// Pure-CPU safe: CUDA execution hooks live in neural_drafter.hpp behind WARP_KERNELS_CUDA_API.
class SpeculativeDrafter {
  public:
    virtual ~SpeculativeDrafter() = default;

    SpeculativeDrafter(const SpeculativeDrafter&) = delete;
    SpeculativeDrafter& operator=(const SpeculativeDrafter&) = delete;
    SpeculativeDrafter(SpeculativeDrafter&&) = delete;
    SpeculativeDrafter& operator=(SpeculativeDrafter&&) = delete;

    [[nodiscard]] virtual int max_draft_tokens() const noexcept = 0;
    [[nodiscard]] virtual bool is_ready() const noexcept = 0;
    [[nodiscard]] virtual bool provides_draft_distributions() const noexcept { return false; }
    [[nodiscard]] virtual bool provides_sparse_topk_distributions() const noexcept { return false; }
    [[nodiscard]] virtual DraftCostModel cost_model() const noexcept {
        return DraftCostModel::AutoregressiveLinear;
    }
    [[nodiscard]] virtual bool requires_target_x_norm() const noexcept { return true; }
    [[nodiscard]] virtual bool uses_layer_taps() const noexcept { return false; }
    [[nodiscard]] virtual uint64_t vram_bytes() const noexcept = 0;
    [[nodiscard]] virtual uint64_t pinned_bytes() const noexcept { return 0ULL; }
    [[nodiscard]] virtual warp_status_t set_enabled(bool enabled) noexcept = 0;
    virtual void invalidate_graphs() noexcept {
        // Default no-op for drafters that do not capture CUDA graphs.
    }

  protected:
    SpeculativeDrafter() = default;
};

} // namespace warp::speculative
