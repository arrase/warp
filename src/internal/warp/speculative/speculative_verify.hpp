#pragma once

#include "warp.h"
#include "warp/speculative/speculative_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace warp::speculative {

enum class ForcedVerifyMode : uint8_t {
    Normal = 0U,
    ForceZeroAccept = 1U,
    ForceFullAccept = 2U,
};

struct VerifyDecision {
    int accepted_count = 0;
    int committed_count = 0;
    int rejected_pos = -1;
    bool all_drafts_accepted = false;
    int32_t bonus_or_recovery_token = -1;
    std::array<int32_t, static_cast<size_t>(kMaxSpecVerifyTokens)> committed_tokens{};
};

// Fair, priority-preserving round-robin draft budget allocator ensuring that total verify rows
// across the batch stay within max_total_rows (capped at kMaxSpecBatchRows) and that each granted
// draft count is non-negative and bounded by both its request and kMaxSpecDraftTokens.
[[nodiscard]] warp_status_t allocate_batch_draft_budgets(std::span<const int> requested_k,
                                                         int max_total_rows,
                                                         std::span<int> granted_k_out) noexcept;

inline constexpr uint32_t kSpecVerifyPhiloxSalt = 0x53504543U;

// Pure-CPU Philox4x32-10 uniform draw(s) in [0, 1) matching the GPU sampler PRNG parameters.
void philox_uniform_pair_f32(uint64_t seed, uint64_t step_idx, uint32_t salt, float& u0,
                             float& u1) noexcept;
[[nodiscard]] float philox_uniform_f32(uint64_t seed, uint64_t step_idx) noexcept;

// Applies optional token bitmask (bit == 0 -> -inf) before temperature scaling and FP64 softmax,
// writing normalized probabilities into probs_out (zero allocations).
[[nodiscard]] warp_status_t compute_masked_softmax_probs(std::span<const float> logits,
                                                         float temperature,
                                                         std::span<const uint32_t> bitmask,
                                                         std::span<float> probs_out) noexcept;

// Lossless greedy (T = 0) prefix verification against target argmax IDs of length K + 1.
[[nodiscard]] warp_status_t verify_greedy_prefix(std::span<const int32_t> draft_tokens,
                                                 std::span<const int32_t> target_argmax_ids,
                                                 ForcedVerifyMode forced_mode,
                                                 VerifyDecision& out) noexcept;

struct StochasticVerifyParams {
    std::span<const int32_t> draft_tokens;
    std::span<const float> target_probs;
    std::span<const float> draft_probs;
    int vocab_size = 0;
    std::span<const float> accept_uniforms;
    float resample_uniform = 0.0F;
    ForcedVerifyMode forced_mode = ForcedVerifyMode::Normal;
};

// Lossless stochastic (T > 0) speculative verification supporting both:
//   - Point-mass draft distributions (draft_probs empty, q_j = delta_{d_j})
//   - Full draft distributions (draft_probs length K * vocab_size, a_j = min(1, p'_j / q_j))
// Target probabilities target_probs have row-major shape [K + 1, vocab_size] and must already
// incorporate any active grammar masks and renormalization before calling.
[[nodiscard]] warp_status_t verify_stochastic_prefix(const StochasticVerifyParams& params,
                                                     VerifyDecision& out) noexcept;

struct SparseTopKVerifyParams {
    std::span<const int32_t> draft_tokens;
    std::span<const float> target_probs;
    std::span<const int32_t> draft_topk_ids;
    std::span<const float> draft_topk_probs;
    std::span<const uint8_t> row_topk_counts;
    int max_top_k = kMaxSpecSparseTopK;
    int vocab_size = 0;
    uint64_t seed = 0ULL;
    uint64_t step_idx = 0ULL;
    ForcedVerifyMode forced_mode = ForcedVerifyMode::Normal;
};

// Lossless stochastic (T > 0) speculative verification against sparse Top-K draft distributions.
// Rows with row_topk_counts[j] == 0 (e.g. disarmed after grammar mutation) fall back to lossless
// point-mass verification matching verify_stochastic_prefix().
[[nodiscard]] VerifyDecision
verify_stochastic_sparse_topk_prefix(const SparseTopKVerifyParams& params) noexcept;

} // namespace warp::speculative
