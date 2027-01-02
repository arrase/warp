#pragma once

#include "warp.h"
#include "warp/sampling/sampling_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>
#endif

namespace warp::sampling {

inline constexpr size_t kSamplingScratchAlignBytes = 256U;
inline constexpr uint32_t kSampleFlagPretransformed = 1U << 0U;

struct DeviceLogitBiasSlice {
    int32_t offset = 0; // start index in flat d_bias_entries
    int32_t count = 0;  // number of LogitBiasEntry items for this row
};
static_assert(std::is_trivially_copyable_v<DeviceLogitBiasSlice>);

struct DeviceSamplingRowParams {
    float temperature = 0.0F;
    int32_t top_k = 0;
    float top_p = 1.0F;
    float min_p = 0.0F;
    uint64_t seed = 0ULL;
    uint64_t step_idx = 0ULL;
    uint32_t top_logprobs = 0U;   // <= kMaxTopLogprobs (20)
    int32_t forced_token_id = -1; // >= 0: force token while still computing logprob & top_logprobs
    DeviceLogitBiasSlice bias_slice{};
    const uint32_t* d_bitmask = nullptr; // optional ceil(vocab/32) uint32 words; nullptr if unused
    uint32_t flags = 0U;                 // bitmask of kSampleFlag*
};
static_assert(std::is_trivially_copyable_v<DeviceSamplingRowParams>);

struct ForcedScoreRowOutput {
    float target_logprob = -std::numeric_limits<float>::infinity();
    float max_logit = -std::numeric_limits<float>::infinity();
    int32_t argmax_id = -1;
    int32_t reserved = 0;
};
static_assert(std::is_trivially_copyable_v<ForcedScoreRowOutput>);
static_assert(sizeof(ForcedScoreRowOutput) == 16U);

enum class SpecRejectMode : uint8_t {
    PointMass = 0U,
    FullDistribution = 1U,
    SparseTopK = 2U,
};

inline constexpr uint8_t kMaxSpecSparseTopK = 16U;

struct SpecVerifyRowParams {
    DeviceSamplingRowParams sample_params{};
    int32_t draft_token_id = -1; // >= 0 for draft rows 0..K-1, -1 for trailing bonus row K
    const float* d_draft_logits = nullptr; // optional [vocab_size] FP32 drafter logits
    float draft_temperature = 1.0F;
    uint8_t reject_mode = 0U; // SpecRejectMode (0=PointMass, 1=FullDistribution, 2=SparseTopK)
    uint8_t forced_mode = 0U; // 0 = Normal, 1 = ForceZeroAccept, 2 = ForceFullAccept
    const int32_t* d_draft_topk_ids = nullptr; // optional [draft_topk_k] valid token IDs or -1
    const float* d_draft_topk_probs = nullptr; // optional [draft_topk_k] non-negative probabilities
    uint8_t draft_topk_k = 0U; // 0 => PointMass fallback; 1..kMaxSpecSparseTopK => SparseTopK
};
static_assert(std::is_trivially_copyable_v<SpecVerifyRowParams>);

struct SpecVerifyRowOutput {
    SamplingTokenResult token_result{};
    uint8_t accepted = 0U; // 1 if draft_token_id accepted, 0 if rejected or bonus row
    std::array<uint8_t, 3> reserved{};
};
static_assert(std::is_trivially_copyable_v<SpecVerifyRowOutput>);

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Returns the 256 B-aligned device scratch workspace size (bytes) required for up to max_rows
// concurrent rows across the GPU sampling and teacher-forced scoring kernels. Returns 0 when
// max_rows <= 0 or on overflow.
[[nodiscard]] size_t sampling_scratch_bytes(int max_rows) noexcept;

// Applies optional per-row uint32_t token bitmasks in place (bit == 0 -> -INFINITY).
// Returns WARP_OK without launching work when d_row_bitmasks == nullptr; skips rows where
// d_row_bitmasks[r] == nullptr.
[[nodiscard]] warp_status_t apply_token_bitmask_inplace_f32(float* logits,
                                                            const uint32_t* const* d_row_bitmasks,
                                                            int rows, int vocab_size,
                                                            cudaStream_t stream) noexcept;

// Fused post-lm_head GPU sampling kernel (Gate C winner): applies optional softcap (when
// softcap > 0), post-softcap sparse logit_bias, optional per-row bitmask, FP32 logsumexp,
// top_logprobs (<= max_top_logprobs <= 20), and deterministic greedy/forced/Philox stochastic
// sampling. For greedy (T == 0) or forced rows, logits is read-only (zero writeback traffic); for
// stochastic rows (T > 0), logits is updated in place with the post-softcap, post-bias,
// post-bitmask values.
[[nodiscard]] warp_status_t
sample_post_lm_head_fused_f32(float* logits, const DeviceSamplingRowParams* d_row_params,
                              const LogitBiasEntry* d_bias_entries, SamplingTokenResult* d_results,
                              void* scratch, size_t scratch_bytes, int rows, int vocab_size,
                              uint32_t max_top_logprobs, float softcap,
                              cudaStream_t stream) noexcept;

// Pure read-only teacher-forced logprob scorer: applies optional softcap (when softcap > 0) on
// the fly without mutating logits, writing exact FP32 target_logprob, max_logit, and argmax_id.
[[nodiscard]] warp_status_t
forced_target_logprobs_f32(const float* logits, const int32_t* d_target_ids,
                           ForcedScoreRowOutput* d_out, void* scratch, size_t scratch_bytes,
                           int rows, int vocab_size, float softcap, cudaStream_t stream) noexcept;

// GPU lossless speculative verification & residual resampling kernel:
// applies optional softcap, sparse logit_bias, and per-row bitmask BEFORE computing argmax (T = 0)
// or renormalized target probabilities p'_r (T > 0), verifies each draft row independently in
// PointMass, FullDistribution, or SparseTopK mode (or samples directly on bonus / ForceZeroAccept
// rows), and emits exact post-mask target logprob & top_logprobs (zero grammar-forbidden leaks).
// Uses the same scratch size as sampling_scratch_bytes(rows).
[[nodiscard]] warp_status_t speculative_verify_and_resample_f32(
    float* logits, const SpecVerifyRowParams* d_row_params, const LogitBiasEntry* d_bias_entries,
    SpecVerifyRowOutput* d_results, void* scratch, size_t scratch_bytes, int rows, int vocab_size,
    uint32_t max_top_logprobs, float softcap, cudaStream_t stream) noexcept;

#endif

} // namespace warp::sampling
