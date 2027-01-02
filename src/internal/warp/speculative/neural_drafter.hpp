#pragma once

#include "warp.h"
#include "warp/speculative/speculative_types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>

namespace warp::speculative {

struct NeuralDraftKvViews {
    const uint32_t* d_swa_block_table = nullptr;
    const uint32_t* d_global_block_table = nullptr;
    int max_swa_blocks_per_seq = 0;
    int max_global_blocks_per_seq = 0;
};

struct NeuralDraftRequest {
    int slot_idx = 0;
    int seq_id = 0;
    int draft_len = 0;
    int anchor_position = 0;
    int kv_len_before = 0;
    int32_t anchor_token_id = -1;
    const int32_t* d_anchor_token_id = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_kv_lens = nullptr;
    const uint16_t* d_target_x_norm = nullptr;
    NeuralDraftKvViews kv{};
    int32_t* d_draft_tokens_out = nullptr;
    bool output_draft_probs = false;
    bool output_sparse_topk = false;
    float* d_draft_logits_out = nullptr;
    float temperature = 0.0F;
    uint64_t seed = 0ULL;
    uint64_t step_idx = 0ULL;
};

struct NeuralDraftResult {
    DraftProposal proposal{};
    const float* d_draft_logits = nullptr;
    const int32_t* d_draft_topk_ids = nullptr; // [draft_len, draft_topk_k] when draft_topk_k > 0
    const float* d_draft_topk_probs = nullptr; // [draft_len, draft_topk_k] when draft_topk_k > 0
    uint8_t draft_topk_k = 0U;
    uint64_t drafter_time_us = 0ULL;
    bool used_cuda_graph = false;
};

// Describes accepted rows from the target verify/decode forward pass for tap-conditioned drafters.
struct NeuralCommitTapDesc {
    int slot_idx = 0;
    int decode_row_offset = 0; // starting row inside the shared decode tap staging lane
    int commit_pos0 = 0;       // logical position of the first committed row
    int committed_tokens = 0;  // accepted token count in [1..kMaxSpecVerifyTokens]
};

// CUDA execution seam for neural speculative drafters (frozen-KV MTP and block tap drafters).
class NeuralDrafter : public SpeculativeDrafter {
  public:
    [[nodiscard]] virtual warp_status_t prepare_for_capture(int max_kv_len,
                                                            cudaStream_t stream) = 0;

    [[nodiscard]] virtual warp_status_t draft_tokens(const NeuralDraftRequest& request,
                                                     NeuralDraftResult& out,
                                                     cudaStream_t stream) = 0;

    [[nodiscard]] virtual warp_status_t draft_batch(std::span<const NeuralDraftRequest> requests,
                                                    std::span<NeuralDraftResult> outs,
                                                    cudaStream_t stream) {
        if (requests.size() != outs.size()) {
            return WARP_ERR_INVALID_ARG;
        }
        for (size_t i = 0U; i < requests.size(); ++i) {
            const warp_status_t status = draft_tokens(requests[i], outs[i], stream);
            if (status != WARP_OK) {
                return status;
            }
        }
        return WARP_OK;
    }

    // Lifecycle hooks for tap-conditioned block drafters (default no-op for frozen-KV drafters).
    [[nodiscard]] virtual warp_status_t note_prompt(int /*slot_idx*/,
                                                    std::span<const int32_t> /*tokens*/) noexcept {
        return WARP_OK;
    }

    [[nodiscard]] virtual warp_status_t commit_prefill_taps(int /*slot_idx*/, int /*prompt_len*/,
                                                            int /*chunk_offset*/, int /*chunk_len*/,
                                                            cudaStream_t /*stream*/) noexcept {
        return WARP_OK;
    }

    [[nodiscard]] virtual warp_status_t on_prefix_hit_restore(int /*slot_idx*/, int /*hit_tokens*/,
                                                              cudaStream_t /*stream*/) noexcept {
        return WARP_OK;
    }

    [[nodiscard]] virtual warp_status_t on_slot_reset(int /*slot_idx*/,
                                                      cudaStream_t /*stream*/) noexcept {
        return WARP_OK;
    }

    [[nodiscard]] virtual warp_status_t
    on_slots_committed_taps(std::span<const NeuralCommitTapDesc> /*commits*/,
                            cudaStream_t /*stream*/) noexcept {
        return WARP_OK;
    }

    // Flush any deferred decode-lane tap commits before the next target decode/verify forward
    // overwrites decode_lane (e.g. when SuffixDrafter or backoff skips draft_batch).
    [[nodiscard]] virtual warp_status_t flush_pending_taps(cudaStream_t /*stream*/) noexcept {
        return WARP_OK;
    }

  protected:
    NeuralDrafter() = default;
};

} // namespace warp::speculative

#endif
