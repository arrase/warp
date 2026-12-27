#pragma once

#include "warp.h"
#include "warp/speculative/speculative_types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>

namespace warp::speculative {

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
    const uint32_t* d_swa_block_table = nullptr;
    const uint32_t* d_global_block_table = nullptr;
    int max_swa_blocks_per_seq = 0;
    int max_global_blocks_per_seq = 0;
    int32_t* d_draft_tokens_out = nullptr;
    bool output_draft_probs = false;
    float* d_draft_logits_out = nullptr;
    float temperature = 0.0F;
    uint64_t seed = 0ULL;
    uint64_t step_idx = 0ULL;
};

struct NeuralDraftResult {
    DraftProposal proposal{};
    const float* d_draft_logits = nullptr;
    uint64_t drafter_time_us = 0ULL;
    bool used_cuda_graph = false;
};

// CUDA execution seam for neural speculative drafters operating over frozen target KV caches.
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

  protected:
    NeuralDrafter() = default;
};

} // namespace warp::speculative

#endif
