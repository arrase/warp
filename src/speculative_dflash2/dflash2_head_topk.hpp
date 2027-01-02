#pragma once

#include "warp.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::speculative_dflash2 {

struct Dflash2HeadTopKParams {
    const __nv_bfloat16* d_x_bf16 = nullptr;    // [cols, hidden_size] (e.g. [7*B, 2048])
    const uint8_t* d_lm_head_fp8 = nullptr;     // [vocab_size, hidden_size] E4M3
    const float* d_lm_head_scale_inv = nullptr; // device scalar FP32 (w_f32 = fp8 * scale_inv)
    const int32_t* d_row_ids = nullptr;         // [padded_rows], valid in [0, vocab_size) or -1
    int32_t padded_rows = 0;                    // multiple of 128 (e.g. 25,088 = 196 * 128)
    int32_t cols = 0;                           // 7 * B (e.g. 7, 14, 21, 28...)
    int32_t hidden_size = 2048;                 // multiple of 64
    int32_t vocab_size = 248320;
    int32_t top_k = 16;                 // 1..16 (16 for DFlash 2)
    int32_t* d_topk_ids_out = nullptr;  // [cols, top_k]
    float* d_topk_logits_out = nullptr; // [cols, top_k] (raw logits = dot * (*d_lm_head_scale_inv))
    void* d_scratch = nullptr;          // partial merge buffers inside drafter working scratch
    size_t scratch_bytes = 0U;
    bool use_pdl = false;
};

[[nodiscard]] size_t dflash2_head_topk_scratch_bytes(int32_t padded_rows, int32_t cols,
                                                     int32_t top_k) noexcept;
[[nodiscard]] warp_status_t dflash2_head_topk_fp8_sm120(const Dflash2HeadTopKParams& params,
                                                        cudaStream_t stream) noexcept;

} // namespace warp::speculative_dflash2
