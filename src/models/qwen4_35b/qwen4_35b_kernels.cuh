#pragma once

#include "warp.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace warp::models::qwen4_35b {

// Unscaled (1.0x) BF16 embedding gather supporting both VRAM and UVA PortableMapped host tables.
// Writes zeros for any out-of-range or negative token_ids[r].
[[nodiscard]] warp_status_t qwen4_embed_gather_bf16(const __nv_bfloat16* table,
                                                    const int32_t* token_ids,
                                                    __nv_bfloat16* out_bf16, int64_t rows,
                                                    int hidden_dim, int64_t vocab_size,
                                                    cudaStream_t stream) noexcept;

// Overwrites visual placeholder rows overlapping [q_offset, q_offset + chunk_len) in d_embed_bf16
// from d_vision_embeds (unscaled BF16, executed prior to hc_init_streams).
[[nodiscard]] warp_status_t
qwen4_scatter_vision_embeds_bf16(const __nv_bfloat16* d_vision_embeds, __nv_bfloat16* d_embed_bf16,
                                 int32_t token_offset, int32_t token_count, size_t embed_row_offset,
                                 int32_t q_offset, int32_t chunk_len, int hidden_dim,
                                 cudaStream_t stream) noexcept;

// Fused FP32 shared-expert gate + residual merge:
//   out[r, d] = bf16(float(routed[r, d]) + sigmoid(dot(mlp_in[r], gate_w)) * float(shared[r, d]))
[[nodiscard]] warp_status_t qwen4_shared_gate_combine_bf16(
    const __nv_bfloat16* d_routed_bf16, const __nv_bfloat16* d_mlp_in_bf16,
    const __nv_bfloat16* d_shared_gate_w_bf16, const __nv_bfloat16* d_shared_ffn_bf16,
    __nv_bfloat16* d_out_bf16, int64_t rows, int hidden_dim, cudaStream_t stream) noexcept;

// Populates 1D logical KV positions [q_offset .. q_offset + chunk_len) for prefill QSA indexing.
[[nodiscard]] warp_status_t qwen4_fill_prefill_logical_pos(int32_t* d_out_pos, int32_t q_offset,
                                                           int32_t chunk_len,
                                                           cudaStream_t stream) noexcept;

// Populates 1D logical KV positions max(0, d_kv_lens[r] - 1) for decode QSA indexing.
[[nodiscard]] warp_status_t qwen4_compute_decode_logical_pos(const int32_t* d_kv_lens,
                                                             int32_t* d_out_pos, int32_t total_rows,
                                                             cudaStream_t stream) noexcept;

} // namespace warp::models::qwen4_35b
