#pragma once

#include "warp/attn/attn_types.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::attn {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Non-paged fused QKV preparation for head_dim in {256, 512}:
// - Reads fused d_qkv [total_tokens, (n_head + 2 * n_kv) * head_dim] BF16.
// - Q: direct (*w) FP32 RMSNorm (eps) -> full standard NeoX RoPE (all head_dim / 2 pairs) -> BF16.
// - K: direct (*w) FP32 RMSNorm (eps) -> full standard NeoX RoPE (all head_dim / 2 pairs) -> BF16.
// - V: unweighted FP32 RMSNorm (eps) -> BF16.
// - Writes packed d_q [total_tokens, n_head, head_dim], d_k [total_tokens, n_kv, head_dim],
//   and d_v [total_tokens, n_kv, head_dim].
struct AttnNonPagedQkvNormRopeParams {
    const __nv_bfloat16* d_qkv = nullptr;
    const __nv_bfloat16* d_q_norm_w = nullptr;
    const __nv_bfloat16* d_k_norm_w = nullptr;
    const int32_t* d_positions = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    int total_tokens = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    float rope_theta = 10000.0F;
    float eps = 1.0e-6F;
};

// Optional K-range continuation state sizing for HD=80 -> unpadded 72 bidirectional varlen FA2
// (exact bit-identical online softmax across K slices for < 64 SM cooperative preemption).
[[nodiscard]] constexpr size_t attn_nonpaged_kchunk_state_o_bytes(int num_q_tiles,
                                                                  int n_head) noexcept {
    return static_cast<size_t>(num_q_tiles) * static_cast<size_t>(n_head) * 128U * 10U *
           (4U * sizeof(float));
}

[[nodiscard]] constexpr size_t attn_nonpaged_kchunk_state_ml_bytes(int num_q_tiles,
                                                                   int n_head) noexcept {
    return static_cast<size_t>(num_q_tiles) * static_cast<size_t>(n_head) * 128U *
           (4U * sizeof(float));
}

// Non-paged bidirectional_varlen / isolated_questions FA2 with optional FP32 o * sigmoid(gate),
// optional symmetric bidirectional sliding window (|q - k| <= window_size), and optional K-chunk
// online-softmax continuation (HD=80, unpadded_head_dim=72, BidirectionalVarlen, gate=nullptr).
// - d_tiles points to device-resident AttnNonPagedQTileDesc entries; launch indexes
//   d_tiles[tile_offset .. tile_offset + num_q_tiles).
// - *_row_stride == 0 -> tightly packed row width in BF16 elements.
// - unpadded_head_dim == 0 or == cfg.head_dim stores full padded head_dim; unpadded_head_dim == 72
//   with cfg.head_dim == 80 (gate == nullptr) stores packed 72-elem BF16 heads directly from SMEM.
// - gate == nullptr disables gating; for interleaved q_proj [T_q, n_head, 2 * head_dim], pass
//   gate = q_proj + head_dim, gate_head_stride = 2 * head_dim, gate_row_stride = 0.
// - window_size == 0 inherits cfg.window_size; > 0 enforces inclusive |q - k| <= window_size.
// - k_chunk_len == 0 disables K-chunking (single-launch full span). When k_chunk_len > 0 (positive
//   multiple of 32), each launch runs [span0_k_beg + k_chunk_offset, min(span0_k_end, ...)),
//   saving/reloading exact register (o_acc, m, l) via 16 B-aligned d_kchunk_state_{o,ml} until
//   k_chunk_finalize == true normalizes and writes BF16 output.
struct AttnNonPagedParams {
    const __nv_bfloat16* q = nullptr;
    const __nv_bfloat16* k = nullptr;
    const __nv_bfloat16* v = nullptr;
    __nv_bfloat16* out = nullptr;
    const __nv_bfloat16* gate = nullptr;
    int64_t q_row_stride = 0LL;
    int64_t k_row_stride = 0LL;
    int64_t v_row_stride = 0LL;
    int64_t out_row_stride = 0LL;
    int64_t gate_row_stride = 0LL;
    int gate_head_stride = 0;
    int total_q = 0;
    int total_k = 0;
    const AttnNonPagedQTileDesc* d_tiles = nullptr;
    int num_q_tiles = 0;
    AttnNonPagedConfig cfg{};
    int unpadded_head_dim = 0;
    int tile_offset = 0;
    int32_t window_size = 0;
    int k_chunk_offset = 0;
    int k_chunk_len = 0;
    bool k_chunk_finalize = true;
    float* d_kchunk_state_o = nullptr;
    float* d_kchunk_state_ml = nullptr;
};

[[nodiscard]] warp_status_t attn_nonpaged_prepare(const AttnNonPagedConfig& cfg) noexcept;

[[nodiscard]] warp_status_t
attn_qkv_norm_rope_nonpaged_bf16(const AttnNonPagedQkvNormRopeParams& params,
                                 cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_nonpaged_bf16(const AttnNonPagedParams& params,
                                               cudaStream_t stream) noexcept;

namespace detail {

[[nodiscard]] warp_status_t prepare_nonpaged_split_d_hd512_kernels() noexcept;

[[nodiscard]] warp_status_t launch_nonpaged_split_d_hd512(const AttnNonPagedParams& params,
                                                          size_t q_stride, size_t k_stride,
                                                          size_t v_stride, size_t out_stride,
                                                          int32_t window_size,
                                                          cudaStream_t stream) noexcept;

} // namespace detail

#endif

} // namespace warp::attn
