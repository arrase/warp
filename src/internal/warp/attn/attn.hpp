#pragma once

#include "warp/attn/attn_types.hpp"
#include "warp/kernels/elementwise.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::attn {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Device-resident paged VA_KV descriptor for CUDA Graph-safe attention and KV append.
// UnifiedKV/VOnly: sequence s, logical block b uses d_block_tables[s * max_logical_blocks_per_seq +
// b]. SplitKV: K uses d_block_tables[2 * (s * max_logical_blocks_per_seq + b)], V uses +1.
struct AttnKvTableDeviceView {
    void* kv_base_va = nullptr;
    const uint32_t* d_block_tables = nullptr;
    int max_logical_blocks_per_seq = 0;
    uint32_t guard_block_id = 0U;
};

// Pointer and stride defaults across attention parameter structs:
// - *_row_stride == 0       -> tightly packed row width in BF16 elements.
// - d_row_to_seq == nullptr -> all rows map to sequence 0.
// - d_kv_lens == nullptr    -> row r uses effective KV length d_positions[r] + 1.

struct AttnAppendParams {
    const __nv_bfloat16* k_src = nullptr;
    const __nv_bfloat16* v_src = nullptr;
    int64_t k_row_stride = 0LL; // 0 -> tightly packed (n_kv * head_dim)
    int64_t v_row_stride = 0LL; // 0 -> tightly packed (n_kv * head_dim)
    int total_rows = 0;
    const int32_t* d_row_to_seq = nullptr; // nullptr -> seq 0
    const int32_t* d_positions = nullptr;
    AttnKvTableDeviceView kv_table{};
    AttnLayerConfig cfg{};
};

struct AttnPrepAppendParams {
    const __nv_bfloat16* qkv_src = nullptr;
    int64_t qkv_row_stride = 0LL; // 0 -> tightly packed ((n_head + (k_eq_v ? 1 : 2) * n_kv) * hd)
    __nv_bfloat16* q_out = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    float eps = 1.0e-6F;
    warp::kernels::RopeTab rope_tab{};
    int total_rows = 0;
    const int32_t* d_row_to_seq = nullptr; // nullptr -> seq 0
    const int32_t* d_positions = nullptr;
    AttnKvTableDeviceView kv_table{};
    AttnLayerConfig cfg{};
};

// Q-only per-head preparation (zero VA_KV reads/writes): applies direct (weight_offset + w)
// per-head FP32 RMSNorm (or unweighted RMSNorm when q_norm_w == nullptr) and NeoX RoPE/p-RoPE.
// Supports head_dim in {64, 128, 256, 512}. q_out is tightly packed [total_rows, n_head, head_dim]
// and may alias q_src when q_in_row_stride is tightly packed (or total_rows == 1).
struct AttnPrepQOnlyParams {
    const __nv_bfloat16* q_src = nullptr;
    int64_t q_in_row_stride = 0LL; // 0 -> tightly packed (n_head * head_dim)
    __nv_bfloat16* q_out = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr; // nullptr -> unweighted RMSNorm
    float eps = 1.0e-6F;
    float weight_offset = 0.0F;
    warp::kernels::RopeTab rope_tab{};
    int total_rows = 0;
    const int32_t* d_positions = nullptr;
    int n_head = 0;
    int head_dim = 0;
};

struct AttnPrefillParams {
    const __nv_bfloat16* q = nullptr;
    __nv_bfloat16* out = nullptr;
    int q_len = 0;
    int q_offset = 0;
    int kv_len = 0;
    int seq_id = 0;
    const __nv_bfloat16* k_norm_w = nullptr;
    warp::kernels::RopeTab rope_tab{};
    AttnKvTableDeviceView kv_table{};
    AttnLayerConfig cfg{};
    const AttnBidirSpan* d_bidir_spans = nullptr;
    int num_bidir_spans = 0;
};

struct AttnDecodeParams {
    const __nv_bfloat16* q = nullptr;
    __nv_bfloat16* out = nullptr;
    int total_rows = 0;
    const int32_t* d_row_to_seq = nullptr; // nullptr -> seq 0
    const int32_t* d_positions = nullptr;
    const int32_t* d_kv_lens = nullptr; // nullptr -> d_positions[r] + 1
    int max_kv_len = 0;
    const __nv_bfloat16* k_norm_w = nullptr;
    warp::kernels::RopeTab rope_tab{};
    AttnKvTableDeviceView kv_table{};
    AttnLayerConfig cfg{};
    int sm_count = 0;
    int min_kv_per_split = kAttnMinKvPerSplit;
    void* scratch = nullptr;
    size_t scratch_bytes = 0U;
};

// Non-paged Q/K preparation: de-interleave Q from [q_h | gate_h], apply (weight_offset + w)
// per-head RMSNorm, and apply partial NeoX RoPE via RopeTab.
// - q_rows > 0 prepares Q (requires q_proj, q_out, q_norm_w, d_q_positions).
// - k_rows > 0 prepares K (requires k_in, k_out, k_norm_w, d_k_positions; k_out may alias k_in).
// - At least one of q_rows or k_rows must be > 0.
struct AttnNonPagedQkvPrepParams {
    const __nv_bfloat16* q_proj = nullptr;
    __nv_bfloat16* q_out = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const int32_t* d_q_positions = nullptr;
    int q_rows = 0;
    int q_in_head_stride = 0; // 0 -> 2 * head_dim (interleaved [q_h | gate_h])

    const __nv_bfloat16* k_in = nullptr;
    __nv_bfloat16* k_out = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const int32_t* d_k_positions = nullptr;
    int k_rows = 0;

    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    float eps = 1.0e-6F;
    float weight_offset = 1.0F;
    warp::kernels::RopeTab rope_tab{};
};

// Non-paged bidirectional_varlen / isolated_questions FA2 with optional FP32 o * sigmoid(gate).
// - d_tiles points to device-resident AttnNonPagedQTileDesc entries; launch indexes
//   d_tiles[tile_offset .. tile_offset + num_q_tiles).
// - *_row_stride == 0 -> tightly packed row width in BF16 elements.
// - unpadded_head_dim == 0 or == cfg.head_dim stores full padded head_dim; unpadded_head_dim == 72
//   with cfg.head_dim == 80 (gate == nullptr) stores packed 72-elem BF16 heads directly from SMEM.
// - gate == nullptr disables gating; for interleaved q_proj [T_q, n_head, 2 * head_dim], pass
//   gate = q_proj + head_dim, gate_head_stride = 2 * head_dim, gate_row_stride = 0.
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
};

[[nodiscard]] warp_status_t attn_prepare(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t kv_cache_append_bf16(const AttnAppendParams& params,
                                                 cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_prep_and_kv_append_bf16(const AttnPrepAppendParams& params,
                                                         cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_prep_q_only_bf16(const AttnPrepQOnlyParams& params,
                                                  cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_prefill_paged_bf16(const AttnPrefillParams& params,
                                                    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_decode_paged_bf16(const AttnDecodeParams& params,
                                                   cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_nonpaged_prepare(const AttnNonPagedConfig& cfg) noexcept;

[[nodiscard]] warp_status_t attn_qkv_prep_gated_bf16(const AttnNonPagedQkvPrepParams& params,
                                                     cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t attn_nonpaged_bf16(const AttnNonPagedParams& params,
                                               cudaStream_t stream) noexcept;

#endif

} // namespace warp::attn
