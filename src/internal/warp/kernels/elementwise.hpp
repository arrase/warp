#pragma once

#include "warp.h"

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

enum class WarpElemDType : uint8_t {
    BF16 = 0U,
    F32 = 1U,
    F16 = 2U,
};

inline constexpr int64_t kRopeLoEntries = 256LL;

// Precondition when rotary_pairs > 0: lo and hi must be non-null and 8-byte aligned for float2
// loads.
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
    int head_dim = 0;
    int rotary_pairs = 0;
    int64_t max_positions = 0;
};

[[nodiscard]] size_t rope_lo_floats(int rotary_pairs) noexcept;

[[nodiscard]] size_t rope_hi_floats(int rotary_pairs, int64_t max_positions) noexcept;

[[nodiscard]] warp_status_t build_rope_table(int head_dim, int rotary_pairs, double theta,
                                             int64_t max_positions, std::span<float> lo_out,
                                             std::span<float> hi_out) noexcept;

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

[[nodiscard]] warp_status_t rmsnorm_f32_to_bf16(const float* x, const void* weight,
                                                WarpElemDType weight_dtype, __nv_bfloat16* out,
                                                int64_t rows, int hidden_dim, float eps,
                                                cudaStream_t stream,
                                                float weight_offset = 0.0F) noexcept;

[[nodiscard]] warp_status_t rmsnorm_bf16_to_bf16(const __nv_bfloat16* x, const void* weight,
                                                 WarpElemDType weight_dtype, bool with_scale,
                                                 __nv_bfloat16* out, int64_t rows, int hidden_dim,
                                                 float eps, cudaStream_t stream,
                                                 float weight_offset = 0.0F) noexcept;

// Per-head BF16 RMSNorm over a row-strided [rows, n_heads, head_dim] slice (e.g., Q/K/V slices of
// fused SWA or Global QKV projections). Row r, head h starts at
// x + (r * in_row_stride) + (h * head_dim) and writes to out + (r * out_row_stride) +
// (h * head_dim). Requires in_row_stride >= n_heads * head_dim and
// out_row_stride >= n_heads * head_dim.
[[nodiscard]] warp_status_t
rmsnorm_heads_bf16_to_bf16(const __nv_bfloat16* x, const void* weight, WarpElemDType weight_dtype,
                           bool with_scale, __nv_bfloat16* out, int64_t rows, int n_heads,
                           int head_dim, int64_t in_row_stride, int64_t out_row_stride, float eps,
                           cudaStream_t stream, float weight_offset = 0.0F) noexcept;

[[nodiscard]] warp_status_t residual_add_rmsnorm(float* x_residual, const __nv_bfloat16* branch_out,
                                                 const void* post_norm_w, WarpElemDType w_dtype,
                                                 int64_t rows, int hidden_dim, float eps,
                                                 cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
residual_add_rmsnorm_scale(float* x_residual, const __nv_bfloat16* mlp_out, const void* post_norm_w,
                           WarpElemDType w_dtype, const void* layer_scalar,
                           WarpElemDType scalar_dtype, int64_t rows, int hidden_dim, float eps,
                           cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t residual_add_rmsnorm_scale_next_norm(
    float* x_residual, const __nv_bfloat16* mlp_out, const void* post_norm_w, WarpElemDType w_dtype,
    const void* layer_scalar, WarpElemDType scalar_dtype, const void* next_input_w,
    WarpElemDType next_w_dtype, __nv_bfloat16* next_out, int64_t rows, int hidden_dim, float eps,
    cudaStream_t stream) noexcept;

// Fused parallel-FFN entry over an FP32 residual [rows, hidden_dim]: reads x_residual_f32 once,
// computes inv_rms = 1 / sqrt(mean(x^2) + eps) once, and writes:
//   - out_pre_ffw_1   = bf16(x * inv_rms * (weight_offset + w_pre_ffw_1))
//   - out_pre_ffw_2   = bf16(x * inv_rms * (weight_offset + w_pre_ffw_2))
//   - out_router_bf16 = bf16(x * inv_rms * (1 / sqrt(hidden_dim)) * w_router_scale)
// All weight pointers support WarpElemDType::{BF16, F32, F16}.
struct ParallelFfnInputsF32Params {
    const float* x_residual_f32 = nullptr;
    const void* w_pre_ffw_1 = nullptr;
    WarpElemDType w_pre_ffw_1_dtype = WarpElemDType::BF16;
    const void* w_pre_ffw_2 = nullptr;
    WarpElemDType w_pre_ffw_2_dtype = WarpElemDType::BF16;
    const void* w_router_scale = nullptr;
    WarpElemDType w_router_scale_dtype = WarpElemDType::F32;
    __nv_bfloat16* out_pre_ffw_1 = nullptr;
    __nv_bfloat16* out_pre_ffw_2 = nullptr;
    __nv_bfloat16* out_router_bf16 = nullptr;
    int64_t rows = 0LL;
    int hidden_dim = 0;
    float eps = 1.0e-6F;
    float weight_offset = 0.0F;
};

// Fused parallel-FFN exit over an FP32 residual [rows, hidden_dim]:
//   n1 = rmsnorm_f32(h_branch_1, w_post_1, eps)
//   n2 = rmsnorm_f32(h_branch_2, w_post_2, eps)
//   x_residual_f32 = (x_residual_f32 + rmsnorm_f32(n1 + n2, w_post_ffw, eps)) * layer_scalar
// When next_input_w != nullptr && next_out != nullptr, simultaneously writes:
//   next_out = bf16(rmsnorm_f32(x_residual_f32, next_input_w, eps))
// When both next_input_w and next_out are nullptr, skips the next-layer norm.
// All weight and scalar pointers support WarpElemDType::{BF16, F32, F16}.
struct ParallelFfnMergeParams {
    float* x_residual_f32 = nullptr;
    const __nv_bfloat16* h_branch_1 = nullptr;
    const __nv_bfloat16* h_branch_2 = nullptr;
    const void* w_post_1 = nullptr;
    const void* w_post_2 = nullptr;
    const void* w_post_ffw = nullptr;
    const void* layer_scalar = nullptr;
    const void* next_input_w = nullptr;
    __nv_bfloat16* next_out = nullptr;
    int64_t rows = 0LL;
    int hidden_dim = 0;
    float eps = 1.0e-6F;
    WarpElemDType w_post_1_dtype = WarpElemDType::BF16;
    WarpElemDType w_post_2_dtype = WarpElemDType::BF16;
    WarpElemDType w_post_ffw_dtype = WarpElemDType::BF16;
    WarpElemDType layer_scalar_dtype = WarpElemDType::BF16;
    WarpElemDType next_input_w_dtype = WarpElemDType::BF16;
};

[[nodiscard]] warp_status_t parallel_ffn_inputs_f32(const ParallelFfnInputsF32Params& params,
                                                    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
parallel_ffn_merge_residual_scale_next_norm(const ParallelFfnMergeParams& params,
                                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t geglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                                       int64_t rows, int ffn_dim, cudaStream_t stream) noexcept;

// Fused SwiGLU: gate_up is [rows, 2 * ffn_dim] ([gate | up] per row), out is [rows, ffn_dim].
[[nodiscard]] warp_status_t swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                                        int64_t rows, int ffn_dim, cudaStream_t stream) noexcept;

// Separate-buffer SwiGLU: gate, up, and out are each [rows, ffn_dim].
[[nodiscard]] warp_status_t swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                        __nv_bfloat16* out, int64_t rows, int ffn_dim,
                                        cudaStream_t stream) noexcept;

// Row r, head h starts at x + (r * row_stride) + (h * head_stride); head_stride >= tab.head_dim.
// row_stride == 0 selects contiguous layout (n_heads * head_stride); nonzero row_stride must be
// >= n_heads * head_stride.
[[nodiscard]] warp_status_t rope_apply_bf16(__nv_bfloat16* x, const int32_t* positions,
                                            const RopeTab& tab, int64_t rows, int n_heads,
                                            int head_stride, int64_t row_stride,
                                            cudaStream_t stream) noexcept;

// Contiguous-row convenience overload (row_stride = n_heads * head_stride).
[[nodiscard]] warp_status_t rope_apply_bf16(__nv_bfloat16* x, const int32_t* positions,
                                            const RopeTab& tab, int64_t rows, int n_heads,
                                            int head_stride, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t embed_gather_bf16_to_f32(const __nv_bfloat16* table,
                                                     const int32_t* token_ids, float* out_residual,
                                                     int64_t rows, int hidden_dim,
                                                     int64_t vocab_size, float scale,
                                                     cudaStream_t stream) noexcept;

// Unscaled row gather: dst[i, :] = src[indices[i], :] (writes 0 for out-of-range indices).
[[nodiscard]] warp_status_t gather_rows_bf16(const __nv_bfloat16* src, const int32_t* indices,
                                             __nv_bfloat16* dst, int64_t num_indices,
                                             int hidden_dim, int64_t src_rows,
                                             cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t gather_rows_f32(const float* src, const int32_t* indices, float* dst,
                                            int64_t num_indices, int hidden_dim, int64_t src_rows,
                                            cudaStream_t stream) noexcept;

// In-place pre-norm residual addition: x_residual[i] = bf16(float(x_residual[i]) + float(branch)).
[[nodiscard]] warp_status_t residual_add_bf16(__nv_bfloat16* x_residual,
                                              const __nv_bfloat16* branch_out, int64_t rows,
                                              int hidden_dim, cudaStream_t stream) noexcept;

// In-place FP32 residual addition: x_residual[i] += float(branch_out[i]).
[[nodiscard]] warp_status_t residual_add_f32_bf16(float* x_residual,
                                                  const __nv_bfloat16* branch_out, int64_t rows,
                                                  int hidden_dim, cudaStream_t stream) noexcept;

// Fused in-place pre-norm residual addition + RMSNorm (matching rmsnorm.cu FP32 semantics).
[[nodiscard]] warp_status_t
residual_add_prenorm_bf16(__nv_bfloat16* x_residual, const __nv_bfloat16* branch_out,
                          const void* next_norm_w, WarpElemDType w_dtype, __nv_bfloat16* next_out,
                          int64_t rows, int hidden_dim, float eps, cudaStream_t stream,
                          float weight_offset = 0.0F) noexcept;

[[nodiscard]] warp_status_t residual_add_prenorm_f32(float* x_residual,
                                                     const __nv_bfloat16* branch_out,
                                                     const void* next_norm_w, WarpElemDType w_dtype,
                                                     __nv_bfloat16* next_out, int64_t rows,
                                                     int hidden_dim, float eps, cudaStream_t stream,
                                                     float weight_offset = 0.0F) noexcept;

// Fused narrow-output BF16 dual linear projection reading x [rows, k_dim] once and writing
// separate contiguous outputs out_a = x @ w_a^T and out_b = x @ w_b^T ([rows, out_dim]).
[[nodiscard]] warp_status_t
bf16_dual_proj_split_out(const __nv_bfloat16* x, const __nv_bfloat16* w_a, const __nv_bfloat16* w_b,
                         __nv_bfloat16* out_a, __nv_bfloat16* out_b, int64_t rows, int out_dim,
                         int k_dim, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t logit_softcap_f32(float* logits, int64_t count, float cap,
                                              cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
