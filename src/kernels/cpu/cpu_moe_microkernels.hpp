#pragma once

#include <cstddef>
#include <cstdint>

// Strictly POD-only header shared between baseline x86-64 orchestrator and isolated SIMD TUs
// (moe_kernels_avx2.cpp, moe_kernels_avx2_vnni.cpp).
//
// INVARIANTS (enforced by tools/check_isa_isolation.py):
//   - Zero STL headers with code, zero warp/moe_layout.hpp, zero warp.h.
//   - Zero non-static inline functions, zero templates, zero static constructors.
//   - Planar even/odd activation layout per 64-element block:
//       [32 even-k int8: a[0], a[2], ..., a[62] | 32 odd-k int8: a[1], a[3], ..., a[63]]
//     (and [16 even | 16 odd] for any trailing 32-element block when K % 64 == 32).

namespace warp::kernels::cpu_detail {

constexpr uint8_t kCpuActGeGlu = 0U;
constexpr uint8_t kCpuActSwiGlu = 1U;

// Addressing contract:
//   - `codes` and `scales_f16` remain un-offset matrix bases indexed at `row_start + lr` for
//     `lr in [0, row_count)`.
//   - Caller pre-offsets `out_f32` to `row_start` (e.g. `h_y_cpu_f32 + row_start` with
//     `out_stride = H`, or a `[nt, row_count]` tile buffer with `out_stride = row_count`), so
//     microkernels always address `out_f32[dst_t * out_stride + lr]` for `lr in [0, row_count)`
//     without adding `row_start`.
struct CpuInt4TileArgs {
    const uint8_t* codes;       // Un-offset matrix codes base [N, K/2], row_k_lo_hi
    const uint16_t* scales_f16; // Un-offset matrix F16 scales base [N/64, K/32, 64], tile_n64_k32
    const int8_t* act_q8;       // Quantized activations [max_tok, K], planar even/odd
    const float* act_scales;    // Per-G32 activation scales [max_tok, K/32]
    const int32_t* act_sums;    // Per-G32 exact sum(a) [max_tok, K/32]
    float* out_f32; // Pre-offset to row_start; addressed at out_f32[dst_t * out_stride + lr]
    const uint8_t* src_token_ids;    // Nullable [nt]; nullptr -> identity 0..nt-1
    const uint8_t* dst_token_ids;    // Nullable [nt]; nullptr -> identity 0..nt-1
    const float* accumulate_weights; // Nullable [nt]; nullptr -> write, non-null -> += w[t] * val
    uint32_t row_start;              // First output row (multiple of 64 in production)
    uint32_t row_count;              // Output rows in this tile
    uint32_t k;                      // Inner dimension (multiple of 32)
    uint32_t nt;                     // Active token count (1..16)
    uint32_t out_stride;             // Output row stride in floats (>= row_count)
};

// Addressing and scaling contract:
//   - `codes` and `scales_ue4m3` remain un-offset matrix bases indexed at `row_start + lr` for
//     `lr in [0, row_count)`.
//   - Caller pre-offsets `out_f32` to `row_start` (e.g. `h_y_cpu_f32 + row_start` with
//     `out_stride = H`, or a `[nt, row_count]` tile buffer with `out_stride = row_count`), so
//     microkernels always address `out_f32[dst_t * out_stride + lr]` for `lr in [0, row_count)`
//     without adding `row_start`.
//   - Writes `global_scale * dot` when `accumulate_weights == nullptr`, or accumulates
//     `out += w[t] * (global_scale * dot)` when `accumulate_weights != nullptr`.
struct CpuNvfp4TileArgs {
    const uint8_t* codes;        // Un-offset matrix codes base [N, K/2], row_k_lo_hi
    const uint8_t* scales_ue4m3; // Un-offset matrix 128x4 scale atoms [N/128, K/64, 512]
    const int8_t* act_q8;        // Quantized activations [max_tok, K], planar even/odd
    const float* act_scales_g16; // Per-G16 activation scales [max_tok, K / 16]
    const int32_t* act_sums_g16; // Exact per-G16 sum(a) [max_tok, K / 16]
    float* out_f32; // Pre-offset to row_start; addressed at out_f32[dst_t * out_stride + lr]
    const uint8_t* src_token_ids; // Nullable [nt]; nullptr -> identity 0..nt-1
    const uint8_t* dst_token_ids; // Nullable [nt]; nullptr -> identity 0..nt-1
    const float*
        accumulate_weights; // Nullable [nt]; nullptr -> write, non-null -> += w[t] * (global_scale * dot)
    float global_scale;  // Per-expert FP32 global scale (s_gate / s_up / s_down)
    uint32_t row_start;  // First output row (multiple of 128)
    uint32_t row_count;  // Output rows in this tile (multiple of 128)
    uint32_t k;          // Inner dimension (multiple of 64)
    uint32_t nt;         // Active token count (1..16)
    uint32_t out_stride; // Output row stride in floats (>= row_count)
};

using Int4GemmTileFn = void (*)(const CpuInt4TileArgs*) noexcept;

// Single-token raw INT4 dot product contract (cpu_moe_int4_raw_dot_*):
//   - `codes`: [row_count, k / 2], row_k_lo_hi packed nibbles.
//   - `act_q8`: single-token planar even/odd `act_q8[k]` (`k % 32 == 0`).
//   - `dot_out`: row-major `int32_t[row_count * (k / 32)]`; writes raw unsigned u8 * s8 dot
//     `sum_{g32} nib * a` (direct `vpdpbusd` output before offset subtraction), guaranteed
//     bit-exact (`==`) across scalar, `avx2`, and `avx2_vnni`.
using Int4RawDotFn = void (*)(const uint8_t*, const int8_t*, int32_t*, uint32_t, uint32_t) noexcept;

// Returns `true` on success and `false` if any `scale_ue4m3 > 0x7E` is encountered (zero OOB LUT
// read).
using Nvfp4GemmTileFn = bool (*)(const CpuNvfp4TileArgs*) noexcept;

// Single-token raw NVFP4 dot product contract (cpu_moe_nvfp4_raw_dot_*):
//   - `codes`: [row_count, k / 2], row_k_lo_hi packed E2M1 nibbles.
//   - `act_q8`: single-token planar even/odd `act_q8[k]` (`k % 64 == 0`).
//   - `dot_out`: row-major `int32_t[row_count * (k / 16)]`; writes raw unsigned u8 * s8 dot
//     `sum_{g16} (2*E2M1 + 12) * a` (direct `vpdpbusd` output before offset subtraction), guaranteed
//     bit-exact (`==`) across scalar, `avx2`, and `avx2_vnni`.
using Nvfp4RawDotFn = void (*)(const uint8_t*, const int8_t*, int32_t*, uint32_t,
                               uint32_t) noexcept;
using SimdActFn = void (*)(const float*, const float*, float*, uint32_t, uint8_t) noexcept;

struct CpuMoeIsaOps {
    Int4GemmTileFn int4_gemm_tile;
    Int4RawDotFn int4_raw_dot;
    Nvfp4GemmTileFn nvfp4_gemm_tile;
    Nvfp4RawDotFn nvfp4_raw_dot;
    SimdActFn simd_activation; // nullptr on scalar SSE2
};

// Baseline x86-64 scalar kernels (moe_kernels_scalar.cpp).
void cpu_moe_int4_gemm_tile_scalar(const CpuInt4TileArgs* args) noexcept;
void cpu_moe_int4_raw_dot_scalar(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                 uint32_t row_count, uint32_t k) noexcept;
bool cpu_moe_nvfp4_gemm_tile_scalar(const CpuNvfp4TileArgs* args) noexcept;
void cpu_moe_nvfp4_raw_dot_scalar(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                  uint32_t row_count, uint32_t k) noexcept;

// Isolated AVX2 kernels (moe_kernels_avx2.cpp: -mavx2 -mfma -mf16c -mno-avxvnni -mno-avx512f -fno-lto).
void cpu_moe_int4_gemm_tile_avx2(const CpuInt4TileArgs* args) noexcept;
void cpu_moe_int4_raw_dot_avx2(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                               uint32_t row_count, uint32_t k) noexcept;
bool cpu_moe_nvfp4_gemm_tile_avx2(const CpuNvfp4TileArgs* args) noexcept;
void cpu_moe_nvfp4_raw_dot_avx2(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                uint32_t row_count, uint32_t k) noexcept;
void cpu_moe_activation_avx2(const float* gate, const float* up, float* out, uint32_t count,
                             uint8_t activation_kind) noexcept;

// Isolated AVX2+VNNI kernels (moe_kernels_avx2_vnni.cpp: -mavx2 -mfma -mf16c -mavxvnni -mno-avx512f -fno-lto).
void cpu_moe_int4_gemm_tile_avx2_vnni(const CpuInt4TileArgs* args) noexcept;
void cpu_moe_int4_raw_dot_avx2_vnni(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                    uint32_t row_count, uint32_t k) noexcept;
bool cpu_moe_nvfp4_gemm_tile_avx2_vnni(const CpuNvfp4TileArgs* args) noexcept;
void cpu_moe_nvfp4_raw_dot_avx2_vnni(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                     uint32_t row_count, uint32_t k) noexcept;

// Baseline x86-64 quantization and scalar activation helpers (cpu_moe_quant.cpp, cpu_moe_activation.cpp).
void cpu_moe_quantize_bf16_g32(const uint16_t* x_bf16, uint32_t k, int8_t* act_q8_out,
                               float* act_scales_out, int32_t* act_sums_out) noexcept;
void cpu_moe_quantize_f32_g32(const float* x_f32, uint32_t k, int8_t* act_q8_out,
                              float* act_scales_out, int32_t* act_sums_out) noexcept;
void cpu_moe_quantize_bf16_nvfp4(const uint16_t* x_bf16, uint32_t k, int8_t* act_q8_out,
                                 float* act_scales_g16_out, int32_t* act_sums_g16_out) noexcept;
void cpu_moe_quantize_f32_nvfp4(const float* x_f32, uint32_t k, int8_t* act_q8_out,
                                float* act_scales_g16_out, int32_t* act_sums_g16_out) noexcept;
void cpu_moe_activation_scalar(const float* gate, const float* up, float* out, uint32_t count,
                               uint8_t activation_kind) noexcept;

} // namespace warp::kernels::cpu_detail
