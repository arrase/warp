#pragma once

#include <cstdint>

namespace warp::kernels {

// Exact 4-op CUDA 13.1 / PTX 9.1 conversion of 2 packed OCP FP8 E4M3 bytes -> 2 packed BF16 values.
// Low byte -> result[15:0], high byte -> result[31:16]. Exact for all 254 finite E4M3 codes
// (preserving -0.0 and subnormals); maps 0x7F/0xFF to canonical BF16 NaN.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_bits(uint16_t packed) noexcept {
    uint32_t out = 0U;
    asm("{ .reg .b32 h2;\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 f0, f1;\n"
        "  cvt.rn.f16x2.e4m3x2 h2, %1;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 f0, h0;\n"
        "  cvt.f32.f16 f1, h1;\n"
        "  cvt.rn.bf16x2.f32 %0, f1, f0; }\n"
        : "=r"(out)
        : "h"(packed));
    return out;
}

// Exact conversion of a single E4M3 / UE4M3 scale byte (valid UE4M3 in [0x00, 0x7E]) to FP32.
__device__ __forceinline__ float ue4m3_to_f32(uint8_t s) noexcept {
    const auto in16 = static_cast<uint16_t>(s);
    float out = 0.0F;
    asm("{ .reg .b32 h2;\n"
        "  .reg .b16 h0, h1;\n"
        "  cvt.rn.f16x2.e4m3x2 h2, %1;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 %0, h0; }\n"
        : "=f"(out)
        : "h"(in16));
    return out;
}

// Unpacks 4 consecutive E4M3 bytes in w into two BF16x2 words:
// bytes [0,1] -> u0 (lo, hi), bytes [2,3] -> u1 (lo, hi).
__device__ __forceinline__ void unpack_e4m3x4_bf16x2(uint32_t w, uint32_t& u0,
                                                     uint32_t& u1) noexcept {
    u0 = e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(w));
    u1 = e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(w >> 16U));
}

// sm_120a-only FP4 E2M1 conversion primitives. Hidden on non-120a device compilation so accidental
// use in baseline sm_120 translation units fails at compile time.
#if !defined(__CUDA_ARCH__) ||                                                                     \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)

// Exact 4-op CUDA 13.1 / PTX 9.1 conversion of 2 packed E2M1 nibbles -> 2 packed BF16 values.
// Low nibble [3:0] -> result[15:0], high nibble [7:4] -> result[31:16]. Exact for all 16 E2M1
// codes including -0.0 (0x8 -> 0x8000).
__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_bits(uint8_t packed) noexcept {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200
    const auto in16 = static_cast<uint16_t>(packed);
    uint32_t out = 0U;
    asm("{ .reg .b8 b_lo, b_hi;\n"
        "  .reg .b32 h2;\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 f0, f1;\n"
        "  mov.b16 {b_lo, b_hi}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 h2, b_lo;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 f0, h0;\n"
        "  cvt.f32.f16 f1, h1;\n"
        "  cvt.rn.bf16x2.f32 %0, f1, f0; }\n"
        : "=r"(out)
        : "h"(in16));
    return out;
#else
    (void)packed;
    return 0U;
#endif
}

// Rounds two FP32 values to packed E2M1 nibbles (RNE, satfinite):
// returns nib(v0) | (nib(v1) << 4).
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float v0, float v1) noexcept {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200
    uint16_t storage = 0U;
    // PTX cvt.rn.satfinite.e2m1x2.f32 d, a, b writes b into d[3:0] and a into d[7:4].
    asm("{ .reg .b8 t;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n"
        "  mov.b16 %0, {t, 0}; }\n"
        : "=h"(storage)
        : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(storage);
#else
    (void)v0;
    (void)v1;
    return 0U;
#endif
}

// Unpacks 8 consecutive E2M1 nibbles in w (row_k_lo_hi order) into four BF16x2 words:
// nibs [0,1] -> u0, [2,3] -> u1, [4,5] -> u2, [6,7] -> u3.
__device__ __forceinline__ void unpack_e2m1x8_bf16x2(uint32_t w, uint32_t& u0, uint32_t& u1,
                                                     uint32_t& u2, uint32_t& u3) noexcept {
    u0 = e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w));
    u1 = e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w >> 8U));
    u2 = e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w >> 16U));
    u3 = e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(w >> 24U));
}

#endif

} // namespace warp::kernels
