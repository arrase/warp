#pragma once

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::qsa::detail {

inline constexpr int kWarpSize = 32;
inline constexpr uint32_t kTailHeaderU32Count = 4U;
inline constexpr float kFp8E4M3Max = 448.0F;
inline constexpr float kFp4E2M1Max = 6.0F;
inline constexpr float kUe4m3MinPos = 0x1p-9F;
inline constexpr float kInt8Max = 127.0F;
inline constexpr float kFp16MaxFinite = 65504.0F;
inline constexpr float kFwht256Scale = 0.0625F; // 1 / sqrt(256)
inline constexpr float kLog2E = 1.4426950408889634F;

[[nodiscard]] inline bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] inline bool is_valid_kv_table(const QsaKvTableDeviceView& kv_table) noexcept {
    return kv_table.kv_base_va != nullptr && kv_table.d_block_tables != nullptr &&
           kv_table.max_logical_blocks_per_seq > 0 && is_aligned(kv_table.kv_base_va, 16U) &&
           is_aligned(kv_table.d_block_tables, alignof(uint32_t));
}

[[nodiscard]] inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1U) {
        return 1U;
    }
    uint32_t p = 1U;
    while (p < v && p < (1U << 31U)) {
        p <<= 1U;
    }
    return p;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

template <int kThreads> __device__ __forceinline__ float block_sum(float v) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float warp_sums[kWarps];

    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            total += warp_sums[i];
        }
        warp_sums[0] = total;
    }
    __syncthreads();
    const float result = warp_sums[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sigmoid_f32(float x) noexcept {
    return (x >= 0.0F) ? __fdiv_rn(1.0F, 1.0F + expf(-x)) : __fdiv_rn(expf(x), 1.0F + expf(x));
}

// Baseline sm_120 E4M3FN conversion helper (PTX cvt.*e4m3x2 is baseline sm_89+ / sm_120).
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

// Saturates positive finite scales into [2^-9, 448.0] -> UE4M3 codes [0x01, 0x7E] (never 0x7F NaN
// or sign bit 7). Non-positive inputs map to 0x00.
__device__ __forceinline__ uint8_t f32_to_ue4m3_sat(float v) noexcept {
    if (!(v > 0.0F)) {
        return 0U;
    }
    const float clamped = fminf(fmaxf(v, kUe4m3MinPos), kFp8E4M3Max);
    const uint8_t code = static_cast<uint8_t>(f32x2_to_e4m3x2(clamped, 0.0F) & 0x7FU);
    return (code > 0x7EU) ? uint8_t{0x7EU} : code;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t s) noexcept {
    return warp::kernels::ue4m3_to_f32(s);
}

// Nearest-even E2M1 quantizer matching PTX cvt.rn.satfinite.e2m1x2.f32 boundaries.
__device__ __forceinline__ uint8_t f32_to_e2m1_rne(float v) noexcept {
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 28U) & 0x8U);
    const float ax = fabsf(v);
    uint8_t mag = 0U;
    if (ax > 0.25F) {
        mag = 1U;
    }
    if (ax >= 0.75F) {
        mag = 2U;
    }
    if (ax > 1.25F) {
        mag = 3U;
    }
    if (ax >= 1.75F) {
        mag = 4U;
    }
    if (ax > 2.5F) {
        mag = 5U;
    }
    if (ax >= 3.5F) {
        mag = 6U;
    }
    if (ax > 5.0F) {
        mag = 7U;
    }
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float scale_div_nvfp4(float v, float s_blk, float s_global,
                                                 float total_scale) noexcept {
    if (total_scale > 0.0F && isfinite(total_scale)) {
        return __fdiv_rn(v, total_scale);
    }
    return __fdiv_rn(__fdiv_rn(v, s_blk), s_global);
}

// Orthogonal symmetric FWHT256 (H_256 / 16) in registers + warp shuffles (ZERO SMEM).
// Lane `lane` (0..31) holds elements `[lane * 8 .. lane * 8 + 7]`. Self-inverse: FWHT(FWHT(x)) == x.
__device__ __forceinline__ void fwht256_warp_shuffle(float v[8], int lane) noexcept {
    // Stage 0 (stride 1)
    {
        const float a0 = v[0] + v[1];
        const float b0 = v[0] - v[1];
        const float a1 = v[2] + v[3];
        const float b1 = v[2] - v[3];
        const float a2 = v[4] + v[5];
        const float b2 = v[4] - v[5];
        const float a3 = v[6] + v[7];
        const float b3 = v[6] - v[7];
        v[0] = a0;
        v[1] = b0;
        v[2] = a1;
        v[3] = b1;
        v[4] = a2;
        v[5] = b2;
        v[6] = a3;
        v[7] = b3;
    }
    // Stage 1 (stride 2)
    {
        const float a0 = v[0] + v[2];
        const float b0 = v[0] - v[2];
        const float a1 = v[1] + v[3];
        const float b1 = v[1] - v[3];
        const float a2 = v[4] + v[6];
        const float b2 = v[4] - v[6];
        const float a3 = v[5] + v[7];
        const float b3 = v[5] - v[7];
        v[0] = a0;
        v[2] = b0;
        v[1] = a1;
        v[3] = b1;
        v[4] = a2;
        v[6] = b2;
        v[5] = a3;
        v[7] = b3;
    }
    // Stage 2 (stride 4)
    {
        const float a0 = v[0] + v[4];
        const float b0 = v[0] - v[4];
        const float a1 = v[1] + v[5];
        const float b1 = v[1] - v[5];
        const float a2 = v[2] + v[6];
        const float b2 = v[2] - v[6];
        const float a3 = v[3] + v[7];
        const float b3 = v[3] - v[7];
        v[0] = a0;
        v[4] = b0;
        v[1] = a1;
        v[5] = b1;
        v[2] = a2;
        v[6] = b2;
        v[3] = a3;
        v[7] = b3;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 via warp XOR shuffles 1, 2, 4, 8, 16)
#pragma unroll
    for (int xor_mask = 1; xor_mask <= 16; xor_mask <<= 1) {
        const bool is_right = (lane & xor_mask) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFU, v[i], xor_mask);
            v[i] = is_right ? (peer - v[i]) : (v[i] + peer);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= kFwht256Scale;
    }
}

// Unified VA_KV sub-block base pointer for (seq_idx, logical_block).
__device__ __forceinline__ uint8_t* kv_sub_block_ptr(const QsaKvTableDeviceView& kv,
                                                     uint32_t sub_block_bytes, int seq_idx,
                                                     uint32_t logical_block) noexcept {
    const size_t entry =
        (static_cast<size_t>(seq_idx) * static_cast<size_t>(kv.max_logical_blocks_per_seq)) +
        static_cast<size_t>(logical_block);
    const uint32_t phys_block = kv.d_block_tables[entry];
    return static_cast<uint8_t*>(kv.kv_base_va) +
           (static_cast<size_t>(phys_block) * static_cast<size_t>(sub_block_bytes));
}

__device__ __forceinline__ const uint8_t* kv_sub_block_const_ptr(const QsaKvTableDeviceView& kv,
                                                                 uint32_t sub_block_bytes,
                                                                 int seq_idx,
                                                                 uint32_t logical_block) noexcept {
    return kv_sub_block_ptr(kv, sub_block_bytes, seq_idx, logical_block);
}

// Device mirror of choose_qsa_split_kv() for B/NT-invariant per-row split-KV bounds.
__device__ __forceinline__ uint32_t choose_qsa_split_kv_device(uint32_t active_selected,
                                                               uint32_t num_kv_heads,
                                                               uint32_t sm_count,
                                                               uint32_t min_kv_per_split) noexcept {
    if (active_selected <= min_kv_per_split || num_kv_heads == 0U || sm_count == 0U ||
        min_kv_per_split == 0U) {
        return 1U;
    }
    const uint32_t target_ctas = 2U * sm_count;
    const uint32_t target_splits = (target_ctas + num_kv_heads - 1U) / num_kv_heads;
    const uint32_t max_by_work = active_selected / min_kv_per_split;
    uint32_t splits = (target_splits < max_by_work) ? target_splits : max_by_work;
    if (splits > kQsaMaxSplitsCap) {
        splits = kQsaMaxSplitsCap;
    }
    return (splits < 1U) ? 1U : splits;
}

__device__ __forceinline__ void split_kv_bounds(uint32_t total_items, uint32_t split_idx,
                                                uint32_t num_splits, uint32_t& start_out,
                                                uint32_t& end_out) noexcept {
    const uint32_t base = total_items / num_splits;
    const uint32_t rem = total_items - (base * num_splits);
    start_out = (split_idx * base) + ((split_idx < rem) ? split_idx : rem);
    const uint32_t len = base + ((split_idx < rem) ? 1U : 0U);
    end_out = start_out + len;
}

// Converts non-NaN float to monotonically order-preserving uint32_t (normalizing -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) noexcept {
    if (v == 0.0F) {
        v = 0.0F;
    }
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (bits & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return bits ^ mask;
}

// 64-bit composite key: larger score wins; on tie, LOWER group index wins (~idx is larger).
__device__ __forceinline__ uint64_t make_topk_key64(float score, uint32_t group_idx) noexcept {
    return (static_cast<uint64_t>(float_to_ordered_u32(score)) << 32ULL) |
           static_cast<uint64_t>(~group_idx);
}

__device__ __forceinline__ uint32_t unpack_topk_group_idx(uint64_t key64) noexcept {
    return ~static_cast<uint32_t>(key64 & 0xFFFFFFFFULL);
}

// Unpacks 8 BF16 elements from global memory (aligned uint4 fast path + scalar fallback).
__device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* ptr, float out[8]) noexcept {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        out[0] = p0.x;
        out[1] = p0.y;
        out[2] = p1.x;
        out[3] = p1.y;
        out[4] = p2.x;
        out[5] = p2.y;
        out[6] = p3.x;
        out[7] = p3.y;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = __bfloat162float(ptr[i]);
        }
    }
}

__device__ __forceinline__ void store_f32x8_bf16(__nv_bfloat16* ptr, const float v[8]) noexcept {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U) {
        *reinterpret_cast<uint4*>(ptr) =
            make_uint4(f32x2_to_bf16x2_bits(v[0], v[1]), f32x2_to_bf16x2_bits(v[2], v[3]),
                       f32x2_to_bf16x2_bits(v[4], v[5]), f32x2_to_bf16x2_bits(v[6], v[7]));
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ptr[i] = __float2bfloat16_rn(v[i]);
        }
    }
}

// ============================================================================
// Sparse GQA Attention Constants & Helpers (shared by qsa_attn.cu & qsa_sm120a.cu)
// ============================================================================

inline constexpr int kAttnThreads = 256;
inline constexpr int kAttnWorkers = kAttnThreads / kWarpSize; // 8 warps
inline constexpr int kAttnGChunk = 4; // 4 Q heads / CTA (16Q/2KV -> 2 chunks)

__device__ __forceinline__ float dot8_f32(const float a[8], const float b[8]) noexcept {
    float acc = fmaf(a[0], b[0], a[1] * b[1]);
    acc = fmaf(a[2], b[2], acc);
    acc = fmaf(a[3], b[3], acc);
    acc = fmaf(a[4], b[4], acc);
    acc = fmaf(a[5], b[5], acc);
    acc = fmaf(a[6], b[6], acc);
    acc = fmaf(a[7], b[7], acc);
    return acc;
}

// Internal cross-TU launch entrypoints (implemented in qsa_topk.cu and qsa_sm120a.cu).
[[nodiscard]] warp_status_t
qsa_launch_topk_tile(const float* d_scores, const int32_t* d_positions, const int32_t* d_kv_lens,
                     void* topk_scratch, size_t topk_row_stride_bytes,
                     int32_t* selected_indices_out, int32_t* selected_counts_out,
                     int tile_row_offset, int sub_rows, uint32_t max_groups, uint32_t k_groups,
                     uint32_t compress_ratio, uint32_t max_selected, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
qsa_launch_topk_tail_only(const int32_t* d_positions, const int32_t* d_kv_lens,
                          int32_t* selected_indices_out, int32_t* selected_counts_out,
                          int total_rows, uint32_t compress_ratio, uint32_t max_selected,
                          cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
qsa_launch_sparse_attn_sm120a(const QsaAttnParams& params, const QsaKvBlockGeometry& geom,
                              const QsaScratchPlan& plan, int64_t eff_gate_stride, float* partial_o,
                              float* partial_lse, cudaStream_t stream) noexcept;

} // namespace warp::qsa::detail
