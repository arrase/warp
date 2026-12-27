#pragma once

#include "warp/attn/attn_types.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace warp::attn {

inline constexpr float kAttnNegInf = -std::numeric_limits<float>::infinity();
inline constexpr float kAttnLog2E = 1.4426950408889634074F;
inline constexpr float kAttnLn2 = 0.69314718055994530942F;

struct CausalMask {
    static __host__ __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                             int window_size) noexcept {
        (void)window_size;
        return k_pos >= 0 && k_pos <= q_pos;
    }

    static __host__ __device__ __forceinline__ void
    compute_kv_tile_bounds(int q_min, int q_max, int kv_len, int window_size, int& k_start,
                           int& k_end) noexcept {
        (void)q_min;
        (void)window_size;
        k_start = 0;
        if (q_max < 0 || kv_len <= 0) {
            k_end = 0;
            return;
        }
        k_end = (q_max < kv_len) ? (q_max + 1) : kv_len;
    }

    static __host__ __device__ __forceinline__ bool
    is_tile_fully_unmasked(int q_min, int q_max, int k_tile_start, int k_tile_end,
                           int window_size) noexcept {
        (void)q_max;
        (void)window_size;
        return k_tile_start >= 0 && q_min >= 0 && k_tile_end <= (q_min + 1);
    }
};

struct SlidingWindowMask {
    static __host__ __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                             int window_size) noexcept {
        const int min_k = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
        return k_pos >= min_k && k_pos <= q_pos;
    }

    static __host__ __device__ __forceinline__ void
    compute_kv_tile_bounds(int q_min, int q_max, int kv_len, int window_size, int& k_start,
                           int& k_end) noexcept {
        if (q_max < 0 || kv_len <= 0) {
            k_start = 0;
            k_end = 0;
            return;
        }
        const int start = (window_size > 0 && q_min >= window_size) ? (q_min - window_size + 1) : 0;
        const int end = (q_max < kv_len) ? (q_max + 1) : kv_len;
        k_start = (start < end) ? start : end;
        k_end = end;
    }

    static __host__ __device__ __forceinline__ bool
    is_tile_fully_unmasked(int q_min, int q_max, int k_tile_start, int k_tile_end,
                           int window_size) noexcept {
        const int max_min_k =
            (window_size > 0 && q_max >= window_size) ? (q_max - window_size + 1) : 0;
        return k_tile_start >= max_min_k && q_min >= 0 && k_tile_end <= (q_min + 1);
    }
};

struct SwaHybridSpanMask {
    const AttnBidirSpan* spans = nullptr;
    int num_spans = 0;

    static __host__ __device__ __forceinline__ bool
    in_same_span(int q_pos, int k_pos, const AttnBidirSpan* spans, int num_spans) noexcept {
        for (int i = 0; i < num_spans; ++i) {
            const AttnBidirSpan s = spans[i];
            if (q_pos >= s.start && q_pos < s.end && k_pos >= s.start && k_pos < s.end) {
                return true;
            }
        }
        return false;
    }

    static __host__ __device__ __forceinline__ bool is_valid(int q_pos, int k_pos, int window_size,
                                                             const AttnBidirSpan* spans,
                                                             int num_spans) noexcept {
        const int min_k = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
        if (k_pos < min_k) {
            return false;
        }
        return (k_pos <= q_pos) || in_same_span(q_pos, k_pos, spans, num_spans);
    }

    static __host__ __device__ __forceinline__ void
    compute_kv_tile_bounds(int q_min, int q_max, int kv_len, int window_size,
                           const AttnBidirSpan* spans, int num_spans, int& k_start,
                           int& k_end) noexcept {
        if (q_max < 0 || kv_len <= 0) {
            k_start = 0;
            k_end = 0;
            return;
        }
        const int start = (window_size > 0 && q_min >= window_size) ? (q_min - window_size + 1) : 0;
        int max_end = q_max + 1;
        for (int i = 0; i < num_spans; ++i) {
            const AttnBidirSpan s = spans[i];
            if (s.start < s.end && s.start <= q_max && s.end > q_min && s.end > max_end) {
                max_end = s.end;
            }
        }
        const int end = (max_end < kv_len) ? max_end : kv_len;
        k_start = (start < end) ? start : end;
        k_end = end;
    }

    static __host__ __device__ __forceinline__ bool
    is_tile_fully_unmasked(int q_min, int q_max, int k_tile_start, int k_tile_end, int window_size,
                           const AttnBidirSpan* spans, int num_spans) noexcept {
        if (!SlidingWindowMask::is_tile_fully_unmasked(q_min, q_max, k_tile_start, k_tile_end,
                                                       window_size)) {
            return false;
        }
        for (int i = 0; i < num_spans; ++i) {
            const AttnBidirSpan s = spans[i];
            if (s.start < s.end && ((s.start <= q_max && s.end > q_min) ||
                                    (s.start < k_tile_end && s.end > k_tile_start))) {
                return false;
            }
        }
        return true;
    }
};

__device__ __forceinline__ float warp_reduce_max_4(float v) noexcept {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, 2));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_4(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_32(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_32(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float safe_exp_sub(float score, float row_max) noexcept {
    return (row_max > kAttnNegInf && score > kAttnNegInf) ? expf(score - row_max) : 0.0F;
}

__device__ __forceinline__ float safe_exp2_sub(float score_log2, float row_max_log2) noexcept {
    return (row_max_log2 > kAttnNegInf && score_log2 > kAttnNegInf)
               ? exp2f(score_log2 - row_max_log2)
               : 0.0F;
}

__device__ __forceinline__ float safe_inv_l(float l) noexcept {
    return (l > 0.0F) ? (1.0F / l) : 0.0F;
}

__device__ __forceinline__ float safe_lse_from_log2(float m_log2, float l) noexcept {
    return (l > 0.0F && m_log2 > kAttnNegInf) ? fmaf(m_log2, kAttnLn2, logf(l)) : kAttnNegInf;
}

} // namespace warp::attn
