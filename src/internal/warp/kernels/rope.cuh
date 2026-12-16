#pragma once

#include "warp/kernels/gemma4_primitives.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::kernels {

__device__ __forceinline__ void rope_cos_sin(const RopeTab& tab, int32_t pos, int pair_idx,
                                             float& out_cos, float& out_sin) noexcept {
    const auto u_pos = static_cast<uint32_t>(pos);
    const auto rp = static_cast<size_t>(tab.rotary_pairs);
    const size_t lo_idx = (static_cast<size_t>(u_pos & 255U) * rp) + static_cast<size_t>(pair_idx);
    const size_t hi_idx = (static_cast<size_t>(u_pos >> 8U) * rp) + static_cast<size_t>(pair_idx);
    const float2 lo_v = reinterpret_cast<const float2*>(tab.lo)[lo_idx];
    const float2 hi_v = reinterpret_cast<const float2*>(tab.hi)[hi_idx];
    out_cos = fmaf(hi_v.x, lo_v.x, -(hi_v.y * lo_v.y));
    out_sin = fmaf(hi_v.y, lo_v.x, hi_v.x * lo_v.y);
}

__device__ __forceinline__ void rope_rotate_neox_f32(float x0, float x1, float c, float s,
                                                     float& y0, float& y1) noexcept {
    y0 = fmaf(x0, c, -(x1 * s));
    y1 = fmaf(x1, c, x0 * s);
}

__device__ __forceinline__ void
rope_apply_head_bf16_inplace(__nv_bfloat16* head, const RopeTab& tab, int32_t pos) noexcept {
    const int half_dim = tab.head_dim / 2;
    for (int j = 0; j < tab.rotary_pairs; ++j) {
        float c = 1.0F;
        float s = 0.0F;
        rope_cos_sin(tab, pos, j, c, s);
        const float x0 = __bfloat162float(head[j]);
        const float x1 = __bfloat162float(head[j + half_dim]);
        float y0 = 0.0F;
        float y1 = 0.0F;
        rope_rotate_neox_f32(x0, x1, c, s, y0, y1);
        head[j] = __float2bfloat16_rn(y0);
        head[j + half_dim] = __float2bfloat16_rn(y1);
    }
}

} // namespace warp::kernels
