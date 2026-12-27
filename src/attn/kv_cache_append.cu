#include "attn_internal.cuh"
#include "attn_kv_access.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::attn {
namespace {

inline constexpr int kMaxGridY = 65535;
inline constexpr int kAppendMaxThreads = 64;
inline constexpr int kWarpSize = 32;
inline constexpr int kPrepWarpsPerBlock = 4;
inline constexpr int kPrepBlockThreads = kPrepWarpsPerBlock * kWarpSize;

template <bool kAppendK>
__global__ void __launch_bounds__(kAppendMaxThreads)
    kv_cache_append_kernel(const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                           int64_t k_row_stride, int64_t v_row_stride, const int32_t* d_row_to_seq,
                           const int32_t* d_positions, KvDeviceView kv) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int32_t pos = d_positions[row];
    const int seq_id = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;

    if (pos >= 0 && seq_id >= 0) {
        uint32_t k_blk = kv.guard_block_id;
        uint32_t v_blk = kv.guard_block_id;
        int tok_in_blk = 0;
        kv_block_ids_for_pos(kv, seq_id, pos, k_blk, v_blk, tok_in_blk);

        const int n_vecs = kv.head_dim / 8;
        const size_t head_elem_off =
            static_cast<size_t>(kv_head) * static_cast<size_t>(kv.head_dim);

        if constexpr (kAppendK) {
            if (k_blk < kv.guard_block_id) {
                const size_t k_off =
                    (static_cast<size_t>(row) * static_cast<size_t>(k_row_stride)) + head_elem_off;
                const auto* src_u4 = reinterpret_cast<const uint4*>(k_src + k_off);
                auto* dst_u4 =
                    reinterpret_cast<uint4*>(kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head));
                for (int i = static_cast<int>(threadIdx.x); i < n_vecs;
                     i += static_cast<int>(blockDim.x)) {
                    dst_u4[i] = src_u4[i];
                }
            }
        }

        if (v_blk < kv.guard_block_id) {
            const size_t v_off =
                (static_cast<size_t>(row) * static_cast<size_t>(v_row_stride)) + head_elem_off;
            const auto* src_u4 = reinterpret_cast<const uint4*>(v_src + v_off);
            auto* dst_u4 = reinterpret_cast<uint4*>(kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head));
            for (int i = static_cast<int>(threadIdx.x); i < n_vecs;
                 i += static_cast<int>(blockDim.x)) {
                dst_u4[i] = src_u4[i];
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__device__ __forceinline__ float sum_sq_bf16x2(uint32_t bits) noexcept {
    const float2 p = unpack_bf16x2_to_f32(bits);
    return fmaf(p.x, p.x, p.y * p.y);
}

__device__ __forceinline__ float sum_sq_bf16_u4(uint4 v) noexcept {
    return sum_sq_bf16x2(v.x) + sum_sq_bf16x2(v.y) + sum_sq_bf16x2(v.z) + sum_sq_bf16x2(v.w);
}

__device__ __forceinline__ uint4 load_norm_bf16_u4(const __nv_bfloat16* base, int vec_idx,
                                                   bool aligned_16) noexcept {
    if (aligned_16) {
        return reinterpret_cast<const uint4*>(base)[vec_idx];
    }
    uint4 out{};
    memcpy(&out, base + (vec_idx * 8), sizeof(out));
    return out;
}

__device__ __forceinline__ float apply_norm_weight_offset(float w, float weight_offset) noexcept {
    return (weight_offset == 0.0F) ? w : (weight_offset + w);
}

__device__ __forceinline__ void
transform_bf16x2_pair(uint32_t lo_bits, uint32_t hi_bits, float inv_rms, uint32_t w_lo_bits,
                      uint32_t w_hi_bits, bool has_w, float weight_offset, bool apply_rope,
                      const warp::kernels::RopeTab& rope_tab, int32_t pos, int j0, uint32_t& out_lo,
                      uint32_t& out_hi) noexcept {
    float2 a = unpack_bf16x2_to_f32(lo_bits);
    float2 b = unpack_bf16x2_to_f32(hi_bits);
    a.x *= inv_rms;
    a.y *= inv_rms;
    b.x *= inv_rms;
    b.y *= inv_rms;
    if (has_w) {
        const float2 wl = unpack_bf16x2_to_f32(w_lo_bits);
        const float2 wh = unpack_bf16x2_to_f32(w_hi_bits);
        a.x *= apply_norm_weight_offset(wl.x, weight_offset);
        a.y *= apply_norm_weight_offset(wl.y, weight_offset);
        b.x *= apply_norm_weight_offset(wh.x, weight_offset);
        b.y *= apply_norm_weight_offset(wh.y, weight_offset);
    }

    float y0x = a.x;
    float y1x = b.x;
    float y0y = a.y;
    float y1y = b.y;
    if (apply_rope) {
        if (j0 < rope_tab.rotary_pairs) {
            float c = 1.0F;
            float s = 0.0F;
            warp::kernels::rope_cos_sin(rope_tab, pos, j0, c, s);
            warp::kernels::rope_rotate_neox_f32(a.x, b.x, c, s, y0x, y1x);
        }
        if ((j0 + 1) < rope_tab.rotary_pairs) {
            float c = 1.0F;
            float s = 0.0F;
            warp::kernels::rope_cos_sin(rope_tab, pos, j0 + 1, c, s);
            warp::kernels::rope_rotate_neox_f32(a.y, b.y, c, s, y0y, y1y);
        }
    }

    out_lo = pack_bf16x2_from_f32(y0x, y0y);
    out_hi = pack_bf16x2_from_f32(y1x, y1y);
}

__device__ __forceinline__ void
transform_and_store_u4_pair(uint4 x_lo, uint4 x_hi, float inv_rms, const __nv_bfloat16* norm_w,
                            bool w_aligned, float weight_offset, bool apply_rope,
                            const warp::kernels::RopeTab& rope_tab, int32_t pos, int vec_idx,
                            int half_vecs, uint4* dst_u4) noexcept {
    const bool has_w = (norm_w != nullptr);
    uint4 w_lo{};
    uint4 w_hi{};
    if (has_w) {
        w_lo = load_norm_bf16_u4(norm_w, vec_idx, w_aligned);
        w_hi = load_norm_bf16_u4(norm_w, vec_idx + half_vecs, w_aligned);
    }

    const int j_base = vec_idx * 8;
    const bool do_rope = apply_rope && (j_base < rope_tab.rotary_pairs);
    uint4 o_lo{};
    uint4 o_hi{};
    transform_bf16x2_pair(x_lo.x, x_hi.x, inv_rms, w_lo.x, w_hi.x, has_w, weight_offset, do_rope,
                          rope_tab, pos, j_base + 0, o_lo.x, o_hi.x);
    transform_bf16x2_pair(x_lo.y, x_hi.y, inv_rms, w_lo.y, w_hi.y, has_w, weight_offset, do_rope,
                          rope_tab, pos, j_base + 2, o_lo.y, o_hi.y);
    transform_bf16x2_pair(x_lo.z, x_hi.z, inv_rms, w_lo.z, w_hi.z, has_w, weight_offset, do_rope,
                          rope_tab, pos, j_base + 4, o_lo.z, o_hi.z);
    transform_bf16x2_pair(x_lo.w, x_hi.w, inv_rms, w_lo.w, w_hi.w, has_w, weight_offset, do_rope,
                          rope_tab, pos, j_base + 6, o_lo.w, o_hi.w);
    dst_u4[vec_idx] = o_lo;
    dst_u4[vec_idx + half_vecs] = o_hi;
}

template <bool kEqV>
__global__ void __launch_bounds__(kPrepBlockThreads)
    attn_prep_and_kv_append_kernel(const __nv_bfloat16* qkv_src, int64_t qkv_row_stride,
                                   __nv_bfloat16* q_out, const __nv_bfloat16* q_norm_w,
                                   const __nv_bfloat16* k_norm_w, float eps,
                                   warp::kernels::RopeTab rope_tab, const int32_t* d_row_to_seq,
                                   const int32_t* d_positions, KvDeviceView kv, int n_head,
                                   int heads_per_row, int64_t total_heads) {
    warp::kernels::pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat_idx =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kPrepWarpsPerBlock)) + warp;

    if (flat_idx < total_heads) {
        const int row = static_cast<int>(flat_idx / static_cast<int64_t>(heads_per_row));
        const int slot = static_cast<int>(flat_idx - (static_cast<int64_t>(row) * heads_per_row));
        const int32_t pos = d_positions[row];

        const bool is_q = (slot < n_head);
        const bool is_k = (!kEqV && !is_q && slot < (n_head + kv.n_kv));

        __nv_bfloat16* dst = nullptr;
        bool do_write = false;

        if (is_q) {
            const size_t q_off = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                  static_cast<size_t>(slot)) *
                                 static_cast<size_t>(kv.head_dim);
            dst = q_out + q_off;
            do_write = true;
        } else {
            const int seq_id = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
            if (pos >= 0 && seq_id >= 0) {
                uint32_t k_blk = kv.guard_block_id;
                uint32_t v_blk = kv.guard_block_id;
                int tok_in_blk = 0;
                kv_block_ids_for_pos(kv, seq_id, pos, k_blk, v_blk, tok_in_blk);

                if (is_k) {
                    const int kv_head = slot - n_head;
                    if (k_blk < kv.guard_block_id) {
                        dst = kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head);
                        do_write = true;
                    }
                } else {
                    const int kv_head = slot - n_head - (kEqV ? 0 : kv.n_kv);
                    if (v_blk < kv.guard_block_id) {
                        dst = kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head);
                        do_write = true;
                    }
                }
            }
        }

        if (do_write) {
            const __nv_bfloat16* norm_w = is_q ? q_norm_w : (is_k ? k_norm_w : nullptr);
            const bool w_aligned =
                (norm_w != nullptr) && ((reinterpret_cast<uintptr_t>(norm_w) & 15U) == 0U);
            const bool apply_rope = (is_q || is_k) && (pos >= 0) &&
                                    (static_cast<int64_t>(pos) < rope_tab.max_positions);
            const size_t src_off =
                (static_cast<size_t>(row) * static_cast<size_t>(qkv_row_stride)) +
                (static_cast<size_t>(slot) * static_cast<size_t>(kv.head_dim));
            const auto* src_u4 = reinterpret_cast<const uint4*>(qkv_src + src_off);
            auto* dst_u4 = reinterpret_cast<uint4*>(dst);
            const int half_vecs = kv.head_dim / 16;

            if (half_vecs <= kWarpSize) {
                uint4 x_lo{};
                uint4 x_hi{};
                float ss = 0.0F;
                if (lane < half_vecs) {
                    x_lo = src_u4[lane];
                    x_hi = src_u4[lane + half_vecs];
                    ss = sum_sq_bf16_u4(x_lo) + sum_sq_bf16_u4(x_hi);
                }
                const float total_ss = warp_reduce_sum_32(ss);
                const float inv_rms =
                    1.0F / sqrtf((total_ss / static_cast<float>(kv.head_dim)) + eps);
                if (lane < half_vecs) {
                    transform_and_store_u4_pair(x_lo, x_hi, inv_rms, norm_w, w_aligned, 0.0F,
                                                apply_rope, rope_tab, pos, lane, half_vecs, dst_u4);
                }
            } else {
                float ss = 0.0F;
                for (int v = lane; v < half_vecs; v += kWarpSize) {
                    ss += sum_sq_bf16_u4(src_u4[v]) + sum_sq_bf16_u4(src_u4[v + half_vecs]);
                }
                const float total_ss = warp_reduce_sum_32(ss);
                const float inv_rms =
                    1.0F / sqrtf((total_ss / static_cast<float>(kv.head_dim)) + eps);
                for (int v = lane; v < half_vecs; v += kWarpSize) {
                    transform_and_store_u4_pair(src_u4[v], src_u4[v + half_vecs], inv_rms, norm_w,
                                                w_aligned, 0.0F, apply_rope, rope_tab, pos, v,
                                                half_vecs, dst_u4);
                }
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kPrepBlockThreads)
    attn_prep_q_only_kernel(const __nv_bfloat16* q_src, int64_t q_in_row_stride,
                            __nv_bfloat16* q_out, const __nv_bfloat16* q_norm_w, float eps,
                            float weight_offset, warp::kernels::RopeTab rope_tab,
                            const int32_t* d_positions, int n_head, int head_dim,
                            int64_t total_heads) {
    warp::kernels::pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat_idx =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kPrepWarpsPerBlock)) + warp;

    if (flat_idx < total_heads) {
        const int row = static_cast<int>(flat_idx / static_cast<int64_t>(n_head));
        const int head = static_cast<int>(flat_idx - (static_cast<int64_t>(row) * n_head));
        const int32_t pos = (d_positions != nullptr) ? d_positions[row] : -1;
        const bool w_aligned =
            (q_norm_w != nullptr) && ((reinterpret_cast<uintptr_t>(q_norm_w) & 15U) == 0U);
        const bool apply_rope = (rope_tab.rotary_pairs > 0) && (pos >= 0) &&
                                (static_cast<int64_t>(pos) < rope_tab.max_positions);
        const size_t src_off = (static_cast<size_t>(row) * static_cast<size_t>(q_in_row_stride)) +
                               (static_cast<size_t>(head) * static_cast<size_t>(head_dim));
        const size_t dst_off =
            ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) + static_cast<size_t>(head)) *
            static_cast<size_t>(head_dim);
        const auto* src_u4 = reinterpret_cast<const uint4*>(q_src + src_off);
        auto* dst_u4 = reinterpret_cast<uint4*>(q_out + dst_off);
        const int half_vecs = head_dim / 16;

        uint4 x_lo{};
        uint4 x_hi{};
        float ss = 0.0F;
        if (lane < half_vecs) {
            x_lo = src_u4[lane];
            x_hi = src_u4[lane + half_vecs];
            ss = sum_sq_bf16_u4(x_lo) + sum_sq_bf16_u4(x_hi);
        }
        const float total_ss = warp_reduce_sum_32(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(head_dim)) + eps);
        if (lane < half_vecs) {
            transform_and_store_u4_pair(x_lo, x_hi, inv_rms, q_norm_w, w_aligned, weight_offset,
                                        apply_rope, rope_tab, pos, lane, half_vecs, dst_u4);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kEqV>
[[nodiscard]] warp_status_t dispatch_prep_and_append(const AttnPrepAppendParams& params,
                                                     int64_t effective_stride, int heads_per_row,
                                                     int64_t total_heads, const KvDeviceView& kv,
                                                     cudaStream_t stream) noexcept {
    const int64_t num_blocks = ((total_heads - 1LL) / kPrepWarpsPerBlock) + 1LL;
    if (num_blocks > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        attn_prep_and_kv_append_kernel<kEqV>, dim3(static_cast<uint32_t>(num_blocks)),
        dim3(static_cast<uint32_t>(kPrepBlockThreads)), 0U, stream, params.qkv_src,
        effective_stride, params.q_out, params.q_norm_w, params.k_norm_w, params.eps,
        params.rope_tab, params.d_row_to_seq, params.d_positions, kv, params.cfg.n_head,
        heads_per_row, total_heads);
}

} // namespace

warp_status_t kv_cache_append_bf16(const AttnAppendParams& params, cudaStream_t stream) noexcept {
    KvBlockGeometry geom{};
    if (compute_kv_block_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.total_rows <= 0 || params.cfg.n_kv > kMaxGridY || params.v_src == nullptr ||
        params.d_positions == nullptr || !is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.v_src, 16U) || !is_aligned(params.d_positions, alignof(int32_t)) ||
        (params.d_row_to_seq != nullptr && !is_aligned(params.d_row_to_seq, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t packed_stride =
        static_cast<int64_t>(params.cfg.n_kv) * static_cast<int64_t>(params.cfg.head_dim);
    if (params.v_row_stride < 0LL ||
        (params.v_row_stride > 0LL &&
         (params.v_row_stride < packed_stride || (params.v_row_stride % 8LL) != 0LL))) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t v_stride = (params.v_row_stride == 0LL) ? packed_stride : params.v_row_stride;

    int64_t k_stride = packed_stride;
    if (!params.cfg.k_eq_v) {
        if (params.k_src == nullptr || !is_aligned(params.k_src, 16U) ||
            params.k_row_stride < 0LL ||
            (params.k_row_stride > 0LL &&
             (params.k_row_stride < packed_stride || (params.k_row_stride % 8LL) != 0LL))) {
            return WARP_ERR_INVALID_ARG;
        }
        k_stride = (params.k_row_stride == 0LL) ? packed_stride : params.k_row_stride;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    const dim3 grid(static_cast<uint32_t>(params.total_rows),
                    static_cast<uint32_t>(params.cfg.n_kv));
    const uint32_t threads = ((params.cfg.head_dim / 8) > 32) ? 64U : 32U;

    if (params.cfg.k_eq_v) {
        return warp::kernels::launch_pdl(kv_cache_append_kernel<false>, grid, dim3(threads), 0U,
                                         stream, params.k_src, params.v_src, k_stride, v_stride,
                                         params.d_row_to_seq, params.d_positions, kv);
    }
    return warp::kernels::launch_pdl(kv_cache_append_kernel<true>, grid, dim3(threads), 0U, stream,
                                     params.k_src, params.v_src, k_stride, v_stride,
                                     params.d_row_to_seq, params.d_positions, kv);
}

warp_status_t attn_prep_and_kv_append_bf16(const AttnPrepAppendParams& params,
                                           cudaStream_t stream) noexcept {
    KvBlockGeometry geom{};
    if (compute_kv_block_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.total_rows <= 0 || params.qkv_src == nullptr || params.q_out == nullptr ||
        params.q_norm_w == nullptr || params.d_positions == nullptr ||
        !is_valid_kv_table(params.kv_table) || !std::isfinite(params.eps) || params.eps < 0.0F ||
        !is_valid_rope_tab(params.rope_tab, params.cfg.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!params.cfg.k_eq_v &&
        (params.k_norm_w == nullptr || !is_aligned(params.k_norm_w, alignof(__nv_bfloat16)))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.qkv_src, 16U) || !is_aligned(params.q_out, 16U) ||
        !is_aligned(params.q_norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.d_positions, alignof(int32_t)) ||
        (params.d_row_to_seq != nullptr && !is_aligned(params.d_row_to_seq, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int heads_per_row = params.cfg.n_head + ((params.cfg.k_eq_v ? 1 : 2) * params.cfg.n_kv);
    if (heads_per_row <= 0 || heads_per_row > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_stride =
        static_cast<int64_t>(heads_per_row) * static_cast<int64_t>(params.cfg.head_dim);
    if (params.qkv_row_stride < 0LL ||
        (params.qkv_row_stride > 0LL &&
         (params.qkv_row_stride < min_stride || (params.qkv_row_stride % 8LL) != 0LL))) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t effective_stride =
        (params.qkv_row_stride == 0LL) ? min_stride : params.qkv_row_stride;
    const int64_t total_heads =
        static_cast<int64_t>(params.total_rows) * static_cast<int64_t>(heads_per_row);

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    if (params.cfg.k_eq_v) {
        return dispatch_prep_and_append<true>(params, effective_stride, heads_per_row, total_heads,
                                              kv, stream);
    }
    return dispatch_prep_and_append<false>(params, effective_stride, heads_per_row, total_heads, kv,
                                           stream);
}

warp_status_t attn_prep_q_only_bf16(const AttnPrepQOnlyParams& params,
                                    cudaStream_t stream) noexcept {
    if (!is_supported_phase06_head_dim(params.head_dim) || params.total_rows <= 0 ||
        params.n_head <= 0 || params.n_head > kMaxGridY || params.q_src == nullptr ||
        params.q_out == nullptr || !std::isfinite(params.eps) || params.eps < 0.0F ||
        !std::isfinite(params.weight_offset) || !is_aligned(params.q_src, 16U) ||
        !is_aligned(params.q_out, 16U)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q_norm_w != nullptr && !is_aligned(params.q_norm_w, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool no_rope = (params.rope_tab.rotary_pairs == 0) && (params.rope_tab.head_dim == 0) &&
                         (params.rope_tab.lo == nullptr) && (params.rope_tab.hi == nullptr) &&
                         (params.rope_tab.max_positions == 0LL);
    if (!no_rope && !is_valid_rope_tab(params.rope_tab, params.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.rope_tab.rotary_pairs > 0) {
        if (params.d_positions == nullptr || !is_aligned(params.d_positions, alignof(int32_t))) {
            return WARP_ERR_INVALID_ARG;
        }
    } else if (params.d_positions != nullptr && !is_aligned(params.d_positions, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t packed_stride =
        static_cast<int64_t>(params.n_head) * static_cast<int64_t>(params.head_dim);
    if (params.q_in_row_stride < 0LL ||
        (params.q_in_row_stride > 0LL &&
         (params.q_in_row_stride < packed_stride || (params.q_in_row_stride % 8LL) != 0LL))) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t effective_stride =
        (params.q_in_row_stride == 0LL) ? packed_stride : params.q_in_row_stride;
    if (params.q_out == params.q_src && effective_stride != packed_stride &&
        params.total_rows > 1) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_heads =
        static_cast<int64_t>(params.total_rows) * static_cast<int64_t>(params.n_head);
    const int64_t num_blocks = ((total_heads - 1LL) / kPrepWarpsPerBlock) + 1LL;
    if (num_blocks > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    return warp::kernels::launch_pdl(
        attn_prep_q_only_kernel, dim3(static_cast<uint32_t>(num_blocks)),
        dim3(static_cast<uint32_t>(kPrepBlockThreads)), 0U, stream, params.q_src, effective_stride,
        params.q_out, params.q_norm_w, params.eps, params.weight_offset, params.rope_tab,
        params.d_positions, params.n_head, params.head_dim, total_heads);
}

} // namespace warp::attn
