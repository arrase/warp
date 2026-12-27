#include "attn_internal.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "fa2_prefill_core.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::attn {
namespace {

inline constexpr int kMaxGridY = 65535;
inline constexpr int kNonPagedHd = 256;
inline constexpr int kPrepWarpsPerBlock = 4;
inline constexpr int kPrepBlockThreads = kPrepWarpsPerBlock * 32;

[[nodiscard]] bool resolve_bf16_row_stride(int64_t requested, int64_t min_packed,
                                           size_t& out_stride) noexcept {
    if (requested == 0LL) {
        out_stride = static_cast<size_t>(min_packed);
        return true;
    }
    if (requested < min_packed || (requested % 8LL) != 0LL) {
        return false;
    }
    out_stride = static_cast<size_t>(requested);
    return true;
}

[[nodiscard]] bool is_valid_partial_rope_tab(const warp::kernels::RopeTab& tab,
                                             int head_dim) noexcept {
    if (tab.rotary_pairs == 0) {
        return true;
    }
    if (tab.head_dim <= 0 || tab.head_dim > head_dim || (tab.head_dim % 16) != 0 ||
        tab.rotary_pairs < 0 || tab.rotary_pairs > (tab.head_dim / 2) || tab.max_positions <= 0LL) {
        return false;
    }
    return tab.lo != nullptr && tab.hi != nullptr && is_aligned(tab.lo, 8U) &&
           is_aligned(tab.hi, 8U);
}

__device__ __forceinline__ uint4 load_bf16_u4(const __nv_bfloat16* base, int vec_idx,
                                              bool aligned_16) noexcept {
    if (aligned_16) {
        return reinterpret_cast<const uint4*>(base)[vec_idx];
    }
    uint4 out{};
    memcpy(&out, base + (vec_idx * 8), sizeof(out));
    return out;
}

template <int kHeadDim> struct ContiguousKvLoader {
    const __nv_bfloat16* k_base = nullptr;
    const __nv_bfloat16* v_base = nullptr;
    size_t k_row_stride = 0U;
    size_t v_row_stride = 0U;
    size_t kv_head_off = 0U;

    __device__ __forceinline__ void load_kv_pair_cp_async(__nv_bfloat16* s_k, __nv_bfloat16* s_v,
                                                          int tile_k_start, int k_end,
                                                          int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        constexpr int kVecsPerRow = kHeadDim / 8;

        if constexpr ((L::kThreads % kVecsPerRow) == 0) {
            constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
            const int r_tid = tid / kVecsPerRow;
            const int c_vec = tid - (r_tid * kVecsPerRow);
            const size_t col_off = kv_head_off + static_cast<size_t>(c_vec * 8);

            if ((tile_k_start + kPrefillBc) <= k_end) {
#pragma unroll
                for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
                    const int k_pos = tile_k_start + r;
                    const int dst_off = (r * L::kStride) + (c_vec * 8);
                    cp_async_cg_16(s_k + dst_off,
                                   k_base + (static_cast<size_t>(k_pos) * k_row_stride) + col_off);
                    cp_async_cg_16(s_v + dst_off,
                                   v_base + (static_cast<size_t>(k_pos) * v_row_stride) + col_off);
                }
                return;
            }

#pragma unroll
            for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
                const int k_pos = tile_k_start + r;
                const int dst_off = (r * L::kStride) + (c_vec * 8);
                if (k_pos < k_end) {
                    cp_async_cg_16(s_k + dst_off,
                                   k_base + (static_cast<size_t>(k_pos) * k_row_stride) + col_off,
                                   16);
                    cp_async_cg_16(s_v + dst_off,
                                   v_base + (static_cast<size_t>(k_pos) * v_row_stride) + col_off,
                                   16);
                } else {
                    cp_async_cg_16(s_k + dst_off, k_base, 0);
                    cp_async_cg_16(s_v + dst_off, v_base, 0);
                }
            }
        } else {
            constexpr int kTotalVecs = kPrefillBc * kVecsPerRow;
            if ((tile_k_start + kPrefillBc) <= k_end) {
#pragma unroll
                for (int idx = tid; idx < kTotalVecs; idx += L::kThreads) {
                    const int r = idx / kVecsPerRow;
                    const int c_vec = idx - (r * kVecsPerRow);
                    const int k_pos = tile_k_start + r;
                    const int dst_off = (r * L::kStride) + (c_vec * 8);
                    const size_t col_off = kv_head_off + static_cast<size_t>(c_vec * 8);
                    cp_async_cg_16(s_k + dst_off,
                                   k_base + (static_cast<size_t>(k_pos) * k_row_stride) + col_off);
                    cp_async_cg_16(s_v + dst_off,
                                   v_base + (static_cast<size_t>(k_pos) * v_row_stride) + col_off);
                }
                return;
            }

#pragma unroll
            for (int idx = tid; idx < kTotalVecs; idx += L::kThreads) {
                const int r = idx / kVecsPerRow;
                const int c_vec = idx - (r * kVecsPerRow);
                const int k_pos = tile_k_start + r;
                const int dst_off = (r * L::kStride) + (c_vec * 8);
                const size_t col_off = kv_head_off + static_cast<size_t>(c_vec * 8);
                if (k_pos < k_end) {
                    cp_async_cg_16(s_k + dst_off,
                                   k_base + (static_cast<size_t>(k_pos) * k_row_stride) + col_off,
                                   16);
                    cp_async_cg_16(s_v + dst_off,
                                   v_base + (static_cast<size_t>(k_pos) * v_row_stride) + col_off,
                                   16);
                } else {
                    cp_async_cg_16(s_k + dst_off, k_base, 0);
                    cp_async_cg_16(s_v + dst_off, v_base, 0);
                }
            }
        }
    }
};

template <int kHeadDim, int kMaxSpans, bool kApplyGate, int kUnpaddedHeadDim = kHeadDim>
__global__ void __launch_bounds__(Fa2PrefillLayout<kHeadDim>::kThreads, kPrefillMinCtas<kHeadDim>)
    fa2_nonpaged_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* out, const __nv_bfloat16* gate, size_t q_row_stride,
                        size_t k_row_stride, size_t v_row_stride, size_t out_row_stride,
                        size_t gate_row_stride, size_t gate_head_stride, int total_q, int total_k,
                        int group_size, float attn_scale, const AttnNonPagedQTileDesc* d_tiles) {
    warp::kernels::pdl_wait();

    const AttnNonPagedQTileDesc desc = d_tiles[blockIdx.x];
    if (desc.q_row_start < 0 || desc.q_row_count <= 0 || desc.q_row_start >= total_q) {
        warp::kernels::pdl_launch_dependents();
        return;
    }
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / group_size;

    const int q_tile_start = desc.q_row_start;
    const int rem_q = total_q - q_tile_start;
    const int q_row_end = q_tile_start + ((desc.q_row_count < rem_q) ? desc.q_row_count : rem_q);

    int s0_beg = (desc.span0_k_beg > 0) ? desc.span0_k_beg : 0;
    int s0_end = (desc.span0_k_end < total_k) ? desc.span0_k_end : total_k;
    int s1_beg = 0;
    int s1_end = 0;
    if constexpr (kMaxSpans == 2) {
        s1_beg = (desc.span1_k_beg > 0) ? desc.span1_k_beg : 0;
        s1_end = (desc.span1_k_end < total_k) ? desc.span1_k_end : total_k;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const ContiguousKvLoader<kHeadDim> kv_loader{
        .k_base = k,
        .v_base = v,
        .k_row_stride = k_row_stride,
        .v_row_stride = v_row_stride,
        .kv_head_off = static_cast<size_t>(kv_head) * static_cast<size_t>(kHeadDim),
    };

    if constexpr (kApplyGate) {
        const GatedSigmoidStoreEpilogue<kHeadDim> epilogue{
            .out = out,
            .out_row_stride = out_row_stride,
            .gate = gate,
            .gate_row_stride = gate_row_stride,
            .gate_head_stride = gate_head_stride,
        };
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, NoMask>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, 0, 0, 0, q_head, 0, attn_scale,
            s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    } else if constexpr (kUnpaddedHeadDim != kHeadDim) {
        (void)gate;
        (void)gate_row_stride;
        (void)gate_head_stride;
        const UnpadStoreEpilogue<kHeadDim, kUnpaddedHeadDim> epilogue{
            .out = out,
            .out_row_stride = out_row_stride,
        };
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, NoMask>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, 0, 0, 0, q_head, 0, attn_scale,
            s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    } else {
        (void)gate;
        (void)gate_row_stride;
        (void)gate_head_stride;
        const PlainStoreEpilogue<kHeadDim> epilogue{.out = out, .out_row_stride = out_row_stride};
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, NoMask>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, 0, 0, 0, q_head, 0, attn_scale,
            s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    }

    warp::kernels::pdl_launch_dependents();
}

// 1-warp-per-head HD=256 fused Q/K prep:
//   - Q heads read [q_h | gate_h] with q_in_head_stride and write contiguous [q_rows, n_head, 256]
//   - K heads read/write contiguous [k_rows, n_kv, 256] (in-place safe)
//   - Zero-centered (weight_offset + w) FP32 RMSNorm + warp-shuffle partial NeoX RoPE (0 B SMEM)
__global__ void __launch_bounds__(kPrepBlockThreads) attn_qkv_prep_gated_hd256_kernel(
    const __nv_bfloat16* q_proj, __nv_bfloat16* q_out, const __nv_bfloat16* q_norm_w,
    const int32_t* d_q_positions, int64_t q_total_heads, size_t q_in_row_stride,
    size_t q_in_head_stride, const __nv_bfloat16* k_in, __nv_bfloat16* k_out,
    const __nv_bfloat16* k_norm_w, const int32_t* d_k_positions, int64_t total_heads, int n_head,
    int n_kv, float eps, float weight_offset, warp::kernels::RopeTab rope_tab) {
    warp::kernels::pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat_idx =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kPrepWarpsPerBlock)) + warp;

    if (flat_idx < total_heads) {
        const __nv_bfloat16* src_ptr = nullptr;
        __nv_bfloat16* dst_ptr = nullptr;
        const __nv_bfloat16* w_ptr = nullptr;
        int32_t pos = -1;

        if (flat_idx < q_total_heads) {
            const auto row = static_cast<size_t>(flat_idx / static_cast<int64_t>(n_head));
            const auto head = static_cast<size_t>(flat_idx - (static_cast<int64_t>(row) * n_head));
            src_ptr = q_proj + (row * q_in_row_stride) + (head * q_in_head_stride);
            dst_ptr = q_out + ((row * static_cast<size_t>(n_head)) + head) *
                                  static_cast<size_t>(kNonPagedHd);
            w_ptr = q_norm_w;
            pos = d_q_positions[row];
        } else {
            const int64_t k_flat = flat_idx - q_total_heads;
            const auto row = static_cast<size_t>(k_flat / static_cast<int64_t>(n_kv));
            const auto head = static_cast<size_t>(k_flat - (static_cast<int64_t>(row) * n_kv));
            const size_t off =
                ((row * static_cast<size_t>(n_kv)) + head) * static_cast<size_t>(kNonPagedHd);
            src_ptr = k_in + off;
            dst_ptr = k_out + off;
            w_ptr = k_norm_w;
            pos = d_k_positions[row];
        }

        const uint4 raw_x = reinterpret_cast<const uint4*>(src_ptr)[lane];
        const float2 x01 = unpack_bf16x2_to_f32(raw_x.x);
        const float2 x23 = unpack_bf16x2_to_f32(raw_x.y);
        const float2 x45 = unpack_bf16x2_to_f32(raw_x.z);
        const float2 x67 = unpack_bf16x2_to_f32(raw_x.w);

        float x[8] = {x01.x, x01.y, x23.x, x23.y, x45.x, x45.y, x67.x, x67.y};
        float ss = 0.0F;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            ss = fmaf(x[e], x[e], ss);
        }
        const float total_ss = warp_reduce_sum_32(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kNonPagedHd)) + eps);

        const bool w_aligned = (reinterpret_cast<uintptr_t>(w_ptr) & 15U) == 0U;
        const uint4 raw_w = load_bf16_u4(w_ptr, lane, w_aligned);
        const float2 w01 = unpack_bf16x2_to_f32(raw_w.x);
        const float2 w23 = unpack_bf16x2_to_f32(raw_w.y);
        const float2 w45 = unpack_bf16x2_to_f32(raw_w.z);
        const float2 w67 = unpack_bf16x2_to_f32(raw_w.w);
        const float w[8] = {w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y};

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            x[e] = (x[e] * inv_rms) * (weight_offset + w[e]);
        }

        if (rope_tab.rotary_pairs > 0 && pos >= 0 &&
            static_cast<int64_t>(pos) < rope_tab.max_positions) {
            const int half_vecs = rope_tab.head_dim / 16;
            const bool in_first = (lane < half_vecs);
            const bool in_second = (lane >= half_vecs) && (lane < (2 * half_vecs));
            const int partner =
                in_first ? (lane + half_vecs) : (in_second ? (lane - half_vecs) : lane);

            float p[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p[e] = __shfl_sync(0xFFFFFFFFU, x[e], partner);
            }

            if (in_first || in_second) {
                const int pair_base = (in_first ? lane : (lane - half_vecs)) * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = pair_base + e;
                    if (j < rope_tab.rotary_pairs) {
                        float c = 1.0F;
                        float s = 0.0F;
                        warp::kernels::rope_cos_sin(rope_tab, pos, j, c, s);
                        x[e] = in_first ? fmaf(x[e], c, -(p[e] * s)) : fmaf(x[e], c, p[e] * s);
                    }
                }
            }
        }

        uint4 packed{};
        packed.x = pack_bf16x2_from_f32(x[0], x[1]);
        packed.y = pack_bf16x2_from_f32(x[2], x[3]);
        packed.z = pack_bf16x2_from_f32(x[4], x[5]);
        packed.w = pack_bf16x2_from_f32(x[6], x[7]);
        reinterpret_cast<uint4*>(dst_ptr)[lane] = packed;
    }

    warp::kernels::pdl_launch_dependents();
}

template <int kHeadDim, int kMaxSpans>
[[nodiscard]] warp_status_t prepare_nonpaged_hd_kernels() noexcept {
    constexpr size_t kSmem = Fa2PrefillLayout<kHeadDim>::kTotalBytes;
    if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
            fa2_nonpaged_kernel<kHeadDim, kMaxSpans, false, kHeadDim>, kSmem);
        st != WARP_OK) {
        return st;
    }
    if constexpr (kHeadDim == 80) {
        return warp::kernels::prepare_dynamic_smem(fa2_nonpaged_kernel<80, kMaxSpans, false, 72>,
                                                   kSmem);
    }
    if constexpr (kHeadDim == 256) {
        return warp::kernels::prepare_dynamic_smem(fa2_nonpaged_kernel<256, kMaxSpans, true, 256>,
                                                   kSmem);
    }
    return WARP_OK;
}

template <int kMaxSpans>
[[nodiscard]] warp_status_t prepare_nonpaged_span_kernels(int head_dim) noexcept {
    switch (head_dim) {
    case 64:
        return prepare_nonpaged_hd_kernels<64, kMaxSpans>();
    case 80:
        return prepare_nonpaged_hd_kernels<80, kMaxSpans>();
    case 256:
        return prepare_nonpaged_hd_kernels<256, kMaxSpans>();
    default:
        return WARP_ERR_INVALID_ARG;
    }
}

template <int kHeadDim, int kMaxSpans>
[[nodiscard]] warp_status_t
dispatch_nonpaged_hd(const AttnNonPagedParams& params, size_t q_stride, size_t k_stride,
                     size_t v_stride, size_t out_stride, size_t gate_row_stride,
                     size_t gate_head_stride, cudaStream_t stream) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    const dim3 grid(static_cast<uint32_t>(params.num_q_tiles),
                    static_cast<uint32_t>(params.cfg.n_head));
    const dim3 block(static_cast<uint32_t>(L::kThreads));
    const int group_size = params.cfg.n_head / params.cfg.n_kv;
    const AttnNonPagedQTileDesc* const tiles_ptr =
        params.d_tiles + static_cast<size_t>(params.tile_offset);

    if constexpr (kHeadDim == 256) {
        if (params.gate != nullptr) {
            return warp::kernels::launch_pdl(
                fa2_nonpaged_kernel<256, kMaxSpans, true, 256>, grid, block, L::kTotalBytes, stream,
                params.q, params.k, params.v, params.out, params.gate, q_stride, k_stride, v_stride,
                out_stride, gate_row_stride, gate_head_stride, params.total_q, params.total_k,
                group_size, params.cfg.attn_scale, tiles_ptr);
        }
    }
    if constexpr (kHeadDim == 80) {
        if (params.unpadded_head_dim == 72) {
            return warp::kernels::launch_pdl(
                fa2_nonpaged_kernel<80, kMaxSpans, false, 72>, grid, block, L::kTotalBytes, stream,
                params.q, params.k, params.v, params.out, params.gate, q_stride, k_stride, v_stride,
                out_stride, gate_row_stride, gate_head_stride, params.total_q, params.total_k,
                group_size, params.cfg.attn_scale, tiles_ptr);
        }
    }
    return warp::kernels::launch_pdl(
        fa2_nonpaged_kernel<kHeadDim, kMaxSpans, false, kHeadDim>, grid, block, L::kTotalBytes,
        stream, params.q, params.k, params.v, params.out, params.gate, q_stride, k_stride, v_stride,
        out_stride, gate_row_stride, gate_head_stride, params.total_q, params.total_k, group_size,
        params.cfg.attn_scale, tiles_ptr);
}

template <int kMaxSpans>
[[nodiscard]] warp_status_t
dispatch_nonpaged_span(const AttnNonPagedParams& params, size_t q_stride, size_t k_stride,
                       size_t v_stride, size_t out_stride, size_t gate_row_stride,
                       size_t gate_head_stride, cudaStream_t stream) noexcept {
    switch (params.cfg.head_dim) {
    case 64:
        return dispatch_nonpaged_hd<64, kMaxSpans>(params, q_stride, k_stride, v_stride, out_stride,
                                                   gate_row_stride, gate_head_stride, stream);
    case 80:
        return dispatch_nonpaged_hd<80, kMaxSpans>(params, q_stride, k_stride, v_stride, out_stride,
                                                   gate_row_stride, gate_head_stride, stream);
    case 256:
        return dispatch_nonpaged_hd<256, kMaxSpans>(params, q_stride, k_stride, v_stride,
                                                    out_stride, gate_row_stride, gate_head_stride,
                                                    stream);
    default:
        return WARP_ERR_INVALID_ARG;
    }
}

} // namespace

warp_status_t attn_nonpaged_prepare(const AttnNonPagedConfig& cfg) noexcept {
    if (validate_attn_nonpaged_config(cfg) != WARP_OK ||
        !is_supported_phase11_nonpaged_head_dim(cfg.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.mask == AttnNonPagedMask::IsolatedQuestions) {
        return prepare_nonpaged_span_kernels<2>(cfg.head_dim);
    }
    return prepare_nonpaged_span_kernels<1>(cfg.head_dim);
}

warp_status_t attn_qkv_prep_gated_bf16(const AttnNonPagedQkvPrepParams& params,
                                       cudaStream_t stream) noexcept {
    if (params.head_dim != kNonPagedHd || params.n_head <= 0 || params.n_kv <= 0 ||
        (params.n_head % params.n_kv) != 0 || (params.n_head / params.n_kv) > kAttnMaxGroupSize ||
        params.q_rows < 0 || params.k_rows < 0 || (params.q_rows == 0 && params.k_rows == 0) ||
        !std::isfinite(params.eps) || params.eps < 0.0F || !std::isfinite(params.weight_offset) ||
        !is_valid_partial_rope_tab(params.rope_tab, params.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t q_in_head_stride = 0U;
    size_t q_in_row_stride = 0U;
    if (params.q_rows > 0) {
        if (params.q_proj == nullptr || params.q_out == nullptr || params.q_norm_w == nullptr ||
            params.d_q_positions == nullptr || !is_aligned(params.q_proj, 16U) ||
            !is_aligned(params.q_out, 16U) ||
            !is_aligned(params.q_norm_w, alignof(__nv_bfloat16)) ||
            !is_aligned(params.d_q_positions, alignof(int32_t))) {
            return WARP_ERR_INVALID_ARG;
        }
        const int eff_head_stride =
            (params.q_in_head_stride == 0) ? (2 * params.head_dim) : params.q_in_head_stride;
        if (eff_head_stride < params.head_dim || (eff_head_stride % 8) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        q_in_head_stride = static_cast<size_t>(eff_head_stride);
        q_in_row_stride = static_cast<size_t>(params.n_head) * q_in_head_stride;
    }

    if (params.k_rows > 0) {
        if (params.k_in == nullptr || params.k_out == nullptr || params.k_norm_w == nullptr ||
            params.d_k_positions == nullptr || !is_aligned(params.k_in, 16U) ||
            !is_aligned(params.k_out, 16U) ||
            !is_aligned(params.k_norm_w, alignof(__nv_bfloat16)) ||
            !is_aligned(params.d_k_positions, alignof(int32_t))) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const int64_t q_total_heads =
        static_cast<int64_t>(params.q_rows) * static_cast<int64_t>(params.n_head);
    const int64_t k_total_heads =
        static_cast<int64_t>(params.k_rows) * static_cast<int64_t>(params.n_kv);
    const int64_t total_heads = q_total_heads + k_total_heads;
    const int64_t num_blocks = ((total_heads - 1LL) / kPrepWarpsPerBlock) + 1LL;
    if (num_blocks > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    return warp::kernels::launch_pdl(
        attn_qkv_prep_gated_hd256_kernel, dim3(static_cast<uint32_t>(num_blocks)),
        dim3(static_cast<uint32_t>(kPrepBlockThreads)), 0U, stream, params.q_proj, params.q_out,
        params.q_norm_w, params.d_q_positions, q_total_heads, q_in_row_stride, q_in_head_stride,
        params.k_in, params.k_out, params.k_norm_w, params.d_k_positions, total_heads,
        params.n_head, params.n_kv, params.eps, params.weight_offset, params.rope_tab);
}

warp_status_t attn_nonpaged_bf16(const AttnNonPagedParams& params, cudaStream_t stream) noexcept {
    if (validate_attn_nonpaged_config(params.cfg) != WARP_OK ||
        !is_supported_phase11_nonpaged_head_dim(params.cfg.head_dim) ||
        !is_supported_nonpaged_unpad_head_dim(params.cfg.head_dim, params.unpadded_head_dim) ||
        params.cfg.n_head > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q == nullptr || params.k == nullptr || params.v == nullptr ||
        params.out == nullptr || params.d_tiles == nullptr || params.total_q <= 0 ||
        params.total_k <= 0 || params.num_q_tiles <= 0 || params.tile_offset < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.q, 16U) || !is_aligned(params.k, 16U) || !is_aligned(params.v, 16U) ||
        !is_aligned(params.out, 16U) || !is_aligned(params.d_tiles, 16U)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int eff_out_hd =
        (params.unpadded_head_dim == 0) ? params.cfg.head_dim : params.unpadded_head_dim;
    const int64_t packed_q_stride =
        static_cast<int64_t>(params.cfg.n_head) * static_cast<int64_t>(params.cfg.head_dim);
    const int64_t packed_kv_stride =
        static_cast<int64_t>(params.cfg.n_kv) * static_cast<int64_t>(params.cfg.head_dim);
    const int64_t packed_out_stride =
        static_cast<int64_t>(params.cfg.n_head) * static_cast<int64_t>(eff_out_hd);
    size_t q_stride = 0U;
    size_t k_stride = 0U;
    size_t v_stride = 0U;
    size_t out_stride = 0U;
    if (!resolve_bf16_row_stride(params.q_row_stride, packed_q_stride, q_stride) ||
        !resolve_bf16_row_stride(params.k_row_stride, packed_kv_stride, k_stride) ||
        !resolve_bf16_row_stride(params.v_row_stride, packed_kv_stride, v_stride) ||
        !resolve_bf16_row_stride(params.out_row_stride, packed_out_stride, out_stride)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t gate_head_stride = 0U;
    size_t gate_row_stride = 0U;
    if (params.gate != nullptr) {
        if (params.cfg.head_dim != kNonPagedHd || !is_aligned(params.gate, 16U)) {
            return WARP_ERR_INVALID_ARG;
        }
        const int eff_gate_head =
            (params.gate_head_stride == 0) ? params.cfg.head_dim : params.gate_head_stride;
        if (eff_gate_head < params.cfg.head_dim || (eff_gate_head % 8) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        gate_head_stride = static_cast<size_t>(eff_gate_head);
        const int64_t min_gate_row =
            static_cast<int64_t>(params.cfg.n_head) * static_cast<int64_t>(eff_gate_head);
        if (!resolve_bf16_row_stride(params.gate_row_stride, min_gate_row, gate_row_stride)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (params.cfg.mask == AttnNonPagedMask::IsolatedQuestions) {
        return dispatch_nonpaged_span<2>(params, q_stride, k_stride, v_stride, out_stride,
                                         gate_row_stride, gate_head_stride, stream);
    }
    return dispatch_nonpaged_span<1>(params, q_stride, k_stride, v_stride, out_stride,
                                     gate_row_stride, gate_head_stride, stream);
}

} // namespace warp::attn
