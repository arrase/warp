#include "attn_internal.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "fa2_prefill_core.cuh"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_nonpaged.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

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

__device__ __forceinline__ uint2 load_bf16_u2(const __nv_bfloat16* base, int vec_idx,
                                              bool aligned_8) noexcept {
    if (aligned_8) {
        return reinterpret_cast<const uint2*>(base)[vec_idx];
    }
    uint2 out{};
    memcpy(&out, base + (vec_idx * 4), sizeof(out));
    return out;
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

// Symmetric inclusive bidirectional sliding-window mask: |q_pos - k_pos| <= window_size.
struct BidirWindowMask {
    static __host__ __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                             int window_size) noexcept {
        const int diff = q_pos - k_pos;
        return (diff >= -window_size) && (diff <= window_size);
    }

    static __host__ __device__ __forceinline__ bool
    is_tile_fully_unmasked(int q_min, int q_max, int k_tile_start, int k_tile_end,
                           int window_size) noexcept {
        const auto w = static_cast<int64_t>(window_size);
        return (static_cast<int64_t>(k_tile_start) >= (static_cast<int64_t>(q_max) - w)) &&
               ((static_cast<int64_t>(k_tile_end) - 1LL) <= (static_cast<int64_t>(q_min) + w));
    }
};

// On-the-fly FP32 NeoX RoPE cos/sin using 3-part Cody-Waite reduction modulo 2*pi so __sincosf
// stays on hardware MUFU with 0 B local stack and < 1e-6 rad accuracy across long sequences.
__device__ __forceinline__ void rope_cos_sin_inline(float pos, int pair_idx,
                                                    float neg2_log2_theta_over_hd, float& out_cos,
                                                    float& out_sin) noexcept {
    constexpr float kInvTwoPi = 0x1.45f306p-3F;
    constexpr float kTwoPiHi = 0x1.922p+2F;
    constexpr float kTwoPiMid = -0x1.2b0p-16F;
    constexpr float kTwoPiLo = 0x1.10b462p-28F;
    const float inv_freq = exp2f(static_cast<float>(pair_idx) * neg2_log2_theta_over_hd);
    const float angle = pos * inv_freq;
    const float k = rintf(angle * kInvTwoPi);
    float reduced = fmaf(-k, kTwoPiHi, angle);
    reduced = fmaf(-k, kTwoPiMid, reduced);
    reduced = fmaf(-k, kTwoPiLo, reduced);
    __sincosf(reduced, &out_sin, &out_cos);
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

template <int kHeadDim, int kMaxSpans, bool kApplyGate, int kUnpaddedHeadDim = kHeadDim,
          typename MaskPolicy = NoMask>
__global__ void __launch_bounds__(Fa2PrefillLayout<kHeadDim>::kThreads, kPrefillMinCtas<kHeadDim>)
    fa2_nonpaged_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* out, const __nv_bfloat16* gate, size_t q_row_stride,
                        size_t k_row_stride, size_t v_row_stride, size_t out_row_stride,
                        size_t gate_row_stride, size_t gate_head_stride, int total_q, int total_k,
                        int group_size, float attn_scale, int window_size,
                        const AttnNonPagedQTileDesc* d_tiles) {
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
    const int capped_q = (desc.q_row_count < Fa2PrefillLayout<kHeadDim>::kBr)
                             ? desc.q_row_count
                             : Fa2PrefillLayout<kHeadDim>::kBr;
    const int q_row_end = q_tile_start + ((capped_q < rem_q) ? capped_q : rem_q);

    int s0_beg = (desc.span0_k_beg > 0) ? desc.span0_k_beg : 0;
    int s0_end = (desc.span0_k_end < total_k) ? desc.span0_k_end : total_k;
    int s1_beg = 0;
    int s1_end = 0;
    if constexpr (kMaxSpans == 2) {
        s1_beg = (desc.span1_k_beg > 0) ? desc.span1_k_beg : 0;
        s1_end = (desc.span1_k_end < total_k) ? desc.span1_k_end : total_k;
    }

    int q_pos_base = 0;
    int q_min = 0;
    int q_max = 0;
    int eff_window = 0;
    if constexpr (std::is_same_v<MaskPolicy, BidirWindowMask>) {
        q_pos_base = q_tile_start;
        q_min = q_tile_start;
        q_max = q_row_end - 1;
        eff_window = window_size;
        if (s0_beg < s0_end) {
            const auto w64 = static_cast<int64_t>(window_size);
            const int64_t win_beg = static_cast<int64_t>(q_min) - w64;
            const int64_t win_end = static_cast<int64_t>(q_max) + w64 + 1LL;
            if (win_beg > static_cast<int64_t>(s0_beg)) {
                s0_beg =
                    (win_beg < static_cast<int64_t>(s0_end)) ? static_cast<int>(win_beg) : s0_end;
            }
            if (win_end < static_cast<int64_t>(s0_end)) {
                s0_end =
                    (win_end > static_cast<int64_t>(s0_beg)) ? static_cast<int>(win_end) : s0_beg;
            }
        }
    } else {
        (void)window_size;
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
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, MaskPolicy>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, q_pos_base, q_min, q_max, q_head,
            eff_window, attn_scale, s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    } else if constexpr (kUnpaddedHeadDim != kHeadDim) {
        (void)gate;
        (void)gate_row_stride;
        (void)gate_head_stride;
        const UnpadStoreEpilogue<kHeadDim, kUnpaddedHeadDim> epilogue{
            .out = out,
            .out_row_stride = out_row_stride,
        };
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, MaskPolicy>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, q_pos_base, q_min, q_max, q_head,
            eff_window, attn_scale, s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    } else {
        (void)gate;
        (void)gate_row_stride;
        (void)gate_head_stride;
        const PlainStoreEpilogue<kHeadDim> epilogue{.out = out, .out_row_stride = out_row_stride};
        fa2_prefill_execute_tile<kHeadDim, kMaxSpans, MaskPolicy>(
            smem_raw, q, q_row_stride, q_tile_start, q_row_end, q_pos_base, q_min, q_max, q_head,
            eff_window, attn_scale, s0_beg, s0_end, s1_beg, s1_end, kv_loader, epilogue);
    }

    warp::kernels::pdl_launch_dependents();
}

// K-chunk online-softmax continuation kernel for HD=80 -> unpadded 72 bidirectional varlen FA2.
// Keeps full SM occupancy across Q-tiles while capping per-launch duration <= 150 us for P0-Ultra.
__global__ void __launch_bounds__(Fa2PrefillLayout<80>::kThreads, kPrefillMinCtas<80>)
    fa2_nonpaged_kchunk_hd80_unpad72_kernel(
        const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
        size_t q_row_stride, size_t k_row_stride, size_t v_row_stride, size_t out_row_stride,
        int total_q, int total_k, int group_size, float attn_scale,
        const AttnNonPagedQTileDesc* d_tiles, int k_chunk_offset, int k_chunk_len,
        int k_chunk_finalize, float* d_state_o, float* d_state_ml) {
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
    const int capped_q = (desc.q_row_count < Fa2PrefillLayout<80>::kBr) ? desc.q_row_count
                                                                        : Fa2PrefillLayout<80>::kBr;
    const int q_row_end = q_tile_start + ((capped_q < rem_q) ? capped_q : rem_q);

    const int s0_beg = (desc.span0_k_beg > 0) ? desc.span0_k_beg : 0;
    const int s0_end = (desc.span0_k_end < total_k) ? desc.span0_k_end : total_k;

    const int64_t chunk_beg64 = static_cast<int64_t>(s0_beg) + static_cast<int64_t>(k_chunk_offset);
    const int64_t chunk_end64 = chunk_beg64 + static_cast<int64_t>(k_chunk_len);
    const int chunk_beg =
        (chunk_beg64 < static_cast<int64_t>(s0_end)) ? static_cast<int>(chunk_beg64) : s0_end;
    const int chunk_end =
        (chunk_end64 < static_cast<int64_t>(s0_end)) ? static_cast<int>(chunk_end64) : s0_end;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const ContiguousKvLoader<80> kv_loader{
        .k_base = k,
        .v_base = v,
        .k_row_stride = k_row_stride,
        .v_row_stride = v_row_stride,
        .kv_head_off = static_cast<size_t>(kv_head) * static_cast<size_t>(80),
    };
    const UnpadStoreEpilogue<80, 72> epilogue{
        .out = out,
        .out_row_stride = out_row_stride,
    };
    const size_t cta_idx = (static_cast<size_t>(blockIdx.y) * static_cast<size_t>(gridDim.x)) +
                           static_cast<size_t>(blockIdx.x);
    const KChunkStateIo<80> state_io{
        .state_o = d_state_o,
        .state_ml = d_state_ml,
        .cta_idx = cta_idx,
        .load_prev = (k_chunk_offset > 0),
        .finalize_out = (k_chunk_finalize != 0),
    };

    fa2_prefill_execute_tile<80, 1, NoMask>(smem_raw, q, q_row_stride, q_tile_start, q_row_end, 0,
                                            0, 0, q_head, 0, attn_scale, chunk_beg, chunk_end, 0, 0,
                                            kv_loader, epilogue, NoMask{}, state_io);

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

// 1-warp-per-head fused QKV prep for head_dim in {256, 512} (0 B SMEM, 0 B stack):
//   - Q/K: direct (*w) FP32 RMSNorm + full standard NeoX RoPE across all head_dim / 2 pairs.
//   - V:   unweighted FP32 RMSNorm.
//   - Plain pointers (never __restrict__) so loads cannot hoist above pdl_wait().
template <int kHeadDim>
__global__ void __launch_bounds__(kPrepBlockThreads)
    attn_nonpaged_qkv_norm_rope_kernel(const __nv_bfloat16* d_qkv, const __nv_bfloat16* d_q_norm_w,
                                       const __nv_bfloat16* d_k_norm_w, const int32_t* d_positions,
                                       __nv_bfloat16* d_q, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
                                       int64_t total_heads, int n_head, int n_kv, float eps,
                                       float neg2_log2_theta_over_hd) {
    static_assert(kHeadDim == 256 || kHeadDim == 512);
    warp::kernels::pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat_idx =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kPrepWarpsPerBlock)) + warp;

    if (flat_idx < total_heads) {
        const int heads_per_row = n_head + (2 * n_kv);
        const auto row = static_cast<size_t>(flat_idx / static_cast<int64_t>(heads_per_row));
        const int slot = static_cast<int>(flat_idx - (static_cast<int64_t>(row) * heads_per_row));

        const size_t src_off =
            ((row * static_cast<size_t>(heads_per_row)) + static_cast<size_t>(slot)) *
            static_cast<size_t>(kHeadDim);
        const __nv_bfloat16* const src_ptr = d_qkv + src_off;

        const bool is_q = (slot < n_head);
        const bool is_k = (!is_q) && (slot < (n_head + n_kv));

        __nv_bfloat16* dst_ptr = nullptr;
        const __nv_bfloat16* w_ptr = nullptr;
        if (is_q) {
            dst_ptr = d_q + (((row * static_cast<size_t>(n_head)) + static_cast<size_t>(slot)) *
                             static_cast<size_t>(kHeadDim));
            w_ptr = d_q_norm_w;
        } else if (is_k) {
            const auto kv_h = static_cast<size_t>(slot - n_head);
            dst_ptr =
                d_k + (((row * static_cast<size_t>(n_kv)) + kv_h) * static_cast<size_t>(kHeadDim));
            w_ptr = d_k_norm_w;
        } else {
            const auto kv_h = static_cast<size_t>(slot - n_head - n_kv);
            dst_ptr =
                d_v + (((row * static_cast<size_t>(n_kv)) + kv_h) * static_cast<size_t>(kHeadDim));
        }

        constexpr int kPairsPerLane = kHeadDim / 64;
        constexpr int kU32PerHalf = kPairsPerLane / 2;
        constexpr int kHalfDim = kHeadDim / 2;

        uint32_t raw_lo[kU32PerHalf];
        uint32_t raw_hi[kU32PerHalf];
        if constexpr (kHeadDim == 256) {
            const uint2 v_lo = reinterpret_cast<const uint2*>(src_ptr)[lane];
            const uint2 v_hi = reinterpret_cast<const uint2*>(src_ptr + kHalfDim)[lane];
            raw_lo[0] = v_lo.x;
            raw_lo[1] = v_lo.y;
            raw_hi[0] = v_hi.x;
            raw_hi[1] = v_hi.y;
        } else {
            const uint4 v_lo = reinterpret_cast<const uint4*>(src_ptr)[lane];
            const uint4 v_hi = reinterpret_cast<const uint4*>(src_ptr + kHalfDim)[lane];
            raw_lo[0] = v_lo.x;
            raw_lo[1] = v_lo.y;
            raw_lo[2] = v_lo.z;
            raw_lo[3] = v_lo.w;
            raw_hi[0] = v_hi.x;
            raw_hi[1] = v_hi.y;
            raw_hi[2] = v_hi.z;
            raw_hi[3] = v_hi.w;
        }

        float x_lo[kPairsPerLane];
        float x_hi[kPairsPerLane];
        float ss = 0.0F;
#pragma unroll
        for (int p = 0; p < kU32PerHalf; ++p) {
            const float2 fl = unpack_bf16x2_to_f32(raw_lo[p]);
            const float2 fh = unpack_bf16x2_to_f32(raw_hi[p]);
            x_lo[2 * p] = fl.x;
            x_lo[(2 * p) + 1] = fl.y;
            x_hi[2 * p] = fh.x;
            x_hi[(2 * p) + 1] = fh.y;
            ss = fmaf(fl.x, fl.x, fmaf(fl.y, fl.y, fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, ss))));
        }

        const float total_ss = warp_reduce_sum_32(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kHeadDim)) + eps);

        if (w_ptr != nullptr) {
            uint32_t w_lo_bits[kU32PerHalf];
            uint32_t w_hi_bits[kU32PerHalf];
            if constexpr (kHeadDim == 256) {
                const bool aligned_8 = (reinterpret_cast<uintptr_t>(w_ptr) & 7U) == 0U;
                const uint2 wl = load_bf16_u2(w_ptr, lane, aligned_8);
                const uint2 wh = load_bf16_u2(w_ptr + kHalfDim, lane, aligned_8);
                w_lo_bits[0] = wl.x;
                w_lo_bits[1] = wl.y;
                w_hi_bits[0] = wh.x;
                w_hi_bits[1] = wh.y;
            } else {
                const bool aligned_16 = (reinterpret_cast<uintptr_t>(w_ptr) & 15U) == 0U;
                const uint4 wl = load_bf16_u4(w_ptr, lane, aligned_16);
                const uint4 wh = load_bf16_u4(w_ptr + kHalfDim, lane, aligned_16);
                w_lo_bits[0] = wl.x;
                w_lo_bits[1] = wl.y;
                w_lo_bits[2] = wl.z;
                w_lo_bits[3] = wl.w;
                w_hi_bits[0] = wh.x;
                w_hi_bits[1] = wh.y;
                w_hi_bits[2] = wh.z;
                w_hi_bits[3] = wh.w;
            }

            const float pos_f = static_cast<float>(d_positions[row]);
            const int pair_base = lane * kPairsPerLane;
#pragma unroll
            for (int p = 0; p < kU32PerHalf; ++p) {
                const float2 wl = unpack_bf16x2_to_f32(w_lo_bits[p]);
                const float2 wh = unpack_bf16x2_to_f32(w_hi_bits[p]);
                const float a0 = (x_lo[2 * p] * inv_rms) * wl.x;
                const float a1 = (x_lo[(2 * p) + 1] * inv_rms) * wl.y;
                const float b0 = (x_hi[2 * p] * inv_rms) * wh.x;
                const float b1 = (x_hi[(2 * p) + 1] * inv_rms) * wh.y;

                float c0 = 1.0F;
                float s0 = 0.0F;
                float c1 = 1.0F;
                float s1 = 0.0F;
                rope_cos_sin_inline(pos_f, pair_base + (2 * p), neg2_log2_theta_over_hd, c0, s0);
                rope_cos_sin_inline(pos_f, pair_base + (2 * p) + 1, neg2_log2_theta_over_hd, c1,
                                    s1);

                float y_lo0 = 0.0F;
                float y_hi0 = 0.0F;
                float y_lo1 = 0.0F;
                float y_hi1 = 0.0F;
                warp::kernels::rope_rotate_neox_f32(a0, b0, c0, s0, y_lo0, y_hi0);
                warp::kernels::rope_rotate_neox_f32(a1, b1, c1, s1, y_lo1, y_hi1);
                raw_lo[p] = pack_bf16x2_from_f32(y_lo0, y_lo1);
                raw_hi[p] = pack_bf16x2_from_f32(y_hi0, y_hi1);
            }
        } else {
#pragma unroll
            for (int p = 0; p < kU32PerHalf; ++p) {
                raw_lo[p] =
                    pack_bf16x2_from_f32(x_lo[2 * p] * inv_rms, x_lo[(2 * p) + 1] * inv_rms);
                raw_hi[p] =
                    pack_bf16x2_from_f32(x_hi[2 * p] * inv_rms, x_hi[(2 * p) + 1] * inv_rms);
            }
        }

        if constexpr (kHeadDim == 256) {
            reinterpret_cast<uint2*>(dst_ptr)[lane] = make_uint2(raw_lo[0], raw_lo[1]);
            reinterpret_cast<uint2*>(dst_ptr + kHalfDim)[lane] = make_uint2(raw_hi[0], raw_hi[1]);
        } else {
            reinterpret_cast<uint4*>(dst_ptr)[lane] =
                make_uint4(raw_lo[0], raw_lo[1], raw_lo[2], raw_lo[3]);
            reinterpret_cast<uint4*>(dst_ptr + kHalfDim)[lane] =
                make_uint4(raw_hi[0], raw_hi[1], raw_hi[2], raw_hi[3]);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <int kHeadDim, int kMaxSpans>
[[nodiscard]] warp_status_t prepare_nonpaged_hd_kernels() noexcept {
    constexpr size_t kSmem = Fa2PrefillLayout<kHeadDim>::kTotalBytes;
    if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
            fa2_nonpaged_kernel<kHeadDim, kMaxSpans, false, kHeadDim, NoMask>, kSmem);
        st != WARP_OK) {
        return st;
    }
    if constexpr (kMaxSpans == 1) {
        if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
                fa2_nonpaged_kernel<kHeadDim, 1, false, kHeadDim, BidirWindowMask>, kSmem);
            st != WARP_OK) {
            return st;
        }
    }
    if constexpr (kHeadDim == 80) {
        if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
                fa2_nonpaged_kernel<80, kMaxSpans, false, 72, NoMask>, kSmem);
            st != WARP_OK) {
            return st;
        }
        if constexpr (kMaxSpans == 1) {
            return warp::kernels::prepare_dynamic_smem(fa2_nonpaged_kchunk_hd80_unpad72_kernel,
                                                       kSmem);
        }
        return WARP_OK;
    }
    if constexpr (kHeadDim == 256) {
        return warp::kernels::prepare_dynamic_smem(
            fa2_nonpaged_kernel<256, kMaxSpans, true, 256, NoMask>, kSmem);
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
[[nodiscard]] warp_status_t dispatch_nonpaged_hd(const AttnNonPagedParams& params, size_t q_stride,
                                                 size_t k_stride, size_t v_stride,
                                                 size_t out_stride, size_t gate_row_stride,
                                                 size_t gate_head_stride, int32_t eff_window_size,
                                                 cudaStream_t stream) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    const dim3 grid(static_cast<uint32_t>(params.num_q_tiles),
                    static_cast<uint32_t>(params.cfg.n_head));
    const dim3 block(static_cast<uint32_t>(L::kThreads));
    const int group_size = params.cfg.n_head / params.cfg.n_kv;
    const AttnNonPagedQTileDesc* const tiles_ptr =
        params.d_tiles + static_cast<size_t>(params.tile_offset);

    if constexpr (kMaxSpans == 1) {
        if (eff_window_size > 0) {
            return warp::kernels::launch_pdl(
                fa2_nonpaged_kernel<kHeadDim, 1, false, kHeadDim, BidirWindowMask>, grid, block,
                L::kTotalBytes, stream, params.q, params.k, params.v, params.out, params.gate,
                q_stride, k_stride, v_stride, out_stride, gate_row_stride, gate_head_stride,
                params.total_q, params.total_k, group_size, params.cfg.attn_scale, eff_window_size,
                tiles_ptr);
        }
    }
    if constexpr (kHeadDim == 256) {
        if (params.gate != nullptr) {
            return warp::kernels::launch_pdl(
                fa2_nonpaged_kernel<256, kMaxSpans, true, 256, NoMask>, grid, block, L::kTotalBytes,
                stream, params.q, params.k, params.v, params.out, params.gate, q_stride, k_stride,
                v_stride, out_stride, gate_row_stride, gate_head_stride, params.total_q,
                params.total_k, group_size, params.cfg.attn_scale, 0, tiles_ptr);
        }
    }
    if constexpr (kHeadDim == 80) {
        if (params.unpadded_head_dim == 72) {
            return warp::kernels::launch_pdl(
                fa2_nonpaged_kernel<80, kMaxSpans, false, 72, NoMask>, grid, block, L::kTotalBytes,
                stream, params.q, params.k, params.v, params.out, params.gate, q_stride, k_stride,
                v_stride, out_stride, gate_row_stride, gate_head_stride, params.total_q,
                params.total_k, group_size, params.cfg.attn_scale, 0, tiles_ptr);
        }
    }
    return warp::kernels::launch_pdl(
        fa2_nonpaged_kernel<kHeadDim, kMaxSpans, false, kHeadDim, NoMask>, grid, block,
        L::kTotalBytes, stream, params.q, params.k, params.v, params.out, params.gate, q_stride,
        k_stride, v_stride, out_stride, gate_row_stride, gate_head_stride, params.total_q,
        params.total_k, group_size, params.cfg.attn_scale, 0, tiles_ptr);
}

template <int kMaxSpans>
[[nodiscard]] warp_status_t
dispatch_nonpaged_span(const AttnNonPagedParams& params, size_t q_stride, size_t k_stride,
                       size_t v_stride, size_t out_stride, size_t gate_row_stride,
                       size_t gate_head_stride, int32_t eff_window_size,
                       cudaStream_t stream) noexcept {
    switch (params.cfg.head_dim) {
    case 64:
        return dispatch_nonpaged_hd<64, kMaxSpans>(params, q_stride, k_stride, v_stride, out_stride,
                                                   gate_row_stride, gate_head_stride,
                                                   eff_window_size, stream);
    case 80:
        return dispatch_nonpaged_hd<80, kMaxSpans>(params, q_stride, k_stride, v_stride, out_stride,
                                                   gate_row_stride, gate_head_stride,
                                                   eff_window_size, stream);
    case 256:
        return dispatch_nonpaged_hd<256, kMaxSpans>(params, q_stride, k_stride, v_stride,
                                                    out_stride, gate_row_stride, gate_head_stride,
                                                    eff_window_size, stream);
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
    if (cfg.head_dim == kAttnSplitDHeadDim) {
        if (cfg.mask != AttnNonPagedMask::BidirectionalVarlen) {
            return WARP_ERR_INVALID_ARG;
        }
        return detail::prepare_nonpaged_split_d_hd512_kernels();
    }
    if (cfg.mask == AttnNonPagedMask::IsolatedQuestions) {
        if (cfg.window_size > 0) {
            return WARP_ERR_INVALID_ARG;
        }
        return prepare_nonpaged_span_kernels<2>(cfg.head_dim);
    }
    return prepare_nonpaged_span_kernels<1>(cfg.head_dim);
}

warp_status_t attn_qkv_norm_rope_nonpaged_bf16(const AttnNonPagedQkvNormRopeParams& params,
                                               cudaStream_t stream) noexcept {
    if ((params.head_dim != 256 && params.head_dim != kAttnSplitDHeadDim) ||
        params.total_tokens <= 0 || params.n_head <= 0 || params.n_kv <= 0 ||
        (params.n_head % params.n_kv) != 0 || (params.n_head / params.n_kv) > kAttnMaxGroupSize ||
        !std::isfinite(params.rope_theta) || params.rope_theta <= 0.0F ||
        !std::isfinite(params.eps) || params.eps < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_qkv == nullptr || params.d_q_norm_w == nullptr || params.d_k_norm_w == nullptr ||
        params.d_positions == nullptr || params.d_q == nullptr || params.d_k == nullptr ||
        params.d_v == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.d_qkv, 16U) || !is_aligned(params.d_q, 16U) ||
        !is_aligned(params.d_k, 16U) || !is_aligned(params.d_v, 16U) ||
        !is_aligned(params.d_q_norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.d_k_norm_w, alignof(__nv_bfloat16)) ||
        !is_aligned(params.d_positions, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int heads_per_row = params.n_head + (2 * params.n_kv);
    const int64_t total_heads =
        static_cast<int64_t>(params.total_tokens) * static_cast<int64_t>(heads_per_row);
    const int64_t num_blocks = ((total_heads - 1LL) / kPrepWarpsPerBlock) + 1LL;
    if (num_blocks > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto neg2_log2_theta_over_hd =
        static_cast<float>((-2.0 * std::log2(static_cast<double>(params.rope_theta))) /
                           static_cast<double>(params.head_dim));
    const dim3 grid(static_cast<uint32_t>(num_blocks));
    const dim3 block(static_cast<uint32_t>(kPrepBlockThreads));

    if (params.head_dim == 256) {
        return warp::kernels::launch_pdl(attn_nonpaged_qkv_norm_rope_kernel<256>, grid, block, 0U,
                                         stream, params.d_qkv, params.d_q_norm_w, params.d_k_norm_w,
                                         params.d_positions, params.d_q, params.d_k, params.d_v,
                                         total_heads, params.n_head, params.n_kv, params.eps,
                                         neg2_log2_theta_over_hd);
    }
    return warp::kernels::launch_pdl(attn_nonpaged_qkv_norm_rope_kernel<kAttnSplitDHeadDim>, grid,
                                     block, 0U, stream, params.d_qkv, params.d_q_norm_w,
                                     params.d_k_norm_w, params.d_positions, params.d_q, params.d_k,
                                     params.d_v, total_heads, params.n_head, params.n_kv,
                                     params.eps, neg2_log2_theta_over_hd);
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

    if (params.window_size < 0 || (params.window_size > 0 && params.cfg.window_size > 0 &&
                                   params.window_size != params.cfg.window_size)) {
        return WARP_ERR_INVALID_ARG;
    }
    const int32_t eff_window_size =
        (params.window_size > 0) ? params.window_size : params.cfg.window_size;
    if (eff_window_size > 0 &&
        (params.cfg.mask != AttnNonPagedMask::BidirectionalVarlen || params.gate != nullptr ||
         params.total_q != params.total_k ||
         (params.unpadded_head_dim != 0 && params.unpadded_head_dim != params.cfg.head_dim))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (params.k_chunk_len < 0 || params.k_chunk_offset < 0 ||
        (params.k_chunk_len == 0 && params.k_chunk_offset != 0)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.k_chunk_len > 0) {
        if (params.cfg.head_dim != 80 || params.unpadded_head_dim != 72 ||
            params.cfg.mask != AttnNonPagedMask::BidirectionalVarlen || params.gate != nullptr ||
            eff_window_size != 0 || (params.k_chunk_len % kPrefillBc) != 0 ||
            (params.k_chunk_offset % kPrefillBc) != 0 || params.d_kchunk_state_o == nullptr ||
            params.d_kchunk_state_ml == nullptr || !is_aligned(params.d_kchunk_state_o, 16U) ||
            !is_aligned(params.d_kchunk_state_ml, 16U)) {
            return WARP_ERR_INVALID_ARG;
        }
        using L80 = Fa2PrefillLayout<80>;
        const dim3 grid(static_cast<uint32_t>(params.num_q_tiles),
                        static_cast<uint32_t>(params.cfg.n_head));
        const dim3 block(static_cast<uint32_t>(L80::kThreads));
        const int group_size = params.cfg.n_head / params.cfg.n_kv;
        const AttnNonPagedQTileDesc* const tiles_ptr =
            params.d_tiles + static_cast<size_t>(params.tile_offset);
        return warp::kernels::launch_pdl(
            fa2_nonpaged_kchunk_hd80_unpad72_kernel, grid, block, L80::kTotalBytes, stream,
            params.q, params.k, params.v, params.out, q_stride, k_stride, v_stride, out_stride,
            params.total_q, params.total_k, group_size, params.cfg.attn_scale, tiles_ptr,
            params.k_chunk_offset, params.k_chunk_len, params.k_chunk_finalize ? 1 : 0,
            params.d_kchunk_state_o, params.d_kchunk_state_ml);
    }

    if (params.cfg.head_dim == kAttnSplitDHeadDim) {
        if (params.cfg.mask != AttnNonPagedMask::BidirectionalVarlen || params.gate != nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return detail::launch_nonpaged_split_d_hd512(params, q_stride, k_stride, v_stride,
                                                     out_stride, eff_window_size, stream);
    }

    if (params.cfg.mask == AttnNonPagedMask::IsolatedQuestions) {
        return dispatch_nonpaged_span<2>(params, q_stride, k_stride, v_stride, out_stride,
                                         gate_row_stride, gate_head_stride, 0, stream);
    }
    return dispatch_nonpaged_span<1>(params, q_stride, k_stride, v_stride, out_stride,
                                     gate_row_stride, gate_head_stride, eff_window_size, stream);
}

} // namespace warp::attn
