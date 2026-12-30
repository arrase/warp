#pragma once

#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace warp::attn {

inline constexpr int kPrefillBc = 32;
inline constexpr size_t kPrefillStaticSmemReserve = 1024U;

// Empirically selected (RTX 5060 Ti sm_120) per-HD tiling:
//   HD=64:  RG=4 (Br=64),  DS=1 (128 th), Bc=32, 2K+2V -> 18.0 KiB, 4 CTAs/SM (16 warps/SM)
//   HD=128: RG=8 (Br=128), DS=1 (256 th), Bc=32, 2K+2V -> 34.0 KiB, 1 CTA/SM  ( 8 warps/SM)
//   HD=256: RG=4 (Br=64),  DS=2 (256 th), Bc=32, 2K+2V -> 82.0 KiB, 1 CTA/SM  ( 8 warps/SM, Q in
//   regs)
template <int kHeadDim> inline constexpr int kPrefillRg = (kHeadDim == 128) ? 8 : 4;
template <int kHeadDim> inline constexpr int kPrefillDs = (kHeadDim == 256) ? 2 : 1;
template <int kHeadDim> inline constexpr int kPrefillMinCtas = (kHeadDim == 64) ? 4 : 1;
template <int kHeadDim> inline constexpr bool kPrefillPipeLd = (kHeadDim == 128);

template <int kHeadDim> struct Fa2PrefillLayout {
    static_assert((kHeadDim > 0) && ((kHeadDim % 16) == 0));
    static constexpr int kRg = kPrefillRg<kHeadDim>;
    static constexpr int kDs = kPrefillDs<kHeadDim>;
    static constexpr int kBr = kRg * 16;
    static constexpr int kThreads = kRg * kDs * 32;
    static constexpr int kStride = smem_padded_stride_bf16(kHeadDim);
    static constexpr int kWarpDim = kHeadDim / kDs;
    static constexpr int kWarpDBlocks = kWarpDim / 16;
    static constexpr int kWarpOBlocks = kWarpDim / 8;
    static constexpr int kNBlocks = kPrefillBc / 8;
    static constexpr int kKHalves = kPrefillBc / 16;
    static constexpr int kKvElems = kPrefillBc * kStride;

    static constexpr size_t kQBytes =
        static_cast<size_t>(kBr) * static_cast<size_t>(kStride) * sizeof(__nv_bfloat16);
    static constexpr size_t kKvBytes = static_cast<size_t>(4 * kKvElems) * sizeof(__nv_bfloat16);
    static constexpr size_t kSxF2PerWarp = static_cast<size_t>(kNBlocks * 2) * 32U;
    static constexpr size_t kSxBytes =
        (kDs > 1) ? (static_cast<size_t>(kRg * kDs) * kSxF2PerWarp * sizeof(float2)) : 0U;
    static constexpr size_t kLoopBytes = kKvBytes + kSxBytes;
    static constexpr size_t kTotalBytes = (kLoopBytes > kQBytes) ? kLoopBytes : kQBytes;

    static_assert((kTotalBytes + kPrefillStaticSmemReserve) <= warp::kernels::kMaxDynamicSmemBytes);
    static_assert((kKvBytes % 16U) == 0U);
};

static_assert(Fa2PrefillLayout<64>::kTotalBytes == 18432U);
static_assert(Fa2PrefillLayout<80>::kTotalBytes == 22528U);
static_assert(Fa2PrefillLayout<128>::kTotalBytes == 34816U);
static_assert(Fa2PrefillLayout<256>::kTotalBytes == 83968U);

struct NoMask {
    static __host__ __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                             int window_size) noexcept {
        (void)q_pos;
        (void)k_pos;
        (void)window_size;
        return true;
    }

    static __host__ __device__ __forceinline__ bool
    is_tile_fully_unmasked(int q_min, int q_max, int k_tile_start, int k_tile_end,
                           int window_size) noexcept {
        (void)q_min;
        (void)q_max;
        (void)k_tile_start;
        (void)k_tile_end;
        (void)window_size;
        return true;
    }
};

template <typename MaskPolicy>
__device__ __forceinline__ bool
mask_is_tile_fully_unmasked(const MaskPolicy& mask, int q_min, int q_max, int k_tile_start,
                            int k_tile_end, int window_size) noexcept {
    if constexpr (std::is_same_v<MaskPolicy, SwaHybridSpanMask>) {
        return SwaHybridSpanMask::is_tile_fully_unmasked(q_min, q_max, k_tile_start, k_tile_end,
                                                         window_size, mask.spans, mask.num_spans);
    } else {
        (void)mask;
        return MaskPolicy::is_tile_fully_unmasked(q_min, q_max, k_tile_start, k_tile_end,
                                                  window_size);
    }
}

template <typename MaskPolicy>
__device__ __forceinline__ bool mask_is_valid(const MaskPolicy& mask, int q_pos, int k_pos,
                                              int window_size) noexcept {
    if constexpr (std::is_same_v<MaskPolicy, SwaHybridSpanMask>) {
        return SwaHybridSpanMask::is_valid(q_pos, k_pos, window_size, mask.spans, mask.num_spans);
    } else {
        (void)mask;
        return MaskPolicy::is_valid(q_pos, k_pos, window_size);
    }
}

template <int kHeadDim>
__device__ __forceinline__ void
load_q_tile_cp_async(__nv_bfloat16* s_q, const __nv_bfloat16* q, int q_tile_start, int q_row_end,
                     size_t q_row_stride, int q_head, int tid) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    constexpr int kVecsPerRow = kHeadDim / 8;

    if constexpr ((L::kThreads % kVecsPerRow) == 0) {
        constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
        const int r_tid = tid / kVecsPerRow;
        const int c_vec = tid - (r_tid * kVecsPerRow);
        const size_t head_off = (static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim)) +
                                static_cast<size_t>(c_vec * 8);

#pragma unroll
        for (int r = r_tid; r < L::kBr; r += kRowsPerStep) {
            const int q_row = q_tile_start + r;
            __nv_bfloat16* const dst = s_q + (r * L::kStride) + (c_vec * 8);
            if (q_row < q_row_end) {
                cp_async_cg_16(dst, q + (static_cast<size_t>(q_row) * q_row_stride) + head_off, 16);
            } else {
                cp_async_cg_16(dst, q, 0);
            }
        }
    } else {
        constexpr int kTotalVecs = L::kBr * kVecsPerRow;
        const size_t head_base = static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);
#pragma unroll
        for (int idx = tid; idx < kTotalVecs; idx += L::kThreads) {
            const int r = idx / kVecsPerRow;
            const int c_vec = idx - (r * kVecsPerRow);
            const int q_row = q_tile_start + r;
            __nv_bfloat16* const dst = s_q + (r * L::kStride) + (c_vec * 8);
            if (q_row < q_row_end) {
                cp_async_cg_16(dst,
                               q + (static_cast<size_t>(q_row) * q_row_stride) + head_base +
                                   static_cast<size_t>(c_vec * 8),
                               16);
            } else {
                cp_async_cg_16(dst, q, 0);
            }
        }
    }
}

template <int kHeadDim> struct PlainStoreEpilogue {
    __nv_bfloat16* out = nullptr;
    size_t out_row_stride = 0U;

    __device__ __forceinline__ void
    store(uint8_t* smem_raw, const float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4],
          float inv_l0, float inv_l1, int q_tile_start, int q_row_end, int q_head, int rg,
          int group, int tid_in_group, int d_warp_base, int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        const int s_row0 = (rg * 16) + group;
        const int s_row1 = s_row0 + 8;
        auto* const s_out_u32 = reinterpret_cast<uint32_t*>(smem_bf16);
        constexpr int kStrideU32 = L::kStride / 2;
        const int col_base_u32 = (d_warp_base / 2) + tid_in_group;

#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            const int col_u32 = col_base_u32 + (ob * 4);
            s_out_u32[(s_row0 * kStrideU32) + col_u32] =
                pack_bf16x2_from_f32(o_acc[ob][0] * inv_l0, o_acc[ob][1] * inv_l0);
            s_out_u32[(s_row1 * kStrideU32) + col_u32] =
                pack_bf16x2_from_f32(o_acc[ob][2] * inv_l1, o_acc[ob][3] * inv_l1);
        }
        __syncthreads();

        constexpr int kVecsPerRow = kHeadDim / 8;
        if constexpr ((L::kThreads % kVecsPerRow) == 0) {
            constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
            const int r_tid = tid / kVecsPerRow;
            const int c_vec = tid - (r_tid * kVecsPerRow);
            const size_t head_off = (static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim)) +
                                    static_cast<size_t>(c_vec * 8);
#pragma unroll
            for (int r = r_tid; r < L::kBr; r += kRowsPerStep) {
                const int q_row = q_tile_start + r;
                if (q_row < q_row_end) {
                    const auto val =
                        *reinterpret_cast<const uint4*>(smem_bf16 + (r * L::kStride) + (c_vec * 8));
                    *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                              head_off) = val;
                }
            }
        } else {
            constexpr int kTotalVecs = L::kBr * kVecsPerRow;
            const size_t head_base = static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);
#pragma unroll
            for (int idx = tid; idx < kTotalVecs; idx += L::kThreads) {
                const int r = idx / kVecsPerRow;
                const int c_vec = idx - (r * kVecsPerRow);
                const int q_row = q_tile_start + r;
                if (q_row < q_row_end) {
                    const auto val =
                        *reinterpret_cast<const uint4*>(smem_bf16 + (r * L::kStride) + (c_vec * 8));
                    *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                              head_base + static_cast<size_t>(c_vec * 8)) = val;
                }
            }
        }
    }
};

// Fused unpadding BF16 store epilogue: writes packed [row, q_head, kUnpaddedHeadDim] directly from
// SMEM without an extra unpad kernel (e.g., padded HD=80 -> packed HD=72).
template <int kHeadDim, int kUnpaddedHeadDim> struct UnpadStoreEpilogue {
    static_assert(kUnpaddedHeadDim > 0 && kUnpaddedHeadDim < kHeadDim);
    static_assert((kUnpaddedHeadDim % 8) == 0);

    __nv_bfloat16* out = nullptr;
    size_t out_row_stride = 0U;

    __device__ __forceinline__ void
    store(uint8_t* smem_raw, const float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4],
          float inv_l0, float inv_l1, int q_tile_start, int q_row_end, int q_head, int rg,
          int group, int tid_in_group, int d_warp_base, int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        const int s_row0 = (rg * 16) + group;
        const int s_row1 = s_row0 + 8;
        auto* const s_out_u32 = reinterpret_cast<uint32_t*>(smem_bf16);
        constexpr int kStrideU32 = L::kStride / 2;
        const int col_base_u32 = (d_warp_base / 2) + tid_in_group;

#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            if ((d_warp_base + (ob * 8)) < kUnpaddedHeadDim) {
                const int col_u32 = col_base_u32 + (ob * 4);
                s_out_u32[(s_row0 * kStrideU32) + col_u32] =
                    pack_bf16x2_from_f32(o_acc[ob][0] * inv_l0, o_acc[ob][1] * inv_l0);
                s_out_u32[(s_row1 * kStrideU32) + col_u32] =
                    pack_bf16x2_from_f32(o_acc[ob][2] * inv_l1, o_acc[ob][3] * inv_l1);
            }
        }
        __syncthreads();

        constexpr int kOutVecsPerRow = kUnpaddedHeadDim / 8;
        const size_t head_base =
            static_cast<size_t>(q_head) * static_cast<size_t>(kUnpaddedHeadDim);
        if constexpr ((L::kThreads % kOutVecsPerRow) == 0) {
            constexpr int kRowsPerStep = L::kThreads / kOutVecsPerRow;
            const int r_tid = tid / kOutVecsPerRow;
            const int c_vec = tid - (r_tid * kOutVecsPerRow);
            const size_t head_off = head_base + static_cast<size_t>(c_vec * 8);
#pragma unroll
            for (int r = r_tid; r < L::kBr; r += kRowsPerStep) {
                const int q_row = q_tile_start + r;
                if (q_row < q_row_end) {
                    const auto val =
                        *reinterpret_cast<const uint4*>(smem_bf16 + (r * L::kStride) + (c_vec * 8));
                    *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                              head_off) = val;
                }
            }
        } else {
            constexpr int kTotalVecs = L::kBr * kOutVecsPerRow;
#pragma unroll
            for (int idx = tid; idx < kTotalVecs; idx += L::kThreads) {
                const int r = idx / kOutVecsPerRow;
                const int c_vec = idx - (r * kOutVecsPerRow);
                const int q_row = q_tile_start + r;
                if (q_row < q_row_end) {
                    const auto val =
                        *reinterpret_cast<const uint4*>(smem_bf16 + (r * L::kStride) + (c_vec * 8));
                    *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                              head_base + static_cast<size_t>(c_vec * 8)) = val;
                }
            }
        }
    }
};

__device__ __forceinline__ uint32_t apply_sigmoid_gate_pair(float o0, float o1,
                                                            uint32_t g_bits) noexcept {
    const float2 g = unpack_bf16x2_to_f32(g_bits);
    const float s0 = 1.0F / (1.0F + exp2f(-(g.x * kAttnLog2E)));
    const float s1 = 1.0F / (1.0F + exp2f(-(g.y * kAttnLog2E)));
    return pack_bf16x2_from_f32(o0 * s0, o1 * s1);
}

// Reuses the already-allocated KV SMEM buffer to stage normalized FP32 O (0 B extra SMEM), then
// issues all coalesced 128-bit gate loads up front for high memory-level parallelism and applies
// FP32 o * sigmoid(gate) before BF16 store.
template <int kHeadDim> struct GatedSigmoidStoreEpilogue {
    __nv_bfloat16* out = nullptr;
    size_t out_row_stride = 0U;
    const __nv_bfloat16* gate = nullptr;
    size_t gate_row_stride = 0U;
    size_t gate_head_stride = 0U;

    __device__ __forceinline__ void
    store(uint8_t* smem_raw, const float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4],
          float inv_l0, float inv_l1, int q_tile_start, int q_row_end, int q_head, int rg,
          int group, int tid_in_group, int d_warp_base, int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        constexpr int kF32Stride = kHeadDim + 8;
        constexpr size_t kOutF32Bytes =
            static_cast<size_t>(L::kBr) * static_cast<size_t>(kF32Stride) * sizeof(float);
        static_assert(kOutF32Bytes <= L::kTotalBytes);

        auto* const s_out_f2 = reinterpret_cast<float2*>(smem_raw);
        constexpr int kStrideF2 = kF32Stride / 2;
        const int s_row0 = (rg * 16) + group;
        const int s_row1 = s_row0 + 8;
        const int col_base_f2 = (d_warp_base / 2) + tid_in_group;

#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            const int col_f2 = col_base_f2 + (ob * 4);
            s_out_f2[(s_row0 * kStrideF2) + col_f2] =
                make_float2(o_acc[ob][0] * inv_l0, o_acc[ob][1] * inv_l0);
            s_out_f2[(s_row1 * kStrideF2) + col_f2] =
                make_float2(o_acc[ob][2] * inv_l1, o_acc[ob][3] * inv_l1);
        }

        constexpr int kVecsPerRow = kHeadDim / 8;
        constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
        constexpr int kIters = L::kBr / kRowsPerStep;
        static_assert((L::kBr % kRowsPerStep) == 0);
        const int r_tid = tid / kVecsPerRow;
        const int c_vec = tid - (r_tid * kVecsPerRow);
        const size_t gate_head_off =
            (static_cast<size_t>(q_head) * gate_head_stride) + static_cast<size_t>(c_vec * 8);

        // Issue all gate loads before __syncthreads() so HBM latency overlaps with the barrier.
        uint4 g_regs[kIters];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int r = r_tid + (it * kRowsPerStep);
            const int q_row = q_tile_start + r;
            if (q_row < q_row_end) {
                g_regs[it] = *reinterpret_cast<const uint4*>(
                    gate + (static_cast<size_t>(q_row) * gate_row_stride) + gate_head_off);
            }
        }
        __syncthreads();

        const auto* const s_out_f4 = reinterpret_cast<const float4*>(smem_raw);
        constexpr int kStrideF4 = kF32Stride / 4;
        const size_t out_head_off = (static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim)) +
                                    static_cast<size_t>(c_vec * 8);

#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int r = r_tid + (it * kRowsPerStep);
            const int q_row = q_tile_start + r;
            if (q_row < q_row_end) {
                const float4 o_lo = s_out_f4[(r * kStrideF4) + (c_vec * 2)];
                const float4 o_hi = s_out_f4[(r * kStrideF4) + (c_vec * 2) + 1];
                const uint4 g = g_regs[it];
                uint4 packed{};
                packed.x = apply_sigmoid_gate_pair(o_lo.x, o_lo.y, g.x);
                packed.y = apply_sigmoid_gate_pair(o_lo.z, o_lo.w, g.y);
                packed.z = apply_sigmoid_gate_pair(o_hi.x, o_hi.y, g.z);
                packed.w = apply_sigmoid_gate_pair(o_hi.z, o_hi.w, g.w);
                *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                          out_head_off) = packed;
            }
        }
    }
};

template <int kHeadDim, typename MaskPolicy, typename KvLoader>
__device__ __forceinline__ void
fa2_prefill_step_kv_tile(__nv_bfloat16* s_k_base, __nv_bfloat16* s_v_base, float2* s_sx_f2,
                         const uint32_t (&q_frag)[Fa2PrefillLayout<kHeadDim>::kWarpDBlocks][4],
                         float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4], float& m0,
                         float& m1, float& l0, float& l1, int tile_k_start, int cur_k_end,
                         int next_k_start, int next_k_end, int cur, int nxt, bool has_next,
                         int q_pos0, int q_pos1, int q_min, int q_max, int window_size,
                         float scale_log2, int k_ld_row_off, int k_ld_col_off, int v_ld_row_off,
                         int v_ld_col_off, int rg, int ds, int lane, int tid_in_group, int tid,
                         const KvLoader& kv_loader, const MaskPolicy& mask) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    constexpr bool kPipeLd = kPrefillPipeLd<kHeadDim>;

    if (has_next) {
        kv_loader.load_kv_pair_cp_async(s_k_base + (nxt * L::kKvElems),
                                        s_v_base + (nxt * L::kKvElems), next_k_start, next_k_end,
                                        tid);
        cp_async_commit();
        cp_async_wait_group<1>();
    } else {
        cp_async_wait_group<0>();
    }
    __syncthreads();

    float s_acc[L::kNBlocks][4];
#pragma unroll
    for (int n = 0; n < L::kNBlocks; ++n) {
        s_acc[n][0] = 0.0F;
        s_acc[n][1] = 0.0F;
        s_acc[n][2] = 0.0F;
        s_acc[n][3] = 0.0F;
    }

    const __nv_bfloat16* const s_k_cur = s_k_base + (cur * L::kKvElems);
#pragma unroll
    for (int db = 0; db < L::kWarpDBlocks; ++db) {
        const uint32_t q0 = q_frag[db][0];
        const uint32_t q1 = q_frag[db][1];
        const uint32_t q2 = q_frag[db][2];
        const uint32_t q3 = q_frag[db][3];

        if constexpr (kPipeLd) {
            uint32_t c0 = 0U;
            uint32_t c1 = 0U;
            uint32_t c2 = 0U;
            uint32_t c3 = 0U;
            ldmatrix_x4(c0, c1, c2, c3,
                        s_k_cur + (k_ld_row_off * L::kStride) + (db * 16) + k_ld_col_off);
#pragma unroll
            for (int kh = 0; kh < L::kKHalves; ++kh) {
                uint32_t n0 = 0U;
                uint32_t n1 = 0U;
                uint32_t n2 = 0U;
                uint32_t n3 = 0U;
                if ((kh + 1) < L::kKHalves) {
                    ldmatrix_x4(n0, n1, n2, n3,
                                s_k_cur + ((((kh + 1) * 16) + k_ld_row_off) * L::kStride) +
                                    (db * 16) + k_ld_col_off);
                }
                const int nb0 = kh * 2;
                const int nb1 = nb0 + 1;
                mma_m16n8k16_bf16(s_acc[nb0][0], s_acc[nb0][1], s_acc[nb0][2], s_acc[nb0][3], q0,
                                  q1, q2, q3, c0, c1, s_acc[nb0][0], s_acc[nb0][1], s_acc[nb0][2],
                                  s_acc[nb0][3]);
                mma_m16n8k16_bf16(s_acc[nb1][0], s_acc[nb1][1], s_acc[nb1][2], s_acc[nb1][3], q0,
                                  q1, q2, q3, c2, c3, s_acc[nb1][0], s_acc[nb1][1], s_acc[nb1][2],
                                  s_acc[nb1][3]);
                if ((kh + 1) < L::kKHalves) {
                    c0 = n0;
                    c1 = n1;
                    c2 = n2;
                    c3 = n3;
                }
            }
        } else {
#pragma unroll
            for (int kh = 0; kh < L::kKHalves; ++kh) {
                uint32_t k0 = 0U;
                uint32_t k1 = 0U;
                uint32_t k2 = 0U;
                uint32_t k3 = 0U;
                ldmatrix_x4(k0, k1, k2, k3,
                            s_k_cur + (((kh * 16) + k_ld_row_off) * L::kStride) + (db * 16) +
                                k_ld_col_off);
                const int n0 = kh * 2;
                const int n1 = n0 + 1;
                mma_m16n8k16_bf16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3], q0, q1,
                                  q2, q3, k0, k1, s_acc[n0][0], s_acc[n0][1], s_acc[n0][2],
                                  s_acc[n0][3]);
                mma_m16n8k16_bf16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3], q0, q1,
                                  q2, q3, k2, k3, s_acc[n1][0], s_acc[n1][1], s_acc[n1][2],
                                  s_acc[n1][3]);
            }
        }
    }

    if constexpr (L::kDs == 2) {
        const size_t my_base = static_cast<size_t>((rg * 2) + ds) * L::kSxF2PerWarp;
        const size_t oth_base = static_cast<size_t>((rg * 2) + (ds ^ 1)) * L::kSxF2PerWarp;
#pragma unroll
        for (int n = 0; n < L::kNBlocks; ++n) {
            s_sx_f2[my_base + ((n * 2) * 32) + lane] = make_float2(s_acc[n][0], s_acc[n][1]);
            s_sx_f2[my_base + (((n * 2) + 1) * 32) + lane] = make_float2(s_acc[n][2], s_acc[n][3]);
        }
        bar_sync(rg + 1, 64);
#pragma unroll
        for (int n = 0; n < L::kNBlocks; ++n) {
            const float2 o0 = s_sx_f2[oth_base + ((n * 2) * 32) + lane];
            const float2 o1 = s_sx_f2[oth_base + (((n * 2) + 1) * 32) + lane];
            s_acc[n][0] += o0.x;
            s_acc[n][1] += o0.y;
            s_acc[n][2] += o1.x;
            s_acc[n][3] += o1.y;
        }
    }

#pragma unroll
    for (int n = 0; n < L::kNBlocks; ++n) {
        s_acc[n][0] *= scale_log2;
        s_acc[n][1] *= scale_log2;
        s_acc[n][2] *= scale_log2;
        s_acc[n][3] *= scale_log2;
    }

    const int step_k_end = tile_k_start + kPrefillBc;
    if ((step_k_end > cur_k_end) ||
        !mask_is_tile_fully_unmasked(mask, q_min, q_max, tile_k_start, step_k_end, window_size)) {
        const int k_base = tile_k_start + (2 * tid_in_group);
#pragma unroll
        for (int n = 0; n < L::kNBlocks; ++n) {
            const int k0_pos = k_base + (n * 8);
            const int k1_pos = k0_pos + 1;
            if (k0_pos >= cur_k_end || !mask_is_valid(mask, q_pos0, k0_pos, window_size)) {
                s_acc[n][0] = kAttnNegInf;
            }
            if (k1_pos >= cur_k_end || !mask_is_valid(mask, q_pos0, k1_pos, window_size)) {
                s_acc[n][1] = kAttnNegInf;
            }
            if (k0_pos >= cur_k_end || !mask_is_valid(mask, q_pos1, k0_pos, window_size)) {
                s_acc[n][2] = kAttnNegInf;
            }
            if (k1_pos >= cur_k_end || !mask_is_valid(mask, q_pos1, k1_pos, window_size)) {
                s_acc[n][3] = kAttnNegInf;
            }
        }
    }

    float m0_tile = kAttnNegInf;
    float m1_tile = kAttnNegInf;
#pragma unroll
    for (int n = 0; n < L::kNBlocks; ++n) {
        m0_tile = fmaxf(m0_tile, fmaxf(s_acc[n][0], s_acc[n][1]));
        m1_tile = fmaxf(m1_tile, fmaxf(s_acc[n][2], s_acc[n][3]));
    }
    m0_tile = warp_reduce_max_4(m0_tile);
    m1_tile = warp_reduce_max_4(m1_tile);

    const float m0_new = fmaxf(m0, m0_tile);
    const float m1_new = fmaxf(m1, m1_tile);
    const float alpha0 = safe_exp2_sub(m0, m0_new);
    const float alpha1 = safe_exp2_sub(m1, m1_new);
    m0 = m0_new;
    m1 = m1_new;
    l0 *= alpha0;
    l1 *= alpha1;

    if (!__all_sync(0xFFFFFFFFU, alpha0 == 1.0F && alpha1 == 1.0F)) {
#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            o_acc[ob][0] *= alpha0;
            o_acc[ob][1] *= alpha0;
            o_acc[ob][2] *= alpha1;
            o_acc[ob][3] *= alpha1;
        }
    }

    float l0_tile = 0.0F;
    float l1_tile = 0.0F;
    uint32_t p_frag[L::kKHalves][4];
#pragma unroll
    for (int kh = 0; kh < L::kKHalves; ++kh) {
        const int n0 = kh * 2;
        const int n1 = n0 + 1;
        const float p00 = safe_exp2_sub(s_acc[n0][0], m0);
        const float p01 = safe_exp2_sub(s_acc[n0][1], m0);
        const float p10 = safe_exp2_sub(s_acc[n0][2], m1);
        const float p11 = safe_exp2_sub(s_acc[n0][3], m1);
        const float p02 = safe_exp2_sub(s_acc[n1][0], m0);
        const float p03 = safe_exp2_sub(s_acc[n1][1], m0);
        const float p12 = safe_exp2_sub(s_acc[n1][2], m1);
        const float p13 = safe_exp2_sub(s_acc[n1][3], m1);
        l0_tile += (p00 + p01) + (p02 + p03);
        l1_tile += (p10 + p11) + (p12 + p13);
        p_frag[kh][0] = pack_bf16x2_from_f32(p00, p01);
        p_frag[kh][1] = pack_bf16x2_from_f32(p10, p11);
        p_frag[kh][2] = pack_bf16x2_from_f32(p02, p03);
        p_frag[kh][3] = pack_bf16x2_from_f32(p12, p13);
    }
    l0 += warp_reduce_sum_4(l0_tile);
    l1 += warp_reduce_sum_4(l1_tile);

    const __nv_bfloat16* const s_v_cur = s_v_base + (cur * L::kKvElems);
#pragma unroll
    for (int kh = 0; kh < L::kKHalves; ++kh) {
        const int v_row = (kh * 16) + v_ld_row_off;
        if constexpr (kPipeLd) {
            uint32_t c0 = 0U;
            uint32_t c1 = 0U;
            uint32_t c2 = 0U;
            uint32_t c3 = 0U;
            ldmatrix_x4_trans(c0, c1, c2, c3, s_v_cur + (v_row * L::kStride) + v_ld_col_off);
#pragma unroll
            for (int db = 0; db < L::kWarpDBlocks; ++db) {
                uint32_t n0 = 0U;
                uint32_t n1 = 0U;
                uint32_t n2 = 0U;
                uint32_t n3 = 0U;
                if ((db + 1) < L::kWarpDBlocks) {
                    ldmatrix_x4_trans(n0, n1, n2, n3,
                                      s_v_cur + (v_row * L::kStride) + ((db + 1) * 16) +
                                          v_ld_col_off);
                }
                const int o0 = db * 2;
                const int o1 = o0 + 1;
                mma_m16n8k16_bf16(o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], c0,
                                  c1, o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3]);
                mma_m16n8k16_bf16(o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], c2,
                                  c3, o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3]);
                if ((db + 1) < L::kWarpDBlocks) {
                    c0 = n0;
                    c1 = n1;
                    c2 = n2;
                    c3 = n3;
                }
            }
        } else {
#pragma unroll
            for (int db = 0; db < L::kWarpDBlocks; ++db) {
                uint32_t v0 = 0U;
                uint32_t v1 = 0U;
                uint32_t v2 = 0U;
                uint32_t v3 = 0U;
                ldmatrix_x4_trans(v0, v1, v2, v3,
                                  s_v_cur + (v_row * L::kStride) + (db * 16) + v_ld_col_off);
                const int o0 = db * 2;
                const int o1 = o0 + 1;
                mma_m16n8k16_bf16(o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], v0,
                                  v1, o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3]);
                mma_m16n8k16_bf16(o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], v2,
                                  v3, o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3]);
            }
        }
    }

    if (has_next) {
        __syncthreads();
    }
}

struct NoKChunkStateIo {};

template <int kHeadDim> struct KChunkStateIo {
    float* state_o = nullptr;
    float* state_ml = nullptr;
    size_t cta_idx = 0U;
    bool load_prev = false;
    bool finalize_out = true;

    __device__ __forceinline__ void
    load(float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4], float& m0, float& m1,
         float& l0, float& l1, int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        const auto* const ml_ptr = reinterpret_cast<const float4*>(state_ml) +
                                   (cta_idx * static_cast<size_t>(L::kThreads));
        const float4 ml = ml_ptr[tid];
        m0 = ml.x;
        m1 = ml.y;
        l0 = ml.z;
        l1 = ml.w;

        const auto* const o_ptr = reinterpret_cast<const float4*>(state_o) +
                                  (cta_idx * static_cast<size_t>(L::kWarpOBlocks * L::kThreads));
#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            const float4 v = o_ptr[(static_cast<size_t>(ob) * L::kThreads) + tid];
            o_acc[ob][0] = v.x;
            o_acc[ob][1] = v.y;
            o_acc[ob][2] = v.z;
            o_acc[ob][3] = v.w;
        }
    }

    __device__ __forceinline__ void
    save(const float (&o_acc)[Fa2PrefillLayout<kHeadDim>::kWarpOBlocks][4], float m0, float m1,
         float l0, float l1, int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        auto* const ml_ptr =
            reinterpret_cast<float4*>(state_ml) + (cta_idx * static_cast<size_t>(L::kThreads));
        ml_ptr[tid] = make_float4(m0, m1, l0, l1);

        auto* const o_ptr = reinterpret_cast<float4*>(state_o) +
                            (cta_idx * static_cast<size_t>(L::kWarpOBlocks * L::kThreads));
#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            o_ptr[(static_cast<size_t>(ob) * L::kThreads) + tid] =
                make_float4(o_acc[ob][0], o_acc[ob][1], o_acc[ob][2], o_acc[ob][3]);
        }
    }
};

// Shared BF16 m16n8k16 FA2 prefill tile loop parameterized by:
// - kHeadDim:    head dimension (64, 80, 128, 256)
// - kMaxSpans:   1 for single contiguous KV span, 2 for analytical 2-span KV iteration
// - MaskPolicy:  CausalMask, SlidingWindowMask, SwaHybridSpanMask, or NoMask
// - KvLoader:    paged VA_KV loader or contiguous non-paged loader
// - Epilogue:    PlainStoreEpilogue, UnpadStoreEpilogue, or GatedSigmoidStoreEpilogue
// - StateIo:     NoKChunkStateIo (default) or KChunkStateIo<kHeadDim> for multi-launch K-chunking
template <int kHeadDim, int kMaxSpans, typename MaskPolicy, typename KvLoader, typename Epilogue,
          typename StateIo = NoKChunkStateIo>
__device__ __forceinline__ void
fa2_prefill_execute_tile(uint8_t* smem_raw, const __nv_bfloat16* q, size_t q_row_stride,
                         int q_tile_start, int q_row_end, int q_pos_base, int q_min, int q_max,
                         int q_head, int window_size, float attn_scale, int span0_beg,
                         int span0_end, int span1_beg, int span1_end, const KvLoader& kv_loader,
                         const Epilogue& epilogue, const MaskPolicy& mask = MaskPolicy{},
                         const StateIo& state_io = StateIo{}) noexcept {
    static_assert(kMaxSpans == 1 || kMaxSpans == 2);
    using L = Fa2PrefillLayout<kHeadDim>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int rg = (L::kDs == 1) ? warp_id : (warp_id / L::kDs);
    const int ds = (L::kDs == 1) ? 0 : (warp_id % L::kDs);
    const int group = lane >> 2;
    const int tid_in_group = lane & 3;
    const int d_warp_base = ds * L::kWarpDim;

    auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* const s_k_base = smem_bf16;
    __nv_bfloat16* const s_v_base = smem_bf16 + (2 * L::kKvElems);
    auto* const s_sx_f2 = reinterpret_cast<float2*>(smem_raw + L::kKvBytes);

    const bool has_span0 = (span0_beg < span0_end);
    const bool has_span1 = (kMaxSpans == 2) && (span1_beg < span1_end);

    if constexpr (!std::is_same_v<StateIo, NoKChunkStateIo>) {
        if (state_io.load_prev && !has_span0 && !has_span1 && !state_io.finalize_out) {
            return;
        }
    }

    float o_acc[L::kWarpOBlocks][4];
    float m0 = kAttnNegInf;
    float m1 = kAttnNegInf;
    float l0 = 0.0F;
    float l1 = 0.0F;

    if constexpr (!std::is_same_v<StateIo, NoKChunkStateIo>) {
        if (state_io.load_prev) {
            state_io.load(o_acc, m0, m1, l0, l1, tid);
        } else {
#pragma unroll
            for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
                o_acc[ob][0] = 0.0F;
                o_acc[ob][1] = 0.0F;
                o_acc[ob][2] = 0.0F;
                o_acc[ob][3] = 0.0F;
            }
        }
    } else {
#pragma unroll
        for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
            o_acc[ob][0] = 0.0F;
            o_acc[ob][1] = 0.0F;
            o_acc[ob][2] = 0.0F;
            o_acc[ob][3] = 0.0F;
        }
    }

    if (has_span0 || has_span1) {
        load_q_tile_cp_async<kHeadDim>(smem_bf16, q, q_tile_start, q_row_end, q_row_stride, q_head,
                                       tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        uint32_t q_frag[L::kWarpDBlocks][4];
        {
            const int q_ld_row = (rg * 16) + (lane & 15);
            const int q_ld_col = d_warp_base + ((lane >> 4) * 8);
#pragma unroll
            for (int db = 0; db < L::kWarpDBlocks; ++db) {
                ldmatrix_x4(q_frag[db][0], q_frag[db][1], q_frag[db][2], q_frag[db][3],
                            smem_bf16 + (q_ld_row * L::kStride) + (db * 16) + q_ld_col);
            }
        }
        __syncthreads();

        const int q_pos0 = q_pos_base + (rg * 16) + group;
        const int q_pos1 = q_pos0 + 8;
        const float scale_log2 = attn_scale * kAttnLog2E;

        const int k_ld_row_off = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_col_off = d_warp_base + (((lane >> 3) & 1) * 8);
        const int v_ld_row_off = lane & 15;
        const int v_ld_col_off = d_warp_base + ((lane >> 4) * 8);

#pragma unroll 1
        for (int span = 0; span < kMaxSpans; ++span) {
            const int s_beg = (span == 0) ? span0_beg : span1_beg;
            const int s_end = (span == 0) ? span0_end : span1_end;
            if (s_beg >= s_end) {
                continue;
            }
            if (span > 0 && has_span0) {
                __syncthreads();
            }

            kv_loader.load_kv_pair_cp_async(s_k_base, s_v_base, s_beg, s_end, tid);
            cp_async_commit();

            for (int tile_k_start = s_beg, cur = 0; tile_k_start < s_end;
                 tile_k_start += kPrefillBc, cur ^= 1) {
                const int nxt = cur ^ 1;
                const int next_k_start = tile_k_start + kPrefillBc;
                const bool has_next = (next_k_start < s_end);
                fa2_prefill_step_kv_tile<kHeadDim, MaskPolicy>(
                    s_k_base, s_v_base, s_sx_f2, q_frag, o_acc, m0, m1, l0, l1, tile_k_start, s_end,
                    next_k_start, s_end, cur, nxt, has_next, q_pos0, q_pos1, q_min, q_max,
                    window_size, scale_log2, k_ld_row_off, k_ld_col_off, v_ld_row_off, v_ld_col_off,
                    rg, ds, lane, tid_in_group, tid, kv_loader, mask);
            }
        }
    }

    if constexpr (!std::is_same_v<StateIo, NoKChunkStateIo>) {
        if (!state_io.finalize_out) {
            state_io.save(o_acc, m0, m1, l0, l1, tid);
            return;
        }
    }

    __syncthreads();
    const float inv_l0 = safe_inv_l(l0);
    const float inv_l1 = safe_inv_l(l1);
    epilogue.store(smem_raw, o_acc, inv_l0, inv_l1, q_tile_start, q_row_end, q_head, rg, group,
                   tid_in_group, d_warp_base, tid);
}

} // namespace warp::attn
