#include "attn_internal.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "attn_split_d_primitives.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace warp::attn {
namespace {

inline constexpr int kNonPagedSplitDRg = 4;
inline constexpr int kNonPagedSplitDBr = kNonPagedSplitDRg * 16;
inline constexpr int kNonPagedSplitDThreads = kNonPagedSplitDRg * kSplitDDs * 32;

struct SplitDNoMask {
    static __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                    int window_size) noexcept {
        (void)q_pos;
        (void)k_pos;
        (void)window_size;
        return true;
    }

    static __device__ __forceinline__ bool is_tile_fully_unmasked(int q_min, int q_max,
                                                                  int k_tile_start, int k_tile_end,
                                                                  int window_size) noexcept {
        (void)q_min;
        (void)q_max;
        (void)k_tile_start;
        (void)k_tile_end;
        (void)window_size;
        return true;
    }
};

struct SplitDBidirWindowMask {
    static __device__ __forceinline__ bool is_valid(int q_pos, int k_pos,
                                                    int window_size) noexcept {
        const int diff = q_pos - k_pos;
        return (diff >= -window_size) && (diff <= window_size);
    }

    static __device__ __forceinline__ bool is_tile_fully_unmasked(int q_min, int q_max,
                                                                  int k_tile_start, int k_tile_end,
                                                                  int window_size) noexcept {
        const auto w = static_cast<int64_t>(window_size);
        return (static_cast<int64_t>(k_tile_start) >= (static_cast<int64_t>(q_max) - w)) &&
               ((static_cast<int64_t>(k_tile_end) - 1LL) <= (static_cast<int64_t>(q_min) + w));
    }
};

struct ContiguousSplitDKvLoader {
    const __nv_bfloat16* k_base = nullptr;
    const __nv_bfloat16* v_base = nullptr;
    size_t k_row_stride = 0U;
    size_t v_row_stride = 0U;
    size_t kv_head_off = 0U;

    __device__ __forceinline__ void prefetch_kv_tile(__nv_bfloat16* v_dst, __nv_bfloat16* k_dst,
                                                     int k_tile_start, int k_end,
                                                     int tid) const noexcept {
        constexpr int kVecsPerRow = kSplitDHeadDim / 8;
        constexpr int kRowStep = kNonPagedSplitDThreads / kVecsPerRow;
        static_assert((kNonPagedSplitDThreads % kVecsPerRow) == 0);
        static_assert((kSplitDBc % kRowStep) == 0);

        const int vec = tid & (kVecsPerRow - 1);
        const int row_base = tid >> 6;
        const int d_off = vec * 8;
        const size_t col_off = kv_head_off + static_cast<size_t>(d_off);

        if ((k_tile_start + kSplitDBc) <= k_end) {
#pragma unroll
            for (int c = row_base; c < kSplitDBc; c += kRowStep) {
                const auto k_pos = static_cast<size_t>(k_tile_start + c);
                const int dst_off = (c * kSplitDLd) + d_off;
                cp_async_cg_16(v_dst + dst_off, v_base + (k_pos * v_row_stride) + col_off);
                cp_async_cg_16(k_dst + dst_off, k_base + (k_pos * k_row_stride) + col_off);
            }
        } else {
#pragma unroll
            for (int c = row_base; c < kSplitDBc; c += kRowStep) {
                const int k_pos = k_tile_start + c;
                const int dst_off = (c * kSplitDLd) + d_off;
                if (k_pos < k_end) {
                    cp_async_cg_16(v_dst + dst_off,
                                   v_base + (static_cast<size_t>(k_pos) * v_row_stride) + col_off,
                                   16);
                    cp_async_cg_16(k_dst + dst_off,
                                   k_base + (static_cast<size_t>(k_pos) * k_row_stride) + col_off,
                                   16);
                } else {
                    cp_async_cg_16(v_dst + dst_off, v_base, 0);
                    cp_async_cg_16(k_dst + dst_off, k_base, 0);
                }
            }
        }
        cp_async_commit();
    }
};

// Non-paged cooperative Split-D HD=512 bidirectional varlen attention (k_eq_v = false,
// 82,944 B dynamic SMEM < 99.00 KiB, 0 B spills, PDL-safe plain pointers).
template <typename MaskPolicy>
__global__ void __launch_bounds__(kNonPagedSplitDThreads, 1)
    fa2_nonpaged_split_d_hd512_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                      const __nv_bfloat16* v, __nv_bfloat16* out,
                                      size_t q_row_stride, size_t k_row_stride, size_t v_row_stride,
                                      size_t out_row_stride, int total_q, int total_k,
                                      int group_size, float attn_scale, int window_size,
                                      const AttnNonPagedQTileDesc* d_tiles) {
    using Layout = SplitDSmemLayout<kNonPagedSplitDRg, false, false, 2>;

    warp::kernels::pdl_wait();

    const AttnNonPagedQTileDesc desc = d_tiles[blockIdx.x];
    if (desc.q_row_start < 0 || desc.q_row_count <= 0 || desc.q_row_start >= total_q) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    extern __shared__ uint4 smem_raw[];
    auto* smem = reinterpret_cast<uint8_t*>(smem_raw);

    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / group_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp_id >> 2;
    const int ds = warp_id & 3;
    const int group = lane >> 2;
    const int sub = lane & 3;

    const int q_tile_start = desc.q_row_start;
    const int rem_q = total_q - q_tile_start;
    const int capped_q =
        (desc.q_row_count < kNonPagedSplitDBr) ? desc.q_row_count : kNonPagedSplitDBr;
    const int q_row_end = q_tile_start + ((capped_q < rem_q) ? capped_q : rem_q);
    const int q_min = q_tile_start;
    const int q_max = q_row_end - 1;

    int k_start = (desc.span0_k_beg > 0) ? desc.span0_k_beg : 0;
    int k_end = (desc.span0_k_end < total_k) ? desc.span0_k_end : total_k;
    if constexpr (std::is_same_v<MaskPolicy, SplitDBidirWindowMask>) {
        if (k_start < k_end) {
            const auto w64 = static_cast<int64_t>(window_size);
            const int64_t win_beg = static_cast<int64_t>(q_min) - w64;
            const int64_t win_end = static_cast<int64_t>(q_max) + w64 + 1LL;
            if (win_beg > static_cast<int64_t>(k_start)) {
                k_start =
                    (win_beg < static_cast<int64_t>(k_end)) ? static_cast<int>(win_beg) : k_end;
            }
            if (win_end < static_cast<int64_t>(k_end)) {
                k_end =
                    (win_end > static_cast<int64_t>(k_start)) ? static_cast<int>(win_end) : k_start;
            }
        }
    } else {
        (void)window_size;
    }

    const int num_tiles = (k_end > k_start) ? ((k_end - k_start + kSplitDBc - 1) / kSplitDBc) : 0;

    float o_acc[kSplitDOTiles][4];
#pragma unroll
    for (int t = 0; t < kSplitDOTiles; ++t) {
        o_acc[t][0] = 0.0F;
        o_acc[t][1] = 0.0F;
        o_acc[t][2] = 0.0F;
        o_acc[t][3] = 0.0F;
    }
    float m0 = kAttnNegInf;
    float m1 = kAttnNegInf;
    float l0 = 0.0F;
    float l1 = 0.0F;

    if (num_tiles > 0) {
        __nv_bfloat16* const qt = Layout::qt_base(smem);
        constexpr int kVecsPerRow = kSplitDHeadDim / 8;
        constexpr int kQRowStep = kNonPagedSplitDThreads / kVecsPerRow;
        const int vec = tid & (kVecsPerRow - 1);
        const int row_base = tid >> 6;
        const int d_off = vec * 8;
        const size_t q_head_off = static_cast<size_t>(q_head) * static_cast<size_t>(kSplitDHeadDim);

#pragma unroll
        for (int r = row_base; r < kNonPagedSplitDBr; r += kQRowStep) {
            const int q_row = q_tile_start + r;
            const bool valid = (q_row < q_row_end);
            const void* src =
                valid ? static_cast<const void*>(q + (static_cast<size_t>(q_row) * q_row_stride) +
                                                 q_head_off + static_cast<size_t>(d_off))
                      : static_cast<const void*>(q);
            cp_async_cg_16(qt + (r * kSplitDLd) + d_off, src, valid ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        uint32_t q_reg[kSplitDQChunks][4];
        split_d_load_q_regs(qt, rg, ds, lane, q_reg);
        __syncthreads();

        const ContiguousSplitDKvLoader kv_loader{
            .k_base = k,
            .v_base = v,
            .k_row_stride = k_row_stride,
            .v_row_stride = v_row_stride,
            .kv_head_off = static_cast<size_t>(kv_head) * static_cast<size_t>(kSplitDHeadDim),
        };

        kv_loader.prefetch_kv_tile(Layout::vt_stage(smem, 0), Layout::kt_stage(smem, 0), k_start,
                                   k_end, tid);

        const int q_pos0 = q_tile_start + (rg * 16) + group;
        const int q_pos1 = q_pos0 + 8;
        const float scale_log2 = attn_scale * kAttnLog2E;
        float2* const s_sx_rg = Layout::sx_rg(smem, rg);

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k_tile_start = k_start + (tile * kSplitDBc);
            const int k_tile_end = k_tile_start + kSplitDBc;
            const bool has_next = (tile + 1) < num_tiles;
            const int cur = tile & 1;
            const int nxt = cur ^ 1;

            if (has_next) {
                kv_loader.prefetch_kv_tile(Layout::vt_stage(smem, nxt), Layout::kt_stage(smem, nxt),
                                           k_tile_start + kSplitDBc, k_end, tid);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const __nv_bfloat16* const v_cur = Layout::vt_stage(smem, cur);
            const __nv_bfloat16* const k_cur = Layout::kt_stage(smem, cur);

            float s[8];
            split_d_qk_reduce<false, false>(s_sx_rg, k_cur, v_cur, q_reg, rg, ds, lane, s);

            const bool unmasked = (k_tile_end <= k_end) &&
                                  MaskPolicy::is_tile_fully_unmasked(q_min, q_max, k_tile_start,
                                                                     k_tile_end, window_size);
            if (unmasked) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[i] *= scale_log2;
                }
            } else {
                const int k0 = k_tile_start + (2 * sub);
                const int k1 = k0 + 1;
                const int k2 = k0 + 8;
                const int k3 = k0 + 9;

                s[0] = (k0 < k_end && MaskPolicy::is_valid(q_pos0, k0, window_size))
                           ? (s[0] * scale_log2)
                           : kAttnNegInf;
                s[1] = (k1 < k_end && MaskPolicy::is_valid(q_pos0, k1, window_size))
                           ? (s[1] * scale_log2)
                           : kAttnNegInf;
                s[2] = (k0 < k_end && MaskPolicy::is_valid(q_pos1, k0, window_size))
                           ? (s[2] * scale_log2)
                           : kAttnNegInf;
                s[3] = (k1 < k_end && MaskPolicy::is_valid(q_pos1, k1, window_size))
                           ? (s[3] * scale_log2)
                           : kAttnNegInf;
                s[4] = (k2 < k_end && MaskPolicy::is_valid(q_pos0, k2, window_size))
                           ? (s[4] * scale_log2)
                           : kAttnNegInf;
                s[5] = (k3 < k_end && MaskPolicy::is_valid(q_pos0, k3, window_size))
                           ? (s[5] * scale_log2)
                           : kAttnNegInf;
                s[6] = (k2 < k_end && MaskPolicy::is_valid(q_pos1, k2, window_size))
                           ? (s[6] * scale_log2)
                           : kAttnNegInf;
                s[7] = (k3 < k_end && MaskPolicy::is_valid(q_pos1, k3, window_size))
                           ? (s[7] * scale_log2)
                           : kAttnNegInf;
            }

            split_d_softmax_and_pv<false>(v_cur, ds, lane, s, m0, m1, l0, l1, o_acc);

            if (has_next) {
                __syncthreads();
            }
        }
    }

    // Coalesced BF16 SMEM epilogue reusing dynamic SMEM for 16 B uint4 stores.
    __syncthreads();
    const float inv_l0 = safe_inv_l(l0);
    const float inv_l1 = safe_inv_l(l1);
    __nv_bfloat16* const s_out = Layout::qt_base(smem);
    auto* const s_out_u32 = reinterpret_cast<uint32_t*>(s_out);
    constexpr int kStrideU32 = kSplitDLd / 2;
    const int s_row0 = (rg * 16) + group;
    const int s_row1 = s_row0 + 8;
    const int col_base_u32 = (ds * (kSplitDSliceDim / 2)) + sub;

#pragma unroll
    for (int t = 0; t < kSplitDOTiles; ++t) {
        s_out_u32[(s_row0 * kStrideU32) + col_base_u32 + (t * 4)] =
            pack_bf16x2_from_f32(o_acc[t][0] * inv_l0, o_acc[t][1] * inv_l0);
        s_out_u32[(s_row1 * kStrideU32) + col_base_u32 + (t * 4)] =
            pack_bf16x2_from_f32(o_acc[t][2] * inv_l1, o_acc[t][3] * inv_l1);
    }
    __syncthreads();

    constexpr int kVecsPerRow = kSplitDHeadDim / 8;
    constexpr int kOutRowStep = kNonPagedSplitDThreads / kVecsPerRow;
    const int vec = tid & (kVecsPerRow - 1);
    const int row_base = tid >> 6;
    const int d_off = vec * 8;
    const size_t head_off = static_cast<size_t>(q_head) * static_cast<size_t>(kSplitDHeadDim);

#pragma unroll
    for (int r = row_base; r < kNonPagedSplitDBr; r += kOutRowStep) {
        const int q_row = q_tile_start + r;
        if (q_row < q_row_end) {
            const auto val = *reinterpret_cast<const uint4*>(s_out + (r * kSplitDLd) + d_off);
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * out_row_stride) +
                                      head_off + static_cast<size_t>(d_off)) = val;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

namespace detail {

warp_status_t prepare_nonpaged_split_d_hd512_kernels() noexcept {
    constexpr size_t kSmemBytes = SplitDSmemLayout<kNonPagedSplitDRg, false, false, 2>::kTotalBytes;
    if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
            fa2_nonpaged_split_d_hd512_kernel<SplitDNoMask>, kSmemBytes);
        st != WARP_OK) {
        return st;
    }
    return warp::kernels::prepare_dynamic_smem(
        fa2_nonpaged_split_d_hd512_kernel<SplitDBidirWindowMask>, kSmemBytes);
}

warp_status_t launch_nonpaged_split_d_hd512(const AttnNonPagedParams& params, size_t q_stride,
                                            size_t k_stride, size_t v_stride, size_t out_stride,
                                            int32_t window_size, cudaStream_t stream) noexcept {
    constexpr size_t kSmemBytes = SplitDSmemLayout<kNonPagedSplitDRg, false, false, 2>::kTotalBytes;
    const dim3 grid(static_cast<uint32_t>(params.num_q_tiles),
                    static_cast<uint32_t>(params.cfg.n_head));
    const dim3 block(static_cast<uint32_t>(kNonPagedSplitDThreads));
    const int group_size = params.cfg.n_head / params.cfg.n_kv;
    const AttnNonPagedQTileDesc* const tiles_ptr =
        params.d_tiles + static_cast<size_t>(params.tile_offset);

    if (window_size > 0) {
        return warp::kernels::launch_pdl(fa2_nonpaged_split_d_hd512_kernel<SplitDBidirWindowMask>,
                                         grid, block, kSmemBytes, stream, params.q, params.k,
                                         params.v, params.out, q_stride, k_stride, v_stride,
                                         out_stride, params.total_q, params.total_k, group_size,
                                         params.cfg.attn_scale, window_size, tiles_ptr);
    }
    return warp::kernels::launch_pdl(
        fa2_nonpaged_split_d_hd512_kernel<SplitDNoMask>, grid, block, kSmemBytes, stream, params.q,
        params.k, params.v, params.out, q_stride, k_stride, v_stride, out_stride, params.total_q,
        params.total_k, group_size, params.cfg.attn_scale, 0, tiles_ptr);
}

} // namespace detail
} // namespace warp::attn
