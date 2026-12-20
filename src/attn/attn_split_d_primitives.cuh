#pragma once

#include "attn_internal.cuh"
#include "attn_kv_access.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::attn {

inline constexpr int kSplitDHeadDim = kAttnSplitDHeadDim;
inline constexpr int kSplitDDs = kAttnSplitDWarps;
inline constexpr int kSplitDSliceDim = kSplitDHeadDim / kSplitDDs;
inline constexpr int kSplitDBc = kAttnSplitDBc;
inline constexpr int kSplitDLd = smem_padded_stride_bf16(kSplitDHeadDim);
inline constexpr int kSplitDTileElems = kSplitDBc * kSplitDLd;
inline constexpr int kSplitDKrotMaxPairs = 64;
inline constexpr int kSplitDKrotDim = kSplitDKrotMaxPairs * 2;
inline constexpr int kSplitDKrotLd = smem_padded_stride_bf16(kSplitDKrotDim);
inline constexpr int kSplitDKrotElems = kSplitDBc * kSplitDKrotLd;
inline constexpr int kSplitDQChunks = kSplitDSliceDim / 16;
inline constexpr int kSplitDOTiles = kSplitDSliceDim / 8;
inline constexpr int kSplitDMaxGridY = 65535;
inline constexpr size_t kSplitDStaticSmemReserve = 1024U;

static_assert(kSplitDHeadDim == 512);
static_assert(kSplitDDs == 4);
static_assert(kSplitDSliceDim == 128);
static_assert(kSplitDBc == 16);
static_assert(kSplitDLd == 520);
static_assert(kSplitDKrotLd == 136);
static_assert(kSplitDQChunks == 8);
static_assert(kSplitDOTiles == 16);

// Dynamic SMEM layout for Split-D HD=512 kernels:
//   - kFoldQ == true (k_eq_v == true && rotary_pairs <= 64):
//     unrotated channels [64..255] U [320..511] fold k_norm_w into Q once at CTA entry;
//     only the 128 rotated dims [0..63] U [256..319] materialize into compact K_rot (4.25 KiB).
//   - kFoldQ == false && kEqV == true (fallback when rotary_pairs > 64):
//     full 512-dim K tile derived into 1-stage Kt (16.25 KiB).
//   - kEqV == false: 2-stage Vt + 2-stage Kt.
template <int kRg, bool kEqV, bool kFoldQ, int kVStages> struct SplitDSmemLayout {
    static_assert(!kFoldQ || kEqV);
    static_assert(kVStages >= 1 && kVStages <= 3);

    static constexpr int kBr = kRg * 16;
    static constexpr int kThreads = kRg * kSplitDDs * 32;
    static constexpr int kKStages = kEqV ? 1 : 2;

    static constexpr size_t kVtBytes = static_cast<size_t>(kVStages) *
                                       static_cast<size_t>(kSplitDTileElems) *
                                       sizeof(__nv_bfloat16);
    static constexpr size_t kKtOffset = kVtBytes;
    static constexpr size_t kKtBytes =
        kFoldQ ? (static_cast<size_t>(kSplitDKrotElems) * sizeof(__nv_bfloat16))
               : (static_cast<size_t>(kKStages) * static_cast<size_t>(kSplitDTileElems) *
                  sizeof(__nv_bfloat16));
    static constexpr size_t kSxOffset = kKtOffset + kKtBytes;
    // Bank-conflict-free lane-strided float2 layout: [rg][ds=4][4 float2][32 lanes] = 4096 B/RG.
    static constexpr size_t kSxF2PerRg = static_cast<size_t>(kSplitDDs) * 4U * 32U;
    static constexpr size_t kSxBytes = static_cast<size_t>(kRg) * kSxF2PerRg * sizeof(float2);
    static constexpr size_t kKnBytes =
        kFoldQ ? (static_cast<size_t>(kSplitDKrotDim) * sizeof(__nv_bfloat16)) : 0U;
    static constexpr size_t kQInitBytes =
        static_cast<size_t>(kBr) * static_cast<size_t>(kSplitDLd) * sizeof(__nv_bfloat16);
    static constexpr size_t kRawBytes = kSxOffset + kSxBytes + kKnBytes;
    static constexpr size_t kMinQBytes = kQInitBytes + kKnBytes;
    static constexpr size_t kTotalBytes = (kRawBytes > kMinQBytes) ? kRawBytes : kMinQBytes;
    // Placed at the tail of dynamic SMEM so Q staging [0, kQInitBytes) never clobbers s_kn_rot.
    static constexpr size_t kKnOffset = kTotalBytes - kKnBytes;

    static_assert((kTotalBytes + kSplitDStaticSmemReserve) <= kAttnSplitDMaxSmemBytes);
    static_assert(kTotalBytes <= warp::kernels::kMaxDynamicSmemBytes);
    static_assert((kKtOffset % 16U) == 0U);
    static_assert((kSxOffset % 16U) == 0U);
    static_assert((kKnOffset % 16U) == 0U);

    static __device__ __forceinline__ __nv_bfloat16* qt_base(uint8_t* smem) noexcept {
        return reinterpret_cast<__nv_bfloat16*>(smem);
    }

    static __device__ __forceinline__ __nv_bfloat16* vt_stage(uint8_t* smem, int stage) noexcept {
        return reinterpret_cast<__nv_bfloat16*>(smem) +
               (static_cast<size_t>(stage) * static_cast<size_t>(kSplitDTileElems));
    }

    static __device__ __forceinline__ __nv_bfloat16* kt_stage(uint8_t* smem, int stage) noexcept {
        auto* base = reinterpret_cast<__nv_bfloat16*>(smem + kKtOffset);
        if constexpr (kEqV) {
            (void)stage;
            return base;
        }
        return base + (static_cast<size_t>(stage) * static_cast<size_t>(kSplitDTileElems));
    }

    static __device__ __forceinline__ float2* sx_rg(uint8_t* smem, int rg) noexcept {
        return reinterpret_cast<float2*>(smem + kSxOffset) + (static_cast<size_t>(rg) * kSxF2PerRg);
    }

    static __device__ __forceinline__ __nv_bfloat16* kn_rot(uint8_t* smem) noexcept {
        return reinterpret_cast<__nv_bfloat16*>(smem + kKnOffset);
    }
};

// Compile-time SMEM budget verification across all Split-D HD=512 production configurations.
static_assert(SplitDSmemLayout<4, true, true, 3>::kTotalBytes == 70912U);
static_assert(SplitDSmemLayout<4, true, false, 2>::kTotalBytes == 66560U);
static_assert(SplitDSmemLayout<4, false, false, 2>::kTotalBytes == 82944U);
static_assert(SplitDSmemLayout<1, true, true, 1>::kTotalBytes == 25344U);
static_assert(SplitDSmemLayout<1, true, false, 2>::kTotalBytes == 54016U);
static_assert(SplitDSmemLayout<1, false, false, 2>::kTotalBytes == 70656U);

__device__ __forceinline__ void split_d_load_q_regs(const __nv_bfloat16* qt, int rg, int ds,
                                                    int lane,
                                                    uint32_t q_reg[kSplitDQChunks][4]) noexcept {
    const int q_row = (rg * 16) + (lane & 15);
    const int q_col = (ds * kSplitDSliceDim) + ((lane >> 4) * 8);
    const __nv_bfloat16* row_ptr = qt + (q_row * kSplitDLd) + q_col;
#pragma unroll
    for (int k = 0; k < kSplitDQChunks; ++k) {
        ldmatrix_x4(q_reg[k][0], q_reg[k][1], q_reg[k][2], q_reg[k][3], row_ptr + (k * 16));
    }
}

// Fold unrotated k_norm_w channels [64..255] U [320..511] into Q in SMEM once at CTA entry,
// and cache rotated k_norm_w[0..63] U [256..319] into s_kn_rot[0..127] (256 B).
template <int kThreads, int kBr>
__device__ __forceinline__ void
split_d_fold_unrotated_knorm_into_q(__nv_bfloat16* qt, __nv_bfloat16* s_kn_rot,
                                    const __nv_bfloat16* k_norm_w, int tid) noexcept {
    constexpr int kVecsPerRow = kSplitDHeadDim / 8;
    constexpr int kRowStep = kThreads / kVecsPerRow;
    static_assert((kThreads % kVecsPerRow) == 0);

    const int vec = tid & (kVecsPerRow - 1);
    const int row_base = tid >> 6;
    const int d_off = vec * 8;

    if (tid < kSplitDKrotMaxPairs) {
        s_kn_rot[tid] = k_norm_w[tid];
        s_kn_rot[kSplitDKrotMaxPairs + tid] = k_norm_w[(kSplitDHeadDim / 2) + tid];
    }

    // vec in [0..7] -> [0..63] (rotated); vec in [32..39] -> [256..319] (rotated).
    if ((vec & 31) >= (kSplitDKrotMaxPairs / 8)) {
        float w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = __bfloat162float(k_norm_w[d_off + i]);
        }
#pragma unroll
        for (int r = row_base; r < kBr; r += kRowStep) {
            auto* row_u32 = reinterpret_cast<uint32_t*>(qt + (r * kSplitDLd) + d_off);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 qv = unpack_bf16x2_to_f32(row_u32[p]);
                row_u32[p] = pack_bf16x2_from_f32(qv.x * w[2 * p], qv.y * w[(2 * p) + 1]);
            }
        }
    }
}

// Cold non-unrolled KV prefetch fallback (tail tiles, ring wrap, or non-pow2 block_tokens).
// Must stay __forceinline__ (never __noinline__, which allocates a CUDA ABI stack frame) with
// `#pragma unroll 1` so div/mod code stays compact and zero-spill.
template <int kThreads, bool kEqV>
__device__ __forceinline__ void
split_d_prefetch_kv_tile_slow(__nv_bfloat16* v_dst, __nv_bfloat16* k_dst, const KvDeviceView& kv,
                              int seq_id, int kv_head, int k_tile_start, int k_end,
                              int tid) noexcept {
    constexpr int kVecsPerRow = kSplitDHeadDim / 8;
    constexpr int kRowStep = kThreads / kVecsPerRow;
    const int vec = tid & (kVecsPerRow - 1);
    const int row_base = tid >> 6;
    const int d_off = vec * 8;

#pragma unroll 1
    for (int c = row_base; c < kSplitDBc; c += kRowStep) {
        const int32_t key_pos = k_tile_start + c;
        uint32_t k_blk = kv.guard_block_id;
        uint32_t v_blk = kv.guard_block_id;
        int tok_in_blk = 0;
        const bool in_range = (key_pos >= 0) && (key_pos < k_end);
        if (in_range) {
            kv_block_ids_for_pos(kv, seq_id, key_pos, k_blk, v_blk, tok_in_blk);
        }

        const bool v_valid = in_range && (v_blk < kv.guard_block_id);
        const void* v_src =
            v_valid
                ? static_cast<const void*>(kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + d_off)
                : static_cast<const void*>(kv.base_va);
        cp_async_cg_16(v_dst + (c * kSplitDLd) + d_off, v_src, v_valid ? 16 : 0);

        if constexpr (!kEqV) {
            const bool k_valid = in_range && (k_blk < kv.guard_block_id);
            const void* k_src = k_valid ? static_cast<const void*>(
                                              kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + d_off)
                                        : static_cast<const void*>(kv.base_va);
            cp_async_cg_16(k_dst + (c * kSplitDLd) + d_off, k_src, k_valid ? 16 : 0);
        }
    }
    cp_async_commit();
}

// Fast-path single-block and 2-block-straddle KV tile prefetch (zero div/mod on power-of-2 blocks).
template <int kThreads, bool kEqV>
__device__ __forceinline__ void
split_d_prefetch_kv_tile(__nv_bfloat16* v_dst, __nv_bfloat16* k_dst, const KvDeviceView& kv,
                         int seq_id, int kv_head, int k_tile_start, int k_end, int tid) noexcept {
    constexpr int kVecsPerRow = kSplitDHeadDim / 8;
    constexpr int kRowStep = kThreads / kVecsPerRow;
    static_assert((kThreads % kVecsPerRow) == 0);

    const int vec = tid & (kVecsPerRow - 1);
    const int row_base = tid >> 6;
    const int d_off = vec * 8;

    if (k_tile_start >= 0 && (k_tile_start + kSplitDBc) <= k_end && seq_id >= 0 &&
        kv.ring_capacity_tokens == 0 && kv.block_tokens_shift >= 0) {
        const int blk0 = k_tile_start >> kv.block_tokens_shift;
        const int tok0 = k_tile_start & kv.block_tokens_mask;
        const size_t seq_off =
            static_cast<size_t>(seq_id) * static_cast<size_t>(kv.max_logical_blocks_per_seq);
        const size_t stride = kv.tok_stride_elems;

        if ((tok0 + kSplitDBc) <= kv.block_tokens && blk0 < kv.max_logical_blocks_per_seq) {
            const size_t e0 = seq_off + static_cast<size_t>(blk0);
            const uint32_t raw_v = (kv.kv_layout == KvStorageLayout::SplitKV)
                                       ? kv.d_block_tables[(e0 * 2U) + 1U]
                                       : kv.d_block_tables[e0];
            if constexpr (kEqV) {
                if (raw_v < kv.guard_block_id) {
                    const __nv_bfloat16* const v_base =
                        kv_v_head_ptr(kv, raw_v, tok0, kv_head) + d_off;
#pragma unroll
                    for (int c = row_base; c < kSplitDBc; c += kRowStep) {
                        cp_async_cg_16(v_dst + (c * kSplitDLd) + d_off,
                                       v_base + (static_cast<size_t>(c) * stride));
                    }
                    cp_async_commit();
                    return;
                }
            } else {
                const uint32_t raw_k =
                    (kv.kv_layout == KvStorageLayout::SplitKV) ? kv.d_block_tables[e0 * 2U] : raw_v;
                if (raw_v < kv.guard_block_id && raw_k < kv.guard_block_id) {
                    const __nv_bfloat16* const v_base =
                        kv_v_head_ptr(kv, raw_v, tok0, kv_head) + d_off;
                    const __nv_bfloat16* const k_base =
                        kv_k_head_ptr(kv, raw_k, tok0, kv_head) + d_off;
#pragma unroll
                    for (int c = row_base; c < kSplitDBc; c += kRowStep) {
                        const size_t row_off = static_cast<size_t>(c) * stride;
                        cp_async_cg_16(v_dst + (c * kSplitDLd) + d_off, v_base + row_off);
                        cp_async_cg_16(k_dst + (c * kSplitDLd) + d_off, k_base + row_off);
                    }
                    cp_async_commit();
                    return;
                }
            }
        } else if constexpr (kEqV) {
            if (kv.block_tokens >= kSplitDBc && (blk0 + 1) < kv.max_logical_blocks_per_seq) {
                const size_t e0 = seq_off + static_cast<size_t>(blk0);
                const size_t e1 = e0 + 1U;
                const uint32_t r0 = (kv.kv_layout == KvStorageLayout::SplitKV)
                                        ? kv.d_block_tables[(e0 * 2U) + 1U]
                                        : kv.d_block_tables[e0];
                const uint32_t r1 = (kv.kv_layout == KvStorageLayout::SplitKV)
                                        ? kv.d_block_tables[(e1 * 2U) + 1U]
                                        : kv.d_block_tables[e1];
                if (r0 < kv.guard_block_id && r1 < kv.guard_block_id) {
                    const int first_cnt = kv.block_tokens - tok0;
                    const __nv_bfloat16* const p0 = kv_v_head_ptr(kv, r0, tok0, kv_head) + d_off;
                    const __nv_bfloat16* const p1 = kv_v_head_ptr(kv, r1, 0, kv_head) + d_off;
#pragma unroll
                    for (int c = row_base; c < kSplitDBc; c += kRowStep) {
                        const __nv_bfloat16* const src =
                            (c < first_cnt) ? (p0 + (static_cast<size_t>(c) * stride))
                                            : (p1 + (static_cast<size_t>(c - first_cnt) * stride));
                        cp_async_cg_16(v_dst + (c * kSplitDLd) + d_off, src);
                    }
                    cp_async_commit();
                    return;
                }
            }
        }
    }

    split_d_prefetch_kv_tile_slow<kThreads, kEqV>(v_dst, k_dst, kv, seq_id, kv_head, k_tile_start,
                                                  k_end, tid);
}

// Blackwell 256-bit synchronous LDG.E.256 + L2::evict_first V-tile loader (1 warp = 1 full
// 1024 B HD=512 row). Falls back to 128-bit L2::cache_hint if kv.base_va is only 16 B aligned.
__device__ __forceinline__ void split_d_ldg_v_32b_ev1(void* smem_dst,
                                                      const void* gmem_src) noexcept {
#if defined(__CUDA_ARCH__)
    uint64_t a = 0ULL;
    uint64_t b = 0ULL;
    uint64_t c = 0ULL;
    uint64_t d = 0ULL;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v4.b64 {%0, %1, %2, %3}, [%4];\n"
                 : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
                 : "l"(gmem_src)
                 : "memory");
    auto* const dst = reinterpret_cast<uint64_t*>(smem_dst);
    dst[0] = a;
    dst[1] = b;
    dst[2] = c;
    dst[3] = d;
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

__device__ __forceinline__ void split_d_ldg_v_16b_ev1(void* smem_dst, const void* gmem_src,
                                                      uint64_t evict_policy) noexcept {
#if defined(__CUDA_ARCH__)
    uint4 v{};
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(gmem_src), "l"(evict_policy)
                 : "memory");
    *reinterpret_cast<uint4*>(smem_dst) = v;
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)evict_policy;
#endif
}

__device__ __forceinline__ void split_d_load_v_tile_ldg256_ev1(__nv_bfloat16* v_dst,
                                                               const KvDeviceView& kv, int seq_id,
                                                               int kv_head, int k_tile_start,
                                                               int k_end, int tid) noexcept {
    constexpr int kWarps = 4;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(kv.base_va) & 31U) == 0U);
    if (aligned_32) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int d_off = lane * 16;

        if (k_tile_start >= 0 && (k_tile_start + kSplitDBc) <= k_end && seq_id >= 0 &&
            kv.ring_capacity_tokens == 0 && kv.block_tokens_shift >= 0) {
            const int blk0 = k_tile_start >> kv.block_tokens_shift;
            const int tok0 = k_tile_start & kv.block_tokens_mask;
            const size_t seq_off =
                static_cast<size_t>(seq_id) * static_cast<size_t>(kv.max_logical_blocks_per_seq);
            const size_t stride = kv.tok_stride_elems;

            if ((tok0 + kSplitDBc) <= kv.block_tokens && blk0 < kv.max_logical_blocks_per_seq) {
                const size_t e0 = seq_off + static_cast<size_t>(blk0);
                const uint32_t raw_v = (kv.kv_layout == KvStorageLayout::SplitKV)
                                           ? kv.d_block_tables[(e0 * 2U) + 1U]
                                           : kv.d_block_tables[e0];
                if (raw_v < kv.guard_block_id) {
                    const __nv_bfloat16* const v_base =
                        kv_v_head_ptr(kv, raw_v, tok0, kv_head) + d_off;
#pragma unroll
                    for (int c = warp; c < kSplitDBc; c += kWarps) {
                        split_d_ldg_v_32b_ev1(v_dst + (c * kSplitDLd) + d_off,
                                              v_base + (static_cast<size_t>(c) * stride));
                    }
                    return;
                }
            } else if (kv.block_tokens >= kSplitDBc && (blk0 + 1) < kv.max_logical_blocks_per_seq) {
                const size_t e0 = seq_off + static_cast<size_t>(blk0);
                const size_t e1 = e0 + 1U;
                const uint32_t r0 = (kv.kv_layout == KvStorageLayout::SplitKV)
                                        ? kv.d_block_tables[(e0 * 2U) + 1U]
                                        : kv.d_block_tables[e0];
                const uint32_t r1 = (kv.kv_layout == KvStorageLayout::SplitKV)
                                        ? kv.d_block_tables[(e1 * 2U) + 1U]
                                        : kv.d_block_tables[e1];
                if (r0 < kv.guard_block_id && r1 < kv.guard_block_id) {
                    const int first_cnt = kv.block_tokens - tok0;
                    const __nv_bfloat16* const p0 = kv_v_head_ptr(kv, r0, tok0, kv_head) + d_off;
                    const __nv_bfloat16* const p1 = kv_v_head_ptr(kv, r1, 0, kv_head) + d_off;
#pragma unroll
                    for (int c = warp; c < kSplitDBc; c += kWarps) {
                        const __nv_bfloat16* const src =
                            (c < first_cnt) ? (p0 + (static_cast<size_t>(c) * stride))
                                            : (p1 + (static_cast<size_t>(c - first_cnt) * stride));
                        split_d_ldg_v_32b_ev1(v_dst + (c * kSplitDLd) + d_off, src);
                    }
                    return;
                }
            }
        }

#pragma unroll 1
        for (int c = warp; c < kSplitDBc; c += kWarps) {
            const int32_t key_pos = k_tile_start + c;
            uint32_t k_blk = kv.guard_block_id;
            uint32_t v_blk = kv.guard_block_id;
            int tok_in_blk = 0;
            const bool in_range = (key_pos >= 0) && (key_pos < k_end);
            if (in_range) {
                kv_block_ids_for_pos(kv, seq_id, key_pos, k_blk, v_blk, tok_in_blk);
            }
            if (in_range && v_blk < kv.guard_block_id) {
                split_d_ldg_v_32b_ev1(v_dst + (c * kSplitDLd) + d_off,
                                      kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + d_off);
            } else {
                auto* const dst = reinterpret_cast<uint64_t*>(v_dst + (c * kSplitDLd) + d_off);
                dst[0] = 0ULL;
                dst[1] = 0ULL;
                dst[2] = 0ULL;
                dst[3] = 0ULL;
            }
        }
        return;
    }

    uint64_t evict_policy = 0ULL;
#if defined(__CUDA_ARCH__)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(evict_policy));
#endif
    const int vec = tid & 63;
    const int row_base = tid >> 6;
    const int d_off = vec * 8;
#pragma unroll 1
    for (int c = row_base; c < kSplitDBc; c += 2) {
        const int32_t key_pos = k_tile_start + c;
        uint32_t k_blk = kv.guard_block_id;
        uint32_t v_blk = kv.guard_block_id;
        int tok_in_blk = 0;
        const bool in_range = (key_pos >= 0) && (key_pos < k_end);
        if (in_range) {
            kv_block_ids_for_pos(kv, seq_id, key_pos, k_blk, v_blk, tok_in_blk);
        }
        if (in_range && v_blk < kv.guard_block_id) {
            split_d_ldg_v_16b_ev1(v_dst + (c * kSplitDLd) + d_off,
                                  kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + d_off,
                                  evict_policy);
        } else {
            *reinterpret_cast<uint4*>(v_dst + (c * kSplitDLd) + d_off) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
}

// Derive ONLY rotated 128 dims into compact K_rot[16, 136] using SMEM-cached s_kn_rot[128]
// (zero persistent live registers for REG <= 128 prefill and 3-CTA/SM decode kernels).
template <int kWarps>
__device__ __forceinline__ void
split_d_derive_krot_smem_norm(const __nv_bfloat16* v_tile, __nv_bfloat16* k_rot,
                              const __nv_bfloat16* s_kn_rot, const warp::kernels::RopeTab& rope_tab,
                              int k_tile_start, int k_end, int warp_id, int lane) noexcept {
    constexpr int kHalfDim = kSplitDHeadDim / 2;
    const int j0 = lane * 2;
    const int j1 = j0 + 1;
    const bool rot_a = (j0 < rope_tab.rotary_pairs);
    const bool rot_b = (j1 < rope_tab.rotary_pairs);
    const float2 w0 = unpack_bf16x2_to_f32(*reinterpret_cast<const uint32_t*>(s_kn_rot + j0));
    const float2 w1 = unpack_bf16x2_to_f32(
        *reinterpret_cast<const uint32_t*>(s_kn_rot + kSplitDKrotMaxPairs + j0));
    const auto rp = static_cast<size_t>(rope_tab.rotary_pairs);
    const auto* const lo_f2 = reinterpret_cast<const float2*>(rope_tab.lo);
    const auto* const hi_f2 = reinterpret_cast<const float2*>(rope_tab.hi);

#pragma unroll
    for (int c = warp_id; c < kSplitDBc; c += kWarps) {
        const int32_t key_pos = k_tile_start + c;
        float y0_a = 0.0F;
        float y0_b = 0.0F;
        float y1_a = 0.0F;
        float y1_b = 0.0F;

        if (key_pos >= 0 && key_pos < k_end) {
            const float2 v0 = unpack_bf16x2_to_f32(
                *reinterpret_cast<const uint32_t*>(v_tile + (c * kSplitDLd) + j0));
            const float2 v1 = unpack_bf16x2_to_f32(
                *reinterpret_cast<const uint32_t*>(v_tile + (c * kSplitDLd) + j0 + kHalfDim));
            const float x0_a = v0.x * w0.x;
            const float x1_a = v1.x * w1.x;
            const float x0_b = v0.y * w0.y;
            const float x1_b = v1.y * w1.y;
            y0_a = x0_a;
            y1_a = x1_a;
            y0_b = x0_b;
            y1_b = x1_b;

            if (static_cast<int64_t>(key_pos) < rope_tab.max_positions) {
                const auto u_pos = static_cast<uint32_t>(key_pos);
                const size_t lo_row = static_cast<size_t>(u_pos & 255U) * rp;
                const size_t hi_row = static_cast<size_t>(u_pos >> 8U) * rp;
                if (rot_a) {
                    const float2 lo_v = lo_f2[lo_row + static_cast<size_t>(j0)];
                    const float2 hi_v = hi_f2[hi_row + static_cast<size_t>(j0)];
                    const float cos_v = fmaf(hi_v.x, lo_v.x, -(hi_v.y * lo_v.y));
                    const float sin_v = fmaf(hi_v.y, lo_v.x, hi_v.x * lo_v.y);
                    warp::kernels::rope_rotate_neox_f32(x0_a, x1_a, cos_v, sin_v, y0_a, y1_a);
                }
                if (rot_b) {
                    const float2 lo_v = lo_f2[lo_row + static_cast<size_t>(j1)];
                    const float2 hi_v = hi_f2[hi_row + static_cast<size_t>(j1)];
                    const float cos_v = fmaf(hi_v.x, lo_v.x, -(hi_v.y * lo_v.y));
                    const float sin_v = fmaf(hi_v.y, lo_v.x, hi_v.x * lo_v.y);
                    warp::kernels::rope_rotate_neox_f32(x0_b, x1_b, cos_v, sin_v, y0_b, y1_b);
                }
            }
        }

        *reinterpret_cast<uint32_t*>(k_rot + (c * kSplitDKrotLd) + j0) =
            pack_bf16x2_from_f32(y0_a, y0_b);
        *reinterpret_cast<uint32_t*>(k_rot + (c * kSplitDKrotLd) + kSplitDKrotMaxPairs + j0) =
            pack_bf16x2_from_f32(y1_a, y1_b);
    }
}

// Fallback full 512-dim K = RoPE(V * k_norm_w) derivation for rotary_pairs > 64.
template <int kRg>
__device__ __forceinline__ void
split_d_derive_k_from_v_smem(const __nv_bfloat16* v_tile, __nv_bfloat16* k_tile,
                             const __nv_bfloat16* k_norm_w, const warp::kernels::RopeTab& rope_tab,
                             int k_tile_start, int k_end, int tid) noexcept {
    constexpr int kHalfDim = kSplitDHeadDim / 2;
    const int j_pair = tid & 127;
    const int j0 = j_pair * 2;
    const int j1 = j0 + 1;
    const int c_start = tid >> 7;

    const float w0_a = __bfloat162float(k_norm_w[j0]);
    const float w0_b = __bfloat162float(k_norm_w[j1]);
    const float w1_a = __bfloat162float(k_norm_w[j0 + kHalfDim]);
    const float w1_b = __bfloat162float(k_norm_w[j1 + kHalfDim]);

    const bool rot_a = (j0 < rope_tab.rotary_pairs);
    const bool rot_b = (j1 < rope_tab.rotary_pairs);

#pragma unroll 1
    for (int c = c_start; c < kSplitDBc; c += kRg) {
        const int32_t key_pos = k_tile_start + c;
        const bool in_tile = (key_pos >= 0) && (key_pos < k_end);
        float y0_a = 0.0F;
        float y0_b = 0.0F;
        float y1_a = 0.0F;
        float y1_b = 0.0F;

        if (in_tile) {
            const float2 v0 = unpack_bf16x2_to_f32(
                *reinterpret_cast<const uint32_t*>(v_tile + (c * kSplitDLd) + j0));
            const float2 v1 = unpack_bf16x2_to_f32(
                *reinterpret_cast<const uint32_t*>(v_tile + (c * kSplitDLd) + j0 + kHalfDim));

            const float x0_a = v0.x * w0_a;
            const float x1_a = v1.x * w1_a;
            const float x0_b = v0.y * w0_b;
            const float x1_b = v1.y * w1_b;
            y0_a = x0_a;
            y1_a = x1_a;
            y0_b = x0_b;
            y1_b = x1_b;

            const bool can_rope = (static_cast<int64_t>(key_pos) < rope_tab.max_positions);
            if (can_rope && rot_a) {
                float cos_v = 1.0F;
                float sin_v = 0.0F;
                warp::kernels::rope_cos_sin(rope_tab, key_pos, j0, cos_v, sin_v);
                warp::kernels::rope_rotate_neox_f32(x0_a, x1_a, cos_v, sin_v, y0_a, y1_a);
            }
            if (can_rope && rot_b) {
                float cos_v = 1.0F;
                float sin_v = 0.0F;
                warp::kernels::rope_cos_sin(rope_tab, key_pos, j1, cos_v, sin_v);
                warp::kernels::rope_rotate_neox_f32(x0_b, x1_b, cos_v, sin_v, y0_b, y1_b);
            }
        }

        *reinterpret_cast<uint32_t*>(k_tile + (c * kSplitDLd) + j0) =
            pack_bf16x2_from_f32(y0_a, y0_b);
        *reinterpret_cast<uint32_t*>(k_tile + (c * kSplitDLd) + j0 + kHalfDim) =
            pack_bf16x2_from_f32(y1_a, y1_b);
    }
}

template <bool kFoldQ, bool kPipeLd>
__device__ __forceinline__ void split_d_qk_reduce(float2* s_sx_rg, const __nv_bfloat16* k_tile,
                                                  const __nv_bfloat16* v_tile,
                                                  const uint32_t q_reg[kSplitDQChunks][4], int rg,
                                                  int ds, int lane, float s_out[8]) noexcept {
    float p[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    const int k_row = ((lane >> 4) * 8) + (lane & 7);
    const int col8 = ((lane >> 3) & 1) * 8;

    const __nv_bfloat16* k_lo = nullptr;
    const __nv_bfloat16* k_hi = nullptr;
    if constexpr (kFoldQ) {
        k_lo = ((ds & 1) == 0)
                   ? (k_tile + (k_row * kSplitDKrotLd) + ((ds >> 1) * kSplitDKrotMaxPairs) + col8)
                   : (v_tile + (k_row * kSplitDLd) + (ds * kSplitDSliceDim) + col8);
        k_hi = v_tile + (k_row * kSplitDLd) + (ds * kSplitDSliceDim) + kSplitDKrotMaxPairs + col8;
    } else {
        k_lo = k_tile + (k_row * kSplitDLd) + (ds * kSplitDSliceDim) + col8;
        k_hi = k_lo + kSplitDKrotMaxPairs;
    }

    if constexpr (kPipeLd) {
        uint32_t c0 = 0U;
        uint32_t c1 = 0U;
        uint32_t c2 = 0U;
        uint32_t c3 = 0U;
        ldmatrix_x4(c0, c1, c2, c3, k_lo);
#pragma unroll
        for (int k = 0; k < kSplitDQChunks; ++k) {
            uint32_t n0 = 0U;
            uint32_t n1 = 0U;
            uint32_t n2 = 0U;
            uint32_t n3 = 0U;
            if (k < (kSplitDQChunks - 1)) {
                const __nv_bfloat16* const np =
                    (k < 3) ? (k_lo + ((k + 1) * 16)) : (k_hi + ((k - 3) * 16));
                ldmatrix_x4(n0, n1, n2, n3, np);
            }
            mma_m16n8k16_bf16(p[0], p[1], p[2], p[3], q_reg[k][0], q_reg[k][1], q_reg[k][2],
                              q_reg[k][3], c0, c1, p[0], p[1], p[2], p[3]);
            mma_m16n8k16_bf16(p[4], p[5], p[6], p[7], q_reg[k][0], q_reg[k][1], q_reg[k][2],
                              q_reg[k][3], c2, c3, p[4], p[5], p[6], p[7]);
            if (k < (kSplitDQChunks - 1)) {
                c0 = n0;
                c1 = n1;
                c2 = n2;
                c3 = n3;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b0 = 0U;
            uint32_t b1 = 0U;
            uint32_t b2 = 0U;
            uint32_t b3 = 0U;
            ldmatrix_x4(b0, b1, b2, b3, k_lo + (k * 16));
            mma_m16n8k16_bf16(p[0], p[1], p[2], p[3], q_reg[k][0], q_reg[k][1], q_reg[k][2],
                              q_reg[k][3], b0, b1, p[0], p[1], p[2], p[3]);
            mma_m16n8k16_bf16(p[4], p[5], p[6], p[7], q_reg[k][0], q_reg[k][1], q_reg[k][2],
                              q_reg[k][3], b2, b3, p[4], p[5], p[6], p[7]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b0 = 0U;
            uint32_t b1 = 0U;
            uint32_t b2 = 0U;
            uint32_t b3 = 0U;
            ldmatrix_x4(b0, b1, b2, b3, k_hi + (k * 16));
            mma_m16n8k16_bf16(p[0], p[1], p[2], p[3], q_reg[k + 4][0], q_reg[k + 4][1],
                              q_reg[k + 4][2], q_reg[k + 4][3], b0, b1, p[0], p[1], p[2], p[3]);
            mma_m16n8k16_bf16(p[4], p[5], p[6], p[7], q_reg[k + 4][0], q_reg[k + 4][1],
                              q_reg[k + 4][2], q_reg[k + 4][3], b2, b3, p[4], p[5], p[6], p[7]);
        }
    }

    // Bank-conflict-free float2 lane-strided reduction in deterministic ascending warp order 0..3.
    s_sx_rg[(((ds * 4) + 0) * 32) + lane] = make_float2(p[0], p[1]);
    s_sx_rg[(((ds * 4) + 1) * 32) + lane] = make_float2(p[2], p[3]);
    s_sx_rg[(((ds * 4) + 2) * 32) + lane] = make_float2(p[4], p[5]);
    s_sx_rg[(((ds * 4) + 3) * 32) + lane] = make_float2(p[6], p[7]);

    bar_sync(rg + 1, kSplitDDs * 32);

    float s0 = 0.0F;
    float s1 = 0.0F;
    float s2 = 0.0F;
    float s3 = 0.0F;
    float s4 = 0.0F;
    float s5 = 0.0F;
    float s6 = 0.0F;
    float s7 = 0.0F;
#pragma unroll
    for (int w = 0; w < kSplitDDs; ++w) {
        const float2 a0 = s_sx_rg[(((w * 4) + 0) * 32) + lane];
        const float2 a1 = s_sx_rg[(((w * 4) + 1) * 32) + lane];
        const float2 b0 = s_sx_rg[(((w * 4) + 2) * 32) + lane];
        const float2 b1 = s_sx_rg[(((w * 4) + 3) * 32) + lane];
        s0 += a0.x;
        s1 += a0.y;
        s2 += a1.x;
        s3 += a1.y;
        s4 += b0.x;
        s5 += b0.y;
        s6 += b1.x;
        s7 += b1.y;
    }

    s_out[0] = s0;
    s_out[1] = s1;
    s_out[2] = s2;
    s_out[3] = s3;
    s_out[4] = s4;
    s_out[5] = s5;
    s_out[6] = s6;
    s_out[7] = s7;
}

template <bool kPipeLd>
__device__ __forceinline__ void
split_d_softmax_and_pv(const __nv_bfloat16* v_tile, int ds, int lane, const float s[8], float& m0,
                       float& m1, float& l0, float& l1, float o_acc[kSplitDOTiles][4]) noexcept {
    const float tile_m0 = warp_reduce_max_4(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
    const float tile_m1 = warp_reduce_max_4(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
    const float new_m0 = fmaxf(m0, tile_m0);
    const float new_m1 = fmaxf(m1, tile_m1);
    const float alpha0 = safe_exp2_sub(m0, new_m0);
    const float alpha1 = safe_exp2_sub(m1, new_m1);

    const float p0 = safe_exp2_sub(s[0], new_m0);
    const float p1 = safe_exp2_sub(s[1], new_m0);
    const float p2 = safe_exp2_sub(s[2], new_m1);
    const float p3 = safe_exp2_sub(s[3], new_m1);
    const float p4 = safe_exp2_sub(s[4], new_m0);
    const float p5 = safe_exp2_sub(s[5], new_m0);
    const float p6 = safe_exp2_sub(s[6], new_m1);
    const float p7 = safe_exp2_sub(s[7], new_m1);

    const float tile_l0 = warp_reduce_sum_4((p0 + p1) + (p4 + p5));
    const float tile_l1 = warp_reduce_sum_4((p2 + p3) + (p6 + p7));
    l0 = fmaf(l0, alpha0, tile_l0);
    l1 = fmaf(l1, alpha1, tile_l1);
    m0 = new_m0;
    m1 = new_m1;

    if (!__all_sync(0xFFFFFFFFU, alpha0 == 1.0F && alpha1 == 1.0F)) {
#pragma unroll
        for (int t = 0; t < kSplitDOTiles; ++t) {
            o_acc[t][0] *= alpha0;
            o_acc[t][1] *= alpha0;
            o_acc[t][2] *= alpha1;
            o_acc[t][3] *= alpha1;
        }
    }

    const uint32_t pa0 = pack_bf16x2_from_f32(p0, p1);
    const uint32_t pa1 = pack_bf16x2_from_f32(p2, p3);
    const uint32_t pa2 = pack_bf16x2_from_f32(p4, p5);
    const uint32_t pa3 = pack_bf16x2_from_f32(p6, p7);

    const int d_base = ds * kSplitDSliceDim;
    const int v_row = lane & 15;
    const int v_col = (lane >> 4) * 8;
    const __nv_bfloat16* v_ptr = v_tile + (v_row * kSplitDLd) + d_base + v_col;

    if constexpr (kPipeLd) {
        uint32_t c0 = 0U;
        uint32_t c1 = 0U;
        uint32_t c2 = 0U;
        uint32_t c3 = 0U;
        ldmatrix_x4_trans(c0, c1, c2, c3, v_ptr);
#pragma unroll
        for (int pair = 0; pair < kSplitDQChunks; ++pair) {
            uint32_t n0 = 0U;
            uint32_t n1 = 0U;
            uint32_t n2 = 0U;
            uint32_t n3 = 0U;
            if (pair < (kSplitDQChunks - 1)) {
                ldmatrix_x4_trans(n0, n1, n2, n3, v_ptr + ((pair + 1) * 16));
            }
            const int t0 = pair * 2;
            const int t1 = t0 + 1;
            mma_m16n8k16_bf16(o_acc[t0][0], o_acc[t0][1], o_acc[t0][2], o_acc[t0][3], pa0, pa1, pa2,
                              pa3, c0, c1, o_acc[t0][0], o_acc[t0][1], o_acc[t0][2], o_acc[t0][3]);
            mma_m16n8k16_bf16(o_acc[t1][0], o_acc[t1][1], o_acc[t1][2], o_acc[t1][3], pa0, pa1, pa2,
                              pa3, c2, c3, o_acc[t1][0], o_acc[t1][1], o_acc[t1][2], o_acc[t1][3]);
            if (pair < (kSplitDQChunks - 1)) {
                c0 = n0;
                c1 = n1;
                c2 = n2;
                c3 = n3;
            }
        }
    } else {
#pragma unroll
        for (int pair = 0; pair < kSplitDQChunks; ++pair) {
            uint32_t vb0 = 0U;
            uint32_t vb1 = 0U;
            uint32_t vb2 = 0U;
            uint32_t vb3 = 0U;
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_ptr + (pair * 16));
            const int t0 = pair * 2;
            const int t1 = t0 + 1;
            mma_m16n8k16_bf16(o_acc[t0][0], o_acc[t0][1], o_acc[t0][2], o_acc[t0][3], pa0, pa1, pa2,
                              pa3, vb0, vb1, o_acc[t0][0], o_acc[t0][1], o_acc[t0][2],
                              o_acc[t0][3]);
            mma_m16n8k16_bf16(o_acc[t1][0], o_acc[t1][1], o_acc[t1][2], o_acc[t1][3], pa0, pa1, pa2,
                              pa3, vb2, vb3, o_acc[t1][0], o_acc[t1][1], o_acc[t1][2],
                              o_acc[t1][3]);
        }
    }
}

[[nodiscard]] warp_status_t
prepare_split_d_hd512_prefill_kernels(const AttnLayerConfig& cfg) noexcept;

[[nodiscard]] warp_status_t
prepare_split_d_hd512_decode_kernels(const AttnLayerConfig& cfg) noexcept;

} // namespace warp::attn
