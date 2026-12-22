#include "warp/kernels/nvfp4_gemm.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

constexpr int kRowTile = 64;
constexpr int kG32PerChunk = 8;    // CH = 256 = 16 * G16 = 128 B contiguous E2M1 row bursts
constexpr int kKTilesPerChunk = 4; // 4 * 64 K = 256 K = 4 * 128x4 SfKMajorAtom
constexpr int kChunkK = 256;
constexpr int kBaseThreads = 128;
constexpr int kWeightStageBytes = kRowTile * kG32PerChunk * 16; // 8192 B
constexpr int kScaleStageBytes = kKTilesPerChunk * 32 * 8;      // 1024 B (64 rows * 16 UE4M3)
constexpr int kActRowStageBytes = kG32PerChunk * 4 * 16;        // 512 B per live M row
constexpr int kReduceThreads = 64;
constexpr int kMaxGridY = 65535;

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_ca16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_ca8(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups> __device__ __forceinline__ void cp_wait() noexcept {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    uint32_t r = 0U;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) noexcept {
    uint32_t r = 0U;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0,
                                                  uint32_t b1, const float (&c)[4]) noexcept {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]),
                   "f"(c[2]), "f"(c[3]));
}

// Gate C Candidate 1: Swap-AB m16n8k16 BF16 MMA window GEMM over NVFP4_PLANES SoA layout.
// Uses 128 B contiguous row bursts (kRowTile=64, kChunkK=256) for full GDDR7 cache-line coalescing.
// Every UE4M3 (<= 0x7E) * E2M1 product has at most 5 mantissa bits and exponent in [-10, +11], so
// mul.rn.bf16x2 pre-scaling is mathematically bit-exact (0 ULP rounding error) and eliminates
// per-group FP32 accumulator rescaling. Only w_global_scale is applied once in FP32 at the epilogue.
// Prefetches static read-only weights & scales before ACQBULK (pdl_wait) while strictly deferring
// producer-written activations (`act`, no __restrict__) until after ACQBULK.
template <int kStages, int kTC, int kCS, bool kKAligned256>
__global__ void __launch_bounds__(kBaseThreads* kCS, (kCS == 1 ? 2 : 1))
    nvfp4_w4a16_window_kernel(const uint8_t* codes, const uint8_t* scales, const __nv_bfloat16* act,
                              __nv_bfloat16* out, float* partial, int m, int n, int k, int ks,
                              float w_global_scale) {
    constexpr int kThreads = kBaseThreads * kCS;
    constexpr int kMCols = kTC * kCS * 8;

    const int m_base = static_cast<int>(blockIdx.y) * kMCols;
    const int m_rem = min(kMCols, m - m_base);
    const int k_g32 = k >> 5;
    const int k_tiles = k >> 6;
    const int half_k = k >> 1;
    const int num_row_tiles = n / kRowTile;
    const int item = static_cast<int>(blockIdx.x);
    const int tile = item / ks;
    const int slice = item - (tile * ks);

    const int total_steps = (k_g32 + kG32PerChunk - 1) / kG32PerChunk;
    const int steps_per_slice = (total_steps + ks - 1) / ks;
    const int step_start = slice * steps_per_slice;
    const int step_end = min(total_steps, step_start + steps_per_slice);
    const int n_steps = step_end - step_start;
    const bool valid = (tile < num_row_tiles) && (m_rem > 0) && (n_steps > 0);

    const int live_m = m_rem;
    const int a_bytes = live_m * kActRowStageBytes;
    const int stage_bytes = kWeightStageBytes + kScaleStageBytes + a_bytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tile * kRowTile;
    const int row_tile_128 = tile >> 1;
    const int half_byte_off = (tile & 1) * 8;

    const uint8_t* w_base = codes + (static_cast<size_t>(row0) * static_cast<size_t>(half_k));
    const uint8_t* s_atom_base =
        scales + (static_cast<size_t>(row_tile_128) * static_cast<size_t>(k_tiles) * 512ULL);

    auto issue_static_ws = [&](int s_idx, int st) {
        uint8_t* dst = smem + (st * stage_bytes);
        const int kb0 = (step_start + s_idx) * kG32PerChunk;
        const int kt0 = (step_start + s_idx) * kKTilesPerChunk;

        // 512 x 16 B E2M1 weights (L1 bypass, XOR-swizzled across gi ^ (r & 7) for conflict-free LDS).
#pragma unroll
        for (int p = tid; p < kRowTile * kG32PerChunk; p += kThreads) {
            const int r = p >> 3;
            const int gi = p & 7;
            const int kb_c = kKAligned256 ? (kb0 + gi) : min(kb0 + gi, k_g32 - 1);
            const int gi_s = gi ^ (r & 7);
            cp_async_cg16(dst + (((r * kG32PerChunk) + gi_s) * 16),
                          w_base + (static_cast<size_t>(r) * static_cast<size_t>(half_k)) +
                              (static_cast<size_t>(kb_c) * 16ULL));
        }

        // 128 x 8 B UE4M3 scales from 4 consecutive 128x4 SfKMajorAtom tiles (L1 cached).
        // Each 8 B load fetches {row r32, row r32+32} x 4 consecutive G16 scales.
        uint8_t* sdst = dst + kWeightStageBytes;
        for (int p = tid; p < kKTilesPerChunk * 32; p += kThreads) {
            const int kt = p >> 5;
            const int r32 = p & 31;
            const int kt_c = kKAligned256 ? (kt0 + kt) : min(kt0 + kt, k_tiles - 1);
            cp_async_ca8(sdst + (p * 8), s_atom_base + (static_cast<size_t>(kt_c) * 512ULL) +
                                             static_cast<size_t>((r32 * 16) + half_byte_off));
        }
    };

    // Prefetch static read-only weights & scales for prologue stages while predecessor finishes.
    if (valid) {
#pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < n_steps) {
                issue_static_ws(s, s);
            }
        }
    }

    // Uniform PDL dependency barrier across every thread before any producer-written `act` load.
    pdl_wait();

    if (!valid) {
        pdl_launch_dependents();
        return;
    }

    const int m_grp = tid / kBaseThreads;
    const int ltid = tid - (m_grp * kBaseThreads);
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int g_lane = lane >> 2;
    const int c_lane = lane & 3;
    const int warp_r0 = warp * 16;
    const int m_grp_base = m_grp * (kTC * 8);

    const __nv_bfloat16* act_tile = act + (static_cast<size_t>(m_base) * static_cast<size_t>(k));

    auto issue_act_and_commit = [&](int s_idx, int st) {
        uint8_t* adst = smem + (st * stage_bytes) + kWeightStageBytes + kScaleStageBytes;
        const int kb0 = (step_start + s_idx) * kG32PerChunk;
        const int k0 = kb0 * 32;
        const int total_a = live_m * 32;
        for (int p = tid; p < total_a; p += kThreads) {
            const int m_row = p >> 5;
            const int q = p & 31;
            const int gi = q >> 2;
            const int c = q & 3;
            const int k_pos = kKAligned256 ? (k0 + (q * 8)) : min(k0 + (q * 8), k - 8);
            cp_async_ca16(adst + (((((gi * live_m) + m_row) * 4) + c) * 16),
                          act_tile + (static_cast<size_t>(m_row) * static_cast<size_t>(k)) + k_pos);
        }
        cp_commit();
    };

    auto issue_stage = [&](int s_idx, int st) {
        issue_static_ws(s_idx, st);
        issue_act_and_commit(s_idx, st);
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < n_steps) {
            issue_act_and_commit(s, s);
        } else {
            cp_commit();
        }
    }

    float acc[kTC][4];
#pragma unroll
    for (int tc = 0; tc < kTC; ++tc) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[tc][j] = 0.0F;
        }
    }

    const int r0 = warp_r0 + g_lane;
    const int r1 = r0 + 8;
    const int s_off0 = ((r0 & 31) * 2) + (r0 >> 5);
    const int s_off1 = ((r1 & 31) * 2) + (r1 >> 5);
    const uint32_t scale_prmt = ((c_lane & 2) != 0) ? 0x0031U : 0x0020U;

    for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
        if (s_idx + kStages - 1 < n_steps) {
            issue_stage(s_idx + kStages - 1, (s_idx + kStages - 1) % kStages);
        } else {
            cp_commit();
        }
        cp_wait<kStages - 1>();
        __syncthreads();

        const uint8_t* st_ptr = smem + ((s_idx % kStages) * stage_bytes);
        const auto* s_u32 = reinterpret_cast<const uint32_t*>(st_ptr + kWeightStageBytes);
        const auto* a_smem =
            reinterpret_cast<const uint4*>(st_ptr + kWeightStageBytes + kScaleStageBytes);
        const int kt0 = (step_start + s_idx) * kKTilesPerChunk;
        const bool full_step = kKAligned256 || (kt0 + kKTilesPerChunk <= k_tiles);

#pragma unroll
        for (int kt = 0; kt < kKTilesPerChunk; ++kt) {
            if constexpr (!kKAligned256) {
                if (!full_step && (kt0 + kt >= k_tiles)) {
                    break;
                }
            }
            const uint32_t sw0 = s_u32[(kt * 64) + s_off0];
            const uint32_t sw1 = s_u32[(kt * 64) + s_off1];
            const uint32_t sb0 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(sw0, 0U, scale_prmt)));
            const uint32_t sb1 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(sw1, 0U, scale_prmt)));

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gi = (kt * 2) + sub;
                const uint32_t dup_sel = (sub == 0) ? 0x1010U : 0x3232U;
                const uint32_t s0_bf16x2 = prmt_u32(sb0, sb0, dup_sel);
                const uint32_t s1_bf16x2 = prmt_u32(sb1, sb1, dup_sel);

                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(
                    st_ptr + (((r0 * kG32PerChunk) + (gi ^ (r0 & 7))) * 16) + (c_lane * 4));
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
                    st_ptr + (((r1 * kG32PerChunk) + (gi ^ (r1 & 7))) * 16) + (c_lane * 4));

                uint32_t u0_0 = 0U;
                uint32_t u0_1 = 0U;
                uint32_t u0_2 = 0U;
                uint32_t u0_3 = 0U;
                uint32_t u1_0 = 0U;
                uint32_t u1_1 = 0U;
                uint32_t u1_2 = 0U;
                uint32_t u1_3 = 0U;
                unpack_e2m1x8_bf16x2(w0, u0_0, u0_1, u0_2, u0_3);
                unpack_e2m1x8_bf16x2(w1, u1_0, u1_1, u1_2, u1_3);

                const uint32_t a0_0 = mul_bf16x2(u0_0, s0_bf16x2);
                const uint32_t a0_1 = mul_bf16x2(u0_1, s0_bf16x2);
                const uint32_t a2_0 = mul_bf16x2(u0_2, s0_bf16x2);
                const uint32_t a2_1 = mul_bf16x2(u0_3, s0_bf16x2);
                const uint32_t a1_0 = mul_bf16x2(u1_0, s1_bf16x2);
                const uint32_t a1_1 = mul_bf16x2(u1_1, s1_bf16x2);
                const uint32_t a3_0 = mul_bf16x2(u1_2, s1_bf16x2);
                const uint32_t a3_1 = mul_bf16x2(u1_3, s1_bf16x2);

#pragma unroll
                for (int tc = 0; tc < kTC; ++tc) {
                    const int m_idx = m_grp_base + (tc * 8) + g_lane;
                    uint4 xv = {0U, 0U, 0U, 0U};
                    if (m_idx < m_rem) {
                        xv = a_smem[(((gi * live_m) + m_idx) * 4) + c_lane];
                    }
                    mma_m16n8k16_bf16(acc[tc], a0_0, a1_0, a2_0, a3_0, xv.x, xv.z, acc[tc]);
                    mma_m16n8k16_bf16(acc[tc], a0_1, a1_1, a2_1, a3_1, xv.y, xv.w, acc[tc]);
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    // Release dependent kernel launch right before epilogue stores; dependents still wait on
    // ACQBULK until all epilogue writes finish and this grid exits.
    pdl_launch_dependents();

    const int gr0 = row0 + r0;
    const int gr1 = row0 + r1;

    if (partial == nullptr) {
        __nv_bfloat16* out_tile = out + (static_cast<size_t>(m_base) * static_cast<size_t>(n));
#pragma unroll
        for (int tc = 0; tc < kTC; ++tc) {
            const int m0 = m_grp_base + (tc * 8) + (c_lane * 2);
            const int m1 = m0 + 1;
            if (m0 < m_rem) {
                out_tile[(static_cast<size_t>(m0) * static_cast<size_t>(n)) + gr0] =
                    __float2bfloat16_rn(acc[tc][0] * w_global_scale);
                out_tile[(static_cast<size_t>(m0) * static_cast<size_t>(n)) + gr1] =
                    __float2bfloat16_rn(acc[tc][2] * w_global_scale);
            }
            if (m1 < m_rem) {
                out_tile[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr0] =
                    __float2bfloat16_rn(acc[tc][1] * w_global_scale);
                out_tile[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr1] =
                    __float2bfloat16_rn(acc[tc][3] * w_global_scale);
            }
        }
    } else {
        float* slice_dst =
            partial +
            (((static_cast<size_t>(slice) * static_cast<size_t>(m)) + static_cast<size_t>(m_base)) *
             static_cast<size_t>(n));
#pragma unroll
        for (int tc = 0; tc < kTC; ++tc) {
            const int m0 = m_grp_base + (tc * 8) + (c_lane * 2);
            const int m1 = m0 + 1;
            if (m0 < m_rem) {
                slice_dst[(static_cast<size_t>(m0) * static_cast<size_t>(n)) + gr0] = acc[tc][0];
                slice_dst[(static_cast<size_t>(m0) * static_cast<size_t>(n)) + gr1] = acc[tc][2];
            }
            if (m1 < m_rem) {
                slice_dst[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr0] = acc[tc][1];
                slice_dst[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr1] = acc[tc][3];
            }
        }
    }
}

// Deterministic ascending-order FP32 split-K reduction (zero atomics, zero memset required,
// CUDA Graph replay-safe, bit-exact M-invariant).
__global__ void __launch_bounds__(kReduceThreads)
    nvfp4_w4a16_splitk_reduce_kernel(const float* partial, __nv_bfloat16* out, int m, int n, int ks,
                                     float w_global_scale) {
    pdl_wait();

    const int col = (static_cast<int>(blockIdx.x) * kRowTile) + static_cast<int>(threadIdx.x);
    const size_t mn_stride = static_cast<size_t>(m) * static_cast<size_t>(n);

    for (int row_m = static_cast<int>(blockIdx.y); row_m < m;
         row_m += static_cast<int>(gridDim.y)) {
        const size_t elem_off =
            (static_cast<size_t>(row_m) * static_cast<size_t>(n)) + static_cast<size_t>(col);
        float sum = 0.0F;
        for (int s = 0; s < ks; ++s) {
            sum += partial[(static_cast<size_t>(s) * mn_stride) + elem_off];
        }
        out[elem_off] = __float2bfloat16_rn(sum * w_global_scale);
    }

    pdl_launch_dependents();
}

[[nodiscard]] constexpr size_t nvfp4_w4a16_smem_bytes(int stages, int live_m) noexcept {
    return static_cast<size_t>(stages) *
           (static_cast<size_t>(kWeightStageBytes + kScaleStageBytes) +
            (static_cast<size_t>(live_m) * static_cast<size_t>(kActRowStageBytes)));
}

template <int kStages, int kTC, int kCS>
[[nodiscard]] warp_status_t prepare_nvfp4_w4a16_config(int max_live_m) noexcept {
    const size_t smem_bytes = nvfp4_w4a16_smem_bytes(kStages, max_live_m);
    if (smem_bytes <= kDefaultMaxDynamicSmemBytes) {
        return WARP_OK;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(nvfp4_w4a16_window_kernel<kStages, kTC, kCS, true>, smem_bytes);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(nvfp4_w4a16_window_kernel<kStages, kTC, kCS, false>, smem_bytes);
}

template <int kStages, int kTC, int kCS, bool kKAligned256>
[[nodiscard]] warp_status_t
launch_nvfp4_w4a16_config(const uint8_t* w_codes, const uint8_t* w_scales, const __nv_bfloat16* x,
                          __nv_bfloat16* out_bf16, float* partial, int m, int n, int k, int ks,
                          float w_global_scale, cudaStream_t stream) noexcept {
    constexpr int64_t kMCols = static_cast<int64_t>(kTC * kCS * 8);
    const int64_t m_tiles = (static_cast<int64_t>(m) + kMCols - 1LL) / kMCols;
    if (m_tiles > static_cast<int64_t>(kMaxGridY)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int max_live_m = std::min(static_cast<int>(kMCols), m);
    const size_t smem_bytes = nvfp4_w4a16_smem_bytes(kStages, max_live_m);
    const auto grid_x = static_cast<uint32_t>((n / kRowTile) * ks);
    const dim3 grid(grid_x, static_cast<uint32_t>(m_tiles));
    const dim3 block(static_cast<uint32_t>(kBaseThreads * kCS));

    const warp_status_t st = launch_pdl(nvfp4_w4a16_window_kernel<kStages, kTC, kCS, kKAligned256>,
                                        grid, block, smem_bytes, stream, w_codes, w_scales, x,
                                        out_bf16, partial, m, n, k, ks, w_global_scale);
    if (st != WARP_OK || partial == nullptr) {
        return st;
    }

    const dim3 red_grid(static_cast<uint32_t>(n / kRowTile),
                        static_cast<uint32_t>(std::min(m, kMaxGridY)));
    return launch_pdl(nvfp4_w4a16_splitk_reduce_kernel, red_grid, dim3(kReduceThreads), 0U, stream,
                      partial, out_bf16, m, n, ks, w_global_scale);
}

template <bool kKAligned256>
[[nodiscard]] warp_status_t
dispatch_nvfp4_w4a16_by_m(const uint8_t* w_codes, const uint8_t* w_scales, const __nv_bfloat16* x,
                          __nv_bfloat16* out_bf16, float* partial, int m, int n, int k, int ks,
                          float w_global_scale, cudaStream_t stream) noexcept {
    if (m <= 8) {
        return launch_nvfp4_w4a16_config<3, 1, 1, kKAligned256>(
            w_codes, w_scales, x, out_bf16, partial, m, n, k, ks, w_global_scale, stream);
    }
    if (m <= 16) {
        return launch_nvfp4_w4a16_config<2, 2, 1, kKAligned256>(
            w_codes, w_scales, x, out_bf16, partial, m, n, k, ks, w_global_scale, stream);
    }
    if (m <= 32) {
        return launch_nvfp4_w4a16_config<2, 4, 1, kKAligned256>(
            w_codes, w_scales, x, out_bf16, partial, m, n, k, ks, w_global_scale, stream);
    }
    return launch_nvfp4_w4a16_config<2, 4, 2, kKAligned256>(w_codes, w_scales, x, out_bf16, partial,
                                                            m, n, k, ks, w_global_scale, stream);
}

} // namespace

warp_status_t nvfp4_w4a16_window_prepare(int64_t max_m) noexcept {
    if (max_m <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (max_m >= 17LL) {
        const int live_m = static_cast<int>(std::min<int64_t>(max_m, 32LL));
        if (const warp_status_t st = prepare_nvfp4_w4a16_config<2, 4, 1>(live_m); st != WARP_OK) {
            return st;
        }
    }
    if (max_m >= 33LL) {
        const int live_m = static_cast<int>(std::min<int64_t>(max_m, 64LL));
        if (const warp_status_t st = prepare_nvfp4_w4a16_config<2, 4, 2>(live_m); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t nvfp4_w4a16_window_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes,
                                           const uint8_t* w_scales_ue4m3, float w_global_scale,
                                           __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k,
                                           int sm_count, void* scratch, size_t scratch_bytes,
                                           cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || w_codes == nullptr || w_scales_ue4m3 == nullptr || out_bf16 == nullptr ||
        !std::isfinite(w_global_scale) || w_global_scale <= 0.0F || m <= 0LL || n <= 0LL ||
        k <= 0LL || (n % kNvfp4GemmRowAlign) != 0LL || (k % kNvfp4GemmKAlign) != 0LL ||
        sm_count <= 0 || m > kMaxDim || n > kMaxDim || k > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(x, kWindowGemmBaseAlignBytes) ||
        !is_aligned(w_codes, kWindowGemmBaseAlignBytes) ||
        !is_aligned(w_scales_ue4m3, kWindowGemmBaseAlignBytes) ||
        !is_aligned(out_bf16, sizeof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int ks = choose_nvfp4_w4a16_split_k(n, k, sm_count);
    const int64_t grid_x = (n / kRowTile) * static_cast<int64_t>(ks);
    if (grid_x > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    float* partial = nullptr;
    if (ks > 1) {
        const size_t req_bytes = nvfp4_w4a16_scratch_bytes(m, n, k, sm_count);
        if (req_bytes == 0U || scratch == nullptr || scratch_bytes < req_bytes ||
            !is_aligned(scratch, kWindowGemmBaseAlignBytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        partial = static_cast<float*>(scratch);
    }

    const auto m32 = static_cast<int>(m);
    const auto n32 = static_cast<int>(n);
    const auto k32 = static_cast<int>(k);
    if ((k % kChunkK) == 0LL) {
        return dispatch_nvfp4_w4a16_by_m<true>(w_codes, w_scales_ue4m3, x, out_bf16, partial, m32,
                                               n32, k32, ks, w_global_scale, stream);
    }
    return dispatch_nvfp4_w4a16_by_m<false>(w_codes, w_scales_ue4m3, x, out_bf16, partial, m32, n32,
                                            k32, ks, w_global_scale, stream);
}

} // namespace warp::kernels
