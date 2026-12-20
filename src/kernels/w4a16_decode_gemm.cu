#include "warp/kernels/int4_gemm.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

constexpr int kRowTile = 64;
constexpr int kGroupsPerChunk = 8; // CH = 256 = 8 G32 groups = 128 B packed row chunk
constexpr int kChunkK = kGroupsPerChunk * static_cast<int>(kInt4GemmKAlign);
constexpr int kBaseThreads = 128;
constexpr int kWeightStageBytes = kRowTile * kGroupsPerChunk * 16; // 8192 B
constexpr int kScaleStageBytes = kGroupsPerChunk * kRowTile * 2;   // 1024 B
constexpr int kActRowStageBytes = kGroupsPerChunk * 4 * 16;        // 512 B per live M row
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

__device__ __forceinline__ void cp_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups> __device__ __forceinline__ void cp_wait() noexcept {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ uint32_t unpack_2nib_bf16x2(uint32_t w_shifted) noexcept {
    uint32_t r = 0U;
    // Construct BF16 values 128.0 + nib via LOP3, then subtract 136.0 (0xC308) -> q = nib - 8.
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;" : "=r"(r) : "r"(w_shifted));
    asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r) : "r"(0xC308C308U));
    return r;
}

__device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    uint32_t r = 0U;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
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

__device__ __forceinline__ void unpack8_bf16x2(uint32_t w, uint32_t& u0, uint32_t& u1, uint32_t& u2,
                                               uint32_t& u3) noexcept {
    u0 = unpack_2nib_bf16x2(w);
    u1 = unpack_2nib_bf16x2(w >> 4U);
    u2 = unpack_2nib_bf16x2(w >> 8U);
    u3 = unpack_2nib_bf16x2(w >> 12U);
}

// Gate E winner (E2-v3): Swap-AB m16n8k16 BF16 MMA window_gemm on locked Gate G row_k_lo_hi layout.
// Preserves F16 G32 scales in FP32, eliminates float atomics via two-kernel deterministic split-K,
// and maintains bit-exact M-invariance across M >= 1.
// Prefetches static read-only weights & scales before ACQBULK (pdl_wait) while strictly deferring
// producer-written activations (`act`, no __restrict__) until after ACQBULK.
template <int kStages, int kTC, int kCS, bool kKAligned256>
__global__ void __launch_bounds__(kBaseThreads* kCS, (kCS == 1 ? 2 : 1))
    w4a16_decode_kernel(const uint8_t* codes, const uint16_t* scales, const __nv_bfloat16* act,
                        __nv_bfloat16* out, float* partial, int m, int n, int k, int ks) {
    constexpr int kThreads = kBaseThreads * kCS;
    constexpr int kMCols = kTC * kCS * 8;

    const int m_base = static_cast<int>(blockIdx.y) * kMCols;
    const int m_rem = min(kMCols, m - m_base);
    const int k_groups = k >> 5;
    const int half_k = k >> 1;
    const int num_row_tiles = n / kRowTile;
    const int item = static_cast<int>(blockIdx.x);
    const int tile = item / ks;
    const int slice = item - (tile * ks);

    const int total_steps = (k_groups + kGroupsPerChunk - 1) / kGroupsPerChunk;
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

    const uint8_t* w_base = codes + (static_cast<size_t>(row0) * static_cast<size_t>(half_k));
    const uint16_t* s_base =
        scales + (static_cast<size_t>(tile) * static_cast<size_t>(k_groups) * 64ULL);

    auto issue_static_ws = [&](int s_idx, int st) {
        uint8_t* dst = smem + (st * stage_bytes);
        const int kb0 = (step_start + s_idx) * kGroupsPerChunk;

        // 512 x 16 B weights (L1 bypass, XOR-swizzled across gi ^ (r & 7) for conflict-free LDS).
#pragma unroll
        for (int p = tid; p < kRowTile * kGroupsPerChunk; p += kThreads) {
            const int r = p >> 3;
            const int gi = p & 7;
            const int kb_c = kKAligned256 ? (kb0 + gi) : min(kb0 + gi, k_groups - 1);
            const int gi_s = gi ^ (r & 7);
            cp_async_cg16(dst + (((r * kGroupsPerChunk) + gi_s) * 16),
                          w_base + (static_cast<size_t>(r) * static_cast<size_t>(half_k)) +
                              (static_cast<size_t>(kb_c) * 16ULL));
        }

        // 64 x 16 B F16 scales (L1 cached).
        uint8_t* sdst = dst + kWeightStageBytes;
        for (int p = tid; p < 64; p += kThreads) {
            const int gi = p >> 3;
            const int r8 = p & 7;
            const int kb_c = kKAligned256 ? (kb0 + gi) : min(kb0 + gi, k_groups - 1);
            cp_async_ca16(sdst + (p * 16), s_base + (static_cast<size_t>(kb_c) * 64ULL) + (r8 * 8));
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
        const int kb0 = (step_start + s_idx) * kGroupsPerChunk;
        // live_m * 32 x 16 B BF16 activations -> a_smem[(gi * live_m + m_row) * 4 + c].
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

    for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
        if (s_idx + kStages - 1 < n_steps) {
            issue_stage(s_idx + kStages - 1, (s_idx + kStages - 1) % kStages);
        } else {
            cp_commit();
        }
        cp_wait<kStages - 1>();
        __syncthreads();

        const uint8_t* st_ptr = smem + ((s_idx % kStages) * stage_bytes);
        const auto* s_smem_base = reinterpret_cast<const uint16_t*>(st_ptr + kWeightStageBytes);
        const auto* a_smem =
            reinterpret_cast<const uint4*>(st_ptr + kWeightStageBytes + kScaleStageBytes);
        const int kb0 = (step_start + s_idx) * kGroupsPerChunk;
        const bool full_step = kKAligned256 || (kb0 + kGroupsPerChunk <= k_groups);

#pragma unroll
        for (int gi = 0; gi < kGroupsPerChunk; ++gi) {
            if constexpr (!kKAligned256) {
                if (!full_step && (kb0 + gi >= k_groups)) {
                    break;
                }
            }
            const uint16_t* s_smem = s_smem_base + (gi * kRowTile);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(
                st_ptr + (((r0 * kGroupsPerChunk) + (gi ^ (r0 & 7))) * 16) + (c_lane * 4));
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
                st_ptr + (((r1 * kGroupsPerChunk) + (gi ^ (r1 & 7))) * 16) + (c_lane * 4));
            const float s0 = __half2float(__ushort_as_half(s_smem[r0]));
            const float s1 = __half2float(__ushort_as_half(s_smem[r1]));

            uint32_t a0_0 = 0U;
            uint32_t a2_0 = 0U;
            uint32_t a0_1 = 0U;
            uint32_t a2_1 = 0U;
            uint32_t a1_0 = 0U;
            uint32_t a3_0 = 0U;
            uint32_t a1_1 = 0U;
            uint32_t a3_1 = 0U;
            unpack8_bf16x2(w0, a0_0, a2_0, a0_1, a2_1);
            unpack8_bf16x2(w1, a1_0, a3_0, a1_1, a3_1);

#pragma unroll
            for (int tc = 0; tc < kTC; ++tc) {
                const int m_idx = m_grp_base + (tc * 8) + g_lane;
                uint4 xv = {0U, 0U, 0U, 0U};
                if (m_idx < m_rem) {
                    xv = a_smem[(((gi * live_m) + m_idx) * 4) + c_lane];
                }
                const uint32_t b0_0 = prmt_u32(xv.x, xv.z, 0x5410U);
                const uint32_t b1_0 = prmt_u32(xv.x, xv.z, 0x7632U);
                const uint32_t b0_1 = prmt_u32(xv.y, xv.w, 0x5410U);
                const uint32_t b1_1 = prmt_u32(xv.y, xv.w, 0x7632U);

                float gacc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                mma_m16n8k16_bf16(gacc, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, gacc);
                mma_m16n8k16_bf16(gacc, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, gacc);
                acc[tc][0] = fmaf(gacc[0], s0, acc[tc][0]);
                acc[tc][1] = fmaf(gacc[1], s0, acc[tc][1]);
                acc[tc][2] = fmaf(gacc[2], s1, acc[tc][2]);
                acc[tc][3] = fmaf(gacc[3], s1, acc[tc][3]);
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
                    __float2bfloat16_rn(acc[tc][0]);
                out_tile[(static_cast<size_t>(m0) * static_cast<size_t>(n)) + gr1] =
                    __float2bfloat16_rn(acc[tc][2]);
            }
            if (m1 < m_rem) {
                out_tile[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr0] =
                    __float2bfloat16_rn(acc[tc][1]);
                out_tile[(static_cast<size_t>(m1) * static_cast<size_t>(n)) + gr1] =
                    __float2bfloat16_rn(acc[tc][3]);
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

// Deterministic ascending-order FP32 split-K reduction (zero atomics, zero memset required on
// VA_Scratch, CUDA Graph replay-safe, bit-exact M-invariant).
__global__ void __launch_bounds__(kReduceThreads)
    w4a16_splitk_reduce_kernel(const float* partial, __nv_bfloat16* out, int m, int n, int ks) {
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
        out[elem_off] = __float2bfloat16_rn(sum);
    }

    pdl_launch_dependents();
}

[[nodiscard]] constexpr size_t w4a16_smem_bytes(int stages, int live_m) noexcept {
    return static_cast<size_t>(stages) *
           (static_cast<size_t>(kWeightStageBytes + kScaleStageBytes) +
            (static_cast<size_t>(live_m) * static_cast<size_t>(kActRowStageBytes)));
}

template <int kStages, int kTC, int kCS>
[[nodiscard]] warp_status_t prepare_w4a16_config(int max_live_m) noexcept {
    const size_t smem_bytes = w4a16_smem_bytes(kStages, max_live_m);
    if (smem_bytes <= kDefaultMaxDynamicSmemBytes) {
        return WARP_OK;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(w4a16_decode_kernel<kStages, kTC, kCS, true>, smem_bytes);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(w4a16_decode_kernel<kStages, kTC, kCS, false>, smem_bytes);
}

template <int kStages, int kTC, int kCS, bool kKAligned256>
[[nodiscard]] warp_status_t launch_w4a16_config(const uint8_t* w_codes, const uint16_t* w_scales,
                                                const __nv_bfloat16* x, __nv_bfloat16* out_bf16,
                                                float* partial, int m, int n, int k, int ks,
                                                cudaStream_t stream) noexcept {
    constexpr int64_t kMCols = static_cast<int64_t>(kTC * kCS * 8);
    const int64_t m_tiles = (static_cast<int64_t>(m) + kMCols - 1LL) / kMCols;
    if (m_tiles > static_cast<int64_t>(kMaxGridY)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int max_live_m = std::min(static_cast<int>(kMCols), m);
    const size_t smem_bytes = w4a16_smem_bytes(kStages, max_live_m);
    const auto grid_x = static_cast<uint32_t>((n / kRowTile) * ks);
    const dim3 grid(grid_x, static_cast<uint32_t>(m_tiles));
    const dim3 block(static_cast<uint32_t>(kBaseThreads * kCS));

    const warp_status_t st =
        launch_pdl(w4a16_decode_kernel<kStages, kTC, kCS, kKAligned256>, grid, block, smem_bytes,
                   stream, w_codes, w_scales, x, out_bf16, partial, m, n, k, ks);
    if (st != WARP_OK || partial == nullptr) {
        return st;
    }

    const dim3 red_grid(static_cast<uint32_t>(n / kRowTile),
                        static_cast<uint32_t>(std::min(m, kMaxGridY)));
    return launch_pdl(w4a16_splitk_reduce_kernel, red_grid, dim3(kReduceThreads), 0U, stream,
                      partial, out_bf16, m, n, ks);
}

template <bool kKAligned256>
[[nodiscard]] warp_status_t dispatch_w4a16_by_m(const uint8_t* w_codes, const uint16_t* w_scales,
                                                const __nv_bfloat16* x, __nv_bfloat16* out_bf16,
                                                float* partial, int m, int n, int k, int ks,
                                                cudaStream_t stream) noexcept {
    if (m <= 8) {
        return launch_w4a16_config<3, 1, 1, kKAligned256>(w_codes, w_scales, x, out_bf16, partial,
                                                          m, n, k, ks, stream);
    }
    if (m <= 16) {
        return launch_w4a16_config<3, 1, 2, kKAligned256>(w_codes, w_scales, x, out_bf16, partial,
                                                          m, n, k, ks, stream);
    }
    if (m <= 32) {
        return launch_w4a16_config<3, 2, 2, kKAligned256>(w_codes, w_scales, x, out_bf16, partial,
                                                          m, n, k, ks, stream);
    }
    return launch_w4a16_config<2, 2, 4, kKAligned256>(w_codes, w_scales, x, out_bf16, partial, m, n,
                                                      k, ks, stream);
}

} // namespace

warp_status_t w4a16_decode_prepare(int64_t max_m) noexcept {
    if (max_m <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (max_m >= 9LL) {
        const int live_m = static_cast<int>(std::min<int64_t>(max_m, 16LL));
        if (const warp_status_t st = prepare_w4a16_config<3, 1, 2>(live_m); st != WARP_OK) {
            return st;
        }
    }
    if (max_m >= 17LL) {
        const int live_m = static_cast<int>(std::min<int64_t>(max_m, 32LL));
        if (const warp_status_t st = prepare_w4a16_config<3, 2, 2>(live_m); st != WARP_OK) {
            return st;
        }
    }
    if (max_m >= 33LL) {
        const int live_m = static_cast<int>(std::min<int64_t>(max_m, 64LL));
        if (const warp_status_t st = prepare_w4a16_config<2, 2, 4>(live_m); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t w4a16_decode_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes,
                                     const uint16_t* w_scales, __nv_bfloat16* out_bf16, int64_t m,
                                     int64_t n, int64_t k, int sm_count, void* scratch,
                                     size_t scratch_bytes, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || w_codes == nullptr || w_scales == nullptr || out_bf16 == nullptr ||
        m <= 0LL || n <= 0LL || k <= 0LL || (n % kInt4GemmRowAlign) != 0LL ||
        (k % kInt4GemmKAlign) != 0LL || sm_count <= 0 || m > kMaxDim || n > kMaxDim ||
        k > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(x, kW4A16BaseAlignBytes) || !is_aligned(w_codes, kW4A16BaseAlignBytes) ||
        !is_aligned(w_scales, kW4A16BaseAlignBytes) ||
        !is_aligned(out_bf16, sizeof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int ks = choose_w4a16_split_k(n, k, sm_count);
    const int64_t grid_x = (n / kInt4GemmRowAlign) * static_cast<int64_t>(ks);
    if (grid_x > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    float* partial = nullptr;
    if (ks > 1) {
        const size_t req_bytes = w4a16_decode_scratch_bytes(m, n, k, sm_count);
        if (req_bytes == 0U || scratch == nullptr || scratch_bytes < req_bytes ||
            !is_aligned(scratch, kW4A16BaseAlignBytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        partial = static_cast<float*>(scratch);
    }

    const auto m32 = static_cast<int>(m);
    const auto n32 = static_cast<int>(n);
    const auto k32 = static_cast<int>(k);
    if ((k % kChunkK) == 0LL) {
        return dispatch_w4a16_by_m<true>(w_codes, w_scales, x, out_bf16, partial, m32, n32, k32, ks,
                                         stream);
    }
    return dispatch_w4a16_by_m<false>(w_codes, w_scales, x, out_bf16, partial, m32, n32, k32, ks,
                                      stream);
}

} // namespace warp::kernels
