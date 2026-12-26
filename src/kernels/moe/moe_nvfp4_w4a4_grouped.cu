#include "warp/kernels/moe_nvfp4_gemm.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

constexpr int kTileK = 128;
constexpr int kTileKSteps = kTileK / 64; // 2
constexpr int kRowBytes = kTileK / 2;    // 64 B
constexpr int kBF = 128;
constexpr int kBN = 128;
constexpr int kWF = 4;
constexpr int kWCols = kBF / kWF; // 32
constexpr int kWM = 32;
constexpr int kMT = kWM / 16;   // 2
constexpr int kMF = kWCols / 8; // 4

constexpr int kGateUpStages = 2;
constexpr int kDownStages = 3;

constexpr int kWorklistThreads = 256;
constexpr int kQuantThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWorklistWarps = kWorklistThreads / kWarpSize;
constexpr uint64_t kGroupsPerBlock = 128ULL; // 2 threads per G16 group
constexpr uint64_t kMaxAmaxBlocks = 256ULL;
constexpr uint64_t kMaxGridBlocks = 65535ULL;

constexpr float kFp8E4M3Max = 448.0F;
constexpr float kFp4E2M1Max = 6.0F;
constexpr float kUe4m3MinSubnormal = 0x1p-9F;

static_assert(kWorklistThreads == kMoeMaxExperts);
static_assert(kMaxAmaxBlocks * sizeof(float) == kActAmaxScratchBytes);

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool valid_expert_table(const MoeNvfp4ExpertTable& experts) noexcept {
    if (experts.d_experts_scales == nullptr || !is_aligned(experts.d_experts_scales, 4U)) {
        return false;
    }
    if (experts.d_expert_ptrs != nullptr) {
        if (!is_aligned(experts.d_expert_ptrs, alignof(const uint8_t*))) {
            return false;
        }
    } else {
        if (experts.experts_base == nullptr || !is_aligned(experts.experts_base, 16U) ||
            experts.blob_stride_bytes == 0ULL || (experts.blob_stride_bytes & 15ULL) != 0ULL) {
            return false;
        }
        if (experts.d_expert_slot != nullptr &&
            !is_aligned(experts.d_expert_slot, alignof(int32_t))) {
            return false;
        }
    }
    return ((experts.gate_codes_offset & 15ULL) == 0ULL) &&
           ((experts.up_codes_offset & 15ULL) == 0ULL) &&
           ((experts.gate_scales_offset & 15ULL) == 0ULL) &&
           ((experts.up_scales_offset & 15ULL) == 0ULL) &&
           ((experts.down_codes_offset & 15ULL) == 0ULL) &&
           ((experts.down_scales_offset & 15ULL) == 0ULL);
}

[[nodiscard]] bool valid_align_workspace(const MoeAlignWorkspace& ws) noexcept {
    return ws.sorted_token_ids != nullptr && ws.expert_offsets != nullptr &&
           ws.expert_counts != nullptr && ws.d_large_expert_ids != nullptr &&
           ws.d_num_large_experts != nullptr;
}

__device__ __forceinline__ const uint8_t* resolve_expert_blob(const MoeNvfp4ExpertTable& experts,
                                                              int e) noexcept {
    if (experts.d_expert_ptrs != nullptr) {
        return experts.d_expert_ptrs[e];
    }
    const int slot = (experts.d_expert_slot != nullptr) ? experts.d_expert_slot[e] : e;
    if (slot < 0) {
        return nullptr;
    }
    return experts.experts_base +
           (static_cast<size_t>(slot) * static_cast<size_t>(experts.blob_stride_bytes));
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) noexcept {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t addr) noexcept {
    uint32_t val = 0U;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(addr));
    return val;
}

__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_cg16_z(void* smem, const void* gmem,
                                                int src_bytes) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(s), "l"(gmem), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_ca16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_ca8_z(void* smem, const void* gmem,
                                               int src_bytes) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(s), "l"(gmem), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups> __device__ __forceinline__ void cp_wait() noexcept {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t addr) noexcept {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

template <int kTidA, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(float& d0, float& d1, float& d2, float& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2,
                                                   uint32_t a3, uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) noexcept {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
                 ".f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                 "%10, {0, %11}, %12, {0, %13};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(kTidA),
                   "r"(sfb), "n"(kTidB));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

__device__ __forceinline__ float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-g));
    }
    const float e = expf(g);
    return __fdiv_rn(g * e, 1.0F + e);
}

__device__ __forceinline__ float gelu_pytorch_tanh_f32(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCubicCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * fmaf(kCubicCoeff * (g * g), g, g);
    if (inner < 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-2.0F * inner));
    }
    return 0.5F * g * (1.0F + tanhf(inner));
}

template <MoeActivation kAct>
__device__ __forceinline__ float apply_act_f32(float g, float u) noexcept {
    if constexpr (kAct == MoeActivation::SwiGlu) {
        return silu_f32(g) * u;
    } else {
        return gelu_pytorch_tanh_f32(g) * u;
    }
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ float scale_div_nvfp4(float v, float s_blk, float s_global,
                                                 float total_scale) noexcept {
    if (total_scale > 0.0F && isfinite(total_scale)) {
        return __fdiv_rn(v, total_scale);
    }
    return __fdiv_rn(__fdiv_rn(v, s_blk), s_global);
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ Float8 load_bf16x8(const __nv_bfloat16* ptr) noexcept {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
    const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
    const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
    const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
    return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
}

__device__ __forceinline__ float max_abs_float8(Float8 v) noexcept {
    return fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
                 fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_max_256(float v) noexcept {
    __shared__ float warp_maxes[kWorklistWarps];
    v = warp_max(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_maxes[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWorklistWarps; ++i) {
            total = fmaxf(total, warp_maxes[i]);
        }
        warp_maxes[0] = total;
    }
    __syncthreads();
    return warp_maxes[0];
}

__device__ __forceinline__ int block_exclusive_scan_256(int val, int& total_out) noexcept {
    __shared__ int warp_totals[kWorklistWarps];
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    int x = val;
#pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFU, x, off);
        if (lane >= off) {
            x += n;
        }
    }
    if (lane == (kWarpSize - 1)) {
        warp_totals[warp] = x;
    }
    __syncthreads();

    if (warp == 0) {
        int wt = (lane < kWorklistWarps) ? warp_totals[lane] : 0;
#pragma unroll
        for (int off = 1; off < kWorklistWarps; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFU, wt, off);
            if (lane >= off) {
                wt += n;
            }
        }
        if (lane < kWorklistWarps) {
            warp_totals[lane] = wt;
        }
    }
    __syncthreads();

    const int warp_prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
    total_out = warp_totals[kWorklistWarps - 1];
    __syncthreads();
    return warp_prefix + (x - val);
}

// Quantizes 16 elements held across 4 adjacent lanes into packed E2M1 codes [8 B] and a single
// UE4M3 <= 0x7E block scale (0x00 for zero blocks or padded rows >= m_cnt).
__device__ __forceinline__ void
quantize_store_g16_4lanes_block(float v0, float v1, float v2, float v3, int lane, int row_in_blk,
                                int m_cnt, size_t blk_row_base, uint64_t kg, uint64_t i_groups,
                                float s_global_mid, uint8_t* codes_out,
                                uint8_t* scales_out) noexcept {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    uint8_t scale_byte = kNvfp4ScalePad;
    uint8_t lo_byte = 0U;
    uint8_t hi_byte = 0U;
    if (row_in_blk < m_cnt && amax > 0.0F) {
        const float denom = kFp4E2M1Max * s_global_mid;
        const float raw_s = (denom > 0.0F && isfinite(denom))
                                ? __fdiv_rn(amax, denom)
                                : __fdiv_rn(__fdiv_rn(amax, kFp4E2M1Max), s_global_mid);
        const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
        scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
        const float s_blk = ue4m3_to_f32(scale_byte);
        const float total_scale = s_blk * s_global_mid;
        lo_byte = f32x2_to_e2m1x2(scale_div_nvfp4(v0, s_blk, s_global_mid, total_scale),
                                  scale_div_nvfp4(v1, s_blk, s_global_mid, total_scale));
        hi_byte = f32x2_to_e2m1x2(scale_div_nvfp4(v2, s_blk, s_global_mid, total_scale),
                                  scale_div_nvfp4(v3, s_blk, s_global_mid, total_scale));
    }

    const uint32_t pair16 = static_cast<uint32_t>(lo_byte) | (static_cast<uint32_t>(hi_byte) << 8U);
    const int base_lane = lane & 28;
    const uint32_t p0 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane);
    const uint32_t p1 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 1);
    const uint32_t p2 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 2);
    const uint32_t p3 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 3);

    if ((lane & 3) == 0) {
        const size_t group_idx =
            ((blk_row_base + static_cast<size_t>(row_in_blk)) * static_cast<size_t>(i_groups)) +
            static_cast<size_t>(kg);
        if (row_in_blk < m_cnt) {
            const uint32_t word_lo =
                (p0 & 0xFFU) | ((p1 & 0xFFU) << 8U) | ((p2 & 0xFFU) << 16U) | ((p3 & 0xFFU) << 24U);
            const uint32_t word_hi = ((p0 >> 8U) & 0xFFU) | (((p1 >> 8U) & 0xFFU) << 8U) |
                                     (((p2 >> 8U) & 0xFFU) << 16U) | (((p3 >> 8U) & 0xFFU) << 24U);
            *reinterpret_cast<uint2*>(codes_out + (group_idx * 8U)) = make_uint2(word_lo, word_hi);
            scales_out[group_idx] = scale_byte;
        } else {
            *reinterpret_cast<uint2*>(codes_out + (group_idx * 8U)) = make_uint2(0U, 0U);
            scales_out[group_idx] = kNvfp4ScalePad;
        }
    }
}

// Single-CTA worklist builder packing resident experts into kBM-row blocks (supports optional
// only_large_experts filter for Wave 3 Gate D hybrid per-expert M_e dispatch).
template <int kBM>
__global__ void __launch_bounds__(kWorklistThreads)
    moe_w4a4_build_worklist_kernel(MoeNvfp4ExpertTable experts, MoeAlignWorkspace ws,
                                   int num_experts, bool only_large_experts,
                                   int32_t* blk_expert_ids, int32_t* blk_sorted_bases,
                                   int32_t* blk_m_counts, int32_t* d_num_blocks) {
    pdl_wait();

    __shared__ uint8_t s_allowed[kMoeMaxExperts];
    const int tid = static_cast<int>(threadIdx.x);

    if (only_large_experts) {
        s_allowed[tid] = 0U;
        __syncthreads();
        const int n_large = *ws.d_num_large_experts;
        if (tid < n_large) {
            const int e = ws.d_large_expert_ids[tid];
            if (e >= 0 && e < num_experts) {
                s_allowed[e] = 1U;
            }
        }
        __syncthreads();
    } else {
        s_allowed[tid] = (tid < num_experts) ? 1U : 0U;
    }

    int cnt = 0;
    if (tid < num_experts && s_allowed[tid] != 0U && resolve_expert_blob(experts, tid) != nullptr) {
        cnt = ws.expert_counts[tid];
    }
    const int n_blks = (cnt > 0) ? (((cnt - 1) / kBM) + 1) : 0;

    int total_blks = 0;
    const int blk_off = block_exclusive_scan_256(n_blks, total_blks);

    if (tid < num_experts && n_blks > 0) {
        const int base_off = ws.expert_offsets[tid];
        for (int j = 0; j < n_blks; ++j) {
            const int local_m = j * kBM;
            const int rem = cnt - local_m;
            blk_expert_ids[blk_off + j] = tid;
            blk_sorted_bases[blk_off + j] = base_off + local_m;
            blk_m_counts[blk_off + j] = (rem < kBM) ? rem : kBM;
        }
    }
    if (tid == 0) {
        *d_num_blocks = total_blks;
    }

    pdl_launch_dependents();
}

// Pass 0a: Zero-atomic amax across active M input tokens [M, H] (8x smaller than M * top_k).
__global__ void __launch_bounds__(kQuantThreads)
    moe_w4a4_amax_dense_kernel(const __nv_bfloat16* x_bf16, float* amax_scratch, uint64_t n_vecs) {
    pdl_wait();

    float local_max = 0.0F;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kQuantThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kQuantThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < n_vecs; idx += stride) {
        local_max = fmaxf(local_max, max_abs_float8(load_bf16x8(x_bf16 + (idx * 8ULL))));
    }

    const float cta_max = block_max_256(local_max);
    if (threadIdx.x == 0U) {
        amax_scratch[blockIdx.x] = cta_max;
    }

    pdl_launch_dependents();
}

// Pass 0b: Quantize [M, H] BF16 once into row-major E2M1 codes [M, H/2] and dense row-major
// UE4M3 <= 0x7E scales [M, H/16] (zero 128-row padding blowup).
template <bool kDynamic>
__global__ void __launch_bounds__(kQuantThreads)
    moe_w4a4_quant_dense_kernel(const __nv_bfloat16* x_bf16, const float* amax_scratch,
                                uint8_t* codes_out, uint8_t* scales_out, float* d_s_global_out,
                                uint64_t total_groups, uint32_t amax_blocks,
                                float fixed_global_scale) {
    pdl_wait();

    float s_global = fixed_global_scale;
    if constexpr (kDynamic) {
        const float partial = (threadIdx.x < amax_blocks) ? amax_scratch[threadIdx.x] : 0.0F;
        const float amax = block_max_256(partial);
        s_global = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, kFp8E4M3Max * kFp4E2M1Max);
    }

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *d_s_global_out = s_global;
    }

    const int sub_lane = static_cast<int>(threadIdx.x & 1U);
    const uint64_t start_group =
        (static_cast<uint64_t>(blockIdx.x) * kGroupsPerBlock) + (threadIdx.x >> 1U);
    const uint64_t group_stride = static_cast<uint64_t>(gridDim.x) * kGroupsPerBlock;
    const uint64_t padded_groups =
        ((total_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock) * kGroupsPerBlock;

    for (uint64_t g = start_group; g < padded_groups; g += group_stride) {
        const bool active = g < total_groups;
        Float8 v{};
        if (active) {
            v = load_bf16x8(x_bf16 + (g * 16ULL) + (static_cast<uint64_t>(sub_lane) * 8ULL));
        }

        float group_amax = max_abs_float8(v);
        group_amax = fmaxf(group_amax, __shfl_xor_sync(0xFFFFFFFFU, group_amax, 1));

        if (active) {
            uint8_t scale_byte = kNvfp4ScalePad;
            uint32_t packed_word = 0U;
            if (group_amax > 0.0F) {
                const float denom = kFp4E2M1Max * s_global;
                const float raw_s = (denom > 0.0F && isfinite(denom))
                                        ? __fdiv_rn(group_amax, denom)
                                        : __fdiv_rn(__fdiv_rn(group_amax, kFp4E2M1Max), s_global);
                const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
                scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
                const float s_blk = ue4m3_to_f32(scale_byte);
                const float total_scale = s_blk * s_global;

                const uint8_t b0 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.x, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.lo.y, s_blk, s_global, total_scale));
                const uint8_t b1 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.z, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.lo.w, s_blk, s_global, total_scale));
                const uint8_t b2 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.x, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.hi.y, s_blk, s_global, total_scale));
                const uint8_t b3 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.z, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.hi.w, s_blk, s_global, total_scale));
                packed_word = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8U) |
                              (static_cast<uint32_t>(b2) << 16U) |
                              (static_cast<uint32_t>(b3) << 24U);
            }

            *reinterpret_cast<uint32_t*>(codes_out + (g * 8ULL) +
                                         (static_cast<uint64_t>(sub_lane) * 4ULL)) = packed_word;
            if (sub_lane == 0) {
                scales_out[g] = scale_byte;
            }
        }
    }

    pdl_launch_dependents();
}

// Pass 1.5a (C1 only): Zero-atomic amax over live rows of active blocks in inter_bf16.
template <int kBM>
__global__ void __launch_bounds__(kQuantThreads)
    moe_w4a4_amax_blocks_kernel(const __nv_bfloat16* inter_bf16, const int32_t* blk_m_counts,
                                const int32_t* d_num_blocks, float* amax_scratch, int inter) {
    pdl_wait();

    const int num_blocks = *d_num_blocks;
    float local_max = 0.0F;
    for (int b = static_cast<int>(blockIdx.x); b < num_blocks; b += static_cast<int>(gridDim.x)) {
        const int m_cnt = blk_m_counts[b];
        const size_t n_vecs = static_cast<size_t>(m_cnt) * static_cast<size_t>(inter >> 3);
        const __nv_bfloat16* blk_ptr =
            inter_bf16 +
            (static_cast<size_t>(b) * static_cast<size_t>(kBM) * static_cast<size_t>(inter));
        for (size_t v = static_cast<size_t>(threadIdx.x); v < n_vecs;
             v += static_cast<size_t>(kQuantThreads)) {
            local_max = fmaxf(local_max, max_abs_float8(load_bf16x8(blk_ptr + (v * 8U))));
        }
    }

    const float cta_max = block_max_256(local_max);
    if (threadIdx.x == 0U) {
        amax_scratch[blockIdx.x] = cta_max;
    }

    pdl_launch_dependents();
}

// Pass 1.5b (C1 only): Block-packed NVFP4 quantization of inter_bf16 -> mid_codes + mid_scales
// (UE4M3 <= 0x7E, 0x00 on zero blocks and padded tail rows inside each block).
template <int kBM>
__global__ void __launch_bounds__(kQuantThreads)
    moe_w4a4_quant_blocks_kernel(const __nv_bfloat16* inter_bf16, const float* amax_scratch,
                                 const int32_t* blk_m_counts, const int32_t* d_num_blocks,
                                 uint8_t* mid_codes, uint8_t* mid_scales, float* d_s_global_mid,
                                 int inter, uint32_t amax_blocks) {
    pdl_wait();

    const float partial = (threadIdx.x < amax_blocks) ? amax_scratch[threadIdx.x] : 0.0F;
    const float amax = block_max_256(partial);
    const float s_global = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, kFp8E4M3Max * kFp4E2M1Max);

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *d_s_global_mid = s_global;
    }

    const int b = static_cast<int>(blockIdx.x);
    if (b >= *d_num_blocks) {
        pdl_launch_dependents();
        return;
    }

    const int m_cnt = blk_m_counts[b];
    const size_t i_groups = static_cast<size_t>(inter >> 4);
    const size_t live_groups = static_cast<size_t>(m_cnt) * i_groups;
    const size_t padded_live = ((live_groups + 127U) / 128U) * 128U;

    const __nv_bfloat16* blk_in = inter_bf16 + (static_cast<size_t>(b) * static_cast<size_t>(kBM) *
                                                static_cast<size_t>(inter));
    const size_t blk_group_base = static_cast<size_t>(b) * static_cast<size_t>(kBM) * i_groups;
    const int sub_lane = static_cast<int>(threadIdx.x & 1U);

    for (size_t g = static_cast<size_t>(threadIdx.x >> 1U); g < padded_live;
         g += static_cast<size_t>(kGroupsPerBlock)) {
        const bool active = g < live_groups;
        Float8 v{};
        if (active) {
            v = load_bf16x8(blk_in + (g * 16U) + (static_cast<size_t>(sub_lane) * 8U));
        }
        float group_amax = max_abs_float8(v);
        group_amax = fmaxf(group_amax, __shfl_xor_sync(0xFFFFFFFFU, group_amax, 1));

        if (active) {
            uint8_t scale_byte = kNvfp4ScalePad;
            uint32_t packed_word = 0U;
            if (group_amax > 0.0F) {
                const float denom = kFp4E2M1Max * s_global;
                const float raw_s = (denom > 0.0F && isfinite(denom))
                                        ? __fdiv_rn(group_amax, denom)
                                        : __fdiv_rn(__fdiv_rn(group_amax, kFp4E2M1Max), s_global);
                const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
                scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
                const float s_blk = ue4m3_to_f32(scale_byte);
                const float total_scale = s_blk * s_global;

                const uint8_t b0 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.x, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.lo.y, s_blk, s_global, total_scale));
                const uint8_t b1 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.z, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.lo.w, s_blk, s_global, total_scale));
                const uint8_t b2 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.x, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.hi.y, s_blk, s_global, total_scale));
                const uint8_t b3 =
                    f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.z, s_blk, s_global, total_scale),
                                    scale_div_nvfp4(v.hi.w, s_blk, s_global, total_scale));
                packed_word = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8U) |
                              (static_cast<uint32_t>(b2) << 16U) |
                              (static_cast<uint32_t>(b3) << 24U);
            }

            const size_t dst_g = blk_group_base + g;
            *reinterpret_cast<uint32_t*>(mid_codes + (dst_g * 8U) +
                                         (static_cast<size_t>(sub_lane) * 4U)) = packed_word;
            if (sub_lane == 0) {
                mid_scales[dst_g] = scale_byte;
            }
        }
    }

    const size_t tail_groups = static_cast<size_t>(kBM - m_cnt) * i_groups;
    const size_t tail_base = blk_group_base + live_groups;
    for (size_t t = static_cast<size_t>(threadIdx.x); t < tail_groups;
         t += static_cast<size_t>(kQuantThreads)) {
        mid_scales[tail_base + t] = kNvfp4ScalePad;
    }

    pdl_launch_dependents();
}

struct MoeW4A4GateUpArgs {
    MoeNvfp4ExpertTable experts;
    const uint8_t* x_codes;
    const uint32_t* x_scales_u32;
    const float* d_s_global_a;
    const int32_t* sorted_token_ids;
    const int32_t* blk_expert_ids;
    const int32_t* blk_sorted_bases;
    const int32_t* blk_m_counts;
    const int32_t* d_num_blocks;
    __nv_bfloat16* inter_bf16;
    uint8_t* mid_codes;
    uint8_t* mid_scales;
    float* d_s_global_mid;
    float fixed_mid_global_scale;
    int inter;
    int hidden;
    int top_k;
    int k_tiles;
};

struct MoeW4A4DownArgs {
    MoeNvfp4ExpertTable experts;
    const uint8_t* mid_codes;
    const uint32_t* mid_scales_u32;
    const float* d_s_global_mid;
    const int32_t* sorted_token_ids;
    const int32_t* blk_expert_ids;
    const int32_t* blk_sorted_bases;
    const int32_t* blk_m_counts;
    const int32_t* d_num_blocks;
    __nv_bfloat16* slot_out_bf16;
    int hidden;
    int inter;
    int k_tiles;
};

template <int kBM> constexpr size_t gate_up_smem_bytes() noexcept {
    constexpr size_t kASz = static_cast<size_t>(kBM * kRowBytes);
    constexpr size_t kWSz = static_cast<size_t>(kBF * kRowBytes);
    constexpr size_t kSfaSz = static_cast<size_t>(kBM * kTileKSteps * 4);
    constexpr size_t kSfwSz = static_cast<size_t>(kTileKSteps * 512);
    return static_cast<size_t>(kGateUpStages) * (kASz + (2U * kWSz) + kSfaSz + (2U * kSfwSz));
}

template <int kBM> constexpr size_t down_smem_bytes() noexcept {
    constexpr size_t kASz = static_cast<size_t>(kBM * kRowBytes);
    constexpr size_t kWSz = static_cast<size_t>(kBN * kRowBytes);
    constexpr size_t kSfaSz = static_cast<size_t>(kBM * kTileKSteps * 4);
    constexpr size_t kSfwSz = static_cast<size_t>(kTileKSteps * 512);
    return static_cast<size_t>(kDownStages) * (kASz + kWSz + kSfaSz + kSfwSz);
}

static_assert(gate_up_smem_bytes<32>() <= kDefaultMaxDynamicSmemBytes);
static_assert(gate_up_smem_bytes<64>() <= kDefaultMaxDynamicSmemBytes);
static_assert(down_smem_bytes<32>() <= kDefaultMaxDynamicSmemBytes);
static_assert(down_smem_bytes<64>() <= kDefaultMaxDynamicSmemBytes);

// Grouped sm_120a OMMA.SF fused gate_up + SwiGLU/GeGLU kernel with distinct per-expert
// {s_gate[e], s_up[e]} global scales. Emits block-packed BF16 (C1, kEmitNvfp4=false) or direct
// in-epilogue NVFP4 codes + UE4M3 <= 0x7E scales (C2, kEmitNvfp4=true).
template <int kBM, int kWT, MoeActivation kAct, bool kEmitNvfp4>
__global__ void __launch_bounds__((kWT * kWF) * 32, (kWT == 1 ? 2 : 1))
    moe_w4a4_gate_up_kernel(const __grid_constant__ MoeW4A4GateUpArgs p) {
    pdl_wait();

    if constexpr (kEmitNvfp4) {
        if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) {
            *p.d_s_global_mid = p.fixed_mid_global_scale;
        }
    }

    const int blk_idx = static_cast<int>(blockIdx.y);
    if (blk_idx >= *p.d_num_blocks) {
        pdl_launch_dependents();
        return;
    }

    constexpr int kThreads = (kWT * kWF) * 32;
    constexpr uint32_t kASz = static_cast<uint32_t>(kBM * kRowBytes);
    constexpr uint32_t kWSz = static_cast<uint32_t>(kBF * kRowBytes);
    constexpr uint32_t kSfaSz = static_cast<uint32_t>(kBM * kTileKSteps * 4);
    constexpr uint32_t kSfwSz = static_cast<uint32_t>(kTileKSteps * 512);
    constexpr uint32_t kStageBytes = kASz + (2U * kWSz) + kSfaSz + (2U * kSfwSz);

    __shared__ int32_t s_tok_idx[kBM];
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int e = p.blk_expert_ids[blk_idx];
    const int sorted_base = p.blk_sorted_bases[blk_idx];
    const int m_cnt = p.blk_m_counts[blk_idx];

    if (tid < kBM) {
        s_tok_idx[tid] = (tid < m_cnt) ? (p.sorted_token_ids[sorted_base + tid] / p.top_k) : -1;
    }
    __syncthreads();

    const uint8_t* blob = resolve_expert_blob(p.experts, e);
    if (blob == nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int col0 = static_cast<int>(blockIdx.x) * kBF;
    const int half_h = p.hidden >> 1;
    const int h_sf_tiles = p.hidden >> 6;
    const size_t w_row_off = static_cast<size_t>(col0) * static_cast<size_t>(half_h);
    const size_t sf_row_off =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(h_sf_tiles) * 512ULL;

    const uint8_t* wg_base = blob + p.experts.gate_codes_offset + w_row_off;
    const uint8_t* wu_base = blob + p.experts.up_codes_offset + w_row_off;
    const uint8_t* sfg_base = blob + p.experts.gate_scales_offset + sf_row_off;
    const uint8_t* sfu_base = blob + p.experts.up_scales_offset + sf_row_off;

    auto issue_stage = [&](int kt, int st) {
        uint8_t* dst = smem + (static_cast<size_t>(st) * kStageBytes);
        uint8_t* a_dst = dst;
        uint8_t* wg_dst = a_dst + kASz;
        uint8_t* wu_dst = wg_dst + kWSz;
        uint8_t* sfa_dst = wu_dst + kWSz;
        uint8_t* sfg_dst = sfa_dst + kSfaSz;
        uint8_t* sfu_dst = sfg_dst + kSfwSz;

        const int k_byte = kt * kRowBytes;
        const int k_sf = kt * kTileKSteps;

#pragma unroll
        for (int idx = tid; idx < kBM * 4; idx += kThreads) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_swz = c16 ^ ((r >> 1) & 3);
            const int tok = s_tok_idx[r];
            const int tok_safe = (tok >= 0) ? tok : 0;
            const int src_bytes = (tok >= 0) ? 16 : 0;
            cp_async_cg16_z(a_dst + (r * kRowBytes) + (c16_swz << 4),
                            p.x_codes +
                                (static_cast<size_t>(tok_safe) * static_cast<size_t>(half_h)) +
                                k_byte + (c16 << 4),
                            src_bytes);
        }

#pragma unroll
        for (int idx = tid; idx < kBF * 4; idx += kThreads) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_swz = c16 ^ ((r >> 1) & 3);
            const size_t d_off = static_cast<size_t>((r * kRowBytes) + (c16_swz << 4));
            const size_t s_off = (static_cast<size_t>(r) * static_cast<size_t>(half_h)) +
                                 static_cast<size_t>(k_byte + (c16 << 4));
            cp_async_cg16(wg_dst + d_off, wg_base + s_off);
            cp_async_cg16(wu_dst + d_off, wu_base + s_off);
        }

        if (tid < kBM) {
            const int tok = s_tok_idx[tid];
            const int tok_safe = (tok >= 0) ? tok : 0;
            const int src_bytes = (tok >= 0) ? 8 : 0;
            cp_async_ca8_z(sfa_dst + (tid * 8),
                           p.x_scales_u32 +
                               (static_cast<size_t>(tok_safe) * static_cast<size_t>(h_sf_tiles)) +
                               k_sf,
                           src_bytes);
        }

        if (tid < 64) {
            const size_t sf_off =
                (static_cast<size_t>(k_sf) * 512ULL) + (static_cast<size_t>(tid) * 16ULL);
            cp_async_ca16(sfg_dst + (tid * 16), sfg_base + sf_off);
        } else if (tid < 128) {
            const int l = tid - 64;
            const size_t sf_off =
                (static_cast<size_t>(k_sf) * 512ULL) + (static_cast<size_t>(l) * 16ULL);
            cp_async_ca16(sfu_dst + (l * 16), sfu_base + sf_off);
        }
        cp_commit();
    };

    issue_stage(0, 0);

    const uint32_t base_s = smem_u32(smem);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk = warp / kWF;
    const int wfn = warp % kWF;

    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int r32 = (lane >> 2) + ((lane & 3) << 3);

    const int a_warp_row = (wtk * kWM) + a_row;
    const int b_warp_row = (wfn * kWCols) + b_row;
    const uint32_t a_off = base_s + static_cast<uint32_t>(a_warp_row * kRowBytes);
    const uint32_t wg_off = base_s + kASz + static_cast<uint32_t>(b_warp_row * kRowBytes);
    const uint32_t wu_off = base_s + kASz + kWSz + static_cast<uint32_t>(b_warp_row * kRowBytes);
    const uint32_t a_swz = static_cast<uint32_t>(((a_warp_row >> 1) & 3) << 4);
    const uint32_t b_swz = static_cast<uint32_t>(((b_warp_row >> 1) & 3) << 4);

    const uint32_t sfa_off =
        base_s + kASz + (2U * kWSz) + static_cast<uint32_t>(((wtk * kWM) + r32) * 8);
    const uint32_t sfg_off =
        base_s + kASz + (2U * kWSz) + kSfaSz + static_cast<uint32_t>((r32 << 4) + (wfn << 2));
    const uint32_t sfu_off = sfg_off + kSfwSz;

    float acc_g[kMT][kMF][4];
    float acc_u[kMT][kMF][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int mf = 0; mf < kMF; ++mf) {
            acc_g[mt][mf][0] = 0.0F;
            acc_g[mt][mf][1] = 0.0F;
            acc_g[mt][mf][2] = 0.0F;
            acc_g[mt][mf][3] = 0.0F;
            acc_u[mt][mf][0] = 0.0F;
            acc_u[mt][mf][1] = 0.0F;
            acc_u[mt][mf][2] = 0.0F;
            acc_u[mt][mf][3] = 0.0F;
        }
    }

    for (int kt = 0; kt < p.k_tiles; ++kt) {
        if (kt + 1 < p.k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
        } else {
            cp_commit();
        }
        cp_wait<1>();
        __syncthreads();

        const uint32_t st_off = static_cast<uint32_t>(kt & 1) * kStageBytes;
        const uint32_t as_st = a_off + st_off;
        const uint32_t wgs_st = wg_off + st_off;
        const uint32_t wus_st = wu_off + st_off;
        const uint32_t sfa_st = sfa_off + st_off;
        const uint32_t sfg_st = sfg_off + st_off;
        const uint32_t sfu_st = sfu_off + st_off;

#pragma unroll
        for (int ks = 0; ks < kTileKSteps; ++ks) {
            const uint32_t a_col_swz = static_cast<uint32_t>((ks * 32) + a_col) ^ a_swz;
            const uint32_t b_col_swz = static_cast<uint32_t>((ks * 32) + b_col) ^ b_swz;

            uint32_t af0 = 0U;
            uint32_t af1 = 0U;
            uint32_t af2 = 0U;
            uint32_t af3 = 0U;
            uint32_t af4 = 0U;
            uint32_t af5 = 0U;
            uint32_t af6 = 0U;
            uint32_t af7 = 0U;
            ldmatrix_x4(af0, af1, af2, af3, as_st + a_col_swz);
            ldmatrix_x4(af4, af5, af6, af7,
                        as_st + static_cast<uint32_t>(16 * kRowBytes) + a_col_swz);

            const uint32_t sfa = lds_u32(sfa_st + static_cast<uint32_t>(ks * 4));
            const uint32_t sfg = lds_u32(sfg_st + static_cast<uint32_t>(ks * 512));
            const uint32_t sfu = lds_u32(sfu_st + static_cast<uint32_t>(ks * 512));

            uint32_t bg0 = 0U;
            uint32_t bg1 = 0U;
            uint32_t bg2 = 0U;
            uint32_t bg3 = 0U;
            uint32_t bu0 = 0U;
            uint32_t bu1 = 0U;
            uint32_t bu2 = 0U;
            uint32_t bu3 = 0U;
            ldmatrix_x4(bg0, bg1, bg2, bg3, wgs_st + b_col_swz);
            ldmatrix_x4(bu0, bu1, bu2, bu3, wus_st + b_col_swz);

            mma_m16n8k64_nvfp4<0, 0>(acc_g[0][0][0], acc_g[0][0][1], acc_g[0][0][2], acc_g[0][0][3],
                                     af0, af1, af2, af3, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<0, 1>(acc_g[0][1][0], acc_g[0][1][1], acc_g[0][1][2], acc_g[0][1][3],
                                     af0, af1, af2, af3, bg2, bg3, sfa, sfg);
            mma_m16n8k64_nvfp4<1, 0>(acc_g[1][0][0], acc_g[1][0][1], acc_g[1][0][2], acc_g[1][0][3],
                                     af4, af5, af6, af7, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<1, 1>(acc_g[1][1][0], acc_g[1][1][1], acc_g[1][1][2], acc_g[1][1][3],
                                     af4, af5, af6, af7, bg2, bg3, sfa, sfg);
            ldmatrix_x4(bg0, bg1, bg2, bg3,
                        wgs_st + static_cast<uint32_t>(16 * kRowBytes) + b_col_swz);

            mma_m16n8k64_nvfp4<0, 0>(acc_u[0][0][0], acc_u[0][0][1], acc_u[0][0][2], acc_u[0][0][3],
                                     af0, af1, af2, af3, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<0, 1>(acc_u[0][1][0], acc_u[0][1][1], acc_u[0][1][2], acc_u[0][1][3],
                                     af0, af1, af2, af3, bu2, bu3, sfa, sfu);
            mma_m16n8k64_nvfp4<1, 0>(acc_u[1][0][0], acc_u[1][0][1], acc_u[1][0][2], acc_u[1][0][3],
                                     af4, af5, af6, af7, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<1, 1>(acc_u[1][1][0], acc_u[1][1][1], acc_u[1][1][2], acc_u[1][1][3],
                                     af4, af5, af6, af7, bu2, bu3, sfa, sfu);
            ldmatrix_x4(bu0, bu1, bu2, bu3,
                        wus_st + static_cast<uint32_t>(16 * kRowBytes) + b_col_swz);

            mma_m16n8k64_nvfp4<0, 2>(acc_g[0][2][0], acc_g[0][2][1], acc_g[0][2][2], acc_g[0][2][3],
                                     af0, af1, af2, af3, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<0, 3>(acc_g[0][3][0], acc_g[0][3][1], acc_g[0][3][2], acc_g[0][3][3],
                                     af0, af1, af2, af3, bg2, bg3, sfa, sfg);
            mma_m16n8k64_nvfp4<1, 2>(acc_g[1][2][0], acc_g[1][2][1], acc_g[1][2][2], acc_g[1][2][3],
                                     af4, af5, af6, af7, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<1, 3>(acc_g[1][3][0], acc_g[1][3][1], acc_g[1][3][2], acc_g[1][3][3],
                                     af4, af5, af6, af7, bg2, bg3, sfa, sfg);

            mma_m16n8k64_nvfp4<0, 2>(acc_u[0][2][0], acc_u[0][2][1], acc_u[0][2][2], acc_u[0][2][3],
                                     af0, af1, af2, af3, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<0, 3>(acc_u[0][3][0], acc_u[0][3][1], acc_u[0][3][2], acc_u[0][3][3],
                                     af0, af1, af2, af3, bu2, bu3, sfa, sfu);
            mma_m16n8k64_nvfp4<1, 2>(acc_u[1][2][0], acc_u[1][2][1], acc_u[1][2][2], acc_u[1][2][3],
                                     af4, af5, af6, af7, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<1, 3>(acc_u[1][3][0], acc_u[1][3][1], acc_u[1][3][2], acc_u[1][3][3],
                                     af4, af5, af6, af7, bu2, bu3, sfa, sfu);
        }
        __syncthreads();
    }
    cp_wait<0>();

    // Distinct per-expert global scales applied separately to gate and up in FP32.
    const float s_global_a = *p.d_s_global_a;
    const float alpha_g = p.experts.d_experts_scales[(e * 3) + 0] * s_global_a;
    const float alpha_u = p.experts.d_experts_scales[(e * 3) + 1] * s_global_a;
    const int g_row = lane >> 2;
    const int c2 = 2 * (lane & 3);
    const size_t blk_row_base = static_cast<size_t>(blk_idx) * static_cast<size_t>(kBM);

    if constexpr (!kEmitNvfp4) {
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int r0 = (wtk * kWM) + (mt * 16) + g_row;
            const int r1 = r0 + 8;
#pragma unroll
            for (int mf = 0; mf < kMF; ++mf) {
                const int c = col0 + (wfn * kWCols) + (mf * 8) + c2;
                if (r0 < m_cnt) {
                    const float y0 =
                        apply_act_f32<kAct>(acc_g[mt][mf][0] * alpha_g, acc_u[mt][mf][0] * alpha_u);
                    const float y1 =
                        apply_act_f32<kAct>(acc_g[mt][mf][1] * alpha_g, acc_u[mt][mf][1] * alpha_u);
                    *reinterpret_cast<__nv_bfloat162*>(
                        p.inter_bf16 +
                        ((blk_row_base + static_cast<size_t>(r0)) * static_cast<size_t>(p.inter)) +
                        c) = __floats2bfloat162_rn(y0, y1);
                }
                if (r1 < m_cnt) {
                    const float y2 =
                        apply_act_f32<kAct>(acc_g[mt][mf][2] * alpha_g, acc_u[mt][mf][2] * alpha_u);
                    const float y3 =
                        apply_act_f32<kAct>(acc_g[mt][mf][3] * alpha_g, acc_u[mt][mf][3] * alpha_u);
                    *reinterpret_cast<__nv_bfloat162*>(
                        p.inter_bf16 +
                        ((blk_row_base + static_cast<size_t>(r1)) * static_cast<size_t>(p.inter)) +
                        c) = __floats2bfloat162_rn(y2, y3);
                }
            }
        }
    } else {
        const auto i_groups = static_cast<uint64_t>(p.inter >> 4);
        const auto kg_base = static_cast<uint64_t>((col0 + (wfn * kWCols)) >> 4);
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int r0 = (wtk * kWM) + (mt * 16) + g_row;
            const int r1 = r0 + 8;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int mf0 = pair * 2;
                const int mf1 = mf0 + 1;
                const uint64_t kg = kg_base + static_cast<uint64_t>(pair);

                const float y00 =
                    apply_act_f32<kAct>(acc_g[mt][mf0][0] * alpha_g, acc_u[mt][mf0][0] * alpha_u);
                const float y01 =
                    apply_act_f32<kAct>(acc_g[mt][mf0][1] * alpha_g, acc_u[mt][mf0][1] * alpha_u);
                const float y02 =
                    apply_act_f32<kAct>(acc_g[mt][mf1][0] * alpha_g, acc_u[mt][mf1][0] * alpha_u);
                const float y03 =
                    apply_act_f32<kAct>(acc_g[mt][mf1][1] * alpha_g, acc_u[mt][mf1][1] * alpha_u);
                quantize_store_g16_4lanes_block(y00, y01, y02, y03, lane, r0, m_cnt, blk_row_base,
                                                kg, i_groups, p.fixed_mid_global_scale, p.mid_codes,
                                                p.mid_scales);

                const float y10 =
                    apply_act_f32<kAct>(acc_g[mt][mf0][2] * alpha_g, acc_u[mt][mf0][2] * alpha_u);
                const float y11 =
                    apply_act_f32<kAct>(acc_g[mt][mf0][3] * alpha_g, acc_u[mt][mf0][3] * alpha_u);
                const float y12 =
                    apply_act_f32<kAct>(acc_g[mt][mf1][2] * alpha_g, acc_u[mt][mf1][2] * alpha_u);
                const float y13 =
                    apply_act_f32<kAct>(acc_g[mt][mf1][3] * alpha_g, acc_u[mt][mf1][3] * alpha_u);
                quantize_store_g16_4lanes_block(y10, y11, y12, y13, lane, r1, m_cnt, blk_row_base,
                                                kg, i_groups, p.fixed_mid_global_scale, p.mid_codes,
                                                p.mid_scales);
            }
        }
    }

    pdl_launch_dependents();
}

// Pass 2 grouped sm_120a OMMA.SF down_proj kernel (shared by Gate C C1 and C2). Applies
// s_down[e] * s_global_mid and scatters [M * top_k, H] per-slot BF16 outputs.
template <int kBM, int kWT>
__global__ void __launch_bounds__((kWT * kWF) * 32, (kWT == 1 ? 2 : 1))
    moe_w4a4_down_kernel(const __grid_constant__ MoeW4A4DownArgs p) {
    pdl_wait();

    const int blk_idx = static_cast<int>(blockIdx.y);
    if (blk_idx >= *p.d_num_blocks) {
        pdl_launch_dependents();
        return;
    }

    constexpr int kThreads = (kWT * kWF) * 32;
    constexpr uint32_t kASz = static_cast<uint32_t>(kBM * kRowBytes);
    constexpr uint32_t kWSz = static_cast<uint32_t>(kBN * kRowBytes);
    constexpr uint32_t kSfaSz = static_cast<uint32_t>(kBM * kTileKSteps * 4);
    constexpr uint32_t kSfwSz = static_cast<uint32_t>(kTileKSteps * 512);
    constexpr uint32_t kStageBytes = kASz + kWSz + kSfaSz + kSfwSz;

    __shared__ int32_t s_pair_idx[kBM];
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int e = p.blk_expert_ids[blk_idx];
    const int sorted_base = p.blk_sorted_bases[blk_idx];
    const int m_cnt = p.blk_m_counts[blk_idx];

    if (tid < kBM) {
        s_pair_idx[tid] = (tid < m_cnt) ? p.sorted_token_ids[sorted_base + tid] : 0;
    }
    __syncthreads();

    const uint8_t* blob = resolve_expert_blob(p.experts, e);
    if (blob == nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int col0 = static_cast<int>(blockIdx.x) * kBN;
    const int half_i = p.inter >> 1;
    const int i_sf_tiles = p.inter >> 6;
    const size_t blk_row_base = static_cast<size_t>(blk_idx) * static_cast<size_t>(kBM);

    const uint8_t* a_blk_codes = p.mid_codes + (blk_row_base * static_cast<size_t>(half_i));
    const uint32_t* a_blk_scales =
        p.mid_scales_u32 + (blk_row_base * static_cast<size_t>(i_sf_tiles));
    const uint8_t* w_base = blob + p.experts.down_codes_offset +
                            (static_cast<size_t>(col0) * static_cast<size_t>(half_i));
    const uint8_t* sfw_base =
        blob + p.experts.down_scales_offset +
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(i_sf_tiles) * 512ULL);

    auto issue_stage = [&](int kt, int st) {
        uint8_t* dst = smem + (static_cast<size_t>(st) * kStageBytes);
        uint8_t* a_dst = dst;
        uint8_t* w_dst = a_dst + kASz;
        uint8_t* sfa_dst = w_dst + kWSz;
        uint8_t* sfw_dst = sfa_dst + kSfaSz;

        const int k_byte = kt * kRowBytes;
        const int k_sf = kt * kTileKSteps;

#pragma unroll
        for (int idx = tid; idx < kBM * 4; idx += kThreads) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_swz = c16 ^ ((r >> 1) & 3);
            const int r_safe = (r < m_cnt) ? r : 0;
            const int src_bytes = (r < m_cnt) ? 16 : 0;
            cp_async_cg16_z(a_dst + (r * kRowBytes) + (c16_swz << 4),
                            a_blk_codes +
                                (static_cast<size_t>(r_safe) * static_cast<size_t>(half_i)) +
                                k_byte + (c16 << 4),
                            src_bytes);
        }

#pragma unroll
        for (int idx = tid; idx < kBN * 4; idx += kThreads) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_swz = c16 ^ ((r >> 1) & 3);
            cp_async_cg16(w_dst + (r * kRowBytes) + (c16_swz << 4),
                          w_base + (static_cast<size_t>(r) * static_cast<size_t>(half_i)) + k_byte +
                              (c16 << 4));
        }

        if (tid < kBM) {
            const int r_safe = (tid < m_cnt) ? tid : 0;
            const int src_bytes = (tid < m_cnt) ? 8 : 0;
            cp_async_ca8_z(sfa_dst + (tid * 8),
                           a_blk_scales +
                               (static_cast<size_t>(r_safe) * static_cast<size_t>(i_sf_tiles)) +
                               k_sf,
                           src_bytes);
        }

        if (tid < 64) {
            const size_t sf_off =
                (static_cast<size_t>(k_sf) * 512ULL) + (static_cast<size_t>(tid) * 16ULL);
            cp_async_ca16(sfw_dst + (tid * 16), sfw_base + sf_off);
        }
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < kDownStages - 1; ++s) {
        if (s < p.k_tiles) {
            issue_stage(s, s);
        } else {
            cp_commit();
        }
    }

    const uint32_t base_s = smem_u32(smem);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk = warp / kWF;
    const int wfn = warp % kWF;

    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int r32 = (lane >> 2) + ((lane & 3) << 3);

    const int a_warp_row = (wtk * kWM) + a_row;
    const int b_warp_row = (wfn * kWCols) + b_row;
    const uint32_t a_off = base_s + static_cast<uint32_t>(a_warp_row * kRowBytes);
    const uint32_t w_off = base_s + kASz + static_cast<uint32_t>(b_warp_row * kRowBytes);
    const uint32_t a_swz = static_cast<uint32_t>(((a_warp_row >> 1) & 3) << 4);
    const uint32_t b_swz = static_cast<uint32_t>(((b_warp_row >> 1) & 3) << 4);

    const uint32_t sfa_off = base_s + kASz + kWSz + static_cast<uint32_t>(((wtk * kWM) + r32) * 8);
    const uint32_t sfw_off =
        base_s + kASz + kWSz + kSfaSz + static_cast<uint32_t>((r32 << 4) + (wfn << 2));

    float acc[kMT][kMF][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int mf = 0; mf < kMF; ++mf) {
            acc[mt][mf][0] = 0.0F;
            acc[mt][mf][1] = 0.0F;
            acc[mt][mf][2] = 0.0F;
            acc[mt][mf][3] = 0.0F;
        }
    }

    for (int kt = 0; kt < p.k_tiles; ++kt) {
        if (kt + kDownStages - 1 < p.k_tiles) {
            issue_stage(kt + kDownStages - 1, (kt + kDownStages - 1) % kDownStages);
        } else {
            cp_commit();
        }
        cp_wait<kDownStages - 1>();
        __syncthreads();

        const uint32_t st_off = static_cast<uint32_t>(kt % kDownStages) * kStageBytes;
        const uint32_t as_st = a_off + st_off;
        const uint32_t ws_st = w_off + st_off;
        const uint32_t sfa_st = sfa_off + st_off;
        const uint32_t sfw_st = sfw_off + st_off;

#pragma unroll
        for (int ks = 0; ks < kTileKSteps; ++ks) {
            const uint32_t a_col_swz = static_cast<uint32_t>((ks * 32) + a_col) ^ a_swz;
            const uint32_t b_col_swz = static_cast<uint32_t>((ks * 32) + b_col) ^ b_swz;

            uint32_t af0 = 0U;
            uint32_t af1 = 0U;
            uint32_t af2 = 0U;
            uint32_t af3 = 0U;
            uint32_t af4 = 0U;
            uint32_t af5 = 0U;
            uint32_t af6 = 0U;
            uint32_t af7 = 0U;
            ldmatrix_x4(af0, af1, af2, af3, as_st + a_col_swz);
            ldmatrix_x4(af4, af5, af6, af7,
                        as_st + static_cast<uint32_t>(16 * kRowBytes) + a_col_swz);

            const uint32_t sfa = lds_u32(sfa_st + static_cast<uint32_t>(ks * 4));
            const uint32_t sfw = lds_u32(sfw_st + static_cast<uint32_t>(ks * 512));

            uint32_t b0 = 0U;
            uint32_t b1 = 0U;
            uint32_t b2 = 0U;
            uint32_t b3 = 0U;
            ldmatrix_x4(b0, b1, b2, b3, ws_st + b_col_swz);

            mma_m16n8k64_nvfp4<0, 0>(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0,
                                     af1, af2, af3, b0, b1, sfa, sfw);
            mma_m16n8k64_nvfp4<0, 1>(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0,
                                     af1, af2, af3, b2, b3, sfa, sfw);
            mma_m16n8k64_nvfp4<1, 0>(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af4,
                                     af5, af6, af7, b0, b1, sfa, sfw);
            mma_m16n8k64_nvfp4<1, 1>(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af4,
                                     af5, af6, af7, b2, b3, sfa, sfw);

            ldmatrix_x4(b0, b1, b2, b3, ws_st + static_cast<uint32_t>(16 * kRowBytes) + b_col_swz);
            mma_m16n8k64_nvfp4<0, 2>(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], af0,
                                     af1, af2, af3, b0, b1, sfa, sfw);
            mma_m16n8k64_nvfp4<0, 3>(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], af0,
                                     af1, af2, af3, b2, b3, sfa, sfw);
            mma_m16n8k64_nvfp4<1, 2>(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], af4,
                                     af5, af6, af7, b0, b1, sfa, sfw);
            mma_m16n8k64_nvfp4<1, 3>(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], af4,
                                     af5, af6, af7, b2, b3, sfa, sfw);
        }
        __syncthreads();
    }
    cp_wait<0>();

    const float alpha = p.experts.d_experts_scales[(e * 3) + 2] * (*p.d_s_global_mid);
    const int g_row = lane >> 2;
    const int c2 = 2 * (lane & 3);

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r0 = (wtk * kWM) + (mt * 16) + g_row;
        const int r1 = r0 + 8;
        const size_t pair0_off =
            (r0 < m_cnt) ? (static_cast<size_t>(s_pair_idx[r0]) * static_cast<size_t>(p.hidden))
                         : 0U;
        const size_t pair1_off =
            (r1 < m_cnt) ? (static_cast<size_t>(s_pair_idx[r1]) * static_cast<size_t>(p.hidden))
                         : 0U;
#pragma unroll
        for (int mf = 0; mf < kMF; ++mf) {
            const int c = col0 + (wfn * kWCols) + (mf * 8) + c2;
            if (r0 < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(p.slot_out_bf16 + pair0_off + c) =
                    __floats2bfloat162_rn(acc[mt][mf][0] * alpha, acc[mt][mf][1] * alpha);
            }
            if (r1 < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(p.slot_out_bf16 + pair1_off + c) =
                    __floats2bfloat162_rn(acc[mt][mf][2] * alpha, acc[mt][mf][3] * alpha);
            }
        }
    }

    pdl_launch_dependents();
}

template <int kBM, int kWT> [[nodiscard]] warp_status_t prepare_block_m() noexcept {
    constexpr size_t kGuSmem = gate_up_smem_bytes<kBM>();
    constexpr size_t kDnSmem = down_smem_bytes<kBM>();
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_w4a4_gate_up_kernel<kBM, kWT, MoeActivation::SwiGlu, false>, kGuSmem);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_w4a4_gate_up_kernel<kBM, kWT, MoeActivation::SwiGlu, true>, kGuSmem);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_w4a4_gate_up_kernel<kBM, kWT, MoeActivation::GeGlu, false>, kGuSmem);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_w4a4_gate_up_kernel<kBM, kWT, MoeActivation::GeGlu, true>, kGuSmem);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(moe_w4a4_down_kernel<kBM, kWT>, kDnSmem);
}

template <int kBM, int kWT, MoeActivation kAct, bool kEmitNvfp4>
[[nodiscard]] warp_status_t
launch_grouped_impl(const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts,
                    const MoeAlignWorkspace& ws, __nv_bfloat16* slot_out_bf16,
                    const MoeNvfp4GroupedScratchLayout& lay, void* scratch, int64_t m,
                    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts,
                    int32_t top_k, bool only_large_experts, float fixed_mid_global_scale,
                    float fixed_input_global_scale, cudaStream_t stream) noexcept {
    auto* base = static_cast<uint8_t*>(scratch);
    auto* blk_expert_ids = reinterpret_cast<int32_t*>(base + lay.blk_expert_ids_offset);
    auto* blk_sorted_bases = reinterpret_cast<int32_t*>(base + lay.blk_sorted_bases_offset);
    auto* blk_m_counts = reinterpret_cast<int32_t*>(base + lay.blk_m_counts_offset);
    auto* d_num_blocks = reinterpret_cast<int32_t*>(base + lay.num_blocks_offset);
    auto* amax_scratch = reinterpret_cast<float*>(base + lay.amax_scratch_offset);
    auto* d_s_global_a = reinterpret_cast<float*>(base + lay.s_global_a_offset);
    auto* d_s_global_mid = reinterpret_cast<float*>(base + lay.s_global_mid_offset);
    uint8_t* x_codes = base + lay.x_codes_offset;
    uint8_t* x_scales = base + lay.x_scales_offset;
    uint8_t* mid_codes = base + lay.mid_codes_offset;
    uint8_t* mid_scales = base + lay.mid_scales_offset;
    __nv_bfloat16* inter_bf16 =
        kEmitNvfp4 ? nullptr : reinterpret_cast<__nv_bfloat16*>(base + lay.inter_bf16_offset);

    // Step 1: Build compact kBM-row active block worklist on device.
    if (const warp_status_t wl_st =
            launch_pdl(moe_w4a4_build_worklist_kernel<kBM>, dim3(1U), dim3(kWorklistThreads), 0U,
                       stream, experts, ws, static_cast<int>(num_experts), only_large_experts,
                       blk_expert_ids, blk_sorted_bases, blk_m_counts, d_num_blocks);
        wl_st != WARP_OK) {
        return wl_st;
    }

    // Step 2: Quantize [M, H] BF16 activations once into compact row-major E2M1 + UE4M3 <= 0x7E.
    const auto u_m = static_cast<uint64_t>(m);
    const auto u_h = static_cast<uint64_t>(hidden_size);
    const uint64_t total_x_groups = (u_m * u_h) >> 4U;
    const auto x_quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(
        kMaxGridBlocks, (total_x_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock));
    if (fixed_input_global_scale == 0.0F) {
        const uint64_t n_vecs = (u_m * u_h) >> 3U;
        const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(
            kMaxAmaxBlocks, (n_vecs + static_cast<uint64_t>(kQuantThreads) - 1ULL) /
                                static_cast<uint64_t>(kQuantThreads)));
        if (const warp_status_t am_st =
                launch_pdl(moe_w4a4_amax_dense_kernel, dim3(amax_blocks), dim3(kQuantThreads), 0U,
                           stream, x_bf16, amax_scratch, n_vecs);
            am_st != WARP_OK) {
            return am_st;
        }
        if (const warp_status_t q_st =
                launch_pdl(moe_w4a4_quant_dense_kernel<true>, dim3(x_quant_blocks),
                           dim3(kQuantThreads), 0U, stream, x_bf16, amax_scratch, x_codes, x_scales,
                           d_s_global_a, total_x_groups, amax_blocks, 0.0F);
            q_st != WARP_OK) {
            return q_st;
        }
    } else {
        if (const warp_status_t q_st =
                launch_pdl(moe_w4a4_quant_dense_kernel<false>, dim3(x_quant_blocks),
                           dim3(kQuantThreads), 0U, stream, x_bf16, nullptr, x_codes, x_scales,
                           d_s_global_a, total_x_groups, 0U, fixed_input_global_scale);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    // Step 3: Pass 1 grouped OMMA.SF gate_up + SwiGLU/GeGLU -> BF16 (C1) or NVFP4 (C2).
    const MoeW4A4GateUpArgs gu_args{
        .experts = experts,
        .x_codes = x_codes,
        .x_scales_u32 = reinterpret_cast<const uint32_t*>(x_scales),
        .d_s_global_a = d_s_global_a,
        .sorted_token_ids = ws.sorted_token_ids,
        .blk_expert_ids = blk_expert_ids,
        .blk_sorted_bases = blk_sorted_bases,
        .blk_m_counts = blk_m_counts,
        .d_num_blocks = d_num_blocks,
        .inter_bf16 = inter_bf16,
        .mid_codes = mid_codes,
        .mid_scales = mid_scales,
        .d_s_global_mid = d_s_global_mid,
        .fixed_mid_global_scale = fixed_mid_global_scale,
        .inter = static_cast<int>(intermediate_size),
        .hidden = static_cast<int>(hidden_size),
        .top_k = static_cast<int>(top_k),
        .k_tiles = static_cast<int>(hidden_size / static_cast<int64_t>(kTileK)),
    };

    constexpr uint32_t kGemmThreads = static_cast<uint32_t>((kWT * kWF) * 32);
    const dim3 gu_grid(static_cast<uint32_t>(intermediate_size / static_cast<int64_t>(kBF)),
                       static_cast<uint32_t>(lay.max_blocks));
    if (const warp_status_t gu_st =
            launch_pdl(moe_w4a4_gate_up_kernel<kBM, kWT, kAct, kEmitNvfp4>, gu_grid,
                       dim3(kGemmThreads), gate_up_smem_bytes<kBM>(), stream, gu_args);
        gu_st != WARP_OK) {
        return gu_st;
    }

    // Step 3.5 (C1 only): Quantize block-packed BF16 intermediate -> NVFP4 codes + UE4M3 <= 0x7E.
    if constexpr (!kEmitNvfp4) {
        const auto amax_blocks = static_cast<uint32_t>(
            std::min<int64_t>(static_cast<int64_t>(kMaxAmaxBlocks), lay.max_blocks));
        if (const warp_status_t am_st =
                launch_pdl(moe_w4a4_amax_blocks_kernel<kBM>, dim3(amax_blocks), dim3(kQuantThreads),
                           0U, stream, inter_bf16, blk_m_counts, d_num_blocks, amax_scratch,
                           static_cast<int>(intermediate_size));
            am_st != WARP_OK) {
            return am_st;
        }
        if (const warp_status_t q_st = launch_pdl(
                moe_w4a4_quant_blocks_kernel<kBM>, dim3(static_cast<uint32_t>(lay.max_blocks)),
                dim3(kQuantThreads), 0U, stream, inter_bf16, amax_scratch, blk_m_counts,
                d_num_blocks, mid_codes, mid_scales, d_s_global_mid,
                static_cast<int>(intermediate_size), amax_blocks);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    // Step 4: Pass 2 grouped OMMA.SF down_proj -> [M * top_k, H] per-slot BF16 scatter.
    const MoeW4A4DownArgs dn_args{
        .experts = experts,
        .mid_codes = mid_codes,
        .mid_scales_u32 = reinterpret_cast<const uint32_t*>(mid_scales),
        .d_s_global_mid = d_s_global_mid,
        .sorted_token_ids = ws.sorted_token_ids,
        .blk_expert_ids = blk_expert_ids,
        .blk_sorted_bases = blk_sorted_bases,
        .blk_m_counts = blk_m_counts,
        .d_num_blocks = d_num_blocks,
        .slot_out_bf16 = slot_out_bf16,
        .hidden = static_cast<int>(hidden_size),
        .inter = static_cast<int>(intermediate_size),
        .k_tiles = static_cast<int>(intermediate_size / static_cast<int64_t>(kTileK)),
    };

    const dim3 dn_grid(static_cast<uint32_t>(hidden_size / static_cast<int64_t>(kBN)),
                       static_cast<uint32_t>(lay.max_blocks));
    return launch_pdl(moe_w4a4_down_kernel<kBM, kWT>, dn_grid, dim3(kGemmThreads),
                      down_smem_bytes<kBM>(), stream, dn_args);
}

template <int kBM, int kWT>
[[nodiscard]] warp_status_t dispatch_act_and_mode(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_out_bf16, const MoeNvfp4GroupedScratchLayout& lay, void* scratch, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    MoeActivation activation, MoeNvfp4GroupedMode mode, bool only_large_experts,
    float fixed_mid_global_scale, float fixed_input_global_scale, cudaStream_t stream) noexcept {
    if (activation == MoeActivation::SwiGlu) {
        if (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) {
            return launch_grouped_impl<kBM, kWT, MoeActivation::SwiGlu, true>(
                x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
                num_experts, top_k, only_large_experts, fixed_mid_global_scale,
                fixed_input_global_scale, stream);
        }
        return launch_grouped_impl<kBM, kWT, MoeActivation::SwiGlu, false>(
            x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
            num_experts, top_k, only_large_experts, 0.0F, fixed_input_global_scale, stream);
    }
    if (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) {
        return launch_grouped_impl<kBM, kWT, MoeActivation::GeGlu, true>(
            x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
            num_experts, top_k, only_large_experts, fixed_mid_global_scale,
            fixed_input_global_scale, stream);
    }
    return launch_grouped_impl<kBM, kWT, MoeActivation::GeGlu, false>(
        x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
        num_experts, top_k, only_large_experts, 0.0F, fixed_input_global_scale, stream);
}

} // namespace

warp_status_t moe_nvfp4_w4a4_grouped_prepare() noexcept {
    if (const warp_status_t st = prepare_block_m<kMoeNvfp4GroupedBlockM32, 1>(); st != WARP_OK) {
        return st;
    }
    return prepare_block_m<kMoeNvfp4GroupedBlockM64, 2>();
}

warp_status_t moe_nvfp4_w4a4_grouped_layer(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_out_bf16, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, MoeNvfp4GroupedMode mode,
    int32_t block_m, bool only_large_experts, void* scratch, size_t scratch_bytes,
    cudaStream_t stream, float fixed_mid_global_scale, float fixed_input_global_scale) noexcept {
    if (x_bf16 == nullptr || slot_out_bf16 == nullptr || !valid_expert_table(experts) ||
        !valid_align_workspace(ws) || !is_aligned(x_bf16, 16U) || !is_aligned(slot_out_bf16, 4U) ||
        (activation != MoeActivation::SwiGlu && activation != MoeActivation::GeGlu) ||
        (mode != MoeNvfp4GroupedMode::Bf16Intermediate &&
         mode != MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ||
        !std::isfinite(fixed_input_global_scale) || fixed_input_global_scale < 0.0F ||
        !std::isfinite(fixed_mid_global_scale) ||
        (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue ? (fixed_mid_global_scale <= 0.0F)
                                                          : (fixed_mid_global_scale < 0.0F)) ||
        scratch == nullptr || !is_aligned(scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeNvfp4GroupedScratchLayout lay = moe_nvfp4_grouped_scratch_layout(
        m, num_experts, top_k, hidden_size, intermediate_size, block_m, mode);
    if (lay.total_bytes == 0U || scratch_bytes < lay.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    if (block_m == kMoeNvfp4GroupedBlockM32) {
        return dispatch_act_and_mode<kMoeNvfp4GroupedBlockM32, 1>(
            x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
            num_experts, top_k, activation, mode, only_large_experts, fixed_mid_global_scale,
            fixed_input_global_scale, stream);
    }
    return dispatch_act_and_mode<kMoeNvfp4GroupedBlockM64, 2>(
        x_bf16, experts, ws, slot_out_bf16, lay, scratch, m, hidden_size, intermediate_size,
        num_experts, top_k, activation, mode, only_large_experts, fixed_mid_global_scale,
        fixed_input_global_scale, stream);
}

} // namespace warp::kernels
