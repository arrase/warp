#include "warp/kernels/moe_nvfp4_gemm.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

constexpr int kRowTile = 64;
constexpr int kG32PerChunk = 8;    // 256 K = 16 * G16 = 128 B contiguous E2M1 bursts
constexpr int kKTilesPerChunk = 4; // 4 * 64 K = 256 K = 4 * 128x4 SfKMajorAtom
constexpr int kChunkK = 256;
constexpr int kTileThreads = 128;
constexpr int kWorklistThreads = 256;
constexpr int kReduceThreads = 64;
constexpr int kWarpSize = 32;
constexpr int kWorklistWarps = kWorklistThreads / kWarpSize;

constexpr int kWeightStageBytes = kRowTile * kG32PerChunk * 16; // 8192 B
constexpr int kScaleStageBytes = kKTilesPerChunk * 32 * 8;      // 1024 B
constexpr int kActStageBytes = kMoeNvfp4TileM * 32 * 16;        // 4096 B

constexpr int kGateUpStages = 2;
constexpr int kGateUpStageBytes = (2 * kWeightStageBytes) + (2 * kScaleStageBytes) + kActStageBytes;
constexpr size_t kGateUpSmemBytes = static_cast<size_t>(kGateUpStages * kGateUpStageBytes);

constexpr int kProjStages = 3;
constexpr int kProjStageBytes = kWeightStageBytes + kScaleStageBytes + kActStageBytes;
constexpr size_t kProjSmemBytes = static_cast<size_t>(kProjStages * kProjStageBytes);

static_assert(kWorklistThreads == kMoeMaxExperts);
static_assert(kGateUpSmemBytes <= kDefaultMaxDynamicSmemBytes);
static_assert(kProjSmemBytes <= kDefaultMaxDynamicSmemBytes);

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
           ws.expert_counts != nullptr && ws.d_small_expert_ids != nullptr &&
           ws.d_num_small_experts != nullptr;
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

// Single-CTA worklist builder packing resident experts into kMoeNvfp4TileM=8-row work items.
__global__ void __launch_bounds__(kWorklistThreads)
    moe_tile_build_worklist_kernel(MoeNvfp4ExpertTable experts, MoeAlignWorkspace ws,
                                   int num_experts, bool only_small_experts,
                                   int32_t* item_expert_ids, int32_t* item_sorted_bases,
                                   int32_t* item_m_counts, int32_t* d_num_items) {
    pdl_wait();

    __shared__ uint8_t s_allowed[kMoeMaxExperts];
    const int tid = static_cast<int>(threadIdx.x);

    if (only_small_experts) {
        s_allowed[tid] = 0U;
        __syncthreads();
        const int n_small = *ws.d_num_small_experts;
        if (tid < n_small) {
            const int e = ws.d_small_expert_ids[tid];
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
    const int n_items = (cnt > 0) ? (((cnt - 1) / kMoeNvfp4TileM) + 1) : 0;

    int total_items = 0;
    const int item_off = block_exclusive_scan_256(n_items, total_items);

    if (tid < num_experts && n_items > 0) {
        const int base_off = ws.expert_offsets[tid];
        for (int j = 0; j < n_items; ++j) {
            const int local_m = j * kMoeNvfp4TileM;
            const int rem = cnt - local_m;
            item_expert_ids[item_off + j] = tid;
            item_sorted_bases[item_off + j] = base_off + local_m;
            item_m_counts[item_off + j] = (rem < kMoeNvfp4TileM) ? rem : kMoeNvfp4TileM;
        }
    }
    if (tid == 0) {
        *d_num_items = total_items;
    }

    pdl_launch_dependents();
}

// Pass 1 Swap-AB m16n8k16 BF16 MMA fused gate_up kernel over NVFP4_PLANES expert blobs.
// Reads gate & up weights with a single shared activation gather per 8-token item. Applies
// s_gate[e] and s_up[e] separately in FP32 and executes SwiGLU/GeGLU directly when ks == 1,
// or stores FP32 partials [ks, total_pairs, 2 * inter] for deterministic ascending-order reduction.
template <MoeActivation kAct, bool kKAligned256>
__global__ void __launch_bounds__(kTileThreads, 2)
    moe_tile_gate_up_kernel(const __nv_bfloat16* x_bf16, MoeNvfp4ExpertTable experts,
                            const int32_t* sorted_token_ids, const int32_t* item_expert_ids,
                            const int32_t* item_sorted_bases, const int32_t* item_m_counts,
                            const int32_t* d_num_items, __nv_bfloat16* inter_bf16, float* partial,
                            int total_pairs, int inter, int k, int top_k, int ks) {
    pdl_wait();

    const int work_idx = static_cast<int>(blockIdx.y);
    if (work_idx >= *d_num_items) {
        pdl_launch_dependents();
        return;
    }

    const int k_g32 = k >> 5;
    const int k_tiles = k >> 6;
    const int half_k = k >> 1;
    const int num_row_tiles = inter / kRowTile;
    const int item = static_cast<int>(blockIdx.x);
    const int tile = item / ks;
    const int slice = item - (tile * ks);

    const int total_steps = (k_g32 + kG32PerChunk - 1) / kG32PerChunk;
    const int steps_per_slice = (total_steps + ks - 1) / ks;
    const int step_start = slice * steps_per_slice;
    const int step_end = min(total_steps, step_start + steps_per_slice);
    const int n_steps = step_end - step_start;
    if (tile >= num_row_tiles || n_steps <= 0) {
        pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_pair_idx[kMoeNvfp4TileM];
    __shared__ int32_t s_tok_idx[kMoeNvfp4TileM];
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int e = item_expert_ids[work_idx];
    const int sorted_base = item_sorted_bases[work_idx];
    const int m_rem = item_m_counts[work_idx];

    if (tid < kMoeNvfp4TileM) {
        const int p = (tid < m_rem) ? sorted_token_ids[sorted_base + tid] : 0;
        s_pair_idx[tid] = p;
        s_tok_idx[tid] = p / top_k;
    }
    __syncthreads();

    const uint8_t* blob = resolve_expert_blob(experts, e);
    if (blob == nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int row0 = tile * kRowTile;
    const int row_tile_128 = tile >> 1;
    const int half_byte_off = (tile & 1) * 8;
    const size_t w_row_off = static_cast<size_t>(row0) * static_cast<size_t>(half_k);
    const size_t s_tile_off =
        static_cast<size_t>(row_tile_128) * static_cast<size_t>(k_tiles) * 512ULL;

    const uint8_t* wg_base = blob + experts.gate_codes_offset + w_row_off;
    const uint8_t* wu_base = blob + experts.up_codes_offset + w_row_off;
    const uint8_t* sg_base = blob + experts.gate_scales_offset + s_tile_off;
    const uint8_t* su_base = blob + experts.up_scales_offset + s_tile_off;

    auto issue_stage = [&](int s_idx, int st) {
        uint8_t* dst = smem + (st * kGateUpStageBytes);
        uint8_t* wg_dst = dst;
        uint8_t* wu_dst = dst + kWeightStageBytes;
        uint8_t* sg_dst = wu_dst + kWeightStageBytes;
        uint8_t* su_dst = sg_dst + kScaleStageBytes;
        uint8_t* a_dst = su_dst + kScaleStageBytes;

        const int kb0 = (step_start + s_idx) * kG32PerChunk;
        const int kt0 = (step_start + s_idx) * kKTilesPerChunk;
        const int k0 = kb0 * 32;

#pragma unroll
        for (int p = tid; p < kRowTile * kG32PerChunk; p += kTileThreads) {
            const int r = p >> 3;
            const int gi = p & 7;
            const int kb_c = kKAligned256 ? (kb0 + gi) : min(kb0 + gi, k_g32 - 1);
            const int gi_s = gi ^ (r & 7);
            const size_t dst_off = static_cast<size_t>(((r * kG32PerChunk) + gi_s) * 16);
            const size_t src_off = (static_cast<size_t>(r) * static_cast<size_t>(half_k)) +
                                   (static_cast<size_t>(kb_c) * 16ULL);
            cp_async_cg16(wg_dst + dst_off, wg_base + src_off);
            cp_async_cg16(wu_dst + dst_off, wu_base + src_off);
        }

        const int kt = tid >> 5;
        const int r32 = tid & 31;
        const int kt_c = kKAligned256 ? (kt0 + kt) : min(kt0 + kt, k_tiles - 1);
        const size_t s_src_off =
            (static_cast<size_t>(kt_c) * 512ULL) + static_cast<size_t>((r32 * 16) + half_byte_off);
        cp_async_ca8(sg_dst + (tid * 8), sg_base + s_src_off);
        cp_async_ca8(su_dst + (tid * 8), su_base + s_src_off);

        const int total_a = m_rem * 32;
        for (int p = tid; p < total_a; p += kTileThreads) {
            const int m_row = p >> 5;
            const int q = p & 31;
            const int gi = q >> 2;
            const int c = q & 3;
            const int k_pos = kKAligned256 ? (k0 + (q * 8)) : min(k0 + (q * 8), k - 8);
            const int tok = s_tok_idx[m_row];
            cp_async_ca16(a_dst + (((((gi * kMoeNvfp4TileM) + m_row) * 4) + c) * 16),
                          x_bf16 + (static_cast<size_t>(tok) * static_cast<size_t>(k)) + k_pos);
        }
        cp_commit();
    };

    issue_stage(0, 0);

    float acc_g[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc_u[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int c_lane = lane & 3;
    const int r0 = (warp * 16) + g_lane;
    const int r1 = r0 + 8;
    const int s_off0 = ((r0 & 31) * 2) + (r0 >> 5);
    const int s_off1 = ((r1 & 31) * 2) + (r1 >> 5);
    const uint32_t scale_prmt = ((c_lane & 2) != 0) ? 0x0031U : 0x0020U;

    for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
        if (s_idx + 1 < n_steps) {
            issue_stage(s_idx + 1, (s_idx + 1) & 1);
        } else {
            cp_commit();
        }
        cp_wait<1>();
        __syncthreads();

        const uint8_t* st_ptr = smem + ((s_idx & 1) * kGateUpStageBytes);
        const uint8_t* wg_st = st_ptr;
        const uint8_t* wu_st = st_ptr + kWeightStageBytes;
        const auto* sg_u32 = reinterpret_cast<const uint32_t*>(wu_st + kWeightStageBytes);
        const auto* su_u32 =
            reinterpret_cast<const uint32_t*>(wu_st + kWeightStageBytes + kScaleStageBytes);
        const auto* a_smem =
            reinterpret_cast<const uint4*>(wu_st + kWeightStageBytes + (2 * kScaleStageBytes));
        const int kt0 = (step_start + s_idx) * kKTilesPerChunk;
        const bool full_step = kKAligned256 || (kt0 + kKTilesPerChunk <= k_tiles);

#pragma unroll
        for (int kt = 0; kt < kKTilesPerChunk; ++kt) {
            if constexpr (!kKAligned256) {
                if (!full_step && (kt0 + kt >= k_tiles)) {
                    break;
                }
            }
            const uint32_t sgw0 = sg_u32[(kt * 64) + s_off0];
            const uint32_t sgw1 = sg_u32[(kt * 64) + s_off1];
            const uint32_t sgb0 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(sgw0, 0U, scale_prmt)));
            const uint32_t sgb1 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(sgw1, 0U, scale_prmt)));

            const uint32_t suw0 = su_u32[(kt * 64) + s_off0];
            const uint32_t suw1 = su_u32[(kt * 64) + s_off1];
            const uint32_t sub0 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(suw0, 0U, scale_prmt)));
            const uint32_t sub1 =
                e4m3x2_to_bf16x2_bits(static_cast<uint16_t>(prmt_u32(suw1, 0U, scale_prmt)));

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gi = (kt * 2) + sub;
                const uint32_t dup_sel = (sub == 0) ? 0x1010U : 0x3232U;
                uint4 xv = {0U, 0U, 0U, 0U};
                if (g_lane < m_rem) {
                    xv = a_smem[(((gi * kMoeNvfp4TileM) + g_lane) * 4) + c_lane];
                }

                const size_t w0_off = static_cast<size_t>(
                    (((r0 * kG32PerChunk) + (gi ^ (r0 & 7))) * 16) + (c_lane * 4));
                const size_t w1_off = static_cast<size_t>(
                    (((r1 * kG32PerChunk) + (gi ^ (r1 & 7))) * 16) + (c_lane * 4));

                // Gate MMA
                {
                    const uint32_t s0_bf16x2 = prmt_u32(sgb0, sgb0, dup_sel);
                    const uint32_t s1_bf16x2 = prmt_u32(sgb1, sgb1, dup_sel);
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wg_st + w0_off);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wg_st + w1_off);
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
                    mma_m16n8k16_bf16(acc_g, mul_bf16x2(u0_0, s0_bf16x2),
                                      mul_bf16x2(u1_0, s1_bf16x2), mul_bf16x2(u0_2, s0_bf16x2),
                                      mul_bf16x2(u1_2, s1_bf16x2), xv.x, xv.z, acc_g);
                    mma_m16n8k16_bf16(acc_g, mul_bf16x2(u0_1, s0_bf16x2),
                                      mul_bf16x2(u1_1, s1_bf16x2), mul_bf16x2(u0_3, s0_bf16x2),
                                      mul_bf16x2(u1_3, s1_bf16x2), xv.y, xv.w, acc_g);
                }

                // Up MMA (reuses xv in registers)
                {
                    const uint32_t s0_bf16x2 = prmt_u32(sub0, sub0, dup_sel);
                    const uint32_t s1_bf16x2 = prmt_u32(sub1, sub1, dup_sel);
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wu_st + w0_off);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wu_st + w1_off);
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
                    mma_m16n8k16_bf16(acc_u, mul_bf16x2(u0_0, s0_bf16x2),
                                      mul_bf16x2(u1_0, s1_bf16x2), mul_bf16x2(u0_2, s0_bf16x2),
                                      mul_bf16x2(u1_2, s1_bf16x2), xv.x, xv.z, acc_u);
                    mma_m16n8k16_bf16(acc_u, mul_bf16x2(u0_1, s0_bf16x2),
                                      mul_bf16x2(u1_1, s1_bf16x2), mul_bf16x2(u0_3, s0_bf16x2),
                                      mul_bf16x2(u1_3, s1_bf16x2), xv.y, xv.w, acc_u);
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    pdl_launch_dependents();

    const int gr0 = row0 + r0;
    const int gr1 = row0 + r1;
    const int m0 = c_lane * 2;
    const int m1 = m0 + 1;

    if (partial == nullptr) {
        const float s_gate = experts.d_experts_scales[(e * 3) + 0];
        const float s_up = experts.d_experts_scales[(e * 3) + 1];
        if (m0 < m_rem) {
            const size_t base0 = static_cast<size_t>(s_pair_idx[m0]) * static_cast<size_t>(inter);
            inter_bf16[base0 + gr0] =
                __float2bfloat16_rn(apply_act_f32<kAct>(acc_g[0] * s_gate, acc_u[0] * s_up));
            inter_bf16[base0 + gr1] =
                __float2bfloat16_rn(apply_act_f32<kAct>(acc_g[2] * s_gate, acc_u[2] * s_up));
        }
        if (m1 < m_rem) {
            const size_t base1 = static_cast<size_t>(s_pair_idx[m1]) * static_cast<size_t>(inter);
            inter_bf16[base1 + gr0] =
                __float2bfloat16_rn(apply_act_f32<kAct>(acc_g[1] * s_gate, acc_u[1] * s_up));
            inter_bf16[base1 + gr1] =
                __float2bfloat16_rn(apply_act_f32<kAct>(acc_g[3] * s_gate, acc_u[3] * s_up));
        }
    } else {
        const size_t row_stride = static_cast<size_t>(2 * inter);
        float* slice_dst =
            partial + (static_cast<size_t>(slice) * static_cast<size_t>(total_pairs) * row_stride);
        if (m0 < m_rem) {
            const size_t base0 = static_cast<size_t>(s_pair_idx[m0]) * row_stride;
            slice_dst[base0 + gr0] = acc_g[0];
            slice_dst[base0 + gr1] = acc_g[2];
            slice_dst[base0 + static_cast<size_t>(inter) + gr0] = acc_u[0];
            slice_dst[base0 + static_cast<size_t>(inter) + gr1] = acc_u[2];
        }
        if (m1 < m_rem) {
            const size_t base1 = static_cast<size_t>(s_pair_idx[m1]) * row_stride;
            slice_dst[base1 + gr0] = acc_g[1];
            slice_dst[base1 + gr1] = acc_g[3];
            slice_dst[base1 + static_cast<size_t>(inter) + gr0] = acc_u[1];
            slice_dst[base1 + static_cast<size_t>(inter) + gr1] = acc_u[3];
        }
    }
}

// Deterministic ascending-order FP32 split-K reduction + distinct {s_gate[e], s_up[e]} + activation.
template <MoeActivation kAct>
__global__ void __launch_bounds__(kReduceThreads)
    moe_tile_gate_up_reduce_kernel(const float* partial, const float* d_experts_scales,
                                   const int32_t* sorted_token_ids, const int32_t* item_expert_ids,
                                   const int32_t* item_sorted_bases, const int32_t* item_m_counts,
                                   const int32_t* d_num_items, __nv_bfloat16* inter_bf16,
                                   int total_pairs, int inter, int ks) {
    pdl_wait();

    const int work_idx = static_cast<int>(blockIdx.y);
    if (work_idx >= *d_num_items) {
        pdl_launch_dependents();
        return;
    }

    const int e = item_expert_ids[work_idx];
    const int sorted_base = item_sorted_bases[work_idx];
    const int m_rem = item_m_counts[work_idx];
    const float s_gate = d_experts_scales[(e * 3) + 0];
    const float s_up = d_experts_scales[(e * 3) + 1];

    const int col = (static_cast<int>(blockIdx.x) * kRowTile) + static_cast<int>(threadIdx.x);
    const size_t row_stride = static_cast<size_t>(2 * inter);
    const size_t slice_stride = static_cast<size_t>(total_pairs) * row_stride;

    for (int r = 0; r < m_rem; ++r) {
        const int pair = sorted_token_ids[sorted_base + r];
        const size_t p_base = (static_cast<size_t>(pair) * row_stride) + static_cast<size_t>(col);
        float sum_g = 0.0F;
        float sum_u = 0.0F;
        for (int s = 0; s < ks; ++s) {
            const size_t s_off = (static_cast<size_t>(s) * slice_stride) + p_base;
            sum_g += partial[s_off];
            sum_u += partial[s_off + static_cast<size_t>(inter)];
        }
        inter_bf16[(static_cast<size_t>(pair) * static_cast<size_t>(inter)) + col] =
            __float2bfloat16_rn(apply_act_f32<kAct>(sum_g * s_gate, sum_u * s_up));
    }

    pdl_launch_dependents();
}

// Single-matrix Swap-AB m16n8k16 BF16 MMA grouped projection kernel (used for Pass 2 down_proj and
// standalone Gate/Up/Down verification). 3-stage cp.async pipelining, zero float atomicAdd.
template <bool kKAligned256>
__global__ void __launch_bounds__(kTileThreads, 2)
    moe_tile_proj_kernel(const __nv_bfloat16* x_bf16, MoeNvfp4ExpertTable experts,
                         const int32_t* sorted_token_ids, const int32_t* item_expert_ids,
                         const int32_t* item_sorted_bases, const int32_t* item_m_counts,
                         const int32_t* d_num_items, __nv_bfloat16* out_bf16, float* partial,
                         int total_pairs, int n, int k, int src_div, int ks, uint64_t codes_offset,
                         uint64_t scales_offset, int scale_idx) {
    pdl_wait();

    const int work_idx = static_cast<int>(blockIdx.y);
    if (work_idx >= *d_num_items) {
        pdl_launch_dependents();
        return;
    }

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
    if (tile >= num_row_tiles || n_steps <= 0) {
        pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_pair_idx[kMoeNvfp4TileM];
    __shared__ int32_t s_src_row[kMoeNvfp4TileM];
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int e = item_expert_ids[work_idx];
    const int sorted_base = item_sorted_bases[work_idx];
    const int m_rem = item_m_counts[work_idx];

    if (tid < kMoeNvfp4TileM) {
        const int p = (tid < m_rem) ? sorted_token_ids[sorted_base + tid] : 0;
        s_pair_idx[tid] = p;
        s_src_row[tid] = (src_div == 1) ? p : (p / src_div);
    }
    __syncthreads();

    const uint8_t* blob = resolve_expert_blob(experts, e);
    if (blob == nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int row0 = tile * kRowTile;
    const int row_tile_128 = tile >> 1;
    const int half_byte_off = (tile & 1) * 8;
    const uint8_t* w_base =
        blob + codes_offset + (static_cast<size_t>(row0) * static_cast<size_t>(half_k));
    const uint8_t* s_base =
        blob + scales_offset +
        (static_cast<size_t>(row_tile_128) * static_cast<size_t>(k_tiles) * 512ULL);

    auto issue_stage = [&](int s_idx, int st) {
        uint8_t* dst = smem + (st * kProjStageBytes);
        uint8_t* s_dst = dst + kWeightStageBytes;
        uint8_t* a_dst = s_dst + kScaleStageBytes;

        const int kb0 = (step_start + s_idx) * kG32PerChunk;
        const int kt0 = (step_start + s_idx) * kKTilesPerChunk;
        const int k0 = kb0 * 32;

#pragma unroll
        for (int p = tid; p < kRowTile * kG32PerChunk; p += kTileThreads) {
            const int r = p >> 3;
            const int gi = p & 7;
            const int kb_c = kKAligned256 ? (kb0 + gi) : min(kb0 + gi, k_g32 - 1);
            const int gi_s = gi ^ (r & 7);
            cp_async_cg16(dst + (((r * kG32PerChunk) + gi_s) * 16),
                          w_base + (static_cast<size_t>(r) * static_cast<size_t>(half_k)) +
                              (static_cast<size_t>(kb_c) * 16ULL));
        }

        const int kt = tid >> 5;
        const int r32 = tid & 31;
        const int kt_c = kKAligned256 ? (kt0 + kt) : min(kt0 + kt, k_tiles - 1);
        cp_async_ca8(s_dst + (tid * 8), s_base + (static_cast<size_t>(kt_c) * 512ULL) +
                                            static_cast<size_t>((r32 * 16) + half_byte_off));

        const int total_a = m_rem * 32;
        for (int p = tid; p < total_a; p += kTileThreads) {
            const int m_row = p >> 5;
            const int q = p & 31;
            const int gi = q >> 2;
            const int c = q & 3;
            const int k_pos = kKAligned256 ? (k0 + (q * 8)) : min(k0 + (q * 8), k - 8);
            const int src_r = s_src_row[m_row];
            cp_async_ca16(a_dst + (((((gi * kMoeNvfp4TileM) + m_row) * 4) + c) * 16),
                          x_bf16 + (static_cast<size_t>(src_r) * static_cast<size_t>(k)) + k_pos);
        }
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < kProjStages - 1; ++s) {
        if (s < n_steps) {
            issue_stage(s, s);
        } else {
            cp_commit();
        }
    }

    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int c_lane = lane & 3;
    const int r0 = (warp * 16) + g_lane;
    const int r1 = r0 + 8;
    const int s_off0 = ((r0 & 31) * 2) + (r0 >> 5);
    const int s_off1 = ((r1 & 31) * 2) + (r1 >> 5);
    const uint32_t scale_prmt = ((c_lane & 2) != 0) ? 0x0031U : 0x0020U;

    for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
        if (s_idx + kProjStages - 1 < n_steps) {
            issue_stage(s_idx + kProjStages - 1, (s_idx + kProjStages - 1) % kProjStages);
        } else {
            cp_commit();
        }
        cp_wait<kProjStages - 1>();
        __syncthreads();

        const uint8_t* st_ptr = smem + ((s_idx % kProjStages) * kProjStageBytes);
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

                uint4 xv = {0U, 0U, 0U, 0U};
                if (g_lane < m_rem) {
                    xv = a_smem[(((gi * kMoeNvfp4TileM) + g_lane) * 4) + c_lane];
                }

                mma_m16n8k16_bf16(acc, mul_bf16x2(u0_0, s0_bf16x2), mul_bf16x2(u1_0, s1_bf16x2),
                                  mul_bf16x2(u0_2, s0_bf16x2), mul_bf16x2(u1_2, s1_bf16x2), xv.x,
                                  xv.z, acc);
                mma_m16n8k16_bf16(acc, mul_bf16x2(u0_1, s0_bf16x2), mul_bf16x2(u1_1, s1_bf16x2),
                                  mul_bf16x2(u0_3, s0_bf16x2), mul_bf16x2(u1_3, s1_bf16x2), xv.y,
                                  xv.w, acc);
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    pdl_launch_dependents();

    const int gr0 = row0 + r0;
    const int gr1 = row0 + r1;
    const int m0 = c_lane * 2;
    const int m1 = m0 + 1;

    if (partial == nullptr) {
        const float s_proj = experts.d_experts_scales[(e * 3) + scale_idx];
        if (m0 < m_rem) {
            const size_t base0 = static_cast<size_t>(s_pair_idx[m0]) * static_cast<size_t>(n);
            out_bf16[base0 + gr0] = __float2bfloat16_rn(acc[0] * s_proj);
            out_bf16[base0 + gr1] = __float2bfloat16_rn(acc[2] * s_proj);
        }
        if (m1 < m_rem) {
            const size_t base1 = static_cast<size_t>(s_pair_idx[m1]) * static_cast<size_t>(n);
            out_bf16[base1 + gr0] = __float2bfloat16_rn(acc[1] * s_proj);
            out_bf16[base1 + gr1] = __float2bfloat16_rn(acc[3] * s_proj);
        }
    } else {
        float* slice_dst = partial + (static_cast<size_t>(slice) *
                                      static_cast<size_t>(total_pairs) * static_cast<size_t>(n));
        if (m0 < m_rem) {
            const size_t base0 = static_cast<size_t>(s_pair_idx[m0]) * static_cast<size_t>(n);
            slice_dst[base0 + gr0] = acc[0];
            slice_dst[base0 + gr1] = acc[2];
        }
        if (m1 < m_rem) {
            const size_t base1 = static_cast<size_t>(s_pair_idx[m1]) * static_cast<size_t>(n);
            slice_dst[base1 + gr0] = acc[1];
            slice_dst[base1 + gr1] = acc[3];
        }
    }
}

__global__ void __launch_bounds__(kReduceThreads)
    moe_tile_proj_reduce_kernel(const float* partial, const float* d_experts_scales,
                                const int32_t* sorted_token_ids, const int32_t* item_expert_ids,
                                const int32_t* item_sorted_bases, const int32_t* item_m_counts,
                                const int32_t* d_num_items, __nv_bfloat16* out_bf16,
                                int total_pairs, int n, int ks, int scale_idx) {
    pdl_wait();

    const int work_idx = static_cast<int>(blockIdx.y);
    if (work_idx >= *d_num_items) {
        pdl_launch_dependents();
        return;
    }

    const int e = item_expert_ids[work_idx];
    const int sorted_base = item_sorted_bases[work_idx];
    const int m_rem = item_m_counts[work_idx];
    const float s_proj = d_experts_scales[(e * 3) + scale_idx];

    const int col = (static_cast<int>(blockIdx.x) * kRowTile) + static_cast<int>(threadIdx.x);
    const size_t slice_stride = static_cast<size_t>(total_pairs) * static_cast<size_t>(n);

    for (int r = 0; r < m_rem; ++r) {
        const int pair = sorted_token_ids[sorted_base + r];
        const size_t elem_off =
            (static_cast<size_t>(pair) * static_cast<size_t>(n)) + static_cast<size_t>(col);
        float sum = 0.0F;
        for (int s = 0; s < ks; ++s) {
            sum += partial[(static_cast<size_t>(s) * slice_stride) + elem_off];
        }
        out_bf16[elem_off] = __float2bfloat16_rn(sum * s_proj);
    }

    pdl_launch_dependents();
}

template <MoeActivation kAct>
[[nodiscard]] warp_status_t launch_gate_up_pass(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    const int32_t* item_expert_ids, const int32_t* item_sorted_bases, const int32_t* item_m_counts,
    const int32_t* d_num_items, __nv_bfloat16* inter_bf16, float* partial, int total_pairs,
    int inter, int hidden, int top_k, int ks, int max_items, cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>((inter / kRowTile) * ks),
                    static_cast<uint32_t>(max_items));
    const dim3 block(kTileThreads);
    const bool k_aligned_256 = ((hidden % kChunkK) == 0);
    const warp_status_t st =
        k_aligned_256 ? launch_pdl(moe_tile_gate_up_kernel<kAct, true>, grid, block,
                                   kGateUpSmemBytes, stream, x_bf16, experts, ws.sorted_token_ids,
                                   item_expert_ids, item_sorted_bases, item_m_counts, d_num_items,
                                   inter_bf16, partial, total_pairs, inter, hidden, top_k, ks)
                      : launch_pdl(moe_tile_gate_up_kernel<kAct, false>, grid, block,
                                   kGateUpSmemBytes, stream, x_bf16, experts, ws.sorted_token_ids,
                                   item_expert_ids, item_sorted_bases, item_m_counts, d_num_items,
                                   inter_bf16, partial, total_pairs, inter, hidden, top_k, ks);
    if (st != WARP_OK || partial == nullptr) {
        return st;
    }

    const dim3 red_grid(static_cast<uint32_t>(inter / kRowTile), static_cast<uint32_t>(max_items));
    return launch_pdl(moe_tile_gate_up_reduce_kernel<kAct>, red_grid, dim3(kReduceThreads), 0U,
                      stream, partial, experts.d_experts_scales, ws.sorted_token_ids,
                      item_expert_ids, item_sorted_bases, item_m_counts, d_num_items, inter_bf16,
                      total_pairs, inter, ks);
}

[[nodiscard]] warp_status_t launch_proj_pass(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    const int32_t* item_expert_ids, const int32_t* item_sorted_bases, const int32_t* item_m_counts,
    const int32_t* d_num_items, __nv_bfloat16* out_bf16, float* partial, int total_pairs, int n,
    int k, int src_div, int ks, int max_items, uint64_t codes_offset, uint64_t scales_offset,
    int scale_idx, cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>((n / kRowTile) * ks), static_cast<uint32_t>(max_items));
    const dim3 block(kTileThreads);
    const bool k_aligned_256 = ((k % kChunkK) == 0);
    const warp_status_t st =
        k_aligned_256
            ? launch_pdl(moe_tile_proj_kernel<true>, grid, block, kProjSmemBytes, stream, x_bf16,
                         experts, ws.sorted_token_ids, item_expert_ids, item_sorted_bases,
                         item_m_counts, d_num_items, out_bf16, partial, total_pairs, n, k, src_div,
                         ks, codes_offset, scales_offset, scale_idx)
            : launch_pdl(moe_tile_proj_kernel<false>, grid, block, kProjSmemBytes, stream, x_bf16,
                         experts, ws.sorted_token_ids, item_expert_ids, item_sorted_bases,
                         item_m_counts, d_num_items, out_bf16, partial, total_pairs, n, k, src_div,
                         ks, codes_offset, scales_offset, scale_idx);
    if (st != WARP_OK || partial == nullptr) {
        return st;
    }

    const dim3 red_grid(static_cast<uint32_t>(n / kRowTile), static_cast<uint32_t>(max_items));
    return launch_pdl(moe_tile_proj_reduce_kernel, red_grid, dim3(kReduceThreads), 0U, stream,
                      partial, experts.d_experts_scales, ws.sorted_token_ids, item_expert_ids,
                      item_sorted_bases, item_m_counts, d_num_items, out_bf16, total_pairs, n, ks,
                      scale_idx);
}

} // namespace

warp_status_t moe_nvfp4_w4a16_tile_prepare() noexcept {
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_tile_gate_up_kernel<MoeActivation::SwiGlu, true>, kGateUpSmemBytes);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_tile_gate_up_kernel<MoeActivation::SwiGlu, false>, kGateUpSmemBytes);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_tile_gate_up_kernel<MoeActivation::GeGlu, true>, kGateUpSmemBytes);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(
            moe_tile_gate_up_kernel<MoeActivation::GeGlu, false>, kGateUpSmemBytes);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_dynamic_smem(moe_tile_proj_kernel<true>, kProjSmemBytes);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(moe_tile_proj_kernel<false>, kProjSmemBytes);
}

warp_status_t moe_nvfp4_w4a16_tile_layer(
    const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts, const MoeAlignWorkspace& ws,
    __nv_bfloat16* slot_out_bf16, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, int sm_count,
    bool only_small_experts, void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    if (x_bf16 == nullptr || slot_out_bf16 == nullptr || !valid_expert_table(experts) ||
        !valid_align_workspace(ws) || !is_aligned(x_bf16, 16U) || !is_aligned(slot_out_bf16, 8U) ||
        (activation != MoeActivation::SwiGlu && activation != MoeActivation::GeGlu) ||
        scratch == nullptr || !is_aligned(scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeNvfp4TileScratchLayout lay = moe_nvfp4_tile_scratch_layout(
        m, num_experts, top_k, hidden_size, intermediate_size, sm_count);
    if (lay.total_bytes == 0U || scratch_bytes < lay.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* base = static_cast<uint8_t*>(scratch);
    auto* item_expert_ids = reinterpret_cast<int32_t*>(base + lay.item_expert_ids_offset);
    auto* item_sorted_bases = reinterpret_cast<int32_t*>(base + lay.item_sorted_bases_offset);
    auto* item_m_counts = reinterpret_cast<int32_t*>(base + lay.item_m_counts_offset);
    auto* d_num_items = reinterpret_cast<int32_t*>(base + lay.num_items_offset);
    auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.inter_bf16_offset);
    float* partial_gu =
        (lay.ks_gate_up > 1) ? reinterpret_cast<float*>(base + lay.partial_offset) : nullptr;
    float* partial_dn =
        (lay.ks_down > 1) ? reinterpret_cast<float*>(base + lay.partial_offset) : nullptr;

    if (const warp_status_t wl_st =
            launch_pdl(moe_tile_build_worklist_kernel, dim3(1U), dim3(kWorklistThreads), 0U, stream,
                       experts, ws, static_cast<int>(num_experts), only_small_experts,
                       item_expert_ids, item_sorted_bases, item_m_counts, d_num_items);
        wl_st != WARP_OK) {
        return wl_st;
    }

    const int total_pairs = static_cast<int>(m * static_cast<int64_t>(top_k));
    const int max_items = static_cast<int>(lay.max_items);
    const int inter32 = static_cast<int>(intermediate_size);
    const int hidden32 = static_cast<int>(hidden_size);

    const warp_status_t gu_st =
        (activation == MoeActivation::SwiGlu)
            ? launch_gate_up_pass<MoeActivation::SwiGlu>(
                  x_bf16, experts, ws, item_expert_ids, item_sorted_bases, item_m_counts,
                  d_num_items, inter_bf16, partial_gu, total_pairs, inter32, hidden32,
                  static_cast<int>(top_k), lay.ks_gate_up, max_items, stream)
            : launch_gate_up_pass<MoeActivation::GeGlu>(
                  x_bf16, experts, ws, item_expert_ids, item_sorted_bases, item_m_counts,
                  d_num_items, inter_bf16, partial_gu, total_pairs, inter32, hidden32,
                  static_cast<int>(top_k), lay.ks_gate_up, max_items, stream);
    if (gu_st != WARP_OK) {
        return gu_st;
    }

    return launch_proj_pass(inter_bf16, experts, ws, item_expert_ids, item_sorted_bases,
                            item_m_counts, d_num_items, slot_out_bf16, partial_dn, total_pairs,
                            hidden32, inter32, 1, lay.ks_down, max_items, experts.down_codes_offset,
                            experts.down_scales_offset, 2, stream);
}

warp_status_t
moe_nvfp4_w4a16_tile_proj_bf16(const __nv_bfloat16* x_bf16, const MoeNvfp4ExpertTable& experts,
                               const MoeAlignWorkspace& ws, __nv_bfloat16* slot_out_bf16, int64_t m,
                               int64_t n_dim, int64_t k_dim, int32_t num_experts, int32_t top_k,
                               MoeNvfp4ProjKind proj_kind, int sm_count, bool only_small_experts,
                               void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    if (x_bf16 == nullptr || slot_out_bf16 == nullptr || !valid_expert_table(experts) ||
        !valid_align_workspace(ws) || !is_aligned(x_bf16, 16U) || !is_aligned(slot_out_bf16, 8U) ||
        scratch == nullptr || !is_aligned(scratch, kMoeScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeNvfp4TileScratchLayout lay =
        moe_nvfp4_tile_proj_scratch_layout(m, num_experts, top_k, n_dim, k_dim, sm_count);
    if (lay.total_bytes == 0U || scratch_bytes < lay.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t codes_offset = 0ULL;
    uint64_t scales_offset = 0ULL;
    int scale_idx = 0;
    int src_div = static_cast<int>(top_k);
    switch (proj_kind) {
    case MoeNvfp4ProjKind::Gate:
        codes_offset = experts.gate_codes_offset;
        scales_offset = experts.gate_scales_offset;
        scale_idx = 0;
        break;
    case MoeNvfp4ProjKind::Up:
        codes_offset = experts.up_codes_offset;
        scales_offset = experts.up_scales_offset;
        scale_idx = 1;
        break;
    case MoeNvfp4ProjKind::Down:
        codes_offset = experts.down_codes_offset;
        scales_offset = experts.down_scales_offset;
        scale_idx = 2;
        src_div = 1;
        break;
    default:
        return WARP_ERR_INVALID_ARG;
    }

    auto* base = static_cast<uint8_t*>(scratch);
    auto* item_expert_ids = reinterpret_cast<int32_t*>(base + lay.item_expert_ids_offset);
    auto* item_sorted_bases = reinterpret_cast<int32_t*>(base + lay.item_sorted_bases_offset);
    auto* item_m_counts = reinterpret_cast<int32_t*>(base + lay.item_m_counts_offset);
    auto* d_num_items = reinterpret_cast<int32_t*>(base + lay.num_items_offset);
    float* partial =
        (lay.ks_down > 1) ? reinterpret_cast<float*>(base + lay.partial_offset) : nullptr;

    if (const warp_status_t wl_st =
            launch_pdl(moe_tile_build_worklist_kernel, dim3(1U), dim3(kWorklistThreads), 0U, stream,
                       experts, ws, static_cast<int>(num_experts), only_small_experts,
                       item_expert_ids, item_sorted_bases, item_m_counts, d_num_items);
        wl_st != WARP_OK) {
        return wl_st;
    }

    const int total_pairs = static_cast<int>(m * static_cast<int64_t>(top_k));
    return launch_proj_pass(x_bf16, experts, ws, item_expert_ids, item_sorted_bases, item_m_counts,
                            d_num_items, slot_out_bf16, partial, total_pairs,
                            static_cast<int>(n_dim), static_cast<int>(k_dim), src_div, lay.ks_down,
                            static_cast<int>(lay.max_items), codes_offset, scales_offset, scale_idx,
                            stream);
}

} // namespace warp::kernels
