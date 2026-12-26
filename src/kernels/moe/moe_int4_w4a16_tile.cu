#include "warp/kernels/moe_int4_gemm.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

constexpr int kRowTile = 64;
constexpr int kGroupsPerChunk = 8; // CH = 256 = 8 G32 groups = 128 B packed row chunk
constexpr int kChunkK = kGroupsPerChunk * static_cast<int>(kInt4GemmKAlign);
constexpr int kBaseThreads = 128;
constexpr int kWeightStageBytes = kRowTile * kGroupsPerChunk * 16; // 8192 B
constexpr int kScaleStageBytes = kGroupsPerChunk * kRowTile * 2;   // 1024 B
constexpr int kActRowStageBytes = kGroupsPerChunk * 4 * 16;        // 512 B per M column
constexpr int kReduceThreads = 64;
constexpr int kWorklistThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWorklistWarps = kWorklistThreads / kWarpSize;
constexpr int64_t kMaxGridY = 65535LL;

static_assert(kWorklistThreads == kMoeMaxExperts);

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_u64(uint64_t val, uint64_t align) noexcept {
    return (val & (align - 1ULL)) == 0ULL;
}

[[nodiscard]] bool valid_weights_w4a16(const MoeInt4ExpertWeights& w) noexcept {
    const bool has_base = (w.experts_base != nullptr);
    const bool has_ptrs = (w.d_expert_ptrs != nullptr);
    if (has_base == has_ptrs) {
        return false;
    }
    if (has_base &&
        (!is_aligned(w.experts_base, kW4A16BaseAlignBytes) || w.blob_stride_bytes == 0ULL ||
         !is_aligned_u64(w.blob_stride_bytes, kW4A16BaseAlignBytes))) {
        return false;
    }
    if (has_ptrs && !is_aligned(w.d_expert_ptrs, alignof(const void*))) {
        return false;
    }
    if (w.d_expert_slot != nullptr && !is_aligned(w.d_expert_slot, alignof(int32_t))) {
        return false;
    }
    return is_aligned_u64(w.gate_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.up_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.gate_scales_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.up_scales_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.down_codes_offset, kW4A16BaseAlignBytes) &&
           is_aligned_u64(w.down_scales_offset, kW4A16BaseAlignBytes);
}

[[nodiscard]] constexpr bool is_valid_moe_activation(MoeActivation act) noexcept {
    return act == MoeActivation::GeGlu || act == MoeActivation::SwiGlu;
}

[[nodiscard]] constexpr bool is_valid_moe_expert_filter(MoeExpertFilter filter) noexcept {
    return filter == MoeExpertFilter::AllResident || filter == MoeExpertFilter::SmallOnly ||
           filter == MoeExpertFilter::LargeOnly;
}

[[nodiscard]] bool valid_align_ws(const MoeAlignWorkspace& ws) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    return ws.sorted_token_ids != nullptr && ws.expert_offsets != nullptr &&
           ws.expert_counts != nullptr && ws.d_small_expert_ids != nullptr &&
           ws.d_large_expert_ids != nullptr && ws.d_num_small_experts != nullptr &&
           ws.d_num_large_experts != nullptr && is_aligned(ws.sorted_token_ids, alignof(int32_t)) &&
           is_aligned(ws.expert_offsets, alignof(int32_t)) &&
           is_aligned(ws.expert_counts, alignof(int32_t)) &&
           is_aligned(ws.d_small_expert_ids, alignof(int32_t)) &&
           is_aligned(ws.d_large_expert_ids, alignof(int32_t)) &&
           is_aligned(ws.d_num_small_experts, alignof(int32_t)) &&
           is_aligned(ws.d_num_large_experts, alignof(int32_t)) && ws.max_m_blocks > 0LL &&
           ws.max_padded_tokens > 0LL && ws.max_padded_tokens <= kMaxI32;
}

__device__ __forceinline__ const uint8_t* resolve_expert_blob(const MoeInt4ExpertWeights& w,
                                                              int expert_id) noexcept {
    if (w.d_expert_ptrs != nullptr) {
        return static_cast<const uint8_t*>(w.d_expert_ptrs[expert_id]);
    }
    const int slot = (w.d_expert_slot != nullptr) ? w.d_expert_slot[expert_id] : expert_id;
    if (slot < 0) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(w.experts_base) +
           (static_cast<size_t>(slot) * static_cast<size_t>(w.blob_stride_bytes));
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

__device__ __forceinline__ float gelu_pytorch_tanh_f32(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCubicCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * fmaf(kCubicCoeff * (g * g), g, g);
    if (inner < 0.0F) {
        return g / (1.0F + expf(-2.0F * inner));
    }
    return 0.5F * g * (1.0F + tanhf(inner));
}

__device__ __forceinline__ float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-g));
    }
    const float e = expf(g);
    return __fdiv_rn(g * e, 1.0F + e);
}

template <MoeActivation kAct>
__device__ __forceinline__ float apply_moe_activation(float g, float u) noexcept {
    if constexpr (kAct == MoeActivation::GeGlu) {
        return gelu_pytorch_tanh_f32(g) * u;
    }
    return silu_f32(g) * u;
}

// Single-CTA device-driven worklist builder slicing active filtered experts into m_cols chunks.
// Zero D2H syncs; 100% CUDA Graph capture-safe.
__global__ void __launch_bounds__(kWorklistThreads)
    moe_tile_build_worklist_kernel(MoeAlignWorkspace ws, int num_experts, int m_cols,
                                   uint8_t filter_raw, int32_t* d_num_chunks,
                                   int32_t* d_work_expert, int32_t* d_work_m_off,
                                   int32_t* d_work_m_cnt) {
    pdl_wait();

    __shared__ uint8_t s_selected[kMoeMaxExperts];
    const int tid = static_cast<int>(threadIdx.x);
    const auto filter = static_cast<MoeExpertFilter>(filter_raw);

    if (filter == MoeExpertFilter::AllResident) {
        s_selected[tid] = (tid < num_experts) ? 1U : 0U;
    } else {
        s_selected[tid] = 0U;
    }
    __syncthreads();

    if (filter == MoeExpertFilter::SmallOnly) {
        const int n_small = *ws.d_num_small_experts;
        if (tid < n_small) {
            const int e = ws.d_small_expert_ids[tid];
            if (e >= 0 && e < num_experts) {
                s_selected[e] = 1U;
            }
        }
    } else if (filter == MoeExpertFilter::LargeOnly) {
        const int n_large = *ws.d_num_large_experts;
        if (tid < n_large) {
            const int e = ws.d_large_expert_ids[tid];
            if (e >= 0 && e < num_experts) {
                s_selected[e] = 1U;
            }
        }
    }
    __syncthreads();

    const int cnt = (tid < num_experts && s_selected[tid] != 0U) ? ws.expert_counts[tid] : 0;
    const int n_chunks = (cnt > 0) ? (((cnt - 1) / m_cols) + 1) : 0;

    int total_chunks = 0;
    const int chunk_off = block_exclusive_scan_256(n_chunks, total_chunks);

    if (tid < num_experts) {
        for (int lc = 0; lc < n_chunks; ++lc) {
            const int c = chunk_off + lc;
            const int local_m = lc * m_cols;
            const int rem = cnt - local_m;
            d_work_expert[c] = tid;
            d_work_m_off[c] = local_m;
            d_work_m_cnt[c] = (rem < m_cols) ? rem : m_cols;
        }
    }
    if (tid == 0) {
        *d_num_chunks = total_chunks;
    }

    pdl_launch_dependents();
}

// Grouped W4A16 Swap-AB m16n8k16 BF16 MMA moe_tile kernel with direct in-register token gather
// (zero activation permutation copy), deterministic split-K keyed strictly by (n, k, sm_count),
// and zero float atomics for bit-exact NT = 1..8 invariance.
template <int kStages, int kTC, int kCS, bool kKAligned256, bool kIsGateUp>
__global__ void __launch_bounds__(kBaseThreads* kCS, (kCS == 1 ? 2 : 1))
    moe_int4_w4a16_tile_kernel(const __nv_bfloat16* act, MoeInt4ExpertWeights weights,
                               MoeAlignWorkspace ws, const int32_t* d_num_chunks,
                               const int32_t* d_work_expert, const int32_t* d_work_m_off,
                               const int32_t* d_work_m_cnt, __nv_bfloat16* out, float* partial,
                               int total_pairs, int top_k, int n, int k, int ks) {
    pdl_wait();

    constexpr int kThreads = kBaseThreads * kCS;
    constexpr int kMCols = kTC * kCS * 8;
    constexpr int kStageBytes = kWeightStageBytes + kScaleStageBytes + (kMCols * kActRowStageBytes);

    const int chunk_idx = static_cast<int>(blockIdx.y);
    if (chunk_idx >= *d_num_chunks) {
        pdl_launch_dependents();
        return;
    }

    const int expert_id = d_work_expert[chunk_idx];
    const int m_off = d_work_m_off[chunk_idx];
    const int m_cnt = d_work_m_cnt[chunk_idx];

    const int num_row_tiles = n / kRowTile;
    const int item = static_cast<int>(blockIdx.x);
    const int tile = item / ks;
    const int slice = item - (tile * ks);
    const int k_groups = k >> 5;
    const int half_k = k >> 1;
    const int total_steps = (k_groups + kGroupsPerChunk - 1) / kGroupsPerChunk;
    const int steps_per_slice = (total_steps + ks - 1) / ks;
    const int step_start = slice * steps_per_slice;
    const int step_end = min(total_steps, step_start + steps_per_slice);
    const int n_steps = step_end - step_start;

    if (tile >= num_row_tiles || m_cnt <= 0 || n_steps <= 0) {
        pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_pair[kMCols];
    __shared__ int32_t s_src_row[kMCols];
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_cnt) {
        const int e_off = ws.expert_offsets[expert_id] + m_off;
        const int pair_idx = ws.sorted_token_ids[e_off + tid];
        s_pair[tid] = pair_idx;
        s_src_row[tid] = kIsGateUp ? (pair_idx / top_k) : pair_idx;
    }
    __syncthreads();

    const uint8_t* blob = resolve_expert_blob(weights, expert_id);
    if (blob == nullptr) {
        pdl_launch_dependents();
        return;
    }
    const int row0 = tile * kRowTile;
    const uint8_t* w_base = nullptr;
    const uint16_t* s_base = nullptr;
    if constexpr (kIsGateUp) {
        const int inter = n >> 1;
        if (row0 < inter) {
            w_base = blob + weights.gate_codes_offset +
                     (static_cast<size_t>(row0) * static_cast<size_t>(half_k));
            s_base = reinterpret_cast<const uint16_t*>(blob + weights.gate_scales_offset) +
                     (static_cast<size_t>(tile) * static_cast<size_t>(k_groups) * 64ULL);
        } else {
            const int local_row0 = row0 - inter;
            const int local_tile = tile - (inter / kRowTile);
            w_base = blob + weights.up_codes_offset +
                     (static_cast<size_t>(local_row0) * static_cast<size_t>(half_k));
            s_base = reinterpret_cast<const uint16_t*>(blob + weights.up_scales_offset) +
                     (static_cast<size_t>(local_tile) * static_cast<size_t>(k_groups) * 64ULL);
        }
    } else {
        w_base = blob + weights.down_codes_offset +
                 (static_cast<size_t>(row0) * static_cast<size_t>(half_k));
        s_base = reinterpret_cast<const uint16_t*>(blob + weights.down_scales_offset) +
                 (static_cast<size_t>(tile) * static_cast<size_t>(k_groups) * 64ULL);
    }

    auto issue_stage = [&](int s_idx, int st) {
        uint8_t* dst = smem + (st * kStageBytes);
        const int kb0 = (step_start + s_idx) * kGroupsPerChunk;

        // 512 x 16 B weights (L1 bypass, XOR-swizzled across gi ^ (r & 7)).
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

        // Direct in-register / SMEM-indexed token gather into a_smem[(gi * kMCols + m_row) * 4 + c].
        uint8_t* adst = sdst + kScaleStageBytes;
        const int k0 = kb0 * 32;
        const int total_a = m_cnt * 32;
        for (int p = tid; p < total_a; p += kThreads) {
            const int m_row = p >> 5;
            const int q = p & 31;
            const int gi = q >> 2;
            const int c = q & 3;
            const int k_pos = kKAligned256 ? (k0 + (q * 8)) : min(k0 + (q * 8), k - 8);
            const int src_row = s_src_row[m_row];
            cp_async_ca16(adst + (((((gi * kMCols) + m_row) * 4) + c) * 16),
                          act + (static_cast<size_t>(src_row) * static_cast<size_t>(k)) + k_pos);
        }
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < n_steps) {
            issue_stage(s, s);
        } else {
            cp_commit();
        }
    }

    const int m_grp = tid / kBaseThreads;
    const int ltid = tid - (m_grp * kBaseThreads);
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int g_lane = lane >> 2;
    const int c_lane = lane & 3;
    const int warp_r0 = warp * 16;
    const int m_grp_base = m_grp * (kTC * 8);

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

        const uint8_t* st_ptr = smem + ((s_idx % kStages) * kStageBytes);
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
                if (m_idx < m_cnt) {
                    xv = a_smem[(((gi * kMCols) + m_idx) * 4) + c_lane];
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

    pdl_launch_dependents();

    const int gr0 = row0 + r0;
    const int gr1 = row0 + r1;

    if (partial == nullptr) {
#pragma unroll
        for (int tc = 0; tc < kTC; ++tc) {
            const int m0 = m_grp_base + (tc * 8) + (c_lane * 2);
            const int m1 = m0 + 1;
            if (m0 < m_cnt) {
                const size_t dst_off = static_cast<size_t>(s_pair[m0]) * static_cast<size_t>(n);
                out[dst_off + gr0] = __float2bfloat16_rn(acc[tc][0]);
                out[dst_off + gr1] = __float2bfloat16_rn(acc[tc][2]);
            }
            if (m1 < m_cnt) {
                const size_t dst_off = static_cast<size_t>(s_pair[m1]) * static_cast<size_t>(n);
                out[dst_off + gr0] = __float2bfloat16_rn(acc[tc][1]);
                out[dst_off + gr1] = __float2bfloat16_rn(acc[tc][3]);
            }
        }
    } else {
        float* slice_dst = partial + (static_cast<size_t>(slice) *
                                      static_cast<size_t>(total_pairs) * static_cast<size_t>(n));
#pragma unroll
        for (int tc = 0; tc < kTC; ++tc) {
            const int m0 = m_grp_base + (tc * 8) + (c_lane * 2);
            const int m1 = m0 + 1;
            if (m0 < m_cnt) {
                const size_t dst_off = static_cast<size_t>(s_pair[m0]) * static_cast<size_t>(n);
                slice_dst[dst_off + gr0] = acc[tc][0];
                slice_dst[dst_off + gr1] = acc[tc][2];
            }
            if (m1 < m_cnt) {
                const size_t dst_off = static_cast<size_t>(s_pair[m1]) * static_cast<size_t>(n);
                slice_dst[dst_off + gr0] = acc[tc][1];
                slice_dst[dst_off + gr1] = acc[tc][3];
            }
        }
    }
}

// Deterministic ascending split-K FP32 reduction fused with GeGLU/SwiGLU -> act_bf16_out.
// Processes ONLY pairs present in the active worklist (never reads unwritten cold/filtered rows).
template <MoeActivation kAct>
__global__ void __launch_bounds__(kReduceThreads)
    moe_int4_w4a16_gate_up_reduce_act_kernel(const float* partial, MoeAlignWorkspace ws,
                                             const int32_t* d_num_chunks,
                                             const int32_t* d_work_expert,
                                             const int32_t* d_work_m_off,
                                             const int32_t* d_work_m_cnt, __nv_bfloat16* act_out,
                                             int total_pairs, int inter, int ks) {
    pdl_wait();

    const int chunk_idx = static_cast<int>(blockIdx.y);
    if (chunk_idx >= *d_num_chunks) {
        pdl_launch_dependents();
        return;
    }

    const int expert_id = d_work_expert[chunk_idx];
    const int m_off = d_work_m_off[chunk_idx];
    const int m_cnt = d_work_m_cnt[chunk_idx];
    const int e_off = ws.expert_offsets[expert_id] + m_off;
    const int col = (static_cast<int>(blockIdx.x) * kRowTile) + static_cast<int>(threadIdx.x);
    const size_t n_gu = static_cast<size_t>(inter) * 2U;
    const size_t slice_stride = static_cast<size_t>(total_pairs) * n_gu;

    for (int r = 0; r < m_cnt; ++r) {
        const int pair_idx = ws.sorted_token_ids[e_off + r];
        const size_t row_base = static_cast<size_t>(pair_idx) * n_gu;
        float g_sum = 0.0F;
        float u_sum = 0.0F;
        for (int s = 0; s < ks; ++s) {
            const size_t s_off = (static_cast<size_t>(s) * slice_stride) + row_base;
            g_sum += partial[s_off + static_cast<size_t>(col)];
            u_sum += partial[s_off + static_cast<size_t>(inter) + static_cast<size_t>(col)];
        }
        act_out[(static_cast<size_t>(pair_idx) * static_cast<size_t>(inter)) +
                static_cast<size_t>(col)] =
            __float2bfloat16_rn(apply_moe_activation<kAct>(g_sum, u_sum));
    }

    pdl_launch_dependents();
}

// Deterministic ascending split-K FP32 reduction for Pass 2 down_proj (only when ks > 1).
__global__ void __launch_bounds__(kReduceThreads)
    moe_int4_w4a16_down_reduce_kernel(const float* partial, MoeAlignWorkspace ws,
                                      const int32_t* d_num_chunks, const int32_t* d_work_expert,
                                      const int32_t* d_work_m_off, const int32_t* d_work_m_cnt,
                                      __nv_bfloat16* slot_out, int total_pairs, int hidden,
                                      int ks) {
    pdl_wait();

    const int chunk_idx = static_cast<int>(blockIdx.y);
    if (chunk_idx >= *d_num_chunks) {
        pdl_launch_dependents();
        return;
    }

    const int expert_id = d_work_expert[chunk_idx];
    const int m_off = d_work_m_off[chunk_idx];
    const int m_cnt = d_work_m_cnt[chunk_idx];
    const int e_off = ws.expert_offsets[expert_id] + m_off;
    const int col = (static_cast<int>(blockIdx.x) * kRowTile) + static_cast<int>(threadIdx.x);
    const size_t h_size = static_cast<size_t>(hidden);
    const size_t slice_stride = static_cast<size_t>(total_pairs) * h_size;

    for (int r = 0; r < m_cnt; ++r) {
        const int pair_idx = ws.sorted_token_ids[e_off + r];
        const size_t elem_off = (static_cast<size_t>(pair_idx) * h_size) + static_cast<size_t>(col);
        float sum = 0.0F;
        for (int s = 0; s < ks; ++s) {
            sum += partial[(static_cast<size_t>(s) * slice_stride) + elem_off];
        }
        slot_out[elem_off] = __float2bfloat16_rn(sum);
    }

    pdl_launch_dependents();
}

[[nodiscard]] constexpr size_t moe_tile_smem_bytes(int stages, int m_cols) noexcept {
    return static_cast<size_t>(stages) *
           (static_cast<size_t>(kWeightStageBytes + kScaleStageBytes) +
            (static_cast<size_t>(m_cols) * static_cast<size_t>(kActRowStageBytes)));
}

struct BoundW4A16Scratch {
    int32_t* d_num_chunks = nullptr;
    int32_t* d_work_expert = nullptr;
    int32_t* d_work_m_off = nullptr;
    int32_t* d_work_m_cnt = nullptr;
    __nv_bfloat16* act_bf16 = nullptr;
    __nv_bfloat16* slot_out_bf16 = nullptr;
    float* partial_f32 = nullptr;
};

[[nodiscard]] BoundW4A16Scratch bind_w4a16_scratch(void* scratch, size_t scratch_bytes,
                                                   const MoeInt4W4A16ScratchLayout& lay) noexcept {
    if (scratch == nullptr || lay.total_bytes == 0U || scratch_bytes < lay.total_bytes ||
        !is_aligned(scratch, kMoeScratchAlignBytes)) {
        return {};
    }
    auto* base = static_cast<uint8_t*>(scratch);
    return BoundW4A16Scratch{
        .d_num_chunks = reinterpret_cast<int32_t*>(base + lay.num_chunks_offset),
        .d_work_expert = reinterpret_cast<int32_t*>(base + lay.work_expert_offset),
        .d_work_m_off = reinterpret_cast<int32_t*>(base + lay.work_m_off_offset),
        .d_work_m_cnt = reinterpret_cast<int32_t*>(base + lay.work_m_cnt_offset),
        .act_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.act_bf16_offset),
        .slot_out_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.slot_out_bf16_offset),
        .partial_f32 = reinterpret_cast<float*>(base + lay.partial_f32_offset),
    };
}

[[nodiscard]] warp_status_t launch_build_worklist(const MoeAlignWorkspace& ws, int32_t num_experts,
                                                  int32_t m_cols, MoeExpertFilter filter,
                                                  const BoundW4A16Scratch& sb,
                                                  cudaStream_t stream) noexcept {
    return launch_pdl(moe_tile_build_worklist_kernel, dim3(1U), dim3(kWorklistThreads), 0U, stream,
                      ws, static_cast<int>(num_experts), static_cast<int>(m_cols),
                      static_cast<uint8_t>(filter), sb.d_num_chunks, sb.d_work_expert,
                      sb.d_work_m_off, sb.d_work_m_cnt);
}

template <bool kKAligned256, bool kIsGateUp>
[[nodiscard]] warp_status_t
launch_tile_gemm(const __nv_bfloat16* act, const MoeInt4ExpertWeights& weights,
                 const MoeAlignWorkspace& ws, const BoundW4A16Scratch& sb, __nv_bfloat16* out,
                 float* partial, int total_pairs, int top_k, int n, int k, int ks, int32_t m_cols,
                 int64_t max_chunks, cudaStream_t stream) noexcept {
    if (max_chunks <= 0LL || max_chunks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto grid_x = static_cast<uint32_t>((n / kRowTile) * ks);
    const dim3 grid(grid_x, static_cast<uint32_t>(max_chunks));
    if (m_cols == kMoeTileSmallMCols) {
        constexpr size_t kSmem = moe_tile_smem_bytes(3, kMoeTileSmallMCols);
        return launch_pdl(moe_int4_w4a16_tile_kernel<3, 1, 1, kKAligned256, kIsGateUp>, grid,
                          dim3(kBaseThreads), kSmem, stream, act, weights, ws, sb.d_num_chunks,
                          sb.d_work_expert, sb.d_work_m_off, sb.d_work_m_cnt, out, partial,
                          total_pairs, top_k, n, k, ks);
    }
    constexpr size_t kSmem = moe_tile_smem_bytes(3, kMoeTileMediumMCols);
    return launch_pdl(moe_int4_w4a16_tile_kernel<3, 1, 2, kKAligned256, kIsGateUp>, grid,
                      dim3(kBaseThreads * 2), kSmem, stream, act, weights, ws, sb.d_num_chunks,
                      sb.d_work_expert, sb.d_work_m_off, sb.d_work_m_cnt, out, partial, total_pairs,
                      top_k, n, k, ks);
}

[[nodiscard]] warp_status_t
launch_gate_up_act_pass(const __nv_bfloat16* x_bf16, const MoeInt4ExpertWeights& weights,
                        const MoeAlignWorkspace& ws, const BoundW4A16Scratch& sb,
                        const MoeInt4W4A16ScratchLayout& lay, __nv_bfloat16* act_bf16_out,
                        int total_pairs, int top_k, int hidden, int inter, MoeActivation activation,
                        cudaStream_t stream) noexcept {
    const int n_gu = inter * 2;
    const warp_status_t gemm_st =
        ((hidden % kChunkK) == 0)
            ? launch_tile_gemm<true, true>(x_bf16, weights, ws, sb, nullptr, sb.partial_f32,
                                           total_pairs, top_k, n_gu, hidden, lay.ks_gate_up,
                                           lay.m_cols, lay.max_chunks, stream)
            : launch_tile_gemm<false, true>(x_bf16, weights, ws, sb, nullptr, sb.partial_f32,
                                            total_pairs, top_k, n_gu, hidden, lay.ks_gate_up,
                                            lay.m_cols, lay.max_chunks, stream);
    if (gemm_st != WARP_OK) {
        return gemm_st;
    }

    const dim3 red_grid(static_cast<uint32_t>(inter / kRowTile),
                        static_cast<uint32_t>(lay.max_chunks));
    if (activation == MoeActivation::GeGlu) {
        return launch_pdl(moe_int4_w4a16_gate_up_reduce_act_kernel<MoeActivation::GeGlu>, red_grid,
                          dim3(kReduceThreads), 0U, stream, sb.partial_f32, ws, sb.d_num_chunks,
                          sb.d_work_expert, sb.d_work_m_off, sb.d_work_m_cnt, act_bf16_out,
                          total_pairs, inter, lay.ks_gate_up);
    }
    return launch_pdl(moe_int4_w4a16_gate_up_reduce_act_kernel<MoeActivation::SwiGlu>, red_grid,
                      dim3(kReduceThreads), 0U, stream, sb.partial_f32, ws, sb.d_num_chunks,
                      sb.d_work_expert, sb.d_work_m_off, sb.d_work_m_cnt, act_bf16_out, total_pairs,
                      inter, lay.ks_gate_up);
}

[[nodiscard]] warp_status_t
launch_down_pass(const __nv_bfloat16* act_bf16, const MoeInt4ExpertWeights& weights,
                 const MoeAlignWorkspace& ws, const BoundW4A16Scratch& sb,
                 const MoeInt4W4A16ScratchLayout& lay, __nv_bfloat16* slot_outputs_bf16,
                 int total_pairs, int top_k, int hidden, int inter, cudaStream_t stream) noexcept {
    float* partial = (lay.ks_down > 1) ? sb.partial_f32 : nullptr;
    const warp_status_t gemm_st =
        ((inter % kChunkK) == 0)
            ? launch_tile_gemm<true, false>(act_bf16, weights, ws, sb, slot_outputs_bf16, partial,
                                            total_pairs, top_k, hidden, inter, lay.ks_down,
                                            lay.m_cols, lay.max_chunks, stream)
            : launch_tile_gemm<false, false>(act_bf16, weights, ws, sb, slot_outputs_bf16, partial,
                                             total_pairs, top_k, hidden, inter, lay.ks_down,
                                             lay.m_cols, lay.max_chunks, stream);
    if (gemm_st != WARP_OK || partial == nullptr) {
        return gemm_st;
    }

    const dim3 red_grid(static_cast<uint32_t>(hidden / kRowTile),
                        static_cast<uint32_t>(lay.max_chunks));
    return launch_pdl(moe_int4_w4a16_down_reduce_kernel, red_grid, dim3(kReduceThreads), 0U, stream,
                      partial, ws, sb.d_num_chunks, sb.d_work_expert, sb.d_work_m_off,
                      sb.d_work_m_cnt, slot_outputs_bf16, total_pairs, hidden, lay.ks_down);
}

[[nodiscard]] warp_status_t ensure_tile_smem_ready(int32_t m_cols, bool k_aligned_256,
                                                   bool is_gate_up, cudaStream_t stream) noexcept {
    if (m_cols != kMoeTileMediumMCols) {
        return WARP_OK;
    }
    constexpr size_t kMedSmem = moe_tile_smem_bytes(3, kMoeTileMediumMCols);
    const void* kernel = nullptr;
    if (is_gate_up) {
        kernel =
            k_aligned_256
                ? reinterpret_cast<const void*>(moe_int4_w4a16_tile_kernel<3, 1, 2, true, true>)
                : reinterpret_cast<const void*>(moe_int4_w4a16_tile_kernel<3, 1, 2, false, true>);
    } else {
        kernel =
            k_aligned_256
                ? reinterpret_cast<const void*>(moe_int4_w4a16_tile_kernel<3, 1, 2, true, false>)
                : reinterpret_cast<const void*>(moe_int4_w4a16_tile_kernel<3, 1, 2, false, false>);
    }
    return detail::ensure_dynamic_smem_for_launch(kernel, kMedSmem, stream);
}

template <typename DstT>
[[nodiscard]] warp_status_t
run_w4a16_layer(const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
                const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws, DstT* out,
                int64_t m, int64_t hidden_size, int64_t intermediate_size, int32_t num_experts,
                int32_t top_k, MoeActivation activation, int sm_count, MoeExpertFilter filter,
                void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x_bf16 == nullptr || topk_indices == nullptr || topk_weights == nullptr || out == nullptr ||
        !valid_weights_w4a16(weights) || !valid_align_ws(ws) ||
        !is_aligned(x_bf16, kW4A16BaseAlignBytes) || !is_aligned(topk_indices, alignof(int32_t)) ||
        !is_aligned(topk_weights, alignof(float)) || !is_aligned(out, alignof(DstT)) ||
        !is_valid_moe_activation(activation) || filter != MoeExpertFilter::AllResident ||
        m <= 0LL || m > kMaxI32 || hidden_size <= 0LL || hidden_size > kMaxI32 ||
        intermediate_size <= 0LL || intermediate_size > (kMaxI32 / 2LL)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeInt4W4A16ScratchLayout lay = moe_int4_w4a16_tile_scratch_layout(
        m, hidden_size, intermediate_size, num_experts, top_k, sm_count);
    const BoundW4A16Scratch sb = bind_w4a16_scratch(scratch, scratch_bytes, lay);
    if (sb.d_num_chunks == nullptr || lay.max_chunks <= 0LL || lay.max_chunks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    if (total_pairs > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st =
            moe_int4_w4a16_tile_ensure_smem(m, hidden_size, intermediate_size, stream);
        st != WARP_OK) {
        return st;
    }

    if (const warp_status_t st =
            launch_build_worklist(ws, num_experts, lay.m_cols, filter, sb, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = launch_gate_up_act_pass(
            x_bf16, weights, ws, sb, lay, sb.act_bf16, static_cast<int>(total_pairs),
            static_cast<int>(top_k), static_cast<int>(hidden_size),
            static_cast<int>(intermediate_size), activation, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = launch_down_pass(
            sb.act_bf16, weights, ws, sb, lay, sb.slot_out_bf16, static_cast<int>(total_pairs),
            static_cast<int>(top_k), static_cast<int>(hidden_size),
            static_cast<int>(intermediate_size), stream);
        st != WARP_OK) {
        return st;
    }
    if constexpr (std::is_same_v<DstT, float>) {
        return moe_weighted_finalize_f32(sb.slot_out_bf16, topk_indices, topk_weights,
                                         weights.d_expert_slot, weights.d_expert_ptrs, out, m,
                                         hidden_size, num_experts, top_k, stream);
    } else {
        return moe_weighted_finalize_bf16(sb.slot_out_bf16, topk_indices, topk_weights,
                                          weights.d_expert_slot, weights.d_expert_ptrs, out, m,
                                          hidden_size, num_experts, top_k, stream);
    }
}

} // namespace

warp_status_t moe_int4_w4a16_tile_prepare(int64_t max_m) noexcept {
    if (max_m <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (max_m <= static_cast<int64_t>(kMoeTileSmallMCols)) {
        return WARP_OK;
    }
    constexpr size_t kMedSmem = moe_tile_smem_bytes(3, kMoeTileMediumMCols);
    static_assert(kMedSmem > kDefaultMaxDynamicSmemBytes);
    static_assert(kMedSmem + 128U <= kMaxDynamicSmemBytes);

    if (const warp_status_t st =
            prepare_dynamic_smem(moe_int4_w4a16_tile_kernel<3, 1, 2, true, true>, kMedSmem);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(moe_int4_w4a16_tile_kernel<3, 1, 2, false, true>, kMedSmem);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(moe_int4_w4a16_tile_kernel<3, 1, 2, true, false>, kMedSmem);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(moe_int4_w4a16_tile_kernel<3, 1, 2, false, false>, kMedSmem);
}

warp_status_t moe_int4_w4a16_tile_ensure_smem(int64_t m, int64_t hidden_size,
                                              int64_t intermediate_size,
                                              cudaStream_t stream) noexcept {
    if (m <= 0LL || hidden_size <= 0LL || intermediate_size <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    const int32_t m_cols =
        (m <= static_cast<int64_t>(kMoeTileSmallMCols)) ? kMoeTileSmallMCols : kMoeTileMediumMCols;
    if (const warp_status_t st = ensure_tile_smem_ready(
            m_cols, (hidden_size % static_cast<int64_t>(kChunkK)) == 0LL, true, stream);
        st != WARP_OK) {
        return st;
    }
    return ensure_tile_smem_ready(
        m_cols, (intermediate_size % static_cast<int64_t>(kChunkK)) == 0LL, false, stream);
}

warp_status_t moe_int4_w4a16_tile_gate_up_act(
    const __nv_bfloat16* x_bf16, const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws,
    __nv_bfloat16* act_bf16_out, int64_t m, int64_t hidden_size, int64_t intermediate_size,
    int32_t num_experts, int32_t top_k, MoeActivation activation, int sm_count,
    MoeExpertFilter filter, void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x_bf16 == nullptr || act_bf16_out == nullptr || !valid_weights_w4a16(weights) ||
        !valid_align_ws(ws) || !is_aligned(x_bf16, kW4A16BaseAlignBytes) ||
        !is_aligned(act_bf16_out, alignof(__nv_bfloat16)) || !is_valid_moe_activation(activation) ||
        !is_valid_moe_expert_filter(filter) || m <= 0LL || m > kMaxI32 || hidden_size <= 0LL ||
        hidden_size > kMaxI32 || intermediate_size <= 0LL || intermediate_size > (kMaxI32 / 2LL)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeInt4W4A16ScratchLayout lay = moe_int4_w4a16_tile_scratch_layout(
        m, hidden_size, intermediate_size, num_experts, top_k, sm_count);
    const BoundW4A16Scratch sb = bind_w4a16_scratch(scratch, scratch_bytes, lay);
    if (sb.d_num_chunks == nullptr || lay.max_chunks <= 0LL || lay.max_chunks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    if (total_pairs > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_tile_smem_ready(
            lay.m_cols, (hidden_size % static_cast<int64_t>(kChunkK)) == 0LL, true, stream);
        st != WARP_OK) {
        return st;
    }

    if (const warp_status_t st =
            launch_build_worklist(ws, num_experts, lay.m_cols, filter, sb, stream);
        st != WARP_OK) {
        return st;
    }
    return launch_gate_up_act_pass(x_bf16, weights, ws, sb, lay, act_bf16_out,
                                   static_cast<int>(total_pairs), static_cast<int>(top_k),
                                   static_cast<int>(hidden_size),
                                   static_cast<int>(intermediate_size), activation, stream);
}

warp_status_t
moe_int4_w4a16_tile_down(const __nv_bfloat16* act_bf16, const MoeInt4ExpertWeights& weights,
                         const MoeAlignWorkspace& ws, __nv_bfloat16* slot_outputs_bf16, int64_t m,
                         int64_t hidden_size, int64_t intermediate_size, int32_t num_experts,
                         int32_t top_k, int sm_count, MoeExpertFilter filter, void* scratch,
                         size_t scratch_bytes, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (act_bf16 == nullptr || slot_outputs_bf16 == nullptr || !valid_weights_w4a16(weights) ||
        !valid_align_ws(ws) || !is_aligned(act_bf16, kW4A16BaseAlignBytes) ||
        !is_aligned(slot_outputs_bf16, alignof(__nv_bfloat16)) ||
        !is_valid_moe_expert_filter(filter) || m <= 0LL || m > kMaxI32 || hidden_size <= 0LL ||
        hidden_size > kMaxI32 || intermediate_size <= 0LL || intermediate_size > (kMaxI32 / 2LL)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeInt4W4A16ScratchLayout lay = moe_int4_w4a16_tile_scratch_layout(
        m, hidden_size, intermediate_size, num_experts, top_k, sm_count);
    const BoundW4A16Scratch sb = bind_w4a16_scratch(scratch, scratch_bytes, lay);
    if (sb.d_num_chunks == nullptr || lay.max_chunks <= 0LL || lay.max_chunks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    if (total_pairs > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_tile_smem_ready(
            lay.m_cols, (intermediate_size % static_cast<int64_t>(kChunkK)) == 0LL, false, stream);
        st != WARP_OK) {
        return st;
    }

    if (const warp_status_t st =
            launch_build_worklist(ws, num_experts, lay.m_cols, filter, sb, stream);
        st != WARP_OK) {
        return st;
    }
    return launch_down_pass(act_bf16, weights, ws, sb, lay, slot_outputs_bf16,
                            static_cast<int>(total_pairs), static_cast<int>(top_k),
                            static_cast<int>(hidden_size), static_cast<int>(intermediate_size),
                            stream);
}

warp_status_t moe_int4_w4a16_tile_layer_f32(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws, float* out_f32, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    MoeActivation activation, int sm_count, MoeExpertFilter filter, void* scratch,
    size_t scratch_bytes, cudaStream_t stream) noexcept {
    return run_w4a16_layer<float>(x_bf16, topk_indices, topk_weights, weights, ws, out_f32, m,
                                  hidden_size, intermediate_size, num_experts, top_k, activation,
                                  sm_count, filter, scratch, scratch_bytes, stream);
}

warp_status_t moe_int4_w4a16_tile_layer_bf16(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeAlignWorkspace& ws, __nv_bfloat16* out_bf16,
    int64_t m, int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    MoeActivation activation, int sm_count, MoeExpertFilter filter, void* scratch,
    size_t scratch_bytes, cudaStream_t stream) noexcept {
    return run_w4a16_layer<__nv_bfloat16>(x_bf16, topk_indices, topk_weights, weights, ws, out_bf16,
                                          m, hidden_size, intermediate_size, num_experts, top_k,
                                          activation, sm_count, filter, scratch, scratch_bytes,
                                          stream);
}

} // namespace warp::kernels
