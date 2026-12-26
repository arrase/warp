#include "warp/kernels/moe_gemm.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kAlignThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kAlignWarps = kAlignThreads / kWarpSize; // 8

static_assert(kAlignThreads == kMoeMaxExperts);

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

// 8-warp exclusive prefix sum over 256 threads. Returns exclusive prefix for threadIdx.x and sets
// total_out to the total sum across all 256 threads. Trailing __syncthreads() keeps warp_totals
// hazard-free across back-to-back calls.
__device__ __forceinline__ int block_exclusive_scan_256(int val, int& total_out) noexcept {
    __shared__ int warp_totals[kAlignWarps];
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
        int wt = (lane < kAlignWarps) ? warp_totals[lane] : 0;
#pragma unroll
        for (int off = 1; off < kAlignWarps; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFU, wt, off);
            if (lane >= off) {
                wt += n;
            }
        }
        if (lane < kAlignWarps) {
            warp_totals[lane] = wt;
        }
    }
    __syncthreads();

    const int warp_prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
    total_out = warp_totals[kAlignWarps - 1];
    __syncthreads();
    return warp_prefix + (x - val);
}

// Single-CTA deterministic histogram, block-aligned permutation, small/large M_e split, online
// hot+cold counter update, and optional pinned CpuColdWorklist builder (zero D2H syncs).
__global__ void __launch_bounds__(kAlignThreads)
    moe_align_and_split_kernel(const int32_t* topk_indices, const float* topk_weights,
                               const int32_t* d_expert_slot, const void* const* d_expert_ptrs,
                               uint32_t* d_online_counts, int m, int num_experts, int top_k,
                               int m_e_switch, int block_m, MoeAlignWorkspace ws,
                               CpuColdWorklist* d_pinned_cold_worklist) {
    pdl_wait();

    __shared__ uint8_t s_resident[kMoeMaxExperts];
    __shared__ uint32_t s_total_count[kMoeMaxExperts];
    __shared__ int32_t s_warp_cnt[kAlignWarps][kMoeMaxExperts];
    __shared__ int32_t s_cold_idx[kMoeMaxColdWorklistEntries];
    __shared__ float s_cold_w[kMoeMaxColdWorklistEntries];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = m * top_k;

    if (tid < num_experts) {
        const bool res = (d_expert_ptrs != nullptr)
                             ? (d_expert_ptrs[tid] != nullptr)
                             : ((d_expert_slot == nullptr) || (d_expert_slot[tid] >= 0));
        s_resident[tid] = res ? 1U : 0U;
    } else {
        s_resident[tid] = 0U;
    }
    s_total_count[tid] = 0U;
#pragma unroll
    for (int w = 0; w < kAlignWarps; ++w) {
        s_warp_cnt[w][tid] = 0;
    }
    __syncthreads();

    // Pass 1: Partition [0, total_pairs) into 8 contiguous warp slices for deterministic ordering.
    const uint32_t w_start = static_cast<uint32_t>(
        (static_cast<uint64_t>(warp) * static_cast<uint64_t>(total_pairs)) / kAlignWarps);
    const uint32_t w_end = static_cast<uint32_t>(
        (static_cast<uint64_t>(warp + 1) * static_cast<uint64_t>(total_pairs)) / kAlignWarps);

    for (uint32_t base = w_start; base < w_end; base += static_cast<uint32_t>(kWarpSize)) {
        const uint32_t idx = base + static_cast<uint32_t>(lane);
        const bool in_range = idx < w_end;
        const int e = in_range ? topk_indices[idx] : -1;
        const bool valid = in_range && (e >= 0) && (e < num_experts);
        const unsigned valid_mask = __ballot_sync(0xFFFFFFFFU, valid);
        if (valid) {
            const unsigned peers = __match_any_sync(valid_mask, e);
            const int leader = __ffs(static_cast<int>(peers)) - 1;
            if (lane == leader) {
                const int cnt = __popc(peers);
                atomicAdd(&s_total_count[e], static_cast<uint32_t>(cnt));
                if (s_resident[e] != 0U) {
                    s_warp_cnt[warp][e] += cnt;
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Pass 2: Per-expert prefix sums across warps and across experts, plus online counter updates.
    int res_count = 0;
    if (tid < num_experts) {
        int running = 0;
#pragma unroll
        for (int w = 0; w < kAlignWarps; ++w) {
            const int c = s_warp_cnt[w][tid];
            s_warp_cnt[w][tid] = running;
            running += c;
        }
        res_count = running;
        ws.expert_counts[tid] = res_count;

        const uint32_t total_e = s_total_count[tid];
        if (d_online_counts != nullptr && total_e > 0U) {
            atomicAdd(&d_online_counts[tid], total_e);
        }
    }

    const int n_blocks = (res_count > 0) ? (((res_count - 1) / block_m) + 1) : 0;
    const int is_small = (res_count > 0 && res_count < m_e_switch) ? 1 : 0;
    const int is_large = (res_count >= m_e_switch) ? 1 : 0;

    int total_blocks = 0;
    int total_small = 0;
    int total_large = 0;
    const int block_off = block_exclusive_scan_256(n_blocks, total_blocks);
    const int small_pos = block_exclusive_scan_256(is_small, total_small);
    const int large_pos = block_exclusive_scan_256(is_large, total_large);

    const int total_padded = total_blocks * block_m;
    if (tid < num_experts) {
        const int padded_off = block_off * block_m;
        ws.expert_offsets[tid] = padded_off;
#pragma unroll
        for (int w = 0; w < kAlignWarps; ++w) {
            s_warp_cnt[w][tid] += padded_off;
        }

        if (is_small != 0) {
            ws.d_small_expert_ids[small_pos] = tid;
        }
        if (is_large != 0) {
            ws.d_large_expert_ids[large_pos] = tid;
        }
        for (int lb = 0; lb < n_blocks; ++lb) {
            const int b = block_off + lb;
            const int local_m = lb * block_m;
            const int rem = res_count - local_m;
            ws.expert_ids[b] = tid;
            ws.d_tile_expert_ids[b] = tid;
            ws.d_tile_m_offsets[b] = local_m;
            ws.d_tile_m_counts[b] = (rem < block_m) ? rem : block_m;
        }
    }
    if (tid == 0) {
        ws.expert_offsets[num_experts] = total_padded;
        *ws.d_num_tokens_post_padded = total_padded;
        *ws.d_num_m_blocks = total_blocks;
        *ws.d_num_small_experts = total_small;
        *ws.d_num_large_experts = total_large;
    }

    // Pre-fill active padded range with sentinel total_pairs so every unused block tail is exact.
    const auto total_padded_u32 = static_cast<uint32_t>(total_padded);
    for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_padded_u32;
         idx += static_cast<uint32_t>(kAlignThreads)) {
        ws.sorted_token_ids[idx] = total_pairs;
    }
    __syncthreads();

    // Pass 3: Deterministic zero-atomic scatter into sorted_token_ids (ascending pair_idx).
    for (uint32_t base = w_start; base < w_end; base += static_cast<uint32_t>(kWarpSize)) {
        const uint32_t idx = base + static_cast<uint32_t>(lane);
        const bool in_range = idx < w_end;
        const int e = in_range ? topk_indices[idx] : -1;
        const bool resident = in_range && (e >= 0) && (e < num_experts) && (s_resident[e] != 0U);
        const unsigned res_mask = __ballot_sync(0xFFFFFFFFU, resident);
        if (resident) {
            const unsigned peers = __match_any_sync(res_mask, e);
            const int leader = __ffs(static_cast<int>(peers)) - 1;
            const int rank = __popc(peers & ((1U << lane) - 1U));
            int base_pos = 0;
            if (lane == leader) {
                base_pos = s_warp_cnt[warp][e];
                s_warp_cnt[warp][e] = base_pos + __popc(peers);
            }
            base_pos = __shfl_sync(peers, base_pos, leader);
            ws.sorted_token_ids[base_pos + rank] = static_cast<int32_t>(idx);
        }
        __syncwarp();
    }

    // Pass 4 (optional): Populate host-pinned CpuColdWorklist directly for M = 1..16, top_k <= 8.
    if (d_pinned_cold_worklist != nullptr) {
        if (tid < total_pairs) {
            s_cold_idx[tid] = topk_indices[tid];
            s_cold_w[tid] = topk_weights[tid];
        }
        __syncthreads();

        const int is_cold =
            (tid < num_experts && s_resident[tid] == 0U && s_total_count[tid] > 0U) ? 1 : 0;
        int num_cold = 0;
        const int cold_pos = block_exclusive_scan_256(is_cold, num_cold);

        if (is_cold != 0 && cold_pos < kMoeMaxColdWorklistEntries) {
            CpuColdExpertEntry* dst = &d_pinned_cold_worklist->entries[cold_pos];
            dst->expert_id = tid;
            dst->reserved[0] = 0U;
            dst->reserved[1] = 0U;
            dst->reserved[2] = 0U;
            dst->pad[0] = 0U;
            dst->pad[1] = 0U;
            int tok_cnt = 0;
            for (int p = 0; p < total_pairs; ++p) {
                if (s_cold_idx[p] == tid && tok_cnt < kMoeMaxColdTokens) {
                    dst->token_ids[tok_cnt] = static_cast<uint8_t>(p / top_k);
                    dst->weights[tok_cnt] = s_cold_w[p];
                    ++tok_cnt;
                }
            }
            dst->token_count = static_cast<uint8_t>(tok_cnt);
            for (int k = tok_cnt; k < kMoeMaxColdTokens; ++k) {
                dst->token_ids[k] = 0U;
                dst->weights[k] = 0.0F;
            }
        }
        if (tid == 0) {
            d_pinned_cold_worklist->num_cold_experts = static_cast<uint32_t>(num_cold);
            d_pinned_cold_worklist->num_tokens = static_cast<uint32_t>(m);
            d_pinned_cold_worklist->reserved[0] = 0U;
            d_pinned_cold_worklist->reserved[1] = 0U;
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t moe_align_and_split(const int32_t* topk_indices, const float* topk_weights,
                                  const int32_t* d_expert_slot, const void* const* d_expert_ptrs,
                                  uint32_t* d_online_counts, int64_t m, int32_t num_experts,
                                  int32_t top_k, int64_t m_e_switch, int32_t block_m, void* scratch,
                                  size_t scratch_bytes, CpuColdWorklist* d_pinned_cold_worklist,
                                  MoeAlignWorkspace* workspace_out, cudaStream_t stream) noexcept {
    if (topk_indices == nullptr || m <= 0LL ||
        m > static_cast<int64_t>(std::numeric_limits<int>::max()) || num_experts <= 0 ||
        num_experts > kMoeMaxExperts || top_k <= 0 || top_k > num_experts || top_k > kMoeMaxTopK ||
        m_e_switch <= 0LL || block_m <= 0 || !is_aligned(topk_indices, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_expert_slot != nullptr && !is_aligned(d_expert_slot, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_expert_ptrs != nullptr && !is_aligned(d_expert_ptrs, alignof(const void*))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_online_counts != nullptr && !is_aligned(d_online_counts, alignof(uint32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_pinned_cold_worklist != nullptr) {
        if (topk_weights == nullptr || !is_aligned(topk_weights, alignof(float)) ||
            !is_aligned(d_pinned_cold_worklist, alignof(CpuColdWorklist)) ||
            m > static_cast<int64_t>(kMoeMaxColdTokens) || top_k > kMoeMaxColdTopK) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const MoeAlignScratchLayout layout = moe_align_scratch_layout(m, num_experts, top_k, block_m);
    if (layout.total_bytes == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const MoeAlignWorkspace ws = bind_moe_align_workspace(scratch, scratch_bytes, layout);
    if (ws.sorted_token_ids == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (workspace_out != nullptr) {
        *workspace_out = ws;
    }

    const int clamped_switch = (m_e_switch > static_cast<int64_t>(std::numeric_limits<int>::max()))
                                   ? std::numeric_limits<int>::max()
                                   : static_cast<int>(m_e_switch);

    return launch_pdl(moe_align_and_split_kernel, dim3(1U), dim3(kAlignThreads), 0U, stream,
                      topk_indices, topk_weights, d_expert_slot, d_expert_ptrs, d_online_counts,
                      static_cast<int>(m), static_cast<int>(num_experts), static_cast<int>(top_k),
                      clamped_switch, static_cast<int>(block_m), ws, d_pinned_cold_worklist);
}

warp_status_t moe_align_and_split(const int32_t* topk_indices, const float* topk_weights,
                                  const int32_t* d_expert_slot, uint32_t* d_online_counts,
                                  int64_t m, int32_t num_experts, int32_t top_k, int64_t m_e_switch,
                                  int32_t block_m, void* scratch, size_t scratch_bytes,
                                  CpuColdWorklist* d_pinned_cold_worklist,
                                  MoeAlignWorkspace* workspace_out, cudaStream_t stream) noexcept {
    return moe_align_and_split(topk_indices, topk_weights, d_expert_slot, nullptr, d_online_counts,
                               m, num_experts, top_k, m_e_switch, block_m, scratch, scratch_bytes,
                               d_pinned_cold_worklist, workspace_out, stream);
}

} // namespace warp::kernels
