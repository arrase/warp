#include "qsa_internal.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace warp::qsa::detail {
namespace {

inline constexpr int kRadixThreshThreads = 512;
inline constexpr int kRadixThreshWarps = kRadixThreshThreads / kWarpSize; // 16 warps
inline constexpr uint32_t kRadix11Bins = 2048U;
inline constexpr int kTailOnlyThreads = 256;

__device__ __forceinline__ void resolve_row_kv_counts(const int32_t* d_positions,
                                                      const int32_t* d_kv_lens, uint32_t row,
                                                      uint32_t max_groups, uint32_t compress_ratio,
                                                      uint32_t& complete_groups,
                                                      uint32_t& tail_count) noexcept {
    const int32_t q_pos = d_positions[row];
    const int32_t raw_kv = (d_kv_lens != nullptr)
                               ? ((d_kv_lens[row] < (q_pos + 1)) ? d_kv_lens[row] : (q_pos + 1))
                               : (q_pos + 1);
    const uint32_t eff_kv = (raw_kv > 0) ? static_cast<uint32_t>(raw_kv) : 0U;
    uint32_t cg = eff_kv / compress_ratio;
    tail_count = eff_kv - (cg * compress_ratio);
    if (cg > max_groups) {
        cg = max_groups;
        tail_count = 0U;
    }
    complete_groups = cg;
}

// Block-wide exclusive prefix sum of a 0/1 predicate across kThreads threads.
// Preserves strict ascending thread order with zero atomicAdd nondeterminism.
template <int kThreads>
__device__ __forceinline__ uint32_t block_exclusive_scan_bit(uint32_t flag, uint32_t* s_warp_totals,
                                                             uint32_t& out_total) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;

    const uint32_t mask = __ballot_sync(0xFFFFFFFFU, flag != 0U);
    const uint32_t lower_mask = (1U << lane) - 1U;
    const uint32_t in_warp = static_cast<uint32_t>(__popc(mask & lower_mask));
    const uint32_t warp_cnt = static_cast<uint32_t>(__popc(mask));

    if (lane == 0U) {
        s_warp_totals[warp] = warp_cnt;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        uint32_t running = 0U;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const uint32_t c = s_warp_totals[w];
            s_warp_totals[w] = running;
            running += c;
        }
        s_warp_totals[kWarps] = running;
    }
    __syncthreads();

    const uint32_t warp_off = s_warp_totals[warp];
    out_total = s_warp_totals[kWarps];
    __syncthreads();
    return warp_off + in_warp;
}

// In-place descending bitonic sort of `n` (power-of-two) 64-bit composite keys in SMEM.
__device__ __forceinline__ void block_bitonic_sort_desc(uint64_t* keys, uint32_t n) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;
    for (uint32_t size = 2U; size <= n; size <<= 1U) {
        for (uint32_t half = size >> 1U; half > 0U; half >>= 1U) {
            for (uint32_t i = tid; i < n; i += stride) {
                const uint32_t partner = i ^ half;
                if (partner > i) {
                    const uint64_t a = keys[i];
                    const uint64_t b = keys[partner];
                    const bool dir_desc = ((i & size) == 0U);
                    if (dir_desc ? (a < b) : (a > b)) {
                        keys[i] = b;
                        keys[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Writes sorted winning groups (expanded by compress_ratio) followed immediately by 0..(R-1)
// incomplete tail tokens and trailing -1 padding into selected_indices_out[row, 0..max_selected).
__device__ __forceinline__ void
write_compact_selection(const uint64_t* s_sorted_keys, uint32_t selected_groups,
                        uint32_t complete_groups, uint32_t tail_count, uint32_t compress_ratio,
                        uint32_t max_selected, int32_t* selected_indices_out,
                        int32_t* selected_counts_out, uint32_t row) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;
    const uint32_t group_tokens = selected_groups * compress_ratio;
    const uint32_t total_selected = group_tokens + tail_count;
    const uint32_t tail_base = complete_groups * compress_ratio;

    int32_t* const out_row =
        selected_indices_out + (static_cast<size_t>(row) * static_cast<size_t>(max_selected));

    for (uint32_t i = tid; i < max_selected; i += stride) {
        if (i < group_tokens) {
            const uint32_t slot = i / compress_ratio;
            const uint32_t off = i - (slot * compress_ratio);
            const uint32_t grp = unpack_topk_group_idx(s_sorted_keys[slot]);
            out_row[i] = static_cast<int32_t>((grp * compress_ratio) + off);
        } else if (i < total_selected) {
            out_row[i] = static_cast<int32_t>(tail_base + (i - group_tokens));
        } else {
            out_row[i] = -1;
        }
    }
    if (tid == 0U) {
        selected_counts_out[row] = static_cast<int32_t>(total_selected);
    }
}

// Finds pivot bucket `pivot_b` scanning bins descending (`num_bins - 1` down to `0`) where
// sum_{b > pivot_b} hist[b] < remaining_k <= sum_{b >= pivot_b} hist[b].
__device__ __forceinline__ void find_radix_pivot(const uint32_t* s_hist, uint32_t num_bins,
                                                 uint32_t remaining_k, uint32_t& pivot_b,
                                                 uint32_t& gt_count, uint32_t& eq_count) noexcept {
    uint32_t acc = 0U;
    uint32_t chosen = 0U;
    for (int b = static_cast<int>(num_bins) - 1; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (acc + c >= remaining_k) {
            chosen = static_cast<uint32_t>(b);
            eq_count = c;
            break;
        }
        acc += c;
    }
    pivot_b = chosen;
    gt_count = acc;
}

__global__ void __launch_bounds__(kTailOnlyThreads)
    qsa_topk_tail_only_kernel(const int32_t* d_positions, const int32_t* d_kv_lens,
                              int32_t* selected_indices_out, int32_t* selected_counts_out,
                              uint32_t compress_ratio, uint32_t max_selected) {
    warp::kernels::pdl_wait();

    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    uint32_t complete_groups = 0U;
    uint32_t tail_count = 0U;
    resolve_row_kv_counts(d_positions, d_kv_lens, row, 0U, compress_ratio, complete_groups,
                          tail_count);

    warp::kernels::pdl_launch_dependents();
    write_compact_selection(nullptr, 0U, 0U, tail_count, compress_ratio, max_selected,
                            selected_indices_out, selected_counts_out, row);
}

// ============================================================================
// RadixThreshold topk_512 (DeepSelect-style 11+11+10 bit histogram/threshold scan +
// strict ascending single-buffer block-prefix compaction + SMEM bitonic sort).
// ============================================================================
__global__ void __launch_bounds__(kRadixThreshThreads)
    qsa_topk_radix_threshold_kernel(const float* d_scores, const int32_t* d_positions,
                                    const int32_t* d_kv_lens, void* topk_scratch,
                                    size_t topk_row_stride_bytes, int32_t* selected_indices_out,
                                    int32_t* selected_counts_out, int tile_row_offset,
                                    uint32_t max_groups, uint32_t k_groups, uint32_t pow2_k,
                                    uint32_t compress_ratio, uint32_t max_selected) {
    warp::kernels::pdl_wait();

    extern __shared__ uint64_t s_winners[]; // [pow2_k]
    __shared__ uint32_t s_hist[kRadix11Bins];
    __shared__ uint32_t s_scan[kRadixThreshWarps + 1];
    __shared__ uint32_t s_meta[3]; // [0]=pivot_b, [1]=gt_count, [2]=eq_count

    const uint32_t local_row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t row = static_cast<uint32_t>(tile_row_offset) + local_row;
    const uint32_t tid = threadIdx.x;

    uint32_t complete_groups = 0U;
    uint32_t tail_count = 0U;
    resolve_row_kv_counts(d_positions, d_kv_lens, row, max_groups, compress_ratio, complete_groups,
                          tail_count);

    const float* const scores = d_scores + (static_cast<size_t>(local_row) * max_groups);
    const uint32_t sel_groups = (complete_groups < k_groups) ? complete_groups : k_groups;

    if (sel_groups == 0U) {
        warp::kernels::pdl_launch_dependents();
        write_compact_selection(s_winners, 0U, complete_groups, tail_count, compress_ratio,
                                max_selected, selected_indices_out, selected_counts_out, row);
        return;
    }

    // Fast path when all complete groups fit within k_groups.
    if (complete_groups <= k_groups) {
        for (uint32_t i = tid; i < pow2_k; i += kRadixThreshThreads) {
            s_winners[i] = (i < complete_groups) ? make_topk_key64(scores[i], i) : 0ULL;
        }
        __syncthreads();
        block_bitonic_sort_desc(s_winners, pow2_k);
        warp::kernels::pdl_launch_dependents();
        write_compact_selection(s_winners, sel_groups, complete_groups, tail_count, compress_ratio,
                                max_selected, selected_indices_out, selected_counts_out, row);
        return;
    }

    // Single-buffer in-place radix compaction: pass 0 writes [0..next_cand_cnt) into cand_buf;
    // pass 1 loads tile [base..base+512) before block_exclusive_scan_bit barriers and writes
    // dst_pos <= base + tid < base + 512 (strictly disjoint from future tiles).
    auto* const row_scratch = static_cast<uint8_t*>(topk_scratch) +
                              (static_cast<size_t>(local_row) * topk_row_stride_bytes);
    auto* const cand_buf = reinterpret_cast<uint32_t*>(row_scratch);

    uint32_t win_count = 0U;
    uint32_t remaining_k = sel_groups;
    uint32_t cand_count = complete_groups;
    bool use_cand_buf = false;

    // 3 radix passes: shift 21 (11 bits), shift 10 (11 bits), shift 0 (10 bits).
    constexpr uint32_t kShifts[3] = {21U, 10U, 0U};
    constexpr uint32_t kMasks[3] = {2047U, 2047U, 1023U};
    constexpr uint32_t kBins[3] = {2048U, 2048U, 1024U};

    for (int pass = 0; pass < 3; ++pass) {
        if (remaining_k == 0U) {
            break;
        }
        const uint32_t shift = kShifts[pass];
        const uint32_t mask = kMasks[pass];
        const uint32_t num_bins = kBins[pass];

        for (uint32_t b = tid; b < num_bins; b += kRadixThreshThreads) {
            s_hist[b] = 0U;
        }
        __syncthreads();

        for (uint32_t i = tid; i < cand_count; i += kRadixThreshThreads) {
            const uint32_t g = use_cand_buf ? cand_buf[i] : i;
            const uint32_t bucket = (float_to_ordered_u32(scores[g]) >> shift) & mask;
            atomicAdd(&s_hist[bucket], 1U);
        }
        __syncthreads();

        if (tid == 0U) {
            uint32_t piv = 0U;
            uint32_t gt = 0U;
            uint32_t eq = 0U;
            find_radix_pivot(s_hist, num_bins, remaining_k, piv, gt, eq);
            s_meta[0] = piv;
            s_meta[1] = gt;
            s_meta[2] = eq;
        }
        __syncthreads();

        const uint32_t pivot_b = s_meta[0];
        const uint32_t total_gt = s_meta[1];
        const uint32_t eq_count = s_meta[2];
        const uint32_t eq_win_base = win_count + total_gt;
        const uint32_t eq_win_needed = (sel_groups > eq_win_base) ? (sel_groups - eq_win_base) : 0U;

        // Strict ascending block-prefix compaction: > pivot_b go to s_winners, == pivot_b go to
        // cand_buf (preserving strict ascending group index order for deterministic tie-breaks).
        uint32_t next_cand_cnt = 0U;
        const uint32_t tile_limit =
            ((cand_count + kRadixThreshThreads - 1U) / kRadixThreshThreads) * kRadixThreshThreads;

        for (uint32_t base = 0U; base < tile_limit; base += kRadixThreshThreads) {
            const uint32_t i = base + tid;
            const bool valid = (i < cand_count);
            uint32_t g = 0U;
            float sc = 0.0F;
            uint32_t is_gt = 0U;
            uint32_t is_eq = 0U;
            if (valid) {
                g = use_cand_buf ? cand_buf[i] : i;
                sc = scores[g];
                const uint32_t bucket = (float_to_ordered_u32(sc) >> shift) & mask;
                is_gt = (bucket > pivot_b) ? 1U : 0U;
                is_eq = (bucket == pivot_b) ? 1U : 0U;
            }

            uint32_t tile_gt = 0U;
            const uint32_t gt_off =
                block_exclusive_scan_bit<kRadixThreshThreads>(is_gt, s_scan, tile_gt);
            if (is_gt != 0U) {
                s_winners[win_count + gt_off] = make_topk_key64(sc, g);
            }
            win_count += tile_gt;

            uint32_t tile_eq = 0U;
            const uint32_t eq_off =
                block_exclusive_scan_bit<kRadixThreshThreads>(is_eq, s_scan, tile_eq);
            if (is_eq != 0U) {
                const uint32_t dst_pos = next_cand_cnt + eq_off;
                if (pass == 2) {
                    // Final pass: all == pivot_b share the exact 32-bit float score and arrive in
                    // strict ascending group index order -> place at [eq_win_base .. sel_groups).
                    if (dst_pos < eq_win_needed) {
                        s_winners[eq_win_base + dst_pos] = make_topk_key64(sc, g);
                    }
                } else {
                    cand_buf[dst_pos] = g;
                }
            }
            next_cand_cnt += tile_eq;
        }
        __syncthreads();

        if (pass == 2) {
            win_count = sel_groups;
            remaining_k = 0U;
        } else {
            remaining_k = sel_groups - win_count;
            if (remaining_k > 0U && eq_count == remaining_k) {
                for (uint32_t i = tid; i < eq_count; i += kRadixThreshThreads) {
                    const uint32_t g = cand_buf[i];
                    s_winners[win_count + i] = make_topk_key64(scores[g], g);
                }
                __syncthreads();
                win_count = sel_groups;
                remaining_k = 0U;
                break;
            }
            cand_count = next_cand_cnt;
            use_cand_buf = true;
        }
    }

    for (uint32_t i = sel_groups + tid; i < pow2_k; i += kRadixThreshThreads) {
        s_winners[i] = 0ULL;
    }
    __syncthreads();

    block_bitonic_sort_desc(s_winners, pow2_k);
    warp::kernels::pdl_launch_dependents();
    write_compact_selection(s_winners, sel_groups, complete_groups, tail_count, compress_ratio,
                            max_selected, selected_indices_out, selected_counts_out, row);
}

} // namespace

warp_status_t qsa_launch_topk_tail_only(const int32_t* d_positions, const int32_t* d_kv_lens,
                                        int32_t* selected_indices_out, int32_t* selected_counts_out,
                                        int total_rows, uint32_t compress_ratio,
                                        uint32_t max_selected, cudaStream_t stream) noexcept {
    return warp::kernels::launch_pdl(
        qsa_topk_tail_only_kernel, dim3(static_cast<uint32_t>(total_rows)), dim3(kTailOnlyThreads),
        0U, stream, d_positions, d_kv_lens, selected_indices_out, selected_counts_out,
        compress_ratio, max_selected);
}

warp_status_t qsa_launch_topk_tile(const float* d_scores, const int32_t* d_positions,
                                   const int32_t* d_kv_lens, void* topk_scratch,
                                   size_t topk_row_stride_bytes, int32_t* selected_indices_out,
                                   int32_t* selected_counts_out, int tile_row_offset, int sub_rows,
                                   uint32_t max_groups, uint32_t k_groups, uint32_t compress_ratio,
                                   uint32_t max_selected, cudaStream_t stream) noexcept {
    const uint32_t pow2_k = next_pow2_u32(k_groups);
    const size_t winners_smem = static_cast<size_t>(pow2_k) * sizeof(uint64_t);

    return warp::kernels::launch_pdl(
        qsa_topk_radix_threshold_kernel, dim3(static_cast<uint32_t>(sub_rows)),
        dim3(kRadixThreshThreads), winners_smem, stream, d_scores, d_positions, d_kv_lens,
        topk_scratch, topk_row_stride_bytes, selected_indices_out, selected_counts_out,
        tile_row_offset, max_groups, k_groups, pow2_k, compress_ratio, max_selected);
}

} // namespace warp::qsa::detail
