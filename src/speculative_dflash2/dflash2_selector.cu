#include "dflash2_kernels.hpp"

#include "warp/checked_math.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::speculative_dflash2 {
namespace {

inline constexpr int kSelectorThreads = 256;
inline constexpr int kSelectorWarps = kSelectorThreads / 32;
inline constexpr int kWalkThreads = 32;
inline constexpr uint32_t kMaxTopK = 32U;
inline constexpr uint32_t kFastMaxTopK = 16U;
inline constexpr uint32_t kFastMaxRank = 256U;
inline constexpr uint32_t kMaxGridY = 65535U;

__device__ __forceinline__ bool is_aligned_16_dev(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

__device__ __forceinline__ void load_bf16_row_to_smem_warp(const __nv_bfloat16* src,
                                                           __nv_bfloat16* dst, uint32_t rank,
                                                           int lane) noexcept {
    if (((rank & 7U) == 0U) && is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const uint32_t vec_n = rank >> 3U;
        const auto* const src_v = reinterpret_cast<const uint4*>(src);
        auto* const dst_v = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = static_cast<uint32_t>(lane); i < vec_n; i += 32U) {
            dst_v[i] = src_v[i];
        }
        return;
    }
    for (uint32_t i = static_cast<uint32_t>(lane); i < rank; i += 32U) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ void load_pred_mul_h_to_smem_warp(const __nv_bfloat16* src,
                                                             const float* s_h, float* dst,
                                                             uint32_t rank, int lane) noexcept {
    if (((rank & 7U) == 0U) && is_aligned_16_dev(src)) {
        const uint32_t vec_n = rank >> 3U;
        const auto* const src_v = reinterpret_cast<const uint4*>(src);
        for (uint32_t v = static_cast<uint32_t>(lane); v < vec_n; v += 32U) {
            const uint4 raw = src_v[v];
            const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
            const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
            const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
            const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
            const uint32_t base = v << 3U;
            dst[base + 0U] = __fmul_rn(p0.x, s_h[base + 0U]);
            dst[base + 1U] = __fmul_rn(p0.y, s_h[base + 1U]);
            dst[base + 2U] = __fmul_rn(p1.x, s_h[base + 2U]);
            dst[base + 3U] = __fmul_rn(p1.y, s_h[base + 3U]);
            dst[base + 4U] = __fmul_rn(p2.x, s_h[base + 4U]);
            dst[base + 5U] = __fmul_rn(p2.y, s_h[base + 5U]);
            dst[base + 6U] = __fmul_rn(p3.x, s_h[base + 6U]);
            dst[base + 7U] = __fmul_rn(p3.y, s_h[base + 7U]);
        }
        return;
    }
    for (uint32_t i = static_cast<uint32_t>(lane); i < rank; i += 32U) {
        dst[i] = __fmul_rn(__bfloat162float(src[i]), s_h[i]);
    }
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ const __nv_bfloat16*
dflash2_codebook_row(const __nv_bfloat16* base_cb, const __nv_bfloat16* full_cb,
                     const int32_t* col_of, int32_t id, uint32_t rank) noexcept {
    if (col_of == nullptr) {
        return base_cb + (static_cast<size_t>(id) * static_cast<size_t>(rank));
    }
    const int32_t col = col_of[id];
    if (col >= 0) {
        return base_cb + (static_cast<size_t>(col) * static_cast<size_t>(rank));
    }
    return full_cb + (static_cast<size_t>(id) * static_cast<size_t>(rank));
}

// Warp-level bilinear dot product: sum_{i=0}^{rank-1} fma(__fmul_rn(pred[i], h[i]), succ[i], acc).
// Shared identically by both Gate C1 candidates for bit-exact parity.
__device__ __forceinline__ float
dflash2_selector_dot_warp(const __nv_bfloat16* pred_base_cb, const __nv_bfloat16* pred_full_cb,
                          const __nv_bfloat16* succ_base_cb, const __nv_bfloat16* succ_full_cb,
                          const int32_t* col_of, const float* h_row, int32_t prev_id,
                          int32_t cand_id, uint32_t rank, int lane) noexcept {
    const __nv_bfloat16* const pred_row =
        dflash2_codebook_row(pred_base_cb, pred_full_cb, col_of, prev_id, rank);
    const __nv_bfloat16* const succ_row =
        dflash2_codebook_row(succ_base_cb, succ_full_cb, col_of, cand_id, rank);

    float acc = 0.0F;
    for (uint32_t i = static_cast<uint32_t>(lane); i < rank; i += 32U) {
        const float ph = __fmul_rn(__bfloat162float(pred_row[i]), h_row[i]);
        acc = fmaf(ph, __bfloat162float(succ_row[i]), acc);
    }
    return warp_sum(acc);
}

// Bit-exact Philox4x32-10 uniform [0, 1) draw (salt = 0), matching dflash2_oracle.py and
// src/speculative/speculative_verify.cpp::philox_uniform_f32.
__device__ __forceinline__ float dflash2_philox_uniform_f32(uint64_t seed,
                                                            uint64_t step_idx) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    auto k0 = static_cast<uint32_t>(seed);
    auto k1 = static_cast<uint32_t>(seed >> 32U);
    auto c0 = static_cast<uint32_t>(step_idx);
    auto c1 = static_cast<uint32_t>(step_idx >> 32U);
    uint32_t c2 = 0U;
    uint32_t c3 = 0U;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const auto hi0 = static_cast<uint32_t>(p0 >> 32U);
        const auto lo0 = static_cast<uint32_t>(p0);
        const auto hi1 = static_cast<uint32_t>(p1 >> 32U);
        const auto lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return static_cast<float>(c0 >> 8U) * (1.0F / 16777216.0F);
}

// Single-warp (32 lanes) candidate picker over shared s_id[0..top_k) and s_score[0..top_k).
// Writes normalized probabilities into s_prob[0..top_k), returns picked index in [0, top_k)
// (or -1 if no valid candidate exists), and populates *tok_out and *conf_out on lane 0.
__device__ __forceinline__ int dflash2_step_pick_warp(const int32_t* s_id, const float* s_score,
                                                      float* s_prob, uint32_t top_k,
                                                      uint32_t vocab_size, float temperature,
                                                      uint64_t seed, uint64_t step_pos,
                                                      int32_t& tok_out, float& conf_out) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const bool in_range = static_cast<uint32_t>(lane) < top_k;
    const int32_t my_id = in_range ? s_id[lane] : -1;
    const bool my_valid = in_range && (my_id >= 0) && (static_cast<uint32_t>(my_id) < vocab_size);
    const float my_sc = my_valid ? s_score[lane] : -INFINITY;

    float best_s = (my_valid && !isnan(my_sc)) ? my_sc : -INFINITY;
    int32_t best_id = (my_valid && !isnan(my_sc)) ? my_id : 0x7FFFFFFF;
    int best_k = (my_valid && !isnan(my_sc)) ? lane : -1;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float os = __shfl_xor_sync(0xFFFFFFFFU, best_s, offset);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFU, best_id, offset);
        const int ok = __shfl_xor_sync(0xFFFFFFFFU, best_k, offset);
        const bool other_better =
            (ok >= 0) && ((best_k < 0) || (os > best_s) || ((os == best_s) && (oid < best_id)) ||
                          ((os == best_s) && (oid == best_id) && (ok < best_k)));
        if (other_better) {
            best_s = os;
            best_id = oid;
            best_k = ok;
        }
    }

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFU, my_valid);
    if (valid_mask == 0U) {
        if (in_range) {
            s_prob[lane] = 0.0F;
        }
        tok_out = 0;
        conf_out = 0.0F;
        return -1;
    }

    if (best_k < 0) {
        best_k = __ffs(static_cast<int>(valid_mask)) - 1;
        best_s = -INFINITY;
    }

    const bool finite_best = isfinite(best_s);
    const float e1 = (my_valid && finite_best && (my_sc > -INFINITY)) ? expf(my_sc - best_s) : 0.0F;
    const float z1 = finite_best ? warp_sum(e1) : 1.0F;
    const float conf = (z1 > 0.0F) ? (1.0F / z1) : 0.0F;

    int pick = best_k;
    if (temperature > 0.0F && finite_best) {
        const float inv_t = 1.0F / temperature;
        const float et = (my_valid && (my_sc > -INFINITY))
                             ? ((my_sc == best_s) ? 1.0F : expf((my_sc - best_s) * inv_t))
                             : 0.0F;
        const float zt = warp_sum(et);
        if (in_range) {
            s_prob[lane] = (zt > 0.0F) ? (et / zt) : ((lane == best_k) ? 1.0F : 0.0F);
        }
        __syncwarp();

        if (lane == 0) {
            const float u = dflash2_philox_uniform_f32(seed, step_pos);
            float cdf = 0.0F;
            int last_valid = best_k;
            bool found = false;
            for (uint32_t k = 0U; k < top_k; ++k) {
                const int32_t cid = s_id[k];
                if (cid < 0 || static_cast<uint32_t>(cid) >= vocab_size) {
                    continue;
                }
                last_valid = static_cast<int>(k);
                const float prob = s_prob[k];
                if (prob <= 0.0F) {
                    continue;
                }
                cdf += prob;
                if (!found && u < cdf) {
                    pick = static_cast<int>(k);
                    found = true;
                }
            }
            if (!found) {
                pick = last_valid;
            }
        }
        pick = __shfl_sync(0xFFFFFFFFU, pick, 0);
    } else {
        if (in_range) {
            s_prob[lane] = (lane == best_k) ? 1.0F : 0.0F;
        }
        __syncwarp();
    }

    if (lane == 0) {
        tok_out = s_id[pick];
        conf_out = conf;
    }
    return pick;
}

// ---- Gate C1 Candidate 1: 2-stage parallel pairs + warp walk ------------------------------------

// Fast SMEM-staged pairs kernel (top_k <= 16, rank <= 256): fetches each pred and succ codebook
// row at most ONCE per (p, slot) via coalesced 128-bit uint4 loads (eliminating 16x repeated
// PortableMapped PCIe reads on unlisted tokens) while preserving bit-exact lane reduction order.
__global__ void __launch_bounds__(kSelectorThreads)
    dflash2_candidate_pairs_smem_kernel(const int32_t* topk_ids, const float* h_proj,
                                        const __nv_bfloat16* pred_base_cb,
                                        const __nv_bfloat16* pred_full_cb,
                                        const __nv_bfloat16* succ_base_cb,
                                        const __nv_bfloat16* succ_full_cb, const int32_t* col_of,
                                        const Dflash2GpuSlotMeta* d_meta, float* pairs_scratch,
                                        uint32_t num_drafts, uint32_t top_k, uint32_t selector_rank,
                                        uint32_t vocab_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ alignas(16) float s_h[kFastMaxRank];
    __shared__ alignas(16) float s_ph[kFastMaxTopK][kFastMaxRank];
    __shared__ alignas(16) __nv_bfloat16 s_succ[kFastMaxTopK][kFastMaxRank];
    __shared__ uint8_t s_pred_valid[kFastMaxTopK];
    __shared__ uint8_t s_succ_valid[kFastMaxTopK];

    const uint32_t p = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t step_flat =
        (static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) + static_cast<size_t>(p);
    const int32_t* const row_ids = topk_ids + (step_flat * static_cast<size_t>(top_k));
    const float* const h_row = h_proj + (step_flat * static_cast<size_t>(selector_rank));

    for (uint32_t i = static_cast<uint32_t>(tid); i < selector_rank;
         i += static_cast<uint32_t>(kSelectorThreads)) {
        s_h[i] = h_row[i];
    }
    __syncthreads();

    const uint32_t num_prev = (p == 0U) ? 1U : top_k;
    const int32_t* const prev_ids =
        (p == 0U) ? nullptr
                  : (topk_ids + (((static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) +
                                  (p - 1U)) *
                                 static_cast<size_t>(top_k)));

    // Stage each pred_row * h_row ONCE across the entire (p, slot) block.
    for (uint32_t kp = static_cast<uint32_t>(warp); kp < num_prev;
         kp += static_cast<uint32_t>(kSelectorWarps)) {
        const int32_t prev_id = (p == 0U) ? d_meta[slot].anchor_token_id : prev_ids[kp];
        const bool valid = (prev_id >= 0) && (static_cast<uint32_t>(prev_id) < vocab_size);
        if (lane == 0) {
            s_pred_valid[kp] = valid ? 1U : 0U;
        }
        if (valid) {
            const __nv_bfloat16* const pred_row =
                dflash2_codebook_row(pred_base_cb, pred_full_cb, col_of, prev_id, selector_rank);
            load_pred_mul_h_to_smem_warp(pred_row, s_h, s_ph[kp], selector_rank, lane);
        }
    }

    // Stage each succ_row ONCE across the entire (p, slot) block.
    for (uint32_t k = static_cast<uint32_t>(warp); k < top_k;
         k += static_cast<uint32_t>(kSelectorWarps)) {
        const int32_t cand_id = row_ids[k];
        const bool valid = (cand_id >= 0) && (static_cast<uint32_t>(cand_id) < vocab_size);
        if (lane == 0) {
            s_succ_valid[k] = valid ? 1U : 0U;
        }
        if (valid) {
            const __nv_bfloat16* const succ_row =
                dflash2_codebook_row(succ_base_cb, succ_full_cb, col_of, cand_id, selector_rank);
            load_bf16_row_to_smem_warp(succ_row, s_succ[k], selector_rank, lane);
        }
    }
    __syncthreads();

    const uint32_t total_pairs = num_prev * top_k;
    float* const dst_base =
        pairs_scratch + (step_flat * static_cast<size_t>(top_k) * static_cast<size_t>(top_k));
    for (uint32_t pair = static_cast<uint32_t>(warp); pair < total_pairs;
         pair += static_cast<uint32_t>(kSelectorWarps)) {
        const uint32_t kp = pair / top_k;
        const uint32_t k = pair % top_k;
        if (s_pred_valid[kp] == 0U || s_succ_valid[k] == 0U) {
            continue;
        }
        const float* const ph_row = s_ph[kp];
        const __nv_bfloat16* const succ_row = s_succ[k];
        float acc = 0.0F;
        for (uint32_t i = static_cast<uint32_t>(lane); i < selector_rank; i += 32U) {
            acc = fmaf(ph_row[i], __bfloat162float(succ_row[i]), acc);
        }
        const float dot = warp_sum(acc);
        if (lane == 0) {
            dst_base[(static_cast<size_t>(kp) * static_cast<size_t>(top_k)) + k] = dot;
        }
    }
}

__global__ void __launch_bounds__(kSelectorThreads)
    dflash2_candidate_pairs_kernel(const int32_t* topk_ids, const float* h_proj,
                                   const __nv_bfloat16* pred_base_cb,
                                   const __nv_bfloat16* pred_full_cb,
                                   const __nv_bfloat16* succ_base_cb,
                                   const __nv_bfloat16* succ_full_cb, const int32_t* col_of,
                                   const Dflash2GpuSlotMeta* d_meta, float* pairs_scratch,
                                   uint32_t num_drafts, uint32_t top_k, uint32_t selector_rank,
                                   uint32_t vocab_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t kp = blockIdx.x;
    const uint32_t p = blockIdx.y;
    const uint32_t slot = blockIdx.z;
    if (p == 0U && kp > 0U) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t prev_id =
        (p == 0U) ? d_meta[slot].anchor_token_id
                  : topk_ids[(((static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) +
                               (p - 1U)) *
                              static_cast<size_t>(top_k)) +
                             kp];
    if (prev_id < 0 || static_cast<uint32_t>(prev_id) >= vocab_size) {
        return;
    }

    const size_t step_flat =
        (static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) + static_cast<size_t>(p);
    const int32_t* const row_ids = topk_ids + (step_flat * static_cast<size_t>(top_k));
    const float* const h_row = h_proj + (step_flat * static_cast<size_t>(selector_rank));
    float* const dst =
        pairs_scratch + (((step_flat * static_cast<size_t>(top_k)) + kp) * static_cast<size_t>(top_k));

    for (uint32_t k = static_cast<uint32_t>(warp); k < top_k;
         k += static_cast<uint32_t>(kSelectorWarps)) {
        const int32_t cand_id = row_ids[k];
        if (cand_id < 0 || static_cast<uint32_t>(cand_id) >= vocab_size) {
            continue;
        }
        const float dot =
            dflash2_selector_dot_warp(pred_base_cb, pred_full_cb, succ_base_cb, succ_full_cb,
                                      col_of, h_row, prev_id, cand_id, selector_rank, lane);
        if (lane == 0) {
            dst[k] = dot;
        }
    }
}

__global__ void __launch_bounds__(kWalkThreads)
    dflash2_candidate_walk_kernel(const int32_t* topk_ids, const float* topk_logits,
                                  const float* pairs_scratch, const Dflash2GpuSlotMeta* d_meta,
                                  int32_t* draft_tokens_out, int32_t* draft_topk_ids_out,
                                  float* draft_topk_probs_out, float* draft_conf_out,
                                  const uint64_t* d_seeds, const float* d_temperatures,
                                  uint64_t seed_scalar, float temp_scalar, uint32_t num_drafts,
                                  uint32_t top_k, uint32_t vocab_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ int32_t s_id[kMaxTopK];
    __shared__ float s_score[kMaxTopK];
    __shared__ float s_prob[kMaxTopK];

    const uint32_t slot = blockIdx.x;
    const uint32_t lane = threadIdx.x;

    const Dflash2GpuSlotMeta meta = d_meta[slot];
    const uint64_t slot_seed = (d_seeds != nullptr) ? d_seeds[slot] : seed_scalar;
    const float slot_temp = (d_temperatures != nullptr) ? d_temperatures[slot] : temp_scalar;
    const uint64_t pos0 = (meta.pos0 >= 0) ? static_cast<uint64_t>(meta.pos0) : 0ULL;

    int prev_state = (meta.anchor_token_id >= 0 &&
                      static_cast<uint32_t>(meta.anchor_token_id) < vocab_size)
                         ? 0
                         : static_cast<int>(top_k);

    for (uint32_t p = 0U; p < num_drafts; ++p) {
        const size_t step_flat =
            (static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) + static_cast<size_t>(p);
        const size_t row_off = step_flat * static_cast<size_t>(top_k);

        if (lane < top_k) {
            const int32_t cand_id = topk_ids[row_off + lane];
            s_id[lane] = cand_id;
            const bool valid = (cand_id >= 0) && (static_cast<uint32_t>(cand_id) < vocab_size);
            float sc = -INFINITY;
            if (valid) {
                const bool has_prev = prev_state < static_cast<int>(top_k);
                const float dot =
                    has_prev
                        ? pairs_scratch[(((step_flat * static_cast<size_t>(top_k)) +
                                          static_cast<size_t>(prev_state)) *
                                         static_cast<size_t>(top_k)) +
                                        lane]
                        : 0.0F;
                sc = topk_logits[row_off + lane] + dot;
            }
            s_score[lane] = sc;
        }
        __syncwarp();

        int32_t tok = 0;
        float conf = 0.0F;
        const int pick =
            dflash2_step_pick_warp(s_id, s_score, s_prob, top_k, vocab_size, slot_temp, slot_seed,
                                   pos0 + static_cast<uint64_t>(p), tok, conf);

        if (lane < top_k) {
            if (draft_topk_ids_out != nullptr && draft_topk_ids_out != topk_ids) {
                draft_topk_ids_out[row_off + lane] = s_id[lane];
            }
            if (draft_topk_probs_out != nullptr) {
                draft_topk_probs_out[row_off + lane] = s_prob[lane];
            }
        }
        if (lane == 0U) {
            draft_tokens_out[step_flat] = tok;
            if (draft_conf_out != nullptr) {
                draft_conf_out[step_flat] = conf;
            }
        }
        prev_state = (pick >= 0) ? pick : static_cast<int>(top_k);
        __syncwarp();
    }
}

// ---- Gate C1 Candidate 2: Single-CTA per-slot sequential bilinear selector ----------------------

__global__ void __launch_bounds__(kSelectorThreads)
    dflash2_candidate_path_slots_kernel(
        const int32_t* topk_ids, const float* topk_logits, const float* h_proj,
        const __nv_bfloat16* pred_base_cb, const __nv_bfloat16* pred_full_cb,
        const __nv_bfloat16* succ_base_cb, const __nv_bfloat16* succ_full_cb,
        const int32_t* col_of, const Dflash2GpuSlotMeta* d_meta, int32_t* draft_tokens_out,
        int32_t* draft_topk_ids_out, float* draft_topk_probs_out, float* draft_conf_out,
        const uint64_t* d_seeds, const float* d_temperatures, uint64_t seed_scalar,
        float temp_scalar, uint32_t num_drafts, uint32_t top_k, uint32_t selector_rank,
        uint32_t vocab_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ int32_t s_id[kMaxTopK];
    __shared__ float s_score[kMaxTopK];
    __shared__ float s_prob[kMaxTopK];
    __shared__ alignas(16) float s_ph[kFastMaxRank];
    __shared__ int32_t s_prev_tok;

    const uint32_t slot = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const Dflash2GpuSlotMeta meta = d_meta[slot];
    const uint64_t slot_seed = (d_seeds != nullptr) ? d_seeds[slot] : seed_scalar;
    const float slot_temp = (d_temperatures != nullptr) ? d_temperatures[slot] : temp_scalar;
    const uint64_t pos0 = (meta.pos0 >= 0) ? static_cast<uint64_t>(meta.pos0) : 0ULL;

    if (tid == 0) {
        s_prev_tok = meta.anchor_token_id;
    }
    __syncthreads();

    const bool stage_ph = (selector_rank <= kFastMaxRank);
    for (uint32_t p = 0U; p < num_drafts; ++p) {
        const size_t step_flat =
            (static_cast<size_t>(slot) * static_cast<size_t>(num_drafts)) + static_cast<size_t>(p);
        const size_t row_off = step_flat * static_cast<size_t>(top_k);
        const float* const h_row = h_proj + (step_flat * static_cast<size_t>(selector_rank));
        const int32_t prev_id = s_prev_tok;
        const bool prev_valid = (prev_id >= 0) && (static_cast<uint32_t>(prev_id) < vocab_size);

        if (stage_ph && prev_valid) {
            const __nv_bfloat16* const pred_row =
                dflash2_codebook_row(pred_base_cb, pred_full_cb, col_of, prev_id, selector_rank);
            for (uint32_t i = static_cast<uint32_t>(tid); i < selector_rank;
                 i += static_cast<uint32_t>(kSelectorThreads)) {
                s_ph[i] = __fmul_rn(__bfloat162float(pred_row[i]), h_row[i]);
            }
        }
        __syncthreads();

        for (uint32_t k = static_cast<uint32_t>(warp); k < top_k;
             k += static_cast<uint32_t>(kSelectorWarps)) {
            const int32_t cand_id = topk_ids[row_off + k];
            const bool cand_valid =
                (cand_id >= 0) && (static_cast<uint32_t>(cand_id) < vocab_size);
            float dot = 0.0F;
            if (cand_valid && prev_valid) {
                if (stage_ph) {
                    const __nv_bfloat16* const succ_row = dflash2_codebook_row(
                        succ_base_cb, succ_full_cb, col_of, cand_id, selector_rank);
                    float acc = 0.0F;
                    for (uint32_t i = static_cast<uint32_t>(lane); i < selector_rank; i += 32U) {
                        acc = fmaf(s_ph[i], __bfloat162float(succ_row[i]), acc);
                    }
                    dot = warp_sum(acc);
                } else {
                    dot = dflash2_selector_dot_warp(pred_base_cb, pred_full_cb, succ_base_cb,
                                                    succ_full_cb, col_of, h_row, prev_id, cand_id,
                                                    selector_rank, lane);
                }
            }
            if (lane == 0) {
                s_id[k] = cand_id;
                s_score[k] = cand_valid ? (topk_logits[row_off + k] + dot) : -INFINITY;
            }
        }
        __syncthreads();

        if (warp == 0) {
            int32_t tok = 0;
            float conf = 0.0F;
            const int pick = dflash2_step_pick_warp(
                s_id, s_score, s_prob, top_k, vocab_size, slot_temp, slot_seed,
                pos0 + static_cast<uint64_t>(p), tok, conf);

            if (static_cast<uint32_t>(lane) < top_k) {
                if (draft_topk_ids_out != nullptr && draft_topk_ids_out != topk_ids) {
                    draft_topk_ids_out[row_off + static_cast<size_t>(lane)] = s_id[lane];
                }
                if (draft_topk_probs_out != nullptr) {
                    draft_topk_probs_out[row_off + static_cast<size_t>(lane)] = s_prob[lane];
                }
            }
            if (lane == 0) {
                draft_tokens_out[step_flat] = tok;
                if (draft_conf_out != nullptr) {
                    draft_conf_out[step_flat] = conf;
                }
                s_prev_tok = (pick >= 0) ? tok : -1;
            }
        }
        __syncthreads();
    }
}

[[nodiscard]] bool validate_selector_common(const Dflash2SelectorParams& params) noexcept {
    if (params.topk_ids == nullptr || params.topk_logits == nullptr || params.h_proj == nullptr ||
        params.pred_base_cb == nullptr || params.succ_base_cb == nullptr ||
        params.d_meta == nullptr || params.draft_tokens_out == nullptr ||
        params.num_slots == 0U || params.num_slots > kMaxGridY || params.num_drafts == 0U ||
        params.num_drafts > kMaxGridY || params.top_k == 0U || params.top_k > kMaxTopK ||
        params.selector_rank == 0U || params.vocab_size == 0U ||
        !std::isfinite(params.temperature) || params.temperature < 0.0F) {
        return false;
    }
    if (params.col_of != nullptr &&
        (params.pred_full_cb == nullptr || params.succ_full_cb == nullptr)) {
        return false;
    }
    return true;
}

} // namespace

size_t dflash2_selector_pairs_scratch_bytes(uint32_t num_slots, uint32_t num_drafts,
                                            uint32_t top_k) noexcept {
    if (num_slots == 0U || num_drafts == 0U || top_k == 0U) {
        return 0U;
    }
    uint64_t steps = 0ULL;
    uint64_t k2 = 0ULL;
    uint64_t elems = 0ULL;
    uint64_t bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(num_slots), static_cast<uint64_t>(num_drafts), steps) ||
        !checked_mul(static_cast<uint64_t>(top_k), static_cast<uint64_t>(top_k), k2) ||
        !checked_mul(steps, k2, elems) ||
        !checked_mul(elems, static_cast<uint64_t>(sizeof(float)), bytes)) {
        return 0U;
    }
    return static_cast<size_t>(bytes);
}

warp_status_t dflash2_candidate_path_parallel(const Dflash2SelectorParams& params,
                                              cudaStream_t stream) noexcept {
    if (!validate_selector_common(params) || params.pairs_scratch == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 pairs_block(static_cast<uint32_t>(kSelectorThreads));
    warp_status_t pairs_st = WARP_OK;
    if (params.top_k <= kFastMaxTopK && params.selector_rank <= kFastMaxRank) {
        const dim3 pairs_grid(params.num_drafts, params.num_slots);
        pairs_st = warp::kernels::launch_pdl(
            dflash2_candidate_pairs_smem_kernel, pairs_grid, pairs_block, 0U, stream,
            params.topk_ids, params.h_proj, params.pred_base_cb, params.pred_full_cb,
            params.succ_base_cb, params.succ_full_cb, params.col_of, params.d_meta,
            params.pairs_scratch, params.num_drafts, params.top_k, params.selector_rank,
            params.vocab_size);
    } else {
        const dim3 pairs_grid(params.top_k, params.num_drafts, params.num_slots);
        pairs_st = warp::kernels::launch_pdl(
            dflash2_candidate_pairs_kernel, pairs_grid, pairs_block, 0U, stream, params.topk_ids,
            params.h_proj, params.pred_base_cb, params.pred_full_cb, params.succ_base_cb,
            params.succ_full_cb, params.col_of, params.d_meta, params.pairs_scratch,
            params.num_drafts, params.top_k, params.selector_rank, params.vocab_size);
    }
    if (pairs_st != WARP_OK) {
        return pairs_st;
    }

    const dim3 walk_grid(params.num_slots);
    const dim3 walk_block(static_cast<uint32_t>(kWalkThreads));
    return warp::kernels::launch_pdl(
        dflash2_candidate_walk_kernel, walk_grid, walk_block, 0U, stream, params.topk_ids,
        params.topk_logits, params.pairs_scratch, params.d_meta, params.draft_tokens_out,
        params.draft_topk_ids_out, params.draft_topk_probs_out, params.draft_conf_out,
        params.d_seeds, params.d_temperatures, params.seed, params.temperature, params.num_drafts,
        params.top_k, params.vocab_size);
}

warp_status_t dflash2_candidate_path_slots(const Dflash2SelectorParams& params,
                                           cudaStream_t stream) noexcept {
    if (!validate_selector_common(params)) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(params.num_slots);
    const dim3 block(static_cast<uint32_t>(kSelectorThreads));
    return warp::kernels::launch_pdl(
        dflash2_candidate_path_slots_kernel, grid, block, 0U, stream, params.topk_ids,
        params.topk_logits, params.h_proj, params.pred_base_cb, params.pred_full_cb,
        params.succ_base_cb, params.succ_full_cb, params.col_of, params.d_meta,
        params.draft_tokens_out, params.draft_topk_ids_out, params.draft_topk_probs_out,
        params.draft_conf_out, params.d_seeds, params.d_temperatures, params.seed,
        params.temperature, params.num_drafts, params.top_k, params.selector_rank,
        params.vocab_size);
}

} // namespace warp::speculative_dflash2
