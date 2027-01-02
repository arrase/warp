#include "warp/sampling/sampling_gpu.hpp"

#include "warp/checked_math.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::sampling {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
inline constexpr int kMaxChunksPerRow = 32;
inline constexpr int kChunkTargetElems = 1024;
inline constexpr int kBiasSmemCap = 64;
inline constexpr int kCandCap = kBlockThreads * 4;
inline constexpr int kBitmaskMaxBlocksX = 32;
inline constexpr uint32_t kUnlimitedTieQuota = 0xFFFFFFFFU;
inline constexpr uint32_t kSpecVerifyPhiloxSalt = 0x53504543U;
inline constexpr float kQ32Scale = 4294967296.0F; // 2^32, exact power of two in FP32

struct alignas(16) ChunkPartial {
    float max_val;
    int32_t argmax_id;
    float sum_exp;
    float forced_logit;
    int32_t has_forced;
    int32_t top_count;
    float draft_max_val;
    float draft_sum_exp;
    int32_t top_ids[kMaxTopLogprobs];
    float top_vals[kMaxTopLogprobs];
};
static_assert(sizeof(ChunkPartial) == 192U);
static_assert((sizeof(ChunkPartial) * static_cast<size_t>(kMaxChunksPerRow)) %
                  kSamplingScratchAlignBytes ==
              0U);

struct alignas(16) ForcedChunkPartial {
    float max_val;
    int32_t argmax_id;
    float sum_exp;
    float target_logit;
    int32_t has_target;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};
static_assert(sizeof(ForcedChunkPartial) == 32U);
static_assert(sizeof(ForcedChunkPartial) <= sizeof(ChunkPartial));

[[nodiscard]] inline bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

[[nodiscard]] __host__ __device__ inline int choose_num_chunks(int vocab_size) noexcept {
    const int chunks = (vocab_size + kChunkTargetElems - 1) / kChunkTargetElems;
    if (chunks < 1) {
        return 1;
    }
    return (chunks > kMaxChunksPerRow) ? kMaxChunksPerRow : chunks;
}

__device__ __forceinline__ bool is_better_pair(float val_a, int32_t id_a, float val_b,
                                               int32_t id_b) noexcept {
    if (id_a < 0) {
        return false;
    }
    if (id_b < 0) {
        return true;
    }
    return (val_a > val_b) || (val_a == val_b && id_a < id_b);
}

__device__ __forceinline__ void warp_reduce_max_pair(float& val, int32_t& id) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(0xFFFFFFFFU, val, offset);
        const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFU, id, offset);
        if (is_better_pair(other_val, other_id, val, id)) {
            val = other_val;
            id = other_id;
        }
    }
}

__device__ __forceinline__ void warp_reduce_max_triple(float& val, int32_t& id,
                                                       int32_t& slot) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(0xFFFFFFFFU, val, offset);
        const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFU, id, offset);
        const int32_t other_slot = __shfl_xor_sync(0xFFFFFFFFU, slot, offset);
        if (is_better_pair(other_val, other_id, val, id)) {
            val = other_val;
            id = other_id;
            slot = other_slot;
        }
    }
}

__device__ __forceinline__ float warp_sum_deterministic(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32_deterministic(uint32_t v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_sum_u64_deterministic(uint64_t v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t lo = __shfl_down_sync(0xFFFFFFFFU, static_cast<uint32_t>(v), offset);
        const uint32_t hi = __shfl_down_sync(0xFFFFFFFFU, static_cast<uint32_t>(v >> 32U), offset);
        v += (static_cast<uint64_t>(hi) << 32U) | static_cast<uint64_t>(lo);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_inclusive_scan_u64(uint64_t v) noexcept {
    const uint32_t lane = threadIdx.x & 31U;
#pragma unroll
    for (uint32_t offset = 1U; offset < 32U; offset <<= 1U) {
        const uint32_t lo = __shfl_up_sync(0xFFFFFFFFU, static_cast<uint32_t>(v), offset);
        const uint32_t hi = __shfl_up_sync(0xFFFFFFFFU, static_cast<uint32_t>(v >> 32U), offset);
        if (lane >= offset) {
            v += (static_cast<uint64_t>(hi) << 32U) | static_cast<uint64_t>(lo);
        }
    }
    return v;
}

__device__ __forceinline__ void online_softmax_update(float v, int32_t id, float& max_val,
                                                      int32_t& argmax_id, float& sum_exp) noexcept {
    if (!isfinite(v)) {
        return;
    }
    if (argmax_id < 0 || v > max_val) {
        if (argmax_id >= 0) {
            sum_exp = fmaf(sum_exp, expf(max_val - v), 1.0F);
        } else {
            sum_exp = 1.0F;
        }
        max_val = v;
        argmax_id = id;
    } else {
        if (v == max_val && id < argmax_id) {
            argmax_id = id;
        }
        sum_exp += expf(v - max_val);
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) noexcept {
    // Canonicalize -0.0F to +0.0F so both zero representations share one radix key.
    if (f == 0.0F) {
        f = 0.0F;
    }
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mask = ((bits & 0x80000000U) != 0U) ? 0xFFFFFFFFU : 0x80000000U;
    return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) noexcept {
    const uint32_t mask = ((u & 0x80000000U) != 0U) ? 0x80000000U : 0xFFFFFFFFU;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ uint64_t weight_q32(float v, float global_max, float inv_t) noexcept {
    const float w = expf((v - global_max) * inv_t);
    return static_cast<uint64_t>(fminf(fmaxf(w, 0.0F), 1.0F) * kQ32Scale);
}

__device__ __forceinline__ uint2 philox4x32_10_pair(uint64_t seed, uint64_t step_idx,
                                                    uint32_t salt) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32U);
    uint32_t c0 = static_cast<uint32_t>(step_idx);
    uint32_t c1 = static_cast<uint32_t>(step_idx >> 32U);
    uint32_t c2 = salt;
    uint32_t c3 = 0U;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(kM0, c0);
        const uint32_t lo0 = kM0 * c0;
        const uint32_t hi1 = __umulhi(kM1, c2);
        const uint32_t lo1 = kM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return make_uint2(c0, c1);
}

__device__ __forceinline__ uint32_t philox4x32_10_first(uint64_t seed, uint64_t step_idx) noexcept {
    return philox4x32_10_pair(seed, step_idx, 0U).x;
}

__device__ __forceinline__ bool bitmask_allows(const uint32_t* d_bitmask, int32_t id) noexcept {
    if (d_bitmask == nullptr) {
        return true;
    }
    const uint32_t word = d_bitmask[id >> 5];
    return ((word >> static_cast<uint32_t>(id & 31)) & 1U) != 0U;
}

__device__ __forceinline__ float
transform_logit(float v, int32_t id, float softcap, const LogitBiasEntry* d_bias_entries,
                int32_t bias_offset, int32_t bias_count, const int32_t* smem_bias_id,
                const float* smem_bias_val, int32_t local_bias_count, int32_t local_min_id,
                int32_t local_max_id, int32_t bias_overflow, const uint32_t* d_bitmask) noexcept {
    if (softcap > 0.0F) {
        v = softcap * tanhf(v / softcap);
    }
    if (local_bias_count > 0 || bias_overflow != 0) {
        if (bias_overflow == 0) {
            if (id >= local_min_id && id <= local_max_id) {
                for (int32_t i = 0; i < local_bias_count; ++i) {
                    if (smem_bias_id[i] == id) {
                        const float b = smem_bias_val[i];
                        if (isinf(b) && b < 0.0F) {
                            v = -INFINITY;
                        } else {
                            v += b;
                        }
                    }
                }
            }
        } else {
            for (int32_t i = 0; i < bias_count; ++i) {
                const LogitBiasEntry entry = d_bias_entries[bias_offset + i];
                if (entry.token_id == id) {
                    if (isinf(entry.bias) && entry.bias < 0.0F) {
                        v = -INFINITY;
                    } else {
                        v += entry.bias;
                    }
                }
            }
        }
    }
    if (!bitmask_allows(d_bitmask, id)) {
        v = -INFINITY;
    }
    return v;
}

__device__ __forceinline__ void insert_into_sorted_top_k(float* smem_top_val, int32_t* smem_top_id,
                                                         int top_k_out, float cv,
                                                         int32_t cid) noexcept {
    if (!is_better_pair(cv, cid, smem_top_val[top_k_out - 1], smem_top_id[top_k_out - 1])) {
        return;
    }
    int pos = top_k_out - 1;
    while (pos > 0 && is_better_pair(cv, cid, smem_top_val[pos - 1], smem_top_id[pos - 1])) {
        smem_top_val[pos] = smem_top_val[pos - 1];
        smem_top_id[pos] = smem_top_id[pos - 1];
        --pos;
    }
    smem_top_val[pos] = cv;
    smem_top_id[pos] = cid;
}

__device__ __forceinline__ void
merge_candidates_into_top_k(int top_k_out, int n_cand, float* smem_cand_val, int32_t* smem_cand_id,
                            float* smem_top_val, int32_t* smem_top_id, float* smem_warp_max,
                            int32_t* smem_warp_id, int32_t* smem_warp_slot,
                            int32_t* smem_peel_done) noexcept {
    if (n_cand <= 16) {
        if (threadIdx.x == 0U) {
            for (int c = 0; c < n_cand; ++c) {
                insert_into_sorted_top_k(smem_top_val, smem_top_id, top_k_out, smem_cand_val[c],
                                         smem_cand_id[c]);
            }
        }
        __syncthreads();
        return;
    }

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    for (int peel = 0; peel < top_k_out; ++peel) {
        float best_v = -INFINITY;
        int32_t best_id = -1;
        int32_t best_slot = -1;
        for (int j = static_cast<int>(threadIdx.x); j < n_cand; j += kBlockThreads) {
            const int32_t cid = smem_cand_id[j];
            if (cid >= 0) {
                const float cv = smem_cand_val[j];
                if (is_better_pair(cv, cid, best_v, best_id)) {
                    best_v = cv;
                    best_id = cid;
                    best_slot = j;
                }
            }
        }
        warp_reduce_max_triple(best_v, best_id, best_slot);
        if (lane == 0) {
            smem_warp_max[warp] = best_v;
            smem_warp_id[warp] = best_id;
            smem_warp_slot[warp] = best_slot;
        }
        __syncthreads();

        if (threadIdx.x == 0U) {
            float g_v = -INFINITY;
            int32_t g_id = -1;
            int32_t g_slot = -1;
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                if (is_better_pair(smem_warp_max[w], smem_warp_id[w], g_v, g_id)) {
                    g_v = smem_warp_max[w];
                    g_id = smem_warp_id[w];
                    g_slot = smem_warp_slot[w];
                }
            }
            if (g_id >= 0 && is_better_pair(g_v, g_id, smem_top_val[top_k_out - 1],
                                            smem_top_id[top_k_out - 1])) {
                smem_cand_id[g_slot] = -1;
                insert_into_sorted_top_k(smem_top_val, smem_top_id, top_k_out, g_v, g_id);
                *smem_peel_done = 0;
            } else {
                *smem_peel_done = 1;
            }
        }
        __syncthreads();
        if (*smem_peel_done != 0) {
            break;
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    apply_token_bitmask_kernel(float* logits, const uint32_t* const* d_row_bitmasks,
                               int vocab_size) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.y);
    const uint32_t* mask = d_row_bitmasks[row];
    if (mask != nullptr) {
        float* row_logits = logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
        const int stride = static_cast<int>(gridDim.x) * kBlockThreads;
        const int tid =
            (static_cast<int>(blockIdx.x) * kBlockThreads) + static_cast<int>(threadIdx.x);
        for (int id = tid; id < vocab_size; id += stride) {
            const uint32_t word = mask[id >> 5];
            if (((word >> static_cast<uint32_t>(id & 31)) & 1U) == 0U) {
                row_logits[id] = -INFINITY;
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    sample_stage1_kernel(float* logits, const DeviceSamplingRowParams* d_row_params,
                         const LogitBiasEntry* d_bias_entries, ChunkPartial* partials,
                         int vocab_size, uint32_t max_top_logprobs, float softcap, int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ int32_t smem_bias_id[kBiasSmemCap];
    __shared__ float smem_bias_val[kBiasSmemCap];
    __shared__ int32_t smem_local_bias_count;
    __shared__ int32_t smem_bias_overflow;
    __shared__ int32_t smem_local_min_id;
    __shared__ int32_t smem_local_max_id;

    __shared__ float smem_top_val[kMaxTopLogprobs];
    __shared__ int32_t smem_top_id[kMaxTopLogprobs];
    __shared__ float smem_cand_val[kCandCap];
    __shared__ int32_t smem_cand_id[kCandCap];
    __shared__ int32_t smem_cand_count;
    __shared__ int32_t smem_peel_done;

    __shared__ float smem_warp_max[kWarpsPerBlock];
    __shared__ int32_t smem_warp_id[kWarpsPerBlock];
    __shared__ int32_t smem_warp_slot[kWarpsPerBlock];
    __shared__ float smem_warp_sum[kWarpsPerBlock];

    __shared__ float smem_forced_logit;
    __shared__ int32_t smem_has_forced;

    const int chunk_id = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const DeviceSamplingRowParams row_params = d_row_params[row];

    const int total_f4 = vocab_size / 4;
    const int f4_per_chunk = (total_f4 + num_chunks - 1) / num_chunks;
    const int chunk_start =
        (chunk_id * f4_per_chunk * 4 < vocab_size) ? (chunk_id * f4_per_chunk * 4) : vocab_size;
    const int next_start = (chunk_id + 1) * f4_per_chunk * 4;
    const int chunk_end =
        (chunk_id == num_chunks - 1 || next_start > vocab_size) ? vocab_size : next_start;

    const uint32_t capped_top =
        (row_params.top_logprobs < max_top_logprobs) ? row_params.top_logprobs : max_top_logprobs;
    const int top_k_out = static_cast<int>(capped_top);
    const bool pretransformed = (row_params.flags & kSampleFlagPretransformed) != 0U;
    const float effective_softcap = pretransformed ? 0.0F : softcap;
    const bool write_back = (row_params.temperature > 0.0F) && (row_params.forced_token_id < 0) &&
                            (!pretransformed || row_params.d_bitmask != nullptr);

    if (threadIdx.x < kMaxTopLogprobs) {
        smem_top_val[threadIdx.x] = -INFINITY;
        smem_top_id[threadIdx.x] = -1;
    }
    if (threadIdx.x == 0U) {
        smem_forced_logit = -INFINITY;
        smem_has_forced = 0;
        smem_local_bias_count = 0;
        smem_bias_overflow = 0;
        smem_local_min_id = vocab_size;
        smem_local_max_id = -1;
        if (!pretransformed && d_bias_entries != nullptr && row_params.bias_slice.count > 0 &&
            row_params.bias_slice.offset >= 0) {
            const int32_t off = row_params.bias_slice.offset;
            const int32_t cnt = row_params.bias_slice.count;
            for (int32_t i = 0; i < cnt; ++i) {
                const LogitBiasEntry entry = d_bias_entries[off + i];
                if (entry.token_id >= chunk_start && entry.token_id < chunk_end) {
                    if (smem_local_bias_count < kBiasSmemCap) {
                        smem_bias_id[smem_local_bias_count] = entry.token_id;
                        smem_bias_val[smem_local_bias_count] = entry.bias;
                        ++smem_local_bias_count;
                        if (entry.token_id < smem_local_min_id) {
                            smem_local_min_id = entry.token_id;
                        }
                        if (entry.token_id > smem_local_max_id) {
                            smem_local_max_id = entry.token_id;
                        }
                    } else {
                        smem_bias_overflow = 1;
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int32_t local_bias_count = smem_local_bias_count;
    const int32_t bias_overflow = smem_bias_overflow;
    const int32_t local_min_id = smem_local_min_id;
    const int32_t local_max_id = smem_local_max_id;
    const int32_t bias_offset = row_params.bias_slice.offset;
    const int32_t bias_count = row_params.bias_slice.count;
    const uint32_t* d_bitmask = row_params.d_bitmask;
    const int32_t forced_id = row_params.forced_token_id;

    float* row_logits = logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
    const int chunk_len = chunk_end - chunk_start;
    const bool vec4_ok =
        (chunk_len >= 4) && ((reinterpret_cast<uintptr_t>(row_logits + chunk_start) & 15U) == 0U);

    float local_max = -INFINITY;
    int32_t local_argmax = -1;
    float local_sum_exp = 0.0F;

    int scalar_start = chunk_start;
    if (vec4_ok) {
        const int n_vec = chunk_len / 4;
        scalar_start = chunk_start + (n_vec * 4);
        auto* chunk_f4 = reinterpret_cast<float4*>(row_logits + chunk_start);
        const int num_waves = (n_vec + kBlockThreads - 1) / kBlockThreads;

        for (int wave = 0; wave < num_waves; ++wave) {
            const int vec_idx = (wave * kBlockThreads) + static_cast<int>(threadIdx.x);
            const bool active = (vec_idx < n_vec);
            float v0 = -INFINITY;
            float v1 = -INFINITY;
            float v2 = -INFINITY;
            float v3 = -INFINITY;
            int32_t id0 = -1;

            if (active) {
                id0 = chunk_start + (vec_idx * 4);
                const float4 raw = chunk_f4[vec_idx];
                v0 = transform_logit(raw.x, id0, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v1 = transform_logit(raw.y, id0 + 1, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v2 = transform_logit(raw.z, id0 + 2, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v3 = transform_logit(raw.w, id0 + 3, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                if (write_back) {
                    chunk_f4[vec_idx] = make_float4(v0, v1, v2, v3);
                }
                online_softmax_update(v0, id0, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v1, id0 + 1, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v2, id0 + 2, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v3, id0 + 3, local_max, local_argmax, local_sum_exp);

                if (forced_id >= id0 && forced_id < id0 + 4) {
                    const int lane_off = forced_id - id0;
                    smem_forced_logit =
                        (lane_off == 0) ? v0 : ((lane_off == 1) ? v1 : ((lane_off == 2) ? v2 : v3));
                    smem_has_forced = 1;
                }
            }

            if (top_k_out > 0) {
                const float thresh_v = smem_top_val[top_k_out - 1];
                const int32_t thresh_id = smem_top_id[top_k_out - 1];
                const bool b0 =
                    active && isfinite(v0) && is_better_pair(v0, id0, thresh_v, thresh_id);
                const bool b1 =
                    active && isfinite(v1) && is_better_pair(v1, id0 + 1, thresh_v, thresh_id);
                const bool b2 =
                    active && isfinite(v2) && is_better_pair(v2, id0 + 2, thresh_v, thresh_id);
                const bool b3 =
                    active && isfinite(v3) && is_better_pair(v3, id0 + 3, thresh_v, thresh_id);

                if (__syncthreads_count(b0 || b1 || b2 || b3) > 0) {
                    if (threadIdx.x == 0U) {
                        smem_cand_count = 0;
                    }
                    __syncthreads();
                    if (b0) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v0;
                        smem_cand_id[s] = id0;
                    }
                    if (b1) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v1;
                        smem_cand_id[s] = id0 + 1;
                    }
                    if (b2) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v2;
                        smem_cand_id[s] = id0 + 2;
                    }
                    if (b3) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v3;
                        smem_cand_id[s] = id0 + 3;
                    }
                    __syncthreads();
                    merge_candidates_into_top_k(
                        top_k_out, smem_cand_count, smem_cand_val, smem_cand_id, smem_top_val,
                        smem_top_id, smem_warp_max, smem_warp_id, smem_warp_slot, &smem_peel_done);
                }
            }
        }
    }

    if (scalar_start < chunk_end) {
        const int rem_len = chunk_end - scalar_start;
        const int num_waves = (rem_len + kBlockThreads - 1) / kBlockThreads;
        for (int wave = 0; wave < num_waves; ++wave) {
            const int id = scalar_start + (wave * kBlockThreads) + static_cast<int>(threadIdx.x);
            const bool active = (id < chunk_end);
            float v = -INFINITY;
            if (active) {
                v = transform_logit(row_logits[id], id, effective_softcap, d_bias_entries,
                                    bias_offset, bias_count, smem_bias_id, smem_bias_val,
                                    local_bias_count, local_min_id, local_max_id, bias_overflow,
                                    d_bitmask);
                if (write_back) {
                    row_logits[id] = v;
                }
                online_softmax_update(v, id, local_max, local_argmax, local_sum_exp);
                if (forced_id == id) {
                    smem_forced_logit = v;
                    smem_has_forced = 1;
                }
            }

            if (top_k_out > 0) {
                const float thresh_v = smem_top_val[top_k_out - 1];
                const int32_t thresh_id = smem_top_id[top_k_out - 1];
                const bool beats =
                    active && isfinite(v) && is_better_pair(v, id, thresh_v, thresh_id);
                if (__syncthreads_count(beats) > 0) {
                    if (threadIdx.x == 0U) {
                        smem_cand_count = 0;
                    }
                    __syncthreads();
                    if (beats) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v;
                        smem_cand_id[s] = id;
                    }
                    __syncthreads();
                    merge_candidates_into_top_k(
                        top_k_out, smem_cand_count, smem_cand_val, smem_cand_id, smem_top_val,
                        smem_top_id, smem_warp_max, smem_warp_id, smem_warp_slot, &smem_peel_done);
                }
            }
        }
    }

    // Deterministic warp + 8-warp block reduction of (max_val, argmax_id, sum_exp).
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    float w_max = local_max;
    int32_t w_argmax = local_argmax;
    warp_reduce_max_pair(w_max, w_argmax);

    const float scaled_sum =
        (local_argmax >= 0 && w_argmax >= 0) ? (local_sum_exp * expf(local_max - w_max)) : 0.0F;
    const float w_sum = warp_sum_deterministic(scaled_sum);

    if (lane == 0) {
        smem_warp_max[warp] = w_max;
        smem_warp_id[warp] = w_argmax;
        smem_warp_sum[warp] = w_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float c_max = -INFINITY;
        int32_t c_argmax = -1;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (is_better_pair(smem_warp_max[w], smem_warp_id[w], c_max, c_argmax)) {
                c_max = smem_warp_max[w];
                c_argmax = smem_warp_id[w];
            }
        }

        float c_sum = 0.0F;
        if (c_argmax >= 0) {
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                if (smem_warp_id[w] >= 0) {
                    c_sum += smem_warp_sum[w] * expf(smem_warp_max[w] - c_max);
                }
            }
        }

        ChunkPartial& out = partials[(row * num_chunks) + chunk_id];
        out.max_val = c_max;
        out.argmax_id = c_argmax;
        out.sum_exp = c_sum;
        out.forced_logit = smem_forced_logit;
        out.has_forced = smem_has_forced;
        out.draft_max_val = -INFINITY;
        out.draft_sum_exp = 0.0F;

        int valid_top = 0;
        for (int k = 0; k < top_k_out; ++k) {
            if (smem_top_id[k] >= 0) {
                out.top_ids[valid_top] = smem_top_id[k];
                out.top_vals[valid_top] = smem_top_val[k];
                ++valid_top;
            }
        }
        out.top_count = valid_top;
    }

    warp::kernels::pdl_launch_dependents();
}

struct RadixSelectResult {
    uint32_t key;
    uint32_t tie_quota;
    uint64_t total_mass_q32;
};

__device__ __forceinline__ void accumulate_radix_token(float v, float global_max, float inv_t,
                                                       uint32_t lower_key, bool has_lower_tie_cap,
                                                       uint32_t prefix, uint32_t prefix_mask,
                                                       uint32_t shift, uint32_t* smem_hist_cnt,
                                                       uint64_t* smem_hist_mass) noexcept {
    if (!isfinite(v)) {
        return;
    }
    const uint32_t k = float_to_ordered_u32(v);
    if (has_lower_tie_cap) {
        if (k <= lower_key) {
            return;
        }
    } else if (k < lower_key) {
        return;
    }
    if ((k & prefix_mask) != prefix) {
        return;
    }
    const uint32_t bin = (k >> shift) & 0xFFU;
    const uint64_t w = weight_q32(v, global_max, inv_t);
    atomicAdd(&smem_hist_cnt[bin], 1U);
    atomicAdd(reinterpret_cast<unsigned long long*>(&smem_hist_mass[bin]),
              static_cast<unsigned long long>(w));
}

__device__ __forceinline__ RadixSelectResult radix_select_threshold(
    const float* row_logits, int vocab_size, float global_max, float inv_t, uint32_t lower_key,
    bool has_lower_tie_cap, uint32_t lower_tie_cap, uint64_t lower_tie_w_q32, bool select_by_count,
    uint32_t target_k, float top_p, uint32_t* smem_hist_cnt, uint64_t* smem_hist_mass,
    uint32_t* smem_state_u32, uint64_t* smem_state_u64) noexcept {
    // smem_state_u32: [0]=prefix, [1]=prefix_mask, [2]=above_cnt, [3]=done, [4]=found_key,
    //                 [5]=found_tie_quota
    // smem_state_u64: [0]=above_mass_q32, [1]=target_mass_q32, [2]=found_total_mass_q32
    __syncthreads();
    if (threadIdx.x == 0U) {
        smem_state_u32[0] = 0U;
        smem_state_u32[1] = 0U;
        smem_state_u32[2] = 0U;
        smem_state_u32[3] = 0U;
        smem_state_u32[4] = lower_key;
        smem_state_u32[5] = has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
        smem_state_u64[0] = 0ULL;
        smem_state_u64[1] = 0ULL;
        smem_state_u64[2] = 0ULL;
    }
    __syncthreads();

    const bool vec4_ok =
        (vocab_size >= 4) && ((reinterpret_cast<uintptr_t>(row_logits) & 15U) == 0U);
    const int n_vec = vec4_ok ? (vocab_size / 4) : 0;
    const int tail_start = n_vec * 4;
    const auto* row_f4 = reinterpret_cast<const float4*>(row_logits);

    for (int pass = 0; pass < 4; ++pass) {
        if (smem_state_u32[3] != 0U) {
            break;
        }
        const uint32_t shift = static_cast<uint32_t>(24 - (8 * pass));
        const uint32_t prefix = smem_state_u32[0];
        const uint32_t prefix_mask = smem_state_u32[1];

        smem_hist_cnt[threadIdx.x] = 0U;
        smem_hist_mass[threadIdx.x] = 0ULL;
        __syncthreads();

        for (int idx = static_cast<int>(threadIdx.x); idx < n_vec; idx += kBlockThreads) {
            const float4 raw = row_f4[idx];
            accumulate_radix_token(raw.x, global_max, inv_t, lower_key, has_lower_tie_cap, prefix,
                                   prefix_mask, shift, smem_hist_cnt, smem_hist_mass);
            accumulate_radix_token(raw.y, global_max, inv_t, lower_key, has_lower_tie_cap, prefix,
                                   prefix_mask, shift, smem_hist_cnt, smem_hist_mass);
            accumulate_radix_token(raw.z, global_max, inv_t, lower_key, has_lower_tie_cap, prefix,
                                   prefix_mask, shift, smem_hist_cnt, smem_hist_mass);
            accumulate_radix_token(raw.w, global_max, inv_t, lower_key, has_lower_tie_cap, prefix,
                                   prefix_mask, shift, smem_hist_cnt, smem_hist_mass);
        }
        for (int id = tail_start + static_cast<int>(threadIdx.x); id < vocab_size;
             id += kBlockThreads) {
            accumulate_radix_token(row_logits[id], global_max, inv_t, lower_key, has_lower_tie_cap,
                                   prefix, prefix_mask, shift, smem_hist_cnt, smem_hist_mass);
        }
        __syncthreads();

        if (threadIdx.x == 0U) {
            if (has_lower_tie_cap && lower_tie_cap > 0U && (lower_key & prefix_mask) == prefix) {
                const uint32_t lbin = (lower_key >> shift) & 0xFFU;
                smem_hist_cnt[lbin] += lower_tie_cap;
                smem_hist_mass[lbin] += static_cast<uint64_t>(lower_tie_cap) * lower_tie_w_q32;
            }

            if (pass == 0) {
                uint32_t total_cnt = 0U;
                uint64_t total_mass = 0ULL;
                for (int b = 0; b < 256; ++b) {
                    total_cnt += smem_hist_cnt[b];
                    total_mass += smem_hist_mass[b];
                }
                if (select_by_count) {
                    if (total_cnt == 0U || target_k >= total_cnt) {
                        smem_state_u32[4] = lower_key;
                        smem_state_u32[5] = has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
                        smem_state_u64[2] = total_mass;
                        smem_state_u32[3] = 1U;
                    }
                } else {
                    if (total_mass == 0ULL) {
                        smem_state_u32[4] = lower_key;
                        smem_state_u32[5] = has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
                        smem_state_u64[2] = 0ULL;
                        smem_state_u32[3] = 1U;
                    } else {
                        const double raw_target =
                            ceil(static_cast<double>(top_p) * static_cast<double>(total_mass));
                        uint64_t tm = (raw_target >= static_cast<double>(total_mass))
                                          ? total_mass
                                          : static_cast<uint64_t>(raw_target);
                        if (tm == 0ULL) {
                            tm = 1ULL;
                        }
                        smem_state_u64[1] = tm;
                    }
                }
            }

            if (smem_state_u32[3] == 0U) {
                uint32_t above_cnt = smem_state_u32[2];
                uint64_t above_mass = smem_state_u64[0];
                bool crossed = false;

                if (select_by_count) {
                    for (int b = 255; b >= 0; --b) {
                        const uint32_t c = smem_hist_cnt[b];
                        if (c == 0U) {
                            continue;
                        }
                        if (above_cnt + c < target_k) {
                            above_cnt += c;
                            above_mass += smem_hist_mass[b];
                        } else {
                            const uint32_t next_prefix =
                                prefix | (static_cast<uint32_t>(b) << shift);
                            smem_state_u32[0] = next_prefix;
                            smem_state_u32[1] = prefix_mask | (0xFFU << shift);
                            smem_state_u32[2] = above_cnt;
                            smem_state_u64[0] = above_mass;
                            if (pass == 3) {
                                const uint32_t quota = target_k - above_cnt;
                                const float tau_v = ordered_u32_to_float(next_prefix);
                                const uint64_t w_tau = weight_q32(tau_v, global_max, inv_t);
                                smem_state_u32[4] = next_prefix;
                                smem_state_u32[5] = quota;
                                smem_state_u64[2] =
                                    above_mass + (static_cast<uint64_t>(quota) * w_tau);
                                smem_state_u32[3] = 1U;
                            } else if (above_cnt + c == target_k) {
                                uint32_t f_key = next_prefix;
                                uint32_t f_quota = kUnlimitedTieQuota;
                                if (f_key <= lower_key) {
                                    f_key = lower_key;
                                    f_quota =
                                        has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
                                }
                                smem_state_u32[4] = f_key;
                                smem_state_u32[5] = f_quota;
                                smem_state_u64[2] = above_mass + smem_hist_mass[b];
                                smem_state_u32[3] = 1U;
                            }
                            crossed = true;
                            break;
                        }
                    }
                } else {
                    const uint64_t target_mass = smem_state_u64[1];
                    for (int b = 255; b >= 0; --b) {
                        const uint32_t c = smem_hist_cnt[b];
                        if (c == 0U) {
                            continue;
                        }
                        const uint64_t m = smem_hist_mass[b];
                        if (above_mass + m < target_mass) {
                            above_cnt += c;
                            above_mass += m;
                        } else {
                            const uint32_t next_prefix =
                                prefix | (static_cast<uint32_t>(b) << shift);
                            smem_state_u32[0] = next_prefix;
                            smem_state_u32[1] = prefix_mask | (0xFFU << shift);
                            smem_state_u32[2] = above_cnt;
                            smem_state_u64[0] = above_mass;
                            if (pass == 3) {
                                const float tau_v = ordered_u32_to_float(next_prefix);
                                const uint64_t w_tau = weight_q32(tau_v, global_max, inv_t);
                                const uint64_t rem = target_mass - above_mass;
                                uint32_t quota =
                                    (w_tau > 0ULL)
                                        ? static_cast<uint32_t>((rem + w_tau - 1ULL) / w_tau)
                                        : 1U;
                                if (quota < 1U) {
                                    quota = 1U;
                                }
                                if (quota > c) {
                                    quota = c;
                                }
                                smem_state_u32[4] = next_prefix;
                                smem_state_u32[5] = quota;
                                smem_state_u64[2] =
                                    above_mass + (static_cast<uint64_t>(quota) * w_tau);
                                smem_state_u32[3] = 1U;
                            } else if (c == 1U) {
                                uint32_t f_key = next_prefix;
                                uint32_t f_quota = kUnlimitedTieQuota;
                                if (f_key <= lower_key) {
                                    f_key = lower_key;
                                    f_quota =
                                        has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
                                }
                                smem_state_u32[4] = f_key;
                                smem_state_u32[5] = f_quota;
                                smem_state_u64[2] = above_mass + m;
                                smem_state_u32[3] = 1U;
                            }
                            crossed = true;
                            break;
                        }
                    }
                }

                if (!crossed) {
                    smem_state_u32[4] = lower_key;
                    smem_state_u32[5] = has_lower_tie_cap ? lower_tie_cap : kUnlimitedTieQuota;
                    smem_state_u64[2] = above_mass;
                    smem_state_u32[3] = 1U;
                }
            }
        }
        __syncthreads();
    }

    return RadixSelectResult{
        .key = smem_state_u32[4],
        .tie_quota = smem_state_u32[5],
        .total_mass_q32 = smem_state_u64[2],
    };
}

__device__ __forceinline__ RadixSelectResult compute_filtered_target_support(
    const float* row_logits, int vocab_size, float global_max, float inv_t,
    const DeviceSamplingRowParams& row_params, uint32_t* smem_hist_cnt, uint64_t* smem_hist_mass,
    uint32_t* smem_radix_u32, uint64_t* smem_radix_u64, uint64_t* smem_warp_scan,
    uint64_t* smem_block_mass) noexcept {
    uint32_t lower_key = 0U;
    if (row_params.min_p > 0.0F) {
        const float min_p_thresh =
            (row_params.min_p >= 1.0F)
                ? global_max
                : fminf(global_max + (row_params.temperature * logf(row_params.min_p)), global_max);
        if (isfinite(min_p_thresh)) {
            lower_key = float_to_ordered_u32(min_p_thresh);
        }
    }

    uint32_t final_key = lower_key;
    uint32_t final_tie_quota = kUnlimitedTieQuota;
    uint64_t final_mass_q32 = 0ULL;

    const bool use_top_k = (row_params.top_k > 0) && (row_params.top_k < vocab_size);
    const bool use_top_p = (row_params.top_p > 0.0F) && (row_params.top_p < 1.0F);

    if (use_top_k) {
        const RadixSelectResult topk_res = radix_select_threshold(
            row_logits, vocab_size, global_max, inv_t, lower_key, false, kUnlimitedTieQuota, 0ULL,
            true, static_cast<uint32_t>(row_params.top_k), 1.0F, smem_hist_cnt, smem_hist_mass,
            smem_radix_u32, smem_radix_u64);
        final_key = topk_res.key;
        final_tie_quota = topk_res.tie_quota;
        final_mass_q32 = topk_res.total_mass_q32;
    }

    if (use_top_p) {
        const bool has_tie_cap = (final_tie_quota != kUnlimitedTieQuota);
        const uint64_t lower_w =
            has_tie_cap ? weight_q32(ordered_u32_to_float(final_key), global_max, inv_t) : 0ULL;
        const RadixSelectResult topp_res = radix_select_threshold(
            row_logits, vocab_size, global_max, inv_t, final_key, has_tie_cap, final_tie_quota,
            lower_w, false, 0U, row_params.top_p, smem_hist_cnt, smem_hist_mass, smem_radix_u32,
            smem_radix_u64);
        if (topp_res.key > final_key) {
            final_key = topp_res.key;
            final_tie_quota = topp_res.tie_quota;
        } else if (topp_res.key == final_key && topp_res.tie_quota < final_tie_quota) {
            final_tie_quota = topp_res.tie_quota;
        }
        final_mass_q32 = topp_res.total_mass_q32;
    }

    if (!use_top_k && !use_top_p) {
        uint64_t local_mass = 0ULL;
        for (int id = static_cast<int>(threadIdx.x); id < vocab_size; id += kBlockThreads) {
            const float v = row_logits[id];
            if (isfinite(v) && float_to_ordered_u32(v) >= final_key) {
                local_mass += weight_q32(v, global_max, inv_t);
            }
        }
        const int lane = static_cast<int>(threadIdx.x & 31U);
        const int warp = static_cast<int>(threadIdx.x >> 5U);
        const uint64_t w_mass = warp_sum_u64_deterministic(local_mass);
        if (lane == 0) {
            smem_warp_scan[warp] = w_mass;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            uint64_t total = 0ULL;
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                total += smem_warp_scan[w];
            }
            *smem_block_mass = total;
        }
        __syncthreads();
        final_mass_q32 = *smem_block_mass;
    }

    return RadixSelectResult{
        .key = final_key,
        .tie_quota = final_tie_quota,
        .total_mass_q32 = final_mass_q32,
    };
}

__device__ __forceinline__ int32_t scan_filtered_target_cdf(
    const float* row_logits, int vocab_size, float global_max, int32_t global_argmax, float inv_t,
    uint32_t final_key, uint32_t final_tie_quota, uint64_t total_mass_q32, double u_draw,
    int32_t exclude_token_id, uint64_t* smem_warp_scan, uint32_t* smem_warp_ties,
    uint32_t* smem_warp_cross, uint64_t* smem_block_mass, uint32_t* smem_block_ties,
    int32_t* smem_sampled_id, int32_t* smem_found) noexcept {
    uint64_t target_q32 = static_cast<uint64_t>(u_draw * static_cast<double>(total_mass_q32));
    if (target_q32 >= total_mass_q32) {
        target_q32 = total_mass_q32 - 1ULL;
    }

    if (threadIdx.x == 0U) {
        *smem_sampled_id = global_argmax;
        *smem_found = 0;
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31U;
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const uint32_t lower_lane_mask = (lane == 0U) ? 0U : ((1U << lane) - 1U);
    const bool enforce_tie_cap = (final_tie_quota != kUnlimitedTieQuota);

    uint64_t running_mass = 0ULL;
    uint32_t running_ties = 0U;

    for (int base = 0; base < vocab_size; base += kBlockThreads) {
        const int id = base + static_cast<int>(threadIdx.x);
        const bool active = (id < vocab_size);
        float v = -INFINITY;
        uint32_t k = 0U;
        bool is_finite = false;
        if (active) {
            v = row_logits[id];
            is_finite = isfinite(v);
            if (is_finite) {
                k = float_to_ordered_u32(v);
            }
        }

        bool keep = false;
        if (enforce_tie_cap) {
            const bool is_tie = is_finite && (k == final_key);
            const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
            const uint32_t intra_rank = static_cast<uint32_t>(__popc(tie_mask & lower_lane_mask));
            if (lane == 0U) {
                smem_warp_ties[warp] = static_cast<uint32_t>(__popc(tie_mask));
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
                uint32_t acc = 0U;
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    const uint32_t cur = smem_warp_ties[w];
                    smem_warp_ties[w] = acc;
                    acc += cur;
                }
                *smem_block_ties = acc;
            }
            __syncthreads();

            if (is_finite) {
                if (k > final_key) {
                    keep = true;
                } else if (is_tie) {
                    const uint32_t tie_rank = running_ties + smem_warp_ties[warp] + intra_rank;
                    keep = (tie_rank < final_tie_quota);
                }
            }
            running_ties += *smem_block_ties;
        } else {
            keep = is_finite && (k >= final_key);
        }

        if (id == exclude_token_id) {
            keep = false;
        }

        const uint64_t w_q32 = keep ? weight_q32(v, global_max, inv_t) : 0ULL;
        const uint64_t warp_inc = warp_inclusive_scan_u64(w_q32);
        if (lane == 31U) {
            smem_warp_scan[warp] = warp_inc;
        }
        __syncthreads();

        if (threadIdx.x == 0U) {
            uint64_t acc = 0ULL;
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const uint64_t cur = smem_warp_scan[w];
                smem_warp_scan[w] = acc;
                acc += cur;
            }
            *smem_block_mass = acc;
        }
        __syncthreads();

        const uint64_t block_total = *smem_block_mass;
        if (running_mass + block_total > target_q32) {
            const uint64_t block_inc = warp_inc + smem_warp_scan[warp];
            const bool crossed = (w_q32 > 0ULL) && (running_mass + block_inc > target_q32);
            const uint32_t cross_mask = __ballot_sync(0xFFFFFFFFU, crossed);
            if (lane == 0U) {
                smem_warp_cross[warp] = cross_mask;
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    if (smem_warp_cross[w] != 0U) {
                        const int first_lane = __ffs(smem_warp_cross[w]) - 1;
                        *smem_sampled_id = base + (w * kWarpSize) + first_lane;
                        *smem_found = 1;
                        break;
                    }
                }
            }
            __syncthreads();
            if (*smem_found != 0) {
                break;
            }
        }
        running_mass += block_total;
        __syncthreads();
    }

    return *smem_sampled_id;
}

__device__ __forceinline__ int32_t load_and_normalize_sparse_topk(
    const int32_t* d_ids, const float* d_probs, uint8_t k, int vocab_size,
    const uint32_t* d_bitmask, int32_t* smem_ids, double* smem_probs) noexcept {
    int32_t count = 0;
    const int32_t limit = static_cast<int32_t>(k);
    for (int32_t m = 0; m < limit; ++m) {
        const int32_t id = d_ids[m];
        const float prob = d_probs[m];
        if (id >= 0 && id < vocab_size && bitmask_allows(d_bitmask, id) && isfinite(prob) &&
            prob > 0.0F) {
            smem_ids[count] = id;
            smem_probs[count] = static_cast<double>(prob);
            ++count;
        }
    }
    if (count == 0) {
        return 0;
    }

    // Insertion sort ascending by token ID (<= 16 entries, zero local-memory arrays).
    for (int32_t i = 1; i < count; ++i) {
        const int32_t key_id = smem_ids[i];
        const double key_prob = smem_probs[i];
        int32_t j = i - 1;
        while (j >= 0 && smem_ids[j] > key_id) {
            smem_ids[j + 1] = smem_ids[j];
            smem_probs[j + 1] = smem_probs[j];
            --j;
        }
        smem_ids[j + 1] = key_id;
        smem_probs[j + 1] = key_prob;
    }

    // Merge duplicate token IDs in place and renormalize to sum == 1.0 in FP64.
    int32_t merged = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (merged > 0 && smem_ids[merged - 1] == smem_ids[i]) {
            smem_probs[merged - 1] += smem_probs[i];
        } else {
            smem_ids[merged] = smem_ids[i];
            smem_probs[merged] = smem_probs[i];
            ++merged;
        }
    }

    double sum_q = 0.0;
    for (int32_t i = 0; i < merged; ++i) {
        sum_q += smem_probs[i];
    }
    if (sum_q <= 0.0 || !isfinite(sum_q)) {
        return 0;
    }

    for (int32_t i = 0; i < merged; ++i) {
        smem_probs[i] /= sum_q;
    }
    return merged;
}

__device__ __forceinline__ double lookup_sparse_prob_smem(const int32_t* smem_ids,
                                                          const double* smem_probs, int32_t count,
                                                          int32_t id) noexcept {
    int32_t lo = 0;
    int32_t hi = count;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (smem_ids[mid] < id) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < count && smem_ids[lo] == id) ? smem_probs[lo] : 0.0;
}

__device__ __forceinline__ double eval_full_draft_prob(const float* d_draft_logits, int32_t id,
                                                       double inv_q_t_f64,
                                                       double draft_lse_f64) noexcept {
    const float raw_q = d_draft_logits[id];
    return isfinite(raw_q) ? exp((static_cast<double>(raw_q) * inv_q_t_f64) - draft_lse_f64) : 0.0;
}

__device__ __forceinline__ uint64_t eval_residual_weight_q32(
    float v, int32_t id, float global_max, float inv_t, double inv_final_mass, bool use_sparse_topk,
    const float* d_draft_logits, double inv_q_t_f64, double draft_lse_f64,
    const int32_t* smem_sparse_id, const double* smem_sparse_prob, int32_t sparse_count) noexcept {
    const uint64_t w_p = weight_q32(v, global_max, inv_t);
    if (w_p == 0ULL) {
        return 0ULL;
    }
    const double p_v = static_cast<double>(w_p) * inv_final_mass;
    const double q_v =
        use_sparse_topk
            ? lookup_sparse_prob_smem(smem_sparse_id, smem_sparse_prob, sparse_count, id)
            : eval_full_draft_prob(d_draft_logits, id, inv_q_t_f64, draft_lse_f64);
    const double diff = p_v - q_v;
    if (diff <= 0.0) {
        return 0ULL;
    }
    return static_cast<uint64_t>(fmin(diff, 1.0) * static_cast<double>(kQ32Scale));
}

__device__ __forceinline__ int32_t sample_residual_dist(
    const float* row_logits, bool use_sparse_topk, const float* d_draft_logits,
    const int32_t* smem_sparse_id, const double* smem_sparse_prob, int32_t sparse_count,
    const uint32_t* d_bitmask, int vocab_size, float global_max, int32_t global_argmax, float inv_t,
    float inv_q_t, float draft_lse, uint32_t final_key, uint32_t final_tie_quota,
    uint64_t final_mass_q32, double u_resample, uint64_t* smem_warp_scan, uint32_t* smem_warp_ties,
    uint32_t* smem_warp_cross, uint64_t* smem_block_mass, uint32_t* smem_block_ties,
    int32_t* smem_sampled_id, int32_t* smem_found) noexcept {
    const uint32_t lane = threadIdx.x & 31U;
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const uint32_t lower_lane_mask = (lane == 0U) ? 0U : ((1U << lane) - 1U);
    const bool enforce_tie_cap = (final_tie_quota != kUnlimitedTieQuota);
    const double inv_final_mass = 1.0 / static_cast<double>(final_mass_q32);
    const double inv_q_t_f64 = static_cast<double>(inv_q_t);
    const double draft_lse_f64 = static_cast<double>(draft_lse);

    // Pass 1: total residual mass = sum_v max(0, p'_filtered(v) - q_r(v | A)) in Q32 units.
    uint64_t local_res_sum = 0ULL;
    uint32_t running_ties = 0U;

    for (int base = 0; base < vocab_size; base += kBlockThreads) {
        const int id = base + static_cast<int>(threadIdx.x);
        const bool active = (id < vocab_size);
        const bool allowed = active && bitmask_allows(d_bitmask, id);
        float v = -INFINITY;
        uint32_t k = 0U;
        bool is_finite = false;
        if (allowed) {
            v = row_logits[id];
            is_finite = isfinite(v);
            if (is_finite) {
                k = float_to_ordered_u32(v);
            }
        }

        bool keep = false;
        if (enforce_tie_cap) {
            const bool is_tie = is_finite && (k == final_key);
            const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
            const uint32_t intra_rank = static_cast<uint32_t>(__popc(tie_mask & lower_lane_mask));
            if (lane == 0U) {
                smem_warp_ties[warp] = static_cast<uint32_t>(__popc(tie_mask));
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
                uint32_t acc = 0U;
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    const uint32_t cur = smem_warp_ties[w];
                    smem_warp_ties[w] = acc;
                    acc += cur;
                }
                *smem_block_ties = acc;
            }
            __syncthreads();

            if (is_finite) {
                if (k > final_key) {
                    keep = true;
                } else if (is_tie) {
                    const uint32_t tie_rank = running_ties + smem_warp_ties[warp] + intra_rank;
                    keep = (tie_rank < final_tie_quota);
                }
            }
            running_ties += *smem_block_ties;
            __syncthreads();
        } else {
            keep = is_finite && (k >= final_key);
        }

        if (keep) {
            local_res_sum += eval_residual_weight_q32(
                v, id, global_max, inv_t, inv_final_mass, use_sparse_topk, d_draft_logits,
                inv_q_t_f64, draft_lse_f64, smem_sparse_id, smem_sparse_prob, sparse_count);
        }
    }

    const uint64_t w_res = warp_sum_u64_deterministic(local_res_sum);
    if (lane == 0U) {
        smem_warp_scan[warp] = w_res;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        uint64_t total = 0ULL;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            total += smem_warp_scan[w];
        }
        *smem_block_mass = total;
    }
    __syncthreads();

    const uint64_t total_res_q32 = *smem_block_mass;
    if (total_res_q32 == 0ULL) {
        return scan_filtered_target_cdf(
            row_logits, vocab_size, global_max, global_argmax, inv_t, final_key, final_tie_quota,
            final_mass_q32, u_resample, -1, smem_warp_scan, smem_warp_ties, smem_warp_cross,
            smem_block_mass, smem_block_ties, smem_sampled_id, smem_found);
    }

    uint64_t target_q32 = static_cast<uint64_t>(u_resample * static_cast<double>(total_res_q32));
    if (target_q32 >= total_res_q32) {
        target_q32 = total_res_q32 - 1ULL;
    }

    if (threadIdx.x == 0U) {
        *smem_sampled_id = global_argmax;
        *smem_found = 0;
    }
    __syncthreads();

    // Pass 2: deterministic inclusive scan over res_q32(v) to draw exact residual sample.
    uint64_t running_mass = 0ULL;
    running_ties = 0U;

    for (int base = 0; base < vocab_size; base += kBlockThreads) {
        const int id = base + static_cast<int>(threadIdx.x);
        const bool active = (id < vocab_size);
        const bool allowed = active && bitmask_allows(d_bitmask, id);
        float v = -INFINITY;
        uint32_t k = 0U;
        bool is_finite = false;
        if (allowed) {
            v = row_logits[id];
            is_finite = isfinite(v);
            if (is_finite) {
                k = float_to_ordered_u32(v);
            }
        }

        bool keep = false;
        if (enforce_tie_cap) {
            const bool is_tie = is_finite && (k == final_key);
            const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
            const uint32_t intra_rank = static_cast<uint32_t>(__popc(tie_mask & lower_lane_mask));
            if (lane == 0U) {
                smem_warp_ties[warp] = static_cast<uint32_t>(__popc(tie_mask));
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
                uint32_t acc = 0U;
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    const uint32_t cur = smem_warp_ties[w];
                    smem_warp_ties[w] = acc;
                    acc += cur;
                }
                *smem_block_ties = acc;
            }
            __syncthreads();

            if (is_finite) {
                if (k > final_key) {
                    keep = true;
                } else if (is_tie) {
                    const uint32_t tie_rank = running_ties + smem_warp_ties[warp] + intra_rank;
                    keep = (tie_rank < final_tie_quota);
                }
            }
            running_ties += *smem_block_ties;
        } else {
            keep = is_finite && (k >= final_key);
        }

        const uint64_t r_q32 =
            keep ? eval_residual_weight_q32(v, id, global_max, inv_t, inv_final_mass,
                                            use_sparse_topk, d_draft_logits, inv_q_t_f64,
                                            draft_lse_f64, smem_sparse_id, smem_sparse_prob,
                                            sparse_count)
                 : 0ULL;

        const uint64_t warp_inc = warp_inclusive_scan_u64(r_q32);
        if (lane == 31U) {
            smem_warp_scan[warp] = warp_inc;
        }
        __syncthreads();

        if (threadIdx.x == 0U) {
            uint64_t acc = 0ULL;
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                const uint64_t cur = smem_warp_scan[w];
                smem_warp_scan[w] = acc;
                acc += cur;
            }
            *smem_block_mass = acc;
        }
        __syncthreads();

        const uint64_t block_total = *smem_block_mass;
        if (running_mass + block_total > target_q32) {
            const uint64_t block_inc = warp_inc + smem_warp_scan[warp];
            const bool crossed = (r_q32 > 0ULL) && (running_mass + block_inc > target_q32);
            const uint32_t cross_mask = __ballot_sync(0xFFFFFFFFU, crossed);
            if (lane == 0U) {
                smem_warp_cross[warp] = cross_mask;
            }
            __syncthreads();
            if (threadIdx.x == 0U) {
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    if (smem_warp_cross[w] != 0U) {
                        const int first_lane = __ffs(smem_warp_cross[w]) - 1;
                        *smem_sampled_id = base + (w * kWarpSize) + first_lane;
                        *smem_found = 1;
                        break;
                    }
                }
            }
            __syncthreads();
            if (*smem_found != 0) {
                break;
            }
        }
        running_mass += block_total;
        __syncthreads();
    }

    return *smem_sampled_id;
}

__global__ void __launch_bounds__(kBlockThreads)
    sample_stage2_kernel(const float* logits, const DeviceSamplingRowParams* d_row_params,
                         const ChunkPartial* partials, SamplingTokenResult* d_results,
                         int vocab_size, uint32_t max_top_logprobs, int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ float smem_c_max[kMaxChunksPerRow];
    __shared__ int32_t smem_c_argmax[kMaxChunksPerRow];
    __shared__ float smem_c_sum_exp[kMaxChunksPerRow];
    __shared__ float smem_c_forced[kMaxChunksPerRow];
    __shared__ int32_t smem_c_has_forced[kMaxChunksPerRow];
    __shared__ int32_t smem_c_top_count[kMaxChunksPerRow];

    struct alignas(16) Stage2Header {
        float global_max;
        int32_t global_argmax;
        float lse;
        float forced_logit;
        int32_t has_forced;
        int32_t pad0;
        int32_t pad1;
        int32_t pad2;
    };

    __shared__ int32_t smem_top_ids[kMaxTopLogprobs];
    __shared__ float smem_top_lps[kMaxTopLogprobs];
    __shared__ Stage2Header smem_hdr;

    __shared__ uint32_t smem_hist_cnt[256];
    __shared__ uint64_t smem_hist_mass[256];
    __shared__ uint32_t smem_radix_u32[6];
    __shared__ uint64_t smem_radix_u64[3];

    __shared__ uint64_t smem_warp_scan[kWarpsPerBlock];
    __shared__ uint32_t smem_warp_ties[kWarpsPerBlock];
    __shared__ uint32_t smem_warp_cross[kWarpsPerBlock];
    __shared__ uint64_t smem_block_mass;
    __shared__ uint32_t smem_block_ties;
    __shared__ int32_t smem_sampled_id;
    __shared__ int32_t smem_found;

    const int row = static_cast<int>(blockIdx.y);
    const DeviceSamplingRowParams row_params = d_row_params[row];
    const ChunkPartial* row_partials = partials + (row * num_chunks);

    if (static_cast<int>(threadIdx.x) < num_chunks) {
        const ChunkPartial& p = row_partials[threadIdx.x];
        smem_c_max[threadIdx.x] = p.max_val;
        smem_c_argmax[threadIdx.x] = p.argmax_id;
        smem_c_sum_exp[threadIdx.x] = p.sum_exp;
        smem_c_forced[threadIdx.x] = p.forced_logit;
        smem_c_has_forced[threadIdx.x] = p.has_forced;
        smem_c_top_count[threadIdx.x] = p.top_count;
    }
    if (threadIdx.x < kMaxTopLogprobs) {
        smem_top_ids[threadIdx.x] = -1;
        smem_top_lps[threadIdx.x] = -INFINITY;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float g_max = -INFINITY;
        int32_t g_argmax = -1;
        float f_logit = -INFINITY;
        int32_t f_has = 0;
        for (int c = 0; c < num_chunks; ++c) {
            if (is_better_pair(smem_c_max[c], smem_c_argmax[c], g_max, g_argmax)) {
                g_max = smem_c_max[c];
                g_argmax = smem_c_argmax[c];
            }
            if (smem_c_has_forced[c] != 0) {
                f_logit = smem_c_forced[c];
                f_has = 1;
            }
        }
        float g_sum = 0.0F;
        if (g_argmax >= 0) {
            for (int c = 0; c < num_chunks; ++c) {
                if (smem_c_argmax[c] >= 0) {
                    g_sum += smem_c_sum_exp[c] * expf(smem_c_max[c] - g_max);
                }
            }
        }
        smem_hdr.global_max = g_max;
        smem_hdr.global_argmax = g_argmax;
        smem_hdr.lse = (g_argmax >= 0 && g_sum > 0.0F) ? (g_max + logf(g_sum)) : -INFINITY;
        smem_hdr.forced_logit = f_logit;
        smem_hdr.has_forced = f_has;
    }
    __syncthreads();

    const float global_max = smem_hdr.global_max;
    const int32_t global_argmax = smem_hdr.global_argmax;
    const float lse = smem_hdr.lse;
    const float forced_logit = smem_hdr.forced_logit;
    const int32_t has_forced = smem_hdr.has_forced;
    const uint32_t capped_top =
        (row_params.top_logprobs < max_top_logprobs) ? row_params.top_logprobs : max_top_logprobs;

    // Deterministic k-way warp merge of <= 32 sorted chunk top-20 lists.
    uint32_t top_count = 0U;
    if (capped_top > 0U && global_argmax >= 0 && isfinite(lse)) {
        if (threadIdx.x < static_cast<uint32_t>(kWarpSize)) {
            const int c = static_cast<int>(threadIdx.x);
            int cursor = 0;
            for (uint32_t k = 0U; k < capped_top; ++k) {
                float cand_v = -INFINITY;
                int32_t cand_id = -1;
                int32_t cand_chunk = c;
                if (c < num_chunks && cursor < smem_c_top_count[c]) {
                    cand_v = row_partials[c].top_vals[cursor];
                    cand_id = row_partials[c].top_ids[cursor];
                }
                warp_reduce_max_triple(cand_v, cand_id, cand_chunk);
                if (cand_id < 0) {
                    break;
                }
                if (c == cand_chunk) {
                    ++cursor;
                }
                if (c == 0) {
                    smem_top_ids[k] = cand_id;
                    smem_top_lps[k] = cand_v - lse;
                    top_count = k + 1U;
                }
            }
        }
        __syncthreads();
    }

    int32_t sampled_id = -1;
    float sampled_logprob = -INFINITY;

    if (row_params.forced_token_id >= 0) {
        if (row_params.forced_token_id < vocab_size) {
            sampled_id = row_params.forced_token_id;
            if (has_forced != 0 && isfinite(forced_logit) && isfinite(lse)) {
                sampled_logprob = forced_logit - lse;
            }
        }
    } else if (global_argmax < 0 || !isfinite(global_max) || !isfinite(lse)) {
        sampled_id = -1;
        sampled_logprob = -INFINITY;
    } else if (row_params.temperature <= 0.0F || row_params.top_k == 1) {
        sampled_id = global_argmax;
        sampled_logprob = global_max - lse;
    } else {
        // Stochastic sampling: temperature + min_p + top_k + top_p + deterministic Philox CDF.
        const float* row_logits =
            logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
        const float inv_t = 1.0F / row_params.temperature;

        const RadixSelectResult sup = compute_filtered_target_support(
            row_logits, vocab_size, global_max, inv_t, row_params, smem_hist_cnt, smem_hist_mass,
            smem_radix_u32, smem_radix_u64, smem_warp_scan, &smem_block_mass);

        if (sup.total_mass_q32 == 0ULL) {
            sampled_id = global_argmax;
            sampled_logprob = global_max - lse;
        } else {
            const uint32_t rnd = philox4x32_10_first(row_params.seed, row_params.step_idx);
            const float u = static_cast<float>(rnd >> 8U) * (1.0F / 16777216.0F);
            sampled_id = scan_filtered_target_cdf(
                row_logits, vocab_size, global_max, global_argmax, inv_t, sup.key, sup.tie_quota,
                sup.total_mass_q32, static_cast<double>(u), -1, smem_warp_scan, smem_warp_ties,
                smem_warp_cross, &smem_block_mass, &smem_block_ties, &smem_sampled_id, &smem_found);
            if (sampled_id >= 0 && sampled_id < vocab_size) {
                const float sv = row_logits[sampled_id];
                sampled_logprob = isfinite(sv) ? (sv - lse) : -INFINITY;
            }
        }
    }

    if (threadIdx.x == 0U) {
        SamplingTokenResult& res = d_results[row];
        res.sampled_id = sampled_id;
        res.sampled_logprob = sampled_logprob;
        res.top_count = top_count;
        static_assert(std::is_standard_layout_v<decltype(res.top_entries)>);
        static_assert(sizeof(res.top_entries) == (kMaxTopLogprobs * sizeof(TopLogprobEntry)));
        auto* entries = reinterpret_cast<TopLogprobEntry*>(&res.top_entries);
        for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
            entries[k].token_id = smem_top_ids[k];
            entries[k].logprob = smem_top_lps[k];
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    spec_verify_stage1_kernel(float* logits, const SpecVerifyRowParams* d_row_params,
                              const LogitBiasEntry* d_bias_entries, ChunkPartial* partials,
                              int vocab_size, uint32_t max_top_logprobs, float softcap,
                              int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ int32_t smem_bias_id[kBiasSmemCap];
    __shared__ float smem_bias_val[kBiasSmemCap];
    __shared__ int32_t smem_local_bias_count;
    __shared__ int32_t smem_bias_overflow;
    __shared__ int32_t smem_local_min_id;
    __shared__ int32_t smem_local_max_id;

    __shared__ float smem_top_val[kMaxTopLogprobs];
    __shared__ int32_t smem_top_id[kMaxTopLogprobs];
    __shared__ float smem_cand_val[kCandCap];
    __shared__ int32_t smem_cand_id[kCandCap];
    __shared__ int32_t smem_cand_count;
    __shared__ int32_t smem_peel_done;

    __shared__ float smem_warp_max[kWarpsPerBlock];
    __shared__ int32_t smem_warp_id[kWarpsPerBlock];
    __shared__ int32_t smem_warp_slot[kWarpsPerBlock];
    __shared__ float smem_warp_sum[kWarpsPerBlock];

    __shared__ float smem_probe_logit;
    __shared__ int32_t smem_has_probe;

    const int chunk_id = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const SpecVerifyRowParams& spec_params = d_row_params[row];
    const DeviceSamplingRowParams& row_params = spec_params.sample_params;

    const int total_f4 = vocab_size / 4;
    const int f4_per_chunk = (total_f4 + num_chunks - 1) / num_chunks;
    const int chunk_start =
        (chunk_id * f4_per_chunk * 4 < vocab_size) ? (chunk_id * f4_per_chunk * 4) : vocab_size;
    const int next_start = (chunk_id + 1) * f4_per_chunk * 4;
    const int chunk_end =
        (chunk_id == num_chunks - 1 || next_start > vocab_size) ? vocab_size : next_start;

    const uint32_t capped_top =
        (row_params.top_logprobs < max_top_logprobs) ? row_params.top_logprobs : max_top_logprobs;
    const int top_k_out = static_cast<int>(capped_top);
    const bool pretransformed = (row_params.flags & kSampleFlagPretransformed) != 0U;
    const float effective_softcap = pretransformed ? 0.0F : softcap;
    const bool write_back = (row_params.forced_token_id < 0) && (row_params.temperature > 0.0F) &&
                            (row_params.top_k != 1) &&
                            (!pretransformed || row_params.d_bitmask != nullptr);
    const int32_t probe_id =
        (row_params.forced_token_id >= 0) ? row_params.forced_token_id : spec_params.draft_token_id;

    if (threadIdx.x < kMaxTopLogprobs) {
        smem_top_val[threadIdx.x] = -INFINITY;
        smem_top_id[threadIdx.x] = -1;
    }
    if (threadIdx.x == 0U) {
        smem_probe_logit = -INFINITY;
        smem_has_probe = 0;
        smem_local_bias_count = 0;
        smem_bias_overflow = 0;
        smem_local_min_id = vocab_size;
        smem_local_max_id = -1;
        if (!pretransformed && d_bias_entries != nullptr && row_params.bias_slice.count > 0 &&
            row_params.bias_slice.offset >= 0) {
            const int32_t off = row_params.bias_slice.offset;
            const int32_t cnt = row_params.bias_slice.count;
            for (int32_t i = 0; i < cnt; ++i) {
                const LogitBiasEntry entry = d_bias_entries[off + i];
                if (entry.token_id >= chunk_start && entry.token_id < chunk_end) {
                    if (smem_local_bias_count < kBiasSmemCap) {
                        smem_bias_id[smem_local_bias_count] = entry.token_id;
                        smem_bias_val[smem_local_bias_count] = entry.bias;
                        ++smem_local_bias_count;
                        if (entry.token_id < smem_local_min_id) {
                            smem_local_min_id = entry.token_id;
                        }
                        if (entry.token_id > smem_local_max_id) {
                            smem_local_max_id = entry.token_id;
                        }
                    } else {
                        smem_bias_overflow = 1;
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int32_t local_bias_count = smem_local_bias_count;
    const int32_t bias_overflow = smem_bias_overflow;
    const int32_t local_min_id = smem_local_min_id;
    const int32_t local_max_id = smem_local_max_id;
    const int32_t bias_offset = row_params.bias_slice.offset;
    const int32_t bias_count = row_params.bias_slice.count;
    const uint32_t* d_bitmask = row_params.d_bitmask;

    float* row_logits = logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
    const int chunk_len = chunk_end - chunk_start;
    const bool vec4_ok =
        (chunk_len >= 4) && ((reinterpret_cast<uintptr_t>(row_logits + chunk_start) & 15U) == 0U);

    float local_max = -INFINITY;
    int32_t local_argmax = -1;
    float local_sum_exp = 0.0F;

    int scalar_start = chunk_start;
    if (vec4_ok) {
        const int n_vec = chunk_len / 4;
        scalar_start = chunk_start + (n_vec * 4);
        auto* chunk_f4 = reinterpret_cast<float4*>(row_logits + chunk_start);
        const int num_waves = (n_vec + kBlockThreads - 1) / kBlockThreads;

        for (int wave = 0; wave < num_waves; ++wave) {
            const int vec_idx = (wave * kBlockThreads) + static_cast<int>(threadIdx.x);
            const bool active = (vec_idx < n_vec);
            float v0 = -INFINITY;
            float v1 = -INFINITY;
            float v2 = -INFINITY;
            float v3 = -INFINITY;
            int32_t id0 = -1;

            if (active) {
                id0 = chunk_start + (vec_idx * 4);
                const float4 raw = chunk_f4[vec_idx];
                v0 = transform_logit(raw.x, id0, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v1 = transform_logit(raw.y, id0 + 1, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v2 = transform_logit(raw.z, id0 + 2, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                v3 = transform_logit(raw.w, id0 + 3, effective_softcap, d_bias_entries, bias_offset,
                                     bias_count, smem_bias_id, smem_bias_val, local_bias_count,
                                     local_min_id, local_max_id, bias_overflow, d_bitmask);
                if (write_back) {
                    chunk_f4[vec_idx] = make_float4(v0, v1, v2, v3);
                }
                online_softmax_update(v0, id0, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v1, id0 + 1, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v2, id0 + 2, local_max, local_argmax, local_sum_exp);
                online_softmax_update(v3, id0 + 3, local_max, local_argmax, local_sum_exp);

                if (probe_id >= id0 && probe_id < id0 + 4) {
                    const int lane_off = probe_id - id0;
                    smem_probe_logit =
                        (lane_off == 0) ? v0 : ((lane_off == 1) ? v1 : ((lane_off == 2) ? v2 : v3));
                    smem_has_probe = 1;
                }
            }

            if (top_k_out > 0) {
                const float thresh_v = smem_top_val[top_k_out - 1];
                const int32_t thresh_id = smem_top_id[top_k_out - 1];
                const bool b0 =
                    active && isfinite(v0) && is_better_pair(v0, id0, thresh_v, thresh_id);
                const bool b1 =
                    active && isfinite(v1) && is_better_pair(v1, id0 + 1, thresh_v, thresh_id);
                const bool b2 =
                    active && isfinite(v2) && is_better_pair(v2, id0 + 2, thresh_v, thresh_id);
                const bool b3 =
                    active && isfinite(v3) && is_better_pair(v3, id0 + 3, thresh_v, thresh_id);

                if (__syncthreads_count(b0 || b1 || b2 || b3) > 0) {
                    if (threadIdx.x == 0U) {
                        smem_cand_count = 0;
                    }
                    __syncthreads();
                    if (b0) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v0;
                        smem_cand_id[s] = id0;
                    }
                    if (b1) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v1;
                        smem_cand_id[s] = id0 + 1;
                    }
                    if (b2) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v2;
                        smem_cand_id[s] = id0 + 2;
                    }
                    if (b3) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v3;
                        smem_cand_id[s] = id0 + 3;
                    }
                    __syncthreads();
                    merge_candidates_into_top_k(
                        top_k_out, smem_cand_count, smem_cand_val, smem_cand_id, smem_top_val,
                        smem_top_id, smem_warp_max, smem_warp_id, smem_warp_slot, &smem_peel_done);
                }
            }
        }
    }

    if (scalar_start < chunk_end) {
        const int rem_len = chunk_end - scalar_start;
        const int num_waves = (rem_len + kBlockThreads - 1) / kBlockThreads;
        for (int wave = 0; wave < num_waves; ++wave) {
            const int id = scalar_start + (wave * kBlockThreads) + static_cast<int>(threadIdx.x);
            const bool active = (id < chunk_end);
            float v = -INFINITY;
            if (active) {
                v = transform_logit(row_logits[id], id, effective_softcap, d_bias_entries,
                                    bias_offset, bias_count, smem_bias_id, smem_bias_val,
                                    local_bias_count, local_min_id, local_max_id, bias_overflow,
                                    d_bitmask);
                if (write_back) {
                    row_logits[id] = v;
                }
                online_softmax_update(v, id, local_max, local_argmax, local_sum_exp);
                if (probe_id == id) {
                    smem_probe_logit = v;
                    smem_has_probe = 1;
                }
            }

            if (top_k_out > 0) {
                const float thresh_v = smem_top_val[top_k_out - 1];
                const int32_t thresh_id = smem_top_id[top_k_out - 1];
                const bool beats =
                    active && isfinite(v) && is_better_pair(v, id, thresh_v, thresh_id);
                if (__syncthreads_count(beats) > 0) {
                    if (threadIdx.x == 0U) {
                        smem_cand_count = 0;
                    }
                    __syncthreads();
                    if (beats) {
                        const int s = atomicAdd(&smem_cand_count, 1);
                        smem_cand_val[s] = v;
                        smem_cand_id[s] = id;
                    }
                    __syncthreads();
                    merge_candidates_into_top_k(
                        top_k_out, smem_cand_count, smem_cand_val, smem_cand_id, smem_top_val,
                        smem_top_id, smem_warp_max, smem_warp_id, smem_warp_slot, &smem_peel_done);
                }
            }
        }
    }

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    float w_max = local_max;
    int32_t w_argmax = local_argmax;
    warp_reduce_max_pair(w_max, w_argmax);

    const float scaled_sum =
        (local_argmax >= 0 && w_argmax >= 0) ? (local_sum_exp * expf(local_max - w_max)) : 0.0F;
    const float w_sum = warp_sum_deterministic(scaled_sum);

    if (lane == 0) {
        smem_warp_max[warp] = w_max;
        smem_warp_id[warp] = w_argmax;
        smem_warp_sum[warp] = w_sum;
    }
    __syncthreads();

    float c_max = -INFINITY;
    int32_t c_argmax = -1;
    float c_sum = 0.0F;
    if (threadIdx.x == 0U) {
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (is_better_pair(smem_warp_max[w], smem_warp_id[w], c_max, c_argmax)) {
                c_max = smem_warp_max[w];
                c_argmax = smem_warp_id[w];
            }
        }
        if (c_argmax >= 0) {
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                if (smem_warp_id[w] >= 0) {
                    c_sum += smem_warp_sum[w] * expf(smem_warp_max[w] - c_max);
                }
            }
        }
    }

    // Optional FullDistribution drafter softmax chunk reduction: q_r = softmax(d_draft_logits / T).
    // SparseTopK rows carry <= 16 entries normalized in stage 2 and skip this dense drafter scan.
    const bool use_full_draft_dist =
        (spec_params.reject_mode == static_cast<uint8_t>(SpecRejectMode::FullDistribution)) &&
        (spec_params.d_draft_logits != nullptr) && (spec_params.draft_token_id >= 0) &&
        (spec_params.forced_mode == 0U) && (row_params.forced_token_id < 0) &&
        (row_params.temperature > 0.0F) && (row_params.top_k != 1);

    float c_q_max = -INFINITY;
    float c_q_sum = 0.0F;
    if (use_full_draft_dist) {
        __syncthreads();
        const float* draft_logits = spec_params.d_draft_logits;
        const float q_temp = (spec_params.draft_temperature > 0.0F) ? spec_params.draft_temperature
                                                                    : row_params.temperature;
        const float inv_q_t = 1.0F / q_temp;

        float local_q_max = -INFINITY;
        int32_t local_q_id = -1;
        float local_q_sum = 0.0F;

        const bool q_vec4_ok =
            (chunk_len >= 4) &&
            ((reinterpret_cast<uintptr_t>(draft_logits + chunk_start) & 15U) == 0U);
        int q_scalar_start = chunk_start;
        if (q_vec4_ok) {
            const int n_vec = chunk_len / 4;
            q_scalar_start = chunk_start + (n_vec * 4);
            const auto* q_f4 = reinterpret_cast<const float4*>(draft_logits + chunk_start);
            for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += kBlockThreads) {
                const int32_t id0 = chunk_start + (v * 4);
                const float4 raw = q_f4[v];
                if (bitmask_allows(d_bitmask, id0)) {
                    online_softmax_update(raw.x * inv_q_t, id0, local_q_max, local_q_id,
                                          local_q_sum);
                }
                if (bitmask_allows(d_bitmask, id0 + 1)) {
                    online_softmax_update(raw.y * inv_q_t, id0 + 1, local_q_max, local_q_id,
                                          local_q_sum);
                }
                if (bitmask_allows(d_bitmask, id0 + 2)) {
                    online_softmax_update(raw.z * inv_q_t, id0 + 2, local_q_max, local_q_id,
                                          local_q_sum);
                }
                if (bitmask_allows(d_bitmask, id0 + 3)) {
                    online_softmax_update(raw.w * inv_q_t, id0 + 3, local_q_max, local_q_id,
                                          local_q_sum);
                }
            }
        }
        for (int id = q_scalar_start + static_cast<int>(threadIdx.x); id < chunk_end;
             id += kBlockThreads) {
            if (bitmask_allows(d_bitmask, id)) {
                online_softmax_update(draft_logits[id] * inv_q_t, id, local_q_max, local_q_id,
                                      local_q_sum);
            }
        }

        float w_q_max = local_q_max;
        int32_t w_q_id = local_q_id;
        warp_reduce_max_pair(w_q_max, w_q_id);
        const float scaled_q =
            (local_q_id >= 0 && w_q_id >= 0) ? (local_q_sum * expf(local_q_max - w_q_max)) : 0.0F;
        const float w_q_sum = warp_sum_deterministic(scaled_q);
        if (lane == 0) {
            smem_warp_max[warp] = w_q_max;
            smem_warp_id[warp] = w_q_id;
            smem_warp_sum[warp] = w_q_sum;
        }
        __syncthreads();

        if (threadIdx.x == 0U) {
            int32_t g_q_id = -1;
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                if (is_better_pair(smem_warp_max[w], smem_warp_id[w], c_q_max, g_q_id)) {
                    c_q_max = smem_warp_max[w];
                    g_q_id = smem_warp_id[w];
                }
            }
            if (g_q_id >= 0) {
#pragma unroll
                for (int w = 0; w < kWarpsPerBlock; ++w) {
                    if (smem_warp_id[w] >= 0) {
                        c_q_sum += smem_warp_sum[w] * expf(smem_warp_max[w] - c_q_max);
                    }
                }
            }
        }
    }

    if (threadIdx.x == 0U) {
        ChunkPartial& out = partials[(row * num_chunks) + chunk_id];
        out.max_val = c_max;
        out.argmax_id = c_argmax;
        out.sum_exp = c_sum;
        out.forced_logit = smem_probe_logit;
        out.has_forced = smem_has_probe;
        out.draft_max_val = c_q_max;
        out.draft_sum_exp = c_q_sum;

        int valid_top = 0;
        for (int k = 0; k < top_k_out; ++k) {
            if (smem_top_id[k] >= 0) {
                out.top_ids[valid_top] = smem_top_id[k];
                out.top_vals[valid_top] = smem_top_val[k];
                ++valid_top;
            }
        }
        out.top_count = valid_top;
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads, 2)
    spec_verify_stage2_kernel(const float* logits, const SpecVerifyRowParams* d_row_params,
                              const ChunkPartial* partials, SpecVerifyRowOutput* d_results,
                              int vocab_size, uint32_t max_top_logprobs, int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ float smem_c_max[kMaxChunksPerRow];
    __shared__ int32_t smem_c_argmax[kMaxChunksPerRow];
    __shared__ float smem_c_sum_exp[kMaxChunksPerRow];
    __shared__ float smem_c_probe[kMaxChunksPerRow];
    __shared__ int32_t smem_c_has_probe[kMaxChunksPerRow];
    __shared__ int32_t smem_c_top_count[kMaxChunksPerRow];
    __shared__ float smem_c_q_max[kMaxChunksPerRow];
    __shared__ float smem_c_q_sum[kMaxChunksPerRow];

    struct alignas(16) SpecStage2Header {
        float global_max;
        int32_t global_argmax;
        float lse;
        float probe_logit;
        int32_t has_probe;
        float draft_lse;
        int32_t pad0;
        int32_t pad1;
    };

    __shared__ int32_t smem_top_ids[kMaxTopLogprobs];
    __shared__ float smem_top_lps[kMaxTopLogprobs];
    __shared__ SpecStage2Header smem_hdr;

    __shared__ uint32_t smem_hist_cnt[256];
    __shared__ uint64_t smem_hist_mass[256];
    __shared__ uint32_t smem_radix_u32[6];
    __shared__ uint64_t smem_radix_u64[3];

    __shared__ uint64_t smem_warp_scan[kWarpsPerBlock];
    __shared__ uint32_t smem_warp_ties[kWarpsPerBlock];
    __shared__ uint32_t smem_warp_cross[kWarpsPerBlock];
    __shared__ uint64_t smem_block_mass;
    __shared__ uint32_t smem_block_ties;
    __shared__ int32_t smem_sampled_id;
    __shared__ int32_t smem_found;
    __shared__ int32_t smem_accepted;
    __shared__ int32_t smem_sparse_id[kMaxSpecSparseTopK];
    __shared__ double smem_sparse_prob[kMaxSpecSparseTopK];
    __shared__ int32_t smem_sparse_count;
    __shared__ int32_t smem_use_sparse_topk;

    const int row = static_cast<int>(blockIdx.y);
    const SpecVerifyRowParams& spec_params = d_row_params[row];
    const DeviceSamplingRowParams& row_params = spec_params.sample_params;
    const ChunkPartial* row_partials = partials + (row * num_chunks);

    if (static_cast<int>(threadIdx.x) < num_chunks) {
        const ChunkPartial& p = row_partials[threadIdx.x];
        smem_c_max[threadIdx.x] = p.max_val;
        smem_c_argmax[threadIdx.x] = p.argmax_id;
        smem_c_sum_exp[threadIdx.x] = p.sum_exp;
        smem_c_probe[threadIdx.x] = p.forced_logit;
        smem_c_has_probe[threadIdx.x] = p.has_forced;
        smem_c_top_count[threadIdx.x] = p.top_count;
        smem_c_q_max[threadIdx.x] = p.draft_max_val;
        smem_c_q_sum[threadIdx.x] = p.draft_sum_exp;
    }
    if (threadIdx.x < kMaxTopLogprobs) {
        smem_top_ids[threadIdx.x] = -1;
        smem_top_lps[threadIdx.x] = -INFINITY;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float g_max = -INFINITY;
        int32_t g_argmax = -1;
        float p_logit = -INFINITY;
        int32_t p_has = 0;
        float q_max = -INFINITY;
        for (int c = 0; c < num_chunks; ++c) {
            if (is_better_pair(smem_c_max[c], smem_c_argmax[c], g_max, g_argmax)) {
                g_max = smem_c_max[c];
                g_argmax = smem_c_argmax[c];
            }
            if (smem_c_has_probe[c] != 0) {
                p_logit = smem_c_probe[c];
                p_has = 1;
            }
            if (smem_c_q_sum[c] > 0.0F && smem_c_q_max[c] > q_max) {
                q_max = smem_c_q_max[c];
            }
        }
        float g_sum = 0.0F;
        if (g_argmax >= 0) {
            for (int c = 0; c < num_chunks; ++c) {
                if (smem_c_argmax[c] >= 0) {
                    g_sum += smem_c_sum_exp[c] * expf(smem_c_max[c] - g_max);
                }
            }
        }
        float q_sum = 0.0F;
        if (isfinite(q_max)) {
            for (int c = 0; c < num_chunks; ++c) {
                if (smem_c_q_sum[c] > 0.0F && isfinite(smem_c_q_max[c])) {
                    q_sum += smem_c_q_sum[c] * expf(smem_c_q_max[c] - q_max);
                }
            }
        }
        smem_hdr.global_max = g_max;
        smem_hdr.global_argmax = g_argmax;
        smem_hdr.lse = (g_argmax >= 0 && g_sum > 0.0F) ? (g_max + logf(g_sum)) : -INFINITY;
        smem_hdr.probe_logit = p_logit;
        smem_hdr.has_probe = p_has;
        smem_hdr.draft_lse = (isfinite(q_max) && q_sum > 0.0F) ? (q_max + logf(q_sum)) : -INFINITY;
    }
    __syncthreads();

    const float global_max = smem_hdr.global_max;
    const int32_t global_argmax = smem_hdr.global_argmax;
    const float lse = smem_hdr.lse;
    const float probe_logit = smem_hdr.probe_logit;
    const int32_t has_probe = smem_hdr.has_probe;
    const float draft_lse = smem_hdr.draft_lse;
    const uint32_t capped_top =
        (row_params.top_logprobs < max_top_logprobs) ? row_params.top_logprobs : max_top_logprobs;

    // Deterministic k-way warp merge of <= 32 sorted chunk top-20 post-mask target lists.
    uint32_t top_count = 0U;
    if (capped_top > 0U && global_argmax >= 0 && isfinite(lse)) {
        if (threadIdx.x < static_cast<uint32_t>(kWarpSize)) {
            const int c = static_cast<int>(threadIdx.x);
            int cursor = 0;
            for (uint32_t k = 0U; k < capped_top; ++k) {
                float cand_v = -INFINITY;
                int32_t cand_id = -1;
                int32_t cand_chunk = c;
                if (c < num_chunks && cursor < smem_c_top_count[c]) {
                    cand_v = row_partials[c].top_vals[cursor];
                    cand_id = row_partials[c].top_ids[cursor];
                }
                warp_reduce_max_triple(cand_v, cand_id, cand_chunk);
                if (cand_id < 0) {
                    break;
                }
                if (c == cand_chunk) {
                    ++cursor;
                }
                if (c == 0) {
                    smem_top_ids[k] = cand_id;
                    smem_top_lps[k] = cand_v - lse;
                    top_count = k + 1U;
                }
            }
        }
        __syncthreads();
    }

    int32_t sampled_id = -1;
    float sampled_logprob = -INFINITY;
    uint8_t accepted = 0U;

    const int32_t draft_id = spec_params.draft_token_id;
    const bool has_draft = (draft_id >= 0);
    const bool force_zero = (spec_params.forced_mode == 1U);
    const bool force_full = (spec_params.forced_mode == 2U);
    const bool draft_allowed = has_draft && (draft_id < vocab_size) && (has_probe != 0) &&
                               isfinite(probe_logit) &&
                               bitmask_allows(row_params.d_bitmask, draft_id);

    if (row_params.forced_token_id >= 0) {
        if (row_params.forced_token_id < vocab_size) {
            sampled_id = row_params.forced_token_id;
            if (has_probe != 0 && isfinite(probe_logit) && isfinite(lse)) {
                sampled_logprob = probe_logit - lse;
            }
            accepted = (has_draft && sampled_id == draft_id) ? 1U : 0U;
        }
    } else if (global_argmax < 0 || !isfinite(global_max) || !isfinite(lse)) {
        sampled_id = -1;
        sampled_logprob = -INFINITY;
        accepted = 0U;
    } else if (force_full && draft_allowed) {
        sampled_id = draft_id;
        sampled_logprob = probe_logit - lse;
        accepted = 1U;
    } else if (row_params.temperature <= 0.0F || row_params.top_k == 1) {
        if (draft_allowed && !force_zero && !force_full && global_argmax == draft_id) {
            sampled_id = draft_id;
            sampled_logprob = global_max - lse;
            accepted = 1U;
        } else {
            sampled_id = global_argmax;
            sampled_logprob = global_max - lse;
            accepted = 0U;
        }
    } else {
        const float* row_logits =
            logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
        const float inv_t = 1.0F / row_params.temperature;

        const RadixSelectResult sup = compute_filtered_target_support(
            row_logits, vocab_size, global_max, inv_t, row_params, smem_hist_cnt, smem_hist_mass,
            smem_radix_u32, smem_radix_u64, smem_warp_scan, &smem_block_mass);

        if (sup.total_mass_q32 == 0ULL) {
            sampled_id = global_argmax;
            sampled_logprob = global_max - lse;
            accepted = (draft_allowed && !force_zero && !force_full && global_argmax == draft_id)
                           ? 1U
                           : 0U;
        } else if (!has_draft || force_zero || force_full) {
            // Bonus row, ForceZeroAccept, or ForceFullAccept fallback when draft was masked out.
            const uint32_t rnd = philox4x32_10_first(row_params.seed, row_params.step_idx);
            const float u = static_cast<float>(rnd >> 8U) * (1.0F / 16777216.0F);
            sampled_id = scan_filtered_target_cdf(
                row_logits, vocab_size, global_max, global_argmax, inv_t, sup.key, sup.tie_quota,
                sup.total_mass_q32, static_cast<double>(u), -1, smem_warp_scan, smem_warp_ties,
                smem_warp_cross, &smem_block_mass, &smem_block_ties, &smem_sampled_id, &smem_found);
            accepted = 0U;
            if (sampled_id >= 0 && sampled_id < vocab_size) {
                const float sv = row_logits[sampled_id];
                sampled_logprob = isfinite(sv) ? (sv - lse) : -INFINITY;
            }
        } else {
            // Normal stochastic lossless rejection sampling
            // (PointMass, FullDistribution, or SparseTopK).
            uint64_t w_p_d = 0ULL;
            if (draft_allowed) {
                const uint32_t d_key = float_to_ordered_u32(probe_logit);
                if (d_key > sup.key) {
                    w_p_d = weight_q32(probe_logit, global_max, inv_t);
                } else if (d_key == sup.key) {
                    if (sup.tie_quota == kUnlimitedTieQuota) {
                        w_p_d = weight_q32(probe_logit, global_max, inv_t);
                    } else {
                        uint32_t local_ties = 0U;
                        for (int id = static_cast<int>(threadIdx.x); id < draft_id;
                             id += kBlockThreads) {
                            const float tv = row_logits[id];
                            if (isfinite(tv) && float_to_ordered_u32(tv) == sup.key) {
                                ++local_ties;
                            }
                        }
                        const int lane = static_cast<int>(threadIdx.x & 31U);
                        const int warp = static_cast<int>(threadIdx.x >> 5U);
                        const uint32_t wt = warp_sum_u32_deterministic(local_ties);
                        if (lane == 0) {
                            smem_warp_ties[warp] = wt;
                        }
                        __syncthreads();
                        if (threadIdx.x == 0U) {
                            uint32_t total_ties = 0U;
#pragma unroll
                            for (int w = 0; w < kWarpsPerBlock; ++w) {
                                total_ties += smem_warp_ties[w];
                            }
                            smem_block_ties = total_ties;
                        }
                        __syncthreads();
                        if (smem_block_ties < sup.tie_quota) {
                            w_p_d = weight_q32(probe_logit, global_max, inv_t);
                        }
                    }
                }
            }

            const bool use_full_dist = (spec_params.reject_mode ==
                                        static_cast<uint8_t>(SpecRejectMode::FullDistribution)) &&
                                       (spec_params.d_draft_logits != nullptr) &&
                                       isfinite(draft_lse);
            const bool want_sparse_topk =
                (spec_params.reject_mode == static_cast<uint8_t>(SpecRejectMode::SparseTopK)) &&
                (spec_params.draft_topk_k > 0U) &&
                (spec_params.draft_topk_k <= kMaxSpecSparseTopK) &&
                (spec_params.d_draft_topk_ids != nullptr) &&
                (spec_params.d_draft_topk_probs != nullptr);
            const float q_temp = (spec_params.draft_temperature > 0.0F)
                                     ? spec_params.draft_temperature
                                     : row_params.temperature;
            const float inv_q_t = 1.0F / q_temp;

            const uint2 rng =
                philox4x32_10_pair(row_params.seed, row_params.step_idx, kSpecVerifyPhiloxSalt);
            const double u_accept = static_cast<double>(rng.x >> 8U) * (1.0 / 16777216.0);
            const double u_resample = static_cast<double>(rng.y >> 8U) * (1.0 / 16777216.0);

            if (threadIdx.x == 0U) {
                int32_t sparse_count = 0;
                int32_t use_sparse = 0;
                double sparse_q_d = 0.0;
                if (want_sparse_topk) {
                    sparse_count = load_and_normalize_sparse_topk(
                        spec_params.d_draft_topk_ids, spec_params.d_draft_topk_probs,
                        spec_params.draft_topk_k, vocab_size, row_params.d_bitmask, smem_sparse_id,
                        smem_sparse_prob);
                    if (sparse_count > 0) {
                        sparse_q_d = lookup_sparse_prob_smem(smem_sparse_id, smem_sparse_prob,
                                                             sparse_count, draft_id);
                        if (sparse_q_d > 0.0) {
                            use_sparse = 1;
                        }
                    }
                }
                smem_sparse_count = sparse_count;
                smem_use_sparse_topk = use_sparse;

                const double p_d =
                    static_cast<double>(w_p_d) / static_cast<double>(sup.total_mass_q32);
                double accept_prob = 0.0;
                if (p_d > 0.0) {
                    if (use_sparse != 0) {
                        accept_prob = fmin(1.0, p_d / sparse_q_d);
                    } else if (use_full_dist) {
                        const double q_d =
                            eval_full_draft_prob(spec_params.d_draft_logits, draft_id,
                                                 static_cast<double>(inv_q_t),
                                                 static_cast<double>(draft_lse));
                        accept_prob = fmin(1.0, p_d / fmax(q_d, 1.0e-30));
                    } else {
                        accept_prob = fmin(1.0, p_d);
                    }
                }
                smem_accepted = (p_d > 0.0 && u_accept < accept_prob) ? 1 : 0;
            }
            __syncthreads();

            if (smem_accepted != 0) {
                sampled_id = draft_id;
                sampled_logprob = probe_logit - lse;
                accepted = 1U;
            } else {
                accepted = 0U;
                const bool use_sparse_topk = (smem_use_sparse_topk != 0);
                if (use_sparse_topk || use_full_dist) {
                    sampled_id = sample_residual_dist(
                        row_logits, use_sparse_topk, spec_params.d_draft_logits, smem_sparse_id,
                        smem_sparse_prob, smem_sparse_count, row_params.d_bitmask, vocab_size,
                        global_max, global_argmax, inv_t, inv_q_t, draft_lse, sup.key,
                        sup.tie_quota, sup.total_mass_q32, u_resample, smem_warp_scan,
                        smem_warp_ties, smem_warp_cross, &smem_block_mass, &smem_block_ties,
                        &smem_sampled_id, &smem_found);
                } else {
                    const uint64_t residual_mass_q32 =
                        (sup.total_mass_q32 > w_p_d) ? (sup.total_mass_q32 - w_p_d) : 0ULL;
                    if (residual_mass_q32 == 0ULL) {
                        sampled_id = draft_allowed ? draft_id : global_argmax;
                    } else {
                        sampled_id = scan_filtered_target_cdf(
                            row_logits, vocab_size, global_max, global_argmax, inv_t, sup.key,
                            sup.tie_quota, residual_mass_q32, u_resample, draft_id, smem_warp_scan,
                            smem_warp_ties, smem_warp_cross, &smem_block_mass, &smem_block_ties,
                            &smem_sampled_id, &smem_found);
                    }
                }
                if (sampled_id >= 0 && sampled_id < vocab_size) {
                    const float sv = row_logits[sampled_id];
                    sampled_logprob = isfinite(sv) ? (sv - lse) : -INFINITY;
                }
            }
        }
    }

    if (threadIdx.x == 0U) {
        SpecVerifyRowOutput& out = d_results[row];
        out.token_result.sampled_id = sampled_id;
        out.token_result.sampled_logprob = sampled_logprob;
        out.token_result.top_count = top_count;
        static_assert(std::is_standard_layout_v<decltype(out.token_result.top_entries)>);
        static_assert(sizeof(out.token_result.top_entries) ==
                      (kMaxTopLogprobs * sizeof(TopLogprobEntry)));
        auto* entries = reinterpret_cast<TopLogprobEntry*>(&out.token_result.top_entries);
        for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
            entries[k].token_id = smem_top_ids[k];
            entries[k].logprob = smem_top_lps[k];
        }
        out.accepted = accepted;
        out.reserved = {};
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    forced_stage1_kernel(const float* logits, const int32_t* d_target_ids,
                         ForcedChunkPartial* partials, int vocab_size, float softcap,
                         int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ float smem_warp_max[kWarpsPerBlock];
    __shared__ int32_t smem_warp_id[kWarpsPerBlock];
    __shared__ float smem_warp_sum[kWarpsPerBlock];
    __shared__ float smem_target_logit;
    __shared__ int32_t smem_has_target;

    const int chunk_id = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int32_t target_id = d_target_ids[row];

    const int total_f4 = vocab_size / 4;
    const int f4_per_chunk = (total_f4 + num_chunks - 1) / num_chunks;
    const int chunk_start =
        (chunk_id * f4_per_chunk * 4 < vocab_size) ? (chunk_id * f4_per_chunk * 4) : vocab_size;
    const int next_start = (chunk_id + 1) * f4_per_chunk * 4;
    const int chunk_end =
        (chunk_id == num_chunks - 1 || next_start > vocab_size) ? vocab_size : next_start;

    if (threadIdx.x == 0U) {
        smem_target_logit = -INFINITY;
        smem_has_target = 0;
    }
    __syncthreads();

    const float* row_logits = logits + (static_cast<size_t>(row) * static_cast<size_t>(vocab_size));
    const int chunk_len = chunk_end - chunk_start;
    const bool vec4_ok =
        (chunk_len >= 4) && ((reinterpret_cast<uintptr_t>(row_logits + chunk_start) & 15U) == 0U);

    float local_max = -INFINITY;
    int32_t local_argmax = -1;
    float local_sum_exp = 0.0F;

    int scalar_start = chunk_start;
    if (vec4_ok) {
        const int n_vec = chunk_len / 4;
        scalar_start = chunk_start + (n_vec * 4);
        const auto* chunk_f4 = reinterpret_cast<const float4*>(row_logits + chunk_start);
        for (int vec_idx = static_cast<int>(threadIdx.x); vec_idx < n_vec;
             vec_idx += kBlockThreads) {
            const int32_t id0 = chunk_start + (vec_idx * 4);
            const float4 raw = chunk_f4[vec_idx];
            const float v0 = (softcap > 0.0F) ? (softcap * tanhf(raw.x / softcap)) : raw.x;
            const float v1 = (softcap > 0.0F) ? (softcap * tanhf(raw.y / softcap)) : raw.y;
            const float v2 = (softcap > 0.0F) ? (softcap * tanhf(raw.z / softcap)) : raw.z;
            const float v3 = (softcap > 0.0F) ? (softcap * tanhf(raw.w / softcap)) : raw.w;
            online_softmax_update(v0, id0, local_max, local_argmax, local_sum_exp);
            online_softmax_update(v1, id0 + 1, local_max, local_argmax, local_sum_exp);
            online_softmax_update(v2, id0 + 2, local_max, local_argmax, local_sum_exp);
            online_softmax_update(v3, id0 + 3, local_max, local_argmax, local_sum_exp);
            if (target_id >= id0 && target_id < id0 + 4) {
                const int off = target_id - id0;
                smem_target_logit = (off == 0) ? v0 : ((off == 1) ? v1 : ((off == 2) ? v2 : v3));
                smem_has_target = 1;
            }
        }
    }

    for (int id = scalar_start + static_cast<int>(threadIdx.x); id < chunk_end;
         id += kBlockThreads) {
        const float raw = row_logits[id];
        const float v = (softcap > 0.0F) ? (softcap * tanhf(raw / softcap)) : raw;
        online_softmax_update(v, id, local_max, local_argmax, local_sum_exp);
        if (target_id == id) {
            smem_target_logit = v;
            smem_has_target = 1;
        }
    }

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    float w_max = local_max;
    int32_t w_argmax = local_argmax;
    warp_reduce_max_pair(w_max, w_argmax);

    const float scaled_sum =
        (local_argmax >= 0 && w_argmax >= 0) ? (local_sum_exp * expf(local_max - w_max)) : 0.0F;
    const float w_sum = warp_sum_deterministic(scaled_sum);

    if (lane == 0) {
        smem_warp_max[warp] = w_max;
        smem_warp_id[warp] = w_argmax;
        smem_warp_sum[warp] = w_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float c_max = -INFINITY;
        int32_t c_argmax = -1;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (is_better_pair(smem_warp_max[w], smem_warp_id[w], c_max, c_argmax)) {
                c_max = smem_warp_max[w];
                c_argmax = smem_warp_id[w];
            }
        }
        float c_sum = 0.0F;
        if (c_argmax >= 0) {
#pragma unroll
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                if (smem_warp_id[w] >= 0) {
                    c_sum += smem_warp_sum[w] * expf(smem_warp_max[w] - c_max);
                }
            }
        }

        ForcedChunkPartial& out = partials[(row * num_chunks) + chunk_id];
        out.max_val = c_max;
        out.argmax_id = c_argmax;
        out.sum_exp = c_sum;
        out.target_logit = smem_target_logit;
        out.has_target = smem_has_target;
        out.pad0 = 0;
        out.pad1 = 0;
        out.pad2 = 0;
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kWarpSize)
    forced_stage2_kernel(const ForcedChunkPartial* partials, ForcedScoreRowOutput* d_out,
                         int num_chunks) {
    warp::kernels::pdl_wait();

    __shared__ float smem_max[kMaxChunksPerRow];
    __shared__ int32_t smem_argmax[kMaxChunksPerRow];
    __shared__ float smem_sum[kMaxChunksPerRow];
    __shared__ float smem_target[kMaxChunksPerRow];
    __shared__ int32_t smem_has_target[kMaxChunksPerRow];

    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(threadIdx.x);
    if (c < num_chunks) {
        const ForcedChunkPartial& p = partials[(row * num_chunks) + c];
        smem_max[c] = p.max_val;
        smem_argmax[c] = p.argmax_id;
        smem_sum[c] = p.sum_exp;
        smem_target[c] = p.target_logit;
        smem_has_target[c] = p.has_target;
    }
    __syncwarp();

    if (c == 0) {
        float g_max = -INFINITY;
        int32_t g_argmax = -1;
        float t_logit = -INFINITY;
        int32_t t_has = 0;
        for (int i = 0; i < num_chunks; ++i) {
            if (is_better_pair(smem_max[i], smem_argmax[i], g_max, g_argmax)) {
                g_max = smem_max[i];
                g_argmax = smem_argmax[i];
            }
            if (smem_has_target[i] != 0) {
                t_logit = smem_target[i];
                t_has = 1;
            }
        }
        float g_sum = 0.0F;
        if (g_argmax >= 0) {
            for (int i = 0; i < num_chunks; ++i) {
                if (smem_argmax[i] >= 0) {
                    g_sum += smem_sum[i] * expf(smem_max[i] - g_max);
                }
            }
        }
        const float lse = (g_argmax >= 0 && g_sum > 0.0F) ? (g_max + logf(g_sum)) : -INFINITY;
        const float target_lp =
            (t_has != 0 && isfinite(t_logit) && isfinite(lse)) ? (t_logit - lse) : -INFINITY;

        ForcedScoreRowOutput& out = d_out[row];
        out.target_logprob = target_lp;
        out.max_logit = g_max;
        out.argmax_id = g_argmax;
        out.reserved = 0;
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

size_t sampling_scratch_bytes(int max_rows) noexcept {
    if (max_rows <= 0) {
        return 0U;
    }
    const size_t per_row = sizeof(ChunkPartial) * static_cast<size_t>(kMaxChunksPerRow);
    size_t total = 0U;
    if (!warp::checked_mul(static_cast<size_t>(max_rows), per_row, total)) {
        return 0U;
    }
    return total;
}

warp_status_t apply_token_bitmask_inplace_f32(float* logits, const uint32_t* const* d_row_bitmasks,
                                              int rows, int vocab_size,
                                              cudaStream_t stream) noexcept {
    if (logits == nullptr || rows <= 0 || vocab_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_row_bitmasks == nullptr) {
        return WARP_OK;
    }

    const int blocks_x = std::min(kBitmaskMaxBlocksX, ((vocab_size - 1) / kBlockThreads) + 1);
    return warp::kernels::launch_pdl(
        apply_token_bitmask_kernel,
        dim3(static_cast<uint32_t>(blocks_x), static_cast<uint32_t>(rows)), dim3(kBlockThreads), 0U,
        stream, logits, d_row_bitmasks, vocab_size);
}

warp_status_t sample_post_lm_head_fused_f32(float* logits,
                                            const DeviceSamplingRowParams* d_row_params,
                                            const LogitBiasEntry* d_bias_entries,
                                            SamplingTokenResult* d_results, void* scratch,
                                            size_t scratch_bytes, int rows, int vocab_size,
                                            uint32_t max_top_logprobs, float softcap,
                                            cudaStream_t stream) noexcept {
    if (logits == nullptr || d_row_params == nullptr || d_results == nullptr ||
        scratch == nullptr || !is_aligned_16(scratch) || rows <= 0 || vocab_size <= 0 ||
        max_top_logprobs > kMaxTopLogprobs || !std::isfinite(softcap) || softcap < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t required_scratch = sampling_scratch_bytes(rows);
    if (required_scratch == 0U || scratch_bytes < required_scratch) {
        return WARP_ERR_INVALID_ARG;
    }

    const int num_chunks = choose_num_chunks(vocab_size);
    auto* partials = static_cast<ChunkPartial*>(scratch);

    const warp_status_t st1 = warp::kernels::launch_pdl(
        sample_stage1_kernel, dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(rows)),
        dim3(kBlockThreads), 0U, stream, logits, d_row_params, d_bias_entries, partials, vocab_size,
        max_top_logprobs, softcap, num_chunks);
    if (st1 != WARP_OK) {
        return st1;
    }

    return warp::kernels::launch_pdl(sample_stage2_kernel, dim3(1U, static_cast<uint32_t>(rows)),
                                     dim3(kBlockThreads), 0U, stream, logits, d_row_params,
                                     partials, d_results, vocab_size, max_top_logprobs, num_chunks);
}

warp_status_t forced_target_logprobs_f32(const float* logits, const int32_t* d_target_ids,
                                         ForcedScoreRowOutput* d_out, void* scratch,
                                         size_t scratch_bytes, int rows, int vocab_size,
                                         float softcap, cudaStream_t stream) noexcept {
    if (logits == nullptr || d_target_ids == nullptr || d_out == nullptr || scratch == nullptr ||
        !is_aligned_16(scratch) || rows <= 0 || vocab_size <= 0 || !std::isfinite(softcap) ||
        softcap < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t required_scratch = sampling_scratch_bytes(rows);
    if (required_scratch == 0U || scratch_bytes < required_scratch) {
        return WARP_ERR_INVALID_ARG;
    }

    const int num_chunks = choose_num_chunks(vocab_size);
    auto* partials = static_cast<ForcedChunkPartial*>(scratch);

    const warp_status_t st1 = warp::kernels::launch_pdl(
        forced_stage1_kernel, dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(rows)),
        dim3(kBlockThreads), 0U, stream, logits, d_target_ids, partials, vocab_size, softcap,
        num_chunks);
    if (st1 != WARP_OK) {
        return st1;
    }

    return warp::kernels::launch_pdl(forced_stage2_kernel, dim3(1U, static_cast<uint32_t>(rows)),
                                     dim3(kWarpSize), 0U, stream, partials, d_out, num_chunks);
}

warp_status_t speculative_verify_and_resample_f32(
    float* logits, const SpecVerifyRowParams* d_row_params, const LogitBiasEntry* d_bias_entries,
    SpecVerifyRowOutput* d_results, void* scratch, size_t scratch_bytes, int rows, int vocab_size,
    uint32_t max_top_logprobs, float softcap, cudaStream_t stream) noexcept {
    if (logits == nullptr || d_row_params == nullptr || d_results == nullptr ||
        scratch == nullptr || !is_aligned_16(scratch) || rows <= 0 || vocab_size <= 0 ||
        max_top_logprobs > kMaxTopLogprobs || !std::isfinite(softcap) || softcap < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t required_scratch = sampling_scratch_bytes(rows);
    if (required_scratch == 0U || scratch_bytes < required_scratch) {
        return WARP_ERR_INVALID_ARG;
    }

    const int num_chunks = choose_num_chunks(vocab_size);
    auto* partials = static_cast<ChunkPartial*>(scratch);

    const warp_status_t st1 = warp::kernels::launch_pdl(
        spec_verify_stage1_kernel,
        dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(rows)), dim3(kBlockThreads),
        0U, stream, logits, d_row_params, d_bias_entries, partials, vocab_size, max_top_logprobs,
        softcap, num_chunks);
    if (st1 != WARP_OK) {
        return st1;
    }

    return warp::kernels::launch_pdl(spec_verify_stage2_kernel,
                                     dim3(1U, static_cast<uint32_t>(rows)), dim3(kBlockThreads), 0U,
                                     stream, logits, d_row_params, partials, d_results, vocab_size,
                                     max_top_logprobs, num_chunks);
}

} // namespace warp::sampling
