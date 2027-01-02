#include "dflash2_head_topk.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/pdl_state.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace warp::speculative_dflash2 {
namespace {

constexpr int32_t kInternalTopK = 16;
constexpr int32_t kSlicedRows = 128;
constexpr int32_t kSlicedTileRows = 32;
constexpr int32_t kSlicedWarps = 8;
constexpr int32_t kSlicedThreads = kSlicedWarps * 32;
constexpr int32_t kSlicedTileK = 32;
constexpr int32_t kSlicedBlockK = kSlicedWarps * kSlicedTileK; // 256
constexpr int32_t kSlicedMaxCols = 24;

constexpr int32_t kMmaRows = 64;
constexpr int32_t kMmaBlockK = 64;
constexpr int32_t kMmaWarps = 8;
constexpr int32_t kMmaThreads = kMmaWarps * 32;
constexpr int32_t kMaxChunkCols = 64;

constexpr int32_t kMergeFanIn = 32;
constexpr int32_t kMergeThreads = 256;
constexpr int32_t kMergeItems = 2;
constexpr int32_t kMaxProducerGroups = kMergeFanIn * kMergeFanIn * kMergeFanIn; // 32,768

constexpr uint64_t kEmptyKey = 0ULL;

using PairSort = cub::WarpMergeSort<uint64_t, 1, 32>;
using WarpSort64 = cub::WarpMergeSort<uint64_t, 2, 32>;
using MergeSort = cub::BlockMergeSort<uint64_t, kMergeThreads, kMergeItems>;

static_assert(sizeof(PairSort::TempStorage) % sizeof(uint64_t) == 0U);
static_assert(sizeof(WarpSort64::TempStorage) % sizeof(uint64_t) == 0U);
static_assert(sizeof(MergeSort::TempStorage) % sizeof(uint64_t) == 0U);

struct MergePlan {
    bool use_sliced = false;
    int32_t producer_groups = 0;
    int32_t merge_groups = 0;
    int32_t secondary_groups = 0;
};

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] MergePlan make_merge_plan(int32_t padded_rows, int32_t chunk_cols) noexcept {
    MergePlan plan{};
    plan.use_sliced = (chunk_cols <= kSlicedMaxCols);
    const int32_t rows_per_producer = plan.use_sliced ? kSlicedRows : kMmaRows;
    plan.producer_groups = padded_rows / rows_per_producer;
    if (plan.producer_groups > kMergeFanIn) {
        plan.merge_groups = (plan.producer_groups + kMergeFanIn - 1) / kMergeFanIn;
        if (plan.merge_groups > kMergeFanIn) {
            plan.secondary_groups = (plan.merge_groups + kMergeFanIn - 1) / kMergeFanIn;
        }
    }
    return plan;
}

[[nodiscard]] size_t compute_scratch_bytes(int32_t padded_rows, int32_t cols,
                                           int32_t top_k) noexcept {
    if (padded_rows <= 0 || (padded_rows % kSlicedRows) != 0 || cols <= 0 || top_k <= 0 ||
        top_k > kInternalTopK) {
        return 0U;
    }
    const int32_t first_chunk = std::min(cols, kMaxChunkCols);
    const MergePlan plan = make_merge_plan(padded_rows, first_chunk);
    if (plan.producer_groups <= 0 || plan.producer_groups > kMaxProducerGroups ||
        plan.secondary_groups > kMergeFanIn) {
        return 0U;
    }
    const uint64_t total_groups = static_cast<uint64_t>(plan.producer_groups) +
                                  static_cast<uint64_t>(plan.merge_groups) +
                                  static_cast<uint64_t>(plan.secondary_groups);
    return static_cast<size_t>(total_groups * static_cast<uint64_t>(first_chunk) *
                               static_cast<uint64_t>(kInternalTopK) * sizeof(uint64_t));
}

struct KeyGreater {
    __device__ __forceinline__ bool operator()(uint64_t lhs, uint64_t rhs) const noexcept {
        return lhs > rhs;
    }
};

// Monotonic IEEE-754 float -> uint32 order key; normalizes -0.0f to +0.0f so zero ties break
// strictly by ascending token_id.
__device__ __forceinline__ uint32_t ordered_score_bits(float v) noexcept {
    if (v == 0.0F) {
        v = 0.0F;
    }
    const uint32_t bits = __float_as_uint(v);
    return ((bits & 0x80000000U) != 0U) ? ~bits : (bits ^ 0x80000000U);
}

// Higher score wins; on exact score ties, lower token_id wins; kEmptyKey (0) loses to all valid
// tokens.
__device__ __forceinline__ uint64_t pack_order_key(float score, int32_t token_id) noexcept {
    const uint32_t ord = ordered_score_bits(score);
    const uint32_t id_inv = ~static_cast<uint32_t>(token_id);
    return (static_cast<uint64_t>(ord) << 32U) | static_cast<uint64_t>(id_inv);
}

__device__ __forceinline__ float unpack_score(uint64_t key) noexcept {
    const auto ord = static_cast<uint32_t>(key >> 32U);
    const uint32_t bits = ((ord & 0x80000000U) != 0U) ? (ord ^ 0x80000000U) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t unpack_id(uint64_t key) noexcept {
    if (key == kEmptyKey) {
        return -1;
    }
    return static_cast<int32_t>(~static_cast<uint32_t>(key));
}

__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) noexcept {
    const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_ca16(void* smem, const void* gmem) noexcept {
    const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups> __device__ __forceinline__ void cp_wait() noexcept {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&acc)[4], uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0,
                                                  uint32_t b1) noexcept {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename TempStorageT>
__device__ __forceinline__ void zero_warp_sort_storage(TempStorageT& storage, int lane) noexcept {
    constexpr size_t kWords = sizeof(TempStorageT) / sizeof(uint64_t);
    auto* const words = reinterpret_cast<uint64_t*>(&storage);
    for (size_t i = static_cast<size_t>(lane); i < kWords; i += 32U) {
        words[i] = 0ULL;
    }
    __syncwarp();
}

template <typename TempStorageT>
__device__ __forceinline__ void zero_block_sort_storage(TempStorageT& storage, int tid,
                                                        int num_threads) noexcept {
    constexpr size_t kWords = sizeof(TempStorageT) / sizeof(uint64_t);
    auto* const words = reinterpret_cast<uint64_t*>(&storage);
    for (size_t i = static_cast<size_t>(tid); i < kWords; i += static_cast<size_t>(num_threads)) {
        words[i] = 0ULL;
    }
    __syncthreads();
}

// Baseline sm_120 sliced FP8 head_topk kernel (cols <= 24, 128 rows/CTA, 3 CTAs/SM occupancy).
// Double-buffers 256-wide E4M3 weight stages across 8 split-K warps while keeping static SMEM <=
// 31.1 KiB for all Capacity in {8, 16, 24}.
template <int Capacity>
__global__ void __launch_bounds__(kSlicedThreads, 3)
    dflash2_head_topk_sliced_fp8_kernel(const __nv_bfloat16* __restrict__ d_x_bf16,
                                        const uint8_t* __restrict__ d_lm_head_fp8,
                                        const float* __restrict__ d_lm_head_scale_inv,
                                        const int32_t* __restrict__ d_row_ids, int32_t hidden_size,
                                        int32_t vocab_size, int32_t cols,
                                        uint64_t* __restrict__ partial_keys,
                                        int32_t producer_groups) {
    warp::kernels::pdl_wait();

    constexpr int kRows = kSlicedTileRows;
    constexpr int kRowTiles = kSlicedRows / kRows; // 4
    constexpr int kM = kRows / 16;                 // 2
    constexpr int kTokenMmas = Capacity / 8;       // 1, 2, or 3
    static_assert(Capacity % 8 == 0 && Capacity <= kSlicedMaxCols);

    union alignas(16) SharedStorage {
        struct {
            uint8_t codes[2][kRows][kSlicedBlockK];
            __nv_bfloat16 activations[kSlicedWarps][Capacity * kSlicedTileK];
        } staging;
        struct {
            float scores[kRows * Capacity];
            union {
                float partial[4 * kM * kTokenMmas * 32 * 4];
                PairSort::TempStorage sort[kSlicedWarps];
            } aux;
        } reduction;
    };

    __shared__ SharedStorage shared;
    __shared__ uint64_t top_keys[Capacity][kInternalTopK];
    __shared__ int32_t tile_row_ids[kRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int num_groups = (hidden_size + kSlicedBlockK - 1) / kSlicedBlockK;

    for (int p = tid; p < Capacity * kInternalTopK; p += kSlicedThreads) {
        top_keys[p / kInternalTopK][p % kInternalTopK] = kEmptyKey;
    }

    const auto stage_codes = [&](int32_t group_k0, int stage) {
        const int half_warp = lane >> 4;
        const int chunk = lane & 15;
        const int32_t k_col = group_k0 + (chunk * 16);
#pragma unroll
        for (int r_pair = 0; r_pair < 2; ++r_pair) {
            const int local_row = (warp * 4) + (r_pair * 2) + half_warp;
            const int32_t row_id = tile_row_ids[local_row];
            const int swiz_chunk = chunk ^ (local_row & 7);
            uint8_t* const dst = &shared.staging.codes[stage][local_row][swiz_chunk * 16];
            if (row_id >= 0 && row_id < vocab_size && k_col < hidden_size) {
                const size_t src_off =
                    (static_cast<size_t>(row_id) * static_cast<size_t>(hidden_size)) +
                    static_cast<size_t>(k_col);
                cp_async_cg16(dst, d_lm_head_fp8 + src_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    };

    const auto stage_activation = [&](int32_t group_k0) {
        constexpr int kItems = Capacity * (kSlicedTileK / 8); // Capacity * 4
        const int32_t warp_k0 = group_k0 + (warp * kSlicedTileK);
#pragma unroll
        for (int item = lane; item < kItems; item += 32) {
            const int col = item >> 2;
            const int chk = item & 3;
            const int chk_s = chk ^ (col & 2);
            __nv_bfloat16* const dst =
                &shared.staging.activations[warp][(col * kSlicedTileK) + (chk_s * 8)];
            const int32_t k_pos = warp_k0 + (chk * 8);
            if (col < cols && k_pos < hidden_size) {
                const size_t src_off =
                    (static_cast<size_t>(col) * static_cast<size_t>(hidden_size)) +
                    static_cast<size_t>(k_pos);
                cp_async_ca16(dst, d_x_bf16 + src_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    };

#pragma unroll 1
    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int32_t row_begin =
            (static_cast<int32_t>(blockIdx.x) * kSlicedRows) + (row_tile * kRows);
        if (tid < kRows) {
            tile_row_ids[tid] = d_row_ids[row_begin + tid];
        }
        __syncthreads();

        {
            float acc[kM][kTokenMmas][4];
#pragma unroll
            for (int m = 0; m < kM; ++m) {
#pragma unroll
                for (int tm = 0; tm < kTokenMmas; ++tm) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[m][tm][j] = 0.0F;
                    }
                }
            }

            stage_codes(0, 0);
            stage_activation(0);
            cp_commit();

#pragma unroll 1
            for (int g = 0; g < num_groups; ++g) {
                const int cur = g & 1;
                const int nxt = cur ^ 1;
                cp_wait<0>();
                __syncthreads();

                if (g + 1 < num_groups) {
                    stage_codes((g + 1) * kSlicedBlockK, nxt);
                    cp_commit();
                }

#pragma unroll
                for (int k_step = 0; k_step < (kSlicedTileK / 16); ++k_step) {
                    const int chunk = (warp * 2) + k_step;
                    const int swiz_chunk = chunk ^ gid;
                    const int code_off = (swiz_chunk * 16) + (lid * 4);
                    const int chk = (k_step * 2) + (lid >> 1);
                    const int half_off = (lid & 1) * 4;
#pragma unroll
                    for (int m = 0; m < kM; ++m) {
                        const int r0 = (16 * m) + gid;
                        const int r1 = r0 + 8;
                        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(
                            &shared.staging.codes[cur][r0][code_off]);
                        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
                            &shared.staging.codes[cur][r1][code_off]);
                        uint32_t a0 = 0U;
                        uint32_t a2 = 0U;
                        uint32_t a1 = 0U;
                        uint32_t a3 = 0U;
                        warp::kernels::unpack_e4m3x4_bf16x2(w0, a0, a2);
                        warp::kernels::unpack_e4m3x4_bf16x2(w1, a1, a3);
#pragma unroll
                        for (int tm = 0; tm < kTokenMmas; ++tm) {
                            const int act_row = (tm * 8) + gid;
                            const int chk_s = chk ^ (act_row & 2);
                            const int act_off = (act_row * kSlicedTileK) + (chk_s * 8) + half_off;
                            const uint2 xv = *reinterpret_cast<const uint2*>(
                                &shared.staging.activations[warp][act_off]);
                            mma_m16n8k16_bf16(acc[m][tm], a0, a1, a2, a3, xv.x, xv.y);
                        }
                    }
                }

                if (g + 1 < num_groups) {
                    __syncthreads();
                    stage_activation((g + 1) * kSlicedBlockK);
                    cp_commit();
                }
            }

            cp_wait<0>();
            __syncthreads();

            float* const partial = shared.reduction.aux.partial;
            const auto slot = [&](int s, int m, int tm) {
                return partial + (((((s * kM) + m) * kTokenMmas) + tm) * 32 + lane) * 4;
            };

            if ((warp & 1) != 0) {
#pragma unroll
                for (int m = 0; m < kM; ++m) {
#pragma unroll
                    for (int tm = 0; tm < kTokenMmas; ++tm) {
                        *reinterpret_cast<float4*>(slot(warp >> 1, m, tm)) =
                            make_float4(acc[m][tm][0], acc[m][tm][1], acc[m][tm][2], acc[m][tm][3]);
                    }
                }
            }
            __syncthreads();

            if ((warp & 1) == 0) {
#pragma unroll
                for (int m = 0; m < kM; ++m) {
#pragma unroll
                    for (int tm = 0; tm < kTokenMmas; ++tm) {
                        const float4 partner =
                            *reinterpret_cast<const float4*>(slot(warp >> 1, m, tm));
                        acc[m][tm][0] += partner.x;
                        acc[m][tm][1] += partner.y;
                        acc[m][tm][2] += partner.z;
                        acc[m][tm][3] += partner.w;
                    }
                }
            }
            __syncthreads();

            if ((warp & 1) == 0 && warp != 0) {
#pragma unroll
                for (int m = 0; m < kM; ++m) {
#pragma unroll
                    for (int tm = 0; tm < kTokenMmas; ++tm) {
                        *reinterpret_cast<float4*>(slot((warp >> 1) - 1, m, tm)) =
                            make_float4(acc[m][tm][0], acc[m][tm][1], acc[m][tm][2], acc[m][tm][3]);
                    }
                }
            }
            __syncthreads();

            if (warp == 0) {
                const float scale_inv = *d_lm_head_scale_inv;
                float* const scores = shared.reduction.scores;
#pragma unroll
                for (int m = 0; m < kM; ++m) {
                    const int r0 = (16 * m) + gid;
#pragma unroll
                    for (int tm = 0; tm < kTokenMmas; ++tm) {
                        float4 sum =
                            make_float4(acc[m][tm][0], acc[m][tm][1], acc[m][tm][2], acc[m][tm][3]);
#pragma unroll
                        for (int s = 0; s < 3; ++s) {
                            const float4 v = *reinterpret_cast<const float4*>(slot(s, m, tm));
                            sum.x += v.x;
                            sum.y += v.y;
                            sum.z += v.z;
                            sum.w += v.w;
                        }
                        const int col0 = (tm * 8) + (2 * lid);
                        scores[(r0 * Capacity) + col0] = sum.x * scale_inv;
                        scores[((r0 + 8) * Capacity) + col0] = sum.z * scale_inv;
                        scores[(r0 * Capacity) + col0 + 1] = sum.y * scale_inv;
                        scores[((r0 + 8) * Capacity) + col0 + 1] = sum.w * scale_inv;
                    }
                }
            }
        }
        __syncthreads();

        zero_warp_sort_storage(shared.reduction.aux.sort[warp], lane);
        for (int col = warp; col < cols; col += kSlicedWarps) {
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                uint64_t key[1] = {kEmptyKey};
                if (lane < kInternalTopK) {
                    const int local_r = (16 * m) + lane;
                    const int32_t tok_id = tile_row_ids[local_r];
                    if (tok_id >= 0 && tok_id < vocab_size) {
                        key[0] = pack_order_key(shared.reduction.scores[(local_r * Capacity) + col],
                                                tok_id);
                    }
                } else {
                    key[0] = top_keys[col][lane - kInternalTopK];
                }
                __syncwarp();
                PairSort(shared.reduction.aux.sort[warp]).Sort(key, KeyGreater{});
                if (lane < kInternalTopK) {
                    top_keys[col][lane] = key[0];
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    warp::kernels::pdl_launch_dependents();

    const int32_t producer = static_cast<int32_t>(blockIdx.x);
    for (int p = tid; p < cols * kInternalTopK; p += kSlicedThreads) {
        const int col = p / kInternalTopK;
        const int rank = p - (col * kInternalTopK);
        const size_t out_idx = (((static_cast<size_t>(col) * static_cast<size_t>(producer_groups)) +
                                 static_cast<size_t>(producer)) *
                                static_cast<size_t>(kInternalTopK)) +
                               static_cast<size_t>(rank);
        partial_keys[out_idx] = top_keys[col][rank];
    }
}

// Baseline sm_120 wide-batch MMA FP8 head_topk kernel (cols > 24, 64 rows/CTA, 2-stage K=64).
// TileColumns in {32, 64}: SMEM is 16.25 / 24.25 KiB (fits default 48 KiB without dynamic opt-in).
template <int TileColumns>
__global__ void __launch_bounds__(kMmaThreads, 2)
    dflash2_head_topk_mma_fp8_kernel(const __nv_bfloat16* __restrict__ d_x_bf16,
                                     const uint8_t* __restrict__ d_lm_head_fp8,
                                     const float* __restrict__ d_lm_head_scale_inv,
                                     const int32_t* __restrict__ d_row_ids, int32_t hidden_size,
                                     int32_t vocab_size, int32_t cols,
                                     uint64_t* __restrict__ partial_keys, int32_t producer_groups) {
    warp::kernels::pdl_wait();

    constexpr int kColWarps = 2;
    constexpr int kWarpCols = TileColumns / kColWarps;
    constexpr int kTokenMmas = kWarpCols / 8;
    static_assert(TileColumns == 32 || TileColumns == 64);

    union alignas(16) SharedStorage {
        struct {
            uint8_t codes[2][kMmaRows][kMmaBlockK];
            __nv_bfloat16 activations[2][TileColumns][kMmaBlockK];
        } mainloop;
        struct {
            float scores[TileColumns][kMmaRows];
            WarpSort64::TempStorage sort[kMmaWarps];
        } reduction;
    };

    __shared__ SharedStorage shared;
    __shared__ int32_t tile_row_ids[kMmaRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = warp >> 1;
    const int warp_col = warp & 1;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int32_t producer = static_cast<int32_t>(blockIdx.x);
    const int32_t row_begin = producer * kMmaRows;
    const int32_t k_tiles = hidden_size / kMmaBlockK;

    if (tid < kMmaRows) {
        tile_row_ids[tid] = d_row_ids[row_begin + tid];
    }
    __syncthreads();

    {
        float acc[kTokenMmas][4];
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[tm][j] = 0.0F;
            }
        }

        const auto stage_codes = [&](int32_t k_tile, int stage) {
            const int local_row = tid >> 2;
            const int chunk = tid & 3;
            const int32_t row_id = tile_row_ids[local_row];
            const int swiz_chunk = chunk ^ ((local_row >> 1) & 3);
            uint8_t* const dst = &shared.mainloop.codes[stage][local_row][swiz_chunk * 16];
            if (row_id >= 0 && row_id < vocab_size) {
                const size_t src_off =
                    (static_cast<size_t>(row_id) * static_cast<size_t>(hidden_size)) +
                    static_cast<size_t>((k_tile * kMmaBlockK) + (chunk * 16));
                cp_async_cg16(dst, d_lm_head_fp8 + src_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
            }
        };

        const auto stage_activation = [&](int32_t k_tile, int stage) {
            constexpr int kItems = TileColumns * (kMmaBlockK / 8); // TileColumns * 8
            const int32_t k_begin = k_tile * kMmaBlockK;
            for (int item = tid; item < kItems; item += kMmaThreads) {
                const int col = item >> 3;
                const int chk = item & 7;
                const int chk_s = chk ^ ((col & 3) << 1);
                __nv_bfloat16* const dst = &shared.mainloop.activations[stage][col][chk_s * 8];
                if (col < cols) {
                    const size_t src_off =
                        (static_cast<size_t>(col) * static_cast<size_t>(hidden_size)) +
                        static_cast<size_t>(k_begin + (chk * 8));
                    cp_async_ca16(dst, d_x_bf16 + src_off);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
                }
            }
        };

        stage_codes(0, 0);
        stage_activation(0, 0);
        cp_commit();

#pragma unroll 1
        for (int32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
            const int cur = k_tile & 1;
            const int nxt = cur ^ 1;
            if (k_tile + 1 < k_tiles) {
                stage_codes(k_tile + 1, nxt);
                stage_activation(k_tile + 1, nxt);
                cp_commit();
            } else {
                cp_commit();
            }
            cp_wait<1>();
            __syncthreads();

            const int r0 = (warp_row * 16) + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int k_step = 0; k_step < (kMmaBlockK / 16); ++k_step) {
                const int swiz_chunk = k_step ^ ((gid >> 1) & 3);
                const int code_off = (swiz_chunk * 16) + (lid * 4);
                const uint32_t w0 =
                    *reinterpret_cast<const uint32_t*>(&shared.mainloop.codes[cur][r0][code_off]);
                const uint32_t w1 =
                    *reinterpret_cast<const uint32_t*>(&shared.mainloop.codes[cur][r1][code_off]);
                uint32_t a0 = 0U;
                uint32_t a2 = 0U;
                uint32_t a1 = 0U;
                uint32_t a3 = 0U;
                warp::kernels::unpack_e4m3x4_bf16x2(w0, a0, a2);
                warp::kernels::unpack_e4m3x4_bf16x2(w1, a1, a3);

                const int chk = (k_step * 2) + (lid >> 1);
                const int half_off = (lid & 1) * 4;
#pragma unroll
                for (int tm = 0; tm < kTokenMmas; ++tm) {
                    const int act_row = (warp_col * kWarpCols) + (tm * 8) + gid;
                    const int chk_s = chk ^ ((act_row & 3) << 1);
                    const uint2 xv = *reinterpret_cast<const uint2*>(
                        &shared.mainloop.activations[cur][act_row][(chk_s * 8) + half_off]);
                    mma_m16n8k16_bf16(acc[tm], a0, a1, a2, a3, xv.x, xv.y);
                }
            }
            __syncthreads();
        }
        cp_wait<0>();

        const float scale_inv = *d_lm_head_scale_inv;
        const int local_r0 = (warp_row * 16) + gid;
        const int local_r1 = local_r0 + 8;
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            const int col0 = (warp_col * kWarpCols) + (tm * 8) + (2 * lid);
            shared.reduction.scores[col0][local_r0] = acc[tm][0] * scale_inv;
            shared.reduction.scores[col0][local_r1] = acc[tm][2] * scale_inv;
            shared.reduction.scores[col0 + 1][local_r0] = acc[tm][1] * scale_inv;
            shared.reduction.scores[col0 + 1][local_r1] = acc[tm][3] * scale_inv;
        }
    }
    __syncthreads();

    warp::kernels::pdl_launch_dependents();

    zero_warp_sort_storage(shared.reduction.sort[warp], lane);
    for (int col = warp; col < cols; col += kMmaWarps) {
        uint64_t keys[2] = {kEmptyKey, kEmptyKey};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_r = (lane * 2) + item;
            const int32_t tok_id = tile_row_ids[local_r];
            if (tok_id >= 0 && tok_id < vocab_size) {
                keys[item] = pack_order_key(shared.reduction.scores[col][local_r], tok_id);
            }
        }
        WarpSort64(shared.reduction.sort[warp]).Sort(keys, KeyGreater{});
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int rank = (lane * 2) + item;
            if (rank < kInternalTopK) {
                const size_t out_idx =
                    (((static_cast<size_t>(col) * static_cast<size_t>(producer_groups)) +
                      static_cast<size_t>(producer)) *
                     static_cast<size_t>(kInternalTopK)) +
                    static_cast<size_t>(rank);
                partial_keys[out_idx] = keys[item];
            }
        }
    }
}

__global__ void __launch_bounds__(kMergeThreads, 2)
    dflash2_head_topk_reduce_kernel(const uint64_t* __restrict__ input_keys,
                                    uint64_t* __restrict__ output_keys, int32_t input_groups,
                                    int32_t output_groups) {
    warp::kernels::pdl_wait();

    __shared__ MergeSort::TempStorage sort_storage;
    const int32_t output_group = static_cast<int32_t>(blockIdx.x);
    const int32_t col = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    zero_block_sort_storage(sort_storage, tid, kMergeThreads);

    uint64_t keys[kMergeItems];
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int32_t p = (tid * kMergeItems) + item;
        const int32_t local_partial = p / kInternalTopK;
        const int32_t rank = p - (local_partial * kInternalTopK);
        const int32_t input_group = (output_group * kMergeFanIn) + local_partial;
        if (input_group < input_groups) {
            const size_t idx = (((static_cast<size_t>(col) * static_cast<size_t>(input_groups)) +
                                 static_cast<size_t>(input_group)) *
                                static_cast<size_t>(kInternalTopK)) +
                               static_cast<size_t>(rank);
            keys[item] = input_keys[idx];
        } else {
            keys[item] = kEmptyKey;
        }
    }

    MergeSort(sort_storage).Sort(keys, KeyGreater{});

    warp::kernels::pdl_launch_dependents();

#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int32_t rank = (tid * kMergeItems) + item;
        if (rank < kInternalTopK) {
            const size_t out_idx =
                (((static_cast<size_t>(col) * static_cast<size_t>(output_groups)) +
                  static_cast<size_t>(output_group)) *
                 static_cast<size_t>(kInternalTopK)) +
                static_cast<size_t>(rank);
            output_keys[out_idx] = keys[item];
        }
    }
}

__global__ void __launch_bounds__(kMergeThreads, 2)
    dflash2_head_topk_merge_kernel(const uint64_t* __restrict__ input_keys, int32_t input_groups,
                                   int32_t top_k, int32_t* __restrict__ topk_ids_out,
                                   float* __restrict__ topk_logits_out) {
    warp::kernels::pdl_wait();

    __shared__ MergeSort::TempStorage sort_storage;
    const int32_t col = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t valid_inputs = input_groups * kInternalTopK;

    zero_block_sort_storage(sort_storage, tid, kMergeThreads);

    uint64_t keys[kMergeItems];
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int32_t pos = (tid * kMergeItems) + item;
        if (pos < valid_inputs) {
            const size_t idx = (static_cast<size_t>(col) * static_cast<size_t>(valid_inputs)) +
                               static_cast<size_t>(pos);
            keys[item] = input_keys[idx];
        } else {
            keys[item] = kEmptyKey;
        }
    }

    MergeSort(sort_storage).Sort(keys, KeyGreater{});

    warp::kernels::pdl_launch_dependents();

#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int32_t rank = (tid * kMergeItems) + item;
        if (rank < top_k) {
            const size_t out_idx =
                (static_cast<size_t>(col) * static_cast<size_t>(top_k)) + static_cast<size_t>(rank);
            const uint64_t key = keys[item];
            topk_ids_out[out_idx] = unpack_id(key);
            topk_logits_out[out_idx] = (key == kEmptyKey) ? -INFINITY : unpack_score(key);
        }
    }
}

[[nodiscard]] warp_status_t validate_params(const Dflash2HeadTopKParams& params) noexcept {
    if (params.d_x_bf16 == nullptr || params.d_lm_head_fp8 == nullptr ||
        params.d_lm_head_scale_inv == nullptr || params.d_row_ids == nullptr ||
        params.d_topk_ids_out == nullptr || params.d_topk_logits_out == nullptr ||
        params.d_scratch == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.padded_rows <= 0 || (params.padded_rows % kSlicedRows) != 0 || params.cols <= 0 ||
        params.hidden_size <= 0 || (params.hidden_size % 64) != 0 || params.vocab_size <= 0 ||
        params.top_k <= 0 || params.top_k > kInternalTopK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.d_x_bf16, 16U) || !is_aligned(params.d_lm_head_fp8, 16U) ||
        !is_aligned(params.d_lm_head_scale_inv, alignof(float)) ||
        !is_aligned(params.d_row_ids, alignof(int32_t)) ||
        !is_aligned(params.d_topk_ids_out, alignof(int32_t)) ||
        !is_aligned(params.d_topk_logits_out, alignof(float)) ||
        !is_aligned(params.d_scratch, alignof(uint64_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t req_scratch = compute_scratch_bytes(params.padded_rows, params.cols, params.top_k);
    if (req_scratch == 0U || params.scratch_bytes < req_scratch) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t launch_producer(const __nv_bfloat16* d_x_chunk,
                                            const Dflash2HeadTopKParams& params, int32_t chunk_cols,
                                            const MergePlan& plan, uint64_t* d_partial,
                                            cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>(plan.producer_groups));
    if (plan.use_sliced) {
        const dim3 block(static_cast<uint32_t>(kSlicedThreads));
        if (chunk_cols <= 8) {
            return warp::kernels::launch_pdl(
                dflash2_head_topk_sliced_fp8_kernel<8>, grid, block, 0U, stream, d_x_chunk,
                params.d_lm_head_fp8, params.d_lm_head_scale_inv, params.d_row_ids,
                params.hidden_size, params.vocab_size, chunk_cols, d_partial, plan.producer_groups);
        }
        if (chunk_cols <= 16) {
            return warp::kernels::launch_pdl(
                dflash2_head_topk_sliced_fp8_kernel<16>, grid, block, 0U, stream, d_x_chunk,
                params.d_lm_head_fp8, params.d_lm_head_scale_inv, params.d_row_ids,
                params.hidden_size, params.vocab_size, chunk_cols, d_partial, plan.producer_groups);
        }
        return warp::kernels::launch_pdl(
            dflash2_head_topk_sliced_fp8_kernel<24>, grid, block, 0U, stream, d_x_chunk,
            params.d_lm_head_fp8, params.d_lm_head_scale_inv, params.d_row_ids, params.hidden_size,
            params.vocab_size, chunk_cols, d_partial, plan.producer_groups);
    }

    const dim3 block(static_cast<uint32_t>(kMmaThreads));
    if (chunk_cols <= 32) {
        return warp::kernels::launch_pdl(
            dflash2_head_topk_mma_fp8_kernel<32>, grid, block, 0U, stream, d_x_chunk,
            params.d_lm_head_fp8, params.d_lm_head_scale_inv, params.d_row_ids, params.hidden_size,
            params.vocab_size, chunk_cols, d_partial, plan.producer_groups);
    }
    return warp::kernels::launch_pdl(dflash2_head_topk_mma_fp8_kernel<64>, grid, block, 0U, stream,
                                     d_x_chunk, params.d_lm_head_fp8, params.d_lm_head_scale_inv,
                                     params.d_row_ids, params.hidden_size, params.vocab_size,
                                     chunk_cols, d_partial, plan.producer_groups);
}

} // namespace

size_t dflash2_head_topk_scratch_bytes(int32_t padded_rows, int32_t cols, int32_t top_k) noexcept {
    return compute_scratch_bytes(padded_rows, cols, top_k);
}

warp_status_t dflash2_head_topk_fp8_sm120(const Dflash2HeadTopKParams& params,
                                          cudaStream_t stream) noexcept {
    if (const warp_status_t valid_st = validate_params(params); valid_st != WARP_OK) {
        return valid_st;
    }

    std::optional<warp::PdlScope> local_pdl;
    if (params.use_pdl && !warp::pdl_thread_state().active) {
        local_pdl.emplace();
    }

    auto* const d_partial = static_cast<uint64_t*>(params.d_scratch);
    const dim3 merge_block(static_cast<uint32_t>(kMergeThreads));

    for (int32_t col_offset = 0; col_offset < params.cols; col_offset += kMaxChunkCols) {
        const int32_t chunk_cols = std::min(kMaxChunkCols, params.cols - col_offset);
        const MergePlan plan = make_merge_plan(params.padded_rows, chunk_cols);

        const size_t partial_elems = static_cast<size_t>(plan.producer_groups) *
                                     static_cast<size_t>(chunk_cols) *
                                     static_cast<size_t>(kInternalTopK);
        const size_t merged_elems = static_cast<size_t>(plan.merge_groups) *
                                    static_cast<size_t>(chunk_cols) *
                                    static_cast<size_t>(kInternalTopK);
        uint64_t* const d_merged = d_partial + partial_elems;
        uint64_t* const d_secondary = d_merged + merged_elems;

        const __nv_bfloat16* const d_x_chunk =
            params.d_x_bf16 +
            (static_cast<size_t>(col_offset) * static_cast<size_t>(params.hidden_size));
        int32_t* const d_ids_chunk = params.d_topk_ids_out + (static_cast<size_t>(col_offset) *
                                                              static_cast<size_t>(params.top_k));
        float* const d_logits_chunk =
            params.d_topk_logits_out +
            (static_cast<size_t>(col_offset) * static_cast<size_t>(params.top_k));

        if (const warp_status_t st =
                launch_producer(d_x_chunk, params, chunk_cols, plan, d_partial, stream);
            st != WARP_OK) {
            return st;
        }

        const uint64_t* final_input = d_partial;
        int32_t final_groups = plan.producer_groups;

        if (plan.merge_groups > 0) {
            const dim3 red1_grid(static_cast<uint32_t>(plan.merge_groups),
                                 static_cast<uint32_t>(chunk_cols));
            if (const warp_status_t st = warp::kernels::launch_pdl(
                    dflash2_head_topk_reduce_kernel, red1_grid, merge_block, 0U, stream,
                    static_cast<const uint64_t*>(d_partial), d_merged, plan.producer_groups,
                    plan.merge_groups);
                st != WARP_OK) {
                return st;
            }
            final_input = d_merged;
            final_groups = plan.merge_groups;

            if (plan.secondary_groups > 0) {
                const dim3 red2_grid(static_cast<uint32_t>(plan.secondary_groups),
                                     static_cast<uint32_t>(chunk_cols));
                if (const warp_status_t st = warp::kernels::launch_pdl(
                        dflash2_head_topk_reduce_kernel, red2_grid, merge_block, 0U, stream,
                        static_cast<const uint64_t*>(d_merged), d_secondary, plan.merge_groups,
                        plan.secondary_groups);
                    st != WARP_OK) {
                    return st;
                }
                final_input = d_secondary;
                final_groups = plan.secondary_groups;
            }
        }

        const dim3 final_grid(static_cast<uint32_t>(chunk_cols));
        if (const warp_status_t st = warp::kernels::launch_pdl(
                dflash2_head_topk_merge_kernel, final_grid, merge_block, 0U, stream, final_input,
                final_groups, params.top_k, d_ids_chunk, d_logits_chunk);
            st != WARP_OK) {
            return st;
        }
    }

    return WARP_OK;
}

} // namespace warp::speculative_dflash2
