// Wave-0 empirical silicon probe (Phase 14):
// Evaluates 2D TMA (`SWIZZLE_64B`, `SWIZZLE_32B`) vs vectorized `cp.async.cg.shared.global` 16 B
// on non-64 B-multiple INT4 weight matrices (`row_stride = 352 B` and `1056 B`) placed at
// realistic `blob_stride` offsets crossing `2 MiB` `cuMemMap` boundaries inside `VirtualArena`
// with a trailing `PROT_READ` Zero-Page guard.
//
// `StraddleSwizzle64B` is isolated as its own GTest so it can be executed independently under
// `compute-sanitizer --tool memcheck --padding 65536` (`--gtest_filter=*StraddleSwizzle64B*`)
// to observe empirically whether CUDA 13.1 `memcheck` flags `[2 MiB - 32, 2 MiB + 32)` straddles.

#include "vmm_test_helpers.cuh"
#include "warp/cuda_driver_loader.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedDeviceBuffer;
using vmm_test::ScopedStreamRegistration;

using CuTensorMapEncodeTiledFn = decltype(&::cuTensorMapEncodeTiled);

constexpr size_t kMappedPages = 4U;
constexpr uint64_t kBlobStrideBytes = 3346432ULL;       // 817 * 4096 B
constexpr uint64_t kDownCodesOffsetInBlob = 2230272ULL; // 1408*1408 + 1408*88*2 (256 B-aligned)
constexpr uint32_t kMatrixRows = 2816U;
constexpr uint32_t kStride352 = 352U;
constexpr uint32_t kStride1056 = 1056U;
constexpr uint32_t kBoxY = 64U;
constexpr uint32_t kThreadsPerBlock = 128U;

constexpr uint8_t kSmemSentinel = 0x5AU;
constexpr uint8_t kOutSentinel = 0xA5U;
constexpr uint8_t kHostSentinel = 0xBBU;
constexpr uint8_t kArenaPoisonByte = 0xEEU;

enum class LoaderVariant : uint8_t {
    TmaSwizzle64B = 0U,
    TmaSwizzle32B = 1U,
    CpAsync16B = 2U,
};

struct MatrixPlacement {
    const char* label;
    uint32_t width_bytes;
    uint32_t height_rows;
    uint64_t rel_offset_bytes;
    uint32_t expected_page_crossings;
    uint32_t expected_64b_straddles;
    bool ends_at_zero_page;
};

class ScopedCudaEvent {
  public:
    ScopedCudaEvent() = default;
    ~ScopedCudaEvent() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent(ScopedCudaEvent&&) = delete;
    ScopedCudaEvent& operator=(ScopedCudaEvent&&) = delete;

    [[nodiscard]] cudaError_t create(unsigned int flags = cudaEventDefault) noexcept {
        return cudaEventCreateWithFlags(&event_, flags);
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

  private:
    cudaEvent_t event_ = nullptr;
};

[[nodiscard]] bool is_under_compute_sanitizer() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find("compute-sanitizer") != std::string::npos ||
            line.find("libsanitizer") != std::string::npos) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] constexpr uint8_t pattern_byte(uint32_t row, uint32_t col) noexcept {
    const uint32_t mixed = (row * 131U) ^ (col * 17U) ^ (row >> 5U) ^ (col >> 4U) ^ 0x2DU;
    auto val = static_cast<uint8_t>(mixed & 0xFFU);
    if (val == 0x00U || val == kSmemSentinel || val == kOutSentinel || val == kHostSentinel) {
        val ^= 0x3CU;
    }
    return val;
}

[[nodiscard]] uint32_t count_row_segment_straddles(uint64_t rel_start, uint32_t width_bytes,
                                                   uint32_t height_rows,
                                                   uint32_t seg_bytes) noexcept {
    uint32_t straddles = 0U;
    for (uint32_t row = 0U; row < height_rows; ++row) {
        const uint64_t row_off = rel_start + (static_cast<uint64_t>(row) * width_bytes);
        for (uint32_t col = 0U; col < width_bytes; col += seg_bytes) {
            const uint32_t span = std::min(seg_bytes, width_bytes - col);
            const uint64_t first = row_off + col;
            const uint64_t last = first + span - 1ULL;
            if ((first / kVmmPageBytes) != (last / kVmmPageBytes)) {
                ++straddles;
            }
        }
    }
    return straddles;
}

[[nodiscard]] std::vector<uint64_t>
compute_host_strip_checksums(const std::vector<uint8_t>& host_src, uint32_t width_bytes,
                             uint32_t height_rows) {
    const uint32_t num_strips = height_rows / kBoxY;
    const uint32_t words_per_row = width_bytes / sizeof(uint32_t);
    std::vector<uint64_t> checksums(num_strips, 0ULL);
    for (uint32_t strip = 0U; strip < num_strips; ++strip) {
        uint64_t sum = 0ULL;
        const uint32_t row_begin = strip * kBoxY;
        const uint32_t row_end = row_begin + kBoxY;
        for (uint32_t row = row_begin; row < row_end; ++row) {
            const uint8_t* const row_ptr =
                host_src.data() + (static_cast<size_t>(row) * width_bytes);
            for (uint32_t w = 0U; w < words_per_row; ++w) {
                uint32_t word = 0U;
                std::memcpy(&word, row_ptr + (static_cast<size_t>(w) * sizeof(uint32_t)),
                            sizeof(uint32_t));
                sum += static_cast<uint64_t>(word);
            }
        }
        checksums[strip] = sum;
    }
    return checksums;
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_smem, uint32_t count) noexcept {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(mbar_smem), "r"(count)
                 : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t mbar_smem, uint32_t tx_bytes) noexcept {
    asm volatile("{\n\t"
                 ".reg .b64 state;\n\t"
                 "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [%0], %1;\n\t"
                 "}"
                 :
                 : "r"(mbar_smem), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_smem, uint32_t parity) noexcept {
    uint32_t complete = 0U;
    while (complete == 0U) {
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
                     "selp.b32 %0, 1, 0, p;\n\t"
                     "}"
                     : "=r"(complete)
                     : "r"(mbar_smem), "r"(parity)
                     : "memory");
    }
}

__device__ __forceinline__ void mbar_inval(uint32_t mbar_smem) noexcept {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const CUtensorMap* desc, int32_t c0,
                                            int32_t c1, uint32_t mbar_smem) noexcept {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(dst_smem), "l"(desc), "r"(c0), "r"(c1), "r"(mbar_smem)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16b(uint32_t dst_smem,
                                                const void* src_global) noexcept {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "r"(dst_smem), "l"(src_global)
                 : "memory");
}

__device__ __forceinline__ uint64_t sum_uint4_words(uint4 v) noexcept {
    return static_cast<uint64_t>(v.x) + static_cast<uint64_t>(v.y) + static_cast<uint64_t>(v.z) +
           static_cast<uint64_t>(v.w);
}

__device__ __forceinline__ void reduce_and_store_checksum(uint64_t local_sum,
                                                          uint64_t (&red)[kThreadsPerBlock],
                                                          uint64_t* out_checksum) noexcept {
    const uint32_t tid = threadIdx.x;
    red[tid] = local_sum;
    __syncthreads();
    for (uint32_t stride = kThreadsPerBlock / 2U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            red[tid] += red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out_checksum[blockIdx.x] = red[0];
    }
}

template <uint32_t kBoxX, uint32_t kSwizzleMask>
__global__ void tma_2d_copy_kernel(const __grid_constant__ CUtensorMap tensor_map, uint8_t* dst,
                                   uint32_t dst_stride_bytes) {
    static_assert(kBoxX % 16U == 0U);
    constexpr uint32_t kTileBytes = kBoxX * kBoxY;
    constexpr uint32_t kVecCount = kTileBytes / 16U;
    constexpr uint32_t kRowVecs = kBoxX / 16U;

    __shared__ alignas(1024) uint8_t smem[kTileBytes];
    __shared__ alignas(8) uint64_t mbar;

    auto* const smem_vec = reinterpret_cast<uint4*>(smem);
    constexpr uint32_t kSentinelWord = 0x5A5A5A5AU;
    const uint4 smem_sentinel =
        make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
    for (uint32_t idx = threadIdx.x; idx < kVecCount; idx += blockDim.x) {
        smem_vec[idx] = smem_sentinel;
    }

    const auto mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    const auto dst_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    if (threadIdx.x == 0U) {
        mbar_init(mbar_smem, 1U);
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    const auto coord_x = static_cast<int32_t>(blockIdx.x * kBoxX);
    const auto coord_y = static_cast<int32_t>(blockIdx.y * kBoxY);

    if (threadIdx.x == 0U) {
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_expect_tx(mbar_smem, kTileBytes);
        tma_load_2d(dst_smem, &tensor_map, coord_x, coord_y, mbar_smem);
        mbar_wait_parity(mbar_smem, 0U);
        mbar_inval(mbar_smem);
    }
    __syncthreads();

    const uint32_t dst_row_vecs = dst_stride_bytes / 16U;
    auto* const dst_vec = reinterpret_cast<uint4*>(dst);
    for (uint32_t idx = threadIdx.x; idx < kVecCount; idx += blockDim.x) {
        const uint32_t local_row = idx / kRowVecs;
        const uint32_t local_col_vec = idx % kRowVecs;
        const uint32_t swizzled_idx = idx ^ ((idx >> 3U) & kSwizzleMask);
        const uint32_t global_row = (blockIdx.y * kBoxY) + local_row;
        const uint32_t global_col_vec = (blockIdx.x * kRowVecs) + local_col_vec;
        dst_vec[(global_row * dst_row_vecs) + global_col_vec] = smem_vec[swizzled_idx];
    }
}

__global__ void cp_async_16b_copy_kernel(const uint8_t* src, uint8_t* dst, uint32_t width_bytes) {
    constexpr uint32_t kStageBytes = 64U * kBoxY;
    constexpr uint32_t kStageVecs = kStageBytes / 16U;

    __shared__ alignas(128) uint8_t smem[kStageBytes];
    auto* const smem_vec = reinterpret_cast<uint4*>(smem);
    constexpr uint32_t kSentinelWord = 0x5A5A5A5AU;
    const uint4 smem_sentinel =
        make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
    for (uint32_t idx = threadIdx.x; idx < kStageVecs; idx += blockDim.x) {
        smem_vec[idx] = smem_sentinel;
    }
    __syncthreads();

    const uint32_t col0 = blockIdx.x * 64U;
    const uint32_t row0 = blockIdx.y * kBoxY;
    const uint32_t rem_bytes = width_bytes - col0;
    const uint32_t tile_w_bytes = (rem_bytes < 64U) ? rem_bytes : 64U;
    const uint32_t tile_w_vecs = tile_w_bytes / 16U;
    const uint32_t tile_vecs = tile_w_vecs * kBoxY;
    const auto smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    for (uint32_t idx = threadIdx.x; idx < tile_vecs; idx += blockDim.x) {
        const uint32_t local_row = idx / tile_w_vecs;
        const uint32_t local_col_vec = idx % tile_w_vecs;
        const uint8_t* const src_ptr = src + (static_cast<size_t>(row0 + local_row) * width_bytes) +
                                       col0 + (local_col_vec * 16U);
        cp_async_cg_16b(smem_base + (idx * 16U), src_ptr);
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
    asm volatile("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();

    const uint32_t dst_row_vecs = width_bytes / 16U;
    const uint32_t dst_col0_vec = col0 / 16U;
    auto* const dst_vec = reinterpret_cast<uint4*>(dst);
    for (uint32_t idx = threadIdx.x; idx < tile_vecs; idx += blockDim.x) {
        const uint32_t local_row = idx / tile_w_vecs;
        const uint32_t local_col_vec = idx % tile_w_vecs;
        dst_vec[((row0 + local_row) * dst_row_vecs) + dst_col0_vec + local_col_vec] = smem_vec[idx];
    }
}

__global__ void tma_64b_pipeline_bench_kernel(const __grid_constant__ CUtensorMap tensor_map,
                                              uint32_t k_steps, uint32_t repeats,
                                              uint64_t* out_checksum) {
    constexpr uint32_t kStageBytes = 64U * kBoxY;
    constexpr uint32_t kStageVecs = kStageBytes / 16U;

    __shared__ alignas(1024) uint8_t smem[2][kStageBytes];
    __shared__ alignas(8) uint64_t full_mbar[2];
    __shared__ uint64_t red[kThreadsPerBlock];

    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kSentinelWord = 0x5A5A5A5AU;
    const uint4 smem_sentinel =
        make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
    auto* const s0_vec = reinterpret_cast<uint4*>(smem[0]);
    auto* const s1_vec = reinterpret_cast<uint4*>(smem[1]);
    for (uint32_t idx = tid; idx < kStageVecs; idx += blockDim.x) {
        s0_vec[idx] = smem_sentinel;
        s1_vec[idx] = smem_sentinel;
    }

    const uint32_t mbar_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(&full_mbar[0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(&full_mbar[1])),
    };
    const uint32_t smem_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[1])),
    };

    if (tid == 0U) {
        mbar_init(mbar_addr[0], 1U);
        mbar_init(mbar_addr[1], 1U);
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    const auto row0 = static_cast<int32_t>(blockIdx.x * kBoxY);
    const uint32_t total_steps = k_steps * repeats;

    if (tid == 0U && total_steps > 0U) {
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_expect_tx(mbar_addr[0], kStageBytes);
        tma_load_2d(smem_addr[0], &tensor_map, 0, row0, mbar_addr[0]);
    }

    uint64_t local_sum = 0ULL;
    uint32_t next_kt = (k_steps > 1U) ? 1U : 0U;
    for (uint32_t step = 0U; step < total_steps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t cur_phase = (step >> 1U) & 1U;
        const uint32_t nxt = cur ^ 1U;

        if (tid == 0U) {
            if (step + 1U < total_steps) {
                asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
                mbar_expect_tx(mbar_addr[nxt], kStageBytes);
                tma_load_2d(smem_addr[nxt], &tensor_map, static_cast<int32_t>(next_kt * 64U), row0,
                            mbar_addr[nxt]);
            }
            mbar_wait_parity(mbar_addr[cur], cur_phase);
        }
        __syncthreads();

        const auto* const cur_vec = reinterpret_cast<const uint4*>(smem[cur]);
        local_sum += sum_uint4_words(cur_vec[tid]);
        local_sum += sum_uint4_words(cur_vec[tid + kThreadsPerBlock]);
        __syncthreads();

        ++next_kt;
        if (next_kt == k_steps) {
            next_kt = 0U;
        }
    }

    if (tid == 0U) {
        mbar_inval(mbar_addr[0]);
        mbar_inval(mbar_addr[1]);
    }
    reduce_and_store_checksum(local_sum, red, out_checksum);
}

__global__ void tma_32b_pipeline_bench_kernel(const __grid_constant__ CUtensorMap tensor_map,
                                              uint32_t width_bytes, uint32_t k_steps,
                                              uint32_t repeats, uint64_t* out_checksum) {
    constexpr uint32_t kHalfBytes = 32U * kBoxY;
    constexpr uint32_t kStageBytes = 2U * kHalfBytes;
    constexpr uint32_t kStageVecs = kStageBytes / 16U;

    __shared__ alignas(1024) uint8_t smem[2][kStageBytes];
    __shared__ alignas(8) uint64_t full_mbar[2];
    __shared__ uint64_t red[kThreadsPerBlock];

    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kSentinelWord = 0x5A5A5A5AU;
    const uint4 smem_sentinel =
        make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
    auto* const s0_vec = reinterpret_cast<uint4*>(smem[0]);
    auto* const s1_vec = reinterpret_cast<uint4*>(smem[1]);
    for (uint32_t idx = tid; idx < kStageVecs; idx += blockDim.x) {
        s0_vec[idx] = smem_sentinel;
        s1_vec[idx] = smem_sentinel;
    }

    const uint32_t mbar_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(&full_mbar[0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(&full_mbar[1])),
    };
    const uint32_t smem_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[1])),
    };

    if (tid == 0U) {
        mbar_init(mbar_addr[0], 1U);
        mbar_init(mbar_addr[1], 1U);
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    const auto row0 = static_cast<int32_t>(blockIdx.x * kBoxY);
    const uint32_t total_steps = k_steps * repeats;

    const auto issue_32b_stage = [&](uint32_t stage, uint32_t kt) {
        const uint32_t col0 = kt * 64U;
        const bool has_second = (col0 + 64U <= width_bytes);
        const uint32_t tx_bytes = has_second ? kStageBytes : kHalfBytes;
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_expect_tx(mbar_addr[stage], tx_bytes);
        tma_load_2d(smem_addr[stage], &tensor_map, static_cast<int32_t>(col0), row0,
                    mbar_addr[stage]);
        if (has_second) {
            tma_load_2d(smem_addr[stage] + kHalfBytes, &tensor_map,
                        static_cast<int32_t>(col0 + 32U), row0, mbar_addr[stage]);
        }
    };

    if (tid == 0U && total_steps > 0U) {
        issue_32b_stage(0U, 0U);
    }

    uint64_t local_sum = 0ULL;
    uint32_t cur_kt = 0U;
    uint32_t next_kt = (k_steps > 1U) ? 1U : 0U;
    for (uint32_t step = 0U; step < total_steps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t cur_phase = (step >> 1U) & 1U;
        const uint32_t nxt = cur ^ 1U;

        if (tid == 0U) {
            if (step + 1U < total_steps) {
                issue_32b_stage(nxt, next_kt);
            }
            mbar_wait_parity(mbar_addr[cur], cur_phase);
        }
        __syncthreads();

        const bool cur_full = ((cur_kt * 64U) + 64U <= width_bytes);
        const auto* const cur_vec = reinterpret_cast<const uint4*>(smem[cur]);
        local_sum += sum_uint4_words(cur_vec[tid]);
        if (cur_full) {
            local_sum += sum_uint4_words(cur_vec[tid + kThreadsPerBlock]);
        }
        __syncthreads();

        cur_kt = next_kt;
        ++next_kt;
        if (next_kt == k_steps) {
            next_kt = 0U;
        }
    }

    if (tid == 0U) {
        mbar_inval(mbar_addr[0]);
        mbar_inval(mbar_addr[1]);
    }
    reduce_and_store_checksum(local_sum, red, out_checksum);
}

__global__ void cp_async_16b_pipeline_bench_kernel(const uint8_t* src, uint32_t width_bytes,
                                                   uint32_t k_steps, uint32_t repeats,
                                                   uint64_t* out_checksum) {
    constexpr uint32_t kStageBytes = 64U * kBoxY;
    constexpr uint32_t kStageVecs = kStageBytes / 16U;

    __shared__ alignas(128) uint8_t smem[2][kStageBytes];
    __shared__ uint64_t red[kThreadsPerBlock];

    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kSentinelWord = 0x5A5A5A5AU;
    const uint4 smem_sentinel =
        make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
    auto* const s0_vec = reinterpret_cast<uint4*>(smem[0]);
    auto* const s1_vec = reinterpret_cast<uint4*>(smem[1]);
    for (uint32_t idx = tid; idx < kStageVecs; idx += blockDim.x) {
        s0_vec[idx] = smem_sentinel;
        s1_vec[idx] = smem_sentinel;
    }
    __syncthreads();

    const uint32_t smem_addr[2] = {
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[0])),
        static_cast<uint32_t>(__cvta_generic_to_shared(smem[1])),
    };

    const uint32_t row0 = blockIdx.x * kBoxY;
    const uint32_t total_steps = k_steps * repeats;

    const auto issue_cp_stage = [&](uint32_t stage, uint32_t kt) {
        const uint32_t col0 = kt * 64U;
        const bool is_full = (col0 + 64U <= width_bytes);
        if (is_full) {
            const uint32_t r0 = tid >> 2U;
            const uint32_t c0 = (tid & 3U) * 16U;
            const uint32_t idx1 = tid + kThreadsPerBlock;
            const uint32_t r1 = idx1 >> 2U;
            const uint32_t c1 = (idx1 & 3U) * 16U;
            cp_async_cg_16b(smem_addr[stage] + (tid * 16U),
                            src + (static_cast<size_t>(row0 + r0) * width_bytes) + col0 + c0);
            cp_async_cg_16b(smem_addr[stage] + (idx1 * 16U),
                            src + (static_cast<size_t>(row0 + r1) * width_bytes) + col0 + c1);
        } else {
            const uint32_t r0 = tid >> 1U;
            const uint32_t c0 = (tid & 1U) * 16U;
            cp_async_cg_16b(smem_addr[stage] + (tid * 16U),
                            src + (static_cast<size_t>(row0 + r0) * width_bytes) + col0 + c0);
        }
        asm volatile("cp.async.commit_group;" : : : "memory");
    };

    if (total_steps > 0U) {
        issue_cp_stage(0U, 0U);
    }

    uint64_t local_sum = 0ULL;
    uint32_t cur_kt = 0U;
    uint32_t next_kt = (k_steps > 1U) ? 1U : 0U;
    for (uint32_t step = 0U; step < total_steps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t nxt = cur ^ 1U;
        const bool has_next = (step + 1U < total_steps);

        if (has_next) {
            issue_cp_stage(nxt, next_kt);
            asm volatile("cp.async.wait_group 1;" : : : "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" : : : "memory");
        }
        __syncthreads();

        const bool cur_full = ((cur_kt * 64U) + 64U <= width_bytes);
        const auto* const cur_vec = reinterpret_cast<const uint4*>(smem[cur]);
        local_sum += sum_uint4_words(cur_vec[tid]);
        if (cur_full) {
            local_sum += sum_uint4_words(cur_vec[tid + kThreadsPerBlock]);
        }
        __syncthreads();

        cur_kt = next_kt;
        ++next_kt;
        if (next_kt == k_steps) {
            next_kt = 0U;
        }
    }

    reduce_and_store_checksum(local_sum, red, out_checksum);
}

[[nodiscard]] const char* variant_name(LoaderVariant variant) noexcept {
    switch (variant) {
    case LoaderVariant::TmaSwizzle64B:
        return "tma_swizzle_64b";
    case LoaderVariant::TmaSwizzle32B:
        return "tma_swizzle_32b";
    case LoaderVariant::CpAsync16B:
        return "cp_async_cg_16b";
    }
    return "unknown";
}

[[nodiscard]] uint32_t variant_segment_bytes(LoaderVariant variant) noexcept {
    switch (variant) {
    case LoaderVariant::TmaSwizzle64B:
        return 64U;
    case LoaderVariant::TmaSwizzle32B:
        return 32U;
    case LoaderVariant::CpAsync16B:
        return 16U;
    }
    return 16U;
}

void run_wave0_variant(LoaderVariant variant) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    CuTensorMapEncodeTiledFn encode_tiled = nullptr;
    ASSERT_TRUE(resolve_cuda_driver_fn("cuTensorMapEncodeTiled", encode_tiled));
    ASSERT_NE(encode_tiled, nullptr);

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = kMappedPages + 2ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    // 4 individually mapped 2 MiB RW pages + 1 trailing PROT_READ Zero-Page guard.
    auto arena_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = kMappedPages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    VirtualArena arena = std::move(*arena_out.value);
    for (size_t p = 0U; p < kMappedPages; ++p) {
        ASSERT_EQ(arena.map_page(p), WARP_OK);
    }

    VmmAccessProt tail_prot = VmmAccessProt::None;
    ASSERT_EQ(
        ops.mem_get_access(ops.ctx, ops.device_index, arena.page_va(kMappedPages), &tail_prot),
        WARP_OK);
    ASSERT_EQ(tail_prot, VmmAccessProt::Read);

    const std::array<MatrixPlacement, 4> placements{{
        // Slot 15 down.codes offset modulo 2 MiB: row 5 crosses [2 MiB - 32, 2 MiB + 32).
        {"stride352_straddle_2m", kStride352, kMatrixRows,
         ((15ULL * kBlobStrideBytes) + kDownCodesOffsetInBlob) % kVmmPageBytes, 1U, 1U, false},
        // Adjacent to the trailing PROT_READ Zero-Page guard (X-OOB cols sit on the guard).
        {"stride352_tail_zero_page", kStride352, kMatrixRows,
         (kMappedPages * kVmmPageBytes) - (static_cast<uint64_t>(kMatrixRows) * kStride352), 0U, 0U,
         true},
        // 0 * blob_stride: row 1985 crosses [2 MiB - 32, 2 MiB + 32).
        {"stride1056_straddle_2m", kStride1056, kMatrixRows, 0ULL, 1U, 1U, false},
        // 1 * blob_stride: crosses two distinct 2 MiB cuMemMap boundaries.
        {"stride1056_blob_multi_2m", kStride1056, kMatrixRows, kBlobStrideBytes, 2U, 0U, false},
    }};

    const bool under_sanitizer = is_under_compute_sanitizer();
    const uint32_t bench_repeats = under_sanitizer ? 1U : 32U;
    const uint32_t warmup_iters = under_sanitizer ? 0U : 5U;
    const uint32_t bench_iters = under_sanitizer ? 1U : 30U;

    ScopedCudaEvent start_evt;
    ScopedCudaEvent stop_evt;
    ASSERT_EQ(start_evt.create(), cudaSuccess);
    ASSERT_EQ(stop_evt.create(), cudaSuccess);

    for (const MatrixPlacement& placement : placements) {
        SCOPED_TRACE(placement.label);

        const uint64_t matrix_bytes =
            static_cast<uint64_t>(placement.width_bytes) * placement.height_rows;
        ASSERT_LE(placement.rel_offset_bytes + matrix_bytes, arena.usable_bytes());
        if (placement.ends_at_zero_page) {
            ASSERT_EQ(placement.rel_offset_bytes + matrix_bytes, arena.usable_bytes());
        }

        const uint64_t first_page = placement.rel_offset_bytes / kVmmPageBytes;
        const uint64_t last_page =
            (placement.rel_offset_bytes + matrix_bytes - 1ULL) / kVmmPageBytes;
        ASSERT_EQ(static_cast<uint32_t>(last_page - first_page), placement.expected_page_crossings);

        const uint32_t seg_bytes = variant_segment_bytes(variant);
        const uint32_t seg_straddles = count_row_segment_straddles(
            placement.rel_offset_bytes, placement.width_bytes, placement.height_rows, seg_bytes);
        if (variant == LoaderVariant::TmaSwizzle64B) {
            ASSERT_EQ(seg_straddles, placement.expected_64b_straddles);
        } else {
            ASSERT_EQ(seg_straddles, 0U);
        }

        // Poison the full mapped arena so any out-of-bounds read fails byte/checksum parity.
        ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(arena.base_va()), kArenaPoisonByte,
                                  arena.usable_bytes(), stream.get()),
                  cudaSuccess);

        std::vector<uint8_t> host_src(static_cast<size_t>(matrix_bytes));
        for (uint32_t row = 0U; row < placement.height_rows; ++row) {
            const size_t row_off = static_cast<size_t>(row) * placement.width_bytes;
            for (uint32_t col = 0U; col < placement.width_bytes; ++col) {
                host_src[row_off + col] = pattern_byte(row, col);
            }
        }

        const VmmDevicePtr matrix_va = arena.base_va() + placement.rel_offset_bytes;
        ASSERT_EQ(matrix_va % 256ULL, 0ULL);
        ASSERT_EQ(cudaMemcpyAsync(device_ptr_cast<void>(matrix_va), host_src.data(),
                                  host_src.size(), cudaMemcpyHostToDevice, stream.get()),
                  cudaSuccess);

        const std::vector<uint64_t> expected_strip_sums =
            compute_host_strip_checksums(host_src, placement.width_bytes, placement.height_rows);

        CUtensorMap tensor_map{};
        if (variant == LoaderVariant::TmaSwizzle64B || variant == LoaderVariant::TmaSwizzle32B) {
            const uint32_t box_x = (variant == LoaderVariant::TmaSwizzle64B) ? 64U : 32U;
            const CUtensorMapSwizzle swizzle = (variant == LoaderVariant::TmaSwizzle64B)
                                                   ? CU_TENSOR_MAP_SWIZZLE_64B
                                                   : CU_TENSOR_MAP_SWIZZLE_32B;
            const std::array<cuuint64_t, 2> global_dim{placement.width_bytes,
                                                       placement.height_rows};
            const std::array<cuuint64_t, 1> global_strides{placement.width_bytes};
            const std::array<cuuint32_t, 2> box_dim{box_x, kBoxY};
            const std::array<cuuint32_t, 2> elem_strides{1U, 1U};
            const CUresult enc_res = encode_tiled(
                &tensor_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2U, device_ptr_cast<void>(matrix_va),
                global_dim.data(), global_strides.data(), box_dim.data(), elem_strides.data(),
                CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            ASSERT_EQ(enc_res, CUDA_SUCCESS);
        }

        // 1. Byte-exact copy verification (with 0xA5 sentinel pre-fill and X-OOB zero check).
        const uint32_t tiles_y = placement.height_rows / kBoxY;
        const uint32_t copy_box_x = (variant == LoaderVariant::TmaSwizzle32B) ? 32U : 64U;
        const uint32_t tiles_x = (placement.width_bytes + copy_box_x - 1U) / copy_box_x;
        const uint32_t dst_stride_bytes =
            (variant == LoaderVariant::CpAsync16B) ? placement.width_bytes : (tiles_x * copy_box_x);
        const size_t dst_bytes = static_cast<size_t>(placement.height_rows) * dst_stride_bytes;

        ScopedDeviceBuffer copy_dst;
        ASSERT_EQ(copy_dst.allocate(dst_bytes), cudaSuccess);
        ASSERT_EQ(copy_dst.fill_sentinel(kOutSentinel, stream.get()), cudaSuccess);

        const dim3 copy_grid(tiles_x, tiles_y, 1U);
        if (variant == LoaderVariant::TmaSwizzle64B) {
            tma_2d_copy_kernel<64U, 3U><<<copy_grid, kThreadsPerBlock, 0, stream.get()>>>(
                tensor_map, copy_dst.ptr(), dst_stride_bytes);
        } else if (variant == LoaderVariant::TmaSwizzle32B) {
            tma_2d_copy_kernel<32U, 1U><<<copy_grid, kThreadsPerBlock, 0, stream.get()>>>(
                tensor_map, copy_dst.ptr(), dst_stride_bytes);
        } else {
            cp_async_16b_copy_kernel<<<copy_grid, kThreadsPerBlock, 0, stream.get()>>>(
                device_ptr_cast<const uint8_t>(matrix_va), copy_dst.ptr(), placement.width_bytes);
        }
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        std::vector<uint8_t> host_out(dst_bytes, kHostSentinel);
        ASSERT_EQ(cudaMemcpyAsync(host_out.data(), copy_dst.ptr(), host_out.size(),
                                  cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        for (uint32_t row = 0U; row < placement.height_rows; ++row) {
            const size_t src_row_off = static_cast<size_t>(row) * placement.width_bytes;
            const size_t dst_row_off = static_cast<size_t>(row) * dst_stride_bytes;
            for (uint32_t col = 0U; col < dst_stride_bytes; ++col) {
                const uint8_t expected =
                    (col < placement.width_bytes) ? host_src[src_row_off + col] : 0x00U;
                const uint8_t actual = host_out[dst_row_off + col];
                if (actual != expected) {
                    FAIL() << "copy mismatch at row=" << row << " col=" << col
                           << " actual=" << static_cast<unsigned int>(actual)
                           << " expected=" << static_cast<unsigned int>(expected);
                }
            }
        }

        // 2. Pipelined 2-stage SMEM loader throughput + checksum parity verification.
        const uint32_t k_steps = (placement.width_bytes + 63U) / 64U;
        ScopedDeviceBuffer checksum_dev;
        ASSERT_EQ(checksum_dev.allocate(static_cast<size_t>(tiles_y) * sizeof(uint64_t)),
                  cudaSuccess);
        ASSERT_EQ(checksum_dev.fill_sentinel(kOutSentinel, stream.get()), cudaSuccess);

        const auto launch_bench = [&]() {
            auto* const out_ptr = reinterpret_cast<uint64_t*>(checksum_dev.ptr());
            if (variant == LoaderVariant::TmaSwizzle64B) {
                tma_64b_pipeline_bench_kernel<<<tiles_y, kThreadsPerBlock, 0, stream.get()>>>(
                    tensor_map, k_steps, bench_repeats, out_ptr);
            } else if (variant == LoaderVariant::TmaSwizzle32B) {
                tma_32b_pipeline_bench_kernel<<<tiles_y, kThreadsPerBlock, 0, stream.get()>>>(
                    tensor_map, placement.width_bytes, k_steps, bench_repeats, out_ptr);
            } else {
                cp_async_16b_pipeline_bench_kernel<<<tiles_y, kThreadsPerBlock, 0, stream.get()>>>(
                    device_ptr_cast<const uint8_t>(matrix_va), placement.width_bytes, k_steps,
                    bench_repeats, out_ptr);
            }
        };

        for (uint32_t w = 0U; w < warmup_iters; ++w) {
            launch_bench();
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        }
        ASSERT_EQ(checksum_dev.fill_sentinel(kOutSentinel, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        ASSERT_EQ(cudaEventRecord(start_evt.get(), stream.get()), cudaSuccess);
        for (uint32_t it = 0U; it < bench_iters; ++it) {
            launch_bench();
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop_evt.get(), stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        float elapsed_ms = 0.0F;
        ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, start_evt.get(), stop_evt.get()), cudaSuccess);
        ASSERT_GT(elapsed_ms, 0.0F);

        std::vector<uint64_t> host_checksums(tiles_y, 0xBBBBBBBBBBBBBBBBULL);
        ASSERT_EQ(cudaMemcpyAsync(host_checksums.data(), checksum_dev.ptr(),
                                  host_checksums.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                  stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        for (uint32_t strip = 0U; strip < tiles_y; ++strip) {
            const uint64_t expected_sum = expected_strip_sums[strip] * bench_repeats;
            ASSERT_EQ(host_checksums[strip], expected_sum) << "checksum mismatch strip=" << strip;
        }

        const double total_passes = static_cast<double>(bench_iters) * bench_repeats;
        const double total_bytes = static_cast<double>(matrix_bytes) * total_passes;
        const double avg_us = (static_cast<double>(elapsed_ms) * 1000.0) / total_passes;
        const double gb_s = (total_bytes / (static_cast<double>(elapsed_ms) * 1e-3)) / 1e9;

        std::printf("[WAVE0_TMA] variant=%s case=%s stride=%u bytes=%llu straddles=%u "
                    "avg_us=%.2f gb_s=%.2f\n",
                    variant_name(variant), placement.label, placement.width_bytes,
                    static_cast<unsigned long long>(matrix_bytes), seg_straddles, avg_us, gb_s);
        std::fflush(stdout);
    }
}

TEST(MoeTma2dVmmTest, StraddleSwizzle64B) {
    ASSERT_NO_FATAL_FAILURE(run_wave0_variant(LoaderVariant::TmaSwizzle64B));
}

TEST(MoeTma2dVmmTest, MemcheckCleanSwizzle32B) {
    ASSERT_NO_FATAL_FAILURE(run_wave0_variant(LoaderVariant::TmaSwizzle32B));
}

TEST(MoeTma2dVmmTest, MemcheckCleanCpAsync16B) {
    ASSERT_NO_FATAL_FAILURE(run_wave0_variant(LoaderVariant::CpAsync16B));
}

} // namespace
} // namespace warp
