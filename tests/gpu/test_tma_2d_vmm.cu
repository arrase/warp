// Wave 0A prerequisite silicon gate (Phase 05 §1):
// Verifies 2D TMA (`cp.async.bulk.tensor.2d`, `UINT8`, 128 B-aligned rows) straddling 2 MiB
// `cuMemMap` boundaries inside Warp's VMM arenas (`VirtualArena` dense layout and `ScratchArena`
// `VA_Scratch` layout) under CUDA 13.1 `compute-sanitizer` (`memcheck --padding 65536`,
// `initcheck`, `racecheck`, and `synccheck`).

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
#include <utility>
#include <vector>

namespace warp {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedDeviceBuffer;
using vmm_test::ScopedStreamRegistration;

using CuTensorMapEncodeTiledFn = decltype(&::cuTensorMapEncodeTiled);

constexpr uint8_t kSmemSentinel = 0x5AU;
constexpr uint8_t kOutSentinel = 0xA5U;
constexpr uint8_t kHostSentinel = 0xBBU;
constexpr uint8_t kTailGuardByte = 0xEEU;
constexpr uint32_t kThreadsPerBlock = 128U;

[[nodiscard]] constexpr uint8_t pattern_byte(uint32_t row, uint32_t col) noexcept {
    const uint32_t mixed = (row * 131U) ^ (col * 17U) ^ (row >> 5U) ^ (col >> 4U);
    auto val = static_cast<uint8_t>(mixed & 0xFFU);
    if (val == 0x00U || val == kSmemSentinel || val == kOutSentinel) {
        val ^= 0x3CU;
    }
    return val;
}

template <uint32_t kBoxX, uint32_t kBoxY, uint32_t kSwizzleMask>
__global__ void tma_2d_load_kernel(const __grid_constant__ CUtensorMap tensor_map, uint8_t* dst,
                                   uint32_t dst_stride_bytes) {
    static_assert(kBoxX % 16U == 0U);
    constexpr uint32_t kTileBytes = kBoxX * kBoxY;
    constexpr uint32_t kVecCount = kTileBytes / 16U;
    constexpr uint32_t kRowVecs = kBoxX / 16U;

    __shared__ alignas(128) uint8_t smem[kTileBytes];
    __shared__ alignas(8) uint64_t mbar;

    const uint32_t tile_x = blockIdx.x;
    const uint32_t tile_y = blockIdx.y;
    const auto coord_x = static_cast<int32_t>(tile_x * kBoxX);
    const auto coord_y = static_cast<int32_t>(tile_y * kBoxY);

    // Pre-fill SMEM with a non-zero sentinel so a skipped or partial TMA load cannot pass.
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
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                     :
                     : "r"(mbar_smem), "r"(1U)
                     : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        asm volatile("{\n\t"
                     ".reg .b64 state;\n\t"
                     "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [%0], %1;\n\t"
                     "}"
                     :
                     : "r"(mbar_smem), "r"(kTileBytes)
                     : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :
                     : "r"(dst_smem), "l"(&tensor_map), "r"(coord_x), "r"(coord_y), "r"(mbar_smem)
                     : "memory");

        uint32_t complete = 0U;
        while (complete == 0U) {
            asm volatile("{\n\t"
                         ".reg .pred p;\n\t"
                         "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
                         "selp.b32 %0, 1, 0, p;\n\t"
                         "}"
                         : "=r"(complete)
                         : "r"(mbar_smem), "r"(0U)
                         : "memory");
        }
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(mbar_smem) : "memory");
    }
    __syncthreads();

    const uint32_t dst_row_vecs = dst_stride_bytes / 16U;
    auto* const dst_vec = reinterpret_cast<uint4*>(dst);
    for (uint32_t idx = threadIdx.x; idx < kVecCount; idx += blockDim.x) {
        const uint32_t local_row = idx / kRowVecs;
        const uint32_t local_col_vec = idx % kRowVecs;
        const uint32_t swizzled_idx = idx ^ ((idx >> 3U) & kSwizzleMask);
        const uint32_t global_row = (tile_y * kBoxY) + local_row;
        const uint32_t global_col_vec = (tile_x * kRowVecs) + local_col_vec;
        dst_vec[(global_row * dst_row_vecs) + global_col_vec] = smem_vec[swizzled_idx];
    }
}

struct Tma2dCase {
    const char* label;
    uint32_t width_bytes;
    uint32_t height_rows;
    uint32_t box_x;
    uint32_t box_y;
    CUtensorMapSwizzle swizzle;
    uint32_t min_straddling_y_tiles;
};

void launch_tma_2d_kernel(const Tma2dCase& cfg, const CUtensorMap& tensor_map, uint8_t* dst,
                          dim3 grid, cudaStream_t stream) {
    if (cfg.box_x == 128U && cfg.box_y == 128U && cfg.swizzle == CU_TENSOR_MAP_SWIZZLE_NONE) {
        tma_2d_load_kernel<128U, 128U, 0U>
            <<<grid, kThreadsPerBlock, 0, stream>>>(tensor_map, dst, cfg.width_bytes);
    } else if (cfg.box_x == 128U && cfg.box_y == 128U &&
               cfg.swizzle == CU_TENSOR_MAP_SWIZZLE_128B) {
        tma_2d_load_kernel<128U, 128U, 7U>
            <<<grid, kThreadsPerBlock, 0, stream>>>(tensor_map, dst, cfg.width_bytes);
    } else if (cfg.box_x == 64U && cfg.box_y == 128U && cfg.swizzle == CU_TENSOR_MAP_SWIZZLE_64B) {
        tma_2d_load_kernel<64U, 128U, 3U>
            <<<grid, kThreadsPerBlock, 0, stream>>>(tensor_map, dst, cfg.width_bytes);
    } else {
        FAIL() << "Unsupported Tma2dCase geometry/swizzle combination: " << cfg.label;
    }
}

void run_tma_2d_vmm_case(const Tma2dCase& cfg, CuTensorMapEncodeTiledFn encode_tiled,
                         VmmDevicePtr arena_base_va, VmmDevicePtr matrix_va,
                         uint64_t arena_mapped_bytes, cudaStream_t stream) {
    SCOPED_TRACE(cfg.label);

    ASSERT_EQ(matrix_va % 128ULL, 0ULL);
    ASSERT_EQ(cfg.width_bytes % 128U, 0U);
    ASSERT_EQ(cfg.width_bytes % cfg.box_x, 0U);

    const uint64_t rel_start = matrix_va - arena_base_va;
    const uint64_t matrix_bytes =
        static_cast<uint64_t>(cfg.height_rows) * static_cast<uint64_t>(cfg.width_bytes);
    ASSERT_LE(rel_start + matrix_bytes, arena_mapped_bytes);

    const uint32_t tiles_x = cfg.width_bytes / cfg.box_x;
    const uint32_t tiles_y = (cfg.height_rows + cfg.box_y - 1U) / cfg.box_y;
    const uint32_t padded_rows = tiles_y * cfg.box_y;
    const uint64_t padded_bytes =
        static_cast<uint64_t>(padded_rows) * static_cast<uint64_t>(cfg.width_bytes);

    // Confirm that individual 2D TMA boxes straddle 2 MiB cuMemMap boundaries in Y.
    uint32_t straddling_y_tiles = 0U;
    for (uint32_t ty = 0U; ty < tiles_y; ++ty) {
        const uint32_t first_row = ty * cfg.box_y;
        const uint32_t last_row = std::min(first_row + cfg.box_y, cfg.height_rows) - 1U;
        const uint64_t first_byte =
            rel_start + (static_cast<uint64_t>(first_row) * cfg.width_bytes);
        const uint64_t last_byte =
            rel_start + (static_cast<uint64_t>(last_row) * cfg.width_bytes) + (cfg.box_x - 1U);
        if ((first_byte / kVmmPageBytes) < (last_byte / kVmmPageBytes)) {
            ++straddling_y_tiles;
        }
    }
    ASSERT_GE(straddling_y_tiles, cfg.min_straddling_y_tiles);

    // Populate source matrix in VMM with deterministic non-zero bytes (plus tail guard if partial).
    std::vector<uint8_t> host_src(static_cast<size_t>(matrix_bytes));
    for (uint32_t row = 0U; row < cfg.height_rows; ++row) {
        const size_t row_off = static_cast<size_t>(row) * cfg.width_bytes;
        for (uint32_t col = 0U; col < cfg.width_bytes; ++col) {
            host_src[row_off + col] = pattern_byte(row, col);
        }
    }
    ASSERT_EQ(cudaMemcpyAsync(device_ptr_cast<void>(matrix_va), host_src.data(), host_src.size(),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);

    if (padded_rows > cfg.height_rows && rel_start + padded_bytes <= arena_mapped_bytes) {
        const uint64_t tail_bytes = padded_bytes - matrix_bytes;
        ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(matrix_va + matrix_bytes), kTailGuardByte,
                                  static_cast<size_t>(tail_bytes), stream),
                  cudaSuccess);
    }

    CUtensorMap tensor_map{};
    const std::array<cuuint64_t, 2> global_dim{cfg.width_bytes, cfg.height_rows};
    const std::array<cuuint64_t, 1> global_strides{cfg.width_bytes};
    const std::array<cuuint32_t, 2> box_dim{cfg.box_x, cfg.box_y};
    const std::array<cuuint32_t, 2> element_strides{1U, 1U};
    const CUresult enc_res = encode_tiled(
        &tensor_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2U, device_ptr_cast<void>(matrix_va),
        global_dim.data(), global_strides.data(), box_dim.data(), element_strides.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, cfg.swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    ASSERT_EQ(enc_res, CUDA_SUCCESS);

    ScopedDeviceBuffer out_buf;
    ASSERT_EQ(out_buf.allocate(static_cast<size_t>(padded_bytes)), cudaSuccess);
    ASSERT_EQ(out_buf.fill_sentinel(kOutSentinel, stream), cudaSuccess);

    const dim3 grid(tiles_x, tiles_y, 1U);
    launch_tma_2d_kernel(cfg, tensor_map, out_buf.ptr(), grid, stream);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint8_t> host_out(static_cast<size_t>(padded_bytes), kHostSentinel);
    ASSERT_EQ(cudaMemcpyAsync(host_out.data(), out_buf.ptr(), host_out.size(),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (uint32_t row = 0U; row < padded_rows; ++row) {
        const size_t row_off = static_cast<size_t>(row) * cfg.width_bytes;
        const bool in_bounds = row < cfg.height_rows;
        for (uint32_t col = 0U; col < cfg.width_bytes; ++col) {
            const uint8_t expected = in_bounds ? host_src[row_off + col] : 0x00U;
            const uint8_t actual = host_out[row_off + col];
            if (actual != expected) {
                FAIL() << "mismatch at row=" << row << " col=" << col
                       << " actual=" << static_cast<unsigned int>(actual)
                       << " expected=" << static_cast<unsigned int>(expected);
            }
        }
    }
}

TEST(Tma2dVmmGateTest, DenseVirtualArena2dTmaStraddlingTwoMiBBoundary) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    CuTensorMapEncodeTiledFn encode_tiled = nullptr;
    ASSERT_TRUE(resolve_cuda_driver_fn("cuTensorMapEncodeTiled", encode_tiled));
    ASSERT_NE(encode_tiled, nullptr);

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = 8ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    // Dense arena layout: 3 x 2 MiB contiguous mapped granules + trailing Zero-Page guard.
    constexpr size_t kDensePages = 3U;
    auto arena_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = kDensePages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    VirtualArena arena = std::move(*arena_out.value);
    ASSERT_EQ(arena.map_range(0U, kDensePages), WARP_OK);

    const std::array<Tma2dCase, 4> cases{{
        {"dense_3840x768_box128x128_swizzle_none", 3840U, 768U, 128U, 128U,
         CU_TENSOR_MAP_SWIZZLE_NONE, 1U},
        {"dense_3840x768_box128x128_swizzle_128b", 3840U, 768U, 128U, 128U,
         CU_TENSOR_MAP_SWIZZLE_128B, 1U},
        {"dense_1920x1280_box64x128_swizzle_64b", 1920U, 1280U, 64U, 128U,
         CU_TENSOR_MAP_SWIZZLE_64B, 1U},
        {"dense_3840x580_box128x128_swizzle_128b_oob_tail", 3840U, 580U, 128U, 128U,
         CU_TENSOR_MAP_SWIZZLE_128B, 1U},
    }};

    for (const Tma2dCase& cfg : cases) {
        ASSERT_NO_FATAL_FAILURE(run_tma_2d_vmm_case(cfg, encode_tiled, arena.base_va(),
                                                    arena.page_va(0U), arena.usable_bytes(),
                                                    stream.get()));
    }
}

TEST(Tma2dVmmGateTest, ScratchArenaOffset2dTmaStraddlingMultipleBoundaries) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    CuTensorMapEncodeTiledFn encode_tiled = nullptr;
    ASSERT_TRUE(resolve_cuda_driver_fn("cuTensorMapEncodeTiled", encode_tiled));
    ASSERT_NE(encode_tiled, nullptr);

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = 8ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    // VA_Scratch layout: 3 x 2 MiB always-resident RW slab + internal guard + encoder VA.
    auto scratch_out =
        ScratchArena::create(reservoir, quiescer,
                             ScratchArenaConfig{.slab_bytes = 3ULL * kVmmPageBytes,
                                                .encoder_region_bytes = kVmmPageBytes});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch = std::move(*scratch_out.value);

    // Offset activation tensor by +256 B inside VA_Scratch (realistic bump allocation).
    auto prefix = scratch.alloc(256ULL, 256ULL);
    ASSERT_TRUE(prefix.ok()) << prefix.error;

    constexpr uint32_t kWidth = 3840U;
    constexpr uint32_t kHeight = 1280U;
    auto matrix_slice =
        scratch.alloc(static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight), 256ULL);
    ASSERT_TRUE(matrix_slice.ok()) << matrix_slice.error;

    const std::array<Tma2dCase, 2> cases{{
        {"scratch_offset256_3840x1280_box128x128_swizzle_none", kWidth, kHeight, 128U, 128U,
         CU_TENSOR_MAP_SWIZZLE_NONE, 2U},
        {"scratch_offset256_3840x1280_box128x128_swizzle_128b", kWidth, kHeight, 128U, 128U,
         CU_TENSOR_MAP_SWIZZLE_128B, 2U},
    }};

    for (const Tma2dCase& cfg : cases) {
        ASSERT_NO_FATAL_FAILURE(run_tma_2d_vmm_case(cfg, encode_tiled, scratch.slab_base_va(),
                                                    matrix_slice.value->va, scratch.slab_bytes(),
                                                    stream.get()));
    }
}

} // namespace
} // namespace warp
