// Isolated sm_120 silicon test for a SINGLE unaligned 128 B 1D TMA (`cp.async.bulk`) instruction
// straddling the boundary between two distinct 2 MiB `cuMemMap` ranges ([page_end - 64,
// page_end + 64)) inside a single `cuMemAddressReserve` VA reservation.
//
// Why this test is isolated from `test_vmm_gpu` (memcheck):
// CUDA 13.1 `compute-sanitizer --tool memcheck` (`--check-bulk-copy=yes`) bounds-checks every
// `cp.async.bulk` instruction against the single 2 MiB `cuMemMap` record containing its start
// address without coalescing adjacent `cuMemMap` ranges (even between two regular RW 2 MiB pages).
// Hardware sm_120 GMMU executes this straddling transfer cleanly, and `compute-sanitizer`
// `--tool initcheck`, `--tool racecheck`, and `--tool synccheck` all pass with 0 errors.
// Production WarpInfer TMA kernels keep 128 B transfers 128 B-aligned (never straddling a 2 MiB
// `cuMemMap` boundary in a single instruction) so they stay 100% memcheck-clean.

#include "vmm_test_helpers.cuh"
#include "warpinfer/vmm.hpp"
#include "warpinfer/vmm_arenas.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedDeviceBuffer;
using vmm_test::ScopedStreamRegistration;

__global__ void tma_single_straddle_128b_kernel(const uint8_t* src, uint8_t* dst) {
    __shared__ alignas(16) uint8_t smem[128];
    __shared__ uint64_t mbar;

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
        asm volatile("{\n\t"
                     ".reg .b64 state;\n\t"
                     "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [%0], %1;\n\t"
                     "}"
                     :
                     : "r"(mbar_smem), "r"(128U)
                     : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];"
                     :
                     : "r"(dst_smem), "l"(src), "r"(128U), "r"(mbar_smem)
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

    if (threadIdx.x < 8U) {
        const auto* smem_vec = reinterpret_cast<const uint4*>(smem);
        auto* dst_vec = reinterpret_cast<uint4*>(dst);
        dst_vec[threadIdx.x] = smem_vec[threadIdx.x];
    }
}

void verify_straddle_boundary(const char* label, VmmDevicePtr page_end_va,
                              ScopedDeviceBuffer& out_buf, cudaStream_t stream) {
    SCOPED_TRACE(label);
    const auto* const src = device_ptr_cast<const uint8_t>(page_end_va - 64ULL);

    ASSERT_EQ(out_buf.fill_sentinel(0xDEU, stream), cudaSuccess);
    tma_single_straddle_128b_kernel<<<1, 32, 0, stream>>>(src, out_buf.ptr());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::array<uint8_t, 128> host{};
    host.fill(0xBBU);
    ASSERT_EQ(
        cudaMemcpyAsync(host.data(), out_buf.ptr(), host.size(), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < 64U; ++i) {
        EXPECT_EQ(host[i], 0xA5U) << "straddle live byte index=" << i;
        EXPECT_EQ(host[64U + i], 0x00U) << "straddle zero-page byte index=" << i;
    }
}

TEST(VmmTmaStraddleTest, Single128BTmaStraddlingTwoMiBBoundaryReadsExactZeroPageOnSilicon) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = 160ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WI_OK);

    ScopedDeviceBuffer out_buf;
    ASSERT_EQ(out_buf.allocate(128U), cudaSuccess);

    // Boundary 1: VA_KV live page 0 -> newly reclaimed Zero-Page slot 1.
    auto kv_out = KvArena::create(reservoir, quiescer,
                                  KvArenaConfig{.va_capacity_bytes = 2ULL * kVmmPageBytes,
                                                .sub_block_bytes = kKvSubBlock64KiB});
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv = std::move(*kv_out.value);

    std::vector<uint32_t> blocks;
    blocks.reserve(33U);
    for (size_t i = 0U; i < 33U; ++i) {
        const auto blk = kv.acquire_block();
        ASSERT_TRUE(blk.ok()) << blk.error;
        blocks.push_back(*blk.value);
    }
    ASSERT_EQ(kv.mapped_pages(), 2U);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(0U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(1U)), 0xBB,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    ASSERT_EQ(kv.release_block(blocks.back()), WI_OK);
    blocks.pop_back();
    const auto reclaimed = kv.reclaim_empty_pages();
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.error;
    ASSERT_EQ(*reclaimed.value, 1U);

    ASSERT_NO_FATAL_FAILURE(verify_straddle_boundary("VA_KV page0 -> newly unmapped Zero-Page",
                                                     kv.virtual_arena().page_va(1U), out_buf,
                                                     stream.get()));

    // Boundary 2: VA_KV live last data page -> trailing 2 MiB guard page.
    const auto blk_p1 = kv.acquire_block();
    ASSERT_TRUE(blk_p1.ok()) << blk_p1.error;
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(1U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    ASSERT_NO_FATAL_FAILURE(verify_straddle_boundary("VA_KV last data page -> trailing guard page",
                                                     kv.guard_page_va(), out_buf, stream.get()));

    // Boundary 3: VA_Scratch slab page 111 -> internal 2 MiB guard page 112.
    auto scratch_out = ScratchArena::create(reservoir, quiescer, ScratchArenaConfig{});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch = std::move(*scratch_out.value);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(scratch.virtual_arena().page_va(111U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    ASSERT_NO_FATAL_FAILURE(verify_straddle_boundary("VA_Scratch slab page 111 -> internal guard",
                                                     scratch.internal_guard_va(), out_buf,
                                                     stream.get()));
}

} // namespace
} // namespace warpinfer
