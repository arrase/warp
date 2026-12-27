#include "vmm_test_helpers.cuh"
#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/nvml.hpp"
#include "warp/prober_core.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace warp {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedDeviceBuffer;
using vmm_test::ScopedStreamRegistration;

class ScopedCudaGraph {
  public:
    ScopedCudaGraph() = default;
    ~ScopedCudaGraph() noexcept {
        if (graph_ != nullptr) {
            (void)cudaGraphDestroy(graph_);
        }
    }

    ScopedCudaGraph(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph& operator=(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph(ScopedCudaGraph&&) = delete;
    ScopedCudaGraph& operator=(ScopedCudaGraph&&) = delete;

    [[nodiscard]] cudaGraph_t* out_ptr() noexcept { return &graph_; }
    [[nodiscard]] cudaGraph_t get() const noexcept { return graph_; }

  private:
    cudaGraph_t graph_ = nullptr;
};

class ScopedCudaGraphExec {
  public:
    ScopedCudaGraphExec() = default;
    ~ScopedCudaGraphExec() noexcept {
        if (exec_ != nullptr) {
            (void)cudaGraphExecDestroy(exec_);
        }
    }

    ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec(ScopedCudaGraphExec&&) = delete;
    ScopedCudaGraphExec& operator=(ScopedCudaGraphExec&&) = delete;

    [[nodiscard]] cudaGraphExec_t* out_ptr() noexcept { return &exec_; }
    [[nodiscard]] cudaGraphExec_t get() const noexcept { return exec_; }

  private:
    cudaGraphExec_t exec_ = nullptr;
};

struct GraphRunReport {
    uint32_t block0_id;
    uint32_t guard_block_id;
    uint32_t kv_before_first;
    uint32_t kv_after_first;
    uint32_t kv_before_last;
    uint32_t kv_after_last;
    uint32_t guard_or;
    uint32_t scratch_before_first;
    uint32_t scratch_after_first;
    uint32_t scratch_before_last;
};

__device__ __forceinline__ uint32_t add_one_each_byte(uint32_t word) {
    const uint32_t b0 = ((word & 0x000000FFU) + 1U) & 0xFFU;
    const uint32_t b1 = (((word >> 8U) & 0xFFU) + 1U) & 0xFFU;
    const uint32_t b2 = (((word >> 16U) & 0xFFU) + 1U) & 0xFFU;
    const uint32_t b3 = (((word >> 24U) & 0xFFU) + 1U) & 0xFFU;
    return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
}

__global__ void verify_zero_page_full_range_kernel(const uint32_t* zero_page_words,
                                                   size_t word_count, uint32_t* out_block_or,
                                                   uint64_t* out_block_sum) {
    __shared__ uint32_t smem_or[256];
    __shared__ uint64_t smem_sum[256];

    const size_t tid = threadIdx.x;
    const size_t global_tid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t total_threads = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint32_t local_or = 0U;
    uint64_t local_sum = 0ULL;
    for (size_t i = global_tid; i < word_count; i += total_threads) {
        const uint32_t word = zero_page_words[i];
        local_or |= word;
        local_sum += word;
    }

    smem_or[tid] = local_or;
    smem_sum[tid] = local_sum;
    __syncthreads();

    for (size_t stride = 128U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            smem_or[tid] |= smem_or[tid + stride];
            smem_sum[tid] += smem_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0U) {
        out_block_or[blockIdx.x] = smem_or[0];
        out_block_sum[blockIdx.x] = smem_sum[0];
    }
}

__global__ void vectorized_overread_128b_kernel(const uint8_t* src, uint8_t* dst) {
    if (threadIdx.x < 8U) {
        const auto* src_vec = reinterpret_cast<const uint4*>(src);
        auto* dst_vec = reinterpret_cast<uint4*>(dst);
        dst_vec[threadIdx.x] = src_vec[threadIdx.x];
    }
}

// NOTE (CUDA 13.1 compute-sanitizer --tool memcheck):
// memcheck (--check-bulk-copy=yes) bounds-checks each individual `cp.async.bulk` instruction
// against the single 2 MiB `cuMemMap` allocation containing its start address and does not
// coalesce adjacent `cuMemMap` ranges inside the same `cuMemAddressReserve` (even between two
// regular RW 2 MiB pages). Because all Warp arenas/tensors/KV sub-blocks/scratch slices are
// >= 256 B aligned (dividing 2 MiB), production 128 B TMA tiles never straddle a 2 MiB boundary
// in a single instruction — speculative TMA prefetch crosses page_end as an aligned 128 B tile
// starting at page_end (or split 64 B + 64 B transfers).
// This kernel tests both aligned 128 B + 128 B TMA tiles ([page_end - 128, page_end) and
// [page_end, page_end + 128)) and split 64 B + 64 B TMA transfers ([page_end - 64, page_end) and
// [page_end, page_end + 64)) under all 4 compute-sanitizer tools (memcheck --padding 65536,
// initcheck, racecheck, synccheck). A single unaligned 128 B `cp.async.bulk` straddling
// [page_end - 64, page_end + 64) is verified separately on sm_120 silicon + initcheck/racecheck/
// synccheck in tests/gpu/test_vmm_tma_straddle.cu.
template <uint32_t HalfBytes>
__global__ void tma_boundary_pair_kernel(const uint8_t* page_end, uint8_t* dst) {
    static_assert(HalfBytes == 64U || HalfBytes == 128U);
    constexpr uint32_t kTotalBytes = HalfBytes * 2U;
    __shared__ alignas(16) uint8_t smem[kTotalBytes];
    __shared__ uint64_t mbar;

    const auto mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    const auto dst_lo_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const auto dst_hi_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem + HalfBytes));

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
                     : "r"(mbar_smem), "r"(kTotalBytes)
                     : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];"
                     :
                     : "r"(dst_lo_smem), "l"(page_end - HalfBytes), "r"(HalfBytes), "r"(mbar_smem)
                     : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];"
                     :
                     : "r"(dst_hi_smem), "l"(page_end), "r"(HalfBytes), "r"(mbar_smem)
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

    if (threadIdx.x < (kTotalBytes / 16U)) {
        const auto* smem_vec = reinterpret_cast<const uint4*>(smem);
        auto* dst_vec = reinterpret_cast<uint4*>(dst);
        dst_vec[threadIdx.x] = smem_vec[threadIdx.x];
    }
}

__global__ void write_boundary_extremes_kernel(uint8_t* base, size_t page_bytes,
                                               size_t total_bytes) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        base[0] = 0x5AU;
        for (size_t i = 0U; i < 8U; ++i) {
            base[page_bytes - 8U + i] = static_cast<uint8_t>(0x70U + i);
            base[page_bytes + i] = static_cast<uint8_t>(0x80U + i);
        }
        base[total_bytes - 1U] = 0xA5U;
    }
}

__global__ void read_boundary_extremes_kernel(const uint8_t* base, size_t page_bytes,
                                              size_t total_bytes, uint8_t* out18) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        out18[0] = base[0];
        for (size_t i = 0U; i < 16U; ++i) {
            out18[1U + i] = base[page_bytes - 8U + i];
        }
        out18[17] = base[total_bytes - 1U];
    }
}

__global__ void graph_vmm_rw_kernel(const uint32_t* block_table, uint8_t* kv_base,
                                    uint32_t sub_block_bytes, uint8_t* scratch_page0,
                                    size_t page_bytes, GraphRunReport* report) {
    const uint32_t block0_id = block_table[0];
    const uint32_t guard_id = block_table[1];

    uint8_t* const kv_page = kv_base + (static_cast<uint64_t>(block0_id) * sub_block_bytes);
    auto* const kv_words = reinterpret_cast<uint32_t*>(kv_page);
    const size_t word_count = page_bytes / sizeof(uint32_t);

    const size_t global_tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_threads = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t i = global_tid; i < word_count; i += total_threads) {
        const uint32_t before = kv_words[i];
        const uint32_t after = add_one_each_byte(before);
        kv_words[i] = after;

        if (i == 0U) {
            report->kv_before_first = before & 0xFFU;
            report->kv_after_first = after & 0xFFU;
        }
        if (i + 1U == word_count) {
            report->kv_before_last = (before >> 24U) & 0xFFU;
            report->kv_after_last = (after >> 24U) & 0xFFU;
        }
    }

    if (global_tid == 0U) {
        report->block0_id = block0_id;
        report->guard_block_id = guard_id;

        const uint8_t* const guard_ptr =
            kv_base + (static_cast<uint64_t>(guard_id) * sub_block_bytes);
        uint32_t guard_or = 0U;
        for (size_t i = 0U; i < 64U; ++i) {
            guard_or |= guard_ptr[i];
        }
        report->guard_or = guard_or;

        const uint8_t scratch_first = scratch_page0[0];
        const uint8_t scratch_last = scratch_page0[page_bytes - 1U];
        const uint8_t scratch_next = static_cast<uint8_t>(scratch_first + 1U);
        scratch_page0[0] = scratch_next;

        report->scratch_before_first = scratch_first;
        report->scratch_after_first = scratch_next;
        report->scratch_before_last = scratch_last;
    }
}

void verify_overread_boundary(const char* label, VmmDevicePtr page_end_va,
                              ScopedDeviceBuffer& out_buf, cudaStream_t stream) {
    SCOPED_TRACE(label);
    const auto* const vec_src = device_ptr_cast<const uint8_t>(page_end_va - 64ULL);
    const auto* const page_end_ptr = device_ptr_cast<const uint8_t>(page_end_va);

    ASSERT_EQ(out_buf.fill_sentinel(0xDEU, stream), cudaSuccess);
    vectorized_overread_128b_kernel<<<1, 32, 0, stream>>>(vec_src, out_buf.ptr());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::array<uint8_t, 128> vec_host{};
    vec_host.fill(0xBBU);
    ASSERT_EQ(cudaMemcpyAsync(vec_host.data(), out_buf.ptr(), vec_host.size(),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < 64U; ++i) {
        EXPECT_EQ(vec_host[i], 0xA5U) << "vectorized live byte index=" << i;
        EXPECT_EQ(vec_host[64U + i], 0x00U) << "vectorized zero-page byte index=" << i;
    }

    // 128 B-aligned 1D TMA tiles: [page_end - 128, page_end) live + [page_end, page_end + 128)
    // speculative Zero-Page prefetch under one mbarrier.
    ASSERT_EQ(out_buf.fill_sentinel(0xDEU, stream), cudaSuccess);
    tma_boundary_pair_kernel<128U><<<1, 32, 0, stream>>>(page_end_ptr, out_buf.ptr());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::array<uint8_t, 256> tma256_host{};
    tma256_host.fill(0xBBU);
    ASSERT_EQ(cudaMemcpyAsync(tma256_host.data(), out_buf.ptr(), tma256_host.size(),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < 128U; ++i) {
        EXPECT_EQ(tma256_host[i], 0xA5U) << "TMA 128B live byte index=" << i;
        EXPECT_EQ(tma256_host[128U + i], 0x00U) << "TMA 128B zero-page byte index=" << i;
    }

    // Split 64 B + 64 B 1D TMA pair across [page_end - 64, page_end) + [page_end, page_end + 64).
    ASSERT_EQ(out_buf.fill_sentinel(0xDEU, stream), cudaSuccess);
    tma_boundary_pair_kernel<64U><<<1, 32, 0, stream>>>(page_end_ptr, out_buf.ptr());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::array<uint8_t, 128> tma128_host{};
    tma128_host.fill(0xBBU);
    ASSERT_EQ(cudaMemcpyAsync(tma128_host.data(), out_buf.ptr(), tma128_host.size(),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < 64U; ++i) {
        EXPECT_EQ(tma128_host[i], 0xA5U) << "TMA 64B pair live byte index=" << i;
        EXPECT_EQ(tma128_host[64U + i], 0x00U) << "TMA 64B pair zero-page byte index=" << i;
    }
}

void verify_two_page_boundary_extremes(const char* label, VmmDevicePtr base_va,
                                       cudaStream_t stream) {
    SCOPED_TRACE(label);
    constexpr size_t kTotalBytes = 2U * static_cast<size_t>(kVmmPageBytes);
    constexpr size_t kSampleBytes = 18U;

    ScopedDeviceBuffer sample_buf;
    ASSERT_EQ(sample_buf.allocate(kSampleBytes), cudaSuccess);
    ASSERT_EQ(sample_buf.fill_sentinel(0xCCU, stream), cudaSuccess);

    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(base_va), 0x3C, kTotalBytes, stream),
              cudaSuccess);

    write_boundary_extremes_kernel<<<1, 1, 0, stream>>>(
        device_ptr_cast<uint8_t>(base_va), static_cast<size_t>(kVmmPageBytes), kTotalBytes);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    read_boundary_extremes_kernel<<<1, 1, 0, stream>>>(device_ptr_cast<const uint8_t>(base_va),
                                                       static_cast<size_t>(kVmmPageBytes),
                                                       kTotalBytes, sample_buf.ptr());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::array<uint8_t, kSampleBytes> host{};
    host.fill(0xEEU);
    ASSERT_EQ(
        cudaMemcpyAsync(host.data(), sample_buf.ptr(), host.size(), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    EXPECT_EQ(host[0], 0x5AU);
    for (size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(host[1U + i], static_cast<uint8_t>(0x70U + i));
        EXPECT_EQ(host[9U + i], static_cast<uint8_t>(0x80U + i));
    }
    EXPECT_EQ(host[17], 0xA5U);
}

TEST(VmmGpuTest, GranularityCapabilitiesAndAccessFlags) {
    const auto info_out = query_cuda_vmm_device_info(0);
    ASSERT_TRUE(info_out.ok()) << info_out.error;
    EXPECT_EQ(info_out.value->device_index, 0);
    EXPECT_TRUE(info_out.value->vmm_supported);

    const uint64_t gran = static_cast<uint64_t>(info_out.value->min_granularity_bytes);
    ASSERT_GT(gran, 0ULL);
    ASSERT_LE(gran, kVmmPageBytes);
    ASSERT_EQ(kVmmPageBytes % gran, 0ULL);

    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;
    ASSERT_TRUE(ops.valid());

    const auto check_round = [](uint64_t req, uint64_t align, uint64_t expected) {
        const auto rounded = round_up_vmm_size(req, align);
        ASSERT_TRUE(rounded.ok()) << rounded.error;
        EXPECT_EQ(*rounded.value, expected);
    };

    ASSERT_NO_FATAL_FAILURE(check_round(1ULL, gran, gran));
    if (gran > 1ULL) {
        ASSERT_NO_FATAL_FAILURE(check_round(gran - 1ULL, gran, gran));
    }
    ASSERT_NO_FATAL_FAILURE(check_round(gran, gran, gran));
    ASSERT_NO_FATAL_FAILURE(check_round(gran + 1ULL, gran, 2ULL * gran));
    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes - 1ULL, gran, kVmmPageBytes));
    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes, gran, kVmmPageBytes));
    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes + 1ULL, gran, kVmmPageBytes + gran));

    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes - 1ULL, kVmmPageBytes, kVmmPageBytes));
    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes, kVmmPageBytes, kVmmPageBytes));
    ASSERT_NO_FATAL_FAILURE(check_round(kVmmPageBytes + 1ULL, kVmmPageBytes, 2ULL * kVmmPageBytes));

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 8ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);
    EXPECT_EQ(reservoir->min_granularity_bytes(), info_out.value->min_granularity_bytes);
    EXPECT_NE(reservoir->zero_page_handle(), 0ULL);
    EXPECT_EQ(reservoir->zero_page_bytes(), kVmmPageBytes);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    VirtualArenaConfig arena_cfg{};
    arena_cfg.virtual_bytes = 3ULL * kVmmPageBytes;
    arena_cfg.trailing_guard_pages = 1U;
    arena_cfg.internal_guard_pages = {1U};
    auto arena_out = VirtualArena::create(*reservoir, quiescer, arena_cfg);
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    VirtualArena arena = std::move(*arena_out.value);
    EXPECT_EQ(arena.base_va() % kVmmPageBytes, 0ULL);
    EXPECT_EQ(arena.total_pages(), 4U);
    EXPECT_TRUE(arena.is_guard_page(1U));
    EXPECT_TRUE(arena.is_guard_page(3U));

    const auto expect_access = [&](size_t page_idx, VmmAccessProt expected) {
        VmmAccessProt actual = VmmAccessProt::None;
        ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index, arena.page_va(page_idx), &actual),
                  WARP_OK);
        EXPECT_EQ(actual, expected) << "page_idx=" << page_idx;
    };

    for (size_t i = 0U; i < arena.total_pages(); ++i) {
        ASSERT_NO_FATAL_FAILURE(expect_access(i, VmmAccessProt::Read));
    }

    ASSERT_EQ(arena.map_page(0U), WARP_OK);
    ASSERT_NO_FATAL_FAILURE(expect_access(0U, VmmAccessProt::ReadWrite));
    ASSERT_NO_FATAL_FAILURE(expect_access(1U, VmmAccessProt::Read));
    ASSERT_NO_FATAL_FAILURE(expect_access(2U, VmmAccessProt::Read));
    ASSERT_NO_FATAL_FAILURE(expect_access(3U, VmmAccessProt::Read));

    ASSERT_EQ(arena.map_page(2U), WARP_OK);
    ASSERT_NO_FATAL_FAILURE(expect_access(0U, VmmAccessProt::ReadWrite));
    ASSERT_NO_FATAL_FAILURE(expect_access(1U, VmmAccessProt::Read));
    ASSERT_NO_FATAL_FAILURE(expect_access(2U, VmmAccessProt::ReadWrite));
    ASSERT_NO_FATAL_FAILURE(expect_access(3U, VmmAccessProt::Read));

    ASSERT_EQ(arena.unmap_page(0U), WARP_OK);
    ASSERT_NO_FATAL_FAILURE(expect_access(0U, VmmAccessProt::Read));
    ASSERT_NO_FATAL_FAILURE(expect_access(1U, VmmAccessProt::Read));
    ASSERT_NO_FATAL_FAILURE(expect_access(2U, VmmAccessProt::ReadWrite));
    ASSERT_NO_FATAL_FAILURE(expect_access(3U, VmmAccessProt::Read));
}

TEST(VmmGpuTest, ZeroPageFullRangeAndOverReadVectorizedAndTma) {
    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 128ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    KvArenaConfig kv_cfg{};
    kv_cfg.va_capacity_bytes = 2ULL * kVmmPageBytes;
    kv_cfg.sub_block_bytes = kKvSubBlock64KiB;
    auto kv_out = KvArena::create(*reservoir, quiescer, kv_cfg);
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv = std::move(*kv_out.value);

    // Full 2 MiB Zero-Page read check (524,288 uint32_t words) into 0xFF sentinel-prefilled sinks.
    {
        constexpr unsigned int kGrid = 256U;
        constexpr unsigned int kBlock = 256U;
        constexpr size_t kZeroPageWords = static_cast<size_t>(kVmmPageBytes) / sizeof(uint32_t);
        static_assert(kZeroPageWords == 524288U);

        ScopedDeviceBuffer block_or_dev;
        ScopedDeviceBuffer block_sum_dev;
        ASSERT_EQ(block_or_dev.allocate(kGrid * sizeof(uint32_t)), cudaSuccess);
        ASSERT_EQ(block_sum_dev.allocate(kGrid * sizeof(uint64_t)), cudaSuccess);
        ASSERT_EQ(block_or_dev.fill_sentinel(0xFFU, stream.get()), cudaSuccess);
        ASSERT_EQ(block_sum_dev.fill_sentinel(0xFFU, stream.get()), cudaSuccess);

        verify_zero_page_full_range_kernel<<<kGrid, kBlock, 0, stream.get()>>>(
            device_ptr_cast<const uint32_t>(kv.guard_page_va()), kZeroPageWords,
            reinterpret_cast<uint32_t*>(block_or_dev.ptr()),
            reinterpret_cast<uint64_t*>(block_sum_dev.ptr()));
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        std::vector<uint32_t> block_or_host(kGrid, 0xFFFFFFFFU);
        std::vector<uint64_t> block_sum_host(kGrid, 0xFFFFFFFFFFFFFFFFULL);
        ASSERT_EQ(cudaMemcpyAsync(block_or_host.data(), block_or_dev.ptr(),
                                  kGrid * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(block_sum_host.data(), block_sum_dev.ptr(),
                                  kGrid * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        for (size_t b = 0U; b < kGrid; ++b) {
            EXPECT_EQ(block_or_host[b], 0U) << "block=" << b;
            EXPECT_EQ(block_sum_host[b], 0ULL) << "block=" << b;
        }
    }

    ScopedDeviceBuffer overread_out;
    ASSERT_EQ(overread_out.allocate(256U), cudaSuccess);

    // Boundary 1: Live RW page 0 -> newly unmapped Zero-Page slot 1 in VA_KV.
    std::vector<uint32_t> kv_blocks;
    kv_blocks.reserve(33U);
    for (size_t i = 0U; i < 33U; ++i) {
        const auto blk = kv.acquire_block();
        ASSERT_TRUE(blk.ok()) << blk.error;
        kv_blocks.push_back(*blk.value);
    }
    ASSERT_EQ(kv.mapped_pages(), 2U);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(0U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(1U)), 0xBB,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    ASSERT_EQ(kv.release_block(kv_blocks.back()), WARP_OK);
    kv_blocks.pop_back();
    const auto reclaimed = kv.reclaim_empty_pages();
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.error;
    ASSERT_EQ(*reclaimed.value, 1U);
    ASSERT_EQ(kv.mapped_pages(), 1U);
    ASSERT_FALSE(kv.virtual_arena().is_page_mapped(1U));

    VmmAccessProt slot1_prot = VmmAccessProt::None;
    ASSERT_EQ(
        ops.mem_get_access(ops.ctx, ops.device_index, kv.virtual_arena().page_va(1U), &slot1_prot),
        WARP_OK);
    EXPECT_EQ(slot1_prot, VmmAccessProt::Read);

    ASSERT_NO_FATAL_FAILURE(verify_overread_boundary("VA_KV page0 -> newly unmapped Zero-Page",
                                                     kv.virtual_arena().page_va(1U), overread_out,
                                                     stream.get()));

    // Boundary 2: Live RW last data page -> VA_KV trailing 2 MiB guard page.
    const auto blk_page1 = kv.acquire_block();
    ASSERT_TRUE(blk_page1.ok()) << blk_page1.error;
    ASSERT_EQ(kv.mapped_pages(), 2U);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(1U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    VmmAccessProt kv_guard_prot = VmmAccessProt::None;
    ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index, kv.guard_page_va(), &kv_guard_prot),
              WARP_OK);
    EXPECT_EQ(kv_guard_prot, VmmAccessProt::Read);

    ASSERT_NO_FATAL_FAILURE(verify_overread_boundary("VA_KV last data page -> trailing guard page",
                                                     kv.guard_page_va(), overread_out,
                                                     stream.get()));

    // Boundary 3: Live RW last slab page of VA_Scratch (page 111) -> internal guard (page 112).
    auto scratch_out = ScratchArena::create(*reservoir, quiescer, ScratchArenaConfig{});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch = std::move(*scratch_out.value);
    ASSERT_EQ(scratch.slab_pages(), 112U);
    ASSERT_EQ(scratch.internal_guard_va(), scratch.virtual_arena().page_va(112U));

    VmmAccessProt slab111_prot = VmmAccessProt::None;
    VmmAccessProt internal_guard_prot = VmmAccessProt::None;
    ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index, scratch.virtual_arena().page_va(111U),
                                 &slab111_prot),
              WARP_OK);
    ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index, scratch.internal_guard_va(),
                                 &internal_guard_prot),
              WARP_OK);
    EXPECT_EQ(slab111_prot, VmmAccessProt::ReadWrite);
    EXPECT_EQ(internal_guard_prot, VmmAccessProt::Read);

    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(scratch.virtual_arena().page_va(111U)), 0xA5,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    ASSERT_NO_FATAL_FAILURE(
        verify_overread_boundary("VA_Scratch slab page 111 -> internal guard page 112",
                                 scratch.internal_guard_va(), overread_out, stream.get()));
}

TEST(VmmGpuTest, VirtualAddressStabilityBoundariesAndCudaGraphWithoutRecapture) {
    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 16ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    KvArenaConfig kv_cfg{};
    kv_cfg.va_capacity_bytes = 4ULL * kMiB;
    kv_cfg.sub_block_bytes = kKvSubBlock64KiB;
    auto kv_out = KvArena::create(*reservoir, quiescer, kv_cfg);
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv = std::move(*kv_out.value);

    ScratchArenaConfig scratch_cfg{};
    scratch_cfg.slab_bytes = 4ULL * kMiB;
    scratch_cfg.encoder_region_bytes = 4ULL * kMiB;
    auto scratch_out = ScratchArena::create(*reservoir, quiescer, scratch_cfg);
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch = std::move(*scratch_out.value);

    const VmmDevicePtr kv_base = kv.base_va();
    const VmmDevicePtr scratch_base = scratch.slab_base_va();
    ASSERT_EQ(kv_base % kVmmPageBytes, 0ULL);
    ASSERT_EQ(scratch_base % kVmmPageBytes, 0ULL);
    ASSERT_EQ(kv.guard_page_va(),
              kv_base + (static_cast<uint64_t>(kv.guard_block_id()) * kv.sub_block_bytes()));
    ASSERT_EQ(scratch.encoder_base_va(),
              scratch.virtual_arena().page_va(scratch.slab_pages() + 1U));

    // Map 2 contiguous 2 MiB pages in VA_KV and verify exact boundary extremes.
    std::vector<uint32_t> blocks;
    blocks.reserve(33U);
    for (size_t i = 0U; i < 33U; ++i) {
        const auto blk = kv.acquire_block();
        ASSERT_TRUE(blk.ok()) << blk.error;
        blocks.push_back(*blk.value);
    }
    ASSERT_EQ(kv.mapped_pages(), 2U);
    ASSERT_EQ(kv.base_va(), kv_base);

    ASSERT_NO_FATAL_FAILURE(
        verify_two_page_boundary_extremes("VA_KV 4 MiB", kv_base, stream.get()));
    ASSERT_NO_FATAL_FAILURE(
        verify_two_page_boundary_extremes("VA_Scratch 4 MiB slab", scratch_base, stream.get()));

    // Seed distinct handles: handle_A (0x11), handle_B (0x22), scratch_A (0x33), scratch_B (0x44).
    const VmmPhysHandle handle_a = kv.virtual_arena().page_handle(0U);
    const VmmPhysHandle handle_b = kv.virtual_arena().page_handle(1U);
    const VmmPhysHandle scratch_a = scratch.virtual_arena().page_handle(0U);
    ASSERT_NE(handle_a, 0ULL);
    ASSERT_NE(handle_b, 0ULL);
    ASSERT_NE(scratch_a, 0ULL);
    ASSERT_NE(handle_b, handle_a);

    // Stage scratch_B in EncoderRegion page 0 before Run #1 so LIFO stays ordered cleanly.
    const size_t encoder_page0_idx = scratch.slab_pages() + 1U;
    ASSERT_EQ(scratch.map_encoder_range(0U, 1U), WARP_OK);
    const VmmPhysHandle scratch_b = scratch.virtual_arena().page_handle(encoder_page0_idx);
    ASSERT_NE(scratch_b, 0ULL);
    ASSERT_NE(scratch_b, scratch_a);
    ASSERT_NE(scratch_b, handle_a);
    ASSERT_NE(scratch_b, handle_b);

    // Place the fixed-VA block table in slab page 1 (disjoint from slab page 0).
    scratch.reset_all();
    const auto slab_page0_slice = scratch.alloc(kVmmPageBytes, 256ULL);
    ASSERT_TRUE(slab_page0_slice.ok()) << slab_page0_slice.error;
    const auto bt_slice = scratch.alloc(2U * sizeof(uint32_t), 256ULL);
    ASSERT_TRUE(bt_slice.ok()) << bt_slice.error;
    ASSERT_EQ(bt_slice.value->va, scratch_base + kVmmPageBytes);

    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(0U)), 0x11,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(kv.virtual_arena().page_va(1U)), 0x22,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(scratch.slab_base_va()), 0x33,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(scratch.encoder_base_va()), 0x44,
                              static_cast<size_t>(kVmmPageBytes), stream.get()),
              cudaSuccess);

    const std::array<uint32_t, 2> host_block_table = {blocks[0], kv.guard_block_id()};
    ASSERT_EQ(kv.upload_block_table_async(bt_slice.value->va, host_block_table.size(),
                                          host_block_table, stream.handle()),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    // Unmap VA_KV page 1 -> handle_B (0x22) moves to TOP of PhysicalPageReservoir LIFO.
    ASSERT_EQ(kv.release_block(blocks.back()), WARP_OK);
    blocks.pop_back();
    const auto reclaimed = kv.reclaim_empty_pages();
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.error;
    ASSERT_EQ(*reclaimed.value, 1U);
    ASSERT_EQ(kv.base_va(), kv_base);

    ScopedDeviceBuffer report_dev;
    ASSERT_EQ(report_dev.allocate(sizeof(GraphRunReport)), cudaSuccess);

    // Capture CUDA Graph using fixed VAs (thread-local capture mode).
    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    graph_vmm_rw_kernel<<<256, 256, 0, stream.get()>>>(
        device_ptr_cast<const uint32_t>(bt_slice.value->va), device_ptr_cast<uint8_t>(kv_base),
        kv.sub_block_bytes(), device_ptr_cast<uint8_t>(scratch_base),
        static_cast<size_t>(kVmmPageBytes), reinterpret_cast<GraphRunReport*>(report_dev.ptr()));
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), graph.out_ptr()), cudaSuccess);

    ScopedCudaGraphExec graph_exec;
    ASSERT_EQ(cudaGraphInstantiate(graph_exec.out_ptr(), graph.get(), 0ULL), cudaSuccess);

    // Graph launch #1 over handle_A (0x11 -> 0x12) and scratch_A (0x33 -> 0x34).
    ASSERT_EQ(report_dev.fill_sentinel(0xDDU, stream.get()), cudaSuccess);
    {
        const auto exec_guard = quiescer.acquire_execution_guard();
        ASSERT_TRUE(exec_guard.owns_lock());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.get(), stream.get()), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    GraphRunReport report1{};
    std::memset(&report1, 0xFF, sizeof(report1));
    ASSERT_EQ(cudaMemcpyAsync(&report1, report_dev.ptr(), sizeof(GraphRunReport),
                              cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    EXPECT_EQ(report1.block0_id, blocks[0]);
    EXPECT_EQ(report1.guard_block_id, kv.guard_block_id());
    EXPECT_EQ(report1.kv_before_first, 0x11U);
    EXPECT_EQ(report1.kv_after_first, 0x12U);
    EXPECT_EQ(report1.kv_before_last, 0x11U);
    EXPECT_EQ(report1.kv_after_last, 0x12U);
    EXPECT_EQ(report1.guard_or, 0x00U);
    EXPECT_EQ(report1.scratch_before_first, 0x33U);
    EXPECT_EQ(report1.scratch_after_first, 0x34U);
    EXPECT_EQ(report1.scratch_before_last, 0x33U);

    // Remap VA_KV page 0: pops handle_B (0x22) BEFORE releasing handle_A (0x12).
    ASSERT_EQ(kv.replace_mapped_page(0U), WARP_OK);
    EXPECT_EQ(kv.base_va(), kv_base);
    EXPECT_EQ(kv.virtual_arena().page_handle(0U), handle_b);

    // Unmap EncoderRegion page 0 (pushes scratch_B onto LIFO) and swap VA_Scratch slab page 0.
    ASSERT_EQ(scratch.unmap_encoder_range(0U, 1U), WARP_OK);
    ASSERT_EQ(scratch.replace_slab_page(0U), WARP_OK);
    EXPECT_EQ(scratch.slab_base_va(), scratch_base);
    EXPECT_EQ(scratch.virtual_arena().page_handle(0U), scratch_b);

    // Graph launch #2 WITHOUT recapture over handle_B (0x22 -> 0x23) and scratch_B (0x44 -> 0x45).
    ASSERT_EQ(report_dev.fill_sentinel(0xEEU, stream.get()), cudaSuccess);
    {
        const auto exec_guard = quiescer.acquire_execution_guard();
        ASSERT_TRUE(exec_guard.owns_lock());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.get(), stream.get()), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    GraphRunReport report2{};
    std::memset(&report2, 0xFF, sizeof(report2));
    ASSERT_EQ(cudaMemcpyAsync(&report2, report_dev.ptr(), sizeof(GraphRunReport),
                              cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    EXPECT_EQ(report2.block0_id, blocks[0]);
    EXPECT_EQ(report2.guard_block_id, kv.guard_block_id());
    EXPECT_EQ(report2.kv_before_first, 0x22U);
    EXPECT_EQ(report2.kv_after_first, 0x23U);
    EXPECT_EQ(report2.kv_before_last, 0x22U);
    EXPECT_EQ(report2.kv_after_last, 0x23U);
    EXPECT_EQ(report2.guard_or, 0x00U);
    EXPECT_EQ(report2.scratch_before_first, 0x44U);
    EXPECT_EQ(report2.scratch_after_first, 0x45U);
    EXPECT_EQ(report2.scratch_before_last, 0x44U);

    // Pop scratch_A back into EncoderRegion page 0 and confirm it was untouched by Run #2.
    ASSERT_EQ(scratch.map_encoder_range(0U, 1U), WARP_OK);
    ASSERT_EQ(scratch.virtual_arena().page_handle(encoder_page0_idx), scratch_a);
    uint8_t scratch_a_first = 0xFFU;
    uint8_t scratch_a_last = 0xFFU;
    ASSERT_EQ(cudaMemcpyAsync(&scratch_a_first,
                              device_ptr_cast<const void>(scratch.encoder_base_va()), 1U,
                              cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(
                  &scratch_a_last,
                  device_ptr_cast<const void>(scratch.encoder_base_va() + kVmmPageBytes - 1ULL), 1U,
                  cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    EXPECT_EQ(scratch_a_first, 0x34U);
    EXPECT_EQ(scratch_a_last, 0x33U);

    // Re-map VA_KV page 1 (page 0 is full with 32 blocks -> pops handle_A from top of LIFO).
    const auto remap_blk = kv.acquire_block();
    ASSERT_TRUE(remap_blk.ok()) << remap_blk.error;
    ASSERT_EQ(kv.base_va(), kv_base);
    ASSERT_EQ(kv.virtual_arena().page_handle(1U), handle_a);

    std::vector<uint8_t> handle_a_host(static_cast<size_t>(kVmmPageBytes), 0xFFU);
    ASSERT_EQ(cudaMemcpyAsync(handle_a_host.data(),
                              device_ptr_cast<const void>(kv.virtual_arena().page_va(1U)),
                              handle_a_host.size(), cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    const bool all_a_preserved = std::all_of(handle_a_host.begin(), handle_a_host.end(),
                                             [](uint8_t b) { return b == 0x12U; });
    EXPECT_TRUE(all_a_preserved) << "stale TLB write corrupted handle_A";
}

TEST(VmmGpuTest, ZeroLeakCyclesAndTenThousandKvRandomCycles) {
    warp_prober_options_t probe_opts{};
    probe_opts.struct_size = static_cast<uint32_t>(sizeof(warp_prober_options_t));
    probe_opts.device_index = 0;
    probe_opts.desktop_reserve_bytes = 0ULL;
    probe_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;

    warp_prober_result_t probe_res{};
    probe_res.struct_size = static_cast<uint32_t>(sizeof(warp_prober_result_t));
    ASSERT_EQ(warp_prober_run(&probe_opts, &probe_res), WARP_OK);

    TierBudgetInput budget_in{};
    budget_in.vram_total_bytes = probe_res.vram_total_bytes;
    budget_in.vram_free_bytes = probe_res.vram_free_bytes;
    budget_in.desktop_reserve_bytes = probe_res.desktop_reserve_bytes;
    budget_in.sm_count = probe_res.sm_count;
    const TierBudgetOutcome budget_out = compute_tier_budget(budget_in);
    ASSERT_TRUE(budget_out.ok());
    const TierBudget& budget = *budget_out.budget;

    const CudaGraphsPoolBudget graphs_budget = CudaGraphsPoolBudget::from_tier_budget(budget);
    EXPECT_EQ(graphs_budget.capacity_bytes(), budget.cuda_graphs_pool_bytes);

    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    const PhysicalPageReservoirConfig res_cfg =
        make_cuda_reservoir_config(budget, probe_res.desktop_reserve_bytes, stream.handle());
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);
    ASSERT_GE(reservoir->max_pages(), 136ULL);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    const NvmlSession& nvml = NvmlSession::shared();
    NvmlDevice* const nvml_dev =
        nvml.available() ? nvml.device_by_pci_bus_id(probe_res.pci_bus_id) : nullptr;

    // Warmup cycle to settle one-time driver GMMU page-table allocations before baseline snapshot.
    {
        VirtualArenaConfig warm_va_cfg{};
        warm_va_cfg.virtual_bytes = 4ULL * kVmmPageBytes;
        warm_va_cfg.trailing_guard_pages = 1U;
        auto warm_va = VirtualArena::create(*reservoir, quiescer, warm_va_cfg);
        ASSERT_TRUE(warm_va.ok()) << warm_va.error;
        ASSERT_EQ(warm_va.value->map_range(0U, 4U), WARP_OK);
        ASSERT_EQ(warm_va.value->unmap_range(0U, 4U), WARP_OK);
    }
    {
        auto warm_scratch = ScratchArena::create(*reservoir, quiescer, ScratchArenaConfig{});
        ASSERT_TRUE(warm_scratch.ok()) << warm_scratch.error;
        ASSERT_EQ(warm_scratch.value->map_encoder_range(0U, 8U), WARP_OK);
        ASSERT_EQ(warm_scratch.value->unmap_encoder_range(0U, 8U), WARP_OK);
    }
    ASSERT_EQ(reservoir->trim_free_pool(0U), WARP_OK);
    ASSERT_EQ(reservoir->in_use_pages(), 0U);
    ASSERT_EQ(reservoir->free_pool_pages(), 0U);
    ASSERT_EQ(reservoir->created_pages(), 0U);

    const std::optional<double> vram_before =
        nvml_dev != nullptr ? nvml.current_process_vram_mib(nvml_dev) : std::nullopt;
    size_t free_before = 0U;
    size_t total_vram = 0U;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total_vram), cudaSuccess);

    {
        // 1. Repeated VirtualArena create/map/unmap/destroy cycles.
        for (size_t cycle = 0U; cycle < 20U; ++cycle) {
            VirtualArenaConfig va_cfg{};
            va_cfg.virtual_bytes = 4ULL * kVmmPageBytes;
            va_cfg.trailing_guard_pages = 1U;
            auto va_out = VirtualArena::create(*reservoir, quiescer, va_cfg);
            ASSERT_TRUE(va_out.ok()) << va_out.error;
            VirtualArena arena = std::move(*va_out.value);
            ASSERT_EQ(arena.map_range(0U, 4U), WARP_OK);
            EXPECT_EQ(arena.mapped_pages(), 4U);
            ASSERT_EQ(arena.unmap_range(0U, 4U), WARP_OK);
            EXPECT_EQ(arena.mapped_pages(), 0U);
        }
        EXPECT_EQ(reservoir->in_use_pages(), 0U);

        // 2. Full default ScratchArena (224 MiB slab + 2 GiB EncoderRegion, 0 B physical at rest).
        {
            auto scratch_out = ScratchArena::create(*reservoir, quiescer, ScratchArenaConfig{});
            ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
            ScratchArena scratch = std::move(*scratch_out.value);
            EXPECT_EQ(scratch.slab_pages(), 112U);
            EXPECT_EQ(scratch.encoder_region_bytes(), kVmmDefaultEncoderRegionBytes);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
            EXPECT_EQ(reservoir->in_use_pages(), 112U);

            ASSERT_EQ(scratch.map_encoder_range(0U, 8U), WARP_OK);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 8U);
            EXPECT_EQ(reservoir->in_use_pages(), 120U);

            ASSERT_EQ(scratch.unmap_encoder_range(0U, 8U), WARP_OK);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
            EXPECT_EQ(reservoir->in_use_pages(), 112U);
        }
        EXPECT_EQ(reservoir->in_use_pages(), 0U);

        // 3. 10,000 deterministic-PRNG random grow/shrink/reclaim cycles across two KvArenas.
        KvArenaConfig swa_cfg{};
        swa_cfg.va_capacity_bytes = 64ULL * kMiB;
        swa_cfg.sub_block_bytes = kKvSubBlock64KiB;
        swa_cfg.max_pages = 12U;
        auto swa_out = KvArena::create(*reservoir, quiescer, swa_cfg);
        ASSERT_TRUE(swa_out.ok()) << swa_out.error;

        KvArenaConfig global_cfg{};
        global_cfg.va_capacity_bytes = 64ULL * kMiB;
        global_cfg.sub_block_bytes = kKvSubBlock32KiB;
        global_cfg.max_pages = 12U;
        auto global_out = KvArena::create(*reservoir, quiescer, global_cfg);
        ASSERT_TRUE(global_out.ok()) << global_out.error;

        std::array<KvArena, 2> kv_arenas = {std::move(*swa_out.value),
                                            std::move(*global_out.value)};
        struct LiveBlock {
            uint32_t id = 0U;
            uint32_t refs = 0U;
        };
        std::array<std::vector<LiveBlock>, 2> live_blocks;

        std::mt19937_64 rng(0x57415250ULL);
        size_t total_reclaimed_pages = 0U;
        size_t max_mapped_observed = 0U;

        const auto drain_arena = [&](size_t idx) {
            KvArena& arena = kv_arenas[idx];
            auto& live = live_blocks[idx];
            for (const LiveBlock& entry : live) {
                for (uint32_t r = 0U; r < entry.refs; ++r) {
                    ASSERT_EQ(arena.release_block(entry.id), WARP_OK);
                }
            }
            live.clear();
            const auto reclaimed = arena.reclaim_empty_pages();
            ASSERT_TRUE(reclaimed.ok()) << reclaimed.error;
            total_reclaimed_pages += *reclaimed.value;
            EXPECT_EQ(arena.mapped_pages(), 0U);
            EXPECT_EQ(arena.live_blocks(), 0U);
        };

        for (size_t step = 0U; step < 10000U; ++step) {
            const size_t arena_idx = static_cast<size_t>(rng() & 1ULL);
            KvArena& arena = kv_arenas[arena_idx];
            auto& live = live_blocks[arena_idx];

            const bool growing = ((step / 500U) % 2U) == 0U;
            const uint32_t roll = static_cast<uint32_t>(rng() % 100U);

            const bool do_acquire = growing ? (roll < 65U) : (roll >= 75U && roll < 85U);
            const bool do_retain = growing ? (roll >= 65U && roll < 80U) : (roll >= 85U);

            if (do_acquire) {
                const auto blk = arena.acquire_block();
                if (blk.ok()) {
                    live.push_back(LiveBlock{*blk.value, 1U});
                    EXPECT_EQ(arena.ref_count(*blk.value), 1U);
                    max_mapped_observed = std::max(max_mapped_observed, arena.mapped_pages());
                } else {
                    ASSERT_EQ(blk.status, WARP_REFUSED_CAPACITY) << blk.error;
                    EXPECT_EQ(arena.mapped_pages(), arena.max_pages());
                }
            } else if (do_retain && !live.empty()) {
                const size_t pos = static_cast<size_t>(rng() % live.size());
                ASSERT_EQ(arena.retain_block(live[pos].id), WARP_OK);
                ++live[pos].refs;
                EXPECT_EQ(arena.ref_count(live[pos].id), live[pos].refs);
            } else if (!live.empty()) {
                const size_t pos = (!growing && ((rng() & 1ULL) != 0ULL))
                                       ? (live.size() - 1U)
                                       : static_cast<size_t>(rng() % live.size());
                ASSERT_EQ(arena.release_block(live[pos].id), WARP_OK);
                --live[pos].refs;
                EXPECT_EQ(arena.ref_count(live[pos].id), live[pos].refs);
                if (live[pos].refs == 0U) {
                    live[pos] = live.back();
                    live.pop_back();
                }
            }

            if ((step + 1U) % 250U == 0U) {
                for (size_t i = 0U; i < kv_arenas.size(); ++i) {
                    EXPECT_EQ(kv_arenas[i].live_blocks(), live_blocks[i].size());
                    const auto reclaimed = kv_arenas[i].reclaim_empty_pages();
                    ASSERT_TRUE(reclaimed.ok()) << reclaimed.error;
                    total_reclaimed_pages += *reclaimed.value;
                }
            }

            if ((step + 1U) % 2000U == 0U) {
                const size_t drain_idx = ((step + 1U) / 2000U) % 2U;
                ASSERT_NO_FATAL_FAILURE(drain_arena(drain_idx));
            }
        }

        ASSERT_NO_FATAL_FAILURE(drain_arena(0U));
        ASSERT_NO_FATAL_FAILURE(drain_arena(1U));
        EXPECT_GT(max_mapped_observed, 1U);
        EXPECT_GT(total_reclaimed_pages, 0U);
    }

    EXPECT_EQ(reservoir->in_use_pages(), 0U);
    EXPECT_EQ(reservoir->free_pool_pages(), reservoir->created_pages());

    ASSERT_EQ(reservoir->trim_free_pool(0U), WARP_OK);
    EXPECT_EQ(reservoir->free_pool_pages(), 0U);
    EXPECT_EQ(reservoir->created_pages(), 0U);

    const std::optional<double> vram_after =
        nvml_dev != nullptr ? nvml.current_process_vram_mib(nvml_dev) : std::nullopt;
    size_t free_after = 0U;
    size_t total_after = 0U;
    ASSERT_EQ(cudaMemGetInfo(&free_after, &total_after), cudaSuccess);

    if (vram_before.has_value() && vram_after.has_value()) {
        EXPECT_DOUBLE_EQ(*vram_after, *vram_before)
            << "vram_before_mib=" << *vram_before << " vram_after_mib=" << *vram_after;
    }
    if (probe_res.is_desktop == 0U) {
        EXPECT_EQ(free_after, free_before)
            << "free_before=" << free_before << " free_after=" << free_after;
    }
}

TEST(VmmGpuTest, ScopedEncoderBorrowAutoDisjointRwAndZeroPageReturn) {
    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 16ULL;
    res_cfg.desktop_reserve_bytes = 0ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    size_t released_total = 0U;
    ScratchArenaConfig scratch_cfg{};
    scratch_cfg.slab_bytes = 2ULL * kVmmPageBytes;
    scratch_cfg.encoder_region_bytes = 8ULL * kVmmPageBytes;
    scratch_cfg.persistent_bytes = 0ULL;
    auto scratch_out = ScratchArena::create(*reservoir, quiescer, scratch_cfg);
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch = std::move(*scratch_out.value);
    ASSERT_EQ(scratch.encoder_mapped_pages(), 0U);
    ASSERT_EQ(reservoir->in_use_pages(), 2U);

    scratch.set_encoder_borrow_release_callback(
        [&](size_t released_pages) { released_total += released_pages; });

    VmmDevicePtr borrow_a_va = 0ULL;
    VmmDevicePtr borrow_b_va = 0ULL;
    {
        auto borrow_a = ScopedEncoderBorrow::acquire_auto(scratch, 2U);
        ASSERT_TRUE(borrow_a.ok()) << borrow_a.error;
        auto borrow_b = ScopedEncoderBorrow::acquire_auto(scratch, 3U);
        ASSERT_TRUE(borrow_b.ok()) << borrow_b.error;

        EXPECT_EQ(borrow_a.value->rel_start_page(), 0U);
        EXPECT_EQ(borrow_b.value->rel_start_page(), 2U);
        borrow_a_va = borrow_a.value->base_va();
        borrow_b_va = borrow_b.value->base_va();
        EXPECT_EQ(borrow_b_va, borrow_a_va + (2ULL * kVmmPageBytes));
        EXPECT_EQ(scratch.encoder_mapped_pages(), 5U);
        EXPECT_EQ(reservoir->in_use_pages(), 7U);

        // Verify both borrowed ranges are mapped PROT_READ|PROT_WRITE and support real GPU RW.
        for (size_t p = 0U; p < 5U; ++p) {
            VmmAccessProt prot = VmmAccessProt::None;
            ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index,
                                         scratch.encoder_base_va() +
                                             (static_cast<uint64_t>(p) * kVmmPageBytes),
                                         &prot),
                      WARP_OK);
            EXPECT_EQ(prot, VmmAccessProt::ReadWrite);
        }

        // Sentinel-fill borrowed GPU ranges and read back boundary bytes.
        ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(borrow_a_va), 0xA5,
                                  static_cast<size_t>(borrow_a.value->size_bytes()), stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(device_ptr_cast<void>(borrow_b_va), 0x5A,
                                  static_cast<size_t>(borrow_b.value->size_bytes()), stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        std::array<uint8_t, 4> host_check = {0xFFU, 0xFFU, 0xFFU, 0xFFU};
        ASSERT_EQ(cudaMemcpyAsync(&host_check[0], device_ptr_cast<const void>(borrow_a_va), 1U,
                                  cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&host_check[1],
                                  device_ptr_cast<const void>(borrow_a_va +
                                                              borrow_a.value->size_bytes() - 1ULL),
                                  1U, cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&host_check[2], device_ptr_cast<const void>(borrow_b_va), 1U,
                                  cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&host_check[3],
                                  device_ptr_cast<const void>(borrow_b_va +
                                                              borrow_b.value->size_bytes() - 1ULL),
                                  1U, cudaMemcpyDeviceToHost, stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        EXPECT_EQ(host_check[0], 0xA5U);
        EXPECT_EQ(host_check[1], 0xA5U);
        EXPECT_EQ(host_check[2], 0x5AU);
        EXPECT_EQ(host_check[3], 0x5AU);

        // Negative red-control: overlapping explicit map_encoder_range fails cleanly.
        EXPECT_EQ(scratch.map_encoder_range(1U, 2U), WARP_ERR_INVALID_ARG);
    }

    // Drop returns 100% of borrowed pages to PROT_READ Zero-Page and triggers release callback.
    EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
    EXPECT_EQ(reservoir->in_use_pages(), 2U);
    EXPECT_EQ(released_total, 5U);

    for (size_t p = 0U; p < 5U; ++p) {
        VmmAccessProt prot = VmmAccessProt::None;
        ASSERT_EQ(ops.mem_get_access(ops.ctx, ops.device_index,
                                     scratch.encoder_base_va() +
                                         (static_cast<uint64_t>(p) * kVmmPageBytes),
                                     &prot),
                  WARP_OK);
        EXPECT_EQ(prot, VmmAccessProt::Read);
    }

    // Verify real GPU reads over the returned PROT_READ Zero-Page range yield all zeros
    // (sentinel pre-fill output buffers before kernel launch).
    constexpr size_t kBlocks = 32U;
    ScopedDeviceBuffer out_or_dev;
    ScopedDeviceBuffer out_sum_dev;
    ASSERT_EQ(out_or_dev.allocate(kBlocks * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(out_sum_dev.allocate(kBlocks * sizeof(uint64_t)), cudaSuccess);
    ASSERT_EQ(out_or_dev.fill_sentinel(0xDDU, stream.get()), cudaSuccess);
    ASSERT_EQ(out_sum_dev.fill_sentinel(0xEEU, stream.get()), cudaSuccess);

    const size_t returned_words = (5U * static_cast<size_t>(kVmmPageBytes)) / sizeof(uint32_t);
    verify_zero_page_full_range_kernel<<<kBlocks, 256, 0, stream.get()>>>(
        device_ptr_cast<const uint32_t>(borrow_a_va), returned_words,
        reinterpret_cast<uint32_t*>(out_or_dev.ptr()),
        reinterpret_cast<uint64_t*>(out_sum_dev.ptr()));
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    std::vector<uint32_t> host_or(kBlocks, 0xFFFFFFFFU);
    std::vector<uint64_t> host_sum(kBlocks, 0xFFFFFFFFFFFFFFFFULL);
    ASSERT_EQ(cudaMemcpyAsync(host_or.data(), out_or_dev.ptr(), kBlocks * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(host_sum.data(), out_sum_dev.ptr(), kBlocks * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    for (size_t i = 0U; i < kBlocks; ++i) {
        EXPECT_EQ(host_or[i], 0U);
        EXPECT_EQ(host_sum[i], 0ULL);
    }
}

} // namespace
} // namespace warp
