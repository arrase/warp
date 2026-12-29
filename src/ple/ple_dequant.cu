#include "ple_internal.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::ple {
namespace {

constexpr uint32_t kRowsPerBlock = static_cast<uint32_t>(detail::kPleDequantThreads / 64);

__device__ __constant__ const int8_t kDevIq4NlLut[16] = {
    kIq4NlLut[0],  kIq4NlLut[1],  kIq4NlLut[2],  kIq4NlLut[3],  kIq4NlLut[4],  kIq4NlLut[5],
    kIq4NlLut[6],  kIq4NlLut[7],  kIq4NlLut[8],  kIq4NlLut[9],  kIq4NlLut[10], kIq4NlLut[11],
    kIq4NlLut[12], kIq4NlLut[13], kIq4NlLut[14], kIq4NlLut[15],
};

// Exact IQ4_NL_ROW dequantization: 64 threads per 128-element row (4 blocks * 16 nibble bytes).
// Each thread reads its block's 2 B LE FP16 scale and 1 nibble byte, writing 2 BF16 outputs
// (split-16 layout: low nibble -> j, high nibble -> j + 16). Works over both VRAM and
// PortableMapped UVA pinned host buffers with zero VRAM residency for the table.
__global__ void __launch_bounds__(detail::kPleDequantThreads)
    ple_dequant_iq4_nl_row_kernel(const uint8_t* d_packed_rows, __nv_bfloat16* d_out_bf16,
                                  uint32_t num_rows) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint64_t row =
        (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kRowsPerBlock)) +
        static_cast<uint64_t>(threadIdx.x >> 6U);
    if (row >= static_cast<uint64_t>(num_rows)) {
        return;
    }

    const uint32_t lane64 = threadIdx.x & 63U;
    const uint32_t blk = lane64 >> 4U;
    const uint32_t j = lane64 & 15U;

    const uint8_t* const blk_ptr = d_packed_rows +
                                   (static_cast<size_t>(row) * static_cast<size_t>(kPleRowBytes)) +
                                   (static_cast<size_t>(blk) * static_cast<size_t>(kPleBlockBytes));

    const auto raw_scale = static_cast<uint16_t>(
        static_cast<uint16_t>(blk_ptr[kPleBlockScaleOffsetBytes]) |
        (static_cast<uint16_t>(blk_ptr[kPleBlockScaleOffsetBytes + 1U]) << 8U));
    const float scale = __half2float(__ushort_as_half(raw_scale));

    const uint8_t q = blk_ptr[kPleBlockNibblesOffsetBytes + j];
    const float v_lo = scale * static_cast<float>(kDevIq4NlLut[q & 0x0FU]);
    const float v_hi = scale * static_cast<float>(kDevIq4NlLut[(q >> 4U) & 0x0FU]);

    __nv_bfloat16* const out_blk = d_out_bf16 +
                                   (static_cast<size_t>(row) * static_cast<size_t>(kPleRowDim)) +
                                   (static_cast<size_t>(blk) * static_cast<size_t>(kPleBlockElems));
    out_blk[j] = __float2bfloat16_rn(v_lo);
    out_blk[j + kPleBlockHalfElems] = __float2bfloat16_rn(v_hi);
}

} // namespace

namespace detail {

warp_status_t ple_dequant_prepare() noexcept {
    cudaFuncAttributes attr{};
    const cudaError_t err =
        cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ple_dequant_iq4_nl_row_kernel));
    return cuda_err_to_status(err);
}

} // namespace detail

warp_status_t ple_dequant_iq4_nl_row(const PleDequantParams& params, cudaStream_t stream) noexcept {
    if (params.d_packed_rows == nullptr || params.d_out_bf16 == nullptr || params.num_rows == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t grid_x =
        (static_cast<uint64_t>(params.num_rows) + static_cast<uint64_t>(kRowsPerBlock) - 1ULL) /
        static_cast<uint64_t>(kRowsPerBlock);
    if (grid_x == 0ULL || grid_x > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    return warp::kernels::launch_pdl(
        ple_dequant_iq4_nl_row_kernel, dim3(static_cast<uint32_t>(grid_x)),
        dim3(static_cast<uint32_t>(detail::kPleDequantThreads)), 0U, stream, params.d_packed_rows,
        params.d_out_bf16, params.num_rows);
}

} // namespace warp::ple
