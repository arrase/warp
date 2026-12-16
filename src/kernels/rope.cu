#include "warp/kernels/gemma4_primitives.hpp"

#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr uint32_t kMaxGridY = 65535U;

[[nodiscard]] bool is_aligned_8(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 7U) == 0U;
}

__global__ void rope_apply_bf16_kernel(__nv_bfloat16* x, const int32_t* positions, RopeTab tab,
                                       int head_stride, int64_t row_stride) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<int64_t>(blockIdx.x);
    const auto head = static_cast<int64_t>(blockIdx.y);
    const int32_t pos = positions[row];
    if (pos < 0 || static_cast<int64_t>(pos) >= tab.max_positions) {
        return;
    }

    const size_t head_off = (static_cast<size_t>(row) * static_cast<size_t>(row_stride)) +
                            (static_cast<size_t>(head) * static_cast<size_t>(head_stride));
    __nv_bfloat16* head_ptr = x + head_off;
    const int half_dim = tab.head_dim / 2;

    for (int j = static_cast<int>(threadIdx.x); j < tab.rotary_pairs;
         j += static_cast<int>(blockDim.x)) {
        float c = 1.0F;
        float s = 0.0F;
        rope_cos_sin(tab, pos, j, c, s);
        const float x0 = __bfloat162float(head_ptr[j]);
        const float x1 = __bfloat162float(head_ptr[j + half_dim]);
        float y0 = 0.0F;
        float y1 = 0.0F;
        rope_rotate_neox_f32(x0, x1, c, s, y0, y1);
        head_ptr[j] = __float2bfloat16_rn(y0);
        head_ptr[j + half_dim] = __float2bfloat16_rn(y1);
    }
}

} // namespace

warp_status_t rope_apply_bf16(__nv_bfloat16* x, const int32_t* positions, const RopeTab& tab,
                              int64_t rows, int n_heads, int head_stride, int64_t row_stride,
                              cudaStream_t stream) noexcept {
    if (x == nullptr || positions == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || n_heads <= 0 ||
        static_cast<uint32_t>(n_heads) > kMaxGridY || tab.head_dim <= 0 ||
        (tab.head_dim % 2) != 0 || tab.rotary_pairs < 0 || tab.rotary_pairs > (tab.head_dim / 2) ||
        tab.max_positions <= 0LL || head_stride < tab.head_dim) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_row_stride =
        static_cast<int64_t>(n_heads) * static_cast<int64_t>(head_stride);
    if (row_stride < 0LL || (row_stride > 0LL && row_stride < min_row_stride)) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t effective_row_stride = (row_stride == 0LL) ? min_row_stride : row_stride;

    if (tab.rotary_pairs == 0) {
        return WARP_OK;
    }
    if (tab.lo == nullptr || tab.hi == nullptr || !is_aligned_8(tab.lo) || !is_aligned_8(tab.hi)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint32_t threads = 256U;
    if (tab.rotary_pairs <= 64) {
        threads = 64U;
    } else if (tab.rotary_pairs <= 128) {
        threads = 128U;
    }

    const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(n_heads));
    return launch_pdl(rope_apply_bf16_kernel, grid, dim3(threads), 0U, stream, x, positions, tab,
                      head_stride, effective_row_stride);
}

warp_status_t rope_apply_bf16(__nv_bfloat16* x, const int32_t* positions, const RopeTab& tab,
                              int64_t rows, int n_heads, int head_stride,
                              cudaStream_t stream) noexcept {
    return rope_apply_bf16(x, positions, tab, rows, n_heads, head_stride, 0LL, stream);
}

} // namespace warp::kernels
