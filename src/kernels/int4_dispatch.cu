#include "warp/kernels/int4_gemm.hpp"

#include "warp/kernels/quantize.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::kernels {
namespace {

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

} // namespace

warp_status_t int4_sym_g32_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes,
                                     const uint16_t* w_scales, __nv_bfloat16* y, int64_t m,
                                     int64_t n, int64_t k, const Int4GemmCalibration& cal,
                                     void* scratch, size_t scratch_bytes,
                                     cudaStream_t stream) noexcept {
    if (x == nullptr || w_codes == nullptr || w_scales == nullptr || y == nullptr || m <= 0LL ||
        n <= 0LL || k <= 0LL || (n % kInt4GemmRowAlign) != 0LL || (k % kInt4GemmKAlign) != 0LL ||
        cal.sm_count <= 0 || cal.m_switch <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }

    if (select_int4_gemm_regime(cal, m, n, k) == Int4GemmRegime::DecodeW4A16) {
        return w4a16_decode_gemm_bf16(x, w_codes, w_scales, y, m, n, k, cal.sm_count, scratch,
                                      scratch_bytes, stream);
    }

    const W4A8ScratchLayout layout = w4a8_scratch_layout(m, k);
    if (layout.total_bytes == 0U || scratch == nullptr || scratch_bytes < layout.total_bytes ||
        !is_aligned(scratch, kTmaBaseAlignBytes) || !is_aligned(w_codes, kTmaBaseAlignBytes) ||
        !is_aligned(w_scales, kTmaBaseAlignBytes) || !is_aligned(y, sizeof(__nv_bfloat162))) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* scratch_base = static_cast<uint8_t*>(scratch);
    auto* act_codes = reinterpret_cast<int8_t*>(scratch_base + layout.codes_offset);
    auto* act_scales = reinterpret_cast<float*>(scratch_base + layout.scales_offset);

    const warp_status_t q_status = act_q8_g32_bf16(x, act_codes, act_scales, nullptr, m, k, stream);
    if (q_status != WARP_OK) {
        return q_status;
    }
    return w4a8_tma_gemm_bf16(act_codes, act_scales, w_codes, w_scales, y, m, n, k, stream);
}

} // namespace warp::kernels
