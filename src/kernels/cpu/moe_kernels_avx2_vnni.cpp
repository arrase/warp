// Strictly ISA-isolated AVX2+FMA+F16C+AVX-VNNI translation unit.
// Compiled exclusively with: -mavx2 -mfma -mf16c -mavxvnni -mno-avx512f -fno-lto.

#include "cpu_moe_microkernels.hpp"

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#define WARP_CPU_MOE_USE_VNNI 1
#include "cpu_moe_avx2_common.inl"

namespace warp::kernels::cpu_detail {

void cpu_moe_int4_gemm_tile_avx2_vnni(const CpuInt4TileArgs* args) noexcept {
    avx2_vnni_impl::int4_gemm_tile_impl(args);
}

void cpu_moe_int4_raw_dot_avx2_vnni(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                    uint32_t row_count, uint32_t k) noexcept {
    avx2_vnni_impl::int4_raw_dot_impl(codes, act_q8, dot_out, row_count, k);
}

bool cpu_moe_nvfp4_gemm_tile_avx2_vnni(const CpuNvfp4TileArgs* args) noexcept {
    return avx2_vnni_impl::nvfp4_gemm_tile_impl(args);
}

void cpu_moe_nvfp4_raw_dot_avx2_vnni(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                     uint32_t row_count, uint32_t k) noexcept {
    avx2_vnni_impl::nvfp4_raw_dot_impl(codes, act_q8, dot_out, row_count, k);
}

} // namespace warp::kernels::cpu_detail
