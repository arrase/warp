#include "warp/kernels/nvfp4_epilogue.hpp"

#include "warp/cuda_driver_loader.hpp"
#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

using CuTensorMapEncodeTiledFn = decltype(&::cuTensorMapEncodeTiled);

constexpr int kTileK = 128;
constexpr int kTileKSteps = kTileK / 64;
constexpr int kRowBytes = kTileK / 2;
constexpr int kStages = 2;
constexpr int kSwizzleGroup = 8;
constexpr float kFp8E4M3Max = 448.0F;
constexpr float kFp4E2M1Max = 6.0F;
constexpr float kUe4m3MinSubnormal = 0x1p-9F;

[[nodiscard]] constexpr int64_t ceil_div_i64(int64_t num, int64_t den) noexcept {
    return (num + den - 1LL) / den;
}

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] CuTensorMapEncodeTiledFn resolve_tma_encode() noexcept {
    static const CuTensorMapEncodeTiledFn cached = []() noexcept {
        CuTensorMapEncodeTiledFn fn = nullptr;
        (void)warp::resolve_cuda_driver_fn("cuTensorMapEncodeTiled", fn);
        return fn;
    }();
    return cached;
}

[[nodiscard]] bool encode_tma_2d(CuTensorMapEncodeTiledFn encode_fn, CUtensorMap* desc,
                                 const void* ptr, uint64_t dim0, uint64_t dim1,
                                 uint64_t stride_bytes, uint32_t box0, uint32_t box1,
                                 CUtensorMapSwizzle swizzle) noexcept {
    uint64_t global_dim[2] = {dim0, dim1};
    uint64_t global_strides[1] = {stride_bytes};
    uint32_t box_dim[2] = {box0, box1};
    uint32_t elem_strides[2] = {1U, 1U};
    // Driver API takes non-const void* even for read-only TMA loads.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    const CUresult res =
        encode_fn(desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2U, const_cast<void*>(ptr), global_dim,
                  global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
}

[[nodiscard]] bool encode_tma_3d_scales(CuTensorMapEncodeTiledFn encode_fn, CUtensorMap* desc,
                                        const void* ptr, uint64_t k_sf_tiles,
                                        uint64_t row_sf_tiles) noexcept {
    uint64_t global_dim[3] = {128ULL, k_sf_tiles, row_sf_tiles};
    uint64_t global_strides[2] = {512ULL, k_sf_tiles * 512ULL};
    uint32_t box_dim[3] = {128U, static_cast<uint32_t>(kTileKSteps), 1U};
    uint32_t elem_strides[3] = {1U, 1U, 1U};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    const CUresult res =
        encode_fn(desc, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3U, const_cast<void*>(ptr), global_dim,
                  global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) noexcept {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t addr) noexcept {
    uint32_t val = 0U;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(addr));
    return val;
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t arrive_count) noexcept {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(mbar_addr), "r"(arrive_count)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_addr, uint32_t phase) noexcept {
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "w_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra e_%=;\n"
                 "bra w_%=;\n"
                 "e_%=:\n"
                 "}\n"
                 :
                 : "r"(mbar_addr), "r"(phase), "r"(0x989680U)
                 : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) noexcept {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(mbar_addr), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) noexcept {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const CUtensorMap* desc, int c0,
                                            int c1, uint32_t mbar_addr) noexcept {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(dst_smem), "l"(desc), "r"(c0), "r"(c1), "r"(mbar_addr)
                 : "memory");
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst_smem, const CUtensorMap* desc, int c0,
                                            int c1, int c2, uint32_t mbar_addr) noexcept {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :
                 : "r"(dst_smem), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t addr) noexcept {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

template <int kTidA, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(float& d0, float& d1, float& d2, float& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2,
                                                   uint32_t a3, uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) noexcept {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
                 ".f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                 "%10, {0, %11}, %12, {0, %13};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(kTidA),
                   "r"(sfb), "n"(kTidB));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

__device__ __forceinline__ float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-g));
    }
    const float e = expf(g);
    return __fdiv_rn(g * e, 1.0F + e);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ float scale_div_nvfp4(float v, float s_blk, float s_global,
                                                 float total_scale) noexcept {
    if (total_scale > 0.0F && isfinite(total_scale)) {
        return __fdiv_rn(v, total_scale);
    }
    return __fdiv_rn(__fdiv_rn(v, s_blk), s_global);
}

__device__ __forceinline__ size_t nvfp4_scale_offset(uint64_t row, uint64_t kg,
                                                     uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

__device__ __forceinline__ void quantize_store_g16_4lanes(float v0, float v1, float v2, float v3,
                                                          int lane, int row, uint64_t kg, int rows,
                                                          uint64_t ffn_groups, uint64_t ffn_k_tiles,
                                                          float s_global_a, uint8_t* codes_out,
                                                          uint8_t* scales_out) noexcept {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    uint8_t scale_byte = kNvfp4ScalePad;
    uint8_t lo_byte = 0U;
    uint8_t hi_byte = 0U;
    if (amax > 0.0F) {
        const float denom = kFp4E2M1Max * s_global_a;
        const float raw_s = (denom > 0.0F && isfinite(denom))
                                ? __fdiv_rn(amax, denom)
                                : __fdiv_rn(__fdiv_rn(amax, kFp4E2M1Max), s_global_a);
        const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
        scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
        const float s_blk = ue4m3_to_f32(scale_byte);
        const float total_scale = s_blk * s_global_a;
        lo_byte = f32x2_to_e2m1x2(scale_div_nvfp4(v0, s_blk, s_global_a, total_scale),
                                  scale_div_nvfp4(v1, s_blk, s_global_a, total_scale));
        hi_byte = f32x2_to_e2m1x2(scale_div_nvfp4(v2, s_blk, s_global_a, total_scale),
                                  scale_div_nvfp4(v3, s_blk, s_global_a, total_scale));
    }

    const uint32_t pair16 = static_cast<uint32_t>(lo_byte) | (static_cast<uint32_t>(hi_byte) << 8U);
    const int base_lane = lane & 28;
    const uint32_t p0 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane);
    const uint32_t p1 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 1);
    const uint32_t p2 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 2);
    const uint32_t p3 = __shfl_sync(0xFFFFFFFFU, pair16, base_lane + 3);

    if ((lane & 3) == 0 && row < rows) {
        const uint32_t word_lo =
            (p0 & 0xFFU) | ((p1 & 0xFFU) << 8U) | ((p2 & 0xFFU) << 16U) | ((p3 & 0xFFU) << 24U);
        const uint32_t word_hi = ((p0 >> 8U) & 0xFFU) | (((p1 >> 8U) & 0xFFU) << 8U) |
                                 (((p2 >> 8U) & 0xFFU) << 16U) | (((p3 >> 8U) & 0xFFU) << 24U);
        const size_t code_off = ((static_cast<size_t>(row) * static_cast<size_t>(ffn_groups)) +
                                 static_cast<size_t>(kg)) *
                                8U;
        *reinterpret_cast<uint2*>(codes_out + code_off) = make_uint2(word_lo, word_hi);
        scales_out[nvfp4_scale_offset(static_cast<uint64_t>(row), kg, ffn_k_tiles)] = scale_byte;
    }
}

struct GateUpSwigluArgs {
    CUtensorMap tm_a;
    CUtensorMap tm_w;
    CUtensorMap tm_sfa;
    CUtensorMap tm_sfw;
    const float* alpha_dev; // Producer-written; no __restrict__ for PDL ordering
    __nv_bfloat16* out_bf16;
    uint8_t* out_codes_e2m1;
    uint8_t* out_scales_ue4m3;
    float* out_global_scale;
    float* out_alpha;
    float down_weight_global_scale;
    float fixed_global_scale;
    int m;
    int ffn_dim;
    int k_tiles;
    int tok_tiles;
    int ffn_tiles;
    int ffn_sf_tiles;
};

template <int kBM, int kBF> constexpr size_t gate_up_smem_bytes() noexcept {
    constexpr size_t kABytes = static_cast<size_t>(kBM) * static_cast<size_t>(kRowBytes);
    constexpr size_t kWBytes = static_cast<size_t>(kBF) * static_cast<size_t>(kRowBytes);
    constexpr size_t kSfBytes = static_cast<size_t>(kTileKSteps) * 512U;
    return (static_cast<size_t>(kStages) * (kABytes + (2U * kWBytes) + (3U * kSfBytes))) +
           (2U * static_cast<size_t>(kStages) * sizeof(uint64_t)) + 128U;
}

// Balanced 4-warp / 8-warp 2D+3D TMA + sm_120a OMMA.SF fused gate_up + SwiGLU kernel.
// All schedules share kTileK = 128 and accumulate K in identical sequential K = 64 order for
// bit-exact M-invariance and chunk invariance with zero spills and <= 47.3 KiB SMEM (2 CTAs/SM).
template <int kBM, int kBF, int kWT, int kWF, int kMinBlocks, bool kEmitNvfp4>
__global__ void __launch_bounds__((kWT * kWF) * 32, kMinBlocks)
    nvfp4_gate_up_swiglu_kernel(const __grid_constant__ GateUpSwigluArgs p) {
    pdl_wait();

    constexpr int kWM = kBM / kWT;
    constexpr int kWCols = kBF / kWF;
    constexpr int kMT = kWM / 16;
    constexpr int kMF = kWCols / 8;
    constexpr int kWarps = kWT * kWF;
    static_assert(kMT == 1 || kMT == 2);
    static_assert(kMF == 4);

    constexpr uint32_t kASz = static_cast<uint32_t>(kBM * kRowBytes);
    constexpr uint32_t kWSz = static_cast<uint32_t>(kBF * kRowBytes);
    constexpr uint32_t kSfSz = static_cast<uint32_t>(kTileKSteps * 512);
    constexpr uint32_t kTxBytes = kASz + (2U * kWSz) + (3U * kSfSz);

    extern __shared__ __align__(128) uint8_t raw[];
    const uint32_t base_s = smem_u32(raw);
    const uint32_t a_base = base_s;
    const uint32_t wg_base = a_base + (static_cast<uint32_t>(kStages) * kASz);
    const uint32_t wu_base = wg_base + (static_cast<uint32_t>(kStages) * kWSz);
    const uint32_t sfa_base = wu_base + (static_cast<uint32_t>(kStages) * kWSz);
    const uint32_t sfg_base = sfa_base + (static_cast<uint32_t>(kStages) * kSfSz);
    const uint32_t sfu_base = sfg_base + (static_cast<uint32_t>(kStages) * kSfSz);
    const uint32_t full_base = sfu_base + (static_cast<uint32_t>(kStages) * kSfSz);
    const uint32_t empty_base = full_base + (static_cast<uint32_t>(kStages) * 8U);

    const int tile = static_cast<int>(blockIdx.x);
    const int gsz = kSwizzleGroup * p.tok_tiles;
    const int grp = tile / gsz;
    const int rem = tile - (grp * gsz);
    const int fg = ((grp + 1) * kSwizzleGroup <= p.ffn_tiles)
                       ? kSwizzleGroup
                       : (p.ffn_tiles - (grp * kSwizzleGroup));
    const int tok0 = (rem / fg) * kBM;
    const int col0 = ((grp * kSwizzleGroup) + (rem % fg)) * kBF;

    const auto issue_tma = [&](int stage, int kt) {
        const uint32_t fb = full_base + static_cast<uint32_t>(stage * 8);
        mbar_expect_tx(fb, kTxBytes);
        const int k_byte = kt * kRowBytes;
        const int k_sf = kt * kTileKSteps;
        const int m_sf_tile = tok0 >> 7;
        const int g_sf_tile = col0 >> 7;
        tma_load_2d(a_base + (static_cast<uint32_t>(stage) * kASz), &p.tm_a, k_byte, tok0, fb);
        tma_load_2d(wg_base + (static_cast<uint32_t>(stage) * kWSz), &p.tm_w, k_byte, col0, fb);
        tma_load_2d(wu_base + (static_cast<uint32_t>(stage) * kWSz), &p.tm_w, k_byte,
                    col0 + p.ffn_dim, fb);
        tma_load_3d(sfa_base + (static_cast<uint32_t>(stage) * kSfSz), &p.tm_sfa, 0, k_sf,
                    m_sf_tile, fb);
        tma_load_3d(sfg_base + (static_cast<uint32_t>(stage) * kSfSz), &p.tm_sfw, 0, k_sf,
                    g_sf_tile, fb);
        tma_load_3d(sfu_base + (static_cast<uint32_t>(stage) * kSfSz), &p.tm_sfw, 0, k_sf,
                    g_sf_tile + p.ffn_sf_tiles, fb);
    };

    if (threadIdx.x == 0U) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full_base + static_cast<uint32_t>(s * 8), 1U);
            mbar_init(empty_base + static_cast<uint32_t>(s * 8), static_cast<uint32_t>(kWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
        const int preload = (p.k_tiles < kStages) ? p.k_tiles : kStages;
        for (int s = 0; s < preload; ++s) {
            issue_tma(s, s);
        }
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int wtk = warp / kWF;
    const int wfn = warp % kWF;

    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int r32 = (lane >> 2) + ((lane & 3) << 3);

    const int a_warp_row = (wtk * kWM) + a_row;
    const int b_warp_row = (wfn * kWCols) + b_row;
    const uint32_t a_off = a_base + static_cast<uint32_t>(a_warp_row * kRowBytes);
    const uint32_t wg_off = wg_base + static_cast<uint32_t>(b_warp_row * kRowBytes);
    const uint32_t wu_off = wu_base + static_cast<uint32_t>(b_warp_row * kRowBytes);
    const uint32_t a_swz = static_cast<uint32_t>(((a_warp_row >> 1) & 3) << 4);
    const uint32_t b_swz = static_cast<uint32_t>(((b_warp_row >> 1) & 3) << 4);

    const int a_row_128 =
        (tok0 & 127) + (wtk * kWM) + ((kWM == 16) ? ((lane >> 2) + ((lane & 1) << 3)) : r32);
    const uint32_t sfa_off =
        sfa_base + static_cast<uint32_t>(((a_row_128 & 31) << 4) + ((a_row_128 >> 5) << 2));
    const int w_blk = ((col0 & 127) + (wfn * kWCols)) >> 5;
    const uint32_t sfg_off = sfg_base + static_cast<uint32_t>((r32 << 4) + (w_blk << 2));
    const uint32_t sfu_off = sfu_base + static_cast<uint32_t>((r32 << 4) + (w_blk << 2));

    float acc_g[kMT][kMF][4];
    float acc_u[kMT][kMF][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int mf = 0; mf < kMF; ++mf) {
            acc_g[mt][mf][0] = 0.0F;
            acc_g[mt][mf][1] = 0.0F;
            acc_g[mt][mf][2] = 0.0F;
            acc_g[mt][mf][3] = 0.0F;
            acc_u[mt][mf][0] = 0.0F;
            acc_u[mt][mf][1] = 0.0F;
            acc_u[mt][mf][2] = 0.0F;
            acc_u[mt][mf][3] = 0.0F;
        }
    }

    int st = 0;
    uint32_t ph = 0U;
    for (int kt = 0; kt < p.k_tiles; ++kt) {
        mbar_wait_parity(full_base + static_cast<uint32_t>(st * 8), ph);

        const uint32_t as_st = a_off + (static_cast<uint32_t>(st) * kASz);
        const uint32_t wgs_st = wg_off + (static_cast<uint32_t>(st) * kWSz);
        const uint32_t wus_st = wu_off + (static_cast<uint32_t>(st) * kWSz);
        const uint32_t sfa_st = sfa_off + (static_cast<uint32_t>(st) * kSfSz);
        const uint32_t sfg_st = sfg_off + (static_cast<uint32_t>(st) * kSfSz);
        const uint32_t sfu_st = sfu_off + (static_cast<uint32_t>(st) * kSfSz);

#pragma unroll
        for (int ks = 0; ks < kTileKSteps; ++ks) {
            const uint32_t a_col_swz = static_cast<uint32_t>((ks * 32) + a_col) ^ a_swz;
            const uint32_t b_col_swz = static_cast<uint32_t>((ks * 32) + b_col) ^ b_swz;

            uint32_t af0 = 0U;
            uint32_t af1 = 0U;
            uint32_t af2 = 0U;
            uint32_t af3 = 0U;
            uint32_t af4 = 0U;
            uint32_t af5 = 0U;
            uint32_t af6 = 0U;
            uint32_t af7 = 0U;
            ldmatrix_x4(af0, af1, af2, af3, as_st + a_col_swz);
            if constexpr (kMT == 2) {
                ldmatrix_x4(af4, af5, af6, af7,
                            as_st + static_cast<uint32_t>(16 * kRowBytes) + a_col_swz);
            }
            const uint32_t sfa = lds_u32(sfa_st + static_cast<uint32_t>(ks * 512));
            const uint32_t sfg = lds_u32(sfg_st + static_cast<uint32_t>(ks * 512));
            const uint32_t sfu = lds_u32(sfu_st + static_cast<uint32_t>(ks * 512));

            uint32_t bg0 = 0U;
            uint32_t bg1 = 0U;
            uint32_t bg2 = 0U;
            uint32_t bg3 = 0U;
            uint32_t bu0 = 0U;
            uint32_t bu1 = 0U;
            uint32_t bu2 = 0U;
            uint32_t bu3 = 0U;
            ldmatrix_x4(bg0, bg1, bg2, bg3, wgs_st + b_col_swz);
            ldmatrix_x4(bu0, bu1, bu2, bu3, wus_st + b_col_swz);

            mma_m16n8k64_nvfp4<0, 0>(acc_g[0][0][0], acc_g[0][0][1], acc_g[0][0][2], acc_g[0][0][3],
                                     af0, af1, af2, af3, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<0, 1>(acc_g[0][1][0], acc_g[0][1][1], acc_g[0][1][2], acc_g[0][1][3],
                                     af0, af1, af2, af3, bg2, bg3, sfa, sfg);
            if constexpr (kMT == 2) {
                mma_m16n8k64_nvfp4<1, 0>(acc_g[1][0][0], acc_g[1][0][1], acc_g[1][0][2],
                                         acc_g[1][0][3], af4, af5, af6, af7, bg0, bg1, sfa, sfg);
                mma_m16n8k64_nvfp4<1, 1>(acc_g[1][1][0], acc_g[1][1][1], acc_g[1][1][2],
                                         acc_g[1][1][3], af4, af5, af6, af7, bg2, bg3, sfa, sfg);
            }
            ldmatrix_x4(bg0, bg1, bg2, bg3,
                        wgs_st + static_cast<uint32_t>(16 * kRowBytes) + b_col_swz);

            mma_m16n8k64_nvfp4<0, 0>(acc_u[0][0][0], acc_u[0][0][1], acc_u[0][0][2], acc_u[0][0][3],
                                     af0, af1, af2, af3, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<0, 1>(acc_u[0][1][0], acc_u[0][1][1], acc_u[0][1][2], acc_u[0][1][3],
                                     af0, af1, af2, af3, bu2, bu3, sfa, sfu);
            if constexpr (kMT == 2) {
                mma_m16n8k64_nvfp4<1, 0>(acc_u[1][0][0], acc_u[1][0][1], acc_u[1][0][2],
                                         acc_u[1][0][3], af4, af5, af6, af7, bu0, bu1, sfa, sfu);
                mma_m16n8k64_nvfp4<1, 1>(acc_u[1][1][0], acc_u[1][1][1], acc_u[1][1][2],
                                         acc_u[1][1][3], af4, af5, af6, af7, bu2, bu3, sfa, sfu);
            }
            ldmatrix_x4(bu0, bu1, bu2, bu3,
                        wus_st + static_cast<uint32_t>(16 * kRowBytes) + b_col_swz);

            mma_m16n8k64_nvfp4<0, 2>(acc_g[0][2][0], acc_g[0][2][1], acc_g[0][2][2], acc_g[0][2][3],
                                     af0, af1, af2, af3, bg0, bg1, sfa, sfg);
            mma_m16n8k64_nvfp4<0, 3>(acc_g[0][3][0], acc_g[0][3][1], acc_g[0][3][2], acc_g[0][3][3],
                                     af0, af1, af2, af3, bg2, bg3, sfa, sfg);
            if constexpr (kMT == 2) {
                mma_m16n8k64_nvfp4<1, 2>(acc_g[1][2][0], acc_g[1][2][1], acc_g[1][2][2],
                                         acc_g[1][2][3], af4, af5, af6, af7, bg0, bg1, sfa, sfg);
                mma_m16n8k64_nvfp4<1, 3>(acc_g[1][3][0], acc_g[1][3][1], acc_g[1][3][2],
                                         acc_g[1][3][3], af4, af5, af6, af7, bg2, bg3, sfa, sfg);
            }

            mma_m16n8k64_nvfp4<0, 2>(acc_u[0][2][0], acc_u[0][2][1], acc_u[0][2][2], acc_u[0][2][3],
                                     af0, af1, af2, af3, bu0, bu1, sfa, sfu);
            mma_m16n8k64_nvfp4<0, 3>(acc_u[0][3][0], acc_u[0][3][1], acc_u[0][3][2], acc_u[0][3][3],
                                     af0, af1, af2, af3, bu2, bu3, sfa, sfu);
            if constexpr (kMT == 2) {
                mma_m16n8k64_nvfp4<1, 2>(acc_u[1][2][0], acc_u[1][2][1], acc_u[1][2][2],
                                         acc_u[1][2][3], af4, af5, af6, af7, bu0, bu1, sfa, sfu);
                mma_m16n8k64_nvfp4<1, 3>(acc_u[1][3][0], acc_u[1][3][1], acc_u[1][3][2],
                                         acc_u[1][3][3], af4, af5, af6, af7, bu2, bu3, sfa, sfu);
            }
        }

        __syncwarp();
        if (lane == 0) {
            mbar_arrive(empty_base + static_cast<uint32_t>(st * 8));
        }
        if (kt + kStages < p.k_tiles && threadIdx.x == 0U) {
            mbar_wait_parity(empty_base + static_cast<uint32_t>(st * 8), ph);
            issue_tma(st, kt + kStages);
        }
        ++st;
        if (st == kStages) {
            st = 0;
            ph ^= 1U;
        }
    }

    const float alpha = *p.alpha_dev;
    const int g_row = lane >> 2;
    const int c2 = 2 * (lane & 3);

    if constexpr (!kEmitNvfp4) {
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int r0 = tok0 + (wtk * kWM) + (mt * 16) + g_row;
            const int r1 = r0 + 8;
#pragma unroll
            for (int mf = 0; mf < kMF; ++mf) {
                const int c = col0 + (wfn * kWCols) + (mf * 8) + c2;
                if (r0 < p.m) {
                    const float y0 =
                        silu_f32(acc_g[mt][mf][0] * alpha) * (acc_u[mt][mf][0] * alpha);
                    const float y1 =
                        silu_f32(acc_g[mt][mf][1] * alpha) * (acc_u[mt][mf][1] * alpha);
                    *reinterpret_cast<__nv_bfloat162*>(
                        p.out_bf16 + (static_cast<size_t>(r0) * static_cast<size_t>(p.ffn_dim)) +
                        c) = __floats2bfloat162_rn(y0, y1);
                }
                if (r1 < p.m) {
                    const float y2 =
                        silu_f32(acc_g[mt][mf][2] * alpha) * (acc_u[mt][mf][2] * alpha);
                    const float y3 =
                        silu_f32(acc_g[mt][mf][3] * alpha) * (acc_u[mt][mf][3] * alpha);
                    *reinterpret_cast<__nv_bfloat162*>(
                        p.out_bf16 + (static_cast<size_t>(r1) * static_cast<size_t>(p.ffn_dim)) +
                        c) = __floats2bfloat162_rn(y2, y3);
                }
            }
        }
    } else {
        if (blockIdx.x == 0U && threadIdx.x == 0U) {
            if (p.out_global_scale != nullptr) {
                *p.out_global_scale = p.fixed_global_scale;
            }
            if (p.out_alpha != nullptr) {
                *p.out_alpha = p.down_weight_global_scale * p.fixed_global_scale;
            }
        }

        const auto ffn_groups = static_cast<uint64_t>(p.ffn_dim >> 4);
        const uint64_t ffn_k_tiles = ffn_groups >> 2U;
        const auto kg_base = static_cast<uint64_t>((col0 + (wfn * kWCols)) >> 4);

#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int r0 = tok0 + (wtk * kWM) + (mt * 16) + g_row;
            const int r1 = r0 + 8;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int mf0 = pair * 2;
                const int mf1 = mf0 + 1;
                const uint64_t kg = kg_base + static_cast<uint64_t>(pair);

                const float y00 = silu_f32(acc_g[mt][mf0][0] * alpha) * (acc_u[mt][mf0][0] * alpha);
                const float y01 = silu_f32(acc_g[mt][mf0][1] * alpha) * (acc_u[mt][mf0][1] * alpha);
                const float y02 = silu_f32(acc_g[mt][mf1][0] * alpha) * (acc_u[mt][mf1][0] * alpha);
                const float y03 = silu_f32(acc_g[mt][mf1][1] * alpha) * (acc_u[mt][mf1][1] * alpha);
                quantize_store_g16_4lanes(y00, y01, y02, y03, lane, r0, kg, p.m, ffn_groups,
                                          ffn_k_tiles, p.fixed_global_scale, p.out_codes_e2m1,
                                          p.out_scales_ue4m3);

                const float y10 = silu_f32(acc_g[mt][mf0][2] * alpha) * (acc_u[mt][mf0][2] * alpha);
                const float y11 = silu_f32(acc_g[mt][mf0][3] * alpha) * (acc_u[mt][mf0][3] * alpha);
                const float y12 = silu_f32(acc_g[mt][mf1][2] * alpha) * (acc_u[mt][mf1][2] * alpha);
                const float y13 = silu_f32(acc_g[mt][mf1][3] * alpha) * (acc_u[mt][mf1][3] * alpha);
                quantize_store_g16_4lanes(y10, y11, y12, y13, lane, r1, kg, p.m, ffn_groups,
                                          ffn_k_tiles, p.fixed_global_scale, p.out_codes_e2m1,
                                          p.out_scales_ue4m3);
            }
        }

        if (p.m - tok0 <= kBM) {
            const auto u_rows = static_cast<uint64_t>(p.m);
            const uint64_t padded_rows = ((u_rows + 127ULL) >> 7U) << 7U;
            const uint64_t pad_rows = padded_rows - u_rows;
            if (pad_rows > 0ULL) {
                const uint64_t last_row_tile = (u_rows - 1ULL) >> 7U;
                const auto kt0 = static_cast<uint64_t>(col0 >> 6);
                const auto n_kt = static_cast<uint64_t>(kBF >> 6);
                const uint64_t total_words = pad_rows * n_kt;
                for (uint64_t idx = static_cast<uint64_t>(threadIdx.x); idx < total_words;
                     idx += static_cast<uint64_t>(kWarps * 32)) {
                    const uint64_t kt_off = idx / pad_rows;
                    const uint64_t r_off = idx - (kt_off * pad_rows);
                    const uint64_t in_tile_row = (u_rows + r_off) & 127ULL;
                    const size_t tile_base =
                        static_cast<size_t>(((last_row_tile * ffn_k_tiles) + kt0 + kt_off) << 9U);
                    const size_t in_tile_off = static_cast<size_t>(((in_tile_row & 31ULL) << 4U) +
                                                                   ((in_tile_row >> 5U) << 2U));
                    *reinterpret_cast<uint32_t*>(p.out_scales_ue4m3 + tile_base + in_tile_off) = 0U;
                }
            }
        }
    }

    pdl_launch_dependents();
}

template <int kBM, int kBF, int kWT, int kWF, int kMinBlocks, bool kEmitNvfp4>
[[nodiscard]] warp_status_t
launch_schedule(CuTensorMapEncodeTiledFn encode_fn, const uint8_t* a_codes,
                const uint8_t* a_scales_ue4m3, const uint8_t* w_gate_up_codes,
                const uint8_t* w_gate_up_scales_ue4m3, const float* alpha_dev,
                __nv_bfloat16* out_bf16, uint8_t* out_codes_e2m1, uint8_t* out_scales_ue4m3,
                float* out_global_scale, float* out_alpha, float down_weight_global_scale,
                float fixed_global_scale, int64_t rows, int64_t ffn_dim, int64_t k_dim,
                cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const int64_t k_tiles = ceil_div_i64(k_dim, static_cast<int64_t>(kTileK));
    const int64_t tok_tiles = ceil_div_i64(rows, static_cast<int64_t>(kBM));
    const int64_t ffn_tiles = ffn_dim / static_cast<int64_t>(kBF);
    const int64_t total_tiles = tok_tiles * ffn_tiles;
    if (k_tiles > kMaxDim || tok_tiles > kMaxDim || ffn_tiles > kMaxDim || total_tiles > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    GateUpSwigluArgs args{};
    const auto half_k = static_cast<uint64_t>(k_dim / 2LL);
    const auto k_sf_tiles = static_cast<uint64_t>(k_dim / 64LL);
    const auto m_sf_tiles = static_cast<uint64_t>(ceil_div_i64(rows, 128LL));
    const auto w_sf_tiles = static_cast<uint64_t>((2LL * ffn_dim) / 128LL);

    const bool ok_a = encode_tma_2d(
        encode_fn, &args.tm_a, a_codes, half_k, static_cast<uint64_t>(rows), half_k,
        static_cast<uint32_t>(kRowBytes), static_cast<uint32_t>(kBM), CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok_w = encode_tma_2d(encode_fn, &args.tm_w, w_gate_up_codes, half_k,
                                    static_cast<uint64_t>(2LL * ffn_dim), half_k,
                                    static_cast<uint32_t>(kRowBytes), static_cast<uint32_t>(kBF),
                                    CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok_sfa =
        encode_tma_3d_scales(encode_fn, &args.tm_sfa, a_scales_ue4m3, k_sf_tiles, m_sf_tiles);
    const bool ok_sfw = encode_tma_3d_scales(encode_fn, &args.tm_sfw, w_gate_up_scales_ue4m3,
                                             k_sf_tiles, w_sf_tiles);
    if (!ok_a || !ok_w || !ok_sfa || !ok_sfw) {
        return WARP_ERR_CUDA;
    }

    args.alpha_dev = alpha_dev;
    args.out_bf16 = out_bf16;
    args.out_codes_e2m1 = out_codes_e2m1;
    args.out_scales_ue4m3 = out_scales_ue4m3;
    args.out_global_scale = out_global_scale;
    args.out_alpha = out_alpha;
    args.down_weight_global_scale = down_weight_global_scale;
    args.fixed_global_scale = fixed_global_scale;
    args.m = static_cast<int>(rows);
    args.ffn_dim = static_cast<int>(ffn_dim);
    args.k_tiles = static_cast<int>(k_tiles);
    args.tok_tiles = static_cast<int>(tok_tiles);
    args.ffn_tiles = static_cast<int>(ffn_tiles);
    args.ffn_sf_tiles = static_cast<int>(ffn_dim / 128LL);

    constexpr size_t kSmem = gate_up_smem_bytes<kBM, kBF>();
    constexpr uint32_t kThreads = static_cast<uint32_t>((kWT * kWF) * 32);
    return launch_pdl(nvfp4_gate_up_swiglu_kernel<kBM, kBF, kWT, kWF, kMinBlocks, kEmitNvfp4>,
                      dim3(static_cast<uint32_t>(total_tiles)), dim3(kThreads), kSmem, stream,
                      args);
}

template <bool kEmitNvfp4>
[[nodiscard]] warp_status_t
dispatch_gate_up(const uint8_t* a_codes, const uint8_t* a_scales_ue4m3,
                 const uint8_t* w_gate_up_codes, const uint8_t* w_gate_up_scales_ue4m3,
                 const float* alpha_dev, __nv_bfloat16* out_bf16, uint8_t* out_codes_e2m1,
                 uint8_t* out_scales_ue4m3, float* out_global_scale, float* out_alpha,
                 float down_weight_global_scale, float fixed_global_scale, int64_t rows,
                 int64_t ffn_dim, int64_t k_dim, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (a_codes == nullptr || a_scales_ue4m3 == nullptr || w_gate_up_codes == nullptr ||
        w_gate_up_scales_ue4m3 == nullptr || alpha_dev == nullptr || rows <= 0LL ||
        ffn_dim <= 0LL || k_dim <= 0LL || (ffn_dim % kNvfp4GemmRowAlign) != 0LL ||
        (k_dim % kNvfp4GemmKAlign) != 0LL || rows > kMaxDim || ffn_dim > (kMaxDim / 2LL) ||
        k_dim > kMaxDim || !is_aligned(a_codes, kNvfp4ScratchAlignBytes) ||
        !is_aligned(a_scales_ue4m3, kNvfp4ScratchAlignBytes) ||
        !is_aligned(w_gate_up_codes, kNvfp4ScratchAlignBytes) ||
        !is_aligned(w_gate_up_scales_ue4m3, kNvfp4ScratchAlignBytes) ||
        !is_aligned(alpha_dev, sizeof(float))) {
        return WARP_ERR_INVALID_ARG;
    }

    if constexpr (!kEmitNvfp4) {
        if (out_bf16 == nullptr || !is_aligned(out_bf16, sizeof(__nv_bfloat162))) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        if (out_codes_e2m1 == nullptr || out_scales_ue4m3 == nullptr ||
            !is_aligned(out_codes_e2m1, kNvfp4ScratchAlignBytes) ||
            !is_aligned(out_scales_ue4m3, kNvfp4ScratchAlignBytes) ||
            (out_global_scale != nullptr && !is_aligned(out_global_scale, sizeof(float))) ||
            (out_alpha != nullptr && !is_aligned(out_alpha, sizeof(float))) ||
            !std::isfinite(fixed_global_scale) || fixed_global_scale <= 0.0F ||
            !std::isfinite(down_weight_global_scale) ||
            (out_alpha != nullptr ? (down_weight_global_scale <= 0.0F)
                                  : (down_weight_global_scale < 0.0F))) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const CuTensorMapEncodeTiledFn encode_fn = resolve_tma_encode();
    if (encode_fn == nullptr) {
        return WARP_ERR_CUDA;
    }

    if (rows <= 16LL) {
        return launch_schedule<16, 128, 1, 4, 2, kEmitNvfp4>(
            encode_fn, a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3, alpha_dev,
            out_bf16, out_codes_e2m1, out_scales_ue4m3, out_global_scale, out_alpha,
            down_weight_global_scale, fixed_global_scale, rows, ffn_dim, k_dim, stream);
    }
    if (rows <= 32LL) {
        return launch_schedule<32, 128, 1, 4, 2, kEmitNvfp4>(
            encode_fn, a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3, alpha_dev,
            out_bf16, out_codes_e2m1, out_scales_ue4m3, out_global_scale, out_alpha,
            down_weight_global_scale, fixed_global_scale, rows, ffn_dim, k_dim, stream);
    }
    if (rows <= 64LL) {
        return launch_schedule<64, 128, 2, 4, 2, kEmitNvfp4>(
            encode_fn, a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3, alpha_dev,
            out_bf16, out_codes_e2m1, out_scales_ue4m3, out_global_scale, out_alpha,
            down_weight_global_scale, fixed_global_scale, rows, ffn_dim, k_dim, stream);
    }
    return launch_schedule<128, 64, 4, 2, 2, kEmitNvfp4>(
        encode_fn, a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3, alpha_dev,
        out_bf16, out_codes_e2m1, out_scales_ue4m3, out_global_scale, out_alpha,
        down_weight_global_scale, fixed_global_scale, rows, ffn_dim, k_dim, stream);
}

template <bool kEmitNvfp4> [[nodiscard]] warp_status_t prepare_variant() noexcept {
    if (const warp_status_t st =
            prepare_dynamic_smem(nvfp4_gate_up_swiglu_kernel<16, 128, 1, 4, 2, kEmitNvfp4>,
                                 gate_up_smem_bytes<16, 128>());
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(nvfp4_gate_up_swiglu_kernel<32, 128, 1, 4, 2, kEmitNvfp4>,
                                 gate_up_smem_bytes<32, 128>());
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            prepare_dynamic_smem(nvfp4_gate_up_swiglu_kernel<64, 128, 2, 4, 2, kEmitNvfp4>,
                                 gate_up_smem_bytes<64, 128>());
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(nvfp4_gate_up_swiglu_kernel<128, 64, 4, 2, 2, kEmitNvfp4>,
                                gate_up_smem_bytes<128, 64>());
}

} // namespace

warp_status_t nvfp4_gate_up_swiglu_prepare() noexcept {
    if (const warp_status_t st = prepare_variant<false>(); st != WARP_OK) {
        return st;
    }
    return prepare_variant<true>();
}

warp_status_t nvfp4_gate_up_swiglu_bf16(const uint8_t* a_codes, const uint8_t* a_scales_ue4m3,
                                        const uint8_t* w_gate_up_codes,
                                        const uint8_t* w_gate_up_scales_ue4m3,
                                        const float* alpha_dev, __nv_bfloat16* out_bf16,
                                        int64_t rows, int64_t ffn_dim, int64_t k_dim,
                                        cudaStream_t stream) noexcept {
    return dispatch_gate_up<false>(a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3,
                                   alpha_dev, out_bf16, nullptr, nullptr, nullptr, nullptr, 0.0F,
                                   0.0F, rows, ffn_dim, k_dim, stream);
}

warp_status_t nvfp4_gate_up_swiglu_nvfp4(const uint8_t* a_codes, const uint8_t* a_scales_ue4m3,
                                         const uint8_t* w_gate_up_codes,
                                         const uint8_t* w_gate_up_scales_ue4m3,
                                         const float* alpha_dev, uint8_t* out_codes_e2m1,
                                         uint8_t* out_scales_ue4m3, float* out_global_scale,
                                         float* out_alpha, float down_weight_global_scale,
                                         float fixed_global_scale, int64_t rows, int64_t ffn_dim,
                                         int64_t k_dim, cudaStream_t stream) noexcept {
    return dispatch_gate_up<true>(a_codes, a_scales_ue4m3, w_gate_up_codes, w_gate_up_scales_ue4m3,
                                  alpha_dev, nullptr, out_codes_e2m1, out_scales_ue4m3,
                                  out_global_scale, out_alpha, down_weight_global_scale,
                                  fixed_global_scale, rows, ffn_dim, k_dim, stream);
}

} // namespace warp::kernels
