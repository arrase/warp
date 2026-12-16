#include "warp/kernels/int4_gemm.hpp"

#include "warp/cuda_driver_loader.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

using CuTensorMapEncodeTiledFn = decltype(&::cuTensorMapEncodeTiled);

constexpr int kTileK = 128;
constexpr int kTileN64 = 64;
constexpr int kGroupSize = 32;
constexpr int kSwizzleGroup = 8;
constexpr size_t kMaxCachedDevices = 64U;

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

[[nodiscard]] warp_status_t current_sm_count(int& sm_count_out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return WARP_ERR_CUDA;
    }
    static std::array<std::atomic<int>, kMaxCachedDevices> cache{};
    const auto dev_idx = static_cast<size_t>(dev);
    if (dev_idx < cache.size()) {
        const int cached = cache[dev_idx].load(std::memory_order_relaxed);
        if (cached > 0) {
            sm_count_out = cached;
            return WARP_OK;
        }
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sm_count <= 0) {
        return WARP_ERR_CUDA;
    }
    if (dev_idx < cache.size()) {
        cache[dev_idx].store(sm_count, std::memory_order_relaxed);
    }
    sm_count_out = sm_count;
    return WARP_OK;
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

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) noexcept {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t addr) noexcept {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int& d0, int& d1, int& d2, int& d3, uint32_t a0,
                                                uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                uint32_t b1) noexcept {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

struct W4A8Args {
    CUtensorMap tm_act;
    CUtensorMap tm_wt;
    CUtensorMap tm_asc;
    CUtensorMap tm_wsc;
    const float* act_scales; // Used only when K % 128 != 0 (no __restrict__ for PDL ordering)
    __nv_bfloat16* out_bf16;
    int m;
    int n;
    int k_groups;
    int k_tiles;
    int tok_tiles;
    int row_tiles;
};

template <int kBT, int kBR, int kStages, bool kKAligned128>
constexpr size_t w4a8_smem_bytes() noexcept {
    constexpr size_t kN64 = static_cast<size_t>(kBR / kTileN64);
    constexpr size_t kActBytes = static_cast<size_t>(kBT) * static_cast<size_t>(kTileK);
    constexpr size_t kWtBytes = static_cast<size_t>(kBR) * static_cast<size_t>(kTileK / 2);
    constexpr size_t kAscBytes =
        kKAligned128 ? (static_cast<size_t>(kBT) * 4U * sizeof(float)) : 0U;
    constexpr size_t kWscBytes = kN64 * 4U * static_cast<size_t>(kTileN64) * sizeof(uint16_t);
    return (static_cast<size_t>(kStages) * (kActBytes + kWtBytes + kAscBytes + kWscBytes)) +
           (2U * static_cast<size_t>(kStages) * sizeof(uint64_t)) + 128U;
}

// Warp-specialized pure-2D-TMA W4A8 kernel (Gate B winner: SWAR signed unpack + I2F rescale;
// non-persistent schedules: 128x128 8+1 WS ST=3, single-wave 64x128 4+1 WS ST=4 (>51.2 KiB SMEM
// enforcing 1 CTA/SM), and multi-wave 64x128 4+1 WS ST=2; 0 stack, 0 spills).
// All tile shapes accumulate K in identical sequential G32 order for bit-exact chunk invariance.
template <int kBT, int kBR, int kStages, int kWT, int kWR, int kMinBlocks, bool kPersistent,
          bool kKAligned128>
__global__ void __launch_bounds__((kWT * kWR + 1) * 32, kMinBlocks)
    w4a8_tma_ws_kernel(const __grid_constant__ W4A8Args p) {
    pdl_wait();

    constexpr int kWtok = kBT / kWT;
    constexpr int kWrow = kBR / kWR;
    constexpr int kMT = kWtok / 16;
    constexpr int kMR = kWrow / 8;
    constexpr int kN64 = kBR / kTileN64;

    constexpr uint32_t kActSz = static_cast<uint32_t>(kBT * kTileK);
    constexpr uint32_t kWtSz = static_cast<uint32_t>(kBR * (kTileK / 2));
    constexpr uint32_t kAscSz = kKAligned128 ? static_cast<uint32_t>(kBT * 4 * 4) : 0U;
    constexpr uint32_t kWscSz = static_cast<uint32_t>(kN64 * 4 * kTileN64 * 2);

    extern __shared__ __align__(128) uint8_t raw[];
    const uint32_t base_s = smem_u32(raw);
    const uint32_t act_base = base_s;
    const uint32_t wt_base = act_base + (static_cast<uint32_t>(kStages) * kActSz);
    const uint32_t asc_base = wt_base + (static_cast<uint32_t>(kStages) * kWtSz);
    const uint32_t wsc_base = asc_base + (static_cast<uint32_t>(kStages) * kAscSz);
    const uint32_t full_base = wsc_base + (static_cast<uint32_t>(kStages) * kWscSz);
    const uint32_t empty_base = full_base + (static_cast<uint32_t>(kStages) * 8U);

    if (threadIdx.x == 0U) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full_base + static_cast<uint32_t>(s * 8), 1U);
            mbar_init(empty_base + static_cast<uint32_t>(s * 8), static_cast<uint32_t>(kWT * kWR));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    const int total_tiles = p.tok_tiles * p.row_tiles;
    const auto decode_tile = [&](int idx, int& tok0, int& row0) {
        const int gsz = kSwizzleGroup * p.tok_tiles;
        const int grp = idx / gsz;
        const int rem = idx - (grp * gsz);
        const int rg = ((grp + 1) * kSwizzleGroup <= p.row_tiles)
                           ? kSwizzleGroup
                           : (p.row_tiles - (grp * kSwizzleGroup));
        row0 = ((grp * kSwizzleGroup) + (rem % rg)) * kBR;
        tok0 = (rem / rg) * kBT;
    };

    if (threadIdx.x < 32U) {
        if (threadIdx.x == 0U) {
            int st = 0;
            uint32_t empty_ph = 1U;
            constexpr uint32_t kTxBytes = kActSz + kWtSz + kAscSz + kWscSz;
            const int start_tile = static_cast<int>(blockIdx.x);
            const int step = kPersistent ? static_cast<int>(gridDim.x) : total_tiles;
            for (int tile = start_tile; tile < total_tiles; tile += step) {
                int tok0 = 0;
                int row0 = 0;
                decode_tile(tile, tok0, row0);
                const int n64_0 = row0 >> 6;
                for (int kt = 0; kt < p.k_tiles; ++kt) {
                    const uint32_t fb = full_base + static_cast<uint32_t>(st * 8);
                    const uint32_t eb = empty_base + static_cast<uint32_t>(st * 8);
                    mbar_wait_parity(eb, empty_ph);
                    mbar_expect_tx(fb, kTxBytes);
                    tma_load_2d(act_base + (static_cast<uint32_t>(st) * kActSz), &p.tm_act,
                                kt * kTileK, tok0, fb);
                    tma_load_2d(wt_base + (static_cast<uint32_t>(st) * kWtSz), &p.tm_wt,
                                kt * (kTileK / 2), row0, fb);
                    if constexpr (kKAligned128) {
                        tma_load_2d(asc_base + (static_cast<uint32_t>(st) * kAscSz), &p.tm_asc,
                                    kt * 16, tok0, fb);
                    }
                    const uint32_t wd = wsc_base + (static_cast<uint32_t>(st) * kWscSz);
#pragma unroll
                    for (int nb = 0; nb < kN64; ++nb) {
                        tma_load_2d(wd + static_cast<uint32_t>(nb * 4 * kTileN64 * 2), &p.tm_wsc, 0,
                                    ((n64_0 + nb) * p.k_groups) + (kt * 4), fb);
                    }
                    ++st;
                    if (st == kStages) {
                        st = 0;
                        empty_ph ^= 1U;
                    }
                }
            }
        }
        return;
    }

    const int tid = static_cast<int>(threadIdx.x) - 32;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk = warp / kWR;
    const int wrw = warp % kWR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int w_row = (lane & 7) + (am << 3);
    const int g = lane >> 2;
    const int c2 = 2 * (lane & 3);
    const int t_off = (wtk * kWtok) + g;
    const int wn_blk = (wrw * kWrow) >> 6;
    const int wn_off = ((wrw * kWrow) & 63) + c2;

    const uint32_t w_base_off = static_cast<uint32_t>(((wrw * kWrow) + w_row) * 64);
    const uint32_t w_swz_xor = static_cast<uint32_t>(((((wrw * kWrow) + w_row) >> 1) & 3) << 4);
    const uint32_t a_swz_xor = static_cast<uint32_t>((((wtk * kWtok) + a_row) & 7) << 4);
    const uint32_t a_base_off = static_cast<uint32_t>(((wtk * kWtok) + a_row) * 128);
    const auto* asc_ptr0 = reinterpret_cast<const float*>(raw + (asc_base - base_s));
    const auto* wsc_ptr0 =
        reinterpret_cast<const uint16_t*>(raw + (wsc_base - base_s)) + (wn_blk * 4 * 64) + wn_off;

    int st = 0;
    uint32_t ph = 0U;
    const int start_tile = static_cast<int>(blockIdx.x);
    const int step = kPersistent ? static_cast<int>(gridDim.x) : total_tiles;

    for (int tile = start_tile; tile < total_tiles; tile += step) {
        int tok0 = 0;
        int row0 = 0;
        decode_tile(tile, tok0, row0);

        float acc[kMT][kMR][4];
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (int mr = 0; mr < kMR; ++mr) {
                acc[mt][mr][0] = 0.0F;
                acc[mt][mr][1] = 0.0F;
                acc[mt][mr][2] = 0.0F;
                acc[mt][mr][3] = 0.0F;
            }
        }

        for (int kt = 0; kt < p.k_tiles; ++kt) {
            mbar_wait_parity(full_base + static_cast<uint32_t>(st * 8), ph);

            const uint32_t as_st = act_base + (static_cast<uint32_t>(st) * kActSz) + a_base_off;
            const uint32_t ws_st = wt_base + (static_cast<uint32_t>(st) * kWtSz) + w_base_off;
            const float* a_sc = asc_ptr0 + (st * kBT * 4);
            const uint16_t* w_sc = wsc_ptr0 + (st * kN64 * 4 * 64);
            const int ks_end =
                kKAligned128 ? 4 : ((kt + 1 < p.k_tiles) ? 4 : (p.k_groups - (kt * 4)));

            uint32_t wraw[4];
            ldmatrix_x4(wraw[0], wraw[1], wraw[2], wraw[3], ws_st + (0U ^ w_swz_xor));

#pragma unroll 1
            for (int ks = 0; ks < ks_end; ++ks) {
                uint32_t b0[kMR];
                uint32_t b1[kMR];
#pragma unroll
                for (int mr = 0; mr < kMR; ++mr) {
                    const uint32_t rw = wraw[mr];
                    b0[mr] = ((rw & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U;
                    b1[mr] = (((rw >> 4U) & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U;
                }
                if (ks + 1 < ks_end) {
                    ldmatrix_x4(wraw[0], wraw[1], wraw[2], wraw[3],
                                ws_st + (static_cast<uint32_t>((ks + 1) * 16) ^ w_swz_xor));
                }

                float2 db[kMR];
                const uint16_t* wr = w_sc + (ks * 64);
#pragma unroll
                for (int mr = 0; mr < kMR; ++mr) {
                    db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + (mr * 8)));
                }

                const uint32_t a_col_swz = static_cast<uint32_t>((ks * 32) + a_col) ^ a_swz_xor;
                uint32_t af[2][4];
                ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], as_st + a_col_swz);

#pragma unroll
                for (int mt = 0; mt < kMT; ++mt) {
                    const int asl = mt & 1;
                    if (mt < kMT - 1) {
                        ldmatrix_x4(af[asl ^ 1][0], af[asl ^ 1][1], af[asl ^ 1][2], af[asl ^ 1][3],
                                    as_st + static_cast<uint32_t>((mt + 1) * 16 * 128) + a_col_swz);
                    }
                    const int tk0 = t_off + (mt * 16);
                    float da0 = 0.0F;
                    float da1 = 0.0F;
                    if constexpr (kKAligned128) {
                        da0 = a_sc[(tk0 * 4) + ks];
                        da1 = a_sc[((tk0 + 8) * 4) + ks];
                    } else {
                        const int kg = (kt * 4) + ks;
                        const int gr0 = tok0 + tk0;
                        const int gr1 = gr0 + 8;
                        if (gr0 < p.m) {
                            da0 = p.act_scales[(static_cast<size_t>(gr0) *
                                                static_cast<size_t>(p.k_groups)) +
                                               static_cast<size_t>(kg)];
                        }
                        if (gr1 < p.m) {
                            da1 = p.act_scales[(static_cast<size_t>(gr1) *
                                                static_cast<size_t>(p.k_groups)) +
                                               static_cast<size_t>(kg)];
                        }
                    }

                    int d0[2];
                    int d1[2];
                    int d2[2];
                    int d3[2];
                    mma_m16n8k32_s8(d0[0], d1[0], d2[0], d3[0], af[asl][0], af[asl][1], af[asl][2],
                                    af[asl][3], b0[0], b1[0]);
#pragma unroll
                    for (int mr = 0; mr < kMR; ++mr) {
                        const int cur = mr & 1;
                        if (mr + 1 < kMR) {
                            mma_m16n8k32_s8(d0[cur ^ 1], d1[cur ^ 1], d2[cur ^ 1], d3[cur ^ 1],
                                            af[asl][0], af[asl][1], af[asl][2], af[asl][3],
                                            b0[mr + 1], b1[mr + 1]);
                        }
                        const float s00 = da0 * db[mr].x;
                        const float s01 = da0 * db[mr].y;
                        const float s10 = da1 * db[mr].x;
                        const float s11 = da1 * db[mr].y;
                        acc[mt][mr][0] = fmaf(__int2float_rn(d0[cur]), s00, acc[mt][mr][0]);
                        acc[mt][mr][1] = fmaf(__int2float_rn(d1[cur]), s01, acc[mt][mr][1]);
                        acc[mt][mr][2] = fmaf(__int2float_rn(d2[cur]), s10, acc[mt][mr][2]);
                        acc[mt][mr][3] = fmaf(__int2float_rn(d3[cur]), s11, acc[mt][mr][3]);
                    }
                }
            }

            // Order all 32 lanes' trailing LDSM/LDS reads before lane 0 releases stage `st` to TMA.
            __syncwarp();
            if (lane == 0) {
                mbar_arrive(empty_base + static_cast<uint32_t>(st * 8));
            }
            ++st;
            if (st == kStages) {
                st = 0;
                ph ^= 1U;
            }
        }

#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int r0 = tok0 + t_off + (mt * 16);
            const int r1 = r0 + 8;
#pragma unroll
            for (int mr = 0; mr < kMR; ++mr) {
                const int c = row0 + (wrw * kWrow) + (mr * 8) + c2;
                if (c < p.n) {
                    if (r0 < p.m) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            p.out_bf16 + (static_cast<size_t>(r0) * static_cast<size_t>(p.n)) + c) =
                            __floats2bfloat162_rn(acc[mt][mr][0], acc[mt][mr][1]);
                    }
                    if (r1 < p.m) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            p.out_bf16 + (static_cast<size_t>(r1) * static_cast<size_t>(p.n)) + c) =
                            __floats2bfloat162_rn(acc[mt][mr][2], acc[mt][mr][3]);
                    }
                }
            }
        }
    }

    pdl_launch_dependents();
}

template <int kBT, int kBR, int kStages, int kWT, int kWR, int kMinBlocks, bool kPersistent,
          bool kKAligned128>
[[nodiscard]] warp_status_t
dispatch_w4a8_ws(CuTensorMapEncodeTiledFn encode_fn, const int8_t* act_codes,
                 const float* act_scales, const uint8_t* w_codes, const uint16_t* w_scales,
                 __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k, int sm_count,
                 cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const int64_t k_groups = k / static_cast<int64_t>(kGroupSize);
    const int64_t k_tiles = ceil_div_i64(k, static_cast<int64_t>(kTileK));
    const int64_t tok_tiles = ceil_div_i64(m, static_cast<int64_t>(kBT));
    const int64_t row_tiles = ceil_div_i64(n, static_cast<int64_t>(kBR));
    const int64_t total_tiles = tok_tiles * row_tiles;
    if (k_tiles > kMaxDim || tok_tiles > kMaxDim || row_tiles > kMaxDim || total_tiles > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    W4A8Args args{};
    const bool ok_act = encode_tma_2d(encode_fn, &args.tm_act, act_codes, static_cast<uint64_t>(k),
                                      static_cast<uint64_t>(m), static_cast<uint64_t>(k),
                                      static_cast<uint32_t>(kTileK), static_cast<uint32_t>(kBT),
                                      CU_TENSOR_MAP_SWIZZLE_128B);
    const bool ok_wt = encode_tma_2d(encode_fn, &args.tm_wt, w_codes, static_cast<uint64_t>(k / 2),
                                     static_cast<uint64_t>(n), static_cast<uint64_t>(k / 2),
                                     static_cast<uint32_t>(kTileK / 2), static_cast<uint32_t>(kBR),
                                     CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok_wsc = encode_tma_2d(encode_fn, &args.tm_wsc, w_scales, 128ULL,
                                      static_cast<uint64_t>(n / static_cast<int64_t>(kTileN64)) *
                                          static_cast<uint64_t>(k_groups),
                                      128ULL, 128U, 4U, CU_TENSOR_MAP_SWIZZLE_NONE);
    bool ok_asc = true;
    if constexpr (kKAligned128) {
        const auto asc_row_bytes = static_cast<uint64_t>(k_groups) * sizeof(float);
        ok_asc = encode_tma_2d(encode_fn, &args.tm_asc, act_scales, asc_row_bytes,
                               static_cast<uint64_t>(m), asc_row_bytes, 16U,
                               static_cast<uint32_t>(kBT), CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    if (!ok_act || !ok_wt || !ok_wsc || !ok_asc) {
        return WARP_ERR_CUDA;
    }

    args.act_scales = act_scales;
    args.out_bf16 = out_bf16;
    args.m = static_cast<int>(m);
    args.n = static_cast<int>(n);
    args.k_groups = static_cast<int>(k_groups);
    args.k_tiles = static_cast<int>(k_tiles);
    args.tok_tiles = static_cast<int>(tok_tiles);
    args.row_tiles = static_cast<int>(row_tiles);

    const int64_t grid_blocks =
        kPersistent ? std::min(static_cast<int64_t>(sm_count) * kMinBlocks, total_tiles)
                    : total_tiles;
    constexpr size_t kSmem = w4a8_smem_bytes<kBT, kBR, kStages, kKAligned128>();
    constexpr uint32_t kThreads = static_cast<uint32_t>((kWT * kWR + 1) * 32);

    return launch_pdl(
        w4a8_tma_ws_kernel<kBT, kBR, kStages, kWT, kWR, kMinBlocks, kPersistent, kKAligned128>,
        dim3(static_cast<uint32_t>(grid_blocks)), dim3(kThreads), kSmem, stream, args);
}

template <bool kKAligned128>
[[nodiscard]] warp_status_t
dispatch_w4a8_schedule(CuTensorMapEncodeTiledFn encode_fn, const int8_t* act_codes,
                       const float* act_scales, const uint8_t* w_codes, const uint16_t* w_scales,
                       __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k, int sm_count,
                       cudaStream_t stream) noexcept {
    const int64_t sm = static_cast<int64_t>(sm_count);
    const int64_t tiles_128 = ceil_div_i64(m, 128LL) * ceil_div_i64(n, 128LL);
    const int64_t tiles_64 = ceil_div_i64(m, 64LL) * ceil_div_i64(n, 128LL);
    if constexpr (kKAligned128) {
        if (m > 64LL && tiles_128 >= 6LL * sm) {
            return dispatch_w4a8_ws<128, 128, 3, 2, 4, 1, false, true>(
                encode_fn, act_codes, act_scales, w_codes, w_scales, out_bf16, m, n, k, sm_count,
                stream);
        }
    }
    if (tiles_64 <= sm) {
        return dispatch_w4a8_ws<64, 128, 4, 1, 4, 1, false, kKAligned128>(
            encode_fn, act_codes, act_scales, w_codes, w_scales, out_bf16, m, n, k, sm_count,
            stream);
    }
    return dispatch_w4a8_ws<64, 128, 2, 1, 4, 2, false, kKAligned128>(
        encode_fn, act_codes, act_scales, w_codes, w_scales, out_bf16, m, n, k, sm_count, stream);
}

} // namespace

warp_status_t w4a8_tma_gemm_bf16(const int8_t* act_codes, const float* act_scales,
                                 const uint8_t* w_codes, const uint16_t* w_scales,
                                 __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k,
                                 cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (act_codes == nullptr || act_scales == nullptr || w_codes == nullptr ||
        w_scales == nullptr || out_bf16 == nullptr || m <= 0LL || n <= 0LL || k <= 0LL ||
        (n % kInt4GemmRowAlign) != 0LL || (k % kInt4GemmKAlign) != 0LL || m > kMaxDim ||
        n > kMaxDim || k > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(act_codes, kTmaBaseAlignBytes) || !is_aligned(act_scales, kTmaBaseAlignBytes) ||
        !is_aligned(w_codes, kTmaBaseAlignBytes) || !is_aligned(w_scales, kTmaBaseAlignBytes) ||
        !is_aligned(out_bf16, sizeof(__nv_bfloat162))) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t wsc_rows =
        (n / static_cast<int64_t>(kTileN64)) * (k / static_cast<int64_t>(kGroupSize));
    if (wsc_rows > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    const CuTensorMapEncodeTiledFn encode_fn = resolve_tma_encode();
    if (encode_fn == nullptr) {
        return WARP_ERR_CUDA;
    }

    int sm_count = 0;
    if (const warp_status_t sm_st = current_sm_count(sm_count); sm_st != WARP_OK) {
        return sm_st;
    }

    if ((k % static_cast<int64_t>(kTileK)) != 0LL) {
        return dispatch_w4a8_schedule<false>(encode_fn, act_codes, act_scales, w_codes, w_scales,
                                             out_bf16, m, n, k, sm_count, stream);
    }
    return dispatch_w4a8_schedule<true>(encode_fn, act_codes, act_scales, w_codes, w_scales,
                                        out_bf16, m, n, k, sm_count, stream);
}

} // namespace warp::kernels
