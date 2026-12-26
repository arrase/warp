#include "warp/kernels/moe_int4_gemm.hpp"

#include "warp/cuda_driver_loader.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace warp::kernels {
namespace {

using CuTensorMapEncodeTiledFn = decltype(&::cuTensorMapEncodeTiled);

constexpr int kBlockM = kMoeDefaultPrefillBlockM; // 64
constexpr int kTileK = 128;
constexpr int kTileN64 = 64;
constexpr int kTileBR = 128;
constexpr int kGroupSize = 32;
constexpr int kComputeWarps = 4;
constexpr int kTotalThreads = (kComputeWarps + 1) * 32; // 160 = 1 TMA warp + 4 compute warps
constexpr int kQuantThreads = 256;
constexpr int kQuantGroupsPerBlock = 64; // 4 threads per G32 group
constexpr int kQuantRowsPerChunk = 16;
constexpr int kQuantRowChunks = kBlockM / kQuantRowsPerChunk; // 4
constexpr int kEpiStride = 68; // 16 B-aligned float4 stride, zero bank conflicts
constexpr size_t kMaxCachedDevices = 64U;
constexpr int64_t kMaxGridY = 65535LL;

enum class W4A8GroupedMode : uint8_t {
    GateUpFusedGeGluQ8 = 0U,
    GateUpFusedSwiGluQ8 = 1U,
    DownScatter = 2U,
};

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] constexpr int64_t ceil_div_i64(int64_t num, int64_t den) noexcept {
    return (num + den - 1LL) / den;
}

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_u64(uint64_t val, uint64_t align) noexcept {
    return (val & (align - 1ULL)) == 0ULL;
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

[[nodiscard]] bool encode_single_expert_tma(CuTensorMapEncodeTiledFn encode_fn,
                                            const uint8_t* blob_base,
                                            const MoeInt4ExpertWeights& offsets,
                                            int64_t hidden_size, int64_t intermediate_size,
                                            MoeInt4SlotTmaDescs& out) noexcept {
    const auto h = static_cast<uint64_t>(hidden_size);
    const auto inter = static_cast<uint64_t>(intermediate_size);
    const uint64_t h_groups = h / static_cast<uint64_t>(kGroupSize);
    const uint64_t i_groups = inter / static_cast<uint64_t>(kGroupSize);
    const uint64_t gu_wsc_rows = ((inter * 2ULL) / static_cast<uint64_t>(kTileN64)) * h_groups;
    const uint64_t dn_wsc_rows = (h / static_cast<uint64_t>(kTileN64)) * i_groups;

    // Box [64, 64] SWIZZLE_64B serves both Pass 1 (gate [0..63] + up [0..63]) and Pass 2 down
    // (128 rows as two stacked 64-row boxes with identical SMEM swizzle layout).
    const bool ok_gu_wt =
        encode_tma_2d(encode_fn, &out.gu_wt, blob_base + offsets.gate_codes_offset, h / 2ULL,
                      inter * 2ULL, h / 2ULL, static_cast<uint32_t>(kTileK / 2),
                      static_cast<uint32_t>(kTileN64), CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok_gu_wsc =
        encode_tma_2d(encode_fn, &out.gu_wsc, blob_base + offsets.gate_scales_offset, 128ULL,
                      gu_wsc_rows, 128ULL, 128U, 4U, CU_TENSOR_MAP_SWIZZLE_NONE);
    const bool ok_dn_wt =
        encode_tma_2d(encode_fn, &out.dn_wt, blob_base + offsets.down_codes_offset, inter / 2ULL, h,
                      inter / 2ULL, static_cast<uint32_t>(kTileK / 2),
                      static_cast<uint32_t>(kTileN64), CU_TENSOR_MAP_SWIZZLE_64B);
    const bool ok_dn_wsc =
        encode_tma_2d(encode_fn, &out.dn_wsc, blob_base + offsets.down_scales_offset, 128ULL,
                      dn_wsc_rows, 128ULL, 128U, 4U, CU_TENSOR_MAP_SWIZZLE_NONE);
    return ok_gu_wt && ok_gu_wsc && ok_dn_wt && ok_dn_wsc;
}

[[nodiscard]] constexpr bool is_valid_moe_activation(MoeActivation act) noexcept {
    return act == MoeActivation::GeGlu || act == MoeActivation::SwiGlu;
}

[[nodiscard]] constexpr bool is_valid_moe_expert_filter(MoeExpertFilter filter) noexcept {
    return filter == MoeExpertFilter::AllResident || filter == MoeExpertFilter::SmallOnly ||
           filter == MoeExpertFilter::LargeOnly;
}

[[nodiscard]] bool valid_contiguous_tma_offsets(const MoeInt4ExpertWeights& offsets,
                                                int64_t hidden_size,
                                                int64_t intermediate_size) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (hidden_size <= 0LL || intermediate_size <= 0LL || hidden_size > kMaxI32 ||
        intermediate_size > (kMaxI32 / 2LL) || (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL) {
        return false;
    }
    const auto h = static_cast<uint64_t>(hidden_size);
    const auto inter = static_cast<uint64_t>(intermediate_size);
    const uint64_t gu_wsc_rows = ((inter * 2ULL) / static_cast<uint64_t>(kTileN64)) *
                                 (h / static_cast<uint64_t>(kGroupSize));
    const uint64_t dn_wsc_rows =
        (h / static_cast<uint64_t>(kTileN64)) * (inter / static_cast<uint64_t>(kGroupSize));
    if (gu_wsc_rows > static_cast<uint64_t>(kMaxI32) ||
        dn_wsc_rows > static_cast<uint64_t>(kMaxI32)) {
        return false;
    }
    const uint64_t gate_codes_bytes = inter * (h / 2ULL);
    const uint64_t gate_scales_bytes = inter * (h / 32ULL) * sizeof(uint16_t);
    if (offsets.up_codes_offset != (offsets.gate_codes_offset + gate_codes_bytes) ||
        offsets.up_scales_offset != (offsets.gate_scales_offset + gate_scales_bytes)) {
        return false;
    }
    return is_aligned_u64(offsets.gate_codes_offset, kTmaBaseAlignBytes) &&
           is_aligned_u64(offsets.gate_scales_offset, kTmaBaseAlignBytes) &&
           is_aligned_u64(offsets.down_codes_offset, kTmaBaseAlignBytes) &&
           is_aligned_u64(offsets.down_scales_offset, kTmaBaseAlignBytes);
}

[[nodiscard]] bool valid_grouped_ws(const MoeAlignWorkspace& ws) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    return ws.sorted_token_ids != nullptr && ws.expert_counts != nullptr &&
           ws.d_num_m_blocks != nullptr && ws.d_tile_expert_ids != nullptr &&
           ws.d_tile_m_counts != nullptr && is_aligned(ws.sorted_token_ids, alignof(int32_t)) &&
           is_aligned(ws.expert_counts, alignof(int32_t)) &&
           is_aligned(ws.d_num_m_blocks, alignof(int32_t)) &&
           is_aligned(ws.d_tile_expert_ids, alignof(int32_t)) &&
           is_aligned(ws.d_tile_m_counts, alignof(int32_t)) && ws.max_m_blocks > 0LL &&
           ws.max_padded_tokens > 0LL && ws.max_padded_tokens <= kMaxI32;
}

[[nodiscard]] bool valid_filter_switch(MoeExpertFilter filter, int64_t m_e_switch) noexcept {
    if (!is_valid_moe_expert_filter(filter)) {
        return false;
    }
    if (filter == MoeExpertFilter::AllResident) {
        return true;
    }
    return m_e_switch > 0LL &&
           m_e_switch <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
}

__device__ __forceinline__ bool expert_passes_filter(int expert_count, uint8_t filter_raw,
                                                     int m_e_switch) noexcept {
    const auto filter = static_cast<MoeExpertFilter>(filter_raw);
    if (filter == MoeExpertFilter::LargeOnly) {
        return expert_count >= m_e_switch;
    }
    if (filter == MoeExpertFilter::SmallOnly) {
        return expert_count > 0 && expert_count < m_e_switch;
    }
    return expert_count > 0;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

template <bool kVec>
__device__ __forceinline__ Float8 load_bf16x8(const __nv_bfloat16* ptr) noexcept {
    if constexpr (kVec) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
    }
    return {make_float4(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]),
                        __bfloat162float(ptr[2]), __bfloat162float(ptr[3])),
            make_float4(__bfloat162float(ptr[4]), __bfloat162float(ptr[5]),
                        __bfloat162float(ptr[6]), __bfloat162float(ptr[7]))};
}

__device__ __forceinline__ float gelu_pytorch_tanh_f32(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCubicCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * fmaf(kCubicCoeff * (g * g), g, g);
    if (inner < 0.0F) {
        return g / (1.0F + expf(-2.0F * inner));
    }
    return 0.5F * g * (1.0F + tanhf(inner));
}

__device__ __forceinline__ float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-g));
    }
    const float e = expf(g);
    return __fdiv_rn(g * e, 1.0F + e);
}

template <MoeActivation kAct>
__device__ __forceinline__ float apply_moe_activation(float g, float u) noexcept {
    if constexpr (kAct == MoeActivation::GeGlu) {
        return gelu_pytorch_tanh_f32(g) * u;
    }
    return silu_f32(g) * u;
}

__device__ __forceinline__ int32_t quantize_q8_elem(float v, float d) noexcept {
    if (d == 0.0F) {
        return 0;
    }
    const int32_t q = __float2int_rn(__fdiv_rn(v, d));
    return max(-127, min(127, q));
}

__device__ __forceinline__ uint32_t pack_i8x4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    return (static_cast<uint32_t>(a) & 0xFFU) | ((static_cast<uint32_t>(b) & 0xFFU) << 8U) |
           ((static_cast<uint32_t>(c) & 0xFFU) << 16U) |
           ((static_cast<uint32_t>(d) & 0xFFU) << 24U);
}

__device__ __forceinline__ void quantize_and_store_q8_quad(Float8 v, int sub_lane, bool active,
                                                           int8_t* codes_out, float* scales_out,
                                                           int64_t group_idx) noexcept {
    float amax =
        fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
              fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    const float d = __fdiv_rn(amax, 127.0F);
    const int32_t q0 = quantize_q8_elem(v.lo.x, d);
    const int32_t q1 = quantize_q8_elem(v.lo.y, d);
    const int32_t q2 = quantize_q8_elem(v.lo.z, d);
    const int32_t q3 = quantize_q8_elem(v.lo.w, d);
    const int32_t q4 = quantize_q8_elem(v.hi.x, d);
    const int32_t q5 = quantize_q8_elem(v.hi.y, d);
    const int32_t q6 = quantize_q8_elem(v.hi.z, d);
    const int32_t q7 = quantize_q8_elem(v.hi.w, d);

    if (active) {
        const uint32_t even_word = pack_i8x4(q0, q2, q4, q6);
        const uint32_t odd_word = pack_i8x4(q1, q3, q5, q7);
        int8_t* group_codes = codes_out + (static_cast<size_t>(group_idx) * 32U);
        const size_t lane_off = static_cast<size_t>(sub_lane) * 4U;
        *reinterpret_cast<uint32_t*>(group_codes + lane_off) = even_word;
        *reinterpret_cast<uint32_t*>(group_codes + 16U + lane_off) = odd_word;
        if (sub_lane == 0) {
            scales_out[group_idx] = d;
        }
    }
}

// Fused token gather + G32 even/odd symmetric INT8 quantization into block-padded layout.
// Zero-fills padded tail rows [m_cnt .. 64) for active blocks so TMA loads stay initcheck-clean.
template <bool kVec>
__global__ void __launch_bounds__(kQuantThreads)
    moe_permute_act_q8_g32_kernel(const __nv_bfloat16* x_bf16, MoeAlignWorkspace ws,
                                  int8_t* codes_out, float* scales_out, int hidden_size, int top_k,
                                  uint8_t filter_raw, int m_e_switch) {
    pdl_wait();

    const int b = static_cast<int>(blockIdx.x);
    if (b >= *ws.d_num_m_blocks) {
        pdl_launch_dependents();
        return;
    }
    const int expert_id = ws.d_tile_expert_ids[b];
    if (!expert_passes_filter(ws.expert_counts[expert_id], filter_raw, m_e_switch)) {
        pdl_launch_dependents();
        return;
    }

    const int m_cnt = ws.d_tile_m_counts[b];
    const int tok0 = b * kBlockM;
    const int row_start = static_cast<int>(blockIdx.y) * kQuantRowsPerChunk;

    __shared__ int32_t s_src_tok[kQuantRowsPerChunk];
    if (threadIdx.x < static_cast<uint32_t>(kQuantRowsPerChunk)) {
        const int lr = row_start + static_cast<int>(threadIdx.x);
        s_src_tok[threadIdx.x] = (lr < m_cnt) ? (ws.sorted_token_ids[tok0 + lr] / top_k) : -1;
    }
    __syncthreads();

    const int h_groups = hidden_size / kGroupSize;
    const int total_chunk_groups = kQuantRowsPerChunk * h_groups;
    const int padded_chunk_groups =
        ((total_chunk_groups + kQuantGroupsPerBlock - 1) / kQuantGroupsPerBlock) *
        kQuantGroupsPerBlock;
    const int sub_lane = static_cast<int>(threadIdx.x & 3U);
    const int group_tid = static_cast<int>(threadIdx.x >> 2U);

    for (int g = group_tid; g < padded_chunk_groups; g += kQuantGroupsPerBlock) {
        const bool active = g < total_chunk_groups;
        int64_t global_group_idx = 0LL;
        Float8 v{};
        if (active) {
            const int r_in_chunk = g / h_groups;
            const int kg = g - (r_in_chunk * h_groups);
            const int src_tok = s_src_tok[r_in_chunk];
            const int global_row = tok0 + row_start + r_in_chunk;
            global_group_idx = (static_cast<int64_t>(global_row) * static_cast<int64_t>(h_groups)) +
                               static_cast<int64_t>(kg);
            if (src_tok >= 0) {
                const size_t x_off =
                    (static_cast<size_t>(src_tok) * static_cast<size_t>(hidden_size)) +
                    (static_cast<size_t>(kg) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
                v = load_bf16x8<kVec>(x_bf16 + x_off);
            }
        }
        quantize_and_store_q8_quad(v, sub_lane, active, codes_out, scales_out, global_group_idx);
    }

    pdl_launch_dependents();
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

struct GroupedW4A8Args {
    CUtensorMap tm_act;
    CUtensorMap tm_asc;
    const float* act_scales; // Used when !kKAligned128 (no __restrict__ for PDL ordering)
    const MoeInt4SlotTmaDescs* d_tma_table;
    const int32_t* d_expert_slot;
    MoeAlignWorkspace ws;
    __nv_bfloat16* out_bf16; // DownScatter: [total_pairs, H]
    int8_t* act2_codes;      // GateUpFused*Q8: [max_padded, I]
    float* act2_scales;      // GateUpFused*Q8: [max_padded, I/32]
    int total_pairs;
    int n;
    int inter;
    int inter_n64;
    int inter_groups;
    int k_groups;
    int k_tiles;
    int m_e_switch;
    uint8_t filter;
    uint8_t tma_indexed_by_expert;
};

template <int kStages, bool kKAligned128> constexpr size_t grouped_w4a8_smem_bytes() noexcept {
    constexpr size_t kN64 = static_cast<size_t>(kTileBR / kTileN64); // 2
    constexpr size_t kActBytes = static_cast<size_t>(kBlockM) * static_cast<size_t>(kTileK);
    constexpr size_t kWtBytes = static_cast<size_t>(kTileBR) * static_cast<size_t>(kTileK / 2);
    constexpr size_t kAscBytes =
        kKAligned128 ? (static_cast<size_t>(kBlockM) * 4U * sizeof(float)) : 0U;
    constexpr size_t kWscBytes = kN64 * 4U * static_cast<size_t>(kTileN64) * sizeof(uint16_t);
    return (static_cast<size_t>(kStages) * (kActBytes + kWtBytes + kAscBytes + kWscBytes)) +
           (2U * static_cast<size_t>(kStages) * sizeof(uint64_t)) +
           (static_cast<size_t>(kBlockM) * sizeof(int32_t)) + 128U;
}

// Warp-specialized 2D-TMA SWIZZLE_64B grouped W4A8 kernel (baseline sm_120, zero sm_120a,
// 0 B stack/spills, Phase 05 Gate B B-U2_SWAR + B-R1_I2F + F16 G32 scales in FP32).
// Serves epilogue-fused Pass 1 (gate_up+act->Q8) and Pass 2 down_proj direct scatter-unpermute.
template <int kStages, int kMinBlocks, bool kKAligned128, W4A8GroupedMode kMode>
__global__ void __launch_bounds__(kTotalThreads, kMinBlocks)
    moe_w4a8_grouped_kernel(const __grid_constant__ GroupedW4A8Args p) {
    pdl_wait();

    constexpr bool kIsFusedQ8 = (kMode == W4A8GroupedMode::GateUpFusedGeGluQ8) ||
                                (kMode == W4A8GroupedMode::GateUpFusedSwiGluQ8);
    constexpr bool kIsDown = (kMode == W4A8GroupedMode::DownScatter);
    constexpr MoeActivation kFusedAct = (kMode == W4A8GroupedMode::GateUpFusedGeGluQ8)
                                            ? MoeActivation::GeGlu
                                            : MoeActivation::SwiGlu;

    const int b = static_cast<int>(blockIdx.y);
    if (b >= *p.ws.d_num_m_blocks) {
        pdl_launch_dependents();
        return;
    }
    const int expert_id = p.ws.d_tile_expert_ids[b];
    if (!expert_passes_filter(p.ws.expert_counts[expert_id], p.filter, p.m_e_switch)) {
        pdl_launch_dependents();
        return;
    }

    const int tok0 = b * kBlockM;
    const int m_cnt = p.ws.d_tile_m_counts[b];
    const int desc_idx =
        (p.tma_indexed_by_expert != 0U)
            ? expert_id
            : ((p.d_expert_slot != nullptr) ? p.d_expert_slot[expert_id] : expert_id);
    const CUtensorMap* wt_desc =
        kIsDown ? &p.d_tma_table[desc_idx].dn_wt : &p.d_tma_table[desc_idx].gu_wt;
    const CUtensorMap* wsc_desc =
        kIsDown ? &p.d_tma_table[desc_idx].dn_wsc : &p.d_tma_table[desc_idx].gu_wsc;

    const int row0 = kIsFusedQ8 ? (static_cast<int>(blockIdx.x) * kTileN64)
                                : (static_cast<int>(blockIdx.x) * kTileBR);
    const int n64_0 =
        kIsFusedQ8 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) * 2);

    constexpr int kMT = kBlockM / 16;              // 4
    constexpr int kWrow = kTileBR / kComputeWarps; // 32
    constexpr int kMR = kWrow / 8;                 // 4
    constexpr int kN64 = kTileBR / kTileN64;       // 2

    constexpr uint32_t kActSz = static_cast<uint32_t>(kBlockM * kTileK);           // 8192
    constexpr uint32_t kWtHalfSz = static_cast<uint32_t>(kTileN64 * (kTileK / 2)); // 4096
    constexpr uint32_t kWtSz = kWtHalfSz * 2U;                                     // 8192
    constexpr uint32_t kAscSz = kKAligned128 ? static_cast<uint32_t>(kBlockM * 4 * 4) : 0U;
    constexpr uint32_t kWscHalfSz = static_cast<uint32_t>(4 * kTileN64 * 2); // 512
    constexpr uint32_t kWscSz = static_cast<uint32_t>(kN64) * kWscHalfSz;    // 1024
    constexpr uint32_t kTxBytes = kActSz + kWtSz + kAscSz + kWscSz;

    constexpr size_t kEpiBytes =
        2U * static_cast<size_t>(kBlockM) * static_cast<size_t>(kEpiStride) * sizeof(float);
    static_assert(static_cast<size_t>(kStages) * (kActSz + kWtSz + kAscSz + kWscSz) >= kEpiBytes,
                  "B1 epilogue SMEM must fit strictly below mbarrier storage");

    // Keep zero static __shared__ arrays so dynamic SMEM `raw[]` starts at SMEM offset 0
    // (1024 B aligned for SWIZZLE_128B activations and 512 B aligned for SWIZZLE_64B weights).
    extern __shared__ __align__(128) uint8_t raw[];
    const uint32_t base_s = smem_u32(raw);
    const uint32_t act_base = base_s;
    const uint32_t wt_base = act_base + (static_cast<uint32_t>(kStages) * kActSz);
    const uint32_t asc_base = wt_base + (static_cast<uint32_t>(kStages) * kWtSz);
    const uint32_t wsc_base = asc_base + (static_cast<uint32_t>(kStages) * kAscSz);
    const uint32_t full_base = wsc_base + (static_cast<uint32_t>(kStages) * kWscSz);
    const uint32_t empty_base = full_base + (static_cast<uint32_t>(kStages) * 8U);
    auto* s_pair = reinterpret_cast<int32_t*>(raw + (empty_base - base_s) +
                                              (static_cast<uint32_t>(kStages) * 8U));

    if constexpr (kIsDown) {
        if (threadIdx.x < static_cast<uint32_t>(kBlockM)) {
            const int r = static_cast<int>(threadIdx.x);
            s_pair[r] = (r < m_cnt) ? p.ws.sorted_token_ids[tok0 + r] : -1;
        }
    }
    if (threadIdx.x == 0U) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full_base + static_cast<uint32_t>(s * 8), 1U);
            mbar_init(empty_base + static_cast<uint32_t>(s * 8),
                      static_cast<uint32_t>(kComputeWarps));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    float acc[kMT][kMR][4];

    if (threadIdx.x < 32U) {
        if (threadIdx.x == 0U) {
            int st = 0;
            uint32_t empty_ph = 1U;
            for (int kt = 0; kt < p.k_tiles; ++kt) {
                const uint32_t fb = full_base + static_cast<uint32_t>(st * 8);
                const uint32_t eb = empty_base + static_cast<uint32_t>(st * 8);
                mbar_wait_parity(eb, empty_ph);
                mbar_expect_tx(fb, kTxBytes);

                tma_load_2d(act_base + (static_cast<uint32_t>(st) * kActSz), &p.tm_act, kt * kTileK,
                            tok0, fb);

                const uint32_t wt_dst = wt_base + (static_cast<uint32_t>(st) * kWtSz);
                tma_load_2d(wt_dst, wt_desc, kt * (kTileK / 2), row0, fb);
                if constexpr (kIsFusedQ8) {
                    tma_load_2d(wt_dst + kWtHalfSz, wt_desc, kt * (kTileK / 2), p.inter + row0, fb);
                } else {
                    tma_load_2d(wt_dst + kWtHalfSz, wt_desc, kt * (kTileK / 2), row0 + kTileN64,
                                fb);
                }

                if constexpr (kKAligned128) {
                    tma_load_2d(asc_base + (static_cast<uint32_t>(st) * kAscSz), &p.tm_asc, kt * 16,
                                tok0, fb);
                }

                const uint32_t wd = wsc_base + (static_cast<uint32_t>(st) * kWscSz);
                tma_load_2d(wd, wsc_desc, 0, (n64_0 * p.k_groups) + (kt * 4), fb);
                if constexpr (kIsFusedQ8) {
                    tma_load_2d(wd + kWscHalfSz, wsc_desc, 0,
                                ((n64_0 + p.inter_n64) * p.k_groups) + (kt * 4), fb);
                } else {
                    tma_load_2d(wd + kWscHalfSz, wsc_desc, 0, ((n64_0 + 1) * p.k_groups) + (kt * 4),
                                fb);
                }

                ++st;
                if (st == kStages) {
                    st = 0;
                    empty_ph ^= 1U;
                }
            }
        }
        if constexpr (!kIsFusedQ8) {
            return;
        }
    } else {
        const int tid = static_cast<int>(threadIdx.x) - 32;
        const int lane = tid & 31;
        const int wrw = tid >> 5; // 0..3
        const int am = lane >> 3;
        const int a_row = (lane & 7) + ((am & 1) << 3);
        const int a_col = (am >> 1) * 16;
        const int w_row = (lane & 7) + (am << 3);
        const int g = lane >> 2;
        const int c2 = 2 * (lane & 3);
        const int t_off = g;
        const int wn_blk = (wrw * kWrow) >> 6;
        const int wn_off = ((wrw * kWrow) & 63) + c2;

        const uint32_t w_base_off = static_cast<uint32_t>(((wrw * kWrow) + w_row) * 64);
        const uint32_t w_swz_xor = static_cast<uint32_t>(((((wrw * kWrow) + w_row) >> 1) & 3) << 4);
        const uint32_t a_swz_xor = static_cast<uint32_t>((a_row & 7) << 4);
        const uint32_t a_base_off = static_cast<uint32_t>(a_row * 128);
        const auto* asc_ptr0 = reinterpret_cast<const float*>(raw + (asc_base - base_s));
        const auto* wsc_ptr0 = reinterpret_cast<const uint16_t*>(raw + (wsc_base - base_s)) +
                               (wn_blk * 4 * 64) + wn_off;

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

        int st = 0;
        uint32_t ph = 0U;
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            mbar_wait_parity(full_base + static_cast<uint32_t>(st * 8), ph);

            const uint32_t as_st = act_base + (static_cast<uint32_t>(st) * kActSz) + a_base_off;
            const uint32_t ws_st = wt_base + (static_cast<uint32_t>(st) * kWtSz) + w_base_off;
            const float* a_sc = asc_ptr0 + (st * kBlockM * 4);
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
                        if (tk0 < m_cnt) {
                            da0 = p.act_scales[(static_cast<size_t>(tok0 + tk0) *
                                                static_cast<size_t>(p.k_groups)) +
                                               static_cast<size_t>(kg)];
                        }
                        if ((tk0 + 8) < m_cnt) {
                            da1 = p.act_scales[(static_cast<size_t>(tok0 + tk0 + 8) *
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

        if constexpr (kIsDown) {
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const int r0_local = t_off + (mt * 16);
                const int r1_local = r0_local + 8;
                const int pair0 = (r0_local < m_cnt) ? s_pair[r0_local] : -1;
                const int pair1 = (r1_local < m_cnt) ? s_pair[r1_local] : -1;
#pragma unroll
                for (int mr = 0; mr < kMR; ++mr) {
                    const int c = row0 + (wrw * kWrow) + (mr * 8) + c2;
                    if (c < p.n) {
                        if (pair0 >= 0 && pair0 < p.total_pairs) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                p.out_bf16 +
                                (static_cast<size_t>(pair0) * static_cast<size_t>(p.n)) + c) =
                                __floats2bfloat162_rn(acc[mt][mr][0], acc[mt][mr][1]);
                        }
                        if (pair1 >= 0 && pair1 < p.total_pairs) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                p.out_bf16 +
                                (static_cast<size_t>(pair1) * static_cast<size_t>(p.n)) + c) =
                                __floats2bfloat162_rn(acc[mt][mr][2], acc[mt][mr][3]);
                        }
                    }
                }
            }
        }
    }

    // Gate B (B1) SMEM epilogue: reuse raw[0..34815] (strictly below mbarrier offsets) to exchange
    // FP32 gate/up accumulators across the 4 compute warps, apply GeGLU/SwiGLU, and write G32 Q8.
    if constexpr (kIsFusedQ8) {
        __syncthreads();

        auto* s_gate = reinterpret_cast<float*>(raw);
        auto* s_up = s_gate + (kBlockM * kEpiStride);

        if (threadIdx.x >= 32U) {
            const int tid = static_cast<int>(threadIdx.x) - 32;
            const int lane = tid & 31;
            const int epi_wrw = tid >> 5;
            const int epi_t_off = lane >> 2;
            const int epi_c2 = 2 * (lane & 3);
            float* dst_buf = (epi_wrw < 2) ? s_gate : s_up;
            const int warp_col_base = (epi_wrw & 1) * kWrow;
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const int r0_local = epi_t_off + (mt * 16);
                const int r1_local = r0_local + 8;
#pragma unroll
                for (int mr = 0; mr < kMR; ++mr) {
                    const int col_local = warp_col_base + (mr * 8) + epi_c2;
                    *reinterpret_cast<float2*>(dst_buf + (r0_local * kEpiStride) + col_local) =
                        make_float2(acc[mt][mr][0], acc[mt][mr][1]);
                    *reinterpret_cast<float2*>(dst_buf + (r1_local * kEpiStride) + col_local) =
                        make_float2(acc[mt][mr][2], acc[mt][mr][3]);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 32U) {
            return;
        }

        const int tid = static_cast<int>(threadIdx.x) - 32;
        const int sub_lane = tid & 3;
        const int group_tid = tid >> 2; // 0..31 (32 G32 groups per pass, 4 passes = 128 groups)
        const int tile_grp0 = row0 >> 5;

#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const int g_local = (pass * 32) + group_tid;
            const int local_row = g_local >> 1;
            const int grp_half = g_local & 1;
            const int col_off = (grp_half * 32) + (sub_lane * 8);
            Float8 v{};
            if (local_row < m_cnt) {
                const float* g_ptr = s_gate + (local_row * kEpiStride) + col_off;
                const float* u_ptr = s_up + (local_row * kEpiStride) + col_off;
                const float4 g_lo = *reinterpret_cast<const float4*>(g_ptr);
                const float4 g_hi = *reinterpret_cast<const float4*>(g_ptr + 4);
                const float4 u_lo = *reinterpret_cast<const float4*>(u_ptr);
                const float4 u_hi = *reinterpret_cast<const float4*>(u_ptr + 4);
                v = {make_float4(apply_moe_activation<kFusedAct>(g_lo.x, u_lo.x),
                                 apply_moe_activation<kFusedAct>(g_lo.y, u_lo.y),
                                 apply_moe_activation<kFusedAct>(g_lo.z, u_lo.z),
                                 apply_moe_activation<kFusedAct>(g_lo.w, u_lo.w)),
                     make_float4(apply_moe_activation<kFusedAct>(g_hi.x, u_hi.x),
                                 apply_moe_activation<kFusedAct>(g_hi.y, u_hi.y),
                                 apply_moe_activation<kFusedAct>(g_hi.z, u_hi.z),
                                 apply_moe_activation<kFusedAct>(g_hi.w, u_hi.w))};
            }
            const int64_t global_group_idx =
                (static_cast<int64_t>(tok0 + local_row) * static_cast<int64_t>(p.inter_groups)) +
                static_cast<int64_t>(tile_grp0 + grp_half);
            quantize_and_store_q8_quad(v, sub_lane, true, p.act2_codes, p.act2_scales,
                                       global_group_idx);
        }
    }

    pdl_launch_dependents();
}

template <W4A8GroupedMode kMode, bool kKAligned128>
[[nodiscard]] warp_status_t
dispatch_grouped_w4a8_kernel(CuTensorMapEncodeTiledFn encode_fn, const int8_t* act_codes,
                             const float* act_scales, const MoeInt4ExpertWeights& weights,
                             const MoeInt4SlotTmaDescs* d_tma_table, bool tma_indexed_by_expert,
                             const MoeAlignWorkspace& ws, __nv_bfloat16* out_bf16,
                             int8_t* act2_codes, float* act2_scales, int64_t total_pairs, int64_t n,
                             int64_t k, int64_t inter, MoeExpertFilter filter, int64_t m_e_switch,
                             int sm_count, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    const int64_t k_groups = k / static_cast<int64_t>(kGroupSize);
    const int64_t k_tiles = ceil_div_i64(k, static_cast<int64_t>(kTileK));
    const int64_t row_tiles = (kMode == W4A8GroupedMode::GateUpFusedGeGluQ8 ||
                               kMode == W4A8GroupedMode::GateUpFusedSwiGluQ8)
                                  ? (inter / static_cast<int64_t>(kTileN64))
                                  : ceil_div_i64(n, static_cast<int64_t>(kTileBR));
    if (k_tiles > kMaxI32 || row_tiles <= 0LL || row_tiles > kMaxI32 ||
        ws.max_m_blocks > kMaxGridY || ws.max_padded_tokens > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    GroupedW4A8Args args{};
    const bool ok_act = encode_tma_2d(encode_fn, &args.tm_act, act_codes, static_cast<uint64_t>(k),
                                      static_cast<uint64_t>(ws.max_padded_tokens),
                                      static_cast<uint64_t>(k), static_cast<uint32_t>(kTileK),
                                      static_cast<uint32_t>(kBlockM), CU_TENSOR_MAP_SWIZZLE_128B);
    bool ok_asc = true;
    if constexpr (kKAligned128) {
        const auto asc_row_bytes = static_cast<uint64_t>(k_groups) * sizeof(float);
        ok_asc = encode_tma_2d(encode_fn, &args.tm_asc, act_scales, asc_row_bytes,
                               static_cast<uint64_t>(ws.max_padded_tokens), asc_row_bytes, 16U,
                               static_cast<uint32_t>(kBlockM), CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    if (!ok_act || !ok_asc) {
        return WARP_ERR_CUDA;
    }

    args.act_scales = act_scales;
    args.d_tma_table = d_tma_table;
    args.d_expert_slot = weights.d_expert_slot;
    args.ws = ws;
    args.out_bf16 = out_bf16;
    args.act2_codes = act2_codes;
    args.act2_scales = act2_scales;
    args.total_pairs = static_cast<int>(total_pairs);
    args.n = static_cast<int>(n);
    args.inter = static_cast<int>(inter);
    args.inter_n64 = static_cast<int>(inter / static_cast<int64_t>(kTileN64));
    args.inter_groups = static_cast<int>(inter / static_cast<int64_t>(kGroupSize));
    args.k_groups = static_cast<int>(k_groups);
    args.k_tiles = static_cast<int>(k_tiles);
    args.m_e_switch = static_cast<int>(m_e_switch);
    args.filter = static_cast<uint8_t>(filter);
    args.tma_indexed_by_expert = tma_indexed_by_expert ? 1U : 0U;

    const dim3 grid(static_cast<uint32_t>(row_tiles), static_cast<uint32_t>(ws.max_m_blocks));
    const int64_t max_tiles = row_tiles * ws.max_m_blocks;
    if (max_tiles <= static_cast<int64_t>(sm_count)) {
        constexpr size_t kSmem4 = grouped_w4a8_smem_bytes<4, kKAligned128>();
        return launch_pdl(moe_w4a8_grouped_kernel<4, 1, kKAligned128, kMode>, grid,
                          dim3(kTotalThreads), kSmem4, stream, args);
    }
    constexpr size_t kSmem2 = grouped_w4a8_smem_bytes<2, kKAligned128>();
    return launch_pdl(moe_w4a8_grouped_kernel<2, 2, kKAligned128, kMode>, grid, dim3(kTotalThreads),
                      kSmem2, stream, args);
}

template <W4A8GroupedMode kMode> [[nodiscard]] warp_status_t prepare_st4_mode() noexcept {
    constexpr size_t kSmemAligned = grouped_w4a8_smem_bytes<4, true>();
    constexpr size_t kSmemUnaligned = grouped_w4a8_smem_bytes<4, false>();
    static_assert(kSmemAligned <= kMaxDynamicSmemBytes);
    static_assert(kSmemUnaligned <= kMaxDynamicSmemBytes);
    if (const warp_status_t st =
            prepare_dynamic_smem(moe_w4a8_grouped_kernel<4, 1, true, kMode>, kSmemAligned);
        st != WARP_OK) {
        return st;
    }
    return prepare_dynamic_smem(moe_w4a8_grouped_kernel<4, 1, false, kMode>, kSmemUnaligned);
}

template <W4A8GroupedMode kMode>
[[nodiscard]] warp_status_t ensure_st4_ready(bool k_aligned_128, int64_t row_tiles,
                                             int64_t max_m_blocks, int sm_count,
                                             cudaStream_t stream) noexcept {
    if ((row_tiles * max_m_blocks) > static_cast<int64_t>(sm_count)) {
        return WARP_OK;
    }
    if (k_aligned_128) {
        constexpr size_t kSmem4 = grouped_w4a8_smem_bytes<4, true>();
        return detail::ensure_dynamic_smem_for_launch(
            reinterpret_cast<const void*>(moe_w4a8_grouped_kernel<4, 1, true, kMode>), kSmem4,
            stream);
    }
    constexpr size_t kSmem4 = grouped_w4a8_smem_bytes<4, false>();
    return detail::ensure_dynamic_smem_for_launch(
        reinterpret_cast<const void*>(moe_w4a8_grouped_kernel<4, 1, false, kMode>), kSmem4, stream);
}

[[nodiscard]] warp_status_t ensure_pass1_st4_ready(MoeActivation activation, bool k_aligned_128,
                                                   int64_t row_tiles, int64_t max_m_blocks,
                                                   int sm_count, cudaStream_t stream) noexcept {
    if (activation == MoeActivation::GeGlu) {
        return ensure_st4_ready<W4A8GroupedMode::GateUpFusedGeGluQ8>(
            k_aligned_128, row_tiles, max_m_blocks, sm_count, stream);
    }
    return ensure_st4_ready<W4A8GroupedMode::GateUpFusedSwiGluQ8>(k_aligned_128, row_tiles,
                                                                  max_m_blocks, sm_count, stream);
}

template <typename DstT>
[[nodiscard]] warp_status_t
run_grouped_layer(const __nv_bfloat16* x_bf16, const int32_t* topk_indices,
                  const float* topk_weights, const MoeInt4ExpertWeights& weights,
                  const MoeInt4SlotTmaDescs* d_tma_table, bool tma_indexed_by_expert,
                  const MoeAlignWorkspace& ws, DstT* out, int64_t m, int64_t hidden_size,
                  int64_t intermediate_size, int32_t num_experts, int32_t top_k, int32_t block_m,
                  MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
                  void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x_bf16 == nullptr || topk_indices == nullptr || topk_weights == nullptr || out == nullptr ||
        d_tma_table == nullptr || !valid_grouped_ws(ws) ||
        !is_aligned(x_bf16, alignof(__nv_bfloat16)) ||
        !is_aligned(topk_indices, alignof(int32_t)) || !is_aligned(topk_weights, alignof(float)) ||
        !is_aligned(out, alignof(DstT)) || !is_aligned(d_tma_table, alignof(MoeInt4SlotTmaDescs)) ||
        (weights.d_expert_slot != nullptr &&
         !is_aligned(weights.d_expert_slot, alignof(int32_t))) ||
        (weights.d_expert_ptrs != nullptr &&
         !is_aligned(weights.d_expert_ptrs, alignof(const void*))) ||
        !is_valid_moe_activation(activation) || filter != MoeExpertFilter::AllResident ||
        m <= 0LL || m > kMaxI32 || hidden_size <= 0LL || hidden_size > kMaxI32 ||
        intermediate_size <= 0LL || intermediate_size > (kMaxI32 / 2LL)) {
        return WARP_ERR_INVALID_ARG;
    }

    const MoeInt4W4A8ScratchLayout lay = moe_int4_w4a8_grouped_scratch_layout(
        m, hidden_size, intermediate_size, num_experts, top_k, block_m);
    if (lay.total_bytes == 0U || scratch == nullptr || scratch_bytes < lay.total_bytes ||
        !is_aligned(scratch, kMoeScratchAlignBytes) || ws.max_m_blocks > lay.max_m_blocks ||
        ws.max_padded_tokens > lay.max_padded_tokens || ws.max_m_blocks > kMaxGridY ||
        ws.max_padded_tokens > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    const int64_t gu_wsc_rows = ((intermediate_size * 2LL) / static_cast<int64_t>(kTileN64)) *
                                (hidden_size / static_cast<int64_t>(kGroupSize));
    const int64_t dn_wsc_rows = (hidden_size / static_cast<int64_t>(kTileN64)) *
                                (intermediate_size / static_cast<int64_t>(kGroupSize));
    if (total_pairs > kMaxI32 || gu_wsc_rows > kMaxI32 || dn_wsc_rows > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    if (resolve_tma_encode() == nullptr) {
        return WARP_ERR_CUDA;
    }
    if (const warp_status_t st = moe_int4_w4a8_grouped_ensure_smem(
            hidden_size, intermediate_size, ws.max_m_blocks, activation, stream);
        st != WARP_OK) {
        return st;
    }

    auto* base = static_cast<uint8_t*>(scratch);
    auto* act1_codes = reinterpret_cast<int8_t*>(base + lay.act1_codes_offset);
    auto* act1_scales = reinterpret_cast<float*>(base + lay.act1_scales_offset);
    auto* act2_codes = reinterpret_cast<int8_t*>(base + lay.act2_codes_offset);
    auto* act2_scales = reinterpret_cast<float*>(base + lay.act2_scales_offset);
    auto* slot_out_bf16 = reinterpret_cast<__nv_bfloat16*>(base + lay.slot_out_bf16_offset);

    if (const warp_status_t st =
            moe_permute_act_q8_g32_bf16(x_bf16, ws, act1_codes, act1_scales, m, hidden_size, top_k,
                                        block_m, filter, m_e_switch, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = moe_int4_w4a8_grouped_gate_up_act(
            act1_codes, act1_scales, weights, d_tma_table, tma_indexed_by_expert, ws, act2_codes,
            act2_scales, hidden_size, intermediate_size, block_m, activation, filter, m_e_switch,
            stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = moe_int4_w4a8_grouped_down(
            act2_codes, act2_scales, weights, d_tma_table, tma_indexed_by_expert, ws, slot_out_bf16,
            m, hidden_size, intermediate_size, top_k, block_m, filter, m_e_switch, stream);
        st != WARP_OK) {
        return st;
    }
    if constexpr (std::is_same_v<DstT, float>) {
        return moe_weighted_finalize_f32(slot_out_bf16, topk_indices, topk_weights,
                                         weights.d_expert_slot, weights.d_expert_ptrs, out, m,
                                         hidden_size, num_experts, top_k, stream);
    } else {
        return moe_weighted_finalize_bf16(slot_out_bf16, topk_indices, topk_weights,
                                          weights.d_expert_slot, weights.d_expert_ptrs, out, m,
                                          hidden_size, num_experts, top_k, stream);
    }
}

} // namespace

warp_status_t moe_int4_w4a8_grouped_prepare() noexcept {
    if (const warp_status_t st = prepare_st4_mode<W4A8GroupedMode::GateUpFusedGeGluQ8>();
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = prepare_st4_mode<W4A8GroupedMode::GateUpFusedSwiGluQ8>();
        st != WARP_OK) {
        return st;
    }
    return prepare_st4_mode<W4A8GroupedMode::DownScatter>();
}

warp_status_t moe_int4_w4a8_grouped_ensure_smem(int64_t hidden_size, int64_t intermediate_size,
                                                int64_t max_m_blocks, MoeActivation activation,
                                                cudaStream_t stream) noexcept {
    if (hidden_size <= 0LL || intermediate_size <= 0LL || max_m_blocks <= 0LL ||
        (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL || !is_valid_moe_activation(activation)) {
        return WARP_ERR_INVALID_ARG;
    }
    int sm_count = 0;
    if (const warp_status_t sm_st = current_sm_count(sm_count); sm_st != WARP_OK) {
        return sm_st;
    }
    const int64_t row_tiles_p1 = intermediate_size / static_cast<int64_t>(kTileN64);
    const int64_t row_tiles_p2 = ceil_div_i64(hidden_size, static_cast<int64_t>(kTileBR));
    if (const warp_status_t st =
            ensure_pass1_st4_ready(activation, (hidden_size % static_cast<int64_t>(kTileK)) == 0LL,
                                   row_tiles_p1, max_m_blocks, sm_count, stream);
        st != WARP_OK) {
        return st;
    }
    return ensure_st4_ready<W4A8GroupedMode::DownScatter>(
        (intermediate_size % static_cast<int64_t>(kTileK)) == 0LL, row_tiles_p2, max_m_blocks,
        sm_count, stream);
}

warp_status_t moe_int4_encode_tma_table_slots(const MoeInt4ExpertWeights& weights,
                                              int32_t num_slots, int64_t hidden_size,
                                              int64_t intermediate_size,
                                              MoeInt4SlotTmaDescs* d_tma_table_out,
                                              cudaStream_t stream) noexcept {
    if (weights.experts_base == nullptr || weights.blob_stride_bytes == 0ULL || num_slots <= 0 ||
        d_tma_table_out == nullptr || !is_aligned(weights.experts_base, kTmaBaseAlignBytes) ||
        !is_aligned_u64(weights.blob_stride_bytes, kTmaBaseAlignBytes) ||
        !is_aligned(d_tma_table_out, alignof(MoeInt4SlotTmaDescs)) ||
        !valid_contiguous_tma_offsets(weights, hidden_size, intermediate_size)) {
        return WARP_ERR_INVALID_ARG;
    }

    const CuTensorMapEncodeTiledFn encode_fn = resolve_tma_encode();
    if (encode_fn == nullptr) {
        return WARP_ERR_CUDA;
    }

    std::vector<MoeInt4SlotTmaDescs> host_descs(static_cast<size_t>(num_slots));
    const auto* base = static_cast<const uint8_t*>(weights.experts_base);
    for (int32_t s = 0; s < num_slots; ++s) {
        const uint8_t* slot_base =
            base + (static_cast<size_t>(s) * static_cast<size_t>(weights.blob_stride_bytes));
        if (!encode_single_expert_tma(encode_fn, slot_base, weights, hidden_size, intermediate_size,
                                      host_descs[static_cast<size_t>(s)])) {
            return WARP_ERR_CUDA;
        }
    }

    const size_t bytes = host_descs.size() * sizeof(MoeInt4SlotTmaDescs);
    if (cudaMemcpyAsync(d_tma_table_out, host_descs.data(), bytes, cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    return WARP_OK;
}

warp_status_t moe_int4_encode_tma_table_ptrs(const void* const* host_expert_ptrs,
                                             int32_t num_experts,
                                             const MoeInt4ExpertWeights& offsets,
                                             int64_t hidden_size, int64_t intermediate_size,
                                             MoeInt4SlotTmaDescs* d_tma_table_out,
                                             cudaStream_t stream) noexcept {
    if (host_expert_ptrs == nullptr || num_experts <= 0 || num_experts > kMoeMaxExperts ||
        d_tma_table_out == nullptr || !is_aligned(d_tma_table_out, alignof(MoeInt4SlotTmaDescs)) ||
        !valid_contiguous_tma_offsets(offsets, hidden_size, intermediate_size)) {
        return WARP_ERR_INVALID_ARG;
    }

    const CuTensorMapEncodeTiledFn encode_fn = resolve_tma_encode();
    if (encode_fn == nullptr) {
        return WARP_ERR_CUDA;
    }

    std::vector<MoeInt4SlotTmaDescs> host_descs(static_cast<size_t>(num_experts));
    for (int32_t e = 0; e < num_experts; ++e) {
        if (host_expert_ptrs[e] == nullptr) {
            continue;
        }
        if (!is_aligned(host_expert_ptrs[e], kTmaBaseAlignBytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!encode_single_expert_tma(encode_fn, static_cast<const uint8_t*>(host_expert_ptrs[e]),
                                      offsets, hidden_size, intermediate_size,
                                      host_descs[static_cast<size_t>(e)])) {
            return WARP_ERR_CUDA;
        }
    }

    const size_t bytes = host_descs.size() * sizeof(MoeInt4SlotTmaDescs);
    if (cudaMemcpyAsync(d_tma_table_out, host_descs.data(), bytes, cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    return WARP_OK;
}

warp_status_t moe_permute_act_q8_g32_bf16(const __nv_bfloat16* x_bf16, const MoeAlignWorkspace& ws,
                                          int8_t* act_codes_out, float* act_scales_out, int64_t m,
                                          int64_t hidden_size, int32_t top_k, int32_t block_m,
                                          MoeExpertFilter filter, int64_t m_e_switch,
                                          cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x_bf16 == nullptr || act_codes_out == nullptr || act_scales_out == nullptr ||
        !valid_grouped_ws(ws) || m <= 0LL || m > kMaxI32 || hidden_size <= 0LL ||
        hidden_size > kMaxI32 || (hidden_size % kInt4GemmKAlign) != 0LL || top_k <= 0 ||
        top_k > kMoeMaxTopK || (m * static_cast<int64_t>(top_k)) > kMaxI32 || block_m != kBlockM ||
        !valid_filter_switch(filter, m_e_switch) || !is_aligned(x_bf16, alignof(__nv_bfloat16)) ||
        !is_aligned(act_codes_out, 4U) || !is_aligned(act_scales_out, alignof(float)) ||
        ws.max_m_blocks > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<uint32_t>(ws.max_m_blocks), static_cast<uint32_t>(kQuantRowChunks));
    if (is_aligned(x_bf16, 16U)) {
        return launch_pdl(moe_permute_act_q8_g32_kernel<true>, grid, dim3(kQuantThreads), 0U,
                          stream, x_bf16, ws, act_codes_out, act_scales_out,
                          static_cast<int>(hidden_size), static_cast<int>(top_k),
                          static_cast<uint8_t>(filter), static_cast<int>(m_e_switch));
    }
    return launch_pdl(moe_permute_act_q8_g32_kernel<false>, grid, dim3(kQuantThreads), 0U, stream,
                      x_bf16, ws, act_codes_out, act_scales_out, static_cast<int>(hidden_size),
                      static_cast<int>(top_k), static_cast<uint8_t>(filter),
                      static_cast<int>(m_e_switch));
}

warp_status_t moe_int4_w4a8_grouped_gate_up_act(
    const int8_t* act1_codes, const float* act1_scales, const MoeInt4ExpertWeights& weights,
    const MoeInt4SlotTmaDescs* d_tma_table, bool tma_indexed_by_expert, const MoeAlignWorkspace& ws,
    int8_t* act2_codes_out, float* act2_scales_out, int64_t hidden_size, int64_t intermediate_size,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (act1_codes == nullptr || act1_scales == nullptr || d_tma_table == nullptr ||
        act2_codes_out == nullptr || act2_scales_out == nullptr || !valid_grouped_ws(ws) ||
        hidden_size <= 0LL || intermediate_size <= 0LL ||
        (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL || hidden_size > kMaxI32 ||
        intermediate_size > (kMaxI32 / 2LL) || block_m != kBlockM ||
        !is_valid_moe_activation(activation) || !valid_filter_switch(filter, m_e_switch) ||
        !is_aligned(act1_codes, kTmaBaseAlignBytes) ||
        !is_aligned(act1_scales, kTmaBaseAlignBytes) ||
        !is_aligned(d_tma_table, alignof(MoeInt4SlotTmaDescs)) ||
        (weights.d_expert_slot != nullptr &&
         !is_aligned(weights.d_expert_slot, alignof(int32_t))) ||
        !is_aligned(act2_codes_out, kTmaBaseAlignBytes) ||
        !is_aligned(act2_scales_out, kTmaBaseAlignBytes) || ws.max_m_blocks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t gu_wsc_rows = ((intermediate_size * 2LL) / static_cast<int64_t>(kTileN64)) *
                                (hidden_size / static_cast<int64_t>(kGroupSize));
    if (gu_wsc_rows > kMaxI32) {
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

    const bool k_aligned_128 = ((hidden_size % static_cast<int64_t>(kTileK)) == 0LL);
    const int64_t n_gu = intermediate_size * 2LL;

    if (activation == MoeActivation::GeGlu) {
        return k_aligned_128
                   ? dispatch_grouped_w4a8_kernel<W4A8GroupedMode::GateUpFusedGeGluQ8, true>(
                         encode_fn, act1_codes, act1_scales, weights, d_tma_table,
                         tma_indexed_by_expert, ws, nullptr, act2_codes_out, act2_scales_out, 0LL,
                         n_gu, hidden_size, intermediate_size, filter, m_e_switch, sm_count, stream)
                   : dispatch_grouped_w4a8_kernel<W4A8GroupedMode::GateUpFusedGeGluQ8, false>(
                         encode_fn, act1_codes, act1_scales, weights, d_tma_table,
                         tma_indexed_by_expert, ws, nullptr, act2_codes_out, act2_scales_out, 0LL,
                         n_gu, hidden_size, intermediate_size, filter, m_e_switch, sm_count,
                         stream);
    }
    return k_aligned_128
               ? dispatch_grouped_w4a8_kernel<W4A8GroupedMode::GateUpFusedSwiGluQ8, true>(
                     encode_fn, act1_codes, act1_scales, weights, d_tma_table,
                     tma_indexed_by_expert, ws, nullptr, act2_codes_out, act2_scales_out, 0LL, n_gu,
                     hidden_size, intermediate_size, filter, m_e_switch, sm_count, stream)
               : dispatch_grouped_w4a8_kernel<W4A8GroupedMode::GateUpFusedSwiGluQ8, false>(
                     encode_fn, act1_codes, act1_scales, weights, d_tma_table,
                     tma_indexed_by_expert, ws, nullptr, act2_codes_out, act2_scales_out, 0LL, n_gu,
                     hidden_size, intermediate_size, filter, m_e_switch, sm_count, stream);
}

warp_status_t moe_int4_w4a8_grouped_down(const int8_t* act2_codes, const float* act2_scales,
                                         const MoeInt4ExpertWeights& weights,
                                         const MoeInt4SlotTmaDescs* d_tma_table,
                                         bool tma_indexed_by_expert, const MoeAlignWorkspace& ws,
                                         __nv_bfloat16* slot_outputs_bf16, int64_t m,
                                         int64_t hidden_size, int64_t intermediate_size,
                                         int32_t top_k, int32_t block_m, MoeExpertFilter filter,
                                         int64_t m_e_switch, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (act2_codes == nullptr || act2_scales == nullptr || d_tma_table == nullptr ||
        slot_outputs_bf16 == nullptr || !valid_grouped_ws(ws) || m <= 0LL || m > kMaxI32 ||
        hidden_size <= 0LL || intermediate_size <= 0LL ||
        (hidden_size % kInt4GemmRowAlign) != 0LL ||
        (intermediate_size % kInt4GemmRowAlign) != 0LL || hidden_size > kMaxI32 ||
        intermediate_size > (kMaxI32 / 2LL) || top_k <= 0 || top_k > kMoeMaxTopK ||
        block_m != kBlockM || !valid_filter_switch(filter, m_e_switch) ||
        !is_aligned(act2_codes, kTmaBaseAlignBytes) ||
        !is_aligned(act2_scales, kTmaBaseAlignBytes) ||
        !is_aligned(d_tma_table, alignof(MoeInt4SlotTmaDescs)) ||
        (weights.d_expert_slot != nullptr &&
         !is_aligned(weights.d_expert_slot, alignof(int32_t))) ||
        !is_aligned(slot_outputs_bf16, sizeof(__nv_bfloat162)) || ws.max_m_blocks > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t total_pairs = m * static_cast<int64_t>(top_k);
    const int64_t dn_wsc_rows = (hidden_size / static_cast<int64_t>(kTileN64)) *
                                (intermediate_size / static_cast<int64_t>(kGroupSize));
    if (total_pairs > kMaxI32 || dn_wsc_rows > kMaxI32) {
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

    const bool k_aligned_128 = ((intermediate_size % static_cast<int64_t>(kTileK)) == 0LL);
    return k_aligned_128 ? dispatch_grouped_w4a8_kernel<W4A8GroupedMode::DownScatter, true>(
                               encode_fn, act2_codes, act2_scales, weights, d_tma_table,
                               tma_indexed_by_expert, ws, slot_outputs_bf16, nullptr, nullptr,
                               total_pairs, hidden_size, intermediate_size, intermediate_size,
                               filter, m_e_switch, sm_count, stream)
                         : dispatch_grouped_w4a8_kernel<W4A8GroupedMode::DownScatter, false>(
                               encode_fn, act2_codes, act2_scales, weights, d_tma_table,
                               tma_indexed_by_expert, ws, slot_outputs_bf16, nullptr, nullptr,
                               total_pairs, hidden_size, intermediate_size, intermediate_size,
                               filter, m_e_switch, sm_count, stream);
}

warp_status_t moe_int4_w4a8_grouped_layer_f32(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeInt4SlotTmaDescs* d_tma_table,
    bool tma_indexed_by_expert, const MoeAlignWorkspace& ws, float* out_f32, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    return run_grouped_layer<float>(x_bf16, topk_indices, topk_weights, weights, d_tma_table,
                                    tma_indexed_by_expert, ws, out_f32, m, hidden_size,
                                    intermediate_size, num_experts, top_k, block_m, activation,
                                    filter, m_e_switch, scratch, scratch_bytes, stream);
}

warp_status_t moe_int4_w4a8_grouped_layer_bf16(
    const __nv_bfloat16* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const MoeInt4ExpertWeights& weights, const MoeInt4SlotTmaDescs* d_tma_table,
    bool tma_indexed_by_expert, const MoeAlignWorkspace& ws, __nv_bfloat16* out_bf16, int64_t m,
    int64_t hidden_size, int64_t intermediate_size, int32_t num_experts, int32_t top_k,
    int32_t block_m, MoeActivation activation, MoeExpertFilter filter, int64_t m_e_switch,
    void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept {
    return run_grouped_layer<__nv_bfloat16>(
        x_bf16, topk_indices, topk_weights, weights, d_tma_table, tma_indexed_by_expert, ws,
        out_bf16, m, hidden_size, intermediate_size, num_experts, top_k, block_m, activation,
        filter, m_e_switch, scratch, scratch_bytes, stream);
}

} // namespace warp::kernels
