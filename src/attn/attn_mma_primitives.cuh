#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace warp::attn {

// 8 BF16 elements = 16 B = 4 SMEM banks shift per row: eliminates ldmatrix bank conflicts while
// keeping every SMEM row 16 B-aligned for cp.async.cg and ldmatrix.
inline constexpr int kPadBf16 = 8;

[[nodiscard]] __host__ __device__ constexpr int smem_padded_stride_bf16(int cols) noexcept {
    return cols + kPadBf16;
}

__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    (void)ptr;
    return 0U;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src,
                                               int src_bytes) noexcept {
#if defined(__CUDA_ARCH__)
    const uint32_t dst = smem_u32_addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) noexcept {
#if defined(__CUDA_ARCH__)
    const uint32_t dst = smem_u32_addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(dst), "l"(gmem_src)
                 : "memory");
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kN> __device__ __forceinline__ void cp_async_wait_group() noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;\n" : : "n"(kN) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void bar_sync(int bar_id, int thread_count) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.sync %0, %1;\n" : : "r"(bar_id), "r"(thread_count) : "memory");
#else
    (void)bar_id;
    (void)thread_count;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__)
    const uint32_t addr = smem_u32_addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)smem_ptr;
    r0 = 0U;
    r1 = 0U;
    r2 = 0U;
    r3 = 0U;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                  uint32_t& r3, const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__)
    const uint32_t addr = smem_u32_addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)smem_ptr;
    r0 = 0U;
    r1 = 0U;
    r2 = 0U;
    r3 = 0U;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                  float c1, float c2, float c3) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2),
                   "f"(c3));
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_from_f32(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float2 unpack_bf16x2_to_f32(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

} // namespace warp::attn
