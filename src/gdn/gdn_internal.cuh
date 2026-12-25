#pragma once

#include "warp/gdn/gdn.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::gdn {

inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnDv = 32;
inline constexpr int kGdnChunkStages = 2;

[[nodiscard]] inline bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

// ============================================================================
// Shared Device Math & PTX Primitives (strictly baseline sm_120, zero sm_120a)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0U;
#endif
}

__host__ __device__ __forceinline__ constexpr int vec_idx_bf16(int row, int col) noexcept {
    return (row * kGdnHeadDim) + (col ^ (row * 8));
}

__host__ __device__ __forceinline__ constexpr int sq_idx(int row, int col) noexcept {
    return (row * kGdnChunkSize) + (col ^ (((row >> 1) & 3) * 4));
}

__device__ __forceinline__ int val_idx_dv32(int row, int col) noexcept {
    return (row * kGdnDv) + (col ^ ((row & 3) * 8));
}

__device__ __forceinline__ float softplus_f32(float x) noexcept {
    return (x > 20.0F) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) noexcept {
    return 1.0F / (1.0F + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + expf(-x));
}

template <GdnGate kGate> __device__ __forceinline__ float apply_gdn_gate(float z) noexcept {
    if constexpr (kGate == GdnGate::Silu) {
        return silu_f32(z);
    } else {
        return sigmoid_f32(z);
    }
}

__device__ __forceinline__ float conv4_silu_f32(float h0, float h1, float h2, float x, float w0,
                                                float w1, float w2, float w3) noexcept {
    const float s = fmaf(x, w3, fmaf(h2, w2, fmaf(h1, w1, __fmul_rn(h0, w0))));
    return silu_f32(s);
}

__device__ __forceinline__ float compute_g_f32(float a_val, float a_log_val,
                                               float dt_bias_val) noexcept {
    return __fmul_rn(-expf(a_log_val), softplus_f32(a_val + dt_bias_val));
}

__device__ __forceinline__ float warp_sum_32(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float subwarp_sum_8(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

__device__ __forceinline__ float4 ldcs_f4(const float4* p) noexcept {
#if defined(__CUDA_ARCH__)
    float4 r{};
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
#else
    return *p;
#endif
}

__device__ __forceinline__ void stcs_f4(float4* p, float4 v) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *p = v;
#endif
}

// Deterministic 8-lane HeadVK recurrence update shared bit-for-bit across decode, verify, and
// commit-replay. Explicit fmaf/__fmul_rn prevents cross-kernel contraction drift.
__device__ __forceinline__ void gdn_state_update_vk_8lane(float4& s0, float4& s1, float4& s2,
                                                          float4& s3, const float4& k0,
                                                          const float4& k1, const float4& k2,
                                                          const float4& k3, float v_col,
                                                          float g_log, float beta) noexcept {
    const float g_exp = expf(g_log);
    float kv = 0.0F;
    kv = fmaf(s0.x, k0.x, kv);
    kv = fmaf(s0.y, k0.y, kv);
    kv = fmaf(s0.z, k0.z, kv);
    kv = fmaf(s0.w, k0.w, kv);
    kv = fmaf(s1.x, k1.x, kv);
    kv = fmaf(s1.y, k1.y, kv);
    kv = fmaf(s1.z, k1.z, kv);
    kv = fmaf(s1.w, k1.w, kv);
    kv = fmaf(s2.x, k2.x, kv);
    kv = fmaf(s2.y, k2.y, kv);
    kv = fmaf(s2.z, k2.z, kv);
    kv = fmaf(s2.w, k2.w, kv);
    kv = fmaf(s3.x, k3.x, kv);
    kv = fmaf(s3.y, k3.y, kv);
    kv = fmaf(s3.z, k3.z, kv);
    kv = fmaf(s3.w, k3.w, kv);

    const float kv_col = subwarp_sum_8(kv);
    const float delta = __fmul_rn(fmaf(-g_exp, kv_col, v_col), beta);

    s0.x = fmaf(g_exp, s0.x, __fmul_rn(k0.x, delta));
    s0.y = fmaf(g_exp, s0.y, __fmul_rn(k0.y, delta));
    s0.z = fmaf(g_exp, s0.z, __fmul_rn(k0.z, delta));
    s0.w = fmaf(g_exp, s0.w, __fmul_rn(k0.w, delta));
    s1.x = fmaf(g_exp, s1.x, __fmul_rn(k1.x, delta));
    s1.y = fmaf(g_exp, s1.y, __fmul_rn(k1.y, delta));
    s1.z = fmaf(g_exp, s1.z, __fmul_rn(k1.z, delta));
    s1.w = fmaf(g_exp, s1.w, __fmul_rn(k1.w, delta));
    s2.x = fmaf(g_exp, s2.x, __fmul_rn(k2.x, delta));
    s2.y = fmaf(g_exp, s2.y, __fmul_rn(k2.y, delta));
    s2.z = fmaf(g_exp, s2.z, __fmul_rn(k2.z, delta));
    s2.w = fmaf(g_exp, s2.w, __fmul_rn(k2.w, delta));
    s3.x = fmaf(g_exp, s3.x, __fmul_rn(k3.x, delta));
    s3.y = fmaf(g_exp, s3.y, __fmul_rn(k3.y, delta));
    s3.z = fmaf(g_exp, s3.z, __fmul_rn(k3.z, delta));
    s3.w = fmaf(g_exp, s3.w, __fmul_rn(k3.w, delta));
}

__device__ __forceinline__ float gdn_state_query_vk_8lane(const float4& s0, const float4& s1,
                                                          const float4& s2, const float4& s3,
                                                          const float4& q0, const float4& q1,
                                                          const float4& q2,
                                                          const float4& q3) noexcept {
    float o = 0.0F;
    o = fmaf(s0.x, q0.x, o);
    o = fmaf(s0.y, q0.y, o);
    o = fmaf(s0.z, q0.z, o);
    o = fmaf(s0.w, q0.w, o);
    o = fmaf(s1.x, q1.x, o);
    o = fmaf(s1.y, q1.y, o);
    o = fmaf(s1.z, q1.z, o);
    o = fmaf(s1.w, q1.w, o);
    o = fmaf(s2.x, q2.x, o);
    o = fmaf(s2.y, q2.y, o);
    o = fmaf(s2.z, q2.z, o);
    o = fmaf(s2.w, q2.w, o);
    o = fmaf(s3.x, q3.x, o);
    o = fmaf(s3.y, q3.y, o);
    o = fmaf(s3.z, q3.z, o);
    o = fmaf(s3.w, q3.w, o);
    return subwarp_sum_8(o);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t out = 0U;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n"
        : "=r"(out)
        : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
#else
    const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
    uint32_t out = 0U;
    memcpy(&out, &pair, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ void split_bf16x2(float lo, float hi, uint32_t& out_h,
                                             uint32_t& out_l) noexcept {
    out_h = pack_bf16x2(lo, hi);
    __nv_bfloat162 h2;
    memcpy(&h2, &out_h, sizeof(h2));
    const float2 f2 = __bfloat1622float2(h2);
    out_l = pack_bf16x2(lo - f2.x, hi - f2.y);
}

__device__ __forceinline__ uint32_t movmatrix_t(uint32_t pair) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t v = 0U;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
#else
    return pair;
#endif
}

__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t a) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
#else
    (void)a;
    r0 = 0U;
    r1 = 0U;
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                        uint32_t a) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void)a;
    r0 = 0U;
    r1 = 0U;
    r2 = 0U;
    r3 = 0U;
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                          uint32_t a) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void)a;
    r0 = 0U;
    r1 = 0U;
    r2 = 0U;
    r3 = 0U;
#endif
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                            uint32_t (&a)[4]) noexcept {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_u32_addr(
                p + vec_idx_bf16((lane & 7) + (((lane >> 3) & 1) * 8), k + ((lane >> 4) * 8))));
}

__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane,
                                             uint32_t (&a)[4]) noexcept {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_u32_addr(
                  p + vec_idx_bf16((lane & 7) + ((lane >> 4) * 8), key + (((lane >> 3) & 1) * 8))));
}

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src, int bytes) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_u32_addr(dst)), "l"(src), "r"(bytes)
                 : "memory");
#else
    (void)dst;
    (void)src;
    (void)bytes;
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_u32_addr(b)), "r"(count)
                 : "memory");
#else
    (void)b;
    (void)count;
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n}"
                 :
                 : "r"(smem_u32_addr(b)), "r"(parity)
                 : "memory");
#else
    (void)b;
    (void)parity;
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_u32_addr(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void cp_async_commit_wait_all() noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;\n"
                 "cp.async.wait_group 0;\n"
                 :
                 :
                 : "memory");
#endif
}

__device__ __forceinline__ void matrix_x_f32_exact(float (&acc)[4], const float* m_rowmajor,
                                                   const float (&x)[4], int lane) noexcept {
    const int g = lane >> 2;
    const int t = lane & 3;
    const float* const row0 = m_rowmajor + (g * kGdnChunkSize);
    const float* const row1 = m_rowmajor + ((g + 8) * kGdnChunkSize);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int src = (k * 4) + t;
        const float xk0 = __shfl_sync(0xFFFFFFFFU, x[0], src);
        const float xk1 = __shfl_sync(0xFFFFFFFFU, x[1], src);
        const float xk2 = __shfl_sync(0xFFFFFFFFU, x[2], src);
        const float xk3 = __shfl_sync(0xFFFFFFFFU, x[3], src);
        const float m0a = row0[k];
        const float m0b = row0[k + 8];
        const float m1a = row1[k];
        const float m1b = row1[k + 8];
        acc[0] = fmaf(m0a, xk0, fmaf(m0b, xk2, acc[0]));
        acc[1] = fmaf(m0a, xk1, fmaf(m0b, xk3, acc[1]));
        acc[2] = fmaf(m1a, xk0, fmaf(m1b, xk2, acc[2]));
        acc[3] = fmaf(m1a, xk1, fmaf(m1b, xk3, acc[3]));
    }
}

// ============================================================================
// Chunked Prefill Packet & Scratch Layout Structures (Gate A/C Winner)
// ============================================================================

struct alignas(256) QkChunkDbl {
    __nv_bfloat16 q_hi[kGdnChunkSize * kGdnHeadDim];
    __nv_bfloat16 q_lo[kGdnChunkSize * kGdnHeadDim];
    __nv_bfloat16 k_hi[kGdnChunkSize * kGdnHeadDim];
    __nv_bfloat16 k_lo[kGdnChunkSize * kGdnHeadDim];
};
static_assert(sizeof(QkChunkDbl) == 16384U);

struct alignas(256) ControlExact {
    float solve[kGdnChunkSize * kGdnChunkSize];
    float mqk[kGdnChunkSize * kGdnChunkSize];
    float prefix[kGdnChunkSize];
    float suffix[kGdnChunkSize];
    uint32_t pad[32];
};
static_assert(sizeof(ControlExact) == 2304U);

struct alignas(16) ControlExactTile {
    float solve[kGdnChunkSize * kGdnChunkSize];
    float mqk[kGdnChunkSize * kGdnChunkSize];
    float prefix[kGdnChunkSize];
    float suffix[kGdnChunkSize];
};
static_assert(sizeof(ControlExactTile) == 2176U);

struct alignas(16) ChunkMeta {
    int32_t seq_id;
    int32_t tok_start;
    int32_t tok_len;
    int32_t seq_tok_start;
};
static_assert(sizeof(ChunkMeta) == 16U);

struct alignas(16) SeqMeta {
    int32_t tok_start;
    int32_t tok_end;
    int32_t chunk_start;
    int32_t chunk_count;
};
static_assert(sizeof(SeqMeta) == 16U);

struct GdnPrefillScratchView {
    QkChunkDbl* qk = nullptr;
    ControlExact* ctl = nullptr;
    float* y_pre_f32 = nullptr;
    ChunkMeta* chunk_meta = nullptr;
    SeqMeta* seq_meta = nullptr;
    float* carry_state[2] = {nullptr, nullptr};
    int max_chunks = 0;
    int macro_chunks = 0;
};

[[nodiscard]] inline uint64_t align_up_256(uint64_t n) noexcept {
    constexpr auto kAlign = static_cast<uint64_t>(kGdnScratchAlignBytes);
    return (n + kAlign - 1ULL) & ~(kAlign - 1ULL);
}

[[nodiscard]] inline GdnPrefillScratchView
make_prefill_scratch_view(void* scratch, const GdnConfig& cfg, const GdnLayerGeometry& geom,
                          int total_tokens, int num_seqs) noexcept {
    const auto tokens_u64 = static_cast<uint64_t>(total_tokens);
    const auto eff_seqs_u64 = static_cast<uint64_t>(std::min(num_seqs, total_tokens));
    constexpr auto kChunkU64 = static_cast<uint64_t>(kGdnChunkSize);
    constexpr auto kMacroCapU64 = static_cast<uint64_t>(kGdnMacroChunks);
    const uint64_t max_chunks_u64 = (tokens_u64 + (eff_seqs_u64 * (kChunkU64 - 1ULL))) / kChunkU64;
    const uint64_t macro_chunks_u64 = std::min(max_chunks_u64, kMacroCapU64);

    auto* base = static_cast<uint8_t*>(scratch);
    uint64_t off = 0ULL;

    GdnPrefillScratchView v{};
    v.max_chunks = static_cast<int>(max_chunks_u64);
    v.macro_chunks = static_cast<int>(macro_chunks_u64);

    v.qk = reinterpret_cast<QkChunkDbl*>(base + static_cast<size_t>(off));
    off += align_up_256(static_cast<uint64_t>(cfg.n_k_heads) * macro_chunks_u64 *
                        static_cast<uint64_t>(sizeof(QkChunkDbl)));

    v.ctl = reinterpret_cast<ControlExact*>(base + static_cast<size_t>(off));
    off += align_up_256(static_cast<uint64_t>(cfg.n_v_heads) * macro_chunks_u64 *
                        static_cast<uint64_t>(sizeof(ControlExact)));

    v.y_pre_f32 = reinterpret_cast<float*>(base + static_cast<size_t>(off));
    off += align_up_256(macro_chunks_u64 * kChunkU64 * static_cast<uint64_t>(geom.value_dim) *
                        static_cast<uint64_t>(sizeof(float)));

    v.chunk_meta = reinterpret_cast<ChunkMeta*>(base + static_cast<size_t>(off));
    off += align_up_256(max_chunks_u64 * static_cast<uint64_t>(sizeof(ChunkMeta)));

    v.seq_meta = reinterpret_cast<SeqMeta*>(base + static_cast<size_t>(off));
    off += align_up_256(static_cast<uint64_t>(num_seqs) * static_cast<uint64_t>(sizeof(SeqMeta)));

    if (max_chunks_u64 > kMacroCapU64) {
        v.carry_state[0] = reinterpret_cast<float*>(base + static_cast<size_t>(off));
        off += geom.state_bytes_per_layer;
        v.carry_state[1] = reinterpret_cast<float*>(base + static_cast<size_t>(off));
    }
    return v;
}

// Per-device prepare/capture-safety helpers (defined in gdn_dispatch.cu).
[[nodiscard]] warp_status_t ensure_gdn_prepared_for_launch(cudaStream_t stream) noexcept;

// Internal module launchers called from gdn_dispatch.cu.
[[nodiscard]] warp_status_t prepare_gdn_prefill_kernels() noexcept;
[[nodiscard]] warp_status_t launch_gdn_conv4_prefill(const GdnConv4PrefillParams& params,
                                                     const GdnLayerGeometry& geom,
                                                     cudaStream_t stream) noexcept;
[[nodiscard]] warp_status_t launch_gdn_recurrence_chunked(const GdnRecurrenceChunkedParams& params,
                                                          const GdnLayerGeometry& geom,
                                                          cudaStream_t stream) noexcept;
[[nodiscard]] warp_status_t launch_gdn_step_decode(const GdnStepDecodeParams& params,
                                                   const GdnLayerGeometry& geom,
                                                   cudaStream_t stream) noexcept;
[[nodiscard]] warp_status_t launch_gdn_verify_window(const GdnVerifyWindowParams& params,
                                                     const GdnLayerGeometry& geom,
                                                     cudaStream_t stream) noexcept;
[[nodiscard]] warp_status_t launch_gdn_commit_replay(const GdnCommitReplayParams& params,
                                                     const GdnLayerGeometry& geom,
                                                     cudaStream_t stream) noexcept;

} // namespace warp::gdn