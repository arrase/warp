#include "gdn_internal.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

namespace cg = cooperative_groups;

inline constexpr int kStepThreads = 512;

// ============================================================================
// Gate B Winner: Fused Single-Step Decode (HeadVK [HV, V, K], 512t, 2 passes x 64 cols,
// 8 lanes/col x 4 float4/lane = 128 B full cache-line streaming .cs, zero inner __syncthreads).
//   kClusterMode == 0: group_size == 1 (every CTA owns unique K-head, updates Q/K/V conv in-place)
//   kClusterMode == 1: group_size == 2 (2-CTA cluster per K-head, cluster.sync() before Q/K conv)
//   kClusterMode == 2: group_size > 2  (CTA updates state + V conv; trailing PDL kernel updates QK)
// ============================================================================
template <GdnGate kGate, int kClusterMode>
__device__ __forceinline__ void
gdn_step_decode_body(const __nv_bfloat16* qkv_in, const __nv_bfloat16* z_in,
                     const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
                     const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias,
                     const __nv_bfloat16* norm_w, __nv_bfloat16* out, float* const* d_state_ptrs,
                     float* const* d_conv_ptrs, int n_k_heads, int n_v_heads, int key_dim,
                     int value_dim, int conv_dim, float eps) noexcept {
    warp::kernels::pdl_wait();

    __shared__ alignas(16) float sm_q[kGdnHeadDim];
    __shared__ alignas(16) float sm_k[kGdnHeadDim];
    __shared__ float sm_v[kGdnHeadDim];
    __shared__ float sm_o[kGdnHeadDim];
    __shared__ float sm_pq[4];
    __shared__ float sm_pk[4];
    __shared__ float sm_po[4];

    const int vh = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int group_size = n_v_heads / n_k_heads;
    const int kh = vh / group_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* const state_base =
        d_state_ptrs[batch] + (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
    float* const conv_base = d_conv_ptrs[batch];
    const size_t qkv_off = static_cast<size_t>(batch) * static_cast<size_t>(conv_dim);
    const size_t v_off =
        (static_cast<size_t>(batch) * static_cast<size_t>(value_dim)) + (vh * kGdnHeadDim);

    // Issue streaming state loads immediately after pdl_wait() so GDDR7 read latency overlaps
    // with conv4 + SiLU + L2-norm + optional 2-CTA cluster barrier!
    const int col_in_pass = tid >> 3; // 0..63
    const int sub = tid & 7;          // 0..7
    auto* const r0 =
        reinterpret_cast<float4*>(state_base + (static_cast<size_t>(col_in_pass) * kGdnHeadDim));
    auto* const r1 = reinterpret_cast<float4*>(
        state_base + (static_cast<size_t>(col_in_pass + 64) * kGdnHeadDim));
    float4 a0 = ldcs_f4(r0 + sub);
    float4 a1 = ldcs_f4(r0 + 8 + sub);
    float4 a2 = ldcs_f4(r0 + 16 + sub);
    float4 a3 = ldcs_f4(r0 + 24 + sub);
    float4 b0 = ldcs_f4(r1 + sub);
    float4 b1 = ldcs_f4(r1 + 8 + sub);
    float4 b2 = ldcs_f4(r1 + 16 + sub);
    float4 b3 = ldcs_f4(r1 + 24 + sub);

    // Conv4 + SiLU for Q (tid 0..127), K (128..255), V (256..383).
    const int ch = (tid < kGdnHeadDim)
                       ? ((kh * kGdnHeadDim) + tid)
                       : ((tid < 2 * kGdnHeadDim)
                              ? (key_dim + (kh * kGdnHeadDim) + (tid - kGdnHeadDim))
                              : ((2 * key_dim) + (vh * kGdnHeadDim) + (tid - (2 * kGdnHeadDim))));
    float y_val = 0.0F;
    float x_in = 0.0F;
    float h1 = 0.0F;
    float h2 = 0.0F;
    if (tid < 3 * kGdnHeadDim) {
        const auto f01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U)));
        const auto f23 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U) + 2U));
        const size_t cbase = static_cast<size_t>(ch) * 3U;
        const float h0 = conv_base[cbase + 0U];
        h1 = conv_base[cbase + 1U];
        h2 = conv_base[cbase + 2U];
        x_in = __bfloat162float(qkv_in[qkv_off + ch]);
        y_val = conv4_silu_f32(h0, h1, h2, x_in, f01.x, f01.y, f23.x, f23.y);
        if (tid >= 2 * kGdnHeadDim) {
            sm_v[tid - (2 * kGdnHeadDim)] = y_val;
            conv_base[cbase + 0U] = h1;
            conv_base[cbase + 1U] = h2;
            conv_base[cbase + 2U] = x_in;
        }
    }

    if constexpr (kClusterMode == 0) {
        if (tid < 2 * kGdnHeadDim) {
            const size_t cbase = static_cast<size_t>(ch) * 3U;
            conv_base[cbase + 0U] = h1;
            conv_base[cbase + 1U] = h2;
            conv_base[cbase + 2U] = x_in;
        }
    } else if constexpr (kClusterMode == 1) {
        cg::this_cluster().sync();
        if ((vh & 1) == 0 && tid < 2 * kGdnHeadDim) {
            const size_t cbase = static_cast<size_t>(ch) * 3U;
            conv_base[cbase + 0U] = h1;
            conv_base[cbase + 1U] = h2;
            conv_base[cbase + 2U] = x_in;
        }
    }

    if (tid < 2 * kGdnHeadDim) {
        const float sq = warp_sum_32(y_val * y_val);
        if (lane == 0) {
            if (warp < 4) {
                sm_pq[warp] = sq;
            } else {
                sm_pk[warp - 4] = sq;
            }
        }
    }
    __syncthreads();

    const float q_scale = rsqrtf(static_cast<float>(kGdnHeadDim));
    if (tid < kGdnHeadDim) {
        const float inv_q = rsqrtf(sm_pq[0] + sm_pq[1] + sm_pq[2] + sm_pq[3] + eps);
        sm_q[tid] = y_val * inv_q * q_scale;
    } else if (tid < 2 * kGdnHeadDim) {
        const float inv_k = rsqrtf(sm_pk[0] + sm_pk[1] + sm_pk[2] + sm_pk[3] + eps);
        sm_k[tid - kGdnHeadDim] = y_val * inv_k;
    }

    const size_t ab_off = (static_cast<size_t>(batch) * static_cast<size_t>(n_v_heads)) + vh;
    const float g_log = compute_g_f32(__bfloat162float(a_in[ab_off]), a_log[vh], dt_bias[vh]);
    const float beta = sigmoid_f32(__bfloat162float(b_in[ab_off]));
    __syncthreads();

    const auto* const k4 = reinterpret_cast<const float4*>(sm_k);
    const auto* const q4 = reinterpret_cast<const float4*>(sm_q);
    const float4 k0 = k4[sub];
    const float4 k1 = k4[8 + sub];
    const float4 k2 = k4[16 + sub];
    const float4 k3 = k4[24 + sub];
    const float4 q0 = q4[sub];
    const float4 q1 = q4[8 + sub];
    const float4 q2 = q4[16 + sub];
    const float4 q3 = q4[24 + sub];

    // Pass 0 (cols 0..63) & Pass 1 (cols 64..127) using shared deterministic recurrence helpers.
    gdn_state_update_vk_8lane(a0, a1, a2, a3, k0, k1, k2, k3, sm_v[col_in_pass], g_log, beta);
    const float o0 = gdn_state_query_vk_8lane(a0, a1, a2, a3, q0, q1, q2, q3);
    if (sub == 0) {
        sm_o[col_in_pass] = o0;
    }
    stcs_f4(r0 + sub, a0);
    stcs_f4(r0 + 8 + sub, a1);
    stcs_f4(r0 + 16 + sub, a2);
    stcs_f4(r0 + 24 + sub, a3);

    gdn_state_update_vk_8lane(b0, b1, b2, b3, k0, k1, k2, k3, sm_v[col_in_pass + 64], g_log, beta);
    const float o1 = gdn_state_query_vk_8lane(b0, b1, b2, b3, q0, q1, q2, q3);
    if (sub == 0) {
        sm_o[col_in_pass + 64] = o1;
    }
    stcs_f4(r1 + sub, b0);
    stcs_f4(r1 + 8 + sub, b1);
    stcs_f4(r1 + 16 + sub, b2);
    stcs_f4(r1 + 24 + sub, b3);

    __syncthreads();
    if (tid < kGdnHeadDim) {
        const float ov = sm_o[tid];
        const float wsq = warp_sum_32(ov * ov);
        if (lane == 0) {
            sm_po[warp] = wsq;
        }
    }
    __syncthreads();
    if (tid < kGdnHeadDim) {
        const float ss = sm_po[0] + sm_po[1] + sm_po[2] + sm_po[3];
        const float inv = rsqrtf((ss / static_cast<float>(kGdnHeadDim)) + eps);
        const float gam = __bfloat162float(norm_w[tid]);
        const float zv = __bfloat162float(z_in[v_off + tid]);
        out[v_off + tid] = __float2bfloat16_rn(sm_o[tid] * inv * gam * apply_gdn_gate<kGate>(zv));
    }

    warp::kernels::pdl_launch_dependents();
}

template <GdnGate kGate>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(kStepThreads, 2)
    gdn_step_decode_cl2_kernel(const __nv_bfloat16* qkv_in, const __nv_bfloat16* z_in,
                               const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
                               const __nv_bfloat16* conv_w, const float* a_log,
                               const float* dt_bias, const __nv_bfloat16* norm_w,
                               __nv_bfloat16* out, float* const* d_state_ptrs,
                               float* const* d_conv_ptrs, int n_k_heads, int n_v_heads, int key_dim,
                               int value_dim, int conv_dim, float eps) {
    gdn_step_decode_body<kGate, 1>(qkv_in, z_in, a_in, b_in, conv_w, a_log, dt_bias, norm_w, out,
                                   d_state_ptrs, d_conv_ptrs, n_k_heads, n_v_heads, key_dim,
                                   value_dim, conv_dim, eps);
}

template <GdnGate kGate, int kClusterMode>
__global__ void __launch_bounds__(kStepThreads, 2)
    gdn_step_decode_nocl_kernel(const __nv_bfloat16* qkv_in, const __nv_bfloat16* z_in,
                                const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
                                const __nv_bfloat16* conv_w, const float* a_log,
                                const float* dt_bias, const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out, float* const* d_state_ptrs,
                                float* const* d_conv_ptrs, int n_k_heads, int n_v_heads,
                                int key_dim, int value_dim, int conv_dim, float eps) {
    gdn_step_decode_body<kGate, kClusterMode>(qkv_in, z_in, a_in, b_in, conv_w, a_log, dt_bias,
                                              norm_w, out, d_state_ptrs, d_conv_ptrs, n_k_heads,
                                              n_v_heads, key_dim, value_dim, conv_dim, eps);
}

__global__ void __launch_bounds__(256)
    gdn_decode_conv_qk_update_kernel(const __nv_bfloat16* qkv_in, float* const* d_conv_ptrs,
                                     int two_key_dim, int conv_dim) {
    warp::kernels::pdl_wait();

    const int ch = (static_cast<int>(blockIdx.x) * 256) + static_cast<int>(threadIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    if (ch < two_key_dim) {
        float* const conv = d_conv_ptrs[batch] + (static_cast<size_t>(ch) * 3U);
        const float h1 = conv[1];
        const float h2 = conv[2];
        const float x = __bfloat162float(
            qkv_in[(static_cast<size_t>(batch) * static_cast<size_t>(conv_dim)) + ch]);
        conv[0] = h1;
        conv[1] = h2;
        conv[2] = x;
    }

    warp::kernels::pdl_launch_dependents();
}

// ============================================================================
// Non-Mutating Verify Window (NT = 1..8): Bit-Exact vs Sequential gdn_step_decode!
// Never mutates live (state, conv); records CompactKvRaw commit rows per step.
// ============================================================================
template <GdnGate kGate>
__global__ void __launch_bounds__(kStepThreads, 1)
    gdn_verify_window_kernel(const __nv_bfloat16* qkv_in, const __nv_bfloat16* z_in,
                             const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
                             const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias,
                             const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                             const float* const* d_state_ptrs, const float* const* d_conv_ptrs,
                             void* const* d_commit_row_ptrs, int num_steps, int n_k_heads,
                             int n_v_heads, int key_dim, int value_dim, int conv_dim,
                             size_t commit_row_floats, float eps) {
    warp::kernels::pdl_wait();

    __shared__ alignas(16) float sm_q[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ alignas(16) float sm_k[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ float sm_v[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ float sm_o[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ float sm_g[kGdnMaxSpecWindow];
    __shared__ float sm_b[kGdnMaxSpecWindow];
    __shared__ float sm_pq[4];
    __shared__ float sm_pk[4];
    __shared__ float sm_po[4];

    const int vh = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int group_size = n_v_heads / n_k_heads;
    const int kh = vh / group_size;
    const bool own_qk = (vh == kh * group_size);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* const state_base =
        d_state_ptrs[batch] + (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
    const float* const conv_base = d_conv_ptrs[batch];
    auto* const commit_base = static_cast<float*>(d_commit_row_ptrs[batch]);

    const size_t step_qkv_base =
        static_cast<size_t>(batch) * static_cast<size_t>(num_steps) * static_cast<size_t>(conv_dim);
    const size_t step_v_base = static_cast<size_t>(batch) * static_cast<size_t>(num_steps) *
                               static_cast<size_t>(value_dim);
    const size_t step_ab_base = static_cast<size_t>(batch) * static_cast<size_t>(num_steps) *
                                static_cast<size_t>(n_v_heads);

    // 1. Streaming read of live state (read-only; never written back!).
    const int col_in_pass = tid >> 3; // 0..63
    const int sub = tid & 7;          // 0..7
    const auto* const r0 = reinterpret_cast<const float4*>(
        state_base + (static_cast<size_t>(col_in_pass) * kGdnHeadDim));
    const auto* const r1 = reinterpret_cast<const float4*>(
        state_base + (static_cast<size_t>(col_in_pass + 64) * kGdnHeadDim));
    float4 a0 = ldcs_f4(r0 + sub);
    float4 a1 = ldcs_f4(r0 + 8 + sub);
    float4 a2 = ldcs_f4(r0 + 16 + sub);
    float4 a3 = ldcs_f4(r0 + 24 + sub);
    float4 b0 = ldcs_f4(r1 + sub);
    float4 b1 = ldcs_f4(r1 + 8 + sub);
    float4 b2 = ldcs_f4(r1 + 16 + sub);
    float4 b3 = ldcs_f4(r1 + 24 + sub);

    // 2. Load conv weights and read-only 3-tap history into registers.
    const int ch = (tid < kGdnHeadDim)
                       ? ((kh * kGdnHeadDim) + tid)
                       : ((tid < 2 * kGdnHeadDim)
                              ? (key_dim + (kh * kGdnHeadDim) + (tid - kGdnHeadDim))
                              : ((2 * key_dim) + (vh * kGdnHeadDim) + (tid - (2 * kGdnHeadDim))));
    float w0 = 0.0F;
    float w1 = 0.0F;
    float w2 = 0.0F;
    float w3 = 0.0F;
    float h0 = 0.0F;
    float h1 = 0.0F;
    float h2 = 0.0F;
    if (tid < 3 * kGdnHeadDim) {
        const auto f01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U)));
        const auto f23 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U) + 2U));
        w0 = f01.x;
        w1 = f01.y;
        w2 = f23.x;
        w3 = f23.y;
        const size_t cbase = static_cast<size_t>(ch) * 3U;
        h0 = conv_base[cbase + 0U];
        h1 = conv_base[cbase + 1U];
        h2 = conv_base[cbase + 2U];
    }

    if (tid < num_steps) {
        const size_t ab_off =
            step_ab_base + (static_cast<size_t>(tid) * static_cast<size_t>(n_v_heads)) + vh;
        sm_g[tid] = compute_g_f32(__bfloat162float(a_in[ab_off]), a_log[vh], dt_bias[vh]);
        sm_b[tid] = sigmoid_f32(__bfloat162float(b_in[ab_off]));
    }

    // 3. Per-step conv4 + SiLU + L2-norm + CompactKvRaw commit row writes (exact decode order).
    const float q_scale = rsqrtf(static_cast<float>(kGdnHeadDim));
    for (int t = 0; t < num_steps; ++t) {
        const size_t row_off = step_qkv_base + (static_cast<size_t>(t) * conv_dim);
        float x_in = 0.0F;
        float y_val = 0.0F;
        if (tid < 3 * kGdnHeadDim) {
            x_in = __bfloat162float(qkv_in[row_off + ch]);
            y_val = conv4_silu_f32(h0, h1, h2, x_in, w0, w1, w2, w3);
            h0 = h1;
            h1 = h2;
            h2 = x_in;
            if (tid >= 2 * kGdnHeadDim) {
                sm_v[t][tid - (2 * kGdnHeadDim)] = y_val;
            }
        }
        if (tid < 2 * kGdnHeadDim) {
            const float sq = warp_sum_32(y_val * y_val);
            if (lane == 0) {
                if (warp < 4) {
                    sm_pq[warp] = sq;
                } else {
                    sm_pk[warp - 4] = sq;
                }
            }
        }
        __syncthreads();
        if (tid < kGdnHeadDim) {
            const float inv_q = rsqrtf(sm_pq[0] + sm_pq[1] + sm_pq[2] + sm_pq[3] + eps);
            sm_q[t][tid] = y_val * inv_q * q_scale;
        } else if (tid < 2 * kGdnHeadDim) {
            const float inv_k = rsqrtf(sm_pk[0] + sm_pk[1] + sm_pk[2] + sm_pk[3] + eps);
            sm_k[t][tid - kGdnHeadDim] = y_val * inv_k;
        }
        __syncthreads();

        // Write CompactKvRaw commit row: [raw_qkv(conv_dim), k_norm(key_dim), v_conv(value_dim),
        // g(n_v_heads), beta(n_v_heads)].
        float* const cr = commit_base + (static_cast<size_t>(t) * commit_row_floats);
        if (tid < 2 * kGdnHeadDim) {
            if (own_qk) {
                cr[ch] = x_in;
                if (tid >= kGdnHeadDim) {
                    cr[conv_dim + (kh * kGdnHeadDim) + (tid - kGdnHeadDim)] =
                        sm_k[t][tid - kGdnHeadDim];
                }
            }
        } else if (tid < 3 * kGdnHeadDim) {
            const int vcol = tid - (2 * kGdnHeadDim);
            cr[ch] = x_in;
            cr[conv_dim + key_dim + (vh * kGdnHeadDim) + vcol] = y_val;
        }
        if (tid == 0) {
            cr[conv_dim + key_dim + value_dim + vh] = sm_g[t];
            cr[conv_dim + key_dim + value_dim + n_v_heads + vh] = sm_b[t];
        }
    }

    // 4. Recurrence over num_steps in registers (bit-identical to sequential gdn_step_decode!).
    for (int t = 0; t < num_steps; ++t) {
        const float g_log = sm_g[t];
        const float beta = sm_b[t];
        const auto* const k4 = reinterpret_cast<const float4*>(sm_k[t]);
        const auto* const q4 = reinterpret_cast<const float4*>(sm_q[t]);
        const float4 k0 = k4[sub];
        const float4 k1 = k4[8 + sub];
        const float4 k2 = k4[16 + sub];
        const float4 k3 = k4[24 + sub];
        const float4 q0 = q4[sub];
        const float4 q1 = q4[8 + sub];
        const float4 q2 = q4[16 + sub];
        const float4 q3 = q4[24 + sub];

        gdn_state_update_vk_8lane(a0, a1, a2, a3, k0, k1, k2, k3, sm_v[t][col_in_pass], g_log,
                                  beta);
        const float o0 = gdn_state_query_vk_8lane(a0, a1, a2, a3, q0, q1, q2, q3);
        if (sub == 0) {
            sm_o[t][col_in_pass] = o0;
        }

        gdn_state_update_vk_8lane(b0, b1, b2, b3, k0, k1, k2, k3, sm_v[t][col_in_pass + 64], g_log,
                                  beta);
        const float o1 = gdn_state_query_vk_8lane(b0, b1, b2, b3, q0, q1, q2, q3);
        if (sub == 0) {
            sm_o[t][col_in_pass + 64] = o1;
        }
    }
    __syncthreads();

    // 5. Fused RMSNormGated over all num_steps (exact same warp reduction order as step_decode).
    const float gam = (tid < kGdnHeadDim) ? __bfloat162float(norm_w[tid]) : 0.0F;
    for (int t = 0; t < num_steps; ++t) {
        if (tid < kGdnHeadDim) {
            const float ov = sm_o[t][tid];
            const float wsq = warp_sum_32(ov * ov);
            if (lane == 0) {
                sm_po[warp] = wsq;
            }
        }
        __syncthreads();
        if (tid < kGdnHeadDim) {
            const float ss = sm_po[0] + sm_po[1] + sm_po[2] + sm_po[3];
            const float inv = rsqrtf((ss / static_cast<float>(kGdnHeadDim)) + eps);
            const size_t o_off = step_v_base +
                                 (static_cast<size_t>(t) * static_cast<size_t>(value_dim)) +
                                 (vh * kGdnHeadDim) + tid;
            const float zv = __bfloat162float(z_in[o_off]);
            out[o_off] = __float2bfloat16_rn(sm_o[t][tid] * inv * gam * apply_gdn_gate<kGate>(zv));
        }
        if (t + 1 < num_steps) {
            __syncthreads();
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t launch_gdn_step_decode(const GdnStepDecodeParams& params,
                                     const GdnLayerGeometry& geom, cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>(params.cfg.n_v_heads),
                    static_cast<uint32_t>(params.batch_size));
    const dim3 block(static_cast<uint32_t>(kStepThreads));

    if (geom.group_size == 2) {
        if (params.cfg.gate == GdnGate::Silu) {
            return warp::kernels::launch_pdl(
                gdn_step_decode_cl2_kernel<GdnGate::Silu>, grid, block, 0U, stream, params.qkv_in,
                params.z, params.a, params.b, params.conv_w, params.a_log, params.dt_bias,
                params.norm_w, params.out, params.d_state_ptrs, params.d_conv_ptrs,
                params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim,
                geom.conv_dim, params.cfg.eps);
        }
        return warp::kernels::launch_pdl(gdn_step_decode_cl2_kernel<GdnGate::Sigmoid>, grid, block,
                                         0U, stream, params.qkv_in, params.z, params.a, params.b,
                                         params.conv_w, params.a_log, params.dt_bias, params.norm_w,
                                         params.out, params.d_state_ptrs, params.d_conv_ptrs,
                                         params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim,
                                         geom.value_dim, geom.conv_dim, params.cfg.eps);
    }

    if (geom.group_size == 1) {
        if (params.cfg.gate == GdnGate::Silu) {
            return warp::kernels::launch_pdl(
                gdn_step_decode_nocl_kernel<GdnGate::Silu, 0>, grid, block, 0U, stream,
                params.qkv_in, params.z, params.a, params.b, params.conv_w, params.a_log,
                params.dt_bias, params.norm_w, params.out, params.d_state_ptrs, params.d_conv_ptrs,
                params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim,
                geom.conv_dim, params.cfg.eps);
        }
        return warp::kernels::launch_pdl(
            gdn_step_decode_nocl_kernel<GdnGate::Sigmoid, 0>, grid, block, 0U, stream,
            params.qkv_in, params.z, params.a, params.b, params.conv_w, params.a_log,
            params.dt_bias, params.norm_w, params.out, params.d_state_ptrs, params.d_conv_ptrs,
            params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim,
            params.cfg.eps);
    }

    warp_status_t st = WARP_OK;
    if (params.cfg.gate == GdnGate::Silu) {
        st = warp::kernels::launch_pdl(gdn_step_decode_nocl_kernel<GdnGate::Silu, 2>, grid, block,
                                       0U, stream, params.qkv_in, params.z, params.a, params.b,
                                       params.conv_w, params.a_log, params.dt_bias, params.norm_w,
                                       params.out, params.d_state_ptrs, params.d_conv_ptrs,
                                       params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim,
                                       geom.value_dim, geom.conv_dim, params.cfg.eps);
    } else {
        st = warp::kernels::launch_pdl(
            gdn_step_decode_nocl_kernel<GdnGate::Sigmoid, 2>, grid, block, 0U, stream,
            params.qkv_in, params.z, params.a, params.b, params.conv_w, params.a_log,
            params.dt_bias, params.norm_w, params.out, params.d_state_ptrs, params.d_conv_ptrs,
            params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim,
            params.cfg.eps);
    }
    if (st != WARP_OK) {
        return st;
    }

    const int two_key_dim = 2 * geom.key_dim;
    const auto qk_blocks = static_cast<uint32_t>((two_key_dim + 255) / 256);
    return warp::kernels::launch_pdl(
        gdn_decode_conv_qk_update_kernel, dim3(qk_blocks, static_cast<uint32_t>(params.batch_size)),
        dim3(256U), 0U, stream, params.qkv_in, params.d_conv_ptrs, two_key_dim, geom.conv_dim);
}

warp_status_t launch_gdn_verify_window(const GdnVerifyWindowParams& params,
                                       const GdnLayerGeometry& geom, cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>(params.cfg.n_v_heads),
                    static_cast<uint32_t>(params.batch_size));
    const dim3 block(static_cast<uint32_t>(kStepThreads));
    const size_t commit_row_floats = static_cast<size_t>(geom.commit_row_bytes_per_layer / 4ULL);

    if (params.cfg.gate == GdnGate::Silu) {
        return warp::kernels::launch_pdl(
            gdn_verify_window_kernel<GdnGate::Silu>, grid, block, 0U, stream, params.qkv_in,
            params.z, params.a, params.b, params.conv_w, params.a_log, params.dt_bias,
            params.norm_w, params.out, params.d_state_ptrs, params.d_conv_ptrs,
            params.d_commit_row_ptrs, params.num_steps, params.cfg.n_k_heads, params.cfg.n_v_heads,
            geom.key_dim, geom.value_dim, geom.conv_dim, commit_row_floats, params.cfg.eps);
    }
    return warp::kernels::launch_pdl(
        gdn_verify_window_kernel<GdnGate::Sigmoid>, grid, block, 0U, stream, params.qkv_in,
        params.z, params.a, params.b, params.conv_w, params.a_log, params.dt_bias, params.norm_w,
        params.out, params.d_state_ptrs, params.d_conv_ptrs, params.d_commit_row_ptrs,
        params.num_steps, params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim,
        geom.conv_dim, commit_row_floats, params.cfg.eps);
}

} // namespace warp::gdn