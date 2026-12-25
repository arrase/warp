#include "gdn_internal.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

inline constexpr int kCommitThreads = 512;

// CUDA Graph-safe replay-on-commit kernel (Gate B winner: HeadVK [HV, V, K] + CompactKvRaw).
// Reads device-resident d_accept_counts[batch] (0 D2H sync), replays strictly accepted steps
// 0..n_keep-1 into FP32 state using the exact same gdn_state_update_vk_8lane primitive as
// gdn_step_decode and gdn_verify_window, and advances the 3-tap FP32 conv4 history atomically.
// When n_keep == 0, live state and conv history remain 100% untouched.
__global__ void __launch_bounds__(kCommitThreads, 2)
    gdn_commit_replay_kernel(float* const* d_state_ptrs, float* const* d_conv_ptrs,
                             const void* const* d_commit_row_ptrs, const int32_t* d_accept_counts,
                             int max_spec_steps, int n_k_heads, int n_v_heads, int key_dim,
                             int value_dim, int conv_dim, size_t commit_row_floats) {
    warp::kernels::pdl_wait();

    const int blk = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    int n_keep = d_accept_counts[batch];
    if (n_keep < 0) {
        n_keep = 0;
    } else if (n_keep > max_spec_steps) {
        n_keep = max_spec_steps;
    }
    if (n_keep == 0) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const auto* const commit_base = static_cast<const float*>(d_commit_row_ptrs[batch]);

    // Tail blocks update the 3-tap FP32 conv4 history from CompactKvRaw raw qkv_in entries.
    if (blk >= n_v_heads) {
        const int ch = ((blk - n_v_heads) * kCommitThreads) + tid;
        if (ch < conv_dim) {
            float* const conv = d_conv_ptrs[batch] + (static_cast<size_t>(ch) * 3U);
            const float h1 = (n_keep == 1) ? conv[1] : 0.0F;
            const float h2 = (n_keep < 3) ? conv[2] : 0.0F;
            const float new0 =
                (n_keep == 1)
                    ? h1
                    : ((n_keep == 2)
                           ? h2
                           : commit_base[(static_cast<size_t>(n_keep - 3) * commit_row_floats) +
                                         ch]);
            const float new1 =
                (n_keep == 1)
                    ? h2
                    : commit_base[(static_cast<size_t>(n_keep - 2) * commit_row_floats) + ch];
            const float new2 =
                commit_base[(static_cast<size_t>(n_keep - 1) * commit_row_floats) + ch];
            conv[0] = new0;
            conv[1] = new1;
            conv[2] = new2;
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    __shared__ alignas(16) float sm_k[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ float sm_v[kGdnMaxSpecWindow][kGdnHeadDim];
    __shared__ float sm_g[kGdnMaxSpecWindow];
    __shared__ float sm_b[kGdnMaxSpecWindow];

    const int vh = blk;
    const int group_size = n_v_heads / n_k_heads;
    const int kh = vh / group_size;

    // Issue streaming HeadVK state loads immediately so GDDR7 latency overlaps SMEM fill.
    float* const state_base =
        d_state_ptrs[batch] + (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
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

    // Load CompactKvRaw (k_norm, v_conv, g, beta) for steps 0..n_keep-1 into shared memory.
    for (int base_t = 0; base_t < n_keep; base_t += 4) {
        const int t = base_t + (tid >> 7);
        const int col = tid & (kGdnHeadDim - 1);
        if (t < n_keep) {
            const float* const cr = commit_base + (static_cast<size_t>(t) * commit_row_floats);
            sm_k[t][col] = cr[conv_dim + (kh * kGdnHeadDim) + col];
            sm_v[t][col] = cr[conv_dim + key_dim + (vh * kGdnHeadDim) + col];
        }
    }
    if (tid < n_keep) {
        const float* const cr = commit_base + (static_cast<size_t>(tid) * commit_row_floats);
        sm_g[tid] = cr[conv_dim + key_dim + value_dim + vh];
        sm_b[tid] = cr[conv_dim + key_dim + value_dim + n_v_heads + vh];
    }
    __syncthreads();

    // Replay steps 0..n_keep-1 with exact decode/verify FP32 update order.
    for (int t = 0; t < n_keep; ++t) {
        const float g_log = sm_g[t];
        const float beta = sm_b[t];
        const auto* const k4 = reinterpret_cast<const float4*>(sm_k[t]);
        const float4 k0 = k4[sub];
        const float4 k1 = k4[8 + sub];
        const float4 k2 = k4[16 + sub];
        const float4 k3 = k4[24 + sub];

        gdn_state_update_vk_8lane(a0, a1, a2, a3, k0, k1, k2, k3, sm_v[t][col_in_pass], g_log,
                                  beta);
        gdn_state_update_vk_8lane(b0, b1, b2, b3, k0, k1, k2, k3, sm_v[t][col_in_pass + 64], g_log,
                                  beta);
    }

    stcs_f4(r0 + sub, a0);
    stcs_f4(r0 + 8 + sub, a1);
    stcs_f4(r0 + 16 + sub, a2);
    stcs_f4(r0 + 24 + sub, a3);
    stcs_f4(r1 + sub, b0);
    stcs_f4(r1 + 8 + sub, b1);
    stcs_f4(r1 + 16 + sub, b2);
    stcs_f4(r1 + 24 + sub, b3);

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t launch_gdn_commit_replay(const GdnCommitReplayParams& params,
                                       const GdnLayerGeometry& geom, cudaStream_t stream) noexcept {
    const int conv_blocks = (geom.conv_dim + kCommitThreads - 1) / kCommitThreads;
    const dim3 grid(static_cast<uint32_t>(params.cfg.n_v_heads + conv_blocks),
                    static_cast<uint32_t>(params.batch_size));
    const dim3 block(static_cast<uint32_t>(kCommitThreads));
    const size_t commit_row_floats = static_cast<size_t>(geom.commit_row_bytes_per_layer / 4ULL);

    return warp::kernels::launch_pdl(
        gdn_commit_replay_kernel, grid, block, 0U, stream, params.d_state_ptrs, params.d_conv_ptrs,
        params.d_commit_row_ptrs, params.d_accept_counts, params.max_spec_steps,
        params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim,
        commit_row_floats);
}

} // namespace warp::gdn
