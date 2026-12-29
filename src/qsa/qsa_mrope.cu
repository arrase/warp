#include "qsa_internal.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::qsa {
namespace {

inline constexpr uint32_t kMropeThreads = 256U;

__device__ __forceinline__ uint32_t mrope_axis_for_pair(uint32_t j, uint32_t s0, uint32_t s1,
                                                        uint32_t s2, bool interleaved) noexcept {
    if (interleaved) {
        const uint32_t mod = j % 3U;
        if (mod == 1U && j < (3U * s1)) {
            return 1U;
        }
        if (mod == 2U && j < (3U * s2)) {
            return 2U;
        }
        return 0U;
    }
    if (j < s0) {
        return 0U;
    }
    return (j < (s0 + s1)) ? 1U : 2U;
}

__global__ void __launch_bounds__(kMropeThreads)
    qsa_mrope_compute_kernel(const int32_t* d_positions, const float* d_inv_freq, float* cos_out,
                             float* sin_out, uint32_t total_tokens, uint32_t half_dim, uint32_t s0,
                             uint32_t s1, uint32_t s2, bool positions_are_3d, bool interleaved) {
    warp::kernels::pdl_wait();

    const size_t total_elems = static_cast<size_t>(total_tokens) * static_cast<size_t>(half_dim);
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    if (idx >= total_elems) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const uint32_t tok = static_cast<uint32_t>(idx / static_cast<size_t>(half_dim));
    const uint32_t pair = static_cast<uint32_t>(idx - (static_cast<size_t>(tok) * half_dim));

    uint32_t axis = 0U;
    if (positions_are_3d) {
        axis = mrope_axis_for_pair(pair, s0, s1, s2, interleaved);
    }
    const size_t pos_off = (static_cast<size_t>(axis) * static_cast<size_t>(total_tokens)) + tok;
    const int32_t pos = d_positions[pos_off];
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPi = 6.28318530717958647692528676655901;
    const double angle = static_cast<double>(pos) * static_cast<double>(d_inv_freq[pair]);
    const double k = rint(angle * kInvTwoPi);
    const float reduced = static_cast<float>(fma(-k, kTwoPi, angle));

    float s = 0.0F;
    float c = 1.0F;
    __sincosf(reduced, &s, &c);

    warp::kernels::pdl_launch_dependents();
    cos_out[idx] = c;
    sin_out[idx] = s;
}

} // namespace

warp_status_t qsa_mrope_compute(const QsaMropeParams& params, cudaStream_t stream) noexcept {
    if (validate_qsa_config(params.cfg) != WARP_OK || params.d_positions == nullptr ||
        params.d_inv_freq == nullptr || params.cos_out == nullptr || params.sin_out == nullptr ||
        params.total_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t total_tokens = static_cast<uint32_t>(params.total_tokens);
    const uint32_t half_dim = params.cfg.rotary_dim / 2U;
    const size_t total_elems = static_cast<size_t>(total_tokens) * static_cast<size_t>(half_dim);
    const size_t blocks = (total_elems + kMropeThreads - 1U) / kMropeThreads;
    if (blocks == 0U || blocks > 0xFFFFFFFFULL) {
        return WARP_ERR_INVALID_ARG;
    }

    return warp::kernels::launch_pdl(
        qsa_mrope_compute_kernel, dim3(static_cast<uint32_t>(blocks)), dim3(kMropeThreads), 0U,
        stream, params.d_positions, params.d_inv_freq, params.cos_out, params.sin_out, total_tokens,
        half_dim, params.cfg.mrope_section[0], params.cfg.mrope_section[1],
        params.cfg.mrope_section[2], params.positions_are_3d, params.cfg.mrope_interleaved);
}

} // namespace warp::qsa
