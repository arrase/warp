#include "ple_internal.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace warp::ple {
namespace {

__global__ void __launch_bounds__(32)
    ple_poll_pinned_flag_kernel(const uint32_t* d_pinned_sync_flag, uint32_t expected_seq,
                                uint32_t* d_abort_observed) {
    warp::kernels::pdl_wait();

    if (threadIdx.x == 0U && blockIdx.x == 0U) {
        uint32_t aborted = 0U;
        while (true) {
            const uint32_t val = detail::ld_acquire_sys_u32(d_pinned_sync_flag);
            if ((val & kPleSyncAbortBit) != 0U) {
                __threadfence_system();
                aborted = 1U;
                break;
            }
            const uint32_t cur_seq = val & kPleSyncSeqMask;
            if (static_cast<int32_t>((cur_seq - expected_seq) << 2U) >= 0) {
                __threadfence_system();
                break;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(64U);
#endif
        }
        if (d_abort_observed != nullptr) {
            *d_abort_observed = aborted;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

namespace detail {

warp_status_t ple_sync_prepare() noexcept {
    cudaFuncAttributes attr{};
    const cudaError_t err =
        cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ple_poll_pinned_flag_kernel));
    return cuda_err_to_status(err);
}

} // namespace detail

warp_status_t ple_wait_pinned_flag(const PleSyncWaitParams& params, cudaStream_t stream) noexcept {
    if (params.expected_seq == 0U || (params.expected_seq & ~kPleSyncSeqMask) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!detail::is_aligned_bytes(params.d_pinned_sync_flag, alignof(uint32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_abort_observed != nullptr &&
        !detail::is_aligned_bytes(params.d_abort_observed, alignof(uint32_t))) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t wait_seq = params.expected_seq & kPleSyncSeqMask;
    return warp::kernels::launch_pdl(ple_poll_pinned_flag_kernel, dim3(1U), dim3(1U), 0U, stream,
                                     params.d_pinned_sync_flag, wait_seq, params.d_abort_observed);
}

} // namespace warp::ple
