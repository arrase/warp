#include "gdn_internal.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

[[nodiscard]] warp_status_t validate_pool_slot(const GdnStatePool* pool, int slot_id,
                                               VmmDevicePtr& out_slot_va,
                                               size_t& out_slot_bytes) noexcept {
    if (pool == nullptr || !pool->valid()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (pool->is_poisoned()) {
        const warp_status_t st = pool->poison_status();
        return (st != WARP_OK) ? st : WARP_ERR_CUDA;
    }
    if (slot_id < 0 || slot_id >= pool->active_slots()) {
        return WARP_ERR_INVALID_ARG;
    }
    const VmmDevicePtr slot_va = pool->slot_base_va(slot_id);
    const uint64_t slot_bytes = pool->slot_bytes();
    if (slot_va == 0ULL || slot_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    out_slot_va = slot_va;
    out_slot_bytes = static_cast<size_t>(slot_bytes);
    return WARP_OK;
}

} // namespace

warp_status_t gdn_snapshot_evacuate_d2h_async(const GdnSnapshotEvacuateParams& params) noexcept {
    VmmDevicePtr src_slot_va = 0ULL;
    size_t slot_bytes = 0U;
    if (const warp_status_t st =
            validate_pool_slot(params.pool, params.slot_id, src_slot_va, slot_bytes);
        st != WARP_OK) {
        return st;
    }
    if (params.dst_pinned_host == nullptr || params.dst_capacity_bytes < slot_bytes ||
        params.deferral_ready_event == nullptr || params.d2h_done_event == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const VmmDevicePtr deferral_va = params.pool->deferral_base_va();
    if (deferral_va == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    if (params.prev_d2h_done_event != nullptr) {
        if (const cudaError_t err =
                cudaStreamWaitEvent(params.compute_stream, params.prev_d2h_done_event, 0U);
            err != cudaSuccess) {
            return warp::kernels::detail::cuda_err_to_status(err);
        }
    }

    auto* const deferral_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(deferral_va));
    const auto* const src_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(src_slot_va));

    if (const cudaError_t err = cudaMemcpyAsync(deferral_ptr, src_ptr, slot_bytes,
                                                cudaMemcpyDeviceToDevice, params.compute_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err = cudaEventRecord(params.deferral_ready_event, params.compute_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err =
            cudaStreamWaitEvent(params.copy_stream, params.deferral_ready_event, 0U);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err = cudaMemcpyAsync(params.dst_pinned_host, deferral_ptr, slot_bytes,
                                                cudaMemcpyDeviceToHost, params.copy_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err = cudaEventRecord(params.d2h_done_event, params.copy_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    return WARP_OK;
}

warp_status_t gdn_snapshot_restore_h2d_async(const GdnSnapshotRestoreParams& params) noexcept {
    VmmDevicePtr dst_slot_va = 0ULL;
    size_t slot_bytes = 0U;
    if (const warp_status_t st =
            validate_pool_slot(params.pool, params.dst_slot_id, dst_slot_va, slot_bytes);
        st != WARP_OK) {
        return st;
    }
    if (params.src_pinned_host == nullptr || params.src_bytes != slot_bytes ||
        params.h2d_done_event == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* const dst_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_slot_va));
    if (const cudaError_t err = cudaMemcpyAsync(dst_ptr, params.src_pinned_host, slot_bytes,
                                                cudaMemcpyHostToDevice, params.copy_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err = cudaEventRecord(params.h2d_done_event, params.copy_stream);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    if (const cudaError_t err =
            cudaStreamWaitEvent(params.compute_stream, params.h2d_done_event, 0U);
        err != cudaSuccess) {
        return warp::kernels::detail::cuda_err_to_status(err);
    }
    return WARP_OK;
}

} // namespace warp::gdn
