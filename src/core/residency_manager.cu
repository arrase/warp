#include "warp/core/residency_manager.hpp"

#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm_types.hpp"

#include <cuda_runtime.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <utility>

namespace warp::core {
namespace {

[[nodiscard]] void* device_va_to_ptr(VmmDevicePtr va) noexcept {
    return std::bit_cast<void*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] warp_status_t thunk_quiesce(ResidencyOpsContext* ctx) noexcept {
    return reinterpret_cast<CudaResidencyTransfer*>(ctx)->quiesce();
}

[[nodiscard]] warp_status_t thunk_copy_d2h(ResidencyOpsContext* ctx, std::byte* dst_host,
                                           VmmDevicePtr src_device_va, size_t bytes) noexcept {
    return reinterpret_cast<CudaResidencyTransfer*>(ctx)->copy_d2h(dst_host, src_device_va, bytes);
}

[[nodiscard]] warp_status_t thunk_copy_h2d(ResidencyOpsContext* ctx, VmmDevicePtr dst_device_va,
                                           const std::byte* src_host, size_t bytes) noexcept {
    return reinterpret_cast<CudaResidencyTransfer*>(ctx)->copy_h2d(dst_device_va, src_host, bytes);
}

[[nodiscard]] HostMlockedOutcome thunk_reserve_mlocked(ResidencyOpsContext* /*ctx*/, size_t bytes) {
    return PinnedHostMemory::global().reserve_mlocked(bytes);
}

} // namespace

struct CudaResidencyTransfer::Impl {
    StreamQuiescer* quiescer = nullptr;
    cudaStream_t copy_stream = nullptr;
    bool stream_registered = false;
    int device_index = 0;

    ~Impl() noexcept { reset(); }

    void reset() noexcept {
        if (copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
        }
        if (stream_registered && quiescer != nullptr && copy_stream != nullptr) {
            (void)quiescer->unregister_stream(reinterpret_cast<VmmStreamHandle>(copy_stream));
            stream_registered = false;
        }
        if (copy_stream != nullptr) {
            (void)cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
    }
};

void CudaResidencyTransfer::ImplDeleter::operator()(Impl* ptr) const noexcept {
    std::default_delete<Impl>{}(ptr);
}

CudaResidencyTransfer::CudaResidencyTransfer(std::unique_ptr<Impl, ImplDeleter> impl) noexcept
    : impl_(std::move(impl)) {}

CudaResidencyTransfer::~CudaResidencyTransfer() noexcept = default;

Result<std::unique_ptr<CudaResidencyTransfer>>
CudaResidencyTransfer::create(PipelineARuntime& runtime) {
    return create(runtime.quiescer(), runtime.device_index());
}

Result<std::unique_ptr<CudaResidencyTransfer>>
CudaResidencyTransfer::create(StreamQuiescer& quiescer, int device_index) {
    if (const cudaError_t err = cudaSetDevice(device_index); err != cudaSuccess) {
        return Result<std::unique_ptr<CudaResidencyTransfer>>::failure(
            std::format("cudaSetDevice({}) failed: {}", device_index, cudaGetErrorString(err)));
    }

    std::unique_ptr<Impl, ImplDeleter> impl(new Impl());
    impl->quiescer = &quiescer;
    impl->device_index = device_index;

    if (const cudaError_t err =
            cudaStreamCreateWithFlags(&impl->copy_stream, cudaStreamNonBlocking);
        err != cudaSuccess) {
        return Result<std::unique_ptr<CudaResidencyTransfer>>::failure(
            std::format("cudaStreamCreateWithFlags failed: {}", cudaGetErrorString(err)));
    }

    if (const warp_status_t reg_st =
            impl->quiescer->register_stream(reinterpret_cast<VmmStreamHandle>(impl->copy_stream));
        reg_st != WARP_OK) {
        return Result<std::unique_ptr<CudaResidencyTransfer>>::failure(
            std::format("StreamQuiescer::register_stream failed for residency copy stream "
                        "(status={})",
                        static_cast<int>(reg_st)));
    }
    impl->stream_registered = true;

    return Result<std::unique_ptr<CudaResidencyTransfer>>::success(
        std::unique_ptr<CudaResidencyTransfer>(new CudaResidencyTransfer(std::move(impl))));
}

ResidencyOps CudaResidencyTransfer::make_ops() noexcept {
    return ResidencyOps{
        .ctx = reinterpret_cast<ResidencyOpsContext*>(this),
        .quiesce_fn = &thunk_quiesce,
        .copy_d2h_fn = &thunk_copy_d2h,
        .copy_h2d_fn = &thunk_copy_h2d,
        .reserve_mlocked_fn = &thunk_reserve_mlocked,
    };
}

warp_status_t CudaResidencyTransfer::quiesce() noexcept {
    if (impl_ == nullptr || impl_->quiescer == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    return impl_->quiescer->quiesce_and_run([]() noexcept { return WARP_OK; });
}

warp_status_t CudaResidencyTransfer::copy_d2h(std::byte* dst_host, VmmDevicePtr src_device_va,
                                              size_t bytes) noexcept {
    if (impl_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_host == nullptr || src_device_va == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cudaSetDevice(impl_->device_index) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    if (cudaMemcpyAsync(dst_host, device_va_to_ptr(src_device_va), bytes, cudaMemcpyDeviceToHost,
                        impl_->copy_stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    return (cudaStreamSynchronize(impl_->copy_stream) == cudaSuccess) ? WARP_OK : WARP_ERR_CUDA;
}

warp_status_t CudaResidencyTransfer::copy_h2d(VmmDevicePtr dst_device_va, const std::byte* src_host,
                                              size_t bytes) noexcept {
    if (impl_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_device_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cudaSetDevice(impl_->device_index) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    if (cudaMemcpyAsync(device_va_to_ptr(dst_device_va), src_host, bytes, cudaMemcpyHostToDevice,
                        impl_->copy_stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    return (cudaStreamSynchronize(impl_->copy_stream) == cudaSuccess) ? WARP_OK : WARP_ERR_CUDA;
}

} // namespace warp::core
