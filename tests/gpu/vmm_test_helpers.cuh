#pragma once

#include "warpinfer.h"
#include "warpinfer/vmm_arenas.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warpinfer::vmm_test {

template <typename T> [[nodiscard]] T* device_ptr_cast(VmmDevicePtr va) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

class ScopedCudaStream {
  public:
    ScopedCudaStream() = default;
    ~ScopedCudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    [[nodiscard]] cudaError_t create_non_blocking() noexcept {
        return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    [[nodiscard]] VmmStreamHandle handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(stream_);
    }

  private:
    cudaStream_t stream_ = nullptr;
};

class ScopedStreamRegistration {
  public:
    ScopedStreamRegistration(StreamQuiescer& quiescer, VmmStreamHandle stream) noexcept
        : quiescer_(&quiescer), stream_(stream) {}

    ~ScopedStreamRegistration() noexcept {
        if (registered_) {
            (void)quiescer_->unregister_stream(stream_);
        }
    }

    ScopedStreamRegistration(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration& operator=(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration(ScopedStreamRegistration&&) = delete;
    ScopedStreamRegistration& operator=(ScopedStreamRegistration&&) = delete;

    [[nodiscard]] wi_status_t register_now() {
        const wi_status_t st = quiescer_->register_stream(stream_);
        registered_ = (st == WI_OK);
        return st;
    }

  private:
    StreamQuiescer* quiescer_ = nullptr;
    VmmStreamHandle stream_ = nullptr;
    bool registered_ = false;
};

class ScopedDeviceBuffer {
  public:
    ScopedDeviceBuffer() = default;
    ~ScopedDeviceBuffer() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer(ScopedDeviceBuffer&&) = delete;
    ScopedDeviceBuffer& operator=(ScopedDeviceBuffer&&) = delete;

    [[nodiscard]] cudaError_t allocate(size_t bytes) noexcept {
        bytes_ = bytes;
        return cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes);
    }

    [[nodiscard]] cudaError_t fill_sentinel(uint8_t pattern, cudaStream_t stream) noexcept {
        return cudaMemsetAsync(ptr_, static_cast<int>(pattern), bytes_, stream);
    }

    [[nodiscard]] uint8_t* ptr() noexcept { return ptr_; }

  private:
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0U;
};

} // namespace warpinfer::vmm_test
