#include "warpinfer/l2_flush.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace warpinfer {

L2Flush::L2Flush() noexcept = default;

L2Flush::L2Flush(uint64_t l2_cache_bytes) {
    if (l2_cache_bytes > std::numeric_limits<size_t>::max() / 2U) {
        throw std::overflow_error("L2Flush size overflow");
    }
    const uint64_t requested =
        (l2_cache_bytes == 0ULL) ? static_cast<uint64_t>(kMinFlushBytes) : (l2_cache_bytes * 2ULL);
    const size_t alloc_bytes = std::max(kMinFlushBytes, static_cast<size_t>(requested));

    void* ptr = nullptr;
    const cudaError_t alloc_err = cudaMalloc(&ptr, alloc_bytes);
    if (alloc_err != cudaSuccess) {
        throw std::runtime_error(std::string("L2Flush cudaMalloc failed: ") +
                                 cudaGetErrorString(alloc_err));
    }
    const cudaError_t init_err = cudaMemset(ptr, 0, alloc_bytes);
    if (init_err != cudaSuccess) {
        (void)cudaFree(ptr);
        throw std::runtime_error(std::string("L2Flush cudaMemset failed: ") +
                                 cudaGetErrorString(init_err));
    }
    // Complete default-stream initialization before callers flush on non-blocking streams.
    const cudaError_t sync_err = cudaStreamSynchronize(nullptr);
    if (sync_err != cudaSuccess) {
        (void)cudaFree(ptr);
        throw std::runtime_error(std::string("L2Flush cudaStreamSynchronize failed: ") +
                                 cudaGetErrorString(sync_err));
    }
    buffer_ = ptr;
    bytes_ = alloc_bytes;
}

L2Flush::~L2Flush() noexcept {
    if (buffer_ != nullptr) {
        (void)cudaFree(buffer_);
    }
}

L2Flush::L2Flush(L2Flush&& other) noexcept
    : buffer_(std::exchange(other.buffer_, nullptr)), bytes_(std::exchange(other.bytes_, 0U)),
      fill_value_(std::exchange(other.fill_value_, 0)) {}

L2Flush& L2Flush::operator=(L2Flush&& other) noexcept {
    if (this != &other) {
        if (buffer_ != nullptr) {
            (void)cudaFree(buffer_);
        }
        buffer_ = std::exchange(other.buffer_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0U);
        fill_value_ = std::exchange(other.fill_value_, 0);
    }
    return *this;
}

cudaError_t L2Flush::flush(cudaStream_t stream) noexcept {
    if (buffer_ == nullptr || bytes_ == 0U) {
        return cudaErrorInvalidValue;
    }
    fill_value_ = (fill_value_ + 1) & 0xFF;
    return cudaMemsetAsync(buffer_, fill_value_, bytes_, stream);
}

size_t L2Flush::bytes() const noexcept {
    return bytes_;
}

bool L2Flush::valid() const noexcept {
    return buffer_ != nullptr && bytes_ > 0U;
}

} // namespace warpinfer
