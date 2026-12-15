#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace warpinfer {

class L2Flush {
  public:
    static constexpr size_t kMinFlushBytes = 2ULL * 1024ULL * 1024ULL;

    L2Flush() noexcept;
    explicit L2Flush(uint64_t l2_cache_bytes);
    ~L2Flush() noexcept;

    L2Flush(const L2Flush&) = delete;
    L2Flush& operator=(const L2Flush&) = delete;
    L2Flush(L2Flush&& other) noexcept;
    L2Flush& operator=(L2Flush&& other) noexcept;

    [[nodiscard]] cudaError_t flush(cudaStream_t stream = nullptr) noexcept;
    [[nodiscard]] size_t bytes() const noexcept;
    [[nodiscard]] bool valid() const noexcept;

  private:
    void* buffer_ = nullptr;
    size_t bytes_ = 0;
    int fill_value_ = 0;
};

} // namespace warpinfer
