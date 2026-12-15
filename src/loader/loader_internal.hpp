#pragma once

#include "warpinfer/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>

namespace warpinfer::detail {

inline constexpr size_t kMaxVramStreamThreads = 16U;

[[nodiscard]] inline std::string cuda_error_msg(std::string_view context, cudaError_t err) {
    return std::string(context) + ": " + cudaGetErrorString(err);
}

[[nodiscard]] inline size_t default_stream_threads() noexcept {
    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0U) {
        return 4U;
    }
    return static_cast<size_t>(std::clamp(hw, 1U, 8U));
}

[[nodiscard]] inline std::byte* align_ptr_up(std::byte* raw, size_t alignment) noexcept {
    const auto base_addr = reinterpret_cast<uintptr_t>(raw);
    const auto aligned_addr = static_cast<uintptr_t>(round_up_u64(base_addr, alignment));
    return raw + static_cast<size_t>(aligned_addr - base_addr);
}

struct FailWorkersOnUnwind {
    std::atomic<bool>* failed = nullptr;

    explicit FailWorkersOnUnwind(std::atomic<bool>* flag) noexcept : failed(flag) {}
    ~FailWorkersOnUnwind() {
        if (failed != nullptr) {
            failed->store(true);
        }
    }

    FailWorkersOnUnwind(const FailWorkersOnUnwind&) = delete;
    FailWorkersOnUnwind& operator=(const FailWorkersOnUnwind&) = delete;
    FailWorkersOnUnwind(FailWorkersOnUnwind&&) = delete;
    FailWorkersOnUnwind& operator=(FailWorkersOnUnwind&&) = delete;
};

} // namespace warpinfer::detail
