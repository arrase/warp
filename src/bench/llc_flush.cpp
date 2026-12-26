#include "llc_flush.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace warp {

namespace {

constexpr uint64_t kFlushMarginBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kOsPageBytes = 4096U;

} // namespace

LlcFlush::LlcFlush(uint64_t cpu_llc_bytes) {
    if (constexpr auto kMaxSize = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
        cpu_llc_bytes > (kMaxSize - kFlushMarginBytes) / 2ULL) {
        throw std::overflow_error("LlcFlush size overflow");
    }

    const uint64_t target_bytes = (cpu_llc_bytes * 2ULL) + kFlushMarginBytes;
    const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(target_bytes), kMinFlushBytes);
    buffer_.assign(alloc_bytes, static_cast<uint8_t>(0U));

    // Touch every OS page so physical backing is faulted in prior to timed measurements.
    volatile uint8_t* ptr = buffer_.data();
    for (size_t offset = 0U; offset < alloc_bytes; offset += kOsPageBytes) {
        ptr[offset] = 0U;
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
}

void LlcFlush::flush() noexcept {
    if (buffer_.empty()) {
        return;
    }

    const uint8_t gen = generation_;
    generation_ = static_cast<uint8_t>((generation_ == 0xFFU) ? 1U : (generation_ + 1U));

    volatile uint8_t* ptr = buffer_.data();
    const size_t n = buffer_.size();
    uint64_t acc = sink_;
    for (size_t offset = 0U; offset < n; offset += kCacheLineBytes) {
        ptr[offset] = gen;
        acc += static_cast<uint64_t>(ptr[offset]);
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
    sink_ = acc;
}

size_t LlcFlush::bytes() const noexcept {
    return buffer_.size();
}

bool LlcFlush::valid() const noexcept {
    return !buffer_.empty();
}

uint64_t LlcFlush::sink() const noexcept {
    return sink_;
}

} // namespace warp
