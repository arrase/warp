#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace warp {

// Pure-CPU last-level cache (LLC) invalidator (> 2 x cpu_llc_bytes) for DDR-bound CPU benchmarks.
class LlcFlush {
  public:
    static constexpr size_t kCacheLineBytes = 64U;
    static constexpr size_t kMinFlushBytes = 32ULL * 1024ULL * 1024ULL;

    LlcFlush() noexcept = default;
    explicit LlcFlush(uint64_t cpu_llc_bytes);

    void flush() noexcept;

    [[nodiscard]] size_t bytes() const noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] uint64_t sink() const noexcept;

  private:
    std::vector<uint8_t> buffer_;
    uint64_t sink_ = 0ULL;
    uint8_t generation_ = 1U;
};

} // namespace warp
