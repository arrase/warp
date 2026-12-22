#pragma once

#include "warp/checked_math.hpp"
#include "warp/result.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <span>
#include <string_view>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace warp::detail {

inline constexpr uint64_t kMaxWarpTextSectionBytes = 64ULL * 1024ULL * 1024ULL;

[[nodiscard]] inline int open_proc_fd(int source_fd, int extra_flags = 0) noexcept {
    if (source_fd < 0) {
        return -1;
    }
    constexpr std::string_view kPrefix = "/proc/self/fd/";
    std::array<char, 32> proc_fd_path{};
    std::memcpy(proc_fd_path.data(), kPrefix.data(), kPrefix.size());
    const auto [ptr, ec] = std::to_chars(proc_fd_path.data() + kPrefix.size(),
                                         proc_fd_path.data() + proc_fd_path.size() - 1U, source_fd);
    if (ec != std::errc{}) {
        return -1;
    }
    *ptr = '\0';
    int fd = -1;
    do {
        fd = ::open(proc_fd_path.data(), O_RDONLY | O_CLOEXEC | extra_flags);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

class ScopedFd {
  public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }

  private:
    int fd_ = -1;
};

[[nodiscard]] inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return warp::checked_mul(a, b, out);
}

[[nodiscard]] inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return warp::checked_add(a, b, out);
}

[[nodiscard]] inline bool checked_round_up_u64(uint64_t value, uint64_t alignment,
                                               uint64_t& out) noexcept {
    if (alignment <= 1ULL) {
        out = value;
        return true;
    }
    const uint64_t rem = value % alignment;
    if (rem == 0ULL) {
        out = value;
        return true;
    }
    const uint64_t pad = alignment - rem;
    if (value > std::numeric_limits<uint64_t>::max() - pad) {
        return false;
    }
    out = value + pad;
    return true;
}

[[nodiscard]] inline bool parse_cli_size(std::string_view text, size_t& out) noexcept {
    if (text.empty()) {
        return false;
    }
    size_t val = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] inline size_t default_worker_threads(size_t max_threads = 16U) noexcept {
    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0U) {
        return std::min<size_t>(4U, max_threads);
    }
    return std::clamp<size_t>(hw, 1U, max_threads);
}

[[nodiscard]] inline bool read_exact_pread(int fd, std::byte* dst, uint64_t len, uint64_t offset,
                                           int& out_errno) noexcept {
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            out_errno = errno;
            return false;
        }
        if (r == 0) {
            out_errno = 0;
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

// Fast 4-way unrolled 64-bit zero check (portable strict-aliasing-clean memcpy).
[[nodiscard]] inline bool all_bytes_zero_u64(std::span<const std::byte> data) noexcept {
    const std::byte* ptr = data.data();
    size_t len = data.size();

    while (len >= 32U) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        uint64_t w2 = 0;
        uint64_t w3 = 0;
        std::memcpy(&w0, ptr, 8U);
        std::memcpy(&w1, ptr + 8U, 8U);
        std::memcpy(&w2, ptr + 16U, 8U);
        std::memcpy(&w3, ptr + 24U, 8U);
        if ((w0 | w1 | w2 | w3) != 0ULL) {
            return false;
        }
        ptr += 32U;
        len -= 32U;
    }
    while (len >= 8U) {
        uint64_t w = 0;
        std::memcpy(&w, ptr, 8U);
        if (w != 0ULL) {
            return false;
        }
        ptr += 8U;
        len -= 8U;
    }
    while (len > 0U) {
        if (*ptr != std::byte{0}) {
            return false;
        }
        ++ptr;
        --len;
    }
    return true;
}

[[nodiscard]] Result<std::filesystem::path>
resolve_checkpoint_file(const std::filesystem::path& checkpoint_dir, std::string_view rel_name);

} // namespace warp::detail
