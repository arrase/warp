#pragma once

#include <cstring>
#include <mutex>

namespace warpinfer {

inline constexpr unsigned int kDefaultCudaDriverVersion = 13010U;

class CudaDriverLoader {
  public:
    [[nodiscard]] static CudaDriverLoader& instance() noexcept;

    CudaDriverLoader(const CudaDriverLoader&) = delete;
    CudaDriverLoader& operator=(const CudaDriverLoader&) = delete;
    CudaDriverLoader(CudaDriverLoader&&) = delete;
    CudaDriverLoader& operator=(CudaDriverLoader&&) = delete;

    [[nodiscard]] void* resolve(const char* symbol,
                                unsigned int cuda_version = kDefaultCudaDriverVersion) noexcept;

  private:
    CudaDriverLoader() noexcept = default;
    ~CudaDriverLoader() noexcept;

    std::mutex mu_;
    void* dl_handle_ = nullptr;
    bool dl_attempted_ = false;
};

[[nodiscard]] void*
resolve_cuda_driver_symbol(const char* symbol,
                           unsigned int cuda_version = kDefaultCudaDriverVersion) noexcept;

template <typename Fn>
[[nodiscard]] bool
resolve_cuda_driver_fn(const char* symbol, Fn& out,
                       unsigned int cuda_version = kDefaultCudaDriverVersion) noexcept {
    void* const sym = resolve_cuda_driver_symbol(symbol, cuda_version);
    if (sym == nullptr) {
        out = nullptr;
        return false;
    }
    static_assert(sizeof(out) == sizeof(sym));
    // ISO C++20/POSIX dlsym object-to-function pointer transfer without -Wpedantic UB.
    // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
    std::memcpy(static_cast<void*>(&out), static_cast<const void*>(&sym), sizeof(out));
    return true;
}

} // namespace warpinfer
