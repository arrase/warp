#pragma once

#include <cstdlib>
#include <mutex>
#include <pthread.h>

namespace warp {

// Non-throwing scoped lock over std::mutex's POSIX handle so noexcept methods satisfy
// clang-tidy bugprone-exception-escape without invoking std::mutex::lock()'s throw path.
class NoexceptMutexLock {
  public:
    explicit NoexceptMutexLock(std::mutex& mu) noexcept : handle_(mu.native_handle()) {
        if (::pthread_mutex_lock(handle_) != 0) {
            std::abort();
        }
    }
    ~NoexceptMutexLock() noexcept { (void)::pthread_mutex_unlock(handle_); }

    NoexceptMutexLock(const NoexceptMutexLock&) = delete;
    NoexceptMutexLock& operator=(const NoexceptMutexLock&) = delete;
    NoexceptMutexLock(NoexceptMutexLock&&) = delete;
    NoexceptMutexLock& operator=(NoexceptMutexLock&&) = delete;

  private:
    std::mutex::native_handle_type handle_;
};

} // namespace warp
