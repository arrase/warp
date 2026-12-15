#include "warpinfer/cuda_driver_loader.hpp"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pthread.h>

#include <cstdlib>
#include <cstring>

namespace warpinfer {
namespace {

constexpr const char* kLibCudaSoname = "libcuda.so.1";
constexpr const char* kGetProcAddressV2Symbol = "cuGetProcAddress_v2";
constexpr int kCudaSuccess = 0;
constexpr int kProcAddressSuccess = 0;

using GetProcAddressV2Fn = int (*)(const char*, void**, int, unsigned long long, int*);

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

} // namespace

CudaDriverLoader& CudaDriverLoader::instance() noexcept {
    static auto* const loader = new CudaDriverLoader();
    return *loader;
}

CudaDriverLoader::~CudaDriverLoader() noexcept = default;

void* CudaDriverLoader::resolve(const char* symbol, unsigned int cuda_version) noexcept {
    if (symbol == nullptr || symbol[0] == '\0') {
        return nullptr;
    }

    void* fn_ptr = nullptr;
    cudaDriverEntryPointQueryResult query_status = cudaDriverEntryPointSymbolNotFound;
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        symbol, &fn_ptr, cuda_version, static_cast<unsigned long long>(cudaEnableDefault),
        &query_status);
    if (err == cudaSuccess && query_status == cudaDriverEntryPointSuccess && fn_ptr != nullptr) {
        return fn_ptr;
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }

    GetProcAddressV2Fn get_proc_address_v2 = nullptr;
    {
        const NoexceptMutexLock lock(mu_);
        static GetProcAddressV2Fn cached_get_proc_address_v2 = nullptr;
        if (!dl_attempted_) {
            dl_attempted_ = true;
            dl_handle_ = ::dlopen(kLibCudaSoname, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
            if (dl_handle_ != nullptr) {
                void* const sym = ::dlsym(dl_handle_, kGetProcAddressV2Symbol);
                if (sym != nullptr) {
                    static_assert(sizeof(cached_get_proc_address_v2) == sizeof(sym));
                    // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
                    std::memcpy(static_cast<void*>(&cached_get_proc_address_v2),
                                static_cast<const void*>(&sym), sizeof(cached_get_proc_address_v2));
                }
            }
        }
        get_proc_address_v2 = cached_get_proc_address_v2;
    }
    if (get_proc_address_v2 == nullptr) {
        return nullptr;
    }

    fn_ptr = nullptr;
    int proc_status = -1;
    const int status =
        get_proc_address_v2(symbol, &fn_ptr, static_cast<int>(cuda_version), 0ULL, &proc_status);
    if (status == kCudaSuccess && proc_status == kProcAddressSuccess && fn_ptr != nullptr) {
        return fn_ptr;
    }
    return nullptr;
}

void* resolve_cuda_driver_symbol(const char* symbol, unsigned int cuda_version) noexcept {
    return CudaDriverLoader::instance().resolve(symbol, cuda_version);
}

} // namespace warpinfer
