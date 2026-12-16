#pragma once

#include "warp.h"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <mutex>
#include <utility>

namespace warp::kernels {

inline constexpr size_t kMaxDynamicSmemBytes = 101376U;
inline constexpr size_t kDefaultMaxDynamicSmemBytes = 48U * 1024U;

namespace detail {

struct DynamicSmemEntry {
    const void* kernel = nullptr;
    int device = 0;
    size_t max_smem = kDefaultMaxDynamicSmemBytes;
};

struct DynamicSmemCache {
    static constexpr size_t kCapacity = 64U;
    std::array<DynamicSmemEntry, kCapacity> entries{};
    size_t count = 0U;
};

[[nodiscard]] inline warp_status_t ensure_dynamic_smem_attribute(const void* kernel,
                                                                 size_t smem_bytes) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return WARP_ERR_CUDA;
    }

    thread_local DynamicSmemCache local_cache{};
    size_t local_idx = local_cache.count;
    for (size_t i = 0U; i < local_cache.count; ++i) {
        if (local_cache.entries[i].kernel == kernel && local_cache.entries[i].device == dev) {
            if (local_cache.entries[i].max_smem >= smem_bytes) {
                return WARP_OK;
            }
            local_idx = i;
            break;
        }
    }

    size_t updated_hwm = smem_bytes;
    {
        static std::mutex mutex;
        static DynamicSmemCache global_cache{};
        const std::lock_guard<std::mutex> lock(mutex);

        size_t global_idx = global_cache.count;
        for (size_t i = 0U; i < global_cache.count; ++i) {
            if (global_cache.entries[i].kernel == kernel && global_cache.entries[i].device == dev) {
                global_idx = i;
                break;
            }
        }

        if (global_idx < global_cache.count) {
            if (smem_bytes > global_cache.entries[global_idx].max_smem) {
                const cudaError_t attr_err =
                    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem_bytes));
                if (attr_err != cudaSuccess) {
                    return (attr_err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG
                                                               : WARP_ERR_CUDA;
                }
                global_cache.entries[global_idx].max_smem = smem_bytes;
            }
            updated_hwm = global_cache.entries[global_idx].max_smem;
        } else {
            const cudaError_t attr_err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
            if (attr_err != cudaSuccess) {
                return (attr_err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
            }
            if (global_cache.count >= DynamicSmemCache::kCapacity) {
                return WARP_OK;
            }
            global_cache.entries[global_cache.count] = {
                .kernel = kernel,
                .device = dev,
                .max_smem = smem_bytes,
            };
            ++global_cache.count;
        }
    }

    if (local_idx < local_cache.count) {
        local_cache.entries[local_idx].max_smem = updated_hwm;
    } else if (local_cache.count < DynamicSmemCache::kCapacity) {
        local_cache.entries[local_cache.count] = {
            .kernel = kernel,
            .device = dev,
            .max_smem = updated_hwm,
        };
        ++local_cache.count;
    }
    return WARP_OK;
}

} // namespace detail

__device__ __forceinline__ void pdl_wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename... KArgs, typename... Args>
[[nodiscard]] inline warp_status_t launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block,
                                              size_t smem_bytes, cudaStream_t stream,
                                              Args&&... args) noexcept {
    if (kernel == nullptr || smem_bytes > kMaxDynamicSmemBytes) {
        return WARP_ERR_INVALID_ARG;
    }

    if (smem_bytes > kDefaultMaxDynamicSmemBytes) {
        if (const warp_status_t attr_st = detail::ensure_dynamic_smem_attribute(
                reinterpret_cast<const void*>(kernel), smem_bytes);
            attr_st != WARP_OK) {
            return attr_st;
        }
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    if (warp::pdl_consume_launch_flag()) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1U;
    }

    const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
    if (err != cudaSuccess) {
        return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
    }
    return WARP_OK;
}

} // namespace warp::kernels
