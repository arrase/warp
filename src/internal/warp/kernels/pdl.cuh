#pragma once

#include "warp.h"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace warp::kernels {

inline constexpr size_t kMaxDynamicSmemBytes = 101376U;
inline constexpr size_t kDefaultMaxDynamicSmemBytes = 48U * 1024U;

namespace detail {

struct DynamicSmemEntry {
    const void* kernel = nullptr;
    int device = 0;
    size_t max_smem = 0U;
};

struct LocalDynamicSmemCache {
    static constexpr size_t kCapacity = 256U;
    std::array<DynamicSmemEntry, kCapacity> entries{};
    size_t count = 0U;
    size_t next_slot = 0U;

    [[nodiscard]] size_t find(const void* kernel, int device) const noexcept {
        for (size_t i = 0U; i < count; ++i) {
            if (entries[i].kernel == kernel && entries[i].device == device) {
                return i;
            }
        }
        return count;
    }

    void upsert(const void* kernel, int device, size_t max_smem) noexcept {
        const size_t idx = find(kernel, device);
        if (idx < count) {
            if (max_smem > entries[idx].max_smem) {
                entries[idx].max_smem = max_smem;
            }
            return;
        }
        if (count < kCapacity) {
            entries[count] = {.kernel = kernel, .device = device, .max_smem = max_smem};
            ++count;
        } else {
            entries[next_slot] = {.kernel = kernel, .device = device, .max_smem = max_smem};
            next_slot = (next_slot + 1U) % kCapacity;
        }
    }
};

struct GlobalDynamicSmemCache {
    std::vector<DynamicSmemEntry> entries;

    [[nodiscard]] size_t find(const void* kernel, int device) const noexcept {
        for (size_t i = 0U; i < entries.size(); ++i) {
            if (entries[i].kernel == kernel && entries[i].device == device) {
                return i;
            }
        }
        return entries.size();
    }

    [[nodiscard]] warp_status_t upsert(const void* kernel, int device, size_t max_smem) noexcept {
        const size_t idx = find(kernel, device);
        if (idx < entries.size()) {
            if (max_smem > entries[idx].max_smem) {
                entries[idx].max_smem = max_smem;
            }
            return WARP_OK;
        }
        try {
            entries.push_back(
                DynamicSmemEntry{.kernel = kernel, .device = device, .max_smem = max_smem});
            return WARP_OK;
        } catch (const std::bad_alloc&) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
    }
};

struct GlobalSmemCacheState {
    std::mutex mutex;
    GlobalDynamicSmemCache cache{};
};

[[nodiscard]] inline LocalDynamicSmemCache& local_smem_cache() noexcept {
    thread_local LocalDynamicSmemCache cache{};
    return cache;
}

[[nodiscard]] inline GlobalSmemCacheState& global_smem_cache() noexcept {
    static GlobalSmemCacheState state{};
    return state;
}

[[nodiscard]] inline warp_status_t cuda_err_to_status(cudaError_t err) noexcept {
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] inline bool is_dynamic_smem_prepared(const void* kernel, int dev,
                                                   size_t smem_bytes) noexcept {
    LocalDynamicSmemCache& local = local_smem_cache();
    if (const size_t idx = local.find(kernel, dev);
        idx < local.count && local.entries[idx].max_smem >= smem_bytes) {
        return true;
    }

    size_t global_hwm = 0U;
    bool found = false;
    {
        GlobalSmemCacheState& global = global_smem_cache();
        const std::lock_guard<std::mutex> lock(global.mutex);
        if (const size_t idx = global.cache.find(kernel, dev);
            idx < global.cache.entries.size() && global.cache.entries[idx].max_smem >= smem_bytes) {
            global_hwm = global.cache.entries[idx].max_smem;
            found = true;
        }
    }
    if (found) {
        local.upsert(kernel, dev, global_hwm);
    }
    return found;
}

[[nodiscard]] inline warp_status_t apply_dynamic_smem_attribute(const void* kernel,
                                                                size_t smem_bytes) noexcept {
    cudaFuncAttributes func_attr{};
    if (const cudaError_t get_err = cudaFuncGetAttributes(&func_attr, kernel);
        get_err != cudaSuccess) {
        return (get_err == cudaErrorInvalidValue || get_err == cudaErrorInvalidDeviceFunction)
                   ? WARP_ERR_INVALID_ARG
                   : WARP_ERR_CUDA;
    }
    if (func_attr.sharedSizeBytes > kMaxDynamicSmemBytes ||
        smem_bytes > (kMaxDynamicSmemBytes - func_attr.sharedSizeBytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (func_attr.maxDynamicSharedSizeBytes < 0 ||
        smem_bytes > static_cast<size_t>(func_attr.maxDynamicSharedSizeBytes)) {
        if (const cudaError_t attr_err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
            attr_err != cudaSuccess) {
            return cuda_err_to_status(attr_err);
        }
    }
    return WARP_OK;
}

[[nodiscard]] inline warp_status_t prepare_dynamic_smem_on_device(const void* kernel, int dev,
                                                                  size_t smem_bytes) noexcept {
    LocalDynamicSmemCache& local = local_smem_cache();
    if (const size_t idx = local.find(kernel, dev);
        idx < local.count && local.entries[idx].max_smem >= smem_bytes) {
        return WARP_OK;
    }

    size_t updated_hwm = smem_bytes;
    {
        GlobalSmemCacheState& global = global_smem_cache();
        const std::lock_guard<std::mutex> lock(global.mutex);

        const size_t idx = global.cache.find(kernel, dev);
        if (idx < global.cache.entries.size() && global.cache.entries[idx].max_smem >= smem_bytes) {
            updated_hwm = global.cache.entries[idx].max_smem;
        } else {
            if (const warp_status_t st = apply_dynamic_smem_attribute(kernel, smem_bytes);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = global.cache.upsert(kernel, dev, smem_bytes);
                st != WARP_OK) {
                return st;
            }
        }
    }

    local.upsert(kernel, dev, updated_hwm);
    return WARP_OK;
}

[[nodiscard]] inline warp_status_t ensure_dynamic_smem_for_launch(const void* kernel,
                                                                  size_t smem_bytes,
                                                                  cudaStream_t stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return WARP_ERR_CUDA;
    }
    if (is_dynamic_smem_prepared(kernel, dev, smem_bytes)) {
        return WARP_OK;
    }
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
        cap_err != cudaSuccess) {
        return cuda_err_to_status(cap_err);
    }
    if (capture_status != cudaStreamCaptureStatusNone) {
        return WARP_ERR_INVALID_ARG;
    }
    return prepare_dynamic_smem_on_device(kernel, dev, smem_bytes);
}

} // namespace detail

[[nodiscard]] inline warp_status_t prepare_dynamic_smem(const void* kernel,
                                                        size_t smem_bytes) noexcept {
    if (kernel == nullptr || smem_bytes > kMaxDynamicSmemBytes) {
        return WARP_ERR_INVALID_ARG;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return WARP_ERR_CUDA;
    }
    return detail::prepare_dynamic_smem_on_device(kernel, dev, smem_bytes);
}

template <typename... KArgs>
[[nodiscard]] inline warp_status_t prepare_dynamic_smem(void (*kernel)(KArgs...),
                                                        size_t smem_bytes) noexcept {
    return prepare_dynamic_smem(reinterpret_cast<const void*>(kernel), smem_bytes);
}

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
        if (const warp_status_t attr_st = detail::ensure_dynamic_smem_for_launch(
                reinterpret_cast<const void*>(kernel), smem_bytes, stream);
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
        return detail::cuda_err_to_status(err);
    }
    return WARP_OK;
}

} // namespace warp::kernels
