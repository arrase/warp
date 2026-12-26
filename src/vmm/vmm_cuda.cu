#include "warp/vmm.hpp"

#include "warp/cuda_driver_loader.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm_moe_arena.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace warp {
namespace {

constexpr unsigned int kVmmCudaDriverVersion = 10020U;

static_assert(sizeof(CUdeviceptr) == sizeof(VmmDevicePtr));
static_assert(sizeof(CUmemGenericAllocationHandle) == sizeof(VmmPhysHandle));
static_assert(static_cast<uint32_t>(CU_MEM_ACCESS_FLAGS_PROT_NONE) ==
              static_cast<uint32_t>(VmmAccessProt::None));
static_assert(static_cast<uint32_t>(CU_MEM_ACCESS_FLAGS_PROT_READ) ==
              static_cast<uint32_t>(VmmAccessProt::Read));
static_assert(static_cast<uint32_t>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE) ==
              static_cast<uint32_t>(VmmAccessProt::ReadWrite));

struct VmmDriverTable {
    decltype(&::cuDeviceGet) device_get = nullptr;
    decltype(&::cuDeviceGetAttribute) device_get_attribute = nullptr;
    decltype(&::cuMemGetAllocationGranularity) mem_get_allocation_granularity = nullptr;
    decltype(&::cuMemCreate) mem_create = nullptr;
    decltype(&::cuMemRelease) mem_release = nullptr;
    decltype(&::cuMemAddressReserve) mem_address_reserve = nullptr;
    decltype(&::cuMemAddressFree) mem_address_free = nullptr;
    decltype(&::cuMemMap) mem_map = nullptr;
    decltype(&::cuMemUnmap) mem_unmap = nullptr;
    decltype(&::cuMemSetAccess) mem_set_access = nullptr;
    decltype(&::cuMemGetAccess) mem_get_access = nullptr;
    decltype(&::cuGetErrorName) get_error_name = nullptr;
    bool all_resolved = false;

    VmmDriverTable() noexcept {
        bool ok = true;
        auto load = [&ok](const char* name, auto& fn) noexcept {
            if (!resolve_cuda_driver_fn(name, fn, kVmmCudaDriverVersion)) {
                ok = false;
            }
        };
        load("cuDeviceGet", device_get);
        load("cuDeviceGetAttribute", device_get_attribute);
        load("cuMemGetAllocationGranularity", mem_get_allocation_granularity);
        load("cuMemCreate", mem_create);
        load("cuMemRelease", mem_release);
        load("cuMemAddressReserve", mem_address_reserve);
        load("cuMemAddressFree", mem_address_free);
        load("cuMemMap", mem_map);
        load("cuMemUnmap", mem_unmap);
        load("cuMemSetAccess", mem_set_access);
        load("cuMemGetAccess", mem_get_access);
        load("cuGetErrorName", get_error_name);
        all_resolved = ok;
    }
};

[[nodiscard]] VmmDriverTable& cached_vmm_driver_table() noexcept {
    static VmmDriverTable table;
    return table;
}

[[nodiscard]] std::string format_missing_symbols(const VmmDriverTable& table) {
    struct SymbolStatus {
        const char* name;
        bool present;
    };
    const std::array<SymbolStatus, 12U> symbols{{
        {"cuDeviceGet", table.device_get != nullptr},
        {"cuDeviceGetAttribute", table.device_get_attribute != nullptr},
        {"cuMemGetAllocationGranularity", table.mem_get_allocation_granularity != nullptr},
        {"cuMemCreate", table.mem_create != nullptr},
        {"cuMemRelease", table.mem_release != nullptr},
        {"cuMemAddressReserve", table.mem_address_reserve != nullptr},
        {"cuMemAddressFree", table.mem_address_free != nullptr},
        {"cuMemMap", table.mem_map != nullptr},
        {"cuMemUnmap", table.mem_unmap != nullptr},
        {"cuMemSetAccess", table.mem_set_access != nullptr},
        {"cuMemGetAccess", table.mem_get_access != nullptr},
        {"cuGetErrorName", table.get_error_name != nullptr},
    }};
    std::string missing;
    for (const SymbolStatus& sym : symbols) {
        if (!sym.present) {
            if (!missing.empty()) {
                missing += ", ";
            }
            missing += sym.name;
        }
    }
    return missing;
}

[[nodiscard]] warp_status_t map_cu_result(CUresult res) noexcept {
    switch (res) {
    case CUDA_SUCCESS:
        return WARP_OK;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return WARP_ERR_OUT_OF_MEMORY;
    case CUDA_ERROR_INVALID_VALUE:
        return WARP_ERR_INVALID_ARG;
    case CUDA_ERROR_NOT_SUPPORTED:
        return WARP_ERR_UNSUPPORTED_GPU;
    default:
        return WARP_ERR_CUDA;
    }
}

[[nodiscard]] warp_status_t map_cuda_error(cudaError_t err) noexcept {
    switch (err) {
    case cudaSuccess:
        return WARP_OK;
    case cudaErrorMemoryAllocation:
        return WARP_ERR_OUT_OF_MEMORY;
    case cudaErrorInvalidValue:
        return WARP_ERR_INVALID_ARG;
    default:
        return WARP_ERR_CUDA;
    }
}

[[nodiscard]] std::string cu_error_name(const VmmDriverTable& table, CUresult res) {
    const char* name = nullptr;
    if (table.get_error_name(res, &name) == CUDA_SUCCESS && name != nullptr) {
        return name;
    }
    return "CUresult(" + std::to_string(static_cast<int>(res)) + ")";
}

[[nodiscard]] CUmemAllocationProp make_device_alloc_prop(int device) noexcept {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

[[nodiscard]] warp_status_t ensure_primary_context(int device_index, std::string& out_error) {
    if (device_index < 0) {
        out_error = "device_index must be >= 0";
        return WARP_ERR_INVALID_ARG;
    }

    int dev_count = 0;
    if (const cudaError_t err = cudaGetDeviceCount(&dev_count); err != cudaSuccess) {
        out_error = std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err);
        return WARP_ERR_CUDA;
    }
    if (device_index >= dev_count) {
        out_error = "device_index " + std::to_string(device_index) +
                    " out of range (device_count=" + std::to_string(dev_count) + ")";
        return WARP_ERR_INVALID_ARG;
    }

    if (const cudaError_t err = cudaSetDevice(device_index); err != cudaSuccess) {
        out_error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
        return map_cuda_error(err);
    }
    if (const cudaError_t err = cudaFree(nullptr); err != cudaSuccess) {
        out_error = std::string("cudaFree(nullptr) primary-context init failed: ") +
                    cudaGetErrorString(err);
        return map_cuda_error(err);
    }
    return WARP_OK;
}

warp_status_t cuda_query_vmm_support(VmmDriverContext* ctx, int device,
                                     bool* out_supported) noexcept {
    if (ctx == nullptr || out_supported == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    CUdevice cu_dev = 0;
    if (const CUresult res = table->device_get(&cu_dev, device); res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    int supported = 0;
    if (const CUresult res = table->device_get_attribute(
            &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev);
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_supported = (supported == 1);
    return WARP_OK;
}

warp_status_t cuda_get_allocation_granularity(VmmDriverContext* ctx, int device,
                                              size_t* out_granularity) noexcept {
    if (ctx == nullptr || out_granularity == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    const CUmemAllocationProp prop = make_device_alloc_prop(device);
    return map_cu_result(table->mem_get_allocation_granularity(out_granularity, &prop,
                                                               CU_MEM_ALLOC_GRANULARITY_MINIMUM));
}

warp_status_t cuda_mem_get_info(VmmDriverContext* /*ctx*/, int device, uint64_t* out_free_bytes,
                                uint64_t* out_total_bytes) noexcept {
    if (out_free_bytes == nullptr || out_total_bytes == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    int current_device = -1;
    if (const cudaError_t err = cudaGetDevice(&current_device); err != cudaSuccess) {
        return map_cuda_error(err);
    }
    const bool switched = (current_device != device);
    if (switched) {
        if (const cudaError_t err = cudaSetDevice(device); err != cudaSuccess) {
            return map_cuda_error(err);
        }
    }
    size_t free_sz = 0U;
    size_t total_sz = 0U;
    const cudaError_t info_err = cudaMemGetInfo(&free_sz, &total_sz);
    if (switched) {
        (void)cudaSetDevice(current_device);
    }
    if (info_err != cudaSuccess) {
        return map_cuda_error(info_err);
    }
    *out_free_bytes = static_cast<uint64_t>(free_sz);
    *out_total_bytes = static_cast<uint64_t>(total_sz);
    return WARP_OK;
}

warp_status_t cuda_mem_create(VmmDriverContext* ctx, int device, size_t bytes,
                              VmmPhysHandle* out_handle) noexcept {
    if (ctx == nullptr || out_handle == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    const CUmemAllocationProp prop = make_device_alloc_prop(device);
    CUmemGenericAllocationHandle handle = 0ULL;
    if (const CUresult res = table->mem_create(&handle, bytes, &prop, 0ULL); res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_handle = static_cast<VmmPhysHandle>(handle);
    return WARP_OK;
}

warp_status_t cuda_mem_release(VmmDriverContext* ctx, VmmPhysHandle handle) noexcept {
    if (ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    return map_cu_result(table->mem_release(static_cast<CUmemGenericAllocationHandle>(handle)));
}

warp_status_t cuda_mem_address_reserve(VmmDriverContext* ctx, size_t bytes, size_t alignment,
                                       VmmDevicePtr* out_va) noexcept {
    if (ctx == nullptr || out_va == nullptr || alignment == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    CUdeviceptr ptr = 0ULL;
    if (const CUresult res = table->mem_address_reserve(&ptr, bytes, alignment, 0ULL, 0ULL);
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_va = static_cast<VmmDevicePtr>(ptr);
    return WARP_OK;
}

warp_status_t cuda_mem_address_free(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes) noexcept {
    if (ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    return map_cu_result(table->mem_address_free(static_cast<CUdeviceptr>(va), bytes));
}

warp_status_t cuda_mem_map(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes, size_t offset,
                           VmmPhysHandle handle) noexcept {
    if (ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    return map_cu_result(table->mem_map(static_cast<CUdeviceptr>(va), bytes, offset,
                                        static_cast<CUmemGenericAllocationHandle>(handle), 0ULL));
}

warp_status_t cuda_mem_unmap(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes) noexcept {
    if (ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    return map_cu_result(table->mem_unmap(static_cast<CUdeviceptr>(va), bytes));
}

warp_status_t cuda_mem_set_access(VmmDriverContext* ctx, int device, VmmDevicePtr va, size_t bytes,
                                  VmmAccessProt prot) noexcept {
    if (ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = static_cast<CUmemAccess_flags>(prot);
    return map_cu_result(table->mem_set_access(static_cast<CUdeviceptr>(va), bytes, &desc, 1U));
}

warp_status_t cuda_mem_get_access(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                  VmmAccessProt* out_prot) noexcept {
    if (ctx == nullptr || out_prot == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const VmmDriverTable*>(ctx);
    const CUmemLocation loc{CU_MEM_LOCATION_TYPE_DEVICE, device};
    unsigned long long flags = 0ULL;
    if (const CUresult res = table->mem_get_access(&flags, &loc, static_cast<CUdeviceptr>(va));
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    switch (flags) {
    case static_cast<unsigned long long>(CU_MEM_ACCESS_FLAGS_PROT_NONE):
        *out_prot = VmmAccessProt::None;
        return WARP_OK;
    case static_cast<unsigned long long>(CU_MEM_ACCESS_FLAGS_PROT_READ):
        *out_prot = VmmAccessProt::Read;
        return WARP_OK;
    case static_cast<unsigned long long>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE):
        *out_prot = VmmAccessProt::ReadWrite;
        return WARP_OK;
    default:
        return WARP_ERR_CUDA;
    }
}

warp_status_t cuda_mem_memset_async(VmmDriverContext* /*ctx*/, VmmDevicePtr va, int value,
                                    size_t bytes, VmmStreamHandle stream) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* const dst = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    return map_cuda_error(
        cudaMemsetAsync(dst, value, bytes, reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_mem_memcpy_h2d_async(VmmDriverContext* /*ctx*/, VmmDevicePtr dst_va,
                                        const std::byte* src_host, size_t bytes,
                                        VmmStreamHandle stream) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* const dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va));
    return map_cuda_error(cudaMemcpyAsync(dst, static_cast<const void*>(src_host), bytes,
                                          cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_stream_synchronize(VmmDriverContext* /*ctx*/, VmmStreamHandle stream) noexcept {
    return map_cuda_error(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_moe_copy_h2d_async(MoeTransferContext* /*ctx*/, VmmDevicePtr dst_va,
                                      const std::byte* src_host, size_t bytes,
                                      VmmStreamHandle stream) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* const dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va));
    return map_cuda_error(cudaMemcpyAsync(dst, static_cast<const void*>(src_host), bytes,
                                          cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_moe_copy_d2d_async(MoeTransferContext* /*ctx*/, VmmDevicePtr dst_va,
                                      VmmDevicePtr src_va, size_t bytes,
                                      VmmStreamHandle stream) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_va == 0ULL || src_va == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* const dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va));
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    const void* const src = reinterpret_cast<const void*>(static_cast<uintptr_t>(src_va));
    return map_cuda_error(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                                          reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_moe_upload_slot_table_async(MoeTransferContext* /*ctx*/,
                                               VmmDevicePtr d_slot_table,
                                               const int32_t* host_slot_table, size_t count,
                                               VmmStreamHandle stream) noexcept {
    if (count == 0U) {
        return WARP_OK;
    }
    if (d_slot_table == 0ULL || host_slot_table == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* const dst = reinterpret_cast<void*>(static_cast<uintptr_t>(d_slot_table));
    return map_cuda_error(cudaMemcpyAsync(dst, static_cast<const void*>(host_slot_table),
                                          count * sizeof(int32_t), cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(stream)));
}

warp_status_t cuda_moe_record_event(MoeTransferContext* /*ctx*/, VmmStreamHandle stream,
                                    MoeEventHandle* out_event) noexcept {
    if (out_event == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    *out_event = nullptr;
    cudaEvent_t ev = nullptr;
    if (const cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        err != cudaSuccess) {
        return map_cuda_error(err);
    }
    if (const cudaError_t err = cudaEventRecord(ev, reinterpret_cast<cudaStream_t>(stream));
        err != cudaSuccess) {
        (void)cudaEventDestroy(ev);
        return map_cuda_error(err);
    }
    *out_event = reinterpret_cast<MoeEventHandle>(ev);
    return WARP_OK;
}

warp_status_t cuda_moe_query_event(MoeTransferContext* /*ctx*/, MoeEventHandle event,
                                   bool* out_done) noexcept {
    if (event == nullptr || out_done == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) {
        *out_done = true;
        return WARP_OK;
    }
    if (err == cudaErrorNotReady) {
        *out_done = false;
        return WARP_OK;
    }
    *out_done = false;
    return map_cuda_error(err);
}

warp_status_t cuda_moe_destroy_event(MoeTransferContext* /*ctx*/, MoeEventHandle event) noexcept {
    if (event == nullptr) {
        return WARP_OK;
    }
    return map_cuda_error(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event)));
}

} // namespace

VmmOutcome<VmmCudaDeviceInfo> query_cuda_vmm_device_info(int device_index) {
    std::string init_error;
    if (const warp_status_t st = ensure_primary_context(device_index, init_error); st != WARP_OK) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(st, std::move(init_error));
    }

    const VmmDriverTable& table = cached_vmm_driver_table();
    if (!table.all_resolved) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(
            WARP_ERR_UNSUPPORTED_GPU,
            "failed to resolve required CUDA VMM driver symbol(s) (v10020): " +
                format_missing_symbols(table));
    }

    CUdevice cu_dev = 0;
    if (const CUresult res = table.device_get(&cu_dev, device_index); res != CUDA_SUCCESS) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(
            map_cu_result(res), "cuDeviceGet failed for device " + std::to_string(device_index) +
                                    ": " + cu_error_name(table, res));
    }

    int supported = 0;
    if (const CUresult res = table.device_get_attribute(
            &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev);
        res != CUDA_SUCCESS) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(
            map_cu_result(res),
            "cuDeviceGetAttribute(VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) failed: " +
                cu_error_name(table, res));
    }
    if (supported != 1) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "CUDA device " + std::to_string(device_index) +
                                          " does not support Virtual Memory Management");
    }

    const CUmemAllocationProp prop = make_device_alloc_prop(device_index);
    size_t min_granularity = 0U;
    if (const CUresult res = table.mem_get_allocation_granularity(&min_granularity, &prop,
                                                                  CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        res != CUDA_SUCCESS) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(map_cu_result(res),
                                                      "cuMemGetAllocationGranularity failed: " +
                                                          cu_error_name(table, res));
    }
    if (!is_valid_vmm_granularity(min_granularity)) {
        return VmmOutcome<VmmCudaDeviceInfo>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "CUDA device " + std::to_string(device_index) +
                                          " reported unsupported VMM minimum granularity: " +
                                          std::to_string(min_granularity) + " bytes");
    }

    return VmmOutcome<VmmCudaDeviceInfo>::success(VmmCudaDeviceInfo{
        .device_index = device_index,
        .min_granularity_bytes = min_granularity,
        .vmm_supported = true,
    });
}

VmmOutcome<VmmDriverOps> make_cuda_vmm_driver_ops(int device_index) {
    VmmOutcome<VmmCudaDeviceInfo> info = query_cuda_vmm_device_info(device_index);
    if (!info.ok()) {
        return VmmOutcome<VmmDriverOps>::failure(info.status, std::move(info.error));
    }

    VmmDriverOps ops{};
    ops.ctx = reinterpret_cast<VmmDriverContext*>(&cached_vmm_driver_table());
    ops.device_index = device_index;
    ops.query_vmm_support = &cuda_query_vmm_support;
    ops.get_allocation_granularity = &cuda_get_allocation_granularity;
    ops.mem_get_info = &cuda_mem_get_info;
    ops.mem_create = &cuda_mem_create;
    ops.mem_release = &cuda_mem_release;
    ops.mem_address_reserve = &cuda_mem_address_reserve;
    ops.mem_address_free = &cuda_mem_address_free;
    ops.mem_map = &cuda_mem_map;
    ops.mem_unmap = &cuda_mem_unmap;
    ops.mem_set_access = &cuda_mem_set_access;
    ops.mem_get_access = &cuda_mem_get_access;
    ops.mem_memset_async = &cuda_mem_memset_async;
    ops.mem_memcpy_h2d_async = &cuda_mem_memcpy_h2d_async;
    ops.stream_synchronize = &cuda_stream_synchronize;
    return VmmOutcome<VmmDriverOps>::success(ops);
}

PhysicalPageReservoirConfig make_cuda_reservoir_config(const TierBudget& budget,
                                                       uint64_t desktop_reserve_bytes,
                                                       VmmStreamHandle init_stream) {
    const PinnedHostMemory& pinned = PinnedHostMemory::global();
    return make_reservoir_config(
        budget, desktop_reserve_bytes,
        [&pinned]() noexcept { return pinned.active_mmu_vram_overhead_bytes(); }, init_stream);
}

MoeTransferOps make_cuda_moe_transfer_ops() noexcept {
    MoeTransferOps ops{};
    ops.copy_h2d_async = &cuda_moe_copy_h2d_async;
    ops.copy_d2d_async = &cuda_moe_copy_d2d_async;
    ops.upload_slot_table_async = &cuda_moe_upload_slot_table_async;
    ops.record_event = &cuda_moe_record_event;
    ops.query_event = &cuda_moe_query_event;
    ops.destroy_event = &cuda_moe_destroy_event;
    return ops;
}

} // namespace warp
