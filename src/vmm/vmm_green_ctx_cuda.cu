#include "warp/vmm_green_ctx.hpp"

#include "warp/cuda_driver_loader.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

namespace warp {
namespace {

constexpr unsigned int kGreenCtxCudaDriverVersion = 13010U;
constexpr uint32_t kMaxGreenCtxBatch = 8U;

static_assert(std::is_trivially_copyable_v<GreenCtxSmResource>);
static_assert(std::is_trivially_copyable_v<GreenCtxWorkqueueConfigResource>);
static_assert(std::is_trivially_copyable_v<GreenCtxSmGroupParams>);
static_assert(std::is_trivially_copyable_v<GreenCtxDevResource>);

static_assert(sizeof(CUdevSmResource) == sizeof(GreenCtxSmResource));
static_assert(alignof(CUdevSmResource) == alignof(GreenCtxSmResource));
static_assert(offsetof(CUdevSmResource, smCount) == offsetof(GreenCtxSmResource, sm_count));
static_assert(offsetof(CUdevSmResource, minSmPartitionSize) ==
              offsetof(GreenCtxSmResource, min_sm_partition_size));
static_assert(offsetof(CUdevSmResource, smCoscheduledAlignment) ==
              offsetof(GreenCtxSmResource, sm_coscheduled_alignment));
static_assert(offsetof(CUdevSmResource, flags) == offsetof(GreenCtxSmResource, flags));

static_assert(sizeof(CUdevWorkqueueConfigResource) == sizeof(GreenCtxWorkqueueConfigResource));
static_assert(alignof(CUdevWorkqueueConfigResource) == alignof(GreenCtxWorkqueueConfigResource));
static_assert(offsetof(CUdevWorkqueueConfigResource, device) ==
              offsetof(GreenCtxWorkqueueConfigResource, device));
static_assert(offsetof(CUdevWorkqueueConfigResource, wqConcurrencyLimit) ==
              offsetof(GreenCtxWorkqueueConfigResource, wq_concurrency_limit));
static_assert(offsetof(CUdevWorkqueueConfigResource, sharingScope) ==
              offsetof(GreenCtxWorkqueueConfigResource, sharing_scope));

static_assert(sizeof(CU_DEV_SM_RESOURCE_GROUP_PARAMS) == sizeof(GreenCtxSmGroupParams));
static_assert(alignof(CU_DEV_SM_RESOURCE_GROUP_PARAMS) == alignof(GreenCtxSmGroupParams));
static_assert(offsetof(CU_DEV_SM_RESOURCE_GROUP_PARAMS, smCount) ==
              offsetof(GreenCtxSmGroupParams, sm_count));
static_assert(offsetof(CU_DEV_SM_RESOURCE_GROUP_PARAMS, coscheduledSmCount) ==
              offsetof(GreenCtxSmGroupParams, coscheduled_sm_count));
static_assert(offsetof(CU_DEV_SM_RESOURCE_GROUP_PARAMS, preferredCoscheduledSmCount) ==
              offsetof(GreenCtxSmGroupParams, preferred_coscheduled_sm_count));
static_assert(offsetof(CU_DEV_SM_RESOURCE_GROUP_PARAMS, flags) ==
              offsetof(GreenCtxSmGroupParams, flags));
static_assert(offsetof(CU_DEV_SM_RESOURCE_GROUP_PARAMS, reserved) ==
              offsetof(GreenCtxSmGroupParams, reserved));

static_assert(sizeof(CUdevResource) == sizeof(GreenCtxDevResource));
static_assert(alignof(CUdevResource) == alignof(GreenCtxDevResource));
static_assert(offsetof(CUdevResource, type) == offsetof(GreenCtxDevResource, type));
static_assert(offsetof(CUdevResource, _internal_padding) ==
              offsetof(GreenCtxDevResource, opaque_padding));
static_assert(offsetof(CUdevResource, sm) == offsetof(GreenCtxDevResource, payload));
static_assert(offsetof(CUdevResource, nextResource) ==
              offsetof(GreenCtxDevResource, next_resource));

static_assert(sizeof(CUgreenCtx) == sizeof(GreenCtxHandle));
static_assert(sizeof(CUdevResourceDesc) == sizeof(GreenCtxResourceDesc));
static_assert(sizeof(CUstream) == sizeof(VmmStreamHandle));
static_assert(std::is_same_v<CUstream, cudaStream_t>);

static_assert(static_cast<uint32_t>(CU_DEV_RESOURCE_TYPE_INVALID) ==
              static_cast<uint32_t>(GreenCtxResourceType::Invalid));
static_assert(static_cast<uint32_t>(CU_DEV_RESOURCE_TYPE_SM) ==
              static_cast<uint32_t>(GreenCtxResourceType::Sm));
static_assert(static_cast<uint32_t>(CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG) ==
              static_cast<uint32_t>(GreenCtxResourceType::WorkqueueConfig));
static_assert(static_cast<uint32_t>(CU_DEV_RESOURCE_TYPE_WORKQUEUE) ==
              static_cast<uint32_t>(GreenCtxResourceType::Workqueue));
static_assert(static_cast<uint32_t>(CU_WORKQUEUE_SCOPE_DEVICE_CTX) ==
              static_cast<uint32_t>(GreenCtxWorkqueueScope::DeviceCtx));
static_assert(static_cast<uint32_t>(CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED) ==
              static_cast<uint32_t>(GreenCtxWorkqueueScope::GreenCtxBalanced));
static_assert(static_cast<uint32_t>(CU_GREEN_CTX_DEFAULT_STREAM) == kGreenCtxFlagDefaultStream);
static_assert(static_cast<uint32_t>(CU_STREAM_NON_BLOCKING) == kGreenCtxStreamNonBlocking);
static_assert(static_cast<uint32_t>(CU_DEV_SM_RESOURCE_GROUP_DEFAULT) == kGreenCtxSmGroupDefault);
static_assert(static_cast<uint32_t>(CU_DEV_SM_RESOURCE_GROUP_BACKFILL) == kGreenCtxSmGroupBackfill);

struct GreenCtxDriverTable {
    decltype(&::cuDeviceGet) device_get = nullptr;
    decltype(&::cuCtxGetCurrent) ctx_get_current = nullptr;
    decltype(&::cuDeviceGetDevResource) device_get_dev_resource = nullptr;
    decltype(&::cuCtxGetDevResource) ctx_get_dev_resource = nullptr;
    decltype(&::cuDevSmResourceSplit) dev_sm_resource_split = nullptr;
    decltype(&::cuDevResourceGenerateDesc) dev_resource_generate_desc = nullptr;
    decltype(&::cuGreenCtxCreate) green_ctx_create = nullptr;
    decltype(&::cuGreenCtxDestroy) green_ctx_destroy = nullptr;
    decltype(&::cuGreenCtxStreamCreate) green_ctx_stream_create = nullptr;
    decltype(&::cuStreamDestroy) stream_destroy = nullptr;
    bool all_resolved = false;

    GreenCtxDriverTable() noexcept {
        bool ok = true;
        auto load = [&ok](const char* name, auto& fn) noexcept {
            if (!resolve_cuda_driver_fn(name, fn, kGreenCtxCudaDriverVersion)) {
                ok = false;
            }
        };
        load("cuDeviceGet", device_get);
        load("cuCtxGetCurrent", ctx_get_current);
        load("cuDeviceGetDevResource", device_get_dev_resource);
        load("cuCtxGetDevResource", ctx_get_dev_resource);
        load("cuDevSmResourceSplit", dev_sm_resource_split);
        load("cuDevResourceGenerateDesc", dev_resource_generate_desc);
        load("cuGreenCtxCreate", green_ctx_create);
        load("cuGreenCtxDestroy", green_ctx_destroy);
        load("cuGreenCtxStreamCreate", green_ctx_stream_create);
        // Unversioned base name + version 13010 resolves cuStreamDestroy_v2 via
        // cudaGetDriverEntryPointByVersion / cuGetProcAddress_v2.
        load("cuStreamDestroy", stream_destroy);
        all_resolved = ok;
    }
};

[[nodiscard]] GreenCtxDriverTable& cached_green_ctx_driver_table() noexcept {
    static GreenCtxDriverTable table;
    return table;
}

[[nodiscard]] std::string format_missing_symbols(const GreenCtxDriverTable& table) {
    struct SymbolStatus {
        const char* name;
        bool present;
    };
    const std::array<SymbolStatus, 10U> symbols{{
        {"cuDeviceGet", table.device_get != nullptr},
        {"cuCtxGetCurrent", table.ctx_get_current != nullptr},
        {"cuDeviceGetDevResource", table.device_get_dev_resource != nullptr},
        {"cuCtxGetDevResource", table.ctx_get_dev_resource != nullptr},
        {"cuDevSmResourceSplit", table.dev_sm_resource_split != nullptr},
        {"cuDevResourceGenerateDesc", table.dev_resource_generate_desc != nullptr},
        {"cuGreenCtxCreate", table.green_ctx_create != nullptr},
        {"cuGreenCtxDestroy", table.green_ctx_destroy != nullptr},
        {"cuGreenCtxStreamCreate", table.green_ctx_stream_create != nullptr},
        {"cuStreamDestroy", table.stream_destroy != nullptr},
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
    case CUDA_ERROR_INVALID_DEVICE:
    case CUDA_ERROR_INVALID_RESOURCE_TYPE:
    case CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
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
    case cudaErrorInvalidDevice:
        return WARP_ERR_INVALID_ARG;
    default:
        return WARP_ERR_CUDA;
    }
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

warp_status_t cuda_device_get_dev_resource(GreenCtxDriverContext* ctx, int device,
                                           GreenCtxDevResource* out_resource,
                                           GreenCtxResourceType type) noexcept {
    if (ctx == nullptr || out_resource == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);
    CUdevice cu_dev = 0;
    if (const CUresult res = table->device_get(&cu_dev, device); res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    CUdevResource cu_res{};
    if (const CUresult res =
            table->device_get_dev_resource(cu_dev, &cu_res, static_cast<CUdevResourceType>(type));
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_resource = std::bit_cast<GreenCtxDevResource>(cu_res);
    return WARP_OK;
}

warp_status_t cuda_ctx_get_dev_resource(GreenCtxDriverContext* ctx, int device,
                                        GreenCtxDevResource* out_resource,
                                        GreenCtxResourceType type) noexcept {
    if (ctx == nullptr || out_resource == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);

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

    CUcontext cu_ctx = nullptr;
    CUresult cu_res = table->ctx_get_current(&cu_ctx);
    if (cu_res == CUDA_SUCCESS && cu_ctx == nullptr) {
        if (const cudaError_t err = cudaFree(nullptr); err != cudaSuccess) {
            if (switched) {
                (void)cudaSetDevice(current_device);
            }
            return map_cuda_error(err);
        }
        cu_res = table->ctx_get_current(&cu_ctx);
    }

    CUdevResource dev_res{};
    if (cu_res == CUDA_SUCCESS) {
        cu_res = (cu_ctx != nullptr) ? table->ctx_get_dev_resource(
                                           cu_ctx, &dev_res, static_cast<CUdevResourceType>(type))
                                     : CUDA_ERROR_INVALID_CONTEXT;
    }
    if (switched) {
        (void)cudaSetDevice(current_device);
    }
    if (cu_res != CUDA_SUCCESS) {
        return map_cu_result(cu_res);
    }
    *out_resource = std::bit_cast<GreenCtxDevResource>(dev_res);
    return WARP_OK;
}

warp_status_t cuda_dev_sm_resource_split(GreenCtxDriverContext* ctx,
                                         GreenCtxDevResource* out_results, uint32_t nb_groups,
                                         const GreenCtxDevResource* input,
                                         GreenCtxDevResource* out_remainder, uint32_t flags,
                                         GreenCtxSmGroupParams* group_params) noexcept {
    if (ctx == nullptr || input == nullptr || group_params == nullptr || nb_groups == 0U ||
        nb_groups > kMaxGreenCtxBatch) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);

    const CUdevResource cu_input = std::bit_cast<CUdevResource>(*input);

    std::array<CUdevResource, kMaxGreenCtxBatch> cu_results{};
    CUdevResource cu_remainder{};
    std::array<CU_DEV_SM_RESOURCE_GROUP_PARAMS, kMaxGreenCtxBatch> cu_params{};
    for (uint32_t i = 0U; i < nb_groups; ++i) {
        cu_params[i] = std::bit_cast<CU_DEV_SM_RESOURCE_GROUP_PARAMS>(group_params[i]);
    }

    const CUresult res = table->dev_sm_resource_split(
        (out_results != nullptr) ? cu_results.data() : nullptr, nb_groups, &cu_input,
        (out_remainder != nullptr) ? &cu_remainder : nullptr, flags, cu_params.data());
    if (res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }

    for (uint32_t i = 0U; i < nb_groups; ++i) {
        group_params[i] = std::bit_cast<GreenCtxSmGroupParams>(cu_params[i]);
        if (out_results != nullptr) {
            out_results[i] = std::bit_cast<GreenCtxDevResource>(cu_results[i]);
        }
    }
    if (out_remainder != nullptr) {
        *out_remainder = std::bit_cast<GreenCtxDevResource>(cu_remainder);
    }
    return WARP_OK;
}

warp_status_t cuda_dev_resource_generate_desc(GreenCtxDriverContext* ctx,
                                              GreenCtxResourceDesc* out_desc,
                                              GreenCtxDevResource* resources,
                                              uint32_t nb_resources) noexcept {
    if (ctx == nullptr || out_desc == nullptr || resources == nullptr || nb_resources == 0U ||
        nb_resources > kMaxGreenCtxBatch) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);

    std::array<CUdevResource, kMaxGreenCtxBatch> cu_resources{};
    for (uint32_t i = 0U; i < nb_resources; ++i) {
        cu_resources[i] = std::bit_cast<CUdevResource>(resources[i]);
    }

    CUdevResourceDesc cu_desc = nullptr;
    if (const CUresult res =
            table->dev_resource_generate_desc(&cu_desc, cu_resources.data(), nb_resources);
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_desc = reinterpret_cast<GreenCtxResourceDesc>(cu_desc);
    return WARP_OK;
}

warp_status_t cuda_green_ctx_create(GreenCtxDriverContext* ctx, GreenCtxHandle* out_green_ctx,
                                    GreenCtxResourceDesc desc, int device,
                                    uint32_t flags) noexcept {
    if (ctx == nullptr || out_green_ctx == nullptr || desc == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);
    CUdevice cu_dev = 0;
    if (const CUresult res = table->device_get(&cu_dev, device); res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    CUgreenCtx cu_gctx = nullptr;
    if (const CUresult res = table->green_ctx_create(
            &cu_gctx, reinterpret_cast<CUdevResourceDesc>(desc), cu_dev, flags);
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_green_ctx = reinterpret_cast<GreenCtxHandle>(cu_gctx);
    return WARP_OK;
}

warp_status_t cuda_green_ctx_destroy(GreenCtxDriverContext* ctx,
                                     GreenCtxHandle green_ctx) noexcept {
    if (ctx == nullptr || green_ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);
    return map_cu_result(table->green_ctx_destroy(reinterpret_cast<CUgreenCtx>(green_ctx)));
}

warp_status_t cuda_green_ctx_stream_create(GreenCtxDriverContext* ctx, VmmStreamHandle* out_stream,
                                           GreenCtxHandle green_ctx, uint32_t flags,
                                           int priority) noexcept {
    if (ctx == nullptr || out_stream == nullptr || green_ctx == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);
    CUstream cu_stream = nullptr;
    if (const CUresult res = table->green_ctx_stream_create(
            &cu_stream, reinterpret_cast<CUgreenCtx>(green_ctx), flags, priority);
        res != CUDA_SUCCESS) {
        return map_cu_result(res);
    }
    *out_stream = reinterpret_cast<VmmStreamHandle>(cu_stream);
    return WARP_OK;
}

warp_status_t cuda_stream_destroy(GreenCtxDriverContext* ctx, VmmStreamHandle stream) noexcept {
    if (ctx == nullptr || stream == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto* const table = reinterpret_cast<const GreenCtxDriverTable*>(ctx);
    return map_cu_result(table->stream_destroy(reinterpret_cast<CUstream>(stream)));
}

} // namespace

VmmOutcome<GreenCtxDriverOps> make_cuda_green_ctx_driver_ops(int device_index) {
    std::string init_error;
    if (const warp_status_t st = ensure_primary_context(device_index, init_error); st != WARP_OK) {
        return VmmOutcome<GreenCtxDriverOps>::failure(st, std::move(init_error));
    }

    GreenCtxDriverTable& table = cached_green_ctx_driver_table();
    if (!table.all_resolved) {
        return VmmOutcome<GreenCtxDriverOps>::failure(
            WARP_ERR_UNSUPPORTED_GPU,
            "failed to resolve required CUDA 13.1 Green Contexts driver symbol(s): " +
                format_missing_symbols(table));
    }

    GreenCtxDriverOps ops{};
    ops.ctx = reinterpret_cast<GreenCtxDriverContext*>(&table);
    ops.device_index = device_index;
    ops.device_get_dev_resource = &cuda_device_get_dev_resource;
    ops.ctx_get_dev_resource = &cuda_ctx_get_dev_resource;
    ops.dev_sm_resource_split = &cuda_dev_sm_resource_split;
    ops.dev_resource_generate_desc = &cuda_dev_resource_generate_desc;
    ops.green_ctx_create = &cuda_green_ctx_create;
    ops.green_ctx_destroy = &cuda_green_ctx_destroy;
    ops.green_ctx_stream_create = &cuda_green_ctx_stream_create;
    ops.stream_destroy = &cuda_stream_destroy;
    return VmmOutcome<GreenCtxDriverOps>::success(ops);
}

} // namespace warp
