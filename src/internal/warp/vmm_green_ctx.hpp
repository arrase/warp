#pragma once

#include "warp.h"
#include "warp/vmm_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace warp {

inline constexpr uint32_t kGreenCtxMinSmCount = 64U;
inline constexpr uint32_t kGreenCtxLargeSmThreshold = 128U;
inline constexpr uint32_t kGreenCtxSmallP0Sms = 8U;
inline constexpr uint32_t kGreenCtxLargeP0Sms = 16U;
inline constexpr uint32_t kGreenCtxBackfillAlign = 2U;

inline constexpr uint32_t kGreenCtxFlagDefaultStream = 0x1U; // CU_GREEN_CTX_DEFAULT_STREAM
inline constexpr uint32_t kGreenCtxStreamNonBlocking = 0x1U; // CU_STREAM_NON_BLOCKING
inline constexpr uint32_t kGreenCtxSmGroupDefault = 0x0U;    // CU_DEV_SM_RESOURCE_GROUP_DEFAULT
inline constexpr uint32_t kGreenCtxSmGroupBackfill = 0x1U;   // CU_DEV_SM_RESOURCE_GROUP_BACKFILL

// Opaque handle tags (zero CUDA headers in CPU-only TUs).
struct GreenCtxDriverContext;
struct GreenCtxOpaqueHandle;
struct GreenCtxResourceDescHandle;

using GreenCtxHandle = GreenCtxOpaqueHandle*;
using GreenCtxResourceDesc = GreenCtxResourceDescHandle*;

// NOLINTNEXTLINE(performance-enum-size) -- binary ABI mirror of 4-byte CUDA CUdevResourceType
enum class GreenCtxResourceType : uint32_t {
    Invalid = 0U,
    Sm = 1U,
    WorkqueueConfig = 1000U,
    Workqueue = 10000U,
};

// NOLINTNEXTLINE(performance-enum-size) -- binary ABI mirror of 4-byte CUDA CUdevWorkqueueConfigScope
enum class GreenCtxWorkqueueScope : uint32_t {
    DeviceCtx = 0U,
    GreenCtxBalanced = 1U,
};

// Binary-exact POD mirrors of CUDA 13.1 Green Contexts driver structs (verified via static_assert
// against <cuda.h> in vmm_green_ctx_cuda.cu).
struct GreenCtxSmResource {
    uint32_t sm_count = 0U;
    uint32_t min_sm_partition_size = 0U;
    uint32_t sm_coscheduled_alignment = 0U;
    uint32_t flags = 0U;
};

struct GreenCtxWorkqueueConfigResource {
    int32_t device = 0;
    uint32_t wq_concurrency_limit = 0U;
    GreenCtxWorkqueueScope sharing_scope = GreenCtxWorkqueueScope::DeviceCtx;
};

struct GreenCtxSmGroupParams {
    uint32_t sm_count = 0U;
    uint32_t coscheduled_sm_count = 0U;
    uint32_t preferred_coscheduled_sm_count = 0U;
    uint32_t flags = 0U;
    std::array<uint32_t, 12U> reserved{};
};

struct GreenCtxDevResource {
    GreenCtxResourceType type = GreenCtxResourceType::Invalid;
    std::array<uint8_t, 92U> opaque_padding{};
    union Payload {
        GreenCtxSmResource sm;
        GreenCtxWorkqueueConfigResource wq_config;
        std::array<uint8_t, 40U> raw_bytes;
        constexpr Payload() noexcept : raw_bytes{} {}
    } payload;
    GreenCtxDevResource* next_resource = nullptr;
};

// Flat, injectable CUDA 13.1 Green Contexts Driver API table (zero CUDA headers in core).
struct GreenCtxDriverOps {
    GreenCtxDriverContext* ctx = nullptr;
    int device_index = 0;

    warp_status_t (*device_get_dev_resource)(GreenCtxDriverContext* ctx, int device,
                                             GreenCtxDevResource* out_resource,
                                             GreenCtxResourceType type) noexcept = nullptr;
    warp_status_t (*ctx_get_dev_resource)(GreenCtxDriverContext* ctx, int device,
                                          GreenCtxDevResource* out_resource,
                                          GreenCtxResourceType type) noexcept = nullptr;
    warp_status_t (*dev_sm_resource_split)(GreenCtxDriverContext* ctx,
                                           GreenCtxDevResource* out_results, uint32_t nb_groups,
                                           const GreenCtxDevResource* input,
                                           GreenCtxDevResource* out_remainder, uint32_t flags,
                                           GreenCtxSmGroupParams* group_params) noexcept = nullptr;
    warp_status_t (*dev_resource_generate_desc)(GreenCtxDriverContext* ctx,
                                                GreenCtxResourceDesc* out_desc,
                                                GreenCtxDevResource* resources,
                                                uint32_t nb_resources) noexcept = nullptr;
    warp_status_t (*green_ctx_create)(GreenCtxDriverContext* ctx, GreenCtxHandle* out_green_ctx,
                                      GreenCtxResourceDesc desc, int device,
                                      uint32_t flags) noexcept = nullptr;
    warp_status_t (*green_ctx_destroy)(GreenCtxDriverContext* ctx,
                                       GreenCtxHandle green_ctx) noexcept = nullptr;
    warp_status_t (*green_ctx_stream_create)(GreenCtxDriverContext* ctx,
                                             VmmStreamHandle* out_stream, GreenCtxHandle green_ctx,
                                             uint32_t flags, int priority) noexcept = nullptr;
    warp_status_t (*stream_destroy)(GreenCtxDriverContext* ctx,
                                    VmmStreamHandle stream) noexcept = nullptr;

    [[nodiscard]] bool valid() const noexcept;
};

struct GreenCtxPartitionConfig {
    int device_index = 0;
    // 0 = auto from device SM count (8 for 64..127 SMs, 16 for >= 128 SMs).
    uint32_t p0_sms = 0U;
    // 0 = auto (max(1, primary_max / 2)), else clamped to [1, primary_max].
    uint32_t wq_concurrency_limit = 0U;
};

struct GreenCtxPartitionPlan {
    uint32_t total_sms = 0U;
    uint32_t sm_alignment = 0U;
    uint32_t p0_sms = 0U;
    uint32_t expected_backfill_sms = 0U;
    uint32_t expected_remainder_sms = 0U;
    uint32_t wq_concurrency_limit = 0U;
    uint32_t primary_wq_concurrency_limit = 0U;
    std::array<GreenCtxSmGroupParams, 2U> group_params{};
};

[[nodiscard]] constexpr uint32_t default_green_ctx_p0_sms(uint32_t total_sms) noexcept {
    if (total_sms < kGreenCtxMinSmCount) {
        return 0U;
    }
    return (total_sms < kGreenCtxLargeSmThreshold) ? kGreenCtxSmallP0Sms : kGreenCtxLargeP0Sms;
}

[[nodiscard]] VmmOutcome<GreenCtxPartitionPlan>
plan_green_ctx_partition(const GreenCtxSmResource& sm_resource, uint32_t requested_p0_sms,
                         uint32_t requested_wq_concurrency_limit,
                         uint32_t primary_wq_concurrency_limit);

// Immortal two-way CUDA 13.1 Green Contexts spatial partition (Pipeline B P0-Ultra + Pipeline A
// BACKFILL). Created once at engine startup and torn down only on engine destruction to avoid
// driver metadata churn; all owned streams are explicitly destroyed via cuStreamDestroy before
// cuGreenCtxDestroy.
class GreenCtxPartition {
    struct PrivateTag {};

  public:
    GreenCtxPartition(PrivateTag, const GreenCtxDriverOps& ops, int device_index,
                      uint32_t total_sms, uint32_t sm_alignment, uint32_t p0_sms,
                      uint32_t backfill_sms, uint32_t remainder_sms, uint32_t wq_concurrency_limit,
                      uint32_t primary_wq_concurrency_limit, GreenCtxHandle p0_ctx,
                      GreenCtxHandle backfill_ctx) noexcept;

    [[nodiscard]] static VmmOutcome<std::unique_ptr<GreenCtxPartition>>
    create(const GreenCtxDriverOps& ops, const GreenCtxPartitionConfig& config = {});

    ~GreenCtxPartition() noexcept;

    GreenCtxPartition(const GreenCtxPartition&) = delete;
    GreenCtxPartition& operator=(const GreenCtxPartition&) = delete;
    GreenCtxPartition(GreenCtxPartition&&) = delete;
    GreenCtxPartition& operator=(GreenCtxPartition&&) = delete;

    [[nodiscard]] VmmOutcome<VmmStreamHandle> create_p0_stream(int priority = 0);
    [[nodiscard]] VmmOutcome<VmmStreamHandle> create_backfill_stream(int priority = 0);
    [[nodiscard]] warp_status_t destroy_stream(VmmStreamHandle stream) noexcept;

    [[nodiscard]] int device_index() const noexcept { return device_index_; }
    [[nodiscard]] uint32_t total_sms() const noexcept { return total_sms_; }
    [[nodiscard]] uint32_t sm_alignment() const noexcept { return sm_alignment_; }
    [[nodiscard]] uint32_t p0_sms() const noexcept { return p0_sms_; }
    [[nodiscard]] uint32_t backfill_sms() const noexcept { return backfill_sms_; }
    [[nodiscard]] uint32_t remainder_sms() const noexcept { return remainder_sms_; }
    [[nodiscard]] uint32_t wq_concurrency_limit() const noexcept { return wq_concurrency_limit_; }
    [[nodiscard]] uint32_t primary_wq_concurrency_limit() const noexcept {
        return primary_wq_concurrency_limit_;
    }
    [[nodiscard]] GreenCtxHandle p0_ctx() const noexcept { return p0_ctx_; }
    [[nodiscard]] GreenCtxHandle backfill_ctx() const noexcept { return backfill_ctx_; }
    [[nodiscard]] size_t owned_stream_count() const noexcept;

  private:
    [[nodiscard]] VmmOutcome<VmmStreamHandle> create_stream_for_ctx(GreenCtxHandle ctx,
                                                                    int priority);

    GreenCtxDriverOps ops_{};
    int device_index_ = 0;
    uint32_t total_sms_ = 0U;
    uint32_t sm_alignment_ = 0U;
    uint32_t p0_sms_ = 0U;
    uint32_t backfill_sms_ = 0U;
    uint32_t remainder_sms_ = 0U;
    uint32_t wq_concurrency_limit_ = 0U;
    uint32_t primary_wq_concurrency_limit_ = 0U;
    GreenCtxHandle p0_ctx_ = nullptr;
    GreenCtxHandle backfill_ctx_ = nullptr;

    mutable std::mutex mu_;
    std::vector<VmmStreamHandle> owned_streams_;
};

// Initializes the CUDA primary context on device_index, lazily resolves all 8 CUDA 13.1 Green
// Contexts Driver API symbols via CudaDriverLoader (zero DT_NEEDED libcuda.so.1), and returns a
// live GreenCtxDriverOps table.
[[nodiscard]] VmmOutcome<GreenCtxDriverOps> make_cuda_green_ctx_driver_ops(int device_index = 0);

} // namespace warp
