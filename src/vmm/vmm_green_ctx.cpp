#include "warp/vmm_green_ctx.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

class ScopedGreenCtxGuard {
  public:
    ScopedGreenCtxGuard(const GreenCtxDriverOps& ops, GreenCtxHandle handle) noexcept
        : ops_(ops), handle_(handle) {}
    ~ScopedGreenCtxGuard() noexcept {
        if (handle_ != nullptr) {
            (void)ops_.green_ctx_destroy(ops_.ctx, handle_);
        }
    }

    ScopedGreenCtxGuard(const ScopedGreenCtxGuard&) = delete;
    ScopedGreenCtxGuard& operator=(const ScopedGreenCtxGuard&) = delete;
    ScopedGreenCtxGuard(ScopedGreenCtxGuard&&) = delete;
    ScopedGreenCtxGuard& operator=(ScopedGreenCtxGuard&&) = delete;

    [[nodiscard]] GreenCtxHandle release() noexcept { return std::exchange(handle_, nullptr); }

  private:
    const GreenCtxDriverOps& ops_;
    GreenCtxHandle handle_ = nullptr;
};

} // namespace

bool GreenCtxDriverOps::valid() const noexcept {
    return device_get_dev_resource != nullptr && ctx_get_dev_resource != nullptr &&
           dev_sm_resource_split != nullptr && dev_resource_generate_desc != nullptr &&
           green_ctx_create != nullptr && green_ctx_destroy != nullptr &&
           green_ctx_stream_create != nullptr && stream_destroy != nullptr;
}

VmmOutcome<GreenCtxPartitionPlan> plan_green_ctx_partition(const GreenCtxSmResource& sm_resource,
                                                           uint32_t requested_p0_sms,
                                                           uint32_t requested_wq_concurrency_limit,
                                                           uint32_t primary_wq_concurrency_limit) {
    if (sm_resource.sm_count < kGreenCtxMinSmCount) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "Green Contexts require >= 64 SMs (device has " +
                                          std::to_string(sm_resource.sm_count) + " SMs)");
    }

    const uint32_t sm_align = sm_resource.sm_coscheduled_alignment;
    if (sm_align < kGreenCtxBackfillAlign || (sm_align % kGreenCtxBackfillAlign) != 0U ||
        sm_align > sm_resource.sm_count) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_UNSUPPORTED_GPU,
            "unsupported SM co-scheduled alignment: " + std::to_string(sm_align));
    }

    const uint32_t p0_sms = (requested_p0_sms == 0U)
                                ? default_green_ctx_p0_sms(sm_resource.sm_count)
                                : requested_p0_sms;
    if (p0_sms == 0U || (p0_sms % sm_align) != 0U) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG, "requested p0_sms (" + std::to_string(p0_sms) +
                                      ") must be a positive multiple of smCoscheduledAlignment (" +
                                      std::to_string(sm_align) + ")");
    }
    if (sm_resource.min_sm_partition_size > 0U && p0_sms < sm_resource.min_sm_partition_size) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG, "requested p0_sms (" + std::to_string(p0_sms) +
                                      ") is below minSmPartitionSize (" +
                                      std::to_string(sm_resource.min_sm_partition_size) + ")");
    }
    if (p0_sms >= sm_resource.sm_count ||
        (sm_resource.sm_count - p0_sms) < kGreenCtxBackfillAlign) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG, "requested p0_sms (" + std::to_string(p0_sms) +
                                      ") leaves fewer than 2 SMs for BACKFILL partition (total=" +
                                      std::to_string(sm_resource.sm_count) + ")");
    }

    if (primary_wq_concurrency_limit == 0U) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "primary context reported wqConcurrencyLimit == 0");
    }

    const uint32_t effective_wq_limit =
        (requested_wq_concurrency_limit == 0U)
            ? std::max<uint32_t>(1U, primary_wq_concurrency_limit / 2U)
            : std::min(requested_wq_concurrency_limit, primary_wq_concurrency_limit);

    const uint32_t remaining_sms = sm_resource.sm_count - p0_sms;
    const uint32_t expected_backfill_sms = remaining_sms & ~1U;

    GreenCtxPartitionPlan plan{};
    plan.total_sms = sm_resource.sm_count;
    plan.sm_alignment = sm_align;
    plan.p0_sms = p0_sms;
    plan.expected_backfill_sms = expected_backfill_sms;
    plan.expected_remainder_sms = remaining_sms - expected_backfill_sms;
    plan.wq_concurrency_limit = effective_wq_limit;
    plan.primary_wq_concurrency_limit = primary_wq_concurrency_limit;

    // Group 0: Pipeline B P0-Ultra spatial slice (aligned to smCoscheduledAlignment, zeroed
    // reserved[12]). Group 1: Pipeline A BACKFILL catch-all (coscheduled=2, 0 orphan SMs on all
    // even-SM Blackwell SKUs).
    plan.group_params[0] = GreenCtxSmGroupParams{
        .sm_count = p0_sms,
        .coscheduled_sm_count = sm_align,
        .preferred_coscheduled_sm_count = 0U,
        .flags = kGreenCtxSmGroupDefault,
        .reserved = {},
    };
    plan.group_params[1] = GreenCtxSmGroupParams{
        .sm_count = 0U,
        .coscheduled_sm_count = kGreenCtxBackfillAlign,
        .preferred_coscheduled_sm_count = 0U,
        .flags = kGreenCtxSmGroupBackfill,
        .reserved = {},
    };
    return VmmOutcome<GreenCtxPartitionPlan>::success(plan);
}

GreenCtxPartition::GreenCtxPartition(PrivateTag /*tag*/, const GreenCtxDriverOps& ops,
                                     int device_index, uint32_t total_sms, uint32_t sm_alignment,
                                     uint32_t p0_sms, uint32_t backfill_sms, uint32_t remainder_sms,
                                     uint32_t wq_concurrency_limit,
                                     uint32_t primary_wq_concurrency_limit, GreenCtxHandle p0_ctx,
                                     GreenCtxHandle backfill_ctx) noexcept
    : ops_(ops), device_index_(device_index), total_sms_(total_sms), sm_alignment_(sm_alignment),
      p0_sms_(p0_sms), backfill_sms_(backfill_sms), remainder_sms_(remainder_sms),
      wq_concurrency_limit_(wq_concurrency_limit),
      primary_wq_concurrency_limit_(primary_wq_concurrency_limit), p0_ctx_(p0_ctx),
      backfill_ctx_(backfill_ctx) {}

VmmOutcome<std::unique_ptr<GreenCtxPartition>>
GreenCtxPartition::create(const GreenCtxDriverOps& ops, const GreenCtxPartitionConfig& config) {
    if (!ops.valid() || config.device_index < 0) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_INVALID_ARG, "invalid GreenCtxDriverOps or negative device_index");
    }

    GreenCtxDevResource sm_res{};
    if (const warp_status_t st = ops.device_get_dev_resource(ops.ctx, config.device_index, &sm_res,
                                                             GreenCtxResourceType::Sm);
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            st, "cuDeviceGetDevResource(SM) failed");
    }
    if (sm_res.type != GreenCtxResourceType::Sm) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_CUDA, "cuDeviceGetDevResource(SM) returned unexpected resource type");
    }

    GreenCtxDevResource primary_wq_res{};
    if (const warp_status_t st = ops.ctx_get_dev_resource(
            ops.ctx, config.device_index, &primary_wq_res, GreenCtxResourceType::WorkqueueConfig);
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            st, "cuCtxGetDevResource(WORKQUEUE_CONFIG) failed");
    }
    if (primary_wq_res.type != GreenCtxResourceType::WorkqueueConfig) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_CUDA,
            "cuCtxGetDevResource(WORKQUEUE_CONFIG) returned unexpected resource type");
    }

    VmmOutcome<GreenCtxPartitionPlan> plan_out =
        plan_green_ctx_partition(sm_res.payload.sm, config.p0_sms, config.wq_concurrency_limit,
                                 primary_wq_res.payload.wq_config.wq_concurrency_limit);
    if (!plan_out.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(plan_out.status,
                                                                       std::move(plan_out.error));
    }
    const GreenCtxPartitionPlan& plan = *plan_out.value;

    std::array<GreenCtxDevResource, 2U> split_res{};
    GreenCtxDevResource remainder{};
    std::array<GreenCtxSmGroupParams, 2U> group_params = plan.group_params;
    if (const warp_status_t st = ops.dev_sm_resource_split(
            ops.ctx, split_res.data(), static_cast<uint32_t>(split_res.size()), &sm_res, &remainder,
            0U, group_params.data());
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            st, "cuDevSmResourceSplit failed");
    }
    if (split_res[0].type != GreenCtxResourceType::Sm ||
        split_res[1].type != GreenCtxResourceType::Sm ||
        split_res[0].payload.sm.sm_count != plan.p0_sms ||
        split_res[1].payload.sm.sm_count < kGreenCtxBackfillAlign ||
        (split_res[0].payload.sm.sm_count + split_res[1].payload.sm.sm_count) >
            sm_res.payload.sm.sm_count) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_CUDA, "cuDevSmResourceSplit returned invalid SM partition counts");
    }
    if (remainder.type != GreenCtxResourceType::Invalid &&
        remainder.type != GreenCtxResourceType::Sm) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_CUDA, "cuDevSmResourceSplit returned unexpected remainder resource type");
    }
    const uint32_t actual_p0_sms = split_res[0].payload.sm.sm_count;
    const uint32_t actual_backfill_sms = split_res[1].payload.sm.sm_count;
    const uint32_t actual_remainder_sms =
        (remainder.type == GreenCtxResourceType::Sm) ? remainder.payload.sm.sm_count : 0U;

    split_res[0].next_resource = nullptr;
    split_res[1].next_resource = nullptr;

    GreenCtxDevResource wq_cfg_p0 = primary_wq_res;
    wq_cfg_p0.type = GreenCtxResourceType::WorkqueueConfig;
    wq_cfg_p0.next_resource = nullptr;
    wq_cfg_p0.payload.wq_config.wq_concurrency_limit = plan.wq_concurrency_limit;
    wq_cfg_p0.payload.wq_config.sharing_scope = GreenCtxWorkqueueScope::GreenCtxBalanced;

    GreenCtxDevResource wq_cfg_backfill = wq_cfg_p0;

    std::array<GreenCtxDevResource, 2U> p0_resources{split_res[0], wq_cfg_p0};
    GreenCtxResourceDesc p0_desc = nullptr;
    if (const warp_status_t st = ops.dev_resource_generate_desc(
            ops.ctx, &p0_desc, p0_resources.data(), static_cast<uint32_t>(p0_resources.size()));
        st != WARP_OK || p0_desc == nullptr) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA,
            "cuDevResourceGenerateDesc failed for P0 partition");
    }

    std::array<GreenCtxDevResource, 2U> backfill_resources{split_res[1], wq_cfg_backfill};
    GreenCtxResourceDesc backfill_desc = nullptr;
    if (const warp_status_t st =
            ops.dev_resource_generate_desc(ops.ctx, &backfill_desc, backfill_resources.data(),
                                           static_cast<uint32_t>(backfill_resources.size()));
        st != WARP_OK || backfill_desc == nullptr) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA,
            "cuDevResourceGenerateDesc failed for BACKFILL partition");
    }

    GreenCtxHandle p0_ctx = nullptr;
    if (const warp_status_t st = ops.green_ctx_create(
            ops.ctx, &p0_ctx, p0_desc, config.device_index, kGreenCtxFlagDefaultStream);
        st != WARP_OK || p0_ctx == nullptr) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA, "cuGreenCtxCreate failed for P0 partition");
    }
    ScopedGreenCtxGuard p0_guard(ops, p0_ctx);

    GreenCtxHandle backfill_ctx = nullptr;
    if (const warp_status_t st = ops.green_ctx_create(
            ops.ctx, &backfill_ctx, backfill_desc, config.device_index, kGreenCtxFlagDefaultStream);
        st != WARP_OK || backfill_ctx == nullptr) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA, "cuGreenCtxCreate failed for BACKFILL partition");
    }
    ScopedGreenCtxGuard backfill_guard(ops, backfill_ctx);

    auto partition = std::make_unique<GreenCtxPartition>(
        PrivateTag{}, ops, config.device_index, plan.total_sms, plan.sm_alignment, actual_p0_sms,
        actual_backfill_sms, actual_remainder_sms, plan.wq_concurrency_limit,
        plan.primary_wq_concurrency_limit, p0_ctx, backfill_ctx);
    (void)p0_guard.release();
    (void)backfill_guard.release();
    return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::success(std::move(partition));
}

GreenCtxPartition::~GreenCtxPartition() noexcept {
    // Destroy all Green Context streams explicitly via cuStreamDestroy BEFORE cuGreenCtxDestroy
    // (per cuda.h contract: cuGreenCtxDestroy does not destroy user-created streams).
    {
        const NoexceptMutexLock lock(mu_);
        for (auto it = owned_streams_.rbegin(); it != owned_streams_.rend(); ++it) {
            if (*it != nullptr) {
                (void)ops_.stream_destroy(ops_.ctx, *it);
            }
        }
        owned_streams_.clear();
    }
    if (backfill_ctx_ != nullptr) {
        (void)ops_.green_ctx_destroy(ops_.ctx, backfill_ctx_);
        backfill_ctx_ = nullptr;
    }
    if (p0_ctx_ != nullptr) {
        (void)ops_.green_ctx_destroy(ops_.ctx, p0_ctx_);
        p0_ctx_ = nullptr;
    }
}

VmmOutcome<VmmStreamHandle> GreenCtxPartition::create_stream_for_ctx(GreenCtxHandle ctx,
                                                                     int priority) {
    if (ctx == nullptr) {
        return VmmOutcome<VmmStreamHandle>::failure(WARP_ERR_INVALID_ARG,
                                                    "green context handle is null");
    }
    const std::scoped_lock lock(mu_);
    owned_streams_.reserve(owned_streams_.size() + 1U);

    VmmStreamHandle stream = nullptr;
    if (const warp_status_t st = ops_.green_ctx_stream_create(ops_.ctx, &stream, ctx,
                                                              kGreenCtxStreamNonBlocking, priority);
        st != WARP_OK || stream == nullptr) {
        return VmmOutcome<VmmStreamHandle>::failure((st != WARP_OK) ? st : WARP_ERR_CUDA,
                                                    "cuGreenCtxStreamCreate failed");
    }
    owned_streams_.push_back(stream);
    return VmmOutcome<VmmStreamHandle>::success(stream);
}

VmmOutcome<VmmStreamHandle> GreenCtxPartition::create_p0_stream(int priority) {
    return create_stream_for_ctx(p0_ctx_, priority);
}

VmmOutcome<VmmStreamHandle> GreenCtxPartition::create_backfill_stream(int priority) {
    return create_stream_for_ctx(backfill_ctx_, priority);
}

warp_status_t GreenCtxPartition::destroy_stream(VmmStreamHandle stream) noexcept {
    if (stream == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const NoexceptMutexLock lock(mu_);
    const auto it = std::find(owned_streams_.begin(), owned_streams_.end(), stream);
    if (it == owned_streams_.end()) {
        return WARP_ERR_INVALID_ARG;
    }
    owned_streams_.erase(it);
    return ops_.stream_destroy(ops_.ctx, stream);
}

size_t GreenCtxPartition::owned_stream_count() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return owned_streams_.size();
}

} // namespace warp
