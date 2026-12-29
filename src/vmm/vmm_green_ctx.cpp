#include "warp/vmm_green_ctx.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <mutex>
#include <ranges>
#include <string>
#include <string_view>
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

struct InitialDeviceResources {
    GreenCtxDevResource sm_res{};
    GreenCtxDevResource primary_wq_res{};
};

struct SmSplitResult {
    std::array<GreenCtxDevResource, 2U> slices{};
    uint32_t actual_p0_sms = 0U;
    uint32_t actual_backfill_sms = 0U;
    uint32_t actual_remainder_sms = 0U;
};

[[nodiscard]] VmmOutcome<InitialDeviceResources>
query_initial_resources(const GreenCtxDriverOps& ops, int device_index) {
    InitialDeviceResources out{};
    if (const warp_status_t st = ops.device_get_dev_resource(ops.ctx, device_index, &out.sm_res,
                                                             GreenCtxResourceType::Sm);
        st != WARP_OK) {
        return VmmOutcome<InitialDeviceResources>::failure(st, "cuDeviceGetDevResource(SM) failed");
    }
    if (out.sm_res.type != GreenCtxResourceType::Sm) {
        return VmmOutcome<InitialDeviceResources>::failure(
            WARP_ERR_CUDA, "cuDeviceGetDevResource(SM) returned unexpected resource type");
    }

    if (const warp_status_t st = ops.ctx_get_dev_resource(
            ops.ctx, device_index, &out.primary_wq_res, GreenCtxResourceType::WorkqueueConfig);
        st != WARP_OK) {
        return VmmOutcome<InitialDeviceResources>::failure(
            st, "cuCtxGetDevResource(WORKQUEUE_CONFIG) failed");
    }
    if (out.primary_wq_res.type != GreenCtxResourceType::WorkqueueConfig) {
        return VmmOutcome<InitialDeviceResources>::failure(
            WARP_ERR_CUDA,
            "cuCtxGetDevResource(WORKQUEUE_CONFIG) returned unexpected resource type");
    }
    return VmmOutcome<InitialDeviceResources>::success(out);
}

[[nodiscard]] VmmOutcome<SmSplitResult> split_sm_resources(const GreenCtxDriverOps& ops,
                                                           const GreenCtxDevResource& sm_res,
                                                           const GreenCtxPartitionPlan& plan) {
    SmSplitResult out{};
    GreenCtxDevResource remainder{};
    std::array<GreenCtxSmGroupParams, 2U> group_params = plan.group_params;
    if (const warp_status_t st = ops.dev_sm_resource_split(
            ops.ctx, out.slices.data(), static_cast<uint32_t>(out.slices.size()), &sm_res,
            &remainder, 0U, group_params.data());
        st != WARP_OK) {
        return VmmOutcome<SmSplitResult>::failure(st, "cuDevSmResourceSplit failed");
    }
    if (out.slices[0].type != GreenCtxResourceType::Sm ||
        out.slices[1].type != GreenCtxResourceType::Sm ||
        out.slices[0].payload.sm.sm_count != plan.p0_sms ||
        out.slices[1].payload.sm.sm_count < kGreenCtxBackfillAlign ||
        (out.slices[0].payload.sm.sm_count + out.slices[1].payload.sm.sm_count) >
            sm_res.payload.sm.sm_count) {
        return VmmOutcome<SmSplitResult>::failure(
            WARP_ERR_CUDA, "cuDevSmResourceSplit returned invalid SM partition counts");
    }
    if (remainder.type != GreenCtxResourceType::Invalid &&
        remainder.type != GreenCtxResourceType::Sm) {
        return VmmOutcome<SmSplitResult>::failure(
            WARP_ERR_CUDA, "cuDevSmResourceSplit returned unexpected remainder resource type");
    }

    out.actual_p0_sms = out.slices[0].payload.sm.sm_count;
    out.actual_backfill_sms = out.slices[1].payload.sm.sm_count;
    out.actual_remainder_sms =
        (remainder.type == GreenCtxResourceType::Sm) ? remainder.payload.sm.sm_count : 0U;
    out.slices[0].next_resource = nullptr;
    out.slices[1].next_resource = nullptr;
    return VmmOutcome<SmSplitResult>::success(out);
}

[[nodiscard]] VmmOutcome<GreenCtxResourceDesc>
generate_partition_desc(const GreenCtxDriverOps& ops, const GreenCtxDevResource& sm_slice,
                        const GreenCtxDevResource& wq_cfg, std::string_view label) {
    std::array<GreenCtxDevResource, 2U> resources{sm_slice, wq_cfg};
    GreenCtxResourceDesc desc = nullptr;
    if (const warp_status_t st = ops.dev_resource_generate_desc(
            ops.ctx, &desc, resources.data(), static_cast<uint32_t>(resources.size()));
        st != WARP_OK || desc == nullptr) {
        return VmmOutcome<GreenCtxResourceDesc>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA,
            std::format("cuDevResourceGenerateDesc failed for {} partition", label));
    }
    return VmmOutcome<GreenCtxResourceDesc>::success(desc);
}

[[nodiscard]] VmmOutcome<GreenCtxHandle> create_green_ctx_from_desc(const GreenCtxDriverOps& ops,
                                                                    int device_index,
                                                                    GreenCtxResourceDesc desc,
                                                                    std::string_view label) {
    GreenCtxHandle ctx = nullptr;
    if (const warp_status_t st =
            ops.green_ctx_create(ops.ctx, &ctx, desc, device_index, kGreenCtxFlagDefaultStream);
        st != WARP_OK || ctx == nullptr) {
        return VmmOutcome<GreenCtxHandle>::failure(
            (st != WARP_OK) ? st : WARP_ERR_CUDA,
            std::format("cuGreenCtxCreate failed for {} partition", label));
    }
    return VmmOutcome<GreenCtxHandle>::success(ctx);
}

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
            WARP_ERR_UNSUPPORTED_GPU,
            std::format("Green Contexts require >= 64 SMs (device has {} SMs)",
                        sm_resource.sm_count));
    }

    const uint32_t sm_align = sm_resource.sm_coscheduled_alignment;
    if (sm_align < kGreenCtxBackfillAlign || (sm_align % kGreenCtxBackfillAlign) != 0U ||
        sm_align > sm_resource.sm_count) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_UNSUPPORTED_GPU,
            std::format("unsupported SM co-scheduled alignment: {}", sm_align));
    }

    const uint32_t p0_sms = (requested_p0_sms == 0U)
                                ? default_green_ctx_p0_sms(sm_resource.sm_count)
                                : requested_p0_sms;
    if (p0_sms == 0U || (p0_sms % sm_align) != 0U) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG,
            std::format(
                "requested p0_sms ({}) must be a positive multiple of smCoscheduledAlignment ({})",
                p0_sms, sm_align));
    }
    if (sm_resource.min_sm_partition_size > 0U && p0_sms < sm_resource.min_sm_partition_size) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG,
            std::format("requested p0_sms ({}) is below minSmPartitionSize ({})", p0_sms,
                        sm_resource.min_sm_partition_size));
    }
    if (p0_sms >= sm_resource.sm_count ||
        (sm_resource.sm_count - p0_sms) < kGreenCtxBackfillAlign) {
        return VmmOutcome<GreenCtxPartitionPlan>::failure(
            WARP_ERR_INVALID_ARG,
            std::format(
                "requested p0_sms ({}) leaves fewer than 2 SMs for BACKFILL partition (total={})",
                p0_sms, sm_resource.sm_count));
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

GreenCtxPartition::GreenCtxPartition(PrivateTag /*tag*/, const InitParams& params) noexcept
    : ops_(params.ops), device_index_(params.device_index), total_sms_(params.plan.total_sms),
      sm_alignment_(params.plan.sm_alignment), p0_sms_(params.actual_p0_sms),
      backfill_sms_(params.actual_backfill_sms), remainder_sms_(params.actual_remainder_sms),
      wq_concurrency_limit_(params.plan.wq_concurrency_limit),
      primary_wq_concurrency_limit_(params.plan.primary_wq_concurrency_limit),
      p0_ctx_(params.p0_ctx), backfill_ctx_(params.backfill_ctx) {}

VmmOutcome<std::unique_ptr<GreenCtxPartition>>
GreenCtxPartition::create(const GreenCtxDriverOps& ops, const GreenCtxPartitionConfig& config) {
    if (!ops.valid() || config.device_index < 0) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            WARP_ERR_INVALID_ARG, "invalid GreenCtxDriverOps or negative device_index");
    }

    auto init_res = query_initial_resources(ops, config.device_index);
    if (!init_res.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(init_res.status,
                                                                       std::move(init_res.error));
    }
    const InitialDeviceResources& initial = *init_res.value;

    VmmOutcome<GreenCtxPartitionPlan> plan_out = plan_green_ctx_partition(
        initial.sm_res.payload.sm, config.p0_sms, config.wq_concurrency_limit,
        initial.primary_wq_res.payload.wq_config.wq_concurrency_limit);
    if (!plan_out.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(plan_out.status,
                                                                       std::move(plan_out.error));
    }
    const GreenCtxPartitionPlan& plan = *plan_out.value;

    auto split_out = split_sm_resources(ops, initial.sm_res, plan);
    if (!split_out.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(split_out.status,
                                                                       std::move(split_out.error));
    }
    const SmSplitResult& split = *split_out.value;

    GreenCtxDevResource wq_cfg = initial.primary_wq_res;
    wq_cfg.type = GreenCtxResourceType::WorkqueueConfig;
    wq_cfg.next_resource = nullptr;
    wq_cfg.payload.wq_config.wq_concurrency_limit = plan.wq_concurrency_limit;
    wq_cfg.payload.wq_config.sharing_scope = GreenCtxWorkqueueScope::GreenCtxBalanced;

    auto p0_desc = generate_partition_desc(ops, split.slices[0], wq_cfg, "P0");
    if (!p0_desc.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(p0_desc.status,
                                                                       std::move(p0_desc.error));
    }
    auto backfill_desc = generate_partition_desc(ops, split.slices[1], wq_cfg, "BACKFILL");
    if (!backfill_desc.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            backfill_desc.status, std::move(backfill_desc.error));
    }

    auto p0_out = create_green_ctx_from_desc(ops, config.device_index, *p0_desc.value, "P0");
    if (!p0_out.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(p0_out.status,
                                                                       std::move(p0_out.error));
    }
    ScopedGreenCtxGuard p0_guard(ops, *p0_out.value);

    auto backfill_out =
        create_green_ctx_from_desc(ops, config.device_index, *backfill_desc.value, "BACKFILL");
    if (!backfill_out.ok()) {
        return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::failure(
            backfill_out.status, std::move(backfill_out.error));
    }
    ScopedGreenCtxGuard backfill_guard(ops, *backfill_out.value);

    const InitParams params{
        .ops = ops,
        .device_index = config.device_index,
        .plan = plan,
        .actual_p0_sms = split.actual_p0_sms,
        .actual_backfill_sms = split.actual_backfill_sms,
        .actual_remainder_sms = split.actual_remainder_sms,
        .p0_ctx = *p0_out.value,
        .backfill_ctx = *backfill_out.value,
    };
    auto partition = std::make_unique<GreenCtxPartition>(PrivateTag{}, params);
    (void)p0_guard.release();
    (void)backfill_guard.release();
    return VmmOutcome<std::unique_ptr<GreenCtxPartition>>::success(std::move(partition));
}

GreenCtxPartition::~GreenCtxPartition() noexcept {
    // Destroy all Green Context streams explicitly via cuStreamDestroy BEFORE cuGreenCtxDestroy
    // (per cuda.h contract: cuGreenCtxDestroy does not destroy user-created streams).
    {
        const NoexceptMutexLock lock(mu_);
        for (VmmStreamHandle stream : std::views::reverse(owned_streams_)) {
            if (stream != nullptr) {
                (void)ops_.stream_destroy(ops_.ctx, stream);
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
    const auto it = std::ranges::find(owned_streams_, stream);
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
