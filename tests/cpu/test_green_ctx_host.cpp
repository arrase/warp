#include "warp/vmm_green_ctx.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {
namespace {

enum class GreenCtxOp : uint8_t {
    DeviceGetDevResource = 0U,
    CtxGetDevResource,
    DevSmResourceSplit,
    DevResourceGenerateDesc,
    GreenCtxCreate,
    GreenCtxDestroy,
    GreenCtxStreamCreate,
    StreamDestroy,
    Count,
};

[[nodiscard]] constexpr size_t op_index(GreenCtxOp op) noexcept {
    return static_cast<size_t>(op);
}

struct RecordedSplitCall {
    uint32_t nb_groups = 0U;
    uint32_t flags = 0U;
    std::array<GreenCtxSmGroupParams, 2U> input_params{};
};

struct RecordedDescCall {
    std::vector<GreenCtxDevResource> resources;
};

struct RecordedCtxCreateCall {
    GreenCtxResourceDesc desc = nullptr;
    int device = -1;
    uint32_t flags = 0U;
    GreenCtxHandle handle = nullptr;
};

struct RecordedStreamCreateCall {
    GreenCtxHandle green_ctx = nullptr;
    uint32_t flags = 0U;
    int priority = 0;
    VmmStreamHandle handle = nullptr;
};

class FakeGreenCtxDriver {
  public:
    FakeGreenCtxDriver(uint32_t total_sms, uint32_t sm_alignment = 8U,
                       uint32_t min_partition_size = 8U, uint32_t primary_wq_limit = 8U)
        : total_sms_(total_sms), sm_alignment_(sm_alignment),
          min_partition_size_(min_partition_size), primary_wq_limit_(primary_wq_limit) {}

    FakeGreenCtxDriver(const FakeGreenCtxDriver&) = delete;
    FakeGreenCtxDriver& operator=(const FakeGreenCtxDriver&) = delete;
    FakeGreenCtxDriver(FakeGreenCtxDriver&&) = delete;
    FakeGreenCtxDriver& operator=(FakeGreenCtxDriver&&) = delete;

    [[nodiscard]] GreenCtxDriverOps make_ops(int device_index = 0) noexcept {
        GreenCtxDriverOps ops{};
        ops.ctx = reinterpret_cast<GreenCtxDriverContext*>(this);
        ops.device_index = device_index;
        ops.device_get_dev_resource = &thunk_device_get_dev_resource;
        ops.ctx_get_dev_resource = &thunk_ctx_get_dev_resource;
        ops.dev_sm_resource_split = &thunk_dev_sm_resource_split;
        ops.dev_resource_generate_desc = &thunk_dev_resource_generate_desc;
        ops.green_ctx_create = &thunk_green_ctx_create;
        ops.green_ctx_destroy = &thunk_green_ctx_destroy;
        ops.green_ctx_stream_create = &thunk_green_ctx_stream_create;
        ops.stream_destroy = &thunk_stream_destroy;
        return ops;
    }

    void inject_fault(GreenCtxOp op, uint64_t fail_on_call_number, warp_status_t status) {
        const std::scoped_lock lock(mu_);
        faults_[op_index(op)].push_back(
            FaultRule{.remaining_calls = fail_on_call_number, .status = status});
    }

    [[nodiscard]] std::vector<RecordedSplitCall> split_calls() const {
        const std::scoped_lock lock(mu_);
        return split_calls_;
    }

    [[nodiscard]] std::vector<RecordedDescCall> desc_calls() const {
        const std::scoped_lock lock(mu_);
        return desc_calls_;
    }

    [[nodiscard]] std::vector<RecordedCtxCreateCall> ctx_create_calls() const {
        const std::scoped_lock lock(mu_);
        return ctx_create_calls_;
    }

    [[nodiscard]] std::vector<RecordedStreamCreateCall> stream_create_calls() const {
        const std::scoped_lock lock(mu_);
        return stream_create_calls_;
    }

    [[nodiscard]] std::vector<std::string> destroy_log() const {
        const std::scoped_lock lock(mu_);
        return destroy_log_;
    }

    [[nodiscard]] bool saw_nonzero_reserved() const {
        const std::scoped_lock lock(mu_);
        return saw_nonzero_reserved_;
    }

    [[nodiscard]] bool destroyed_ctx_with_live_stream() const {
        const std::scoped_lock lock(mu_);
        return destroyed_ctx_with_live_stream_;
    }

    [[nodiscard]] size_t live_ctx_count() const {
        const std::scoped_lock lock(mu_);
        return live_ctxs_.size();
    }

    [[nodiscard]] size_t live_stream_count() const {
        const std::scoped_lock lock(mu_);
        return live_streams_.size();
    }

    void expect_zero_leaks() const {
        const std::scoped_lock lock(mu_);
        EXPECT_TRUE(live_ctxs_.empty()) << "leaked green contexts: " << live_ctxs_.size();
        EXPECT_TRUE(live_streams_.empty()) << "leaked streams: " << live_streams_.size();
        EXPECT_FALSE(destroyed_ctx_with_live_stream_)
            << "cuGreenCtxDestroy called while a stream from that green context was still live";
        EXPECT_FALSE(saw_nonzero_reserved_)
            << "non-zero word in CU_DEV_SM_RESOURCE_GROUP_PARAMS.reserved[12]";
    }

  private:
    struct FaultRule {
        uint64_t remaining_calls = 0ULL;
        warp_status_t status = WARP_ERR_CUDA;
    };

    static FakeGreenCtxDriver* self_from(GreenCtxDriverContext* ctx) noexcept {
        return reinterpret_cast<FakeGreenCtxDriver*>(ctx);
    }

    template <typename Fn> static warp_status_t invoke_noexcept(Fn&& fn) noexcept {
        try {
            return fn();
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_device_get_dev_resource(GreenCtxDriverContext* ctx, int device,
                                                       GreenCtxDevResource* out_resource,
                                                       GreenCtxResourceType type) noexcept {
        return invoke_noexcept([ctx, device, out_resource, type]() {
            return self_from(ctx)->device_get_dev_resource(device, out_resource, type);
        });
    }

    static warp_status_t thunk_ctx_get_dev_resource(GreenCtxDriverContext* ctx, int device,
                                                    GreenCtxDevResource* out_resource,
                                                    GreenCtxResourceType type) noexcept {
        return invoke_noexcept([ctx, device, out_resource, type]() {
            return self_from(ctx)->ctx_get_dev_resource(device, out_resource, type);
        });
    }

    static warp_status_t
    thunk_dev_sm_resource_split(GreenCtxDriverContext* ctx, GreenCtxDevResource* out_results,
                                uint32_t nb_groups, const GreenCtxDevResource* input,
                                GreenCtxDevResource* out_remainder, uint32_t flags,
                                GreenCtxSmGroupParams* group_params) noexcept {
        return invoke_noexcept(
            [ctx, out_results, nb_groups, input, out_remainder, flags, group_params]() {
                return self_from(ctx)->dev_sm_resource_split(out_results, nb_groups, input,
                                                             out_remainder, flags, group_params);
            });
    }

    static warp_status_t thunk_dev_resource_generate_desc(GreenCtxDriverContext* ctx,
                                                          GreenCtxResourceDesc* out_desc,
                                                          GreenCtxDevResource* resources,
                                                          uint32_t nb_resources) noexcept {
        return invoke_noexcept([ctx, out_desc, resources, nb_resources]() {
            return self_from(ctx)->dev_resource_generate_desc(out_desc, resources, nb_resources);
        });
    }

    static warp_status_t thunk_green_ctx_create(GreenCtxDriverContext* ctx,
                                                GreenCtxHandle* out_green_ctx,
                                                GreenCtxResourceDesc desc, int device,
                                                uint32_t flags) noexcept {
        return invoke_noexcept([ctx, out_green_ctx, desc, device, flags]() {
            return self_from(ctx)->green_ctx_create(out_green_ctx, desc, device, flags);
        });
    }

    static warp_status_t thunk_green_ctx_destroy(GreenCtxDriverContext* ctx,
                                                 GreenCtxHandle green_ctx) noexcept {
        return invoke_noexcept(
            [ctx, green_ctx]() { return self_from(ctx)->green_ctx_destroy(green_ctx); });
    }

    static warp_status_t thunk_green_ctx_stream_create(GreenCtxDriverContext* ctx,
                                                       VmmStreamHandle* out_stream,
                                                       GreenCtxHandle green_ctx, uint32_t flags,
                                                       int priority) noexcept {
        return invoke_noexcept([ctx, out_stream, green_ctx, flags, priority]() {
            return self_from(ctx)->green_ctx_stream_create(out_stream, green_ctx, flags, priority);
        });
    }

    static warp_status_t thunk_stream_destroy(GreenCtxDriverContext* ctx,
                                              VmmStreamHandle stream) noexcept {
        return invoke_noexcept([ctx, stream]() { return self_from(ctx)->stream_destroy(stream); });
    }

    warp_status_t check_fault_locked(GreenCtxOp op) {
        auto& rules = faults_[op_index(op)];
        warp_status_t triggered = WARP_OK;
        std::vector<FaultRule> remaining;
        remaining.reserve(rules.size());
        for (FaultRule rule : rules) {
            if (rule.remaining_calls == 0ULL) {
                continue;
            }
            --rule.remaining_calls;
            if (rule.remaining_calls == 0ULL && triggered == WARP_OK) {
                triggered = rule.status;
            } else if (rule.remaining_calls > 0ULL) {
                remaining.push_back(rule);
            }
        }
        rules = std::move(remaining);
        return triggered;
    }

    warp_status_t device_get_dev_resource(int /*device*/, GreenCtxDevResource* out_resource,
                                          GreenCtxResourceType type) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::DeviceGetDevResource);
            st != WARP_OK) {
            return st;
        }
        if (out_resource == nullptr || type != GreenCtxResourceType::Sm) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_resource = GreenCtxDevResource{};
        out_resource->type = GreenCtxResourceType::Sm;
        out_resource->opaque_padding[0] = 0x5AU;
        out_resource->payload.sm = GreenCtxSmResource{
            .sm_count = total_sms_,
            .min_sm_partition_size = min_partition_size_,
            .sm_coscheduled_alignment = sm_alignment_,
            .flags = kGreenCtxSmGroupDefault,
        };
        return WARP_OK;
    }

    warp_status_t ctx_get_dev_resource(int device, GreenCtxDevResource* out_resource,
                                       GreenCtxResourceType type) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::CtxGetDevResource);
            st != WARP_OK) {
            return st;
        }
        if (out_resource == nullptr || type != GreenCtxResourceType::WorkqueueConfig) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_resource = GreenCtxDevResource{};
        out_resource->type = GreenCtxResourceType::WorkqueueConfig;
        out_resource->opaque_padding[0] = 0x3CU;
        out_resource->payload.wq_config = GreenCtxWorkqueueConfigResource{
            .device = device,
            .wq_concurrency_limit = primary_wq_limit_,
            .sharing_scope = GreenCtxWorkqueueScope::DeviceCtx,
        };
        return WARP_OK;
    }

    warp_status_t dev_sm_resource_split(GreenCtxDevResource* out_results, uint32_t nb_groups,
                                        const GreenCtxDevResource* input,
                                        GreenCtxDevResource* out_remainder, uint32_t flags,
                                        GreenCtxSmGroupParams* group_params) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::DevSmResourceSplit);
            st != WARP_OK) {
            return st;
        }
        if (input == nullptr || group_params == nullptr || nb_groups != 2U || flags != 0U ||
            input->type != GreenCtxResourceType::Sm) {
            return WARP_ERR_INVALID_ARG;
        }

        RecordedSplitCall rec{};
        rec.nb_groups = nb_groups;
        rec.flags = flags;
        for (uint32_t i = 0U; i < nb_groups; ++i) {
            rec.input_params[i] = group_params[i];
            for (const uint32_t word : group_params[i].reserved) {
                if (word != 0U) {
                    saw_nonzero_reserved_ = true;
                    return WARP_ERR_INVALID_ARG;
                }
            }
        }
        split_calls_.push_back(rec);

        uint32_t remaining = input->payload.sm.sm_count;
        for (uint32_t i = 0U; i < nb_groups; ++i) {
            GreenCtxSmGroupParams& gp = group_params[i];
            const uint32_t cosched =
                (gp.coscheduled_sm_count == 0U) ? sm_alignment_ : gp.coscheduled_sm_count;
            if (cosched < 2U || (cosched % 2U) != 0U) {
                return WARP_ERR_INVALID_ARG;
            }
            uint32_t assigned = 0U;
            const bool backfill = (gp.flags & kGreenCtxSmGroupBackfill) != 0U;
            if (gp.sm_count == 0U) {
                assigned = backfill ? (remaining & ~1U) : ((remaining / cosched) * cosched);
                gp.sm_count = assigned;
            } else {
                if ((gp.sm_count % 2U) != 0U || (!backfill && (gp.sm_count % cosched) != 0U) ||
                    gp.sm_count > remaining) {
                    return WARP_ERR_INVALID_ARG;
                }
                assigned = gp.sm_count;
            }
            if (out_results != nullptr && (assigned == 0U || assigned < cosched)) {
                return WARP_ERR_INVALID_ARG;
            }
            remaining -= assigned;

            if (out_results != nullptr) {
                out_results[i] = GreenCtxDevResource{};
                out_results[i].type = GreenCtxResourceType::Sm;
                out_results[i].opaque_padding[0] = static_cast<uint8_t>(0xA0U + i);
                out_results[i].payload.sm = GreenCtxSmResource{
                    .sm_count = assigned,
                    .min_sm_partition_size = cosched,
                    .sm_coscheduled_alignment = cosched,
                    .flags = gp.flags,
                };
            }
        }

        if (out_remainder != nullptr) {
            *out_remainder = GreenCtxDevResource{};
            if (remaining > 0U) {
                out_remainder->type = GreenCtxResourceType::Sm;
                out_remainder->payload.sm = GreenCtxSmResource{
                    .sm_count = remaining,
                    .min_sm_partition_size = 0U,
                    .sm_coscheduled_alignment = 0U,
                    .flags = kGreenCtxSmGroupDefault,
                };
            } else {
                out_remainder->type = GreenCtxResourceType::Invalid;
            }
        }
        return WARP_OK;
    }

    warp_status_t dev_resource_generate_desc(GreenCtxResourceDesc* out_desc,
                                             GreenCtxDevResource* resources,
                                             uint32_t nb_resources) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::DevResourceGenerateDesc);
            st != WARP_OK) {
            return st;
        }
        if (out_desc == nullptr || resources == nullptr || nb_resources == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        RecordedDescCall rec{};
        rec.resources.assign(resources, resources + nb_resources);
        desc_calls_.push_back(std::move(rec));

        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto desc = reinterpret_cast<GreenCtxResourceDesc>(next_desc_tag_++);
        valid_descs_.insert(desc);
        *out_desc = desc;
        return WARP_OK;
    }

    warp_status_t green_ctx_create(GreenCtxHandle* out_green_ctx, GreenCtxResourceDesc desc,
                                   int device, uint32_t flags) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::GreenCtxCreate);
            st != WARP_OK) {
            return st;
        }
        if (out_green_ctx == nullptr || desc == nullptr || !valid_descs_.contains(desc) ||
            (flags & kGreenCtxFlagDefaultStream) == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint64_t id = next_ctx_id_++;
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto handle = reinterpret_cast<GreenCtxHandle>(0x1000ULL + id);
        live_ctxs_.emplace(handle, id);
        ctx_create_calls_.push_back(RecordedCtxCreateCall{
            .desc = desc,
            .device = device,
            .flags = flags,
            .handle = handle,
        });
        *out_green_ctx = handle;
        return WARP_OK;
    }

    warp_status_t green_ctx_destroy(GreenCtxHandle green_ctx) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::GreenCtxDestroy);
            st != WARP_OK) {
            return st;
        }
        const auto it = live_ctxs_.find(green_ctx);
        if (it == live_ctxs_.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        for (const auto& [stream, info] : live_streams_) {
            (void)stream;
            if (info.owner_ctx == green_ctx) {
                destroyed_ctx_with_live_stream_ = true;
            }
        }
        destroy_log_.push_back("ctx:" + std::to_string(it->second));
        live_ctxs_.erase(it);
        return WARP_OK;
    }

    warp_status_t green_ctx_stream_create(VmmStreamHandle* out_stream, GreenCtxHandle green_ctx,
                                          uint32_t flags, int priority) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::GreenCtxStreamCreate);
            st != WARP_OK) {
            return st;
        }
        if (out_stream == nullptr || !live_ctxs_.contains(green_ctx) ||
            flags != kGreenCtxStreamNonBlocking) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint64_t id = next_stream_id_++;
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto stream = reinterpret_cast<VmmStreamHandle>(0x2000ULL + id);
        live_streams_.emplace(stream, StreamInfo{.id = id, .owner_ctx = green_ctx});
        stream_create_calls_.push_back(RecordedStreamCreateCall{
            .green_ctx = green_ctx,
            .flags = flags,
            .priority = priority,
            .handle = stream,
        });
        *out_stream = stream;
        return WARP_OK;
    }

    warp_status_t stream_destroy(VmmStreamHandle stream) {
        const std::scoped_lock lock(mu_);
        if (const warp_status_t st = check_fault_locked(GreenCtxOp::StreamDestroy); st != WARP_OK) {
            return st;
        }
        const auto it = live_streams_.find(stream);
        if (it == live_streams_.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        destroy_log_.push_back("stream:" + std::to_string(it->second.id));
        live_streams_.erase(it);
        return WARP_OK;
    }

    struct StreamInfo {
        uint64_t id = 0ULL;
        GreenCtxHandle owner_ctx = nullptr;
    };

    uint32_t total_sms_ = 0U;
    uint32_t sm_alignment_ = 8U;
    uint32_t min_partition_size_ = 8U;
    uint32_t primary_wq_limit_ = 8U;

    mutable std::mutex mu_;
    std::array<std::vector<FaultRule>, op_index(GreenCtxOp::Count)> faults_{};
    uintptr_t next_desc_tag_ = 0x500U;
    uint64_t next_ctx_id_ = 1ULL;
    uint64_t next_stream_id_ = 1ULL;

    std::unordered_set<GreenCtxResourceDesc> valid_descs_;
    std::unordered_map<GreenCtxHandle, uint64_t> live_ctxs_;
    std::unordered_map<VmmStreamHandle, StreamInfo> live_streams_;
    std::vector<RecordedSplitCall> split_calls_;
    std::vector<RecordedDescCall> desc_calls_;
    std::vector<RecordedCtxCreateCall> ctx_create_calls_;
    std::vector<RecordedStreamCreateCall> stream_create_calls_;
    std::vector<std::string> destroy_log_;
    bool saw_nonzero_reserved_ = false;
    bool destroyed_ctx_with_live_stream_ = false;
};

// ============================================================================
// 1. Exact Blackwell SKU SM Splits & Zero Orphan SMs + Flag/ABI Verification
// ============================================================================

TEST(GreenCtxHostTest, BlackwellSkusZeroOrphanSmsAndExactFlags) {
    struct SkuCase {
        uint32_t total_sms;
        uint32_t expected_p0_sms;
        uint32_t expected_backfill_sms;
    };
    constexpr std::array<SkuCase, 8U> kSkus{{
        {.total_sms = 64U, .expected_p0_sms = 8U, .expected_backfill_sms = 56U},
        {.total_sms = 70U, .expected_p0_sms = 8U, .expected_backfill_sms = 62U},
        {.total_sms = 82U, .expected_p0_sms = 8U, .expected_backfill_sms = 74U},
        {.total_sms = 84U, .expected_p0_sms = 8U, .expected_backfill_sms = 76U},
        {.total_sms = 110U, .expected_p0_sms = 8U, .expected_backfill_sms = 102U},
        {.total_sms = 128U, .expected_p0_sms = 16U, .expected_backfill_sms = 112U},
        {.total_sms = 170U, .expected_p0_sms = 16U, .expected_backfill_sms = 154U},
        {.total_sms = 188U, .expected_p0_sms = 16U, .expected_backfill_sms = 172U},
    }};

    for (const SkuCase& sku : kSkus) {
        SCOPED_TRACE(::testing::Message() << "SMs=" << sku.total_sms);
        FakeGreenCtxDriver driver(sku.total_sms, /*sm_alignment=*/8U, /*min_partition_size=*/8U,
                                  /*primary_wq_limit=*/8U);
        const GreenCtxDriverOps ops = driver.make_ops(/*device_index=*/0);
        ASSERT_TRUE(ops.valid());

        {
            const GreenCtxPartitionConfig cfg{
                .device_index = 0,
                .p0_sms = 0U, // auto: 8 for 64..127, 16 for >= 128
                .wq_concurrency_limit = 4U,
            };
            auto part_out = GreenCtxPartition::create(ops, cfg);
            ASSERT_TRUE(part_out.ok()) << part_out.error;
            GreenCtxPartition& part = **part_out.value;

            EXPECT_EQ(part.device_index(), 0);
            EXPECT_EQ(part.total_sms(), sku.total_sms);
            EXPECT_EQ(part.sm_alignment(), 8U);
            EXPECT_EQ(part.p0_sms(), sku.expected_p0_sms);
            EXPECT_EQ(part.backfill_sms(), sku.expected_backfill_sms);
            EXPECT_EQ(part.remainder_sms(), 0U);
            EXPECT_EQ(part.p0_sms() + part.backfill_sms(), sku.total_sms);
            EXPECT_EQ(part.wq_concurrency_limit(), 4U);
            EXPECT_EQ(part.primary_wq_concurrency_limit(), 8U);
            EXPECT_NE(part.p0_ctx(), nullptr);
            EXPECT_NE(part.backfill_ctx(), nullptr);
            EXPECT_NE(part.p0_ctx(), part.backfill_ctx());

            // Verify exact cuDevSmResourceSplit parameters and zero-initialized reserved[12].
            const auto splits = driver.split_calls();
            ASSERT_EQ(splits.size(), 1U);
            EXPECT_EQ(splits[0].nb_groups, 2U);
            EXPECT_EQ(splits[0].flags, 0U);
            EXPECT_EQ(splits[0].input_params[0].sm_count, sku.expected_p0_sms);
            EXPECT_EQ(splits[0].input_params[0].coscheduled_sm_count, 8U);
            EXPECT_EQ(splits[0].input_params[0].preferred_coscheduled_sm_count, 0U);
            EXPECT_EQ(splits[0].input_params[0].flags, kGreenCtxSmGroupDefault);
            EXPECT_EQ(splits[0].input_params[1].sm_count, 0U);
            EXPECT_EQ(splits[0].input_params[1].coscheduled_sm_count, 2U);
            EXPECT_EQ(splits[0].input_params[1].preferred_coscheduled_sm_count, 0U);
            EXPECT_EQ(splits[0].input_params[1].flags, kGreenCtxSmGroupBackfill);
            for (const uint32_t word : splits[0].input_params[0].reserved) {
                EXPECT_EQ(word, 0U);
            }
            for (const uint32_t word : splits[0].input_params[1].reserved) {
                EXPECT_EQ(word, 0U);
            }

            // Verify both resource descriptors carry opaque SM bytes + GREEN_CTX_BALANCED WQ.
            const auto descs = driver.desc_calls();
            ASSERT_EQ(descs.size(), 2U);
            for (size_t d = 0U; d < 2U; ++d) {
                ASSERT_EQ(descs[d].resources.size(), 2U);
                EXPECT_EQ(descs[d].resources[0].type, GreenCtxResourceType::Sm);
                EXPECT_EQ(descs[d].resources[0].opaque_padding[0], static_cast<uint8_t>(0xA0U + d));
                EXPECT_EQ(descs[d].resources[0].next_resource, nullptr);
                EXPECT_EQ(descs[d].resources[1].type, GreenCtxResourceType::WorkqueueConfig);
                EXPECT_EQ(descs[d].resources[1].opaque_padding[0], 0x3CU);
                EXPECT_EQ(descs[d].resources[1].next_resource, nullptr);
                EXPECT_EQ(descs[d].resources[1].payload.wq_config.wq_concurrency_limit, 4U);
                EXPECT_EQ(descs[d].resources[1].payload.wq_config.sharing_scope,
                          GreenCtxWorkqueueScope::GreenCtxBalanced);
            }
            EXPECT_EQ(descs[0].resources[0].payload.sm.sm_count, sku.expected_p0_sms);
            EXPECT_EQ(descs[1].resources[0].payload.sm.sm_count, sku.expected_backfill_sms);

            // Verify CU_GREEN_CTX_DEFAULT_STREAM passed to both cuGreenCtxCreate calls.
            const auto ctx_creates = driver.ctx_create_calls();
            ASSERT_EQ(ctx_creates.size(), 2U);
            EXPECT_EQ(ctx_creates[0].flags, kGreenCtxFlagDefaultStream);
            EXPECT_EQ(ctx_creates[1].flags, kGreenCtxFlagDefaultStream);
            EXPECT_EQ(ctx_creates[0].device, 0);
            EXPECT_EQ(ctx_creates[1].device, 0);

            // Create streams on both green contexts and verify CU_STREAM_NON_BLOCKING + priority.
            auto s_p0 = part.create_p0_stream(/*priority=*/-1);
            auto s_bf = part.create_backfill_stream(/*priority=*/0);
            ASSERT_TRUE(s_p0.ok()) << s_p0.error;
            ASSERT_TRUE(s_bf.ok()) << s_bf.error;
            EXPECT_EQ(part.owned_stream_count(), 2U);

            const auto stream_creates = driver.stream_create_calls();
            ASSERT_EQ(stream_creates.size(), 2U);
            EXPECT_EQ(stream_creates[0].green_ctx, part.p0_ctx());
            EXPECT_EQ(stream_creates[0].flags, kGreenCtxStreamNonBlocking);
            EXPECT_EQ(stream_creates[0].priority, -1);
            EXPECT_EQ(stream_creates[1].green_ctx, part.backfill_ctx());
            EXPECT_EQ(stream_creates[1].flags, kGreenCtxStreamNonBlocking);
            EXPECT_EQ(stream_creates[1].priority, 0);
        }

        // Teardown must destroy all streams (reverse order) BEFORE destroying green contexts.
        const std::vector<std::string> expected_order{
            "stream:2",
            "stream:1",
            "ctx:2",
            "ctx:1",
        };
        EXPECT_EQ(driver.destroy_log(), expected_order);
        driver.expect_zero_leaks();
    }
}

// ============================================================================
// 2. wqConcurrencyLimit Clamping & Auto Half-Split Against Primary Context Max
// ============================================================================

TEST(GreenCtxHostTest, WqConcurrencyLimitClampsToPrimaryMaxConnections) {
    struct WqCase {
        uint32_t primary_max;
        uint32_t requested;
        uint32_t expected;
    };
    constexpr std::array<WqCase, 7U> kCases{{
        {.primary_max = 8U, .requested = 32U, .expected = 8U},
        {.primary_max = 8U, .requested = 4U, .expected = 4U},
        {.primary_max = 8U, .requested = 0U, .expected = 4U},
        {.primary_max = 32U, .requested = 0U, .expected = 16U},
        {.primary_max = 2U, .requested = 8U, .expected = 2U},
        {.primary_max = 1U, .requested = 4U, .expected = 1U},
        {.primary_max = 1U, .requested = 0U, .expected = 1U},
    }};

    for (const WqCase& c : kCases) {
        FakeGreenCtxDriver driver(/*total_sms=*/84U, /*sm_alignment=*/8U, /*min_partition_size=*/8U,
                                  c.primary_max);
        auto part_out =
            GreenCtxPartition::create(driver.make_ops(), GreenCtxPartitionConfig{
                                                             .device_index = 0,
                                                             .p0_sms = 8U,
                                                             .wq_concurrency_limit = c.requested,
                                                         });
        ASSERT_TRUE(part_out.ok()) << part_out.error;
        EXPECT_EQ((*part_out.value)->wq_concurrency_limit(), c.expected);
        EXPECT_EQ((*part_out.value)->primary_wq_concurrency_limit(), c.primary_max);
        const auto descs = driver.desc_calls();
        ASSERT_EQ(descs.size(), 2U);
        EXPECT_EQ(descs[0].resources[1].payload.wq_config.wq_concurrency_limit, c.expected);
        EXPECT_EQ(descs[1].resources[1].payload.wq_config.wq_concurrency_limit, c.expected);
        part_out.value->reset();
        driver.expect_zero_leaks();
    }

    // Invalid primary_wq_limit == 0 rejected cleanly.
    FakeGreenCtxDriver bad_wq_driver(/*total_sms=*/84U, /*sm_alignment=*/8U,
                                     /*min_partition_size=*/8U, /*primary_wq_limit=*/0U);
    auto bad_out = GreenCtxPartition::create(bad_wq_driver.make_ops());
    EXPECT_EQ(bad_out.status, WARP_ERR_UNSUPPORTED_GPU);
    bad_wq_driver.expect_zero_leaks();
}

// ============================================================================
// 3. Rejection on < 64 SMs (RTX 5060 Ti 36 SMs) & Invalid Split Arguments
// ============================================================================

TEST(GreenCtxHostTest, RejectsSub64SmDevicesAndInvalidInputs) {
    // RTX 5060 Ti (36 SMs), 56 SMs, and 63 SMs must all be rejected before splitting.
    for (const uint32_t sms : {36U, 56U, 63U}) {
        EXPECT_EQ(default_green_ctx_p0_sms(sms), 0U);
        FakeGreenCtxDriver driver(sms);
        auto out = GreenCtxPartition::create(driver.make_ops());
        EXPECT_EQ(out.status, WARP_ERR_UNSUPPORTED_GPU);
        EXPECT_TRUE(driver.split_calls().empty());
        EXPECT_TRUE(driver.ctx_create_calls().empty());
        driver.expect_zero_leaks();
    }

    // Misaligned / oversized explicit p0_sms rejected cleanly.
    {
        FakeGreenCtxDriver driver(/*total_sms=*/70U, /*sm_alignment=*/8U, /*min_partition_size=*/8U,
                                  /*primary_wq_limit=*/8U);
        EXPECT_EQ(
            GreenCtxPartition::create(driver.make_ops(), {.device_index = 0, .p0_sms = 6U}).status,
            WARP_ERR_INVALID_ARG);
        EXPECT_EQ(
            GreenCtxPartition::create(driver.make_ops(), {.device_index = 0, .p0_sms = 70U}).status,
            WARP_ERR_INVALID_ARG);
        EXPECT_EQ(
            GreenCtxPartition::create(driver.make_ops(), {.device_index = 0, .p0_sms = 72U}).status,
            WARP_ERR_INVALID_ARG);
        EXPECT_EQ(
            GreenCtxPartition::create(driver.make_ops(), {.device_index = -1, .p0_sms = 8U}).status,
            WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(driver.split_calls().empty());
        driver.expect_zero_leaks();
    }

    // Requesting all 64 SMs for P0 leaves 0 SMs for BACKFILL -> rejected.
    {
        FakeGreenCtxDriver driver(/*total_sms=*/64U);
        EXPECT_EQ(
            GreenCtxPartition::create(driver.make_ops(), {.device_index = 0, .p0_sms = 64U}).status,
            WARP_ERR_INVALID_ARG);
        driver.expect_zero_leaks();
    }

    // Incomplete driver ops table rejected.
    GreenCtxDriverOps empty_ops{};
    EXPECT_FALSE(empty_ops.valid());
    EXPECT_EQ(GreenCtxPartition::create(empty_ops).status, WARP_ERR_INVALID_ARG);

    // Odd total SM count (127 SMs) leaves 1 remainder SM cleanly accounted.
    {
        FakeGreenCtxDriver odd_driver(/*total_sms=*/127U);
        auto out = GreenCtxPartition::create(odd_driver.make_ops());
        ASSERT_TRUE(out.ok()) << out.error;
        EXPECT_EQ((*out.value)->p0_sms(), 8U);
        EXPECT_EQ((*out.value)->backfill_sms(), 118U);
        EXPECT_EQ((*out.value)->remainder_sms(), 1U);
        out.value->reset();
        odd_driver.expect_zero_leaks();
    }
}

// ============================================================================
// 4. Red Controls: Simulated CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION,
//    Partial Creation Rollback, Reverse Destruction Order, & TSan Concurrency
// ============================================================================

TEST(GreenCtxHostTest, RedControlInvalidResourceConfigAndPartialCreationRollback) {
    // 1. Simulated CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION (mapped to WARP_ERR_INVALID_ARG)
    //    during cuDevSmResourceSplit fails cleanly with 0 handles created/leaked.
    {
        FakeGreenCtxDriver driver(/*total_sms=*/170U);
        driver.inject_fault(GreenCtxOp::DevSmResourceSplit, 1ULL, WARP_ERR_INVALID_ARG);
        auto out = GreenCtxPartition::create(driver.make_ops());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(driver.ctx_create_calls().empty());
        driver.expect_zero_leaks();
    }

    // 2. Simulated failure on 2nd cuDevResourceGenerateDesc fails cleanly with 0 leaks.
    {
        FakeGreenCtxDriver driver(/*total_sms=*/170U);
        driver.inject_fault(GreenCtxOp::DevResourceGenerateDesc, 2ULL, WARP_ERR_INVALID_ARG);
        auto out = GreenCtxPartition::create(driver.make_ops());
        EXPECT_EQ(out.status, WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(driver.ctx_create_calls().empty());
        driver.expect_zero_leaks();
    }

    // 3. Partial green context creation failure: P0 succeeds, BACKFILL fails -> P0 destroyed!
    {
        FakeGreenCtxDriver driver(/*total_sms=*/170U);
        driver.inject_fault(GreenCtxOp::GreenCtxCreate, 2ULL, WARP_ERR_OUT_OF_MEMORY);
        auto out = GreenCtxPartition::create(driver.make_ops());
        EXPECT_EQ(out.status, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(driver.ctx_create_calls().size(), 1U);
        const std::vector<std::string> expected{"ctx:1"};
        EXPECT_EQ(driver.destroy_log(), expected);
        driver.expect_zero_leaks();
    }

    // 4. Partial stream creation failure + explicit destroy_stream + reverse teardown order.
    {
        FakeGreenCtxDriver driver(/*total_sms=*/188U);
        driver.inject_fault(GreenCtxOp::GreenCtxStreamCreate, 4ULL, WARP_ERR_CUDA);
        {
            auto out = GreenCtxPartition::create(driver.make_ops());
            ASSERT_TRUE(out.ok()) << out.error;
            GreenCtxPartition& part = **out.value;

            auto s1 = part.create_p0_stream(-1);
            auto s2 = part.create_p0_stream(0);
            auto s3 = part.create_backfill_stream(0);
            ASSERT_TRUE(s1.ok() && s2.ok() && s3.ok());

            // 4th stream creation fails cleanly; already-created handles stay intact.
            auto s4_fail = part.create_backfill_stream(-1);
            EXPECT_EQ(s4_fail.status, WARP_ERR_CUDA);
            EXPECT_EQ(part.owned_stream_count(), 3U);

            // Explicitly destroy s2 early; double-destroy rejected cleanly.
            EXPECT_EQ(part.destroy_stream(*s2.value), WARP_OK);
            EXPECT_EQ(part.destroy_stream(*s2.value), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(part.destroy_stream(nullptr), WARP_ERR_INVALID_ARG);
            EXPECT_EQ(part.owned_stream_count(), 2U);
        }

        // s2 destroyed explicitly first; on teardown s3 -> s1 -> backfill ctx:2 -> p0 ctx:1.
        const std::vector<std::string> expected{
            "stream:2", "stream:3", "stream:1", "ctx:2", "ctx:1",
        };
        EXPECT_EQ(driver.destroy_log(), expected);
        driver.expect_zero_leaks();
    }

    // 5. Concurrent stream creation from Pipeline A and Pipeline B threads (TSan audit).
    {
        FakeGreenCtxDriver driver(/*total_sms=*/170U);
        {
            auto out = GreenCtxPartition::create(driver.make_ops());
            ASSERT_TRUE(out.ok()) << out.error;
            GreenCtxPartition& part = **out.value;

            constexpr int kStreamsPerThread = 8;
            std::thread pipe_b([&] {
                for (int i = 0; i < kStreamsPerThread; ++i) {
                    auto s = part.create_p0_stream(-1);
                    EXPECT_TRUE(s.ok());
                }
            });
            std::thread pipe_a([&] {
                for (int i = 0; i < kStreamsPerThread; ++i) {
                    auto s = part.create_backfill_stream(0);
                    EXPECT_TRUE(s.ok());
                }
            });
            pipe_b.join();
            pipe_a.join();
            EXPECT_EQ(part.owned_stream_count(), static_cast<size_t>(2 * kStreamsPerThread));
        }

        // All 16 streams destroyed strictly before both green contexts.
        const auto log = driver.destroy_log();
        ASSERT_EQ(log.size(), 18U);
        for (size_t i = 0U; i < 16U; ++i) {
            EXPECT_EQ(log[i].rfind("stream:", 0U), 0U);
        }
        EXPECT_EQ(log[16], "ctx:2");
        EXPECT_EQ(log[17], "ctx:1");
        driver.expect_zero_leaks();
    }
}

} // namespace
} // namespace warp
