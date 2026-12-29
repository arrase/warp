#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/quantize.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <thread>
#include <unordered_set>
#include <vector>

namespace warp {
namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

struct FakeControl {
    void* handle = nullptr;
    void (*reset)() = nullptr;
    void (*set_fail_create)(int) = nullptr;
    void (*set_desc_set_attr_status)(cublasStatus_t) = nullptr;
    void (*set_desc_set_attr_fail_after)(unsigned int, cublasStatus_t) = nullptr;
    unsigned int (*get_create_calls)() = nullptr;
    unsigned int (*get_destroy_calls)() = nullptr;
    unsigned int (*get_desc_create_calls)() = nullptr;
    unsigned int (*get_desc_destroy_calls)() = nullptr;
    unsigned int (*get_layout_create_calls)() = nullptr;
    unsigned int (*get_layout_destroy_calls)() = nullptr;
    unsigned int (*get_pointer_mode_device_calls)() = nullptr;
    unsigned int (*get_sm_count_target_calls)() = nullptr;
    int32_t (*get_last_sm_count_target)() = nullptr;
    uint32_t (*get_seen_scale_modes_mask)() = nullptr;
    uint64_t (*get_seen_layout_types_mask)() = nullptr;

    template <typename Fn> [[nodiscard]] Fn load_fn(const char* name) const noexcept {
        void* const sym = ::dlsym(handle, name);
        Fn fn = nullptr;
        if (sym != nullptr) {
            static_assert(sizeof(fn) == sizeof(sym));
            // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
            std::memcpy(static_cast<void*>(&fn), static_cast<const void*>(&sym), sizeof(fn));
        }
        return fn;
    }

    FakeControl() {
        handle = ::dlopen(WARP_FAKE_CUBLASLT_PATH, RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            reset = load_fn<void (*)()>("fake_cublaslt_reset");
            set_fail_create = load_fn<void (*)(int)>("fake_cublaslt_set_fail_create");
            set_desc_set_attr_status =
                load_fn<void (*)(cublasStatus_t)>("fake_cublaslt_set_desc_set_attr_status");
            set_desc_set_attr_fail_after = load_fn<void (*)(unsigned int, cublasStatus_t)>(
                "fake_cublaslt_set_desc_set_attr_fail_after");
            get_create_calls = load_fn<unsigned int (*)()>("fake_cublaslt_get_create_calls");
            get_destroy_calls = load_fn<unsigned int (*)()>("fake_cublaslt_get_destroy_calls");
            get_desc_create_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_desc_create_calls");
            get_desc_destroy_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_desc_destroy_calls");
            get_layout_create_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_layout_create_calls");
            get_layout_destroy_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_layout_destroy_calls");
            get_pointer_mode_device_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_pointer_mode_device_calls");
            get_sm_count_target_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_sm_count_target_calls");
            get_last_sm_count_target =
                load_fn<int32_t (*)()>("fake_cublaslt_get_last_sm_count_target");
            get_seen_scale_modes_mask =
                load_fn<uint32_t (*)()>("fake_cublaslt_get_seen_scale_modes_mask");
            get_seen_layout_types_mask =
                load_fn<uint64_t (*)()>("fake_cublaslt_get_seen_layout_types_mask");
        }
    }

    ~FakeControl() {
        if (reset != nullptr) {
            reset();
        }
        if (handle != nullptr) {
            ::dlclose(handle);
        }
    }

    FakeControl(const FakeControl&) = delete;
    FakeControl& operator=(const FakeControl&) = delete;
    FakeControl(FakeControl&&) = delete;
    FakeControl& operator=(FakeControl&&) = delete;
};

struct AlignedBuffers {
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> weight{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> activation{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> output{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> residual{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> weight_scales{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 512U> act_scales{};
    alignas(kCublasLtMinAlignmentBytes) std::array<std::byte, 1024U> workspace{};
};

TEST(CublasLtPlanTest, DeriveWorkspaceLayoutAllTiers) {
    struct Case {
        uint64_t vram_gib;
        uint32_t sm_count;
        uint32_t expected_count;
        uint64_t expected_per_mib;
        uint64_t expected_total_mib;
    };
    const std::array<Case, 5U> cases = {
        {
            {
                .vram_gib = 16ULL,
                .sm_count = 36U,
                .expected_count = 1U,
                .expected_per_mib = 32ULL,
                .expected_total_mib = 32ULL,
            },
            {
                .vram_gib = 24ULL,
                .sm_count = 56U,
                .expected_count = 1U,
                .expected_per_mib = 32ULL,
                .expected_total_mib = 32ULL,
            },
            {
                .vram_gib = 32ULL,
                .sm_count = 170U,
                .expected_count = 2U,
                .expected_per_mib = 32ULL,
                .expected_total_mib = 64ULL,
            },
            {
                .vram_gib = 48ULL,
                .sm_count = 140U,
                .expected_count = 2U,
                .expected_per_mib = 64ULL,
                .expected_total_mib = 128ULL,
            },
            {
                .vram_gib = 96ULL,
                .sm_count = 188U,
                .expected_count = 2U,
                .expected_per_mib = 64ULL,
                .expected_total_mib = 128ULL,
            },
        },
    };

    for (const Case& c : cases) {
        const TierBudgetInput input{
            .vram_total_bytes = c.vram_gib * kGiB,
            .vram_free_bytes = (c.vram_gib - 1ULL) * kGiB,
            .desktop_reserve_bytes = 0ULL,
            .sm_count = c.sm_count,
        };
        const TierBudgetOutcome outcome = compute_tier_budget(input);
        ASSERT_TRUE(outcome.ok());
        // Default probe keeps green_ctx_enabled == false until explicit opt-in, while >= 64 SM
        // tiers still derive 2 workspaces (green_ctx_p0_sms > 0) to match BudgetSnapshot with
        // 0 B drift.
        EXPECT_FALSE(outcome.budget->green_ctx_enabled);
        const CublasLtWorkspaceLayout default_layout =
            derive_cublaslt_workspace_layout(*outcome.budget);
        EXPECT_EQ(default_layout.workspace_count, c.expected_count);
        EXPECT_EQ(default_layout.per_workspace_bytes, c.expected_per_mib * kMiB);
        EXPECT_EQ(default_layout.total_workspace_bytes, c.expected_total_mib * kMiB);
        EXPECT_LE(default_layout.total_workspace_bytes, outcome.budget->cublaslt_workspaces_bytes);

        // Opt-in Green Contexts on >= 64 SM cards derive the identical 2-workspace layout.
        TierBudget opt_in = *outcome.budget;
        opt_in.green_ctx_enabled = (opt_in.green_ctx_p0_sms > 0U);
        const CublasLtWorkspaceLayout layout = derive_cublaslt_workspace_layout(opt_in);
        EXPECT_EQ(layout.workspace_count, c.expected_count);
        EXPECT_EQ(layout.per_workspace_bytes, c.expected_per_mib * kMiB);
        EXPECT_EQ(layout.total_workspace_bytes, c.expected_total_mib * kMiB);
        EXPECT_LE(layout.total_workspace_bytes, opt_in.cublaslt_workspaces_bytes);
    }
}

TEST(CublasLtPlanTest, AlgoKeyEqualityAndHashing) {
    const CublasLtAlgoKey base{
        .precision = CublasLtPrecision::MXFP8,
        .n = 262144ULL,
        .k = 3840ULL,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    std::vector<CublasLtAlgoKey> keys;
    keys.push_back(base);

    auto k1 = base;
    k1.precision = CublasLtPrecision::BF16;
    keys.push_back(k1);

    auto k2 = base;
    k2.precision = CublasLtPrecision::FP8;
    keys.push_back(k2);

    auto k3 = base;
    k3.n = 30720ULL;
    keys.push_back(k3);

    auto k4 = base;
    k4.k = 15360ULL;
    keys.push_back(k4);

    auto k5 = base;
    k5.regime = CublasLtRegime::Prefill;
    keys.push_back(k5);

    auto k6 = base;
    k6.output_dtype = CublasLtOutputDtype::BF16;
    keys.push_back(k6);

    auto k7 = base;
    k7.output_layout = CublasLtOutputLayout::ColMajor;
    keys.push_back(k7);

    auto k8 = base;
    k8.precision = CublasLtPrecision::NVFP4;
    keys.push_back(k8);

    auto k9 = base;
    k9.pointer_mode = CublasLtPointerMode::Device;
    keys.push_back(k9);

    auto k10 = k8;
    k10.pointer_mode = CublasLtPointerMode::Device;
    keys.push_back(k10);

    std::unordered_set<CublasLtAlgoKey, CublasLtAlgoKeyHash> unique_keys;
    std::unordered_set<size_t> unique_hashes;
    const CublasLtAlgoKeyHash hasher{};
    for (const CublasLtAlgoKey& key : keys) {
        EXPECT_TRUE(unique_keys.insert(key).second);
        unique_hashes.insert(hasher(key));
    }
    EXPECT_EQ(unique_keys.size(), keys.size());
    EXPECT_EQ(unique_hashes.size(), keys.size());
}

TEST(CublasLtPlanTest, AlgoCacheOperationsAndConcurrency) {
    CublasLtAlgoCache cache;
    const CublasLtAlgoKey k0{
        .precision = CublasLtPrecision::BF16,
        .n = 3840ULL,
        .k = 15360ULL,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    EXPECT_FALSE(cache.contains(k0));
    EXPECT_FALSE(cache.find(k0).has_value());
    EXPECT_EQ(cache.size(), 0U);

    CublasLtAlgoEntry e0{};
    e0.algo.data[0] = 0x11223344ULL;
    e0.required_workspace_bytes = 4096U;
    e0.algo_id = 21;
    cache.insert(k0, e0);
    ASSERT_TRUE(cache.contains(k0));
    ASSERT_EQ(cache.size(), 1U);
    const auto found = cache.find(k0);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(found->algo.data[0], 0x11223344ULL);
    EXPECT_EQ(found->required_workspace_bytes, 4096U);
    EXPECT_EQ(found->algo_id, 21);

    e0.algo_id = 67;
    cache.insert(k0, e0);
    EXPECT_EQ(cache.size(), 1U);
    EXPECT_EQ(cache.find(k0)->algo_id, 67);
    cache.clear();
    EXPECT_EQ(cache.size(), 0U);

    std::atomic<bool> done{false};
    constexpr uint64_t kNumKeys = 128ULL;
    std::thread writer([&] {
        for (uint64_t i = 0ULL; i < kNumKeys; ++i) {
            CublasLtAlgoKey key = k0;
            key.n = 64ULL * (i + 1ULL);
            CublasLtAlgoEntry entry{};
            entry.algo.data[0] = i + 1ULL;
            entry.algo_id = static_cast<int32_t>(i);
            cache.insert(key, entry);
        }
        done.store(true, std::memory_order_release);
    });

    std::array<std::thread, 4U> readers;
    for (std::thread& reader : readers) {
        reader = std::thread([&] {
            while (!done.load(std::memory_order_acquire)) {
                for (uint64_t i = 0ULL; i < kNumKeys; ++i) {
                    CublasLtAlgoKey key = k0;
                    key.n = 64ULL * (i + 1ULL);
                    if (const auto res = cache.find(key); res.has_value()) {
                        EXPECT_EQ(res->algo.data[0], i + 1ULL);
                        EXPECT_EQ(res->algo_id, static_cast<int32_t>(i));
                    }
                }
            }
        });
    }
    writer.join();
    for (std::thread& reader : readers) {
        reader.join();
    }
    EXPECT_GE(cache.size(), static_cast<size_t>(kNumKeys));

    cache.clear();
    EXPECT_EQ(cache.size(), 0U);
    EXPECT_FALSE(cache.contains(k0));
}

TEST(CublasLtPlanTest, ValidateOperandsAndAlignment) {
    AlignedBuffers bufs;
    const CublasLtAlgoKey bf16_key{
        .precision = CublasLtPrecision::BF16,
        .n = 256ULL,
        .k = 128ULL,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtOperands valid_bf16{
        .m = 4ULL,
        .weight = bufs.weight.data(),
        .activation = bufs.activation.data(),
        .output = bufs.output.data(),
    };
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, valid_bf16, bufs.workspace.data(),
                                         bufs.workspace.size(), 512U),
              WARP_OK);

    // Optional aligned residual with non-zero beta
    auto with_res = valid_bf16;
    with_res.residual = bufs.residual.data();
    with_res.beta = 1.0F;
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, with_res, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);

    // Null residual with non-zero beta rejected
    auto bad_beta = valid_bf16;
    bad_beta.beta = 0.5F;
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, bad_beta, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // Misaligned pointers rejected
    for (const size_t offset : {1U, 16U, 128U}) {
        auto bad_w = valid_bf16;
        bad_w.weight = bufs.weight.data() + offset;
        EXPECT_EQ(validate_cublaslt_operands(bf16_key, bad_w, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);

        auto bad_a = valid_bf16;
        bad_a.activation = bufs.activation.data() + offset;
        EXPECT_EQ(validate_cublaslt_operands(bf16_key, bad_a, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);

        auto bad_d = valid_bf16;
        bad_d.output = bufs.output.data() + offset;
        EXPECT_EQ(validate_cublaslt_operands(bf16_key, bad_d, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);

        auto bad_c = with_res;
        bad_c.residual = bufs.residual.data() + offset;
        EXPECT_EQ(validate_cublaslt_operands(bf16_key, bad_c, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);

        EXPECT_EQ(validate_cublaslt_operands(bf16_key, valid_bf16, bufs.workspace.data() + offset,
                                             bufs.workspace.size() - offset),
                  WARP_ERR_INVALID_ARG);
    }

    // Null / dimension / workspace capacity rejections
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, valid_bf16, nullptr, 1024U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, valid_bf16, bufs.workspace.data(), 256U, 512U),
              WARP_ERR_INVALID_ARG);
    auto zero_m = valid_bf16;
    zero_m.m = 0ULL;
    EXPECT_EQ(
        validate_cublaslt_operands(bf16_key, zero_m, bufs.workspace.data(), bufs.workspace.size()),
        WARP_ERR_INVALID_ARG);
    auto huge_m = valid_bf16;
    huge_m.m = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;
    EXPECT_EQ(
        validate_cublaslt_operands(bf16_key, huge_m, bufs.workspace.data(), bufs.workspace.size()),
        WARP_ERR_INVALID_ARG);

    // BF16 rejects unexpected scales
    auto bf16_scales = valid_bf16;
    bf16_scales.weight_scales = bufs.weight_scales.data();
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, bf16_scales, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // FP8 allows null or aligned scales, rejects misaligned scales
    auto fp8_key = bf16_key;
    fp8_key.precision = CublasLtPrecision::FP8;
    EXPECT_EQ(validate_cublaslt_operands(fp8_key, valid_bf16, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);
    auto fp8_scaled = valid_bf16;
    fp8_scaled.weight_scales = bufs.weight_scales.data();
    fp8_scaled.activation_scales = bufs.act_scales.data();
    EXPECT_EQ(validate_cublaslt_operands(fp8_key, fp8_scaled, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);
    fp8_scaled.activation_scales = bufs.act_scales.data() + 4U;
    EXPECT_EQ(validate_cublaslt_operands(fp8_key, fp8_scaled, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // MXFP8 requires K % 32 == 0 and aligned non-null scales
    auto mxfp8_key = bf16_key;
    mxfp8_key.precision = CublasLtPrecision::MXFP8;
    mxfp8_key.output_dtype = CublasLtOutputDtype::FP32;
    auto mxfp8_ops = valid_bf16;
    mxfp8_ops.weight_scales = bufs.weight_scales.data();
    mxfp8_ops.activation_scales = bufs.act_scales.data();
    EXPECT_EQ(validate_cublaslt_operands(mxfp8_key, mxfp8_ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);

    mxfp8_ops.weight_scales = nullptr;
    EXPECT_EQ(validate_cublaslt_operands(mxfp8_key, mxfp8_ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    mxfp8_ops.weight_scales = bufs.weight_scales.data();
    mxfp8_key.k = 48ULL;
    EXPECT_EQ(validate_cublaslt_operands(mxfp8_key, mxfp8_ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // NVFP4 requires K % 32 == 0 and aligned non-null scales
    auto nvfp4_key = bf16_key;
    nvfp4_key.precision = CublasLtPrecision::NVFP4;
    auto nvfp4_ops = valid_bf16;
    nvfp4_ops.weight_scales = bufs.weight_scales.data();
    nvfp4_ops.activation_scales = bufs.act_scales.data();
    EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);

    nvfp4_key.k = 32ULL;
    EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);

    for (const uint64_t bad_k : {16ULL, 48ULL}) {
        nvfp4_key.k = bad_k;
        EXPECT_EQ(validate_cublaslt_key(nvfp4_key), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_ops, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);
    }
    nvfp4_key.k = 128ULL;

    auto nvfp4_null_sw = nvfp4_ops;
    nvfp4_null_sw.weight_scales = nullptr;
    EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_null_sw, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    auto nvfp4_null_sx = nvfp4_ops;
    nvfp4_null_sx.activation_scales = nullptr;
    EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_null_sx, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    auto nvfp4_misaligned_sx = nvfp4_ops;
    nvfp4_misaligned_sx.activation_scales = bufs.act_scales.data() + 16U;
    EXPECT_EQ(validate_cublaslt_operands(nvfp4_key, nvfp4_misaligned_sx, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // Host pointer mode rejects device alpha/beta pointers
    alignas(16) std::array<std::byte, 16U> scalar_storage{};
    const auto* const f32_slot0 = reinterpret_cast<const float*>(scalar_storage.data());
    const auto* const f32_slot1 = reinterpret_cast<const float*>(scalar_storage.data() + 4U);
    auto host_with_alpha_dev = valid_bf16;
    host_with_alpha_dev.alpha_dev = f32_slot0;
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, host_with_alpha_dev, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);
    auto host_with_beta_dev = valid_bf16;
    host_with_beta_dev.beta_dev = f32_slot1;
    EXPECT_EQ(validate_cublaslt_operands(bf16_key, host_with_beta_dev, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    // Device pointer mode requires 4B-aligned alpha_dev and beta_dev
    auto dev_key = nvfp4_key;
    dev_key.pointer_mode = CublasLtPointerMode::Device;
    auto dev_ops = nvfp4_ops;
    dev_ops.alpha_dev = f32_slot0;
    dev_ops.beta_dev = f32_slot1;
    EXPECT_EQ(
        validate_cublaslt_operands(dev_key, dev_ops, bufs.workspace.data(), bufs.workspace.size()),
        WARP_OK);

    auto dev_with_res = dev_ops;
    dev_with_res.residual = bufs.residual.data();
    EXPECT_EQ(validate_cublaslt_operands(dev_key, dev_with_res, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_OK);
    dev_with_res.residual = bufs.residual.data() + 16U;
    EXPECT_EQ(validate_cublaslt_operands(dev_key, dev_with_res, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    auto dev_null_alpha = dev_ops;
    dev_null_alpha.alpha_dev = nullptr;
    EXPECT_EQ(validate_cublaslt_operands(dev_key, dev_null_alpha, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    auto dev_null_beta = dev_ops;
    dev_null_beta.beta_dev = nullptr;
    EXPECT_EQ(validate_cublaslt_operands(dev_key, dev_null_beta, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);

    for (const size_t offset : {1U, 2U, 3U}) {
        auto bad_alpha = dev_ops;
        bad_alpha.alpha_dev = reinterpret_cast<const float*>(scalar_storage.data() + offset);
        EXPECT_EQ(validate_cublaslt_operands(dev_key, bad_alpha, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);

        auto bad_beta = dev_ops;
        bad_beta.beta_dev = reinterpret_cast<const float*>(scalar_storage.data() + offset);
        EXPECT_EQ(validate_cublaslt_operands(dev_key, bad_beta, bufs.workspace.data(),
                                             bufs.workspace.size()),
                  WARP_ERR_INVALID_ARG);
    }

    // Invalid enum values rejected
    auto bad_prec_key = bf16_key;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    bad_prec_key.precision = static_cast<CublasLtPrecision>(4U);
    EXPECT_EQ(validate_cublaslt_key(bad_prec_key), WARP_ERR_INVALID_ARG);

    auto bad_pm_key = bf16_key;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    bad_pm_key.pointer_mode = static_cast<CublasLtPointerMode>(2U);
    EXPECT_EQ(validate_cublaslt_key(bad_pm_key), WARP_ERR_INVALID_ARG);
}

TEST(CublasLtPlanTest, DeterministicReductionPolicy) {
    EXPECT_TRUE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                 CUBLASLT_REDUCTION_SCHEME_NONE, 0));
    EXPECT_TRUE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                 CUBLASLT_REDUCTION_SCHEME_NONE, 1));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                  CUBLASLT_REDUCTION_SCHEME_NONE, 2));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                  CUBLASLT_REDUCTION_SCHEME_INPLACE, 2));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                  CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE, 4));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Prefill,
                                                  CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE, 4));

    EXPECT_TRUE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                 CUBLASLT_REDUCTION_SCHEME_NONE, 1));
    EXPECT_TRUE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                 CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE, 4));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                  CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE, 8));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                  CUBLASLT_REDUCTION_SCHEME_INPLACE, 4));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                  CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE, 1));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                  CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE, 0));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode, 0xFFU, 4));
    EXPECT_FALSE(is_deterministic_cublaslt_config(CublasLtRegime::Decode,
                                                  CUBLASLT_REDUCTION_SCHEME_NONE, -1));

    EXPECT_EQ(cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime::Prefill),
              static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE));
    const uint32_t decode_mask = cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime::Decode);
    EXPECT_EQ(decode_mask, static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE));
    EXPECT_EQ(decode_mask & static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE), 0U);
    EXPECT_EQ(decode_mask & static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE), 0U);
}

TEST(CublasLtPlanTest, Mxfp8ScaleLayoutIndexing) {
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(0ULL, 128ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(16ULL, 48ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(1ULL, 32ULL), 512U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(129ULL, 256ULL), 256U * 8U);

    constexpr uint64_t kRows = 135ULL;
    constexpr uint64_t kDim = 256ULL;
    constexpr uint64_t kGroups = kDim / kCublasLtMxfp8GroupSize;
    const size_t total = cublaslt_mxfp8_scale_bytes(kRows, kDim);
    std::vector<uint8_t> seen(total, 0U);
    for (uint64_t r = 0ULL; r < kRows; ++r) {
        for (uint64_t g = 0ULL; g < kGroups; ++g) {
            const size_t idx = cublaslt_mxfp8_scale_index(r, g, kDim);
            ASSERT_LT(idx, total);
            EXPECT_EQ(seen[idx], 0U);
            seen[idx] = 1U;
        }
    }
    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, 0ULL, kDim), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(32ULL, 0ULL, kDim), 4U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(64ULL, 0ULL, kDim), 8U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(96ULL, 0ULL, kDim), 12U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(1ULL, 0ULL, kDim), 16U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, 1ULL, kDim), 1U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(128ULL, 0ULL, kDim), 1024U);

    // Invalid k (< 32 or misaligned) and uint64_t overflow guards return 0.
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kMaxAlignedK = kMaxU64 - (kMaxU64 % kCublasLtMxfp8GroupSize);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(kMaxU64, 32ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(kMaxU64 - 64ULL, 32ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(1ULL << 40U, 1ULL << 32U), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_bytes(128ULL, kMaxAlignedK), 0U);

    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, 0ULL, 0ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, 0ULL, 16ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, 0ULL, 48ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(kMaxU64, 0ULL, 256ULL), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(128ULL, 0ULL, kMaxAlignedK), 0U);
    EXPECT_EQ(cublaslt_mxfp8_scale_index(0ULL, kMaxU64, 256ULL), 0U);

    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    constexpr int64_t kMaxAlignedI64K = kMaxI64 - (kMaxI64 % kernels::kQuantGroupSize);
    EXPECT_EQ(kernels::mxfp8_scale_buffer_bytes(0LL, 32LL), 0U);
    EXPECT_EQ(kernels::mxfp8_scale_buffer_bytes(16LL, 48LL), 0U);
    EXPECT_EQ(kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(1ULL << 38U),
                                                static_cast<int64_t>(1ULL << 34U)),
              0U);
    EXPECT_EQ(kernels::mxfp8_scale_buffer_bytes(kMaxI64, kMaxAlignedI64K), 0U);
}

TEST(CublasLtPlanTest, Nvfp4ScaleLayoutIndexingAndAbMatrixBytes) {
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(0ULL, 128ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(16ULL, 0ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(16ULL, 8ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(16ULL, 24ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(1ULL, 16ULL), 512U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(1ULL, 32ULL), 512U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(1ULL, 64ULL), 512U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(1ULL, 80ULL), 1024U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(129ULL, 256ULL), 256U * 16U);

    constexpr uint64_t kRows = 135ULL;
    constexpr uint64_t kDim = 256ULL;
    constexpr uint64_t kGroups = kDim / kCublasLtNvfp4GroupSize;
    const size_t total = cublaslt_nvfp4_scale_bytes(kRows, kDim);
    std::vector<uint8_t> seen(total, 0U);
    for (uint64_t r = 0ULL; r < kRows; ++r) {
        for (uint64_t g = 0ULL; g < kGroups; ++g) {
            const size_t idx = cublaslt_nvfp4_scale_index(r, g, kDim);
            ASSERT_LT(idx, total);
            EXPECT_EQ(seen[idx], 0U);
            seen[idx] = 1U;
        }
    }
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 0ULL, kDim), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(32ULL, 0ULL, kDim), 4U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(64ULL, 0ULL, kDim), 8U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(96ULL, 0ULL, kDim), 12U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(1ULL, 0ULL, kDim), 16U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 1ULL, kDim), 1U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 4ULL, kDim), 512U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(128ULL, 0ULL, kDim), 2048U);

    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kMaxAlignedK = kMaxU64 - (kMaxU64 % kCublasLtNvfp4GroupSize);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(kMaxU64, 16ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(1ULL << 40U, 1ULL << 32U), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_bytes(128ULL, kMaxAlignedK), 0U);

    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 0ULL, 0ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 0ULL, 8ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, 0ULL, 24ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(kMaxU64, 0ULL, 256ULL), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(128ULL, 0ULL, kMaxAlignedK), 0U);
    EXPECT_EQ(cublaslt_nvfp4_scale_index(0ULL, kMaxU64, 256ULL), 0U);

    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::BF16, 4ULL, 128ULL), 1024U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::FP8, 4ULL, 128ULL), 512U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::MXFP8, 4ULL, 128ULL), 512U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 4ULL, 128ULL), 256U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL, 32ULL), 16U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL, 2ULL), 1U);

    // Zero dims, odd k for NVFP4, overflow guards, and invalid precision return 0.
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::BF16, 0ULL, 128ULL), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 4ULL, 0ULL), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 4ULL, 3ULL), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 2ULL, 1ULL), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::BF16, 1ULL << 63U, 1ULL), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::BF16, 1ULL << 32U, 1ULL << 32U), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::FP8, 1ULL << 32U, 1ULL << 32U), 0U);
    EXPECT_EQ(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL << 40U, 1ULL << 30U), 0U);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    EXPECT_EQ(cublaslt_ab_matrix_bytes(static_cast<CublasLtPrecision>(4U), 4ULL, 32ULL), 0U);
}

TEST(CublasLtPlanTest, PipelineStateLifecycleWithFakeCublasLt) {
    FakeControl fake;
    ASSERT_NE(fake.reset, nullptr);
    ASSERT_NE(fake.set_fail_create, nullptr);
    fake.reset();

    const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
    ASSERT_TRUE(session.available());
    const CublasLtSession missing("/nonexistent/libcublasLt.so.13");
    ASSERT_FALSE(missing.available());

    AlignedBuffers bufs;
    CublasLtPipelineState pipeline;
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(pipeline.init(missing, bufs.workspace.data(), bufs.workspace.size()), WARP_ERR_CUDA);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data() + 16U, bufs.workspace.size() - 16U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), 0U), WARP_ERR_INVALID_ARG);

    fake.set_fail_create(1);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size()), WARP_ERR_CUDA);
    EXPECT_FALSE(pipeline.valid());
    fake.set_fail_create(0);

    // Mid-init descriptor attribute failure rolls back all created handles and descriptors.
    fake.reset();
    fake.set_desc_set_attr_fail_after(10U, CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size()),
              WARP_ERR_UNSUPPORTED_GPU);
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(fake.get_create_calls(), 1U);
    EXPECT_EQ(fake.get_destroy_calls(), 1U);
    EXPECT_GT(fake.get_desc_create_calls(), 1U);
    EXPECT_EQ(fake.get_desc_create_calls(), fake.get_desc_destroy_calls());
    EXPECT_EQ(fake.get_layout_create_calls(), fake.get_layout_destroy_calls());

    fake.reset();
    fake.set_desc_set_attr_status(CUBLAS_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size()), WARP_ERR_CUDA);
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(fake.get_create_calls(), fake.get_destroy_calls());
    EXPECT_EQ(fake.get_desc_create_calls(), 1U);
    EXPECT_EQ(fake.get_desc_destroy_calls(), 1U);

    fake.reset();
    ASSERT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size()), WARP_OK);
    EXPECT_TRUE(pipeline.valid());
    EXPECT_NE(pipeline.handle(), nullptr);
    EXPECT_EQ(pipeline.workspace(), bufs.workspace.data());
    EXPECT_EQ(pipeline.workspace_bytes(), bufs.workspace.size());
    EXPECT_EQ(fake.get_desc_create_calls(), 8U);
    EXPECT_EQ(fake.get_pointer_mode_device_calls(), 4U);
    const uint32_t expected_scale_mask =
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)) |
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)) |
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0));
    EXPECT_EQ(fake.get_seen_scale_modes_mask(), expected_scale_mask);
    EXPECT_EQ(fake.get_layout_create_calls(), 8U);
    const uint64_t expected_layout_mask = (1ULL << static_cast<uint32_t>(CUDA_R_16BF)) |
                                          (1ULL << static_cast<uint32_t>(CUDA_R_8F_E4M3)) |
                                          (1ULL << static_cast<uint32_t>(CUDA_R_4F_E2M1)) |
                                          (1ULL << static_cast<uint32_t>(CUDA_R_32F));
    EXPECT_EQ(fake.get_seen_layout_types_mask(), expected_layout_mask);

    CublasLtPipelineState moved(std::move(pipeline));
    EXPECT_TRUE(moved.valid());
    EXPECT_EQ(moved.workspace(), bufs.workspace.data());

    CublasLtPipelineState assigned;
    assigned = std::move(moved);
    EXPECT_TRUE(assigned.valid());
    assigned.reset();
    EXPECT_FALSE(assigned.valid());
    EXPECT_EQ(fake.get_create_calls(), fake.get_destroy_calls());
    EXPECT_EQ(fake.get_desc_create_calls(), fake.get_desc_destroy_calls());
    EXPECT_EQ(fake.get_layout_create_calls(), fake.get_layout_destroy_calls());
}

TEST(CublasLtPlanTest, SmCountTargetKeyHashingAndValidation) {
    AlignedBuffers bufs;
    const CublasLtAlgoKey base{
        .precision = CublasLtPrecision::BF16,
        .n = 256ULL,
        .k = 128ULL,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = 0U,
    };
    const CublasLtOperands ops{
        .m = 8ULL,
        .weight = bufs.weight.data(),
        .activation = bufs.activation.data(),
        .output = bufs.output.data(),
    };

    std::unordered_set<CublasLtAlgoKey, CublasLtAlgoKeyHash> unique_keys;
    std::unordered_set<size_t> unique_hashes;
    CublasLtAlgoCache cache;
    const CublasLtAlgoKeyHash hasher{};
    constexpr std::array<uint32_t, 5U> kTargets{0U, 8U, 16U, 32U, 170U};
    for (size_t i = 0U; i < kTargets.size(); ++i) {
        CublasLtAlgoKey key = base;
        key.sm_count_target = kTargets[i];
        EXPECT_TRUE(unique_keys.insert(key).second);
        unique_hashes.insert(hasher(key));
        EXPECT_EQ(validate_cublaslt_key(key), WARP_OK);
        EXPECT_EQ(
            validate_cublaslt_operands(key, ops, bufs.workspace.data(), bufs.workspace.size()),
            WARP_OK);

        CublasLtAlgoEntry entry{};
        entry.algo_id = static_cast<int32_t>(100U + i);
        cache.insert(key, entry);
    }
    EXPECT_EQ(unique_keys.size(), kTargets.size());
    EXPECT_EQ(unique_hashes.size(), kTargets.size());
    EXPECT_EQ(cache.size(), kTargets.size());

    for (size_t i = 0U; i < kTargets.size(); ++i) {
        CublasLtAlgoKey probe = base;
        probe.sm_count_target = kTargets[i];
        const auto found = cache.find(probe);
        ASSERT_TRUE(found.has_value());
        EXPECT_EQ(found->algo_id, static_cast<int32_t>(100U + i));
    }

    CublasLtAlgoKey max_valid = base;
    max_valid.sm_count_target = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    EXPECT_EQ(validate_cublaslt_key(max_valid), WARP_OK);
    EXPECT_EQ(
        validate_cublaslt_operands(max_valid, ops, bufs.workspace.data(), bufs.workspace.size()),
        WARP_OK);

    CublasLtAlgoKey overflow_target = base;
    overflow_target.sm_count_target =
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1U;
    EXPECT_EQ(validate_cublaslt_key(overflow_target), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_cublaslt_operands(overflow_target, ops, bufs.workspace.data(),
                                         bufs.workspace.size()),
              WARP_ERR_INVALID_ARG);
}

TEST(CublasLtPlanTest, PipelineStateSmCountTargetAndMoveReset) {
    FakeControl fake;
    ASSERT_NE(fake.reset, nullptr);
    ASSERT_NE(fake.get_sm_count_target_calls, nullptr);
    ASSERT_NE(fake.get_last_sm_count_target, nullptr);
    fake.reset();

    const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
    ASSERT_TRUE(session.available());

    AlignedBuffers bufs;
    CublasLtPipelineState pipeline;

    // Out-of-range sm_count_target (> INT32_MAX) rejected before touching cuBLASLt.
    const uint32_t bad_target = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1U;
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size(), bad_target),
              WARP_ERR_INVALID_ARG);
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(pipeline.sm_count_target(), 0U);
    EXPECT_EQ(fake.get_create_calls(), 0U);

    // Default sm_count_target == 0 omits CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET.
    ASSERT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size(), 0U), WARP_OK);
    EXPECT_EQ(pipeline.sm_count_target(), 0U);
    EXPECT_EQ(fake.get_sm_count_target_calls(), 0U);
    pipeline.reset();

    // Failure while setting CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET (4th desc attr) rolls back cleanly.
    fake.reset();
    fake.set_desc_set_attr_fail_after(3U, CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size(), 16U),
              WARP_ERR_UNSUPPORTED_GPU);
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(pipeline.sm_count_target(), 0U);
    EXPECT_EQ(fake.get_create_calls(), fake.get_destroy_calls());
    EXPECT_EQ(fake.get_desc_create_calls(), fake.get_desc_destroy_calls());
    EXPECT_EQ(fake.get_layout_create_calls(), fake.get_layout_destroy_calls());

    // Positive sm_count_target forwards CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET to all 8 op descs.
    fake.reset();
    ASSERT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size(), 16U), WARP_OK);
    EXPECT_TRUE(pipeline.valid());
    EXPECT_EQ(pipeline.sm_count_target(), 16U);
    EXPECT_EQ(fake.get_sm_count_target_calls(), 8U);
    EXPECT_EQ(fake.get_last_sm_count_target(), 16);

    // Move constructor transfers sm_count_target and zeroes source.
    CublasLtPipelineState moved(std::move(pipeline));
    EXPECT_TRUE(moved.valid());
    EXPECT_EQ(moved.sm_count_target(), 16U);
    EXPECT_FALSE(pipeline.valid());
    EXPECT_EQ(pipeline.sm_count_target(), 0U);

    // Move assignment transfers sm_count_target and zeroes source.
    CublasLtPipelineState assigned;
    assigned = std::move(moved);
    EXPECT_TRUE(assigned.valid());
    EXPECT_EQ(assigned.sm_count_target(), 16U);
    EXPECT_FALSE(moved.valid());
    EXPECT_EQ(moved.sm_count_target(), 0U);

    // reset() clears sm_count_target and releases all handles/descriptors.
    assigned.reset();
    EXPECT_FALSE(assigned.valid());
    EXPECT_EQ(assigned.sm_count_target(), 0U);
    EXPECT_EQ(fake.get_create_calls(), fake.get_destroy_calls());
    EXPECT_EQ(fake.get_desc_create_calls(), fake.get_desc_destroy_calls());
    EXPECT_EQ(fake.get_layout_create_calls(), fake.get_layout_destroy_calls());
}

} // namespace
} // namespace warp
