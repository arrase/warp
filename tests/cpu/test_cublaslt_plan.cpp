#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/quantize.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

    FakeControl() {
        handle = ::dlopen(WARP_FAKE_CUBLASLT_PATH, RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            reset = reinterpret_cast<void (*)()>(::dlsym(handle, "fake_cublaslt_reset"));
            set_fail_create =
                reinterpret_cast<void (*)(int)>(::dlsym(handle, "fake_cublaslt_set_fail_create"));
        }
    }

    ~FakeControl() {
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
        const CublasLtWorkspaceLayout layout = derive_cublaslt_workspace_layout(*outcome.budget);
        EXPECT_EQ(layout.workspace_count, c.expected_count);
        EXPECT_EQ(layout.per_workspace_bytes, c.expected_per_mib * kMiB);
        EXPECT_EQ(layout.total_workspace_bytes, c.expected_total_mib * kMiB);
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

    ASSERT_EQ(pipeline.init(session, bufs.workspace.data(), bufs.workspace.size()), WARP_OK);
    EXPECT_TRUE(pipeline.valid());
    EXPECT_NE(pipeline.handle(), nullptr);
    EXPECT_EQ(pipeline.workspace(), bufs.workspace.data());
    EXPECT_EQ(pipeline.workspace_bytes(), bufs.workspace.size());

    CublasLtPipelineState moved(std::move(pipeline));
    EXPECT_TRUE(moved.valid());
    EXPECT_EQ(moved.workspace(), bufs.workspace.data());

    CublasLtPipelineState assigned;
    assigned = std::move(moved);
    EXPECT_TRUE(assigned.valid());
    assigned.reset();
    EXPECT_FALSE(assigned.valid());
}

} // namespace
} // namespace warp
