#include "warp/moe_layout.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace warp {
namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("warp_test_moe_layout_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

std::string replace_first(std::string text, std::string_view from, std::string_view to) {
    const size_t pos = text.find(from);
    EXPECT_NE(pos, std::string::npos);
    if (pos != std::string::npos) {
        text.replace(pos, from.size(), to);
    }
    return text;
}

TEST(MoeLayoutTest, EnumNameAndParseRoundTrip) {
    EXPECT_EQ(moe_activation_name(MoeActivation::GeGlu), "geglu");
    EXPECT_EQ(moe_activation_name(MoeActivation::SwiGlu), "swiglu");
    EXPECT_EQ(parse_moe_activation("geglu"), MoeActivation::GeGlu);
    EXPECT_EQ(parse_moe_activation("swiglu"), MoeActivation::SwiGlu);
    EXPECT_EQ(parse_moe_activation("relu"), std::nullopt);

    EXPECT_EQ(moe_router_policy_name(MoeRouterPolicy::PreNormScaledSoftmax),
              "pre_norm_scaled_softmax");
    EXPECT_EQ(moe_router_policy_name(MoeRouterPolicy::SoftmaxTopK), "softmax_topk");
    EXPECT_EQ(parse_moe_router_policy("pre_norm_scaled_softmax"),
              MoeRouterPolicy::PreNormScaledSoftmax);
    EXPECT_EQ(parse_moe_router_policy("softmax_topk"), MoeRouterPolicy::SoftmaxTopK);
    EXPECT_EQ(parse_moe_router_policy("invalid"), std::nullopt);
}

TEST(MoeLayoutTest, Int4SymG32ExactBytesAndAlignment) {
    const auto res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 30U,
        .num_experts = 128U,
        .top_k = 8U,
        .hidden_size = 2816U,
        .intermediate_size = 704U,
    });
    ASSERT_TRUE(res.ok()) << res.error;
    const MoeExpertBlobLayout& l = *res.value;

    EXPECT_EQ(l.schema_version, kWarpMoeLayoutVersion);
    EXPECT_EQ(l.codec, WarpCodec::INT4_SYM_G32);
    EXPECT_EQ(l.activation, MoeActivation::GeGlu);
    EXPECT_EQ(l.router_policy, MoeRouterPolicy::PreNormScaledSoftmax);
    EXPECT_TRUE(l.norm_topk_prob);

    EXPECT_EQ(l.planes.gate_codes_offset, 0ULL);
    EXPECT_EQ(l.planes.gate_codes_bytes, 991232ULL);
    EXPECT_EQ(l.planes.up_codes_offset, 991232ULL);
    EXPECT_EQ(l.planes.up_codes_bytes, 991232ULL);
    EXPECT_EQ(l.planes.gate_up_codes_bytes, 1982464ULL);

    EXPECT_EQ(l.planes.gate_scales_offset, 1982464ULL);
    EXPECT_EQ(l.planes.gate_scales_bytes, 123904ULL);
    EXPECT_EQ(l.planes.up_scales_offset, 2106368ULL);
    EXPECT_EQ(l.planes.up_scales_bytes, 123904ULL);
    EXPECT_EQ(l.planes.gate_up_scales_bytes, 247808ULL);

    EXPECT_EQ(l.planes.down_codes_offset, 2230272ULL);
    EXPECT_EQ(l.planes.down_codes_bytes, 991232ULL);
    EXPECT_EQ(l.planes.down_scales_offset, 3221504ULL);
    EXPECT_EQ(l.planes.down_scales_bytes, 123904ULL);

    EXPECT_EQ(l.payload_bytes, 3345408ULL);
    EXPECT_EQ(l.tail_pad_bytes, 1024ULL);
    EXPECT_EQ(l.blob_stride_bytes, 3346432ULL);
    EXPECT_EQ(l.blob_stride_bytes, 817ULL * 4096ULL);
    EXPECT_EQ(l.blob_stride_bytes % kWarpAlign4K, 0ULL);
    EXPECT_EQ(l.total_experts_bytes, 12850298880ULL);
    EXPECT_EQ(l.experts_scales_bytes, 0ULL);

    EXPECT_EQ(l.planes.gate_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.up_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.gate_scales_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.up_scales_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.down_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.down_scales_offset % kWarpPlaneAlign, 0ULL);

    EXPECT_EQ(l.scales_dtype, kWarpInt4ScalesDtype);
    EXPECT_EQ(l.scale_layout, kWarpInt4ScaleLayout);
    EXPECT_EQ(l.codes_layout, kWarpInt4CodesLayout);
    EXPECT_EQ(l.group_size, kWarpInt4GroupSize);
    EXPECT_EQ(l.expert_blob_offset(29U, 127U) + l.blob_stride_bytes, l.total_experts_bytes);
}

TEST(MoeLayoutTest, Nvfp4PlanesExactBytesAndAlignment) {
    const auto res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 40U,
        .num_experts = 256U,
        .top_k = 8U,
        .hidden_size = 2048U,
        .intermediate_size = 512U,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(res.ok()) << res.error;
    const MoeExpertBlobLayout& l = *res.value;

    EXPECT_EQ(l.planes.gate_codes_offset, 0ULL);
    EXPECT_EQ(l.planes.gate_codes_bytes, 524288ULL);
    EXPECT_EQ(l.planes.up_codes_offset, 524288ULL);
    EXPECT_EQ(l.planes.up_codes_bytes, 524288ULL);
    EXPECT_EQ(l.planes.gate_up_codes_bytes, 1048576ULL);

    EXPECT_EQ(l.planes.gate_scales_offset, 1048576ULL);
    EXPECT_EQ(l.planes.gate_scales_bytes, 65536ULL);
    EXPECT_EQ(l.planes.up_scales_offset, 1114112ULL);
    EXPECT_EQ(l.planes.up_scales_bytes, 65536ULL);
    EXPECT_EQ(l.planes.gate_up_scales_bytes, 131072ULL);

    EXPECT_EQ(l.planes.down_codes_offset, 1179648ULL);
    EXPECT_EQ(l.planes.down_codes_bytes, 524288ULL);
    EXPECT_EQ(l.planes.down_scales_offset, 1703936ULL);
    EXPECT_EQ(l.planes.down_scales_bytes, 65536ULL);

    EXPECT_EQ(l.payload_bytes, 1769472ULL);
    EXPECT_EQ(l.tail_pad_bytes, 0ULL);
    EXPECT_EQ(l.blob_stride_bytes, 1769472ULL);
    EXPECT_EQ(l.blob_stride_bytes, 432ULL * 4096ULL);
    EXPECT_EQ(l.blob_stride_bytes % kWarpAlign4K, 0ULL);
    EXPECT_EQ(l.total_experts_bytes, 18119393280ULL);
    EXPECT_EQ(l.experts_scales_bytes, 122880ULL);

    EXPECT_EQ(l.planes.gate_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.up_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.gate_scales_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.up_scales_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.down_codes_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(l.planes.down_scales_offset % kWarpPlaneAlign, 0ULL);

    EXPECT_EQ(l.scales_dtype, kWarpNvfp4ScalesDtype);
    EXPECT_EQ(l.scale_layout, kWarpNvfp4ScaleLayout);
    EXPECT_EQ(l.codes_layout, kWarpNvfp4CodesLayout);
    EXPECT_EQ(l.group_size, kWarpNvfp4GroupSize);
    EXPECT_EQ(l.expert_blob_offset(39U, 255U) + l.blob_stride_bytes, l.total_experts_bytes);
}

TEST(MoeLayoutTest, RejectsInvalidDivisibilityAndParameters) {
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::INT4_SYM_G32,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 0U,
                                             .num_experts = 128U,
                                             .top_k = 8U,
                                             .hidden_size = 2816U,
                                             .intermediate_size = 704U,
                                         })
                     .ok());
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::INT4_SYM_G32,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 30U,
                                             .num_experts = 0U,
                                             .top_k = 8U,
                                             .hidden_size = 2816U,
                                             .intermediate_size = 704U,
                                         })
                     .ok());
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::INT4_SYM_G32,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 30U,
                                             .num_experts = 8U,
                                             .top_k = 9U,
                                             .hidden_size = 2816U,
                                             .intermediate_size = 704U,
                                         })
                     .ok());
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::BF16,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 30U,
                                             .num_experts = 128U,
                                             .top_k = 8U,
                                             .hidden_size = 2816U,
                                             .intermediate_size = 704U,
                                         })
                     .ok());

    // INT4_SYM_G32 requires hidden_size % 64 == 0 and intermediate_size % 64 == 0.
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::INT4_SYM_G32,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 1U,
                                             .num_experts = 16U,
                                             .top_k = 4U,
                                             .hidden_size = 96U,
                                             .intermediate_size = 64U,
                                         })
                     .ok());
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::INT4_SYM_G32,
                                             .activation = MoeActivation::GeGlu,
                                             .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                             .num_layers = 1U,
                                             .num_experts = 16U,
                                             .top_k = 4U,
                                             .hidden_size = 64U,
                                             .intermediate_size = 32U,
                                         })
                     .ok());

    // NVFP4_PLANES requires hidden_size % 128 == 0 and intermediate_size % 128 == 0.
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::NVFP4_PLANES,
                                             .activation = MoeActivation::SwiGlu,
                                             .router_policy = MoeRouterPolicy::SoftmaxTopK,
                                             .num_layers = 1U,
                                             .num_experts = 16U,
                                             .top_k = 4U,
                                             .hidden_size = 192U,
                                             .intermediate_size = 128U,
                                         })
                     .ok());
    EXPECT_FALSE(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                             .codec = WarpCodec::NVFP4_PLANES,
                                             .activation = MoeActivation::SwiGlu,
                                             .router_policy = MoeRouterPolicy::SoftmaxTopK,
                                             .num_layers = 1U,
                                             .num_experts = 16U,
                                             .top_k = 4U,
                                             .hidden_size = 128U,
                                             .intermediate_size = 64U,
                                         })
                     .ok());
}

TEST(MoeLayoutTest, JsonRoundTripAndTamperingRejection) {
    const auto int4_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 30U,
        .num_experts = 128U,
        .top_k = 8U,
        .hidden_size = 2816U,
        .intermediate_size = 704U,
    });
    ASSERT_TRUE(int4_res.ok());
    const std::string int4_json = serialize_moe_layout_json(*int4_res.value);
    const auto parsed_int4 = parse_moe_layout_json(int4_json);
    ASSERT_TRUE(parsed_int4.ok()) << parsed_int4.error;
    EXPECT_EQ(*parsed_int4.value, *int4_res.value);

    const auto nvfp4_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 40U,
        .num_experts = 256U,
        .top_k = 8U,
        .hidden_size = 2048U,
        .intermediate_size = 512U,
        .norm_topk_prob = false,
    });
    ASSERT_TRUE(nvfp4_res.ok());
    const std::string nvfp4_json = serialize_moe_layout_json(*nvfp4_res.value);
    const auto parsed_nvfp4 = parse_moe_layout_json(nvfp4_json);
    ASSERT_TRUE(parsed_nvfp4.ok()) << parsed_nvfp4.error;
    EXPECT_EQ(*parsed_nvfp4.value, *nvfp4_res.value);

    // Negative controls: tamper with stride alignment, sub-plane offset, pad, schema, or metadata.
    EXPECT_FALSE(parse_moe_layout_json(replace_first(int4_json, "\"blob_stride_bytes\": 3346432",
                                                     "\"blob_stride_bytes\": 3345408"))
                     .ok());
    EXPECT_FALSE(parse_moe_layout_json(replace_first(int4_json, "\"down_codes_offset\": 2230272",
                                                     "\"down_codes_offset\": 2230528"))
                     .ok());
    EXPECT_FALSE(parse_moe_layout_json(
                     replace_first(int4_json, "\"tail_pad_bytes\": 1024", "\"tail_pad_bytes\": 0"))
                     .ok());
    EXPECT_FALSE(parse_moe_layout_json(
                     replace_first(int4_json, "\"schema_version\": 1", "\"schema_version\": 2"))
                     .ok());
    EXPECT_FALSE(parse_moe_layout_json(replace_first(nvfp4_json, "\"experts_scales_bytes\": 122880",
                                                     "\"experts_scales_bytes\": 0"))
                     .ok());
    EXPECT_FALSE(parse_moe_layout_json("{not valid json").ok());
}

TEST(MoeProfTest, UniformBinaryRoundTripAndExactHeaderLayout) {
    const auto prof_res = make_uniform_moe_profile(30U, 128U);
    ASSERT_TRUE(prof_res.ok()) << prof_res.error;
    const MoeExpertProfile& prof = *prof_res.value;
    EXPECT_EQ(prof.num_layers, 30U);
    EXPECT_EQ(prof.num_experts, 128U);
    EXPECT_EQ(prof.flags, kWarpMoeProfFlagUniform);
    ASSERT_EQ(prof.frequencies.size(), 30U * 128U);
    EXPECT_FLOAT_EQ(prof.frequencies.front(), 1.0F / 128.0F);
    EXPECT_FLOAT_EQ(prof.frequencies.back(), 1.0F / 128.0F);

    const auto bytes_res = serialize_moe_prof(prof);
    ASSERT_TRUE(bytes_res.ok()) << bytes_res.error;
    const auto& bytes = *bytes_res.value;
    EXPECT_EQ(bytes.size(), sizeof(MoeProfHeader) + (30U * 128U * sizeof(float)));

    MoeProfHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    EXPECT_EQ(hdr.magic, kWarpMoeProfMagic);
    EXPECT_EQ(hdr.version, kWarpMoeProfVersion);
    EXPECT_EQ(hdr.flags, kWarpMoeProfFlagUniform);
    EXPECT_EQ(hdr.num_layers, 30U);
    EXPECT_EQ(hdr.num_experts, 128U);
    EXPECT_EQ(hdr.reserved, 0ULL);

    const auto parsed = parse_moe_prof(bytes, 30U, 128U);
    ASSERT_TRUE(parsed.ok()) << parsed.error;
    EXPECT_EQ(*parsed.value, prof);
}

TEST(MoeProfTest, RejectsCorruptedNaNNegativeAndTruncatedBuffers) {
    MoeExpertProfile custom{
        .num_layers = 2U,
        .num_experts = 4U,
        .flags = 0U,
        .frequencies = {0.5F, 0.25F, 0.25F, 0.0F, 0.1F, 0.2F, 0.3F, 0.4F},
    };
    const auto serialized = serialize_moe_prof(custom);
    ASSERT_TRUE(serialized.ok());
    const std::vector<std::byte>& valid = *serialized.value;
    ASSERT_TRUE(parse_moe_prof(valid, 2U, 4U).ok());

    // Wrong expected dimensions.
    EXPECT_FALSE(parse_moe_prof(valid, 3U, 4U).ok());
    EXPECT_FALSE(parse_moe_prof(valid, 2U, 8U).ok());

    // Truncated and trailing-byte buffers.
    EXPECT_FALSE(parse_moe_prof(std::span<const std::byte>(valid).subspan(0, 16U), 2U, 4U).ok());
    EXPECT_FALSE(
        parse_moe_prof(std::span<const std::byte>(valid).subspan(0, valid.size() - 1U), 2U, 4U)
            .ok());
    auto extra = valid;
    extra.push_back(std::byte{0});
    EXPECT_FALSE(parse_moe_prof(extra, 2U, 4U).ok());

    // Corrupted magic.
    auto bad_magic = valid;
    bad_magic[0] = std::byte{'X'};
    EXPECT_FALSE(parse_moe_prof(bad_magic, 2U, 4U).ok());

    // Corrupted version.
    auto bad_version = valid;
    const uint32_t v2 = 2U;
    std::memcpy(std::span<std::byte>(bad_version)
                    .subspan(offsetof(MoeProfHeader, version), sizeof(v2))
                    .data(),
                &v2, sizeof(v2));
    EXPECT_FALSE(parse_moe_prof(bad_version, 2U, 4U).ok());

    // Unsupported flag bit.
    auto bad_flags = valid;
    const uint32_t f2 = 2U;
    std::memcpy(
        std::span<std::byte>(bad_flags).subspan(offsetof(MoeProfHeader, flags), sizeof(f2)).data(),
        &f2, sizeof(f2));
    EXPECT_FALSE(parse_moe_prof(bad_flags, 2U, 4U).ok());

    // Non-zero reserved field.
    auto bad_reserved = valid;
    const uint64_t r1 = 1ULL;
    std::memcpy(std::span<std::byte>(bad_reserved)
                    .subspan(offsetof(MoeProfHeader, reserved), sizeof(r1))
                    .data(),
                &r1, sizeof(r1));
    EXPECT_FALSE(parse_moe_prof(bad_reserved, 2U, 4U).ok());

    // NaN, +Inf, and negative frequency values.
    for (const float bad_val : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(), -0.001F}) {
        auto corrupted = valid;
        std::memcpy(
            std::span<std::byte>(corrupted).subspan(sizeof(MoeProfHeader), sizeof(bad_val)).data(),
            &bad_val, sizeof(bad_val));
        EXPECT_FALSE(parse_moe_prof(corrupted, 2U, 4U).ok());
    }
}

TEST(MoeProfTest, LoadProfileFileSupportsBinaryAndJsonAndRejectsInvalid) {
    ScopedTempDir tmp;

    MoeExpertProfile expected{
        .num_layers = 2U,
        .num_experts = 4U,
        .flags = 0U,
        .frequencies = {0.4F, 0.3F, 0.2F, 0.1F, 0.0F, 0.5F, 0.5F, 0.0F},
    };
    const auto bin_res = serialize_moe_prof(expected);
    ASSERT_TRUE(bin_res.ok());

    const std::filesystem::path bin_path = tmp.path / "sample.prof";
    {
        std::ofstream out(bin_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bin_res.value->data()),
                  static_cast<std::streamsize>(bin_res.value->size()));
    }
    const auto loaded_bin = load_moe_profile_file(bin_path, 2U, 4U);
    ASSERT_TRUE(loaded_bin.ok()) << loaded_bin.error;
    EXPECT_EQ(*loaded_bin.value, expected);

    const std::filesystem::path json_path = tmp.path / "sample.json";
    {
        std::ofstream out(json_path, std::ios::trunc);
        out << R"({"num_layers": 2, "num_experts": 4, )"
            << R"("frequencies": [[0.4, 0.3, 0.2, 0.1], [0.0, 0.5, 0.5, 0.0]]})";
    }
    const auto loaded_json = load_moe_profile_file(json_path, 2U, 4U);
    ASSERT_TRUE(loaded_json.ok()) << loaded_json.error;
    EXPECT_EQ(*loaded_json.value, expected);

    const std::filesystem::path bad_json_path = tmp.path / "negative.json";
    {
        std::ofstream out(bad_json_path, std::ios::trunc);
        out << R"({"num_layers": 2, "num_experts": 4, )"
            << R"("frequencies": [[0.4, -0.1, 0.2, 0.1], [0.0, 0.5, 0.5, 0.0]]})";
    }
    EXPECT_FALSE(load_moe_profile_file(bad_json_path, 2U, 4U).ok());
    EXPECT_FALSE(load_moe_profile_file(tmp.path / "missing.prof", 2U, 4U).ok());
    EXPECT_FALSE(load_moe_profile_file(tmp.path, 2U, 4U).ok());
}

} // namespace
} // namespace warp
