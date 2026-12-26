#pragma once

#include "warp/result.hpp"
#include "warp/warp_format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace warp {

inline constexpr uint32_t kWarpMoeLayoutVersion = 1U;
inline constexpr uint32_t kWarpMoeProfVersion = 1U;
inline constexpr std::array<char, 8> kWarpMoeProfMagic = {'W', 'A', 'R', 'P', 'P', 'R', 'O', 'F'};
inline constexpr uint32_t kWarpMoeProfFlagUniform = 1U;
inline constexpr uint32_t kWarpMoeNvfp4GlobalScalesPerExpert = 3U;

inline constexpr std::string_view kSectionExperts = "experts";
inline constexpr std::string_view kSectionExpertsLayout = "experts.layout";
inline constexpr std::string_view kSectionExpertsScales = "experts.scales";
inline constexpr std::string_view kSectionExpertsProf = "experts.prof";

enum class MoeActivation : uint8_t {
    GeGlu = 0U,
    SwiGlu = 1U,
};

[[nodiscard]] constexpr std::string_view moe_activation_name(MoeActivation activation) noexcept {
    using enum MoeActivation;
    switch (activation) {
    case GeGlu:
        return "geglu";
    case SwiGlu:
        return "swiglu";
    }
    return "";
}

[[nodiscard]] std::optional<MoeActivation> parse_moe_activation(std::string_view name) noexcept;

enum class MoeRouterPolicy : uint8_t {
    PreNormScaledSoftmax = 0U,
    SoftmaxTopK = 1U,
};

[[nodiscard]] constexpr std::string_view moe_router_policy_name(MoeRouterPolicy policy) noexcept {
    using enum MoeRouterPolicy;
    switch (policy) {
    case PreNormScaledSoftmax:
        return "pre_norm_scaled_softmax";
    case SoftmaxTopK:
        return "softmax_topk";
    }
    return "";
}

[[nodiscard]] std::optional<MoeRouterPolicy>
parse_moe_router_policy(std::string_view name) noexcept;

struct MoeBlobLayoutSpec {
    WarpCodec codec = WarpCodec::INT4_SYM_G32;
    MoeActivation activation = MoeActivation::GeGlu;
    MoeRouterPolicy router_policy = MoeRouterPolicy::PreNormScaledSoftmax;
    uint32_t num_layers = 0U;
    uint32_t num_experts = 0U;
    uint32_t top_k = 0U;
    uint32_t hidden_size = 0U;
    uint32_t intermediate_size = 0U;
    bool norm_topk_prob = true;
};

struct MoeExpertPlanes {
    uint64_t gate_codes_offset = 0ULL;
    uint64_t gate_codes_bytes = 0ULL;
    uint64_t up_codes_offset = 0ULL;
    uint64_t up_codes_bytes = 0ULL;
    uint64_t gate_up_codes_bytes = 0ULL;

    uint64_t gate_scales_offset = 0ULL;
    uint64_t gate_scales_bytes = 0ULL;
    uint64_t up_scales_offset = 0ULL;
    uint64_t up_scales_bytes = 0ULL;
    uint64_t gate_up_scales_bytes = 0ULL;

    uint64_t down_codes_offset = 0ULL;
    uint64_t down_codes_bytes = 0ULL;
    uint64_t down_scales_offset = 0ULL;
    uint64_t down_scales_bytes = 0ULL;

    [[nodiscard]] bool operator==(const MoeExpertPlanes&) const = default;
};

struct MoeExpertBlobLayout {
    uint32_t schema_version = kWarpMoeLayoutVersion;
    WarpCodec codec = WarpCodec::INT4_SYM_G32;
    MoeActivation activation = MoeActivation::GeGlu;
    MoeRouterPolicy router_policy = MoeRouterPolicy::PreNormScaledSoftmax;
    uint32_t num_layers = 0U;
    uint32_t num_experts = 0U;
    uint32_t top_k = 0U;
    uint32_t hidden_size = 0U;
    uint32_t intermediate_size = 0U;
    bool norm_topk_prob = true;

    MoeExpertPlanes planes{};

    uint64_t payload_bytes = 0ULL;
    uint64_t tail_pad_bytes = 0ULL;
    uint64_t blob_stride_bytes = 0ULL;
    uint64_t total_experts_bytes = 0ULL;
    uint64_t experts_scales_bytes = 0ULL;

    std::string scales_dtype;
    std::string scale_layout;
    std::string codes_layout;
    uint32_t group_size = 0U;

    [[nodiscard]] constexpr uint64_t expert_blob_offset(uint32_t layer,
                                                        uint32_t expert) const noexcept {
        return ((static_cast<uint64_t>(layer) * static_cast<uint64_t>(num_experts)) +
                static_cast<uint64_t>(expert)) *
               blob_stride_bytes;
    }

    [[nodiscard]] bool operator==(const MoeExpertBlobLayout&) const = default;
};

[[nodiscard]] Result<MoeExpertBlobLayout> compute_moe_blob_layout(const MoeBlobLayoutSpec& spec);

[[nodiscard]] std::string serialize_moe_layout_json(const MoeExpertBlobLayout& layout);
[[nodiscard]] Result<MoeExpertBlobLayout> parse_moe_layout_json(std::string_view json_text);

// Binary experts.prof header (32 bytes) followed by num_layers * num_experts IEEE-754 float32
// expert frequencies in row-major [layer][expert] order.
struct MoeProfHeader {
    std::array<char, 8> magic;
    uint32_t version;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t num_experts;
    uint64_t reserved;
};

static_assert(std::is_trivially_copyable_v<MoeProfHeader>);
static_assert(sizeof(MoeProfHeader) == 32U);
static_assert(offsetof(MoeProfHeader, magic) == 0U);
static_assert(offsetof(MoeProfHeader, version) == 8U);
static_assert(offsetof(MoeProfHeader, flags) == 12U);
static_assert(offsetof(MoeProfHeader, num_layers) == 16U);
static_assert(offsetof(MoeProfHeader, num_experts) == 20U);
static_assert(offsetof(MoeProfHeader, reserved) == 24U);

struct MoeExpertProfile {
    uint32_t num_layers = 0U;
    uint32_t num_experts = 0U;
    uint32_t flags = 0U;
    std::vector<float> frequencies;

    [[nodiscard]] bool operator==(const MoeExpertProfile&) const = default;
};

[[nodiscard]] Result<MoeExpertProfile> make_uniform_moe_profile(uint32_t num_layers,
                                                                uint32_t num_experts);

[[nodiscard]] Result<std::vector<std::byte>> serialize_moe_prof(const MoeExpertProfile& profile);

[[nodiscard]] Result<MoeExpertProfile> parse_moe_prof(std::span<const std::byte> bytes,
                                                      uint32_t expected_layers,
                                                      uint32_t expected_experts);

// Loads either raw binary WARPPROF (.prof) or JSON {"num_layers", "num_experts", "frequencies"}
// into a validated MoeExpertProfile.
[[nodiscard]] Result<MoeExpertProfile> load_moe_profile_file(const std::filesystem::path& path,
                                                             uint32_t expected_layers,
                                                             uint32_t expected_experts);

} // namespace warp
