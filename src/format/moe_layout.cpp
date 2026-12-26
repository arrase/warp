#include "warp/moe_layout.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <sys/stat.h>

namespace warp {

namespace {

using detail::checked_add_u64;
using detail::checked_mul_u64;
using detail::checked_round_up_u64;
using detail::parse_u64;
using detail::read_exact_pread;
using detail::ScopedFd;

bool read_required_u64(const nlohmann::json& doc, std::string_view key, uint64_t& out) {
    const auto it = doc.find(key);
    return it != doc.end() && parse_u64(*it, out);
}

bool read_required_u32(const nlohmann::json& doc, std::string_view key, uint32_t& out) {
    uint64_t raw = 0ULL;
    if (!read_required_u64(doc, key, raw) || raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_required_string(const nlohmann::json& doc, std::string_view key, std::string& out) {
    const auto it = doc.find(key);
    if (it == doc.end() || !it->is_string()) {
        return false;
    }
    out = it->get<std::string>();
    return true;
}

bool read_required_bool(const nlohmann::json& doc, std::string_view key, bool& out) {
    const auto it = doc.find(key);
    if (it == doc.end() || !it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

bool parse_non_negative_f32(const nlohmann::json& value, float& out) {
    if (value.is_boolean() || !value.is_number()) {
        return false;
    }
    const double d = value.get<double>();
    if (!std::isfinite(d) || d < 0.0) {
        return false;
    }
    const auto f = static_cast<float>(d);
    if (!std::isfinite(f) || f < 0.0F) {
        return false;
    }
    out = f;
    return true;
}

Result<bool> populate_int4_planes(MoeExpertBlobLayout& layout) {
    const uint64_t h = layout.hidden_size;
    const uint64_t inter = layout.intermediate_size;
    if ((h % kWarpInt4ScaleTileN) != 0ULL || (inter % kWarpInt4ScaleTileN) != 0ULL) {
        return Result<bool>::failure(
            "INT4_SYM_G32 MoE layout requires hidden_size % 64 == 0 and intermediate_size % 64 == "
            "0");
    }

    uint64_t gate_codes = 0ULL;
    uint64_t gate_scales = 0ULL;
    uint64_t down_codes = 0ULL;
    uint64_t down_scales = 0ULL;
    if (!checked_mul_u64(inter, h / 2ULL, gate_codes) ||
        !checked_mul_u64(inter, (h / kWarpInt4GroupSize) * sizeof(uint16_t), gate_scales) ||
        !checked_mul_u64(h, inter / 2ULL, down_codes) ||
        !checked_mul_u64(h, (inter / kWarpInt4GroupSize) * sizeof(uint16_t), down_scales)) {
        return Result<bool>::failure("INT4_SYM_G32 MoE plane byte calculation overflow");
    }

    layout.planes.gate_codes_bytes = gate_codes;
    layout.planes.up_codes_bytes = gate_codes;
    layout.planes.gate_scales_bytes = gate_scales;
    layout.planes.up_scales_bytes = gate_scales;
    layout.planes.down_codes_bytes = down_codes;
    layout.planes.down_scales_bytes = down_scales;
    layout.scales_dtype = std::string(kWarpInt4ScalesDtype);
    layout.scale_layout = std::string(kWarpInt4ScaleLayout);
    layout.codes_layout = std::string(kWarpInt4CodesLayout);
    layout.group_size = kWarpInt4GroupSize;
    return Result<bool>::success(true);
}

Result<bool> populate_nvfp4_planes(MoeExpertBlobLayout& layout) {
    const uint64_t h = layout.hidden_size;
    const uint64_t inter = layout.intermediate_size;
    if ((h % kWarpNvfp4MinN) != 0ULL || (inter % kWarpNvfp4MinN) != 0ULL) {
        return Result<bool>::failure(
            "NVFP4_PLANES MoE layout requires hidden_size % 128 == 0 and intermediate_size % 128 "
            "== 0");
    }

    const uint64_t gate_codes = warp_nvfp4_codes_bytes(inter, h);
    const uint64_t gate_scales = warp_nvfp4_scale_bytes(inter, h);
    const uint64_t down_codes = warp_nvfp4_codes_bytes(h, inter);
    const uint64_t down_scales = warp_nvfp4_scale_bytes(h, inter);
    if (gate_codes == 0ULL || gate_scales == 0ULL || down_codes == 0ULL || down_scales == 0ULL) {
        return Result<bool>::failure("NVFP4_PLANES MoE plane byte calculation overflow");
    }

    layout.planes.gate_codes_bytes = gate_codes;
    layout.planes.up_codes_bytes = gate_codes;
    layout.planes.gate_scales_bytes = gate_scales;
    layout.planes.up_scales_bytes = gate_scales;
    layout.planes.down_codes_bytes = down_codes;
    layout.planes.down_scales_bytes = down_scales;
    layout.scales_dtype = std::string(kWarpNvfp4ScalesDtype);
    layout.scale_layout = std::string(kWarpNvfp4ScaleLayout);
    layout.codes_layout = std::string(kWarpNvfp4CodesLayout);
    layout.group_size = kWarpNvfp4GroupSize;
    return Result<bool>::success(true);
}

Result<bool> validate_profile_values(const MoeExpertProfile& profile) {
    if (profile.num_layers == 0U || profile.num_experts == 0U) {
        return Result<bool>::failure("experts.prof num_layers and num_experts must be positive");
    }
    if ((profile.flags & ~kWarpMoeProfFlagUniform) != 0U) {
        return Result<bool>::failure(
            std::format("experts.prof has unsupported flags: 0x{:08X}", profile.flags));
    }
    uint64_t expected_count = 0ULL;
    if (!checked_mul_u64(profile.num_layers, profile.num_experts, expected_count)) {
        return Result<bool>::failure("experts.prof element count overflow");
    }
    if (profile.frequencies.size() != expected_count) {
        return Result<bool>::failure(
            std::format("experts.prof frequencies size ({}) != num_layers * num_experts ({})",
                        profile.frequencies.size(), expected_count));
    }
    for (size_t i = 0; i < profile.frequencies.size(); ++i) {
        const float val = profile.frequencies[i];
        if (!std::isfinite(val) || val < 0.0F) {
            return Result<bool>::failure(
                std::format("experts.prof frequency[{}] must be finite and >= 0", i));
        }
    }
    return Result<bool>::success(true);
}

Result<MoeExpertProfile> parse_moe_prof_json(std::string_view json_text, uint32_t expected_layers,
                                             uint32_t expected_experts) {
    const nlohmann::json doc = nlohmann::json::parse(json_text, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return Result<MoeExpertProfile>::failure("malformed MoE profile JSON");
    }

    uint32_t num_layers = 0U;
    uint32_t num_experts = 0U;
    if (!read_required_u32(doc, "num_layers", num_layers) ||
        !read_required_u32(doc, "num_experts", num_experts)) {
        return Result<MoeExpertProfile>::failure(
            "MoE profile JSON missing valid num_layers or num_experts");
    }
    if (num_layers != expected_layers || num_experts != expected_experts) {
        return Result<MoeExpertProfile>::failure(
            std::format("MoE profile JSON shape [{}x{}] != expected [{}x{}]", num_layers,
                        num_experts, expected_layers, expected_experts));
    }

    uint32_t flags = 0U;
    if (const auto uni_it = doc.find("uniform"); uni_it != doc.end()) {
        if (!uni_it->is_boolean()) {
            return Result<MoeExpertProfile>::failure("MoE profile JSON 'uniform' must be boolean");
        }
        if (uni_it->get<bool>()) {
            flags |= kWarpMoeProfFlagUniform;
        }
    }

    const auto freq_it = doc.find("frequencies");
    if (freq_it == doc.end() || !freq_it->is_array() || freq_it->size() != num_layers) {
        return Result<MoeExpertProfile>::failure(
            "MoE profile JSON 'frequencies' must be a 2D array of length num_layers");
    }

    uint64_t total_elems = 0ULL;
    if (!checked_mul_u64(num_layers, num_experts, total_elems) ||
        total_elems > std::numeric_limits<size_t>::max()) {
        return Result<MoeExpertProfile>::failure("MoE profile JSON element count overflow");
    }

    MoeExpertProfile profile;
    profile.num_layers = num_layers;
    profile.num_experts = num_experts;
    profile.flags = flags;
    profile.frequencies.reserve(static_cast<size_t>(total_elems));

    for (uint32_t layer = 0U; layer < num_layers; ++layer) {
        const nlohmann::json& row = (*freq_it)[layer];
        if (!row.is_array() || row.size() != num_experts) {
            return Result<MoeExpertProfile>::failure(std::format(
                "MoE profile JSON frequencies[{}] must have length {}", layer, num_experts));
        }
        for (uint32_t expert = 0U; expert < num_experts; ++expert) {
            float val = 0.0F;
            if (!parse_non_negative_f32(row[expert], val)) {
                return Result<MoeExpertProfile>::failure(std::format(
                    "MoE profile JSON frequencies[{}][{}] must be finite and >= 0", layer, expert));
            }
            profile.frequencies.push_back(val);
        }
    }

    return Result<MoeExpertProfile>::success(std::move(profile));
}

} // namespace

std::optional<MoeActivation> parse_moe_activation(std::string_view name) noexcept {
    if (name == "geglu") {
        return MoeActivation::GeGlu;
    }
    if (name == "swiglu") {
        return MoeActivation::SwiGlu;
    }
    return std::nullopt;
}

std::optional<MoeRouterPolicy> parse_moe_router_policy(std::string_view name) noexcept {
    if (name == "pre_norm_scaled_softmax") {
        return MoeRouterPolicy::PreNormScaledSoftmax;
    }
    if (name == "softmax_topk") {
        return MoeRouterPolicy::SoftmaxTopK;
    }
    return std::nullopt;
}

Result<MoeExpertBlobLayout> compute_moe_blob_layout(const MoeBlobLayoutSpec& spec) {
    if (spec.num_layers == 0U || spec.num_experts == 0U || spec.top_k == 0U ||
        spec.top_k > spec.num_experts) {
        return Result<MoeExpertBlobLayout>::failure(
            "MoE layout requires num_layers > 0, num_experts > 0, and 1 <= top_k <= num_experts");
    }
    if (spec.hidden_size == 0U || spec.intermediate_size == 0U) {
        return Result<MoeExpertBlobLayout>::failure(
            "MoE layout requires positive hidden_size and intermediate_size");
    }
    if (moe_activation_name(spec.activation).empty()) {
        return Result<MoeExpertBlobLayout>::failure("unsupported MoE activation");
    }
    if (moe_router_policy_name(spec.router_policy).empty()) {
        return Result<MoeExpertBlobLayout>::failure("unsupported MoE router policy");
    }

    MoeExpertBlobLayout layout;
    layout.schema_version = kWarpMoeLayoutVersion;
    layout.codec = spec.codec;
    layout.activation = spec.activation;
    layout.router_policy = spec.router_policy;
    layout.num_layers = spec.num_layers;
    layout.num_experts = spec.num_experts;
    layout.top_k = spec.top_k;
    layout.hidden_size = spec.hidden_size;
    layout.intermediate_size = spec.intermediate_size;
    layout.norm_topk_prob = spec.norm_topk_prob;

    if (spec.codec == WarpCodec::INT4_SYM_G32) {
        if (auto ok = populate_int4_planes(layout); !ok.ok()) {
            return Result<MoeExpertBlobLayout>::failure(std::move(ok.error));
        }
    } else if (spec.codec == WarpCodec::NVFP4_PLANES) {
        if (auto ok = populate_nvfp4_planes(layout); !ok.ok()) {
            return Result<MoeExpertBlobLayout>::failure(std::move(ok.error));
        }
    } else {
        return Result<MoeExpertBlobLayout>::failure(
            "MoE blob layout supports only INT4_SYM_G32 and NVFP4_PLANES codecs");
    }

    MoeExpertPlanes& planes = layout.planes;
    planes.gate_codes_offset = 0ULL;
    planes.up_codes_offset = planes.gate_codes_bytes;
    if (!checked_add_u64(planes.gate_codes_bytes, planes.up_codes_bytes,
                         planes.gate_up_codes_bytes) ||
        !checked_add_u64(planes.gate_up_codes_bytes, 0ULL, planes.gate_scales_offset) ||
        !checked_add_u64(planes.gate_scales_offset, planes.gate_scales_bytes,
                         planes.up_scales_offset) ||
        !checked_add_u64(planes.gate_scales_bytes, planes.up_scales_bytes,
                         planes.gate_up_scales_bytes) ||
        !checked_add_u64(planes.gate_scales_offset, planes.gate_up_scales_bytes,
                         planes.down_codes_offset) ||
        !checked_add_u64(planes.down_codes_offset, planes.down_codes_bytes,
                         planes.down_scales_offset) ||
        !checked_add_u64(planes.down_scales_offset, planes.down_scales_bytes,
                         layout.payload_bytes) ||
        !checked_round_up_u64(layout.payload_bytes, kWarpAlign4K, layout.blob_stride_bytes)) {
        return Result<MoeExpertBlobLayout>::failure("MoE blob offset calculation overflow");
    }
    layout.tail_pad_bytes = layout.blob_stride_bytes - layout.payload_bytes;

    uint64_t total_expert_count = 0ULL;
    if (!checked_mul_u64(spec.num_layers, spec.num_experts, total_expert_count) ||
        !checked_mul_u64(total_expert_count, layout.blob_stride_bytes,
                         layout.total_experts_bytes)) {
        return Result<MoeExpertBlobLayout>::failure("MoE total_experts_bytes overflow");
    }

    if (spec.codec == WarpCodec::NVFP4_PLANES) {
        constexpr uint64_t kBytesPerExpertScales =
            static_cast<uint64_t>(kWarpMoeNvfp4GlobalScalesPerExpert) * sizeof(float);
        if (!checked_mul_u64(total_expert_count, kBytesPerExpertScales,
                             layout.experts_scales_bytes)) {
            return Result<MoeExpertBlobLayout>::failure("MoE experts_scales_bytes overflow");
        }
    } else {
        layout.experts_scales_bytes = 0ULL;
    }

    return Result<MoeExpertBlobLayout>::success(std::move(layout));
}

std::string serialize_moe_layout_json(const MoeExpertBlobLayout& layout) {
    const MoeExpertPlanes& planes = layout.planes;
    const nlohmann::json doc{
        {"schema_version", layout.schema_version},
        {"codec", warp_codec_name(layout.codec)},
        {"activation", moe_activation_name(layout.activation)},
        {"router_policy", moe_router_policy_name(layout.router_policy)},
        {"num_layers", layout.num_layers},
        {"num_experts", layout.num_experts},
        {"top_k", layout.top_k},
        {"hidden_size", layout.hidden_size},
        {"intermediate_size", layout.intermediate_size},
        {"norm_topk_prob", layout.norm_topk_prob},
        {"gate_codes_offset", planes.gate_codes_offset},
        {"gate_codes_bytes", planes.gate_codes_bytes},
        {"up_codes_offset", planes.up_codes_offset},
        {"up_codes_bytes", planes.up_codes_bytes},
        {"gate_up_codes_bytes", planes.gate_up_codes_bytes},
        {"gate_scales_offset", planes.gate_scales_offset},
        {"gate_scales_bytes", planes.gate_scales_bytes},
        {"up_scales_offset", planes.up_scales_offset},
        {"up_scales_bytes", planes.up_scales_bytes},
        {"gate_up_scales_bytes", planes.gate_up_scales_bytes},
        {"down_codes_offset", planes.down_codes_offset},
        {"down_codes_bytes", planes.down_codes_bytes},
        {"down_scales_offset", planes.down_scales_offset},
        {"down_scales_bytes", planes.down_scales_bytes},
        {"payload_bytes", layout.payload_bytes},
        {"tail_pad_bytes", layout.tail_pad_bytes},
        {"blob_stride_bytes", layout.blob_stride_bytes},
        {"total_experts_bytes", layout.total_experts_bytes},
        {"experts_scales_bytes", layout.experts_scales_bytes},
        {"scales_dtype", layout.scales_dtype},
        {"scale_layout", layout.scale_layout},
        {"codes_layout", layout.codes_layout},
        {"group_size", layout.group_size},
    };
    return doc.dump(2) + "\n";
}

Result<MoeExpertBlobLayout> parse_moe_layout_json(std::string_view json_text) {
    const nlohmann::json doc = nlohmann::json::parse(json_text, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return Result<MoeExpertBlobLayout>::failure("malformed experts.layout JSON");
    }

    MoeExpertBlobLayout parsed;
    std::string codec_str;
    std::string activation_str;
    std::string router_policy_str;

    if (const bool header_ok =
            read_required_u32(doc, "schema_version", parsed.schema_version) &&
            read_required_string(doc, "codec", codec_str) &&
            read_required_string(doc, "activation", activation_str) &&
            read_required_string(doc, "router_policy", router_policy_str) &&
            read_required_u32(doc, "num_layers", parsed.num_layers) &&
            read_required_u32(doc, "num_experts", parsed.num_experts) &&
            read_required_u32(doc, "top_k", parsed.top_k) &&
            read_required_u32(doc, "hidden_size", parsed.hidden_size) &&
            read_required_u32(doc, "intermediate_size", parsed.intermediate_size) &&
            read_required_bool(doc, "norm_topk_prob", parsed.norm_topk_prob);
        !header_ok) {
        return Result<MoeExpertBlobLayout>::failure(
            "experts.layout JSON missing or invalid header fields");
    }
    if (parsed.schema_version != kWarpMoeLayoutVersion) {
        return Result<MoeExpertBlobLayout>::failure(
            std::format("unsupported experts.layout schema_version: {}", parsed.schema_version));
    }

    const auto codec = parse_warp_codec(codec_str);
    const auto activation = parse_moe_activation(activation_str);
    const auto router_policy = parse_moe_router_policy(router_policy_str);
    if (!codec.has_value() || !activation.has_value() || !router_policy.has_value()) {
        return Result<MoeExpertBlobLayout>::failure(
            "experts.layout JSON contains unsupported codec, activation, or router_policy");
    }
    parsed.codec = *codec;
    parsed.activation = *activation;
    parsed.router_policy = *router_policy;

    if (const bool offsets_ok =
            read_required_u64(doc, "gate_codes_offset", parsed.planes.gate_codes_offset) &&
            read_required_u64(doc, "gate_codes_bytes", parsed.planes.gate_codes_bytes) &&
            read_required_u64(doc, "up_codes_offset", parsed.planes.up_codes_offset) &&
            read_required_u64(doc, "up_codes_bytes", parsed.planes.up_codes_bytes) &&
            read_required_u64(doc, "gate_up_codes_bytes", parsed.planes.gate_up_codes_bytes) &&
            read_required_u64(doc, "gate_scales_offset", parsed.planes.gate_scales_offset) &&
            read_required_u64(doc, "gate_scales_bytes", parsed.planes.gate_scales_bytes) &&
            read_required_u64(doc, "up_scales_offset", parsed.planes.up_scales_offset) &&
            read_required_u64(doc, "up_scales_bytes", parsed.planes.up_scales_bytes) &&
            read_required_u64(doc, "gate_up_scales_bytes", parsed.planes.gate_up_scales_bytes) &&
            read_required_u64(doc, "down_codes_offset", parsed.planes.down_codes_offset) &&
            read_required_u64(doc, "down_codes_bytes", parsed.planes.down_codes_bytes) &&
            read_required_u64(doc, "down_scales_offset", parsed.planes.down_scales_offset) &&
            read_required_u64(doc, "down_scales_bytes", parsed.planes.down_scales_bytes) &&
            read_required_u64(doc, "payload_bytes", parsed.payload_bytes) &&
            read_required_u64(doc, "tail_pad_bytes", parsed.tail_pad_bytes) &&
            read_required_u64(doc, "blob_stride_bytes", parsed.blob_stride_bytes) &&
            read_required_u64(doc, "total_experts_bytes", parsed.total_experts_bytes) &&
            read_required_u64(doc, "experts_scales_bytes", parsed.experts_scales_bytes) &&
            read_required_string(doc, "scales_dtype", parsed.scales_dtype) &&
            read_required_string(doc, "scale_layout", parsed.scale_layout) &&
            read_required_string(doc, "codes_layout", parsed.codes_layout) &&
            read_required_u32(doc, "group_size", parsed.group_size);
        !offsets_ok) {
        return Result<MoeExpertBlobLayout>::failure(
            "experts.layout JSON missing or invalid offset/metadata fields");
    }

    if ((parsed.blob_stride_bytes % kWarpAlign4K) != 0ULL) {
        return Result<MoeExpertBlobLayout>::failure(
            "experts.layout blob_stride_bytes must be a multiple of 4096");
    }

    auto expected_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = parsed.codec,
        .activation = parsed.activation,
        .router_policy = parsed.router_policy,
        .num_layers = parsed.num_layers,
        .num_experts = parsed.num_experts,
        .top_k = parsed.top_k,
        .hidden_size = parsed.hidden_size,
        .intermediate_size = parsed.intermediate_size,
        .norm_topk_prob = parsed.norm_topk_prob,
    });
    if (!expected_res.ok()) {
        return Result<MoeExpertBlobLayout>::failure(std::move(expected_res.error));
    }

    if (parsed != *expected_res.value) {
        return Result<MoeExpertBlobLayout>::failure(
            "experts.layout JSON fields do not match canonical computed layout");
    }

    return Result<MoeExpertBlobLayout>::success(std::move(parsed));
}

Result<MoeExpertProfile> make_uniform_moe_profile(uint32_t num_layers, uint32_t num_experts) {
    if (num_layers == 0U || num_experts == 0U) {
        return Result<MoeExpertProfile>::failure(
            "uniform MoE profile requires num_layers > 0 and num_experts > 0");
    }
    uint64_t total_elems = 0ULL;
    if (!checked_mul_u64(num_layers, num_experts, total_elems) ||
        total_elems > std::numeric_limits<size_t>::max()) {
        return Result<MoeExpertProfile>::failure("uniform MoE profile element count overflow");
    }

    MoeExpertProfile profile;
    profile.num_layers = num_layers;
    profile.num_experts = num_experts;
    profile.flags = kWarpMoeProfFlagUniform;
    profile.frequencies.assign(static_cast<size_t>(total_elems),
                               1.0F / static_cast<float>(num_experts));
    return Result<MoeExpertProfile>::success(std::move(profile));
}

Result<std::vector<std::byte>> serialize_moe_prof(const MoeExpertProfile& profile) {
    if (auto valid = validate_profile_values(profile); !valid.ok()) {
        return Result<std::vector<std::byte>>::failure(std::move(valid.error));
    }

    uint64_t payload_bytes = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul_u64(profile.frequencies.size(), sizeof(float), payload_bytes) ||
        !checked_add_u64(sizeof(MoeProfHeader), payload_bytes, total_bytes) ||
        total_bytes > std::numeric_limits<size_t>::max()) {
        return Result<std::vector<std::byte>>::failure("experts.prof byte length overflow");
    }

    const MoeProfHeader header{
        .magic = kWarpMoeProfMagic,
        .version = kWarpMoeProfVersion,
        .flags = profile.flags,
        .num_layers = profile.num_layers,
        .num_experts = profile.num_experts,
        .reserved = 0ULL,
    };

    std::vector<std::byte> out(static_cast<size_t>(total_bytes));
    const std::span<std::byte> out_span(out);
    std::memcpy(out_span.data(), &header, sizeof(header));
    std::memcpy(out_span.subspan(sizeof(header), static_cast<size_t>(payload_bytes)).data(),
                profile.frequencies.data(), static_cast<size_t>(payload_bytes));
    return Result<std::vector<std::byte>>::success(std::move(out));
}

Result<MoeExpertProfile> parse_moe_prof(std::span<const std::byte> bytes, uint32_t expected_layers,
                                        uint32_t expected_experts) {
    if (expected_layers == 0U || expected_experts == 0U) {
        return Result<MoeExpertProfile>::failure(
            "expected_layers and expected_experts must be positive");
    }
    if (bytes.size() < sizeof(MoeProfHeader)) {
        return Result<MoeExpertProfile>::failure("experts.prof buffer smaller than 32-byte header");
    }

    MoeProfHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));

    if (header.magic != kWarpMoeProfMagic) {
        return Result<MoeExpertProfile>::failure("invalid experts.prof magic bytes");
    }
    if (header.version != kWarpMoeProfVersion) {
        return Result<MoeExpertProfile>::failure(
            std::format("unsupported experts.prof version: {}", header.version));
    }
    if ((header.flags & ~kWarpMoeProfFlagUniform) != 0U) {
        return Result<MoeExpertProfile>::failure(
            std::format("unsupported experts.prof flags: 0x{:08X}", header.flags));
    }
    if (header.reserved != 0ULL) {
        return Result<MoeExpertProfile>::failure("non-zero reserved field in experts.prof header");
    }
    if (header.num_layers != expected_layers || header.num_experts != expected_experts) {
        return Result<MoeExpertProfile>::failure(
            std::format("experts.prof shape [{}x{}] != expected [{}x{}]", header.num_layers,
                        header.num_experts, expected_layers, expected_experts));
    }

    uint64_t expected_count = 0ULL;
    uint64_t payload_bytes = 0ULL;
    uint64_t expected_total_bytes = 0ULL;
    if (!checked_mul_u64(expected_layers, expected_experts, expected_count) ||
        !checked_mul_u64(expected_count, sizeof(float), payload_bytes) ||
        !checked_add_u64(sizeof(MoeProfHeader), payload_bytes, expected_total_bytes)) {
        return Result<MoeExpertProfile>::failure("experts.prof expected byte length overflow");
    }
    if (bytes.size() != expected_total_bytes) {
        return Result<MoeExpertProfile>::failure(std::format(
            "experts.prof byte size ({}) != expected ({})", bytes.size(), expected_total_bytes));
    }

    MoeExpertProfile profile;
    profile.num_layers = header.num_layers;
    profile.num_experts = header.num_experts;
    profile.flags = header.flags;
    profile.frequencies.resize(static_cast<size_t>(expected_count));
    std::memcpy(profile.frequencies.data(),
                bytes.subspan(sizeof(MoeProfHeader), static_cast<size_t>(payload_bytes)).data(),
                static_cast<size_t>(payload_bytes));

    if (auto valid = validate_profile_values(profile); !valid.ok()) {
        return Result<MoeExpertProfile>::failure(std::move(valid.error));
    }
    return Result<MoeExpertProfile>::success(std::move(profile));
}

Result<MoeExpertProfile> load_moe_profile_file(const std::filesystem::path& path,
                                               uint32_t expected_layers,
                                               uint32_t expected_experts) {
    if (expected_layers == 0U || expected_experts == 0U) {
        return Result<MoeExpertProfile>::failure(
            "expected_layers and expected_experts must be positive");
    }

    int fd = -1;
    do {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return Result<MoeExpertProfile>::failure("failed to open MoE profile file: " +
                                                 path.string());
    }
    const ScopedFd guard(fd);

    struct stat st{};
    if (::fstat(guard.get(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return Result<MoeExpertProfile>::failure("MoE profile path is not a regular file: " +
                                                 path.string());
    }
    if (st.st_size <= 0 || std::cmp_greater(st.st_size, detail::kMaxWarpTextSectionBytes)) {
        return Result<MoeExpertProfile>::failure("MoE profile file size out of allowed bounds: " +
                                                 path.string());
    }

    const auto file_bytes = static_cast<size_t>(st.st_size);
    std::vector<std::byte> raw(file_bytes);
    if (int read_err = 0; !read_exact_pread(guard.get(), raw.data(), file_bytes, 0ULL, read_err)) {
        return Result<MoeExpertProfile>::failure("failed to read MoE profile file: " +
                                                 path.string());
    }

    if (raw.size() >= kWarpMoeProfMagic.size() &&
        std::memcmp(raw.data(), kWarpMoeProfMagic.data(), kWarpMoeProfMagic.size()) == 0) {
        return parse_moe_prof(raw, expected_layers, expected_experts);
    }

    std::string text(file_bytes, '\0');
    std::memcpy(text.data(), raw.data(), file_bytes);
    return parse_moe_prof_json(text, expected_layers, expected_experts);
}

} // namespace warp
