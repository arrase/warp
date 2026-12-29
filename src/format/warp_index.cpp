#include "warp/warp_format.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <cmath>
#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_set>

namespace warp {

namespace {

using detail::checked_mul_u64;
using detail::parse_u64;

constexpr uint32_t kTensorIndexSchemaVersion = 1U;

bool parse_json_f32(const nlohmann::json& j, float& out) {
    if (j.is_boolean() || !j.is_number()) {
        return false;
    }
    const double d = j.get<double>();
    if (!std::isfinite(d)) {
        return false;
    }
    const auto f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        return false;
    }
    out = f;
    return true;
}

Result<std::vector<WarpFusedSlice>> parse_fused_slices(const nlohmann::json& slices_json,
                                                       const std::string& tensor_name) {
    if (!slices_json.is_array() || slices_json.empty()) {
        return Result<std::vector<WarpFusedSlice>>::failure(
            "fused_slices for tensor '" + tensor_name + "' must be a non-empty array");
    }
    std::vector<WarpFusedSlice> slices;
    slices.reserve(slices_json.size());
    for (const nlohmann::json& item : slices_json) {
        if (!item.is_array() || item.size() != 2U || !item[0].is_string()) {
            return Result<std::vector<WarpFusedSlice>>::failure(
                "invalid fused_slices entry for tensor '" + tensor_name + "'");
        }
        uint64_t rows = 0;
        if (!parse_u64(item[1], rows) || rows == 0ULL) {
            return Result<std::vector<WarpFusedSlice>>::failure(
                "invalid fused_slices row count for tensor '" + tensor_name + "'");
        }
        slices.push_back(WarpFusedSlice{
            .name = item[0].get<std::string>(),
            .rows = rows,
        });
    }
    return Result<std::vector<WarpFusedSlice>>::success(std::move(slices));
}

Result<bool> parse_int4_metadata(const nlohmann::json& item, WarpTensorDesc& desc) {
    const auto soff_it = item.find("scales_offset");
    const auto ssz_it = item.find("scales_size");
    const auto sd_it = item.find("scales_dtype");
    const auto sl_it = item.find("scale_layout");
    const auto cl_it = item.find("codes_layout");
    const auto gs_it = item.find("group_size");
    if (soff_it == item.end() || ssz_it == item.end() || sd_it == item.end() ||
        !sd_it->is_string() || sl_it == item.end() || !sl_it->is_string() || cl_it == item.end() ||
        !cl_it->is_string() || gs_it == item.end()) {
        return Result<bool>::failure(
            "INT4_SYM_G32 tensor '" + desc.name +
            "' is missing scales_offset/scales_size/scales_dtype/scale_layout/"
            "codes_layout/group_size");
    }
    uint64_t gs = 0;
    if (!parse_u64(*soff_it, desc.scales_offset) || !parse_u64(*ssz_it, desc.scales_size) ||
        !parse_u64(*gs_it, gs) || gs > std::numeric_limits<uint32_t>::max()) {
        return Result<bool>::failure("invalid scales metadata integers for INT4_SYM_G32 tensor '" +
                                     desc.name + "'");
    }
    desc.scales_dtype = sd_it->get<std::string>();
    desc.scale_layout = sl_it->get<std::string>();
    desc.codes_layout = cl_it->get<std::string>();
    desc.group_size = static_cast<uint32_t>(gs);
    return Result<bool>::success(true);
}

Result<bool> parse_mxfp8_metadata(const nlohmann::json& item, WarpTensorDesc& desc) {
    const auto soff_it = item.find("scales_offset");
    const auto ssz_it = item.find("scales_size");
    const auto sd_it = item.find("scales_dtype");
    const auto sl_it = item.find("scale_layout");
    const auto gs_it = item.find("group_size");
    if (soff_it == item.end() || ssz_it == item.end() || sd_it == item.end() ||
        !sd_it->is_string() || sl_it == item.end() || !sl_it->is_string() || gs_it == item.end()) {
        return Result<bool>::failure("MXFP8 tensor '" + desc.name +
                                     "' is missing scales_offset/scales_size/scales_dtype/"
                                     "scale_layout/group_size");
    }
    uint64_t gs = 0;
    if (!parse_u64(*soff_it, desc.scales_offset) || !parse_u64(*ssz_it, desc.scales_size) ||
        !parse_u64(*gs_it, gs) || gs > std::numeric_limits<uint32_t>::max()) {
        return Result<bool>::failure("invalid scales metadata integers for MXFP8 tensor '" +
                                     desc.name + "'");
    }
    if (const auto cl_it = item.find("codes_layout"); cl_it != item.end() && !cl_it->is_null()) {
        if (!cl_it->is_string()) {
            return Result<bool>::failure("invalid codes_layout for MXFP8 tensor '" + desc.name +
                                         "'");
        }
        desc.codes_layout = cl_it->get<std::string>();
    }
    desc.scales_dtype = sd_it->get<std::string>();
    desc.scale_layout = sl_it->get<std::string>();
    desc.group_size = static_cast<uint32_t>(gs);
    return Result<bool>::success(true);
}

Result<bool> parse_fp8_metadata(const nlohmann::json& item, WarpTensorDesc& desc) {
    const auto sd_it = item.find("scales_dtype");
    const auto gs_it = item.find("global_scale");
    if (sd_it == item.end() || !sd_it->is_string() || gs_it == item.end()) {
        return Result<bool>::failure("FP8 tensor '" + desc.name +
                                     "' is missing scales_dtype/global_scale");
    }
    if (!parse_json_f32(*gs_it, desc.global_scale)) {
        return Result<bool>::failure("invalid global_scale for FP8 tensor '" + desc.name + "'");
    }
    desc.scales_dtype = sd_it->get<std::string>();
    if (const auto soff_it = item.find("scales_offset");
        soff_it != item.end() && !soff_it->is_null() && !parse_u64(*soff_it, desc.scales_offset)) {
        return Result<bool>::failure("invalid scales_offset for FP8 tensor '" + desc.name + "'");
    }
    if (const auto ssz_it = item.find("scales_size");
        ssz_it != item.end() && !ssz_it->is_null() && !parse_u64(*ssz_it, desc.scales_size)) {
        return Result<bool>::failure("invalid scales_size for FP8 tensor '" + desc.name + "'");
    }
    if (const auto sl_it = item.find("scale_layout"); sl_it != item.end() && !sl_it->is_null()) {
        if (!sl_it->is_string()) {
            return Result<bool>::failure("invalid scale_layout for FP8 tensor '" + desc.name + "'");
        }
        desc.scale_layout = sl_it->get<std::string>();
    }
    if (const auto cl_it = item.find("codes_layout"); cl_it != item.end() && !cl_it->is_null()) {
        if (!cl_it->is_string()) {
            return Result<bool>::failure("invalid codes_layout for FP8 tensor '" + desc.name + "'");
        }
        desc.codes_layout = cl_it->get<std::string>();
    }
    if (const auto grp_it = item.find("group_size"); grp_it != item.end() && !grp_it->is_null()) {
        uint64_t grp = 0;
        if (!parse_u64(*grp_it, grp) || grp > std::numeric_limits<uint32_t>::max()) {
            return Result<bool>::failure("invalid group_size for FP8 tensor '" + desc.name + "'");
        }
        desc.group_size = static_cast<uint32_t>(grp);
    }
    return Result<bool>::success(true);
}

Result<bool> parse_nvfp4_metadata(const nlohmann::json& item, WarpTensorDesc& desc) {
    const auto soff_it = item.find("scales_offset");
    const auto ssz_it = item.find("scales_size");
    const auto sd_it = item.find("scales_dtype");
    const auto sl_it = item.find("scale_layout");
    const auto cl_it = item.find("codes_layout");
    const auto grp_it = item.find("group_size");
    const auto gs_it = item.find("global_scale");
    if (soff_it == item.end() || ssz_it == item.end() || sd_it == item.end() ||
        !sd_it->is_string() || sl_it == item.end() || !sl_it->is_string() || cl_it == item.end() ||
        !cl_it->is_string() || grp_it == item.end() || gs_it == item.end()) {
        return Result<bool>::failure(
            "NVFP4_PLANES tensor '" + desc.name +
            "' is missing scales_offset/scales_size/scales_dtype/scale_layout/"
            "codes_layout/group_size/global_scale");
    }
    uint64_t grp = 0;
    if (!parse_u64(*soff_it, desc.scales_offset) || !parse_u64(*ssz_it, desc.scales_size) ||
        !parse_u64(*grp_it, grp) || grp > std::numeric_limits<uint32_t>::max()) {
        return Result<bool>::failure("invalid scales metadata integers for NVFP4_PLANES tensor '" +
                                     desc.name + "'");
    }
    if (!parse_json_f32(*gs_it, desc.global_scale)) {
        return Result<bool>::failure("invalid global_scale for NVFP4_PLANES tensor '" + desc.name +
                                     "'");
    }
    desc.scales_dtype = sd_it->get<std::string>();
    desc.scale_layout = sl_it->get<std::string>();
    desc.codes_layout = cl_it->get<std::string>();
    desc.group_size = static_cast<uint32_t>(grp);
    return Result<bool>::success(true);
}

Result<std::vector<uint64_t>> parse_tensor_shape(const nlohmann::json& shape_json,
                                                 const std::string& tensor_name) {
    std::vector<uint64_t> shape;
    shape.reserve(shape_json.size());
    for (const nlohmann::json& dim_json : shape_json) {
        uint64_t dim = 0;
        if (!parse_u64(dim_json, dim) || dim == 0ULL) {
            return Result<std::vector<uint64_t>>::failure("invalid shape dimension for tensor '" +
                                                          tensor_name + "'");
        }
        shape.push_back(dim);
    }
    if (shape.empty()) {
        return Result<std::vector<uint64_t>>::failure("empty shape for tensor '" + tensor_name +
                                                      "'");
    }
    return Result<std::vector<uint64_t>>::success(std::move(shape));
}

Result<bool> parse_codec_specific_metadata(const nlohmann::json& item, WarpTensorDesc& desc) {
    using enum WarpCodec;
    switch (desc.codec) {
    case INT4_SYM_G32:
        return parse_int4_metadata(item, desc);
    case MXFP8:
        return parse_mxfp8_metadata(item, desc);
    case FP8:
        return parse_fp8_metadata(item, desc);
    case NVFP4_PLANES:
        return parse_nvfp4_metadata(item, desc);
    default:
        break;
    }

    if (const auto gs_it = item.find("global_scale");
        gs_it != item.end() && !gs_it->is_null() && !parse_json_f32(*gs_it, desc.global_scale)) {
        return Result<bool>::failure("invalid global_scale for tensor '" + desc.name + "'");
    }
    return Result<bool>::success(true);
}

Result<WarpTensorDesc> parse_tensor_desc(const nlohmann::json& item) {
    if (!item.is_object()) {
        return Result<WarpTensorDesc>::failure("tensor index entry must be a JSON object");
    }

    const auto name_it = item.find("name");
    const auto sec_it = item.find("section");
    const auto codec_it = item.find("codec");
    const auto shape_it = item.find("shape");
    const auto doff_it = item.find("data_offset");
    const auto dsz_it = item.find("data_size");
    if (name_it == item.end() || !name_it->is_string() || sec_it == item.end() ||
        !sec_it->is_string() || codec_it == item.end() || !codec_it->is_string() ||
        shape_it == item.end() || !shape_it->is_array() || doff_it == item.end() ||
        dsz_it == item.end()) {
        return Result<WarpTensorDesc>::failure("tensor index entry is missing required fields");
    }

    WarpTensorDesc desc;
    desc.name = name_it->get<std::string>();
    desc.section = sec_it->get<std::string>();
    if (desc.name.empty() || desc.section.empty()) {
        return Result<WarpTensorDesc>::failure("tensor name and section must be non-empty");
    }

    const auto codec = parse_warp_codec(codec_it->get_ref<const std::string&>());
    if (!codec.has_value()) {
        return Result<WarpTensorDesc>::failure("unsupported codec '" +
                                               codec_it->get_ref<const std::string&>() +
                                               "' for tensor '" + desc.name + "'");
    }
    desc.codec = *codec;

    auto shape_res = parse_tensor_shape(*shape_it, desc.name);
    if (!shape_res.ok()) {
        return Result<WarpTensorDesc>::failure(std::move(shape_res.error));
    }
    desc.shape = std::move(*shape_res.value);

    if (!parse_u64(*doff_it, desc.data_offset) || !parse_u64(*dsz_it, desc.data_size)) {
        return Result<WarpTensorDesc>::failure("invalid data_offset/data_size for tensor '" +
                                               desc.name + "'");
    }

    if (const auto fs_it = item.find("fused_slices"); fs_it != item.end() && !fs_it->is_null()) {
        auto parsed_slices = parse_fused_slices(*fs_it, desc.name);
        if (!parsed_slices.ok()) {
            return Result<WarpTensorDesc>::failure(std::move(parsed_slices.error));
        }
        desc.fused_slices = std::move(*parsed_slices.value);
    }

    if (auto meta_ok = parse_codec_specific_metadata(item, desc); !meta_ok.ok()) {
        return Result<WarpTensorDesc>::failure(std::move(meta_ok.error));
    }

    return Result<WarpTensorDesc>::success(std::move(desc));
}

Result<bool> validate_fused_slices_for_desc(const WarpTensorDesc& desc) {
    if (desc.fused_slices.empty()) {
        return Result<bool>::success(true);
    }
    if (desc.shape.empty()) {
        return Result<bool>::failure("fused_slices requires non-empty shape for tensor '" +
                                     desc.name + "'");
    }
    uint64_t sum = 0;
    std::unordered_set<std::string_view> seen;
    for (const WarpFusedSlice& slice : desc.fused_slices) {
        if (slice.name.empty() || slice.rows == 0ULL) {
            return Result<bool>::failure("invalid fused slice in tensor '" + desc.name + "'");
        }
        if (!seen.insert(slice.name).second) {
            return Result<bool>::failure("duplicate fused slice '" + slice.name + "' in tensor '" +
                                         desc.name + "'");
        }
        if (slice.rows > std::numeric_limits<uint64_t>::max() - sum) {
            return Result<bool>::failure("fused_slices row sum overflow in tensor '" + desc.name +
                                         "'");
        }
        sum += slice.rows;
    }
    if (sum != desc.shape[0]) {
        return Result<bool>::failure(
            std::format("fused_slices row sum ({}) != shape[0] ({}) for tensor '{}'", sum,
                        desc.shape[0], desc.name));
    }
    return Result<bool>::success(true);
}

Result<bool> validate_plane_range(const std::string& tensor_name, const std::string& label,
                                  uint64_t offset, uint64_t size, uint64_t section_size,
                                  uint64_t& cursor) {
    if ((offset % kWarpPlaneAlign) != 0ULL) {
        return Result<bool>::failure(label + " offset for tensor '" + tensor_name +
                                     "' is not 256-byte aligned");
    }
    if (size == 0ULL || offset > section_size || size > section_size - offset) {
        return Result<bool>::failure(label + " range for tensor '" + tensor_name +
                                     "' exceeds section bounds");
    }
    if (offset < cursor) {
        return Result<bool>::failure(label + " range for tensor '" + tensor_name +
                                     "' overlaps or is out of monotonic order");
    }
    cursor = offset + size;
    return Result<bool>::success(true);
}

Result<bool> validate_int4_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure("INT4_SYM_G32 tensor '" + desc.name + "' must be 2D");
    }
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    if ((n % kWarpInt4ScaleTileN) != 0ULL || (k % kWarpInt4GroupSize) != 0ULL) {
        return Result<bool>::failure("INT4_SYM_G32 tensor '" + desc.name +
                                     "' requires N % 64 == 0 and K % 32 == 0");
    }
    if (desc.scales_dtype != kWarpInt4ScalesDtype) {
        return Result<bool>::failure(std::format("INT4_SYM_G32 tensor '{}' scales_dtype must be "
                                                 "'{}'",
                                                 desc.name, kWarpInt4ScalesDtype));
    }
    if (desc.scale_layout != kWarpInt4ScaleLayout) {
        return Result<bool>::failure(std::format("INT4_SYM_G32 tensor '{}' scale_layout must be "
                                                 "'{}'",
                                                 desc.name, kWarpInt4ScaleLayout));
    }
    if (desc.codes_layout != kWarpInt4CodesLayout) {
        return Result<bool>::failure(std::format("INT4_SYM_G32 tensor '{}' codes_layout must be "
                                                 "'{}'",
                                                 desc.name, kWarpInt4CodesLayout));
    }
    if (desc.group_size != kWarpInt4GroupSize) {
        return Result<bool>::failure("INT4_SYM_G32 tensor '" + desc.name +
                                     "' group_size must be 32");
    }
    if (uint64_t expected_codes = 0;
        !checked_mul_u64(n, k / 2ULL, expected_codes) || desc.data_size != expected_codes) {
        return Result<bool>::failure("INT4_SYM_G32 codes data_size mismatch for tensor '" +
                                     desc.name + "'");
    }
    if (uint64_t expected_scales = 0;
        !checked_mul_u64(n, (k / kWarpInt4GroupSize) * sizeof(uint16_t), expected_scales) ||
        desc.scales_size != expected_scales) {
        return Result<bool>::failure("INT4_SYM_G32 scales_size mismatch for tensor '" + desc.name +
                                     "'");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_mxfp8_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure("MXFP8 tensor '" + desc.name + "' must be 2D");
    }
    const uint64_t rows = desc.shape[0];
    const uint64_t cols = desc.shape[1];
    if ((cols % kWarpMxfp8GroupSize) != 0ULL) {
        return Result<bool>::failure("MXFP8 tensor '" + desc.name + "' requires cols % 32 == 0");
    }
    if (desc.scales_dtype != kWarpMxfp8ScalesDtype) {
        return Result<bool>::failure(std::format("MXFP8 tensor '{}' scales_dtype must be '{}'",
                                                 desc.name, kWarpMxfp8ScalesDtype));
    }
    if (desc.scale_layout != kWarpMxfp8ScaleLayout) {
        return Result<bool>::failure(std::format("MXFP8 tensor '{}' scale_layout must be '{}'",
                                                 desc.name, kWarpMxfp8ScaleLayout));
    }
    if (!desc.codes_layout.empty()) {
        return Result<bool>::failure("MXFP8 tensor '" + desc.name +
                                     "' must not specify codes_layout");
    }
    if (desc.group_size != kWarpMxfp8GroupSize) {
        return Result<bool>::failure("MXFP8 tensor '" + desc.name + "' group_size must be 32");
    }
    if (uint64_t expected_codes = 0;
        !checked_mul_u64(rows, cols, expected_codes) || desc.data_size != expected_codes) {
        return Result<bool>::failure("MXFP8 codes data_size mismatch for tensor '" + desc.name +
                                     "'");
    }
    if (const uint64_t expected_scales = warp_mxfp8_scale_bytes(rows, cols);
        expected_scales == 0ULL || desc.scales_size != expected_scales) {
        return Result<bool>::failure("MXFP8 scales_size mismatch for tensor '" + desc.name + "'");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_fp8_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure("FP8 tensor '" + desc.name + "' must be 2D");
    }
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    if ((k % kWarpFp8MinK) != 0ULL) {
        return Result<bool>::failure("FP8 tensor '" + desc.name + "' requires K % 16 == 0");
    }
    if (desc.scales_dtype != kWarpFp8ScalesDtype) {
        return Result<bool>::failure(std::format("FP8 tensor '{}' scales_dtype must be '{}'",
                                                 desc.name, kWarpFp8ScalesDtype));
    }
    if (!std::isfinite(desc.global_scale) || desc.global_scale <= 0.0F) {
        return Result<bool>::failure("FP8 tensor '" + desc.name +
                                     "' global_scale must be a finite positive float");
    }
    if (desc.scales_offset != 0ULL || desc.scales_size != 0ULL) {
        return Result<bool>::failure("FP8 tensor '" + desc.name +
                                     "' must have scales_offset == 0 and scales_size == 0");
    }
    if (!desc.scale_layout.empty() || !desc.codes_layout.empty() || desc.group_size != 0U) {
        return Result<bool>::failure(
            "FP8 tensor '" + desc.name +
            "' must not specify scale_layout, codes_layout, or group_size");
    }
    if (uint64_t expected_codes = 0;
        !checked_mul_u64(n, k, expected_codes) || desc.data_size != expected_codes) {
        return Result<bool>::failure("FP8 codes data_size mismatch for tensor '" + desc.name + "'");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_nvfp4_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure("NVFP4_PLANES tensor '" + desc.name + "' must be 2D");
    }
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    if ((n % kWarpNvfp4MinN) != 0ULL || (k % kWarpNvfp4MinK) != 0ULL) {
        return Result<bool>::failure("NVFP4_PLANES tensor '" + desc.name +
                                     "' requires N % 128 == 0 and K % 64 == 0");
    }
    if (desc.scales_dtype != kWarpNvfp4ScalesDtype) {
        return Result<bool>::failure(std::format("NVFP4_PLANES tensor '{}' scales_dtype must be "
                                                 "'{}'",
                                                 desc.name, kWarpNvfp4ScalesDtype));
    }
    if (desc.scale_layout != kWarpNvfp4ScaleLayout) {
        return Result<bool>::failure(std::format("NVFP4_PLANES tensor '{}' scale_layout must be "
                                                 "'{}'",
                                                 desc.name, kWarpNvfp4ScaleLayout));
    }
    if (desc.codes_layout != kWarpNvfp4CodesLayout) {
        return Result<bool>::failure(std::format("NVFP4_PLANES tensor '{}' codes_layout must be "
                                                 "'{}'",
                                                 desc.name, kWarpNvfp4CodesLayout));
    }
    if (desc.group_size != kWarpNvfp4GroupSize) {
        return Result<bool>::failure("NVFP4_PLANES tensor '" + desc.name +
                                     "' group_size must be 16");
    }
    if (!std::isfinite(desc.global_scale) || desc.global_scale <= 0.0F) {
        return Result<bool>::failure("NVFP4_PLANES tensor '" + desc.name +
                                     "' global_scale must be a finite positive float");
    }
    if (const uint64_t expected_codes = warp_nvfp4_codes_bytes(n, k);
        expected_codes == 0ULL || desc.data_size != expected_codes) {
        return Result<bool>::failure("NVFP4_PLANES codes data_size mismatch for tensor '" +
                                     desc.name + "'");
    }
    if (const uint64_t expected_scales = warp_nvfp4_scale_bytes(n, k);
        expected_scales == 0ULL || desc.scales_size != expected_scales) {
        return Result<bool>::failure("NVFP4_PLANES scales_size mismatch for tensor '" + desc.name +
                                     "'");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_iq4_nl_row_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure("IQ4_NL_ROW tensor '" + desc.name + "' must be 2D");
    }
    const uint64_t rows = desc.shape[0];
    const uint64_t cols = desc.shape[1];
    const uint64_t row_bytes = iq4_nl_row_bytes(cols);
    if (row_bytes == 0ULL) {
        return Result<bool>::failure("IQ4_NL_ROW tensor '" + desc.name +
                                     "' requires cols % 32 == 0");
    }
    if (desc.scales_offset != 0ULL || desc.scales_size != 0ULL) {
        return Result<bool>::failure("IQ4_NL_ROW tensor '" + desc.name +
                                     "' must have scales_offset == 0 and scales_size == 0");
    }
    if (!desc.scales_dtype.empty() || !desc.scale_layout.empty() || !desc.codes_layout.empty() ||
        desc.group_size != 0U) {
        return Result<bool>::failure(
            "IQ4_NL_ROW tensor '" + desc.name +
            "' must not specify scales_dtype, scale_layout, codes_layout, or group_size");
    }
    if (uint64_t expected_bytes = 0ULL;
        !checked_mul_u64(rows, row_bytes, expected_bytes) || desc.data_size != expected_bytes) {
        return Result<bool>::failure("IQ4_NL_ROW data_size mismatch for tensor '" + desc.name +
                                     "'");
    }
    return Result<bool>::success(true);
}

Result<bool> validate_codec_and_sizes(const WarpTensorDesc& desc) {
    if (desc.shape.empty()) {
        return Result<bool>::failure("empty shape for tensor '" + desc.name + "'");
    }
    for (uint64_t dim : desc.shape) {
        if (dim == 0ULL) {
            return Result<bool>::failure("zero shape dimension for tensor '" + desc.name + "'");
        }
    }

    if (desc.codec == WarpCodec::FP8) {
        return validate_fp8_codec_and_sizes(desc);
    }
    if (desc.codec == WarpCodec::NVFP4_PLANES) {
        return validate_nvfp4_codec_and_sizes(desc);
    }
    if (!std::isfinite(desc.global_scale) || desc.global_scale != 0.0F) {
        return Result<bool>::failure(
            std::format("codec '{}' tensor '{}' must not specify non-zero global_scale",
                        warp_codec_name(desc.codec), desc.name));
    }

    if (desc.codec == WarpCodec::INT4_SYM_G32) {
        return validate_int4_codec_and_sizes(desc);
    }
    if (desc.codec == WarpCodec::MXFP8) {
        return validate_mxfp8_codec_and_sizes(desc);
    }
    if (desc.codec == WarpCodec::IQ4_NL_ROW) {
        return validate_iq4_nl_row_codec_and_sizes(desc);
    }

    uint64_t numel = 1U;
    for (uint64_t dim : desc.shape) {
        if (!checked_mul_u64(numel, dim, numel)) {
            return Result<bool>::failure("shape overflow for tensor '" + desc.name + "'");
        }
    }
    uint64_t elem_bytes = 2ULL;
    if (desc.codec == WarpCodec::F32) {
        elem_bytes = 4ULL;
    } else if (desc.codec == WarpCodec::I64) {
        elem_bytes = 8ULL;
    }
    if (uint64_t expected_bytes = 0;
        !checked_mul_u64(numel, elem_bytes, expected_bytes) || desc.data_size != expected_bytes) {
        return Result<bool>::failure("data_size mismatch for tensor '" + desc.name + "'");
    }
    return Result<bool>::success(true);
}

} // namespace

std::optional<WarpCodec> parse_warp_codec(std::string_view name) noexcept {
    using enum WarpCodec;
    if (name == "INT4_SYM_G32") {
        return INT4_SYM_G32;
    }
    if (name == "BF16") {
        return BF16;
    }
    if (name == "F16") {
        return F16;
    }
    if (name == "F32") {
        return F32;
    }
    if (name == "MXFP8") {
        return MXFP8;
    }
    if (name == "FP8") {
        return FP8;
    }
    if (name == "NVFP4_PLANES") {
        return NVFP4_PLANES;
    }
    if (name == "IQ4_NL_ROW") {
        return IQ4_NL_ROW;
    }
    if (name == "I64") {
        return I64;
    }
    return std::nullopt;
}

const WarpTensorDesc* WarpTensorIndex::find(std::string_view name) const noexcept {
    for (const WarpTensorDesc& desc : tensors) {
        if (desc.name == name) {
            return &desc;
        }
    }
    return nullptr;
}

std::string serialize_tensor_index(const WarpTensorIndex& index) {
    nlohmann::json arr = nlohmann::json::array();
    for (const WarpTensorDesc& desc : index.tensors) {
        nlohmann::json obj{
            {"name", desc.name},
            {"section", desc.section},
            {"codec", warp_codec_name(desc.codec)},
            {"shape", desc.shape},
            {"data_offset", desc.data_offset},
            {"data_size", desc.data_size},
        };
        if (!desc.fused_slices.empty()) {
            nlohmann::json slices = nlohmann::json::array();
            for (const WarpFusedSlice& slice : desc.fused_slices) {
                slices.push_back(nlohmann::json::array({slice.name, slice.rows}));
            }
            obj["fused_slices"] = std::move(slices);
        }
        if (desc.codec == WarpCodec::INT4_SYM_G32) {
            obj["scales_offset"] = desc.scales_offset;
            obj["scales_size"] = desc.scales_size;
            obj["scales_dtype"] = desc.scales_dtype;
            obj["scale_layout"] = desc.scale_layout;
            obj["codes_layout"] = desc.codes_layout;
            obj["group_size"] = desc.group_size;
        } else if (desc.codec == WarpCodec::MXFP8) {
            obj["scales_offset"] = desc.scales_offset;
            obj["scales_size"] = desc.scales_size;
            obj["scales_dtype"] = desc.scales_dtype;
            obj["scale_layout"] = desc.scale_layout;
            obj["group_size"] = desc.group_size;
        } else if (desc.codec == WarpCodec::FP8) {
            obj["scales_dtype"] = desc.scales_dtype;
            obj["global_scale"] = desc.global_scale;
        } else if (desc.codec == WarpCodec::NVFP4_PLANES) {
            obj["scales_offset"] = desc.scales_offset;
            obj["scales_size"] = desc.scales_size;
            obj["scales_dtype"] = desc.scales_dtype;
            obj["scale_layout"] = desc.scale_layout;
            obj["codes_layout"] = desc.codes_layout;
            obj["group_size"] = desc.group_size;
            obj["global_scale"] = desc.global_scale;
        }
        arr.push_back(std::move(obj));
    }

    const nlohmann::json root{
        {"schema_version", index.schema_version},
        {"tensors", std::move(arr)},
    };
    return root.dump(2) + "\n";
}

Result<WarpTensorIndex> parse_tensor_index(std::string_view json_text) {
    const nlohmann::json doc = nlohmann::json::parse(json_text, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return Result<WarpTensorIndex>::failure("malformed tensors.index JSON");
    }

    if (uint64_t schema_version = 0; !doc.contains("schema_version") ||
                                     !parse_u64(doc.at("schema_version"), schema_version) ||
                                     schema_version != kTensorIndexSchemaVersion) {
        return Result<WarpTensorIndex>::failure("tensors.index schema_version must be 1");
    }

    const auto tensors_it = doc.find("tensors");
    if (tensors_it == doc.end() || !tensors_it->is_array() || tensors_it->empty()) {
        return Result<WarpTensorIndex>::failure("tensors.index must contain a non-empty array");
    }

    WarpTensorIndex idx;
    idx.schema_version = kTensorIndexSchemaVersion;
    idx.tensors.reserve(tensors_it->size());
    for (const nlohmann::json& item : *tensors_it) {
        auto parsed = parse_tensor_desc(item);
        if (!parsed.ok()) {
            return Result<WarpTensorIndex>::failure(std::move(parsed.error));
        }
        idx.tensors.push_back(std::move(*parsed.value));
    }
    return Result<WarpTensorIndex>::success(std::move(idx));
}

Result<bool> validate_tensor_index(const WarpTensorIndex& index,
                                   std::span<const SectionEntry> sections) {
    if (index.schema_version != kTensorIndexSchemaVersion) {
        return Result<bool>::failure("tensors.index schema_version must be 1");
    }
    if (index.tensors.empty()) {
        return Result<bool>::failure("tensors.index contains no tensors");
    }

    StringMap<uint64_t> section_sizes;
    StringMap<uint64_t> section_cursors;
    section_sizes.reserve(sections.size());
    section_cursors.reserve(sections.size());
    for (const SectionEntry& sec : sections) {
        const std::string name(section_entry_name(sec));
        section_sizes.try_emplace(name, sec.size);
        section_cursors.try_emplace(name, 0ULL);
    }

    std::unordered_set<std::string_view> seen_names;
    seen_names.reserve(index.tensors.size());

    for (const WarpTensorDesc& desc : index.tensors) {
        if (desc.name.empty()) {
            return Result<bool>::failure("empty tensor name in tensors.index");
        }
        if (!seen_names.insert(desc.name).second) {
            return Result<bool>::failure("duplicate tensor in tensors.index: '" + desc.name + "'");
        }
        const auto sec_it = section_sizes.find(desc.section);
        if (sec_it == section_sizes.end()) {
            return Result<bool>::failure("tensor '" + desc.name + "' references unknown section '" +
                                         desc.section + "'");
        }

        if (auto codec_ok = validate_codec_and_sizes(desc); !codec_ok.ok()) {
            return codec_ok;
        }
        if (auto slice_ok = validate_fused_slices_for_desc(desc); !slice_ok.ok()) {
            return slice_ok;
        }

        uint64_t& cursor = section_cursors.at(desc.section);
        if (auto data_ok = validate_plane_range(desc.name, "data", desc.data_offset, desc.data_size,
                                                sec_it->second, cursor);
            !data_ok.ok()) {
            return data_ok;
        }
        if (desc.codec == WarpCodec::INT4_SYM_G32 || desc.codec == WarpCodec::MXFP8 ||
            desc.codec == WarpCodec::NVFP4_PLANES) {
            if (auto scales_ok = validate_plane_range(desc.name, "scales", desc.scales_offset,
                                                      desc.scales_size, sec_it->second, cursor);
                !scales_ok.ok()) {
                return scales_ok;
            }
        }
    }

    return Result<bool>::success(true);
}

} // namespace warp
