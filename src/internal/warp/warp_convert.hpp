#pragma once

#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace warp {

enum class Nvfp4QuantMethod : uint8_t {
    Auto = 0U,
    Rtn = 1U,
    FourOverSix = 2U,
    Gptq = 3U,
    GptqStatic = 4U,
    AwqLite46 = 5U,
};

enum class Fp8QuantMethod : uint8_t {
    Auto = 0U,
    Absmax = 1U,
    Mse = 2U,
    Gptq = 3U,
};

[[nodiscard]] constexpr std::string_view nvfp4_quant_method_name(Nvfp4QuantMethod method) noexcept {
    using enum Nvfp4QuantMethod;
    switch (method) {
    case Auto:
        return "auto";
    case Rtn:
        return "rtn";
    case FourOverSix:
        return "4over6";
    case Gptq:
        return "gptq";
    case GptqStatic:
        return "gptq-static";
    case AwqLite46:
        return "awq-lite-46";
    }
    return "";
}

[[nodiscard]] std::optional<Nvfp4QuantMethod>
parse_nvfp4_quant_method(std::string_view name) noexcept;

[[nodiscard]] constexpr std::string_view fp8_quant_method_name(Fp8QuantMethod method) noexcept {
    using enum Fp8QuantMethod;
    switch (method) {
    case Auto:
        return "auto";
    case Absmax:
        return "absmax";
    case Mse:
        return "mse";
    case Gptq:
        return "gptq";
    }
    return "";
}

[[nodiscard]] std::optional<Fp8QuantMethod> parse_fp8_quant_method(std::string_view name) noexcept;

struct ConvertQuantRequest {
    std::string_view tensor_name;
    std::span<const std::string> src_names;
    std::span<const std::byte> src_bytes;
    DType src_dtype = DType::BF16;
    WarpCodec codec = WarpCodec::FP8;
    uint64_t rows = 0;
    uint64_t cols = 0;
    int32_t layer_index = -1;
    float global_scale = 0.0F;
    Nvfp4QuantMethod nvfp4_method = Nvfp4QuantMethod::Auto;
    Fp8QuantMethod fp8_method = Fp8QuantMethod::Auto;
};

struct ConvertQuantOutput {
    std::span<uint8_t> codes_out;
    std::span<std::byte> scales_out;
    float global_scale_out = 0.0F;
};

struct ConvertQuantBackend {
    void* ctx = nullptr;
    Result<float> (*calibrate_global_scale)(void* ctx, const ConvertQuantRequest& req) = nullptr;
    Result<bool> (*begin_layer)(void* ctx, int32_t layer_index) = nullptr;
    void (*end_layer)(void* ctx, int32_t layer_index) noexcept = nullptr;
    Result<bool> (*quantize_tensor)(void* ctx, const ConvertQuantRequest& req,
                                    ConvertQuantOutput& out) = nullptr;
};

struct ConvertOptions {
    std::filesystem::path input_dir;
    std::filesystem::path output_path;
    std::string model_id;
    std::string upstream_repo;
    std::string upstream_revision;
    size_t num_threads = 0;
    bool mxfp8_lm_head = false;
    std::filesystem::path calibration_dir;
    Nvfp4QuantMethod nvfp4_method = Nvfp4QuantMethod::Auto;
    Fp8QuantMethod fp8_method = Fp8QuantMethod::Auto;
    int32_t device_index = 0;
    bool fuse_gate_up = true;
};

struct ConvertSummary {
    std::filesystem::path output_path;
    std::string model_id;
    WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;
    uint64_t file_size = 0;
    uint32_t header_crc32c = 0;
    std::string header_sha256_hex;
    uint32_t section_count = 0;
    size_t tensor_count = 0;
    size_t quantized_tensors = 0;
};

struct ConvertCliOptions {
    bool show_help = false;
    ConvertOptions convert;
};

struct ConvertCliParseResult {
    ConvertCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] ConvertCliParseResult parse_convert_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view convert_cli_usage() noexcept;

[[nodiscard]] Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options);
[[nodiscard]] Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options,
                                                        const ConvertQuantBackend* quant_backend);

} // namespace warp
