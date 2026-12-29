#pragma once

#include "warp/moe_layout.hpp"
#include "warp/warp_format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace warp {

inline constexpr std::string_view kSectionDrafterMtp = "drafter/mtp";

enum class Nvfp4QuantMethod : uint8_t {
    Auto = 0U,
    Rtn,
    FourOverSix,
    Gptq,
    GptqStatic,
    AwqLite46,
};

enum class Fp8QuantMethod : uint8_t {
    Auto = 0U,
    Absmax,
    Mse,
    Gptq,
};

enum class EmbeddingPrecision : uint8_t {
    BF16 = 0U,
    FP8 = 1U,
    MXFP8 = 2U,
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

[[nodiscard]] constexpr std::string_view
embedding_precision_name(EmbeddingPrecision precision) noexcept {
    using enum EmbeddingPrecision;
    switch (precision) {
    case BF16:
        return "bf16";
    case FP8:
        return "fp8";
    case MXFP8:
        return "mxfp8";
    }
    return "";
}

[[nodiscard]] std::optional<EmbeddingPrecision>
parse_embedding_precision(std::string_view name) noexcept;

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
    std::filesystem::path expert_profile_path;
    Nvfp4QuantMethod nvfp4_method = Nvfp4QuantMethod::Auto;
    Fp8QuantMethod fp8_method = Fp8QuantMethod::Auto;
    EmbeddingPrecision embedding_precision = EmbeddingPrecision::BF16;
    int32_t device_index = 0;
    bool fuse_gate_up = true;
    std::filesystem::path drafter_dir;
    std::string drafter_repo;
    std::string drafter_revision;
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

struct MoeExpertSourceView {
    int32_t layer_index = 0;
    uint32_t expert_index = 0;
    std::span<const std::byte> gate_bytes;
    std::span<const std::byte> up_bytes;
    std::span<const std::byte> down_bytes;
    DType gate_up_dtype = DType::BF16;
    DType down_dtype = DType::BF16;
};

// Calibrates distinct {s_gate, s_up, s_down} FP32 global scales for one NVFP4_PLANES MoE expert.
[[nodiscard]] Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>
calibrate_moe_nvfp4_expert_scales(const ConvertQuantBackend& quant_backend,
                                  const MoeExpertBlobLayout& layout, const MoeExpertSourceView& src,
                                  Nvfp4QuantMethod nvfp4_method = Nvfp4QuantMethod::Auto);

// Quantizes one NVFP4_PLANES MoE expert into its MoeExpertBlobLayout buffer, enforcing
// scale_ue4m3 <= 0x7E with 0xFF sentinel pre-fill and zero-filled tail_pad_bytes.
[[nodiscard]] Result<bool>
quantize_moe_nvfp4_expert_blob(const ConvertQuantBackend& quant_backend,
                               const MoeExpertBlobLayout& layout, const MoeExpertSourceView& src,
                               const std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>& scales,
                               std::span<std::byte> blob_out,
                               Nvfp4QuantMethod nvfp4_method = Nvfp4QuantMethod::Auto);

} // namespace warp
