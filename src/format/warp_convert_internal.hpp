#pragma once

#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::detail {

inline constexpr uint64_t kMaxHiddenLayers = 4096ULL;

struct PlannedTensor {
    WarpTensorDesc desc;
    std::vector<std::string> src_names;
    int32_t layer_index = -1;
};

struct SliceSpec {
    std::string label;
    std::string src_name;
};

struct SectionTensorSink {
    std::string_view section;
    uint64_t* cursor = nullptr;
    std::vector<PlannedTensor>* tensors = nullptr;
};

struct FusedBf16SliceSpec {
    std::string label;
    std::string src_name;
    uint64_t expected_rows = 0ULL;
};

struct ReadoutPlan {
    PlannedTensor tensor;
    std::filesystem::path source_path;
    std::string source_tensor_name;
    double temperature = 0.0;
    std::string protocol;
    std::vector<std::string> readout_codes;
    std::vector<int32_t> readout_token_ids;
    nlohmann::json release_manifest;
};

struct MoePerExpertNames {
    std::string gate_src_name;
    std::string up_src_name;
    std::string down_src_name;
};

struct MoeLayerPlan {
    int32_t layer_index = -1;
    std::string gate_up_src_name;
    std::string down_src_name;
    DType gate_up_dtype = DType::BF16;
    DType down_dtype = DType::BF16;
    std::vector<MoePerExpertNames>
        per_expert_src_names{}; // NOLINT(readability-redundant-member-init) -- required by GCC -Wmissing-field-initializers on designated inits
};

struct PleShardSource {
    std::string src_name;
    DType dtype = DType::BF16;
    uint64_t row_count = 0ULL;
};

struct PlePlan {
    std::vector<PleShardSource> sources;
    uint64_t row_count = 0ULL;
    uint32_t row_dim = ple::kPleRowDim;
    uint64_t section_size = 0ULL;
    nlohmann::json ple_meta;
};

struct MoePlan {
    MoeExpertBlobLayout layout;
    std::string layout_json_text;
    std::vector<std::byte> prof_bytes;
    std::vector<float> global_scales;
    std::vector<MoeLayerPlan> layers;
};

struct DrafterPlan {
    std::string section_name{kSectionDrafterMtp};
    std::vector<PlannedTensor> tensors;
    uint64_t section_size = 0ULL;
    std::vector<uint8_t> vocab_section_bytes;
    bool use_quant_backend = false;
    bool validate_finite_bf16 = false;
    nlohmann::json meta_json;
};

struct VisionPlan {
    std::vector<PlannedTensor> tensors;
    uint64_t section_size = 0;
    nlohmann::json vision_meta;
};

struct AudioPlan {
    std::vector<PlannedTensor> tensors;
    uint64_t section_size = 0;
    nlohmann::json audio_meta;
};

struct UnifiedPlan {
    std::vector<PlannedTensor> tensors;
    uint64_t section_size = 0;
    nlohmann::json vision_meta;
    nlohmann::json audio_meta;
};

struct LayoutPlan {
    PlannedTensor embed_plan;
    std::optional<ReadoutPlan> readout_plan;
    std::vector<PlannedTensor> dense_plan;
    std::optional<MoePlan> moe_plan;
    std::optional<PlePlan> ple_plan;
    std::optional<DrafterPlan> drafter_plan;
    std::optional<VisionPlan> vision_plan;
    std::optional<AudioPlan> audio_plan;
    std::optional<UnifiedPlan> unified_plan;
    uint64_t readout_size = 0;
    uint64_t embeddings_size = 0;
    uint64_t dense_size = 0;
    size_t quantized_tensors = 0;
};

struct CommonMetaInputs {
    struct SectionSizes {
        uint64_t tensor_index = 0;
        uint64_t readout = 0;
        uint64_t experts_layout = 0;
        uint64_t experts_scales = 0;
        uint64_t experts_prof = 0;
        uint64_t drafter_vocab = 0;
        uint64_t embeddings = 0;
        uint64_t dense = 0;
        uint64_t experts = 0;
        uint64_t ple = 0;
        uint64_t drafter_mtp = 0;
        uint64_t drafter_dflash2 = 0;
        uint64_t vision = 0;
        uint64_t audio = 0;
        uint64_t gemma4_unified = 0;
    };

    struct TokenizerMeta {
        std::string format = "hf_tokenizer_json";
        nlohmann::json config;
        nlohmann::json chat_template;
        std::vector<std::byte> bytes;
    };

    struct SectionMeta {
        nlohmann::json ple;
        nlohmann::json drafter;
        nlohmann::json vision;
        nlohmann::json audio;
    };

    WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;
    std::string default_model_id;
    std::string default_upstream_repo;
    std::string pipeline = "A";
    std::string embed_placement = "vram";
    std::string variant_codec;
    nlohmann::json capabilities;
    nlohmann::json hf_config;
    nlohmann::json generation_config;
    nlohmann::json processor_config;
    nlohmann::json sentence_transformers_config;
    nlohmann::json pooling_config;
    nlohmann::json task_prompts;
    TokenizerMeta tokenizer{};
    SectionSizes sizes{};
    SectionMeta section_meta{};
};

[[nodiscard]] Result<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_json_file(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_optional_json_file(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_optional_text_file(const std::filesystem::path& path);
void detect_hf_cache_provenance(const std::filesystem::path& input_dir, std::string& out_repo,
                                std::string& out_revision);

[[nodiscard]] std::optional<WarpCodec> float_dtype_to_codec(DType dtype) noexcept;
[[nodiscard]] Result<const nlohmann::json*> resolve_text_config(const nlohmann::json& config);
[[nodiscard]] std::string_view find_json_string(const nlohmann::json& obj, std::string_view key);
[[nodiscard]] bool read_pos_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out);
[[nodiscard]] bool read_non_neg_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out);
[[nodiscard]] bool read_pos_f64(const nlohmann::json& obj, std::string_view key, double& out);
[[nodiscard]] Result<uint32_t> parse_eoa_token_id(const nlohmann::json& hf_config);
[[nodiscard]] Result<std::optional<bool>> parse_optional_json_bool(const nlohmann::json& obj,
                                                                   std::string_view key);
[[nodiscard]] Result<std::vector<std::string>> parse_layer_types(const nlohmann::json& text_cfg,
                                                                 uint64_t num_hidden_layers);

[[nodiscard]] Result<bool>
append_bf16_checked_tensor(const SafetensorsCheckpoint& ckpt, std::string_view dst_name,
                           std::string_view src_name, std::span<const uint64_t> expected_shape,
                           SectionTensorSink sink, int32_t layer_index = -1);

[[nodiscard]] Result<bool> append_fused_bf16_tensor(const SafetensorsCheckpoint& ckpt,
                                                    const std::string& dst_name,
                                                    std::span<const FusedBf16SliceSpec> slices,
                                                    uint64_t expected_k, SectionTensorSink sink,
                                                    int32_t layer_index = -1);

[[nodiscard]] Result<VisionPlan> plan_gemma4_vision_section(const SafetensorsCheckpoint& ckpt,
                                                            std::string_view src_root,
                                                            const nlohmann::json& hf_config,
                                                            const nlohmann::json& vis_cfg,
                                                            uint32_t text_hidden_size);

[[nodiscard]] Result<PlannedTensor>
plan_passthrough_tensor(const SafetensorsCheckpoint& ckpt, std::string_view name,
                        std::string_view src_name, std::string_view section, uint64_t& cursor,
                        int32_t layer_index = -1);

[[nodiscard]] Result<bool> append_dense_passthrough(const SafetensorsCheckpoint& ckpt,
                                                    std::string_view name,
                                                    std::string_view src_name, LayoutPlan& plan,
                                                    int32_t layer_index = -1);

[[nodiscard]] Result<bool> append_dense_passthroughs(const SafetensorsCheckpoint& ckpt,
                                                     std::string_view dst_prefix,
                                                     std::string_view src_prefix,
                                                     std::span<const std::string_view> suffixes,
                                                     LayoutPlan& plan, int32_t layer_index = -1);

[[nodiscard]] Result<bool>
append_dense_i64_checked_tensor(const SafetensorsCheckpoint& ckpt, std::string_view dst_name,
                                std::string_view src_name, std::span<const uint64_t> expected_shape,
                                LayoutPlan& plan, int32_t layer_index = -1);

[[nodiscard]] Result<PlannedTensor> plan_int4_tensor(const SafetensorsCheckpoint& ckpt,
                                                     const std::string& name,
                                                     const std::vector<SliceSpec>& slices,
                                                     uint64_t& cursor, int32_t layer_index = -1,
                                                     std::string_view section = "dense");

[[nodiscard]] Result<PlannedTensor> plan_mxfp8_tensor(const SafetensorsCheckpoint& ckpt,
                                                      const std::string& name,
                                                      std::string_view src_name, uint64_t& cursor,
                                                      int32_t layer_index = -1,
                                                      std::string_view section = "dense");

[[nodiscard]] Result<PlannedTensor>
plan_mxfp8_fused_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                        const std::vector<SliceSpec>& slices, uint64_t& cursor,
                        int32_t layer_index = -1, std::string_view section = "dense");

[[nodiscard]] Result<bool> append_dense_mxfp8(const SafetensorsCheckpoint& ckpt,
                                              const std::string& name,
                                              const std::vector<SliceSpec>& slices,
                                              LayoutPlan& plan, int32_t layer_index = -1);

[[nodiscard]] Result<PlannedTensor> plan_fp8_tensor(const SafetensorsCheckpoint& ckpt,
                                                    const std::string& name,
                                                    const std::vector<SliceSpec>& slices,
                                                    uint64_t& cursor, int32_t layer_index = -1,
                                                    std::string_view section = "dense");

[[nodiscard]] Result<PlannedTensor> plan_nvfp4_tensor(const SafetensorsCheckpoint& ckpt,
                                                      const std::string& name,
                                                      const std::vector<SliceSpec>& slices,
                                                      uint64_t& cursor, int32_t layer_index = -1,
                                                      std::string_view section = "dense");

[[nodiscard]] Result<bool> append_dense_int4(const SafetensorsCheckpoint& ckpt,
                                             const std::string& name,
                                             const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                                             int32_t layer_index = -1);

[[nodiscard]] Result<bool> append_dense_fp8(const SafetensorsCheckpoint& ckpt,
                                            const std::string& name,
                                            const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                                            int32_t layer_index = -1);

[[nodiscard]] Result<bool> append_dense_nvfp4(const SafetensorsCheckpoint& ckpt,
                                              const std::string& name,
                                              const std::vector<SliceSpec>& slices,
                                              LayoutPlan& plan, int32_t layer_index = -1);

[[nodiscard]] Result<std::span<const std::byte>>
load_planned_tensor_source(const SafetensorsCheckpoint& ckpt, const PlannedTensor& pt,
                           std::vector<std::byte>& scratch, DType& out_dtype);
void advise_dontneed_planned_sources(const SafetensorsCheckpoint& ckpt,
                                     const PlannedTensor& pt) noexcept;

struct Moe3DLayerSpec {
    uint32_t layer_index = 0U;
    uint32_t num_experts = 0U;
    uint32_t hidden_size = 0U;
    uint32_t moe_intermediate_size = 0U;
    std::string_view gate_up_name;
    std::string_view down_name;
};

[[nodiscard]] Result<MoePlan> init_moe_plan(const ConvertOptions& options,
                                            const MoeBlobLayoutSpec& spec);
[[nodiscard]] Result<MoeLayerPlan> validate_moe_layer_3d_experts(const SafetensorsCheckpoint& ckpt,
                                                                 const Moe3DLayerSpec& spec);

[[nodiscard]] Result<bool> plan_gemma4_layer_attention(const SafetensorsCheckpoint& ckpt,
                                                       bool attention_k_eq_v,
                                                       std::span<const std::string> layer_types,
                                                       uint64_t layer_idx,
                                                       const std::string& prefix, LayoutPlan& plan);
[[nodiscard]] Result<bool> append_gemma4_tail_norm_and_lm_head(const ConvertOptions& options,
                                                               const SafetensorsCheckpoint& ckpt,
                                                               LayoutPlan& plan);

[[nodiscard]] Result<LayoutPlan> plan_gemma4(const ConvertOptions& options,
                                             const SafetensorsCheckpoint& ckpt,
                                             CommonMetaInputs& meta_inputs);
[[nodiscard]] Result<LayoutPlan> plan_gemma4_moe(const ConvertOptions& options,
                                                 const SafetensorsCheckpoint& ckpt,
                                                 CommonMetaInputs& meta_inputs);
[[nodiscard]] Result<LayoutPlan> plan_qwen3_5(const ConvertOptions& options,
                                              const SafetensorsCheckpoint& ckpt,
                                              CommonMetaInputs& meta_inputs);
[[nodiscard]] Result<LayoutPlan> plan_qwen4(const ConvertOptions& options,
                                            const SafetensorsCheckpoint& ckpt,
                                            CommonMetaInputs& meta_inputs);
[[nodiscard]] Result<LayoutPlan> plan_embedding_gemma2(const ConvertOptions& options,
                                                       const SafetensorsCheckpoint& ckpt,
                                                       CommonMetaInputs& meta_inputs);

[[nodiscard]] inline Nvfp4QuantMethod
resolve_tensor_nvfp4_method(const ConvertOptions& options, std::string_view section) noexcept {
    if (section == kSectionDrafterDflash2) {
        return (options.nvfp4_method == Nvfp4QuantMethod::Rtn) ? Nvfp4QuantMethod::Rtn
                                                               : Nvfp4QuantMethod::FourOverSix;
    }
    return options.nvfp4_method;
}

[[nodiscard]] inline Fp8QuantMethod resolve_tensor_fp8_method(const ConvertOptions& options,
                                                              std::string_view section) noexcept {
    if (section == kSectionDrafterDflash2) {
        return (options.fp8_method == Fp8QuantMethod::Mse) ? Fp8QuantMethod::Mse
                                                           : Fp8QuantMethod::Absmax;
    }
    return options.fp8_method;
}

[[nodiscard]] Result<DrafterPlan> plan_drafter_mtp(const ConvertOptions& options,
                                                   WarpArchId arch_id,
                                                   const SafetensorsCheckpoint& drafter_ckpt,
                                                   const CommonMetaInputs& meta_inputs,
                                                   size_t& out_quantized_tensors);

[[nodiscard]] Result<DrafterPlan> plan_drafter_dflash2(const ConvertOptions& options,
                                                       const SafetensorsCheckpoint& drafter_ckpt,
                                                       const CommonMetaInputs& meta_inputs,
                                                       size_t& out_quantized_tensors);

struct StreamMetaSections {
    std::string_view meta_text;
    std::span<const std::byte> tokenizer_bytes;
    std::string_view tensor_index_text;
};

[[nodiscard]] Result<WarpWriteSummary>
stream_warp_sections(const ConvertOptions& options, WarpArchId arch_id,
                     const SafetensorsCheckpoint& ckpt, const StreamMetaSections& meta_sections,
                     const LayoutPlan& layout, const ConvertQuantBackend* quant_backend,
                     const SafetensorsCheckpoint* drafter_ckpt = nullptr);

} // namespace warp::detail
