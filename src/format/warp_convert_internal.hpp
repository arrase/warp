#pragma once

#include "warp/safetensors.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::detail {

struct Gemma4Config {
    WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;
    uint64_t num_hidden_layers = 0;
    bool attention_k_eq_v = false;
    bool tie_word_embeddings = true;
    std::vector<std::string> layer_types;
};

struct PlannedTensor {
    WarpTensorDesc desc;
    std::vector<std::string> src_names;
};

struct SliceSpec {
    std::string label;
    std::string src_name;
};

struct LayoutPlan {
    PlannedTensor embed_plan;
    std::vector<PlannedTensor> dense_plan;
    uint64_t embeddings_size = 0;
    uint64_t dense_size = 0;
    size_t quantized_tensors = 0;
};

struct Gemma4MetaInputs {
    Gemma4Config parsed_config;
    nlohmann::json hf_config;
    nlohmann::json generation_config;
    nlohmann::json tokenizer_config;
    nlohmann::json chat_template;
    std::vector<std::byte> tokenizer_bytes;
    uint64_t tensor_index_size = 0;
    uint64_t embeddings_size = 0;
    uint64_t dense_size = 0;
};

[[nodiscard]] Result<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_json_file(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_optional_json_file(const std::filesystem::path& path);
[[nodiscard]] Result<nlohmann::json> read_optional_text_file(const std::filesystem::path& path);
void detect_hf_cache_provenance(const std::filesystem::path& input_dir, std::string& out_repo,
                                std::string& out_revision);

[[nodiscard]] Result<Gemma4MetaInputs> load_gemma4_inputs(const std::filesystem::path& input_dir);
[[nodiscard]] Result<LayoutPlan> plan_gemma4_layout(const SafetensorsCheckpoint& ckpt,
                                                    const Gemma4Config& cfg,
                                                    bool mxfp8_lm_head = false);
[[nodiscard]] Result<std::string> build_gemma4_meta_json(const ConvertOptions& options,
                                                         WarpArchId arch_id,
                                                         const std::string& model_id,
                                                         Gemma4MetaInputs& inputs);

[[nodiscard]] Result<WarpWriteSummary>
stream_warp_sections(const ConvertOptions& options, WarpArchId arch_id,
                     const SafetensorsCheckpoint& ckpt, std::string_view meta_text,
                     std::span<const std::byte> tokenizer_bytes, std::string_view tensor_index_text,
                     const LayoutPlan& layout);

} // namespace warp::detail
