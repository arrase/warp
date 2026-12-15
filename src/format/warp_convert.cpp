#include "warpinfer/warp_convert.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <memory>
#include <new>
#include <nlohmann/json.hpp>
#include <optional>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

using detail::checked_add_u64;
using detail::checked_mul_u64;
using detail::checked_round_up_u64;
using detail::parse_cli_size;
using detail::parse_u64;

constexpr uint64_t kStreamChunkBytes = 1ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxHiddenLayers = 4096ULL;
constexpr std::string_view kDefaultGemma4ModelId = "gemma4:12b-it-qat";
constexpr std::string_view kDefaultGemma4Repo = "google/gemma-4-12B-it-qat-q4_0-unquantized";
constexpr std::string_view kDefaultRevision = "local";

std::optional<WarpCodec> float_dtype_to_codec(DType dtype) noexcept {
    using enum DType;
    switch (dtype) {
    case BF16:
        return WarpCodec::BF16;
    case F16:
        return WarpCodec::F16;
    case F32:
        return WarpCodec::F32;
    default:
        return std::nullopt;
    }
}

template <typename Buffer> Result<Buffer> read_regular_file(const std::filesystem::path& path) {
    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return Result<Buffer>::failure(
                std::format("required file not found: '{}'", path.string()));
        }
        return Result<Buffer>::failure(std::format("failed to open '{}'", path.string()));
    }
    const detail::ScopedFd fd(raw_fd);
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        return Result<Buffer>::failure(
            std::format("failed to stat '{}': {}", path.string(),
                        std::error_code(errno, std::generic_category()).message()));
    }
    if (!S_ISREG(st.st_mode)) {
        return Result<Buffer>::failure(std::format("required file not found: '{}'", path.string()));
    }
    if (st.st_size < 0) {
        return Result<Buffer>::failure(std::format("failed to stat '{}'", path.string()));
    }
    const auto size = static_cast<uint64_t>(st.st_size);
    Buffer data;
    data.resize(static_cast<size_t>(size));
    if (int read_err = 0;
        size > 0ULL &&
        !detail::read_exact_pread(fd.get(), std::as_writable_bytes(std::span(data)).data(), size,
                                  0ULL, read_err)) {
        const std::string err_detail =
            (read_err != 0) ? std::error_code(read_err, std::generic_category()).message()
                            : "unexpected EOF";
        return Result<Buffer>::failure(
            std::format("failed to read '{}': {}", path.string(), err_detail));
    }
    return Result<Buffer>::success(std::move(data));
}

Result<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path) {
    return read_regular_file<std::vector<std::byte>>(path);
}

Result<std::string> read_file_text(const std::filesystem::path& path) {
    return read_regular_file<std::string>(path);
}

Result<nlohmann::json> read_json_file(const std::filesystem::path& path) {
    auto text = read_file_text(path);
    if (!text.ok()) {
        return Result<nlohmann::json>::failure(std::move(text.error));
    }
    nlohmann::json parsed = nlohmann::json::parse(*text.value, nullptr, false);
    if (parsed.is_discarded()) {
        return Result<nlohmann::json>::failure("malformed JSON in '" + path.string() + "'");
    }
    return Result<nlohmann::json>::success(std::move(parsed));
}

Result<nlohmann::json> read_optional_json_file(const std::filesystem::path& path) {
    std::error_code ec;
    const bool present = std::filesystem::exists(path, ec);
    if (ec) {
        return Result<nlohmann::json>::failure("failed to inspect '" + path.string() +
                                               "': " + ec.message());
    }
    if (!present) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    return read_json_file(path);
}

Result<nlohmann::json> read_optional_text_file(const std::filesystem::path& path) {
    std::error_code ec;
    const bool present = std::filesystem::exists(path, ec);
    if (ec) {
        return Result<nlohmann::json>::failure("failed to inspect '" + path.string() +
                                               "': " + ec.message());
    }
    if (!present) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    auto text = read_file_text(path);
    if (!text.ok()) {
        return Result<nlohmann::json>::failure(std::move(text.error));
    }
    return Result<nlohmann::json>::success(nlohmann::json(std::move(*text.value)));
}

void detect_hf_cache_provenance(const std::filesystem::path& input_dir, std::string& out_repo,
                                std::string& out_revision) {
    std::error_code ec;
    std::filesystem::path clean = std::filesystem::weakly_canonical(input_dir, ec);
    if (ec || clean.empty()) {
        clean = input_dir.lexically_normal();
    }
    while (clean.filename().empty() && clean.has_parent_path() && clean != clean.parent_path()) {
        clean = clean.parent_path();
    }
    const std::filesystem::path parent = clean.parent_path();
    if (parent.filename() != "snapshots") {
        return;
    }
    if (std::string rev = clean.filename().string(); !rev.empty()) {
        out_revision = std::move(rev);
    }

    const std::string model_dir = parent.parent_path().filename().string();
    constexpr std::string_view kModelsPrefix = "models--";
    if (!model_dir.starts_with(kModelsPrefix)) {
        return;
    }
    const std::string_view rest = std::string_view(model_dir).substr(kModelsPrefix.size());
    const size_t sep = rest.find("--");
    if (sep == std::string_view::npos || sep == 0U || sep + 2U >= rest.size()) {
        return;
    }
    out_repo = std::string(rest.substr(0, sep)) + "/" + std::string(rest.substr(sep + 2U));
}

struct Gemma4Config {
    WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;
    uint64_t num_hidden_layers = 0;
    bool attention_k_eq_v = false;
    bool tie_word_embeddings = true;
    std::vector<std::string> layer_types;
};

Result<const nlohmann::json*> resolve_text_config(const nlohmann::json& config) {
    if (!config.is_object()) {
        return Result<const nlohmann::json*>::failure("config.json root must be a JSON object");
    }
    if (const auto tc_it = config.find("text_config"); tc_it != config.end()) {
        if (tc_it->is_object()) {
            return Result<const nlohmann::json*>::success(std::to_address(tc_it));
        }
        if (!tc_it->is_null()) {
            return Result<const nlohmann::json*>::failure(
                "config.json text_config must be a JSON object");
        }
    }
    return Result<const nlohmann::json*>::success(&config);
}

std::string_view find_json_string(const nlohmann::json& obj, std::string_view key) {
    if (const auto it = obj.find(key); it != obj.end() && it->is_string()) {
        return it->get_ref<const std::string&>();
    }
    return {};
}

Result<std::optional<bool>> parse_optional_json_bool(const nlohmann::json& obj,
                                                     std::string_view key) {
    if (const auto it = obj.find(key); it != obj.end() && !it->is_null()) {
        if (!it->is_boolean()) {
            return Result<std::optional<bool>>::failure(std::format("{} must be a boolean", key));
        }
        return Result<std::optional<bool>>::success(it->get<bool>());
    }
    return Result<std::optional<bool>>::success(std::nullopt);
}

Result<std::vector<std::string>> parse_layer_types(const nlohmann::json& text_cfg,
                                                   uint64_t num_hidden_layers) {
    const auto lt_it = text_cfg.find("layer_types");
    if (lt_it == text_cfg.end() || lt_it->is_null()) {
        return Result<std::vector<std::string>>::success({});
    }
    if (!lt_it->is_array() || lt_it->size() != num_hidden_layers) {
        return Result<std::vector<std::string>>::failure(
            "layer_types must be an array of length num_hidden_layers");
    }
    std::vector<std::string> layer_types;
    layer_types.reserve(lt_it->size());
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<std::vector<std::string>>::failure("layer_types entries must be strings");
        }
        layer_types.push_back(item.get<std::string>());
    }
    return Result<std::vector<std::string>>::success(std::move(layer_types));
}

Result<WarpArchId> arch_id_from_hf_config(const nlohmann::json& config,
                                          const nlohmann::json& text_cfg) {
    const std::string_view root_type = find_json_string(config, "model_type");
    const std::string_view text_type = find_json_string(text_cfg, "model_type");
    const std::string_view model_type = !root_type.empty() ? root_type : text_type;
    if (model_type == "gemma4_unified" || model_type == "gemma4_unified_text") {
        return Result<WarpArchId>::success(WarpArchId::GEMMA4_UNIFIED);
    }
    if (model_type.empty()) {
        return Result<WarpArchId>::failure(
            "config.json missing model_type (expected 'gemma4_unified' or 'gemma4_unified_text')");
    }
    return Result<WarpArchId>::failure(std::format("unsupported model_type '{}' (expected "
                                                   "'gemma4_unified' or 'gemma4_unified_text')",
                                                   model_type));
}

Result<Gemma4Config> parse_gemma4_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& text_cfg = **text_cfg_res.value;

    auto arch_res = arch_id_from_hf_config(config, text_cfg);
    if (!arch_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(arch_res.error));
    }

    Gemma4Config out;
    out.arch_id = *arch_res.value;
    if (const auto nlayers_it = text_cfg.find("num_hidden_layers");
        nlayers_it == text_cfg.end() || !parse_u64(*nlayers_it, out.num_hidden_layers) ||
        out.num_hidden_layers == 0ULL || out.num_hidden_layers > kMaxHiddenLayers) {
        return Result<Gemma4Config>::failure(
            "config.json missing valid positive integer num_hidden_layers");
    }

    auto keqv_res = parse_optional_json_bool(text_cfg, "attention_k_eq_v");
    if (!keqv_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(keqv_res.error));
    }
    out.attention_k_eq_v = keqv_res.value->value_or(false);

    auto lt_res = parse_layer_types(text_cfg, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(lt_res.error));
    }
    out.layer_types = std::move(*lt_res.value);

    auto tie_res = parse_optional_json_bool(text_cfg, "tie_word_embeddings");
    if (!tie_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(tie_res.error));
    }
    if (!tie_res.value->has_value()) {
        tie_res = parse_optional_json_bool(config, "tie_word_embeddings");
        if (!tie_res.ok()) {
            return Result<Gemma4Config>::failure(std::move(tie_res.error));
        }
    }
    out.tie_word_embeddings = tie_res.value->value_or(true);

    if (!out.tie_word_embeddings) {
        return Result<Gemma4Config>::failure(
            "untied lm_head (tie_word_embeddings=false) is not yet supported for gemma4_unified");
    }

    return Result<Gemma4Config>::success(std::move(out));
}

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

Result<Gemma4MetaInputs> load_gemma4_inputs(const std::filesystem::path& input_dir) {
    auto config_res = read_json_file(input_dir / "config.json");
    if (!config_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(config_res.error));
    }
    auto cfg_res = parse_gemma4_config(*config_res.value);
    if (!cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(cfg_res.error));
    }

    auto tokenizer_bytes = read_file_bytes(input_dir / "tokenizer.json");
    if (!tokenizer_bytes.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(tokenizer_bytes.error));
    }
    if (tokenizer_bytes.value->empty()) {
        return Result<Gemma4MetaInputs>::failure("tokenizer.json must not be empty");
    }

    auto gen_cfg_res = read_optional_json_file(input_dir / "generation_config.json");
    if (!gen_cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(gen_cfg_res.error));
    }
    auto tok_cfg_res = read_optional_json_file(input_dir / "tokenizer_config.json");
    if (!tok_cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(tok_cfg_res.error));
    }
    auto chat_tpl_res = read_optional_text_file(input_dir / "chat_template.jinja");
    if (!chat_tpl_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(chat_tpl_res.error));
    }

    Gemma4MetaInputs out;
    out.parsed_config = std::move(*cfg_res.value);
    out.hf_config = std::move(*config_res.value);
    out.generation_config = std::move(*gen_cfg_res.value);
    out.tokenizer_config = std::move(*tok_cfg_res.value);
    out.chat_template = std::move(*chat_tpl_res.value);
    out.tokenizer_bytes = std::move(*tokenizer_bytes.value);
    return Result<Gemma4MetaInputs>::success(std::move(out));
}

Result<PlannedTensor> plan_passthrough_tensor(const SafetensorsCheckpoint& ckpt,
                                              std::string_view name, std::string_view section,
                                              uint64_t& cursor) {
    const TensorInfo* info = ckpt.find(name);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(std::format("missing required tensor '{}'", name));
    }
    const auto codec = float_dtype_to_codec(info->dtype);
    if (!codec.has_value()) {
        return Result<PlannedTensor>::failure(
            std::format("tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)", name,
                        dtype_name(info->dtype)));
    }
    if (info->nbytes == 0ULL) {
        return Result<PlannedTensor>::failure(std::format("tensor '{}' is empty", name));
    }

    std::vector<uint64_t> shape = info->shape;
    if (shape.empty()) {
        shape.push_back(1ULL);
    } else {
        for (uint64_t dim : shape) {
            if (dim == 0ULL) {
                return Result<PlannedTensor>::failure(
                    std::format("tensor '{}' has zero dimension in shape", name));
            }
        }
    }

    uint64_t offset = 0;
    uint64_t next_cursor = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, info->nbytes, next_cursor)) {
        return Result<PlannedTensor>::failure(
            std::format("section size overflow planning tensor '{}'", name));
    }
    cursor = next_cursor;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = section;
    planned.desc.codec = *codec;
    planned.desc.shape = std::move(shape);
    planned.desc.data_offset = offset;
    planned.desc.data_size = info->nbytes;
    planned.src_names.emplace_back(name);
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<PlannedTensor> plan_int4_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                       const std::vector<SliceSpec>& slices, uint64_t& cursor) {
    if (slices.empty()) {
        return Result<PlannedTensor>::failure("internal error: empty slice list for '" + name +
                                              "'");
    }

    uint64_t total_n = 0;
    uint64_t shared_k = 0;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        fused_slices.reserve(slices.size());
    }

    for (size_t i = 0; i < slices.size(); ++i) {
        const SliceSpec& slice = slices[i];
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<PlannedTensor>::failure("missing required tensor '" + slice.src_name +
                                                  "'");
        }
        if (!float_dtype_to_codec(info->dtype).has_value()) {
            return Result<PlannedTensor>::failure(
                "linear tensor '" + slice.src_name + "' has unsupported dtype '" +
                std::string(dtype_name(info->dtype)) + "' (expected BF16/F16/F32)");
        }
        if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
            return Result<PlannedTensor>::failure("linear tensor '" + slice.src_name +
                                                  "' must be a non-empty 2D matrix");
        }
        if (i == 0U) {
            shared_k = info->shape[1];
        } else if (info->shape[1] != shared_k) {
            return Result<PlannedTensor>::failure(
                std::format("fused tensor '{}' slice '{}' K dimension ({}) does not match ({})",
                            name, slice.src_name, info->shape[1], shared_k));
        }
        if (!checked_add_u64(total_n, info->shape[0], total_n)) {
            return Result<PlannedTensor>::failure("row count overflow for fused tensor '" + name +
                                                  "'");
        }
        src_names.push_back(slice.src_name);
        if (slices.size() > 1U) {
            fused_slices.push_back(WarpFusedSlice{.name = slice.label, .rows = info->shape[0]});
        }
    }

    if ((total_n % kWarpInt4ScaleTileN) != 0ULL || (shared_k % kWarpInt4GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "INT4_SYM_G32 tensor '{}' requires N % 64 == 0 and K % 32 == 0 (got [{}, {}])", name,
            total_n, shared_k));
    }

    uint64_t codes_size = 0;
    uint64_t scales_size = 0;
    if (!checked_mul_u64(total_n, shared_k / 2ULL, codes_size) ||
        !checked_mul_u64(total_n, (shared_k / kWarpInt4GroupSize) * sizeof(uint16_t),
                         scales_size)) {
        return Result<PlannedTensor>::failure("INT4_SYM_G32 size overflow for '" + name + "'");
    }

    uint64_t codes_offset = 0;
    uint64_t codes_end = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, codes_offset) ||
        !checked_add_u64(codes_offset, codes_size, codes_end)) {
        return Result<PlannedTensor>::failure("section overflow on codes for '" + name + "'");
    }
    uint64_t scales_offset = 0;
    uint64_t scales_end = 0;
    if (!checked_round_up_u64(codes_end, kWarpPlaneAlign, scales_offset) ||
        !checked_add_u64(scales_offset, scales_size, scales_end)) {
        return Result<PlannedTensor>::failure("section overflow on scales for '" + name + "'");
    }
    cursor = scales_end;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = "dense";
    planned.desc.codec = WarpCodec::INT4_SYM_G32;
    planned.desc.shape = {total_n, shared_k};
    planned.desc.data_offset = codes_offset;
    planned.desc.data_size = codes_size;
    planned.desc.fused_slices = std::move(fused_slices);
    planned.desc.scales_offset = scales_offset;
    planned.desc.scales_size = scales_size;
    planned.desc.scales_dtype = std::string(kWarpInt4ScalesDtype);
    planned.desc.scale_layout = std::string(kWarpInt4ScaleLayout);
    planned.desc.codes_layout = std::string(kWarpInt4CodesLayout);
    planned.desc.group_size = kWarpInt4GroupSize;
    planned.src_names = std::move(src_names);
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<bool> append_dense_passthrough(const SafetensorsCheckpoint& ckpt, std::string_view name,
                                      LayoutPlan& plan) {
    auto pt = plan_passthrough_tensor(ckpt, name, "dense", plan.dense_size);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

Result<bool> append_dense_passthroughs(const SafetensorsCheckpoint& ckpt, std::string_view prefix,
                                       std::span<const std::string_view> suffixes,
                                       LayoutPlan& plan) {
    for (const std::string_view suffix : suffixes) {
        if (auto r = append_dense_passthrough(ckpt, std::format("{}{}", prefix, suffix), plan);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> append_dense_int4(const SafetensorsCheckpoint& ckpt, const std::string& name,
                               const std::vector<SliceSpec>& slices, LayoutPlan& plan) {
    auto pt = plan_int4_tensor(ckpt, name, slices, plan.dense_size);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    ++plan.quantized_tensors;
    return Result<bool>::success(true);
}

Result<bool> plan_gemma4_layer_qkv(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                                   uint64_t layer_idx, const std::string& prefix,
                                   LayoutPlan& plan) {
    const std::string q_name = prefix + "self_attn.q_proj.weight";
    const std::string k_name = prefix + "self_attn.k_proj.weight";
    const std::string v_name = prefix + "self_attn.v_proj.weight";
    if (ckpt.contains(v_name)) {
        return append_dense_int4(ckpt, prefix + "self_attn.qkv_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                     {.label = "v_proj", .src_name = v_name},
                                 },
                                 plan);
    }

    if (const bool is_full_attn =
            (layer_idx < cfg.layer_types.size() && cfg.layer_types[layer_idx] == "full_attention");
        cfg.attention_k_eq_v && is_full_attn) {
        return append_dense_int4(ckpt, prefix + "self_attn.qk_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                 },
                                 plan);
    }
    return Result<bool>::failure("missing required tensor '" + v_name + "'");
}

Result<bool> plan_gemma4_layer(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                               uint64_t layer_idx, LayoutPlan& plan) {
    const std::string prefix = std::format("model.language_model.layers.{}.", layer_idx);
    constexpr std::array<std::string_view, 2> kQkNorms = {
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    };
    constexpr std::array<std::string_view, 2> kMidNorms = {
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
    };
    constexpr std::array<std::string_view, 2> kTailWeights = {
        "post_feedforward_layernorm.weight",
        "layer_scalar",
    };

    if (auto r = append_dense_passthrough(ckpt, prefix + "input_layernorm.weight", plan); !r.ok()) {
        return r;
    }
    if (auto r = plan_gemma4_layer_qkv(ckpt, cfg, layer_idx, prefix, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, kQkNorms, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "self_attn.o_proj.weight",
            {{.label = "o_proj", .src_name = prefix + "self_attn.o_proj.weight"}}, plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, kMidNorms, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.gate_up_proj.weight",
            {
                {.label = "gate_proj", .src_name = prefix + "mlp.gate_proj.weight"},
                {.label = "up_proj", .src_name = prefix + "mlp.up_proj.weight"},
            },
            plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.down_proj.weight",
            {{.label = "down_proj", .src_name = prefix + "mlp.down_proj.weight"}}, plan);
        !r.ok()) {
        return r;
    }
    return append_dense_passthroughs(ckpt, prefix, kTailWeights, plan);
}

Result<LayoutPlan> plan_gemma4_layout(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg) {
    LayoutPlan plan;
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    plan.embed_plan = std::move(*embed_res.value);
    plan.dense_plan.reserve(static_cast<size_t>((cfg.num_hidden_layers * 11ULL) + 1ULL));

    for (uint64_t i = 0; i < cfg.num_hidden_layers; ++i) {
        if (auto r = plan_gemma4_layer(ckpt, cfg, i, plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }
    if (auto r = append_dense_passthrough(ckpt, "model.language_model.norm.weight", plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    return Result<LayoutPlan>::success(std::move(plan));
}

Result<std::string> build_gemma4_meta_json(const ConvertOptions& options, WarpArchId arch_id,
                                           const std::string& model_id, Gemma4MetaInputs& inputs) {
    std::string detected_repo;
    std::string detected_rev;
    detect_hf_cache_provenance(options.input_dir, detected_repo, detected_rev);

    std::string upstream_repo = options.upstream_repo;
    if (upstream_repo.empty()) {
        upstream_repo = detected_repo.empty() ? std::string(kDefaultGemma4Repo) : detected_repo;
    }
    std::string upstream_revision = options.upstream_revision;
    if (upstream_revision.empty()) {
        upstream_revision = detected_rev.empty() ? std::string(kDefaultRevision) : detected_rev;
    }

    nlohmann::json meta_json{
        {"schema_version", 1},
        {"model_id", model_id},
        {"arch", warp_arch_name(arch_id)},
        {"pipeline", "A"},
        {"upstream_repo", upstream_repo},
        {"upstream_revision", upstream_revision},
        {"modalities", nlohmann::json::array({"text"})},
        {
            "capabilities",
            {
                {"chat", true},
                {"tools", true},
                {"thinking", true},
                {"structured_outputs", true},
                {"vision", false},
                {"audio", false},
                {"tie_word_embeddings", inputs.parsed_config.tie_word_embeddings},
            },
        },
        {"tokenizer_format", "hf_tokenizer_json"},
        {
            "footprint",
            {
                {"meta", 0ULL},
                {"tokenizer", static_cast<uint64_t>(inputs.tokenizer_bytes.size())},
                {"tensors.index", inputs.tensor_index_size},
                {"embeddings", inputs.embeddings_size},
                {"dense", inputs.dense_size},
            },
        },
        {"hf_config", std::move(inputs.hf_config)},
        {"generation_config", std::move(inputs.generation_config)},
        {"tokenizer_config", std::move(inputs.tokenizer_config)},
        {"chat_template", std::move(inputs.chat_template)},
    };

    std::string meta_text;
    uint64_t meta_size = 0;
    for (int iter = 0; iter < 8; ++iter) {
        meta_json["footprint"]["meta"] = meta_size;
        meta_text = meta_json.dump(2) + "\n";
        if (meta_text.size() == meta_size) {
            return Result<std::string>::success(std::move(meta_text));
        }
        meta_size = meta_text.size();
    }
    return Result<std::string>::failure(
        "failed to converge meta footprint byte size to fixed point");
}

Result<bool> write_bytes_chunked(WarpWriter& writer, std::span<const std::byte> data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t len = std::min<size_t>(kStreamChunkBytes, data.size() - offset);
        if (auto res = writer.write_chunk(data.subspan(offset, len)); !res.ok()) {
            return res;
        }
        offset += len;
    }
    return Result<bool>::success(true);
}

Result<bool> stream_passthrough_tensor(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                       std::string_view src_name) {
    auto bytes = ckpt.tensor_bytes(src_name);
    if (!bytes.ok()) {
        return Result<bool>::failure(std::move(bytes.error));
    }
    const std::span<const std::byte> data = *bytes.value;
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t chunk_len = std::min<size_t>(kStreamChunkBytes, data.size() - offset);
        auto res = writer.write_chunk(data.subspan(offset, chunk_len));
        ckpt.advise_dontneed_subrange(src_name, static_cast<uint64_t>(offset),
                                      static_cast<uint64_t>(chunk_len));
        if (!res.ok()) {
            return res;
        }
        offset += chunk_len;
    }
    ckpt.advise_dontneed(src_name);
    return Result<bool>::success(true);
}

Result<bool> quantize_planned_int4(const SafetensorsCheckpoint& ckpt, const PlannedTensor& pt,
                                   size_t num_threads, std::vector<uint8_t>& codes_buf,
                                   std::vector<uint16_t>& scales_buf) {
    const uint64_t total_n = pt.desc.shape[0];
    const uint64_t k = pt.desc.shape[1];
    const uint64_t half_k = k / 2ULL;
    const uint64_t k_groups = k / kWarpInt4GroupSize;

    codes_buf.resize(static_cast<size_t>(pt.desc.data_size));
    scales_buf.resize(static_cast<size_t>(total_n * k_groups));

    bool all_slices_tile_aligned = true;
    bool all_same_dtype = true;
    DType first_dtype = DType::BF16;
    std::vector<const TensorInfo*> slice_infos;
    slice_infos.reserve(pt.src_names.size());
    for (size_t i = 0; i < pt.src_names.size(); ++i) {
        const TensorInfo* info = ckpt.find(pt.src_names[i]);
        if (info == nullptr) {
            return Result<bool>::failure("missing tensor during quantization: '" + pt.src_names[i] +
                                         "'");
        }
        slice_infos.push_back(info);
        if ((info->shape[0] % kWarpInt4ScaleTileN) != 0ULL) {
            all_slices_tile_aligned = false;
        }
        if (i == 0U) {
            first_dtype = info->dtype;
        } else if (info->dtype != first_dtype) {
            all_same_dtype = false;
        }
    }

    if (all_slices_tile_aligned) {
        uint64_t row_offset = 0;
        for (size_t i = 0; i < pt.src_names.size(); ++i) {
            const std::string& src_name = pt.src_names[i];
            const TensorInfo* info = slice_infos[i];
            const uint64_t slice_n = info->shape[0];
            auto bytes = ckpt.tensor_bytes(src_name);
            if (!bytes.ok()) {
                return Result<bool>::failure(std::move(bytes.error));
            }
            const auto codes_span =
                std::span<uint8_t>(codes_buf.data() + static_cast<size_t>(row_offset * half_k),
                                   static_cast<size_t>(slice_n * half_k));
            const auto scales_span =
                std::span<uint16_t>(scales_buf.data() + static_cast<size_t>(row_offset * k_groups),
                                    static_cast<size_t>(slice_n * k_groups));
            auto q_res = quantize_qat_int4_sym_g32(*bytes.value, info->dtype, slice_n, k,
                                                   codes_span, scales_span, num_threads);
            ckpt.advise_dontneed(src_name);
            if (!q_res.ok()) {
                return Result<bool>::failure("failed to quantize '" + src_name +
                                             "': " + q_res.error);
            }
            row_offset += slice_n;
        }
        return Result<bool>::success(true);
    }

    if (!all_same_dtype) {
        return Result<bool>::failure("fused tensor '" + pt.desc.name +
                                     "' has mixed source dtypes with unaligned row counts");
    }

    uint64_t total_elems = 0;
    uint64_t total_src_bytes = 0;
    if (!checked_mul_u64(total_n, k, total_elems) ||
        !checked_mul_u64(total_elems, static_cast<uint64_t>(dtype_size(first_dtype)),
                         total_src_bytes)) {
        return Result<bool>::failure("byte size overflow concatenating fused tensor '" +
                                     pt.desc.name + "'");
    }

    std::vector<std::byte> concat(static_cast<size_t>(total_src_bytes));
    size_t dst_off = 0;
    for (const std::string& src_name : pt.src_names) {
        auto bytes = ckpt.tensor_bytes(src_name);
        if (!bytes.ok()) {
            return Result<bool>::failure(std::move(bytes.error));
        }
        if (bytes.value->size() > concat.size() - dst_off) {
            return Result<bool>::failure("slice byte size mismatch for fused tensor '" +
                                         pt.desc.name + "'");
        }
        std::memcpy(concat.data() + dst_off, bytes.value->data(), bytes.value->size());
        dst_off += bytes.value->size();
        ckpt.advise_dontneed(src_name);
    }
    return quantize_qat_int4_sym_g32(concat, first_dtype, total_n, k, codes_buf, scales_buf,
                                     num_threads);
}

struct DenseWriteSlot {
    const PlannedTensor* pt = nullptr;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;
    std::binary_semaphore empty{1};
    std::binary_semaphore full{0};
};

Result<bool> write_dense_slot(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                              const DenseWriteSlot& slot, uint64_t& dense_written) {
    const PlannedTensor& pt = *slot.pt;
    if (pt.desc.data_offset > dense_written) {
        if (auto z = writer.write_zeros(pt.desc.data_offset - dense_written); !z.ok()) {
            return z;
        }
        dense_written = pt.desc.data_offset;
    }

    if (pt.desc.codec != WarpCodec::INT4_SYM_G32) {
        if (auto w = stream_passthrough_tensor(writer, ckpt, pt.src_names[0]); !w.ok()) {
            return w;
        }
        dense_written += pt.desc.data_size;
        return Result<bool>::success(true);
    }

    if (auto w = write_bytes_chunked(writer, std::as_bytes(std::span<const uint8_t>(slot.codes)));
        !w.ok()) {
        return w;
    }
    dense_written += pt.desc.data_size;

    if (pt.desc.scales_offset > dense_written) {
        if (auto z = writer.write_zeros(pt.desc.scales_offset - dense_written); !z.ok()) {
            return z;
        }
        dense_written = pt.desc.scales_offset;
    }
    if (auto w = write_bytes_chunked(writer, std::as_bytes(std::span<const uint16_t>(slot.scales)));
        !w.ok()) {
        return w;
    }
    dense_written += pt.desc.scales_size;
    return Result<bool>::success(true);
}

struct DenseStreamState {
    WarpWriter* writer = nullptr;
    const SafetensorsCheckpoint* ckpt = nullptr;
    std::array<DenseWriteSlot, 2> slots;
    uint64_t dense_written = 0;
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::string writer_err;
};

void release_dense_slot(DenseWriteSlot*& held) noexcept {
    if (held != nullptr) {
        held->empty.release();
        held = nullptr;
    }
}

void run_dense_writer(DenseStreamState& state) noexcept {
    DenseWriteSlot* held = nullptr;
    try {
        size_t c_idx = 0;
        for (;;) {
            DenseWriteSlot& slot = state.slots[c_idx & 1U];
            slot.full.acquire();
            held = &slot;
            if (slot.pt == nullptr) {
                release_dense_slot(held);
                return;
            }
            if (auto res = write_dense_slot(*state.writer, *state.ckpt, slot, state.dense_written);
                !res.ok()) {
                state.writer_err = std::move(res.error);
                state.failed.store(true);
                release_dense_slot(held);
                return;
            }
            release_dense_slot(held);
            ++c_idx;
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
        release_dense_slot(held);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.failed.store(true);
        release_dense_slot(held);
    }
}

Result<bool> prepare_dense_slot(const SafetensorsCheckpoint& ckpt, const PlannedTensor& pt,
                                size_t num_threads, DenseWriteSlot& slot) noexcept {
    if (pt.desc.codec != WarpCodec::INT4_SYM_G32) {
        return Result<bool>::success(true);
    }
    try {
        return quantize_planned_int4(ckpt, pt, num_threads, slot.codes, slot.scales);
    } catch (const std::bad_alloc&) {
        return Result<bool>::failure("quantization out of memory");
    } catch (const std::exception&) {
        return Result<bool>::failure("quantization threw unexpected exception");
    }
}

std::string produce_dense_slots(const SafetensorsCheckpoint& ckpt,
                                std::span<const PlannedTensor> dense_plan, size_t num_threads,
                                DenseStreamState& state) {
    size_t p_idx = 0;
    for (const PlannedTensor& pt : dense_plan) {
        DenseWriteSlot& slot = state.slots[p_idx & 1U];
        slot.empty.acquire();
        if (state.failed.load()) {
            slot.empty.release();
            return {};
        }
        if (auto q = prepare_dense_slot(ckpt, pt, num_threads, slot); !q.ok()) {
            slot.pt = nullptr;
            slot.full.release();
            return std::move(q.error);
        }
        slot.pt = &pt;
        slot.full.release();
        ++p_idx;
    }
    DenseWriteSlot& eof_slot = state.slots[p_idx & 1U];
    eof_slot.empty.acquire();
    if (!state.failed.load()) {
        eof_slot.pt = nullptr;
        eof_slot.full.release();
    } else {
        eof_slot.empty.release();
    }
    return {};
}

Result<bool> stream_dense_section(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                  const LayoutPlan& layout, size_t num_threads) {
    if (auto b = writer.begin_section("dense", kWarpAlign2M); !b.ok()) {
        return b;
    }

    DenseStreamState state;
    state.writer = &writer;
    state.ckpt = &ckpt;
    std::string producer_err;

    {
        std::jthread writer_thread(run_dense_writer, std::ref(state));
        producer_err = produce_dense_slots(ckpt, layout.dense_plan, num_threads, state);
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        return Result<bool>::failure(fatal);
    }
    if (!state.writer_err.empty()) {
        return Result<bool>::failure(std::move(state.writer_err));
    }
    if (!producer_err.empty()) {
        return Result<bool>::failure(std::move(producer_err));
    }
    if (state.dense_written != layout.dense_size) {
        return Result<bool>::failure("internal error: dense written byte count mismatch");
    }
    if (auto end_res = writer.end_section(); !end_res.ok()) {
        return Result<bool>::failure(std::move(end_res.error));
    }
    return Result<bool>::success(true);
}

uint64_t compute_planned_warp_file_size(uint64_t meta_size, uint64_t tok_size, uint64_t index_size,
                                        uint64_t emb_size, uint64_t dense_size) noexcept {
    uint64_t cur = kWarpHeaderSize;
    uint64_t stored = 0;
    const auto sections = std::to_array<std::pair<uint64_t, uint32_t>>({
        {meta_size, kWarpAlign4K},
        {tok_size, kWarpAlign4K},
        {index_size, kWarpAlign4K},
        {emb_size, kWarpAlign2M},
        {dense_size, kWarpAlign2M},
    });
    for (const auto& [sz, align] : sections) {
        if (!checked_round_up_u64(cur, align, cur) ||
            !checked_round_up_u64(sz, kWarpAlign4K, stored) || !checked_add_u64(cur, stored, cur)) {
            return 0ULL;
        }
    }
    return cur;
}

Result<WarpWriteSummary> stream_warp_sections(const ConvertOptions& options, WarpArchId arch_id,
                                              const SafetensorsCheckpoint& ckpt,
                                              std::string_view meta_text,
                                              std::span<const std::byte> tokenizer_bytes,
                                              std::string_view tensor_index_text,
                                              const LayoutPlan& layout) {
    auto writer_res = WarpWriter::create(options.output_path, arch_id);
    if (!writer_res.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(writer_res.error));
    }
    WarpWriter& writer = *writer_res.value;

    if (const uint64_t planned_total = compute_planned_warp_file_size(
            meta_text.size(), tokenizer_bytes.size(), tensor_index_text.size(),
            layout.embeddings_size, layout.dense_size);
        planned_total > 0ULL) {
        writer.preallocate(planned_total);
    }

    if (auto s = writer.write_section("meta", kWarpAlign4K,
                                      std::as_bytes(std::span<const char>(meta_text)));
        !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }
    if (auto s = writer.write_section("tokenizer", kWarpAlign4K, tokenizer_bytes); !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }
    if (auto s = writer.write_section("tensors.index", kWarpAlign4K,
                                      std::as_bytes(std::span<const char>(tensor_index_text)));
        !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }

    if (auto b = writer.begin_section("embeddings", kWarpAlign2M); !b.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(b.error));
    }
    if (auto w = stream_passthrough_tensor(writer, ckpt, layout.embed_plan.src_names[0]); !w.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(w.error));
    }
    if (auto e = writer.end_section(); !e.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(e.error));
    }

    if (auto d = stream_dense_section(writer, ckpt, layout, options.num_threads); !d.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(d.error));
    }
    return writer.finalize();
}

bool parse_convert_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                        ConvertCliParseResult& result) {
    auto require_non_empty = [args, &index, &result](std::string_view flag, std::string& target) {
        if (index >= args.size() || args[index].empty()) {
            result.error = std::format("{} requires a non-empty value", flag);
            result.show_usage = true;
            return false;
        }
        target = std::string(args[index]);
        ++index;
        return true;
    };

    if (arg == "--input") {
        std::string val;
        if (!require_non_empty(arg, val)) {
            return false;
        }
        result.options.convert.input_dir = std::move(val);
        return true;
    }
    if (arg == "--output") {
        std::string val;
        if (!require_non_empty(arg, val)) {
            return false;
        }
        result.options.convert.output_path = std::move(val);
        return true;
    }
    if (arg == "--model-id") {
        return require_non_empty(arg, result.options.convert.model_id);
    }
    if (arg == "--upstream-repo") {
        return require_non_empty(arg, result.options.convert.upstream_repo);
    }
    if (arg == "--upstream-revision") {
        return require_non_empty(arg, result.options.convert.upstream_revision);
    }
    if (arg == "--threads") {
        if (index >= args.size() ||
            !parse_cli_size(args[index], result.options.convert.num_threads)) {
            result.error = "--threads requires a non-negative integer value";
            result.show_usage = true;
            return false;
        }
        ++index;
        return true;
    }

    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
}

} // namespace

std::string_view convert_cli_usage() noexcept {
    return "Usage: warp-convert --input <hf_dir> --output <path.warp> [options]\n"
           "\n"
           "Options:\n"
           "  --input <hf_dir>           Local Hugging Face Safetensors checkpoint directory\n"
           "  --output <path.warp>       Destination .warp v1 file path\n"
           "  --model-id <id>            Model identifier recorded in meta section\n"
           "  --threads <T>              Worker thread count (default: 0 = auto)\n"
           "  --upstream-repo <repo>     Upstream Hugging Face repo id override\n"
           "  --upstream-revision <rev>  Upstream Hugging Face revision override\n"
           "  --help, -h                 Show this help message\n";
}

ConvertCliParseResult parse_convert_cli_args(std::span<const std::string_view> args) {
    ConvertCliParseResult result;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (!parse_convert_flag(arg, args, index, result)) {
            return result;
        }
    }

    if (result.options.convert.input_dir.empty()) {
        result.error = "missing required --input <hf_dir>";
        result.show_usage = true;
        return result;
    }
    if (result.options.convert.output_path.empty()) {
        result.error = "missing required --output <path.warp>";
        result.show_usage = true;
        return result;
    }
    return result;
}

Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options) {
    if (std::error_code ec;
        options.input_dir.empty() || !std::filesystem::is_directory(options.input_dir, ec)) {
        return Result<ConvertSummary>::failure("input_dir does not exist or is not a directory: '" +
                                               options.input_dir.string() + "'");
    }
    if (options.output_path.empty()) {
        return Result<ConvertSummary>::failure("output_path must not be empty");
    }

    auto inputs_res = load_gemma4_inputs(options.input_dir);
    if (!inputs_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(inputs_res.error));
    }
    Gemma4MetaInputs& meta_inputs = *inputs_res.value;
    const WarpArchId arch_id = meta_inputs.parsed_config.arch_id;

    auto ckpt_res = SafetensorsCheckpoint::open(options.input_dir);
    if (!ckpt_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(ckpt_res.error));
    }
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;
    ckpt.advise_sequential();

    auto layout_res = plan_gemma4_layout(ckpt, meta_inputs.parsed_config);
    if (!layout_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(layout_res.error));
    }
    const LayoutPlan& layout = *layout_res.value;

    WarpTensorIndex tensor_index;
    tensor_index.schema_version = 1U;
    tensor_index.tensors.reserve(1U + layout.dense_plan.size());
    tensor_index.tensors.push_back(layout.embed_plan.desc);
    for (const PlannedTensor& pt : layout.dense_plan) {
        tensor_index.tensors.push_back(pt.desc);
    }
    const std::string tensor_index_text = serialize_tensor_index(tensor_index);

    const std::string model_id =
        options.model_id.empty() ? std::string(kDefaultGemma4ModelId) : options.model_id;
    meta_inputs.tensor_index_size = static_cast<uint64_t>(tensor_index_text.size());
    meta_inputs.embeddings_size = layout.embeddings_size;
    meta_inputs.dense_size = layout.dense_size;
    auto meta_text_res = build_gemma4_meta_json(options, arch_id, model_id, meta_inputs);
    if (!meta_text_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(meta_text_res.error));
    }

    auto summary_res = stream_warp_sections(options, arch_id, ckpt, *meta_text_res.value,
                                            meta_inputs.tokenizer_bytes, tensor_index_text, layout);
    if (!summary_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(summary_res.error));
    }

    ConvertSummary out;
    out.output_path = options.output_path;
    out.model_id = model_id;
    out.arch_id = arch_id;
    out.file_size = summary_res.value->file_size;
    out.header_crc32c = summary_res.value->header_crc32c;
    out.header_sha256_hex =
        bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(summary_res.value->header_sha256)));
    out.section_count = static_cast<uint32_t>(summary_res.value->sections.size());
    out.tensor_count = tensor_index.tensors.size();
    out.quantized_tensors = layout.quantized_tensors;
    return Result<ConvertSummary>::success(std::move(out));
}

} // namespace warpinfer
