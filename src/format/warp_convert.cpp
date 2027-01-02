#include "warp/warp_convert.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"
#include "warp_convert_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr std::string_view kDefaultRevision = "local";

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
    const ScopedFd fd(raw_fd);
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
        size > 0ULL && !read_exact_pread(fd.get(), std::as_writable_bytes(std::span(data)).data(),
                                         size, 0ULL, read_err)) {
        const std::string err_detail =
            (read_err != 0) ? std::error_code(read_err, std::generic_category()).message()
                            : "unexpected EOF";
        return Result<Buffer>::failure(
            std::format("failed to read '{}': {}", path.string(), err_detail));
    }
    return Result<Buffer>::success(std::move(data));
}

struct CollectedSlices {
    uint64_t total_n = 0;
    uint64_t shared_k = 0;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
};

Result<CollectedSlices> collect_2d_linear_slices(const SafetensorsCheckpoint& ckpt,
                                                 const std::string& name,
                                                 const std::vector<SliceSpec>& slices) {
    if (slices.empty()) {
        return Result<CollectedSlices>::failure("internal error: empty slice list for '" + name +
                                                "'");
    }

    CollectedSlices out;
    out.src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        out.fused_slices.reserve(slices.size());
    }

    for (size_t i = 0; i < slices.size(); ++i) {
        const SliceSpec& slice = slices[i];
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<CollectedSlices>::failure("missing required tensor '" + slice.src_name +
                                                    "'");
        }
        if (!float_dtype_to_codec(info->dtype).has_value()) {
            return Result<CollectedSlices>::failure(
                "linear tensor '" + slice.src_name + "' has unsupported dtype '" +
                std::string(dtype_name(info->dtype)) + "' (expected BF16/F16/F32)");
        }
        if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
            return Result<CollectedSlices>::failure("linear tensor '" + slice.src_name +
                                                    "' must be a non-empty 2D matrix");
        }
        if (i == 0U) {
            out.shared_k = info->shape[1];
        } else if (info->shape[1] != out.shared_k) {
            return Result<CollectedSlices>::failure(
                std::format("fused tensor '{}' slice '{}' K dimension ({}) does not match ({})",
                            name, slice.src_name, info->shape[1], out.shared_k));
        }
        if (!checked_add_u64(out.total_n, info->shape[0], out.total_n)) {
            return Result<CollectedSlices>::failure("row count overflow for fused tensor '" + name +
                                                    "'");
        }
        out.src_names.push_back(slice.src_name);
        if (slices.size() > 1U) {
            out.fused_slices.push_back(WarpFusedSlice{.name = slice.label, .rows = info->shape[0]});
        }
    }
    return Result<CollectedSlices>::success(std::move(out));
}

Result<WarpArchId> arch_id_from_hf_config(const nlohmann::json& config,
                                          const nlohmann::json& text_cfg) {
    using enum WarpArchId;
    const std::string_view root_type = find_json_string(config, "model_type");
    const std::string_view text_type = find_json_string(text_cfg, "model_type");
    const std::string_view model_type = !root_type.empty() ? root_type : text_type;
    if (model_type == "gemma4_unified" || model_type == "gemma4_unified_text") {
        return Result<WarpArchId>::success(GEMMA4_UNIFIED);
    }
    if (model_type == "gemma4" || model_type == "gemma4_text") {
        return Result<WarpArchId>::success(GEMMA4);
    }
    if (model_type == "qwen3_5" || model_type == "qwen3_5_text") {
        return Result<WarpArchId>::success(QWEN3_5);
    }
    if (model_type == "qwen4_moe" || model_type == "qwen4_moe_text" || model_type == "qwen4_exp" ||
        model_type == "qwen4_exp_text") {
        return Result<WarpArchId>::success(QWEN4EXP);
    }
    if (model_type == "embedding_gemma2" || model_type == "embedding_gemma2_text") {
        return Result<WarpArchId>::success(EMBEDDING_GEMMA2);
    }
    if (model_type.empty()) {
        return Result<WarpArchId>::failure(
            "config.json missing model_type (expected 'gemma4_unified', 'gemma4', 'qwen3_5', "
            "'qwen4_moe', or 'embedding_gemma2')");
    }
    return Result<WarpArchId>::failure(
        std::format("unsupported model_type '{}' (expected 'gemma4_unified', 'gemma4', 'qwen3_5', "
                    "'qwen4_moe', or 'embedding_gemma2')",
                    model_type));
}

Result<CommonMetaInputs> load_common_meta_inputs(const std::filesystem::path& input_dir) {
    auto config_res = read_json_file(input_dir / "config.json");
    if (!config_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(config_res.error));
    }
    auto text_cfg_res = resolve_text_config(*config_res.value);
    if (!text_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(text_cfg_res.error));
    }
    auto arch_res = arch_id_from_hf_config(*config_res.value, **text_cfg_res.value);
    if (!arch_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(arch_res.error));
    }

    std::string tokenizer_format = "hf_tokenizer_json";
    std::vector<std::byte> tokenizer_data;
    if (*arch_res.value == WarpArchId::QWEN4EXP) {
        std::error_code tok_ec;
        const std::filesystem::path tiktoken_path = input_dir / "tiktoken.model";
        const bool has_tiktoken = std::filesystem::exists(tiktoken_path, tok_ec);
        if (tok_ec) {
            return Result<CommonMetaInputs>::failure(std::format(
                "failed to inspect '{}': {}", tiktoken_path.string(), tok_ec.message()));
        }
        if (has_tiktoken) {
            auto tb = read_file_bytes(tiktoken_path);
            if (!tb.ok()) {
                return Result<CommonMetaInputs>::failure(std::move(tb.error));
            }
            if (tb.value->empty()) {
                return Result<CommonMetaInputs>::failure("tiktoken.model must not be empty");
            }
            tokenizer_format = "tiktoken";
            tokenizer_data = std::move(*tb.value);
        }
    }
    if (tokenizer_data.empty()) {
        auto tokenizer_bytes = read_file_bytes(input_dir / "tokenizer.json");
        if (!tokenizer_bytes.ok()) {
            return Result<CommonMetaInputs>::failure(std::move(tokenizer_bytes.error));
        }
        if (tokenizer_bytes.value->empty()) {
            return Result<CommonMetaInputs>::failure("tokenizer.json must not be empty");
        }
        tokenizer_data = std::move(*tokenizer_bytes.value);
    }

    auto gen_cfg_res = read_optional_json_file(input_dir / "generation_config.json");
    if (!gen_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(gen_cfg_res.error));
    }
    auto tok_cfg_res = read_optional_json_file(input_dir / "tokenizer_config.json");
    if (!tok_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(tok_cfg_res.error));
    }
    auto proc_cfg_res = read_optional_json_file(input_dir / "processor_config.json");
    if (!proc_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(proc_cfg_res.error));
    }
    auto st_cfg_res = read_optional_json_file(input_dir / "config_sentence_transformers.json");
    if (!st_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(st_cfg_res.error));
    }
    auto pool_cfg_res = read_optional_json_file(input_dir / "1_Pooling" / "config.json");
    if (!pool_cfg_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(pool_cfg_res.error));
    }
    auto chat_tpl_res = read_optional_text_file(input_dir / "chat_template.jinja");
    if (!chat_tpl_res.ok()) {
        return Result<CommonMetaInputs>::failure(std::move(chat_tpl_res.error));
    }

    CommonMetaInputs out;
    out.arch_id = *arch_res.value;
    out.hf_config = std::move(*config_res.value);
    out.generation_config = std::move(*gen_cfg_res.value);
    out.processor_config = std::move(*proc_cfg_res.value);
    out.sentence_transformers_config = std::move(*st_cfg_res.value);
    out.pooling_config = std::move(*pool_cfg_res.value);
    out.tokenizer.format = std::move(tokenizer_format);
    out.tokenizer.config = std::move(*tok_cfg_res.value);
    out.tokenizer.chat_template = std::move(*chat_tpl_res.value);
    out.tokenizer.bytes = std::move(tokenizer_data);
    return Result<CommonMetaInputs>::success(std::move(out));
}

Result<bool> calibrate_moe_nvfp4_layer_2d(const ConvertOptions& options,
                                          const SafetensorsCheckpoint& ckpt,
                                          const MoeExpertBlobLayout& layout,
                                          const MoeLayerPlan& layer, uint32_t layer_idx,
                                          const ConvertQuantBackend& quant_backend,
                                          std::span<float> global_scales) {
    const uint64_t gate_slice_bytes = static_cast<uint64_t>(layout.intermediate_size) *
                                      static_cast<uint64_t>(layout.hidden_size) *
                                      static_cast<uint64_t>(dtype_size(layer.gate_up_dtype));
    const uint64_t dn_expert_bytes = static_cast<uint64_t>(layout.hidden_size) *
                                     static_cast<uint64_t>(layout.intermediate_size) *
                                     static_cast<uint64_t>(dtype_size(layer.down_dtype));

    for (uint32_t e = 0U; e < layout.num_experts; ++e) {
        const MoePerExpertNames& names = layer.per_expert_src_names[e];
        auto g_res = ckpt.tensor_bytes(names.gate_src_name);
        if (!g_res.ok()) {
            return Result<bool>::failure(std::move(g_res.error));
        }
        auto u_res = ckpt.tensor_bytes(names.up_src_name);
        if (!u_res.ok()) {
            ckpt.advise_dontneed(names.gate_src_name);
            return Result<bool>::failure(std::move(u_res.error));
        }
        auto d_res = ckpt.tensor_bytes(names.down_src_name);
        if (!d_res.ok()) {
            ckpt.advise_dontneed(names.gate_src_name);
            ckpt.advise_dontneed(names.up_src_name);
            return Result<bool>::failure(std::move(d_res.error));
        }
        if (g_res.value->size() != gate_slice_bytes || u_res.value->size() != gate_slice_bytes ||
            d_res.value->size() != dn_expert_bytes) {
            ckpt.advise_dontneed(names.gate_src_name);
            ckpt.advise_dontneed(names.up_src_name);
            ckpt.advise_dontneed(names.down_src_name);
            return Result<bool>::failure(std::format(
                "2D expert tensor byte size mismatch during calibration on layer {} expert {}",
                layer_idx, e));
        }
        const MoeExpertSourceView src{
            .layer_index = layer.layer_index,
            .expert_index = e,
            .gate_bytes = *g_res.value,
            .up_bytes = *u_res.value,
            .down_bytes = *d_res.value,
            .gate_up_dtype = layer.gate_up_dtype,
            .down_dtype = layer.down_dtype,
        };
        auto scales_res =
            calibrate_moe_nvfp4_expert_scales(quant_backend, layout, src, options.nvfp4_method);
        ckpt.advise_dontneed(names.gate_src_name);
        ckpt.advise_dontneed(names.up_src_name);
        ckpt.advise_dontneed(names.down_src_name);
        if (!scales_res.ok()) {
            return Result<bool>::failure(std::move(scales_res.error));
        }
        const auto base =
            static_cast<size_t>(((static_cast<uint64_t>(layer_idx) * layout.num_experts) + e) *
                                kWarpMoeNvfp4GlobalScalesPerExpert);
        global_scales[base + 0U] = (*scales_res.value)[0];
        global_scales[base + 1U] = (*scales_res.value)[1];
        global_scales[base + 2U] = (*scales_res.value)[2];
    }
    return Result<bool>::success(true);
}

Result<bool> calibrate_moe_nvfp4_global_scales(const ConvertOptions& options,
                                               const SafetensorsCheckpoint& ckpt, MoePlan& moe_plan,
                                               const ConvertQuantBackend& quant_backend) {
    const MoeExpertBlobLayout& layout = moe_plan.layout;
    uint64_t total_experts = 0ULL;
    uint64_t total_scales = 0ULL;
    if (!checked_mul_u64(layout.num_layers, layout.num_experts, total_experts) ||
        !checked_mul_u64(total_experts, kWarpMoeNvfp4GlobalScalesPerExpert, total_scales)) {
        return Result<bool>::failure("MoE experts.scales count overflow");
    }
    moe_plan.global_scales.assign(static_cast<size_t>(total_scales), 0.0F);

    for (uint32_t layer_idx = 0U; layer_idx < moe_plan.layers.size(); ++layer_idx) {
        const MoeLayerPlan& layer = moe_plan.layers[layer_idx];
        if (!layer.per_expert_src_names.empty()) {
            if (auto r = calibrate_moe_nvfp4_layer_2d(options, ckpt, layout, layer, layer_idx,
                                                      quant_backend, moe_plan.global_scales);
                !r.ok()) {
                return r;
            }
            continue;
        }

        auto gu_res = ckpt.tensor_bytes(layer.gate_up_src_name);
        if (!gu_res.ok()) {
            return Result<bool>::failure(std::move(gu_res.error));
        }
        auto dn_res = ckpt.tensor_bytes(layer.down_src_name);
        if (!dn_res.ok()) {
            return Result<bool>::failure(std::move(dn_res.error));
        }

        const uint64_t gate_slice_bytes = static_cast<uint64_t>(layout.intermediate_size) *
                                          static_cast<uint64_t>(layout.hidden_size) *
                                          static_cast<uint64_t>(dtype_size(layer.gate_up_dtype));
        const uint64_t gu_expert_bytes = gate_slice_bytes * 2ULL;
        const uint64_t dn_expert_bytes = static_cast<uint64_t>(layout.hidden_size) *
                                         static_cast<uint64_t>(layout.intermediate_size) *
                                         static_cast<uint64_t>(dtype_size(layer.down_dtype));
        if (gu_res.value->size() != static_cast<size_t>(layout.num_experts * gu_expert_bytes) ||
            dn_res.value->size() != static_cast<size_t>(layout.num_experts * dn_expert_bytes)) {
            return Result<bool>::failure(std::format(
                "3D expert tensor byte size mismatch during calibration on layer {}", layer_idx));
        }

        for (uint32_t e = 0U; e < layout.num_experts; ++e) {
            const uint64_t gu_off = static_cast<uint64_t>(e) * gu_expert_bytes;
            const uint64_t dn_off = static_cast<uint64_t>(e) * dn_expert_bytes;
            const MoeExpertSourceView src{
                .layer_index = layer.layer_index,
                .expert_index = e,
                .gate_bytes = gu_res.value->subspan(static_cast<size_t>(gu_off),
                                                    static_cast<size_t>(gate_slice_bytes)),
                .up_bytes = gu_res.value->subspan(static_cast<size_t>(gu_off + gate_slice_bytes),
                                                  static_cast<size_t>(gate_slice_bytes)),
                .down_bytes = dn_res.value->subspan(static_cast<size_t>(dn_off),
                                                    static_cast<size_t>(dn_expert_bytes)),
                .gate_up_dtype = layer.gate_up_dtype,
                .down_dtype = layer.down_dtype,
            };
            auto scales_res =
                calibrate_moe_nvfp4_expert_scales(quant_backend, layout, src, options.nvfp4_method);
            ckpt.advise_dontneed_subrange(layer.gate_up_src_name, gu_off, gu_expert_bytes);
            ckpt.advise_dontneed_subrange(layer.down_src_name, dn_off, dn_expert_bytes);
            if (!scales_res.ok()) {
                ckpt.advise_dontneed(layer.gate_up_src_name);
                ckpt.advise_dontneed(layer.down_src_name);
                return Result<bool>::failure(std::move(scales_res.error));
            }
            const auto base =
                static_cast<size_t>(((static_cast<uint64_t>(layer_idx) * layout.num_experts) + e) *
                                    kWarpMoeNvfp4GlobalScalesPerExpert);
            moe_plan.global_scales[base + 0U] = (*scales_res.value)[0];
            moe_plan.global_scales[base + 1U] = (*scales_res.value)[1];
            moe_plan.global_scales[base + 2U] = (*scales_res.value)[2];
        }
        ckpt.advise_dontneed(layer.gate_up_src_name);
        ckpt.advise_dontneed(layer.down_src_name);
    }
    return Result<bool>::success(true);
}

Result<bool> calibrate_single_planned_tensor(const ConvertOptions& options,
                                             const SafetensorsCheckpoint& ckpt, PlannedTensor& pt,
                                             const ConvertQuantBackend& quant_backend,
                                             std::vector<std::byte>& src_scratch) {
    DType src_dtype = DType::BF16;
    auto src_res = load_planned_tensor_source(ckpt, pt, src_scratch, src_dtype);
    if (!src_res.ok()) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure(std::move(src_res.error));
    }

    const ConvertQuantRequest req{
        .tensor_name = pt.desc.name,
        .src_names = pt.src_names,
        .src_bytes = *src_res.value,
        .src_dtype = src_dtype,
        .codec = pt.desc.codec,
        .rows = pt.desc.shape[0],
        .cols = pt.desc.shape[1],
        .layer_index = pt.layer_index,
        .global_scale = 0.0F,
        .nvfp4_method = resolve_tensor_nvfp4_method(options, pt.desc.section),
        .fp8_method = resolve_tensor_fp8_method(options, pt.desc.section),
    };
    auto gs_res = quant_backend.calibrate_global_scale(quant_backend.ctx, req);
    advise_dontneed_planned_sources(ckpt, pt);
    if (!gs_res.ok()) {
        return Result<bool>::failure(std::format("failed to calibrate global_scale for '{}': {}",
                                                 pt.desc.name, gs_res.error));
    }
    const float gs = *gs_res.value;
    if (!std::isfinite(gs) || gs <= 0.0F) {
        return Result<bool>::failure(std::format(
            "calibrated global_scale for '{}' must be finite positive (got {})", pt.desc.name, gs));
    }
    pt.desc.global_scale = gs;
    return Result<bool>::success(true);
}

bool is_backend_quant_codec(WarpCodec codec) noexcept {
    return codec == WarpCodec::FP8 || codec == WarpCodec::NVFP4_PLANES;
}

bool has_backend_tensor(std::span<const PlannedTensor> tensors) noexcept {
    return std::ranges::any_of(tensors, [](const PlannedTensor& pt) noexcept {
        return is_backend_quant_codec(pt.desc.codec);
    });
}

bool layout_needs_quant_backend(const LayoutPlan& layout) noexcept {
    if (is_backend_quant_codec(layout.embed_plan.desc.codec) ||
        (layout.moe_plan.has_value() && layout.moe_plan->layout.codec == WarpCodec::NVFP4_PLANES)) {
        return true;
    }
    if (has_backend_tensor(layout.dense_plan)) {
        return true;
    }
    return layout.drafter_plan.has_value() && layout.drafter_plan->use_quant_backend &&
           has_backend_tensor(layout.drafter_plan->tensors);
}

Result<bool> calibrate_planned_tensor_list(const ConvertOptions& options,
                                           const SafetensorsCheckpoint& ckpt,
                                           std::span<PlannedTensor> tensors,
                                           const ConvertQuantBackend& quant_backend,
                                           std::vector<std::byte>& src_scratch) {
    for (PlannedTensor& pt : tensors) {
        if (!is_backend_quant_codec(pt.desc.codec)) {
            continue;
        }
        if (auto r = calibrate_single_planned_tensor(options, ckpt, pt, quant_backend, src_scratch);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> calibrate_backend_global_scales(const ConvertOptions& options,
                                             const SafetensorsCheckpoint& ckpt,
                                             const SafetensorsCheckpoint* drafter_ckpt,
                                             LayoutPlan& layout,
                                             const ConvertQuantBackend* quant_backend) {
    if (!layout_needs_quant_backend(layout)) {
        return Result<bool>::success(true);
    }

    if (quant_backend == nullptr || quant_backend->calibrate_global_scale == nullptr ||
        quant_backend->quantize_tensor == nullptr) {
        return Result<bool>::failure(
            "FP8/NVFP4_PLANES conversion requires a ConvertQuantBackend with "
            "calibrate_global_scale and quantize_tensor (zero silent CPU fallback)");
    }

    std::vector<std::byte> src_scratch;
    if (is_backend_quant_codec(layout.embed_plan.desc.codec)) {
        if (auto r = calibrate_single_planned_tensor(options, ckpt, layout.embed_plan,
                                                     *quant_backend, src_scratch);
            !r.ok()) {
            return r;
        }
    }
    if (auto r = calibrate_planned_tensor_list(options, ckpt, layout.dense_plan, *quant_backend,
                                               src_scratch);
        !r.ok()) {
        return r;
    }
    if (layout.drafter_plan.has_value() && layout.drafter_plan->use_quant_backend) {
        if (drafter_ckpt == nullptr) {
            return Result<bool>::failure(
                "internal error: missing drafter checkpoint during global_scale calibration");
        }
        if (auto r = calibrate_planned_tensor_list(
                options, *drafter_ckpt, layout.drafter_plan->tensors, *quant_backend, src_scratch);
            !r.ok()) {
            return r;
        }
    }

    if (layout.moe_plan.has_value() && layout.moe_plan->layout.codec == WarpCodec::NVFP4_PLANES) {
        return calibrate_moe_nvfp4_global_scales(options, ckpt, *layout.moe_plan, *quant_backend);
    }
    return Result<bool>::success(true);
}

nlohmann::json build_meta_footprint(const CommonMetaInputs& inputs, bool has_readout) {
    nlohmann::json footprint{
        {"meta", 0ULL},
        {"tokenizer", static_cast<uint64_t>(inputs.tokenizer.bytes.size())},
        {"tensors.index", inputs.sizes.tensor_index},
        {"embeddings", inputs.sizes.embeddings},
        {"dense", inputs.sizes.dense},
    };
    if (has_readout) {
        footprint["readout"] = inputs.sizes.readout;
    }
    const auto optional_sections = std::to_array<std::pair<std::string_view, uint64_t>>({
        {kSectionExpertsLayout, inputs.sizes.experts_layout},
        {kSectionExpertsScales, inputs.sizes.experts_scales},
        {kSectionExpertsProf, inputs.sizes.experts_prof},
        {kSectionDrafterVocab, inputs.sizes.drafter_vocab},
        {kSectionExperts, inputs.sizes.experts},
        {kSectionPle, inputs.sizes.ple},
        {kSectionDrafterMtp, inputs.sizes.drafter_mtp},
        {kSectionDrafterDflash2, inputs.sizes.drafter_dflash2},
        {kSectionVision, inputs.sizes.vision},
        {kSectionAudio, inputs.sizes.audio},
        {kSectionGemma4Unified, inputs.sizes.gemma4_unified},
    });
    for (const auto& [name, size] : optional_sections) {
        if (size > 0ULL) {
            footprint[std::string(name)] = size;
        }
    }
    return footprint;
}

void populate_optional_meta_fields(nlohmann::json& meta_json, CommonMetaInputs& inputs,
                                   const std::optional<ReadoutPlan>& readout_plan) {
    if (!inputs.variant_codec.empty()) {
        meta_json["variant_codec"] = std::move(inputs.variant_codec);
    }
    if (!inputs.task_prompts.is_null()) {
        meta_json["task_prompts"] = std::move(inputs.task_prompts);
    }
    if (!inputs.pooling_config.is_null()) {
        meta_json["pooling_config"] = std::move(inputs.pooling_config);
    }
    if (inputs.sizes.ple > 0ULL) {
        meta_json["ple"] = std::move(inputs.section_meta.ple);
    }
    if (inputs.sizes.drafter_mtp > 0ULL || inputs.sizes.drafter_dflash2 > 0ULL) {
        meta_json["drafter"] = std::move(inputs.section_meta.drafter);
    }
    if (inputs.sizes.vision > 0ULL || inputs.sizes.gemma4_unified > 0ULL) {
        meta_json["vision_config"] = std::move(inputs.section_meta.vision);
    }
    if (inputs.sizes.audio > 0ULL || inputs.sizes.gemma4_unified > 0ULL) {
        meta_json["audio_config"] = std::move(inputs.section_meta.audio);
    }
    if (readout_plan.has_value()) {
        meta_json["readout_temperature"] = readout_plan->temperature;
        meta_json["readout_protocol"] = readout_plan->protocol;
        meta_json["readout_codes"] = readout_plan->readout_codes;
        meta_json["readout_token_ids"] = readout_plan->readout_token_ids;
        meta_json["release_manifest"] = readout_plan->release_manifest;
    }
}

Result<std::string> build_meta_json(const ConvertOptions& options, const std::string& model_id,
                                    CommonMetaInputs& inputs,
                                    const std::optional<ReadoutPlan>& readout_plan) {
    std::string detected_repo;
    std::string detected_rev;
    detect_hf_cache_provenance(options.input_dir, detected_repo, detected_rev);

    std::string upstream_repo = options.upstream_repo;
    if (upstream_repo.empty()) {
        upstream_repo = detected_repo.empty() ? inputs.default_upstream_repo : detected_repo;
    }
    std::string upstream_revision = options.upstream_revision;
    if (upstream_revision.empty()) {
        upstream_revision = detected_rev.empty() ? std::string(kDefaultRevision) : detected_rev;
    }

    nlohmann::json modalities = nlohmann::json::array({"text"});
    if (inputs.sizes.vision > 0ULL || inputs.sizes.gemma4_unified > 0ULL) {
        modalities.push_back("image");
    }
    if (inputs.sizes.audio > 0ULL || inputs.sizes.gemma4_unified > 0ULL) {
        modalities.push_back("audio");
    }

    nlohmann::json meta_json{
        {"schema_version", 1},
        {"model_id", model_id},
        {"arch", warp_arch_name(inputs.arch_id)},
        {"pipeline", inputs.pipeline},
        {"upstream_repo", upstream_repo},
        {"upstream_revision", upstream_revision},
        {"modalities", std::move(modalities)},
        {"embed_placement", inputs.embed_placement},
        {"capabilities", std::move(inputs.capabilities)},
        {"tokenizer_format", inputs.tokenizer.format},
        {"footprint", build_meta_footprint(inputs, readout_plan.has_value())},
        {"hf_config", std::move(inputs.hf_config)},
        {"generation_config", std::move(inputs.generation_config)},
        {"tokenizer_config", std::move(inputs.tokenizer.config)},
        {"chat_template", std::move(inputs.tokenizer.chat_template)},
    };
    populate_optional_meta_fields(meta_json, inputs, readout_plan);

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

struct QuantizedPlanSpec {
    std::string name;
    std::string_view section = "dense";
    WarpCodec codec = WarpCodec::INT4_SYM_G32;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t codes_size = 0;
    uint64_t scales_size = 0;
    std::string_view scales_dtype;
    std::string_view scale_layout;
    std::string_view codes_layout;
    uint32_t group_size = 0;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    int32_t layer_index = -1;
};

Result<PlannedTensor> build_quantized_plan(QuantizedPlanSpec spec, uint64_t& cursor) {
    uint64_t codes_offset = 0;
    uint64_t codes_end = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, codes_offset) ||
        !checked_add_u64(codes_offset, spec.codes_size, codes_end)) {
        return Result<PlannedTensor>::failure("section overflow on codes for '" + spec.name + "'");
    }

    uint64_t scales_offset = 0;
    uint64_t next_cursor = codes_end;
    if (spec.scales_size > 0ULL &&
        (!checked_round_up_u64(codes_end, kWarpPlaneAlign, scales_offset) ||
         !checked_add_u64(scales_offset, spec.scales_size, next_cursor))) {
        return Result<PlannedTensor>::failure("section overflow on scales for '" + spec.name + "'");
    }
    cursor = next_cursor;

    PlannedTensor planned;
    planned.desc.name = std::move(spec.name);
    planned.desc.section = std::string(spec.section);
    planned.desc.codec = spec.codec;
    planned.desc.shape = {spec.rows, spec.cols};
    planned.desc.data_offset = codes_offset;
    planned.desc.data_size = spec.codes_size;
    planned.desc.fused_slices = std::move(spec.fused_slices);
    planned.desc.scales_offset = scales_offset;
    planned.desc.scales_size = spec.scales_size;
    planned.desc.scales_dtype = std::string(spec.scales_dtype);
    planned.desc.scale_layout = std::string(spec.scale_layout);
    planned.desc.codes_layout = std::string(spec.codes_layout);
    planned.desc.group_size = spec.group_size;
    planned.src_names = std::move(spec.src_names);
    planned.layer_index = spec.layer_index;
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<bool> append_quantized_dense_plan(Result<PlannedTensor> pt, LayoutPlan& plan) {
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    ++plan.quantized_tensors;
    return Result<bool>::success(true);
}

} // namespace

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

bool read_pos_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw == 0ULL ||
        raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_non_neg_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_pos_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val) || val <= 0.0) {
        return false;
    }
    out = val;
    return true;
}

Result<uint32_t> parse_eoa_token_id(const nlohmann::json& hf_config) {
    if (const auto it = hf_config.find("eoa_token_index");
        it != hf_config.end() && !it->is_null()) {
        uint32_t val = 0U;
        if (!read_non_neg_u32(hf_config, "eoa_token_index", val)) {
            return Result<uint32_t>::failure(
                "config.json eoa_token_index must be a non-negative integer");
        }
        return Result<uint32_t>::success(val);
    }
    if (const auto it = hf_config.find("eoa_token_id"); it != hf_config.end() && !it->is_null()) {
        uint32_t val = 0U;
        if (!read_non_neg_u32(hf_config, "eoa_token_id", val)) {
            return Result<uint32_t>::failure(
                "config.json eoa_token_id must be a non-negative integer");
        }
        return Result<uint32_t>::success(val);
    }
    return Result<uint32_t>::failure("config.json missing required eoa_token_index / eoa_token_id");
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

Result<PlannedTensor> plan_passthrough_tensor(const SafetensorsCheckpoint& ckpt,
                                              std::string_view name, std::string_view src_name,
                                              std::string_view section, uint64_t& cursor,
                                              int32_t layer_index) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(
            std::format("missing required tensor '{}'", src_name));
    }
    const auto codec = float_dtype_to_codec(info->dtype);
    if (!codec.has_value()) {
        return Result<PlannedTensor>::failure(
            std::format("tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)", src_name,
                        dtype_name(info->dtype)));
    }
    if (info->nbytes == 0ULL) {
        return Result<PlannedTensor>::failure(std::format("tensor '{}' is empty", src_name));
    }

    std::vector<uint64_t> shape = info->shape;
    if (shape.empty()) {
        shape.push_back(1ULL);
    } else {
        for (uint64_t dim : shape) {
            if (dim == 0ULL) {
                return Result<PlannedTensor>::failure(
                    std::format("tensor '{}' has zero dimension in shape", src_name));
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
    planned.desc.name = std::string(name);
    planned.desc.section = std::string(section);
    planned.desc.codec = *codec;
    planned.desc.shape = std::move(shape);
    planned.desc.data_offset = offset;
    planned.desc.data_size = info->nbytes;
    planned.src_names.emplace_back(src_name);
    planned.layer_index = layer_index;
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<bool> append_dense_passthrough(const SafetensorsCheckpoint& ckpt, std::string_view name,
                                      std::string_view src_name, LayoutPlan& plan,
                                      int32_t layer_index) {
    auto pt = plan_passthrough_tensor(ckpt, name, src_name, "dense", plan.dense_size, layer_index);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

Result<bool> append_dense_passthroughs(const SafetensorsCheckpoint& ckpt,
                                       std::string_view dst_prefix, std::string_view src_prefix,
                                       std::span<const std::string_view> suffixes, LayoutPlan& plan,
                                       int32_t layer_index) {
    for (const std::string_view suffix : suffixes) {
        if (auto r = append_dense_passthrough(ckpt, std::format("{}{}", dst_prefix, suffix),
                                              std::format("{}{}", src_prefix, suffix), plan,
                                              layer_index);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> append_dense_i64_checked_tensor(const SafetensorsCheckpoint& ckpt,
                                             std::string_view dst_name, std::string_view src_name,
                                             std::span<const uint64_t> expected_shape,
                                             LayoutPlan& plan, int32_t layer_index) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<bool>::failure(std::format("missing required tensor '{}'", src_name));
    }
    if (info->dtype != DType::I64) {
        return Result<bool>::failure(
            std::format("tensor '{}' must be I64 (got '{}')", src_name, dtype_name(info->dtype)));
    }
    if (info->nbytes == 0ULL || !std::ranges::equal(info->shape, expected_shape)) {
        return Result<bool>::failure(std::format("unexpected shape for I64 tensor '{}'", src_name));
    }

    uint64_t offset = 0ULL;
    uint64_t next_cursor = 0ULL;
    if (!checked_round_up_u64(plan.dense_size, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, info->nbytes, next_cursor)) {
        return Result<bool>::failure(
            std::format("section size overflow planning I64 tensor '{}'", dst_name));
    }
    plan.dense_size = next_cursor;

    PlannedTensor planned;
    planned.desc.name = std::string(dst_name);
    planned.desc.section = "dense";
    planned.desc.codec = WarpCodec::I64;
    planned.desc.shape = info->shape;
    planned.desc.data_offset = offset;
    planned.desc.data_size = info->nbytes;
    planned.src_names.emplace_back(src_name);
    planned.layer_index = layer_index;
    plan.dense_plan.push_back(std::move(planned));
    return Result<bool>::success(true);
}

Result<bool> append_bf16_checked_tensor(const SafetensorsCheckpoint& ckpt,
                                        std::string_view dst_name, std::string_view src_name,
                                        std::span<const uint64_t> expected_shape,
                                        SectionTensorSink sink, int32_t layer_index) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<bool>::failure(std::format("missing required tensor '{}'", src_name));
    }
    if (info->dtype != DType::BF16) {
        return Result<bool>::failure(
            std::format("tensor '{}' must be BF16 (got '{}')", src_name, dtype_name(info->dtype)));
    }
    if (const bool scalar_match =
            expected_shape.size() == 1U && expected_shape[0] == 1ULL && info->shape.empty();
        !scalar_match && !std::ranges::equal(info->shape, expected_shape)) {
        return Result<bool>::failure(std::format("unexpected shape for tensor '{}'", src_name));
    }

    auto pt =
        plan_passthrough_tensor(ckpt, dst_name, src_name, sink.section, *sink.cursor, layer_index);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    sink.tensors->push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

Result<bool> append_fused_bf16_tensor(const SafetensorsCheckpoint& ckpt,
                                      const std::string& dst_name,
                                      std::span<const FusedBf16SliceSpec> slices,
                                      uint64_t expected_k, SectionTensorSink sink,
                                      int32_t layer_index) {
    uint64_t total_n = 0ULL;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        fused_slices.reserve(slices.size());
    }

    for (const FusedBf16SliceSpec& slice : slices) {
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<bool>::failure(
                std::format("missing required tensor '{}'", slice.src_name));
        }
        if (info->dtype != DType::BF16) {
            return Result<bool>::failure(std::format("tensor '{}' must be BF16 (got '{}')",
                                                     slice.src_name, dtype_name(info->dtype)));
        }
        if (info->shape.size() != 2U || info->shape[0] != slice.expected_rows ||
            info->shape[1] != expected_k) {
            return Result<bool>::failure(
                std::format("unexpected shape for linear tensor '{}' (expected [{}, {}])",
                            slice.src_name, slice.expected_rows, expected_k));
        }
        if (!checked_add_u64(total_n, info->shape[0], total_n)) {
            return Result<bool>::failure(
                std::format("row count overflow for fused tensor '{}'", dst_name));
        }
        src_names.push_back(slice.src_name);
        if (slices.size() > 1U) {
            fused_slices.push_back(WarpFusedSlice{.name = slice.label, .rows = info->shape[0]});
        }
    }

    uint64_t numel = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t offset = 0ULL;
    uint64_t next_cursor = 0ULL;
    if (!checked_mul_u64(total_n, expected_k, numel) ||
        !checked_mul_u64(numel, sizeof(uint16_t), total_bytes) ||
        !checked_round_up_u64(*sink.cursor, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, total_bytes, next_cursor)) {
        return Result<bool>::failure(
            std::format("section size overflow planning tensor '{}'", dst_name));
    }
    *sink.cursor = next_cursor;

    PlannedTensor planned;
    planned.desc.name = dst_name;
    planned.desc.section = std::string(sink.section);
    planned.desc.codec = WarpCodec::BF16;
    planned.desc.shape = {total_n, expected_k};
    planned.desc.data_offset = offset;
    planned.desc.data_size = total_bytes;
    planned.desc.fused_slices = std::move(fused_slices);
    planned.src_names = std::move(src_names);
    planned.layer_index = layer_index;
    sink.tensors->push_back(std::move(planned));
    return Result<bool>::success(true);
}

namespace {

struct SharedGemma4VisionTokens {
    uint32_t boi_token_id = 0U;
    uint32_t image_token_id = 0U;
    uint32_t eoi_token_id = 0U;
};

struct SharedGemma4VisionConfig {
    uint32_t num_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_heads = 0U;
    uint32_t num_kv_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t patch_size = 0U;
    uint32_t pooling_kernel_size = 0U;
    uint32_t position_embedding_size = 0U;
    uint32_t max_soft_tokens = 0U;
    uint32_t vision_out_dim = 0U;
    double rope_theta = 0.0;
    double rms_norm_eps = 1.0e-6;
    bool standardize = false;
    bool use_clipped_linears = false;
    SharedGemma4VisionTokens tokens{};
};

Result<double> parse_shared_vision_rope_theta(const nlohmann::json& vis_cfg) {
    if (const auto rp_it = vis_cfg.find("rope_parameters");
        rp_it != vis_cfg.end() && !rp_it->is_null()) {
        if (!rp_it->is_object()) {
            return Result<double>::failure("vision_config.rope_parameters must be a JSON object");
        }
        if (const auto rt_it = rp_it->find("rope_type");
            rt_it != rp_it->end() && !rt_it->is_null()) {
            if (!rt_it->is_string()) {
                return Result<double>::failure(
                    "vision_config.rope_parameters.rope_type must be a string");
            }
            const std::string_view rt = rt_it->get_ref<const std::string&>();
            if (rt != "default" && rt != "axial") {
                return Result<double>::failure(std::format(
                    "unsupported vision_config.rope_parameters.rope_type '{}' (expected 'default' "
                    "or 'axial')",
                    rt));
            }
        }
        double theta = 0.0;
        if (!read_pos_f64(*rp_it, "rope_theta", theta)) {
            return Result<double>::failure(
                "vision_config.rope_parameters missing valid positive rope_theta");
        }
        return Result<double>::success(theta);
    }

    double theta = 0.0;
    if (!read_pos_f64(vis_cfg, "rope_theta", theta)) {
        return Result<double>::failure("vision_config missing valid positive rope_theta");
    }
    return Result<double>::success(theta);
}

Result<bool> parse_shared_vision_geometry(const nlohmann::json& hf_config,
                                          const nlohmann::json& vis_cfg,
                                          SharedGemma4VisionConfig& out) {
    if (!read_pos_u32(vis_cfg, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers) {
        return Result<bool>::failure(
            "vision_config missing valid positive integer num_hidden_layers");
    }
    if (!read_pos_u32(vis_cfg, "hidden_size", out.hidden_size) ||
        !read_pos_u32(vis_cfg, "num_attention_heads", out.num_heads) ||
        !read_pos_u32(vis_cfg, "head_dim", out.head_dim) ||
        !read_pos_u32(vis_cfg, "intermediate_size", out.intermediate_size) ||
        !read_pos_u32(vis_cfg, "patch_size", out.patch_size) ||
        !read_pos_u32(vis_cfg, "pooling_kernel_size", out.pooling_kernel_size)) {
        return Result<bool>::failure(
            "vision_config missing required positive integer geometry fields");
    }
    out.num_kv_heads = out.num_heads;
    if (const auto kv_it = vis_cfg.find("num_key_value_heads");
        kv_it != vis_cfg.end() && !kv_it->is_null() &&
        (!read_pos_u32(vis_cfg, "num_key_value_heads", out.num_kv_heads) ||
         out.num_kv_heads != out.num_heads)) {
        return Result<bool>::failure(
            "vision_config.num_key_value_heads must equal num_attention_heads");
    }
    if (const auto pos_it = vis_cfg.find("position_embedding_size");
        pos_it != vis_cfg.end() && !pos_it->is_null() &&
        !read_pos_u32(vis_cfg, "position_embedding_size", out.position_embedding_size)) {
        return Result<bool>::failure(
            "vision_config.position_embedding_size must be a positive integer");
    }
    if (!read_pos_u32(vis_cfg, "max_soft_tokens", out.max_soft_tokens) &&
        !read_pos_u32(hf_config, "vision_soft_tokens_per_image", out.max_soft_tokens) &&
        !read_pos_u32(vis_cfg, "default_output_length", out.max_soft_tokens)) {
        return Result<bool>::failure(
            "config.json missing valid positive vision_soft_tokens_per_image / "
            "default_output_length");
    }
    return Result<bool>::success(true);
}

Result<SharedGemma4VisionConfig> parse_shared_vision_config(const nlohmann::json& hf_config,
                                                            const nlohmann::json& vis_cfg,
                                                            uint32_t text_hidden_size) {
    SharedGemma4VisionConfig out;
    out.vision_out_dim = text_hidden_size;
    if (auto r = parse_shared_vision_geometry(hf_config, vis_cfg, out); !r.ok()) {
        return Result<SharedGemma4VisionConfig>::failure(std::move(r.error));
    }
    if (!read_non_neg_u32(hf_config, "boi_token_id", out.tokens.boi_token_id) ||
        !read_non_neg_u32(hf_config, "image_token_id", out.tokens.image_token_id) ||
        !read_non_neg_u32(hf_config, "eoi_token_id", out.tokens.eoi_token_id)) {
        return Result<SharedGemma4VisionConfig>::failure(
            "config.json missing required boi_token_id / image_token_id / eoi_token_id");
    }

    auto rope_res = parse_shared_vision_rope_theta(vis_cfg);
    if (!rope_res.ok()) {
        return Result<SharedGemma4VisionConfig>::failure(std::move(rope_res.error));
    }
    out.rope_theta = *rope_res.value;

    if (const auto eps_it = vis_cfg.find("rms_norm_eps");
        eps_it != vis_cfg.end() && !eps_it->is_null() &&
        !read_pos_f64(vis_cfg, "rms_norm_eps", out.rms_norm_eps)) {
        return Result<SharedGemma4VisionConfig>::failure(
            "vision_config.rms_norm_eps must be a finite positive number");
    }

    auto std_res = parse_optional_json_bool(vis_cfg, "standardize");
    if (!std_res.ok()) {
        return Result<SharedGemma4VisionConfig>::failure("vision_config." + std_res.error);
    }
    out.standardize = std_res.value->value_or(false);

    auto clip_res = parse_optional_json_bool(vis_cfg, "use_clipped_linears");
    if (!clip_res.ok()) {
        return Result<SharedGemma4VisionConfig>::failure("vision_config." + clip_res.error);
    }
    out.use_clipped_linears = clip_res.value->value_or(false);
    if (out.use_clipped_linears) {
        return Result<SharedGemma4VisionConfig>::failure(
            "vision_config.use_clipped_linears=true is not supported");
    }
    return Result<SharedGemma4VisionConfig>::success(out);
}

Result<bool> plan_shared_vision_non_layer(const SafetensorsCheckpoint& ckpt,
                                          std::string_view src_root, SharedGemma4VisionConfig& vcfg,
                                          VisionPlan& vis) {
    uint64_t patch_area = 0ULL;
    uint64_t patch_dim = 0ULL;
    if (!checked_mul_u64(vcfg.patch_size, vcfg.patch_size, patch_area) ||
        !checked_mul_u64(patch_area, 3ULL, patch_dim)) {
        return Result<bool>::failure("vision patch dimension overflow");
    }

    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const std::array<uint64_t, 2> input_proj_shape{vcfg.hidden_size, patch_dim};
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.vision_tower.patch_embedder.input_proj.weight",
            std::format("{}vision_tower.patch_embedder.input_proj.weight", src_root),
            input_proj_shape, sink);
        !r.ok()) {
        return r;
    }

    const std::string pos_src =
        std::format("{}vision_tower.patch_embedder.position_embedding_table", src_root);
    const TensorInfo* pos_info = ckpt.find(pos_src);
    if (pos_info == nullptr) {
        return Result<bool>::failure(std::format("missing required vision tensor '{}'", pos_src));
    }
    if (pos_info->shape.size() != 3U || pos_info->shape[0] != 2ULL || pos_info->shape[1] == 0ULL ||
        pos_info->shape[1] > std::numeric_limits<uint32_t>::max() ||
        pos_info->shape[2] != vcfg.hidden_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' must have shape [2, P, {}]",
                                                 pos_src, vcfg.hidden_size));
    }
    if (vcfg.position_embedding_size == 0U) {
        vcfg.position_embedding_size = static_cast<uint32_t>(pos_info->shape[1]);
    } else if (pos_info->shape[1] != vcfg.position_embedding_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' dim 1 ({}) does not match "
                                                 "vision_config.position_embedding_size ({})",
                                                 pos_src, pos_info->shape[1],
                                                 vcfg.position_embedding_size));
    }
    const std::array<uint64_t, 3> pos_shape{2ULL, vcfg.position_embedding_size, vcfg.hidden_size};
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.vision_tower.patch_embedder.position_embedding_table", pos_src, pos_shape,
            sink);
        !r.ok()) {
        return r;
    }

    if (vcfg.standardize) {
        const std::array<uint64_t, 1> hidden_shape{vcfg.hidden_size};
        if (auto r = append_bf16_checked_tensor(ckpt, "model.vision_tower.std_bias",
                                                std::format("{}vision_tower.std_bias", src_root),
                                                hidden_shape, sink);
            !r.ok()) {
            return r;
        }
        if (auto r = append_bf16_checked_tensor(ckpt, "model.vision_tower.std_scale",
                                                std::format("{}vision_tower.std_scale", src_root),
                                                hidden_shape, sink);
            !r.ok()) {
            return r;
        }
    }

    const std::array<uint64_t, 2> embed_proj_shape{vcfg.vision_out_dim, vcfg.hidden_size};
    return append_bf16_checked_tensor(
        ckpt, "model.embed_vision.embedding_projection.weight",
        std::format("{}embed_vision.embedding_projection.weight", src_root), embed_proj_shape,
        sink);
}

Result<bool> plan_shared_vision_layer_attn(const SafetensorsCheckpoint& ckpt,
                                           const SharedGemma4VisionConfig& vcfg,
                                           const std::string& dst_p, const std::string& src_p,
                                           int32_t layer_i32, VisionPlan& vis) {
    uint64_t q_dim = 0ULL;
    uint64_t kv_dim = 0ULL;
    if (!checked_mul_u64(vcfg.num_heads, vcfg.head_dim, q_dim) ||
        !checked_mul_u64(vcfg.num_kv_heads, vcfg.head_dim, kv_dim)) {
        return Result<bool>::failure("vision layer dimension overflow");
    }

    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 1> head_1d{vcfg.head_dim};
    const std::array<uint64_t, 2> o_shape{vcfg.hidden_size, q_dim};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "input_layernorm.weight",
                                            src_p + "input_layernorm.weight", hidden_1d, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 3> qkv_slices{
        FusedBf16SliceSpec{
            .label = "q_proj",
            .src_name = src_p + "self_attn.q_proj.linear.weight",
            .expected_rows = q_dim,
        },
        FusedBf16SliceSpec{
            .label = "k_proj",
            .src_name = src_p + "self_attn.k_proj.linear.weight",
            .expected_rows = kv_dim,
        },
        FusedBf16SliceSpec{
            .label = "v_proj",
            .src_name = src_p + "self_attn.v_proj.linear.weight",
            .expected_rows = kv_dim,
        },
    };
    if (auto r = append_fused_bf16_tensor(ckpt, dst_p + "self_attn.qkv_proj.weight", qkv_slices,
                                          vcfg.hidden_size, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "self_attn.q_norm.weight",
                                       src_p + "self_attn.q_norm.weight", head_1d, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "self_attn.k_norm.weight",
                                       src_p + "self_attn.k_norm.weight", head_1d, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.o_proj.weight",
                                            src_p + "self_attn.o_proj.linear.weight", o_shape, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_p + "post_attention_layernorm.weight",
                                      src_p + "post_attention_layernorm.weight", hidden_1d, sink,
                                      layer_i32);
}

Result<bool> plan_shared_vision_layer_mlp(const SafetensorsCheckpoint& ckpt,
                                          const SharedGemma4VisionConfig& vcfg,
                                          const std::string& dst_p, const std::string& src_p,
                                          int32_t layer_i32, VisionPlan& vis) {
    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 2> down_shape{vcfg.hidden_size, vcfg.intermediate_size};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "pre_feedforward_layernorm.weight",
                                            src_p + "pre_feedforward_layernorm.weight", hidden_1d,
                                            sink, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 2> gu_slices{
        FusedBf16SliceSpec{
            .label = "gate_proj",
            .src_name = src_p + "mlp.gate_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
        FusedBf16SliceSpec{
            .label = "up_proj",
            .src_name = src_p + "mlp.up_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
    };
    if (auto r = append_fused_bf16_tensor(ckpt, dst_p + "mlp.gate_up_proj.weight", gu_slices,
                                          vcfg.hidden_size, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "mlp.down_proj.weight",
                                            src_p + "mlp.down_proj.linear.weight", down_shape, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_p + "post_feedforward_layernorm.weight",
                                      src_p + "post_feedforward_layernorm.weight", hidden_1d, sink,
                                      layer_i32);
}

} // namespace

Result<VisionPlan> plan_gemma4_vision_section(const SafetensorsCheckpoint& ckpt,
                                              std::string_view src_root,
                                              const nlohmann::json& hf_config,
                                              const nlohmann::json& vis_cfg,
                                              uint32_t text_hidden_size) {
    auto vcfg_res = parse_shared_vision_config(hf_config, vis_cfg, text_hidden_size);
    if (!vcfg_res.ok()) {
        return Result<VisionPlan>::failure(std::move(vcfg_res.error));
    }
    SharedGemma4VisionConfig vcfg = *vcfg_res.value;

    VisionPlan vis;
    const size_t non_layer_count = vcfg.standardize ? 5U : 3U;
    constexpr size_t kPerLayerCount = 10U;
    vis.tensors.reserve(non_layer_count + (static_cast<size_t>(vcfg.num_layers) * kPerLayerCount));

    if (auto r = plan_shared_vision_non_layer(ckpt, src_root, vcfg, vis); !r.ok()) {
        return Result<VisionPlan>::failure(std::move(r.error));
    }
    uint64_t non_layer_bytes = 0ULL;
    if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, non_layer_bytes)) {
        return Result<VisionPlan>::failure("vision section non_layer_bytes overflow");
    }
    vis.section_size = non_layer_bytes;

    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    layer_offsets.reserve(vcfg.num_layers);
    layer_sizes.reserve(vcfg.num_layers);
    uint64_t max_layer_bytes = 0ULL;

    for (uint32_t l = 0U; l < vcfg.num_layers; ++l) {
        const uint64_t layer_start = vis.section_size;
        const auto layer_i32 = static_cast<int32_t>(l);
        const std::string dst_p = std::format("model.vision_tower.encoder.layers.{}.", l);
        const std::string src_p = std::format("{}vision_tower.encoder.layers.{}.", src_root, l);
        if (auto r = plan_shared_vision_layer_attn(ckpt, vcfg, dst_p, src_p, layer_i32, vis);
            !r.ok()) {
            return Result<VisionPlan>::failure(std::move(r.error));
        }
        if (auto r = plan_shared_vision_layer_mlp(ckpt, vcfg, dst_p, src_p, layer_i32, vis);
            !r.ok()) {
            return Result<VisionPlan>::failure(std::move(r.error));
        }
        uint64_t layer_end = 0ULL;
        if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, layer_end)) {
            return Result<VisionPlan>::failure("vision layer alignment overflow");
        }
        vis.section_size = layer_end;
        const uint64_t layer_size = layer_end - layer_start;
        layer_offsets.push_back(layer_start);
        layer_sizes.push_back(layer_size);
        max_layer_bytes = std::max(max_layer_bytes, layer_size);
    }

    vis.vision_meta = nlohmann::json{
        {"num_layers", vcfg.num_layers},
        {"hidden_size", vcfg.hidden_size},
        {"num_heads", vcfg.num_heads},
        {"num_kv_heads", vcfg.num_kv_heads},
        {"head_dim", vcfg.head_dim},
        {"intermediate_size", vcfg.intermediate_size},
        {"patch_size", vcfg.patch_size},
        {"pooling_kernel_size", vcfg.pooling_kernel_size},
        {"position_embedding_size", vcfg.position_embedding_size},
        {"max_soft_tokens", vcfg.max_soft_tokens},
        {"rope_theta", vcfg.rope_theta},
        {"rms_norm_eps", vcfg.rms_norm_eps},
        {"standardize", vcfg.standardize},
        {"use_clipped_linears", vcfg.use_clipped_linears},
        {"vision_out_dim", vcfg.vision_out_dim},
        {"boi_token_id", vcfg.tokens.boi_token_id},
        {"image_token_id", vcfg.tokens.image_token_id},
        {"eoi_token_id", vcfg.tokens.eoi_token_id},
        {"fused_projections", true},
        {"non_layer_bytes", non_layer_bytes},
        {"layer_offsets", std::move(layer_offsets)},
        {"layer_sizes", std::move(layer_sizes)},
        {"max_layer_bytes", max_layer_bytes},
    };
    return Result<VisionPlan>::success(std::move(vis));
}

Result<PlannedTensor> plan_int4_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                       const std::vector<SliceSpec>& slices, uint64_t& cursor,
                                       int32_t layer_index, std::string_view section) {
    auto col_res = collect_2d_linear_slices(ckpt, name, slices);
    if (!col_res.ok()) {
        return Result<PlannedTensor>::failure(std::move(col_res.error));
    }
    CollectedSlices& col = *col_res.value;

    if ((col.total_n % kWarpInt4ScaleTileN) != 0ULL ||
        (col.shared_k % kWarpInt4GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "INT4_SYM_G32 tensor '{}' requires N % 64 == 0 and K % 32 == 0 (got [{}, {}])", name,
            col.total_n, col.shared_k));
    }

    uint64_t codes_size = 0;
    uint64_t scales_size = 0;
    if (!checked_mul_u64(col.total_n, col.shared_k / 2ULL, codes_size) ||
        !checked_mul_u64(col.total_n, (col.shared_k / kWarpInt4GroupSize) * sizeof(uint16_t),
                         scales_size)) {
        return Result<PlannedTensor>::failure("INT4_SYM_G32 size overflow for '" + name + "'");
    }

    return build_quantized_plan(
        QuantizedPlanSpec{
            .name = name,
            .section = section,
            .codec = WarpCodec::INT4_SYM_G32,
            .rows = col.total_n,
            .cols = col.shared_k,
            .codes_size = codes_size,
            .scales_size = scales_size,
            .scales_dtype = kWarpInt4ScalesDtype,
            .scale_layout = kWarpInt4ScaleLayout,
            .codes_layout = kWarpInt4CodesLayout,
            .group_size = kWarpInt4GroupSize,
            .fused_slices = std::move(col.fused_slices),
            .src_names = std::move(col.src_names),
            .layer_index = layer_index,
        },
        cursor);
}

Result<PlannedTensor> plan_mxfp8_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                        std::string_view src_name, uint64_t& cursor,
                                        int32_t layer_index, std::string_view section) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(
            std::format("missing required tensor '{}' for MXFP8 '{}'", src_name, name));
    }
    if (info->dtype != DType::BF16) {
        return Result<PlannedTensor>::failure(
            std::format("MXFP8 tensor '{}' requires BF16 source '{}' (got '{}')", name, src_name,
                        dtype_name(info->dtype)));
    }
    if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
        return Result<PlannedTensor>::failure(
            std::format("MXFP8 source tensor '{}' must be a non-empty 2D matrix", src_name));
    }
    const uint64_t rows = info->shape[0];
    const uint64_t cols = info->shape[1];
    if ((cols % kWarpMxfp8GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "MXFP8 tensor '{}' requires cols % 32 == 0 (got [{}, {}])", name, rows, cols));
    }

    uint64_t codes_size = 0;
    const uint64_t scales_size = warp_mxfp8_scale_bytes(rows, cols);
    if (!checked_mul_u64(rows, cols, codes_size) || scales_size == 0ULL) {
        return Result<PlannedTensor>::failure("MXFP8 size overflow for '" + name + "'");
    }

    return build_quantized_plan(
        QuantizedPlanSpec{
            .name = name,
            .section = section,
            .codec = WarpCodec::MXFP8,
            .rows = rows,
            .cols = cols,
            .codes_size = codes_size,
            .scales_size = scales_size,
            .scales_dtype = kWarpMxfp8ScalesDtype,
            .scale_layout = kWarpMxfp8ScaleLayout,
            .codes_layout = {},
            .group_size = kWarpMxfp8GroupSize,
            .fused_slices = {},
            .src_names = {std::string(src_name)},
            .layer_index = layer_index,
        },
        cursor);
}

Result<PlannedTensor> plan_mxfp8_fused_tensor(const SafetensorsCheckpoint& ckpt,
                                              const std::string& name,
                                              const std::vector<SliceSpec>& slices,
                                              uint64_t& cursor, int32_t layer_index,
                                              std::string_view section) {
    auto col_res = collect_2d_linear_slices(ckpt, name, slices);
    if (!col_res.ok()) {
        return Result<PlannedTensor>::failure(std::move(col_res.error));
    }
    CollectedSlices& col = *col_res.value;

    for (const std::string& src_name : col.src_names) {
        if (const TensorInfo* info = ckpt.find(src_name);
            info == nullptr || info->dtype != DType::BF16) {
            return Result<PlannedTensor>::failure(
                std::format("MXFP8 tensor '{}' requires BF16 source '{}'", name, src_name));
        }
    }
    if ((col.shared_k % kWarpMxfp8GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(
            std::format("MXFP8 tensor '{}' requires cols % 32 == 0 (got [{}, {}])", name,
                        col.total_n, col.shared_k));
    }

    uint64_t codes_size = 0ULL;
    const uint64_t scales_size = warp_mxfp8_scale_bytes(col.total_n, col.shared_k);
    if (!checked_mul_u64(col.total_n, col.shared_k, codes_size) || scales_size == 0ULL) {
        return Result<PlannedTensor>::failure("MXFP8 size overflow for '" + name + "'");
    }

    return build_quantized_plan(
        QuantizedPlanSpec{
            .name = name,
            .section = section,
            .codec = WarpCodec::MXFP8,
            .rows = col.total_n,
            .cols = col.shared_k,
            .codes_size = codes_size,
            .scales_size = scales_size,
            .scales_dtype = kWarpMxfp8ScalesDtype,
            .scale_layout = kWarpMxfp8ScaleLayout,
            .codes_layout = {},
            .group_size = kWarpMxfp8GroupSize,
            .fused_slices = std::move(col.fused_slices),
            .src_names = std::move(col.src_names),
            .layer_index = layer_index,
        },
        cursor);
}

Result<bool> append_dense_mxfp8(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                                int32_t layer_index) {
    return append_quantized_dense_plan(
        plan_mxfp8_fused_tensor(ckpt, name, slices, plan.dense_size, layer_index), plan);
}

Result<PlannedTensor> plan_fp8_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                      const std::vector<SliceSpec>& slices, uint64_t& cursor,
                                      int32_t layer_index, std::string_view section) {
    auto col_res = collect_2d_linear_slices(ckpt, name, slices);
    if (!col_res.ok()) {
        return Result<PlannedTensor>::failure(std::move(col_res.error));
    }
    CollectedSlices& col = *col_res.value;

    if ((col.shared_k % kWarpFp8MinK) != 0ULL) {
        return Result<PlannedTensor>::failure(
            std::format("FP8 tensor '{}' requires K % 16 == 0 (got [{}, {}])", name, col.total_n,
                        col.shared_k));
    }

    uint64_t codes_size = 0;
    if (!checked_mul_u64(col.total_n, col.shared_k, codes_size)) {
        return Result<PlannedTensor>::failure("FP8 size overflow for '" + name + "'");
    }

    return build_quantized_plan(
        QuantizedPlanSpec{
            .name = name,
            .section = section,
            .codec = WarpCodec::FP8,
            .rows = col.total_n,
            .cols = col.shared_k,
            .codes_size = codes_size,
            .scales_dtype = kWarpFp8ScalesDtype,
            .scale_layout = {},
            .codes_layout = {},
            .fused_slices = std::move(col.fused_slices),
            .src_names = std::move(col.src_names),
            .layer_index = layer_index,
        },
        cursor);
}

Result<PlannedTensor> plan_nvfp4_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                        const std::vector<SliceSpec>& slices, uint64_t& cursor,
                                        int32_t layer_index, std::string_view section) {
    auto col_res = collect_2d_linear_slices(ckpt, name, slices);
    if (!col_res.ok()) {
        return Result<PlannedTensor>::failure(std::move(col_res.error));
    }
    CollectedSlices& col = *col_res.value;

    if ((col.total_n % kWarpNvfp4MinN) != 0ULL || (col.shared_k % kWarpNvfp4MinK) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "NVFP4_PLANES tensor '{}' requires N % 128 == 0 and K % 64 == 0 (got [{}, {}])", name,
            col.total_n, col.shared_k));
    }

    const uint64_t codes_size = warp_nvfp4_codes_bytes(col.total_n, col.shared_k);
    const uint64_t scales_size = warp_nvfp4_scale_bytes(col.total_n, col.shared_k);
    if (codes_size == 0ULL || scales_size == 0ULL) {
        return Result<PlannedTensor>::failure("NVFP4_PLANES size overflow for '" + name + "'");
    }

    return build_quantized_plan(
        QuantizedPlanSpec{
            .name = name,
            .section = section,
            .codec = WarpCodec::NVFP4_PLANES,
            .rows = col.total_n,
            .cols = col.shared_k,
            .codes_size = codes_size,
            .scales_size = scales_size,
            .scales_dtype = kWarpNvfp4ScalesDtype,
            .scale_layout = kWarpNvfp4ScaleLayout,
            .codes_layout = kWarpNvfp4CodesLayout,
            .group_size = kWarpNvfp4GroupSize,
            .fused_slices = std::move(col.fused_slices),
            .src_names = std::move(col.src_names),
            .layer_index = layer_index,
        },
        cursor);
}

Result<bool> append_dense_int4(const SafetensorsCheckpoint& ckpt, const std::string& name,
                               const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                               int32_t layer_index) {
    return append_quantized_dense_plan(
        plan_int4_tensor(ckpt, name, slices, plan.dense_size, layer_index), plan);
}

Result<bool> append_dense_fp8(const SafetensorsCheckpoint& ckpt, const std::string& name,
                              const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                              int32_t layer_index) {
    return append_quantized_dense_plan(
        plan_fp8_tensor(ckpt, name, slices, plan.dense_size, layer_index), plan);
}

Result<bool> append_dense_nvfp4(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                const std::vector<SliceSpec>& slices, LayoutPlan& plan,
                                int32_t layer_index) {
    return append_quantized_dense_plan(
        plan_nvfp4_tensor(ckpt, name, slices, plan.dense_size, layer_index), plan);
}

Result<std::span<const std::byte>> load_planned_tensor_source(const SafetensorsCheckpoint& ckpt,
                                                              const PlannedTensor& pt,
                                                              std::vector<std::byte>& scratch,
                                                              DType& out_dtype) {
    if (pt.src_names.empty()) {
        return Result<std::span<const std::byte>>::failure("internal error: empty src_names for '" +
                                                           pt.desc.name + "'");
    }
    if (pt.src_names.size() == 1U) {
        const TensorInfo* info = ckpt.find(pt.src_names[0]);
        if (info == nullptr) {
            return Result<std::span<const std::byte>>::failure("missing tensor '" +
                                                               pt.src_names[0] + "'");
        }
        out_dtype = info->dtype;
        return ckpt.tensor_bytes(pt.src_names[0]);
    }

    DType first_dtype = DType::BF16;
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < pt.src_names.size(); ++i) {
        const TensorInfo* info = ckpt.find(pt.src_names[i]);
        if (info == nullptr) {
            return Result<std::span<const std::byte>>::failure("missing tensor '" +
                                                               pt.src_names[i] + "'");
        }
        if (i == 0U) {
            first_dtype = info->dtype;
        } else if (info->dtype != first_dtype) {
            return Result<std::span<const std::byte>>::failure("fused tensor '" + pt.desc.name +
                                                               "' has mixed source dtypes");
        }
        if (!checked_add_u64(total_bytes, info->nbytes, total_bytes)) {
            return Result<std::span<const std::byte>>::failure(
                "byte size overflow concatenating fused tensor '" + pt.desc.name + "'");
        }
    }

    scratch.resize(static_cast<size_t>(total_bytes));
    size_t dst_off = 0;
    for (const std::string& src_name : pt.src_names) {
        auto bytes = ckpt.tensor_bytes(src_name);
        if (!bytes.ok()) {
            return Result<std::span<const std::byte>>::failure(std::move(bytes.error));
        }
        if (bytes.value->size() > scratch.size() - dst_off) {
            return Result<std::span<const std::byte>>::failure(
                "slice byte size mismatch for fused tensor '" + pt.desc.name + "'");
        }
        std::memcpy(scratch.data() + dst_off, bytes.value->data(), bytes.value->size());
        dst_off += bytes.value->size();
    }
    out_dtype = first_dtype;
    return Result<std::span<const std::byte>>::success(
        std::span<const std::byte>(scratch.data(), scratch.size()));
}

void advise_dontneed_planned_sources(const SafetensorsCheckpoint& ckpt,
                                     const PlannedTensor& pt) noexcept {
    for (const std::string& src_name : pt.src_names) {
        ckpt.advise_dontneed(src_name);
    }
}

Result<MoePlan> init_moe_plan(const ConvertOptions& options, const MoeBlobLayoutSpec& spec) {
    auto moe_layout_res = compute_moe_blob_layout(spec);
    if (!moe_layout_res.ok()) {
        return Result<MoePlan>::failure(std::move(moe_layout_res.error));
    }

    Result<MoeExpertProfile> prof_res =
        options.expert_profile_path.empty()
            ? make_uniform_moe_profile(spec.num_layers, spec.num_experts)
            : load_moe_profile_file(options.expert_profile_path, spec.num_layers, spec.num_experts);
    if (!prof_res.ok()) {
        return Result<MoePlan>::failure(std::move(prof_res.error));
    }
    auto prof_bytes_res = serialize_moe_prof(*prof_res.value);
    if (!prof_bytes_res.ok()) {
        return Result<MoePlan>::failure(std::move(prof_bytes_res.error));
    }

    MoePlan moe_plan;
    moe_plan.layout = std::move(*moe_layout_res.value);
    moe_plan.layout_json_text = serialize_moe_layout_json(moe_plan.layout);
    moe_plan.prof_bytes = std::move(*prof_bytes_res.value);
    moe_plan.layers.reserve(spec.num_layers);
    return Result<MoePlan>::success(std::move(moe_plan));
}

Result<MoeLayerPlan> validate_moe_layer_3d_experts(const SafetensorsCheckpoint& ckpt,
                                                   const Moe3DLayerSpec& spec) {
    const TensorInfo* gu_info = ckpt.find(spec.gate_up_name);
    if (gu_info == nullptr) {
        return Result<MoeLayerPlan>::failure(
            std::format("missing required 3D expert tensor '{}'", spec.gate_up_name));
    }
    if (!float_dtype_to_codec(gu_info->dtype).has_value()) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)",
                        spec.gate_up_name, dtype_name(gu_info->dtype)));
    }
    if (const uint64_t gate_up_rows = static_cast<uint64_t>(spec.moe_intermediate_size) * 2ULL;
        gu_info->shape.size() != 3U || gu_info->shape[0] != spec.num_experts ||
        gu_info->shape[1] != gate_up_rows || gu_info->shape[2] != spec.hidden_size) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' must have shape [{}, {}, {}]", spec.gate_up_name,
                        spec.num_experts, gate_up_rows, spec.hidden_size));
    }

    const TensorInfo* down_info = ckpt.find(spec.down_name);
    if (down_info == nullptr) {
        return Result<MoeLayerPlan>::failure(
            std::format("missing required 3D expert tensor '{}'", spec.down_name));
    }
    if (!float_dtype_to_codec(down_info->dtype).has_value()) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)",
                        spec.down_name, dtype_name(down_info->dtype)));
    }
    if (down_info->shape.size() != 3U || down_info->shape[0] != spec.num_experts ||
        down_info->shape[1] != spec.hidden_size ||
        down_info->shape[2] != spec.moe_intermediate_size) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' must have shape [{}, {}, {}]", spec.down_name,
                        spec.num_experts, spec.hidden_size, spec.moe_intermediate_size));
    }

    return Result<MoeLayerPlan>::success(MoeLayerPlan{
        .layer_index = static_cast<int32_t>(spec.layer_index),
        .gate_up_src_name = std::string(spec.gate_up_name),
        .down_src_name = std::string(spec.down_name),
        .gate_up_dtype = gu_info->dtype,
        .down_dtype = down_info->dtype,
    });
}

} // namespace warp::detail

namespace warp {

namespace {

bool require_non_empty_arg(std::string_view flag, std::span<const std::string_view> args,
                           size_t& index, ConvertCliParseResult& result, std::string& target) {
    if (index >= args.size() || args[index].empty()) {
        result.error = std::format("{} requires a non-empty value", flag);
        result.show_usage = true;
        return false;
    }
    target = std::string(args[index]);
    ++index;
    return true;
}

bool require_path_arg(std::string_view flag, std::span<const std::string_view> args, size_t& index,
                      ConvertCliParseResult& result, std::filesystem::path& target) {
    std::string val;
    if (!require_non_empty_arg(flag, args, index, result, val)) {
        return false;
    }
    target = std::move(val);
    return true;
}

template <typename Enum, typename ParseFn>
bool parse_quant_method_flag(std::string_view flag, std::span<const std::string_view> args,
                             size_t& index, ConvertCliParseResult& result, ParseFn parse_fn,
                             Enum& target) {
    std::string val;
    if (!require_non_empty_arg(flag, args, index, result, val)) {
        return false;
    }
    const auto parsed = parse_fn(val);
    if (!parsed.has_value()) {
        result.error = std::format("invalid {} '{}'", flag, val);
        result.show_usage = true;
        return false;
    }
    target = *parsed;
    return true;
}

std::optional<bool> parse_string_option_flag(std::string_view arg,
                                             std::span<const std::string_view> args, size_t& index,
                                             ConvertCliParseResult& result) {
    ConvertOptions& cfg = result.options.convert;
    if (arg == "--input") {
        return require_path_arg(arg, args, index, result, cfg.input_dir);
    }
    if (arg == "--output") {
        return require_path_arg(arg, args, index, result, cfg.output_path);
    }
    if (arg == "--calibration-dir") {
        return require_path_arg(arg, args, index, result, cfg.calibration_dir);
    }
    if (arg == "--expert-profile") {
        return require_path_arg(arg, args, index, result, cfg.expert_profile_path);
    }
    if (arg == "--drafter-dir") {
        return require_path_arg(arg, args, index, result, cfg.drafter_dir);
    }
    if (arg == "--model-id") {
        return require_non_empty_arg(arg, args, index, result, cfg.model_id);
    }
    if (arg == "--upstream-repo") {
        return require_non_empty_arg(arg, args, index, result, cfg.upstream_repo);
    }
    if (arg == "--upstream-revision") {
        return require_non_empty_arg(arg, args, index, result, cfg.upstream_revision);
    }
    if (arg == "--drafter-repo") {
        return require_non_empty_arg(arg, args, index, result, cfg.drafter_repo);
    }
    if (arg == "--drafter-revision") {
        return require_non_empty_arg(arg, args, index, result, cfg.drafter_revision);
    }
    if (arg == "--drafter-vocab") {
        return require_non_empty_arg(arg, args, index, result, cfg.drafter_vocab_path);
    }
    return std::nullopt;
}

std::optional<bool> parse_quant_option_flag(std::string_view arg,
                                            std::span<const std::string_view> args, size_t& index,
                                            ConvertCliParseResult& result) {
    ConvertOptions& cfg = result.options.convert;
    if (arg == "--nvfp4-method") {
        return parse_quant_method_flag(arg, args, index, result, parse_nvfp4_quant_method,
                                       cfg.nvfp4_method);
    }
    if (arg == "--fp8-method") {
        return parse_quant_method_flag(arg, args, index, result, parse_fp8_quant_method,
                                       cfg.fp8_method);
    }
    if (arg == "--embedding-precision") {
        return parse_quant_method_flag(arg, args, index, result, parse_embedding_precision,
                                       cfg.embedding_precision);
    }
    if (arg == "--dflash2-codec") {
        return parse_quant_method_flag(arg, args, index, result, parse_dflash2_body_codec,
                                       cfg.dflash2_body_codec);
    }
    if (arg == "--device") {
        size_t dev = 0;
        if (index >= args.size() || !detail::parse_cli_size(args[index], dev) ||
            dev > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            result.error = "--device requires a non-negative integer value";
            result.show_usage = true;
            return false;
        }
        cfg.device_index = static_cast<int32_t>(dev);
        ++index;
        return true;
    }
    if (arg == "--threads") {
        if (index >= args.size() || !detail::parse_cli_size(args[index], cfg.num_threads)) {
            result.error = "--threads requires a non-negative integer value";
            result.show_usage = true;
            return false;
        }
        ++index;
        return true;
    }
    return std::nullopt;
}

bool parse_convert_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                        ConvertCliParseResult& result) {
    if (const auto handled = parse_string_option_flag(arg, args, index, result);
        handled.has_value()) {
        return *handled;
    }
    if (const auto handled = parse_quant_option_flag(arg, args, index, result);
        handled.has_value()) {
        return *handled;
    }
    if (arg == "--mxfp8-lm-head") {
        result.options.convert.mxfp8_lm_head = true;
        return true;
    }
    if (arg == "--tied-bf16-lm-head") {
        result.options.convert.mxfp8_lm_head = false;
        return true;
    }
    if (arg == "--fuse-gate-up") {
        result.options.convert.fuse_gate_up = true;
        return true;
    }
    if (arg == "--no-fuse-gate-up") {
        result.options.convert.fuse_gate_up = false;
        return true;
    }
    if (arg == "--dflash2-fuse-qkv") {
        result.options.convert.dflash2_fuse_qkv = true;
        return true;
    }
    if (arg == "--no-dflash2-fuse-qkv") {
        result.options.convert.dflash2_fuse_qkv = false;
        return true;
    }

    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
}

Result<detail::LayoutPlan> plan_arch_layout(const ConvertOptions& options,
                                            const SafetensorsCheckpoint& ckpt,
                                            detail::CommonMetaInputs& meta_inputs) {
    using enum WarpArchId;
    switch (meta_inputs.arch_id) {
    case GEMMA4_UNIFIED:
        return detail::plan_gemma4(options, ckpt, meta_inputs);
    case GEMMA4:
        return detail::plan_gemma4_moe(options, ckpt, meta_inputs);
    case QWEN3_5:
        return detail::plan_qwen3_5(options, ckpt, meta_inputs);
    case QWEN4EXP:
        return detail::plan_qwen4(options, ckpt, meta_inputs);
    case EMBEDDING_GEMMA2:
        return detail::plan_embedding_gemma2(options, ckpt, meta_inputs);
    default:
        return Result<detail::LayoutPlan>::failure("unsupported WarpArchId");
    }
}

Result<bool> plan_optional_drafter(const ConvertOptions& options, WarpArchId arch_id,
                                   const detail::CommonMetaInputs& meta_inputs,
                                   detail::LayoutPlan& layout,
                                   std::optional<SafetensorsCheckpoint>& out_drafter_ckpt) {
    const bool has_dflash2_flags =
        options.dflash2_body_codec != Dflash2BodyCodec::Nvfp4Planes || options.dflash2_fuse_qkv;
    if (options.drafter_dir.empty()) {
        if (!options.drafter_vocab_path.empty()) {
            return Result<bool>::failure("--drafter-vocab requires --drafter-dir");
        }
        if (has_dflash2_flags) {
            return Result<bool>::failure(
                "--dflash2-codec and --dflash2-fuse-qkv require --drafter-dir");
        }
        return Result<bool>::success(true);
    }
    if (arch_id != WarpArchId::QWEN4EXP) {
        if (!options.drafter_vocab_path.empty()) {
            return Result<bool>::failure(
                "--drafter-vocab is only supported for qwen4_moe (drafter/dflash2)");
        }
        if (has_dflash2_flags) {
            return Result<bool>::failure(
                "--dflash2-codec and --dflash2-fuse-qkv are only supported for qwen4_moe "
                "(drafter/dflash2)");
        }
    }
    if (std::error_code ec; !std::filesystem::is_directory(options.drafter_dir, ec)) {
        return Result<bool>::failure("drafter_dir does not exist or is not a directory: '" +
                                     options.drafter_dir.string() + "'");
    }
    auto dckpt_res = SafetensorsCheckpoint::open(options.drafter_dir);
    if (!dckpt_res.ok()) {
        return Result<bool>::failure(std::move(dckpt_res.error));
    }
    out_drafter_ckpt.emplace(std::move(*dckpt_res.value));
    out_drafter_ckpt->advise_sequential();

    size_t drafter_quantized = 0U;
    Result<detail::DrafterPlan> drafter_res = Result<detail::DrafterPlan>::failure(
        "drafter/mtp is only supported for gemma4_unified and gemma4; drafter/dflash2 is only "
        "supported for qwen4_moe");
    if (arch_id == WarpArchId::GEMMA4_UNIFIED || arch_id == WarpArchId::GEMMA4) {
        drafter_res = detail::plan_drafter_mtp(options, arch_id, *out_drafter_ckpt, meta_inputs,
                                               drafter_quantized);
    } else if (arch_id == WarpArchId::QWEN4EXP) {
        drafter_res = detail::plan_drafter_dflash2(options, *out_drafter_ckpt, meta_inputs,
                                                   drafter_quantized);
    }
    if (!drafter_res.ok()) {
        return Result<bool>::failure(std::move(drafter_res.error));
    }
    layout.quantized_tensors += drafter_quantized;
    layout.drafter_plan = std::move(*drafter_res.value);
    return Result<bool>::success(true);
}

WarpTensorIndex build_tensor_index(const detail::LayoutPlan& layout) {
    WarpTensorIndex tensor_index;
    tensor_index.schema_version = 1U;
    size_t tensor_cap = 1U + layout.dense_plan.size();
    if (layout.readout_plan.has_value()) {
        ++tensor_cap;
    }
    if (layout.unified_plan.has_value()) {
        tensor_cap += layout.unified_plan->tensors.size();
    }
    if (layout.drafter_plan.has_value()) {
        tensor_cap += layout.drafter_plan->tensors.size();
    }
    if (layout.vision_plan.has_value()) {
        tensor_cap += layout.vision_plan->tensors.size();
    }
    if (layout.audio_plan.has_value()) {
        tensor_cap += layout.audio_plan->tensors.size();
    }
    tensor_index.tensors.reserve(tensor_cap);
    if (layout.readout_plan.has_value()) {
        tensor_index.tensors.push_back(layout.readout_plan->tensor.desc);
    }
    if (layout.unified_plan.has_value()) {
        for (const detail::PlannedTensor& pt : layout.unified_plan->tensors) {
            tensor_index.tensors.push_back(pt.desc);
        }
    }
    tensor_index.tensors.push_back(layout.embed_plan.desc);
    for (const detail::PlannedTensor& pt : layout.dense_plan) {
        tensor_index.tensors.push_back(pt.desc);
    }
    if (layout.drafter_plan.has_value()) {
        for (const detail::PlannedTensor& pt : layout.drafter_plan->tensors) {
            tensor_index.tensors.push_back(pt.desc);
        }
    }
    if (layout.vision_plan.has_value()) {
        for (const detail::PlannedTensor& pt : layout.vision_plan->tensors) {
            tensor_index.tensors.push_back(pt.desc);
        }
    }
    if (layout.audio_plan.has_value()) {
        for (const detail::PlannedTensor& pt : layout.audio_plan->tensors) {
            tensor_index.tensors.push_back(pt.desc);
        }
    }
    return tensor_index;
}

void populate_meta_section_sizes(const detail::LayoutPlan& layout, uint64_t tensor_index_size,
                                 detail::CommonMetaInputs& meta_inputs) {
    meta_inputs.sizes.tensor_index = tensor_index_size;
    meta_inputs.sizes.readout = layout.readout_size;
    meta_inputs.sizes.embeddings = layout.embeddings_size;
    meta_inputs.sizes.dense = layout.dense_size;
    if (layout.moe_plan.has_value()) {
        meta_inputs.sizes.experts_layout =
            static_cast<uint64_t>(layout.moe_plan->layout_json_text.size());
        meta_inputs.sizes.experts_scales = layout.moe_plan->layout.experts_scales_bytes;
        meta_inputs.sizes.experts_prof = static_cast<uint64_t>(layout.moe_plan->prof_bytes.size());
        meta_inputs.sizes.experts = layout.moe_plan->layout.total_experts_bytes;
    }
    if (layout.ple_plan.has_value()) {
        meta_inputs.sizes.ple = layout.ple_plan->section_size;
        meta_inputs.section_meta.ple = layout.ple_plan->ple_meta;
    }
    if (layout.drafter_plan.has_value()) {
        if (layout.drafter_plan->section_name == kSectionDrafterDflash2) {
            meta_inputs.sizes.drafter_dflash2 = layout.drafter_plan->section_size;
        } else {
            meta_inputs.sizes.drafter_mtp = layout.drafter_plan->section_size;
        }
        meta_inputs.sizes.drafter_vocab =
            static_cast<uint64_t>(layout.drafter_plan->vocab_section_bytes.size());
        meta_inputs.section_meta.drafter = layout.drafter_plan->meta_json;
    }
    if (layout.vision_plan.has_value()) {
        meta_inputs.sizes.vision = layout.vision_plan->section_size;
        meta_inputs.section_meta.vision = layout.vision_plan->vision_meta;
    }
    if (layout.audio_plan.has_value()) {
        meta_inputs.sizes.audio = layout.audio_plan->section_size;
        meta_inputs.section_meta.audio = layout.audio_plan->audio_meta;
    }
    if (layout.unified_plan.has_value()) {
        meta_inputs.sizes.gemma4_unified = layout.unified_plan->section_size;
        meta_inputs.section_meta.vision = layout.unified_plan->vision_meta;
        meta_inputs.section_meta.audio = layout.unified_plan->audio_meta;
    }
}

} // namespace

std::optional<Nvfp4QuantMethod> parse_nvfp4_quant_method(std::string_view name) noexcept {
    using enum Nvfp4QuantMethod;
    if (name == "auto") {
        return Auto;
    }
    if (name == "rtn") {
        return Rtn;
    }
    if (name == "4over6" || name == "four_over_six") {
        return FourOverSix;
    }
    if (name == "gptq") {
        return Gptq;
    }
    if (name == "gptq-static" || name == "gptq_static") {
        return GptqStatic;
    }
    if (name == "awq-lite-46" || name == "awq_lite_46") {
        return AwqLite46;
    }
    return std::nullopt;
}

std::optional<Fp8QuantMethod> parse_fp8_quant_method(std::string_view name) noexcept {
    using enum Fp8QuantMethod;
    if (name == "auto") {
        return Auto;
    }
    if (name == "absmax") {
        return Absmax;
    }
    if (name == "mse") {
        return Mse;
    }
    if (name == "gptq") {
        return Gptq;
    }
    return std::nullopt;
}

std::optional<EmbeddingPrecision> parse_embedding_precision(std::string_view name) noexcept {
    using enum EmbeddingPrecision;
    if (name == "bf16") {
        return BF16;
    }
    if (name == "fp8") {
        return FP8;
    }
    if (name == "mxfp8") {
        return MXFP8;
    }
    return std::nullopt;
}

std::optional<Dflash2BodyCodec> parse_dflash2_body_codec(std::string_view name) noexcept {
    using enum Dflash2BodyCodec;
    if (name == "nvfp4" || name == "nvfp4_planes") {
        return Nvfp4Planes;
    }
    if (name == "fp8") {
        return Fp8;
    }
    return std::nullopt;
}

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
           "  --mxfp8-lm-head            Emit untied MXFP8 (VEC32_UE8M0) lm_head in dense\n"
           "  --tied-bf16-lm-head        Keep tied BF16 lm_head (default)\n"
           "  --drafter-dir <path>       Optional HF drafter dir (drafter/mtp or drafter/dflash2)\n"
           "  --drafter-repo <repo>      Upstream Hugging Face repo id override for drafter\n"
           "  --drafter-revision <rev>   Upstream Hugging Face revision override for drafter\n"
           "  --drafter-vocab <path>     Optional token-ID shortlist file for drafter/vocab\n"
           "  --dflash2-codec <codec>    DFlash 2 body codec: nvfp4|fp8 (default: nvfp4)\n"
           "  --dflash2-fuse-qkv         Fuse DFlash 2 self_attn q/k/v into qkv_proj\n"
           "  --no-dflash2-fuse-qkv      Keep DFlash 2 self_attn q/k/v separate (default)\n"
           "  --calibration-dir <dir>    Directory containing per-layer calibration Hessians\n"
           "  --expert-profile <path>    Optional MoE profile (.prof or .json) for experts.prof\n"
           "  --nvfp4-method <method>    NVFP4 method: "
           "auto|rtn|4over6|gptq|gptq-static|awq-lite-46\n"
           "  --fp8-method <method>      FP8 method: auto|absmax|mse|gptq\n"
           "  --embedding-precision <p>  Embedding precision: bf16|fp8|mxfp8 (default: bf16)\n"
           "  --device <idx>             CUDA device index for GPU quantization (default: 0)\n"
           "  --fuse-gate-up             Fuse MLP gate_proj + up_proj into gate_up_proj (default)\n"
           "  --no-fuse-gate-up          Keep MLP gate_proj and up_proj separate\n"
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
    return convert_hf_to_warp(options, nullptr);
}

Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options,
                                          const ConvertQuantBackend* quant_backend) {
    if (std::error_code ec;
        options.input_dir.empty() || !std::filesystem::is_directory(options.input_dir, ec)) {
        return Result<ConvertSummary>::failure("input_dir does not exist or is not a directory: '" +
                                               options.input_dir.string() + "'");
    }
    if (options.output_path.empty()) {
        return Result<ConvertSummary>::failure("output_path must not be empty");
    }

    auto inputs_res = detail::load_common_meta_inputs(options.input_dir);
    if (!inputs_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(inputs_res.error));
    }
    detail::CommonMetaInputs& meta_inputs = *inputs_res.value;
    const WarpArchId arch_id = meta_inputs.arch_id;

    auto ckpt_res = SafetensorsCheckpoint::open(options.input_dir);
    if (!ckpt_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(ckpt_res.error));
    }
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;
    ckpt.advise_sequential();

    auto layout_res = plan_arch_layout(options, ckpt, meta_inputs);
    if (!layout_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(layout_res.error));
    }
    detail::LayoutPlan& layout = *layout_res.value;

    std::optional<SafetensorsCheckpoint> drafter_ckpt;
    if (auto dr_res = plan_optional_drafter(options, arch_id, meta_inputs, layout, drafter_ckpt);
        !dr_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(dr_res.error));
    }

    const SafetensorsCheckpoint* drafter_ckpt_ptr =
        drafter_ckpt.has_value() ? &(*drafter_ckpt) : nullptr;
    if (auto cal_res = detail::calibrate_backend_global_scales(options, ckpt, drafter_ckpt_ptr,
                                                               layout, quant_backend);
        !cal_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(cal_res.error));
    }

    const WarpTensorIndex tensor_index = build_tensor_index(layout);
    const std::string tensor_index_text = serialize_tensor_index(tensor_index);

    const std::string model_id =
        options.model_id.empty() ? meta_inputs.default_model_id : options.model_id;
    populate_meta_section_sizes(layout, static_cast<uint64_t>(tensor_index_text.size()),
                                meta_inputs);
    auto meta_text_res =
        detail::build_meta_json(options, model_id, meta_inputs, layout.readout_plan);
    if (!meta_text_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(meta_text_res.error));
    }

    const detail::StreamMetaSections meta_sections{
        .meta_text = *meta_text_res.value,
        .tokenizer_bytes = meta_inputs.tokenizer.bytes,
        .tensor_index_text = tensor_index_text,
    };
    auto summary_res = detail::stream_warp_sections(options, arch_id, ckpt, meta_sections, layout,
                                                    quant_backend, drafter_ckpt_ptr);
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

Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>
calibrate_moe_nvfp4_expert_scales(const ConvertQuantBackend& quant_backend,
                                  const MoeExpertBlobLayout& layout, const MoeExpertSourceView& src,
                                  Nvfp4QuantMethod nvfp4_method) {
    if (layout.codec != WarpCodec::NVFP4_PLANES) {
        return Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>::failure(
            "calibrate_moe_nvfp4_expert_scales requires NVFP4_PLANES layout");
    }
    if (quant_backend.calibrate_global_scale == nullptr) {
        return Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>::failure(
            "ConvertQuantBackend missing calibrate_global_scale callback");
    }

    const std::array<std::string, kWarpMoeNvfp4GlobalScalesPerExpert> names = {
        std::format("model.language_model.layers.{}.experts.{}.gate_proj", src.layer_index,
                    src.expert_index),
        std::format("model.language_model.layers.{}.experts.{}.up_proj", src.layer_index,
                    src.expert_index),
        std::format("model.language_model.layers.{}.experts.{}.down_proj", src.layer_index,
                    src.expert_index),
    };
    struct MatrixSpec {
        std::span<const std::byte> bytes;
        DType dtype;
        uint64_t rows;
        uint64_t cols;
    };
    const std::array<MatrixSpec, kWarpMoeNvfp4GlobalScalesPerExpert> specs = {
        {
            {
                .bytes = src.gate_bytes,
                .dtype = src.gate_up_dtype,
                .rows = layout.intermediate_size,
                .cols = layout.hidden_size,
            },
            {
                .bytes = src.up_bytes,
                .dtype = src.gate_up_dtype,
                .rows = layout.intermediate_size,
                .cols = layout.hidden_size,
            },
            {
                .bytes = src.down_bytes,
                .dtype = src.down_dtype,
                .rows = layout.hidden_size,
                .cols = layout.intermediate_size,
            },
        },
    };

    std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert> scales{};
    for (size_t i = 0; i < kWarpMoeNvfp4GlobalScalesPerExpert; ++i) {
        const ConvertQuantRequest req{
            .tensor_name = names[i],
            .src_names = {},
            .src_bytes = specs[i].bytes,
            .src_dtype = specs[i].dtype,
            .codec = WarpCodec::NVFP4_PLANES,
            .rows = specs[i].rows,
            .cols = specs[i].cols,
            .layer_index = src.layer_index,
            .global_scale = 0.0F,
            .nvfp4_method = nvfp4_method,
            .fp8_method = Fp8QuantMethod::Auto,
        };
        auto gs_res = quant_backend.calibrate_global_scale(quant_backend.ctx, req);
        if (!gs_res.ok()) {
            return Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>::failure(
                std::format("failed to calibrate global_scale for '{}': {}", names[i],
                            gs_res.error));
        }
        const float gs = *gs_res.value;
        if (!std::isfinite(gs) || gs <= 0.0F) {
            return Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>::failure(
                std::format("calibrated global_scale for '{}' must be finite positive (got {})",
                            names[i], gs));
        }
        scales[i] = gs;
    }
    return Result<std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>>::success(scales);
}

namespace {

struct Nvfp4ExpertPlaneSpec {
    std::string_view tensor_name;
    std::span<const std::byte> src_bytes;
    DType dtype = DType::BF16;
    uint64_t rows = 0ULL;
    uint64_t cols = 0ULL;
    uint64_t codes_offset = 0ULL;
    uint64_t codes_bytes = 0ULL;
    uint64_t scales_offset = 0ULL;
    uint64_t scales_bytes = 0ULL;
    float global_scale = 0.0F;
};

// Quantizes one NVFP4_PLANES expert matrix (gate, up, or down) into its pre-allocated sub-planes.
// Pre-fills scales with sentinel 0xFF and audits every byte <= kWarpNvfp4ScaleMax (0x7E) so any
// unwritten cell or illegal UE4M3 NaN/Inf scale fails conversion immediately.
Result<bool> quantize_moe_nvfp4_plane(const ConvertQuantBackend& quant_backend,
                                      const Nvfp4ExpertPlaneSpec& spec, int32_t layer_index,
                                      Nvfp4QuantMethod nvfp4_method,
                                      std::span<uint8_t> codes_scratch,
                                      std::span<std::byte> blob_out) {
    if (!std::isfinite(spec.global_scale) || spec.global_scale <= 0.0F) {
        return Result<bool>::failure(
            std::format("invalid global_scale {} for '{}'", spec.global_scale, spec.tensor_name));
    }

    const auto codes_out = codes_scratch.subspan(0U, static_cast<size_t>(spec.codes_bytes));
    const auto scales_span = blob_out.subspan(static_cast<size_t>(spec.scales_offset),
                                              static_cast<size_t>(spec.scales_bytes));
    std::ranges::fill(scales_span, std::byte{0xFFU});

    const ConvertQuantRequest req{
        .tensor_name = spec.tensor_name,
        .src_names = {},
        .src_bytes = spec.src_bytes,
        .src_dtype = spec.dtype,
        .codec = WarpCodec::NVFP4_PLANES,
        .rows = spec.rows,
        .cols = spec.cols,
        .layer_index = layer_index,
        .global_scale = spec.global_scale,
        .nvfp4_method = nvfp4_method,
        .fp8_method = Fp8QuantMethod::Auto,
    };
    ConvertQuantOutput out{
        .codes_out = codes_out,
        .scales_out = scales_span,
        .global_scale_out = 0.0F,
    };
    if (auto q_res = quant_backend.quantize_tensor(quant_backend.ctx, req, out); !q_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to quantize '{}': {}", spec.tensor_name, q_res.error));
    }
    if (std::bit_cast<uint32_t>(out.global_scale_out) !=
        std::bit_cast<uint32_t>(spec.global_scale)) {
        return Result<bool>::failure(
            std::format("quantization backend global_scale mismatch for '{}' (expected {}, got {})",
                        spec.tensor_name, spec.global_scale, out.global_scale_out));
    }
    for (size_t s = 0; s < scales_span.size(); ++s) {
        if (const auto b = std::to_integer<uint8_t>(scales_span[s]); b > kWarpNvfp4ScaleMax) {
            return Result<bool>::failure(std::format(
                "NVFP4_PLANES backend emitted illegal UE4M3 scale byte 0x{:02X} (> 0x7E) for "
                "'{}' at scales offset {}",
                b, spec.tensor_name, s));
        }
    }
    std::memcpy(blob_out.subspan(static_cast<size_t>(spec.codes_offset), codes_out.size()).data(),
                codes_out.data(), codes_out.size());
    return Result<bool>::success(true);
}

} // namespace

// Quantizes all three NVFP4_PLANES matrices (gate, up, down) of a single MoE expert using distinct
// calibrated FP32 global scales, audits UE4M3 <= 0x7E per plane, and zeroes any 4 KiB tail pad.
Result<bool>
quantize_moe_nvfp4_expert_blob(const ConvertQuantBackend& quant_backend,
                               const MoeExpertBlobLayout& layout, const MoeExpertSourceView& src,
                               const std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert>& scales,
                               std::span<std::byte> blob_out, Nvfp4QuantMethod nvfp4_method) {
    if (layout.codec != WarpCodec::NVFP4_PLANES) {
        return Result<bool>::failure("quantize_moe_nvfp4_expert_blob requires NVFP4_PLANES layout");
    }
    if (quant_backend.quantize_tensor == nullptr) {
        return Result<bool>::failure("ConvertQuantBackend missing quantize_tensor callback");
    }
    if (blob_out.size() != layout.blob_stride_bytes) {
        return Result<bool>::failure("expert blob output buffer size mismatch");
    }

    const std::array<std::string, kWarpMoeNvfp4GlobalScalesPerExpert> names = {
        std::format("model.language_model.layers.{}.experts.{}.gate_proj", src.layer_index,
                    src.expert_index),
        std::format("model.language_model.layers.{}.experts.{}.up_proj", src.layer_index,
                    src.expert_index),
        std::format("model.language_model.layers.{}.experts.{}.down_proj", src.layer_index,
                    src.expert_index),
    };
    const MoeExpertPlanes& planes = layout.planes;
    const std::array<Nvfp4ExpertPlaneSpec, kWarpMoeNvfp4GlobalScalesPerExpert> specs = {
        {
            {
                .tensor_name = names[0],
                .src_bytes = src.gate_bytes,
                .dtype = src.gate_up_dtype,
                .rows = layout.intermediate_size,
                .cols = layout.hidden_size,
                .codes_offset = planes.gate_codes_offset,
                .codes_bytes = planes.gate_codes_bytes,
                .scales_offset = planes.gate_scales_offset,
                .scales_bytes = planes.gate_scales_bytes,
                .global_scale = scales[0],
            },
            {
                .tensor_name = names[1],
                .src_bytes = src.up_bytes,
                .dtype = src.gate_up_dtype,
                .rows = layout.intermediate_size,
                .cols = layout.hidden_size,
                .codes_offset = planes.up_codes_offset,
                .codes_bytes = planes.up_codes_bytes,
                .scales_offset = planes.up_scales_offset,
                .scales_bytes = planes.up_scales_bytes,
                .global_scale = scales[1],
            },
            {
                .tensor_name = names[2],
                .src_bytes = src.down_bytes,
                .dtype = src.down_dtype,
                .rows = layout.hidden_size,
                .cols = layout.intermediate_size,
                .codes_offset = planes.down_codes_offset,
                .codes_bytes = planes.down_codes_bytes,
                .scales_offset = planes.down_scales_offset,
                .scales_bytes = planes.down_scales_bytes,
                .global_scale = scales[2],
            },
        },
    };

    const auto max_codes_bytes =
        static_cast<size_t>(std::max<uint64_t>(planes.gate_codes_bytes, planes.down_codes_bytes));
    std::vector<uint8_t> codes_tmp(max_codes_bytes);

    for (const Nvfp4ExpertPlaneSpec& spec : specs) {
        if (auto res = quantize_moe_nvfp4_plane(quant_backend, spec, src.layer_index, nvfp4_method,
                                                codes_tmp, blob_out);
            !res.ok()) {
            return res;
        }
    }

    if (layout.tail_pad_bytes > 0ULL) {
        std::ranges::fill(blob_out.subspan(static_cast<size_t>(layout.payload_bytes),
                                           static_cast<size_t>(layout.tail_pad_bytes)),
                          std::byte{0});
    }
    return Result<bool>::success(true);
}

} // namespace warp
