#include "pplx_decider_weights.hpp"

#include "warp/attn/attn.hpp"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/kernels/nvfp4_epilogue.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace warp::models::pplx_decider {
namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr size_t kScaleSlotFloats = kScratchAlign / sizeof(float);

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit StreamSyncGuard(cudaStream_t s, bool armed = true) noexcept
        : stream(s), active(armed) {}
    ~StreamSyncGuard() noexcept {
        if (active) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;

    void dismiss() noexcept { active = false; }
};

[[nodiscard]] bool is_visual_tensor_name(std::string_view name) noexcept {
    return name.starts_with("visual.") || name.starts_with("model.visual.");
}

[[nodiscard]] bool is_mtp_tensor_name(std::string_view name) noexcept {
    return name.starts_with("mtp.") || name.starts_with("model.mtp.");
}

[[nodiscard]] Result<nlohmann::json> read_json_file(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return Result<nlohmann::json>::failure(
            std::format("failed to open JSON file '{}'", path.string()));
    }
    try {
        nlohmann::json doc = nlohmann::json::parse(ifs);
        return Result<nlohmann::json>::success(std::move(doc));
    } catch (const std::exception& ex) {
        return Result<nlohmann::json>::failure(
            std::format("failed to parse JSON '{}': {}", path.string(), ex.what()));
    }
}

[[nodiscard]] bool parse_pos_int(const nlohmann::json& obj, std::string_view key, int& out) {
    const auto it = obj.find(std::string(key));
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v <= 0LL || v > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] bool parse_pos_double(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(std::string(key));
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double v = it->get<double>();
    if (!std::isfinite(v) || v <= 0.0) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] Result<bool> parse_text_config(const nlohmann::json& root_cfg,
                                             PplxDecider4bConfig& cfg) {
    if (!root_cfg.is_object()) {
        return Result<bool>::failure("config JSON must be an object");
    }
    const nlohmann::json* text_ptr = &root_cfg;
    if (const auto it = root_cfg.find("text_config"); it != root_cfg.end() && it->is_object()) {
        text_ptr = &(*it);
    }
    const nlohmann::json& tc = *text_ptr;

    if (!parse_pos_int(tc, "vocab_size", cfg.vocab_size) ||
        !parse_pos_int(tc, "hidden_size", cfg.hidden_size) ||
        !parse_pos_int(tc, "intermediate_size", cfg.intermediate_size) ||
        !parse_pos_int(tc, "num_hidden_layers", cfg.num_hidden_layers) ||
        !parse_pos_int(tc, "num_attention_heads", cfg.num_attention_heads) ||
        !parse_pos_int(tc, "num_key_value_heads", cfg.num_key_value_heads) ||
        !parse_pos_int(tc, "head_dim", cfg.head_dim) ||
        !parse_pos_int(tc, "linear_num_key_heads", cfg.linear_num_key_heads) ||
        !parse_pos_int(tc, "linear_num_value_heads", cfg.linear_num_value_heads) ||
        !parse_pos_int(tc, "linear_key_head_dim", cfg.linear_key_head_dim) ||
        !parse_pos_int(tc, "linear_value_head_dim", cfg.linear_value_head_dim) ||
        !parse_pos_int(tc, "linear_conv_kernel_dim", cfg.linear_conv_kernel_dim)) {
        return Result<bool>::failure("text_config missing required Qwen3.5 dimensions");
    }

    double eps_f64 = 0.0;
    if (!parse_pos_double(tc, "rms_norm_eps", eps_f64)) {
        return Result<bool>::failure("text_config missing valid rms_norm_eps");
    }
    cfg.rms_norm_eps = static_cast<float>(eps_f64);

    if (int max_pos = 0; parse_pos_int(tc, "max_position_embeddings", max_pos)) {
        cfg.max_position_embeddings = max_pos;
    }

    if (const auto rp = tc.find("rope_parameters"); rp != tc.end() && rp->is_object()) {
        (void)parse_pos_double(*rp, "rope_theta", cfg.rope_theta);
        (void)parse_pos_double(*rp, "partial_rotary_factor", cfg.partial_rotary_factor);
    } else {
        (void)parse_pos_double(tc, "rope_theta", cfg.rope_theta);
        (void)parse_pos_double(tc, "partial_rotary_factor", cfg.partial_rotary_factor);
    }

    cfg.is_full_attention.clear();
    cfg.is_full_attention.reserve(static_cast<size_t>(cfg.num_hidden_layers));
    if (const auto lt = tc.find("layer_types"); lt != tc.end() && lt->is_array()) {
        if (static_cast<int>(lt->size()) != cfg.num_hidden_layers) {
            return Result<bool>::failure("text_config.layer_types length != num_hidden_layers");
        }
        for (const auto& item : *lt) {
            if (!item.is_string()) {
                return Result<bool>::failure("text_config.layer_types entry is not a string");
            }
            const std::string& kind = item.get_ref<const std::string&>();
            if (kind == "full_attention") {
                cfg.is_full_attention.push_back(true);
            } else if (kind == "linear_attention") {
                cfg.is_full_attention.push_back(false);
            } else {
                return Result<bool>::failure(std::format("unsupported layer_type '{}'", kind));
            }
        }
    } else {
        int interval = 4;
        (void)parse_pos_int(tc, "full_attention_interval", interval);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            cfg.is_full_attention.push_back(((i + 1) % interval) == 0);
        }
    }

    if (cfg.is_full_attention.empty() || !cfg.is_full_attention.back()) {
        return Result<bool>::failure("last layer must be full_attention for Layer-31 prune_last");
    }
    if (cfg.hidden_size != 2560 || cfg.intermediate_size != 9216 || cfg.num_hidden_layers != 32 ||
        cfg.num_attention_heads != 16 || cfg.num_key_value_heads != 4 || cfg.head_dim != 256 ||
        cfg.linear_num_key_heads != 16 || cfg.linear_num_value_heads != 32 ||
        cfg.linear_key_head_dim != 128 || cfg.linear_value_head_dim != 128 ||
        cfg.linear_conv_kernel_dim != 4) {
        return Result<bool>::failure(
            "text_config dimensions do not match supported pplx-decider:4b (Qwen3.5-4B) geometry");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_readout_codes(const nlohmann::json& arr,
                                               std::vector<std::string>& out) {
    if (!arr.is_array() || arr.empty()) {
        return Result<bool>::failure("readout_codes must be a non-empty JSON array");
    }
    out.clear();
    out.reserve(arr.size());
    for (const auto& item : arr) {
        if (!item.is_string() || item.get_ref<const std::string&>().empty()) {
            return Result<bool>::failure("readout_codes contains non-string or empty entry");
        }
        out.push_back(item.get_ref<const std::string&>());
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<const void*>
resolve_warp_bf16(const WarpTensorIndex& index, std::string_view name,
                  std::string_view expected_section, const std::byte* section_base,
                  uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section || desc->codec != WarpCodec::BF16) {
        return Result<const void*>::failure(std::format("tensor '{}' expected {}/BF16 (got {}/{})",
                                                        name, expected_section, desc->section,
                                                        warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<const void*>::failure(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<const void*>::failure(
            std::format("tensor '{}' payload exceeds section '{}'", name, expected_section));
    }
    return Result<const void*>::success(static_cast<const void*>(section_base + desc->data_offset));
}

[[nodiscard]] Result<Fp8OrBf16Weight>
resolve_warp_fp8(const WarpTensorIndex& index, std::string_view name, const std::byte* dense_base,
                 uint64_t dense_bytes, int64_t expected_n, int64_t expected_k,
                 std::vector<float>& host_scale_slots, uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<Fp8OrBf16Weight>::failure(
            std::format("missing FP8 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::FP8) {
        return Result<Fp8OrBf16Weight>::failure(
            std::format("tensor '{}' expected dense/FP8", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Fp8OrBf16Weight>::failure(
            std::format("FP8 tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    if (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F) {
        return Result<Fp8OrBf16Weight>::failure(
            std::format("FP8 tensor '{}' has invalid global_scale", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > dense_bytes) {
        return Result<Fp8OrBf16Weight>::failure(
            std::format("FP8 tensor '{}' payload exceeds dense section", name));
    }
    const size_t slot_idx = host_scale_slots.size();
    host_scale_slots.push_back(desc->global_scale);
    active_bytes_accum += desc->data_size;
    return Result<Fp8OrBf16Weight>::success(Fp8OrBf16Weight{
        .data = dense_base + desc->data_offset,
        .dev_scale = reinterpret_cast<const std::byte*>(slot_idx), // Patched to VA after upload
        .global_scale = desc->global_scale,
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<Nvfp4OrBf16Weight>
resolve_warp_nvfp4(const WarpTensorIndex& index, std::string_view name, const std::byte* dense_base,
                   uint64_t dense_bytes, int64_t expected_n, int64_t expected_k,
                   uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<Nvfp4OrBf16Weight>::failure(
            std::format("missing NVFP4 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::NVFP4_PLANES) {
        return Result<Nvfp4OrBf16Weight>::failure(
            std::format("tensor '{}' expected dense/NVFP4_PLANES", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Nvfp4OrBf16Weight>::failure(
            std::format("NVFP4 tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    if (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F) {
        return Result<Nvfp4OrBf16Weight>::failure(
            std::format("NVFP4 tensor '{}' has invalid global_scale", name));
    }
    uint64_t c_end = 0ULL;
    uint64_t s_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, c_end) || c_end > dense_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, s_end) || s_end > dense_bytes) {
        return Result<Nvfp4OrBf16Weight>::failure(
            std::format("NVFP4 tensor '{}' payload exceeds dense section", name));
    }
    active_bytes_accum += desc->data_size + desc->scales_size;
    return Result<Nvfp4OrBf16Weight>::success(Nvfp4OrBf16Weight{
        .codes = dense_base + desc->data_offset,
        .scales = dense_base + desc->scales_offset,
        .global_scale = desc->global_scale,
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<const StagedTensorView*>
resolve_staged_bf16(const StagedSafetensorsResult& staged, std::string_view name,
                    TensorPlacement expected_placement, std::span<const uint64_t> expected_shape) {
    const StagedTensorView* view = staged.find(name);
    if (view == nullptr) {
        return Result<const StagedTensorView*>::failure(
            std::format("missing staged tensor '{}'", name));
    }
    if (view->placement != expected_placement || view->dtype != DType::BF16 ||
        view->device_ptr == nullptr) {
        return Result<const StagedTensorView*>::failure(
            std::format("staged tensor '{}' has unexpected placement/dtype", name));
    }
    if (view->shape.size() != expected_shape.size() ||
        !std::equal(view->shape.begin(), view->shape.end(), expected_shape.begin())) {
        return Result<const StagedTensorView*>::failure(
            std::format("staged tensor '{}' shape mismatch", name));
    }
    return Result<const StagedTensorView*>::success(view);
}

void patch_fp8_dev_scale(Fp8OrBf16Weight& w, uint64_t scale_base_va) noexcept {
    const auto slot_idx = reinterpret_cast<uintptr_t>(w.dev_scale);
    w.dev_scale = reinterpret_cast<const std::byte*>(scale_base_va + (slot_idx * kScratchAlign));
}

[[nodiscard]] Result<bool> prepare_cublaslt_key(CublasLtExecutor& executor,
                                                CublasLtPipelineState& pipeline,
                                                const CublasLtAlgoKey& key,
                                                const std::byte* weight_sample,
                                                const std::byte* weight_scale_sample,
                                                cudaStream_t stream, std::string_view label) {
    const CublasLtPrepareSpec spec{
        .key = key,
        .weight_sample = weight_sample,
        .weight_scale_sample = weight_scale_sample,
    };
    if (const warp_status_t st = executor.prepare_one(pipeline, spec, stream); st != WARP_OK) {
        return Result<bool>::failure(
            std::format("CublasLtExecutor::prepare_one failed for {} "
                        "(n={}, k={}, prec={}, regime={}, status={})",
                        label, key.n, key.k, static_cast<int>(key.precision),
                        static_cast<int>(key.regime), static_cast<int>(st)));
    }
    return Result<bool>::success(true);
}

} // namespace

Result<std::unique_ptr<PplxDecider4bWeights>>
PplxDecider4bWeights::load(const PplxDecider4bOptions& options) {
    if (options.runtime == nullptr) {
        return Result<std::unique_ptr<PplxDecider4bWeights>>::failure(
            "PplxDecider4bOptions::runtime must not be null");
    }
    if (options.model_path.empty() || options.max_context_tokens == 0U) {
        return Result<std::unique_ptr<PplxDecider4bWeights>>::failure(
            "PplxDecider4bOptions has empty model_path or zero max_context_tokens");
    }

    const std::filesystem::path model_fs_path(options.model_path);
    std::error_code ec;
    const bool is_file = std::filesystem::is_regular_file(model_fs_path, ec);
    const bool is_dir = !is_file && std::filesystem::is_directory(model_fs_path, ec);
    if (!is_file && !is_dir) {
        return Result<std::unique_ptr<PplxDecider4bWeights>>::failure(std::format(
            "model_path '{}' is neither a regular .warp file nor a directory", options.model_path));
    }

    auto out = std::make_unique<PplxDecider4bWeights>(PrivateTag{});
    out->runtime_ = options.runtime;
    out->format_ = is_file ? PplxWeightFormat::WarpNvfp4Fp8 : PplxWeightFormat::SafetensorsBf16;

    StreamSyncGuard load_sync(options.runtime->compute_stream());
    Result<bool> load_res =
        is_file ? out->load_from_warp(options.model_path, options.max_context_tokens)
                : out->load_from_safetensors(options.model_path, options.max_context_tokens);
    if (!load_res.ok()) {
        return Result<std::unique_ptr<PplxDecider4bWeights>>::failure(std::move(load_res.error));
    }
    load_sync.dismiss();
    return Result<std::unique_ptr<PplxDecider4bWeights>>::success(std::move(out));
}

Result<bool> PplxDecider4bWeights::load_from_warp(const std::string& model_path,
                                                  uint32_t max_context_tokens) {
    auto file_res = WarpFile::open(model_path);
    if (!file_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to open .warp file '{}': {}", model_path, file_res.error));
    }
    const WarpFile& warp_file = *file_res.value;

    auto meta_text_res = warp_file.read_section_text("meta");
    if (!meta_text_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to read .warp meta section: {}", meta_text_res.error));
    }
    nlohmann::json meta;
    try {
        meta = nlohmann::json::parse(*meta_text_res.value);
    } catch (const std::exception& ex) {
        return Result<bool>::failure(std::format("invalid .warp meta JSON: {}", ex.what()));
    }

    if (!meta.is_object() || !meta.contains("arch") || !meta["arch"].is_string() ||
        meta["arch"].get<std::string>() != "qwen3_5") {
        return Result<bool>::failure(".warp meta arch must be 'qwen3_5'");
    }
    if (const auto mid = meta.find("model_id"); mid != meta.end() && mid->is_string()) {
        config_.model_id = mid->get<std::string>();
    }
    if (!parse_pos_double(meta, "readout_temperature", config_.readout_temperature)) {
        return Result<bool>::failure(".warp meta missing finite positive readout_temperature");
    }
    if (!meta.contains("readout_codes")) {
        return Result<bool>::failure(".warp meta missing readout_codes");
    }
    if (auto rc = parse_readout_codes(meta["readout_codes"], config_.readout_codes); !rc.ok()) {
        return rc;
    }
    config_.num_readout_classes = static_cast<int>(config_.readout_codes.size());

    if (!meta.contains("hf_config") || !meta["hf_config"].is_object()) {
        return Result<bool>::failure(".warp meta missing hf_config");
    }
    if (auto tc = parse_text_config(meta["hf_config"], config_); !tc.ok()) {
        return tc;
    }
    if (static_cast<int>(max_context_tokens) > config_.max_position_embeddings) {
        return Result<bool>::failure(
            std::format("max_context_tokens ({}) exceeds model max_position_embeddings ({})",
                        max_context_tokens, config_.max_position_embeddings));
    }

    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }
    const WarpTensorIndex& index = *idx_res.value;

    loaded_visual_tensors_ = 0U;
    for (const WarpTensorDesc& desc : index.tensors) {
        if (is_visual_tensor_name(desc.name)) {
            ++loaded_visual_tensors_;
        }
    }
    if (loaded_visual_tensors_ != 0U) {
        return Result<bool>::failure(std::format(
            ".warp file unexpectedly contains {} visual.* tensors", loaded_visual_tensors_));
    }

    const SectionEntry* dense_sec = warp_file.find_section("dense");
    const SectionEntry* readout_sec = warp_file.find_section("readout");
    const SectionEntry* emb_sec = warp_file.find_section("embeddings");
    if (dense_sec == nullptr || readout_sec == nullptr || emb_sec == nullptr) {
        return Result<bool>::failure(
            ".warp file missing required 'dense', 'readout', or 'embeddings' section");
    }

    // Reserve ONE contiguous VirtualArena for dense + ALIGN_4K readout so RAM Parking reclaims
    // 100% of VRAM weights in a single unmap_range(0, usable_pages()).
    const uint64_t readout_offset = round_up_u64(dense_sec->size, kWarpAlign4K);
    uint64_t total_raw_bytes = 0ULL;
    if (!checked_add_u64(readout_offset, readout_sec->size, total_raw_bytes)) {
        return Result<bool>::failure("overflow computing dense + readout VirtualArena size");
    }
    const uint64_t arena_va_bytes = round_up_u64(total_raw_bytes, kVmmPageBytes);

    core::PipelineARuntime& rt = *runtime_;
    auto arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                          VirtualArenaConfig{.virtual_bytes = arena_va_bytes,
                                                             .trailing_guard_pages = 1U,
                                                             .internal_guard_pages = {}});
    if (!arena_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to reserve weight VirtualArena: {}", arena_res.error));
    }
    weight_arena_ = std::move(*arena_res.value);
    if (const warp_status_t st = weight_arena_.map_range(0U, weight_arena_.usable_pages());
        st != WARP_OK) {
        return Result<bool>::failure(std::format(
            "failed to map weight VirtualArena pages (status={})", static_cast<int>(st)));
    }

    auto streamer_res = WarpVramStreamer::create();
    if (!streamer_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to create WarpVramStreamer: {}", streamer_res.error));
    }
    WarpVramStreamer& streamer = *streamer_res.value;
    auto* arena_base = reinterpret_cast<std::byte*>(weight_arena_.base_va());
    if (auto sr = streamer.stream_section_into(warp_file, "dense", arena_base, dense_sec->size);
        !sr.ok()) {
        return Result<bool>::failure(
            std::format("failed to stream dense section to VRAM: {}", sr.error));
    }
    if (auto sr = streamer.stream_section_into(warp_file, "readout", arena_base + readout_offset,
                                               readout_sec->size);
        !sr.ok()) {
        return Result<bool>::failure(
            std::format("failed to stream readout section to VRAM: {}", sr.error));
    }

    PinnedLoadOptions pin_opts{};
    pin_opts.register_mode = HostRegisterMode::PortableMapped;
    auto pin_res = PinnedWarpLoader::load_section(warp_file, "embeddings", pin_opts);
    if (!pin_res.ok()) {
        return Result<bool>::failure(std::format(
            "failed to load embeddings into PortableMapped pinned RAM: {}", pin_res.error));
    }
    embed_pinned_arena_ = std::move(*pin_res.value);

    const auto* dense_base = static_cast<const std::byte*>(arena_base);
    const auto* readout_base = dense_base + readout_offset;
    const auto* emb_base = static_cast<const std::byte*>(embed_pinned_arena_.device_ptr());

    const auto vocab_u64 = static_cast<uint64_t>(config_.vocab_size);
    const auto hidden_u64 = static_cast<uint64_t>(config_.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(config_.intermediate_size);
    const auto readout_u64 = static_cast<uint64_t>(config_.num_readout_classes);
    const auto conv_dim_u64 =
        static_cast<uint64_t>((2 * config_.linear_num_key_heads * config_.linear_key_head_dim) +
                              (config_.linear_num_value_heads * config_.linear_value_head_dim));
    const auto val_dim_u64 =
        static_cast<uint64_t>(config_.linear_num_value_heads * config_.linear_value_head_dim);
    const auto nv_u64 = static_cast<uint64_t>(config_.linear_num_value_heads);
    const auto gdn_hd_u64 = static_cast<uint64_t>(config_.linear_value_head_dim);
    const auto conv_k_u64 = static_cast<uint64_t>(config_.linear_conv_kernel_dim);
    const auto q_proj_u64 =
        static_cast<uint64_t>(config_.num_attention_heads * config_.head_dim * 2);
    const auto q_dim_u64 = static_cast<uint64_t>(config_.num_attention_heads * config_.head_dim);
    const auto kv_dim_u64 = static_cast<uint64_t>(config_.num_key_value_heads * config_.head_dim);
    const auto hd_u64 = static_cast<uint64_t>(config_.head_dim);

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, hidden_u64};
    auto emb_ptr = resolve_warp_bf16(index, "model.language_model.embed_tokens.weight",
                                     "embeddings", emb_base, emb_sec->size, emb_shape);
    if (!emb_ptr.ok()) {
        return Result<bool>::failure(std::move(emb_ptr.error));
    }
    embed_table_ = static_cast<const __nv_bfloat16*>(*emb_ptr.value);

    const std::array<uint64_t, 1U> hidden_shape{hidden_u64};
    auto fnorm_ptr = resolve_warp_bf16(index, "model.language_model.norm.weight", "dense",
                                       dense_base, dense_sec->size, hidden_shape);
    if (!fnorm_ptr.ok()) {
        return Result<bool>::failure(std::move(fnorm_ptr.error));
    }
    final_norm_w_ = static_cast<const __nv_bfloat16*>(*fnorm_ptr.value);

    const std::array<uint64_t, 2U> readout_shape{readout_u64, hidden_u64};
    auto ro_ptr = resolve_warp_bf16(index, "readout.weight", "readout", readout_base,
                                    readout_sec->size, readout_shape);
    if (!ro_ptr.ok()) {
        return Result<bool>::failure(std::move(ro_ptr.error));
    }
    readout_w_ = static_cast<const std::byte*>(*ro_ptr.value);

    uint64_t active_weight_bytes = readout_u64 * hidden_u64 * sizeof(uint16_t);
    std::vector<float> host_scale_slots;
    host_scale_slots.reserve(128U);

    // Collect BF16 device addresses for 24L A_log and dt_bias to upcast into persistent scratch.
    struct GdnParamSrc {
        int layer_idx = 0;
        const void* a_log_bf16 = nullptr;
        const void* dt_bias_bf16 = nullptr;
    };
    std::vector<GdnParamSrc> gdn_param_srcs;
    gdn_param_srcs.reserve(static_cast<size_t>(config_.num_hidden_layers));

    layers_.clear();
    layers_.resize(static_cast<size_t>(config_.num_hidden_layers));

    const std::array<uint64_t, 2U> ab_shape{nv_u64, hidden_u64};
    const std::array<uint64_t, 3U> conv_shape{conv_dim_u64, 1ULL, conv_k_u64};
    const std::array<uint64_t, 1U> nv_shape{nv_u64};
    const std::array<uint64_t, 1U> gdn_norm_shape{gdn_hd_u64};
    const std::array<uint64_t, 1U> hd_shape{hd_u64};

    for (int l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string pfx = std::format("model.language_model.layers.{}.", l);
        PplxLayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_full_attention = config_.is_full_attention[static_cast<size_t>(l)];

        auto in_ln = resolve_warp_bf16(index, pfx + "input_layernorm.weight", "dense", dense_base,
                                       dense_sec->size, hidden_shape);
        auto post_ln = resolve_warp_bf16(index, pfx + "post_attention_layernorm.weight", "dense",
                                         dense_base, dense_sec->size, hidden_shape);
        if (!in_ln.ok() || !post_ln.ok()) {
            return Result<bool>::failure(!in_ln.ok() ? std::move(in_ln.error)
                                                     : std::move(post_ln.error));
        }
        lw.input_layernorm_w = static_cast<const __nv_bfloat16*>(*in_ln.value);
        lw.post_attention_layernorm_w = static_cast<const __nv_bfloat16*>(*post_ln.value);

        if (!lw.is_full_attention) {
            auto qkv = resolve_warp_fp8(index, pfx + "linear_attn.in_proj_qkv.weight", dense_base,
                                        dense_sec->size, static_cast<int64_t>(conv_dim_u64),
                                        config_.hidden_size, host_scale_slots, active_weight_bytes);
            auto z = resolve_warp_fp8(index, pfx + "linear_attn.in_proj_z.weight", dense_base,
                                      dense_sec->size, static_cast<int64_t>(val_dim_u64),
                                      config_.hidden_size, host_scale_slots, active_weight_bytes);
            auto out_p = resolve_warp_fp8(index, pfx + "linear_attn.out_proj.weight", dense_base,
                                          dense_sec->size, config_.hidden_size,
                                          static_cast<int64_t>(val_dim_u64), host_scale_slots,
                                          active_weight_bytes);
            if (!qkv.ok() || !z.ok() || !out_p.ok()) {
                return Result<bool>::failure(std::format("layer {} GDN FP8 weight error", l));
            }
            lw.in_proj_qkv = *qkv.value;
            lw.in_proj_z = *z.value;
            lw.gdn_out_proj = *out_p.value;

            auto a_w = resolve_warp_bf16(index, pfx + "linear_attn.in_proj_a.weight", "dense",
                                         dense_base, dense_sec->size, ab_shape);
            auto b_w = resolve_warp_bf16(index, pfx + "linear_attn.in_proj_b.weight", "dense",
                                         dense_base, dense_sec->size, ab_shape);
            auto conv_w = resolve_warp_bf16(index, pfx + "linear_attn.conv1d.weight", "dense",
                                            dense_base, dense_sec->size, conv_shape);
            auto alog_w = resolve_warp_bf16(index, pfx + "linear_attn.A_log", "dense", dense_base,
                                            dense_sec->size, nv_shape);
            auto dtb_w = resolve_warp_bf16(index, pfx + "linear_attn.dt_bias", "dense", dense_base,
                                           dense_sec->size, nv_shape);
            auto gnorm_w = resolve_warp_bf16(index, pfx + "linear_attn.norm.weight", "dense",
                                             dense_base, dense_sec->size, gdn_norm_shape);
            if (!a_w.ok() || !b_w.ok() || !conv_w.ok() || !alog_w.ok() || !dtb_w.ok() ||
                !gnorm_w.ok()) {
                return Result<bool>::failure(std::format("layer {} GDN BF16 weight error", l));
            }
            lw.in_proj_a_w = static_cast<const __nv_bfloat16*>(*a_w.value);
            lw.in_proj_b_w = static_cast<const __nv_bfloat16*>(*b_w.value);
            lw.conv1d_w = static_cast<const __nv_bfloat16*>(*conv_w.value);
            lw.gdn_norm_w = static_cast<const __nv_bfloat16*>(*gnorm_w.value);
            active_weight_bytes += 2ULL * nv_u64 * hidden_u64 * sizeof(uint16_t);
            active_weight_bytes += conv_dim_u64 * conv_k_u64 * sizeof(uint16_t);
            gdn_param_srcs.push_back(GdnParamSrc{
                .layer_idx = l, .a_log_bf16 = *alog_w.value, .dt_bias_bf16 = *dtb_w.value});
        } else {
            auto qp = resolve_warp_fp8(index, pfx + "self_attn.q_proj.weight", dense_base,
                                       dense_sec->size, static_cast<int64_t>(q_proj_u64),
                                       config_.hidden_size, host_scale_slots, active_weight_bytes);
            auto kp = resolve_warp_fp8(index, pfx + "self_attn.k_proj.weight", dense_base,
                                       dense_sec->size, static_cast<int64_t>(kv_dim_u64),
                                       config_.hidden_size, host_scale_slots, active_weight_bytes);
            auto vp = resolve_warp_fp8(index, pfx + "self_attn.v_proj.weight", dense_base,
                                       dense_sec->size, static_cast<int64_t>(kv_dim_u64),
                                       config_.hidden_size, host_scale_slots, active_weight_bytes);
            auto op = resolve_warp_fp8(index, pfx + "self_attn.o_proj.weight", dense_base,
                                       dense_sec->size, config_.hidden_size,
                                       static_cast<int64_t>(q_dim_u64), host_scale_slots,
                                       active_weight_bytes);
            auto qn = resolve_warp_bf16(index, pfx + "self_attn.q_norm.weight", "dense", dense_base,
                                        dense_sec->size, hd_shape);
            auto kn = resolve_warp_bf16(index, pfx + "self_attn.k_norm.weight", "dense", dense_base,
                                        dense_sec->size, hd_shape);
            if (!qp.ok() || !kp.ok() || !vp.ok() || !op.ok() || !qn.ok() || !kn.ok()) {
                return Result<bool>::failure(std::format("layer {} Full Attn weight error", l));
            }
            lw.q_proj = *qp.value;
            lw.k_proj = *kp.value;
            lw.v_proj = *vp.value;
            lw.o_proj = *op.value;
            lw.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
            lw.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);
        }

        // MLP: support fused gate_up_proj (default) and unfused gate_proj + up_proj.
        if (index.find(pfx + "mlp.gate_up_proj.weight") != nullptr) {
            auto gu = resolve_warp_nvfp4(index, pfx + "mlp.gate_up_proj.weight", dense_base,
                                         dense_sec->size, static_cast<int64_t>(ffn_u64 * 2ULL),
                                         config_.hidden_size, active_weight_bytes);
            if (!gu.ok()) {
                return Result<bool>::failure(std::move(gu.error));
            }
            lw.has_fused_gate_up = true;
            lw.gate_up_proj = *gu.value;
        } else {
            auto g = resolve_warp_nvfp4(index, pfx + "mlp.gate_proj.weight", dense_base,
                                        dense_sec->size, static_cast<int64_t>(ffn_u64),
                                        config_.hidden_size, active_weight_bytes);
            auto u = resolve_warp_nvfp4(index, pfx + "mlp.up_proj.weight", dense_base,
                                        dense_sec->size, static_cast<int64_t>(ffn_u64),
                                        config_.hidden_size, active_weight_bytes);
            if (!g.ok() || !u.ok()) {
                return Result<bool>::failure(std::format("layer {} MLP NVFP4 weight error", l));
            }
            lw.has_fused_gate_up = false;
            lw.gate_proj = *g.value;
            lw.up_proj = *u.value;
        }
        auto dn = resolve_warp_nvfp4(index, pfx + "mlp.down_proj.weight", dense_base,
                                     dense_sec->size, config_.hidden_size,
                                     static_cast<int64_t>(ffn_u64), active_weight_bytes);
        if (!dn.ok()) {
            return Result<bool>::failure(std::move(dn.error));
        }
        lw.down_proj = *dn.value;
    }

    // Upload 256 B-aligned FP32 device scale table (FP8 global_scales + beta_zero = 0.0F).
    const size_t beta_zero_slot = host_scale_slots.size();
    host_scale_slots.push_back(0.0F);
    std::vector<float> h_dev_scales(host_scale_slots.size() * kScaleSlotFloats, 0.0F);
    for (size_t i = 0U; i < host_scale_slots.size(); ++i) {
        h_dev_scales[i * kScaleSlotFloats] = host_scale_slots[i];
    }
    auto scale_alloc = ScopedPersistentScratch::allocate(
        rt.scratch_arena(), h_dev_scales.size() * sizeof(float), kScratchAlign);
    if (!scale_alloc.ok()) {
        return Result<bool>::failure(std::format(
            "persistent scratch allocation failed for FP8 scale table: {}", scale_alloc.error));
    }
    dev_scales_scratch_ = std::move(*scale_alloc.value);
    StreamSyncGuard scales_dma_sync(rt.compute_stream(), /*armed=*/true);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(dev_scales_scratch_.va()), h_dev_scales.data(),
                        h_dev_scales.size() * sizeof(float), cudaMemcpyHostToDevice,
                        rt.compute_stream()) != cudaSuccess) {
        return Result<bool>::failure("failed to upload FP8 device scale table");
    }

    const uint64_t scale_base_va = dev_scales_scratch_.va();
    d_beta_zero_ = reinterpret_cast<const float*>(scale_base_va + (beta_zero_slot * kScratchAlign));
    for (PplxLayerWeights& lw : layers_) {
        if (!lw.is_full_attention) {
            patch_fp8_dev_scale(lw.in_proj_qkv, scale_base_va);
            patch_fp8_dev_scale(lw.in_proj_z, scale_base_va);
            patch_fp8_dev_scale(lw.gdn_out_proj, scale_base_va);
        } else {
            patch_fp8_dev_scale(lw.q_proj, scale_base_va);
            patch_fp8_dev_scale(lw.k_proj, scale_base_va);
            patch_fp8_dev_scale(lw.v_proj, scale_base_va);
            patch_fp8_dev_scale(lw.o_proj, scale_base_va);
        }
    }

    // Upcast 24L A_log and dt_bias (BF16 -> FP32) into persistent scratch so RAM Parking never
    // touches them.
    const size_t vec_stride_bytes =
        static_cast<size_t>(round_up_u64(nv_u64 * sizeof(float), kScratchAlign));
    const size_t total_gdn_param_bytes = gdn_param_srcs.size() * 2U * vec_stride_bytes;
    auto gdn_alloc =
        ScopedPersistentScratch::allocate(rt.scratch_arena(), total_gdn_param_bytes, kScratchAlign);
    if (!gdn_alloc.ok()) {
        return Result<bool>::failure(std::format(
            "persistent scratch allocation failed for GDN FP32 params: {}", gdn_alloc.error));
    }
    gdn_params_f32_scratch_ = std::move(*gdn_alloc.value);

    std::vector<std::byte> h_gdn_params(total_gdn_param_bytes, std::byte{0});
    std::vector<uint16_t> bf16_buf(static_cast<size_t>(nv_u64));
    for (size_t i = 0U; i < gdn_param_srcs.size(); ++i) {
        const GdnParamSrc& src = gdn_param_srcs[i];
        const size_t a_off = (2U * i) * vec_stride_bytes;
        const size_t b_off = ((2U * i) + 1U) * vec_stride_bytes;

        if (cudaMemcpy(bf16_buf.data(), src.a_log_bf16, bf16_buf.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return Result<bool>::failure("failed to read A_log BF16 from VRAM during load");
        }
        auto* a_dst = reinterpret_cast<float*>(h_gdn_params.data() + a_off);
        for (size_t j = 0U; j < bf16_buf.size(); ++j) {
            a_dst[j] = bf16_to_f32(bf16_buf[j]);
        }

        if (cudaMemcpy(bf16_buf.data(), src.dt_bias_bf16, bf16_buf.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return Result<bool>::failure("failed to read dt_bias BF16 from VRAM during load");
        }
        auto* b_dst = reinterpret_cast<float*>(h_gdn_params.data() + b_off);
        for (size_t j = 0U; j < bf16_buf.size(); ++j) {
            b_dst[j] = bf16_to_f32(bf16_buf[j]);
        }

        PplxLayerWeights& lw = layers_[static_cast<size_t>(src.layer_idx)];
        lw.a_log_f32 = reinterpret_cast<const float*>(gdn_params_f32_scratch_.va() + a_off);
        lw.dt_bias_f32 = reinterpret_cast<const float*>(gdn_params_f32_scratch_.va() + b_off);
    }
    StreamSyncGuard gdn_dma_sync(rt.compute_stream(), /*armed=*/true);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(gdn_params_f32_scratch_.va()), h_gdn_params.data(),
                        h_gdn_params.size(), cudaMemcpyHostToDevice,
                        rt.compute_stream()) != cudaSuccess) {
        return Result<bool>::failure("failed to upload GDN FP32 params to persistent scratch");
    }

    auto common_res = finish_common_setup(max_context_tokens, active_weight_bytes);
    if (common_res.ok()) {
        gdn_dma_sync.dismiss();
        scales_dma_sync.dismiss();
    }
    return common_res;
}

Result<bool> PplxDecider4bWeights::load_from_safetensors(const std::string& model_path,
                                                         uint32_t max_context_tokens) {
    const std::filesystem::path dir(model_path);

    auto cfg_json = read_json_file(dir / "config.json");
    if (!cfg_json.ok()) {
        return Result<bool>::failure(std::move(cfg_json.error));
    }
    if (auto tc = parse_text_config(*cfg_json.value, config_); !tc.ok()) {
        return tc;
    }
    if (static_cast<int>(max_context_tokens) > config_.max_position_embeddings) {
        return Result<bool>::failure(
            std::format("max_context_tokens ({}) exceeds model max_position_embeddings ({})",
                        max_context_tokens, config_.max_position_embeddings));
    }

    auto dec_json = read_json_file(dir / "decision_config.json");
    if (!dec_json.ok()) {
        return Result<bool>::failure(std::move(dec_json.error));
    }
    if (!dec_json.value->is_object() || !dec_json.value->contains("codes")) {
        return Result<bool>::failure("decision_config.json missing 'codes'");
    }
    if (auto rc = parse_readout_codes((*dec_json.value)["codes"], config_.readout_codes);
        !rc.ok()) {
        return rc;
    }
    config_.num_readout_classes = static_cast<int>(config_.readout_codes.size());

    // Prefer release-manifest.json temperature, fallback to decision_config.json.
    config_.readout_temperature = 0.0;
    std::error_code ec;
    const std::filesystem::path release_path = dir / "release-manifest.json";
    if (std::filesystem::is_regular_file(release_path, ec)) {
        auto rel_json = read_json_file(release_path);
        if (!rel_json.ok()) {
            return Result<bool>::failure(std::move(rel_json.error));
        }
        (void)parse_pos_double(*rel_json.value, "temperature", config_.readout_temperature);
    }
    if (config_.readout_temperature <= 0.0) {
        (void)parse_pos_double(*dec_json.value, "temperature", config_.readout_temperature);
    }
    if (!std::isfinite(config_.readout_temperature) || config_.readout_temperature <= 0.0) {
        return Result<bool>::failure(
            "Safetensors directory missing finite positive temperature in release-manifest.json "
            "or decision_config.json");
    }

    // Open and validate companion readout.safetensors.
    auto readout_st_res = SafetensorsFile::open(dir / "readout.safetensors");
    if (!readout_st_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to open readout.safetensors: {}", readout_st_res.error));
    }
    const SafetensorsFile& readout_st = *readout_st_res.value;
    const TensorInfo* readout_info = readout_st.find("weight");
    if (readout_info == nullptr) {
        readout_info = readout_st.find("readout.weight");
    }
    if (readout_info == nullptr || readout_info->dtype != DType::BF16 ||
        readout_info->shape.size() != 2U ||
        readout_info->shape[0] != static_cast<uint64_t>(config_.num_readout_classes) ||
        readout_info->shape[1] != static_cast<uint64_t>(config_.hidden_size)) {
        return Result<bool>::failure("readout.safetensors weight missing or shape/dtype mismatch");
    }
    auto readout_bytes_res = readout_st.tensor_bytes(readout_info->name);
    if (!readout_bytes_res.ok()) {
        return Result<bool>::failure(std::move(readout_bytes_res.error));
    }

    auto ckpt_res = SafetensorsCheckpoint::open(dir);
    if (!ckpt_res.ok()) {
        return Result<bool>::failure(std::format("failed to open Safetensors checkpoint '{}': {}",
                                                 model_path, ckpt_res.error));
    }
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;

    std::string prefix;
    if (ckpt.contains("language_model.embed_tokens.weight")) {
        prefix = "language_model.";
    } else if (ckpt.contains("model.language_model.embed_tokens.weight")) {
        prefix = "model.language_model.";
    } else {
        return Result<bool>::failure(
            "Safetensors checkpoint missing 'language_model.embed_tokens.weight' or "
            "'model.language_model.embed_tokens.weight'");
    }
    const std::string embed_name = prefix + "embed_tokens.weight";
    const std::string lm_head_name = prefix + "lm_head.weight";

    const TensorPlacementFn route = [&](const TensorInfo& info) -> TensorPlacement {
        if (is_visual_tensor_name(info.name) || is_mtp_tensor_name(info.name) ||
            info.name == lm_head_name) {
            return TensorPlacement::Skip;
        }
        if (info.name == embed_name) {
            return TensorPlacement::PinnedHostMapped;
        }
        if (info.name.starts_with(prefix)) {
            return TensorPlacement::Vram;
        }
        return TensorPlacement::Skip;
    };

    core::PipelineARuntime& rt = *runtime_;
    uint64_t readout_offset = 0ULL;
    const ExternalVramAllocFn alloc_vram = [&](size_t vram_bytes) -> Result<void*> {
        readout_offset = round_up_u64(static_cast<uint64_t>(vram_bytes), kWarpPlaneAlign);
        uint64_t total_raw = 0ULL;
        if (!checked_add_u64(readout_offset, readout_info->nbytes, total_raw)) {
            return Result<void*>::failure("overflow computing Safetensors VirtualArena size");
        }
        const uint64_t arena_va_bytes = round_up_u64(total_raw, kVmmPageBytes);
        auto arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                              VirtualArenaConfig{.virtual_bytes = arena_va_bytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        if (!arena_res.ok()) {
            return Result<void*>::failure(
                std::format("failed to reserve Safetensors VirtualArena: {}", arena_res.error));
        }
        weight_arena_ = std::move(*arena_res.value);
        if (const warp_status_t st = weight_arena_.map_range(0U, weight_arena_.usable_pages());
            st != WARP_OK) {
            return Result<void*>::failure(std::format(
                "failed to map Safetensors VirtualArena pages (status={})", static_cast<int>(st)));
        }
        return Result<void*>::success(reinterpret_cast<void*>(weight_arena_.base_va()));
    };

    auto staged_res = SafetensorsCudaStaging::load_into_external_vram(ckpt, route, alloc_vram);
    if (!staged_res.ok()) {
        return Result<bool>::failure(
            std::format("SafetensorsCudaStaging failed: {}", staged_res.error));
    }
    StagedSafetensorsResult& staged = *staged_res.value;

    loaded_visual_tensors_ = 0U;
    for (const auto& [name, view] : staged.tensors) {
        if (is_visual_tensor_name(name) && view.placement != TensorPlacement::Skip) {
            ++loaded_visual_tensors_;
        }
    }
    if (loaded_visual_tensors_ != 0U) {
        return Result<bool>::failure("visual.* tensors unexpectedly loaded from Safetensors");
    }

    embed_pinned_arena_ = std::move(staged.pinned_mapped_arena);

    // Stream companion readout.safetensors right after staged VRAM tensors inside weight_arena_.
    auto* readout_dst = reinterpret_cast<std::byte*>(weight_arena_.base_va() + readout_offset);
    StreamSyncGuard readout_dma_sync(rt.compute_stream(), /*armed=*/true);
    if (cudaMemcpyAsync(readout_dst, readout_bytes_res.value->data(),
                        readout_bytes_res.value->size(), cudaMemcpyHostToDevice,
                        rt.compute_stream()) != cudaSuccess) {
        return Result<bool>::failure("failed to upload readout.safetensors to VRAM");
    }
    readout_w_ = readout_dst;

    const auto vocab_u64 = static_cast<uint64_t>(config_.vocab_size);
    const auto hidden_u64 = static_cast<uint64_t>(config_.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(config_.intermediate_size);
    const auto readout_u64 = static_cast<uint64_t>(config_.num_readout_classes);
    const auto conv_dim_u64 =
        static_cast<uint64_t>((2 * config_.linear_num_key_heads * config_.linear_key_head_dim) +
                              (config_.linear_num_value_heads * config_.linear_value_head_dim));
    const auto val_dim_u64 =
        static_cast<uint64_t>(config_.linear_num_value_heads * config_.linear_value_head_dim);
    const auto nv_u64 = static_cast<uint64_t>(config_.linear_num_value_heads);
    const auto gdn_hd_u64 = static_cast<uint64_t>(config_.linear_value_head_dim);
    const auto conv_k_u64 = static_cast<uint64_t>(config_.linear_conv_kernel_dim);
    const auto q_proj_u64 =
        static_cast<uint64_t>(config_.num_attention_heads * config_.head_dim * 2);
    const auto q_dim_u64 = static_cast<uint64_t>(config_.num_attention_heads * config_.head_dim);
    const auto kv_dim_u64 = static_cast<uint64_t>(config_.num_key_value_heads * config_.head_dim);
    const auto hd_u64 = static_cast<uint64_t>(config_.head_dim);

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, hidden_u64};
    auto emb_v =
        resolve_staged_bf16(staged, embed_name, TensorPlacement::PinnedHostMapped, emb_shape);
    if (!emb_v.ok()) {
        return Result<bool>::failure(std::move(emb_v.error));
    }
    embed_table_ = static_cast<const __nv_bfloat16*>((*emb_v.value)->device_ptr);

    const std::array<uint64_t, 1U> hidden_shape{hidden_u64};
    auto fnorm_v =
        resolve_staged_bf16(staged, prefix + "norm.weight", TensorPlacement::Vram, hidden_shape);
    if (!fnorm_v.ok()) {
        return Result<bool>::failure(std::move(fnorm_v.error));
    }
    final_norm_w_ = static_cast<const __nv_bfloat16*>((*fnorm_v.value)->device_ptr);

    uint64_t active_weight_bytes = readout_u64 * hidden_u64 * sizeof(uint16_t);
    layers_.clear();
    layers_.resize(static_cast<size_t>(config_.num_hidden_layers));

    const std::array<uint64_t, 2U> qkv_shape{conv_dim_u64, hidden_u64};
    const std::array<uint64_t, 2U> z_shape{val_dim_u64, hidden_u64};
    const std::array<uint64_t, 2U> ab_shape{nv_u64, hidden_u64};
    const std::array<uint64_t, 3U> conv_shape{conv_dim_u64, 1ULL, conv_k_u64};
    const std::array<uint64_t, 1U> gdn_norm_shape{gdn_hd_u64};
    const std::array<uint64_t, 2U> gdn_out_shape{hidden_u64, val_dim_u64};
    const std::array<uint64_t, 2U> qp_shape{q_proj_u64, hidden_u64};
    const std::array<uint64_t, 2U> kvp_shape{kv_dim_u64, hidden_u64};
    const std::array<uint64_t, 2U> op_shape{hidden_u64, q_dim_u64};
    const std::array<uint64_t, 1U> hd_shape{hd_u64};
    const std::array<uint64_t, 2U> mlp_up_shape{ffn_u64, hidden_u64};
    const std::array<uint64_t, 2U> mlp_dn_shape{hidden_u64, ffn_u64};

    std::vector<int> gdn_layer_indices;
    gdn_layer_indices.reserve(static_cast<size_t>(config_.num_hidden_layers));

    for (int l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string pfx = std::format("{}layers.{}.", prefix, l);
        PplxLayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_full_attention = config_.is_full_attention[static_cast<size_t>(l)];

        auto in_ln = resolve_staged_bf16(staged, pfx + "input_layernorm.weight",
                                         TensorPlacement::Vram, hidden_shape);
        auto post_ln = resolve_staged_bf16(staged, pfx + "post_attention_layernorm.weight",
                                           TensorPlacement::Vram, hidden_shape);
        if (!in_ln.ok() || !post_ln.ok()) {
            return Result<bool>::failure(!in_ln.ok() ? std::move(in_ln.error)
                                                     : std::move(post_ln.error));
        }
        lw.input_layernorm_w = static_cast<const __nv_bfloat16*>((*in_ln.value)->device_ptr);
        lw.post_attention_layernorm_w =
            static_cast<const __nv_bfloat16*>((*post_ln.value)->device_ptr);

        if (!lw.is_full_attention) {
            auto qkv = resolve_staged_bf16(staged, pfx + "linear_attn.in_proj_qkv.weight",
                                           TensorPlacement::Vram, qkv_shape);
            auto z = resolve_staged_bf16(staged, pfx + "linear_attn.in_proj_z.weight",
                                         TensorPlacement::Vram, z_shape);
            auto a_w = resolve_staged_bf16(staged, pfx + "linear_attn.in_proj_a.weight",
                                           TensorPlacement::Vram, ab_shape);
            auto b_w = resolve_staged_bf16(staged, pfx + "linear_attn.in_proj_b.weight",
                                           TensorPlacement::Vram, ab_shape);
            auto conv_w = resolve_staged_bf16(staged, pfx + "linear_attn.conv1d.weight",
                                              TensorPlacement::Vram, conv_shape);
            auto gnorm_w = resolve_staged_bf16(staged, pfx + "linear_attn.norm.weight",
                                               TensorPlacement::Vram, gdn_norm_shape);
            auto out_p = resolve_staged_bf16(staged, pfx + "linear_attn.out_proj.weight",
                                             TensorPlacement::Vram, gdn_out_shape);
            if (!qkv.ok() || !z.ok() || !a_w.ok() || !b_w.ok() || !conv_w.ok() || !gnorm_w.ok() ||
                !out_p.ok()) {
                return Result<bool>::failure(std::format("layer {} Safetensors GDN error", l));
            }
            lw.in_proj_qkv =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*qkv.value)->device_ptr),
                                .n = static_cast<int64_t>(conv_dim_u64),
                                .k = config_.hidden_size};
            lw.in_proj_z =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*z.value)->device_ptr),
                                .n = static_cast<int64_t>(val_dim_u64),
                                .k = config_.hidden_size};
            lw.in_proj_a_w = static_cast<const __nv_bfloat16*>((*a_w.value)->device_ptr);
            lw.in_proj_b_w = static_cast<const __nv_bfloat16*>((*b_w.value)->device_ptr);
            lw.conv1d_w = static_cast<const __nv_bfloat16*>((*conv_w.value)->device_ptr);
            lw.gdn_norm_w = static_cast<const __nv_bfloat16*>((*gnorm_w.value)->device_ptr);
            lw.gdn_out_proj =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*out_p.value)->device_ptr),
                                .n = config_.hidden_size,
                                .k = static_cast<int64_t>(val_dim_u64)};
            active_weight_bytes += (*qkv.value)->nbytes + (*z.value)->nbytes +
                                   (*a_w.value)->nbytes + (*b_w.value)->nbytes +
                                   (*conv_w.value)->nbytes + (*out_p.value)->nbytes;
            gdn_layer_indices.push_back(l);
        } else {
            auto qp = resolve_staged_bf16(staged, pfx + "self_attn.q_proj.weight",
                                          TensorPlacement::Vram, qp_shape);
            auto kp = resolve_staged_bf16(staged, pfx + "self_attn.k_proj.weight",
                                          TensorPlacement::Vram, kvp_shape);
            auto vp = resolve_staged_bf16(staged, pfx + "self_attn.v_proj.weight",
                                          TensorPlacement::Vram, kvp_shape);
            auto op = resolve_staged_bf16(staged, pfx + "self_attn.o_proj.weight",
                                          TensorPlacement::Vram, op_shape);
            auto qn = resolve_staged_bf16(staged, pfx + "self_attn.q_norm.weight",
                                          TensorPlacement::Vram, hd_shape);
            auto kn = resolve_staged_bf16(staged, pfx + "self_attn.k_norm.weight",
                                          TensorPlacement::Vram, hd_shape);
            if (!qp.ok() || !kp.ok() || !vp.ok() || !op.ok() || !qn.ok() || !kn.ok()) {
                return Result<bool>::failure(
                    std::format("layer {} Safetensors Full Attn error", l));
            }
            lw.q_proj =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*qp.value)->device_ptr),
                                .n = static_cast<int64_t>(q_proj_u64),
                                .k = config_.hidden_size};
            lw.k_proj =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*kp.value)->device_ptr),
                                .n = static_cast<int64_t>(kv_dim_u64),
                                .k = config_.hidden_size};
            lw.v_proj =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*vp.value)->device_ptr),
                                .n = static_cast<int64_t>(kv_dim_u64),
                                .k = config_.hidden_size};
            lw.o_proj =
                Fp8OrBf16Weight{.data = static_cast<const std::byte*>((*op.value)->device_ptr),
                                .n = config_.hidden_size,
                                .k = static_cast<int64_t>(q_dim_u64)};
            lw.q_norm_w = static_cast<const __nv_bfloat16*>((*qn.value)->device_ptr);
            lw.k_norm_w = static_cast<const __nv_bfloat16*>((*kn.value)->device_ptr);
            active_weight_bytes += (*qp.value)->nbytes + (*kp.value)->nbytes + (*vp.value)->nbytes +
                                   (*op.value)->nbytes;
        }

        auto g = resolve_staged_bf16(staged, pfx + "mlp.gate_proj.weight", TensorPlacement::Vram,
                                     mlp_up_shape);
        auto u = resolve_staged_bf16(staged, pfx + "mlp.up_proj.weight", TensorPlacement::Vram,
                                     mlp_up_shape);
        auto dn = resolve_staged_bf16(staged, pfx + "mlp.down_proj.weight", TensorPlacement::Vram,
                                      mlp_dn_shape);
        if (!g.ok() || !u.ok() || !dn.ok()) {
            return Result<bool>::failure(std::format("layer {} Safetensors MLP error", l));
        }
        lw.has_fused_gate_up = false;
        lw.gate_proj =
            Nvfp4OrBf16Weight{.codes = static_cast<const std::byte*>((*g.value)->device_ptr),
                              .n = static_cast<int64_t>(ffn_u64),
                              .k = config_.hidden_size};
        lw.up_proj =
            Nvfp4OrBf16Weight{.codes = static_cast<const std::byte*>((*u.value)->device_ptr),
                              .n = static_cast<int64_t>(ffn_u64),
                              .k = config_.hidden_size};
        lw.down_proj =
            Nvfp4OrBf16Weight{.codes = static_cast<const std::byte*>((*dn.value)->device_ptr),
                              .n = config_.hidden_size,
                              .k = static_cast<int64_t>(ffn_u64)};
        active_weight_bytes += (*g.value)->nbytes + (*u.value)->nbytes + (*dn.value)->nbytes;
    }

    // Read 24L A_log and dt_bias directly from host checkpoint (upcast to FP32) and upload into
    // persistent scratch so RAM Parking never touches them.
    const size_t vec_stride_bytes =
        static_cast<size_t>(round_up_u64(nv_u64 * sizeof(float), kScratchAlign));
    const size_t total_gdn_param_bytes = gdn_layer_indices.size() * 2U * vec_stride_bytes;
    auto gdn_alloc =
        ScopedPersistentScratch::allocate(rt.scratch_arena(), total_gdn_param_bytes, kScratchAlign);
    if (!gdn_alloc.ok()) {
        return Result<bool>::failure(
            std::format("persistent scratch allocation failed for Safetensors GDN FP32 params: {}",
                        gdn_alloc.error));
    }
    gdn_params_f32_scratch_ = std::move(*gdn_alloc.value);

    std::vector<std::byte> h_gdn_params(total_gdn_param_bytes, std::byte{0});
    for (size_t i = 0U; i < gdn_layer_indices.size(); ++i) {
        const int l = gdn_layer_indices[i];
        const std::string pfx = std::format("{}layers.{}.linear_attn.", prefix, l);
        auto a_f32 = ckpt.read_f32(pfx + "A_log");
        auto dt_f32 = ckpt.read_f32(pfx + "dt_bias");
        if (!a_f32.ok() || !dt_f32.ok() || a_f32.value->size() != static_cast<size_t>(nv_u64) ||
            dt_f32.value->size() != static_cast<size_t>(nv_u64)) {
            return Result<bool>::failure(
                std::format("layer {} missing or malformed A_log / dt_bias", l));
        }
        const size_t a_off = (2U * i) * vec_stride_bytes;
        const size_t b_off = ((2U * i) + 1U) * vec_stride_bytes;
        std::memcpy(h_gdn_params.data() + a_off, a_f32.value->data(),
                    a_f32.value->size() * sizeof(float));
        std::memcpy(h_gdn_params.data() + b_off, dt_f32.value->data(),
                    dt_f32.value->size() * sizeof(float));
        PplxLayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.a_log_f32 = reinterpret_cast<const float*>(gdn_params_f32_scratch_.va() + a_off);
        lw.dt_bias_f32 = reinterpret_cast<const float*>(gdn_params_f32_scratch_.va() + b_off);
    }
    StreamSyncGuard gdn_dma_sync(rt.compute_stream(), /*armed=*/true);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(gdn_params_f32_scratch_.va()), h_gdn_params.data(),
                        h_gdn_params.size(), cudaMemcpyHostToDevice,
                        rt.compute_stream()) != cudaSuccess) {
        return Result<bool>::failure("failed to upload GDN FP32 params to persistent scratch");
    }

    auto common_res = finish_common_setup(max_context_tokens, active_weight_bytes);
    if (common_res.ok()) {
        gdn_dma_sync.dismiss();
        readout_dma_sync.dismiss();
    }
    return common_res;
}

Result<bool> PplxDecider4bWeights::finish_common_setup(uint32_t max_context_tokens,
                                                       uint64_t active_weight_bytes) {
    core::PipelineARuntime& rt = *runtime_;
    const cudaStream_t stream = rt.compute_stream();

    // Configure GDN and non-paged Full Gated Attention descriptors.
    gdn_cfg_ = gdn::GdnConfig{
        .n_k_heads = config_.linear_num_key_heads,
        .n_v_heads = config_.linear_num_value_heads,
        .head_k_dim = config_.linear_key_head_dim,
        .head_v_dim = config_.linear_value_head_dim,
        .conv_kernel = config_.linear_conv_kernel_dim,
        .eps = config_.rms_norm_eps,
        .gate = gdn::GdnGate::Silu,
    };
    if (const warp_status_t st = gdn::compute_gdn_layer_geometry(gdn_cfg_, gdn_geom_);
        st != WARP_OK) {
        return Result<bool>::failure(
            std::format("compute_gdn_layer_geometry failed (status={})", static_cast<int>(st)));
    }

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
    attn_cfg_varlen_ = attn::AttnNonPagedConfig{
        .n_head = config_.num_attention_heads,
        .n_kv = config_.num_key_value_heads,
        .head_dim = config_.head_dim,
        .attn_scale = attn_scale,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
    };
    attn_cfg_isolated_ = attn::AttnNonPagedConfig{
        .n_head = config_.num_attention_heads,
        .n_kv = config_.num_key_value_heads,
        .head_dim = config_.head_dim,
        .attn_scale = attn_scale,
        .mask = attn::AttnNonPagedMask::IsolatedQuestions,
    };

    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    fp8_cal_ = kernels::default_fp8_gemm_calibration(sm_count);
    nvfp4_cal_ = kernels::default_nvfp4_gemm_calibration(sm_count);

    // Build and upload partial NeoX RoPE table (head_dim=64, rotary_pairs=32, theta=1e7) into
    // persistent scratch.
    const int rotary_dim = static_cast<int>(
        std::llround(static_cast<double>(config_.head_dim) * config_.partial_rotary_factor));
    const int rotary_pairs = rotary_dim / 2;
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count =
        kernels::rope_hi_floats(rotary_pairs, static_cast<int64_t>(max_context_tokens));
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(rotary_dim, rotary_pairs, config_.rope_theta,
                                      static_cast<int64_t>(max_context_tokens), h_lo, h_hi);
        st != WARP_OK) {
        return Result<bool>::failure("failed to build partial NeoX RoPE table");
    }

    const size_t lo_alloc_bytes =
        static_cast<size_t>(round_up_u64(lo_count * sizeof(float), kScratchAlign));
    const size_t hi_alloc_bytes =
        static_cast<size_t>(round_up_u64(hi_count * sizeof(float), kScratchAlign));
    auto lo_alloc =
        ScopedPersistentScratch::allocate(rt.scratch_arena(), lo_alloc_bytes, kScratchAlign);
    auto hi_alloc =
        ScopedPersistentScratch::allocate(rt.scratch_arena(), hi_alloc_bytes, kScratchAlign);
    if (!lo_alloc.ok() || !hi_alloc.ok()) {
        return Result<bool>::failure("persistent scratch exhausted allocating partial RoPE tables");
    }
    rope_lo_scratch_ = std::move(*lo_alloc.value);
    rope_hi_scratch_ = std::move(*hi_alloc.value);

    // Declared after h_lo/h_hi so destructor syncs stream before freeing host buffers on error.
    StreamSyncGuard rope_dma_sync(stream, /*armed=*/true);
    auto* d_lo = reinterpret_cast<float*>(rope_lo_scratch_.va());
    auto* d_hi = reinterpret_cast<float*>(rope_hi_scratch_.va());
    if (cudaMemcpyAsync(d_lo, h_lo.data(), lo_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
        return Result<bool>::failure("failed to upload partial RoPE tables to persistent scratch");
    }
    rope_tab_ = kernels::RopeTab{
        .lo = d_lo,
        .hi = d_hi,
        .head_dim = rotary_dim,
        .rotary_pairs = rotary_pairs,
        .max_positions = static_cast<int64_t>(max_context_tokens),
    };

    // Prepare custom CUDA kernels (dynamic SMEM attributes) once outside graph capture.
    if (const warp_status_t st = gdn::gdn_prepare(gdn_cfg_); st != WARP_OK) {
        return Result<bool>::failure(
            std::format("gdn_prepare failed (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = attn::attn_nonpaged_prepare(attn_cfg_varlen_); st != WARP_OK) {
        return Result<bool>::failure(
            std::format("attn_nonpaged_prepare(varlen) failed (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = attn::attn_nonpaged_prepare(attn_cfg_isolated_); st != WARP_OK) {
        return Result<bool>::failure(std::format(
            "attn_nonpaged_prepare(isolated) failed (status={})", static_cast<int>(st)));
    }
    if (is_quantized()) {
        if (const warp_status_t st = kernels::nvfp4_gate_up_swiglu_prepare(); st != WARP_OK) {
            return Result<bool>::failure(
                std::format("nvfp4_gate_up_swiglu_prepare failed ({})", static_cast<int>(st)));
        }
        if (const warp_status_t st = kernels::fp8_w8a16_window_prepare(16LL); st != WARP_OK) {
            return Result<bool>::failure(
                std::format("fp8_w8a16_window_prepare failed ({})", static_cast<int>(st)));
        }
        if (const warp_status_t st = kernels::nvfp4_w4a16_window_prepare(16LL); st != WARP_OK) {
            return Result<bool>::failure(
                std::format("nvfp4_w4a16_window_prepare failed ({})", static_cast<int>(st)));
        }
    }

    // Prepare all CublasLtExecutor keys once at load time (never inside CUDA Graph capture).
    CublasLtExecutor& exec = rt.cublaslt_executor();
    CublasLtPipelineState& pipe = rt.cublaslt_pipeline();

    const PplxLayerWeights* sample_gdn = nullptr;
    const PplxLayerWeights* sample_attn = nullptr;
    for (const PplxLayerWeights& lw : layers_) {
        if (!lw.is_full_attention && sample_gdn == nullptr) {
            sample_gdn = &lw;
        }
        if (lw.is_full_attention && sample_attn == nullptr) {
            sample_attn = &lw;
        }
    }
    if (sample_gdn == nullptr || sample_attn == nullptr) {
        return Result<bool>::failure(
            "model must have both linear_attention and full_attention layers");
    }

    const auto hidden_u64 = static_cast<uint64_t>(config_.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(config_.intermediate_size);
    const auto readout_u64 = static_cast<uint64_t>(config_.num_readout_classes);
    const auto conv_dim_u64 = static_cast<uint64_t>(gdn_geom_.conv_dim);
    const auto val_dim_u64 = static_cast<uint64_t>(gdn_geom_.value_dim);
    const auto kv_dim_u64 = static_cast<uint64_t>(config_.num_key_value_heads * config_.head_dim);

    // 1. Readout [255, 2560] BF16 -> FP32
    keys_.readout_decode = CublasLtAlgoKey{
        .precision = CublasLtPrecision::BF16,
        .n = readout_u64,
        .k = hidden_u64,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
    if (auto r = prepare_cublaslt_key(exec, pipe, keys_.readout_decode, readout_w_, nullptr, stream,
                                      "readout_decode");
        !r.ok()) {
        return r;
    }
    keys_.readout_prefill = keys_.readout_decode;
    keys_.readout_prefill.regime = CublasLtRegime::Prefill;
    if (exec.prepare_one(pipe, {.key = keys_.readout_prefill, .weight_sample = readout_w_},
                         stream) == WARP_OK) {
        keys_.has_readout_prefill = true;
    }

    // 2. Main linear projections (FP8 for .warp, BF16 for Safetensors)
    const CublasLtPrecision main_prec =
        is_quantized() ? CublasLtPrecision::FP8 : CublasLtPrecision::BF16;
    auto prep_pair = [&](CublasLtAlgoKey& dec_k, CublasLtAlgoKey& pref_k, uint64_t n, uint64_t k,
                         const Fp8OrBf16Weight& sample, std::string_view name) -> Result<bool> {
        dec_k = CublasLtAlgoKey{
            .precision = main_prec,
            .n = n,
            .k = k,
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        pref_k = dec_k;
        pref_k.regime = CublasLtRegime::Prefill;
        if (auto r = prepare_cublaslt_key(exec, pipe, dec_k, sample.data, sample.dev_scale, stream,
                                          name);
            !r.ok()) {
            return r;
        }
        return prepare_cublaslt_key(exec, pipe, pref_k, sample.data, sample.dev_scale, stream,
                                    name);
    };

    if (auto r = prep_pair(keys_.proj_8192_2560_decode, keys_.proj_8192_2560_prefill, conv_dim_u64,
                           hidden_u64, sample_gdn->in_proj_qkv, "proj_8192_2560");
        !r.ok()) {
        return r;
    }
    if (auto r = prep_pair(keys_.proj_4096_2560_decode, keys_.proj_4096_2560_prefill, val_dim_u64,
                           hidden_u64, sample_gdn->in_proj_z, "proj_4096_2560");
        !r.ok()) {
        return r;
    }
    if (auto r = prep_pair(keys_.proj_1024_2560_decode, keys_.proj_1024_2560_prefill, kv_dim_u64,
                           hidden_u64, sample_attn->k_proj, "proj_1024_2560");
        !r.ok()) {
        return r;
    }
    if (auto r = prep_pair(keys_.proj_2560_4096_decode, keys_.proj_2560_4096_prefill, hidden_u64,
                           val_dim_u64, sample_gdn->gdn_out_proj, "proj_2560_4096");
        !r.ok()) {
        return r;
    }

    // 3. MLP projections (NVFP4 Device pointer mode for .warp, BF16 Host pointer mode for
    // Safetensors). Gate A proved NVFP4 down_proj Prefill ties/beats Decode across all M, while
    // fused gate_up runs through nvfp4_gate_up_swiglu_nvfp4 (unfused gate_proj/up_proj keeps
    // split keys).
    const CublasLtPrecision mlp_prec =
        is_quantized() ? CublasLtPrecision::NVFP4 : CublasLtPrecision::BF16;
    const CublasLtPointerMode mlp_pm =
        is_quantized() ? CublasLtPointerMode::Device : CublasLtPointerMode::Host;

    keys_.mlp_down_prefill = CublasLtAlgoKey{
        .precision = mlp_prec,
        .n = hidden_u64,
        .k = ffn_u64,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = mlp_pm,
    };
    if (auto r =
            prepare_cublaslt_key(exec, pipe, keys_.mlp_down_prefill, sample_gdn->down_proj.codes,
                                 sample_gdn->down_proj.scales, stream, "mlp_down_prefill");
        !r.ok()) {
        return r;
    }
    if (!is_quantized()) {
        keys_.mlp_down_decode = keys_.mlp_down_prefill;
        keys_.mlp_down_decode.regime = CublasLtRegime::Decode;
        if (auto r =
                prepare_cublaslt_key(exec, pipe, keys_.mlp_down_decode, sample_gdn->down_proj.codes,
                                     sample_gdn->down_proj.scales, stream, "mlp_down_decode");
            !r.ok()) {
            return r;
        }
        keys_.has_mlp_down_decode = true;
    }

    const auto unfused_it = std::ranges::find_if(
        layers_, [](const PplxLayerWeights& lw) noexcept { return !lw.has_fused_gate_up; });
    if (unfused_it != layers_.end()) {
        keys_.mlp_split_decode = CublasLtAlgoKey{
            .precision = mlp_prec,
            .n = ffn_u64,
            .k = hidden_u64,
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = mlp_pm,
        };
        keys_.mlp_split_prefill = keys_.mlp_split_decode;
        keys_.mlp_split_prefill.regime = CublasLtRegime::Prefill;
        if (auto r = prepare_cublaslt_key(exec, pipe, keys_.mlp_split_decode,
                                          unfused_it->gate_proj.codes, unfused_it->gate_proj.scales,
                                          stream, "mlp_split_decode");
            !r.ok()) {
            return r;
        }
        if (auto r = prepare_cublaslt_key(exec, pipe, keys_.mlp_split_prefill,
                                          unfused_it->gate_proj.codes, unfused_it->gate_proj.scales,
                                          stream, "mlp_split_prefill");
            !r.ok()) {
            return r;
        }
        keys_.has_mlp_split = true;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return Result<bool>::failure(
            "failed to synchronize compute stream after pplx-decider:4b load");
    }
    rope_dma_sync.dismiss();

    spec_ = core::ClassifyModelSpec{
        .vocab_size = static_cast<uint32_t>(config_.vocab_size),
        .hidden_size = static_cast<uint32_t>(config_.hidden_size),
        .num_layers = static_cast<uint32_t>(config_.num_hidden_layers),
        .max_context_tokens = max_context_tokens,
        .num_readout_classes = static_cast<uint32_t>(config_.num_readout_classes),
        .vram_weights_bytes = weight_arena_.mapped_pages() * kVmmPageBytes,
        .pinned_ram_bytes = static_cast<uint64_t>(embed_pinned_arena_.mapped_size()),
        .active_weight_bytes_per_token = active_weight_bytes,
        .readout_temperature = config_.readout_temperature,
    };

    return Result<bool>::success(true);
}

uint64_t PplxDecider4bWeights::persistent_scratch_bytes() const noexcept {
    return static_cast<uint64_t>(rope_lo_scratch_.size_bytes()) +
           static_cast<uint64_t>(rope_hi_scratch_.size_bytes()) +
           static_cast<uint64_t>(gdn_params_f32_scratch_.size_bytes()) +
           static_cast<uint64_t>(dev_scales_scratch_.size_bytes());
}

warp_status_t PplxDecider4bWeights::reconfigure_rope(int new_max_context_tokens,
                                                     cudaStream_t stream) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (new_max_context_tokens <= 0 || new_max_context_tokens > config_.max_position_embeddings) {
        return WARP_ERR_INVALID_ARG;
    }

    const int old_max_context_tokens = static_cast<int>(spec_.max_context_tokens);
    const bool rope_hi_missing = (!rope_hi_scratch_.valid() || rope_tab_.hi == nullptr);
    if (new_max_context_tokens == old_max_context_tokens && !rope_hi_missing) {
        return WARP_OK;
    }

    const int rotary_dim = rope_tab_.head_dim;
    const int rotary_pairs = rope_tab_.rotary_pairs;
    const size_t new_hi_count =
        kernels::rope_hi_floats(rotary_pairs, static_cast<int64_t>(new_max_context_tokens));
    const size_t old_hi_count =
        kernels::rope_hi_floats(rotary_pairs, static_cast<int64_t>(old_max_context_tokens));

    if (!rope_hi_missing && new_hi_count == old_hi_count) {
        rope_tab_.max_positions = static_cast<int64_t>(new_max_context_tokens);
        spec_.max_context_tokens = static_cast<uint32_t>(new_max_context_tokens);
        return WARP_OK;
    }

    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(new_hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(rotary_dim, rotary_pairs, config_.rope_theta,
                                      static_cast<int64_t>(new_max_context_tokens), h_lo, h_hi);
        st != WARP_OK) {
        return st;
    }

    ScratchArena& scratch = runtime_->scratch_arena();
    const uint64_t new_hi_bytes = round_up_u64(new_hi_count * sizeof(float), kScratchAlign);
    const uint64_t old_hi_bytes = static_cast<uint64_t>(rope_hi_scratch_.size_bytes());
    if (new_hi_bytes > scratch.persistent_free_bytes() + old_hi_bytes) {
        return WARP_REFUSED_CAPACITY;
    }

    auto upload_hi = [&](std::span<const float> host_hi,
                         ScopedPersistentScratch& out_scratch) -> warp_status_t {
        const size_t alloc_bytes =
            static_cast<size_t>(round_up_u64(host_hi.size() * sizeof(float), kScratchAlign));
        auto hi_alloc = ScopedPersistentScratch::allocate(scratch, alloc_bytes, kScratchAlign);
        if (!hi_alloc.ok()) {
            return WARP_REFUSED_CAPACITY;
        }
        // Declared after hi_alloc so destructor syncs stream before freeing host/device memory.
        StreamSyncGuard dma_sync(stream, /*armed=*/true);
        auto* d_hi = reinterpret_cast<float*>(hi_alloc.value->va());
        if (cudaMemcpyAsync(d_hi, host_hi.data(), host_hi.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
        dma_sync.dismiss();
        out_scratch = std::move(*hi_alloc.value);
        return WARP_OK;
    };

    ScopedPersistentScratch new_hi_scratch;
    warp_status_t up_st = WARP_REFUSED_CAPACITY;
    bool released_old = false;

    if (new_hi_bytes <= scratch.persistent_free_bytes()) {
        up_st = upload_hi(h_hi, new_hi_scratch);
    }
    if (up_st == WARP_REFUSED_CAPACITY) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
        rope_hi_scratch_.reset();
        rope_tab_.hi = nullptr;
        released_old = true;
        up_st = upload_hi(h_hi, new_hi_scratch);
    }

    if (up_st != WARP_OK) {
        new_hi_scratch.reset();
        if (released_old) {
            std::vector<float> old_hi(old_hi_count);
            ScopedPersistentScratch restored_hi;
            if (kernels::build_rope_table(rotary_dim, rotary_pairs, config_.rope_theta,
                                          static_cast<int64_t>(old_max_context_tokens), h_lo,
                                          old_hi) == WARP_OK &&
                upload_hi(old_hi, restored_hi) == WARP_OK) {
                rope_hi_scratch_ = std::move(restored_hi);
                rope_tab_.hi = reinterpret_cast<const float*>(rope_hi_scratch_.va());
            } else {
                rope_hi_scratch_.reset();
                rope_tab_.hi = nullptr;
            }
        }
        return up_st;
    }

    rope_hi_scratch_ = std::move(new_hi_scratch);
    rope_tab_.hi = reinterpret_cast<const float*>(rope_hi_scratch_.va());
    rope_tab_.max_positions = static_cast<int64_t>(new_max_context_tokens);
    spec_.max_context_tokens = static_cast<uint32_t>(new_max_context_tokens);
    return WARP_OK;
}

} // namespace warp::models::pplx_decider
