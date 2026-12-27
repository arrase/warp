#include "gemma4_26b_weights.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::gemma4_26b {

struct DirectExpertsLoaderCtx {
    const WarpFile* warp_file = nullptr;
    uint64_t experts_section_offset = 0ULL;
    uint32_t num_experts = 0U;
    uint64_t blob_stride_bytes = 0ULL;
    WarpVramStreamer streamer;
};

namespace {

inline constexpr int32_t kExpectedLayers = 30;
inline constexpr int32_t kExpectedSwaLayers = 25;
inline constexpr int32_t kExpectedGlobalLayers = 5;
inline constexpr int32_t kExpectedHidden = 2816;
inline constexpr int32_t kExpectedIntermediate = 2112;
inline constexpr int32_t kExpectedMoeIntermediate = 704;
inline constexpr int32_t kExpectedNumExperts = 128;
inline constexpr int32_t kExpectedTopK = 8;
inline constexpr int32_t kExpectedHeads = 16;
inline constexpr int32_t kExpectedSwaKvHeads = 8;
inline constexpr int32_t kExpectedGlobalKvHeads = 2;
inline constexpr int32_t kExpectedSwaHeadDim = 256;
inline constexpr int32_t kExpectedGlobalHeadDim = 512;
inline constexpr int32_t kExpectedVocab = 262144;
inline constexpr int32_t kExpectedSlidingWindow = 1024;

inline constexpr uint64_t kMinKvArenaVaCapacityBytes = 4ULL * kGiB;
inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr size_t kKvMinHeadroomPages = 2U;
// Retain >= 0.35 GiB (180 * 2 MiB = 360 MiB) retractable VA_MoE tail for Phase 17 EncoderRegion.
inline constexpr size_t kEncoderRetractableTailPages = 180U;
inline constexpr size_t kAutoMinKvReservePages = 512U; // 1.0 GiB KV floor during auto-sizing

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

struct PersistentRopeTable {
    kernels::RopeTab tab{};
    ScopedPersistentScratch lo;
    ScopedPersistentScratch hi;
};

struct FloatTensorView {
    const void* ptr = nullptr;
    kernels::WarpElemDType elem_dtype = kernels::WarpElemDType::BF16;
    kernels::MoeScaleDtype moe_dtype = kernels::MoeScaleDtype::BF16;
};

// Exact IEEE-754 round-to-nearest-even from FP32 to BF16, returned as FP32.
[[nodiscard]] float round_f32_to_bf16_as_f32(float val) noexcept {
    const auto bits = std::bit_cast<uint32_t>(val);
    const uint32_t lsb = (bits >> 16U) & 1U;
    const uint32_t rounded = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    return std::bit_cast<float>(rounded);
}

[[nodiscard]] bool read_i32_field(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] bool read_f64_field(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_i32_list(const nlohmann::json& obj, std::string_view key,
                                 std::vector<int32_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (it->is_number_integer()) {
        const int64_t val = it->get<int64_t>();
        if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
        return true;
    }
    if (!it->is_array()) {
        return false;
    }
    out.reserve(it->size());
    for (const nlohmann::json& item : *it) {
        if (!item.is_number_integer()) {
            return false;
        }
        const int64_t val = item.get<int64_t>();
        if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
    }
    return true;
}

[[nodiscard]] Result<int32_t> require_vocab_token(const WarpVocabTable& vocab,
                                                  std::string_view piece) {
    const std::optional<int32_t> id = vocab.find_token_id(piece);
    if (!id.has_value()) {
        return Result<int32_t>::failure(
            std::format("Gemma 4 26B tokenizer missing required token piece '{}'", piece));
    }
    return Result<int32_t>::success(*id);
}

[[nodiscard]] Result<bool> parse_rope_entry(const nlohmann::json& rope_obj, std::string_view key,
                                            double& theta, double& factor) {
    const auto it = rope_obj.find(key);
    if (it == rope_obj.end() || !it->is_object()) {
        return Result<bool>::failure(std::format("rope_parameters missing {}", key));
    }
    if (!read_f64_field(*it, "rope_theta", theta) || theta <= 0.0) {
        return Result<bool>::failure(std::format("invalid {}.rope_theta", key));
    }
    double parsed_factor = 1.0;
    if (it->contains("partial_rotary_factor") &&
        (!read_f64_field(*it, "partial_rotary_factor", parsed_factor) || parsed_factor <= 0.0 ||
         parsed_factor > 1.0)) {
        return Result<bool>::failure(std::format("invalid {}.partial_rotary_factor", key));
    }
    factor = parsed_factor;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_rope_section(const nlohmann::json& text_cfg, RotaryConfig& out) {
    const auto rope_it = text_cfg.find("rope_parameters");
    if (rope_it == text_cfg.end() || !rope_it->is_object()) {
        return Result<bool>::failure("Gemma 4 26B hf_config.text_config missing rope_parameters");
    }
    if (auto swa_res = parse_rope_entry(*rope_it, "sliding_attention", out.sliding_theta,
                                        out.sliding_partial_factor);
        !swa_res.ok()) {
        return swa_res;
    }
    return parse_rope_entry(*rope_it, "full_attention", out.full_theta, out.full_partial_factor);
}

[[nodiscard]] Result<bool> parse_geometry_and_norms(const nlohmann::json& hf_cfg,
                                                    const nlohmann::json& text_cfg,
                                                    Gemma4_26bConfig& out) {
    const auto moe_it = text_cfg.find("enable_moe_block");
    const bool enable_moe =
        (moe_it != text_cfg.end() && moe_it->is_boolean())
            ? moe_it->get<bool>()
            : (hf_cfg.contains("enable_moe_block") && hf_cfg["enable_moe_block"].is_boolean() &&
               hf_cfg["enable_moe_block"].get<bool>());
    if (!enable_moe) {
        return Result<bool>::failure("Gemma 4 26B text_config requires enable_moe_block=true");
    }

    if (!read_i32_field(text_cfg, "vocab_size", out.dims.vocab_size) ||
        !read_i32_field(text_cfg, "hidden_size", out.dims.hidden_size) ||
        !read_i32_field(text_cfg, "intermediate_size", out.dims.intermediate_size) ||
        !read_i32_field(text_cfg, "moe_intermediate_size", out.dims.moe_intermediate_size) ||
        !read_i32_field(text_cfg, "num_experts", out.dims.num_experts) ||
        !read_i32_field(text_cfg, "top_k_experts", out.dims.top_k_experts) ||
        !read_i32_field(text_cfg, "num_hidden_layers", out.dims.num_hidden_layers) ||
        !read_i32_field(text_cfg, "num_attention_heads", out.dims.num_attention_heads) ||
        !read_i32_field(text_cfg, "num_key_value_heads", out.num_key_value_heads) ||
        !read_i32_field(text_cfg, "num_global_key_value_heads", out.num_global_key_value_heads) ||
        !read_i32_field(text_cfg, "head_dim", out.head_dim) ||
        !read_i32_field(text_cfg, "global_head_dim", out.global_head_dim) ||
        !read_i32_field(text_cfg, "sliding_window", out.sliding_window) ||
        !read_i32_field(text_cfg, "max_position_embeddings", out.dims.max_position_embeddings)) {
        return Result<bool>::failure(
            "Gemma 4 26B text_config missing required integer geometry fields");
    }

    double eps = 0.0;
    double softcap = 0.0;
    if (!read_f64_field(text_cfg, "rms_norm_eps", eps) || eps <= 0.0 ||
        !read_f64_field(text_cfg, "final_logit_softcapping", softcap) || softcap < 0.0) {
        return Result<bool>::failure(
            "Gemma 4 26B text_config missing valid rms_norm_eps or final_logit_softcapping");
    }
    out.norm.rms_norm_eps = static_cast<float>(eps);
    out.final_logit_softcapping = static_cast<float>(softcap);
    out.norm.embed_scale = round_f32_to_bf16_as_f32(
        static_cast<float>(std::sqrt(static_cast<double>(out.dims.hidden_size))));

    if (const auto keqv_it = text_cfg.find("attention_k_eq_v");
        keqv_it != text_cfg.end() && keqv_it->is_boolean()) {
        out.attention_k_eq_v = keqv_it->get<bool>();
    } else {
        return Result<bool>::failure("Gemma 4 26B text_config missing attention_k_eq_v");
    }

    if (const auto tie_it = text_cfg.find("tie_word_embeddings");
        tie_it != text_cfg.end() && tie_it->is_boolean()) {
        out.norm.tie_word_embeddings = tie_it->get<bool>();
    } else if (const auto root_tie = hf_cfg.find("tie_word_embeddings");
               root_tie != hf_cfg.end() && root_tie->is_boolean()) {
        out.norm.tie_word_embeddings = root_tie->get<bool>();
    }

    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> validate_expected_geometry(const Gemma4_26bConfig& cfg) {
    if (cfg.dims.num_hidden_layers != kExpectedLayers || cfg.dims.hidden_size != kExpectedHidden ||
        cfg.dims.intermediate_size != kExpectedIntermediate ||
        cfg.dims.moe_intermediate_size != kExpectedMoeIntermediate ||
        cfg.dims.num_experts != kExpectedNumExperts || cfg.dims.top_k_experts != kExpectedTopK ||
        cfg.dims.num_attention_heads != kExpectedHeads ||
        cfg.num_key_value_heads != kExpectedSwaKvHeads ||
        cfg.num_global_key_value_heads != kExpectedGlobalKvHeads ||
        cfg.head_dim != kExpectedSwaHeadDim || cfg.global_head_dim != kExpectedGlobalHeadDim ||
        cfg.dims.vocab_size != kExpectedVocab || cfg.sliding_window != kExpectedSlidingWindow ||
        !cfg.attention_k_eq_v) {
        return Result<bool>::failure(
            "Gemma 4 26B geometry mismatch against expected 30L/2816H/2112MLP/128x704MoE topology");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_layer_types(const nlohmann::json& text_cfg,
                                             Gemma4_26bConfig& out) {
    const auto lt_it = text_cfg.find("layer_types");
    if (lt_it == text_cfg.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(out.dims.num_hidden_layers)) {
        return Result<bool>::failure("Gemma 4 26B text_config missing 30-entry layer_types array");
    }

    out.layers.is_global.reserve(lt_it->size());
    out.layers.group_index.reserve(lt_it->size());
    int swa_count = 0;
    int global_count = 0;
    int last_global = -1;
    for (size_t i = 0U; i < lt_it->size(); ++i) {
        const nlohmann::json& item = (*lt_it)[i];
        if (!item.is_string()) {
            return Result<bool>::failure("layer_types entries must be strings");
        }
        if (const auto kind = item.get<std::string_view>(); kind == "sliding_attention") {
            out.layers.is_global.push_back(false);
            out.layers.group_index.push_back(swa_count++);
        } else if (kind == "full_attention") {
            out.layers.is_global.push_back(true);
            out.layers.group_index.push_back(global_count++);
            last_global = static_cast<int>(i);
        } else {
            return Result<bool>::failure(std::format("unsupported Gemma 4 layer_type '{}'", kind));
        }
    }
    if (swa_count != kExpectedSwaLayers || global_count != kExpectedGlobalLayers ||
        last_global < 0) {
        return Result<bool>::failure(std::format(
            "expected 25 SWA + 5 Global layers, got {} SWA + {} Global", swa_count, global_count));
    }
    out.num_swa_layers = swa_count;
    out.num_global_layers = global_count;
    out.last_global_layer_idx = last_global;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<sampling::ReasoningDialect>
build_gemma4_dialect(const nlohmann::json& text_cfg, const nlohmann::json& gen_cfg,
                     const WarpVocabTable& vocab) {
    sampling::ReasoningDialect dialect{};

    if (!read_i32_field(gen_cfg, "bos_token_id", dialect.bos_token_id) &&
        !read_i32_field(text_cfg, "bos_token_id", dialect.bos_token_id)) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 26B missing bos_token_id");
    }
    if (!read_i32_field(gen_cfg, "pad_token_id", dialect.pad_token_id) &&
        !read_i32_field(text_cfg, "pad_token_id", dialect.pad_token_id)) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 26B missing pad_token_id");
    }
    if (!read_i32_list(gen_cfg, "eos_token_id", dialect.eos_token_ids)) {
        return Result<sampling::ReasoningDialect>::failure(
            "Gemma 4 26B generation_config has invalid eos_token_id");
    }
    if (dialect.eos_token_ids.empty() &&
        (!read_i32_list(text_cfg, "eos_token_id", dialect.eos_token_ids) ||
         dialect.eos_token_ids.empty())) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 26B missing eos_token_id");
    }
    if (!read_i32_list(gen_cfg, "suppress_tokens", dialect.suppress_token_ids)) {
        return Result<sampling::ReasoningDialect>::failure(
            "Gemma 4 26B generation_config has invalid suppress_tokens");
    }

    const auto channel_open = require_vocab_token(vocab, "<|channel>");
    if (!channel_open.ok()) {
        return Result<sampling::ReasoningDialect>::failure(channel_open.error);
    }
    const auto thought_tok = require_vocab_token(vocab, "thought");
    if (!thought_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(thought_tok.error);
    }
    const auto newline_tok = require_vocab_token(vocab, "\n");
    if (!newline_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(newline_tok.error);
    }
    const auto channel_close = require_vocab_token(vocab, "<channel|>");
    if (!channel_close.ok()) {
        return Result<sampling::ReasoningDialect>::failure(channel_close.error);
    }
    const auto fence_tok = require_vocab_token(vocab, "```");
    if (!fence_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(fence_tok.error);
    }
    const auto tool_call_tok = require_vocab_token(vocab, "<|tool_call>");
    if (!tool_call_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(tool_call_tok.error);
    }

    dialect.thought_start_seq = {*channel_open.value, *thought_tok.value, *newline_tok.value};
    dialect.thought_end_seq = {*channel_close.value};
    if (const std::optional<int32_t> fenced_nl = vocab.find_token_id("\n```\n");
        fenced_nl.has_value()) {
        dialect.close_code_fence_seq = {*fenced_nl};
    } else {
        dialect.close_code_fence_seq = {*newline_tok.value, *fence_tok.value, *newline_tok.value};
    }
    dialect.tool_call_start_seq = {*tool_call_tok.value};
    return Result<sampling::ReasoningDialect>::success(std::move(dialect));
}

[[nodiscard]] size_t compute_bounded_kv_max_pages(uint64_t required_bytes, int max_chunk_tokens,
                                                  int block_tokens, int num_layers,
                                                  bool enable_prefix_cache,
                                                  size_t arena_max_pages) noexcept {
    const size_t req_pages = std::max<size_t>(
        1U, static_cast<size_t>(round_up_u64(required_bytes, kVmmPageBytes) / kVmmPageBytes));
    const uint64_t cow_bytes =
        ceil_div_u64(static_cast<uint64_t>(max_chunk_tokens), static_cast<uint64_t>(block_tokens)) *
        static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(kKvSubBlock64KiB);
    const size_t cow_pages =
        static_cast<size_t>(round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1U;
    const size_t headroom = enable_prefix_cache
                                ? std::max({kKvMinHeadroomPages, req_pages / 8U, cow_pages})
                                : kKvMinHeadroomPages;
    return std::min(arena_max_pages, req_pages + headroom);
}

[[nodiscard]] Result<const void*>
resolve_bf16_tensor(const WarpTensorIndex& index, std::string_view name,
                    std::string_view expected_section, const std::byte* section_base,
                    uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' in section '{}' (expected '{}')", name, desc->section, expected_section));
    }
    if (desc->codec != WarpCodec::BF16) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' has codec '{}' (expected BF16)", name, warp_codec_name(desc->codec)));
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

[[nodiscard]] Result<FloatTensorView>
resolve_bf16_or_f32_tensor(const WarpTensorIndex& index, std::string_view name,
                           std::string_view expected_section, const std::byte* section_base,
                           uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<FloatTensorView>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section) {
        return Result<FloatTensorView>::failure(std::format(
            "tensor '{}' in section '{}' (expected '{}')", name, desc->section, expected_section));
    }
    if (desc->codec != WarpCodec::BF16 && desc->codec != WarpCodec::F32) {
        return Result<FloatTensorView>::failure(
            std::format("tensor '{}' has codec '{}' (expected BF16 or F32)", name,
                        warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<FloatTensorView>::failure(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<FloatTensorView>::failure(
            std::format("tensor '{}' payload exceeds section '{}'", name, expected_section));
    }
    const bool is_f32 = (desc->codec == WarpCodec::F32);
    return Result<FloatTensorView>::success(FloatTensorView{
        .ptr = static_cast<const void*>(section_base + desc->data_offset),
        .elem_dtype = is_f32 ? kernels::WarpElemDType::F32 : kernels::WarpElemDType::BF16,
        .moe_dtype = is_f32 ? kernels::MoeScaleDtype::F32 : kernels::MoeScaleDtype::BF16,
    });
}

[[nodiscard]] Result<Int4WeightView>
resolve_int4_tensor(const WarpTensorIndex& index, std::string_view name,
                    const std::byte* dense_base, uint64_t dense_bytes, int64_t expected_n,
                    int64_t expected_k, uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<Int4WeightView>::failure(
            std::format("missing INT4 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::INT4_SYM_G32) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected dense/INT4_SYM_G32", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t codes_end = 0ULL;
    uint64_t scales_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, codes_end) ||
        codes_end > dense_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, scales_end) ||
        scales_end > dense_bytes) {
        return Result<Int4WeightView>::failure(
            std::format("INT4 tensor '{}' payload exceeds dense section", name));
    }
    active_bytes_accum += desc->data_size + desc->scales_size;
    return Result<Int4WeightView>::success(Int4WeightView{
        .codes = reinterpret_cast<const uint8_t*>(dense_base + desc->data_offset),
        .scales = reinterpret_cast<const uint16_t*>(dense_base + desc->scales_offset),
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<PersistentRopeTable>
build_and_upload_rope_table(ScratchArena& scratch, int head_dim, int rotary_pairs, double theta,
                            int64_t max_positions, cudaStream_t stream) {
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count = kernels::rope_hi_floats(rotary_pairs, max_positions);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi);
        st != WARP_OK) {
        return Result<PersistentRopeTable>::failure("failed to build RoPE table on host");
    }

    const size_t lo_alloc_bytes =
        static_cast<size_t>(round_up_u64(lo_count * sizeof(float), kScratchAlign));
    const size_t hi_alloc_bytes =
        static_cast<size_t>(round_up_u64(hi_count * sizeof(float), kScratchAlign));
    auto lo_alloc = ScopedPersistentScratch::allocate(scratch, lo_alloc_bytes, kScratchAlign);
    if (!lo_alloc.ok()) {
        return Result<PersistentRopeTable>::failure(std::format(
            "VA_Scratch persistent slice exhausted allocating RoPE lo table: {}", lo_alloc.error));
    }
    auto hi_alloc = ScopedPersistentScratch::allocate(scratch, hi_alloc_bytes, kScratchAlign);
    if (!hi_alloc.ok()) {
        return Result<PersistentRopeTable>::failure(std::format(
            "VA_Scratch persistent slice exhausted allocating RoPE hi table: {}", hi_alloc.error));
    }

    StreamSyncGuard dma_sync(stream, /*armed=*/true);
    auto* d_lo = reinterpret_cast<float*>(lo_alloc.value->va());
    auto* d_hi = reinterpret_cast<float*>(hi_alloc.value->va());
    if (cudaMemcpyAsync(d_lo, h_lo.data(), lo_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return Result<PersistentRopeTable>::failure(
            "failed to upload RoPE tables to VA_Scratch persistent slice");
    }
    dma_sync.dismiss();

    return Result<PersistentRopeTable>::success(PersistentRopeTable{
        .tab =
            kernels::RopeTab{
                .lo = d_lo,
                .hi = d_hi,
                .head_dim = head_dim,
                .rotary_pairs = rotary_pairs,
                .max_positions = max_positions,
            },
        .lo = std::move(*lo_alloc.value),
        .hi = std::move(*hi_alloc.value),
    });
}

[[nodiscard]] warp_status_t build_and_upload_rope_hi(ScratchArena& scratch, int head_dim,
                                                     int rotary_pairs, double theta,
                                                     int64_t max_positions, cudaStream_t stream,
                                                     ScopedPersistentScratch& out_hi) {
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count = kernels::rope_hi_floats(rotary_pairs, max_positions);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi);
        st != WARP_OK) {
        return st;
    }

    const size_t hi_alloc_bytes =
        static_cast<size_t>(round_up_u64(hi_count * sizeof(float), kScratchAlign));
    auto hi_alloc = ScopedPersistentScratch::allocate(scratch, hi_alloc_bytes, kScratchAlign);
    if (!hi_alloc.ok()) {
        return WARP_REFUSED_CAPACITY;
    }

    StreamSyncGuard dma_sync(stream, /*armed=*/true);
    auto* d_hi = reinterpret_cast<float*>(hi_alloc.value->va());
    if (cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    dma_sync.dismiss();
    out_hi = std::move(*hi_alloc.value);
    return WARP_OK;
}

template <typename T>
[[nodiscard]] Result<T*> alloc_persistent_typed(ScratchArena& scratch, size_t count,
                                                ScopedPersistentScratch& out_handle) {
    const size_t bytes =
        static_cast<size_t>(round_up_u64(std::max<size_t>(1U, count) * sizeof(T), kScratchAlign));
    auto res = ScopedPersistentScratch::allocate(scratch, bytes, kScratchAlign);
    if (!res.ok()) {
        return Result<T*>::failure(std::move(res.error));
    }
    out_handle = std::move(*res.value);
    return Result<T*>::success(reinterpret_cast<T*>(out_handle.va()));
}

[[nodiscard]] size_t compute_moe_min_pages(bool is_hybrid_elastic, size_t target_pages) noexcept {
    if (!is_hybrid_elastic) {
        return target_pages;
    }
    return (target_pages > kEncoderRetractableTailPages)
               ? (target_pages - kEncoderRetractableTailPages)
               : 0U;
}

// Slice-aware H2D copy for PinnedWarpLoader arenas registered in 32 MiB cudaHostRegister chunks
// (CUDA forbids a single cudaMemcpyAsync from spanning two separate cudaHostRegister ranges).
[[nodiscard]] warp_status_t pinned_copy_expert_h2d_async(MoeTransferContext* raw_ctx,
                                                         VmmDevicePtr dst_va,
                                                         const std::byte* src_host, size_t bytes,
                                                         VmmStreamHandle stream) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    const auto* arena = reinterpret_cast<const PinnedWarpArena*>(raw_ctx);
    if (arena == nullptr || dst_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto ranges = arena->registered_ranges();
    if (ranges.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto it_next =
        std::ranges::upper_bound(ranges, src_host, std::less<>{},
                                 [](const std::span<std::byte> r) noexcept { return r.data(); });
    if (it_next == ranges.begin()) {
        return WARP_ERR_INVALID_ARG;
    }

    auto it = std::prev(it_next);
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto* dst = reinterpret_cast<std::byte*>(static_cast<uintptr_t>(dst_va));
    const std::byte* cur_src = src_host;
    size_t remaining = bytes;
    const auto cu_stream = reinterpret_cast<cudaStream_t>(stream);

    while (remaining > 0U) {
        if (it == ranges.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        const std::byte* const slice_begin = it->data();
        const std::byte* const slice_end = slice_begin + it->size();
        if (cur_src < slice_begin || cur_src >= slice_end) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t avail = static_cast<size_t>(slice_end - cur_src);
        const size_t chunk = std::min(remaining, avail);
        if (const cudaError_t err =
                cudaMemcpyAsync(dst, cur_src, chunk, cudaMemcpyHostToDevice, cu_stream);
            err != cudaSuccess) {
            if (err == cudaErrorMemoryAllocation) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
        }
        dst += chunk;
        cur_src += chunk;
        remaining -= chunk;
        ++it;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t direct_load_expert_to_vram(MoeTransferContext* raw_ctx, uint32_t layer,
                                                       uint32_t expert, VmmDevicePtr dst_va,
                                                       size_t bytes,
                                                       VmmStreamHandle /*stream*/) noexcept {
    auto* ctx = reinterpret_cast<DirectExpertsLoaderCtx*>(raw_ctx);
    if (ctx == nullptr || ctx->warp_file == nullptr || dst_va == 0ULL ||
        bytes != ctx->blob_stride_bytes || expert >= ctx->num_experts) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t flat = (static_cast<uint64_t>(layer) * ctx->num_experts) + expert;
    const uint64_t file_off = ctx->experts_section_offset + (flat * ctx->blob_stride_bytes);
    auto sr = ctx->streamer.stream_range_into(
        *ctx->warp_file, file_off, bytes, bytes,
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va)), bytes);
    return sr.ok() ? WARP_OK : WARP_ERR_IO;
}

[[nodiscard]] size_t resolve_target_moe_pages(const Gemma4_26bOptions& options,
                                              const PhysicalPageReservoir& reservoir,
                                              size_t full_moe_pages, size_t swa_max_pages,
                                              size_t global_max_pages,
                                              const SectionEntry* drafter_sec) noexcept {
    if (options.scheduler.moe_max_pages > 0U) {
        return std::min(options.scheduler.moe_max_pages, full_moe_pages);
    }
    if (options.scheduler.moe_vram_budget_bytes > 0ULL) {
        return std::min<size_t>(
            static_cast<size_t>(options.scheduler.moe_vram_budget_bytes / kVmmPageBytes),
            full_moe_pages);
    }
    const uint64_t max_res = reservoir.max_pages();
    const size_t in_use = reservoir.in_use_pages();
    const size_t avail_pages =
        (max_res > static_cast<uint64_t>(in_use)) ? static_cast<size_t>(max_res - in_use) : 0U;

    const bool reserve_drafter =
        drafter_sec != nullptr && (options.scheduler.speculative == WARP_SPECULATIVE_ENABLED ||
                                   options.scheduler.speculative == WARP_SPECULATIVE_AUTO);
    const size_t drafter_pages =
        reserve_drafter
            ? static_cast<size_t>(round_up_u64(drafter_sec->size, kVmmPageBytes) / kVmmPageBytes)
            : 0U;
    const size_t kv_reserve = std::max(kAutoMinKvReservePages, swa_max_pages + global_max_pages);
    const size_t reserved_total = drafter_pages + kv_reserve;
    if (avail_pages <= reserved_total) {
        const size_t min_kv =
            std::min(avail_pages, swa_max_pages + global_max_pages + drafter_pages);
        return std::min(full_moe_pages, avail_pages - min_kv);
    }
    return std::min(full_moe_pages, avail_pages - reserved_total);
}

} // namespace

Result<Gemma4_26bConfig> parse_gemma4_26b_config(std::string_view meta_json_text,
                                                 const WarpVocabTable& vocab) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<Gemma4_26bConfig>::failure("failed to parse .warp meta JSON object");
    }

    if (const auto arch_it = meta.find("arch"); arch_it == meta.end() || !arch_it->is_string() ||
                                                arch_it->get<std::string_view>() != "gemma4") {
        return Result<Gemma4_26bConfig>::failure(
            "expected .warp arch 'gemma4' for Gemma 4 26B MoE runner");
    }

    const auto hf_it = meta.find("hf_config");
    if (hf_it == meta.end() || !hf_it->is_object()) {
        return Result<Gemma4_26bConfig>::failure(".warp meta missing hf_config object");
    }
    const nlohmann::json& hf_cfg = *hf_it;
    const nlohmann::json& text_cfg =
        (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
            ? hf_cfg["text_config"]
            : hf_cfg;

    Gemma4_26bConfig out{};
    if (const auto id_it = meta.find("model_id"); id_it != meta.end() && id_it->is_string()) {
        out.model_id = id_it->get<std::string>();
    } else {
        out.model_id = "gemma4:26b-a4b-it-qat";
    }

    if (auto geom_res = parse_geometry_and_norms(hf_cfg, text_cfg, out); !geom_res.ok()) {
        return Result<Gemma4_26bConfig>::failure(std::move(geom_res.error));
    }
    if (auto val_res = validate_expected_geometry(out); !val_res.ok()) {
        return Result<Gemma4_26bConfig>::failure(std::move(val_res.error));
    }
    if (auto lt_res = parse_layer_types(text_cfg, out); !lt_res.ok()) {
        return Result<Gemma4_26bConfig>::failure(std::move(lt_res.error));
    }
    if (auto rope_res = parse_rope_section(text_cfg, out.rope); !rope_res.ok()) {
        return Result<Gemma4_26bConfig>::failure(std::move(rope_res.error));
    }

    const nlohmann::json empty_obj = nlohmann::json::object();
    const nlohmann::json& gen_cfg =
        (meta.contains("generation_config") && meta["generation_config"].is_object())
            ? meta["generation_config"]
            : empty_obj;
    auto dialect_res = build_gemma4_dialect(text_cfg, gen_cfg, vocab);
    if (!dialect_res.ok()) {
        return Result<Gemma4_26bConfig>::failure(std::move(dialect_res.error));
    }
    out.dialect = std::move(*dialect_res.value);

    return Result<Gemma4_26bConfig>::success(std::move(out));
}

Gemma4_26bWeights::~Gemma4_26bWeights() noexcept {
    // Destroy MoeArena first (cancels in-flight promotions via quiescer & transfer_ops)
    // before unregistering/destroying copy_stream_ and releasing pinned/direct backing.
    moe_arena_.reset();
    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
        if (copy_stream_registered_ && runtime_ != nullptr) {
            (void)runtime_->quiescer().unregister_stream(
                reinterpret_cast<VmmStreamHandle>(copy_stream_));
            copy_stream_registered_ = false;
        }
        (void)cudaStreamDestroy(copy_stream_);
        copy_stream_ = nullptr;
    }
}

Result<std::unique_ptr<Gemma4_26bWeights>>
Gemma4_26bWeights::load(const Gemma4_26bOptions& options) {
    if (options.runtime == nullptr) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "Gemma4_26bOptions::runtime must not be null");
    }
    if (options.warp_path.empty()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "Gemma4_26bOptions::warp_path must not be empty");
    }
    if (options.scheduler.max_context_tokens <= 0 || options.scheduler.max_chunk_tokens <= 0 ||
        options.scheduler.max_batch <= 0) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "Gemma4_26bOptions::scheduler has invalid dimensions");
    }

    auto file_res = WarpFile::open(options.warp_path);
    if (!file_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
            "failed to open .warp file '{}': {}", options.warp_path.string(), file_res.error));
    }

    auto out = std::make_unique<Gemma4_26bWeights>(PrivateTag{});
    out->runtime_ = options.runtime;
    out->warp_file_ = std::move(*file_res.value);
    const WarpFile& warp_file = out->warp_file_;

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to load .warp tokenizer: {}", vocab_res.error));
    }
    auto cfg_res = parse_gemma4_26b_config(*meta_res.value, *vocab_res.value);
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(cfg_res.error));
    }
    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }
    auto layout_text_res = warp_file.read_section_text(kSectionExpertsLayout);
    if (!layout_text_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to read experts.layout: {}", layout_text_res.error));
    }
    auto moe_layout_res = parse_moe_layout_json(*layout_text_res.value);
    if (!moe_layout_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to parse experts.layout: {}", moe_layout_res.error));
    }

    out->vocab_ = std::move(*vocab_res.value);
    out->config_ = std::move(*cfg_res.value);
    out->moe_blob_layout_ = std::move(*moe_layout_res.value);

    const Gemma4_26bConfig& cfg = out->config_;
    const MoeExpertBlobLayout& mlay = out->moe_blob_layout_;
    if (options.scheduler.max_context_tokens > cfg.dims.max_position_embeddings) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("max_context_tokens ({}) exceeds model max_position_embeddings ({})",
                        options.scheduler.max_context_tokens, cfg.dims.max_position_embeddings));
    }
    if (mlay.codec != WarpCodec::INT4_SYM_G32 || mlay.activation != MoeActivation::GeGlu ||
        mlay.router_policy != MoeRouterPolicy::PreNormScaledSoftmax ||
        mlay.num_layers != static_cast<uint32_t>(cfg.dims.num_hidden_layers) ||
        mlay.num_experts != static_cast<uint32_t>(cfg.dims.num_experts) ||
        mlay.top_k != static_cast<uint32_t>(cfg.dims.top_k_experts) ||
        mlay.hidden_size != static_cast<uint32_t>(cfg.dims.hidden_size) ||
        mlay.intermediate_size != static_cast<uint32_t>(cfg.dims.moe_intermediate_size) ||
        mlay.blob_stride_bytes == 0ULL || (mlay.blob_stride_bytes % kWarpAlign4K) != 0ULL) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "experts.layout geometry/codec mismatch against Gemma 4 26B MoE specification");
    }

    const SectionEntry* dense_sec = warp_file.find_section("dense");
    const SectionEntry* emb_sec = warp_file.find_section("embeddings");
    const SectionEntry* exp_sec = warp_file.find_section(kSectionExperts);
    if (dense_sec == nullptr || emb_sec == nullptr || exp_sec == nullptr) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            ".warp file missing required 'dense', 'embeddings', or 'experts' section");
    }
    if (exp_sec->size < mlay.total_experts_bytes) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "'experts' section smaller than experts.layout total_experts_bytes");
    }

    // Load embedded experts.prof (or fall back to uniform when absent).
    if (warp_file.find_section(kSectionExpertsProf) != nullptr) {
        auto prof_bytes_res = warp_file.read_section_bytes(kSectionExpertsProf);
        if (!prof_bytes_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to read experts.prof: {}", prof_bytes_res.error));
        }
        auto prof_res = parse_moe_prof(*prof_bytes_res.value, mlay.num_layers, mlay.num_experts);
        if (!prof_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to parse experts.prof: {}", prof_res.error));
        }
        out->seed_frequencies_ = std::move(prof_res.value->frequencies);
    }

    core::PipelineARuntime& rt = *options.runtime;
    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    out->int4_cal_ = kernels::calibrate_int4_gemm_from_roofline(
        sm_count, rt.prober_result().bf16_tflops, rt.prober_result().int8_tops);
    out->moe_cal_ = kernels::calibrate_moe_dispatch_from_roofline(
        sm_count, rt.prober_result().bf16_tflops, rt.prober_result().int8_tops);
    out->moe_geom_ = kernels::MoeLayerGeometry{
        .hidden_size = cfg.dims.hidden_size,
        .intermediate_size = cfg.dims.moe_intermediate_size,
        .num_experts = cfg.dims.num_experts,
        .top_k = cfg.dims.top_k_experts,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = mlay.norm_topk_prob,
        .router_rms_eps = cfg.norm.rms_norm_eps,
    };

    // Configure SWA and Global attention layouts (25L SWA HD=256 + 5L Global HD=512 Split-D k_eq_v).
    out->swa_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = cfg.dims.num_attention_heads,
        .n_kv = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .window_size = cfg.sliding_window,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };
    out->global_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = cfg.dims.num_attention_heads,
        .n_kv = cfg.num_global_key_value_heads,
        .head_dim = cfg.global_head_dim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = attn::kDefaultGlobalSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };

    attn::KvBlockGeometry swa_geom{};
    attn::KvBlockGeometry global_geom{};
    if (attn::compute_kv_block_geometry(out->swa_attn_cfg_, swa_geom) != WARP_OK ||
        attn::compute_kv_block_geometry(out->global_attn_cfg_, global_geom) != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "failed to compute Gemma 4 26B KV block geometry");
    }
    const int align_tok = std::lcm(swa_geom.block_tokens, global_geom.block_tokens);
    const int min_ring =
        (cfg.sliding_window - 1) + options.scheduler.max_chunk_tokens + (swa_geom.block_tokens - 1);
    out->swa_attn_cfg_.ring_capacity_tokens = ((min_ring + align_tok - 1) / align_tok) * align_tok;

    const WarpTensorIndex& tensor_idx = *idx_res.value;
    const WarpTensorDesc* lm_head_desc = tensor_idx.find("model.language_model.lm_head.weight");
    out->uses_mxfp8_lm_head_ = !options.force_tied_bf16_lm_head && lm_head_desc != nullptr &&
                               lm_head_desc->codec == WarpCodec::MXFP8;

    // Stream dense section into VMM VirtualArena (trimming unused trailing MXFP8 lm_head if tied).
    uint64_t dense_load_bytes = dense_sec->size;
    if (!out->uses_mxfp8_lm_head_ && lm_head_desc != nullptr && lm_head_desc->section == "dense" &&
        lm_head_desc->data_offset > 0ULL && lm_head_desc->data_offset <= dense_sec->size) {
        bool all_other_before_lm_head = true;
        for (const auto& t : tensor_idx.tensors) {
            if (t.section != "dense" || t.name == lm_head_desc->name) {
                continue;
            }
            uint64_t end_data = 0ULL;
            uint64_t end_scales = 0ULL;
            if (!checked_add_u64(t.data_offset, t.data_size, end_data) ||
                !checked_add_u64(t.scales_offset, t.scales_size, end_scales) ||
                end_data > lm_head_desc->data_offset || end_scales > lm_head_desc->data_offset) {
                all_other_before_lm_head = false;
                break;
            }
        }
        if (all_other_before_lm_head) {
            dense_load_bytes = lm_head_desc->data_offset;
        }
    }

    const uint64_t dense_va_bytes = round_up_u64(dense_load_bytes, kVmmPageBytes);
    auto dense_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                VirtualArenaConfig{.virtual_bytes = dense_va_bytes,
                                                                   .trailing_guard_pages = 1U,
                                                                   .internal_guard_pages = {}});
    if (!dense_arena_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to reserve dense VirtualArena: {}", dense_arena_res.error));
    }
    out->dense_arena_ = std::move(*dense_arena_res.value);
    if (const warp_status_t st = out->dense_arena_.map_range(0U, out->dense_arena_.usable_pages());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
            "failed to map dense VirtualArena pages (status={})", static_cast<int>(st)));
    }
    const uint64_t dense_aligned_read =
        std::min(dense_sec->stored_size, round_up_u64(dense_load_bytes, kWarpAlign4K));
    if (auto sr = WarpVramStreamer::stream_range(
            warp_file, dense_sec->offset, dense_load_bytes, dense_aligned_read,
            reinterpret_cast<void*>(out->dense_arena_.base_va()), out->dense_arena_.usable_bytes());
        !sr.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to stream dense section to VRAM: {}", sr.error));
    }

    // Load embeddings into PortableMapped Pinned Host RAM (MXFP8 lm_head) or VRAM (tied BF16).
    const std::byte* emb_base = nullptr;
    if (out->uses_mxfp8_lm_head_) {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::PortableMapped;
        auto pin_res = PinnedWarpLoader::load_section(warp_file, "embeddings", pin_opts);
        if (!pin_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
                "failed to load embeddings into PortableMapped pinned RAM: {}", pin_res.error));
        }
        out->embed_pinned_arena_ = std::move(*pin_res.value);
        emb_base = static_cast<const std::byte*>(out->embed_pinned_arena_.device_ptr());
    } else {
        const uint64_t emb_va_bytes = round_up_u64(emb_sec->size, kVmmPageBytes);
        auto emb_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                  VirtualArenaConfig{.virtual_bytes = emb_va_bytes,
                                                                     .trailing_guard_pages = 1U,
                                                                     .internal_guard_pages = {}});
        if (!emb_arena_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to reserve embeddings VirtualArena: {}", emb_arena_res.error));
        }
        out->embed_vram_arena_ = std::move(*emb_arena_res.value);
        if (const warp_status_t st =
                out->embed_vram_arena_.map_range(0U, out->embed_vram_arena_.usable_pages());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
                "failed to map embeddings VirtualArena pages (status={})", static_cast<int>(st)));
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file, "embeddings", reinterpret_cast<void*>(out->embed_vram_arena_.base_va()),
                out->embed_vram_arena_.usable_bytes());
            !sr.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to stream embeddings section to VRAM: {}", sr.error));
        }
        emb_base = reinterpret_cast<const std::byte*>(out->embed_vram_arena_.base_va());
    }

    // Create demand-paged SWA & Global KV arenas (0 B physical at rest).
    const uint64_t kv_arena_va_bytes =
        std::max(kMinKvArenaVaCapacityBytes,
                 round_up_u64(rt.prober_result().vram_usable_bytes, kVmmPageBytes));
    const size_t kv_arena_max_pages = static_cast<size_t>(kv_arena_va_bytes / kVmmPageBytes);
    const uint64_t swa_req_bytes = attn::estimate_model_kv_bytes(
        cfg.num_swa_layers, out->swa_attn_cfg_, 0, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, options.scheduler.max_batch);
    const uint64_t global_req_bytes = attn::estimate_model_kv_bytes(
        0, out->swa_attn_cfg_, cfg.num_global_layers, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, options.scheduler.max_batch);
    const size_t swa_max_pages = compute_bounded_kv_max_pages(
        swa_req_bytes, options.scheduler.max_chunk_tokens, swa_geom.block_tokens,
        cfg.num_swa_layers, options.scheduler.enable_prefix_cache, kv_arena_max_pages);
    const size_t global_max_pages = compute_bounded_kv_max_pages(
        global_req_bytes, options.scheduler.max_chunk_tokens, global_geom.block_tokens,
        cfg.num_global_layers, options.scheduler.enable_prefix_cache, kv_arena_max_pages);

    auto swa_kv_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                      KvArenaConfig{.va_capacity_bytes = kv_arena_va_bytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB,
                                                    .max_pages = swa_max_pages});
    if (!swa_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to create SWA KvArena: {}", swa_kv_res.error));
    }
    out->swa_kv_arena_ = std::move(*swa_kv_res.value);

    auto global_kv_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                         KvArenaConfig{.va_capacity_bytes = kv_arena_va_bytes,
                                                       .sub_block_bytes = kKvSubBlock64KiB,
                                                       .max_pages = global_max_pages});
    if (!global_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to create Global KvArena: {}", global_kv_res.error));
    }
    out->global_kv_arena_ = std::move(*global_kv_res.value);

    // Resolve all dense and embedding tensor pointers verbatim from tensors.index.
    const auto* dense_base = reinterpret_cast<const std::byte*>(out->dense_arena_.base_va());
    const uint64_t dense_bytes = dense_load_bytes;
    const uint64_t emb_bytes = emb_sec->size;
    const auto vocab_u64 = static_cast<uint64_t>(cfg.dims.vocab_size);
    const auto hidden_u64 = static_cast<uint64_t>(cfg.dims.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(cfg.dims.intermediate_size);
    const auto experts_u64 = static_cast<uint64_t>(cfg.dims.num_experts);

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, hidden_u64};
    auto emb_res = resolve_bf16_tensor(tensor_idx, "model.language_model.embed_tokens.weight",
                                       "embeddings", emb_base, emb_bytes, emb_shape);
    if (!emb_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(emb_res.error));
    }
    out->embed_table_ = static_cast<const __nv_bfloat16*>(*emb_res.value);

    const std::array<uint64_t, 1U> hidden_shape{hidden_u64};
    auto fnorm_res = resolve_bf16_tensor(tensor_idx, "model.language_model.norm.weight", "dense",
                                         dense_base, dense_bytes, hidden_shape);
    if (!fnorm_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(fnorm_res.error));
    }
    out->final_norm_w_ = *fnorm_res.value;
    out->final_norm_dtype_ = kernels::WarpElemDType::BF16;

    uint64_t active_weight_bytes = 0ULL;
    if (out->uses_mxfp8_lm_head_) {
        if (lm_head_desc->section != "dense" || lm_head_desc->shape.size() != 2U ||
            lm_head_desc->shape[0] != vocab_u64 || lm_head_desc->shape[1] != hidden_u64) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                "lm_head.weight MXFP8 descriptor shape/section mismatch");
        }
        uint64_t c_end = 0ULL;
        uint64_t s_end = 0ULL;
        if (!checked_add_u64(lm_head_desc->data_offset, lm_head_desc->data_size, c_end) ||
            c_end > dense_bytes ||
            !checked_add_u64(lm_head_desc->scales_offset, lm_head_desc->scales_size, s_end) ||
            s_end > dense_bytes) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                "lm_head.weight MXFP8 payload exceeds dense section");
        }
        out->lm_head_mxfp8_ = Mxfp8WeightView{
            .codes = dense_base + lm_head_desc->data_offset,
            .scales = dense_base + lm_head_desc->scales_offset,
            .n = vocab_u64,
            .k = hidden_u64,
        };
        active_weight_bytes += lm_head_desc->data_size + lm_head_desc->scales_size;
    } else {
        out->lm_head_bf16_ = reinterpret_cast<const std::byte*>(out->embed_table_);
        active_weight_bytes += vocab_u64 * hidden_u64 * sizeof(uint16_t);
    }

    const std::array<uint64_t, 1U> scalar_shape{1ULL};
    const std::array<uint64_t, 2U> router_proj_shape{experts_u64, hidden_u64};
    const std::array<uint64_t, 1U> per_expert_shape{experts_u64};
    out->layers_.resize(static_cast<size_t>(cfg.dims.num_hidden_layers));
    for (int l = 0; l < cfg.dims.num_hidden_layers; ++l) {
        const bool is_global = cfg.layers.is_global[static_cast<size_t>(l)];
        const int hd = is_global ? cfg.global_head_dim : cfg.head_dim;
        const int n_kv = is_global ? cfg.num_global_key_value_heads : cfg.num_key_value_heads;
        const int64_t q_dim =
            static_cast<int64_t>(cfg.dims.num_attention_heads) * static_cast<int64_t>(hd);
        const int64_t qkv_n = q_dim + (static_cast<int64_t>(is_global ? 1 : 2) *
                                       static_cast<int64_t>(n_kv) * static_cast<int64_t>(hd));
        const std::string pfx = std::format("model.language_model.layers.{}.", l);

        Gemma4_26bLayerWeights& lw = out->layers_[static_cast<size_t>(l)];
        lw.is_global = is_global;
        lw.group_idx = cfg.layers.group_index[static_cast<size_t>(l)];

        auto in_norm = resolve_bf16_tensor(tensor_idx, pfx + "input_layernorm.weight", "dense",
                                           dense_base, dense_bytes, hidden_shape);
        if (!in_norm.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(in_norm.error));
        }
        lw.input_layernorm_w = *in_norm.value;
        lw.input_layernorm_dtype = kernels::WarpElemDType::BF16;

        const std::string qkv_name =
            pfx + (is_global ? "self_attn.qk_proj.weight" : "self_attn.qkv_proj.weight");
        auto qkv = resolve_int4_tensor(tensor_idx, qkv_name, dense_base, dense_bytes, qkv_n,
                                       cfg.dims.hidden_size, active_weight_bytes);
        if (!qkv.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(qkv.error));
        }
        lw.qkv_or_qk_proj = *qkv.value;

        const std::array<uint64_t, 1U> hd_shape{static_cast<uint64_t>(hd)};
        auto qn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.q_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        auto kn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.k_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        if (!qn.ok() || !kn.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                !qn.ok() ? std::move(qn.error) : std::move(kn.error));
        }
        lw.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
        lw.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);

        auto o_proj =
            resolve_int4_tensor(tensor_idx, pfx + "self_attn.o_proj.weight", dense_base,
                                dense_bytes, cfg.dims.hidden_size, q_dim, active_weight_bytes);
        if (!o_proj.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(o_proj.error));
        }
        lw.o_proj = *o_proj.value;

        auto post_attn = resolve_bf16_tensor(tensor_idx, pfx + "post_attention_layernorm.weight",
                                             "dense", dense_base, dense_bytes, hidden_shape);
        auto pre_ffw = resolve_bf16_tensor(tensor_idx, pfx + "pre_feedforward_layernorm.weight",
                                           "dense", dense_base, dense_bytes, hidden_shape);
        auto post_ffw_1 =
            resolve_bf16_tensor(tensor_idx, pfx + "post_feedforward_layernorm_1.weight", "dense",
                                dense_base, dense_bytes, hidden_shape);
        auto pre_ffw_2 = resolve_bf16_tensor(tensor_idx, pfx + "pre_feedforward_layernorm_2.weight",
                                             "dense", dense_base, dense_bytes, hidden_shape);
        auto post_ffw_2 =
            resolve_bf16_tensor(tensor_idx, pfx + "post_feedforward_layernorm_2.weight", "dense",
                                dense_base, dense_bytes, hidden_shape);
        auto post_ffw = resolve_bf16_tensor(tensor_idx, pfx + "post_feedforward_layernorm.weight",
                                            "dense", dense_base, dense_bytes, hidden_shape);
        auto lscalar = resolve_bf16_tensor(tensor_idx, pfx + "layer_scalar", "dense", dense_base,
                                           dense_bytes, scalar_shape);
        if (!post_attn.ok() || !pre_ffw.ok() || !post_ffw_1.ok() || !pre_ffw_2.ok() ||
            !post_ffw_2.ok() || !post_ffw.ok() || !lscalar.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("layer {} missing required norm or layer_scalar weight", l));
        }
        lw.post_attn_norm_w = *post_attn.value;
        lw.post_attn_norm_dtype = kernels::WarpElemDType::BF16;
        lw.pre_ffw_norm_w = *pre_ffw.value;
        lw.pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.post_ffw_1_norm_w = *post_ffw_1.value;
        lw.post_ffw_1_norm_dtype = kernels::WarpElemDType::BF16;
        lw.pre_ffw_2_norm_w = *pre_ffw_2.value;
        lw.pre_ffw_2_norm_dtype = kernels::WarpElemDType::BF16;
        lw.post_ffw_2_norm_w = *post_ffw_2.value;
        lw.post_ffw_2_norm_dtype = kernels::WarpElemDType::BF16;
        lw.post_ffw_norm_w = *post_ffw.value;
        lw.post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.layer_scalar = *lscalar.value;
        lw.layer_scalar_dtype = kernels::WarpElemDType::BF16;

        auto gate_up = resolve_int4_tensor(tensor_idx, pfx + "mlp.gate_up_proj.weight", dense_base,
                                           dense_bytes, static_cast<int64_t>(ffn_u64 * 2ULL),
                                           cfg.dims.hidden_size, active_weight_bytes);
        auto down = resolve_int4_tensor(tensor_idx, pfx + "mlp.down_proj.weight", dense_base,
                                        dense_bytes, cfg.dims.hidden_size,
                                        static_cast<int64_t>(ffn_u64), active_weight_bytes);
        if (!gate_up.ok() || !down.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("layer {} missing dense MLP INT4 weight", l));
        }
        lw.gate_up_proj = *gate_up.value;
        lw.down_proj = *down.value;

        auto r_proj = resolve_bf16_tensor(tensor_idx, pfx + "router.proj.weight", "dense",
                                          dense_base, dense_bytes, router_proj_shape);
        auto r_scale = resolve_bf16_or_f32_tensor(tensor_idx, pfx + "router.scale", "dense",
                                                  dense_base, dense_bytes, hidden_shape);
        auto r_per_exp =
            resolve_bf16_or_f32_tensor(tensor_idx, pfx + "router.per_expert_scale", "dense",
                                       dense_base, dense_bytes, per_expert_shape);
        if (!r_proj.ok() || !r_scale.ok() || !r_per_exp.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("layer {} missing required router tensor", l));
        }
        lw.router_proj_bf16 = static_cast<const __nv_bfloat16*>(*r_proj.value);
        lw.router_scale = r_scale.value->ptr;
        lw.router_scale_elem_dtype = r_scale.value->elem_dtype;
        lw.router_scale_moe_dtype = r_scale.value->moe_dtype;
        lw.router_per_expert_scale = r_per_exp.value->ptr;
        lw.router_per_expert_scale_dtype = r_per_exp.value->moe_dtype;

        active_weight_bytes += experts_u64 * hidden_u64 * sizeof(uint16_t);
        active_weight_bytes += static_cast<uint64_t>(cfg.dims.top_k_experts) * mlay.payload_bytes;
    }

    // Build and upload SWA & Global RoPE tables into VA_Scratch's non-aliased persistent slice.
    const int swa_rot_pairs = static_cast<int>(
        std::llround(static_cast<double>(cfg.head_dim / 2) * cfg.rope.sliding_partial_factor));
    const int global_rot_pairs = static_cast<int>(
        std::llround(static_cast<double>(cfg.global_head_dim / 2) * cfg.rope.full_partial_factor));

    auto swa_rope = build_and_upload_rope_table(
        rt.scratch_arena(), cfg.head_dim, swa_rot_pairs, cfg.rope.sliding_theta,
        options.scheduler.max_context_tokens, rt.compute_stream());
    if (!swa_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(swa_rope.error));
    }
    out->swa_rope_tab_ = swa_rope.value->tab;
    out->swa_rope_lo_scratch_ = std::move(swa_rope.value->lo);
    out->swa_rope_hi_scratch_ = std::move(swa_rope.value->hi);

    auto global_rope = build_and_upload_rope_table(
        rt.scratch_arena(), cfg.global_head_dim, global_rot_pairs, cfg.rope.full_theta,
        options.scheduler.max_context_tokens, rt.compute_stream());
    if (!global_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::move(global_rope.error));
    }
    out->global_rope_tab_ = global_rope.value->tab;
    out->global_rope_lo_scratch_ = std::move(global_rope.value->lo);
    out->global_rope_hi_scratch_ = std::move(global_rope.value->hi);

    // Allocate persistent MoE metadata strictly in ScopedPersistentScratch (never transient).
    const size_t total_experts =
        static_cast<size_t>(cfg.dims.num_hidden_layers) * static_cast<size_t>(cfg.dims.num_experts);
    auto slot_res = alloc_persistent_typed<int32_t>(rt.scratch_arena(), total_experts,
                                                    out->d_expert_slot_scratch_);
    auto counts_res = alloc_persistent_typed<uint32_t>(rt.scratch_arena(), total_experts,
                                                       out->d_online_counts_scratch_);
    auto sptrs_res = alloc_persistent_typed<const void*>(
        rt.scratch_arena(), 2U * static_cast<size_t>(cfg.dims.num_experts),
        out->d_stream_ptrs_scratch_);
    auto tbank_res = alloc_persistent_typed<kernels::MoeInt4SlotTmaDescs>(
        rt.scratch_arena(), 2U * static_cast<size_t>(cfg.dims.num_experts),
        out->d_tma_bank_scratch_);
    auto tslots_res = alloc_persistent_typed<kernels::MoeInt4SlotTmaDescs>(
        rt.scratch_arena(), total_experts, out->d_tma_slots_scratch_);
    if (!slot_res.ok() || !counts_res.ok() || !sptrs_res.ok() || !tbank_res.ok() ||
        !tslots_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "VA_Scratch persistent slice exhausted allocating MoE metadata tables");
    }
    out->d_expert_slot_ = *slot_res.value;
    out->d_online_counts_ = *counts_res.value;
    out->d_stream_ptrs_ = *sptrs_res.value;
    out->d_tma_bank_ = *tbank_res.value;
    out->d_tma_slots_ = *tslots_res.value;

    if (cudaMemsetAsync(out->d_online_counts_, 0, total_experts * sizeof(uint32_t),
                        rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "failed to zero persistent d_online_counts");
    }

    // Create dedicated non-blocking MoE copy stream and register it with StreamQuiescer.
    if (cudaStreamCreateWithFlags(&out->copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "failed to create MoE copy stream");
    }
    if (const warp_status_t st =
            rt.quiescer().register_stream(reinterpret_cast<VmmStreamHandle>(out->copy_stream_));
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to register MoE copy stream with StreamQuiescer (status={})",
                        static_cast<int>(st)));
    }
    out->copy_stream_registered_ = true;

    // Resolve HYBRID_ELASTIC vs FULL_RESIDENT and VA_MoE initial page budget.
    out->full_moe_pages_ =
        static_cast<size_t>(round_up_u64(mlay.total_experts_bytes, kVmmPageBytes) / kVmmPageBytes);
    const size_t target_moe_pages =
        resolve_target_moe_pages(options, rt.reservoir(), out->full_moe_pages_, swa_max_pages,
                                 global_max_pages, warp_file.find_section(kSectionDrafterMtp));
    out->is_hybrid_elastic_ =
        options.scheduler.is_hybrid_elastic || (target_moe_pages < out->full_moe_pages_);
    out->active_moe_pages_ = target_moe_pages;

    MoeArenaConfig moe_cfg{};
    moe_cfg.num_layers = mlay.num_layers;
    moe_cfg.num_experts = mlay.num_experts;
    moe_cfg.blob_stride_bytes = mlay.blob_stride_bytes;
    moe_cfg.d_expert_slot_va =
        static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out->d_expert_slot_));
    moe_cfg.min_pages = compute_moe_min_pages(out->is_hybrid_elastic_, target_moe_pages);
    moe_cfg.max_pages = target_moe_pages;
    moe_cfg.default_compute_stream = reinterpret_cast<VmmStreamHandle>(rt.compute_stream());
    moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

    if (out->is_hybrid_elastic_) {
        // Phase 14 Gate A winner: read-first O_DIRECT + cudaHostRegister(Portable) host pool.
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        PinnedLoadOptions exp_pin_opts{};
        exp_pin_opts.register_mode = HostRegisterMode::Portable;
        auto exp_pin_res = PinnedWarpLoader::load_section(warp_file, kSectionExperts, exp_pin_opts);
        if (!exp_pin_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to load 'experts' section into CudaPinned host RAM: {}",
                            exp_pin_res.error));
        }
        out->experts_pinned_arena_ = std::move(*exp_pin_res.value);
        moe_cfg.host_experts_base = out->experts_pinned_arena_.data();
        moe_cfg.host_experts_bytes = out->experts_pinned_arena_.size();
        moe_cfg.transfer_ops.ctx =
            reinterpret_cast<MoeTransferContext*>(&out->experts_pinned_arena_);
        moe_cfg.transfer_ops.copy_h2d_async = &pinned_copy_expert_h2d_async;
    } else {
        // FULL_RESIDENT: 0 B host mirror; direct O_DIRECT streaming into VA_MoE.
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        warp_file.prepare_direct_io();
        auto streamer_res = WarpVramStreamer::create(
            VramStreamOptions{.num_threads = 2U, .slot_bytes = 4ULL * 1024ULL * 1024ULL});
        if (!streamer_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("failed to create O_DIRECT MoE streamer: {}", streamer_res.error));
        }
        out->direct_loader_ctx_ = std::make_unique<DirectExpertsLoaderCtx>(DirectExpertsLoaderCtx{
            .warp_file = &out->warp_file_,
            .experts_section_offset = exp_sec->offset,
            .num_experts = mlay.num_experts,
            .blob_stride_bytes = mlay.blob_stride_bytes,
            .streamer = std::move(*streamer_res.value),
        });
        moe_cfg.transfer_ops.ctx =
            reinterpret_cast<MoeTransferContext*>(out->direct_loader_ctx_.get());
        moe_cfg.transfer_ops.load_direct_to_vram = &direct_load_expert_to_vram;
    }

    auto moe_arena_res = MoeArena::create(rt.reservoir(), rt.quiescer(), moe_cfg);
    if (!moe_arena_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            std::format("failed to create VA_MoE MoeArena: {}", moe_arena_res.error));
    }
    out->moe_arena_ = std::move(*moe_arena_res.value);

    // Pre-encode fixed Wave-0 SWIZZLE_64B TMA descriptors for all VA_MoE slot VAs once.
    const kernels::MoeInt4ExpertWeights slot_tma_weights =
        kernels::make_moe_int4_expert_weights(mlay, out->va_moe_base(), out->d_expert_slot_);
    if (const warp_status_t st = kernels::moe_int4_encode_tma_table_slots(
            slot_tma_weights, static_cast<int32_t>(total_experts), cfg.dims.hidden_size,
            cfg.dims.moe_intermediate_size, out->d_tma_slots_, rt.compute_stream());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
            "failed to encode VA_MoE slot TMA table (status={})", static_cast<int>(st)));
    }

    if (const warp_status_t st = out->moe_arena_->seed_from_profile(
            out->seed_frequencies_, target_moe_pages,
            reinterpret_cast<VmmStreamHandle>(out->copy_stream_),
            reinterpret_cast<VmmStreamHandle>(rt.compute_stream()));
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
            "failed to seed VA_MoE from experts.prof (status={})", static_cast<int>(st)));
    }

    // Prepare lm_head and router (Decode + Prefill) GEMMs on shared Pipeline A cuBLASLt executor.
    out->lm_head_key_ = CublasLtAlgoKey{
        .precision = out->uses_mxfp8_lm_head_ ? CublasLtPrecision::MXFP8 : CublasLtPrecision::BF16,
        .n = vocab_u64,
        .k = hidden_u64,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtPrepareSpec lm_spec{
        .key = out->lm_head_key_,
        .weight_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.codes : out->lm_head_bf16_,
        .weight_scale_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.scales : nullptr,
    };
    if (const warp_status_t st = rt.cublaslt_executor().prepare_one(rt.cublaslt_pipeline(), lm_spec,
                                                                    rt.compute_stream());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(std::format(
            "CublasLtExecutor::prepare_one failed for lm_head (status={})", static_cast<int>(st)));
    }

    out->router_decode_key_ = kernels::make_moe_router_cublaslt_key(
        out->moe_geom_, CublasLtRegime::Decode, CublasLtOutputDtype::FP32);
    out->router_prefill_key_ = kernels::make_moe_router_cublaslt_key(
        out->moe_geom_, CublasLtRegime::Prefill, CublasLtOutputDtype::FP32);
    const std::byte* router_sample =
        reinterpret_cast<const std::byte*>(out->layers_[0].router_proj_bf16);
    for (const CublasLtAlgoKey& rk : {out->router_decode_key_, out->router_prefill_key_}) {
        const CublasLtPrepareSpec r_spec{
            .key = rk,
            .weight_sample = router_sample,
            .weight_scale_sample = nullptr,
        };
        if (const warp_status_t st = rt.cublaslt_executor().prepare_one(
                rt.cublaslt_pipeline(), r_spec, rt.compute_stream());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
                std::format("CublasLtExecutor::prepare_one failed for MoE router (status={})",
                            static_cast<int>(st)));
        }
    }

    if (cudaStreamSynchronize(out->copy_stream_) != cudaSuccess ||
        cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_26bWeights>>::failure(
            "failed to synchronize streams after Gemma 4 26B weight/MoE/cuBLASLt setup");
    }

    const uint64_t vram_weights_bytes =
        (out->dense_arena_.mapped_pages() + out->embed_vram_arena_.mapped_pages()) * kVmmPageBytes;
    const uint64_t swa_active_bytes = attn::estimate_model_kv_bytes(
        cfg.num_swa_layers, out->swa_attn_cfg_, 0, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, 1);

    out->max_context_tokens_ = options.scheduler.max_context_tokens;
    out->model_info_ = scheduler::EngineModelInfo{
        .model_id = cfg.model_id,
        .vocab_size = cfg.dims.vocab_size,
        .hidden_size = cfg.dims.hidden_size,
        .num_layers = cfg.dims.num_hidden_layers,
        .max_context_tokens = options.scheduler.max_context_tokens,
        .uses_mxfp8_lm_head = out->uses_mxfp8_lm_head_,
        .vram_weights_bytes = vram_weights_bytes,
        .active_weight_bytes_per_token = active_weight_bytes,
        .kv_bytes_per_token_per_seq = static_cast<uint64_t>(cfg.num_global_layers) *
                                      static_cast<uint64_t>(global_geom.bytes_per_token_total),
        .swa_active_kv_bytes_per_seq = swa_active_bytes,
    };

    return Result<std::unique_ptr<Gemma4_26bWeights>>::success(std::move(out));
}

std::vector<VirtualArena*> Gemma4_26bWeights::weight_arenas() {
    std::vector<VirtualArena*> out;
    if (dense_arena_.valid()) {
        out.push_back(&dense_arena_);
    }
    if (embed_vram_arena_.valid()) {
        out.push_back(&embed_vram_arena_);
    }
    return out;
}

uint64_t Gemma4_26bWeights::persistent_scratch_bytes() const noexcept {
    return static_cast<uint64_t>(swa_rope_lo_scratch_.size_bytes()) +
           static_cast<uint64_t>(swa_rope_hi_scratch_.size_bytes()) +
           static_cast<uint64_t>(global_rope_lo_scratch_.size_bytes()) +
           static_cast<uint64_t>(global_rope_hi_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_expert_slot_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_online_counts_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_stream_ptrs_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_tma_bank_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_tma_slots_scratch_.size_bytes());
}

warp_status_t Gemma4_26bWeights::reconfigure(int new_max_context_tokens, size_t new_swa_max_pages,
                                             size_t new_global_max_pages, int new_max_chunk_tokens,
                                             size_t new_moe_max_pages,
                                             uint64_t new_moe_vram_budget_bytes) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (new_max_context_tokens <= 0 ||
        new_max_context_tokens > config_.dims.max_position_embeddings || new_max_chunk_tokens < 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t old_swa_max = swa_kv_arena_.max_pages();
    const size_t old_global_max = global_kv_arena_.max_pages();

    if (const warp_status_t st = swa_kv_arena_.shrink_to_max_pages(new_swa_max_pages);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = global_kv_arena_.shrink_to_max_pages(new_global_max_pages);
        st != WARP_OK) {
        swa_kv_arena_.set_max_pages(old_swa_max);
        return st;
    }

    // Reconfigure VA_MoE page budget when explicitly requested.
    const size_t old_active_moe_pages = active_moe_pages_;
    const size_t old_moe_min = (moe_arena_ != nullptr) ? moe_arena_->stats().min_pages : 0U;
    const size_t old_moe_max = (moe_arena_ != nullptr) ? moe_arena_->stats().max_pages : 0U;
    const size_t old_moe_mapped = (moe_arena_ != nullptr) ? moe_arena_->stats().mapped_pages : 0U;
    bool moe_reconfigured = false;

    auto rollback_kv_and_moe = [&]() noexcept {
        swa_kv_arena_.set_max_pages(old_swa_max);
        global_kv_arena_.set_max_pages(old_global_max);
        if (moe_reconfigured && moe_arena_ != nullptr) {
            const auto comp_vmm = reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream());
            const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(copy_stream_);
            (void)moe_arena_->set_page_cap(old_moe_max);
            (void)moe_arena_->set_min_pages(old_moe_min);
            const size_t cur_mapped = moe_arena_->stats().mapped_pages;
            if (old_moe_mapped < cur_mapped) {
                (void)moe_arena_->retract_tail_pages(old_moe_mapped, comp_vmm);
            } else if (old_moe_mapped > cur_mapped) {
                (void)moe_arena_->seed_from_profile(seed_frequencies_, old_moe_mapped, copy_vmm,
                                                    comp_vmm);
            }
            active_moe_pages_ = old_active_moe_pages;
        }
    };

    if (moe_arena_ != nullptr && (new_moe_max_pages > 0U || new_moe_vram_budget_bytes > 0ULL)) {
        const size_t raw_target =
            (new_moe_max_pages > 0U)
                ? new_moe_max_pages
                : static_cast<size_t>(new_moe_vram_budget_bytes / kVmmPageBytes);
        const size_t target_pages = std::min(raw_target, full_moe_pages_);
        if (!is_hybrid_elastic_ && target_pages < full_moe_pages_) {
            rollback_kv_and_moe();
            return WARP_ERR_UNSUPPORTED;
        }
        const size_t target_min_pages = compute_moe_min_pages(is_hybrid_elastic_, target_pages);
        const auto comp_vmm = reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream());
        const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(copy_stream_);
        const size_t cur_mapped = moe_arena_->stats().mapped_pages;
        moe_reconfigured = true;

        if (target_pages < cur_mapped) {
            if (const warp_status_t st = moe_arena_->retract_tail_pages(target_pages, comp_vmm);
                st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
            if (const warp_status_t st = moe_arena_->set_page_cap(target_pages); st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
            if (const warp_status_t st = moe_arena_->set_min_pages(target_min_pages);
                st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
        } else if (target_pages > cur_mapped) {
            if (const warp_status_t st = moe_arena_->set_page_cap(target_pages); st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
            if (const warp_status_t st = moe_arena_->set_min_pages(target_min_pages);
                st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
            // Populate newly expanded pages when active; avoid mapping VRAM while parked.
            const bool is_parked = (cur_mapped == 0U && old_active_moe_pages > 0U);
            if (!is_parked) {
                if (const warp_status_t st = moe_arena_->seed_from_profile(
                        seed_frequencies_, target_pages, copy_vmm, comp_vmm);
                    st != WARP_OK) {
                    rollback_kv_and_moe();
                    return st;
                }
            }
        } else {
            if (const warp_status_t st = moe_arena_->set_page_cap(target_pages); st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
            if (const warp_status_t st = moe_arena_->set_min_pages(target_min_pages);
                st != WARP_OK) {
                rollback_kv_and_moe();
                return st;
            }
        }
        active_moe_pages_ = target_pages;
    }

    const bool ctx_changed = (new_max_context_tokens != max_context_tokens_);
    const bool rope_hi_missing =
        (!swa_rope_hi_scratch_.valid() || swa_rope_tab_.hi == nullptr ||
         !global_rope_hi_scratch_.valid() || global_rope_tab_.hi == nullptr);

    if (ctx_changed || rope_hi_missing) {
        const int swa_rot_pairs = swa_rope_tab_.rotary_pairs;
        const int global_rot_pairs = global_rope_tab_.rotary_pairs;
        const size_t new_swa_hi_count =
            kernels::rope_hi_floats(swa_rot_pairs, new_max_context_tokens);
        const size_t new_global_hi_count =
            kernels::rope_hi_floats(global_rot_pairs, new_max_context_tokens);
        const size_t old_swa_hi_count = kernels::rope_hi_floats(swa_rot_pairs, max_context_tokens_);
        const size_t old_global_hi_count =
            kernels::rope_hi_floats(global_rot_pairs, max_context_tokens_);

        const bool hi_size_unchanged = !rope_hi_missing && (new_swa_hi_count == old_swa_hi_count) &&
                                       (new_global_hi_count == old_global_hi_count);

        if (!hi_size_unchanged) {
            const uint64_t need_hi_bytes =
                round_up_u64(new_swa_hi_count * sizeof(float), kScratchAlign) +
                round_up_u64(new_global_hi_count * sizeof(float), kScratchAlign);

            ScratchArena& scratch = runtime_->scratch_arena();
            const uint64_t current_hi_bytes =
                static_cast<uint64_t>(swa_rope_hi_scratch_.size_bytes()) +
                static_cast<uint64_t>(global_rope_hi_scratch_.size_bytes());
            if (need_hi_bytes > scratch.persistent_free_bytes() + current_hi_bytes) {
                rollback_kv_and_moe();
                return WARP_REFUSED_CAPACITY;
            }

            const cudaStream_t stream = runtime_->compute_stream();
            auto try_upload_both_hi = [&](int64_t ctx_tokens, ScopedPersistentScratch& out_swa_hi,
                                          ScopedPersistentScratch& out_global_hi) -> warp_status_t {
                if (const warp_status_t st = build_and_upload_rope_hi(
                        scratch, config_.head_dim, swa_rot_pairs, config_.rope.sliding_theta,
                        ctx_tokens, stream, out_swa_hi);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = build_and_upload_rope_hi(
                        scratch, config_.global_head_dim, global_rot_pairs, config_.rope.full_theta,
                        ctx_tokens, stream, out_global_hi);
                    st != WARP_OK) {
                    out_swa_hi.reset();
                    return st;
                }
                return WARP_OK;
            };

            ScopedPersistentScratch new_swa_hi;
            ScopedPersistentScratch new_global_hi;
            warp_status_t up_st = WARP_REFUSED_CAPACITY;
            bool released_old = false;

            if (need_hi_bytes <= scratch.persistent_free_bytes()) {
                up_st = try_upload_both_hi(new_max_context_tokens, new_swa_hi, new_global_hi);
            }
            if (up_st == WARP_REFUSED_CAPACITY) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    rollback_kv_and_moe();
                    return WARP_ERR_CUDA;
                }
                swa_rope_hi_scratch_.reset();
                global_rope_hi_scratch_.reset();
                swa_rope_tab_.hi = nullptr;
                global_rope_tab_.hi = nullptr;
                released_old = true;
                up_st = try_upload_both_hi(new_max_context_tokens, new_swa_hi, new_global_hi);
            }
            if (up_st != WARP_OK) {
                if (released_old) {
                    ScopedPersistentScratch restored_swa;
                    ScopedPersistentScratch restored_global;
                    if (try_upload_both_hi(max_context_tokens_, restored_swa, restored_global) ==
                        WARP_OK) {
                        swa_rope_hi_scratch_ = std::move(restored_swa);
                        global_rope_hi_scratch_ = std::move(restored_global);
                        swa_rope_tab_.hi = reinterpret_cast<float*>(swa_rope_hi_scratch_.va());
                        global_rope_tab_.hi =
                            reinterpret_cast<float*>(global_rope_hi_scratch_.va());
                    }
                }
                rollback_kv_and_moe();
                return up_st;
            }

            swa_rope_hi_scratch_ = std::move(new_swa_hi);
            global_rope_hi_scratch_ = std::move(new_global_hi);
            swa_rope_tab_.hi = reinterpret_cast<float*>(swa_rope_hi_scratch_.va());
            global_rope_tab_.hi = reinterpret_cast<float*>(global_rope_hi_scratch_.va());
        }
        swa_rope_tab_.max_positions = new_max_context_tokens;
        global_rope_tab_.max_positions = new_max_context_tokens;
    }

    if (new_max_chunk_tokens > 0 && new_max_chunk_tokens != swa_attn_cfg_.max_chunk_tokens) {
        swa_attn_cfg_.max_chunk_tokens = new_max_chunk_tokens;
        global_attn_cfg_.max_chunk_tokens = new_max_chunk_tokens;
        attn::KvBlockGeometry swa_geom{};
        attn::KvBlockGeometry global_geom{};
        if (attn::compute_kv_block_geometry(swa_attn_cfg_, swa_geom) == WARP_OK &&
            attn::compute_kv_block_geometry(global_attn_cfg_, global_geom) == WARP_OK) {
            const int align_tok = std::lcm(swa_geom.block_tokens, global_geom.block_tokens);
            const int min_ring =
                (config_.sliding_window - 1) + new_max_chunk_tokens + (swa_geom.block_tokens - 1);
            swa_attn_cfg_.ring_capacity_tokens =
                ((min_ring + align_tok - 1) / align_tok) * align_tok;
        }
    }

    max_context_tokens_ = new_max_context_tokens;
    model_info_.max_context_tokens = new_max_context_tokens;
    model_info_.swa_active_kv_bytes_per_seq = attn::estimate_model_kv_bytes(
        config_.num_swa_layers, swa_attn_cfg_, 0, global_attn_cfg_, new_max_context_tokens, 1);
    return WARP_OK;
}

Gemma4_26bWeights::Gemma4_26bWeights(PrivateTag) noexcept {}

void Gemma4_26bWeights::on_weights_parked() noexcept {
    // Unmap VA_MoE onto PROT_READ Zero-Page without copying to HostMlocked (zero double-parking).
    if (moe_arena_ != nullptr && runtime_ != nullptr) {
        (void)moe_arena_->retract_tail_pages(
            0U, reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream()));
    }
}

warp_status_t Gemma4_26bWeights::on_weights_reactivated() noexcept {
    if (moe_arena_ == nullptr || runtime_ == nullptr) {
        return WARP_OK;
    }
    const size_t target_pages = std::min(active_moe_pages_, moe_arena_->stats().max_pages);
    if (moe_arena_->stats().mapped_pages >= target_pages) {
        return WARP_OK;
    }
    return moe_arena_->seed_from_profile(
        seed_frequencies_, target_pages, reinterpret_cast<VmmStreamHandle>(copy_stream_),
        reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream()));
}

} // namespace warp::models::gemma4_26b
