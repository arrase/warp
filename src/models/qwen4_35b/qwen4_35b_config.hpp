#pragma once

#include "warp.h"
#include "warp/gdn/gdn_types.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/qsa/qsa_types.hpp"
#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_types.hpp"
#include "warp/warp_vocab.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::qwen4_35b {

inline constexpr uint64_t kQwen4DefaultMediaEmbedVaBytes = 128ULL * kMiB;

struct Qwen4SpecialTokens {
    int32_t endoftext = 248044;
    int32_t im_start = 248045;
    int32_t im_end = 248046;
    int32_t vision_start = 248053;
    int32_t vision_end = 248054;
    int32_t image_pad = 248056;
    int32_t video_pad = 248057;
    int32_t tool_call_open = 248058;
    int32_t tool_call_close = 248059;
    int32_t think_open = 248068;
    int32_t think_close = 248069;
};

struct Qwen4VisionTokens {
    int32_t image_token_id = 248056;
    int32_t vision_start_token_id = 248053;
    int32_t vision_end_token_id = 248054;
};

struct Qwen4VisionLayoutMeta {
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    uint64_t merger_offset = 0ULL;
    uint64_t merger_bytes = 0ULL;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    uint32_t encoder_borrow_pages = 0U;
};

// Pure-CPU vision metadata parsed from .warp meta.vision_config (mirrors QwenViTConfig without
// pulling CUDA headers into host-only translation units).
struct Qwen4VisionMetaConfig {
    bool present = false;
    uint32_t num_layers = 27U;
    uint32_t hidden_size = 1152U;
    uint32_t num_heads = 16U;
    uint32_t head_dim = 72U;
    uint32_t padded_head_dim = 80U;
    uint32_t intermediate_size = 4304U;
    uint32_t out_hidden_size = 2048U;
    uint32_t in_channels = 3U;
    uint32_t patch_size = 16U;
    uint32_t spatial_merge_size = 2U;
    uint32_t temporal_patch_size = 2U;
    uint32_t num_position_embeddings = 2304U;
    float rope_theta = 10000.0F;
    float ln_eps = 1.0e-6F;
    uint64_t shortest_edge = 65536ULL;
    uint64_t longest_edge = 16777216ULL;
    Qwen4VisionTokens tokens{};
    Qwen4VisionLayoutMeta layout{};

    [[nodiscard]] constexpr uint32_t side_multiple() const noexcept {
        return patch_size * spatial_merge_size;
    }

    [[nodiscard]] constexpr uint32_t max_patches() const noexcept {
        const uint64_t patch_area = static_cast<uint64_t>(patch_size) * patch_size;
        return (patch_area > 0ULL) ? static_cast<uint32_t>(longest_edge / patch_area) : 0U;
    }

    [[nodiscard]] constexpr uint32_t max_tokens_per_image() const noexcept {
        const uint32_t merge_area = spatial_merge_size * spatial_merge_size;
        return (merge_area > 0U) ? (max_patches() / merge_area) : 0U;
    }

    [[nodiscard]] constexpr uint64_t max_rgb8_bytes() const noexcept { return longest_edge * 3ULL; }
};

struct Qwen4PleMetaConfig {
    std::vector<uint32_t> ple_layer_ids;         // 1-based as in HF config.json (e.g. {2})
    std::vector<uint32_t> ple_zero_based_layers; // 0-based transformer layer indices (e.g. {1})
    uint32_t ple_embed_dim = 2048U;
    uint32_t ple_conv_kernel_size = 4U;
    uint32_t ngram_size = 3U;
    uint32_t heads_per_ngram = 8U;
    uint64_t ngram_vocab_size_base = 10000000ULL;
    uint32_t split_ngram_parts = 128U;
    uint32_t make_ngram_vocab_size_divisible_by = 512U;
    uint64_t seed = 1234ULL;
    // Strictly sourced from hf_config.text_config.eos_token_id (248044, NEVER 248046).
    int64_t eos_token_id = 248044LL;
    uint64_t row_count = 160003584ULL;
};

// Pure-CPU mirror of scheduler::BackendMediaInfo (accessible without CUDA headers).
struct Qwen4MediaInfo {
    scheduler::MediaCapabilities capabilities{};
    std::array<std::pair<int32_t, int32_t>, 2U> ignored_token_ranges{};
    size_t ignored_token_range_count = 0U;
};

struct Qwen4TextConfig {
    int32_t num_hidden_layers = 40;
    int32_t hidden_size = 2048;
    uint32_t hc_count = 4U;
    uint32_t hc_lowrank = 256U;
    int32_t num_attention_heads = 16;
    int32_t num_key_value_heads = 2;
    int32_t head_dim = 256;
    float partial_rotary_factor = 0.25F;
    uint32_t rotary_dim = 64U;
    float rope_theta = 10000000.0F;
    std::array<uint32_t, qsa::kQsaMaxMropeSections> mrope_section = {11U, 11U, 10U};
    bool mrope_interleaved = true;
    float rms_norm_eps = 1.0e-6F;
};

struct Qwen4GdnConfig {
    int32_t linear_num_key_heads = 16;
    int32_t linear_num_value_heads = 32;
    int32_t linear_key_head_dim = 128;
    int32_t linear_value_head_dim = 128;
    int32_t linear_conv_kernel_dim = 4;
    gdn::GdnGate output_gate = gdn::GdnGate::Sigmoid;
};

struct Qwen4QsaIndexerConfig {
    uint32_t indexer_n_heads = 4U;
    uint32_t indexer_kv_heads = 1U;
    uint32_t indexer_head_dim = 128U;
    uint32_t indexer_budget = 2048U;
    uint32_t indexer_compress_ratio = 4U;
};

struct Qwen4MoeConfig {
    int32_t num_experts = 256;
    int32_t num_experts_per_tok = 8;
    int32_t moe_intermediate_size = 512;
    int32_t shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;
};

struct Qwen4VocabDefaults {
    int32_t vocab_size = 248320;
    int32_t max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    int32_t bos_token_id = 248044;
    int32_t eos_token_id = 248044;
    int32_t pad_token_id = 248044;
    float default_temperature = 1.0F;
    float default_top_p = 0.95F;
    int32_t default_top_k = 20;
};

struct Qwen4LayerSchedule {
    std::vector<bool> is_qsa_layer;
    std::vector<int32_t> gdn_layer_index; // 0..num_gdn_layers-1 or -1
    std::vector<int32_t> qsa_layer_index; // 0..num_qsa_layers-1 or -1
    std::vector<bool> is_ple_layer;
    int32_t num_gdn_layers = 0;
    int32_t num_qsa_layers = 0;
};

struct Qwen4_35bConfig {
    std::string model_id;
    Qwen4TextConfig text{};
    Qwen4GdnConfig gdn{};
    Qwen4QsaIndexerConfig qsa{};
    Qwen4MoeConfig moe{};
    Qwen4VocabDefaults vocab{};
    Qwen4LayerSchedule schedule{};
    Qwen4PleMetaConfig ple{};
    Qwen4SpecialTokens specials{};
    sampling::ReasoningDialect dialect{};
    Qwen4VisionMetaConfig vision{};

    [[nodiscard]] gdn::GdnConfig to_gdn_config() const noexcept;
    [[nodiscard]] qsa::QsaConfig to_qsa_config(qsa::QsaKvCodec kv_codec) const noexcept;
    [[nodiscard]] Result<qsa::QsaConfig> to_qsa_config(warp_kv_codec_t kv_codec) const;
    [[nodiscard]] hc::HcConfig to_hc_config() const noexcept;
    [[nodiscard]] ple::PleConfig to_ple_config() const noexcept;

    [[nodiscard]] scheduler::EngineModelInfo
    make_engine_model_info(int32_t max_context_tokens, uint64_t vram_weights_bytes,
                           qsa::QsaKvCodec kv_codec,
                           uint64_t active_weight_bytes_per_token = 0ULL) const noexcept;

    [[nodiscard]] scheduler::MediaCapabilities
    make_media_capabilities(warp_vision_mode_t active_mode) const noexcept;

    [[nodiscard]] Qwen4MediaInfo make_media_info(warp_vision_mode_t active_mode) const noexcept;

    // Populates scheduler::BackendMediaInfo (or any structurally matching type) without pulling
    // CUDA headers into this pure-CPU header.
    template <typename BackendMediaInfoT>
    [[nodiscard]] BackendMediaInfoT
    make_backend_media_info(warp_vision_mode_t active_mode) const noexcept {
        const Qwen4MediaInfo cpu_info = make_media_info(active_mode);
        BackendMediaInfoT out{};
        out.capabilities = cpu_info.capabilities;
        out.ignored_token_ranges = cpu_info.ignored_token_ranges;
        out.ignored_token_range_count = cpu_info.ignored_token_range_count;
        return out;
    }
};

// Strictly parses and validates .warp `meta` JSON for arch == "qwen4_moe".
// When `vocab` is non-null, resolves close_code_fence_seq for ReasoningDialect from the vocab.
[[nodiscard]] Result<Qwen4_35bConfig> parse_qwen4_35b_config(std::string_view meta_json_text,
                                                             const WarpVocabTable* vocab = nullptr);

} // namespace warp::models::qwen4_35b
