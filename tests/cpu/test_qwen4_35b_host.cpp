#include "qwen4_35b/qwen4_35b_config.hpp"
#include "qwen4_35b/qwen4_35b_mrope.hpp"
#include "qwen4_35b/qwen4_35b_snapshot_cache.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/qsa/qsa_types.hpp"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace warp::models::qwen4_35b {
namespace {

constexpr int32_t kEosEndOfText = 248044;
constexpr int32_t kImEnd = 248046;
constexpr int32_t kVisionStart = 248053;
constexpr int32_t kVisionEnd = 248054;
constexpr int32_t kImagePad = 248056;
constexpr int32_t kVideoPad = 248057;
constexpr int32_t kToolCallOpen = 248058;
constexpr int32_t kToolCallClose = 248059;
constexpr int32_t kThinkOpen = 248068;
constexpr int32_t kThinkClose = 248069;

[[nodiscard]] nlohmann::json make_valid_qwen4_text_config() {
    nlohmann::json layer_types = nlohmann::json::array();
    for (int l = 0; l < 40; ++l) {
        layer_types.push_back(((l % 4) == 3) ? "full_attention" : "linear_attention");
    }
    return nlohmann::json{
        {"num_hidden_layers", 40},
        {"hidden_size", 2048},
        {"hc_count", 4},
        {"hc_lowrank", 256},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"head_dim", 256},
        {"partial_rotary_factor", 0.25},
        {"rope_parameters",
         {
             {"rope_theta", 10000000.0},
             {"mrope_section", nlohmann::json::array({11, 11, 10})},
             {"mrope_interleaved", true},
             {"partial_rotary_factor", 0.25},
             {"rope_type", "default"},
         }},
        {"rms_norm_eps", 1.0e-6},
        {"layer_types", std::move(layer_types)},
        {"linear_num_key_heads", 16},
        {"linear_num_value_heads", 32},
        {"linear_key_head_dim", 128},
        {"linear_value_head_dim", 128},
        {"linear_conv_kernel_dim", 4},
        {"output_gate_type", "sigmoid"},
        {"indexer_n_heads", 4},
        {"indexer_kv_heads", 1},
        {"indexer_head_dim", 128},
        {"indexer_budget", 2048},
        {"indexer_compress_ratio", 4},
        {"num_experts", 256},
        {"num_experts_per_tok", 8},
        {"moe_intermediate_size", 512},
        {"shared_expert_intermediate_size", 512},
        {"vocab_size", 248320},
        {"max_position_embeddings", 1048576},
        {"tie_word_embeddings", false},
        {"bos_token_id", kEosEndOfText},
        {"eos_token_id", kEosEndOfText},
        {"pad_token_id", nullptr},
        {"ple_layer_ids", nlohmann::json::array({2})},
        {"ple_embed_dim", 2048},
        {"ple_conv_kernel_size", 4},
        {"ngram_size", 3},
        {"heads_per_ngram", 8},
        {"ngram_vocab_size_base", 10000000},
        {"split_ngram_parts", 128},
        {"make_ngram_vocab_size_divisible_by", 512},
    };
}

[[nodiscard]] nlohmann::json make_valid_qwen4_vision_config() {
    nlohmann::json offsets = nlohmann::json::array();
    nlohmann::json sizes = nlohmann::json::array();
    constexpr uint64_t kNonLayer = 8849664ULL;
    constexpr uint64_t kLayerSize = 30479104ULL;
    for (uint64_t l = 0ULL; l < 27ULL; ++l) {
        offsets.push_back(kNonLayer + (l * kLayerSize));
        sizes.push_back(kLayerSize);
    }
    return nlohmann::json{
        {"vision_arch", "qwen_vit"},
        {"num_layers", 27},
        {"hidden_size", 1152},
        {"num_heads", 16},
        {"head_dim", 72},
        {"intermediate_size", 4304},
        {"out_hidden_size", 2048},
        {"in_channels", 3},
        {"patch_size", 16},
        {"spatial_merge_size", 2},
        {"temporal_patch_size", 2},
        {"num_position_embeddings", 2304},
        {"rope_theta", 10000.0},
        {"non_layer_bytes", kNonLayer},
        {"max_layer_bytes", kLayerSize},
        {"merger_offset", kNonLayer + (27ULL * kLayerSize)},
        {"merger_bytes", 61359616ULL},
        {"layer_offsets", std::move(offsets)},
        {"layer_sizes", std::move(sizes)},
        {"encoder_borrow_pages", 456},
        {"shortest_edge", 65536ULL},
        {"longest_edge", 16777216ULL},
        {"image_token_id", kImagePad},
        {"vision_start_token_id", kVisionStart},
        {"vision_end_token_id", kVisionEnd},
    };
}

[[nodiscard]] nlohmann::json make_valid_qwen4_meta(bool include_vision = true) {
    auto tok = [](std::string_view content) {
        return nlohmann::json{{"content", content}, {"special", true}};
    };
    nlohmann::json meta{
        {"arch", "qwen4_moe"},
        {"model_id", "qwen4:35b-a3b"},
        {"hf_config",
         {
             {"model_type", "qwen4_moe"},
             {"tie_word_embeddings", false},
             {"vision_start_token_id", kVisionStart},
             {"vision_end_token_id", kVisionEnd},
             {"image_token_id", kImagePad},
             {"video_token_id", kVideoPad},
             {"text_config", make_valid_qwen4_text_config()},
         }},
        {"generation_config",
         {
             {"bos_token_id", kEosEndOfText},
             {"pad_token_id", kEosEndOfText},
             {"eos_token_id", nlohmann::json::array({kImEnd, kEosEndOfText})},
             {"temperature", 1.0},
             {"top_p", 0.95},
             {"top_k", 20},
         }},
        {"ple",
         {
             {"ple_layer_ids", nlohmann::json::array({2})},
             {"eos_token_id", kEosEndOfText},
             {"seed", 1234},
             {"row_count", 160003584ULL},
         }},
        {"tokenizer_config",
         {
             {"added_tokens_decoder",
              {
                  {"248044", tok("<|endoftext|>")},
                  {"248045", tok("<|im_start|>")},
                  {"248046", tok("<|im_end|>")},
                  {"248053", tok("<|vision_start|>")},
                  {"248054", tok("<|vision_end|>")},
                  {"248056", tok("<|image_pad|>")},
                  {"248057", tok("<|video_pad|>")},
                  {"248058", tok("<tool_call>")},
                  {"248059", tok("</tool_call>")},
                  {"248068", tok("<think>")},
                  {"248069", tok("</think>")},
              }},
             {"extra_special_tokens",
              {
                  {"vision_bos_token", "<|vision_start|>"},
                  {"vision_eos_token", "<|vision_end|>"},
                  {"image_token", "<|image_pad|>"},
                  {"video_token", "<|video_pad|>"},
              }},
         }},
    };
    if (include_vision) {
        meta["vision_config"] = make_valid_qwen4_vision_config();
    }
    return meta;
}

[[nodiscard]] Qwen4SnapshotLayout make_small_host_layout() {
    Qwen4SnapshotLayout lay{};
    lay.num_gdn_layers = 2U;
    lay.gdn_bytes = 256ULL;
    lay.ple_conv_bytes = 128ULL;
    lay.total_payload_bytes = lay.gdn_bytes + lay.ple_conv_bytes;
    lay.ple_cfg.eos_token_id = kEosEndOfText;
    return lay;
}

// ============================================================================
// 1. Qwen4_35bConfig Parsing & Validation Tests
// ============================================================================

TEST(Qwen4_35bConfigTest, ParsesFullMultimodalMetaAndHelpers) {
    const auto res = parse_qwen4_35b_config(make_valid_qwen4_meta(true).dump());
    ASSERT_TRUE(res.ok()) << res.error;
    const Qwen4_35bConfig& cfg = *res.value;

    EXPECT_EQ(cfg.model_id, "qwen4:35b-a3b");
    EXPECT_EQ(cfg.text.num_hidden_layers, 40);
    EXPECT_EQ(cfg.text.hidden_size, 2048);
    EXPECT_EQ(cfg.text.hc_count, 4U);
    EXPECT_EQ(cfg.text.hc_lowrank, 256U);
    EXPECT_EQ(cfg.text.num_attention_heads, 16);
    EXPECT_EQ(cfg.text.num_key_value_heads, 2);
    EXPECT_EQ(cfg.text.head_dim, 256);
    EXPECT_FLOAT_EQ(cfg.text.partial_rotary_factor, 0.25F);
    EXPECT_EQ(cfg.text.rotary_dim, 64U);
    EXPECT_FLOAT_EQ(cfg.text.rope_theta, 1.0e7F);
    EXPECT_EQ(cfg.text.mrope_section, (std::array<uint32_t, 3U>{11U, 11U, 10U}));
    EXPECT_TRUE(cfg.text.mrope_interleaved);
    EXPECT_FLOAT_EQ(cfg.text.rms_norm_eps, 1.0e-6F);
    EXPECT_EQ(cfg.gdn.output_gate, gdn::GdnGate::Sigmoid);
    EXPECT_EQ(cfg.moe.num_experts, 256);
    EXPECT_EQ(cfg.moe.num_experts_per_tok, 8);
    EXPECT_EQ(cfg.moe.moe_intermediate_size, 512);
    EXPECT_EQ(cfg.moe.shared_expert_intermediate_size, 512);
    EXPECT_EQ(cfg.vocab.vocab_size, 248320);
    EXPECT_EQ(cfg.vocab.max_position_embeddings, 1048576);
    EXPECT_FALSE(cfg.vocab.tie_word_embeddings);

    // Critical PLE EOS invariant: 248044 (<|endoftext|>), NEVER 248046 (<|im_end|>).
    EXPECT_EQ(cfg.vocab.bos_token_id, kEosEndOfText);
    EXPECT_EQ(cfg.vocab.eos_token_id, kEosEndOfText);
    EXPECT_EQ(cfg.ple.eos_token_id, static_cast<int64_t>(kEosEndOfText));
    EXPECT_NE(cfg.ple.eos_token_id, static_cast<int64_t>(kImEnd));
    EXPECT_EQ(cfg.ple.ple_layer_ids, (std::vector<uint32_t>{2U}));
    EXPECT_EQ(cfg.ple.ple_zero_based_layers, (std::vector<uint32_t>{1U}));
    EXPECT_EQ(cfg.ple.row_count, 160003584ULL);

    // Layer schedules (3:1 GDN:QSA, PLE on 0-based layer 1).
    EXPECT_EQ(cfg.schedule.num_gdn_layers, 30);
    EXPECT_EQ(cfg.schedule.num_qsa_layers, 10);
    ASSERT_EQ(cfg.schedule.is_qsa_layer.size(), 40U);
    ASSERT_EQ(cfg.schedule.gdn_layer_index.size(), 40U);
    ASSERT_EQ(cfg.schedule.qsa_layer_index.size(), 40U);
    ASSERT_EQ(cfg.schedule.is_ple_layer.size(), 40U);
    int gdn_seen = 0;
    int qsa_seen = 0;
    for (int l = 0; l < 40; ++l) {
        const bool expect_qsa = ((l % 4) == 3);
        EXPECT_EQ(cfg.schedule.is_qsa_layer[static_cast<size_t>(l)], expect_qsa);
        if (expect_qsa) {
            EXPECT_EQ(cfg.schedule.qsa_layer_index[static_cast<size_t>(l)], qsa_seen++);
            EXPECT_EQ(cfg.schedule.gdn_layer_index[static_cast<size_t>(l)], -1);
        } else {
            EXPECT_EQ(cfg.schedule.gdn_layer_index[static_cast<size_t>(l)], gdn_seen++);
            EXPECT_EQ(cfg.schedule.qsa_layer_index[static_cast<size_t>(l)], -1);
        }
        EXPECT_EQ(cfg.schedule.is_ple_layer[static_cast<size_t>(l)], l == 1);
    }

    // ReasoningDialect & special tokens.
    EXPECT_EQ(cfg.dialect.bos_token_id, kEosEndOfText);
    EXPECT_EQ(cfg.dialect.pad_token_id, kEosEndOfText);
    EXPECT_EQ(cfg.dialect.eos_token_ids, (std::vector<int32_t>{kImEnd, kEosEndOfText}));
    EXPECT_EQ(cfg.dialect.thought_start_seq, (std::vector<int32_t>{kThinkOpen}));
    EXPECT_EQ(cfg.dialect.thought_end_seq, (std::vector<int32_t>{kThinkClose}));
    EXPECT_EQ(cfg.dialect.tool_call_start_seq, (std::vector<int32_t>{kToolCallOpen}));
    EXPECT_EQ(cfg.specials.tool_call_close, kToolCallClose);
    EXPECT_EQ(cfg.specials.vision_start, kVisionStart);
    EXPECT_EQ(cfg.specials.vision_end, kVisionEnd);
    EXPECT_EQ(cfg.specials.image_pad, kImagePad);
    EXPECT_EQ(cfg.specials.video_pad, kVideoPad);

    // Vision config.
    EXPECT_TRUE(cfg.vision.present);
    EXPECT_EQ(cfg.vision.num_layers, 27U);
    EXPECT_EQ(cfg.vision.hidden_size, 1152U);
    EXPECT_EQ(cfg.vision.num_heads, 16U);
    EXPECT_EQ(cfg.vision.head_dim, 72U);
    EXPECT_EQ(cfg.vision.padded_head_dim, 80U);
    EXPECT_EQ(cfg.vision.intermediate_size, 4304U);
    EXPECT_EQ(cfg.vision.out_hidden_size, 2048U);
    EXPECT_EQ(cfg.vision.patch_size, 16U);
    EXPECT_EQ(cfg.vision.spatial_merge_size, 2U);
    EXPECT_EQ(cfg.vision.temporal_patch_size, 2U);
    EXPECT_EQ(cfg.vision.num_position_embeddings, 2304U);
    EXPECT_FLOAT_EQ(cfg.vision.rope_theta, 10000.0F);
    EXPECT_EQ(cfg.vision.layout.encoder_borrow_pages, 456U);
    EXPECT_EQ(cfg.vision.side_multiple(), 32U);
    EXPECT_EQ(cfg.vision.max_patches(), 65536U);
    EXPECT_EQ(cfg.vision.max_tokens_per_image(), 16384U);
    EXPECT_EQ(cfg.vision.max_rgb8_bytes(), 48ULL * kMiB);
    EXPECT_EQ(cfg.vision.layout.layer_offsets.size(), 27U);
    EXPECT_EQ(cfg.vision.layout.layer_sizes.size(), 27U);

    // Primitive config helpers & strict KV codec rejection of BF16.
    EXPECT_EQ(gdn::validate_gdn_config(cfg.to_gdn_config()), WARP_OK);
    EXPECT_EQ(cfg.to_gdn_config().gate, gdn::GdnGate::Sigmoid);
    EXPECT_EQ(hc::validate_hc_config(cfg.to_hc_config()), WARP_OK);
    EXPECT_EQ(ple::validate_ple_config(cfg.to_ple_config()), WARP_OK);
    EXPECT_EQ(cfg.to_ple_config().eos_token_id, static_cast<int64_t>(kEosEndOfText));

    const auto qsa_int8 = cfg.to_qsa_config(WARP_KV_CODEC_INT8);
    ASSERT_TRUE(qsa_int8.ok());
    qsa::QsaKvBlockGeometry geom_int8{};
    ASSERT_EQ(qsa::compute_qsa_kv_block_geometry(*qsa_int8.value, geom_int8), WARP_OK);
    EXPECT_EQ(geom_int8.tokens_per_kv_block, 56U);

    const auto qsa_nvfp4 = cfg.to_qsa_config(WARP_KV_CODEC_NVFP4_FWHT256);
    ASSERT_TRUE(qsa_nvfp4.ok());
    qsa::QsaKvBlockGeometry geom_nvfp4{};
    ASSERT_EQ(qsa::compute_qsa_kv_block_geometry(*qsa_nvfp4.value, geom_nvfp4), WARP_OK);
    EXPECT_EQ(geom_nvfp4.tokens_per_kv_block, 96U);

    EXPECT_FALSE(cfg.to_qsa_config(WARP_KV_CODEC_BF16).ok());
    EXPECT_FALSE(cfg.to_qsa_config(WARP_KV_CODEC_AUTO).ok());

    const scheduler::EngineModelInfo info =
        cfg.make_engine_model_info(131072, 2346129664ULL, qsa::QsaKvCodec::Int8, 1500000000ULL);
    EXPECT_EQ(info.model_id, "qwen4:35b-a3b");
    EXPECT_EQ(info.num_layers, 40);
    EXPECT_EQ(info.vocab_size, 248320);
    EXPECT_EQ(info.max_context_tokens, 131072);
    EXPECT_FALSE(info.uses_mxfp8_lm_head);
    EXPECT_EQ(info.swa_active_kv_bytes_per_seq, 0ULL);
    EXPECT_GT(info.kv_bytes_per_token_per_seq, 0ULL);

    const Qwen4MediaInfo media =
        cfg.make_backend_media_info<Qwen4MediaInfo>(WARP_VISION_MODE_ENCODER_REGION);
    EXPECT_TRUE(media.capabilities.vision.supported);
    EXPECT_TRUE(media.capabilities.vision.has_weights);
    EXPECT_TRUE(media.capabilities.vision.vision_is_causal);
    EXPECT_EQ(media.capabilities.vision.active_mode, WARP_VISION_MODE_ENCODER_REGION);
    EXPECT_EQ(media.capabilities.vision.side_multiple, 32U);
    EXPECT_EQ(media.capabilities.vision.max_tokens_per_image, 16384U);
    EXPECT_GE(media.capabilities.vision.media_embed_va_bytes, 64ULL * kMiB);
    EXPECT_FALSE(media.capabilities.audio.supported);
    EXPECT_EQ(media.ignored_token_range_count, 1U);
    EXPECT_EQ(media.ignored_token_ranges[0], (std::pair<int32_t, int32_t>{kImagePad, kImagePad}));
}

TEST(Qwen4_35bConfigTest, ParsesTextOnlyMetaWithoutVisionConfig) {
    nlohmann::json meta = make_valid_qwen4_meta(false);
    meta.erase("ple"); // Verify PLE row_count is derived cleanly when meta.ple is omitted.
    const auto res = parse_qwen4_35b_config(meta.dump());
    ASSERT_TRUE(res.ok()) << res.error;
    EXPECT_FALSE(res.value->vision.present);
    EXPECT_EQ(res.value->ple.row_count, 160003584ULL);

    const Qwen4MediaInfo media = res.value->make_media_info(WARP_VISION_MODE_DISABLED);
    EXPECT_FALSE(media.capabilities.vision.supported);
    EXPECT_FALSE(media.capabilities.vision.has_weights);
    EXPECT_EQ(media.ignored_token_range_count, 0U);
}

TEST(Qwen4_35bConfigTest, ParsesRealGoldenWarpFileIfPresent) {
    const std::filesystem::path warp_path =
        std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "qwen4:35b-a3b.warp";
    if (!std::filesystem::is_regular_file(warp_path)) {
        GTEST_SKIP() << "optional real golden container not present: " << warp_path;
    }

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto meta_res = wf_res.value->read_section_text("meta");
    ASSERT_TRUE(meta_res.ok()) << meta_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;

    auto cfg_res = parse_qwen4_35b_config(*meta_res.value, &(*vocab_res.value));
    ASSERT_TRUE(cfg_res.ok()) << cfg_res.error;
    const Qwen4_35bConfig& cfg = *cfg_res.value;
    EXPECT_EQ(cfg.text.num_hidden_layers, 40);
    EXPECT_EQ(cfg.schedule.num_gdn_layers, 30);
    EXPECT_EQ(cfg.schedule.num_qsa_layers, 10);
    EXPECT_EQ(cfg.ple.ple_zero_based_layers, (std::vector<uint32_t>{1U}));
    EXPECT_EQ(cfg.ple.eos_token_id, static_cast<int64_t>(kEosEndOfText));
    EXPECT_TRUE(cfg.vision.present);
    EXPECT_EQ(cfg.vision.num_layers, 27U);
    EXPECT_FALSE(cfg.dialect.close_code_fence_seq.empty());
}

TEST(Qwen4_35bConfigTest, NegativeRedControlsRejectMalformedConfigs) {
    EXPECT_FALSE(parse_qwen4_35b_config("{not valid json").ok());
    EXPECT_FALSE(parse_qwen4_35b_config("[]").ok());

    auto expect_fail = [](const auto& mutator) {
        nlohmann::json meta = make_valid_qwen4_meta(true);
        mutator(meta);
        EXPECT_FALSE(parse_qwen4_35b_config(meta.dump()).ok());
    };

    expect_fail([](nlohmann::json& m) { m["arch"] = "gemma4"; });
    expect_fail([](nlohmann::json& m) { m.erase("hf_config"); });
    expect_fail([](nlohmann::json& m) { m["hf_config"]["text_config"].erase("rope_parameters"); });
    expect_fail([](nlohmann::json& m) {
        m["hf_config"]["text_config"]["rope_parameters"].erase("mrope_section");
    });
    expect_fail([](nlohmann::json& m) {
        m["hf_config"]["text_config"]["rope_parameters"]["mrope_section"] = {11, 11, 11};
    });
    expect_fail([](nlohmann::json& m) {
        m["hf_config"]["text_config"]["rope_parameters"].erase("mrope_interleaved");
    });
    expect_fail([](nlohmann::json& m) {
        m["hf_config"]["text_config"]["layer_types"][0] = "sliding_attention";
    });
    expect_fail([](nlohmann::json& m) {
        m["hf_config"]["text_config"]["layer_types"] = nlohmann::json::array({"linear_attention"});
    });
    expect_fail(
        [](nlohmann::json& m) { m["hf_config"]["text_config"]["output_gate_type"] = "silu"; });
    expect_fail([](nlohmann::json& m) {
        m["ple"]["eos_token_id"] = kImEnd; // Must not diverge from text_config.eos_token_id
    });
    expect_fail([](nlohmann::json& m) {
        m["tokenizer_config"]["added_tokens_decoder"].erase("248068"); // Missing <think>
    });
    expect_fail([](nlohmann::json& m) { m["vision_config"]["vision_arch"] = "gemma4_vit"; });
    expect_fail([](nlohmann::json& m) { m["vision_config"]["out_hidden_size"] = 1024; });
    expect_fail([](nlohmann::json& m) { m["vision_config"]["num_position_embeddings"] = 2305; });
    expect_fail([](nlohmann::json& m) { m["vision_config"]["image_token_id"] = 999; });
}

// ============================================================================
// 2. 3D M-RoPE (T, H, W) + mrope_position_delta Tests
// ============================================================================

TEST(Qwen4_35bMropeTest, PureTextMatches1DAndZeroDelta) {
    const std::vector<int32_t> tokens(12U, 42);
    const auto plan_res = build_qwen4_mrope_plan(tokens, {});
    ASSERT_TRUE(plan_res.ok()) << plan_res.error;
    const Qwen4MropePlan& plan = *plan_res.value;

    EXPECT_EQ(plan.prompt_len, 12);
    EXPECT_EQ(plan.mrope_position_delta, 0);
    for (int32_t i = 0; i < 12; ++i) {
        const auto idx = static_cast<size_t>(i);
        EXPECT_EQ(plan.t_positions()[idx], i);
        EXPECT_EQ(plan.h_positions()[idx], i);
        EXPECT_EQ(plan.w_positions()[idx], i);
    }
    EXPECT_EQ(decode_mrope_position(12, plan.mrope_position_delta), 12);
    EXPECT_EQ(decode_mrope_position(15, plan.mrope_position_delta), 15);
}

TEST(Qwen4_35bMropeTest, SingleSquare2x2MergedImage) {
    // 3 text + 4 image tokens (2x2 merged) + 2 text = 9 tokens.
    std::vector<int32_t> tokens = {10,        11,        kVisionStart, kImagePad, kImagePad,
                                   kImagePad, kImagePad, kVisionEnd,   12};
    const std::array<Qwen4ImageGrid, 1U> grids = {Qwen4ImageGrid{
        .token_offset = 3,
        .token_count = 4,
        .grid_t = 1,
        .grid_h = 4,
        .grid_w = 4,
        .spatial_merge_size = 2,
    }};

    const auto plan_res = build_qwen4_mrope_plan(tokens, grids, kImagePad);
    ASSERT_TRUE(plan_res.ok()) << plan_res.error;
    const Qwen4MropePlan& plan = *plan_res.value;

    EXPECT_EQ(plan.mrope_position_delta, -2);
    const std::array<int32_t, 9U> exp_t = {0, 1, 2, 3, 3, 3, 3, 5, 6};
    const std::array<int32_t, 9U> exp_h = {0, 1, 2, 3, 3, 4, 4, 5, 6};
    const std::array<int32_t, 9U> exp_w = {0, 1, 2, 3, 4, 3, 4, 5, 6};
    for (size_t i = 0U; i < 9U; ++i) {
        EXPECT_EQ(plan.t_positions()[i], exp_t[i]) << "i=" << i;
        EXPECT_EQ(plan.h_positions()[i], exp_h[i]) << "i=" << i;
        EXPECT_EQ(plan.w_positions()[i], exp_w[i]) << "i=" << i;
    }
    // First decode token at kv_pos = 9 gets 9 + (-2) = 7 == max_3d_pos(6) + 1.
    EXPECT_EQ(decode_mrope_position(9, plan.mrope_position_delta), 7);
}

TEST(Qwen4_35bMropeTest, RectangularNonSquareImageAndMultiImageChunkSlicing) {
    // Layout: 2 text + img0 (grid 8x12 -> llm 4x6 = 24 tok) + 3 text + img1 (grid 6x4 -> llm 3x2
    // = 6 tok) + 2 text => total = 37 tokens.
    std::vector<int32_t> tokens(37U, 7);
    for (size_t i = 2U; i < 26U; ++i) {
        tokens[i] = kImagePad;
    }
    for (size_t i = 29U; i < 35U; ++i) {
        tokens[i] = kImagePad;
    }

    const std::array<Qwen4ImageGrid, 2U> grids = {
        Qwen4ImageGrid{
            .token_offset = 2,
            .token_count = 24,
            .grid_t = 1,
            .grid_h = 8,
            .grid_w = 12,
            .spatial_merge_size = 2,
        },
        Qwen4ImageGrid{
            .token_offset = 29,
            .token_count = 6,
            .grid_t = 1,
            .grid_h = 6,
            .grid_w = 4,
            .spatial_merge_size = 2,
        },
    };

    const auto plan_res = build_qwen4_mrope_plan(tokens, grids, kImagePad);
    ASSERT_TRUE(plan_res.ok()) << plan_res.error;
    const Qwen4MropePlan& plan = *plan_res.value;

    // img0 shifts by max(1, 4, 6) - 24 = -18; img1 shifts by max(1, 3, 2) - 6 = -3 => delta = -21.
    EXPECT_EQ(plan.mrope_position_delta, -21);
    const auto delta_only = compute_qwen4_mrope_delta(37, grids);
    ASSERT_TRUE(delta_only.ok());
    EXPECT_EQ(*delta_only.value, -21);

    // Verify img0 (base_pos = 2, llm 4x6 row-major).
    for (int32_t h = 0; h < 4; ++h) {
        for (int32_t w = 0; w < 6; ++w) {
            const auto tok = static_cast<size_t>(2 + (h * 6) + w);
            EXPECT_EQ(plan.t_positions()[tok], 2);
            EXPECT_EQ(plan.h_positions()[tok], 2 + h);
            EXPECT_EQ(plan.w_positions()[tok], 2 + w);
        }
    }
    // Text between images starts at base_pos(2) + max(4, 6) = 8: tokens 26,27,28 -> 8,9,10.
    EXPECT_EQ(plan.t_positions()[26], 8);
    EXPECT_EQ(plan.h_positions()[27], 9);
    EXPECT_EQ(plan.w_positions()[28], 10);

    // Verify img1 (base_pos = 11, llm 3x2 row-major).
    for (int32_t h = 0; h < 3; ++h) {
        for (int32_t w = 0; w < 2; ++w) {
            const auto tok = static_cast<size_t>(29 + (h * 2) + w);
            EXPECT_EQ(plan.t_positions()[tok], 11);
            EXPECT_EQ(plan.h_positions()[tok], 11 + h);
            EXPECT_EQ(plan.w_positions()[tok], 11 + w);
        }
    }
    // Trailing text starts at 11 + max(3, 2) = 14: tokens 35,36 -> 14,15; decode(37) -> 16.
    EXPECT_EQ(plan.t_positions()[35], 14);
    EXPECT_EQ(plan.w_positions()[36], 15);
    EXPECT_EQ(decode_mrope_position(37, plan.mrope_position_delta), 16);

    // Chunked slicing across image boundaries (chunk size 7 splits right through img0 and img1!).
    constexpr int32_t kSentinel = 0x5A5A5A5A;
    for (int32_t q_off = 0; q_off < 37; q_off += 7) {
        const int32_t len = std::min(7, 37 - q_off);
        std::vector<int32_t> streamed(3U * static_cast<size_t>(len), kSentinel);
        std::vector<int32_t> sliced(3U * static_cast<size_t>(len), kSentinel);
        int32_t chunk_delta = 0;
        ASSERT_EQ(build_prefill_chunk_positions_3d(37, grids, q_off, len, streamed, &chunk_delta),
                  WARP_OK);
        ASSERT_EQ(slice_prefill_chunk_positions_3d(plan, q_off, len, sliced), WARP_OK);
        EXPECT_EQ(chunk_delta, -21);
        EXPECT_EQ(streamed, sliced);
        for (int32_t v : streamed) {
            EXPECT_NE(v, kSentinel);
        }
    }

    // Verify MediaSpanDesc -> Qwen4ImageGrid conversion helper.
    const scheduler::MediaSpanDesc span{
        .kind = static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8),
        .token_offset = 2,
        .token_count = 24,
        .dim0 = 128U, // 8 * 16
        .dim1 = 192U, // 12 * 16
        .dim2 = 3U,
    };
    const auto grid_res = make_qwen4_image_grid(span);
    ASSERT_TRUE(grid_res.ok()) << grid_res.error;
    EXPECT_EQ(grid_res.value->grid_h, 8);
    EXPECT_EQ(grid_res.value->grid_w, 12);
    EXPECT_EQ(grid_res.value->token_count, 24);
}

TEST(Qwen4_35bMropeTest, NegativeRedControlsRejectInvalidGrids) {
    const std::vector<int32_t> tokens(16U, kImagePad);

    // Overlapping grids.
    const std::array<Qwen4ImageGrid, 2U> overlap = {
        Qwen4ImageGrid{.token_offset = 2, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
        Qwen4ImageGrid{.token_offset = 5, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(tokens, overlap).ok());

    // Out-of-order grids.
    const std::array<Qwen4ImageGrid, 2U> unordered = {
        Qwen4ImageGrid{.token_offset = 8, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
        Qwen4ImageGrid{.token_offset = 2, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(tokens, unordered).ok());

    // Wrong token_count for grid dimensions.
    const std::array<Qwen4ImageGrid, 1U> bad_count = {
        Qwen4ImageGrid{.token_offset = 2, .token_count = 5, .grid_t = 1, .grid_h = 4, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(tokens, bad_count).ok());

    // Out-of-bounds span.
    const std::array<Qwen4ImageGrid, 1U> oob = {
        Qwen4ImageGrid{.token_offset = 14, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(tokens, oob).ok());

    // Non-divisible grid_h.
    const std::array<Qwen4ImageGrid, 1U> odd_grid = {
        Qwen4ImageGrid{.token_offset = 0, .token_count = 3, .grid_t = 1, .grid_h = 3, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(tokens, odd_grid).ok());

    // Mismatched image placeholder token ID when checked.
    std::vector<int32_t> bad_tokens(16U, 99);
    const std::array<Qwen4ImageGrid, 1U> valid_grid = {
        Qwen4ImageGrid{.token_offset = 2, .token_count = 4, .grid_t = 1, .grid_h = 4, .grid_w = 4},
    };
    EXPECT_FALSE(build_qwen4_mrope_plan(bad_tokens, valid_grid, kImagePad).ok());

    // Undersized chunk output buffer.
    std::vector<int32_t> tiny_out(5U, 0);
    EXPECT_EQ(build_prefill_chunk_positions_3d(16, valid_grid, 0, 4, tiny_out),
              WARP_ERR_INVALID_ARG);
}

// ============================================================================
// 3. Hybrid 3-Plane Prefix Cache Snapshot Pool & TSan Tests
// ============================================================================

TEST(Qwen4_35bSnapshotCacheTest, Exact30LPayloadLayoutAndFeasibilityZeroDrift) {
    const auto cfg_res = parse_qwen4_35b_config(make_valid_qwen4_meta(true).dump());
    ASSERT_TRUE(cfg_res.ok()) << cfg_res.error;
    const Qwen4_35bConfig& cfg = *cfg_res.value;

    // Sub-block-snapped 3-plane layout (0 B QSA tail storage).
    const auto lay_res = compute_qwen4_snapshot_layout(cfg);
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const Qwen4SnapshotLayout& lay = *lay_res.value;
    EXPECT_EQ(lay.num_gdn_layers, 30U);
    EXPECT_EQ(lay.gdn_bytes, 65863680ULL);    // Exact 62.8125 MiB (30L FP32 GDN)
    EXPECT_EQ(lay.ple_conv_bytes, 147456ULL); // Exact 144 KiB (4 * 2048 * 9 * 2 B)
    EXPECT_EQ(lay.total_payload_bytes, 65863680ULL + 147456ULL);

    // Locked gdn::gdn_snapshot_pool_slots(max_batch) = max(4, 2*max_batch) & exact 0 B drift
    // with feasibility.cpp's pinned_gdn_snapshot_bytes = gdn_bytes + ple_conv_bytes.
    EXPECT_EQ(gdn::gdn_snapshot_pool_slots(0), 0);
    EXPECT_EQ(gdn::gdn_snapshot_pool_slots(1), 4);
    EXPECT_EQ(gdn::gdn_snapshot_pool_slots(2), 4);
    EXPECT_EQ(gdn::gdn_snapshot_pool_slots(3), 6);
    EXPECT_EQ(gdn::gdn_snapshot_pool_slots(4), 8);

    for (const int max_batch : {1, 2, 3, 4}) {
        const int pool_slots = gdn::gdn_snapshot_pool_slots(max_batch);
        const uint64_t feas_bytes =
            gdn::gdn_snapshot_pinned_bytes(30, pool_slots, cfg.to_gdn_config()) +
            ple::compute_ple_conv_state_bytes(cfg.to_ple_config(),
                                              static_cast<uint32_t>(pool_slots));
        EXPECT_EQ(static_cast<uint64_t>(pool_slots) * lay.total_payload_bytes, feas_bytes);
        EXPECT_EQ(
            compute_effective_snapshot_slots(lay, static_cast<uint32_t>(pool_slots), feas_bytes),
            static_cast<uint32_t>(pool_slots));
        EXPECT_EQ(compute_effective_snapshot_slots(lay, static_cast<uint32_t>(pool_slots),
                                                   feas_bytes - 1ULL),
                  static_cast<uint32_t>(pool_slots) - 1U);
    }
    EXPECT_EQ(compute_effective_snapshot_slots(lay, 4U, 150ULL * kMiB), 2U);
    EXPECT_EQ(compute_effective_snapshot_slots(lay, 4U, 32ULL * kMiB), 0U);
    EXPECT_EQ(compute_effective_snapshot_slots(lay, 0U, 256ULL * kMiB), 0U);
}

TEST(Qwen4_35bSnapshotCacheTest, ThreePlaneLruEvictionOverwriteClearAndMetrics) {
    const Qwen4SnapshotLayout lay = make_small_host_layout();
    Qwen4HostSnapshotCache cache(Qwen4SnapshotPoolConfig{
        .layout = lay,
        .max_snapshot_slots = 2U,
        .max_pinned_ram_budget_bytes = 0ULL,
    });
    EXPECT_EQ(cache.capacity_slots(), 2U);

    auto make_payload = [&](uint8_t tag, std::vector<std::byte>& gdn, std::vector<std::byte>& ple) {
        gdn.assign(static_cast<size_t>(lay.gdn_bytes), static_cast<std::byte>(tag));
        ple.assign(static_cast<size_t>(lay.ple_conv_bytes), static_cast<std::byte>(tag ^ 0x5AU));
    };

    const scheduler::PrefixHash k1{.lo = 101ULL, .hi = 201ULL};
    const scheduler::PrefixHash k2{.lo = 102ULL, .hi = 202ULL};
    const scheduler::PrefixHash k3{.lo = 103ULL, .hi = 203ULL};

    std::vector<std::byte> g1;
    std::vector<std::byte> p1;
    std::vector<std::byte> g2;
    std::vector<std::byte> p2;
    std::vector<std::byte> g3;
    std::vector<std::byte> p3;
    make_payload(0x11U, g1, p1);
    make_payload(0x22U, g2, p2);
    make_payload(0x33U, g3, p3);

    const Qwen4SnapshotMetadata m1{
        .ple_ngram_state = {{100LL, 200LL}},
        .mrope_position_delta = -18,
        .published_tokens = 56,
    };
    const Qwen4SnapshotMetadata m2{
        .ple_ngram_state = {{300LL, 400LL}},
        .mrope_position_delta = -2,
        .published_tokens = 112,
    };
    const Qwen4SnapshotMetadata m3{
        .ple_ngram_state = {{500LL, 600LL}},
        .mrope_position_delta = 0,
        .published_tokens = 168,
    };

    ASSERT_EQ(cache.publish_snapshot(k1, m1, g1, p1), WARP_OK);
    ASSERT_EQ(cache.publish_snapshot(k2, m2, g2, p2), WARP_OK);
    EXPECT_TRUE(cache.has_snapshot(k1));
    EXPECT_TRUE(cache.has_snapshot(k2));

    // Sentinel pre-fill before restore of k1 (promotes k1 to MRU, leaving k2 as LRU victim).
    std::vector<std::byte> out_g(g1.size(), static_cast<std::byte>(0xCDU));
    std::vector<std::byte> out_p(p1.size(), static_cast<std::byte>(0xCDU));
    Qwen4SnapshotMetadata out_meta{};
    ASSERT_EQ(cache.restore_snapshot(k1, out_meta, out_g, out_p), WARP_OK);
    EXPECT_EQ(out_meta, m1);
    EXPECT_EQ(out_g, g1);
    EXPECT_EQ(out_p, p1);

    // Publish k3 -> must evict LRU victim k2 while keeping k1.
    ASSERT_EQ(cache.publish_snapshot(k3, m3, g3, p3), WARP_OK);
    EXPECT_TRUE(cache.has_snapshot(k1));
    EXPECT_FALSE(cache.has_snapshot(k2));
    EXPECT_TRUE(cache.has_snapshot(k3));

    // Overwrite k1 with updated payload & metadata (no extra eviction).
    const Qwen4SnapshotMetadata m1_new{
        .ple_ngram_state = {{777LL, 888LL}},
        .mrope_position_delta = -9,
        .published_tokens = 224,
    };
    ASSERT_EQ(cache.publish_snapshot(k1, m1_new, g2, p2), WARP_OK);
    std::ranges::fill(out_g, static_cast<std::byte>(0xEEU));
    std::ranges::fill(out_p, static_cast<std::byte>(0xEEU));
    ASSERT_EQ(cache.restore_snapshot(k1, out_meta, out_g, out_p), WARP_OK);
    EXPECT_EQ(out_meta, m1_new);
    EXPECT_EQ(out_g, g2);
    EXPECT_EQ(out_p, p2);

    // Miss on evicted k2 resets out_meta cleanly to PLE EOS (248044) + delta 0.
    EXPECT_EQ(cache.restore_snapshot(k2, out_meta, out_g, out_p), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(out_meta, Qwen4SnapshotMetadata::initial(kEosEndOfText));

    // Export metrics to scheduler::EngineMetrics.
    scheduler::EngineMetrics em{};
    cache.fill_gdn_cache_metrics(em);
    EXPECT_EQ(em.gdn_cache.evacuations, 4ULL);
    EXPECT_EQ(em.gdn_cache.restores, 2ULL);
    EXPECT_EQ(em.gdn_cache.live_snapshots, 2ULL);
    EXPECT_EQ(em.gdn_cache.evictions, 1ULL);
    EXPECT_EQ(em.gdn_cache.pinned_bytes, 2ULL * lay.total_payload_bytes);
    EXPECT_EQ(cache.stats().pinned_bytes_capacity, 2ULL * lay.total_payload_bytes);
    EXPECT_EQ(cache.stats().misses, 1ULL);

    // Explicit evict & clear.
    EXPECT_TRUE(cache.evict_key(k3));
    EXPECT_FALSE(cache.evict_key(k3));
    EXPECT_EQ(cache.stats().live_snapshots, 1ULL);
    cache.clear();
    EXPECT_EQ(cache.stats().live_snapshots, 0ULL);
    EXPECT_EQ(cache.stats().pinned_bytes_used, 0ULL);
    EXPECT_FALSE(cache.has_snapshot(k1));
}

TEST(Qwen4_35bSnapshotCacheTest, CapacityZeroDisabledModeAndTransferFailureAtomicity) {
    const Qwen4SnapshotLayout lay = make_small_host_layout();
    Qwen4HostSnapshotCache disabled(Qwen4SnapshotPoolConfig{
        .layout = lay,
        .max_snapshot_slots = 0U,
    });
    const scheduler::PrefixHash k{.lo = 1ULL, .hi = 2ULL};
    const std::vector<std::byte> g(static_cast<size_t>(lay.gdn_bytes), static_cast<std::byte>(1U));
    const std::vector<std::byte> p(static_cast<size_t>(lay.ple_conv_bytes),
                                   static_cast<std::byte>(2U));
    EXPECT_EQ(disabled.publish_snapshot(k, Qwen4SnapshotMetadata::initial(kEosEndOfText), g, p),
              WARP_OK);
    EXPECT_FALSE(disabled.has_snapshot(k));

    std::vector<std::byte> out_g(g.size(), static_cast<std::byte>(0xFFU));
    std::vector<std::byte> out_p(p.size(), static_cast<std::byte>(0xFFU));
    Qwen4SnapshotMetadata out_meta{.ple_ngram_state = {{1LL, 2LL}}, .mrope_position_delta = -7};
    EXPECT_EQ(disabled.restore_snapshot(k, out_meta, out_g, out_p), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(out_meta, Qwen4SnapshotMetadata::initial(kEosEndOfText));
    EXPECT_EQ(disabled.stats().pinned_bytes_used, 0ULL);
    EXPECT_EQ(disabled.stats().pinned_bytes_capacity, 0ULL);

    // Negative red control: injected transfer failure must not leave half-written entries live.
    Qwen4SnapshotIndex idx(lay, 1U);
    EXPECT_EQ(idx.publish_with(k, Qwen4SnapshotMetadata::initial(kEosEndOfText),
                               [](uint32_t) noexcept { return WARP_ERR_CUDA; }),
              WARP_ERR_CUDA);
    EXPECT_FALSE(idx.has_snapshot(k));
    EXPECT_EQ(idx.stats().live_snapshots, 0ULL);

    // Succeed once, then fail on overwrite -> corrupted key must be purged cleanly.
    ASSERT_EQ(idx.publish_with(k, Qwen4SnapshotMetadata::initial(kEosEndOfText),
                               [](uint32_t) noexcept { return WARP_OK; }),
              WARP_OK);
    EXPECT_TRUE(idx.has_snapshot(k));
    EXPECT_EQ(idx.publish_with(k, Qwen4SnapshotMetadata::initial(kEosEndOfText),
                               [](uint32_t) noexcept { return WARP_ERR_CUDA; }),
              WARP_ERR_CUDA);
    EXPECT_FALSE(idx.has_snapshot(k));
    EXPECT_EQ(idx.stats().live_snapshots, 0ULL);
}

TEST(Qwen4_35bSnapshotCacheTest, IdenticalGridCrossImagePrefixHashIsolationAndDirtySlotReset) {
    // Two visually distinct images with IDENTICAL (grid_h, grid_w) and IDENTICAL <|image_pad|>
    // token IDs must hash to distinct PrefixHashes and never cross-contaminate snapshots.
    std::vector<int32_t> tokens(56U, 42);
    tokens[4] = kVisionStart;
    for (size_t i = 5U; i < 29U; ++i) {
        tokens[i] = kImagePad;
    }
    tokens[29] = kVisionEnd;

    const scheduler::MediaSpanDesc img_a{
        .kind = static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8),
        .token_offset = 5,
        .token_count = 24,
        .dim0 = 128U,
        .dim1 = 192U,
        .dim2 = 3U,
        .content_hash_lo = 0x1111222233334444ULL,
        .content_hash_hi = 0x5555666677778888ULL,
    };
    scheduler::MediaSpanDesc img_b = img_a;
    img_b.content_hash_lo = 0xAAAABBBBCCCCDDDDULL;
    img_b.content_hash_hi = 0xEEEEFFFF00001111ULL;

    const scheduler::PrefixHash hash_a = scheduler::hash_prefix_super_block(
        scheduler::PrefixHash{}, tokens, 0, std::span<const scheduler::MediaSpanDesc>(&img_a, 1U));
    const scheduler::PrefixHash hash_b = scheduler::hash_prefix_super_block(
        scheduler::PrefixHash{}, tokens, 0, std::span<const scheduler::MediaSpanDesc>(&img_b, 1U));
    ASSERT_NE(hash_a, hash_b);

    const Qwen4SnapshotLayout lay = make_small_host_layout();
    Qwen4HostSnapshotCache cache(Qwen4SnapshotPoolConfig{.layout = lay, .max_snapshot_slots = 4U});
    const std::vector<std::byte> g_a(static_cast<size_t>(lay.gdn_bytes),
                                     static_cast<std::byte>(0x41U));
    const std::vector<std::byte> p_a(static_cast<size_t>(lay.ple_conv_bytes),
                                     static_cast<std::byte>(0x42U));
    const Qwen4SnapshotMetadata meta_a{
        .ple_ngram_state = {{111LL, 222LL}},
        .mrope_position_delta = -18,
        .published_tokens = 56,
    };
    ASSERT_EQ(cache.publish_snapshot(hash_a, meta_a, g_a, p_a), WARP_OK);
    EXPECT_TRUE(cache.has_snapshot(hash_a));
    EXPECT_FALSE(cache.has_snapshot(hash_b));

    // Dirty slot hitting forced miss on Image B must reset completely to zero-leak initial state.
    Qwen4SlotRecurrentState slot_state{};
    slot_state.restore_from(meta_a);
    EXPECT_TRUE(slot_state.dirty);
    EXPECT_EQ(slot_state.mrope_position_delta, -18);

    std::vector<std::byte> out_g(g_a.size(), static_cast<std::byte>(0x99U));
    std::vector<std::byte> out_p(p_a.size(), static_cast<std::byte>(0x99U));
    Qwen4SnapshotMetadata miss_meta = meta_a;
    EXPECT_EQ(cache.restore_snapshot(hash_b, miss_meta, out_g, out_p), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(miss_meta.ple_ngram_state.prev_tokens,
              (std::array<int64_t, 2U>{kEosEndOfText, kEosEndOfText}));
    EXPECT_EQ(miss_meta.mrope_position_delta, 0);
    EXPECT_EQ(miss_meta.published_tokens, 0);

    slot_state.reset(kEosEndOfText);
    EXPECT_FALSE(slot_state.dirty);
    EXPECT_EQ(slot_state.kv_len, 0);
    EXPECT_EQ(slot_state.mrope_position_delta, 0);
    EXPECT_EQ(slot_state.ple_ngram_state.prev_tokens,
              (std::array<int64_t, 2U>{kEosEndOfText, kEosEndOfText}));
}

TEST(Qwen4_35bSnapshotCacheTest, MultiThreadedTsanStressZeroDataRaces) {
    const Qwen4SnapshotLayout lay = make_small_host_layout();
    Qwen4HostSnapshotCache cache(Qwen4SnapshotPoolConfig{
        .layout = lay,
        .max_snapshot_slots = 8U,
    });

    constexpr int kNumThreads = 4;
    constexpr int kItersPerThread = 250;
    std::atomic<int> integrity_failures{0};

    std::vector<std::jthread> workers;
    workers.reserve(kNumThreads);
    for (int tid = 0; tid < kNumThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<std::byte> src_g(static_cast<size_t>(lay.gdn_bytes));
            std::vector<std::byte> src_p(static_cast<size_t>(lay.ple_conv_bytes));
            std::vector<std::byte> dst_g(static_cast<size_t>(lay.gdn_bytes));
            std::vector<std::byte> dst_p(static_cast<size_t>(lay.ple_conv_bytes));

            for (int iter = 0; iter < kItersPerThread; ++iter) {
                const uint64_t bucket = static_cast<uint64_t>((iter + (tid * 3)) % 16);
                const scheduler::PrefixHash key{
                    .lo = 0x1000ULL + bucket,
                    .hi = 0x2000ULL + bucket,
                };
                const auto tag = static_cast<uint8_t>((bucket + 1U) & 0xFFU);
                std::ranges::fill(src_g, static_cast<std::byte>(tag));
                std::ranges::fill(src_p, static_cast<std::byte>(tag ^ 0x3CU));

                const Qwen4SnapshotMetadata pub_meta{
                    .ple_ngram_state = {{static_cast<int64_t>(tag), static_cast<int64_t>(tag + 1)}},
                    .mrope_position_delta = -static_cast<int32_t>(tag),
                    .published_tokens = static_cast<int32_t>(tag) * 56,
                };

                if (cache.publish_snapshot(key, pub_meta, src_g, src_p) != WARP_OK) {
                    integrity_failures.fetch_add(1, std::memory_order_relaxed);
                }

                (void)cache.has_snapshot(key);

                Qwen4SnapshotMetadata got_meta{};
                if (cache.restore_snapshot(key, got_meta, dst_g, dst_p) == WARP_OK) {
                    const auto got_tag = static_cast<uint8_t>(got_meta.published_tokens / 56);
                    const bool g_ok = std::ranges::all_of(dst_g, [got_tag](std::byte b) noexcept {
                        return b == static_cast<std::byte>(got_tag);
                    });
                    const bool p_ok = std::ranges::all_of(dst_p, [got_tag](std::byte b) noexcept {
                        return b == static_cast<std::byte>(got_tag ^ 0x3CU);
                    });
                    if (!g_ok || !p_ok ||
                        got_meta.mrope_position_delta != -static_cast<int32_t>(got_tag)) {
                        integrity_failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                if ((iter % 17) == 0) {
                    (void)cache.evict_key(scheduler::PrefixHash{
                        .lo = 0x1000ULL + ((bucket + 7ULL) % 16ULL),
                        .hi = 0x2000ULL + ((bucket + 7ULL) % 16ULL),
                    });
                }
                if ((iter % 97) == 0 && tid == 0) {
                    cache.clear();
                }

                scheduler::EngineMetrics em{};
                cache.fill_gdn_cache_metrics(em);
                if (em.gdn_cache.live_snapshots > cache.capacity_slots()) {
                    integrity_failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    workers.clear();

    EXPECT_EQ(integrity_failures.load(std::memory_order_relaxed), 0);
    const Qwen4SnapshotStats st = cache.stats();
    EXPECT_EQ(st.snapshots_published, static_cast<uint64_t>(kNumThreads * kItersPerThread));
    EXPECT_LE(st.live_snapshots, cache.capacity_slots());
    EXPECT_EQ(st.pinned_bytes_used, st.live_snapshots * lay.total_payload_bytes);
}

} // namespace
} // namespace warp::models::qwen4_35b
