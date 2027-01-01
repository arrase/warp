#include "warp/ple/ple_types.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_verify.hpp"
#include "warp_convert_test_helpers.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

constexpr uint32_t kTinyQwenLayers = 6U;
constexpr uint32_t kTinyHidden = 256U;
constexpr uint32_t kTinyVocab = 256U;
constexpr uint32_t kTinyDflashLayers = 5U;
constexpr uint32_t kTinyDflashInter = 256U;
constexpr uint32_t kTinyDflashHeads = 2U;
constexpr uint32_t kTinyDflashKvHeads = 1U;
constexpr uint32_t kTinyDflashHeadDim = 128U;
constexpr uint32_t kTinyDflashWindow = 2048U;
constexpr uint32_t kTinySelectorRank = 256U;
constexpr uint32_t kTinyMaskTokenId = 250U;

SyntheticTensor make_i64_tensor(std::string name, std::vector<int64_t> values) {
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::I64;
    t.shape = {values.size()};
    t.raw_bytes.resize(values.size() * sizeof(int64_t));
    std::memcpy(t.raw_bytes.data(), values.data(), t.raw_bytes.size());
    return t;
}

std::vector<SyntheticTensor> build_tiny_qwen4_tensors() {
    constexpr uint64_t kHcCount = 4ULL;
    constexpr uint64_t kHcHidden = kHcCount * kTinyHidden;
    constexpr uint64_t kHcLowrank = 64ULL;
    constexpr uint64_t kNumExperts = 2ULL;
    constexpr uint64_t kMoeInter = 256ULL;
    constexpr uint64_t kPleEmbedDim = 512ULL;
    constexpr uint64_t kPleRows = 16ULL;

    const std::string pfx = "model.language_model.";
    std::vector<SyntheticTensor> tensors;
    tensors.push_back(
        make_bf16_tensor(pfx + "embed_tokens.weight", {kTinyVocab, kTinyHidden}, 1U));

    for (uint32_t l = 0U; l < kTinyQwenLayers; ++l) {
        const std::string lp = std::format("{}layers.{}.", pfx, l);
        const uint64_t s = 100ULL + (static_cast<uint64_t>(l) * 50ULL);

        if (l == 1U) {
            tensors.push_back(
                make_bf16_tensor(lp + "ple.key_proj.weight", {kHcHidden, kPleEmbedDim}, s + 1U));
            tensors.push_back(make_bf16_tensor(lp + "ple.value_proj.weight",
                                               {kTinyHidden, kPleEmbedDim}, s + 2U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_key.weight", {kHcHidden}, s + 3U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_query.weight", {kHcHidden}, s + 4U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_conv.weight", {kHcHidden}, s + 5U));
            tensors.push_back(
                make_bf16_tensor(lp + "ple.conv1d.weight", {kHcHidden, 1ULL, 4ULL}, s + 6U));
            tensors.push_back(
                make_i64_tensor(lp + "ple.ple_embedding.layer_multipliers", {101LL, 203LL, 305LL}));
            tensors.push_back(make_i64_tensor(lp + "ple.ple_embedding.ngram_heads_offsets",
                                              {0LL, 4LL, 8LL, 12LL}));
            tensors.push_back(make_i64_tensor(lp + "ple.ple_embedding.ngram_heads_vocab_sizes",
                                              {4LL, 4LL, 4LL, 4LL}));
            tensors.push_back(make_bf16_tensor(lp + "ple.ple_embedding.ngram_embedding.weight",
                                               {kPleRows, ple::kPleRowDim}, s + 7U));
        }

        for (const std::string_view hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
            const std::string hcp = lp + std::string(hc);
            tensors.push_back(make_bf16_tensor(hcp + "hc_norm.weight", {kHcHidden}, s + 10U));
            tensors.push_back(make_bf16_tensor(hcp + "input_mix_weight_down.weight",
                                               {kHcLowrank, kHcHidden}, s + 11U));
            tensors.push_back(make_bf16_tensor(hcp + "input_mix_weight_up.weight",
                                               {kHcHidden, kHcLowrank}, s + 12U));
            tensors.push_back(make_bf16_tensor(hcp + "block_inject_weight.weight",
                                               {kHcCount, kHcHidden}, s + 13U));
        }

        if (l + 1U < kTinyQwenLayers) {
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.in_proj_qkv.weight",
                                               {256ULL, kTinyHidden}, s + 20U));
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.in_proj_z.weight",
                                               {128ULL, kTinyHidden}, s + 21U));
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.in_proj_a.weight",
                                               {8ULL, kTinyHidden}, s + 22U));
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.in_proj_b.weight",
                                               {8ULL, kTinyHidden}, s + 23U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.conv1d.weight", {256ULL, 1ULL, 4ULL}, s + 24U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.A_log", {8ULL}, s + 25U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.dt_bias", {8ULL}, s + 26U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.norm.weight", {64ULL}, s + 27U));
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.out_proj.weight",
                                               {kTinyHidden, 128ULL}, s + 28U));
        } else {
            tensors.push_back(make_bf16_tensor(lp + "self_attn.q_proj.weight",
                                               {512ULL, kTinyHidden}, s + 20U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.k_proj.weight",
                                               {64ULL, kTinyHidden}, s + 21U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.v_proj.weight",
                                               {64ULL, kTinyHidden}, s + 22U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.q_norm.weight", {64ULL}, s + 23U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.k_norm.weight", {64ULL}, s + 24U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.o_proj.weight",
                                               {kTinyHidden, 256ULL}, s + 25U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.indexer.index_qk_proj.weight",
                                               {160ULL, kTinyHidden}, s + 26U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.indexer.q_layernorm.weight", {32ULL}, s + 27U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.indexer.k_layernorm.weight", {32ULL}, s + 28U));
        }

        tensors.push_back(
            make_bf16_tensor(lp + "mlp.gate.weight", {kNumExperts, kTinyHidden}, s + 30U));
        tensors.push_back(
            make_bf16_tensor(lp + "mlp.shared_expert_gate.weight", {1ULL, kTinyHidden}, s + 31U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.gate_proj.weight",
                                           {kMoeInter, kTinyHidden}, s + 32U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.up_proj.weight",
                                           {kMoeInter, kTinyHidden}, s + 33U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.down_proj.weight",
                                           {kTinyHidden, kMoeInter}, s + 34U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.experts.gate_up_proj",
                                           {kNumExperts, kMoeInter * 2ULL, kTinyHidden}, s + 35U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.experts.down_proj",
                                           {kNumExperts, kTinyHidden, kMoeInter}, s + 36U));
    }

    tensors.push_back(
        make_bf16_tensor(pfx + "hyper_connection_mixer.hc_norm.weight", {kHcHidden}, 900U));
    tensors.push_back(make_bf16_tensor(pfx + "hyper_connection_mixer.input_mix_weight_down.weight",
                                       {kHcLowrank, kHcHidden}, 901U));
    tensors.push_back(make_bf16_tensor(pfx + "hyper_connection_mixer.input_mix_weight_up.weight",
                                       {kHcHidden, kHcLowrank}, 902U));
    tensors.push_back(make_bf16_tensor("lm_head.weight", {kTinyVocab, kTinyHidden}, 903U));
    return tensors;
}

void write_tiny_qwen4_checkpoint(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    nlohmann::json layer_types = nlohmann::json::array();
    for (uint32_t l = 0U; l < kTinyQwenLayers; ++l) {
        layer_types.push_back((l + 1U < kTinyQwenLayers) ? "linear_attention" : "full_attention");
    }
    const nlohmann::json config{
        {"model_type", "qwen4_moe"},
        {"tie_word_embeddings", false},
        {"text_config",
         {
             {"model_type", "qwen4_moe_text"},
             {"num_hidden_layers", kTinyQwenLayers},
             {"hidden_size", kTinyHidden},
             {"vocab_size", kTinyVocab},
             {"num_attention_heads", 4},
             {"num_key_value_heads", 1},
             {"head_dim", 64},
             {"hc_count", 4},
             {"hc_lowrank", 64},
             {"indexer_n_heads", 4},
             {"indexer_kv_heads", 1},
             {"indexer_head_dim", 32},
             {"indexer_compress_ratio", 4},
             {"indexer_budget", 2048},
             {"linear_num_key_heads", 4},
             {"linear_num_value_heads", 8},
             {"linear_key_head_dim", 32},
             {"linear_value_head_dim", 32},
             {"linear_conv_kernel_dim", 4},
             {"num_experts", 2},
             {"num_experts_per_tok", 1},
             {"moe_intermediate_size", 256},
             {"shared_expert_intermediate_size", 256},
             {"layer_types", std::move(layer_types)},
             {"ple_layer_ids", nlohmann::json::array({2})},
             {"ple_embed_dim", 512},
             {"ple_conv_kernel_size", 4},
             {"ngram_size", 3},
             {"heads_per_ngram", 2},
             {"ngram_vocab_size_base", 32},
             {"make_ngram_vocab_size_divisible_by", 16},
             {"eos_token_id", 255},
             {"tie_word_embeddings", false},
         }},
    };
    write_text_file(dir / "config.json", config.dump(2));
    write_text_file(dir / "tiktoken.model", "IQ== 0\nIg== 1\nIw== 2\nJA== 3\n");
    write_text_file(dir / "tokenizer_config.json", R"({"tokenizer_class":"Qwen4Tokenizer"})");
    write_text_file(dir / "generation_config.json", R"({"eos_token_id":[255]})");
    write_safetensors_file(dir / "model.safetensors", build_tiny_qwen4_tensors());
}

std::vector<SyntheticTensor> build_tiny_dflash2_tensors(std::string_view src_prefix = "") {
    constexpr uint64_t kQDim = static_cast<uint64_t>(kTinyDflashHeads) * kTinyDflashHeadDim;
    constexpr uint64_t kKvDim = static_cast<uint64_t>(kTinyDflashKvHeads) * kTinyDflashHeadDim;
    constexpr uint64_t kConvRows = 4ULL;
    constexpr uint64_t kConvProjRows = kConvRows * (kTinyHidden / 16ULL);
    constexpr uint64_t kFcCols = 5ULL * kTinyHidden;

    const std::string pfx(src_prefix);
    std::vector<SyntheticTensor> tensors;
    tensors.reserve(81U);

    tensors.push_back(make_bf16_tensor(pfx + "fc.weight", {kTinyHidden, kFcCols}, 1000U));
    tensors.push_back(make_bf16_tensor(pfx + "hidden_norm.weight", {kTinyHidden}, 1001U));
    tensors.push_back(make_bf16_tensor(pfx + "norm.weight", {kTinyHidden}, 1002U));
    tensors.push_back(make_bf16_tensor(pfx + "candidate_selector.hidden_projection.weight",
                                       {kTinySelectorRank, kTinyHidden}, 1003U));
    tensors.push_back(make_bf16_tensor(pfx + "candidate_selector.predecessor_codebook",
                                       {kTinyVocab, kTinySelectorRank}, 1004U));
    tensors.push_back(make_bf16_tensor(pfx + "candidate_selector.successor_codebook",
                                       {kTinyVocab, kTinySelectorRank}, 1005U));

    for (uint32_t i = 0U; i < kTinyDflashLayers; ++i) {
        const std::string lp = std::format("{}layers.{}.", pfx, i);
        const uint64_t s = 1100ULL + (static_cast<uint64_t>(i) * 30ULL);

        tensors.push_back(make_bf16_tensor(lp + "input_layernorm.weight", {kTinyHidden}, s + 0U));
        tensors.push_back(
            make_bf16_tensor(lp + "post_attention_layernorm.weight", {kTinyHidden}, s + 1U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.q_proj.weight", {kQDim, kTinyHidden}, s + 2U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.k_proj.weight", {kKvDim, kTinyHidden}, s + 3U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.v_proj.weight", {kKvDim, kTinyHidden}, s + 4U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.o_proj.weight", {kTinyHidden, kQDim}, s + 5U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.q_norm.weight", {kTinyDflashHeadDim}, s + 6U));
        tensors.push_back(
            make_bf16_tensor(lp + "self_attn.k_norm.weight", {kTinyDflashHeadDim}, s + 7U));
        tensors.push_back(
            make_bf16_tensor(lp + "mlp.gate_proj.weight", {kTinyDflashInter, kTinyHidden}, s + 8U));
        tensors.push_back(
            make_bf16_tensor(lp + "mlp.up_proj.weight", {kTinyDflashInter, kTinyHidden}, s + 9U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.down_proj.weight",
                                           {kTinyHidden, kTinyDflashInter}, s + 10U));
        tensors.push_back(make_bf16_tensor(lp + "attention_conv.base_kernel",
                                           {2ULL, 2ULL, kTinyHidden}, s + 11U));
        tensors.push_back(make_bf16_tensor(lp + "attention_conv.kernel_projection.weight",
                                           {kConvProjRows, kTinyHidden}, s + 12U));
        tensors.push_back(
            make_bf16_tensor(lp + "mlp_conv.base_kernel", {2ULL, 2ULL, kTinyHidden}, s + 13U));
        tensors.push_back(make_bf16_tensor(lp + "mlp_conv.kernel_projection.weight",
                                           {kConvProjRows, kTinyHidden}, s + 14U));
    }
    return tensors;
}

nlohmann::json make_tiny_dflash2_config(bool is_causal = true, bool nested_rope_only = false) {
    nlohmann::json cfg{
        {"architectures", nlohmann::json::array({"DFlash2DraftModel"})},
        {"model_type", "qwen3"},
        {"num_hidden_layers", kTinyDflashLayers},
        {"hidden_size", kTinyHidden},
        {"intermediate_size", kTinyDflashInter},
        {"vocab_size", kTinyVocab},
        {"draft_vocab_size", kTinyVocab},
        {"num_attention_heads", kTinyDflashHeads},
        {"num_key_value_heads", kTinyDflashKvHeads},
        {"head_dim", kTinyDflashHeadDim},
        {"sliding_window", kTinyDflashWindow},
        {"layer_types", nlohmann::json::array({"sliding_attention", "sliding_attention",
                                               "sliding_attention", "sliding_attention",
                                               "sliding_attention"})},
        {"hidden_act", "silu"},
        {"rms_norm_eps", 1.0e-6},
        {"use_gemma_norm", false},
        {"has_embed_tokens", false},
        {"is_causal", is_causal},
        {"block_size", 8},
        {"rope_parameters",
         {
             {"rope_theta", 10000000.0},
             {"partial_rotary_factor", 1.0},
             {"rope_type", "default"},
         }},
        {"dflash_config",
         {
             {"block_size", 8},
             {"target_layer_ids", nlohmann::json::array({0, 1, 2, 3, 4})},
             {"mask_token_id", kTinyMaskTokenId},
             {"conv_kernel_size", 2},
             {"conv_group_size", 16},
             {"selector_rank", kTinySelectorRank},
             {"selector_top_k", 16},
             {"output_multiplier", 1.0},
             {"final_logit_softcapping", nullptr},
         }},
    };
    if (!nested_rope_only) {
        cfg["rope_theta"] = 10000000.0;
        cfg["partial_rotary_factor"] = 1.0;
    }
    return cfg;
}

void write_tiny_dflash2_checkpoint(const std::filesystem::path& dir, const nlohmann::json& cfg,
                                   std::span<const SyntheticTensor> tensors) {
    std::filesystem::create_directories(dir);
    write_text_file(dir / "config.json", cfg.dump(2));
    write_safetensors_file(dir / "model.safetensors", tensors);
}

std::string serialize_meta_converged(nlohmann::json meta_json) {
    uint64_t meta_size = 0ULL;
    std::string text;
    for (int iter = 0; iter < 8; ++iter) {
        meta_json["footprint"]["meta"] = meta_size;
        text = meta_json.dump(2) + "\n";
        if (text.size() == meta_size) {
            return text;
        }
        meta_size = text.size();
    }
    return text;
}

void rewrite_warp_replacing_section(const std::filesystem::path& src_path,
                                    const std::filesystem::path& dst_path,
                                    std::string_view target_section,
                                    std::span<const std::byte> replacement) {
    auto wf_res = WarpFile::open(src_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    std::optional<std::string> synced_meta;
    if (target_section != "meta" && wf.find_section("meta") != nullptr) {
        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        nlohmann::json meta_json = nlohmann::json::parse(*meta_text.value);
        meta_json["footprint"][std::string(target_section)] =
            static_cast<uint64_t>(replacement.size());
        synced_meta = serialize_meta_converged(std::move(meta_json));
    }

    auto writer_res = WarpWriter::create(dst_path, static_cast<WarpArchId>(wf.header().arch_id));
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    for (const SectionEntry& sec : wf.sections()) {
        const std::string_view name = section_entry_name(sec);
        if (name == target_section) {
            auto w = writer.write_section(name, sec.alignment, replacement);
            ASSERT_TRUE(w.ok()) << w.error;
        } else if (name == "meta" && synced_meta.has_value()) {
            auto w = writer.write_section(name, sec.alignment,
                                          std::as_bytes(std::span<const char>(*synced_meta)));
            ASSERT_TRUE(w.ok()) << w.error;
        } else {
            auto bytes = wf.read_section_bytes(name);
            ASSERT_TRUE(bytes.ok()) << bytes.error;
            auto w = writer.write_section(name, sec.alignment, *bytes.value);
            ASSERT_TRUE(w.ok()) << w.error;
        }
    }
    auto fin = writer.finalize();
    ASSERT_TRUE(fin.ok()) << fin.error;
}

TEST(Dflash2FormatTest, CliParsesDflash2FlagsAndRejectsInvalidCodec) {
    const std::array<std::string_view, 11> args{
        "--input",         "/tmp/qwen4",       "--output",
        "/tmp/qwen4.warp", "--drafter-dir",    "/tmp/dflash2",
        "--drafter-vocab", "/tmp/short.txt",   "--dflash2-codec",
        "fp8",             "--dflash2-fuse-qkv",
    };
    const ConvertCliParseResult res = parse_convert_cli_args(args);
    ASSERT_TRUE(res.ok()) << res.error;
    EXPECT_EQ(res.options.convert.drafter_vocab_path, "/tmp/short.txt");
    EXPECT_EQ(res.options.convert.dflash2_body_codec, Dflash2BodyCodec::Fp8);
    EXPECT_TRUE(res.options.convert.dflash2_fuse_qkv);
    EXPECT_NE(convert_cli_usage().find("--drafter-vocab"), std::string_view::npos);
    EXPECT_NE(convert_cli_usage().find("--dflash2-codec"), std::string_view::npos);

    const std::array<std::string_view, 7> default_args{
        "--input", "/tmp/qwen4", "--output", "/tmp/qwen4.warp", "--dflash2-codec", "nvfp4",
        "--no-dflash2-fuse-qkv",
    };
    const ConvertCliParseResult def_res = parse_convert_cli_args(default_args);
    ASSERT_TRUE(def_res.ok()) << def_res.error;
    EXPECT_EQ(def_res.options.convert.dflash2_body_codec, Dflash2BodyCodec::Nvfp4Planes);
    EXPECT_FALSE(def_res.options.convert.dflash2_fuse_qkv);

    const std::array<std::string_view, 6> bad_args{
        "--input", "/tmp/qwen4", "--output", "/tmp/qwen4.warp", "--dflash2-codec", "int4",
    };
    EXPECT_FALSE(parse_convert_cli_args(bad_args).ok());
    EXPECT_EQ(parse_dflash2_body_codec("nvfp4"), Dflash2BodyCodec::Nvfp4Planes);
    EXPECT_EQ(parse_dflash2_body_codec("fp8"), Dflash2BodyCodec::Fp8);
    EXPECT_EQ(parse_dflash2_body_codec("mxfp8"), std::nullopt);
}

TEST(Dflash2FormatTest, EndToEndNvfp4AndFp8ConversionAndVerification) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto qwen_dir = tmp.path / "tiny_qwen4";
    write_tiny_qwen4_checkpoint(qwen_dir);

    const auto dflash_dir = tmp.path / "models--RadixArk--Qwen4-35B-A3B-Dflash2" / "snapshots" /
                            "162f0a55c9d0649a";
    const std::vector<SyntheticTensor> dflash_tensors = build_tiny_dflash2_tensors();
    ASSERT_EQ(dflash_tensors.size(), 81U);
    write_tiny_dflash2_checkpoint(dflash_dir, make_tiny_dflash2_config(true, false),
                                  dflash_tensors);

    // Custom shortlist file with parenthesized (n_vocab=...) comment and 24 unsorted IDs (>= 16).
    const auto vocab_file = tmp.path / "shortlist.txt";
    write_text_file(vocab_file, "# Qwen4 DFlash 2 shortlist (n_vocab=256):\n"
                                "250 12 7 0 199 3 15 88 # anchor & common tokens\n"
                                "42 99 128 255 1 2 4 5\n"
                                "6 8 9 10 11 13 14 16\n");

    // 1. NVFP4_PLANES body codec + fused gate_up + custom --drafter-vocab.
    {
        const auto out_warp = tmp.path / "qwen4_dflash2_nvfp4.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = dflash_dir;
        opts.drafter_vocab_path = vocab_file.string();
        opts.dflash2_body_codec = Dflash2BodyCodec::Nvfp4Planes;
        opts.fuse_gate_up = true;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(conv.ok()) << conv.error;

        const VerifyReport quick = verify_warp_file(out_warp, VerifyOptions{.quick = true});
        ASSERT_TRUE(quick.valid) << verify_report_to_text(quick);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;

        const SectionEntry* vocab_sec = wf.find_section(kSectionDrafterVocab);
        const SectionEntry* dflash_sec = wf.find_section(kSectionDrafterDflash2);
        const SectionEntry* emb_sec = wf.find_section("embeddings");
        ASSERT_NE(vocab_sec, nullptr);
        ASSERT_NE(dflash_sec, nullptr);
        ASSERT_NE(emb_sec, nullptr);
        EXPECT_EQ(vocab_sec->alignment, kWarpAlign4K);
        EXPECT_EQ(dflash_sec->alignment, kWarpAlign2M);
        EXPECT_LT(vocab_sec->offset, emb_sec->offset);

        // Verify drafter/vocab binary header and sorted unique token IDs.
        auto vocab_bytes = wf.read_section_bytes(kSectionDrafterVocab);
        ASSERT_TRUE(vocab_bytes.ok()) << vocab_bytes.error;
        ASSERT_EQ(vocab_bytes.value->size(), sizeof(Dflash2VocabHeader) + (24U * sizeof(uint32_t)));
        Dflash2VocabHeader vhdr{};
        std::memcpy(&vhdr, vocab_bytes.value->data(), sizeof(vhdr));
        EXPECT_EQ(vhdr.magic, kDflash2VocabMagic);
        EXPECT_EQ(vhdr.version, kDflash2VocabVersion);
        EXPECT_EQ(vhdr.vocab_size, kTinyVocab);
        EXPECT_EQ(vhdr.shortlist_count, 24U);
        EXPECT_EQ(vhdr.ctx_ring_rows, kDflash2CtxRingRows);
        EXPECT_EQ(vhdr.padded_rows, 1152U);
        EXPECT_EQ(vhdr.reserved, 0U);

        const std::array<uint32_t, 24> expected_ids{
            0U,  1U,  2U,  3U,  4U,  5U,  6U,  7U,  8U,   9U,   10U,  11U,
            12U, 13U, 14U, 15U, 16U, 42U, 88U, 99U, 128U, 199U, 250U, 255U,
        };
        for (size_t i = 0U; i < expected_ids.size(); ++i) {
            uint32_t got = 0U;
            std::memcpy(&got,
                        vocab_bytes.value->data() + sizeof(Dflash2VocabHeader) +
                            (i * sizeof(uint32_t)),
                        sizeof(got));
            EXPECT_EQ(got, expected_ids[i]) << "at index " << i;
        }

        // Verify meta.drafter, capabilities, and footprint.
        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("dflash").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("mtp").get<bool>());
        EXPECT_EQ(meta.at("footprint").at(std::string(kSectionDrafterVocab)).get<uint64_t>(),
                  vocab_sec->size);
        EXPECT_EQ(meta.at("footprint").at(std::string(kSectionDrafterDflash2)).get<uint64_t>(),
                  dflash_sec->size);

        const nlohmann::json& dr = meta.at("drafter");
        EXPECT_EQ(dr.at("type").get<std::string>(), "dflash2");
        EXPECT_EQ(dr.at("block_size").get<uint32_t>(), 8U);
        EXPECT_TRUE(dr.at("is_causal").get<bool>());
        EXPECT_EQ(dr.at("sliding_window").get<uint32_t>(), kTinyDflashWindow);
        EXPECT_EQ(dr.at("num_layers").get<uint32_t>(), kTinyDflashLayers);
        EXPECT_EQ(dr.at("num_heads").get<uint32_t>(), kTinyDflashHeads);
        EXPECT_EQ(dr.at("num_kv_heads").get<uint32_t>(), kTinyDflashKvHeads);
        EXPECT_EQ(dr.at("head_dim").get<uint32_t>(), kTinyDflashHeadDim);
        EXPECT_EQ(dr.at("intermediate_size").get<uint32_t>(), kTinyDflashInter);
        EXPECT_DOUBLE_EQ(dr.at("rms_norm_eps").get<double>(), 1.0e-6);
        EXPECT_FALSE(dr.at("use_gemma_norm").get<bool>());
        EXPECT_DOUBLE_EQ(dr.at("rope_theta").get<double>(), 10000000.0);
        EXPECT_DOUBLE_EQ(dr.at("partial_rotary_factor").get<double>(), 1.0);
        EXPECT_EQ(dr.at("mask_token_id").get<uint32_t>(), kTinyMaskTokenId);
        EXPECT_EQ(dr.at("target_layer_ids"), nlohmann::json::array({0, 1, 2, 3, 4}));
        EXPECT_EQ(dr.at("conv_kernel_size").get<uint32_t>(), 2U);
        EXPECT_EQ(dr.at("conv_group_size").get<uint32_t>(), 16U);
        EXPECT_EQ(dr.at("selector_rank").get<uint32_t>(), kTinySelectorRank);
        EXPECT_EQ(dr.at("selector_top_k").get<uint32_t>(), 16U);
        EXPECT_EQ(dr.at("vocab_shortlist_size").get<uint32_t>(), 24U);
        EXPECT_EQ(dr.at("ctx_ring_rows").get<uint32_t>(), kDflash2CtxRingRows);
        EXPECT_EQ(dr.at("padded_head_rows").get<uint32_t>(), 1152U);
        EXPECT_EQ(dr.at("body_codec").get<std::string>(), "NVFP4_PLANES");
        EXPECT_EQ(dr.at("drafter_repo").get<std::string>(), "RadixArk/Qwen4-35B-A3B-Dflash2");
        EXPECT_EQ(dr.at("drafter_revision").get<std::string>(), "162f0a55c9d0649a");

        const uint64_t expected_pinned =
            2ULL * kTinyVocab * kTinySelectorRank * sizeof(uint16_t);
        const uint64_t expected_base = 2ULL * 24ULL * kTinySelectorRank * sizeof(uint16_t);
        const uint64_t expected_ring = static_cast<uint64_t>(kTinyDflashLayers) * 2ULL *
                                       (kTinyDflashWindow + kDflash2RingSlack) *
                                       kTinyDflashKvHeads * kTinyDflashHeadDim * sizeof(uint16_t);
        EXPECT_EQ(dr.at("pinned_codebook_bytes").get<uint64_t>(), expected_pinned);
        EXPECT_EQ(dr.at("vram_base_codebook_bytes").get<uint64_t>(), expected_base);
        EXPECT_EQ(dr.at("vram_slot_ring_bytes").get<uint64_t>(), expected_ring);
        const uint64_t vram_body = dr.at("vram_body_bytes").get<uint64_t>();
        EXPECT_EQ(vram_body % kWarpAlign4K, 0ULL);
        EXPECT_EQ(vram_body + expected_pinned, dflash_sec->size);

        // Verify tensors.index entries & calibration/quantization coverage.
        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;
        const WarpTensorDesc* fc = idx.find("drafter.dflash2.fc.weight");
        ASSERT_NE(fc, nullptr);
        EXPECT_EQ(fc->codec, WarpCodec::NVFP4_PLANES);
        EXPECT_GT(fc->global_scale, 0.0F);
        const WarpTensorDesc* gu0 = idx.find("drafter.dflash2.layers.0.mlp.gate_up_proj.weight");
        ASSERT_NE(gu0, nullptr);
        EXPECT_EQ(gu0->codec, WarpCodec::NVFP4_PLANES);
        EXPECT_EQ(gu0->fused_slices.size(), 2U);
        const WarpTensorDesc* attn_bk0 =
            idx.find("drafter.dflash2.layers.0.attention_conv.base_kernel");
        ASSERT_NE(attn_bk0, nullptr);
        EXPECT_EQ(attn_bk0->shape, (std::vector<uint64_t>{2ULL, 2ULL, kTinyHidden}));
        const WarpTensorDesc* pred =
            idx.find("drafter.dflash2.candidate_selector.predecessor_codebook");
        const WarpTensorDesc* succ =
            idx.find("drafter.dflash2.candidate_selector.successor_codebook");
        ASSERT_NE(pred, nullptr);
        ASSERT_NE(succ, nullptr);
        EXPECT_EQ(pred->codec, WarpCodec::BF16);
        EXPECT_EQ(succ->codec, WarpCodec::BF16);
        EXPECT_EQ(pred->data_offset, vram_body);
        EXPECT_EQ(succ->data_offset, pred->data_offset + pred->data_size);
        EXPECT_EQ(succ->data_offset + succ->data_size, dflash_sec->size);
        EXPECT_NE(std::ranges::find(mock.calibrated_names, "drafter.dflash2.fc.weight"),
                  mock.calibrated_names.end());
        EXPECT_NE(std::ranges::find(mock.quantized_names, "drafter.dflash2.fc.weight"),
                  mock.quantized_names.end());
    }

    // 2. FP8 body codec + unfused gate/up (exact 81 tensors) + omitted --drafter-vocab fallback.
    {
        const auto out_warp = tmp.path / "qwen4_dflash2_fp8.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = dflash_dir;
        opts.dflash2_body_codec = Dflash2BodyCodec::Fp8;
        opts.fuse_gate_up = false;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(conv.ok()) << conv.error;

        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        const nlohmann::json meta = nlohmann::json::parse(*wf.read_section_text("meta").value);
        EXPECT_EQ(meta.at("drafter").at("body_codec").get<std::string>(), "FP8");
        EXPECT_EQ(meta.at("drafter").at("vocab_shortlist_size").get<uint32_t>(), kTinyVocab);
        EXPECT_EQ(meta.at("drafter").at("padded_head_rows").get<uint32_t>(), 1280U);

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        size_t dflash_total = 0U;
        size_t dflash_fp8 = 0U;
        size_t dflash_bf16 = 0U;
        for (const WarpTensorDesc& d : idx_res.value->tensors) {
            if (d.section != kSectionDrafterDflash2) {
                continue;
            }
            ++dflash_total;
            if (d.codec == WarpCodec::FP8) {
                ++dflash_fp8;
                EXPECT_GT(d.global_scale, 0.0F);
            } else if (d.codec == WarpCodec::BF16) {
                ++dflash_bf16;
            }
        }
        EXPECT_EQ(dflash_total, 81U);
        EXPECT_EQ(dflash_fp8, 36U);
        EXPECT_EQ(dflash_bf16, 45U);
    }

    // 3. Fused QKV + is_causal=false + nested rope_parameters.rope_theta only + model. prefix.
    {
        const auto prefixed_dir = tmp.path / "dflash2_prefixed_noncausal";
        write_tiny_dflash2_checkpoint(prefixed_dir, make_tiny_dflash2_config(false, true),
                                      build_tiny_dflash2_tensors("model."));

        const auto out_warp = tmp.path / "qwen4_dflash2_fused_qkv.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = prefixed_dir;
        opts.dflash2_body_codec = Dflash2BodyCodec::Nvfp4Planes;
        opts.dflash2_fuse_qkv = true;
        opts.fuse_gate_up = true;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(conv.ok()) << conv.error;
        const VerifyReport full = verify_warp_file(out_warp, VerifyOptions{.quick = false});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok());
        const nlohmann::json meta =
            nlohmann::json::parse(*wf_res.value->read_section_text("meta").value);
        EXPECT_FALSE(meta.at("drafter").at("is_causal").get<bool>());
        EXPECT_TRUE(meta.at("drafter").at("fused_qkv").get<bool>());
        auto idx_res = wf_res.value->load_tensor_index();
        ASSERT_TRUE(idx_res.ok());
        const WarpTensorDesc* qkv0 =
            idx_res.value->find("drafter.dflash2.layers.0.self_attn.qkv_proj.weight");
        ASSERT_NE(qkv0, nullptr);
        EXPECT_EQ(qkv0->fused_slices.size(), 3U);
    }
}

TEST(Dflash2FormatTest, ConvertNegativeControlsRejectInvalidConfigVocabAndWeights) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto qwen_dir = tmp.path / "tiny_qwen4_neg";
    write_tiny_qwen4_checkpoint(qwen_dir);

    const std::vector<SyntheticTensor> base_tensors = build_tiny_dflash2_tensors();
    const nlohmann::json base_cfg = make_tiny_dflash2_config();

    auto run_bad_cfg = [&](std::string_view tag, std::string_view expected_substr,
                           const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = base_cfg;
        mut(cfg);
        const auto dir = tmp.path / ("bad_cfg_" + std::string(tag));
        write_tiny_dflash2_checkpoint(dir, cfg, base_tensors);
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = tmp.path / ("bad_cfg_" + std::string(tag) + ".warp");
        opts.drafter_dir = dir;
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok()) << tag;
        EXPECT_NE(res.error.find(expected_substr), std::string::npos) << tag << ": " << res.error;
    };

    run_bad_cfg("wrong_arch", "DFlash2DraftModel",
                [](nlohmann::json& c) { c["architectures"] = nlohmann::json::array({"Llama"}); });
    run_bad_cfg("bad_block_size", "block_size", [](nlohmann::json& c) {
        c["block_size"] = 4;
        c["dflash_config"]["block_size"] = 4;
    });
    run_bad_cfg("gemma_norm_true", "use_gemma_norm",
                [](nlohmann::json& c) { c["use_gemma_norm"] = true; });
    run_bad_cfg("unsorted_taps", "strictly ascending", [](nlohmann::json& c) {
        c["dflash_config"]["target_layer_ids"] = nlohmann::json::array({0, 2, 2, 3, 4});
    });
    run_bad_cfg("oob_taps", "target_layer_ids", [](nlohmann::json& c) {
        c["dflash_config"]["target_layer_ids"] = nlohmann::json::array({0, 1, 2, 3, 5});
    });
    run_bad_cfg("vocab_mismatch", "vocab_size", [](nlohmann::json& c) { c["vocab_size"] = 512; });

    // --drafter-vocab without --drafter-dir must fail cleanly.
    {
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = tmp.path / "vocab_without_dir.warp";
        opts.drafter_vocab_path = (tmp.path / "unused.txt").string();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("--drafter-dir"), std::string::npos) << res.error;
    }

    // Invalid shortlist files (bad n_vocab header, duplicate ID, OOB ID, empty).
    const auto valid_dir = tmp.path / "valid_dflash_for_vocab_neg";
    write_tiny_dflash2_checkpoint(valid_dir, base_cfg, base_tensors);
    auto run_bad_vocab = [&](std::string_view tag, std::string_view text,
                             std::string_view expected_substr) {
        const auto vf = tmp.path / ("bad_vocab_" + std::string(tag) + ".txt");
        write_text_file(vf, text);
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = tmp.path / ("bad_vocab_" + std::string(tag) + ".warp");
        opts.drafter_dir = valid_dir;
        opts.drafter_vocab_path = vf.string();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok()) << tag;
        EXPECT_NE(res.error.find(expected_substr), std::string::npos) << tag << ": " << res.error;
    };

    run_bad_vocab("bad_n_vocab", "# n_vocab=999\n0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n",
                  "n_vocab=");
    run_bad_vocab("bad_n_vocab_parens",
                  "# Captured DFlash 2 vocab (n_vocab=999999):\n"
                  "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n",
                  "n_vocab=");
    run_bad_vocab("too_short", "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14\n", "selector_top_k");
    run_bad_vocab("duplicate_id", "1 5 5 9\n", "duplicate");
    run_bad_vocab("oob_id", "0 256\n", "out of bounds");
    run_bad_vocab("empty", "# only comments\n\n", "no token IDs");

    // DFlash 2 flags must be rejected on Gemma 4 MTP rather than silently ignored.
    {
        const auto gemma_dir = tmp.path / "gemma4_for_dflash_flag_neg";
        write_synthetic_gemma4_checkpoint(gemma_dir, build_synthetic_gemma4_tensors(), false);
        const auto mtp_dir = tmp.path / "gemma4_mtp_for_dflash_flag_neg";
        write_synthetic_drafter_mtp_checkpoint(mtp_dir, build_synthetic_drafter_mtp_tensors());

        ConvertOptions opts;
        opts.input_dir = gemma_dir;
        opts.output_path = tmp.path / "gemma4_bad_vocab.warp";
        opts.drafter_dir = mtp_dir;
        opts.drafter_vocab_path = (tmp.path / "unused.txt").string();
        const auto r_vocab = convert_hf_to_warp(opts);
        EXPECT_FALSE(r_vocab.ok());
        EXPECT_NE(r_vocab.error.find("--drafter-vocab"), std::string::npos) << r_vocab.error;

        opts.drafter_vocab_path.clear();
        opts.dflash2_body_codec = Dflash2BodyCodec::Fp8;
        const auto r_codec = convert_hf_to_warp(opts);
        EXPECT_FALSE(r_codec.ok());
        EXPECT_NE(r_codec.error.find("--dflash2-codec"), std::string::npos) << r_codec.error;

        opts.dflash2_body_codec = Dflash2BodyCodec::Nvfp4Planes;
        opts.dflash2_fuse_qkv = true;
        const auto r_qkv = convert_hf_to_warp(opts);
        EXPECT_FALSE(r_qkv.ok());
        EXPECT_NE(r_qkv.error.find("--dflash2-fuse-qkv"), std::string::npos) << r_qkv.error;
    }

    // Non-finite BF16 inside codebook fails conversion and leaves no output file.
    {
        std::vector<SyntheticTensor> bad_tensors = base_tensors;
        const uint16_t nan_bf16 = 0x7FC0U;
        for (SyntheticTensor& t : bad_tensors) {
            if (t.name == "candidate_selector.predecessor_codebook") {
                std::memcpy(t.raw_bytes.data(), &nan_bf16, sizeof(nan_bf16));
                break;
            }
        }
        const auto nan_dir = tmp.path / "nan_codebook_dflash";
        write_tiny_dflash2_checkpoint(nan_dir, base_cfg, bad_tensors);
        const auto out_warp = tmp.path / "nan_codebook_dflash.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = nan_dir;
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite BF16"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out_warp));
    }
}

TEST(Dflash2FormatTest, VerifyTamperRedControlsCatchCorruption) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto qwen_dir = tmp.path / "tiny_qwen4_tamper";
    write_tiny_qwen4_checkpoint(qwen_dir);
    const auto dflash_dir = tmp.path / "tiny_dflash2_tamper";
    write_tiny_dflash2_checkpoint(dflash_dir, make_tiny_dflash2_config(),
                                  build_tiny_dflash2_tensors());

    const auto base_warp = tmp.path / "base_dflash2.warp";
    {
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = qwen_dir;
        opts.output_path = base_warp;
        opts.drafter_dir = dflash_dir;
        opts.dflash2_body_codec = Dflash2BodyCodec::Nvfp4Planes;
        opts.num_threads = 2U;
        ASSERT_TRUE(convert_hf_to_warp(opts, &backend).ok());
    }
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = false}).valid);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    auto orig_dflash_res = wf.read_section_bytes(kSectionDrafterDflash2);
    ASSERT_TRUE(orig_dflash_res.ok()) << orig_dflash_res.error;
    auto orig_vocab_res = wf.read_section_bytes(kSectionDrafterVocab);
    ASSERT_TRUE(orig_vocab_res.ok()) << orig_vocab_res.error;
    auto orig_meta_res = wf.read_section_text("meta");
    ASSERT_TRUE(orig_meta_res.ok()) << orig_meta_res.error;
    const nlohmann::json orig_meta = nlohmann::json::parse(*orig_meta_res.value);

    // 1. Corrupt UE4M3 = 0x7F in drafter.dflash2.fc.weight scales (with valid SHA-256).
    {
        const WarpTensorDesc* fc = idx_res.value->find("drafter.dflash2.fc.weight");
        ASSERT_NE(fc, nullptr);
        std::vector<std::byte> bad_dflash = *orig_dflash_res.value;
        bad_dflash[static_cast<size_t>(fc->scales_offset)] = std::byte{0x7FU};

        const auto p = tmp.path / "tamper_ue4m3_7f.warp";
        rewrite_warp_replacing_section(base_warp, p, kSectionDrafterDflash2, bad_dflash);
        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("drafter.dflash2.fc.weight"), std::string::npos)
            << full.errors[0];
    }

    // 2. Duplicate token ID in drafter/vocab (with valid SHA-256).
    {
        std::vector<std::byte> bad_vocab = *orig_vocab_res.value;
        const uint32_t dup_val = 0U;
        std::memcpy(bad_vocab.data() + sizeof(Dflash2VocabHeader) + sizeof(uint32_t), &dup_val,
                    sizeof(dup_val));

        const auto p = tmp.path / "tamper_vocab_dup.warp";
        rewrite_warp_replacing_section(base_warp, p, kSectionDrafterVocab, bad_vocab);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("strictly ascending"), std::string::npos) << rep.errors[0];
    }

    // 3. Out-of-bounds token ID in drafter/vocab (with valid SHA-256).
    {
        std::vector<std::byte> bad_vocab = *orig_vocab_res.value;
        const uint32_t oob_val = kTinyVocab;
        std::memcpy(bad_vocab.data() + sizeof(Dflash2VocabHeader) +
                        ((kTinyVocab - 1U) * sizeof(uint32_t)),
                    &oob_val, sizeof(oob_val));

        const auto p = tmp.path / "tamper_vocab_oob.warp";
        rewrite_warp_replacing_section(base_warp, p, kSectionDrafterVocab, bad_vocab);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("out of bounds"), std::string::npos) << rep.errors[0];
    }

    // 4. Mutated meta.footprint["drafter/dflash2"] -> fails verification deterministically.
    {
        nlohmann::json bad_meta = orig_meta;
        bad_meta["footprint"][std::string(kSectionDrafterDflash2)] =
            bad_meta["footprint"][std::string(kSectionDrafterDflash2)].get<uint64_t>() + 1ULL;
        const std::string text = serialize_meta_converged(std::move(bad_meta));
        const auto p = tmp.path / "tamper_meta_footprint.warp";
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("footprint size mismatch"), std::string::npos)
            << rep.errors[0];
    }

    // 5. Mutated meta.drafter.pinned_codebook_bytes -> fails verification deterministically.
    {
        nlohmann::json bad_meta = orig_meta;
        bad_meta["drafter"]["pinned_codebook_bytes"] =
            bad_meta["drafter"]["pinned_codebook_bytes"].get<uint64_t>() - 256ULL;
        const std::string text = serialize_meta_converged(std::move(bad_meta));
        const auto p = tmp.path / "tamper_meta_pinned.warp";
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("pinned_codebook_bytes"), std::string::npos) << rep.errors[0];
    }

    // 6. Non-finite BF16 in drafter.dflash2.hidden_norm.weight -> fails full verification.
    {
        const WarpTensorDesc* hn = idx_res.value->find("drafter.dflash2.hidden_norm.weight");
        ASSERT_NE(hn, nullptr);
        std::vector<std::byte> bad_dflash = *orig_dflash_res.value;
        const uint16_t nan_bf16 = 0x7FC0U;
        std::memcpy(bad_dflash.data() + static_cast<size_t>(hn->data_offset), &nan_bf16,
                    sizeof(nan_bf16));

        const auto p = tmp.path / "tamper_bf16_nan.warp";
        rewrite_warp_replacing_section(base_warp, p, kSectionDrafterDflash2, bad_dflash);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite BF16"), std::string::npos) << full.errors[0];
    }

    // 7. Mutated meta.drafter.vocab_shortlist_size < selector_top_k (8 < 16) -> fails verification.
    {
        nlohmann::json bad_meta = orig_meta;
        bad_meta["drafter"]["vocab_shortlist_size"] = 8U;
        bad_meta["drafter"]["padded_head_rows"] = 1152U;
        bad_meta["drafter"]["vram_base_codebook_bytes"] =
            2ULL * 8ULL * kTinySelectorRank * sizeof(uint16_t);
        const std::string text = serialize_meta_converged(std::move(bad_meta));
        const auto p = tmp.path / "tamper_meta_shortlist_too_small.warp";
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("selector_top_k"), std::string::npos) << rep.errors[0];
    }

    // 8. Truncated drafter/vocab section with valid header but shortlist_count < 16 -> fails.
    {
        constexpr uint32_t kTooSmall = 8U;
        const Dflash2VocabHeader small_hdr{
            .magic = kDflash2VocabMagic,
            .version = kDflash2VocabVersion,
            .vocab_size = kTinyVocab,
            .shortlist_count = kTooSmall,
            .ctx_ring_rows = kDflash2CtxRingRows,
            .padded_rows = 1152U,
            .reserved = 0U,
        };
        std::vector<std::byte> small_vocab(sizeof(Dflash2VocabHeader) +
                                           (kTooSmall * sizeof(uint32_t)));
        std::memcpy(small_vocab.data(), &small_hdr, sizeof(small_hdr));
        for (uint32_t i = 0U; i < kTooSmall; ++i) {
            std::memcpy(small_vocab.data() + sizeof(Dflash2VocabHeader) + (i * sizeof(uint32_t)),
                        &i, sizeof(i));
        }

        const auto p = tmp.path / "tamper_vocab_too_small.warp";
        rewrite_warp_replacing_section(base_warp, p, kSectionDrafterVocab, small_vocab);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("selector_top_k"), std::string::npos) << rep.errors[0];
    }

    // 9. Unaligned meta.drafter.vram_body_bytes (256 B aligned, not 4 KiB) -> fails verification.
    {
        nlohmann::json bad_meta = orig_meta;
        bad_meta["drafter"]["vram_body_bytes"] =
            bad_meta["drafter"]["vram_body_bytes"].get<uint64_t>() - 256ULL;
        const std::string text = serialize_meta_converged(std::move(bad_meta));
        const auto p = tmp.path / "tamper_meta_vram_body_align.warp";
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("vram_body_bytes"), std::string::npos) << rep.errors[0];
    }
}

} // namespace
} // namespace warp
