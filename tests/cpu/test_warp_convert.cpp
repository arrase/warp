#include "golden.hpp"
#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_verify.hpp"
#include "warp/warp_vocab.hpp"
#include "warp_convert_test_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warp {
namespace {

std::vector<double> decode_raw_to_f64(std::span<const std::byte> raw, WarpCodec codec) {
    if (codec == WarpCodec::F32) {
        const size_t n = raw.size() / sizeof(uint32_t);
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = 0;
            const auto slice = raw.subspan(i * sizeof(bits), sizeof(bits));
            std::memcpy(&bits, slice.data(), sizeof(bits));
            out[i] = static_cast<double>(std::bit_cast<float>(bits));
        }
        return out;
    }
    const size_t n = raw.size() / sizeof(uint16_t);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t bits = 0;
        const auto slice = raw.subspan(i * sizeof(bits), sizeof(bits));
        std::memcpy(&bits, slice.data(), sizeof(bits));
        out[i] = (codec == WarpCodec::BF16) ? bf16_to_f64(bits) : f16_to_f64(bits);
    }
    return out;
}

std::vector<double> floats_to_doubles(std::span<const float> vals) {
    std::vector<double> out(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = static_cast<double>(vals[i]);
    }
    return out;
}

TEST(WarpConvertVerifyTest, SingleFileAndShardedRoundtripBitExactParity) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();

    StringMap<const SyntheticTensor*> by_name;
    for (const SyntheticTensor& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    const auto single_dir = tmp.path / "models--google--gemma-4-12B-it-qat-q4_0-unquantized" /
                            "snapshots" / "deadbeef1234";
    const auto sharded_dir = tmp.path / "sharded_ckpt";
    write_synthetic_gemma4_checkpoint(single_dir, tensors, false);
    write_synthetic_gemma4_checkpoint(sharded_dir, tensors, true);

    const auto single_warp = tmp.path / "single.warp";
    const auto sharded_warp = tmp.path / "sharded.warp";

    ConvertOptions single_opts;
    single_opts.input_dir = single_dir;
    single_opts.output_path = single_warp;
    single_opts.num_threads = 2U;
    const auto single_res = convert_hf_to_warp(single_opts);
    ASSERT_TRUE(single_res.ok()) << single_res.error;
    EXPECT_EQ(single_res.value->arch_id, WarpArchId::GEMMA4_UNIFIED);
    EXPECT_EQ(single_res.value->model_id, "gemma4:12b-it-qat");
    EXPECT_EQ(single_res.value->section_count, 5U);
    EXPECT_EQ(single_res.value->tensor_count, 24U);
    EXPECT_EQ(single_res.value->quantized_tensors, 8U);

    ConvertOptions sharded_opts;
    sharded_opts.input_dir = sharded_dir;
    sharded_opts.output_path = sharded_warp;
    sharded_opts.upstream_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized";
    sharded_opts.upstream_revision = "deadbeef1234";
    sharded_opts.num_threads = 2U;
    const auto sharded_res = convert_hf_to_warp(sharded_opts);
    ASSERT_TRUE(sharded_res.ok()) << sharded_res.error;
    // Single-file and sharded checkpoints with identical metadata & weights must be deterministic.
    EXPECT_EQ(single_res.value->header_sha256_hex, sharded_res.value->header_sha256_hex);
    EXPECT_EQ(single_res.value->file_size, sharded_res.value->file_size);

    const std::array<std::filesystem::path, 2> warp_paths{single_warp, sharded_warp};
    for (const std::filesystem::path& warp_path : warp_paths) {
        const VerifyReport quick = verify_warp_file(warp_path, VerifyOptions{.quick = true});
        EXPECT_TRUE(quick.valid) << verify_report_to_text(quick);
        EXPECT_TRUE(quick.quick);
        EXPECT_EQ(quick.section_count, 5U);
        EXPECT_EQ(quick.tensor_count, 24U);
        for (const auto& s : quick.sections) {
            EXPECT_FALSE(s.sha256_verified);
        }

        const VerifyReport full =
            verify_warp_file(warp_path, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);
        EXPECT_FALSE(full.quick);
        EXPECT_TRUE(full.errors.empty());
        EXPECT_EQ(full.arch_name, "gemma4_unified");
        for (const auto& s : full.sections) {
            EXPECT_TRUE(s.sha256_verified) << s.name;
        }

        // Verify JSON and text serialization.
        const nlohmann::json report_json = nlohmann::json::parse(verify_report_to_json(full));
        EXPECT_TRUE(report_json.at("valid").get<bool>());
        EXPECT_EQ(report_json.at("arch_name").get<std::string>(), "gemma4_unified");
        EXPECT_EQ(report_json.at("section_count").get<uint32_t>(), 5U);
        EXPECT_EQ(report_json.at("tensor_count").get<size_t>(), 24U);
        EXPECT_EQ(report_json.at("sections").size(), 5U);
        EXPECT_NE(verify_report_to_text(full).find("PASS"), std::string::npos);

        // Inspect meta section fields and exact footprint sizes.
        auto wf_res = WarpFile::open(warp_path);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("schema_version").get<int>(), 1);
        EXPECT_EQ(meta.at("model_id").get<std::string>(), "gemma4:12b-it-qat");
        EXPECT_EQ(meta.at("arch").get<std::string>(), "gemma4_unified");
        EXPECT_EQ(meta.at("pipeline").get<std::string>(), "A");
        EXPECT_EQ(meta.at("upstream_repo").get<std::string>(),
                  "google/gemma-4-12B-it-qat-q4_0-unquantized");
        EXPECT_EQ(meta.at("upstream_revision").get<std::string>(), "deadbeef1234");
        EXPECT_EQ(meta.at("embed_placement").get<std::string>(), "vram");
        EXPECT_EQ(meta.at("tokenizer_format").get<std::string>(), "hf_tokenizer_json");
        EXPECT_TRUE(meta.at("capabilities").at("tie_word_embeddings").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_TRUE(meta.at("hf_config").is_object());
        EXPECT_TRUE(meta.at("generation_config").is_object());
        EXPECT_TRUE(meta.at("tokenizer_config").is_object());
        EXPECT_TRUE(meta.at("chat_template").is_string());

        const nlohmann::json& fp = meta.at("footprint");
        for (const std::string_view sec_name :
             {"meta", "tokenizer", "tensors.index", "embeddings", "dense"}) {
            const SectionEntry* sec = wf.find_section(sec_name);
            ASSERT_NE(sec, nullptr) << sec_name;
            EXPECT_EQ(fp.at(std::string(sec_name)).get<uint64_t>(), sec->size) << sec_name;
        }

        // Verify tensors.index exact execution order and fused_slices.
        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;
        ASSERT_EQ(idx.tensors.size(), 24U);

        const std::vector<std::string> expected_order{
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.qkv_proj.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.mlp.gate_up_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.post_feedforward_layernorm.weight",
            "model.language_model.layers.0.layer_scalar",
            "model.language_model.layers.1.input_layernorm.weight",
            "model.language_model.layers.1.self_attn.qk_proj.weight",
            "model.language_model.layers.1.self_attn.q_norm.weight",
            "model.language_model.layers.1.self_attn.k_norm.weight",
            "model.language_model.layers.1.self_attn.o_proj.weight",
            "model.language_model.layers.1.post_attention_layernorm.weight",
            "model.language_model.layers.1.pre_feedforward_layernorm.weight",
            "model.language_model.layers.1.mlp.gate_up_proj.weight",
            "model.language_model.layers.1.mlp.down_proj.weight",
            "model.language_model.layers.1.post_feedforward_layernorm.weight",
            "model.language_model.layers.1.layer_scalar",
            "model.language_model.norm.weight",
        };
        for (size_t i = 0; i < expected_order.size(); ++i) {
            EXPECT_EQ(idx.tensors[i].name, expected_order[i]) << "at index " << i;
        }

        // Verify F32 norms/scalars are never downcast.
        const WarpTensorDesc* f32_norm =
            idx.find("model.language_model.layers.0.input_layernorm.weight");
        ASSERT_NE(f32_norm, nullptr);
        EXPECT_EQ(f32_norm->codec, WarpCodec::F32);
        const WarpTensorDesc* f32_scalar = idx.find("model.language_model.layers.1.layer_scalar");
        ASSERT_NE(f32_scalar, nullptr);
        EXPECT_EQ(f32_scalar->codec, WarpCodec::F32);

        // Verify fused_slices metadata.
        const WarpTensorDesc* qkv0 =
            idx.find("model.language_model.layers.0.self_attn.qkv_proj.weight");
        ASSERT_NE(qkv0, nullptr);
        ASSERT_EQ(qkv0->fused_slices.size(), 3U);
        EXPECT_EQ(qkv0->fused_slices[0].name, "q_proj");
        EXPECT_EQ(qkv0->fused_slices[0].rows, 128U);
        EXPECT_EQ(qkv0->fused_slices[1].name, "k_proj");
        EXPECT_EQ(qkv0->fused_slices[1].rows, 64U);
        EXPECT_EQ(qkv0->fused_slices[2].name, "v_proj");
        EXPECT_EQ(qkv0->fused_slices[2].rows, 64U);

        const WarpTensorDesc* qk1 =
            idx.find("model.language_model.layers.1.self_attn.qk_proj.weight");
        ASSERT_NE(qk1, nullptr);
        ASSERT_EQ(qk1->fused_slices.size(), 2U);
        EXPECT_EQ(qk1->fused_slices[0].name, "q_proj");
        EXPECT_EQ(qk1->fused_slices[0].rows, 128U);
        EXPECT_EQ(qk1->fused_slices[1].name, "k_proj");
        EXPECT_EQ(qk1->fused_slices[1].rows, 64U);

        // Numerical bit-exact round-trip check for EVERY tensor via compare_tensors().
        auto emb_bytes_res = wf.read_section_bytes("embeddings");
        ASSERT_TRUE(emb_bytes_res.ok()) << emb_bytes_res.error;
        auto dense_bytes_res = wf.read_section_bytes("dense");
        ASSERT_TRUE(dense_bytes_res.ok()) << dense_bytes_res.error;

        const Tolerances exact_tol{
            .max_abs_err = 0.0,
            .max_rel_l2_err = 0.0,
            .min_cosine_similarity = 1.0,
        };

        for (const WarpTensorDesc& desc : idx.tensors) {
            const auto& sec_bytes =
                (desc.section == "embeddings") ? *emb_bytes_res.value : *dense_bytes_res.value;

            if (desc.codec != WarpCodec::INT4_SYM_G32) {
                const auto it = by_name.find(desc.name);
                ASSERT_NE(it, by_name.end()) << desc.name;
                const auto raw_span = std::span<const std::byte>(
                    sec_bytes.data() + desc.data_offset, static_cast<size_t>(desc.data_size));
                ASSERT_EQ(raw_span.size(), it->second->raw_bytes.size()) << desc.name;
                EXPECT_EQ(
                    std::memcmp(raw_span.data(), it->second->raw_bytes.data(), raw_span.size()), 0)
                    << desc.name;

                const std::vector<double> got = decode_raw_to_f64(raw_span, desc.codec);
                const CompareReport cmp =
                    compare_tensors(it->second->expected_f64, got, desc.shape, exact_tol);
                EXPECT_TRUE(cmp.passed) << desc.name << ": " << cmp.error;
                EXPECT_DOUBLE_EQ(cmp.metrics.max_abs_err, 0.0) << desc.name;
                EXPECT_DOUBLE_EQ(cmp.metrics.rel_l2_err, 0.0) << desc.name;
                EXPECT_DOUBLE_EQ(cmp.metrics.cosine_similarity, 1.0) << desc.name;
                continue;
            }

            EXPECT_EQ(desc.scales_dtype, kWarpInt4ScalesDtype) << desc.name;
            EXPECT_EQ(desc.scale_layout, kWarpInt4ScaleLayout) << desc.name;
            EXPECT_EQ(desc.codes_layout, kWarpInt4CodesLayout) << desc.name;

            const auto codes_span = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(sec_bytes.data() + desc.data_offset),
                static_cast<size_t>(desc.data_size));
            const auto scales_span = std::span<const uint16_t>(
                reinterpret_cast<const uint16_t*>(sec_bytes.data() + desc.scales_offset),
                static_cast<size_t>(desc.scales_size / sizeof(uint16_t)));

            if (desc.fused_slices.empty()) {
                const auto it = by_name.find(desc.name);
                ASSERT_NE(it, by_name.end()) << desc.name;
                auto dq =
                    dequantize_int4_sym_g32(codes_span, scales_span, desc.shape[0], desc.shape[1]);
                ASSERT_TRUE(dq.ok()) << dq.error;
                const std::vector<double> got = floats_to_doubles(*dq.value);
                const CompareReport cmp =
                    compare_tensors(it->second->expected_f64, got, desc.shape, exact_tol);
                EXPECT_TRUE(cmp.passed) << desc.name << ": " << cmp.error;
                EXPECT_DOUBLE_EQ(cmp.metrics.max_abs_err, 0.0) << desc.name;
                EXPECT_DOUBLE_EQ(cmp.metrics.rel_l2_err, 0.0) << desc.name;
                EXPECT_DOUBLE_EQ(cmp.metrics.cosine_similarity, 1.0) << desc.name;
            } else {
                const size_t suffix_pos = desc.name.rfind('.');
                ASSERT_NE(suffix_pos, std::string::npos);
                const size_t proj_pos = desc.name.rfind('.', suffix_pos - 1U);
                ASSERT_NE(proj_pos, std::string::npos);
                const std::string module_prefix = desc.name.substr(0, proj_pos + 1U);

                uint64_t row_start = 0;
                for (const WarpFusedSlice& slice : desc.fused_slices) {
                    const std::string src_name = module_prefix + slice.name + ".weight";
                    const auto it = by_name.find(src_name);
                    ASSERT_NE(it, by_name.end()) << src_name;

                    auto dq = dequantize_int4_sym_g32_rows(codes_span, scales_span, desc.shape[0],
                                                           desc.shape[1], row_start, slice.rows);
                    ASSERT_TRUE(dq.ok()) << dq.error;
                    const std::vector<double> got = floats_to_doubles(*dq.value);
                    const CompareReport cmp = compare_tensors(it->second->expected_f64, got,
                                                              it->second->shape, exact_tol);
                    EXPECT_TRUE(cmp.passed) << src_name << ": " << cmp.error;
                    EXPECT_DOUBLE_EQ(cmp.metrics.max_abs_err, 0.0) << src_name;
                    EXPECT_DOUBLE_EQ(cmp.metrics.rel_l2_err, 0.0) << src_name;
                    EXPECT_DOUBLE_EQ(cmp.metrics.cosine_similarity, 1.0) << src_name;
                    row_start += slice.rows;
                }
            }
        }
    }
}

TEST(WarpConvertVerifyTest, HfHubCacheSymlinkShardedCheckpoint) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();

    const auto repo_dir = tmp.path / "models--google--gemma-4-test";
    const auto blobs_dir = repo_dir / "blobs";
    const auto snap_dir = repo_dir / "snapshots" / "0123456789abcdef";
    std::filesystem::create_directories(blobs_dir);
    write_synthetic_gemma4_metadata(snap_dir);

    const size_t split = tensors.size() / 2U;
    const auto blob1 = blobs_dir / "sha256_blob_00001";
    const auto blob2 = blobs_dir / "sha256_blob_00002";
    write_safetensors_file(blob1, std::span<const SyntheticTensor>(tensors).subspan(0, split));
    write_safetensors_file(blob2, std::span<const SyntheticTensor>(tensors).subspan(split));

    std::filesystem::create_symlink("../../blobs/sha256_blob_00001",
                                    snap_dir / "model-00001-of-00002.safetensors");
    std::filesystem::create_symlink("../../blobs/sha256_blob_00002",
                                    snap_dir / "model-00002-of-00002.safetensors");

    nlohmann::json weight_map = nlohmann::json::object();
    for (size_t i = 0; i < tensors.size(); ++i) {
        weight_map[tensors[i].name] =
            (i < split) ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors";
    }
    write_text_file(snap_dir / "model.safetensors.index.json",
                    nlohmann::json({{"weight_map", std::move(weight_map)}}).dump(2));

    const auto out_warp = tmp.path / "hf_hub_symlink.warp";
    ConvertOptions opts;
    opts.input_dir = std::filesystem::relative(snap_dir, std::filesystem::current_path());
    opts.output_path = out_warp;
    opts.num_threads = 2U;

    const auto conv = convert_hf_to_warp(opts);
    ASSERT_TRUE(conv.ok()) << conv.error;
    EXPECT_EQ(conv.value->section_count, 5U);
    EXPECT_EQ(conv.value->tensor_count, 24U);
    EXPECT_EQ(conv.value->quantized_tensors, 8U);

    const VerifyReport full =
        verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(full.valid) << verify_report_to_text(full);
    for (const auto& sec : full.sections) {
        EXPECT_TRUE(sec.sha256_verified) << sec.name;
    }

    auto wf_res = WarpFile::open(out_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto meta_text = wf_res.value->read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
    EXPECT_EQ(meta.at("upstream_repo").get<std::string>(), "google/gemma-4-test");
    EXPECT_EQ(meta.at("upstream_revision").get<std::string>(), "0123456789abcdef");
}

TEST(WarpConvertNegativeTest, RejectsInvalidCheckpoints) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();

    // Unsupported model_type (e.g. llama or unknown_arch).
    for (const std::string_view bad_type : {"llama", "unknown_arch"}) {
        const auto dir = tmp.path / ("bad_arch_" + std::string(bad_type));
        write_synthetic_gemma4_checkpoint(dir, tensors, false);
        write_text_file(
            dir / "config.json",
            nlohmann::json({{"model_type", bad_type}, {"num_hidden_layers", 2}}).dump());
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / ("bad_arch_" + std::string(bad_type) + ".warp");
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok()) << bad_type;
        EXPECT_NE(res.error.find("unsupported model_type"), std::string::npos) << res.error;
    }

    // Missing model_type in config.json.
    {
        const auto dir = tmp.path / "missing_model_type";
        write_synthetic_gemma4_checkpoint(dir, tensors, false);
        write_text_file(dir / "config.json", R"({"num_hidden_layers":2})");
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "missing_model_type.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("missing model_type"), std::string::npos) << res.error;
    }

    // Scale overflowing F16 (> 65504.0) in dense linear weight must fail cleanly and clean up.
    {
        std::vector<SyntheticTensor> ovf_tensors = tensors;
        bool injected = false;
        for (SyntheticTensor& t : ovf_tensors) {
            if (t.name.ends_with(".self_attn.q_proj.weight")) {
                const std::array<uint16_t, 2> huge_pair{f32_to_bf16(-1e6F), f32_to_bf16(1e6F)};
                ASSERT_GE(t.raw_bytes.size(), sizeof(huge_pair));
                std::memcpy(t.raw_bytes.data(), huge_pair.data(), sizeof(huge_pair));
                injected = true;
                break;
            }
        }
        ASSERT_TRUE(injected);
        const auto dir = tmp.path / "ovf_scale_ckpt";
        write_synthetic_gemma4_checkpoint(dir, ovf_tensors, false);
        const auto out_warp = tmp.path / "ovf_scale.warp";
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("overflow"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out_warp));
    }

    // Invalid JSON in optional generation_config.json.
    {
        const auto dir = tmp.path / "bad_gen_cfg";
        write_synthetic_gemma4_checkpoint(dir, tensors, false);
        write_text_file(dir / "generation_config.json", "{not valid json");
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "bad_gen_cfg.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }

    // Missing required tokenizer.json.
    {
        const auto dir = tmp.path / "no_tok";
        write_synthetic_gemma4_checkpoint(dir, tensors, false);
        std::filesystem::remove(dir / "tokenizer.json");
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "no_tok.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }

    // Untied lm_head (tie_word_embeddings == false) must fail fast.
    {
        const auto dir = tmp.path / "untied_lm_head";
        write_synthetic_gemma4_checkpoint(dir, tensors, false);
        std::ifstream cfg_in(dir / "config.json");
        nlohmann::json cfg = nlohmann::json::parse(cfg_in);
        cfg["tie_word_embeddings"] = false;
        cfg["text_config"]["tie_word_embeddings"] = false;
        write_text_file(dir / "config.json", cfg.dump(2));
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "untied_lm_head.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("tie_word_embeddings=false"), std::string::npos) << res.error;
    }
}

TEST(WarpConvertNegativeTest, RejectsNonFiniteDenseLinearWeightAndCleansUp) {
    ScopedTempDir tmp(std::filesystem::current_path());
    std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    bool injected = false;
    for (SyntheticTensor& t : tensors) {
        if (t.name.ends_with(".self_attn.q_proj.weight")) {
            ASSERT_GE(t.raw_bytes.size(), sizeof(uint16_t));
            const uint16_t bf16_nan = 0x7FC0U;
            std::memcpy(t.raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
            injected = true;
            break;
        }
    }
    ASSERT_TRUE(injected);

    const auto ckpt_dir = tmp.path / "nan_dense_ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto out_warp = tmp.path / "nan_dense_out.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = out_warp;
    opts.num_threads = 2U;

    const auto conv = convert_hf_to_warp(opts);
    EXPECT_FALSE(conv.ok());
    EXPECT_NE(conv.error.find("non-finite"), std::string::npos) << conv.error;
    EXPECT_FALSE(std::filesystem::exists(out_warp));
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path)) {
        EXPECT_EQ(entry.path().filename().string().find(".tmp."), std::string::npos)
            << "leftover temp file: " << entry.path();
    }
}

TEST(CliParserTest, ParsesConvertAndVerifyArguments) {
    // warp-convert valid full options.
    {
        const std::array<std::string_view, 12> args{
            "--input",
            "/tmp/hf",
            "--output",
            "/tmp/out.warp",
            "--model-id",
            "gemma4:test",
            "--threads",
            "4",
            "--upstream-repo",
            "org/mod",
            "--upstream-revision",
            "rev42",
        };
        const ConvertCliParseResult res = parse_convert_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_FALSE(res.options.show_help);
        EXPECT_EQ(res.options.convert.input_dir, "/tmp/hf");
        EXPECT_EQ(res.options.convert.output_path, "/tmp/out.warp");
        EXPECT_EQ(res.options.convert.model_id, "gemma4:test");
        EXPECT_EQ(res.options.convert.num_threads, 4U);
        EXPECT_EQ(res.options.convert.upstream_repo, "org/mod");
        EXPECT_EQ(res.options.convert.upstream_revision, "rev42");
        EXPECT_FALSE(res.options.convert.mxfp8_lm_head);
    }

    // warp-convert --mxfp8-lm-head, Phase 10/14 flags & usage text.
    {
        const std::array<std::string_view, 16> args{
            "--input",           "/tmp/hf",
            "--output",          "/tmp/out.warp",
            "--mxfp8-lm-head",   "--fuse-gate-up",
            "--calibration-dir", "/tmp/cal",
            "--expert-profile",  "/tmp/exp.prof",
            "--nvfp4-method",    "4over6",
            "--fp8-method",      "mse",
            "--device",          "2",
        };
        const ConvertCliParseResult res = parse_convert_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_TRUE(res.options.convert.mxfp8_lm_head);
        EXPECT_TRUE(res.options.convert.fuse_gate_up);
        EXPECT_EQ(res.options.convert.calibration_dir, "/tmp/cal");
        EXPECT_EQ(res.options.convert.expert_profile_path, "/tmp/exp.prof");
        EXPECT_EQ(res.options.convert.nvfp4_method, Nvfp4QuantMethod::FourOverSix);
        EXPECT_EQ(res.options.convert.fp8_method, Fp8QuantMethod::Mse);
        EXPECT_EQ(res.options.convert.device_index, 2);
        EXPECT_NE(convert_cli_usage().find("--mxfp8-lm-head"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--tied-bf16-lm-head"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--calibration-dir"), std::string_view::npos);

        const std::array<std::string_view, 6> tied_args{
            "--input",       "/tmp/hf",         "--output",
            "/tmp/out.warp", "--mxfp8-lm-head", "--tied-bf16-lm-head",
        };
        const ConvertCliParseResult tied_res = parse_convert_cli_args(tied_args);
        ASSERT_TRUE(tied_res.ok()) << tied_res.error;
        EXPECT_FALSE(tied_res.options.convert.mxfp8_lm_head);
        EXPECT_NE(convert_cli_usage().find("--expert-profile"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--nvfp4-method"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--fp8-method"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--device"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--fuse-gate-up"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--no-fuse-gate-up"), std::string_view::npos);

        const std::array<std::string_view, 5> no_fuse_args{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--no-fuse-gate-up",
        };
        const ConvertCliParseResult no_fuse_res = parse_convert_cli_args(no_fuse_args);
        ASSERT_TRUE(no_fuse_res.ok()) << no_fuse_res.error;
        EXPECT_FALSE(no_fuse_res.options.convert.fuse_gate_up);

        EXPECT_EQ(parse_nvfp4_quant_method("auto"), Nvfp4QuantMethod::Auto);
        EXPECT_EQ(parse_nvfp4_quant_method("rtn"), Nvfp4QuantMethod::Rtn);
        EXPECT_EQ(parse_nvfp4_quant_method("4over6"), Nvfp4QuantMethod::FourOverSix);
        EXPECT_EQ(parse_nvfp4_quant_method("gptq"), Nvfp4QuantMethod::Gptq);
        EXPECT_EQ(parse_nvfp4_quant_method("gptq-static"), Nvfp4QuantMethod::GptqStatic);
        EXPECT_EQ(parse_nvfp4_quant_method("awq-lite-46"), Nvfp4QuantMethod::AwqLite46);
        EXPECT_EQ(parse_nvfp4_quant_method("bogus"), std::nullopt);
        EXPECT_EQ(parse_fp8_quant_method("auto"), Fp8QuantMethod::Auto);
        EXPECT_EQ(parse_fp8_quant_method("absmax"), Fp8QuantMethod::Absmax);
        EXPECT_EQ(parse_fp8_quant_method("mse"), Fp8QuantMethod::Mse);
        EXPECT_EQ(parse_fp8_quant_method("gptq"), Fp8QuantMethod::Gptq);
        EXPECT_EQ(parse_fp8_quant_method("bogus"), std::nullopt);

        const std::array<std::string_view, 10> drafter_args{
            "--input",        "/tmp/hf",       "--output",
            "/tmp/out.warp",  "--drafter-dir", "/tmp/drafter",
            "--drafter-repo", "org/assistant", "--drafter-revision",
            "rev99",
        };
        const ConvertCliParseResult drafter_res = parse_convert_cli_args(drafter_args);
        ASSERT_TRUE(drafter_res.ok()) << drafter_res.error;
        EXPECT_EQ(drafter_res.options.convert.drafter_dir, "/tmp/drafter");
        EXPECT_EQ(drafter_res.options.convert.drafter_repo, "org/assistant");
        EXPECT_EQ(drafter_res.options.convert.drafter_revision, "rev99");
        EXPECT_NE(convert_cli_usage().find("--drafter-dir"), std::string_view::npos);
        EXPECT_EQ(convert_cli_usage().find("--mtp-body-codec"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--drafter-repo"), std::string_view::npos);
        EXPECT_NE(convert_cli_usage().find("--drafter-revision"), std::string_view::npos);

        // Removed Gate D1 flag must be rejected cleanly as unknown.
        const std::array<std::string_view, 6> removed_mtp_codec{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--mtp-body-codec", "fp8",
        };
        EXPECT_FALSE(parse_convert_cli_args(removed_mtp_codec).ok());
    }

    // warp-convert --help & errors.
    {
        const std::array<std::string_view, 1> help_args{"--help"};
        const ConvertCliParseResult help = parse_convert_cli_args(help_args);
        EXPECT_TRUE(help.ok());
        EXPECT_TRUE(help.options.show_help);
        EXPECT_FALSE(convert_cli_usage().empty());

        const std::array<std::string_view, 2> missing_out{"--input", "/tmp/hf"};
        EXPECT_FALSE(parse_convert_cli_args(missing_out).ok());

        const std::array<std::string_view, 6> bad_threads{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--threads", "abc",
        };
        EXPECT_FALSE(parse_convert_cli_args(bad_threads).ok());

        const std::array<std::string_view, 6> bad_nvfp4{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--nvfp4-method", "nope",
        };
        EXPECT_FALSE(parse_convert_cli_args(bad_nvfp4).ok());

        const std::array<std::string_view, 6> bad_fp8{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--fp8-method", "nope",
        };
        EXPECT_FALSE(parse_convert_cli_args(bad_fp8).ok());

        const std::array<std::string_view, 6> bad_dev{
            "--input", "/tmp/hf", "--output", "/tmp/out.warp", "--device", "-1",
        };
        EXPECT_FALSE(parse_convert_cli_args(bad_dev).ok());

        const std::array<std::string_view, 1> unknown{"--bogus"};
        EXPECT_FALSE(parse_convert_cli_args(unknown).ok());
    }

    // warp-verify valid options & errors.
    {
        const std::array<std::string_view, 5> args{
            "/tmp/model.warp", "--quick", "--json", "--threads", "2",
        };
        const VerifyCliParseResult res = parse_verify_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_FALSE(res.options.show_help);
        EXPECT_EQ(res.options.input_path, "/tmp/model.warp");
        EXPECT_TRUE(res.options.verify.quick);
        EXPECT_TRUE(res.options.json_output);
        EXPECT_EQ(res.options.verify.num_threads, 2U);
    }

    {
        const std::array<std::string_view, 1> help_args{"-h"};
        const VerifyCliParseResult help = parse_verify_cli_args(help_args);
        EXPECT_TRUE(help.ok());
        EXPECT_TRUE(help.options.show_help);
        EXPECT_FALSE(verify_cli_usage().empty());

        const std::array<std::string_view, 1> no_path{"--quick"};
        EXPECT_FALSE(parse_verify_cli_args(no_path).ok());

        const std::array<std::string_view, 2> two_paths{"a.warp", "b.warp"};
        EXPECT_FALSE(parse_verify_cli_args(two_paths).ok());

        const std::array<std::string_view, 2> bad_flag{"a.warp", "--nope"};
        EXPECT_FALSE(parse_verify_cli_args(bad_flag).ok());
    }
}

bool read_fd_exact_at(int fd, std::byte* dst, uint64_t len, uint64_t offset) {
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (r <= 0) {
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

struct ResolvedWarpSlice {
    const WarpTensorDesc* desc = nullptr;
    uint64_t row_start = 0;
    uint64_t row_count = 0;
};

std::optional<ResolvedWarpSlice> resolve_oracle_tensor_in_index(const WarpTensorIndex& index,
                                                                std::string_view oracle_name) {
    if (const WarpTensorDesc* direct = index.find(oracle_name); direct != nullptr) {
        const uint64_t rows = direct->shape.empty() ? 0ULL : direct->shape[0];
        return ResolvedWarpSlice{.desc = direct, .row_start = 0ULL, .row_count = rows};
    }

    for (const WarpTensorDesc& desc : index.tensors) {
        if (desc.fused_slices.empty()) {
            continue;
        }
        const size_t dot_weight = desc.name.rfind(".weight");
        if (dot_weight == std::string::npos) {
            continue;
        }
        const size_t last_dot = desc.name.rfind('.', dot_weight - 1U);
        if (last_dot == std::string::npos) {
            continue;
        }
        const std::string_view prefix(desc.name.data(), last_dot + 1U);
        uint64_t row_cursor = 0;
        for (const WarpFusedSlice& slice : desc.fused_slices) {
            const std::string candidate = std::string(prefix) + slice.name + ".weight";
            if (candidate == oracle_name) {
                return ResolvedWarpSlice{
                    .desc = &desc,
                    .row_start = row_cursor,
                    .row_count = slice.rows,
                };
            }
            row_cursor += slice.rows;
        }
    }
    return std::nullopt;
}

uint64_t count_qat_lattice_mismatches(std::span<const double> ref_vals,
                                      std::span<const uint8_t> codes, uint64_t k,
                                      uint64_t row_start, uint64_t row_count) {
    const uint64_t half_k = k / 2ULL;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    uint64_t mismatches = 0;

    for (uint64_t r = 0; r < row_count; ++r) {
        const uint8_t* codes_row = codes.data() + ((row_start + r) * half_k);
        const double* ref_row = ref_vals.data() + (r * k);
        for (uint64_t kb = 0; kb < k_groups; ++kb) {
            const double* grp = ref_row + (kb * kWarpInt4GroupSize);
            double w_min = grp[0];
            double w_max = grp[0];
            for (uint64_t j = 1; j < kWarpInt4GroupSize; ++j) {
                w_min = std::min(w_min, grp[j]);
                w_max = std::max(w_max, grp[j]);
            }
            const double d0 = std::max(-w_min / 8.0, w_max / 7.0);
            const uint8_t* codes_grp = codes_row + (kb * 16ULL);
            for (uint64_t b = 0; b < 16U; ++b) {
                const uint8_t packed = codes_grp[b];
                const int q0_got = static_cast<int>(packed & 0x0FU) - 8;
                const int q1_got = static_cast<int>(packed >> 4U) - 8;
                const int q0_exp = (d0 <= 0.0) ? 0
                                               : static_cast<int>(std::clamp<long>(
                                                     std::lround(grp[2U * b] / d0), -8L, 7L));
                const int q1_exp = (d0 <= 0.0)
                                       ? 0
                                       : static_cast<int>(std::clamp<long>(
                                             std::lround(grp[(2U * b) + 1U] / d0), -8L, 7L));
                if (q0_got != q0_exp) {
                    ++mismatches;
                }
                if (q1_got != q1_exp) {
                    ++mismatches;
                }
            }
        }
    }
    return mismatches;
}

struct RealOracleParitySummary {
    uint64_t total_lattice_mismatches = 0;
    uint64_t total_quantized_elems = 0;
    size_t quantized_checked = 0;
    size_t float_checked = 0;
    double min_cosine = 1.0;
    double max_rel_l2 = 0.0;
};

void verify_oracle_float_tensor(const WarpFile& wf, const SectionEntry& sec,
                                const WarpTensorDesc& desc, const GoldenTensorEntry& entry,
                                std::span<const double> ref_f64, RealOracleParitySummary& summary) {
    const uint64_t elem_bytes = (desc.codec == WarpCodec::F32) ? 4ULL : 2ULL;
    const uint64_t read_bytes = static_cast<uint64_t>(ref_f64.size()) * elem_bytes;
    ASSERT_LE(read_bytes, desc.data_size) << entry.name;
    std::vector<std::byte> raw(static_cast<size_t>(read_bytes));
    ASSERT_TRUE(
        read_fd_exact_at(wf.buffered_fd(), raw.data(), read_bytes, sec.offset + desc.data_offset))
        << entry.name;
    const std::vector<double> got_f64 = decode_raw_to_f64(raw, desc.codec);
    const CompareReport cmp = compare_tensors(
        ref_f64, got_f64, entry.shape,
        Tolerances{.max_abs_err = 0.0, .max_rel_l2_err = 0.0, .min_cosine_similarity = 1.0});
    EXPECT_TRUE(cmp.passed) << entry.name << ": " << cmp.error;
    ++summary.float_checked;
}

void verify_oracle_int4_tensor(const WarpFile& wf, const SectionEntry& sec,
                               const ResolvedWarpSlice& slice, const GoldenTensorEntry& entry,
                               std::span<const double> ref_f64, RealOracleParitySummary& summary) {
    const WarpTensorDesc& desc = *slice.desc;
    ASSERT_EQ(desc.shape.size(), 2U);
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    ASSERT_EQ(entry.shape.size(), 2U);
    ASSERT_EQ(entry.shape[0], slice.row_count) << entry.name;
    ASSERT_EQ(entry.shape[1], k) << entry.name;

    std::vector<uint8_t> codes(static_cast<size_t>(desc.data_size));
    std::vector<uint16_t> scales(static_cast<size_t>(desc.scales_size / sizeof(uint16_t)));
    ASSERT_TRUE(read_fd_exact_at(wf.buffered_fd(), reinterpret_cast<std::byte*>(codes.data()),
                                 desc.data_size, sec.offset + desc.data_offset))
        << entry.name;
    ASSERT_TRUE(read_fd_exact_at(wf.buffered_fd(), reinterpret_cast<std::byte*>(scales.data()),
                                 desc.scales_size, sec.offset + desc.scales_offset))
        << entry.name;

    const uint64_t mismatches =
        count_qat_lattice_mismatches(ref_f64, codes, k, slice.row_start, slice.row_count);
    EXPECT_EQ(mismatches, 0ULL) << "Lattice mismatches in " << entry.name;
    summary.total_lattice_mismatches += mismatches;
    summary.total_quantized_elems += slice.row_count * k;

    const auto dq_f32 =
        dequantize_int4_sym_g32_rows(codes, scales, n, k, slice.row_start, slice.row_count);
    ASSERT_TRUE(dq_f32.ok()) << entry.name << ": " << dq_f32.error;
    std::vector<double> got_f64(dq_f32.value->size());
    for (size_t i = 0; i < dq_f32.value->size(); ++i) {
        got_f64[i] = static_cast<double>((*dq_f32.value)[i]);
    }

    const Tolerances qat_tol{
        .max_abs_err = 1.0,
        .max_rel_l2_err = 0.003,
        .min_cosine_similarity = 0.99999,
    };
    const CompareReport cmp = compare_tensors(ref_f64, got_f64, entry.shape, qat_tol);
    EXPECT_TRUE(cmp.passed) << entry.name << ": " << cmp.error;
    summary.min_cosine = std::min(summary.min_cosine, cmp.metrics.cosine_similarity);
    summary.max_rel_l2 = std::max(summary.max_rel_l2, cmp.metrics.rel_l2_err);
    ++summary.quantized_checked;
}

TEST(RealModelOracleParityTest, VerifiesRealWarpAgainstWarpGoldenOracleWhenConfigured) {
    const char* golden_env = std::getenv("WARP_GOLDEN_DIR");
    const char* warp_env = std::getenv("WARP_REAL_WARP_PATH");
    if (golden_env == nullptr || golden_env[0] == '\0' || warp_env == nullptr ||
        warp_env[0] == '\0') {
        GTEST_SKIP() << "Set WARP_GOLDEN_DIR and WARP_REAL_WARP_PATH to run real-model "
                        "oracle parity";
    }
    auto has_parent_component = [](const char* raw_path) {
        for (const auto& part : std::filesystem::path(raw_path)) {
            if (part == "..") {
                return true;
            }
        }
        return false;
    };
    if (has_parent_component(golden_env) || has_parent_component(warp_env)) {
        FAIL() << "Environment paths must not contain '..' traversal segments";
    }

    std::error_code ec;
    const std::filesystem::path warp_canon = std::filesystem::canonical(warp_env, ec);
    ASSERT_FALSE(ec) << "Invalid WARP_REAL_WARP_PATH: " << ec.message();
    ASSERT_TRUE(std::filesystem::is_regular_file(warp_canon, ec)) << warp_canon;
    ASSERT_EQ(warp_canon.extension(), ".warp") << warp_canon;

    const auto pkg_res = GoldenPackage::open(golden_env);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const auto wf_res = WarpFile::open(warp_canon);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    const auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorIndex& index = *idx_res.value;

    RealOracleParitySummary summary;
    for (const GoldenTensorEntry& entry : pkg.tensors()) {
        const auto ref_f64 = pkg.read_f64(entry.name);
        ASSERT_TRUE(ref_f64.ok()) << entry.name << ": " << ref_f64.error;

        const auto resolved = resolve_oracle_tensor_in_index(index, entry.name);
        ASSERT_TRUE(resolved.has_value()) << "Oracle tensor missing from .warp: " << entry.name;
        const SectionEntry* sec = wf.find_section(resolved->desc->section);
        ASSERT_NE(sec, nullptr) << resolved->desc->section;

        if (resolved->desc->codec != WarpCodec::INT4_SYM_G32) {
            verify_oracle_float_tensor(wf, *sec, *resolved->desc, entry, *ref_f64.value, summary);
        } else {
            verify_oracle_int4_tensor(wf, *sec, *resolved, entry, *ref_f64.value, summary);
        }
    }

    EXPECT_GT(summary.float_checked, 0U);
    EXPECT_GT(summary.quantized_checked, 0U);
    EXPECT_EQ(summary.total_lattice_mismatches, 0ULL);
    std::cout << "[RealOracleParity] float_tensors=" << summary.float_checked
              << " quantized_tensors=" << summary.quantized_checked
              << " quantized_elems=" << summary.total_quantized_elems
              << " lattice_mismatches=" << summary.total_lattice_mismatches
              << " min_cosine=" << summary.min_cosine << " max_rel_l2=" << summary.max_rel_l2
              << '\n';
}

TEST(WarpConvertVerifyTest, Mxfp8LmHeadRoundtripMultiTileAndNanRejection) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // Use vocab = 300 (> 2 * 128) so MXFP8 streaming exercises multiple 128-row tiles,
    // multi-threaded quantization, and tail-row 0x7F scale padding.
    constexpr uint64_t kVocab = 300U;
    constexpr uint64_t kHidden = 128U;
    std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    for (SyntheticTensor& t : tensors) {
        if (t.name == "model.language_model.embed_tokens.weight") {
            t = make_bf16_tensor(t.name, {kVocab, kHidden}, 7U);
            break;
        }
    }

    const auto ckpt_dir = tmp.path / "ckpt_mxfp8";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);
    {
        std::ifstream cfg_in(ckpt_dir / "config.json");
        nlohmann::json cfg = nlohmann::json::parse(cfg_in);
        cfg["text_config"]["vocab_size"] = kVocab;
        write_text_file(ckpt_dir / "config.json", cfg.dump(2));
    }

    const auto out_1t = tmp.path / "mxfp8_1t.warp";
    const auto out_2t = tmp.path / "mxfp8_2t.warp";

    ConvertOptions opts1;
    opts1.input_dir = ckpt_dir;
    opts1.output_path = out_1t;
    opts1.num_threads = 1U;
    opts1.mxfp8_lm_head = true;
    const auto res1 = convert_hf_to_warp(opts1);
    ASSERT_TRUE(res1.ok()) << res1.error;
    EXPECT_EQ(res1.value->section_count, 5U);
    EXPECT_EQ(res1.value->tensor_count, 25U);
    EXPECT_EQ(res1.value->quantized_tensors, 9U);

    ConvertOptions opts2 = opts1;
    opts2.output_path = out_2t;
    opts2.num_threads = 2U;
    const auto res2 = convert_hf_to_warp(opts2);
    ASSERT_TRUE(res2.ok()) << res2.error;
    EXPECT_EQ(res1.value->header_sha256_hex, res2.value->header_sha256_hex);
    EXPECT_EQ(res1.value->file_size, res2.value->file_size);

    const VerifyReport quick = verify_warp_file(out_2t, VerifyOptions{.quick = true});
    ASSERT_TRUE(quick.valid) << verify_report_to_text(quick);
    EXPECT_EQ(quick.tensor_count, 25U);

    const VerifyReport full =
        verify_warp_file(out_2t, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(full.valid) << verify_report_to_text(full);

    auto wf_res = WarpFile::open(out_2t);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
    EXPECT_EQ(meta.at("embed_placement").get<std::string>(), "pinned_ram");
    const SectionEntry* dense_sec = wf.find_section("dense");
    ASSERT_NE(dense_sec, nullptr);
    EXPECT_EQ(meta.at("footprint").at("dense").get<uint64_t>(), dense_sec->size);

    auto vocab_res = WarpVocabTable::load_from_warp(wf);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    EXPECT_EQ(vocab_res.value->find_token_id("<bos>"), 2);

    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorIndex& idx = *idx_res.value;
    ASSERT_EQ(idx.tensors.size(), 25U);

    const WarpTensorDesc* emb = idx.find("model.language_model.embed_tokens.weight");
    ASSERT_NE(emb, nullptr);
    EXPECT_EQ(emb->section, "embeddings");
    EXPECT_EQ(emb->codec, WarpCodec::BF16);
    EXPECT_EQ(emb->shape, (std::vector<uint64_t>{kVocab, kHidden}));

    const WarpTensorDesc& lm_head = idx.tensors.back();
    EXPECT_EQ(lm_head.name, "model.language_model.lm_head.weight");
    EXPECT_EQ(lm_head.section, "dense");
    EXPECT_EQ(lm_head.codec, WarpCodec::MXFP8);
    EXPECT_EQ(lm_head.shape, (std::vector<uint64_t>{kVocab, kHidden}));
    EXPECT_EQ(lm_head.data_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(lm_head.scales_offset % kWarpPlaneAlign, 0ULL);
    EXPECT_EQ(lm_head.data_size, kVocab * kHidden);
    EXPECT_EQ(lm_head.scales_size, warp_mxfp8_scale_bytes(kVocab, kHidden));
    EXPECT_EQ(lm_head.scales_dtype, kWarpMxfp8ScalesDtype);
    EXPECT_EQ(lm_head.scale_layout, kWarpMxfp8ScaleLayout);
    EXPECT_TRUE(lm_head.codes_layout.empty());
    EXPECT_EQ(lm_head.group_size, kWarpMxfp8GroupSize);
    EXPECT_EQ(lm_head.scales_offset + lm_head.scales_size, dense_sec->size);

    // Bit-exact match between streamed lm_head planes and direct quantize_mxfp8_g32_bf16_rows.
    auto emb_bytes_res = wf.read_section_bytes("embeddings");
    ASSERT_TRUE(emb_bytes_res.ok()) << emb_bytes_res.error;
    std::vector<uint16_t> emb_bf16(static_cast<size_t>(kVocab * kHidden));
    ASSERT_EQ(emb_bytes_res.value->size(), emb_bf16.size() * sizeof(uint16_t));
    std::memcpy(emb_bf16.data(), emb_bytes_res.value->data(), emb_bytes_res.value->size());

    std::vector<uint8_t> exp_codes(static_cast<size_t>(lm_head.data_size), 0xA5U);
    std::vector<uint8_t> exp_scales(static_cast<size_t>(lm_head.scales_size), 0xA5U);
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_rows(emb_bf16, kVocab, kHidden, exp_codes, exp_scales));

    auto dense_bytes_res = wf.read_section_bytes("dense");
    ASSERT_TRUE(dense_bytes_res.ok()) << dense_bytes_res.error;
    EXPECT_EQ(std::memcmp(dense_bytes_res.value->data() + lm_head.data_offset, exp_codes.data(),
                          exp_codes.size()),
              0);
    EXPECT_EQ(std::memcmp(dense_bytes_res.value->data() + lm_head.scales_offset, exp_scales.data(),
                          exp_scales.size()),
              0);

    // Negative control: non-finite BF16 in embed_tokens fails MXFP8 conversion cleanly.
    {
        std::vector<SyntheticTensor> nan_tensors = tensors;
        const uint16_t bf16_nan = 0x7FC0U;
        std::memcpy(nan_tensors[0].raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
        const auto bad_dir = tmp.path / "ckpt_mxfp8_nan";
        write_synthetic_gemma4_checkpoint(bad_dir, nan_tensors, false);
        const auto bad_out = tmp.path / "mxfp8_nan.warp";
        ConvertOptions bad_opts;
        bad_opts.input_dir = bad_dir;
        bad_opts.output_path = bad_out;
        bad_opts.num_threads = 2U;
        bad_opts.mxfp8_lm_head = true;
        const auto bad_res = convert_hf_to_warp(bad_opts);
        EXPECT_FALSE(bad_res.ok());
        EXPECT_FALSE(std::filesystem::exists(bad_out));
    }
}

TEST(WarpConvertQwen35Test, ConvertsRealLayoutReadoutVisualStrippingLayerHooksAndFusedGateUp) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // 1. Default real pplx-decider layout: language_model.* prefix, visual.* + model.visual.* +
    //    lm_head stripped, readout.safetensors ("weight") + release-manifest.json, unfused MLP.
    {
        const auto ckpt_dir = tmp.path / "qwen35_unfused";
        const std::vector<SyntheticTensor> tensors =
            build_synthetic_qwen3_5_tensors("language_model.");
        write_synthetic_qwen3_5_checkpoint(ckpt_dir, tensors, true, false, "weight", true);

        const auto out_warp = tmp.path / "qwen35_unfused.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        opts.nvfp4_method = Nvfp4QuantMethod::FourOverSix;
        opts.fp8_method = Fp8QuantMethod::Absmax;
        opts.fuse_gate_up = false;

        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->arch_id, WarpArchId::QWEN3_5);
        EXPECT_EQ(res.value->model_id, "pplx-decider:4b");
        EXPECT_EQ(res.value->section_count, 6U);
        // 1 readout + 1 embed + 14 linear layer + 11 full layer + 1 final norm = 28.
        EXPECT_EQ(res.value->tensor_count, 28U);
        // 3 FP8 + 3 NVFP4 (layer 0) + 4 FP8 + 3 NVFP4 (layer 1) = 13 quantized tensors.
        EXPECT_EQ(res.value->quantized_tensors, 13U);

        // Verify 1-layer streaming lifecycle hooks and method propagation.
        EXPECT_EQ(mock.max_concurrent_layers, 1);
        EXPECT_EQ(mock.current_active_layers, 0);
        EXPECT_EQ(mock.layer_event_strings(),
                  (std::vector<std::string>{"begin:0", "end:0", "begin:1", "end:1"}));
        EXPECT_EQ(mock.calibrated_names.size(), 13U);
        EXPECT_EQ(mock.quantized_names.size(), 13U);
        EXPECT_EQ(mock.observed_nvfp4_method, Nvfp4QuantMethod::FourOverSix);
        EXPECT_EQ(mock.observed_fp8_method, Fp8QuantMethod::Absmax);

        const VerifyReport quick = verify_warp_file(out_warp, VerifyOptions{.quick = true});
        EXPECT_TRUE(quick.valid) << verify_report_to_text(quick);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;

        // Verify section ordering: meta, tokenizer, tensors.index, readout (4K), embeddings (2M), dense (2M).
        ASSERT_EQ(wf.sections().size(), 6U);
        EXPECT_EQ(section_entry_name(wf.sections()[0]), "meta");
        EXPECT_EQ(section_entry_name(wf.sections()[1]), "tokenizer");
        EXPECT_EQ(section_entry_name(wf.sections()[2]), "tensors.index");
        EXPECT_EQ(section_entry_name(wf.sections()[3]), "readout");
        EXPECT_EQ(wf.sections()[3].alignment, kWarpAlign4K);
        EXPECT_EQ(section_entry_name(wf.sections()[4]), "embeddings");
        EXPECT_EQ(wf.sections()[4].alignment, kWarpAlign2M);
        EXPECT_EQ(section_entry_name(wf.sections()[5]), "dense");
        EXPECT_EQ(wf.sections()[5].alignment, kWarpAlign2M);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("arch").get<std::string>(), "qwen3_5");
        EXPECT_EQ(meta.at("pipeline").get<std::string>(), "A_system1");
        EXPECT_EQ(meta.at("embed_placement").get<std::string>(), "pinned_ram");
        EXPECT_DOUBLE_EQ(meta.at("readout_temperature").get<double>(), 1.3302962111834522);
        EXPECT_EQ(meta.at("readout_protocol").get<std::string>(), "joint-chunked-readout-v1");
        const nlohmann::json expected_dec = make_synthetic_decision_config(16U, false);
        EXPECT_EQ(meta.at("readout_codes"), expected_dec.at("codes"));
        EXPECT_EQ(meta.at("readout_token_ids"), expected_dec.at("token_ids"));
        EXPECT_TRUE(meta.at("release_manifest").is_object());
        EXPECT_TRUE(meta.at("capabilities").at("classify").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("readout_fast_path").get<bool>());
        EXPECT_EQ(meta.at("capabilities").at("classify_modes"),
                  nlohmann::json::array({"choice", "score", "noul"}));
        EXPECT_EQ(meta.at("capabilities").at("max_options").get<size_t>(), 16U);
        EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_EQ(meta.at("footprint").at("readout").get<uint64_t>(), wf.sections()[3].size);

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;
        ASSERT_EQ(idx.tensors.size(), 28U);

        // Zero visual.* / model.visual.* / lm_head.* tensors survive conversion.
        for (const WarpTensorDesc& desc : idx.tensors) {
            EXPECT_EQ(desc.name.find("visual"), std::string::npos) << desc.name;
            EXPECT_EQ(desc.name.find("lm_head"), std::string::npos) << desc.name;
        }

        // Verify readout descriptor and payload bytes match readout.safetensors.
        const WarpTensorDesc* readout_desc = idx.find("readout.weight");
        ASSERT_NE(readout_desc, nullptr);
        EXPECT_EQ(readout_desc->section, "readout");
        EXPECT_EQ(readout_desc->codec, WarpCodec::BF16);
        EXPECT_EQ(readout_desc->shape, (std::vector<uint64_t>{16U, 128U}));
        EXPECT_EQ(readout_desc->data_offset, 0ULL);

        // Verify key codec assignments: in_proj_a/b BF16, in_proj_qkv/z/out_proj & q/k/v/o FP8,
        // MLP projections NVFP4_PLANES.
        const WarpTensorDesc* in_a =
            idx.find("model.language_model.layers.0.linear_attn.in_proj_a.weight");
        const WarpTensorDesc* in_b =
            idx.find("model.language_model.layers.0.linear_attn.in_proj_b.weight");
        const WarpTensorDesc* qkv0 =
            idx.find("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
        const WarpTensorDesc* q1 =
            idx.find("model.language_model.layers.1.self_attn.q_proj.weight");
        const WarpTensorDesc* gate0 =
            idx.find("model.language_model.layers.0.mlp.gate_proj.weight");
        const WarpTensorDesc* down1 =
            idx.find("model.language_model.layers.1.mlp.down_proj.weight");
        ASSERT_NE(in_a, nullptr);
        ASSERT_NE(in_b, nullptr);
        ASSERT_NE(qkv0, nullptr);
        ASSERT_NE(q1, nullptr);
        ASSERT_NE(gate0, nullptr);
        ASSERT_NE(down1, nullptr);
        EXPECT_EQ(in_a->codec, WarpCodec::BF16);
        EXPECT_EQ(in_b->codec, WarpCodec::BF16);
        EXPECT_EQ(qkv0->codec, WarpCodec::FP8);
        EXPECT_GT(qkv0->global_scale, 0.0F);
        EXPECT_EQ(q1->codec, WarpCodec::FP8);
        EXPECT_GT(q1->global_scale, 0.0F);
        EXPECT_EQ(gate0->codec, WarpCodec::NVFP4_PLANES);
        EXPECT_EQ(gate0->scales_dtype, kWarpNvfp4ScalesDtype);
        EXPECT_EQ(gate0->scale_layout, kWarpNvfp4ScaleLayout);
        EXPECT_EQ(gate0->codes_layout, kWarpNvfp4CodesLayout);
        EXPECT_EQ(gate0->group_size, kWarpNvfp4GroupSize);
        EXPECT_GT(gate0->global_scale, 0.0F);
        EXPECT_EQ(down1->codec, WarpCodec::NVFP4_PLANES);

        // Dequantize an NVFP4_PLANES tensor straight from the written .warp file.
        auto dense_bytes = wf.read_section_bytes("dense");
        ASSERT_TRUE(dense_bytes.ok()) << dense_bytes.error;
        const auto codes_span = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(dense_bytes.value->data() + gate0->data_offset),
            static_cast<size_t>(gate0->data_size));
        const auto scales_span = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(dense_bytes.value->data() + gate0->scales_offset),
            static_cast<size_t>(gate0->scales_size));
        const auto dq = dequantize_nvfp4_planes(codes_span, scales_span, gate0->global_scale,
                                                gate0->shape[0], gate0->shape[1]);
        ASSERT_TRUE(dq.ok()) << dq.error;
        EXPECT_EQ(dq.value->size(), gate0->shape[0] * gate0->shape[1]);
    }

    // 2. Alternate model.language_model.* prefix, --fuse-gate-up, fallback decision_config.json +
    //    joint_config.json, and readout.safetensors tensor named "readout.weight".
    {
        const auto ckpt_dir = tmp.path / "qwen35_fused";
        const std::vector<SyntheticTensor> tensors =
            build_synthetic_qwen3_5_tensors("model.language_model.");
        write_synthetic_qwen3_5_checkpoint(ckpt_dir, tensors, true, true, "readout.weight", false);

        const auto out_warp = tmp.path / "qwen35_fused.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        opts.fuse_gate_up = true;

        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->tensor_count, 26U);
        EXPECT_EQ(res.value->quantized_tensors, 11U);

        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("pipeline").get<std::string>(), "A_system1");
        EXPECT_EQ(meta.at("readout_codes").size(), 16U);
        EXPECT_EQ(meta.at("readout_token_ids").size(), 16U);
        EXPECT_EQ(meta.at("capabilities").at("classify_modes"),
                  nlohmann::json::array({"choice", "score", "noul"}));
        EXPECT_EQ(meta.at("capabilities").at("max_options").get<size_t>(), 16U);

        auto idx_res = wf_res.value->load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorDesc* gu0 =
            idx_res.value->find("model.language_model.layers.0.mlp.gate_up_proj.weight");
        ASSERT_NE(gu0, nullptr);
        EXPECT_EQ(gu0->codec, WarpCodec::NVFP4_PLANES);
        EXPECT_EQ(gu0->shape, (std::vector<uint64_t>{256U, 128U}));
        ASSERT_EQ(gu0->fused_slices.size(), 2U);
        EXPECT_EQ(gu0->fused_slices[0].name, "gate_proj");
        EXPECT_EQ(gu0->fused_slices[0].rows, 128U);
        EXPECT_EQ(gu0->fused_slices[1].name, "up_proj");
        EXPECT_EQ(gu0->fused_slices[1].rows, 128U);
    }
}

TEST(WarpConvertQwen35Test, NegativeControlsNullBackendMismatchIllegalScaleAndLayerCleanup) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "qwen35_neg";
    write_synthetic_qwen3_5_checkpoint(ckpt_dir, build_synthetic_qwen3_5_tensors(), true, false);

    // 1. Null backend must fail explicitly (zero silent fallback).
    {
        const auto out = tmp.path / "null_backend.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("ConvertQuantBackend"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 2. Non-positive or NaN calibrated global_scale must fail before streaming.
    for (const float bad_scale : {0.0F, -1.0F, std::numeric_limits<float>::quiet_NaN()}) {
        const auto out = tmp.path / "bad_cal_scale.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out;
        MockCpuQuantBackend mock;
        mock.override_calibrated_scale = bad_scale;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("global_scale"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 3. Mismatched global_scale_out during quantize_tensor must fail and clean up.
    {
        const auto out = tmp.path / "mismatch_scale.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out;
        MockCpuQuantBackend mock;
        mock.inject_global_scale_mismatch = true;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("global_scale mismatch"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
        EXPECT_EQ(mock.current_active_layers, 0);
    }

    // 4. Backend emitting illegal UE4M3 scale byte (0x7F or 0x80) must fail before writing.
    for (const uint8_t bad_byte : {uint8_t{0x7FU}, uint8_t{0x80U}}) {
        const auto out = tmp.path / "illegal_ue4m3.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out;
        MockCpuQuantBackend mock;
        mock.inject_bad_ue4m3_byte = bad_byte;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("UE4M3"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
        EXPECT_EQ(mock.current_active_layers, 0);
    }

    // 5. Mid-layer failure invokes RAII end_layer cleanup deterministically.
    {
        const auto out = tmp.path / "mid_layer_fail.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out;
        MockCpuQuantBackend mock;
        mock.fail_quantize_on_layer = 1;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_EQ(mock.current_active_layers, 0);
        EXPECT_EQ(mock.layer_event_strings(),
                  (std::vector<std::string>{"begin:0", "end:0", "begin:1", "end:1"}));
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 6. Non-finite BF16 inside readout.safetensors fails cleanly.
    {
        const auto bad_dir = tmp.path / "qwen35_bad_readout";
        write_synthetic_qwen3_5_checkpoint(bad_dir, build_synthetic_qwen3_5_tensors(), true, false);
        SyntheticTensor nan_readout = make_bf16_tensor("weight", {16U, 128U}, 77U);
        const uint16_t bf16_nan = 0x7FC0U;
        std::memcpy(nan_readout.raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
        const std::array<SyntheticTensor, 1> rvec{std::move(nan_readout)};
        write_safetensors_file(bad_dir / "readout.safetensors", rvec);

        const auto out = tmp.path / "bad_readout.warp";
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = out;
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 7. Missing or invalid decision_config.json when readout.safetensors exists fails cleanly.
    {
        const auto missing_dec = tmp.path / "qwen35_missing_dec";
        write_synthetic_qwen3_5_checkpoint(missing_dec, build_synthetic_qwen3_5_tensors(), true,
                                           false);
        std::filesystem::remove(missing_dec / "decision_config.json");
        ConvertOptions opts;
        opts.input_dir = missing_dec;
        opts.output_path = tmp.path / "missing_dec.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("decision_config.json"), std::string::npos) << res.error;
    }
    {
        const auto bad_dec_dir = tmp.path / "qwen35_bad_dec_codes";
        write_synthetic_qwen3_5_checkpoint(bad_dec_dir, build_synthetic_qwen3_5_tensors(), true,
                                           false);
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dec_dir;

        // Wrong row count (15 vs 16).
        write_text_file(bad_dec_dir / "decision_config.json",
                        make_synthetic_decision_config(15U, true).dump(2));
        opts.output_path = tmp.path / "bad_dec_count.warp";
        auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("does not match readout weight rows"), std::string::npos)
            << res.error;

        // Duplicate code string.
        nlohmann::json dup = make_synthetic_decision_config(16U, true);
        dup["codes"][1] = dup["codes"][0];
        write_text_file(bad_dec_dir / "decision_config.json", dup.dump(2));
        opts.output_path = tmp.path / "bad_dec_dup.warp";
        res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("duplicate code"), std::string::npos) << res.error;

        // Duplicate token_id.
        nlohmann::json dup_id = make_synthetic_decision_config(16U, true);
        dup_id["token_ids"][1] = dup_id["token_ids"][0];
        write_text_file(bad_dec_dir / "decision_config.json", dup_id.dump(2));
        opts.output_path = tmp.path / "bad_dec_dup_id.warp";
        res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("duplicate token_id"), std::string::npos) << res.error;

        // Negative token_id.
        nlohmann::json neg_id = make_synthetic_decision_config(16U, true);
        neg_id["token_ids"][0] = -1;
        write_text_file(bad_dec_dir / "decision_config.json", neg_id.dump(2));
        opts.output_path = tmp.path / "bad_dec_neg_id.warp";
        res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("token_ids"), std::string::npos) << res.error;
    }

    // 8. Corrupt non-null temperature in release-manifest.json or decision_config.json must fail
    //    fast and never be silently masked by the other file; null temperature cleanly falls back.
    {
        const auto bad_temp_dir = tmp.path / "qwen35_bad_temp";
        write_synthetic_qwen3_5_checkpoint(bad_temp_dir, build_synthetic_qwen3_5_tensors(), true,
                                           false);
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_temp_dir;

        // Corrupt temperature in release-manifest.json while decision_config.json is valid.
        write_text_file(bad_temp_dir / "decision_config.json",
                        make_synthetic_decision_config(16U, true).dump(2));
        for (const nlohmann::json& bad_val :
             std::array<nlohmann::json, 4>{0.0, -1.0, "not-a-number", true}) {
            write_text_file(
                bad_temp_dir / "release-manifest.json",
                nlohmann::json({{"temperature", bad_val},
                                {"joint_protocol", {{"template", "joint-chunked-readout-v1"}}}})
                    .dump(2));
            opts.output_path = tmp.path / "bad_manifest_temp.warp";
            const auto res = convert_hf_to_warp(opts, &backend);
            EXPECT_FALSE(res.ok()) << bad_val.dump();
            EXPECT_NE(res.error.find("release-manifest.json"), std::string::npos) << res.error;
            EXPECT_NE(res.error.find("temperature"), std::string::npos) << res.error;
        }

        // Valid temperature in release-manifest.json while decision_config.json is corrupt.
        write_text_file(
            bad_temp_dir / "release-manifest.json",
            nlohmann::json({{"temperature", 1.33},
                            {"joint_protocol", {{"template", "joint-chunked-readout-v1"}}}})
                .dump(2));
        for (const nlohmann::json& bad_val : std::array<nlohmann::json, 2>{-0.5, "corrupt"}) {
            nlohmann::json bad_dec = make_synthetic_decision_config(16U, true);
            bad_dec["temperature"] = bad_val;
            write_text_file(bad_temp_dir / "decision_config.json", bad_dec.dump(2));
            opts.output_path = tmp.path / "bad_dec_temp.warp";
            const auto res = convert_hf_to_warp(opts, &backend);
            EXPECT_FALSE(res.ok()) << bad_val.dump();
            EXPECT_NE(res.error.find("decision_config.json"), std::string::npos) << res.error;
            EXPECT_NE(res.error.find("temperature"), std::string::npos) << res.error;
        }

        // Null temperature in release-manifest.json cleanly falls back to decision_config.json.
        write_text_file(bad_temp_dir / "decision_config.json",
                        make_synthetic_decision_config(16U, true).dump(2));
        write_text_file(
            bad_temp_dir / "release-manifest.json",
            nlohmann::json({{"temperature", nullptr},
                            {"joint_protocol", {{"template", "joint-chunked-readout-v1"}}}})
                .dump(2));
        opts.output_path = tmp.path / "null_manifest_temp_ok.warp";
        const auto ok_res = convert_hf_to_warp(opts, &backend);
        EXPECT_TRUE(ok_res.ok()) << ok_res.error;
    }
}

TEST(WarpConvertQwen35Test, IntervalLayerTypesFallbackReadoutTextOnlyAndPathContainment) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // 1. Omitted layer_types derives schedule from full_attention_interval, and fallback
    //    decision_config.json + joint_config.json supplies temperature + flat template key.
    {
        const auto ckpt_dir = tmp.path / "qwen35_interval_fallback";
        write_synthetic_qwen3_5_checkpoint(ckpt_dir, build_synthetic_qwen3_5_tensors(), true, true);
        {
            std::ifstream cfg_in(ckpt_dir / "config.json");
            nlohmann::json cfg = nlohmann::json::parse(cfg_in);
            cfg["text_config"].erase("layer_types");
            cfg["text_config"]["full_attention_interval"] = 2;
            write_text_file(ckpt_dir / "config.json", cfg.dump(2));
        }
        nlohmann::json dec_no_temp = make_synthetic_decision_config(16U, false);
        dec_no_temp["version"] = 1;
        write_text_file(ckpt_dir / "decision_config.json", dec_no_temp.dump(2));
        write_text_file(
            ckpt_dir / "joint_config.json",
            nlohmann::json({{"temperature", 1.25}, {"template", "flat-protocol-v1"}}).dump(2));

        const auto out_warp = tmp.path / "qwen35_interval_fallback.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;

        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->section_count, 6U);
        EXPECT_EQ(res.value->tensor_count, 26U);

        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_DOUBLE_EQ(meta.at("readout_temperature").get<double>(), 1.25);
        EXPECT_EQ(meta.at("readout_protocol").get<std::string>(), "flat-protocol-v1");
        EXPECT_TRUE(meta.at("release_manifest").contains("decision_config"));
        EXPECT_TRUE(meta.at("release_manifest").contains("joint_config"));
    }

    // 2. Text-only Qwen3.5 checkpoint without readout.safetensors sets chat capabilities and
    //    inherits root-level tie_word_embeddings.
    {
        const auto ckpt_dir = tmp.path / "qwen35_text_only";
        write_synthetic_qwen3_5_checkpoint(ckpt_dir, build_synthetic_qwen3_5_tensors(), false);
        {
            std::ifstream cfg_in(ckpt_dir / "config.json");
            nlohmann::json cfg = nlohmann::json::parse(cfg_in);
            cfg["tie_word_embeddings"] = true;
            write_text_file(ckpt_dir / "config.json", cfg.dump(2));
        }

        const auto out_warp = tmp.path / "qwen35_text_only.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;

        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->model_id, "qwen3_5");
        EXPECT_EQ(res.value->section_count, 5U);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("pipeline").get<std::string>(), "A");
        EXPECT_FALSE(meta.contains("readout_codes"));
        EXPECT_FALSE(meta.contains("readout_token_ids"));
        EXPECT_TRUE(meta.at("capabilities").at("chat").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("classify").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").contains("classify_modes"));
        EXPECT_FALSE(meta.at("capabilities").contains("max_options"));
        EXPECT_TRUE(meta.at("capabilities").at("tie_word_embeddings").get<bool>());
    }

    // 3. Negative controls: readout.safetensors symlink escaping input_dir and missing interval.
    {
        const auto outside_readout = tmp.path / "outside_readout.safetensors";
        const std::array<SyntheticTensor, 1> outside_vec{
            make_bf16_tensor("weight", {16U, 128U}, 88U),
        };
        write_safetensors_file(outside_readout, outside_vec);

        const auto escape_dir = tmp.path / "qwen35_readout_escape";
        write_synthetic_qwen3_5_checkpoint(escape_dir, build_synthetic_qwen3_5_tensors(), false);
        std::filesystem::create_symlink(outside_readout, escape_dir / "readout.safetensors");

        ConvertOptions opts;
        opts.input_dir = escape_dir;
        opts.output_path = tmp.path / "escape.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("escapes"), std::string::npos) << res.error;
    }
    {
        const auto bad_cfg_dir = tmp.path / "qwen35_missing_interval";
        write_synthetic_qwen3_5_checkpoint(bad_cfg_dir, build_synthetic_qwen3_5_tensors(), false);
        {
            std::ifstream cfg_in(bad_cfg_dir / "config.json");
            nlohmann::json cfg = nlohmann::json::parse(cfg_in);
            cfg["text_config"].erase("layer_types");
            cfg["text_config"].erase("full_attention_interval");
            write_text_file(bad_cfg_dir / "config.json", cfg.dump(2));
        }

        ConvertOptions opts;
        opts.input_dir = bad_cfg_dir;
        opts.output_path = tmp.path / "missing_interval.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("full_attention_interval"), std::string::npos) << res.error;
    }
}

#if defined(WARP_CONVERT_BIN) && defined(WARP_VERIFY_BIN)
int run_process(const std::vector<std::string>& argv_vec) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        std::vector<char*> c_argv;
        c_argv.reserve(argv_vec.size() + 1U);
        for (const std::string& arg : argv_vec) {
            c_argv.push_back(const_cast<char*>(arg.c_str()));
        }
        c_argv.push_back(nullptr);
        ::execv(c_argv[0], c_argv.data());
        ::_exit(127);
    }
    int status = 0;
    if (pid < 0 || ::waitpid(pid, &status, 0) < 0) {
        return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

TEST(CliExecutablesTest, EndToEndWarpConvertAndWarpVerifyBinaries) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "hf_cli";
    const auto out_warp = tmp.path / "cli_out.warp";
    write_synthetic_gemma4_checkpoint(ckpt_dir, build_synthetic_gemma4_tensors(), false);

    EXPECT_EQ(run_process({WARP_CONVERT_BIN, "--help"}), 0);
    EXPECT_NE(run_process({WARP_CONVERT_BIN, "--bogus"}), 0);
    EXPECT_NE(run_process({WARP_CONVERT_BIN, "--input", (tmp.path / "missing").string(), "--output",
                           out_warp.string()}),
              0);
    EXPECT_EQ(run_process({WARP_CONVERT_BIN, "--input", ckpt_dir.string(), "--output",
                           out_warp.string(), "--threads", "2"}),
              0);

    EXPECT_EQ(run_process({WARP_VERIFY_BIN, "--help"}), 0);
    EXPECT_NE(run_process({WARP_VERIFY_BIN, "--bogus"}), 0);
    EXPECT_EQ(run_process({WARP_VERIFY_BIN, out_warp.string(), "--quick"}), 0);
    EXPECT_EQ(run_process({WARP_VERIFY_BIN, out_warp.string(), "--json"}), 0);
    EXPECT_EQ(run_process({WARP_VERIFY_BIN, out_warp.string()}), 0);

    // Tamper 1 bit in header -> warp-verify must exit non-zero.
    {
        std::fstream f(out_warp, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(128);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(128);
        f.write(&b, 1);
    }
    EXPECT_NE(run_process({WARP_VERIFY_BIN, out_warp.string()}), 0);
}
#endif

SyntheticTensor make_stacked_qat_3d_bf16_tensor(std::string name, uint64_t num_experts, uint64_t n,
                                                uint64_t k, uint64_t seed) {
    SyntheticTensor out;
    out.name = std::move(name);
    out.dtype = DType::BF16;
    out.shape = {num_experts, n, k};
    const size_t expert_bytes = static_cast<size_t>(n * k * sizeof(uint16_t));
    out.raw_bytes.reserve(static_cast<size_t>(num_experts) * expert_bytes);
    out.expected_f64.reserve(static_cast<size_t>(num_experts * n * k));

    for (uint64_t e = 0; e < num_experts; ++e) {
        SyntheticTensor slice = make_qat_bf16_tensor("slice", n, k, seed + (e * 17ULL), e == 0ULL);
        out.raw_bytes.insert(out.raw_bytes.end(), slice.raw_bytes.begin(), slice.raw_bytes.end());
        out.expected_f64.insert(out.expected_f64.end(), slice.expected_f64.begin(),
                                slice.expected_f64.end());
    }
    return out;
}

std::vector<SyntheticTensor> build_synthetic_gemma4_moe_tensors() {
    constexpr uint64_t kVocab = 64U;
    constexpr uint64_t kHidden = 128U;
    constexpr uint64_t kDenseInter = 128U;
    constexpr uint64_t kMoeInter = 64U;
    constexpr uint64_t kNumExperts = 4U;
    constexpr uint64_t kHeadDim = 64U;
    constexpr uint64_t kQRows = 128U;
    constexpr uint64_t kKvRows = 64U;

    std::vector<SyntheticTensor> tensors;
    tensors.push_back(
        make_bf16_tensor("model.language_model.embed_tokens.weight", {kVocab, kHidden}, 1U));

    for (uint64_t layer = 0; layer < 2U; ++layer) {
        const std::string p = std::format("model.language_model.layers.{}.", layer);
        const uint64_t base_seed = 100U + (layer * 50U);

        tensors.push_back(
            layer == 0U ? make_f32_tensor(p + "input_layernorm.weight", {kHidden}, base_seed)
                        : make_bf16_tensor(p + "input_layernorm.weight", {kHidden}, base_seed));
        tensors.push_back(make_qat_bf16_tensor(p + "self_attn.q_proj.weight", kQRows, kHidden,
                                               base_seed + 1U, layer == 0U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "self_attn.k_proj.weight", kKvRows, kHidden, base_seed + 2U));
        if (layer == 0U) {
            tensors.push_back(make_qat_bf16_tensor(p + "self_attn.v_proj.weight", kKvRows, kHidden,
                                                   base_seed + 3U));
        }
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.q_norm.weight", {kHeadDim}, base_seed + 4U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.k_norm.weight", {kHeadDim}, base_seed + 5U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "self_attn.o_proj.weight", kHidden, kQRows, base_seed + 6U));
        tensors.push_back(
            make_bf16_tensor(p + "post_attention_layernorm.weight", {kHidden}, base_seed + 7U));
        tensors.push_back(
            make_bf16_tensor(p + "pre_feedforward_layernorm.weight", {kHidden}, base_seed + 8U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "mlp.gate_proj.weight", kDenseInter, kHidden, base_seed + 9U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "mlp.up_proj.weight", kDenseInter, kHidden, base_seed + 10U));
        tensors.push_back(make_qat_bf16_tensor(p + "mlp.down_proj.weight", kHidden, kDenseInter,
                                               base_seed + 11U));
        tensors.push_back(make_bf16_tensor(p + "post_feedforward_layernorm_1.weight", {kHidden},
                                           base_seed + 12U));
        tensors.push_back(
            make_bf16_tensor(p + "router.proj.weight", {kNumExperts, kHidden}, base_seed + 13U));
        tensors.push_back(make_f32_tensor(p + "router.scale", {kHidden}, base_seed + 14U));
        tensors.push_back(
            make_f32_tensor(p + "router.per_expert_scale", {kNumExperts}, base_seed + 15U));
        tensors.push_back(
            make_bf16_tensor(p + "pre_feedforward_layernorm_2.weight", {kHidden}, base_seed + 16U));
        tensors.push_back(make_bf16_tensor(p + "post_feedforward_layernorm_2.weight", {kHidden},
                                           base_seed + 17U));
        tensors.push_back(
            make_bf16_tensor(p + "post_feedforward_layernorm.weight", {kHidden}, base_seed + 18U));
        tensors.push_back(make_f32_tensor(p + "layer_scalar", {1U}, base_seed + 19U));

        // 3D stacked routed expert tensors (NO .weight suffix, matching HF checkpoint).
        tensors.push_back(make_stacked_qat_3d_bf16_tensor(
            p + "experts.gate_up_proj", kNumExperts, kMoeInter * 2U, kHidden, base_seed + 20U));
        tensors.push_back(make_stacked_qat_3d_bf16_tensor(p + "experts.down_proj", kNumExperts,
                                                          kHidden, kMoeInter, base_seed + 30U));
    }

    tensors.push_back(make_bf16_tensor("model.language_model.norm.weight", {kHidden}, 250U));

    // Vision tensors covering every skipped prefix in Phase 14.
    tensors.push_back(
        make_bf16_tensor("model.vision_tower.encoder.layers.0.weight", {32U, 32U}, 300U));
    tensors.push_back(
        make_bf16_tensor("model.embed_vision.embedding_projection.weight", {32U, 32U}, 301U));
    tensors.push_back(make_bf16_tensor("vision_tower.patch_embed.weight", {32U, 32U}, 302U));
    tensors.push_back(make_bf16_tensor("embed_vision.proj.weight", {32U, 32U}, 303U));
    tensors.push_back(make_bf16_tensor("visual.patch_embed.weight", {32U, 32U}, 304U));
    tensors.push_back(make_bf16_tensor("model.visual.blocks.0.weight", {32U, 32U}, 305U));
    return tensors;
}

void write_synthetic_gemma4_moe_checkpoint(const std::filesystem::path& dir,
                                           std::span<const SyntheticTensor> tensors, bool sharded) {
    std::filesystem::create_directories(dir);
    const nlohmann::json config{
        {"model_type", "gemma4"},
        {"tie_word_embeddings", true},
        {"text_config",
         {
             {"model_type", "gemma4_text"},
             {"enable_moe_block", true},
             {"num_hidden_layers", 2},
             {"hidden_size", 128},
             {"intermediate_size", 128},
             {"num_experts", 4},
             {"top_k_experts", 2},
             {"moe_intermediate_size", 64},
             {"head_dim", 64},
             {"global_head_dim", 64},
             {"num_attention_heads", 2},
             {"num_key_value_heads", 1},
             {"num_global_key_value_heads", 1},
             {"vocab_size", 64},
             {"attention_k_eq_v", true},
             {"tie_word_embeddings", true},
             {"layer_types", {"sliding_attention", "full_attention"}},
         }},
    };
    write_text_file(dir / "config.json", config.dump(2));
    write_text_file(
        dir / "tokenizer.json",
        R"({"version":"1.0","model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"▁hello":3}},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}]})");
    write_text_file(dir / "tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})");
    write_text_file(dir / "generation_config.json", R"({"bos_token_id":2,"eos_token_id":[1,106]})");

    if (!sharded) {
        write_safetensors_file(dir / "model.safetensors", tensors);
        return;
    }

    const size_t split = tensors.size() / 2U;
    write_safetensors_file(dir / "model-00001-of-00002.safetensors", tensors.subspan(0, split));
    write_safetensors_file(dir / "model-00002-of-00002.safetensors", tensors.subspan(split));
    nlohmann::json weight_map = nlohmann::json::object();
    for (size_t i = 0; i < tensors.size(); ++i) {
        weight_map[tensors[i].name] =
            (i < split) ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors";
    }
    write_text_file(dir / "model.safetensors.index.json",
                    nlohmann::json({{"weight_map", std::move(weight_map)}}).dump(2));
}

TEST(WarpConvertGemma4MoeTest, Converts3DStackedExpertsUniformFallbackVisionSkipAndRoundtrip) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_moe_tensors();
    StringMap<const SyntheticTensor*> by_name;
    for (const SyntheticTensor& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    const auto single_dir = tmp.path / "moe_single";
    const auto sharded_dir = tmp.path / "moe_sharded";
    write_synthetic_gemma4_moe_checkpoint(single_dir, tensors, false);
    write_synthetic_gemma4_moe_checkpoint(sharded_dir, tensors, true);

    const auto single_warp = tmp.path / "moe_single.warp";
    const auto sharded_warp = tmp.path / "moe_sharded.warp";

    ConvertOptions opts;
    opts.input_dir = single_dir;
    opts.output_path = single_warp;
    opts.num_threads = 2U;
    const auto single_res = convert_hf_to_warp(opts);
    ASSERT_TRUE(single_res.ok()) << single_res.error;
    EXPECT_EQ(single_res.value->arch_id, WarpArchId::GEMMA4);
    EXPECT_EQ(single_res.value->model_id, "gemma4:26b-a4b-it-qat");
    // meta, tokenizer, tensors.index, experts.layout, experts.prof (4K) + embeddings, dense, experts (2M)
    EXPECT_EQ(single_res.value->section_count, 8U);
    // 1 embed + 2 * 17 layer tensors + 1 final norm = 36
    EXPECT_EQ(single_res.value->tensor_count, 36U);
    EXPECT_EQ(single_res.value->quantized_tensors, 8U);

    opts.input_dir = sharded_dir;
    opts.output_path = sharded_warp;
    const auto sharded_res = convert_hf_to_warp(opts);
    ASSERT_TRUE(sharded_res.ok()) << sharded_res.error;
    EXPECT_EQ(single_res.value->header_sha256_hex, sharded_res.value->header_sha256_hex);
    EXPECT_EQ(single_res.value->file_size, sharded_res.value->file_size);

    const VerifyReport quick = verify_warp_file(single_warp, VerifyOptions{.quick = true});
    ASSERT_TRUE(quick.valid) << verify_report_to_text(quick);
    const VerifyReport full =
        verify_warp_file(single_warp, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(full.valid) << verify_report_to_text(full);

    auto wf_res = WarpFile::open(single_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    // Verify section ordering and absence of zero-size experts.scales for INT4_SYM_G32.
    ASSERT_EQ(wf.sections().size(), 8U);
    EXPECT_EQ(section_entry_name(wf.sections()[0]), "meta");
    EXPECT_EQ(section_entry_name(wf.sections()[1]), "tokenizer");
    EXPECT_EQ(section_entry_name(wf.sections()[2]), "tensors.index");
    EXPECT_EQ(section_entry_name(wf.sections()[3]), kSectionExpertsLayout);
    EXPECT_EQ(section_entry_name(wf.sections()[4]), kSectionExpertsProf);
    EXPECT_EQ(section_entry_name(wf.sections()[5]), "embeddings");
    EXPECT_EQ(section_entry_name(wf.sections()[6]), "dense");
    EXPECT_EQ(section_entry_name(wf.sections()[7]), kSectionExperts);
    EXPECT_EQ(wf.find_section(kSectionExpertsScales), nullptr);

    // Check meta capabilities and footprint.
    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
    EXPECT_EQ(meta.at("arch").get<std::string>(), "gemma4");
    EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
    EXPECT_TRUE(meta.at("capabilities").at("moe").get<bool>());
    EXPECT_FALSE(meta.at("footprint").contains(std::string(kSectionExpertsScales)));

    // Check tensors.index: zero vision tensors, zero routed experts, unquantized router & norms.
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorIndex& idx = *idx_res.value;
    for (const WarpTensorDesc& desc : idx.tensors) {
        EXPECT_EQ(desc.name.find("vision_tower"), std::string::npos) << desc.name;
        EXPECT_EQ(desc.name.find("embed_vision"), std::string::npos) << desc.name;
        EXPECT_EQ(desc.name.find("visual"), std::string::npos) << desc.name;
        EXPECT_EQ(desc.name.find(".experts."), std::string::npos) << desc.name;
    }
    const WarpTensorDesc* router_proj0 =
        idx.find("model.language_model.layers.0.router.proj.weight");
    const WarpTensorDesc* router_scale0 = idx.find("model.language_model.layers.0.router.scale");
    const WarpTensorDesc* router_pes0 =
        idx.find("model.language_model.layers.0.router.per_expert_scale");
    ASSERT_NE(router_proj0, nullptr);
    ASSERT_NE(router_scale0, nullptr);
    ASSERT_NE(router_pes0, nullptr);
    EXPECT_EQ(router_proj0->codec, WarpCodec::BF16);
    EXPECT_EQ(router_scale0->codec, WarpCodec::F32);
    EXPECT_EQ(router_pes0->codec, WarpCodec::F32);
    EXPECT_NE(idx.find("model.language_model.layers.0.self_attn.qkv_proj.weight"), nullptr);
    EXPECT_NE(idx.find("model.language_model.layers.1.self_attn.qk_proj.weight"), nullptr);

    // Check experts.layout and uniform experts.prof round-trip.
    auto layout_text = wf.read_section_text(kSectionExpertsLayout);
    ASSERT_TRUE(layout_text.ok()) << layout_text.error;
    auto parsed_layout = parse_moe_layout_json(*layout_text.value);
    ASSERT_TRUE(parsed_layout.ok()) << parsed_layout.error;
    const MoeExpertBlobLayout& layout = *parsed_layout.value;
    EXPECT_EQ(layout.codec, WarpCodec::INT4_SYM_G32);
    EXPECT_EQ(layout.activation, MoeActivation::GeGlu);
    EXPECT_EQ(layout.router_policy, MoeRouterPolicy::PreNormScaledSoftmax);
    EXPECT_EQ(layout.blob_stride_bytes % kWarpAlign4K, 0ULL);
    EXPECT_GT(layout.tail_pad_bytes, 0ULL);

    auto prof_bytes = wf.read_section_bytes(kSectionExpertsProf);
    ASSERT_TRUE(prof_bytes.ok()) << prof_bytes.error;
    auto parsed_prof = parse_moe_prof(*prof_bytes.value, layout.num_layers, layout.num_experts);
    ASSERT_TRUE(parsed_prof.ok()) << parsed_prof.error;
    EXPECT_EQ(parsed_prof.value->flags, kWarpMoeProfFlagUniform);
    for (float f : parsed_prof.value->frequencies) {
        EXPECT_FLOAT_EQ(f, 0.25F);
    }

    // Bit-exact round-trip check for EVERY expert's gate, up, and down matrices plus zero tail-pad.
    auto experts_bytes = wf.read_section_bytes(kSectionExperts);
    ASSERT_TRUE(experts_bytes.ok()) << experts_bytes.error;
    ASSERT_EQ(experts_bytes.value->size(), layout.total_experts_bytes);

    const Tolerances exact_tol{
        .max_abs_err = 0.0,
        .max_rel_l2_err = 0.0,
        .min_cosine_similarity = 1.0,
    };
    for (uint32_t layer = 0U; layer < layout.num_layers; ++layer) {
        const SyntheticTensor& gu_src =
            *by_name.at(std::format("model.language_model.layers.{}.experts.gate_up_proj", layer));
        const SyntheticTensor& dn_src =
            *by_name.at(std::format("model.language_model.layers.{}.experts.down_proj", layer));
        const size_t gate_elems = static_cast<size_t>(
            static_cast<uint64_t>(layout.intermediate_size) * layout.hidden_size);
        const size_t dn_elems = static_cast<size_t>(static_cast<uint64_t>(layout.hidden_size) *
                                                    layout.intermediate_size);

        for (uint32_t e = 0U; e < layout.num_experts; ++e) {
            const std::byte* blob =
                experts_bytes.value->data() + layout.expert_blob_offset(layer, e);

            // Tail padding must be strictly all-zero.
            for (uint64_t p = layout.payload_bytes; p < layout.blob_stride_bytes; ++p) {
                EXPECT_EQ(blob[p], std::byte{0}) << "layer=" << layer << " e=" << e << " p=" << p;
            }

            // Gate sub-plane.
            const auto gate_codes = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(blob + layout.planes.gate_codes_offset),
                static_cast<size_t>(layout.planes.gate_codes_bytes));
            const auto gate_scales = std::span<const uint16_t>(
                reinterpret_cast<const uint16_t*>(blob + layout.planes.gate_scales_offset),
                static_cast<size_t>(layout.planes.gate_scales_bytes / sizeof(uint16_t)));
            auto gate_dq = dequantize_int4_sym_g32(gate_codes, gate_scales,
                                                   layout.intermediate_size, layout.hidden_size);
            ASSERT_TRUE(gate_dq.ok()) << gate_dq.error;
            const auto gate_ref = std::span<const double>(gu_src.expected_f64)
                                      .subspan(e * 2U * gate_elems, gate_elems);
            const std::array<uint64_t, 2> gate_shape{layout.intermediate_size, layout.hidden_size};
            EXPECT_TRUE(
                compare_tensors(gate_ref, floats_to_doubles(*gate_dq.value), gate_shape, exact_tol)
                    .passed);

            // Up sub-plane.
            const auto up_codes = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(blob + layout.planes.up_codes_offset),
                static_cast<size_t>(layout.planes.up_codes_bytes));
            const auto up_scales = std::span<const uint16_t>(
                reinterpret_cast<const uint16_t*>(blob + layout.planes.up_scales_offset),
                static_cast<size_t>(layout.planes.up_scales_bytes / sizeof(uint16_t)));
            auto up_dq = dequantize_int4_sym_g32(up_codes, up_scales, layout.intermediate_size,
                                                 layout.hidden_size);
            ASSERT_TRUE(up_dq.ok()) << up_dq.error;
            const auto up_ref = std::span<const double>(gu_src.expected_f64)
                                    .subspan((e * 2U * gate_elems) + gate_elems, gate_elems);
            EXPECT_TRUE(
                compare_tensors(up_ref, floats_to_doubles(*up_dq.value), gate_shape, exact_tol)
                    .passed);

            // Down sub-plane.
            const auto dn_codes = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(blob + layout.planes.down_codes_offset),
                static_cast<size_t>(layout.planes.down_codes_bytes));
            const auto dn_scales = std::span<const uint16_t>(
                reinterpret_cast<const uint16_t*>(blob + layout.planes.down_scales_offset),
                static_cast<size_t>(layout.planes.down_scales_bytes / sizeof(uint16_t)));
            auto dn_dq = dequantize_int4_sym_g32(dn_codes, dn_scales, layout.hidden_size,
                                                 layout.intermediate_size);
            ASSERT_TRUE(dn_dq.ok()) << dn_dq.error;
            const auto dn_ref =
                std::span<const double>(dn_src.expected_f64).subspan(e * dn_elems, dn_elems);
            const std::array<uint64_t, 2> dn_shape{layout.hidden_size, layout.intermediate_size};
            EXPECT_TRUE(
                compare_tensors(dn_ref, floats_to_doubles(*dn_dq.value), dn_shape, exact_tol)
                    .passed);
        }
    }
}

TEST(WarpConvertGemma4MoeTest, CustomExpertProfileMxfp8LmHeadAndNegativeControls) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_moe_tensors();
    const auto ckpt_dir = tmp.path / "moe_custom";
    write_synthetic_gemma4_moe_checkpoint(ckpt_dir, tensors, false);

    // 1. Custom JSON profile + --mxfp8-lm-head + --no-fuse-gate-up.
    const auto json_prof_path = tmp.path / "custom_profile.json";
    write_text_file(
        json_prof_path,
        R"({"num_layers":2,"num_experts":4,"frequencies":[[0.6,0.2,0.15,0.05],[0.1,0.4,0.4,0.1]]})");
    const auto out_json = tmp.path / "moe_custom_json.warp";
    {
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_json;
        opts.expert_profile_path = json_prof_path;
        opts.mxfp8_lm_head = true;
        opts.fuse_gate_up = false;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        ASSERT_TRUE(verify_warp_file(out_json, VerifyOptions{.quick = false}).valid);

        auto wf = WarpFile::open(out_json);
        ASSERT_TRUE(wf.ok()) << wf.error;
        auto prof_bytes = wf.value->read_section_bytes(kSectionExpertsProf);
        ASSERT_TRUE(prof_bytes.ok()) << prof_bytes.error;
        auto prof = parse_moe_prof(*prof_bytes.value, 2U, 4U);
        ASSERT_TRUE(prof.ok()) << prof.error;
        EXPECT_EQ(prof.value->flags, 0U);
        EXPECT_FLOAT_EQ(prof.value->frequencies[0], 0.6F);
        EXPECT_FLOAT_EQ(prof.value->frequencies[5], 0.4F);

        auto idx = wf.value->load_tensor_index();
        ASSERT_TRUE(idx.ok()) << idx.error;
        EXPECT_NE(idx.value->find("model.language_model.lm_head.weight"), nullptr);
        EXPECT_NE(idx.value->find("model.language_model.layers.0.mlp.gate_proj.weight"), nullptr);
        EXPECT_NE(idx.value->find("model.language_model.layers.0.mlp.up_proj.weight"), nullptr);
    }

    // 2. Binary .prof profile round-trip matches JSON profile identically.
    const MoeExpertProfile bin_prof{
        .num_layers = 2U,
        .num_experts = 4U,
        .flags = 0U,
        .frequencies = {0.6F, 0.2F, 0.15F, 0.05F, 0.1F, 0.4F, 0.4F, 0.1F},
    };
    const auto bin_prof_bytes = serialize_moe_prof(bin_prof);
    ASSERT_TRUE(bin_prof_bytes.ok());
    const auto bin_prof_path = tmp.path / "custom_profile.prof";
    {
        std::ofstream out(bin_prof_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bin_prof_bytes.value->data()),
                  static_cast<std::streamsize>(bin_prof_bytes.value->size()));
    }
    const auto out_bin = tmp.path / "moe_custom_bin.warp";
    {
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_bin;
        opts.expert_profile_path = bin_prof_path;
        opts.mxfp8_lm_head = true;
        opts.fuse_gate_up = false;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        auto wf_j = WarpFile::open(out_json);
        auto wf_b = WarpFile::open(out_bin);
        ASSERT_TRUE(wf_j.ok() && wf_b.ok());
        EXPECT_EQ(wf_j.value->header_sha256_hex(), wf_b.value->header_sha256_hex());
    }

    // 3. Negative controls: enable_moe_block=false, wrong profile shape, NaN in 3D experts tensor.
    {
        const auto dir = tmp.path / "moe_disabled";
        write_synthetic_gemma4_moe_checkpoint(dir, tensors, false);
        std::ifstream cfg_in(dir / "config.json");
        nlohmann::json cfg = nlohmann::json::parse(cfg_in);
        cfg["text_config"]["enable_moe_block"] = false;
        write_text_file(dir / "config.json", cfg.dump(2));

        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "moe_disabled.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("enable_moe_block"), std::string::npos) << res.error;
    }
    {
        const auto bad_prof_path = tmp.path / "wrong_shape.json";
        write_text_file(bad_prof_path,
                        R"({"num_layers":1,"num_experts":4,"frequencies":[[1,0,0,0]]})");
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = tmp.path / "bad_prof.warp";
        opts.expert_profile_path = bad_prof_path;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    {
        std::vector<SyntheticTensor> nan_tensors = tensors;
        for (SyntheticTensor& t : nan_tensors) {
            if (t.name == "model.language_model.layers.1.experts.gate_up_proj") {
                const uint16_t bf16_nan = 0x7FC0U;
                std::memcpy(t.raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
                break;
            }
        }
        const auto nan_dir = tmp.path / "moe_nan_expert";
        write_synthetic_gemma4_moe_checkpoint(nan_dir, nan_tensors, false);
        const auto nan_out = tmp.path / "moe_nan_expert.warp";
        ConvertOptions opts;
        opts.input_dir = nan_dir;
        opts.output_path = nan_out;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(nan_out));
    }
}

TEST(WarpConvertDrafterMtpTest, ConvertsGemma4DenseAndMoeInt4DraftersRoundtrip) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // 1. Gemma 4 12B dense + official-style 4L MTP assistant in INT4_SYM_G32 + MXFP8 lm_head.
    {
        const auto base_dir = tmp.path / "gemma4_dense_base";
        write_synthetic_gemma4_checkpoint(base_dir, build_synthetic_gemma4_tensors(), false);

        const auto drafter_dir = tmp.path /
                                 "models--google--gemma-4-12B-it-qat-q4_0-unquantized-assistant" /
                                 "snapshots" / "18934064dd4c";
        const std::vector<SyntheticTensor> drafter_tensors =
            build_synthetic_drafter_mtp_tensors(128U, 64U, 128U, 64U, 2U, 64U, 64U, 4U);
        StringMap<const SyntheticTensor*> by_name;
        for (const SyntheticTensor& t : drafter_tensors) {
            by_name.emplace(t.name, &t);
        }
        write_synthetic_drafter_mtp_checkpoint(drafter_dir, drafter_tensors,
                                               "gemma4_unified_assistant", 128U, 64U, 128U, 64U, 2U,
                                               1U, 1U, 64U, 64U, 4U, false);

        const auto out_1t = tmp.path / "dense_mtp_int4_1t.warp";
        const auto out_2t = tmp.path / "dense_mtp_int4_2t.warp";
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = out_1t;
        opts.drafter_dir = drafter_dir;
        opts.mxfp8_lm_head = true;
        opts.num_threads = 1U;
        const auto res1 = convert_hf_to_warp(opts);
        ASSERT_TRUE(res1.ok()) << res1.error;

        opts.output_path = out_2t;
        opts.num_threads = 2U;
        const auto res2 = convert_hf_to_warp(opts);
        ASSERT_TRUE(res2.ok()) << res2.error;
        EXPECT_EQ(res1.value->header_sha256_hex, res2.value->header_sha256_hex);
        EXPECT_EQ(res1.value->file_size, res2.value->file_size);

        // meta, tokenizer, tensors.index (4K) + embeddings, dense, drafter/mtp (2M) = 6 sections.
        EXPECT_EQ(res2.value->section_count, 6U);
        // Base 25 (with MXFP8 lm_head) + 44 drafter tensors = 69 tensors.
        EXPECT_EQ(res2.value->tensor_count, 69U);
        // Base 9 + 19 drafter quantized = 28 quantized tensors.
        EXPECT_EQ(res2.value->quantized_tensors, 28U);

        ASSERT_TRUE(verify_warp_file(out_2t, VerifyOptions{.quick = true}).valid);
        const VerifyReport full =
            verify_warp_file(out_2t, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_2t);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        const SectionEntry* drafter_sec = wf.find_section(kSectionDrafterMtp);
        ASSERT_NE(drafter_sec, nullptr);
        EXPECT_EQ(drafter_sec->alignment, kWarpAlign2M);
        EXPECT_EQ(section_entry_name(wf.sections().back()), kSectionDrafterMtp);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("mtp").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("suffix_drafter").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("audio").get<bool>());
        EXPECT_EQ(meta.at("footprint").at(std::string(kSectionDrafterMtp)).get<uint64_t>(),
                  drafter_sec->size);

        const nlohmann::json& dr = meta.at("drafter");
        EXPECT_EQ(dr.at("type").get<std::string>(), "frozen_kv_mtp");
        EXPECT_EQ(dr.at("model_type").get<std::string>(), "gemma4_unified_assistant");
        EXPECT_EQ(dr.at("hidden_size").get<uint64_t>(), 64ULL);
        EXPECT_EQ(dr.at("intermediate_size").get<uint64_t>(), 128ULL);
        EXPECT_EQ(dr.at("num_layers").get<uint64_t>(), 4ULL);
        EXPECT_EQ(dr.at("backbone_hidden_size").get<uint64_t>(), 128ULL);
        EXPECT_EQ(dr.at("target_swa_layer").get<uint64_t>(), 0ULL);
        EXPECT_EQ(dr.at("target_global_layer").get<uint64_t>(), 1ULL);
        EXPECT_EQ(dr.at("head_dim").get<uint64_t>(), 64ULL);
        EXPECT_EQ(dr.at("global_head_dim").get<uint64_t>(), 64ULL);
        EXPECT_EQ(dr.at("num_attention_heads").get<uint64_t>(), 2ULL);
        EXPECT_EQ(dr.at("num_key_value_heads").get<uint64_t>(), 1ULL);
        EXPECT_EQ(dr.at("num_global_key_value_heads").get<uint64_t>(), 1ULL);
        EXPECT_EQ(dr.at("sliding_window").get<uint64_t>(), 1024ULL);
        EXPECT_DOUBLE_EQ(dr.at("rms_norm_eps").get<double>(), 1.0e-6);
        EXPECT_DOUBLE_EQ(dr.at("final_logit_softcapping").get<double>(), 0.0);
        EXPECT_FALSE(dr.at("use_ordered_embeddings").get<bool>());
        EXPECT_EQ(dr.at("body_codec").get<std::string>(), "INT4_SYM_G32");
        EXPECT_EQ(dr.at("lm_head_codec").get<std::string>(), "MXFP8");
        EXPECT_EQ(dr.at("repo").get<std::string>(),
                  "google/gemma-4-12B-it-qat-q4_0-unquantized-assistant");
        EXPECT_EQ(dr.at("revision").get<std::string>(), "18934064dd4c");

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;
        auto dr_bytes_res = wf.read_section_bytes(kSectionDrafterMtp);
        ASSERT_TRUE(dr_bytes_res.ok()) << dr_bytes_res.error;
        const std::vector<std::byte>& dr_bytes = *dr_bytes_res.value;

        const Tolerances exact_tol{
            .max_abs_err = 0.0,
            .max_rel_l2_err = 0.0,
            .min_cosine_similarity = 1.0,
        };
        const WarpTensorDesc* pre = idx.find("drafter.mtp.pre_projection.weight");
        const WarpTensorDesc* post = idx.find("drafter.mtp.post_projection.weight");
        const WarpTensorDesc* norm = idx.find("drafter.mtp.norm.weight");
        const WarpTensorDesc* gu0 = idx.find("drafter.mtp.layers.0.mlp.gate_up_proj.weight");
        const WarpTensorDesc* lm = idx.find("drafter.mtp.lm_head.weight");
        ASSERT_NE(pre, nullptr);
        ASSERT_NE(post, nullptr);
        ASSERT_NE(norm, nullptr);
        ASSERT_NE(gu0, nullptr);
        ASSERT_NE(lm, nullptr);
        EXPECT_EQ(pre->section, kSectionDrafterMtp);
        EXPECT_EQ(pre->codec, WarpCodec::INT4_SYM_G32);
        EXPECT_EQ(lm->codec, WarpCodec::MXFP8);
        EXPECT_EQ(gu0->fused_slices.size(), 2U);

        // Bit-exact round-trip check for pre_projection INT4_SYM_G32.
        const auto pre_codes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(dr_bytes.data() + pre->data_offset),
            static_cast<size_t>(pre->data_size));
        const auto pre_scales = std::span<const uint16_t>(
            reinterpret_cast<const uint16_t*>(dr_bytes.data() + pre->scales_offset),
            static_cast<size_t>(pre->scales_size / sizeof(uint16_t)));
        auto pre_dq = dequantize_int4_sym_g32(pre_codes, pre_scales, pre->shape[0], pre->shape[1]);
        ASSERT_TRUE(pre_dq.ok()) << pre_dq.error;
        const SyntheticTensor& pre_src = *by_name.at("pre_projection.weight");
        EXPECT_TRUE(compare_tensors(pre_src.expected_f64, floats_to_doubles(*pre_dq.value),
                                    pre_src.shape, exact_tol)
                        .passed);

        // Bit-exact MXFP8 round-trip check for drafter.mtp.lm_head.weight.
        const SyntheticTensor& emb_src = *by_name.at("model.embed_tokens.weight");
        std::vector<uint16_t> emb_bf16(emb_src.raw_bytes.size() / sizeof(uint16_t));
        std::memcpy(emb_bf16.data(), emb_src.raw_bytes.data(), emb_src.raw_bytes.size());
        std::vector<uint8_t> exp_codes(static_cast<size_t>(lm->data_size), 0xA5U);
        std::vector<uint8_t> exp_scales(static_cast<size_t>(lm->scales_size), 0xA5U);
        ASSERT_TRUE(quantize_mxfp8_g32_bf16_rows(emb_bf16, lm->shape[0], lm->shape[1], exp_codes,
                                                 exp_scales));
        EXPECT_EQ(
            std::memcmp(dr_bytes.data() + lm->data_offset, exp_codes.data(), exp_codes.size()), 0);
        EXPECT_EQ(
            std::memcmp(dr_bytes.data() + lm->scales_offset, exp_scales.data(), exp_scales.size()),
            0);
    }

    // 2. Gemma 4 26B MoE + MTP assistant in locked INT4_SYM_G32 body codec + MXFP8 lm_head.
    {
        const auto moe_dir = tmp.path / "gemma4_moe_base";
        write_synthetic_gemma4_moe_checkpoint(moe_dir, build_synthetic_gemma4_moe_tensors(), false);

        const auto drafter_dir = tmp.path / "gemma4_moe_drafter";
        const std::vector<SyntheticTensor> drafter_tensors =
            build_synthetic_drafter_mtp_tensors(128U, 64U, 128U, 64U, 2U, 64U, 64U, 2U);
        StringMap<const SyntheticTensor*> by_name;
        for (const SyntheticTensor& t : drafter_tensors) {
            by_name.emplace(t.name, &t);
        }
        write_synthetic_drafter_mtp_checkpoint(drafter_dir, drafter_tensors, "gemma4_assistant",
                                               128U, 64U, 128U, 64U, 2U, 1U, 1U, 64U, 64U, 2U,
                                               false);

        const auto out_int4 = tmp.path / "moe_mtp_int4.warp";
        ConvertOptions opts;
        opts.input_dir = moe_dir;
        opts.output_path = out_int4;
        opts.drafter_dir = drafter_dir;
        opts.drafter_repo = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant";
        opts.drafter_revision = "9537141506fe";
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        // 8 MoE sections + drafter/mtp = 9 sections.
        EXPECT_EQ(res.value->section_count, 9U);

        ASSERT_TRUE(verify_warp_file(out_int4, VerifyOptions{.quick = true}).valid);
        const VerifyReport full =
            verify_warp_file(out_int4, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_int4);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        ASSERT_EQ(wf.sections().size(), 9U);
        EXPECT_EQ(section_entry_name(wf.sections()[7]), kSectionExperts);
        EXPECT_EQ(section_entry_name(wf.sections()[8]), kSectionDrafterMtp);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("moe").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("mtp").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("suffix_drafter").get<bool>());
        EXPECT_EQ(meta.at("drafter").at("model_type").get<std::string>(), "gemma4_assistant");
        EXPECT_EQ(meta.at("drafter").at("body_codec").get<std::string>(), "INT4_SYM_G32");
        EXPECT_EQ(meta.at("drafter").at("lm_head_codec").get<std::string>(), "MXFP8");
        EXPECT_EQ(meta.at("drafter").at("repo").get<std::string>(), opts.drafter_repo);
        EXPECT_EQ(meta.at("drafter").at("revision").get<std::string>(), opts.drafter_revision);

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorDesc* pre = idx_res.value->find("drafter.mtp.pre_projection.weight");
        ASSERT_NE(pre, nullptr);
        EXPECT_EQ(pre->codec, WarpCodec::INT4_SYM_G32);

        auto dr_bytes_res = wf.read_section_bytes(kSectionDrafterMtp);
        ASSERT_TRUE(dr_bytes_res.ok()) << dr_bytes_res.error;
        const auto pre_codes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(dr_bytes_res.value->data() + pre->data_offset),
            static_cast<size_t>(pre->data_size));
        const auto pre_scales = std::span<const uint16_t>(
            reinterpret_cast<const uint16_t*>(dr_bytes_res.value->data() + pre->scales_offset),
            static_cast<size_t>(pre->scales_size / sizeof(uint16_t)));
        auto pre_dq = dequantize_int4_sym_g32(pre_codes, pre_scales, pre->shape[0], pre->shape[1]);
        ASSERT_TRUE(pre_dq.ok()) << pre_dq.error;
        const SyntheticTensor& pre_src = *by_name.at("pre_projection.weight");
        const Tolerances exact_tol{
            .max_abs_err = 0.0,
            .max_rel_l2_err = 0.0,
            .min_cosine_similarity = 1.0,
        };
        EXPECT_TRUE(compare_tensors(pre_src.expected_f64, floats_to_doubles(*pre_dq.value),
                                    pre_src.shape, exact_tol)
                        .passed);
    }
}

TEST(WarpConvertDrafterMtpTest, NegativeControlsRejectMismatchedOrInvalidDrafters) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto base_dir = tmp.path / "base_gemma4";
    write_synthetic_gemma4_checkpoint(base_dir, build_synthetic_gemma4_tensors(), false);

    // 1. Mismatched backbone_hidden_size.
    {
        const auto dr_dir = tmp.path / "bad_backbone";
        write_synthetic_drafter_mtp_checkpoint(
            dr_dir, build_synthetic_drafter_mtp_tensors(256U, 64U, 128U, 64U),
            "gemma4_unified_assistant", 256U, 64U, 128U, 64U);
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "bad_backbone.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("backbone_hidden_size"), std::string::npos) << res.error;
    }

    // 2. Mismatched vocab_size.
    {
        const auto dr_dir = tmp.path / "bad_vocab";
        write_synthetic_drafter_mtp_checkpoint(
            dr_dir, build_synthetic_drafter_mtp_tensors(128U, 64U, 128U, 128U),
            "gemma4_unified_assistant", 128U, 64U, 128U, 128U);
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "bad_vocab.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("vocab_size"), std::string::npos) << res.error;
    }

    // 3. Mismatched num_global_key_value_heads.
    {
        const auto dr_dir = tmp.path / "bad_gkv";
        write_synthetic_drafter_mtp_checkpoint(dr_dir, build_synthetic_drafter_mtp_tensors(),
                                               "gemma4_unified_assistant", 128U, 64U, 128U, 64U, 2U,
                                               1U, 2U);
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "bad_gkv.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("num_global_key_value_heads"), std::string::npos) << res.error;
    }

    // 4. Unsupported use_ordered_embeddings=true.
    {
        const auto dr_dir = tmp.path / "bad_ordered";
        write_synthetic_drafter_mtp_checkpoint(dr_dir, build_synthetic_drafter_mtp_tensors(),
                                               "gemma4_unified_assistant", 128U, 64U, 128U, 64U, 2U,
                                               1U, 1U, 64U, 64U, 2U, true);
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "bad_ordered.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("use_ordered_embeddings"), std::string::npos) << res.error;
    }

    // 5. Non-finite BF16 weight inside drafter fails cleanly under INT4_SYM_G32.
    {
        std::vector<SyntheticTensor> bad_tensors = build_synthetic_drafter_mtp_tensors();
        const uint16_t bf16_nan = 0x7FC0U;
        std::memcpy(bad_tensors[0].raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
        const auto dr_dir = tmp.path / "bad_nan_drafter_int4";
        write_synthetic_drafter_mtp_checkpoint(dr_dir, bad_tensors);
        const auto out_path = tmp.path / "bad_nan_drafter_int4.warp";
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = out_path;
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out_path));
    }

    // 6. Unsupported target architecture (qwen3_5) rejects drafter_dir.
    {
        const auto q35_dir = tmp.path / "qwen35_target";
        write_synthetic_qwen3_5_checkpoint(q35_dir, build_synthetic_qwen3_5_tensors(), true, false);
        const auto dr_dir = tmp.path / "valid_drafter_for_q35";
        write_synthetic_drafter_mtp_checkpoint(dr_dir, build_synthetic_drafter_mtp_tensors());
        MockCpuQuantBackend mock;
        const ConvertQuantBackend backend = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = q35_dir;
        opts.output_path = tmp.path / "q35_with_drafter.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts, &backend);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("drafter/mtp"), std::string::npos) << res.error;
    }
}

std::vector<SyntheticTensor> drop_synthetic_tensor(std::span<const SyntheticTensor> tensors,
                                                   std::string_view drop_name) {
    std::vector<SyntheticTensor> out;
    out.reserve(tensors.size());
    for (const SyntheticTensor& t : tensors) {
        if (t.name != drop_name) {
            out.push_back(t);
        }
    }
    return out;
}

nlohmann::json load_json_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in);
}

std::vector<SyntheticTensor> replace_synthetic_tensor(std::span<const SyntheticTensor> tensors,
                                                      SyntheticTensor replacement) {
    std::vector<SyntheticTensor> out(tensors.begin(), tensors.end());
    for (SyntheticTensor& t : out) {
        if (t.name == replacement.name) {
            t = std::move(replacement);
            break;
        }
    }
    return out;
}

std::vector<SyntheticTensor> set_synthetic_tensor_dtype(std::span<const SyntheticTensor> tensors,
                                                        std::string_view name, DType dtype) {
    std::vector<SyntheticTensor> out(tensors.begin(), tensors.end());
    for (SyntheticTensor& t : out) {
        if (t.name == name) {
            t.dtype = dtype;
            break;
        }
    }
    return out;
}

TEST(WarpConvertNegativeTest, Gemma4DenseConfigAndMissingTensorErrors) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();

    const auto cfg_dir = tmp.path / "gemma4_cfg_err";
    write_synthetic_gemma4_checkpoint(cfg_dir, tensors, false);
    const nlohmann::json base_cfg = load_json_file(cfg_dir / "config.json");

    auto run_bad_cfg = [&](std::string_view tag, const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = base_cfg;
        mut(cfg);
        write_text_file(cfg_dir / "config.json", cfg.dump(2));
        ConvertOptions opts;
        opts.input_dir = cfg_dir;
        opts.output_path = tmp.path / ("gemma4_cfg_" + std::string(tag) + ".warp");
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_bad_cfg("bad_text_cfg", [](nlohmann::json& c) { c["text_config"] = 42; });
    run_bad_cfg("zero_layers",
                [](nlohmann::json& c) { c["text_config"]["num_hidden_layers"] = 0; });
    run_bad_cfg("bad_keqv", [](nlohmann::json& c) { c["text_config"]["attention_k_eq_v"] = "no"; });
    run_bad_cfg("bad_layer_types", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] = nlohmann::json::array({"sliding_attention"});
    });
    run_bad_cfg("bad_text_tie",
                [](nlohmann::json& c) { c["text_config"]["tie_word_embeddings"] = "yes"; });
    run_bad_cfg("bad_root_tie", [](nlohmann::json& c) {
        c["text_config"].erase("tie_word_embeddings");
        c["tie_word_embeddings"] = "yes";
    });

    constexpr std::array<std::string_view, 8> kDropNames = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.norm.weight",
    };
    for (size_t i = 0U; i < kDropNames.size(); ++i) {
        const auto dir = tmp.path / std::format("gemma4_drop_{}", i);
        write_synthetic_gemma4_checkpoint(dir, drop_synthetic_tensor(tensors, kDropNames[i]),
                                          false);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / std::format("gemma4_drop_{}.warp", i);
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << kDropNames[i];
    }

    // MXFP8 lm_head fails cleanly when embed_tokens K is not divisible by 32.
    const std::vector<SyntheticTensor> bad_lm_tensors = replace_synthetic_tensor(
        tensors, make_bf16_tensor("model.language_model.embed_tokens.weight", {64U, 16U}, 9U));
    const auto bad_lm_dir = tmp.path / "gemma4_bad_mxfp8_lm";
    write_synthetic_gemma4_checkpoint(bad_lm_dir, bad_lm_tensors, false);
    ConvertOptions lm_opts;
    lm_opts.input_dir = bad_lm_dir;
    lm_opts.output_path = tmp.path / "gemma4_bad_mxfp8_lm.warp";
    lm_opts.mxfp8_lm_head = true;
    EXPECT_FALSE(convert_hf_to_warp(lm_opts).ok());
}

TEST(WarpConvertGemma4MoeTest, RejectsInvalidMoeConfigsRoutersAndExperts) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_moe_tensors();

    const auto cfg_dir = tmp.path / "moe_cfg_err";
    write_synthetic_gemma4_moe_checkpoint(cfg_dir, tensors, false);
    const nlohmann::json base_cfg = load_json_file(cfg_dir / "config.json");

    auto run_bad_cfg = [&](std::string_view tag, const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = base_cfg;
        mut(cfg);
        write_text_file(cfg_dir / "config.json", cfg.dump(2));
        ConvertOptions opts;
        opts.input_dir = cfg_dir;
        opts.output_path = tmp.path / ("moe_cfg_" + std::string(tag) + ".warp");
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_bad_cfg("bad_text_cfg", [](nlohmann::json& c) { c["text_config"] = 42; });
    run_bad_cfg("bad_text_moe_flag",
                [](nlohmann::json& c) { c["text_config"]["enable_moe_block"] = "yes"; });
    run_bad_cfg("bad_root_moe_flag", [](nlohmann::json& c) {
        c["text_config"].erase("enable_moe_block");
        c["enable_moe_block"] = "yes";
    });
    run_bad_cfg("zero_layers",
                [](nlohmann::json& c) { c["text_config"]["num_hidden_layers"] = 0; });
    run_bad_cfg("zero_hidden", [](nlohmann::json& c) { c["text_config"]["hidden_size"] = 0; });
    run_bad_cfg("zero_experts", [](nlohmann::json& c) { c["text_config"]["num_experts"] = 0; });
    run_bad_cfg("bad_topk", [](nlohmann::json& c) { c["text_config"]["top_k_experts"] = 99; });
    run_bad_cfg("zero_moe_inter",
                [](nlohmann::json& c) { c["text_config"]["moe_intermediate_size"] = 0; });
    run_bad_cfg("unaligned_moe_inter",
                [](nlohmann::json& c) { c["text_config"]["moe_intermediate_size"] = 33; });
    run_bad_cfg("bad_keqv", [](nlohmann::json& c) { c["text_config"]["attention_k_eq_v"] = "no"; });
    run_bad_cfg("bad_layer_types", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] = nlohmann::json::array({"sliding_attention"});
    });
    run_bad_cfg("bad_text_tie",
                [](nlohmann::json& c) { c["text_config"]["tie_word_embeddings"] = "yes"; });
    run_bad_cfg("bad_root_tie", [](nlohmann::json& c) {
        c["text_config"].erase("tie_word_embeddings");
        c["tie_word_embeddings"] = "yes";
    });
    run_bad_cfg("untied_lm",
                [](nlohmann::json& c) { c["text_config"]["tie_word_embeddings"] = false; });

    constexpr std::array<std::pair<std::string_view, bool>, 13> kDropCases{{
        {"model.language_model.embed_tokens.weight", true},
        {"model.language_model.layers.0.input_layernorm.weight", true},
        {"model.language_model.layers.0.mlp.gate_proj.weight", true},
        {"model.language_model.layers.0.mlp.gate_proj.weight", false},
        {"model.language_model.layers.0.mlp.up_proj.weight", false},
        {"model.language_model.layers.0.mlp.down_proj.weight", true},
        {"model.language_model.layers.0.post_feedforward_layernorm_1.weight", true},
        {"model.language_model.layers.0.router.proj.weight", true},
        {"model.language_model.layers.0.router.scale", true},
        {"model.language_model.layers.0.router.per_expert_scale", true},
        {"model.language_model.layers.0.post_feedforward_layernorm.weight", true},
        {"model.language_model.layers.0.experts.gate_up_proj", true},
        {"model.language_model.layers.0.experts.down_proj", true},
    }};
    for (size_t i = 0U; i < kDropCases.size(); ++i) {
        const auto& [name, fuse] = kDropCases[i];
        const auto dir = tmp.path / std::format("moe_drop_{}", i);
        write_synthetic_gemma4_moe_checkpoint(dir, drop_synthetic_tensor(tensors, name), false);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / std::format("moe_drop_{}.warp", i);
        opts.fuse_gate_up = fuse;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << name;
    }

    // Missing final norm.
    {
        const auto dir = tmp.path / "moe_drop_norm";
        write_synthetic_gemma4_moe_checkpoint(
            dir, drop_synthetic_tensor(tensors, "model.language_model.norm.weight"), false);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "moe_drop_norm.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }

    // Bad shapes & non-float dtypes for embed, router, and 3D expert tensors.
    auto run_mutated_tensors = [&](std::string_view tag, std::span<const SyntheticTensor> mutated) {
        const auto dir = tmp.path / ("moe_mut_" + std::string(tag));
        write_synthetic_gemma4_moe_checkpoint(dir, mutated, false);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / ("moe_mut_" + std::string(tag) + ".warp");
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_mutated_tensors(
        "bad_embed_shape",
        replace_synthetic_tensor(
            tensors, make_bf16_tensor("model.language_model.embed_tokens.weight", {64U, 64U}, 1U)));
    run_mutated_tensors(
        "bad_router_shape",
        replace_synthetic_tensor(
            tensors,
            make_bf16_tensor("model.language_model.layers.0.router.proj.weight", {2U, 128U}, 13U)));
    run_mutated_tensors(
        "bad_gu_dtype",
        set_synthetic_tensor_dtype(tensors, "model.language_model.layers.0.experts.gate_up_proj",
                                   DType::I16));
    run_mutated_tensors(
        "bad_gu_shape",
        replace_synthetic_tensor(tensors, make_stacked_qat_3d_bf16_tensor(
                                              "model.language_model.layers.0.experts.gate_up_proj",
                                              4U, 64U, 128U, 20U)));
    run_mutated_tensors(
        "bad_dn_dtype",
        set_synthetic_tensor_dtype(tensors, "model.language_model.layers.0.experts.down_proj",
                                   DType::I16));
    run_mutated_tensors(
        "bad_dn_shape",
        replace_synthetic_tensor(
            tensors, make_stacked_qat_3d_bf16_tensor(
                         "model.language_model.layers.0.experts.down_proj", 4U, 128U, 32U, 30U)));
}

TEST(WarpConvertDrafterMtpTest, CoversDrafterConfigCompatAndLayerTypeErrors) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> base_tensors = build_synthetic_gemma4_tensors();
    const std::vector<SyntheticTensor> dr_tensors = build_synthetic_drafter_mtp_tensors();

    const auto base_dir = tmp.path / "base_cfg_test";
    write_synthetic_gemma4_checkpoint(base_dir, base_tensors, false);
    const nlohmann::json orig_base_cfg = load_json_file(base_dir / "config.json");

    const auto dr_dir = tmp.path / "drafter_cfg_test";
    write_synthetic_drafter_mtp_checkpoint(dr_dir, dr_tensors);
    const nlohmann::json orig_dr_cfg = load_json_file(dr_dir / "config.json");

    // 1. Positive control: target sliding_window inheritance, default rms_norm_eps, positive
    //    final_logit_softcapping, and default drafter repo/revision fallback.
    {
        nlohmann::json base_sw = orig_base_cfg;
        base_sw["text_config"]["sliding_window"] = 1024;
        write_text_file(base_dir / "config.json", base_sw.dump(2));

        nlohmann::json dr_inherit = orig_dr_cfg;
        dr_inherit["text_config"].erase("sliding_window");
        dr_inherit["text_config"].erase("rms_norm_eps");
        dr_inherit["text_config"]["final_logit_softcapping"] = 30.0;
        write_text_file(dr_dir / "config.json", dr_inherit.dump(2));

        const auto out_warp = tmp.path / "drafter_inherit_ok.warp";
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        ASSERT_TRUE(verify_warp_file(out_warp, VerifyOptions{.quick = false}).valid);

        auto wf = WarpFile::open(out_warp);
        ASSERT_TRUE(wf.ok()) << wf.error;
        auto meta_text = wf.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("drafter").at("sliding_window").get<uint64_t>(), 1024ULL);
        EXPECT_DOUBLE_EQ(meta.at("drafter").at("rms_norm_eps").get<double>(), 1.0e-6);
        EXPECT_DOUBLE_EQ(meta.at("drafter").at("final_logit_softcapping").get<double>(), 30.0);
        EXPECT_EQ(meta.at("drafter").at("revision").get<std::string>(), "local");
    }

    // 2. Target config geometry errors and target/drafter sliding_window mismatch.
    write_text_file(dr_dir / "config.json", orig_dr_cfg.dump(2));
    auto run_bad_target = [&](std::string_view tag,
                              const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = orig_base_cfg;
        mut(cfg);
        write_text_file(base_dir / "config.json", cfg.dump(2));
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / ("dr_target_" + std::string(tag) + ".warp");
        opts.drafter_dir = dr_dir;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_bad_target("missing_head_dim",
                   [](nlohmann::json& c) { c["text_config"].erase("head_dim"); });
    run_bad_target("bad_gkv_heads",
                   [](nlohmann::json& c) { c["text_config"]["num_global_key_value_heads"] = 0; });
    run_bad_target("bad_sw", [](nlohmann::json& c) { c["text_config"]["sliding_window"] = 0; });
    run_bad_target("sw_mismatch",
                   [](nlohmann::json& c) { c["text_config"]["sliding_window"] = 512; });
    run_bad_target("no_swa_layers", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] =
            nlohmann::json::array({"full_attention", "full_attention"});
    });

    // Target with no full_attention layers rejects a drafter that uses full_attention.
    {
        std::vector<SyntheticTensor> all_swa_tensors = base_tensors;
        all_swa_tensors.push_back(make_qat_bf16_tensor(
            "model.language_model.layers.1.self_attn.v_proj.weight", 64U, 128U, 33U));
        const auto swa_dir = tmp.path / "base_all_swa";
        write_synthetic_gemma4_checkpoint(swa_dir, all_swa_tensors, false);
        nlohmann::json swa_cfg = orig_base_cfg;
        swa_cfg["text_config"]["layer_types"] =
            nlohmann::json::array({"sliding_attention", "sliding_attention"});
        write_text_file(swa_dir / "config.json", swa_cfg.dump(2));

        ConvertOptions opts;
        opts.input_dir = swa_dir;
        opts.output_path = tmp.path / "dr_no_global.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("no full_attention"), std::string::npos) << res.error;
    }

    // Pre-projection dimension overflow (backbone_hidden_size * 2 overflows uint64_t).
    {
        constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
        nlohmann::json ovf_base = orig_base_cfg;
        ovf_base["text_config"]["hidden_size"] = kMaxU64;
        write_text_file(base_dir / "config.json", ovf_base.dump(2));

        nlohmann::json ovf_dr = orig_dr_cfg;
        ovf_dr["backbone_hidden_size"] = kMaxU64;
        write_text_file(dr_dir / "config.json", ovf_dr.dump(2));

        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "dr_pre_ovf.warp";
        opts.drafter_dir = dr_dir;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("overflow"), std::string::npos) << res.error;
    }

    // 3. Drafter config validation errors against valid base target.
    write_text_file(base_dir / "config.json", orig_base_cfg.dump(2));
    auto run_bad_dr = [&](std::string_view tag, const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = orig_dr_cfg;
        mut(cfg);
        write_text_file(dr_dir / "config.json", cfg.dump(2));
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / ("dr_cfg_" + std::string(tag) + ".warp");
        opts.drafter_dir = dr_dir;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_bad_dr("bad_text_cfg", [](nlohmann::json& c) { c["text_config"] = 42; });
    run_bad_dr("bad_model_type", [](nlohmann::json& c) { c["model_type"] = "llama_assistant"; });
    run_bad_dr("bad_root_ordered", [](nlohmann::json& c) { c["use_ordered_embeddings"] = "no"; });
    run_bad_dr("bad_text_ordered", [](nlohmann::json& c) {
        c.erase("use_ordered_embeddings");
        c["text_config"]["use_ordered_embeddings"] = "no";
    });
    run_bad_dr("missing_backbone", [](nlohmann::json& c) { c.erase("backbone_hidden_size"); });
    run_bad_dr("missing_inter",
               [](nlohmann::json& c) { c["text_config"].erase("intermediate_size"); });
    run_bad_dr("bad_ghd", [](nlohmann::json& c) { c["text_config"]["global_head_dim"] = 0; });
    run_bad_dr("missing_sw", [](nlohmann::json& c) { c["text_config"].erase("sliding_window"); });
    run_bad_dr("bad_eps_type", [](nlohmann::json& c) { c["text_config"]["rms_norm_eps"] = "bad"; });
    run_bad_dr("zero_eps", [](nlohmann::json& c) { c["text_config"]["rms_norm_eps"] = 0.0; });
    run_bad_dr("bad_softcap_type",
               [](nlohmann::json& c) { c["text_config"]["final_logit_softcapping"] = "bad"; });
    run_bad_dr("neg_softcap",
               [](nlohmann::json& c) { c["text_config"]["final_logit_softcapping"] = -1.0; });
    run_bad_dr("kv_heads_mismatch",
               [](nlohmann::json& c) { c["text_config"]["num_key_value_heads"] = 2; });
    run_bad_dr("head_dim_mismatch", [](nlohmann::json& c) { c["text_config"]["head_dim"] = 32; });
    run_bad_dr("bad_lt_len", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] = nlohmann::json::array({"sliding_attention"});
    });
    run_bad_dr("missing_lt", [](nlohmann::json& c) { c["text_config"].erase("layer_types"); });
    run_bad_dr("bad_lt_name", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] =
            nlohmann::json::array({"sliding_attention", "linear_attention"});
    });
    run_bad_dr("layer_dim_ovf", [](nlohmann::json& c) {
        c["text_config"]["num_attention_heads"] = std::numeric_limits<uint64_t>::max();
    });

    // Missing drafter config.json and non-existent drafter_dir.
    {
        std::filesystem::remove(dr_dir / "config.json");
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "dr_no_cfg.warp";
        opts.drafter_dir = dr_dir;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());

        opts.drafter_dir = tmp.path / "nonexistent_drafter_dir";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
}

TEST(WarpConvertDrafterMtpTest, CoversDrafterMissingAndMalformedTensorErrors) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto base_dir = tmp.path / "base_tensor_err";
    write_synthetic_gemma4_checkpoint(base_dir, build_synthetic_gemma4_tensors(), false);
    const std::vector<SyntheticTensor> dr_tensors = build_synthetic_drafter_mtp_tensors();

    constexpr std::array<std::string_view, 14> kDropNames = {
        "pre_projection.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.pre_feedforward_layernorm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.layers.0.layer_scalar",
        "model.norm.weight",
        "post_projection.weight",
        "model.embed_tokens.weight",
    };
    for (size_t i = 0U; i < kDropNames.size(); ++i) {
        const auto dr_dir = tmp.path / std::format("dr_drop_{}", i);
        write_synthetic_drafter_mtp_checkpoint(dr_dir,
                                               drop_synthetic_tensor(dr_tensors, kDropNames[i]));
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / std::format("dr_drop_{}.warp", i);
        opts.drafter_dir = dr_dir;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << kDropNames[i];
    }

    auto run_bad_shape = [&](std::string_view tag, std::span<const SyntheticTensor> mutated) {
        const auto dr_dir = tmp.path / ("dr_shape_" + std::string(tag));
        write_synthetic_drafter_mtp_checkpoint(dr_dir, mutated);
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / ("dr_shape_" + std::string(tag) + ".warp");
        opts.drafter_dir = dr_dir;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_bad_shape("norm_1d", replace_synthetic_tensor(
                                 dr_tensors, make_bf16_tensor("model.norm.weight", {32U}, 403U)));
    run_bad_shape("pre_proj_2d",
                  replace_synthetic_tensor(
                      dr_tensors, make_qat_bf16_tensor("pre_projection.weight", 64U, 128U, 400U)));
    run_bad_shape("embed_lm_head",
                  replace_synthetic_tensor(
                      dr_tensors, make_bf16_tensor("model.embed_tokens.weight", {32U, 64U}, 402U)));
}

std::vector<SyntheticTensor> build_synthetic_gemma4_moe_vision_tensors() {
    // Strip the legacy Phase 14 dummy skipped vision tensors before appending full vision tower.
    std::vector<SyntheticTensor> tensors;
    for (SyntheticTensor& t : build_synthetic_gemma4_moe_tensors()) {
        if (t.name.find("vision_tower") != std::string::npos ||
            t.name.find("embed_vision") != std::string::npos ||
            t.name.find("visual") != std::string::npos) {
            continue;
        }
        tensors.push_back(std::move(t));
    }

    constexpr uint64_t kVisHidden = 64U;
    constexpr uint64_t kVisInter = 128U;
    constexpr uint64_t kVisHeadDim = 16U;
    constexpr uint64_t kVisPatchSize = 4U;
    constexpr uint64_t kVisPatchDim = 3U * kVisPatchSize * kVisPatchSize; // 48
    constexpr uint64_t kVisPosSize = 32U;
    constexpr uint64_t kTextHidden = 128U;

    tensors.push_back(make_bf16_tensor("model.vision_tower.patch_embedder.input_proj.weight",
                                       {kVisHidden, kVisPatchDim}, 500U));
    tensors.push_back(make_bf16_tensor("model.vision_tower.patch_embedder.position_embedding_table",
                                       {2U, kVisPosSize, kVisHidden}, 501U));
    tensors.push_back(make_bf16_tensor("model.vision_tower.std_bias", {kVisHidden}, 502U));
    tensors.push_back(make_bf16_tensor("model.vision_tower.std_scale", {kVisHidden}, 503U));
    tensors.push_back(make_bf16_tensor("model.embed_vision.embedding_projection.weight",
                                       {kTextHidden, kVisHidden}, 504U));

    for (uint64_t l = 0U; l < 2U; ++l) {
        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);
        const uint64_t seed = 520U + (l * 30U);
        tensors.push_back(make_bf16_tensor(p + "input_layernorm.weight", {kVisHidden}, seed));
        tensors.push_back(make_bf16_tensor(p + "self_attn.q_proj.linear.weight",
                                           {kVisHidden, kVisHidden}, seed + 1U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.k_proj.linear.weight",
                                           {kVisHidden, kVisHidden}, seed + 2U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.v_proj.linear.weight",
                                           {kVisHidden, kVisHidden}, seed + 3U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.q_norm.weight", {kVisHeadDim}, seed + 4U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.k_norm.weight", {kVisHeadDim}, seed + 5U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.o_proj.linear.weight",
                                           {kVisHidden, kVisHidden}, seed + 6U));
        tensors.push_back(
            make_bf16_tensor(p + "post_attention_layernorm.weight", {kVisHidden}, seed + 7U));
        tensors.push_back(
            make_bf16_tensor(p + "pre_feedforward_layernorm.weight", {kVisHidden}, seed + 8U));
        tensors.push_back(make_bf16_tensor(p + "mlp.gate_proj.linear.weight",
                                           {kVisInter, kVisHidden}, seed + 9U));
        tensors.push_back(
            make_bf16_tensor(p + "mlp.up_proj.linear.weight", {kVisInter, kVisHidden}, seed + 10U));
        tensors.push_back(make_bf16_tensor(p + "mlp.down_proj.linear.weight",
                                           {kVisHidden, kVisInter}, seed + 11U));
        tensors.push_back(
            make_bf16_tensor(p + "post_feedforward_layernorm.weight", {kVisHidden}, seed + 12U));
    }
    return tensors;
}

void write_synthetic_gemma4_moe_vision_checkpoint(const std::filesystem::path& dir,
                                                  std::span<const SyntheticTensor> tensors,
                                                  std::string_view rope_type = "default",
                                                  bool use_clipped_linears = false) {
    write_synthetic_gemma4_moe_checkpoint(dir, tensors, false);
    nlohmann::json cfg = load_json_file(dir / "config.json");
    cfg["boi_token_id"] = 255999;
    cfg["image_token_id"] = 258880;
    cfg["eoi_token_id"] = 258882;
    cfg["vision_soft_tokens_per_image"] = 16;
    cfg["vision_config"] = {
        {"model_type", "gemma4_vision"},
        {"num_hidden_layers", 2},
        {"hidden_size", 64},
        {"num_attention_heads", 4},
        {"num_key_value_heads", 4},
        {"head_dim", 16},
        {"intermediate_size", 128},
        {"patch_size", 4},
        {"pooling_kernel_size", 2},
        {"position_embedding_size", 32},
        {"default_output_length", 16},
        {"rms_norm_eps", 1.0e-6},
        {"rope_parameters", {{"rope_type", rope_type}, {"rope_theta", 100.0}}},
        {"standardize", true},
        {"use_clipped_linears", use_clipped_linears},
    };
    write_text_file(dir / "config.json", cfg.dump(2));
}

TEST(WarpConvertGemma4VisionTest, ConvertsMultimodalVisionRoundtrip) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_moe_vision_tensors();
    StringMap<const SyntheticTensor*> by_name;
    for (const SyntheticTensor& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    // 1. Fused projections (default, rope_type="default").
    {
        const auto ckpt_dir = tmp.path / "moe_vis_fused_ckpt";
        write_synthetic_gemma4_moe_vision_checkpoint(ckpt_dir, tensors, "default");
        const auto out_warp = tmp.path / "moe_vis_fused.warp";

        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
        // 8 base MoE sections + 1 vision section = 9 sections.
        EXPECT_EQ(conv.value->section_count, 9U);
        // 36 base MoE tensors + (5 non-layer + 2 * 10 fused layer tensors = 25) = 61 tensors.
        EXPECT_EQ(conv.value->tensor_count, 61U);

        ASSERT_TRUE(verify_warp_file(out_warp, VerifyOptions{.quick = true}).valid);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        const SectionEntry* vis_sec = wf.find_section(kSectionVision);
        ASSERT_NE(vis_sec, nullptr);
        EXPECT_EQ(vis_sec->alignment, kWarpAlign2M);
        EXPECT_EQ(vis_sec->size % kWarpPlaneAlign, 0ULL);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_EQ(meta.at("modalities"), nlohmann::json::array({"text", "image"}));
        EXPECT_EQ(meta.at("footprint").at(std::string(kSectionVision)).get<uint64_t>(),
                  vis_sec->size);

        const nlohmann::json& vc = meta.at("vision_config");
        EXPECT_EQ(vc.at("num_layers").get<uint32_t>(), 2U);
        EXPECT_EQ(vc.at("hidden_size").get<uint32_t>(), 64U);
        EXPECT_EQ(vc.at("num_heads").get<uint32_t>(), 4U);
        EXPECT_EQ(vc.at("num_kv_heads").get<uint32_t>(), 4U);
        EXPECT_EQ(vc.at("head_dim").get<uint32_t>(), 16U);
        EXPECT_EQ(vc.at("intermediate_size").get<uint32_t>(), 128U);
        EXPECT_EQ(vc.at("patch_size").get<uint32_t>(), 4U);
        EXPECT_EQ(vc.at("pooling_kernel_size").get<uint32_t>(), 2U);
        EXPECT_EQ(vc.at("max_soft_tokens").get<uint32_t>(), 16U);
        EXPECT_DOUBLE_EQ(vc.at("rope_theta").get<double>(), 100.0);
        EXPECT_TRUE(vc.at("standardize").get<bool>());
        EXPECT_FALSE(vc.at("use_clipped_linears").get<bool>());
        EXPECT_EQ(vc.at("vision_out_dim").get<uint32_t>(), 128U);
        EXPECT_EQ(vc.at("boi_token_id").get<uint32_t>(), 255999U);
        EXPECT_EQ(vc.at("image_token_id").get<uint32_t>(), 258880U);
        EXPECT_EQ(vc.at("eoi_token_id").get<uint32_t>(), 258882U);
        EXPECT_TRUE(vc.at("fused_projections").get<bool>());
        ASSERT_EQ(vc.at("layer_offsets").size(), 2U);
        ASSERT_EQ(vc.at("layer_sizes").size(), 2U);
        const uint64_t non_layer_bytes = vc.at("non_layer_bytes").get<uint64_t>();
        EXPECT_EQ(non_layer_bytes % kWarpPlaneAlign, 0ULL);
        EXPECT_EQ(vc.at("layer_offsets")[0].get<uint64_t>(), non_layer_bytes);
        EXPECT_EQ(vc.at("layer_sizes")[0].get<uint64_t>(), vc.at("layer_sizes")[1].get<uint64_t>());
        EXPECT_EQ(vc.at("max_layer_bytes").get<uint64_t>(),
                  vc.at("layer_sizes")[0].get<uint64_t>());
        EXPECT_EQ(vc.at("layer_offsets")[1].get<uint64_t>() +
                      vc.at("layer_sizes")[1].get<uint64_t>(),
                  vis_sec->size);

        // Bit-exact BF16 verification of non-layer, fused QKV, fused gate_up, and single projs.
        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        auto vis_bytes_res = wf.read_section_bytes(kSectionVision);
        ASSERT_TRUE(vis_bytes_res.ok()) << vis_bytes_res.error;
        const std::vector<std::byte>& vis_bytes = *vis_bytes_res.value;

        const WarpTensorDesc* qkv0 =
            idx_res.value->find("model.vision_tower.encoder.layers.0.self_attn.qkv_proj.weight");
        ASSERT_NE(qkv0, nullptr);
        EXPECT_EQ(qkv0->codec, WarpCodec::BF16);
        ASSERT_EQ(qkv0->fused_slices.size(), 3U);
        const std::array<std::string_view, 3> qkv_src_names{
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight",
            "model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight",
        };
        uint64_t byte_cursor = qkv0->data_offset;
        for (const std::string_view src_name : qkv_src_names) {
            const SyntheticTensor& src = *by_name.at(std::string(src_name));
            EXPECT_EQ(std::memcmp(vis_bytes.data() + byte_cursor, src.raw_bytes.data(),
                                  src.raw_bytes.size()),
                      0)
                << src_name;
            byte_cursor += src.raw_bytes.size();
        }

        const WarpTensorDesc* gu1 =
            idx_res.value->find("model.vision_tower.encoder.layers.1.mlp.gate_up_proj.weight");
        ASSERT_NE(gu1, nullptr);
        ASSERT_EQ(gu1->fused_slices.size(), 2U);
        const SyntheticTensor& g1 =
            *by_name.at("model.vision_tower.encoder.layers.1.mlp.gate_proj.linear.weight");
        const SyntheticTensor& u1 =
            *by_name.at("model.vision_tower.encoder.layers.1.mlp.up_proj.linear.weight");
        EXPECT_EQ(std::memcmp(vis_bytes.data() + gu1->data_offset, g1.raw_bytes.data(),
                              g1.raw_bytes.size()),
                  0);
        EXPECT_EQ(std::memcmp(vis_bytes.data() + gu1->data_offset + g1.raw_bytes.size(),
                              u1.raw_bytes.data(), u1.raw_bytes.size()),
                  0);

        const WarpTensorDesc* emb_vis =
            idx_res.value->find("model.embed_vision.embedding_projection.weight");
        ASSERT_NE(emb_vis, nullptr);
        const SyntheticTensor& emb_src =
            *by_name.at("model.embed_vision.embedding_projection.weight");
        EXPECT_EQ(std::memcmp(vis_bytes.data() + emb_vis->data_offset, emb_src.raw_bytes.data(),
                              emb_src.raw_bytes.size()),
                  0);
    }

    // 2. rope_type="axial" roundtrip (always fused QKV + gate_up).
    {
        const auto ckpt_dir = tmp.path / "moe_vis_axial_ckpt";
        write_synthetic_gemma4_moe_vision_checkpoint(ckpt_dir, tensors, "axial");
        const auto out_warp = tmp.path / "moe_vis_axial.warp";

        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
        EXPECT_EQ(conv.value->tensor_count, 61U);

        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("vision_config").at("fused_projections").get<bool>());
    }
}

TEST(WarpConvertGemma4VisionTest, RejectsNonFiniteMissingEmbedVisionAndBadVisionConfig) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_moe_vision_tensors();

    // 1. Non-finite BF16 (NaN) inside a fused vision tensor fails cleanly and cleans up output.
    {
        std::vector<SyntheticTensor> nan_tensors = tensors;
        for (SyntheticTensor& t : nan_tensors) {
            if (t.name == "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight") {
                const uint16_t bf16_nan = 0x7FC0U;
                std::memcpy(t.raw_bytes.data(), &bf16_nan, sizeof(bf16_nan));
                break;
            }
        }
        const auto dir = tmp.path / "vis_nan";
        write_synthetic_gemma4_moe_vision_checkpoint(dir, nan_tensors);
        const auto out = tmp.path / "vis_nan.warp";
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = out;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite BF16"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 2. Missing model.embed_vision.embedding_projection.weight fails conversion cleanly.
    {
        const auto dir = tmp.path / "vis_missing_embed";
        write_synthetic_gemma4_moe_vision_checkpoint(
            dir, drop_synthetic_tensor(tensors, "model.embed_vision.embedding_projection.weight"));
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "vis_missing_embed.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("embedding_projection.weight"), std::string::npos) << res.error;
    }

    // 3. Unsupported rope_type and use_clipped_linears=true fail cleanly.
    {
        const auto dir = tmp.path / "vis_bad_rope";
        write_synthetic_gemma4_moe_vision_checkpoint(dir, tensors, "linear");
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "vis_bad_rope.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    {
        const auto dir = tmp.path / "vis_clipped";
        write_synthetic_gemma4_moe_vision_checkpoint(dir, tensors, "default", true);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "vis_clipped.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }

    // 4. Invalid or mismatched vision_config.num_key_value_heads fails strictly (no silent
    //    fallback to num_heads), while omitting num_key_value_heads defaults cleanly to num_heads.
    {
        const auto dir = tmp.path / "vis_kv_heads";
        write_synthetic_gemma4_moe_vision_checkpoint(dir, tensors);
        const nlohmann::json base_cfg = load_json_file(dir / "config.json");

        for (const auto& [tag, bad_val] :
             std::array<std::pair<std::string_view, nlohmann::json>, 4>{
                 {{"zero", 0}, {"neg", -1}, {"str", "4"}, {"mismatch", 2}}}) {
            nlohmann::json cfg = base_cfg;
            cfg["vision_config"]["num_key_value_heads"] = bad_val;
            write_text_file(dir / "config.json", cfg.dump(2));
            ConvertOptions opts;
            opts.input_dir = dir;
            opts.output_path = tmp.path / ("vis_kv_" + std::string(tag) + ".warp");
            const auto res = convert_hf_to_warp(opts);
            EXPECT_FALSE(res.ok()) << tag;
            EXPECT_NE(res.error.find("num_key_value_heads"), std::string::npos)
                << tag << ": " << res.error;
        }

        // Omitting num_key_value_heads defaults cleanly to num_attention_heads and persists it.
        nlohmann::json omitted_cfg = base_cfg;
        omitted_cfg["vision_config"].erase("num_key_value_heads");
        write_text_file(dir / "config.json", omitted_cfg.dump(2));
        const auto out_ok = tmp.path / "vis_kv_omitted.warp";
        ConvertOptions ok_opts;
        ok_opts.input_dir = dir;
        ok_opts.output_path = out_ok;
        const auto ok_res = convert_hf_to_warp(ok_opts);
        ASSERT_TRUE(ok_res.ok()) << ok_res.error;
        auto wf_res = WarpFile::open(out_ok);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("vision_config").at("num_kv_heads").get<uint32_t>(), 4U);
    }
}

std::vector<SyntheticTensor> build_synthetic_gemma4_unified_tensors() {
    std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();

    constexpr uint64_t kPatchSize = 4U;
    constexpr uint64_t kPoolKernel = 2U;
    constexpr uint64_t kPatchDim = 3U * (kPatchSize * kPoolKernel) * (kPatchSize * kPoolKernel);
    constexpr uint64_t kMmEmbedDim = 64U;
    constexpr uint64_t kPosEmbSize = 32U;
    constexpr uint64_t kTextHidden = 128U;
    constexpr uint64_t kAudioEmbedDim = 64U;

    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln1.weight", {kPatchDim}, 700U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.patch_ln1.bias", {kPatchDim}, 701U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.patch_dense.weight",
                                       {kMmEmbedDim, kPatchDim}, 702U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_dense.bias", {kMmEmbedDim}, 703U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln2.weight", {kMmEmbedDim}, 704U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln2.bias", {kMmEmbedDim}, 705U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.pos_embedding",
                                       {kPosEmbSize, 2U, kMmEmbedDim}, 706U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.pos_norm.weight", {kMmEmbedDim}, 707U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.pos_norm.bias", {kMmEmbedDim}, 708U));
    tensors.push_back(make_bf16_tensor("model.embed_vision.embedding_projection.weight",
                                       {kTextHidden, kMmEmbedDim}, 709U));
    tensors.push_back(make_bf16_tensor("model.embed_audio.embedding_projection.weight",
                                       {kTextHidden, kAudioEmbedDim}, 710U));
    return tensors;
}

void write_synthetic_gemma4_unified_checkpoint(const std::filesystem::path& dir,
                                               std::span<const SyntheticTensor> tensors,
                                               bool write_processor_config = true,
                                               bool use_eoa_token_index = true) {
    write_synthetic_gemma4_checkpoint(dir, tensors, false);
    nlohmann::json cfg = load_json_file(dir / "config.json");
    cfg["boi_token_id"] = 255999;
    cfg["image_token_id"] = 258880;
    cfg["eoi_token_id"] = 258882;
    cfg["boa_token_id"] = 256000;
    cfg["audio_token_id"] = 258881;
    if (use_eoa_token_index) {
        cfg["eoa_token_index"] = 258883;
    } else {
        cfg["eoa_token_id"] = 258883;
    }
    cfg["vision_config"] = {
        {"model_type", "gemma4_unified_vision"},
        {"patch_size", 4},
        {"pooling_kernel_size", 2},
        {"mm_embed_dim", 64},
        {"mm_posemb_size", 32},
        {"output_proj_dims", 128},
        {"rms_norm_eps", 1.0e-6},
    };
    cfg["audio_config"] = {
        {"model_type", "gemma4_unified_audio"},
        {"audio_embed_dim", 64},
        {"rms_norm_eps", 1.0e-6},
    };
    write_text_file(dir / "config.json", cfg.dump(2));

    if (write_processor_config) {
        const nlohmann::json proc{
            {"audio_seq_length", 100},
            {"image_processor",
             {
                 {"max_soft_tokens", 16},
                 {"patch_size", 4},
                 {"pooling_kernel_size", 2},
             }},
            {"feature_extractor",
             {
                 {"audio_samples_per_token", 64},
                 {"sampling_rate", 16000},
             }},
        };
        write_text_file(dir / "processor_config.json", proc.dump(2));
    }
}

TEST(WarpConvertGemma4UnifiedTest, ConvertsUnifiedEmbedderAloneAndWithDrafterMxfp8AndTied) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_unified_tensors();
    StringMap<const SyntheticTensor*> by_name;
    for (const SyntheticTensor& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    const auto ckpt_dir = tmp.path / "gemma4_unified_ckpt";
    write_synthetic_gemma4_unified_checkpoint(ckpt_dir, tensors, true, true);

    // 1. Standalone gemma4_unified (tied BF16 lm_head).
    {
        const auto out_warp = tmp.path / "gemma4_unified_tied.warp";
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
        // meta, tokenizer, tensors.index, gemma4_unified (4K), embeddings, dense (2M).
        EXPECT_EQ(conv.value->section_count, 6U);
        // 24 base tensors + 11 unified tensors = 35 tensors.
        EXPECT_EQ(conv.value->tensor_count, 35U);
        EXPECT_EQ(conv.value->quantized_tensors, 8U);

        ASSERT_TRUE(verify_warp_file(out_warp, VerifyOptions{.quick = true}).valid);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;

        // Verify strict ALIGN_4K-before-ALIGN_2M contiguous section layout.
        ASSERT_EQ(wf.sections().size(), 6U);
        EXPECT_EQ(section_entry_name(wf.sections()[0]), "meta");
        EXPECT_EQ(section_entry_name(wf.sections()[1]), "tokenizer");
        EXPECT_EQ(section_entry_name(wf.sections()[2]), "tensors.index");
        EXPECT_EQ(section_entry_name(wf.sections()[3]), kSectionGemma4Unified);
        EXPECT_EQ(wf.sections()[3].alignment, kWarpAlign4K);
        EXPECT_EQ(wf.sections()[3].offset, wf.sections()[2].offset + wf.sections()[2].stored_size);
        EXPECT_EQ(section_entry_name(wf.sections()[4]), "embeddings");
        EXPECT_EQ(wf.sections()[4].alignment, kWarpAlign2M);
        EXPECT_EQ(section_entry_name(wf.sections()[5]), "dense");
        EXPECT_EQ(wf.sections()[5].alignment, kWarpAlign2M);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("audio").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("mtp").get<bool>());
        EXPECT_EQ(meta.at("modalities"), nlohmann::json::array({"text", "image", "audio"}));
        EXPECT_EQ(meta.at("embed_placement").get<std::string>(), "vram");
        EXPECT_EQ(meta.at("footprint").at(std::string(kSectionGemma4Unified)).get<uint64_t>(),
                  wf.sections()[3].size);

        const nlohmann::json& vc = meta.at("vision_config");
        EXPECT_EQ(vc.at("patch_size").get<uint32_t>(), 4U);
        EXPECT_EQ(vc.at("pooling_kernel_size").get<uint32_t>(), 2U);
        EXPECT_EQ(vc.at("max_soft_tokens").get<uint32_t>(), 16U);
        EXPECT_EQ(vc.at("mm_embed_dim").get<uint32_t>(), 64U);
        EXPECT_EQ(vc.at("mm_posemb_size").get<uint32_t>(), 32U);
        EXPECT_EQ(vc.at("output_proj_dims").get<uint32_t>(), 128U);
        EXPECT_DOUBLE_EQ(vc.at("layer_norm_eps").get<double>(), 1.0e-5);
        EXPECT_DOUBLE_EQ(vc.at("rms_norm_eps").get<double>(), 1.0e-6);
        EXPECT_EQ(vc.at("boi_token_id").get<uint32_t>(), 255999U);
        EXPECT_EQ(vc.at("image_token_id").get<uint32_t>(), 258880U);
        EXPECT_EQ(vc.at("eoi_token_id").get<uint32_t>(), 258882U);

        const nlohmann::json& ac = meta.at("audio_config");
        EXPECT_EQ(ac.at("audio_embed_dim").get<uint32_t>(), 64U);
        EXPECT_EQ(ac.at("audio_samples_per_token").get<uint32_t>(), 64U);
        EXPECT_EQ(ac.at("audio_seq_length").get<uint32_t>(), 100U);
        EXPECT_EQ(ac.at("sampling_rate").get<uint32_t>(), 16000U);
        EXPECT_DOUBLE_EQ(ac.at("rms_norm_eps").get<double>(), 1.0e-6);
        EXPECT_EQ(ac.at("boa_token_id").get<uint32_t>(), 256000U);
        EXPECT_EQ(ac.at("audio_token_id").get<uint32_t>(), 258881U);
        EXPECT_EQ(ac.at("eoa_token_id").get<uint32_t>(), 258883U);

        // Bit-exact roundtrip verification of all 11 BF16 tensors and 256 B alignment.
        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        auto uni_bytes_res = wf.read_section_bytes(kSectionGemma4Unified);
        ASSERT_TRUE(uni_bytes_res.ok()) << uni_bytes_res.error;
        const std::vector<std::byte>& uni_bytes = *uni_bytes_res.value;

        size_t unified_seen = 0U;
        for (const WarpTensorDesc& desc : idx_res.value->tensors) {
            if (desc.section != kSectionGemma4Unified) {
                continue;
            }
            ++unified_seen;
            EXPECT_EQ(desc.codec, WarpCodec::BF16) << desc.name;
            EXPECT_EQ(desc.data_offset % kWarpPlaneAlign, 0ULL) << desc.name;
            const SyntheticTensor& src = *by_name.at(desc.name);
            ASSERT_EQ(desc.data_size, src.raw_bytes.size()) << desc.name;
            EXPECT_EQ(std::memcmp(uni_bytes.data() + desc.data_offset, src.raw_bytes.data(),
                                  src.raw_bytes.size()),
                      0)
                << desc.name;
        }
        EXPECT_EQ(unified_seen, 11U);
    }

    // 2. Combined with --drafter-dir under both --mxfp8-lm-head and --tied-bf16-lm-head.
    const auto drafter_dir = tmp.path / "gemma4_unified_drafter";
    write_synthetic_drafter_mtp_checkpoint(drafter_dir, build_synthetic_drafter_mtp_tensors());

    for (const bool mxfp8_lm : {true, false}) {
        const auto out_warp =
            tmp.path / (mxfp8_lm ? "gemma4_unified_dr_mxfp8.warp" : "gemma4_unified_dr_tied.warp");
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.drafter_dir = drafter_dir;
        opts.mxfp8_lm_head = mxfp8_lm;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << (mxfp8_lm ? "mxfp8" : "tied") << ": " << conv.error;
        EXPECT_EQ(conv.value->section_count, 7U);

        ASSERT_TRUE(verify_warp_file(out_warp, VerifyOptions{.quick = true}).valid);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        ASSERT_EQ(wf.sections().size(), 7U);
        EXPECT_EQ(section_entry_name(wf.sections()[3]), kSectionGemma4Unified);
        EXPECT_EQ(wf.sections()[3].alignment, kWarpAlign4K);
        EXPECT_EQ(section_entry_name(wf.sections()[4]), "embeddings");
        EXPECT_EQ(wf.sections()[4].alignment, kWarpAlign2M);
        EXPECT_EQ(section_entry_name(wf.sections()[6]), kSectionDrafterMtp);
        EXPECT_EQ(wf.sections()[6].alignment, kWarpAlign2M);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("audio").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("mtp").get<bool>());
        EXPECT_EQ(meta.at("embed_placement").get<std::string>(), mxfp8_lm ? "pinned_ram" : "vram");

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        EXPECT_EQ(idx_res.value->find("model.language_model.lm_head.weight") != nullptr, mxfp8_lm);
        EXPECT_NE(idx_res.value->find("drafter.mtp.lm_head.weight"), nullptr);
        EXPECT_NE(idx_res.value->find("model.embed_audio.embedding_projection.weight"), nullptr);
    }

    // 3. Fallback when processor_config.json is absent and config uses eoa_token_id instead of
    //    eoa_token_index.
    {
        const auto fallback_dir = tmp.path / "gemma4_unified_no_proc";
        write_synthetic_gemma4_unified_checkpoint(fallback_dir, tensors, false, false);
        const auto out_warp = tmp.path / "gemma4_unified_no_proc.warp";

        ConvertOptions opts;
        opts.input_dir = fallback_dir;
        opts.output_path = out_warp;
        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
        ASSERT_TRUE(verify_warp_file(out_warp, VerifyOptions{.quick = false}).valid);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("vision_config").at("max_soft_tokens").get<uint32_t>(), 280U);
        EXPECT_EQ(meta.at("audio_config").at("audio_samples_per_token").get<uint32_t>(), 64U);
        EXPECT_EQ(meta.at("audio_config").at("audio_seq_length").get<uint32_t>(), 750U);
        EXPECT_EQ(meta.at("audio_config").at("sampling_rate").get<uint32_t>(), 16000U);
        EXPECT_EQ(meta.at("audio_config").at("eoa_token_id").get<uint32_t>(), 258883U);
    }
}

TEST(WarpConvertGemma4UnifiedTest, RejectsPartialCheckpointNonFiniteWrongDtypeAndBadConfig) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_unified_tensors();

    // 1. Partial checkpoints (missing 1 tensor, or only 1 of 11 present) must be rejected cleanly.
    {
        const auto dir = tmp.path / "uni_partial_10_of_11";
        write_synthetic_gemma4_unified_checkpoint(
            dir, drop_synthetic_tensor(tensors, "model.embed_audio.embedding_projection.weight"));
        const auto out = tmp.path / "uni_partial_10_of_11.warp";
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = out;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("partial gemma4_unified"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }
    {
        std::vector<SyntheticTensor> only_one = build_synthetic_gemma4_tensors();
        only_one.push_back(
            make_bf16_tensor("model.vision_embedder.patch_ln1.weight", {192U}, 700U));
        const auto dir = tmp.path / "uni_partial_1_of_11";
        write_synthetic_gemma4_unified_checkpoint(dir, only_one);
        const auto out = tmp.path / "uni_partial_1_of_11.warp";
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = out;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("partial gemma4_unified"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 2. Non-finite BF16 (NaN and +Inf) inside gemma4_unified fails cleanly and removes output.
    for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
        std::vector<SyntheticTensor> bad_tensors = tensors;
        for (SyntheticTensor& t : bad_tensors) {
            if (t.name == "model.vision_embedder.pos_embedding") {
                std::memcpy(t.raw_bytes.data(), &bad_bf16, sizeof(bad_bf16));
                break;
            }
        }
        const auto dir = tmp.path / std::format("uni_nonfinite_{}", bad_bf16);
        write_synthetic_gemma4_unified_checkpoint(dir, bad_tensors);
        const auto out = tmp.path / std::format("uni_nonfinite_{}.warp", bad_bf16);
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = out;
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite BF16"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(out));
    }

    // 3. Wrong dtype (F32 instead of BF16) and wrong shape (transposed pos_embedding) fail cleanly.
    {
        const auto dir = tmp.path / "uni_bad_dtype";
        write_synthetic_gemma4_unified_checkpoint(
            dir,
            replace_synthetic_tensor(
                tensors, make_f32_tensor("model.vision_embedder.patch_ln1.weight", {192U}, 700U)));
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "uni_bad_dtype.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("must be BF16"), std::string::npos) << res.error;
    }
    {
        const auto dir = tmp.path / "uni_bad_shape";
        const SyntheticTensor bad_pos =
            make_bf16_tensor("model.vision_embedder.pos_embedding", {2U, 32U, 64U}, 706U);
        write_synthetic_gemma4_unified_checkpoint(dir, replace_synthetic_tensor(tensors, bad_pos));
        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "uni_bad_shape.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("unexpected shape"), std::string::npos) << res.error;
    }

    // 4. Config & processor_config.json errors fail strictly.
    {
        const auto dir = tmp.path / "uni_bad_cfg";
        write_synthetic_gemma4_unified_checkpoint(dir, tensors);
        const nlohmann::json base_cfg = load_json_file(dir / "config.json");
        const nlohmann::json base_proc = load_json_file(dir / "processor_config.json");

        auto run_bad_cfg = [&](std::string_view tag,
                               const std::function<void(nlohmann::json&)>& mut) {
            nlohmann::json cfg = base_cfg;
            mut(cfg);
            write_text_file(dir / "config.json", cfg.dump(2));
            write_text_file(dir / "processor_config.json", base_proc.dump(2));
            ConvertOptions opts;
            opts.input_dir = dir;
            opts.output_path = tmp.path / ("uni_cfg_" + std::string(tag) + ".warp");
            EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
        };

        run_bad_cfg("output_proj_mismatch",
                    [](nlohmann::json& c) { c["vision_config"]["output_proj_dims"] = 64; });
        run_bad_cfg("missing_audio_cfg", [](nlohmann::json& c) { c.erase("audio_config"); });
        run_bad_cfg("bad_eoa_index_no_fallback", [](nlohmann::json& c) {
            c["eoa_token_index"] = -1;
            c["eoa_token_id"] = 258883;
        });

        write_text_file(dir / "config.json", base_cfg.dump(2));
        nlohmann::json bad_proc = base_proc;
        bad_proc["feature_extractor"]["audio_samples_per_token"] = 128;
        write_text_file(dir / "processor_config.json", bad_proc.dump(2));
        ConvertOptions proc_opts;
        proc_opts.input_dir = dir;
        proc_opts.output_path = tmp.path / "uni_bad_proc_samples.warp";
        const auto proc_res = convert_hf_to_warp(proc_opts);
        EXPECT_FALSE(proc_res.ok());
        EXPECT_NE(proc_res.error.find("audio_samples_per_token"), std::string::npos)
            << proc_res.error;

        write_text_file(dir / "processor_config.json", "{malformed json");
        proc_opts.output_path = tmp.path / "uni_malformed_proc.warp";
        EXPECT_FALSE(convert_hf_to_warp(proc_opts).ok());
    }
}

TEST(WarpConvertEmbeddingGemma2Test, CliParsingAndTrimodalBf16Mxfp8Fp8PrecisionContract) {
    // 1. CLI parsing for --embedding-precision bf16|fp8|mxfp8 and invalid values.
    {
        const std::array<std::string_view, 6> args_mxfp8{
            "--input", "/tmp/in", "--output", "/tmp/out.warp", "--embedding-precision", "mxfp8",
        };
        const auto parsed = parse_convert_cli_args(args_mxfp8);
        ASSERT_TRUE(parsed.ok()) << parsed.error;
        EXPECT_EQ(parsed.options.convert.embedding_precision, EmbeddingPrecision::MXFP8);

        const std::array<std::string_view, 6> args_fp8{
            "--input", "/tmp/in", "--output", "/tmp/out.warp", "--embedding-precision", "fp8",
        };
        const auto parsed_fp8 = parse_convert_cli_args(args_fp8);
        ASSERT_TRUE(parsed_fp8.ok()) << parsed_fp8.error;
        EXPECT_EQ(parsed_fp8.options.convert.embedding_precision, EmbeddingPrecision::FP8);

        const std::array<std::string_view, 6> args_bad{
            "--input", "/tmp/in", "--output", "/tmp/out.warp", "--embedding-precision", "int4",
        };
        EXPECT_FALSE(parse_convert_cli_args(args_bad).ok());
    }

    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_embedding_gemma2_tensors("");
    const auto ckpt_dir = tmp.path / "embeddinggemma2_ckpt";
    write_synthetic_embedding_gemma2_checkpoint(ckpt_dir, tensors);

    // 2. Convert in BF16, pure-CPU MXFP8, and mock-backend FP8, verifying section layout,
    //    precision discipline (ONLY 24-layer text transformer linears quantized), and rich meta.
    struct PrecCase {
        EmbeddingPrecision prec;
        const char* tag;
        WarpCodec expected_linear_codec;
        uint64_t expected_quantized_tensors;
    };
    const std::array<PrecCase, 3U> cases{{
        {EmbeddingPrecision::BF16, "bf16", WarpCodec::BF16, 0ULL},
        {EmbeddingPrecision::MXFP8, "mxfp8", WarpCodec::MXFP8, 8ULL}, // 2 layers * 4 fused linears
        {EmbeddingPrecision::FP8, "fp8", WarpCodec::FP8, 8ULL},
    }};

    for (const PrecCase& tc : cases) {
        SCOPED_TRACE(tc.tag);
        const auto out_warp = tmp.path / (std::string("embg2_") + tc.tag + ".warp");
        MockCpuQuantBackend mock_quant;
        const ConvertQuantBackend mock_ops = mock_quant.make_ops();
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.embedding_precision = tc.prec;
        opts.num_threads = 2U;

        const auto conv = (tc.prec == EmbeddingPrecision::FP8) ? convert_hf_to_warp(opts, &mock_ops)
                                                               : convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
        EXPECT_EQ(conv.value->arch_id, WarpArchId::EMBEDDING_GEMMA2);
        EXPECT_EQ(conv.value->model_id, "embeddinggemma-2:latest");
        // Sections: meta, vocab, tensors.index, embeddings, dense, vision, audio.
        EXPECT_EQ(conv.value->section_count, 7U);
        EXPECT_EQ(conv.value->quantized_tensors, tc.expected_quantized_tensors);

        const VerifyReport full = verify_warp_file(out_warp, VerifyOptions{.quick = false});
        EXPECT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;
        const SectionEntry* vis_sec = wf.find_section(kSectionVision);
        const SectionEntry* aud_sec = wf.find_section(kSectionAudio);
        ASSERT_NE(vis_sec, nullptr);
        ASSERT_NE(aud_sec, nullptr);
        EXPECT_EQ(vis_sec->alignment, kWarpAlign2M);
        EXPECT_EQ(aud_sec->alignment, kWarpAlign2M);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("arch").get<std::string>(), "embedding_gemma2");
        EXPECT_EQ(meta.at("pipeline").get<std::string>(), "B");
        EXPECT_EQ(meta.at("variant_codec").get<std::string>(), tc.tag);
        EXPECT_EQ(meta.at("modalities"), nlohmann::json::array({"text", "image", "audio"}));
        EXPECT_TRUE(meta.at("capabilities").at("embed").get<bool>());
        EXPECT_EQ(meta.at("capabilities").at("embedding_dim").get<uint32_t>(), 768U);
        EXPECT_EQ(meta.at("capabilities").at("mrl_dims"),
                  nlohmann::json::array({768U, 512U, 256U, 128U}));
        EXPECT_TRUE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("audio").get<bool>());
        EXPECT_EQ(meta.at("task_prompts").at("query").get<std::string>(),
                  "task: search result | query: ");
        EXPECT_EQ(meta.at("vision_config").at("standardize").get<bool>(), false);
        EXPECT_EQ(meta.at("vision_config").at("position_embedding_size").get<uint32_t>(), 128U);
        EXPECT_EQ(meta.at("audio_config").at("kind").get<std::string>(), "mel128");
        EXPECT_EQ(meta.at("audio_config").at("max_samples_16k").get<uint32_t>(), 480000U);
        EXPECT_EQ(meta.at("audio_config").at("max_soft_tokens").get<uint32_t>(), 750U);
        EXPECT_EQ(meta.at("audio_config").at("audio_ms_per_token").get<uint32_t>(), 40U);
        EXPECT_EQ(meta.at("footprint").at("vision").get<uint64_t>(), vis_sec->size);
        EXPECT_EQ(meta.at("footprint").at("audio").get<uint64_t>(), aud_sec->size);

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;

        // Verify per_layer_config global layer 1 QKV shape ([768, 128]: q 512 | k 128 | v 128)
        // vs sliding layer 0 QKV shape ([512, 128]: q 256 | k 128 | v 128).
        const WarpTensorDesc* l0_qkv =
            idx.find("model.language_model.layers.0.self_attn.qkv_proj.weight");
        const WarpTensorDesc* l1_qkv =
            idx.find("model.language_model.layers.1.self_attn.qkv_proj.weight");
        ASSERT_NE(l0_qkv, nullptr);
        ASSERT_NE(l1_qkv, nullptr);
        EXPECT_EQ(l0_qkv->shape, (std::vector<uint64_t>{512U, 128U}));
        EXPECT_EQ(l1_qkv->shape, (std::vector<uint64_t>{768U, 128U}));
        EXPECT_EQ(l0_qkv->codec, tc.expected_linear_codec);
        EXPECT_EQ(l1_qkv->codec, tc.expected_linear_codec);

        // Verify non-quantized tensors STAY strict BF16 in all precisions!
        for (const std::string_view bf16_only : {
                 "model.language_model.embed_tokens.weight",
                 "model.language_model.ple.per_layer_model_projection.weight",
                 "model.language_model.ple.per_layer_projection_norm.weight",
                 "model.language_model.layers.0.ple_block.per_layer_input_gate.weight",
                 "model.language_model.layers.0.ple_block.per_layer_projection.weight",
                 "model.language_model.layers.0.layer_scalar",
                 "model.language_model.norm.weight",
                 "model.language_model.embedding_projection.weight",
                 "model.vision_tower.encoder.layers.0.self_attn.qkv_proj.weight",
                 "model.embed_vision.embedding_projection.weight",
                 "model.audio_tower.layers.0.self_attn.q_proj.linear.weight",
                 "model.audio_tower.layers.0.self_attn.q_proj.input_min",
                 "model.embed_audio.embedding_projection.weight",
             }) {
            const WarpTensorDesc* d = idx.find(bf16_only);
            ASSERT_NE(d, nullptr) << bf16_only;
            EXPECT_EQ(d->codec, WarpCodec::BF16) << bf16_only;
        }
    }

    // 3. Red controls at convert time: inverted audio clamp (min > max) and non-finite BF16 fail.
    {
        std::vector<SyntheticTensor> bad_clamp = tensors;
        for (SyntheticTensor& t : bad_clamp) {
            if (t.name == "audio_tower.layers.0.self_attn.q_proj.input_min") {
                t = make_bf16_scalar_tensor(t.name, 20.0F); // > input_max (12.0)
                break;
            }
        }
        const auto bad_dir = tmp.path / "embg2_bad_clamp";
        write_synthetic_embedding_gemma2_checkpoint(bad_dir, bad_clamp);
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "embg2_bad_clamp.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("audio clamp pair"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(opts.output_path));
    }
    {
        std::vector<SyntheticTensor> bad_nf = tensors;
        const uint16_t nan_bf16 = 0x7FC0U;
        for (SyntheticTensor& t : bad_nf) {
            if (t.name == "audio_tower.output_proj.bias") {
                std::memcpy(t.raw_bytes.data(), &nan_bf16, sizeof(nan_bf16));
                break;
            }
        }
        const auto bad_dir = tmp.path / "embg2_nonfinite_audio";
        write_synthetic_embedding_gemma2_checkpoint(bad_dir, bad_nf);
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "embg2_nonfinite_audio.warp";
        const auto res = convert_hf_to_warp(opts);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("non-finite BF16"), std::string::npos) << res.error;
        EXPECT_FALSE(std::filesystem::exists(opts.output_path));
    }
}

TEST(WarpConvertEmbeddingGemma2Test, TextOnlyModelPrefixUnfusedGateUpAndValidationPaths) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // 1. Text-only checkpoint with "model." prefix, fuse_gate_up=false, non-768 embedding_dim,
    //    omitted hidden_size_per_layer_input, plain layer key "1", and absent task prompts.
    {
        std::vector<SyntheticTensor> tensors =
            build_synthetic_embedding_gemma2_tensors("model.", /*include_vision=*/false,
                                                     /*include_audio=*/false);
        tensors = replace_synthetic_tensor(
            tensors, make_bf16_tensor("model.language_model.embedding_projection.weight",
                                      {512U, 128U}, 900U));
        const auto dir = tmp.path / "embg2_text_only";
        write_synthetic_embedding_gemma2_checkpoint(dir, tensors, /*include_vision=*/false,
                                                    /*include_audio=*/false);

        nlohmann::json cfg = load_json_file(dir / "config.json");
        cfg["text_config"].erase("hidden_size_per_layer_input");
        cfg["text_config"]["embedding_dim"] = 512;
        cfg["text_config"]["per_layer_config"] = {
            {"0", nullptr},
            {"1", {{"head_dim", 128}, {"num_key_value_heads", 1}}},
        };
        write_text_file(dir / "config.json", cfg.dump(2));
        std::filesystem::remove(dir / "config_sentence_transformers.json");

        ConvertOptions opts;
        opts.input_dir = dir;
        opts.output_path = tmp.path / "embg2_text_only.warp";
        opts.fuse_gate_up = false;
        opts.embedding_precision = EmbeddingPrecision::MXFP8;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->section_count, 5U);
        EXPECT_EQ(res.value->quantized_tensors, 10U); // 2 layers * (qkv, o, gate, up, down)

        auto wf_res = WarpFile::open(opts.output_path);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const nlohmann::json meta =
            nlohmann::json::parse(*wf_res.value->read_section_text("meta").value);
        EXPECT_EQ(meta.at("modalities"), nlohmann::json::array({"text"}));
        EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("audio").get<bool>());
        EXPECT_EQ(meta.at("capabilities").at("mrl_dims"), nlohmann::json::array({512U}));
    }

    // 2. Trimodal config/tensor validation errors exercise error paths cleanly.
    const std::vector<SyntheticTensor> full_tensors = build_synthetic_embedding_gemma2_tensors("");
    const auto base_dir = tmp.path / "embg2_err_base";
    write_synthetic_embedding_gemma2_checkpoint(base_dir, full_tensors);
    const nlohmann::json base_cfg = load_json_file(base_dir / "config.json");
    const nlohmann::json base_proc = load_json_file(base_dir / "processor_config.json");
    const nlohmann::json base_st = load_json_file(base_dir / "config_sentence_transformers.json");
    const nlohmann::json base_pool = load_json_file(base_dir / "1_Pooling" / "config.json");

    auto run_cfg_err = [&](std::string_view tag, const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json cfg = base_cfg;
        mut(cfg);
        write_text_file(base_dir / "config.json", cfg.dump(2));
        write_text_file(base_dir / "processor_config.json", base_proc.dump(2));
        write_text_file(base_dir / "config_sentence_transformers.json", base_st.dump(2));
        write_text_file(base_dir / "1_Pooling" / "config.json", base_pool.dump(2));
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / (std::string("embg2_err_") + std::string(tag) + ".warp");
        EXPECT_FALSE(convert_hf_to_warp(opts).ok()) << tag;
    };

    run_cfg_err("missing_vocab", [](nlohmann::json& c) { c["text_config"].erase("vocab_size"); });
    run_cfg_err("bad_layer_types", [](nlohmann::json& c) {
        c["text_config"]["layer_types"] = nlohmann::json::array();
    });
    run_cfg_err("bad_plc_root",
                [](nlohmann::json& c) { c["text_config"]["per_layer_config"] = 7; });
    run_cfg_err("bad_plc_entry",
                [](nlohmann::json& c) { c["text_config"]["per_layer_config"]["01"] = "bad"; });
    run_cfg_err("bad_plc_hd", [](nlohmann::json& c) {
        c["text_config"]["per_layer_config"]["01"]["head_dim"] = 0;
    });
    run_cfg_err("bad_plc_kv", [](nlohmann::json& c) {
        c["text_config"]["per_layer_config"]["01"]["num_key_value_heads"] = 0;
    });
    run_cfg_err("missing_vis_cfg", [](nlohmann::json& c) { c.erase("vision_config"); });
    run_cfg_err("missing_aud_cfg", [](nlohmann::json& c) { c.erase("audio_config"); });
    run_cfg_err("aud_bad_div",
                [](nlohmann::json& c) { c["audio_config"]["num_attention_heads"] = 3; });
    run_cfg_err("aud_bad_ctx_r",
                [](nlohmann::json& c) { c["audio_config"]["attention_context_right"] = -1; });
    run_cfg_err("aud_bad_sub_len", [](nlohmann::json& c) {
        c["audio_config"]["subsampling_conv_channels"] = nlohmann::json::array({8});
    });
    run_cfg_err("aud_bad_sub_zero", [](nlohmann::json& c) {
        c["audio_config"]["subsampling_conv_channels"] = nlohmann::json::array({0, 4});
    });
    run_cfg_err("aud_bad_logit_cap",
                [](nlohmann::json& c) { c["audio_config"]["attention_logit_cap"] = 0.0; });
    run_cfg_err("aud_bad_inv_logits", [](nlohmann::json& c) {
        c["audio_config"]["attention_invalid_logits_value"] = "x";
    });
    run_cfg_err("aud_unclipped",
                [](nlohmann::json& c) { c["audio_config"]["use_clipped_linears"] = false; });
    run_cfg_err("aud_missing_boa", [](nlohmann::json& c) { c.erase("boa_token_id"); });
    run_cfg_err("aud_missing_eoa", [](nlohmann::json& c) {
        c.erase("eoa_token_index");
        c.erase("eoa_token_id");
    });

    // Auxiliary JSON error paths (processor_config, sentence_transformers, pooling_config).
    write_text_file(base_dir / "config.json", base_cfg.dump(2));
    {
        nlohmann::json bad_proc = base_proc;
        bad_proc["audio_ms_per_token"] = 0;
        write_text_file(base_dir / "processor_config.json", bad_proc.dump(2));
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "embg2_bad_proc_ms.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());

        bad_proc = base_proc;
        bad_proc["feature_extractor"] = "bad";
        write_text_file(base_dir / "processor_config.json", bad_proc.dump(2));
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());

        bad_proc = base_proc;
        bad_proc["feature_extractor"]["sampling_rate"] = 0;
        write_text_file(base_dir / "processor_config.json", bad_proc.dump(2));
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    write_text_file(base_dir / "processor_config.json", base_proc.dump(2));
    {
        write_text_file(base_dir / "config_sentence_transformers.json", R"({"prompts": 123})");
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "embg2_bad_st.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());

        write_text_file(base_dir / "config_sentence_transformers.json",
                        R"({"prompts": {"query": 42}})");
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    write_text_file(base_dir / "config_sentence_transformers.json", base_st.dump(2));
    {
        write_text_file(base_dir / "1_Pooling" / "config.json", R"({"include_prompt": "yes"})");
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = tmp.path / "embg2_bad_pool.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }

    // Missing embed_tokens and bad quantized linear dtype/shape.
    {
        const auto missing_emb = tmp.path / "embg2_missing_emb";
        write_synthetic_embedding_gemma2_checkpoint(
            missing_emb, drop_synthetic_tensor(full_tensors, "language_model.embed_tokens.weight"));
        ConvertOptions opts;
        opts.input_dir = missing_emb;
        opts.output_path = tmp.path / "embg2_missing_emb.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    {
        const auto bad_lin = tmp.path / "embg2_bad_lin_dtype";
        write_synthetic_embedding_gemma2_checkpoint(
            bad_lin,
            replace_synthetic_tensor(
                full_tensors, make_f32_tensor("language_model.layers.0.self_attn.q_proj.weight",
                                              {256U, 128U}, 910U)));
        ConvertOptions opts;
        opts.input_dir = bad_lin;
        opts.output_path = tmp.path / "embg2_bad_lin_dtype.warp";
        opts.embedding_precision = EmbeddingPrecision::MXFP8;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    {
        const auto bad_shape = tmp.path / "embg2_bad_lin_shape";
        write_synthetic_embedding_gemma2_checkpoint(
            bad_shape,
            replace_synthetic_tensor(
                full_tensors, make_bf16_tensor("language_model.layers.0.self_attn.q_proj.weight",
                                               {128U, 128U}, 911U)));
        ConvertOptions opts;
        opts.input_dir = bad_shape;
        opts.output_path = tmp.path / "embg2_bad_lin_shape.warp";
        opts.embedding_precision = EmbeddingPrecision::MXFP8;
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
    {
        const auto bad_emb_shape = tmp.path / "embg2_bad_emb_shape";
        write_synthetic_embedding_gemma2_checkpoint(
            bad_emb_shape, replace_synthetic_tensor(
                               full_tensors, make_bf16_tensor("language_model.embed_tokens.weight",
                                                              {32U, 128U}, 912U)));
        ConvertOptions opts;
        opts.input_dir = bad_emb_shape;
        opts.output_path = tmp.path / "embg2_bad_emb_shape.warp";
        EXPECT_FALSE(convert_hf_to_warp(opts).ok());
    }
}

struct SyntheticQwen4Config {
    std::string model_type = "qwen4_moe";
    std::string text_model_type = "qwen4_moe_text";
    std::string root_prefix = "model.language_model.";
    bool use_tiktoken = true;
    bool sharded_ple = true;
    uint32_t ple_shard_count = 12U;
    uint64_t ple_rows_per_shard = 13ULL; // 12 * 13 = 156 rows (crosses 56-row page boundaries!)
    bool experts_3d = true;
    bool include_mtp = true;
};

SyntheticTensor make_i64_tensor(std::string name, std::vector<int64_t> values) {
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::I64;
    t.shape = {values.size()};
    t.raw_bytes.resize(values.size() * sizeof(int64_t));
    std::memcpy(t.raw_bytes.data(), values.data(), t.raw_bytes.size());
    return t;
}

std::vector<SyntheticTensor> build_synthetic_qwen4_tensors(const SyntheticQwen4Config& cfg,
                                                           std::vector<float>& out_ple_row_tags) {
    constexpr uint64_t kVocab = 128ULL;
    constexpr uint64_t kHidden = 256ULL;
    constexpr uint64_t kHcCount = 4ULL;
    constexpr uint64_t kHcHidden = kHcCount * kHidden; // 1024
    constexpr uint64_t kHcLowrank = 64ULL;
    constexpr uint64_t kNumExperts = 2ULL;
    constexpr uint64_t kMoeInter = 256ULL;
    constexpr uint64_t kSharedInter = 256ULL;
    constexpr uint64_t kPleEmbedDim = 512ULL; // 4 heads * 128
    constexpr uint64_t kPleRowDim = ple::kPleRowDim;
    constexpr uint64_t kNumLayers = 4ULL;

    const std::string& pfx = cfg.root_prefix;
    std::vector<SyntheticTensor> tensors;
    tensors.push_back(make_bf16_tensor(pfx + "embed_tokens.weight", {kVocab, kHidden}, 1U));

    for (uint64_t l = 0ULL; l < kNumLayers; ++l) {
        const std::string lp = std::format("{}layers.{}.", pfx, l);
        const uint64_t s = 100U + (l * 50U);

        // PLE on 0-based layer 1 (ple_layer_ids = [2]).
        if (l == 1ULL) {
            tensors.push_back(
                make_bf16_tensor(lp + "ple.key_proj.weight", {kHcHidden, kPleEmbedDim}, s + 1U));
            tensors.push_back(
                make_bf16_tensor(lp + "ple.value_proj.weight", {kHidden, kPleEmbedDim}, s + 2U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_key.weight", {kHcHidden}, s + 3U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_query.weight", {kHcHidden}, s + 4U));
            tensors.push_back(make_bf16_tensor(lp + "ple.norm_conv.weight", {kHcHidden}, s + 5U));
            tensors.push_back(
                make_bf16_tensor(lp + "ple.conv1d.weight", {kHcHidden, 1ULL, 4ULL}, s + 6U));
            tensors.push_back(
                make_i64_tensor(lp + "ple.ple_embedding.layer_multipliers", {101LL, 203LL, 305LL}));
            tensors.push_back(make_i64_tensor(lp + "ple.ple_embedding.ngram_heads_offsets",
                                              {0LL, 37LL, 78LL, 121LL}));
            tensors.push_back(make_i64_tensor(lp + "ple.ple_embedding.ngram_heads_vocab_sizes",
                                              {37LL, 41LL, 43LL, 47LL}));

            const uint64_t total_rows =
                static_cast<uint64_t>(cfg.ple_shard_count) * cfg.ple_rows_per_shard;
            out_ple_row_tags.resize(static_cast<size_t>(total_rows));

            auto make_tagged_ple_rows = [&](std::string name, uint64_t row_base, uint64_t n_rows) {
                std::vector<uint16_t> bf16(static_cast<size_t>(n_rows * kPleRowDim));
                for (uint64_t r = 0ULL; r < n_rows; ++r) {
                    const uint64_t global_row = row_base + r;
                    // Distinct monotonic tag per global row so numeric shard ordering is verified!
                    const float base_val =
                        0.03125F * static_cast<float>(1ULL + (global_row % 63ULL));
                    const float sign = ((global_row / 63ULL) % 2ULL == 0ULL) ? 1.0F : -1.0F;
                    const float scale = sign * base_val;
                    for (uint64_t c = 0ULL; c < kPleRowDim; ++c) {
                        const size_t lut_idx = ((c % ple::kPleBlockElems) == 0ULL)
                                                   ? 0U
                                                   : static_cast<size_t>((c + r) % 16U);
                        const float v = scale * static_cast<float>(ple::kIq4NlLut[lut_idx]);
                        bf16[static_cast<size_t>((r * kPleRowDim) + c)] = f32_to_bf16(v);
                    }
                    out_ple_row_tags[static_cast<size_t>(global_row)] =
                        bf16_to_f32(bf16[static_cast<size_t>(r * kPleRowDim)]);
                }
                SyntheticTensor t;
                t.name = std::move(name);
                t.dtype = DType::BF16;
                t.shape = {n_rows, kPleRowDim};
                t.raw_bytes.resize(bf16.size() * sizeof(uint16_t));
                std::memcpy(t.raw_bytes.data(), bf16.data(), t.raw_bytes.size());
                return t;
            };

            if (cfg.sharded_ple) {
                // Intentionally insert shards in lexicographic/scrambled order so numeric sort
                // (shard_2 before shard_10) is genuinely tested!
                for (uint32_t sh = cfg.ple_shard_count; sh > 0U; --sh) {
                    const uint32_t idx = sh - 1U;
                    tensors.push_back(make_tagged_ple_rows(
                        std::format("{}ple.ple_embedding.ngram_embedding.shard_{}.weight", lp, idx),
                        static_cast<uint64_t>(idx) * cfg.ple_rows_per_shard,
                        cfg.ple_rows_per_shard));
                }
            } else {
                tensors.push_back(make_tagged_ple_rows(
                    lp + "ple.ple_embedding.ngram_embedding.weight", 0ULL, total_rows));
            }
        }

        // 4-HC attn & mlp.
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

        if (l < 3ULL) {
            // GDN layer.
            tensors.push_back(make_bf16_tensor(lp + "linear_attn.in_proj_qkv.weight",
                                               {256ULL, kHidden}, s + 20U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.in_proj_z.weight", {128ULL, kHidden}, s + 21U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.in_proj_a.weight", {8ULL, kHidden}, s + 22U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.in_proj_b.weight", {8ULL, kHidden}, s + 23U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.conv1d.weight", {256ULL, 1ULL, 4ULL}, s + 24U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.A_log", {8ULL}, s + 25U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.dt_bias", {8ULL}, s + 26U));
            tensors.push_back(make_f32_tensor(lp + "linear_attn.norm.weight", {64ULL}, s + 27U));
            tensors.push_back(
                make_bf16_tensor(lp + "linear_attn.out_proj.weight", {kHidden, 128ULL}, s + 28U));
        } else {
            // QSA layer.
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.q_proj.weight", {512ULL, kHidden}, s + 20U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.k_proj.weight", {64ULL, kHidden}, s + 21U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.v_proj.weight", {64ULL, kHidden}, s + 22U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.q_norm.weight", {64ULL}, s + 23U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.k_norm.weight", {64ULL}, s + 24U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.o_proj.weight", {kHidden, 256ULL}, s + 25U));
            tensors.push_back(make_bf16_tensor(lp + "self_attn.indexer.index_qk_proj.weight",
                                               {160ULL, kHidden}, s + 26U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.indexer.q_layernorm.weight", {32ULL}, s + 27U));
            tensors.push_back(
                make_bf16_tensor(lp + "self_attn.indexer.k_layernorm.weight", {32ULL}, s + 28U));
        }

        // MoE router + shared expert + routed experts.
        tensors.push_back(
            make_bf16_tensor(lp + "mlp.gate.weight", {kNumExperts, kHidden}, s + 30U));
        tensors.push_back(
            make_bf16_tensor(lp + "mlp.shared_expert_gate.weight", {1ULL, kHidden}, s + 31U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.gate_proj.weight",
                                           {kSharedInter, kHidden}, s + 32U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.up_proj.weight",
                                           {kSharedInter, kHidden}, s + 33U));
        tensors.push_back(make_bf16_tensor(lp + "mlp.shared_expert.down_proj.weight",
                                           {kHidden, kSharedInter}, s + 34U));

        if (cfg.experts_3d) {
            tensors.push_back(make_bf16_tensor(lp + "mlp.experts.gate_up_proj",
                                               {kNumExperts, kMoeInter * 2ULL, kHidden}, s + 35U));
            tensors.push_back(make_bf16_tensor(lp + "mlp.experts.down_proj",
                                               {kNumExperts, kHidden, kMoeInter}, s + 36U));
        } else {
            for (uint64_t e = 0ULL; e < kNumExperts; ++e) {
                const std::string ep = std::format("{}mlp.experts.{}.", lp, e);
                tensors.push_back(make_bf16_tensor(ep + "gate_proj.weight", {kMoeInter, kHidden},
                                                   s + 35U + (e * 3U)));
                tensors.push_back(make_bf16_tensor(ep + "up_proj.weight", {kMoeInter, kHidden},
                                                   s + 36U + (e * 3U)));
                tensors.push_back(make_bf16_tensor(ep + "down_proj.weight", {kHidden, kMoeInter},
                                                   s + 37U + (e * 3U)));
            }
        }
    }

    // Root hyper_connection_mixer (use_combine=false -> NO block_inject_weight) and NO final norm!
    tensors.push_back(
        make_bf16_tensor(pfx + "hyper_connection_mixer.hc_norm.weight", {kHcHidden}, 900U));
    tensors.push_back(make_bf16_tensor(pfx + "hyper_connection_mixer.input_mix_weight_down.weight",
                                       {kHcLowrank, kHcHidden}, 901U));
    tensors.push_back(make_bf16_tensor(pfx + "hyper_connection_mixer.input_mix_weight_up.weight",
                                       {kHcHidden, kHcLowrank}, 902U));
    tensors.push_back(make_bf16_tensor("lm_head.weight", {kVocab, kHidden}, 903U));

    if (cfg.include_mtp) {
        tensors.push_back(make_bf16_tensor("mtp.fc_hidden.weight", {kHidden, kHidden}, 951U));
    }
    return tensors;
}

void write_synthetic_qwen4_checkpoint(const std::filesystem::path& dir,
                                      const SyntheticQwen4Config& cfg,
                                      std::span<const SyntheticTensor> tensors) {
    std::filesystem::create_directories(dir);
    nlohmann::json tc{
        {"model_type", cfg.text_model_type},
        {"num_hidden_layers", 4},
        {"hidden_size", 256},
        {"vocab_size", 128},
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
        {"layer_types", nlohmann::json::array({"linear_attention", "linear_attention",
                                               "linear_attention", "full_attention"})},
        {"ple_layer_ids", nlohmann::json::array({2})},
        {"ple_embed_dim", 512},
        {"ple_conv_kernel_size", 4},
        {"ngram_size", 3},
        {"heads_per_ngram", 2},
        {"ngram_vocab_size_base", 32},
        {"make_ngram_vocab_size_divisible_by", 16},
        {"eos_token_id", 127},
        {"tie_word_embeddings", false},
    };
    if (cfg.sharded_ple) {
        tc["split_ngram_parts"] = cfg.ple_shard_count;
    }
    const nlohmann::json config{
        {"model_type", cfg.model_type},
        {"tie_word_embeddings", false},
        {"text_config", std::move(tc)},
    };
    write_text_file(dir / "config.json", config.dump(2));
    if (cfg.use_tiktoken) {
        write_text_file(dir / "tiktoken.model", "IQ== 0\nIg== 1\nIw== 2\nJA== 3\n");
    } else {
        write_text_file(dir / "tokenizer.json",
                        R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1}}})");
    }
    write_text_file(dir / "tokenizer_config.json", R"({"tokenizer_class":"Qwen4Tokenizer"})");
    write_text_file(dir / "generation_config.json", R"({"eos_token_id":[127]})");
    write_safetensors_file(dir / "model.safetensors", tensors);
}

TEST(WarpConvertQwen4Test, PrunedAbCliFlagsRejected) {
    const std::array<std::string_view, 6> bad_codec{
        "--input", "/tmp/in", "--output", "/tmp/out.warp", "--qwen4-fixed-codec", "mxfp8",
    };
    EXPECT_FALSE(parse_convert_cli_args(bad_codec).ok());

    const std::array<std::string_view, 6> bad_layout{
        "--input", "/tmp/in", "--output", "/tmp/out.warp", "--ple-disk-layout", "packed_72b",
    };
    EXPECT_FALSE(parse_convert_cli_args(bad_layout).ok());

    const std::array<std::string_view, 6> bad_quant{
        "--input", "/tmp/in", "--output", "/tmp/out.warp", "--ple-quant-method", "absmax",
    };
    EXPECT_FALSE(parse_convert_cli_args(bad_quant).ok());
}

TEST(WarpConvertQwen4Test, EndToEndFp8PagePackedShardedPleTiktokenAnd2DExperts) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // 1. Official qwen4_moe layout: locked FP8 fixed block, PagePacked56Per4K + L2Refined PLE,
    //    12 sharded PLE (verifying numeric shard_2 < shard_10 order!), tiktoken.model, 3D experts,
    //    BF16 embed.
    {
        const SyntheticQwen4Config cfg{};
        std::vector<float> expected_row_col0;
        const std::vector<SyntheticTensor> tensors =
            build_synthetic_qwen4_tensors(cfg, expected_row_col0);
        const auto ckpt_dir = tmp.path / "qwen4_moe_fp8_pagepacked";
        write_synthetic_qwen4_checkpoint(ckpt_dir, cfg, tensors);

        const auto out_warp = tmp.path / "qwen4_fp8_pagepacked.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &ops);
        ASSERT_TRUE(conv.ok()) << conv.error;
        EXPECT_EQ(conv.value->arch_id, WarpArchId::QWEN4EXP);
        EXPECT_EQ(conv.value->model_id, "qwen4:35b-a3b");

        const VerifyReport quick = verify_warp_file(out_warp, VerifyOptions{.quick = true});
        ASSERT_TRUE(quick.valid) << verify_report_to_text(quick);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);
        EXPECT_EQ(full.arch_name, "qwen4_moe");

        // Measure fast open latency (< 1 ms, typically < 0.1 ms).
        const auto t0 = std::chrono::steady_clock::now();
        auto wf_res = WarpFile::open(out_warp);
        const auto t1 = std::chrono::steady_clock::now();
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        EXPECT_LT(open_ms, 5.0);
        const WarpFile& wf = *wf_res.value;

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("arch").get<std::string>(), "qwen4_moe");
        EXPECT_EQ(meta.at("tokenizer_format").get<std::string>(), "tiktoken");
        EXPECT_EQ(meta.at("embed_placement").get<std::string>(), "pinned_ram");
        EXPECT_TRUE(meta.at("capabilities").at("moe").get<bool>());
        EXPECT_TRUE(meta.at("capabilities").at("ple").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_FALSE(meta.at("capabilities").at("dflash").get<bool>());
        EXPECT_EQ(meta.at("ple").at("ple_layout").get<std::string>(), kWarpPleDiskLayout);
        EXPECT_EQ(meta.at("ple").at("row_count").get<uint64_t>(), 156ULL);
        EXPECT_EQ(meta.at("ple").at("seed").get<uint64_t>(), 1234ULL);
        EXPECT_EQ(meta.at("ple").at("eos_token_id").get<uint64_t>(), 127ULL);
        EXPECT_EQ(meta.at("ple").at("iq4_nl_scale_method").get<std::string>(), kWarpPleScaleMethod);

        auto tok_text = wf.read_section_text("tokenizer");
        ASSERT_TRUE(tok_text.ok());
        EXPECT_EQ(*tok_text.value, "IQ== 0\nIg== 1\nIw== 2\nJA== 3\n");

        // Verify PLE section rows are in exact numeric shard order (shard_2 before shard_10!)
        // and packed across 3 PagePacked56Per4K 4 KiB pages.
        const SectionEntry* ple_sec = wf.find_section(kSectionPle);
        ASSERT_NE(ple_sec, nullptr);
        EXPECT_EQ(ple_sec->alignment, kWarpAlign2M);
        EXPECT_EQ(ple_sec->size, ple::compute_ple_section_bytes(156ULL));
        EXPECT_EQ(ple_sec->size, 3ULL * ple::kPlePageBytes);
        auto ple_bytes = wf.read_section_bytes(kSectionPle);
        ASSERT_TRUE(ple_bytes.ok());
        for (uint64_t r = 0ULL; r < 156ULL; ++r) {
            const ple::PleDiskReadSpan span = ple::compute_ple_disk_read_span(0ULL, r);
            const uint64_t row_off = span.aligned_offset + span.intra_offset;
            const auto row_u8 = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(ple_bytes.value->data() + row_off),
                ple::kPleRowBytes);
            auto deq_row = dequantize_iq4_nl_rows(row_u8, 1ULL, ple::kPleRowDim);
            ASSERT_TRUE(deq_row.ok()) << deq_row.error;
            const float tol =
                std::max(1e-3F, 0.01F * std::fabs(expected_row_col0[static_cast<size_t>(r)]));
            EXPECT_NEAR((*deq_row.value)[0], expected_row_col0[static_cast<size_t>(r)], tol)
                << "row=" << r << " (checks numeric shard order)";
        }

        // Verify skipped visual/mtp tensors, absence of norm.weight, presence of I64 PLE tables,
        // and FP8 fixed-block linears (never 4-bit for 4-HC!).
        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        const WarpTensorIndex& idx = *idx_res.value;
        EXPECT_EQ(idx.find("model.language_model.norm.weight"), nullptr);
        EXPECT_EQ(idx.find("model.visual.patch_embed.proj.weight"), nullptr);
        EXPECT_EQ(idx.find("mtp.fc_hidden.weight"), nullptr);
        ASSERT_NE(idx.find("model.language_model.lm_head.weight"), nullptr);
        EXPECT_EQ(idx.find("model.language_model.lm_head.weight")->codec, WarpCodec::FP8);
        ASSERT_NE(idx.find("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_"
                           "down.weight"),
                  nullptr);
        EXPECT_EQ(idx.find("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_"
                           "down.weight")
                      ->codec,
                  WarpCodec::FP8);
        ASSERT_NE(idx.find("model.language_model.layers.0.attn_hyper_connection.block_inject_"
                           "weight.weight"),
                  nullptr);
        EXPECT_EQ(idx.find("model.language_model.layers.0.attn_hyper_connection.block_inject_"
                           "weight.weight")
                      ->codec,
                  WarpCodec::BF16);
        ASSERT_NE(idx.find("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"),
                  nullptr);
        EXPECT_EQ(
            idx.find("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")->codec,
            WarpCodec::I64);
        ASSERT_NE(idx.find("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"),
                  nullptr);
        EXPECT_EQ(
            idx.find("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight")->codec,
            WarpCodec::FP8);

        // Verify experts.layout has 0 B tail padding for NVFP4_PLANES [256x256] and verify
        // exact production Qwen4-35B-A3B [40x256, 512x2048] MoE layout math.
        auto layout_text = wf.read_section_text(kSectionExpertsLayout);
        ASSERT_TRUE(layout_text.ok());
        auto parsed_layout = parse_moe_layout_json(*layout_text.value);
        ASSERT_TRUE(parsed_layout.ok());
        EXPECT_EQ(parsed_layout.value->codec, WarpCodec::NVFP4_PLANES);
        EXPECT_EQ(parsed_layout.value->tail_pad_bytes, 0ULL);
        EXPECT_EQ(parsed_layout.value->activation, MoeActivation::SwiGlu);
        EXPECT_EQ(parsed_layout.value->router_policy, MoeRouterPolicy::SoftmaxTopK);

        const auto prod_moe = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::NVFP4_PLANES,
            .activation = MoeActivation::SwiGlu,
            .router_policy = MoeRouterPolicy::SoftmaxTopK,
            .num_layers = 40U,
            .num_experts = 256U,
            .top_k = 8U,
            .hidden_size = 2048U,
            .intermediate_size = 512U,
            .norm_topk_prob = true,
        });
        ASSERT_TRUE(prod_moe.ok());
        EXPECT_EQ(prod_moe.value->blob_stride_bytes, 1'769'472ULL);
        EXPECT_EQ(prod_moe.value->tail_pad_bytes, 0ULL);
        EXPECT_EQ(prod_moe.value->total_experts_bytes, 18'119'393'280ULL);
        EXPECT_EQ(prod_moe.value->num_layers * prod_moe.value->num_experts *
                      kWarpMoeNvfp4GlobalScalesPerExpert * sizeof(float),
                  122'880ULL);
        const auto prod_prof = make_uniform_moe_profile(40U, 256U);
        ASSERT_TRUE(prod_prof.ok());
        const auto prod_prof_bytes = serialize_moe_prof(*prod_prof.value);
        ASSERT_TRUE(prod_prof_bytes.ok());
        EXPECT_EQ(prod_prof_bytes.value->size(), sizeof(MoeProfHeader) + 40'960ULL);
    }

    // 2. Synthetic qwen4_exp variant: locked FP8 fixed block + MXFP8 embed_tokens +
    //    PagePacked56Per4K + 2D per-expert layout + custom expert profile + unfused gate/up.
    {
        SyntheticQwen4Config cfg{};
        cfg.model_type = "qwen4_exp";
        cfg.text_model_type = "qwen4_exp_text";
        cfg.experts_3d = false;
        cfg.sharded_ple = true;
        std::vector<float> expected_row_col0;
        const std::vector<SyntheticTensor> tensors =
            build_synthetic_qwen4_tensors(cfg, expected_row_col0);
        const auto ckpt_dir = tmp.path / "qwen4_exp_2d_experts";
        write_synthetic_qwen4_checkpoint(ckpt_dir, cfg, tensors);

        const auto prof_path = tmp.path / "custom_qwen4_prof.json";
        write_text_file(
            prof_path,
            nlohmann::json(
                {
                    {"num_layers", 4},
                    {"num_experts", 2},
                    {"frequencies", {{0.7F, 0.3F}, {0.4F, 0.6F}, {0.8F, 0.2F}, {0.5F, 0.5F}}},
                })
                .dump(2));

        const auto out_warp = tmp.path / "qwen4_exp_2d_experts.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.expert_profile_path = prof_path;
        opts.num_threads = 2U;
        opts.embedding_precision = EmbeddingPrecision::MXFP8;
        opts.fuse_gate_up = false;

        const auto conv = convert_hf_to_warp(opts, &ops);
        ASSERT_TRUE(conv.ok()) << conv.error;

        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok());
        const WarpFile& wf = *wf_res.value;

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok());
        EXPECT_EQ(idx_res.value->find("model.language_model.embed_tokens.weight")->codec,
                  WarpCodec::MXFP8);
        EXPECT_EQ(idx_res.value->find("model.language_model.lm_head.weight")->codec,
                  WarpCodec::FP8);
        EXPECT_NE(
            idx_res.value->find("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
            nullptr);

        // Verify every row via compute_ple_disk_read_span() across the 3 4KiB pages (156 rows).
        const SectionEntry* ple_sec = wf.find_section(kSectionPle);
        ASSERT_NE(ple_sec, nullptr);
        EXPECT_EQ(ple_sec->size, 3ULL * ple::kPlePageBytes);
        auto ple_bytes = wf.read_section_bytes(kSectionPle);
        ASSERT_TRUE(ple_bytes.ok());
        for (uint64_t r = 0ULL; r < 156ULL; ++r) {
            const ple::PleDiskReadSpan span = ple::compute_ple_disk_read_span(0ULL, r);
            const uint64_t row_off = span.aligned_offset + span.intra_offset;
            const auto row_u8 = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(ple_bytes.value->data() + row_off),
                ple::kPleRowBytes);
            auto deq_row = dequantize_iq4_nl_rows(row_u8, 1ULL, ple::kPleRowDim);
            ASSERT_TRUE(deq_row.ok()) << deq_row.error;
            const float tol =
                std::max(1e-3F, 0.01F * std::fabs(expected_row_col0[static_cast<size_t>(r)]));
            EXPECT_NEAR((*deq_row.value)[0], expected_row_col0[static_cast<size_t>(r)], tol)
                << "row=" << r;
        }
    }

    // 3. Negative control: gap in PLE shard numbering must fail conversion cleanly.
    {
        SyntheticQwen4Config cfg{};
        cfg.ple_shard_count = 3U;
        std::vector<float> tags;
        std::vector<SyntheticTensor> tensors = build_synthetic_qwen4_tensors(cfg, tags);
        for (SyntheticTensor& t : tensors) {
            if (t.name.ends_with("shard_1.weight")) {
                t.name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_9."
                         "weight";
                break;
            }
        }
        const auto bad_dir = tmp.path / "qwen4_bad_shards";
        write_synthetic_qwen4_checkpoint(bad_dir, cfg, tensors);
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_bad_shards.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("contiguous"), std::string::npos) << res.error;
    }
}

void append_synthetic_qwen_vit_tensors(std::vector<SyntheticTensor>& tensors,
                                       std::string_view vis_prefix, uint32_t depth,
                                       uint64_t vis_hidden, uint64_t vis_inter, uint64_t out_hidden,
                                       uint64_t patch_size, uint64_t merge_size,
                                       uint64_t temporal_patch, uint64_t num_pos_emb) {
    const uint64_t merged_hidden = vis_hidden * merge_size * merge_size;
    const std::string vp(vis_prefix);
    tensors.push_back(make_bf16_tensor(vp + "patch_embed.proj.weight",
                                       {vis_hidden, 3ULL, temporal_patch, patch_size, patch_size},
                                       2000U));
    tensors.push_back(make_bf16_tensor(vp + "patch_embed.proj.bias", {vis_hidden}, 2001U));
    tensors.push_back(make_bf16_tensor(vp + "pos_embed.weight", {num_pos_emb, vis_hidden}, 2002U));

    for (uint32_t l = 0U; l < depth; ++l) {
        const std::string bp = std::format("{}blocks.{}.", vp, l);
        const uint64_t s = 2100U + (static_cast<uint64_t>(l) * 20U);
        tensors.push_back(make_bf16_tensor(bp + "norm1.weight", {vis_hidden}, s + 0U));
        tensors.push_back(make_bf16_tensor(bp + "norm1.bias", {vis_hidden}, s + 1U));
        tensors.push_back(
            make_bf16_tensor(bp + "attn.qkv.weight", {3ULL * vis_hidden, vis_hidden}, s + 2U));
        tensors.push_back(make_bf16_tensor(bp + "attn.qkv.bias", {3ULL * vis_hidden}, s + 3U));
        tensors.push_back(
            make_bf16_tensor(bp + "attn.proj.weight", {vis_hidden, vis_hidden}, s + 4U));
        tensors.push_back(make_bf16_tensor(bp + "attn.proj.bias", {vis_hidden}, s + 5U));
        tensors.push_back(make_bf16_tensor(bp + "norm2.weight", {vis_hidden}, s + 6U));
        tensors.push_back(make_bf16_tensor(bp + "norm2.bias", {vis_hidden}, s + 7U));
        tensors.push_back(
            make_bf16_tensor(bp + "mlp.linear_fc1.weight", {vis_inter, vis_hidden}, s + 8U));
        tensors.push_back(make_bf16_tensor(bp + "mlp.linear_fc1.bias", {vis_inter}, s + 9U));
        tensors.push_back(
            make_bf16_tensor(bp + "mlp.linear_fc2.weight", {vis_hidden, vis_inter}, s + 10U));
        tensors.push_back(make_bf16_tensor(bp + "mlp.linear_fc2.bias", {vis_hidden}, s + 11U));
    }

    const std::string mp = vp + "merger.";
    tensors.push_back(make_bf16_tensor(mp + "norm.weight", {vis_hidden}, 2900U));
    tensors.push_back(make_bf16_tensor(mp + "norm.bias", {vis_hidden}, 2901U));
    tensors.push_back(
        make_bf16_tensor(mp + "linear_fc1.weight", {merged_hidden, merged_hidden}, 2902U));
    tensors.push_back(make_bf16_tensor(mp + "linear_fc1.bias", {merged_hidden}, 2903U));
    tensors.push_back(
        make_bf16_tensor(mp + "linear_fc2.weight", {out_hidden, merged_hidden}, 2904U));
    tensors.push_back(make_bf16_tensor(mp + "linear_fc2.bias", {out_hidden}, 2905U));
}

TEST(WarpConvertQwen4Test, MultimodalQwenVit333TensorsPrefixNormalizationAndNegativeControls) {
    ScopedTempDir tmp(std::filesystem::current_path());

    constexpr uint32_t kVisDepth = 27U;
    constexpr uint64_t kVisHidden = 16ULL;
    constexpr uint64_t kVisHeads = 4ULL;
    constexpr uint64_t kVisHeadDim = 4ULL;
    constexpr uint64_t kVisInter = 32ULL;
    constexpr uint64_t kOutHidden = 256ULL;
    constexpr uint64_t kPatchSize = 2ULL;
    constexpr uint64_t kMergeSize = 2ULL;
    constexpr uint64_t kTemporalPatch = 2ULL;
    constexpr uint64_t kNumPosEmb = 16ULL;

    auto write_multimodal_qwen4 = [&](const std::filesystem::path& dir, std::string_view vis_prefix,
                                      bool with_preprocessor_cfg,
                                      std::string_view drop_tensor_suffix = "") {
        SyntheticQwen4Config cfg{};
        cfg.include_mtp = false;
        cfg.ple_shard_count = 2U;
        cfg.ple_rows_per_shard = 16ULL;
        std::vector<float> tags;
        std::vector<SyntheticTensor> tensors = build_synthetic_qwen4_tensors(cfg, tags);
        append_synthetic_qwen_vit_tensors(tensors, vis_prefix, kVisDepth, kVisHidden, kVisInter,
                                          kOutHidden, kPatchSize, kMergeSize, kTemporalPatch,
                                          kNumPosEmb);
        if (!drop_tensor_suffix.empty()) {
            std::erase_if(tensors, [&](const SyntheticTensor& t) {
                return t.name.ends_with(drop_tensor_suffix);
            });
        }
        write_synthetic_qwen4_checkpoint(dir, cfg, tensors);

        nlohmann::json config_json = load_json_file(dir / "config.json");
        config_json["vision_start_token_id"] = 248053;
        config_json["vision_end_token_id"] = 248054;
        config_json["image_token_id"] = 248056;
        config_json["vision_config"] = {
            {"model_type", "qwen4_moe_vision"},
            {"depth", kVisDepth},
            {"hidden_size", kVisHidden},
            {"num_heads", kVisHeads},
            {"intermediate_size", kVisInter},
            {"out_hidden_size", kOutHidden},
            {"in_channels", 3},
            {"patch_size", kPatchSize},
            {"spatial_merge_size", kMergeSize},
            {"temporal_patch_size", kTemporalPatch},
            {"num_position_embeddings", kNumPosEmb},
        };
        write_text_file(dir / "config.json", config_json.dump(2));
        write_text_file(
            dir / "tokenizer_config.json",
            R"({"tokenizer_class":"Qwen4Tokenizer","added_tokens_decoder":{"126":{"content":"<|im_start|>","special":true},"127":{"content":"<|im_end|>","special":true}}})");
        if (with_preprocessor_cfg) {
            write_text_file(
                dir / "preprocessor_config.json",
                R"({"size":{"shortest_edge":32768,"longest_edge":262144},"patch_size":2})");
        }
    };

    // 1. Canonical model.visual.* prefix with 27 blocks (333 BF16 tensors) + preprocessor_config.
    {
        const auto ckpt_dir = tmp.path / "qwen4_mm_canonical";
        write_multimodal_qwen4(ckpt_dir, "model.visual.", true);

        const auto out_warp = tmp.path / "qwen4_mm_canonical.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &ops);
        ASSERT_TRUE(conv.ok()) << conv.error;

        const VerifyReport quick = verify_warp_file(out_warp, VerifyOptions{.quick = true});
        ASSERT_TRUE(quick.valid) << verify_report_to_text(quick);
        const VerifyReport full =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        const WarpFile& wf = *wf_res.value;

        const SectionEntry* vis_sec = wf.find_section(kSectionVision);
        ASSERT_NE(vis_sec, nullptr);
        EXPECT_EQ(vis_sec->alignment, kWarpAlign2M);

        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok());
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_TRUE(meta.at("capabilities").at("vision").get<bool>());
        EXPECT_NE(std::ranges::find(meta.at("modalities"), nlohmann::json("image")),
                  meta.at("modalities").end());

        const nlohmann::json& vc = meta.at("vision_config");
        EXPECT_EQ(vc.at("vision_arch").get<std::string>(), "qwen_vit");
        EXPECT_EQ(vc.at("num_layers").get<uint32_t>(), kVisDepth);
        EXPECT_EQ(vc.at("hidden_size").get<uint64_t>(), kVisHidden);
        EXPECT_EQ(vc.at("num_heads").get<uint64_t>(), kVisHeads);
        EXPECT_EQ(vc.at("head_dim").get<uint64_t>(), kVisHeadDim);
        EXPECT_EQ(vc.at("intermediate_size").get<uint64_t>(), kVisInter);
        EXPECT_EQ(vc.at("out_hidden_size").get<uint64_t>(), kOutHidden);
        EXPECT_EQ(vc.at("patch_size").get<uint64_t>(), kPatchSize);
        EXPECT_EQ(vc.at("spatial_merge_size").get<uint64_t>(), kMergeSize);
        EXPECT_EQ(vc.at("temporal_patch_size").get<uint64_t>(), kTemporalPatch);
        EXPECT_EQ(vc.at("num_position_embeddings").get<uint64_t>(), kNumPosEmb);
        EXPECT_DOUBLE_EQ(vc.at("rope_theta").get<double>(), 10000.0);
        EXPECT_EQ(vc.at("shortest_edge").get<uint64_t>(), 32768ULL);
        EXPECT_EQ(vc.at("longest_edge").get<uint64_t>(), 262144ULL);
        EXPECT_EQ(vc.at("vision_start_token_id").get<uint32_t>(), 248053U);
        EXPECT_EQ(vc.at("vision_end_token_id").get<uint32_t>(), 248054U);
        EXPECT_EQ(vc.at("image_token_id").get<uint32_t>(), 248056U);
        EXPECT_EQ(vc.at("layer_offsets").size(), kVisDepth);
        EXPECT_EQ(vc.at("layer_sizes").size(), kVisDepth);
        EXPECT_GT(vc.at("non_layer_bytes").get<uint64_t>(), 0ULL);
        EXPECT_GT(vc.at("max_layer_bytes").get<uint64_t>(), 0ULL);
        EXPECT_GT(vc.at("merger_offset").get<uint64_t>(), 0ULL);
        EXPECT_GT(vc.at("merger_bytes").get<uint64_t>(), 0ULL);
        EXPECT_GE(vc.at("encoder_borrow_pages").get<uint32_t>(), 1U);

        auto idx_res = wf.load_tensor_index();
        ASSERT_TRUE(idx_res.ok());
        size_t vis_count = 0U;
        for (const WarpTensorDesc& d : idx_res.value->tensors) {
            if (d.section == kSectionVision) {
                ++vis_count;
                EXPECT_EQ(d.codec, WarpCodec::BF16);
                EXPECT_TRUE(d.name.starts_with("model.visual.")) << d.name;
            }
        }
        EXPECT_EQ(vis_count, 333U);
        ASSERT_NE(idx_res.value->find("model.visual.patch_embed.proj.weight"), nullptr);
        ASSERT_NE(idx_res.value->find("model.visual.blocks.26.mlp.linear_fc2.bias"), nullptr);
        ASSERT_NE(idx_res.value->find("model.visual.merger.linear_fc2.bias"), nullptr);

        // Verify WarpVocabTable::load_from_warp decodes tiktoken + added_tokens_decoder from .warp.
        auto vocab_res = WarpVocabTable::load_from_warp(wf);
        ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
        EXPECT_EQ(vocab_res.value->vocab_size(), 128U);
        EXPECT_EQ(vocab_res.value->decode_piece(0), "!");
        EXPECT_EQ(vocab_res.value->raw_piece(126), "<|im_start|>");
        EXPECT_EQ(vocab_res.value->find_token_id("<|im_end|>"), 127);
    }

    // 2. Unprefixed visual.* checkpoint normalizes to canonical model.visual.*, uses default
    //    edges when preprocessor_config.json is absent, and reads rope_parameters.rope_theta.
    {
        const auto ckpt_dir = tmp.path / "qwen4_mm_unprefixed";
        write_multimodal_qwen4(ckpt_dir, "visual.", false);
        nlohmann::json cfg_json = load_json_file(ckpt_dir / "config.json");
        cfg_json["vision_config"]["rope_parameters"] = {{"rope_theta", 50000.0}};
        write_text_file(ckpt_dir / "config.json", cfg_json.dump(2));

        const auto out_warp = tmp.path / "qwen4_mm_unprefixed.warp";
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;

        const auto conv = convert_hf_to_warp(opts, &ops);
        ASSERT_TRUE(conv.ok()) << conv.error;
        const VerifyReport full = verify_warp_file(out_warp, VerifyOptions{.quick = false});
        ASSERT_TRUE(full.valid) << verify_report_to_text(full);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok());
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok());
        const nlohmann::json meta = nlohmann::json::parse(*meta_text.value);
        EXPECT_EQ(meta.at("vision_config").at("shortest_edge").get<uint64_t>(), 65536ULL);
        EXPECT_EQ(meta.at("vision_config").at("longest_edge").get<uint64_t>(), 16777216ULL);
        EXPECT_DOUBLE_EQ(meta.at("vision_config").at("rope_theta").get<double>(), 50000.0);
        auto idx_res = wf_res.value->load_tensor_index();
        ASSERT_TRUE(idx_res.ok());
        EXPECT_NE(idx_res.value->find("model.visual.patch_embed.proj.weight"), nullptr);
        EXPECT_EQ(idx_res.value->find("visual.patch_embed.proj.weight"), nullptr);
    }

    // 3. Negative red control: missing required merger tensor fails conversion cleanly.
    {
        const auto bad_dir = tmp.path / "qwen4_mm_missing_merger";
        write_multimodal_qwen4(bad_dir, "model.visual.", false, "merger.linear_fc2.bias");
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_missing_merger.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("merger.linear_fc2.bias"), std::string::npos) << res.error;
    }

    // 4. Negative red control: missing patch_embed.proj.weight when other model.visual.* tensors
    //    exist MUST fail deterministically instead of silently producing a text-only .warp.
    {
        const auto bad_dir = tmp.path / "qwen4_mm_missing_patch_embed";
        write_multimodal_qwen4(bad_dir, "model.visual.", false, "patch_embed.proj.weight");
        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_missing_patch_embed.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("patch_embed.proj.weight"), std::string::npos) << res.error;
    }

    // 5. Negative red control: visual tensors present without vision_config fail deterministically.
    {
        const auto bad_dir = tmp.path / "qwen4_mm_missing_vision_cfg";
        write_multimodal_qwen4(bad_dir, "model.visual.", false);
        nlohmann::json cfg_json = load_json_file(bad_dir / "config.json");
        cfg_json.erase("vision_config");
        write_text_file(bad_dir / "config.json", cfg_json.dump(2));

        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_missing_vision_cfg.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("vision_config"), std::string::npos) << res.error;
    }

    // 6. Negative red control: malformed preprocessor_config.json (shortest_edge > longest_edge).
    {
        const auto bad_dir = tmp.path / "qwen4_mm_bad_preprocessor_edges";
        write_multimodal_qwen4(bad_dir, "model.visual.", false);
        write_text_file(bad_dir / "preprocessor_config.json",
                        R"({"size":{"shortest_edge":524288,"longest_edge":65536},"patch_size":2})");

        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_bad_preprocessor_edges.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("shortest_edge"), std::string::npos) << res.error;
    }

    // 7. Negative red control: non-perfect-square num_position_embeddings fails conversion cleanly.
    {
        const auto bad_dir = tmp.path / "qwen4_mm_nonsquare_pos";
        write_multimodal_qwen4(bad_dir, "model.visual.", false);
        nlohmann::json cfg_json = load_json_file(bad_dir / "config.json");
        cfg_json["vision_config"]["num_position_embeddings"] = 15;
        write_text_file(bad_dir / "config.json", cfg_json.dump(2));

        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_nonsquare_pos.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("perfect square"), std::string::npos) << res.error;
    }

    // 8. Negative red control: mixed model.visual.* and visual.* prefixes fail conversion cleanly.
    {
        const auto bad_dir = tmp.path / "qwen4_mm_mixed_prefix";
        SyntheticQwen4Config cfg{};
        cfg.include_mtp = false;
        cfg.ple_shard_count = 2U;
        cfg.ple_rows_per_shard = 16ULL;
        std::vector<float> tags;
        std::vector<SyntheticTensor> tensors = build_synthetic_qwen4_tensors(cfg, tags);
        append_synthetic_qwen_vit_tensors(tensors, "model.visual.", kVisDepth, kVisHidden,
                                          kVisInter, kOutHidden, kPatchSize, kMergeSize,
                                          kTemporalPatch, kNumPosEmb);
        tensors.push_back(make_bf16_tensor("visual.extra.weight", {kVisHidden}, 999U));
        write_synthetic_qwen4_checkpoint(bad_dir, cfg, tensors);

        MockCpuQuantBackend mock;
        const ConvertQuantBackend ops = mock.make_ops();
        ConvertOptions opts;
        opts.input_dir = bad_dir;
        opts.output_path = tmp.path / "qwen4_mm_mixed_prefix.warp";
        const auto res = convert_hf_to_warp(opts, &ops);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("mixes"), std::string::npos) << res.error;
    }
}

} // namespace
} // namespace warp
