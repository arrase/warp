#pragma once

#include "warp/safetensors.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warp {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::filesystem::path& base_dir) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = base_dir / ("warp_test_cv_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    ScopedTempDir(ScopedTempDir&&) = delete;
    ScopedTempDir& operator=(ScopedTempDir&&) = delete;
};

struct SyntheticTensor {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    std::vector<std::byte> raw_bytes;
    std::vector<double> expected_f64;
};

inline SyntheticTensor make_qat_bf16_tensor(std::string name, uint64_t n, uint64_t k, uint64_t seed,
                                            bool include_zero_group = false) {
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    std::vector<uint16_t> bf16_vals(static_cast<size_t>(n * k));
    std::vector<double> expected(static_cast<size_t>(n * k));

    for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t kb = 0; kb < k_groups; ++kb) {
            if (include_zero_group && r == 0ULL && kb == 0ULL) {
                for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                    bf16_vals[static_cast<size_t>(j)] = 0U;
                    expected[static_cast<size_t>(j)] = 0.0;
                }
                continue;
            }
            const float raw_scale =
                0.03125F * static_cast<float>(1U + ((seed + r + (kb * 3U)) % 7U));
            const uint16_t d_bits = f32_to_f16(raw_scale);
            const float d = f16_to_f32(d_bits);

            for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                int q = static_cast<int>((seed + (r * 7U) + (kb * 11U) + (j * 5U)) % 16U) - 8;
                if (j == 0U) {
                    q = -8;
                } else if (j == 1U) {
                    q = 7;
                }
                const uint16_t w_bf16 = f32_to_bf16(static_cast<float>(q) * d);
                const size_t idx = static_cast<size_t>((r * k) + (kb * kWarpInt4GroupSize) + j);
                bf16_vals[idx] = w_bf16;
                expected[idx] = bf16_to_f64(w_bf16);
            }
        }
    }

    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::BF16;
    t.shape = {n, k};
    t.raw_bytes.resize(bf16_vals.size() * sizeof(uint16_t));
    std::memcpy(t.raw_bytes.data(), bf16_vals.data(), t.raw_bytes.size());
    t.expected_f64 = std::move(expected);
    return t;
}

inline SyntheticTensor make_bf16_tensor(std::string name, std::vector<uint64_t> shape,
                                        uint64_t seed) {
    uint64_t count = 1U;
    for (uint64_t dim : shape) {
        count *= dim;
    }
    std::vector<uint16_t> bf16_vals(static_cast<size_t>(count));
    std::vector<double> expected(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        const float val = 0.25F + (0.015625F * static_cast<float>((seed + (i * 5U)) % 64U));
        const uint16_t bits = f32_to_bf16(val);
        bf16_vals[static_cast<size_t>(i)] = bits;
        expected[static_cast<size_t>(i)] = bf16_to_f64(bits);
    }
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::BF16;
    t.shape = std::move(shape);
    t.raw_bytes.resize(bf16_vals.size() * sizeof(uint16_t));
    std::memcpy(t.raw_bytes.data(), bf16_vals.data(), t.raw_bytes.size());
    t.expected_f64 = std::move(expected);
    return t;
}

inline SyntheticTensor make_f32_tensor(std::string name, std::vector<uint64_t> shape,
                                       uint64_t seed) {
    uint64_t count = 1U;
    for (uint64_t dim : shape) {
        count *= dim;
    }
    std::vector<float> f32_vals(static_cast<size_t>(count));
    std::vector<double> expected(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        // Deliberately use non-BF16-representable mantissa bits to prove F32 is never downcast.
        const float val = 1.0001234F + (0.0037113F * static_cast<float>((seed + i) % 97U));
        f32_vals[static_cast<size_t>(i)] = val;
        expected[static_cast<size_t>(i)] = static_cast<double>(val);
    }
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::F32;
    t.shape = std::move(shape);
    t.raw_bytes.resize(f32_vals.size() * sizeof(float));
    std::memcpy(t.raw_bytes.data(), f32_vals.data(), t.raw_bytes.size());
    t.expected_f64 = std::move(expected);
    return t;
}

inline void write_safetensors_file(const std::filesystem::path& path,
                                   std::span<const SyntheticTensor> tensors) {
    nlohmann::json header = nlohmann::json::object();
    std::vector<std::byte> payload;
    uint64_t offset = 0;
    for (const SyntheticTensor& t : tensors) {
        header[t.name] = {
            {"dtype", dtype_name(t.dtype)},
            {"shape", t.shape},
            {"data_offsets", {offset, offset + t.raw_bytes.size()}},
        };
        payload.insert(payload.end(), t.raw_bytes.begin(), t.raw_bytes.end());
        offset += t.raw_bytes.size();
    }

    const std::string hdr = header.dump();
    const uint64_t hdr_len = hdr.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

inline void write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

inline std::vector<SyntheticTensor> build_synthetic_gemma4_tensors() {
    constexpr uint64_t kVocab = 64U;
    constexpr uint64_t kHidden = 128U;
    constexpr uint64_t kInter = 128U;
    constexpr uint64_t kHeadDim = 64U;
    constexpr uint64_t kQRows = 128U; // 2 heads * 64
    constexpr uint64_t kKvRows = 64U; // 1 head * 64

    std::vector<SyntheticTensor> tensors;
    tensors.push_back(
        make_bf16_tensor("model.language_model.embed_tokens.weight", {kVocab, kHidden}, 1U));

    // Layer 0: sliding_attention with v_proj; input_layernorm is F32 (must never be downcast).
    tensors.push_back(
        make_f32_tensor("model.language_model.layers.0.input_layernorm.weight", {kHidden}, 10U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.self_attn.q_proj.weight",
                                           kQRows, kHidden, 11U, true));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.self_attn.k_proj.weight",
                                           kKvRows, kHidden, 12U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.self_attn.v_proj.weight",
                                           kKvRows, kHidden, 13U));
    tensors.push_back(
        make_bf16_tensor("model.language_model.layers.0.self_attn.q_norm.weight", {kHeadDim}, 14U));
    tensors.push_back(
        make_bf16_tensor("model.language_model.layers.0.self_attn.k_norm.weight", {kHeadDim}, 15U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.self_attn.o_proj.weight",
                                           kHidden, kQRows, 16U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.0.post_attention_layernorm.weight", {kHidden}, 17U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.0.pre_feedforward_layernorm.weight", {kHidden}, 18U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.mlp.gate_proj.weight",
                                           kInter, kHidden, 19U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.mlp.up_proj.weight",
                                           kInter, kHidden, 20U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.0.mlp.down_proj.weight",
                                           kHidden, kInter, 21U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.0.post_feedforward_layernorm.weight", {kHidden}, 22U));
    tensors.push_back(make_bf16_tensor("model.language_model.layers.0.layer_scalar", {1U}, 23U));

    // Layer 1: full_attention with attention_k_eq_v = true (no v_proj).
    tensors.push_back(
        make_bf16_tensor("model.language_model.layers.1.input_layernorm.weight", {kHidden}, 30U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.self_attn.q_proj.weight",
                                           kQRows, kHidden, 31U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.self_attn.k_proj.weight",
                                           kKvRows, kHidden, 32U));
    tensors.push_back(
        make_bf16_tensor("model.language_model.layers.1.self_attn.q_norm.weight", {kHeadDim}, 34U));
    tensors.push_back(
        make_bf16_tensor("model.language_model.layers.1.self_attn.k_norm.weight", {kHeadDim}, 35U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.self_attn.o_proj.weight",
                                           kHidden, kQRows, 36U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.1.post_attention_layernorm.weight", {kHidden}, 37U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.1.pre_feedforward_layernorm.weight", {kHidden}, 38U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.mlp.gate_proj.weight",
                                           kInter, kHidden, 39U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.mlp.up_proj.weight",
                                           kInter, kHidden, 40U));
    tensors.push_back(make_qat_bf16_tensor("model.language_model.layers.1.mlp.down_proj.weight",
                                           kHidden, kInter, 41U));
    tensors.push_back(make_bf16_tensor(
        "model.language_model.layers.1.post_feedforward_layernorm.weight", {kHidden}, 42U));
    tensors.push_back(make_f32_tensor("model.language_model.layers.1.layer_scalar", {1U}, 43U));

    tensors.push_back(make_bf16_tensor("model.language_model.norm.weight", {kHidden}, 50U));
    return tensors;
}

inline void write_synthetic_gemma4_metadata(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);

    const nlohmann::json config{
        {"model_type", "gemma4_unified"},
        {"tie_word_embeddings", true},
        {"text_config",
         {
             {"model_type", "gemma4_unified_text"},
             {"num_hidden_layers", 2},
             {"hidden_size", 128},
             {"intermediate_size", 128},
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
    write_text_file(dir / "chat_template.jinja",
                    "{{ bos_token }}{% for m in messages %}{{ m }}{% endfor %}");
}

inline void write_synthetic_gemma4_checkpoint(const std::filesystem::path& dir,
                                              std::span<const SyntheticTensor> tensors,
                                              bool sharded) {
    write_synthetic_gemma4_metadata(dir);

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

inline std::vector<SyntheticTensor>
build_synthetic_drafter_mtp_tensors(uint64_t backbone_hidden = 128U, uint64_t hidden = 64U,
                                    uint64_t inter = 128U, uint64_t vocab = 64U,
                                    uint64_t num_heads = 2U, uint64_t head_dim = 64U,
                                    uint64_t global_head_dim = 64U, uint64_t num_layers = 2U) {
    std::vector<SyntheticTensor> tensors;
    tensors.push_back(
        make_qat_bf16_tensor("pre_projection.weight", hidden, backbone_hidden * 2ULL, 400U, true));
    tensors.push_back(
        make_qat_bf16_tensor("post_projection.weight", backbone_hidden, hidden, 401U));
    tensors.push_back(make_bf16_tensor("model.embed_tokens.weight", {vocab, hidden}, 402U));
    tensors.push_back(make_bf16_tensor("model.norm.weight", {hidden}, 403U));

    for (uint64_t i = 0ULL; i < num_layers; ++i) {
        const std::string p = std::format("model.layers.{}.", i);
        const bool is_full = (i + 1ULL == num_layers);
        const uint64_t hd = is_full ? global_head_dim : head_dim;
        const uint64_t q_dim = num_heads * hd;
        const uint64_t seed = 410U + (i * 20U);

        tensors.push_back(make_bf16_tensor(p + "input_layernorm.weight", {hidden}, seed));
        tensors.push_back(
            make_qat_bf16_tensor(p + "self_attn.q_proj.weight", q_dim, hidden, seed + 1U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {hd}, seed + 2U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "self_attn.o_proj.weight", hidden, q_dim, seed + 3U));
        tensors.push_back(
            make_bf16_tensor(p + "post_attention_layernorm.weight", {hidden}, seed + 4U));
        tensors.push_back(
            make_bf16_tensor(p + "pre_feedforward_layernorm.weight", {hidden}, seed + 5U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "mlp.gate_proj.weight", inter, hidden, seed + 6U));
        tensors.push_back(make_qat_bf16_tensor(p + "mlp.up_proj.weight", inter, hidden, seed + 7U));
        tensors.push_back(
            make_qat_bf16_tensor(p + "mlp.down_proj.weight", hidden, inter, seed + 8U));
        tensors.push_back(
            make_bf16_tensor(p + "post_feedforward_layernorm.weight", {hidden}, seed + 9U));
        tensors.push_back(make_bf16_tensor(p + "layer_scalar", {1U}, seed + 10U));
    }
    return tensors;
}

inline void write_synthetic_drafter_mtp_checkpoint(
    const std::filesystem::path& dir, std::span<const SyntheticTensor> tensors,
    std::string_view model_type = "gemma4_unified_assistant", uint64_t backbone_hidden = 128U,
    uint64_t hidden = 64U, uint64_t inter = 128U, uint64_t vocab = 64U, uint64_t num_heads = 2U,
    uint64_t num_kv_heads = 1U, uint64_t num_global_kv_heads = 1U, uint64_t head_dim = 64U,
    uint64_t global_head_dim = 64U, uint64_t num_layers = 2U, bool use_ordered_embeddings = false) {
    std::filesystem::create_directories(dir);
    nlohmann::json layer_types = nlohmann::json::array();
    for (uint64_t i = 0ULL; i < num_layers; ++i) {
        layer_types.push_back((i + 1ULL == num_layers) ? "full_attention" : "sliding_attention");
    }
    const nlohmann::json config{
        {"model_type", model_type},
        {"backbone_hidden_size", backbone_hidden},
        {"tie_word_embeddings", true},
        {"use_ordered_embeddings", use_ordered_embeddings},
        {"text_config",
         {
             {"model_type",
              model_type == "gemma4_assistant" ? "gemma4_text" : "gemma4_unified_text"},
             {"num_hidden_layers", num_layers},
             {"hidden_size", hidden},
             {"intermediate_size", inter},
             {"vocab_size", vocab},
             {"num_attention_heads", num_heads},
             {"num_key_value_heads", num_kv_heads},
             {"num_global_key_value_heads", num_global_kv_heads},
             {"head_dim", head_dim},
             {"global_head_dim", global_head_dim},
             {"attention_k_eq_v", true},
             {"sliding_window", 1024},
             {"rms_norm_eps", 1.0e-6},
             {"final_logit_softcapping", nullptr},
             {"layer_types", std::move(layer_types)},
         }},
    };
    write_text_file(dir / "config.json", config.dump(2));
    write_safetensors_file(dir / "model.safetensors", tensors);
}

inline std::vector<SyntheticTensor>
build_synthetic_qwen3_5_tensors(std::string_view prefix = "language_model.") {
    constexpr uint64_t kVocab = 64U;
    constexpr uint64_t kHidden = 128U;
    constexpr uint64_t kInter = 128U;
    constexpr uint64_t kHeadDim = 64U;
    constexpr uint64_t kLinValHeads = 32U;

    const std::string pfx(prefix);
    std::vector<SyntheticTensor> tensors;
    tensors.push_back(make_bf16_tensor(pfx + "embed_tokens.weight", {kVocab, kHidden}, 1U));

    // Layer 0: linear_attention (GDN).
    const std::string l0 = pfx + "layers.0.";
    tensors.push_back(make_f32_tensor(l0 + "input_layernorm.weight", {kHidden}, 10U));
    tensors.push_back(
        make_bf16_tensor(l0 + "linear_attn.in_proj_qkv.weight", {256U, kHidden}, 11U));
    tensors.push_back(make_bf16_tensor(l0 + "linear_attn.in_proj_z.weight", {128U, kHidden}, 12U));
    tensors.push_back(
        make_bf16_tensor(l0 + "linear_attn.in_proj_a.weight", {kLinValHeads, kHidden}, 13U));
    tensors.push_back(
        make_bf16_tensor(l0 + "linear_attn.in_proj_b.weight", {kLinValHeads, kHidden}, 14U));
    tensors.push_back(make_bf16_tensor(l0 + "linear_attn.conv1d.weight", {256U, 1U, 4U}, 15U));
    tensors.push_back(make_f32_tensor(l0 + "linear_attn.A_log", {kLinValHeads}, 16U));
    tensors.push_back(make_f32_tensor(l0 + "linear_attn.dt_bias", {kLinValHeads}, 17U));
    tensors.push_back(make_f32_tensor(l0 + "linear_attn.norm.weight", {kHidden}, 18U));
    tensors.push_back(make_bf16_tensor(l0 + "linear_attn.out_proj.weight", {kHidden, 128U}, 19U));
    tensors.push_back(make_bf16_tensor(l0 + "post_attention_layernorm.weight", {kHidden}, 20U));
    tensors.push_back(make_bf16_tensor(l0 + "mlp.gate_proj.weight", {kInter, kHidden}, 21U));
    tensors.push_back(make_bf16_tensor(l0 + "mlp.up_proj.weight", {kInter, kHidden}, 22U));
    tensors.push_back(make_bf16_tensor(l0 + "mlp.down_proj.weight", {kHidden, kInter}, 23U));

    // Layer 1: full_attention.
    const std::string l1 = pfx + "layers.1.";
    tensors.push_back(make_bf16_tensor(l1 + "input_layernorm.weight", {kHidden}, 30U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.q_proj.weight", {256U, kHidden}, 31U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.k_proj.weight", {64U, kHidden}, 32U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.v_proj.weight", {64U, kHidden}, 33U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.q_norm.weight", {kHeadDim}, 34U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.k_norm.weight", {kHeadDim}, 35U));
    tensors.push_back(make_bf16_tensor(l1 + "self_attn.o_proj.weight", {kHidden, 128U}, 36U));
    tensors.push_back(make_bf16_tensor(l1 + "post_attention_layernorm.weight", {kHidden}, 37U));
    tensors.push_back(make_bf16_tensor(l1 + "mlp.gate_proj.weight", {kInter, kHidden}, 38U));
    tensors.push_back(make_bf16_tensor(l1 + "mlp.up_proj.weight", {kInter, kHidden}, 39U));
    tensors.push_back(make_bf16_tensor(l1 + "mlp.down_proj.weight", {kHidden, kInter}, 40U));

    tensors.push_back(make_bf16_tensor(pfx + "norm.weight", {kHidden}, 50U));

    // Vision & lm_head tensors that MUST be stripped/omitted by plan_qwen3_5.
    tensors.push_back(make_bf16_tensor("visual.patch_embed.proj.weight", {64U, 64U}, 90U));
    tensors.push_back(make_bf16_tensor("model.visual.blocks.0.attn.qkv.weight", {64U, 64U}, 91U));
    tensors.push_back(make_bf16_tensor("lm_head.weight", {kVocab, kHidden}, 92U));
    return tensors;
}

inline nlohmann::json make_synthetic_decision_config(size_t num_codes = 16U,
                                                     bool include_temperature = true) {
    nlohmann::json codes = nlohmann::json::array();
    nlohmann::json token_ids = nlohmann::json::array();
    for (size_t i = 0; i < num_codes; ++i) {
        codes.push_back(std::string(1U, static_cast<char>('A' + i)));
        token_ids.push_back(static_cast<int32_t>(32U + i));
    }
    nlohmann::json cfg{
        {"codes", std::move(codes)},
        {"token_ids", std::move(token_ids)},
    };
    if (include_temperature) {
        cfg["temperature"] = 1.3302962111834522;
    }
    return cfg;
}

inline void write_synthetic_qwen3_5_checkpoint(const std::filesystem::path& dir,
                                               std::span<const SyntheticTensor> tensors,
                                               bool with_readout = true,
                                               bool use_fallback_manifest = false,
                                               std::string_view readout_key = "weight",
                                               bool sharded = false) {
    std::filesystem::create_directories(dir);

    const nlohmann::json config{
        {"model_type", "qwen3_5"},
        {"architectures", nlohmann::json::array({"Qwen3_5Model"})},
        {"text_config",
         {
             {"model_type", "qwen3_5_text"},
             {"hidden_size", 128},
             {"intermediate_size", 128},
             {"num_hidden_layers", 2},
             {"layer_types", nlohmann::json::array({"linear_attention", "full_attention"})},
             {"full_attention_interval", 2},
             {"head_dim", 64},
             {"num_attention_heads", 2},
             {"num_key_value_heads", 1},
             {"linear_num_key_heads", 16},
             {"linear_num_value_heads", 32},
             {"linear_key_head_dim", 128},
             {"linear_value_head_dim", 128},
             {"linear_conv_kernel_dim", 4},
             {"vocab_size", 64},
         }},
    };
    write_text_file(dir / "config.json", config.dump(2));
    write_text_file(
        dir / "tokenizer.json",
        R"({"version":"1.0","model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<|fim_suffix|>":2,"hello":3}},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<|fim_suffix|>","special":true}]})");
    write_text_file(dir / "tokenizer_config.json", R"({"eos_token":"<eos>"})");
    write_text_file(dir / "generation_config.json", R"({"eos_token_id":1})");

    if (!sharded) {
        write_safetensors_file(dir / "model.safetensors", tensors);
    } else {
        const size_t split = tensors.size() / 2U;
        write_safetensors_file(dir / "model-00001-of-00002.safetensors", tensors.subspan(0, split));
        write_safetensors_file(dir / "model-00002-of-00002.safetensors", tensors.subspan(split));
        nlohmann::json weight_map = nlohmann::json::object();
        for (size_t i = 0; i < tensors.size(); ++i) {
            weight_map[tensors[i].name] = (i < split) ? "model-00001-of-00002.safetensors"
                                                      : "model-00002-of-00002.safetensors";
        }
        write_text_file(dir / "model.safetensors.index.json",
                        nlohmann::json({{"weight_map", std::move(weight_map)}}).dump(2));
    }

    if (with_readout) {
        const std::array<SyntheticTensor, 1> readout_tensors{
            make_bf16_tensor(std::string(readout_key), {16U, 128U}, 77U),
        };
        write_safetensors_file(dir / "readout.safetensors", readout_tensors);
        write_text_file(dir / "decision_config.json",
                        make_synthetic_decision_config(16U, true).dump(2));
        if (!use_fallback_manifest) {
            const nlohmann::json manifest{
                {"temperature", 1.3302962111834522},
                {"joint_protocol", {{"template", "joint-chunked-readout-v1"}, {"version", 1}}},
            };
            write_text_file(dir / "release-manifest.json", manifest.dump(2));
        } else {
            write_text_file(
                dir / "joint_config.json",
                nlohmann::json({{"joint_protocol", {{"template", "joint-chunked-readout-v1"}}}})
                    .dump(2));
        }
    }
}

struct MockCpuQuantBackend {
    struct LayerEvent {
        bool is_begin = false;
        int32_t layer_idx = -1;
    };

    std::vector<std::string> calibrated_names;
    std::vector<std::string> quantized_names;
    std::array<LayerEvent, 64> raw_layer_events{};
    size_t raw_layer_event_count = 0U;
    int32_t current_active_layers = 0;
    int32_t max_concurrent_layers = 0;
    Nvfp4QuantMethod observed_nvfp4_method = Nvfp4QuantMethod::Auto;
    Fp8QuantMethod observed_fp8_method = Fp8QuantMethod::Auto;

    std::optional<float> override_calibrated_scale;
    bool inject_global_scale_mismatch = false;
    std::optional<uint8_t> inject_bad_ue4m3_byte;
    std::optional<int32_t> fail_quantize_on_layer;

    void record_layer_event(bool is_begin, int32_t layer_idx) noexcept {
        if (raw_layer_event_count < raw_layer_events.size()) {
            raw_layer_events[raw_layer_event_count] =
                LayerEvent{.is_begin = is_begin, .layer_idx = layer_idx};
            ++raw_layer_event_count;
        }
    }

    [[nodiscard]] std::vector<std::string> layer_event_strings() const {
        std::vector<std::string> out;
        out.reserve(raw_layer_event_count);
        for (size_t i = 0; i < raw_layer_event_count; ++i) {
            out.push_back(std::format("{}:{}", raw_layer_events[i].is_begin ? "begin" : "end",
                                      raw_layer_events[i].layer_idx));
        }
        return out;
    }

    [[nodiscard]] static float decode_src_elem(std::span<const std::byte> src, DType dtype,
                                               size_t idx) noexcept {
        if (dtype == DType::BF16) {
            uint16_t raw = 0U;
            std::memcpy(&raw, src.subspan(idx * 2U, 2U).data(), sizeof(raw));
            return bf16_to_f32(raw);
        }
        if (dtype == DType::F16) {
            uint16_t raw = 0U;
            std::memcpy(&raw, src.subspan(idx * 2U, 2U).data(), sizeof(raw));
            return f16_to_f32(raw);
        }
        float v = 0.0F;
        std::memcpy(&v, src.subspan(idx * 4U, 4U).data(), sizeof(v));
        return v;
    }

    [[nodiscard]] static uint8_t encode_e2m1_rn(float x) noexcept {
        static constexpr std::array<float, 8> kMag{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
        const uint8_t sign = std::signbit(x) ? 0x08U : 0x00U;
        const float a = std::fabs(x);
        uint8_t best = 0U;
        float best_err = std::fabs(a - kMag[0]);
        for (uint8_t i = 1U; i < 8U; ++i) {
            const float err = std::fabs(a - kMag[i]);
            if (err < best_err ||
                (std::bit_cast<uint32_t>(err) == std::bit_cast<uint32_t>(best_err) &&
                 (i & 1U) == 0U)) {
                best_err = err;
                best = i;
            }
        }
        return static_cast<uint8_t>(sign | best);
    }

    [[nodiscard]] static Result<float> calibrate_cb(void* raw_ctx, const ConvertQuantRequest& req) {
        auto* self = static_cast<MockCpuQuantBackend*>(raw_ctx);
        self->calibrated_names.emplace_back(req.tensor_name);
        self->observed_nvfp4_method = req.nvfp4_method;
        self->observed_fp8_method = req.fp8_method;
        if (self->override_calibrated_scale.has_value()) {
            return Result<float>::success(*self->override_calibrated_scale);
        }
        const size_t total = static_cast<size_t>(req.rows * req.cols);
        float amax = 0.0F;
        for (size_t i = 0; i < total; ++i) {
            const float v = decode_src_elem(req.src_bytes, req.src_dtype, i);
            if (!std::isfinite(v)) {
                return Result<float>::failure("non-finite weight during mock calibration");
            }
            amax = std::max(amax, std::fabs(v));
        }
        if (amax == 0.0F) {
            return Result<float>::success(1.0F);
        }
        const float denom = (req.codec == WarpCodec::FP8)
                                ? kWarpFp8MaxVal
                                : (kWarpNvfp4ScaleMaxFloat * kWarpNvfp4MaxVal);
        return Result<float>::success(amax / denom);
    }

    [[nodiscard]] static Result<bool> begin_layer_cb(void* raw_ctx, int32_t layer_idx) {
        auto* self = static_cast<MockCpuQuantBackend*>(raw_ctx);
        ++self->current_active_layers;
        self->max_concurrent_layers =
            std::max(self->max_concurrent_layers, self->current_active_layers);
        self->record_layer_event(true, layer_idx);
        return Result<bool>::success(true);
    }

    static void end_layer_cb(void* raw_ctx, int32_t layer_idx) noexcept {
        auto* self = static_cast<MockCpuQuantBackend*>(raw_ctx);
        --self->current_active_layers;
        self->record_layer_event(false, layer_idx);
    }

    [[nodiscard]] static Result<bool> quantize_cb(void* raw_ctx, const ConvertQuantRequest& req,
                                                  ConvertQuantOutput& out) {
        auto* self = static_cast<MockCpuQuantBackend*>(raw_ctx);
        self->quantized_names.emplace_back(req.tensor_name);
        if (self->fail_quantize_on_layer.has_value() &&
            req.layer_index == *self->fail_quantize_on_layer) {
            return Result<bool>::failure("injected layer quantization failure");
        }

        if (req.codec == WarpCodec::FP8) {
            const float inv_s = 1.0F / req.global_scale;
            const size_t total = static_cast<size_t>(req.rows * req.cols);
            for (size_t i = 0; i < total; ++i) {
                const float v = decode_src_elem(req.src_bytes, req.src_dtype, i) * inv_s;
                const uint8_t sign = std::signbit(v) ? 0x80U : 0x00U;
                const uint8_t mag = (v == 0.0F) ? 0x00U : f32_to_ue4m3_sat(std::fabs(v));
                out.codes_out[i] = static_cast<uint8_t>(sign | mag);
            }
        } else {
            std::ranges::fill(out.scales_out, std::byte{kWarpNvfp4ScaleZero});
            const uint64_t k_groups = req.cols / kWarpNvfp4GroupSize;
            const uint64_t half_k = req.cols / 2ULL;
            for (uint64_t r = 0; r < req.rows; ++r) {
                for (uint64_t kg = 0; kg < k_groups; ++kg) {
                    std::array<float, kWarpNvfp4GroupSize> grp{};
                    float amax = 0.0F;
                    for (uint64_t j = 0; j < kWarpNvfp4GroupSize; ++j) {
                        const float v = decode_src_elem(
                            req.src_bytes, req.src_dtype,
                            static_cast<size_t>((r * req.cols) + (kg * kWarpNvfp4GroupSize) + j));
                        grp[static_cast<size_t>(j)] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    const float raw_block_s =
                        (amax > 0.0F) ? (amax / (kWarpNvfp4MaxVal * req.global_scale)) : 0.0F;
                    const uint8_t s_byte = f32_to_ue4m3_sat(raw_block_s);
                    out.scales_out[warp_nvfp4_scale_index(r, kg, req.cols)] =
                        static_cast<std::byte>(s_byte);
                    const float eff_s = ue4m3_to_f32(s_byte) * req.global_scale;
                    const float inv_s = (eff_s > 0.0F) ? (1.0F / eff_s) : 0.0F;
                    for (uint64_t b = 0; b < 8ULL; ++b) {
                        const uint8_t lo = encode_e2m1_rn(grp[static_cast<size_t>(2U * b)] * inv_s);
                        const uint8_t hi =
                            encode_e2m1_rn(grp[static_cast<size_t>((2U * b) + 1U)] * inv_s);
                        out.codes_out[static_cast<size_t>((r * half_k) + (kg * 8ULL) + b)] =
                            static_cast<uint8_t>(lo | (hi << 4U));
                    }
                }
            }
            if (self->inject_bad_ue4m3_byte.has_value() && !out.scales_out.empty()) {
                out.scales_out[0] = static_cast<std::byte>(*self->inject_bad_ue4m3_byte);
            }
        }

        out.global_scale_out =
            self->inject_global_scale_mismatch ? (req.global_scale * 2.0F) : req.global_scale;
        return Result<bool>::success(true);
    }

    [[nodiscard]] ConvertQuantBackend make_ops() noexcept {
        return ConvertQuantBackend{
            .ctx = this,
            .calibrate_global_scale = &calibrate_cb,
            .begin_layer = &begin_layer_cb,
            .end_layer = &end_layer_cb,
            .quantize_tensor = &quantize_cb,
        };
    }
};

inline SyntheticTensor make_bf16_scalar_tensor(std::string name, float value) {
    const uint16_t bits = f32_to_bf16(value);
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = DType::BF16;
    t.shape = {1U};
    t.raw_bytes.resize(sizeof(uint16_t));
    std::memcpy(t.raw_bytes.data(), &bits, sizeof(bits));
    t.expected_f64 = {bf16_to_f64(bits)};
    return t;
}

inline void append_synthetic_audio_clipped_linear(std::vector<SyntheticTensor>& tensors,
                                                  const std::string& base, uint64_t rows,
                                                  uint64_t cols, uint64_t seed) {
    tensors.push_back(make_bf16_tensor(base + ".linear.weight", {rows, cols}, seed));
    tensors.push_back(make_bf16_scalar_tensor(base + ".input_min", -12.0F));
    tensors.push_back(make_bf16_scalar_tensor(base + ".input_max", 12.0F));
    tensors.push_back(make_bf16_scalar_tensor(base + ".output_min", -8.0F));
    tensors.push_back(make_bf16_scalar_tensor(base + ".output_max", 8.0F));
}

inline std::vector<SyntheticTensor>
build_synthetic_embedding_gemma2_tensors(std::string_view root_prefix = "",
                                         bool include_vision = true, bool include_audio = true) {
    constexpr uint64_t kVocab = 64U;
    constexpr uint64_t kHidden = 128U;
    constexpr uint64_t kPleDim = 128U;
    constexpr uint64_t kInter = 256U;
    constexpr uint64_t kEmbedDim = 768U;
    constexpr uint64_t kTextLayers = 2U;

    const std::string rp(root_prefix);
    std::vector<SyntheticTensor> tensors;

    // Text tower: embed_tokens, PLE, 2 layers (L0 sliding head_dim=64 kv=2, L1 global head_dim=128
    // kv=1 via per_layer_config["01"]), norm, embedding_projection.
    tensors.push_back(
        make_bf16_tensor(rp + "language_model.embed_tokens.weight", {kVocab, kHidden}, 100U));
    tensors.push_back(make_bf16_tensor(rp + "language_model.ple.per_layer_model_projection.weight",
                                       {kTextLayers * kPleDim, kHidden}, 101U));
    tensors.push_back(make_bf16_tensor(rp + "language_model.ple.per_layer_projection_norm.weight",
                                       {kPleDim}, 102U));

    for (uint64_t l = 0U; l < kTextLayers; ++l) {
        const bool is_global = (l == 1U);
        const uint64_t hd = is_global ? 128U : 64U;
        const uint64_t q_dim = 4U * hd;
        const uint64_t kv_dim = (is_global ? 1U : 2U) * hd;
        const std::string p = std::format("{}language_model.layers.{}.", rp, l);
        const uint64_t s = 120U + (l * 40U);

        tensors.push_back(make_bf16_tensor(p + "input_layernorm.weight", {kHidden}, s));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.q_proj.weight", {q_dim, kHidden}, s + 1U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.k_proj.weight", {kv_dim, kHidden}, s + 2U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.v_proj.weight", {kv_dim, kHidden}, s + 3U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {hd}, s + 4U));
        tensors.push_back(make_bf16_tensor(p + "self_attn.k_norm.weight", {hd}, s + 5U));
        tensors.push_back(
            make_bf16_tensor(p + "self_attn.o_proj.weight", {kHidden, q_dim}, s + 6U));
        tensors.push_back(
            make_bf16_tensor(p + "post_attention_layernorm.weight", {kHidden}, s + 7U));
        tensors.push_back(
            make_bf16_tensor(p + "pre_feedforward_layernorm.weight", {kHidden}, s + 8U));
        tensors.push_back(make_bf16_tensor(p + "mlp.gate_proj.weight", {kInter, kHidden}, s + 9U));
        tensors.push_back(make_bf16_tensor(p + "mlp.up_proj.weight", {kInter, kHidden}, s + 10U));
        tensors.push_back(make_bf16_tensor(p + "mlp.down_proj.weight", {kHidden, kInter}, s + 11U));
        tensors.push_back(
            make_bf16_tensor(p + "post_feedforward_layernorm.weight", {kHidden}, s + 12U));
        tensors.push_back(make_bf16_tensor(p + "ple_block.per_layer_input_gate.weight",
                                           {kPleDim, kHidden}, s + 13U));
        tensors.push_back(make_bf16_tensor(p + "ple_block.per_layer_projection.weight",
                                           {kHidden, kPleDim}, s + 14U));
        tensors.push_back(
            make_bf16_tensor(p + "ple_block.post_per_layer_input_norm.weight", {kHidden}, s + 15U));
        tensors.push_back(make_bf16_scalar_tensor(p + "layer_scalar", 1.0F));
    }

    tensors.push_back(make_bf16_tensor(rp + "language_model.norm.weight", {kHidden}, 250U));
    tensors.push_back(make_bf16_tensor(rp + "language_model.embedding_projection.weight",
                                       {kEmbedDim, kHidden}, 251U));

    if (include_vision) {
        constexpr uint64_t kVisLayers = 2U;
        constexpr uint64_t kVisHidden = 64U;
        constexpr uint64_t kVisHeadDim = 16U;
        constexpr uint64_t kVisInter = 128U;
        constexpr uint64_t kVisPatchDim = 4U * 4U * 3U; // patch_size=4
        constexpr uint64_t kVisPosSize = 128U;

        tensors.push_back(make_bf16_tensor(rp + "vision_tower.patch_embedder.input_proj.weight",
                                           {kVisHidden, kVisPatchDim}, 300U));
        tensors.push_back(
            make_bf16_tensor(rp + "vision_tower.patch_embedder.position_embedding_table",
                             {2U, kVisPosSize, kVisHidden}, 301U));
        tensors.push_back(make_bf16_tensor(rp + "embed_vision.embedding_projection.weight",
                                           {kHidden, kVisHidden}, 302U));

        for (uint64_t l = 0U; l < kVisLayers; ++l) {
            const std::string p = std::format("{}vision_tower.encoder.layers.{}.", rp, l);
            const uint64_t s = 320U + (l * 20U);
            tensors.push_back(make_bf16_tensor(p + "input_layernorm.weight", {kVisHidden}, s));
            tensors.push_back(make_bf16_tensor(p + "self_attn.q_proj.linear.weight",
                                               {kVisHidden, kVisHidden}, s + 1U));
            tensors.push_back(make_bf16_tensor(p + "self_attn.k_proj.linear.weight",
                                               {kVisHidden, kVisHidden}, s + 2U));
            tensors.push_back(make_bf16_tensor(p + "self_attn.v_proj.linear.weight",
                                               {kVisHidden, kVisHidden}, s + 3U));
            tensors.push_back(
                make_bf16_tensor(p + "self_attn.q_norm.weight", {kVisHeadDim}, s + 4U));
            tensors.push_back(
                make_bf16_tensor(p + "self_attn.k_norm.weight", {kVisHeadDim}, s + 5U));
            tensors.push_back(make_bf16_tensor(p + "self_attn.o_proj.linear.weight",
                                               {kVisHidden, kVisHidden}, s + 6U));
            tensors.push_back(
                make_bf16_tensor(p + "post_attention_layernorm.weight", {kVisHidden}, s + 7U));
            tensors.push_back(
                make_bf16_tensor(p + "pre_feedforward_layernorm.weight", {kVisHidden}, s + 8U));
            tensors.push_back(make_bf16_tensor(p + "mlp.gate_proj.linear.weight",
                                               {kVisInter, kVisHidden}, s + 9U));
            tensors.push_back(make_bf16_tensor(p + "mlp.up_proj.linear.weight",
                                               {kVisInter, kVisHidden}, s + 10U));
            tensors.push_back(make_bf16_tensor(p + "mlp.down_proj.linear.weight",
                                               {kVisHidden, kVisInter}, s + 11U));
            tensors.push_back(
                make_bf16_tensor(p + "post_feedforward_layernorm.weight", {kVisHidden}, s + 12U));
        }
    }

    if (include_audio) {
        constexpr uint64_t kAudLayers = 2U;
        constexpr uint64_t kAudHidden = 64U;
        constexpr uint64_t kAudHeadDim = 16U;
        constexpr uint64_t kAudInter = 128U;
        constexpr uint64_t kAudOutProj = 96U;
        constexpr uint64_t kAudConvK = 5U;
        constexpr uint64_t kC0 = 8U;
        constexpr uint64_t kC1 = 4U;
        constexpr uint64_t kSscpIn = kC1 * 8U; // feature_size=32 -> 16 -> 8

        const std::string sscp = rp + "audio_tower.subsample_conv_projection.";
        tensors.push_back(make_bf16_tensor(sscp + "layer0.conv.weight", {kC0, 1U, 3U, 3U}, 500U));
        tensors.push_back(make_bf16_tensor(sscp + "layer0.norm.weight", {kC0}, 501U));
        tensors.push_back(make_bf16_tensor(sscp + "layer1.conv.weight", {kC1, kC0, 3U, 3U}, 502U));
        tensors.push_back(make_bf16_tensor(sscp + "layer1.norm.weight", {kC1}, 503U));
        tensors.push_back(
            make_bf16_tensor(sscp + "input_proj_linear.weight", {kAudHidden, kSscpIn}, 504U));
        tensors.push_back(make_bf16_tensor(rp + "audio_tower.output_proj.weight",
                                           {kAudOutProj, kAudHidden}, 505U));
        tensors.push_back(
            make_bf16_tensor(rp + "audio_tower.output_proj.bias", {kAudOutProj}, 506U));
        tensors.push_back(make_bf16_tensor(rp + "embed_audio.embedding_projection.weight",
                                           {kHidden, kAudOutProj}, 507U));

        for (uint64_t l = 0U; l < kAudLayers; ++l) {
            const std::string p = std::format("{}audio_tower.layers.{}.", rp, l);
            const uint64_t s = 520U + (l * 40U);

            auto add_ffn = [&](std::string_view ff, uint64_t base_seed) {
                const std::string fp = p + std::string(ff);
                tensors.push_back(
                    make_bf16_tensor(fp + ".pre_layer_norm.weight", {kAudHidden}, base_seed));
                append_synthetic_audio_clipped_linear(tensors, fp + ".ffw_layer_1", kAudInter,
                                                      kAudHidden, base_seed + 1U);
                append_synthetic_audio_clipped_linear(tensors, fp + ".ffw_layer_2", kAudHidden,
                                                      kAudInter, base_seed + 2U);
                tensors.push_back(
                    make_bf16_tensor(fp + ".post_layer_norm.weight", {kAudHidden}, base_seed + 3U));
            };

            add_ffn("feed_forward1", s);
            tensors.push_back(make_bf16_tensor(p + "norm_pre_attn.weight", {kAudHidden}, s + 5U));
            tensors.push_back(
                make_bf16_tensor(p + "self_attn.per_dim_scale", {kAudHeadDim}, s + 6U));
            append_synthetic_audio_clipped_linear(tensors, p + "self_attn.q_proj", kAudHidden,
                                                  kAudHidden, s + 7U);
            append_synthetic_audio_clipped_linear(tensors, p + "self_attn.k_proj", kAudHidden,
                                                  kAudHidden, s + 8U);
            append_synthetic_audio_clipped_linear(tensors, p + "self_attn.v_proj", kAudHidden,
                                                  kAudHidden, s + 9U);
            tensors.push_back(make_bf16_tensor(p + "self_attn.relative_k_proj.weight",
                                               {kAudHidden, kAudHidden}, s + 10U));
            append_synthetic_audio_clipped_linear(tensors, p + "self_attn.post", kAudHidden,
                                                  kAudHidden, s + 11U);
            tensors.push_back(make_bf16_tensor(p + "norm_post_attn.weight", {kAudHidden}, s + 12U));
            tensors.push_back(
                make_bf16_tensor(p + "lconv1d.pre_layer_norm.weight", {kAudHidden}, s + 13U));
            append_synthetic_audio_clipped_linear(tensors, p + "lconv1d.linear_start",
                                                  kAudHidden * 2U, kAudHidden, s + 14U);
            tensors.push_back(make_bf16_tensor(p + "lconv1d.depthwise_conv1d.weight",
                                               {kAudHidden, 1U, kAudConvK}, s + 15U));
            tensors.push_back(
                make_bf16_tensor(p + "lconv1d.conv_norm.weight", {kAudHidden}, s + 16U));
            append_synthetic_audio_clipped_linear(tensors, p + "lconv1d.linear_end", kAudHidden,
                                                  kAudHidden, s + 17U);
            add_ffn("feed_forward2", s + 20U);
            tensors.push_back(make_bf16_tensor(p + "norm_out.weight", {kAudHidden}, s + 25U));
        }
    }

    return tensors;
}

inline void write_synthetic_embedding_gemma2_checkpoint(const std::filesystem::path& dir,
                                                        std::span<const SyntheticTensor> tensors,
                                                        bool include_vision = true,
                                                        bool include_audio = true) {
    std::filesystem::create_directories(dir / "1_Pooling");

    nlohmann::json config{
        {"model_type", "embedding_gemma2"},
        {"architectures", nlohmann::json::array({"EmbeddingGemma2Model"})},
        {"boi_token_id", 255999},
        {"image_token_id", 258880},
        {"eoi_token_id", 258882},
        {"boa_token_id", 256000},
        {"audio_token_id", 258881},
        {"eoa_token_index", 258883},
        {"vision_soft_tokens_per_image", 32},
        {"text_config",
         {
             {"model_type", "embedding_gemma2_text"},
             {"vocab_size", 64},
             {"hidden_size", 128},
             {"hidden_size_per_layer_input", 128},
             {"intermediate_size", 256},
             {"embedding_dim", 768},
             {"num_hidden_layers", 2},
             {"num_attention_heads", 4},
             {"num_key_value_heads", 2},
             {"head_dim", 64},
             {"max_position_embeddings", 8192},
             {"sliding_window", 512},
             {"layer_types", nlohmann::json::array({"sliding_attention", "full_attention"})},
             {"per_layer_config",
              {
                  {"01", {{"head_dim", 128}, {"num_key_value_heads", 1}}},
              }},
         }},
    };
    if (include_vision) {
        config["vision_config"] = {
            {"num_hidden_layers", 2},
            {"hidden_size", 64},
            {"num_attention_heads", 4},
            {"num_key_value_heads", 4},
            {"head_dim", 16},
            {"intermediate_size", 128},
            {"patch_size", 4},
            {"pooling_kernel_size", 2},
            {"position_embedding_size", 128},
            {"default_output_length", 32},
            {"rms_norm_eps", 1.0e-6},
            {"standardize", false},
            {"use_clipped_linears", false},
            {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 100.0}}},
        };
    }
    if (include_audio) {
        config["audio_config"] = {
            {"num_hidden_layers", 2},
            {"hidden_size", 64},
            {"num_attention_heads", 4},
            {"intermediate_size", 128},
            {"output_proj_dims", 96},
            {"conv_kernel_size", 5},
            {"subsampling_conv_channels", nlohmann::json::array({8, 4})},
            {"attention_chunk_size", 12},
            {"attention_context_left", 13},
            {"attention_context_right", 0},
            {"attention_logit_cap", 50.0},
            {"attention_invalid_logits_value", -1.0e9},
            {"gradient_clipping", 1.0e10},
            {"residual_weight", 0.5},
            {"rms_norm_eps", 1.0e-6},
            {"use_clipped_linears", true},
        };
    }
    write_text_file(dir / "config.json", config.dump(2));

    const nlohmann::json proc_cfg{
        {"audio_ms_per_token", 40},
        {"feature_extractor",
         {
             {"sampling_rate", 16000},
             {"feature_size", 32},
             {"frame_length", 320},
             {"hop_length", 160},
             {"fft_length", 512},
         }},
    };
    write_text_file(dir / "processor_config.json", proc_cfg.dump(2));

    const nlohmann::json st_cfg{
        {"prompts",
         {
             {"query", "task: search result | query: "},
             {"document", "title: none | text: "},
         }},
    };
    write_text_file(dir / "config_sentence_transformers.json", st_cfg.dump(2));
    write_text_file(dir / "1_Pooling" / "config.json",
                    nlohmann::json({{"pooling_mode", "mean"}, {"include_prompt", true}}).dump(2));

    write_text_file(
        dir / "tokenizer.json",
        R"({"version":"1.0","model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"▁hello":3}},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}]})");
    write_text_file(dir / "tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})");
    write_safetensors_file(dir / "model.safetensors", tensors);
}

} // namespace warp
