#pragma once

#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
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

} // namespace warp
