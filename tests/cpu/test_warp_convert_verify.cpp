#include "warpinfer/golden.hpp"
#include "warpinfer/hash.hpp"
#include "warpinfer/safetensors.hpp"
#include "warpinfer/warp_convert.hpp"
#include "warpinfer/warp_format.hpp"
#include "warpinfer/warp_verify.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::filesystem::path& base_dir) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = base_dir /
               ("warpinfer_test_cv_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct SyntheticTensor {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    std::vector<std::byte> raw_bytes;
    std::vector<double> expected_f64;
};

SyntheticTensor make_qat_bf16_tensor(std::string name, uint64_t n, uint64_t k, uint64_t seed,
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

SyntheticTensor make_bf16_tensor(std::string name, std::vector<uint64_t> shape, uint64_t seed) {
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

SyntheticTensor make_f32_tensor(std::string name, std::vector<uint64_t> shape, uint64_t seed) {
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

void write_safetensors_file(const std::filesystem::path& path,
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

void write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::vector<SyntheticTensor> build_synthetic_gemma4_tensors() {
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

void write_synthetic_gemma4_metadata(const std::filesystem::path& dir) {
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
    write_text_file(dir / "tokenizer.json", R"({"version":"1.0","model":{"type":"BPE"}})");
    write_text_file(dir / "tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})");
    write_text_file(dir / "generation_config.json", R"({"bos_token_id":2,"eos_token_id":[1,106]})");
    write_text_file(dir / "chat_template.jinja",
                    "{{ bos_token }}{% for m in messages %}{{ m }}{% endfor %}");
}

void write_synthetic_gemma4_checkpoint(const std::filesystem::path& dir,
                                       std::span<const SyntheticTensor> tensors, bool sharded) {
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

void patch_header_and_resign(const std::filesystem::path& path,
                             const std::function<void(WarpHeaderBlock&)>& mutator) {
    WarpHeaderBlock block{};
    {
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in.is_open());
        in.read(reinterpret_cast<char*>(&block), sizeof(block));
        ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(sizeof(block)));
    }
    mutator(block);
    const auto sha = compute_header_sha256(block);
    ASSERT_TRUE(sha.ok()) << sha.error;
    block.file_header.header_sha256 = *sha.value;
    block.file_header.header_crc32c = compute_header_crc32c(block);

    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&block), sizeof(block));
    ASSERT_TRUE(out.good());
}

void patch_header_crc_only(const std::filesystem::path& path,
                           const std::function<void(WarpHeaderBlock&)>& mutator) {
    WarpHeaderBlock block{};
    {
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in.is_open());
        in.read(reinterpret_cast<char*>(&block), sizeof(block));
        ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(sizeof(block)));
    }
    mutator(block);
    block.file_header.header_crc32c = compute_header_crc32c(block);

    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&block), sizeof(block));
    ASSERT_TRUE(out.good());
}

void rewrite_warp_replacing_section(const std::filesystem::path& src_path,
                                    const std::filesystem::path& dst_path,
                                    std::string_view target_section,
                                    std::span<const std::byte> replacement) {
    auto wf_res = WarpFile::open(src_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    std::optional<std::string> synced_meta_text;
    if (target_section != "meta" && wf.find_section("meta") != nullptr) {
        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        nlohmann::json meta_json = nlohmann::json::parse(*meta_text.value);
        if (meta_json.is_object() && meta_json.contains("footprint") &&
            meta_json["footprint"].is_object()) {
            meta_json["footprint"][std::string(target_section)] =
                static_cast<uint64_t>(replacement.size());
            uint64_t meta_size = 0;
            std::string candidate;
            for (int iter = 0; iter < 8; ++iter) {
                meta_json["footprint"]["meta"] = meta_size;
                candidate = meta_json.dump(2) + "\n";
                if (candidate.size() == meta_size) {
                    break;
                }
                meta_size = candidate.size();
            }
            ASSERT_EQ(candidate.size(), meta_size);
            synced_meta_text = std::move(candidate);
        }
    }

    auto writer_res = WarpWriter::create(dst_path, static_cast<WarpArchId>(wf.header().arch_id));
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    for (const SectionEntry& sec : wf.sections()) {
        const std::string_view name = section_entry_name(sec);
        if (name == target_section) {
            auto w = writer.write_section(name, sec.alignment, replacement);
            ASSERT_TRUE(w.ok()) << w.error;
        } else if (name == "meta" && synced_meta_text.has_value()) {
            auto w = writer.write_section(name, sec.alignment,
                                          std::as_bytes(std::span<const char>(*synced_meta_text)));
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

TEST(WarpVerifyNegativeTest, RejectsHeaderPayloadPaddingOrderGgufTruncationAndBadIndex) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions base_opts;
    base_opts.input_dir = ckpt_dir;
    base_opts.output_path = base_warp;
    base_opts.num_threads = 1U;
    const auto conv = convert_hf_to_warp(base_opts);
    ASSERT_TRUE(conv.ok()) << conv.error;
    ASSERT_TRUE(verify_warp_file(base_warp).valid);

    auto wf_base = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_base.ok()) << wf_base.error;
    const SectionEntry* meta_sec = wf_base.value->find_section("meta");
    const SectionEntry* idx_sec = wf_base.value->find_section("tensors.index");
    const SectionEntry* emb_sec = wf_base.value->find_section("embeddings");
    const SectionEntry* dense_sec = wf_base.value->find_section("dense");
    ASSERT_NE(meta_sec, nullptr);
    ASSERT_NE(idx_sec, nullptr);
    ASSERT_NE(emb_sec, nullptr);
    ASSERT_NE(dense_sec, nullptr);

    // 1. 1-bit flip in header -> rejected by both WarpFile::open and verify_warp_file.
    {
        const auto p = tmp.path / "flip_header.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(16);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(16);
        f.write(&b, 1);
        f.close();
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 2. 1-bit flip in dense payload -> passes WarpFile::open, rejected by full warp-verify.
    {
        const auto p = tmp.path / "flip_payload.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(static_cast<std::streamoff>(dense_sec->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(dense_sec->offset));
        f.write(&b, 1);
        f.close();
        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        EXPECT_FALSE(full.errors.empty());
    }

    // 3. Non-zero FileHeader::reserved byte (with recomputed CRC32C/SHA256) -> rejected.
    {
        const auto p = tmp.path / "nonzero_reserved.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.file_header.reserved[0] = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 4. Non-zero unused SectionEntry slot byte (with recomputed CRC32C/SHA256) -> rejected.
    {
        const auto p = tmp.path / "nonzero_unused_slot.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) {
            blk.sections[blk.file_header.section_count].reserved[0] = 0xAAU;
        });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 5. Non-zero section tail padding byte -> rejected by full verify_warp_file.
    {
        ASSERT_GT(meta_sec->stored_size, meta_sec->size);
        const auto p = tmp.path / "nonzero_tail_pad.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(meta_sec->offset + meta_sec->size));
        const char nonzero = 0x5A;
        f.write(&nonzero, 1);
        f.close();
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 6. Non-zero inter-section gap byte (between tensors.index and embeddings) -> rejected.
    {
        const uint64_t gap_start = idx_sec->offset + idx_sec->stored_size;
        ASSERT_GT(emb_sec->offset, gap_start);
        const auto p = tmp.path / "nonzero_gap.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(gap_start + 16U));
        const char nonzero = 0x01;
        f.write(&nonzero, 1);
        f.close();
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 7. Out-of-order ALIGN_2M before ALIGN_4K -> rejected.
    {
        const auto p = tmp.path / "out_of_order_align.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(
            p, [](WarpHeaderBlock& blk) { std::swap(blk.sections[2], blk.sections[3]); });
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 8. Forbidden 'gguf' and 'my_GGUF_sec' section names -> rejected.
    for (const std::string_view bad_name : {"gguf", "my_GGUF_sec"}) {
        const auto p = tmp.path / ("forbidden_" + std::string(bad_name) + ".warp");
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [&](WarpHeaderBlock& blk) {
            blk.sections[0].name.fill('\0');
            std::memcpy(blk.sections[0].name.data(), bad_name.data(), bad_name.size());
        });
        EXPECT_FALSE(verify_warp_file(p).valid) << bad_name;
    }

    // 9. Truncated file (file_size mismatch) -> rejected.
    {
        const auto p = tmp.path / "truncated.warp";
        std::filesystem::copy_file(base_warp, p);
        std::filesystem::resize_file(p, wf_base.value->file_size() - kWarpAlign4K);
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 10. Corrupted tensors.index cases (with valid header & SHA-256 so index checks are isolated).
    auto base_idx_text = wf_base.value->read_section_text("tensors.index");
    ASSERT_TRUE(base_idx_text.ok()) << base_idx_text.error;
    const nlohmann::json base_idx_json = nlohmann::json::parse(*base_idx_text.value);

    auto run_bad_index_case = [&](std::string_view tag, std::string_view expected_substr,
                                  const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_idx_json;
        mutate(mutated);
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / ("bad_idx_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid) << "expected failure for bad tensors.index case: " << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << "tag=" << tag << " actual=" << rep.errors[0];
    };

    // 10a. Misaligned data_offset (not multiple of 256 B).
    run_bad_index_case("misaligned_offset", "not 256-byte aligned", [](nlohmann::json& doc) {
        doc["tensors"][2]["data_offset"] = doc["tensors"][2]["data_offset"].get<uint64_t>() + 64U;
    });

    // 10b. Overlapping bounds.
    run_bad_index_case("overlap", "overlaps or is out of monotonic order",
                       [](nlohmann::json& doc) { doc["tensors"][2]["data_offset"] = 0U; });

    // 10c. Bad fused_slices row sum.
    run_bad_index_case("bad_fused_sum", "fused_slices row sum",
                       [](nlohmann::json& doc) { doc["tensors"][2]["fused_slices"][0][1] = 64U; });

    // 10d. Bad scale_layout.
    run_bad_index_case(
        "bad_scale_layout", "scale_layout must be 'tile_n64_k32'",
        [](nlohmann::json& doc) { doc["tensors"][2]["scale_layout"] = "row_major"; });

    // 10e. Bad N % 64 != 0.
    run_bad_index_case("bad_n_mod64", "requires N % 64 == 0 and K % 32 == 0",
                       [](nlohmann::json& doc) { doc["tensors"][5]["shape"][0] = 96U; });

    // 10f. Bad K % 32 != 0.
    run_bad_index_case("bad_k_mod32", "requires N % 64 == 0 and K % 32 == 0",
                       [](nlohmann::json& doc) { doc["tensors"][5]["shape"][1] = 48U; });

    // 10g. Misaligned scales_offset (not multiple of 256 B).
    run_bad_index_case("misaligned_scales_offset", "scales offset", [](nlohmann::json& doc) {
        doc["tensors"][2]["scales_offset"] =
            doc["tensors"][2]["scales_offset"].get<uint64_t>() + 64U;
    });

    // 10h. scales_size mismatch.
    run_bad_index_case("scales_size_mismatch", "scales_size mismatch", [](nlohmann::json& doc) {
        doc["tensors"][2]["scales_size"] = doc["tensors"][2]["scales_size"].get<uint64_t>() + 256U;
    });

    // 10i. scales_dtype != "F16" (legacy "BF16" must be rejected).
    run_bad_index_case("bad_scales_dtype", "scales_dtype must be 'F16'",
                       [](nlohmann::json& doc) { doc["tensors"][2]["scales_dtype"] = "BF16"; });

    // 10j. group_size != 32.
    run_bad_index_case("bad_group_size", "group_size must be 32",
                       [](nlohmann::json& doc) { doc["tensors"][2]["group_size"] = 64U; });

    // 10k. schema_version != 1.
    run_bad_index_case("bad_schema_version", "schema_version must be 1",
                       [](nlohmann::json& doc) { doc["schema_version"] = 2U; });

    // 10l. data_offset + data_size > section.size.
    run_bad_index_case("data_exceeds_section", "exceeds section bounds",
                       [](nlohmann::json& doc) { doc["tensors"][0]["data_offset"] = 256U; });

    // 10m. Missing codes_layout on INT4_SYM_G32 tensor -> rejected.
    run_bad_index_case("missing_codes_layout", "codes_layout",
                       [](nlohmann::json& doc) { doc["tensors"][2].erase("codes_layout"); });

    // 10n. Unknown codes_layout on INT4_SYM_G32 tensor -> rejected.
    run_bad_index_case("unknown_codes_layout", "codes_layout must be 'row_k_lo_hi'",
                       [](nlohmann::json& doc) { doc["tensors"][2]["codes_layout"] = "marlin"; });

    // 10o. Removed arch_id == 5 in header -> rejected by both WarpFile::open and verify_warp_file.
    {
        const auto p = tmp.path / "bad_arch_id_5.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.file_header.arch_id = 5U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 11. Corrupted meta section cases (arch, model_id, footprint consistency).
    auto base_meta_text = wf_base.value->read_section_text("meta");
    ASSERT_TRUE(base_meta_text.ok()) << base_meta_text.error;
    const nlohmann::json base_meta_json = nlohmann::json::parse(*base_meta_text.value);

    auto run_bad_meta_case = [&](std::string_view tag, std::string_view expected_substr,
                                 const std::function<void(nlohmann::json&)>& mutate,
                                 bool converge_meta_footprint) {
        nlohmann::json mutated = base_meta_json;
        mutate(mutated);
        std::string text;
        if (converge_meta_footprint && mutated.contains("footprint") &&
            mutated["footprint"].is_object() && mutated["footprint"].contains("meta")) {
            uint64_t meta_size = 0;
            for (int iter = 0; iter < 8; ++iter) {
                mutated["footprint"]["meta"] = meta_size;
                text = mutated.dump(2) + "\n";
                if (text.size() == meta_size) {
                    break;
                }
                meta_size = text.size();
            }
            ASSERT_EQ(text.size(), meta_size) << tag;
        } else {
            text = mutated.dump(2) + "\n";
        }
        const auto p = tmp.path / ("bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick_rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick_rep.valid) << tag;
        ASSERT_FALSE(quick_rep.errors.empty()) << tag;
        EXPECT_NE(quick_rep.errors[0].find(expected_substr), std::string::npos)
            << "tag=" << tag << " actual=" << quick_rep.errors[0];
    };

    run_bad_meta_case(
        "arch_mismatch", "meta section arch does not match",
        [](nlohmann::json& doc) { doc["arch"] = "gemma4"; }, true);
    run_bad_meta_case(
        "empty_model_id", "meta section model_id",
        [](nlohmann::json& doc) { doc["model_id"] = ""; }, true);
    run_bad_meta_case(
        "tampered_footprint", "footprint size mismatch",
        [](nlohmann::json& doc) {
            doc["footprint"]["dense"] = doc["footprint"]["dense"].get<uint64_t>() + 1ULL;
        },
        true);
    run_bad_meta_case(
        "missing_footprint_section", "footprint",
        [](nlohmann::json& doc) { doc["footprint"].erase("dense"); }, false);
    run_bad_meta_case(
        "extra_footprint_section", "footprint entry count",
        [](nlohmann::json& doc) { doc["footprint"]["bogus"] = 123ULL; }, true);
}

TEST(WarpVerifyNegativeTest, RejectsMerkleRootMismatchAndHeaderReservedFlags) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 1U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    // 1. Corrupted header_sha256 Merkle root with valid recomputed header_crc32c:
    //    WarpFile::open() accepts (CRC32C-only fast path), while quick and full verify reject.
    {
        const auto p = tmp.path / "bad_merkle_valid_crc.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_crc_only(
            p, [](WarpHeaderBlock& blk) { blk.file_header.header_sha256[0] ^= 0xFFU; });

        EXPECT_TRUE(WarpFile::open(p).ok());

        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("Merkle"), std::string::npos) << quick.errors[0];

        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("Merkle"), std::string::npos) << full.errors[0];
    }

    // 2. Non-zero SectionEntry::reserved (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_sec_reserved.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].reserved[0] = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 3. Non-zero SectionEntry::flags (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_sec_flags.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].flags = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 4. Non-zero FileHeader::format_flags (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_format_flags.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p,
                                [](WarpHeaderBlock& blk) { blk.file_header.format_flags = 1ULL; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 5. Non-zero byte after NUL in SectionEntry::name (with recomputed SHA-256 + CRC32C).
    {
        const auto p = tmp.path / "nonzero_name_after_nul.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].name[47] = 'X'; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }
}

TEST(WarpVerifyNegativeTest, RejectsNonZeroTrailingPaddingAndAlign2MGap) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 1U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    auto wf_base = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_base.ok()) << wf_base.error;

    // 1. Non-zero trailing file padding after the last section -> rejected by full verify.
    {
        const auto p = tmp.path / "nonzero_trailing_pad.warp";
        std::filesystem::copy_file(base_warp, p);
        {
            std::ofstream app(p, std::ios::binary | std::ios::app);
            ASSERT_TRUE(app.is_open());
            std::vector<char> trail(kWarpAlign4K, '\0');
            trail[128] = 0x42;
            app.write(trail.data(), static_cast<std::streamsize>(trail.size()));
            ASSERT_TRUE(app.good());
        }
        const uint64_t new_size = wf_base.value->file_size() + kWarpAlign4K;
        patch_header_and_resign(
            p, [&](WarpHeaderBlock& blk) { blk.file_header.file_size = new_size; });

        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("trailing file padding"), std::string::npos)
            << full.errors[0];
    }

    // 2. Non-zero header-to-first-section gap when first section is ALIGN_2M -> rejected.
    {
        const auto p = tmp.path / "nonzero_align2m_gap.warp";
        {
            auto writer_res = WarpWriter::create(p, WarpArchId::GEMMA4_UNIFIED);
            ASSERT_TRUE(writer_res.ok()) << writer_res.error;
            std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x3C});
            auto sec_res = writer_res.value->write_section("dense", kWarpAlign2M, payload);
            ASSERT_TRUE(sec_res.ok()) << sec_res.error;
            ASSERT_EQ(sec_res.value->offset, kWarpAlign2M);
            ASSERT_TRUE(writer_res.value->finalize().ok());
        }
        ASSERT_TRUE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);

        {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(f.is_open());
            f.seekp(static_cast<std::streamoff>(kWarpHeaderSize + 32U));
            const char nonzero = 0x7F;
            f.write(&nonzero, 1);
            ASSERT_TRUE(f.good());
        }

        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("header-to-first-section gap"), std::string::npos)
            << full.errors[0];
    }
}

TEST(WarpVerifyOverlappedTest, Verifies64MiBSparseSectionAndDetectsBitFlip) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto p = tmp.path / "overlapped_64m.warp";

    constexpr uint64_t kSectionSize = 64ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kSectionOffset = kWarpAlign2M;
    constexpr uint64_t kTotalSize = kSectionOffset + kSectionSize;

    // Compute SHA-256 of 64 MiB of zeros in 1 MiB chunks without allocating 64 MiB.
    auto hasher_res = Sha256Hasher::create();
    ASSERT_TRUE(hasher_res.ok()) << hasher_res.error;
    const std::vector<std::byte> zero_1m(1ULL * 1024ULL * 1024ULL, std::byte{0});
    for (size_t i = 0; i < 64U; ++i) {
        ASSERT_TRUE(hasher_res.value->update(zero_1m).ok());
    }
    const auto zero_digest = hasher_res.value->finalize();
    ASSERT_TRUE(zero_digest.ok()) << zero_digest.error;

    WarpHeaderBlock blk{};
    blk.file_header.magic = kWarpMagic;
    blk.file_header.version = kWarpVersion;
    blk.file_header.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    blk.file_header.section_count = 1U;
    blk.file_header.file_size = kTotalSize;
    std::memcpy(blk.sections[0].name.data(), "dense", 5U);
    blk.sections[0].offset = kSectionOffset;
    blk.sections[0].size = kSectionSize;
    blk.sections[0].stored_size = kSectionSize;
    blk.sections[0].alignment = kWarpAlign2M;
    blk.sections[0].sha256 = *zero_digest.value;

    const auto hdr_sha = compute_header_sha256(blk);
    ASSERT_TRUE(hdr_sha.ok()) << hdr_sha.error;
    blk.file_header.header_sha256 = *hdr_sha.value;
    blk.file_header.header_crc32c = compute_header_crc32c(blk);

    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(&blk), sizeof(blk));
        ASSERT_TRUE(out.good());
    }
    std::filesystem::resize_file(p, kTotalSize);

    const VerifyReport ok_rep =
        verify_warp_file(p, VerifyOptions{.quick = false, .num_threads = 2U});
    EXPECT_TRUE(ok_rep.valid) << (ok_rep.errors.empty() ? "" : ok_rep.errors[0]);
    ASSERT_EQ(ok_rep.sections.size(), 1U);
    EXPECT_TRUE(ok_rep.sections[0].sha256_verified);

    // Flip 1 bit in the middle of the 64 MiB section -> overlapped verifier catches SHA-256 mismatch.
    {
        std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(f.is_open());
        f.seekp(static_cast<std::streamoff>(kSectionOffset + (32ULL * 1024ULL * 1024ULL)));
        const char flipped = 0x01;
        f.write(&flipped, 1);
        ASSERT_TRUE(f.good());
    }
    const VerifyReport bad_rep =
        verify_warp_file(p, VerifyOptions{.quick = false, .num_threads = 2U});
    EXPECT_FALSE(bad_rep.valid);
    ASSERT_FALSE(bad_rep.errors.empty());
    EXPECT_NE(bad_rep.errors[0].find("SHA-256 mismatch"), std::string::npos) << bad_rep.errors[0];
    ASSERT_EQ(bad_rep.sections.size(), 1U);
    EXPECT_FALSE(bad_rep.sections[0].sha256_verified);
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

    // Unsupported model_type (e.g. llama or unimplemented gemma4 MoE).
    for (const std::string_view bad_type : {"llama", "gemma4"}) {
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
                ASSERT_GE(t.raw_bytes.size(), 2U * sizeof(uint16_t));
                const uint16_t neg_huge = f32_to_bf16(-1e6F);
                const uint16_t pos_huge = f32_to_bf16(1e6F);
                std::memcpy(t.raw_bytes.data(), &neg_huge, sizeof(neg_huge));
                std::memcpy(t.raw_bytes.data() + sizeof(uint16_t), &pos_huge, sizeof(pos_huge));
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
    const char* golden_env = std::getenv("WARPINFER_GOLDEN_DIR");
    const char* warp_env = std::getenv("WARPINFER_REAL_WARP_PATH");
    if (golden_env == nullptr || golden_env[0] == '\0' || warp_env == nullptr ||
        warp_env[0] == '\0') {
        GTEST_SKIP() << "Set WARPINFER_GOLDEN_DIR and WARPINFER_REAL_WARP_PATH to run real-model "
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
    ASSERT_FALSE(ec) << "Invalid WARPINFER_REAL_WARP_PATH: " << ec.message();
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

#if defined(WARPINFER_CONVERT_BIN) && defined(WARPINFER_VERIFY_BIN)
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

    EXPECT_EQ(run_process({WARPINFER_CONVERT_BIN, "--help"}), 0);
    EXPECT_NE(run_process({WARPINFER_CONVERT_BIN, "--bogus"}), 0);
    EXPECT_NE(run_process({WARPINFER_CONVERT_BIN, "--input", (tmp.path / "missing").string(),
                           "--output", out_warp.string()}),
              0);
    EXPECT_EQ(run_process({WARPINFER_CONVERT_BIN, "--input", ckpt_dir.string(), "--output",
                           out_warp.string(), "--threads", "2"}),
              0);

    EXPECT_EQ(run_process({WARPINFER_VERIFY_BIN, "--help"}), 0);
    EXPECT_NE(run_process({WARPINFER_VERIFY_BIN, "--bogus"}), 0);
    EXPECT_EQ(run_process({WARPINFER_VERIFY_BIN, out_warp.string(), "--quick"}), 0);
    EXPECT_EQ(run_process({WARPINFER_VERIFY_BIN, out_warp.string(), "--json"}), 0);
    EXPECT_EQ(run_process({WARPINFER_VERIFY_BIN, out_warp.string()}), 0);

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
    EXPECT_NE(run_process({WARPINFER_VERIFY_BIN, out_warp.string()}), 0);
}
#endif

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

TEST(WarpVerifyNegativeTest, MetaNonObjectFootprintAndSingleThreadVerifyPaths) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "ckpt_verify_paths";
    write_synthetic_gemma4_checkpoint(ckpt_dir, build_synthetic_gemma4_tensors(), false);

    const auto ok_warp = tmp.path / "ok.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = ok_warp;
    opts.num_threads = 2U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    // Single-threaded full verify on valid .warp file.
    const VerifyReport single_ok =
        verify_warp_file(ok_warp, VerifyOptions{.quick = false, .num_threads = 1U});
    ASSERT_TRUE(single_ok.valid) << verify_report_to_text(single_ok);
    for (const auto& sec : single_ok.sections) {
        EXPECT_TRUE(sec.sha256_verified);
    }

    // Corrupt a byte inside the dense payload -> single-thread verify catches SHA-256 mismatch.
    const auto bad_payload_warp = tmp.path / "bad_payload.warp";
    std::filesystem::copy_file(ok_warp, bad_payload_warp);
    {
        auto wf = WarpFile::open(bad_payload_warp);
        ASSERT_TRUE(wf.ok());
        const SectionEntry* dense = wf.value->find_section("dense");
        ASSERT_NE(dense, nullptr);
        std::fstream f(bad_payload_warp, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(dense->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x55;
        f.seekp(static_cast<std::streamoff>(dense->offset));
        f.write(&b, 1);
    }
    const VerifyReport single_bad =
        verify_warp_file(bad_payload_warp, VerifyOptions{.quick = false, .num_threads = 1U});
    EXPECT_FALSE(single_bad.valid);

    // Meta section with non-object footprint JSON.
    const auto bad_fp_warp = tmp.path / "bad_footprint.warp";
    {
        auto w = WarpWriter::create(bad_fp_warp, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::string bad_meta =
            R"({"schema_version":1,"model_id":"test","arch":"gemma4_unified","footprint":42})";
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(bad_meta)))
                        .ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }
    const VerifyReport bad_fp_rep = verify_warp_file(bad_fp_warp, VerifyOptions{.quick = true});
    EXPECT_FALSE(bad_fp_rep.valid);
    bool saw_fp_err = false;
    for (const std::string& e : bad_fp_rep.errors) {
        if (e.find("footprint must be a JSON object") != std::string::npos) {
            saw_fp_err = true;
        }
    }
    EXPECT_TRUE(saw_fp_err) << verify_report_to_text(bad_fp_rep);
}

} // namespace
} // namespace warpinfer
