#include "golden.hpp"
#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_convert_gpu.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_verify.hpp"

#include <gtest/gtest.h>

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
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace warp {
namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               std::format("warp_test_convert_gpu_{}_{}", ::getpid(), id);
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct RawTensor {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    std::vector<std::byte> bytes;
};

void write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << path;
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    ASSERT_TRUE(out.good());
}

void write_safetensors_raw(const std::filesystem::path& path, std::span<const RawTensor> tensors) {
    std::filesystem::create_directories(path.parent_path());
    std::string header = "{";
    std::vector<std::byte> payload;
    uint64_t offset = 0ULL;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const RawTensor& t = tensors[i];
        if (i > 0U) {
            header += ",";
        }
        std::string shape_str = "[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0U) {
                shape_str += ",";
            }
            shape_str += std::to_string(t.shape[d]);
        }
        shape_str += "]";
        const uint64_t end = offset + t.bytes.size();
        header += std::format("\"{}\":{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
                              t.name, dtype_name(t.dtype), shape_str, offset, end);
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        offset = end;
    }
    header += "}";

    const uint64_t hdr_len = header.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << path;
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
    ASSERT_TRUE(out.good());
}

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

float rand_uniform(uint32_t& rng) noexcept {
    return (static_cast<float>(xorshift32(rng) & 0xFFFFFFU) / 8388608.0F) - 1.0F;
}

std::vector<std::byte> pack_bf16(std::span<const float> vals) {
    std::vector<uint16_t> bf16(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        bf16[i] = f32_to_bf16(vals[i]);
    }
    std::vector<std::byte> out(bf16.size() * sizeof(uint16_t));
    std::memcpy(out.data(), bf16.data(), out.size());
    return out;
}

std::vector<std::byte> pack_f16(std::span<const float> vals) {
    std::vector<uint16_t> f16(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        f16[i] = f32_to_f16(vals[i]);
    }
    std::vector<std::byte> out(f16.size() * sizeof(uint16_t));
    std::memcpy(out.data(), f16.data(), out.size());
    return out;
}

std::vector<std::byte> pack_f32(std::span<const float> vals) {
    std::vector<std::byte> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<double> decode_bf16_f64(std::span<const std::byte> raw) {
    const size_t n = raw.size() / sizeof(uint16_t);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t bits = 0U;
        std::memcpy(&bits, raw.data() + (i * sizeof(uint16_t)), sizeof(bits));
        out[i] = bf16_to_f64(bits);
    }
    return out;
}

double decode_e4m3_f64(uint8_t code) noexcept {
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

uint8_t encode_e4m3_rn_satfinite_f64(double v) noexcept {
    static const std::array<double, 127U> kMag = []() {
        std::array<double, 127U> t{};
        for (uint8_t c = 0U; c < 127U; ++c) {
            t[c] = decode_e4m3_f64(c);
        }
        return t;
    }();
    const uint8_t sign = std::signbit(v) ? 0x80U : 0x00U;
    const double a = std::fabs(v);
    if (a >= 448.0) {
        return static_cast<uint8_t>(sign | 0x7EU);
    }
    const size_t hi =
        static_cast<size_t>(std::upper_bound(kMag.begin(), kMag.end(), a) - kMag.begin());
    const size_t lo = (hi > 0U) ? (hi - 1U) : 0U;
    const double d_lo = a - kMag[lo];
    const double d_hi = kMag[hi] - a;
    const size_t best = (d_hi < d_lo) ? hi : ((d_hi == d_lo && (lo & 1U) != 0U) ? hi : lo);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

uint8_t encode_e2m1_rn_f64(double v) noexcept {
    constexpr std::array<double, 8U> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint8_t sign = std::signbit(v) ? 0x08U : 0x00U;
    const double a = std::fabs(v);
    if (a >= 6.0) {
        return static_cast<uint8_t>(sign | 0x07U);
    }
    const size_t hi =
        static_cast<size_t>(std::upper_bound(kMag.begin(), kMag.end(), a) - kMag.begin());
    const size_t lo = (hi > 0U) ? (hi - 1U) : 0U;
    const double d_lo = a - kMag[lo];
    const double d_hi = kMag[hi] - a;
    const size_t best = (d_hi < d_lo) ? hi : ((d_hi == d_lo && (lo & 1U) != 0U) ? hi : lo);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

std::vector<double> dequantize_fp8_f64(std::span<const uint8_t> codes, float global_scale) {
    std::vector<double> out(codes.size());
    const double gs = static_cast<double>(global_scale);
    for (size_t i = 0; i < codes.size(); ++i) {
        out[i] = decode_e4m3_f64(codes[i]) * gs;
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

// Computes activation-output quadratic error sum_r (w_r - wq_r) H (w_r - wq_r)^T in FP64.
double hessian_weighted_error(std::span<const double> w_ref, std::span<const double> w_got,
                              std::span<const float> h_mat, uint64_t rows, uint64_t cols) {
    double total = 0.0;
    std::vector<double> diff(static_cast<size_t>(cols));
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            diff[static_cast<size_t>(c)] = w_ref[static_cast<size_t>((r * cols) + c)] -
                                           w_got[static_cast<size_t>((r * cols) + c)];
        }
        for (uint64_t i = 0; i < cols; ++i) {
            double h_dot = 0.0;
            for (uint64_t j = 0; j < cols; ++j) {
                h_dot += static_cast<double>(h_mat[static_cast<size_t>((i * cols) + j)]) *
                         diff[static_cast<size_t>(j)];
            }
            total += diff[static_cast<size_t>(i)] * h_dot;
        }
    }
    return total;
}

double act_weighted_error(std::span<const double> w_ref, std::span<const double> w_got,
                          std::span<const float> act_absmean, uint64_t rows, uint64_t cols) {
    double total = 0.0;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            const double d = (w_ref[static_cast<size_t>((r * cols) + c)] -
                              w_got[static_cast<size_t>((r * cols) + c)]) *
                             static_cast<double>(act_absmean[static_cast<size_t>(c)]);
            total += d * d;
        }
    }
    return total;
}

struct SyntheticCalibrationData {
    std::vector<float> h_f32;
    std::vector<float> act_absmean;
    std::vector<float> act_absmax;
    int32_t num_tokens = 0;
};

SyntheticCalibrationData make_correlated_calibration(uint64_t dim, uint64_t num_tokens,
                                                     uint32_t& rng) {
    std::vector<double> x(static_cast<size_t>(num_tokens * dim));
    std::vector<double> col_scale(static_cast<size_t>(dim));
    for (uint64_t c = 0; c < dim; ++c) {
        // Strong channel salience skew + correlated blocks so GPTQ & AWQ-lite show clear gains.
        col_scale[static_cast<size_t>(c)] =
            ((c % 16ULL) == 0ULL) ? 6.0 : (0.5 + 0.02 * (c % 16ULL));
    }

    for (uint64_t t = 0; t < num_tokens; ++t) {
        double common = static_cast<double>(rand_uniform(rng));
        for (uint64_t c = 0; c < dim; ++c) {
            if ((c % 8ULL) == 0ULL) {
                common = static_cast<double>(rand_uniform(rng));
            }
            const double noise = static_cast<double>(rand_uniform(rng));
            x[static_cast<size_t>((t * dim) + c)] =
                col_scale[static_cast<size_t>(c)] * (0.75 * common + 0.25 * noise);
        }
    }

    SyntheticCalibrationData out;
    out.h_f32.assign(static_cast<size_t>(dim * dim), 0.0F);
    out.act_absmean.assign(static_cast<size_t>(dim), 0.0F);
    out.act_absmax.assign(static_cast<size_t>(dim), 0.0F);
    out.num_tokens = static_cast<int32_t>(num_tokens);

    for (uint64_t c = 0; c < dim; ++c) {
        double abs_sum = 0.0;
        double abs_max = 0.0;
        for (uint64_t t = 0; t < num_tokens; ++t) {
            const double a = std::fabs(x[static_cast<size_t>((t * dim) + c)]);
            abs_sum += a;
            abs_max = std::max(abs_max, a);
        }
        out.act_absmean[static_cast<size_t>(c)] = static_cast<float>(abs_sum / num_tokens);
        out.act_absmax[static_cast<size_t>(c)] = static_cast<float>(abs_max);
    }

    for (uint64_t i = 0; i < dim; ++i) {
        for (uint64_t j = i; j < dim; ++j) {
            double acc = 0.0;
            for (uint64_t t = 0; t < num_tokens; ++t) {
                acc +=
                    x[static_cast<size_t>((t * dim) + i)] * x[static_cast<size_t>((t * dim) + j)];
            }
            const auto v = static_cast<float>(2.0 * acc);
            out.h_f32[static_cast<size_t>((i * dim) + j)] = v;
            out.h_f32[static_cast<size_t>((j * dim) + i)] = v;
        }
    }
    return out;
}

void write_calibration_shard(
    const std::filesystem::path& calib_dir, int32_t layer_idx,
    const std::vector<std::pair<std::string, SyntheticCalibrationData>>& slots) {
    std::vector<RawTensor> tensors;
    for (const auto& [slot_name, data] : slots) {
        const uint64_t dim = data.act_absmean.size();
        const std::string pfx = std::format("layers.{}.{}.", layer_idx, slot_name);
        tensors.push_back(RawTensor{
            .name = pfx + "H",
            .dtype = DType::F32,
            .shape = {dim, dim},
            .bytes = pack_f32(data.h_f32),
        });
        tensors.push_back(RawTensor{
            .name = pfx + "act_absmean",
            .dtype = DType::F32,
            .shape = {dim},
            .bytes = pack_f32(data.act_absmean),
        });
        tensors.push_back(RawTensor{
            .name = pfx + "act_absmax",
            .dtype = DType::F32,
            .shape = {dim},
            .bytes = pack_f32(data.act_absmax),
        });
        std::vector<std::byte> nt_bytes(sizeof(int32_t));
        std::memcpy(nt_bytes.data(), &data.num_tokens, sizeof(int32_t));
        tensors.push_back(RawTensor{
            .name = pfx + "num_tokens",
            .dtype = DType::I32,
            .shape = {1ULL},
            .bytes = std::move(nt_bytes),
        });
    }
    write_safetensors_raw(calib_dir / std::format("layer_{:02d}.safetensors", layer_idx), tensors);
}

RawTensor make_bf16_raw_tensor(std::string name, std::vector<uint64_t> shape, uint32_t& rng,
                               float scale = 1.0F) {
    uint64_t count = 1ULL;
    for (uint64_t d : shape) {
        count *= d;
    }
    std::vector<float> vals(static_cast<size_t>(count));
    for (float& v : vals) {
        v = rand_uniform(rng) * scale;
    }
    return RawTensor{
        .name = std::move(name),
        .dtype = DType::BF16,
        .shape = std::move(shape),
        .bytes = pack_bf16(vals),
    };
}

RawTensor make_f32_raw_tensor(std::string name, std::vector<uint64_t> shape, uint32_t& rng) {
    uint64_t count = 1ULL;
    for (uint64_t d : shape) {
        count *= d;
    }
    std::vector<float> vals(static_cast<size_t>(count));
    for (float& v : vals) {
        v = 0.5F + 0.5F * rand_uniform(rng);
    }
    return RawTensor{
        .name = std::move(name),
        .dtype = DType::F32,
        .shape = std::move(shape),
        .bytes = pack_f32(vals),
    };
}

void write_synthetic_hybrid_checkpoint(const std::filesystem::path& dir, uint32_t& rng) {
    constexpr uint64_t kVocab = 64ULL;
    constexpr uint64_t kHidden = 128ULL;
    constexpr uint64_t kInter = 128ULL;
    constexpr uint64_t kHeadDim = 64ULL;
    constexpr uint64_t kLinValHeads = 32ULL;

    write_text_file(dir / "config.json",
                    R"({
  "model_type": "qwen3_5",
  "text_config": {
    "model_type": "qwen3_5_text",
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "full_attention_interval": 2,
    "head_dim": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "vocab_size": 64
  }
})");
    write_text_file(
        dir / "tokenizer.json",
        R"({"version":"1.0","model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"hello":2}},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true}]})");
    write_text_file(dir / "tokenizer_config.json", R"({"eos_token":"<eos>"})");
    write_text_file(dir / "generation_config.json", R"({"eos_token_id":1})");

    const std::string pfx = "language_model.";
    std::vector<RawTensor> tensors;
    tensors.push_back(make_bf16_raw_tensor(pfx + "embed_tokens.weight", {kVocab, kHidden}, rng));

    // Layer 0: linear_attention
    const std::string l0 = pfx + "layers.0.";
    tensors.push_back(make_f32_raw_tensor(l0 + "input_layernorm.weight", {kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.in_proj_qkv.weight", {256ULL, kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.in_proj_z.weight", {128ULL, kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.in_proj_a.weight", {kLinValHeads, kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.in_proj_b.weight", {kLinValHeads, kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.conv1d.weight", {256ULL, 1ULL, 4ULL}, rng));
    tensors.push_back(make_f32_raw_tensor(l0 + "linear_attn.A_log", {kLinValHeads}, rng));
    tensors.push_back(make_f32_raw_tensor(l0 + "linear_attn.dt_bias", {kLinValHeads}, rng));
    tensors.push_back(make_f32_raw_tensor(l0 + "linear_attn.norm.weight", {kHidden}, rng));
    tensors.push_back(
        make_bf16_raw_tensor(l0 + "linear_attn.out_proj.weight", {kHidden, 128ULL}, rng));
    tensors.push_back(make_bf16_raw_tensor(l0 + "post_attention_layernorm.weight", {kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l0 + "mlp.gate_proj.weight", {kInter, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l0 + "mlp.up_proj.weight", {kInter, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l0 + "mlp.down_proj.weight", {kHidden, kInter}, rng));

    // Layer 1: full_attention
    const std::string l1 = pfx + "layers.1.";
    tensors.push_back(make_bf16_raw_tensor(l1 + "input_layernorm.weight", {kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.q_proj.weight", {256ULL, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.k_proj.weight", {64ULL, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.v_proj.weight", {64ULL, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.q_norm.weight", {kHeadDim}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.k_norm.weight", {kHeadDim}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "self_attn.o_proj.weight", {kHidden, 128ULL}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "post_attention_layernorm.weight", {kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "mlp.gate_proj.weight", {kInter, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "mlp.up_proj.weight", {kInter, kHidden}, rng));
    tensors.push_back(make_bf16_raw_tensor(l1 + "mlp.down_proj.weight", {kHidden, kInter}, rng));

    tensors.push_back(make_bf16_raw_tensor(pfx + "norm.weight", {kHidden}, rng));
    write_safetensors_raw(dir / "model.safetensors", tensors);

    const std::array<RawTensor, 1> readout{
        make_bf16_raw_tensor("weight", {16ULL, kHidden}, rng),
    };
    write_safetensors_raw(dir / "readout.safetensors", readout);
    write_text_file(
        dir / "decision_config.json",
        R"({"temperature": 1.33, "codes": ["A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P"], "token_ids": [32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47]})");
    write_text_file(
        dir / "release-manifest.json",
        R"({"temperature": 1.33, "joint_protocol": {"template": "joint-chunked-readout-v1"}})");
}

ConvertQuantRequest make_quant_req(std::string_view name, std::span<const std::byte> src_bytes,
                                   DType src_dtype, WarpCodec codec, uint64_t rows, uint64_t cols,
                                   int32_t layer_index, Nvfp4QuantMethod nvfp4_method,
                                   Fp8QuantMethod fp8_method, float global_scale = 0.0F) noexcept {
    ConvertQuantRequest req{};
    req.tensor_name = name;
    req.src_bytes = src_bytes;
    req.src_dtype = src_dtype;
    req.codec = codec;
    req.rows = rows;
    req.cols = cols;
    req.layer_index = layer_index;
    req.global_scale = global_scale;
    req.nvfp4_method = nvfp4_method;
    req.fp8_method = fp8_method;
    return req;
}

ConvertQuantOutput make_quant_out(std::span<uint8_t> codes,
                                  std::span<std::byte> scales = {}) noexcept {
    ConvertQuantOutput out{};
    out.codes_out = codes;
    out.scales_out = scales;
    out.global_scale_out = 0.0F;
    return out;
}

TEST(ConvertGpuTest, LazyConstructionNoCudaAndMissingCalibrationErrors) {
    // Constructing & destroying without invocation (and even with an invalid device index!)
    // must touch zero CUDA APIs and succeed cleanly.
    {
        GpuQuantizerSession unused_default(0);
        const ConvertQuantBackend ops = unused_default.backend();
        EXPECT_NE(ops.ctx, nullptr);
        EXPECT_NE(ops.calibrate_global_scale, nullptr);
        EXPECT_NE(ops.begin_layer, nullptr);
        EXPECT_NE(ops.end_layer, nullptr);
        EXPECT_NE(ops.quantize_tensor, nullptr);
    }
    {
        GpuQuantizerSession unused_bad_dev(-99, "/nonexistent/calib");
        const ConvertQuantBackend ops = unused_bad_dev.backend();
        // begin_layer and end_layer also must not touch CUDA.
        EXPECT_TRUE(ops.begin_layer(ops.ctx, 0).ok());
        ops.end_layer(ops.ctx, 0);
    }

    // Missing calibration_dir with calibration-requiring methods must return an explicit error.
    GpuQuantizerSession session(0);
    const ConvertQuantBackend ops = session.backend();
    std::vector<float> vals(128U * 64U, 0.25F);
    const std::vector<std::byte> raw = pack_bf16(vals);

    for (const Nvfp4QuantMethod m :
         {Nvfp4QuantMethod::Gptq, Nvfp4QuantMethod::GptqStatic, Nvfp4QuantMethod::AwqLite46}) {
        const ConvertQuantRequest req =
            make_quant_req("model.language_model.layers.0.mlp.gate_proj.weight", raw, DType::BF16,
                           WarpCodec::NVFP4_PLANES, 128ULL, 64ULL, 0, m, Fp8QuantMethod::Auto);
        const auto cal = ops.calibrate_global_scale(ops.ctx, req);
        EXPECT_FALSE(cal.ok()) << nvfp4_quant_method_name(m);
        EXPECT_NE(cal.error.find("calibration_dir"), std::string::npos) << cal.error;

        std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(128ULL, 64ULL), 0xA5U);
        std::vector<std::byte> scales(warp_nvfp4_scale_bytes(128ULL, 64ULL), std::byte{0xFFU});
        ConvertQuantOutput out = make_quant_out(codes, scales);
        const auto q = ops.quantize_tensor(ops.ctx, req, out);
        EXPECT_FALSE(q.ok()) << nvfp4_quant_method_name(m);
        EXPECT_NE(q.error.find("calibration_dir"), std::string::npos) << q.error;
    }

    {
        const ConvertQuantRequest req = make_quant_req(
            "model.language_model.layers.0.self_attn.q_proj.weight", raw, DType::BF16,
            WarpCodec::FP8, 128ULL, 64ULL, 0, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Gptq);
        const auto cal = ops.calibrate_global_scale(ops.ctx, req);
        EXPECT_FALSE(cal.ok());
        EXPECT_NE(cal.error.find("calibration_dir"), std::string::npos) << cal.error;
    }

    // Negative control: non-finite BF16 input must fail cleanly.
    {
        std::vector<std::byte> bad_raw = raw;
        const uint16_t bf16_nan = 0x7FC0U;
        std::memcpy(bad_raw.data(), &bf16_nan, sizeof(bf16_nan));
        const ConvertQuantRequest req = make_quant_req(
            "model.language_model.layers.0.mlp.gate_proj.weight", bad_raw, DType::BF16,
            WarpCodec::NVFP4_PLANES, 128ULL, 64ULL, 0, Nvfp4QuantMethod::Rtn, Fp8QuantMethod::Auto);
        const auto cal = ops.calibrate_global_scale(ops.ctx, req);
        EXPECT_FALSE(cal.ok());
        EXPECT_NE(cal.error.find("non-finite"), std::string::npos) << cal.error;
    }
}

TEST(ConvertGpuTest, Nvfp4Ue4m3EdgeCasesRtnOracleAndMultiDtype) {
    GpuQuantizerSession session(0);
    const ConvertQuantBackend ops = session.backend();

    // Non-128-multiple rows & non-64-multiple cols to also verify padded 128x4 scale cells == 0x00.
    constexpr uint64_t kRows = 130ULL;
    constexpr uint64_t kCols = 80ULL; // 5 k_groups -> padded to 8 (2 k_tiles)
    uint32_t rng = 0x13572468U;

    std::vector<float> vals(static_cast<size_t>(kRows * kCols));
    for (float& v : vals) {
        v = rand_uniform(rng) * 3.0F;
    }
    // Block (row=0, kg=0): exact all-zero block -> must emit scale 0x00 and codes 0x00.
    for (uint64_t j = 0; j < 16ULL; ++j) {
        vals[static_cast<size_t>(j)] = 0.0F;
    }
    // Block (row=0, kg=1): large values setting tensor amax = 100.0F -> gs = 100 / (448*6).
    vals[16U] = 100.0F;
    vals[17U] = -50.0F;
    // Block (row=0, kg=2): tiny non-zero block (raw_s = 1e-6 / (6 * gs) << 2^-9) -> scale 0x01.
    for (uint64_t j = 0; j < 16ULL; ++j) {
        vals[32U + static_cast<size_t>(j)] = 1e-6F;
    }

    const std::vector<std::byte> raw_f32 = pack_f32(vals);
    const ConvertQuantRequest req_f32 = make_quant_req(
        "layers.0.mlp.gate_proj.weight", raw_f32, DType::F32, WarpCodec::NVFP4_PLANES, kRows, kCols,
        0, Nvfp4QuantMethod::Rtn, Fp8QuantMethod::Auto);

    const auto cal = ops.calibrate_global_scale(ops.ctx, req_f32);
    ASSERT_TRUE(cal.ok()) << cal.error;
    const float expected_gs = 100.0F / (kWarpNvfp4ScaleMaxFloat * kWarpNvfp4MaxVal);
    EXPECT_EQ(std::bit_cast<uint32_t>(*cal.value), std::bit_cast<uint32_t>(expected_gs));

    std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
    std::vector<std::byte> scales(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
    ConvertQuantRequest req_q = req_f32;
    req_q.global_scale = *cal.value;
    ConvertQuantOutput out = make_quant_out(codes, scales);
    ASSERT_TRUE(ops.quantize_tensor(ops.ctx, req_q, out).ok());
    EXPECT_EQ(std::bit_cast<uint32_t>(out.global_scale_out), std::bit_cast<uint32_t>(*cal.value));

    // Verify 100% of scale bytes <= 0x7E and exact edge-case scale codes.
    for (size_t i = 0; i < scales.size(); ++i) {
        EXPECT_LE(std::to_integer<uint8_t>(scales[i]), kWarpNvfp4ScaleMax) << "idx=" << i;
    }
    EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 0ULL, kCols)]),
              kWarpNvfp4ScaleZero);
    for (uint64_t b = 0; b < 8ULL; ++b) {
        EXPECT_EQ(codes[static_cast<size_t>(b)], 0x00U);
    }
    EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 1ULL, kCols)]),
              kWarpNvfp4ScaleMax);
    EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 2ULL, kCols)]),
              kWarpNvfp4ScaleMinNonZero);
    // Padded k_groups (5..7) and padded rows (130..255) must be 0x00, never 0xFF sentinel.
    EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 5ULL, kCols)]), 0x00U);
    EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(200ULL, 0ULL, kCols)]), 0x00U);

    // Clean-room FP64 CPU oracle bit-exact check for NVFP4::Rtn.
    const uint64_t k_groups = kCols / 16ULL;
    const uint64_t half_k = kCols / 2ULL;
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint64_t kg = 0; kg < k_groups; ++kg) {
            float amax = 0.0F;
            for (uint64_t j = 0; j < 16ULL; ++j) {
                amax = std::max(
                    amax, std::fabs(vals[static_cast<size_t>((r * kCols) + (kg * 16ULL) + j)]));
            }
            const uint8_t exp_scale =
                (amax > 0.0F) ? f32_to_ue4m3_sat(amax / (6.0F * expected_gs)) : 0x00U;
            const uint8_t got_scale =
                std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(r, kg, kCols)]);
            ASSERT_EQ(got_scale, exp_scale) << "r=" << r << " kg=" << kg;
            const float eff_s = ue4m3_to_f32(exp_scale) * expected_gs;
            for (uint64_t b = 0; b < 8ULL; ++b) {
                uint8_t exp_byte = 0x00U;
                if (exp_scale != 0x00U) {
                    const float w0 =
                        vals[static_cast<size_t>((r * kCols) + (kg * 16ULL) + (2U * b))];
                    const float w1 =
                        vals[static_cast<size_t>((r * kCols) + (kg * 16ULL) + (2U * b) + 1U)];
                    const uint8_t lo = encode_e2m1_rn_f64(static_cast<double>(w0 / eff_s));
                    const uint8_t hi = encode_e2m1_rn_f64(static_cast<double>(w1 / eff_s));
                    exp_byte = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
                }
                EXPECT_EQ(codes[static_cast<size_t>((r * half_k) + (kg * 8ULL) + b)], exp_byte)
                    << "r=" << r << " kg=" << kg << " b=" << b;
            }
        }
    }

    // Overflowing finite block test: deliberately tiny global_scale so raw_s >> 448 -> must saturate
    // to 0x7E (NEVER 0x00, 0x7F, or >= 0x80!).
    {
        ConvertQuantRequest req_ovf = req_f32;
        req_ovf.global_scale = 1e-6F;
        std::ranges::fill(codes, uint8_t{0xA5U});
        std::ranges::fill(scales, std::byte{0xFFU});
        ConvertQuantOutput out_ovf = make_quant_out(codes, scales);
        ASSERT_TRUE(ops.quantize_tensor(ops.ctx, req_ovf, out_ovf).ok());
        EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 0ULL, kCols)]),
                  kWarpNvfp4ScaleZero);
        EXPECT_EQ(std::to_integer<uint8_t>(scales[warp_nvfp4_scale_index(0ULL, 1ULL, kCols)]),
                  kWarpNvfp4ScaleMax);
        for (size_t i = 0; i < scales.size(); ++i) {
            EXPECT_LE(std::to_integer<uint8_t>(scales[i]), kWarpNvfp4ScaleMax);
        }
    }

    // Verify F16 source dtype works cleanly.
    {
        const std::vector<std::byte> raw_f16 = pack_f16(vals);
        const ConvertQuantRequest req_f16 = make_quant_req(
            "layers.0.mlp.gate_proj.weight", raw_f16, DType::F16, WarpCodec::NVFP4_PLANES, kRows,
            kCols, 0, Nvfp4QuantMethod::FourOverSix, Fp8QuantMethod::Auto);
        const auto cal_f16 = ops.calibrate_global_scale(ops.ctx, req_f16);
        ASSERT_TRUE(cal_f16.ok()) << cal_f16.error;
        std::ranges::fill(codes, uint8_t{0xA5U});
        std::ranges::fill(scales, std::byte{0xFFU});
        ConvertQuantOutput out_f16 = make_quant_out(codes, scales);
        ASSERT_TRUE(ops.quantize_tensor(ops.ctx, req_f16, out_f16).ok());
        EXPECT_EQ(std::bit_cast<uint32_t>(out_f16.global_scale_out),
                  std::bit_cast<uint32_t>(*cal_f16.value));
        for (const std::byte s : scales) {
            EXPECT_LE(std::to_integer<uint8_t>(s), kWarpNvfp4ScaleMax);
        }
    }
}

TEST(ConvertGpuTest, AllNvfp4AndFp8MethodsQualityAndCalibrationShards) {
    ScopedTempDir tmp;
    const auto calib_dir = tmp.path / "calib";
    uint32_t rng = 0xCAFEBABEU;

    // Non-128-multiple cols (192 = 128 + 64) exercises multi-block GPTQ + trailing tail!
    constexpr uint64_t kRows = 128ULL;
    constexpr uint64_t kCols = 192ULL;
    constexpr uint64_t kTokens = 384ULL;

    const SyntheticCalibrationData calib_mlp = make_correlated_calibration(kCols, kTokens, rng);
    const SyntheticCalibrationData calib_attn = make_correlated_calibration(kCols, kTokens, rng);
    write_calibration_shard(calib_dir, 0, {{"mlp_in", calib_mlp}, {"attn_in", calib_attn}});

    std::vector<float> w_f32(static_cast<size_t>(kRows * kCols));
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint64_t c = 0; c < kCols; ++c) {
            // Mix uniform weights + occasional outliers to exercise 4/6, AWQ-lite, and FP8 MSE.
            float v = rand_uniform(rng) * 0.9F;
            if ((c % 16ULL) == 3ULL) {
                v *= 2.8F;
            }
            w_f32[static_cast<size_t>((r * kCols) + c)] = v;
        }
    }
    const std::vector<std::byte> w_bf16 = pack_bf16(w_f32);
    const std::vector<double> w_ref_f64 = decode_bf16_f64(w_bf16);

    GpuQuantizerSession session(0, calib_dir);
    const ConvertQuantBackend ops = session.backend();
    ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());

    auto run_nvfp4 = [&](Nvfp4QuantMethod method, double& out_rel_l2, double& out_h_err,
                         double& out_act_err) {
        const ConvertQuantRequest req_cal = make_quant_req(
            "model.language_model.layers.0.mlp.gate_proj.weight", w_bf16, DType::BF16,
            WarpCodec::NVFP4_PLANES, kRows, kCols, 0, method, Fp8QuantMethod::Auto);
        const auto gs_res = ops.calibrate_global_scale(ops.ctx, req_cal);
        ASSERT_TRUE(gs_res.ok()) << nvfp4_quant_method_name(method) << ": " << gs_res.error;

        std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
        std::vector<std::byte> scales_b(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
        ConvertQuantRequest req = req_cal;
        req.global_scale = *gs_res.value;
        ConvertQuantOutput out = make_quant_out(codes, scales_b);
        const auto q_res = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(q_res.ok()) << nvfp4_quant_method_name(method) << ": " << q_res.error;
        EXPECT_EQ(std::bit_cast<uint32_t>(out.global_scale_out),
                  std::bit_cast<uint32_t>(*gs_res.value));

        std::vector<uint8_t> scales_u8(scales_b.size());
        for (size_t i = 0; i < scales_b.size(); ++i) {
            scales_u8[i] = std::to_integer<uint8_t>(scales_b[i]);
            ASSERT_LE(scales_u8[i], kWarpNvfp4ScaleMax)
                << nvfp4_quant_method_name(method) << " idx=" << i;
        }

        const auto dq =
            dequantize_nvfp4_planes(codes, scales_u8, out.global_scale_out, kRows, kCols);
        ASSERT_TRUE(dq.ok()) << dq.error;
        const std::vector<double> got_f64 = floats_to_doubles(*dq.value);
        const auto rl2 = rel_l2_err(w_ref_f64, got_f64);
        ASSERT_TRUE(rl2.ok()) << rl2.error;
        out_rel_l2 = *rl2.value;
        out_h_err = hessian_weighted_error(w_ref_f64, got_f64, calib_mlp.h_f32, kRows, kCols);
        out_act_err = act_weighted_error(w_ref_f64, got_f64, calib_mlp.act_absmean, kRows, kCols);
    };

    double rtn_l2 = 0.0, rtn_h = 0.0, rtn_act = 0.0;
    double f46_l2 = 0.0, f46_h = 0.0, f46_act = 0.0;
    double awq_l2 = 0.0, awq_h = 0.0, awq_act = 0.0;
    double gptq_l2 = 0.0, gptq_h = 0.0, gptq_act = 0.0;
    double gptqs_l2 = 0.0, gptqs_h = 0.0, gptqs_act = 0.0;

    run_nvfp4(Nvfp4QuantMethod::Rtn, rtn_l2, rtn_h, rtn_act);
    run_nvfp4(Nvfp4QuantMethod::FourOverSix, f46_l2, f46_h, f46_act);
    run_nvfp4(Nvfp4QuantMethod::AwqLite46, awq_l2, awq_h, awq_act);
    run_nvfp4(Nvfp4QuantMethod::Gptq, gptq_l2, gptq_h, gptq_act);
    run_nvfp4(Nvfp4QuantMethod::GptqStatic, gptqs_l2, gptqs_h, gptqs_act);

    // Every advanced method must strictly improve its target objective over RTN.
    EXPECT_LT(f46_l2, rtn_l2) << "FourOverSix must beat RTN on rel_l2";
    EXPECT_LT(awq_act, rtn_act) << "AwqLite46 must beat RTN on activation-weighted error";
    EXPECT_LT(awq_act, f46_act) << "AwqLite46 must beat FourOverSix on activation-weighted error";
    EXPECT_LT(gptq_h, rtn_h) << "Gptq must beat RTN on Hessian-weighted output error";
    EXPECT_LT(gptqs_h, rtn_h) << "GptqStatic must beat RTN on Hessian-weighted output error";

    // Now test FP8 methods: Absmax (bit-exact vs oracle), Mse (grid search alpha < 1.0), and Gptq.
    // Use realistic weights with a modest outlier in a low-salience column (col 1) so shifting the
    // E4M3 scale grid with alpha < 1.0 strictly reduces activation-weighted MSE vs Absmax.
    std::vector<float> fp8_w = w_f32;
    fp8_w[1] = 3.2F;
    const std::vector<std::byte> fp8_bf16 = pack_bf16(fp8_w);
    const std::vector<double> fp8_ref_f64 = decode_bf16_f64(fp8_bf16);

    auto run_fp8 = [&](Fp8QuantMethod method, std::vector<uint8_t>& out_codes, float& out_gs,
                       double& out_rel_l2, double& out_h_err, double& out_act_err) {
        const ConvertQuantRequest req_cal = make_quant_req(
            "model.language_model.layers.0.self_attn.q_proj.weight", fp8_bf16, DType::BF16,
            WarpCodec::FP8, kRows, kCols, 0, Nvfp4QuantMethod::Auto, method);
        const auto gs_res = ops.calibrate_global_scale(ops.ctx, req_cal);
        ASSERT_TRUE(gs_res.ok()) << fp8_quant_method_name(method) << ": " << gs_res.error;

        out_codes.assign(static_cast<size_t>(kRows * kCols), 0xA5U);
        ConvertQuantRequest req = req_cal;
        req.global_scale = 0.0F; // Also verify quantize_tensor computes identical global_scale!
        ConvertQuantOutput out = make_quant_out(out_codes);
        const auto q_res = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(q_res.ok()) << fp8_quant_method_name(method) << ": " << q_res.error;
        EXPECT_EQ(std::bit_cast<uint32_t>(out.global_scale_out),
                  std::bit_cast<uint32_t>(*gs_res.value));
        out_gs = out.global_scale_out;

        const std::vector<double> got_f64 = dequantize_fp8_f64(out_codes, out_gs);
        const auto rl2 = rel_l2_err(fp8_ref_f64, got_f64);
        ASSERT_TRUE(rl2.ok()) << rl2.error;
        out_rel_l2 = *rl2.value;
        out_h_err = hessian_weighted_error(fp8_ref_f64, got_f64, calib_attn.h_f32, kRows, kCols);
        out_act_err =
            act_weighted_error(fp8_ref_f64, got_f64, calib_attn.act_absmean, kRows, kCols);
    };

    std::vector<uint8_t> fp8_abs_codes, fp8_mse_codes, fp8_gptq_codes;
    float fp8_abs_gs = 0.0F, fp8_mse_gs = 0.0F, fp8_gptq_gs = 0.0F;
    double fp8_abs_l2 = 0.0, fp8_abs_h = 0.0, fp8_abs_act = 0.0;
    double fp8_mse_l2 = 0.0, fp8_mse_h = 0.0, fp8_mse_act = 0.0;
    double fp8_gptq_l2 = 0.0, fp8_gptq_h = 0.0, fp8_gptq_act = 0.0;

    run_fp8(Fp8QuantMethod::Absmax, fp8_abs_codes, fp8_abs_gs, fp8_abs_l2, fp8_abs_h, fp8_abs_act);
    run_fp8(Fp8QuantMethod::Mse, fp8_mse_codes, fp8_mse_gs, fp8_mse_l2, fp8_mse_h, fp8_mse_act);
    run_fp8(Fp8QuantMethod::Gptq, fp8_gptq_codes, fp8_gptq_gs, fp8_gptq_l2, fp8_gptq_h,
            fp8_gptq_act);

    // Clean-room FP64 CPU oracle check for FP8::Absmax.
    for (size_t i = 0; i < fp8_ref_f64.size(); ++i) {
        const uint8_t exp = encode_e4m3_rn_satfinite_f64(fp8_ref_f64[i] / fp8_abs_gs);
        ASSERT_EQ(fp8_abs_codes[i], exp) << "idx=" << i;
    }

    EXPECT_LT(fp8_mse_gs, fp8_abs_gs) << "FP8::Mse should select alpha < 1.0 on outlier weight";
    EXPECT_LT(fp8_mse_act, fp8_abs_act) << "FP8::Mse must beat Absmax on weighted MSE";
    EXPECT_LT(fp8_gptq_h, fp8_abs_h)
        << "FP8::Gptq must beat Absmax on Hessian-weighted output error";

    // Clean-room CPU FP64 Cholesky + GPTQ oracle parity check on a smaller 64x64 SPD system
    // (verifies GPU blocked FP64 Cholesky + tri-inverse + block/trailing GPTQ updates match
    // standard textbook chol(H) -> cholesky_inverse -> chol(H^{-1}, upper=True)).
    {
        constexpr uint64_t kRefRows = 64ULL;
        constexpr uint64_t kRefCols = 64ULL;
        const SyntheticCalibrationData ref_cal = make_correlated_calibration(kRefCols, 192ULL, rng);
        const auto ref_dir = tmp.path / "calib_oracle";
        write_calibration_shard(ref_dir, 0, {{"attn_in", ref_cal}});

        std::vector<float> rw(static_cast<size_t>(kRefRows * kRefCols));
        for (float& v : rw) {
            v = rand_uniform(rng) * 1.2F;
        }
        const std::vector<std::byte> rw_bf16 = pack_bf16(rw);
        const std::vector<double> rw_f64 = decode_bf16_f64(rw_bf16);

        // Textbook CPU FP64: H_damped = H + 0.01*mean(diag(H))*I -> L -> L^{-1} -> Hinv = L^{-T}L^{-1}
        // -> U = upper_chol(Hinv) -> GPTQ FP8 update.
        const size_t n = static_cast<size_t>(kRefCols);
        std::vector<double> h(n * n, 0.0);
        double d_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                h[(i * n) + j] = 0.5 * (static_cast<double>(ref_cal.h_f32[(i * n) + j]) +
                                        static_cast<double>(ref_cal.h_f32[(j * n) + i]));
            }
            d_sum += h[(i * n) + i];
        }
        const double damp_add = 0.01 * (d_sum / static_cast<double>(n));
        for (size_t i = 0; i < n; ++i) {
            h[(i * n) + i] += damp_add;
        }

        // Lower Cholesky L L^T = H
        std::vector<double> l_mat(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double s = h[(i * n) + j];
                for (size_t k = 0; k < j; ++k) {
                    s -= l_mat[(i * n) + k] * l_mat[(j * n) + k];
                }
                l_mat[(i * n) + j] = (i == j) ? std::sqrt(s) : (s / l_mat[(j * n) + j]);
            }
        }
        // Invert L -> L_inv
        std::vector<double> l_inv(n * n, 0.0);
        for (size_t j = 0; j < n; ++j) {
            l_inv[(j * n) + j] = 1.0 / l_mat[(j * n) + j];
            for (size_t i = j + 1U; i < n; ++i) {
                double s = 0.0;
                for (size_t k = j; k < i; ++k) {
                    s += l_mat[(i * n) + k] * l_inv[(k * n) + j];
                }
                l_inv[(i * n) + j] = -s / l_mat[(i * n) + i];
            }
        }
        // H_inv = L_inv^T * L_inv
        std::vector<double> h_inv(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                double s = 0.0;
                for (size_t k = std::max(i, j); k < n; ++k) {
                    s += l_inv[(k * n) + i] * l_inv[(k * n) + j];
                }
                h_inv[(i * n) + j] = s;
            }
        }
        // Upper Cholesky U^T U = H_inv (equivalently C C^T = H_inv, U = C^T)
        std::vector<double> c_mat(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double s = h_inv[(i * n) + j];
                for (size_t k = 0; k < j; ++k) {
                    s -= c_mat[(i * n) + k] * c_mat[(j * n) + k];
                }
                c_mat[(i * n) + j] = (i == j) ? std::sqrt(s) : (s / c_mat[(j * n) + j]);
            }
        }
        std::vector<double> u_mat(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i; j < n; ++j) {
                u_mat[(i * n) + j] = c_mat[(j * n) + i];
            }
        }

        double amax = 0.0;
        for (double v : rw_f64) {
            amax = std::max(amax, std::fabs(v));
        }
        const float gs = static_cast<float>(amax) / kWarpFp8MaxVal;
        std::vector<double> w_work = rw_f64;
        std::vector<double> w_cpu_gptq(rw_f64.size(), 0.0);
        for (size_t r = 0; r < kRefRows; ++r) {
            for (size_t j = 0; j < n; ++j) {
                const double wj = w_work[(r * n) + j];
                const uint8_t q = encode_e4m3_rn_satfinite_f64(wj / static_cast<double>(gs));
                const double wq = decode_e4m3_f64(q) * static_cast<double>(gs);
                w_cpu_gptq[(r * n) + j] = wq;
                const double err = (wj - wq) / u_mat[(j * n) + j];
                for (size_t k = j + 1U; k < n; ++k) {
                    w_work[(r * n) + k] -= err * u_mat[(j * n) + k];
                }
            }
        }

        GpuQuantizerSession ref_sess(0, ref_dir);
        const ConvertQuantBackend ref_ops = ref_sess.backend();
        ASSERT_TRUE(ref_ops.begin_layer(ref_ops.ctx, 0).ok());
        const ConvertQuantRequest req =
            make_quant_req("layers.0.self_attn.q_proj.weight", rw_bf16, DType::BF16, WarpCodec::FP8,
                           kRefRows, kRefCols, 0, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Gptq, gs);
        std::vector<uint8_t> gpu_codes(static_cast<size_t>(kRefRows * kRefCols), 0xA5U);
        ConvertQuantOutput out = make_quant_out(gpu_codes);
        ASSERT_TRUE(ref_ops.quantize_tensor(ref_ops.ctx, req, out).ok());
        ref_ops.end_layer(ref_ops.ctx, 0);

        const std::vector<double> w_gpu_gptq = dequantize_fp8_f64(gpu_codes, out.global_scale_out);
        const auto diff_l2 = rel_l2_err(w_cpu_gptq, w_gpu_gptq);
        ASSERT_TRUE(diff_l2.ok()) << diff_l2.error;
        EXPECT_LT(*diff_l2.value, 1e-3)
            << "GPU FP64-Cholesky FP8 GPTQ must closely match clean-room CPU FP64 oracle";
    }

    ops.end_layer(ops.ctx, 0);
}

TEST(ConvertGpuTest, DegenerateHessianAutoDampeningBackoffAndHardFailure) {
    ScopedTempDir tmp;
    const auto calib_dir = tmp.path / "calib_degen";
    uint32_t rng = 0x51525354U;

    constexpr uint64_t kRows = 128ULL;
    constexpr uint64_t kCols = 64ULL;

    // Layer 0: Rank-deficient Hessian with a small negative eigenvalue (-0.03 * mean_diag) so
    // damp=0.01 fails Cholesky non-PD, while auto-dampening backoff to damp=0.05 succeeds!
    SyntheticCalibrationData near_sing = make_correlated_calibration(kCols, 16ULL, rng);
    double diag_sum = 0.0;
    for (uint64_t i = 0; i < kCols; ++i) {
        diag_sum += static_cast<double>(near_sing.h_f32[static_cast<size_t>((i * kCols) + i)]);
    }
    const float neg_shift = static_cast<float>(-0.03 * (diag_sum / static_cast<double>(kCols)));
    for (uint64_t i = 0; i < kCols; ++i) {
        near_sing.h_f32[static_cast<size_t>((i * kCols) + i)] += neg_shift;
    }
    write_calibration_shard(calib_dir, 0, {{"mlp_in", near_sing}, {"attn_in", near_sing}});

    // Layer 1: Strongly negative-definite Hessian (-10 * I) -> must fail even at damp=0.25!
    SyntheticCalibrationData bad_h = near_sing;
    std::ranges::fill(bad_h.h_f32, 0.0F);
    for (uint64_t i = 0; i < kCols; ++i) {
        bad_h.h_f32[static_cast<size_t>((i * kCols) + i)] = -10.0F;
    }
    write_calibration_shard(calib_dir, 1, {{"mlp_in", bad_h}});

    std::vector<float> w_vals(static_cast<size_t>(kRows * kCols));
    for (float& v : w_vals) {
        v = rand_uniform(rng) * 1.5F;
    }
    const std::vector<std::byte> w_bf16 = pack_bf16(w_vals);

    GpuQuantizerSession session(0, calib_dir);
    const ConvertQuantBackend ops = session.backend();

    ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());
    for (const Nvfp4QuantMethod m : {Nvfp4QuantMethod::Gptq, Nvfp4QuantMethod::GptqStatic}) {
        const ConvertQuantRequest req =
            make_quant_req("layers.0.mlp.gate_proj.weight", w_bf16, DType::BF16,
                           WarpCodec::NVFP4_PLANES, kRows, kCols, 0, m, Fp8QuantMethod::Auto);
        std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
        std::vector<std::byte> scales(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
        ConvertQuantOutput out = make_quant_out(codes, scales);
        const auto res = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(res.ok()) << nvfp4_quant_method_name(m) << ": " << res.error;
        for (const std::byte s : scales) {
            EXPECT_LE(std::to_integer<uint8_t>(s), kWarpNvfp4ScaleMax);
        }
    }
    {
        const ConvertQuantRequest req =
            make_quant_req("layers.0.self_attn.q_proj.weight", w_bf16, DType::BF16, WarpCodec::FP8,
                           kRows, kCols, 0, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Gptq);
        std::vector<uint8_t> codes(static_cast<size_t>(kRows * kCols), 0xA5U);
        ConvertQuantOutput out = make_quant_out(codes);
        const auto res = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(res.ok()) << res.error;
    }
    ops.end_layer(ops.ctx, 0);

    // Layer 1 negative-definite Hessian must fail deterministically.
    ASSERT_TRUE(ops.begin_layer(ops.ctx, 1).ok());
    {
        const ConvertQuantRequest req = make_quant_req(
            "layers.1.mlp.gate_proj.weight", w_bf16, DType::BF16, WarpCodec::NVFP4_PLANES, kRows,
            kCols, 1, Nvfp4QuantMethod::Gptq, Fp8QuantMethod::Auto);
        std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
        std::vector<std::byte> scales(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
        ConvertQuantOutput out = make_quant_out(codes, scales);
        const auto res = ops.quantize_tensor(ops.ctx, req, out);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("Cholesky"), std::string::npos) << res.error;
    }
    ops.end_layer(ops.ctx, 1);
}

TEST(ConvertGpuTest, EndToEndConvertHfToWarpAndVerifyRoundtrip) {
    ScopedTempDir tmp;
    uint32_t rng = 0x20261222U;
    const auto ckpt_dir = tmp.path / "hf_ckpt";
    const auto calib_dir = tmp.path / "calib_shards";
    write_synthetic_hybrid_checkpoint(ckpt_dir, rng);

    for (int32_t layer = 0; layer < 2; ++layer) {
        const SyntheticCalibrationData c_mlp = make_correlated_calibration(128ULL, 192ULL, rng);
        const SyntheticCalibrationData c_down = make_correlated_calibration(128ULL, 192ULL, rng);
        const SyntheticCalibrationData c_attn = make_correlated_calibration(128ULL, 192ULL, rng);
        const SyntheticCalibrationData c_o = make_correlated_calibration(128ULL, 192ULL, rng);
        write_calibration_shard(
            calib_dir, layer,
            {{"mlp_in", c_mlp}, {"down_in", c_down}, {"attn_in", c_attn}, {"o_in", c_o}});
    }

    struct Case {
        const char* tag;
        bool use_calib;
        Nvfp4QuantMethod nvfp4;
        Fp8QuantMethod fp8;
        bool fuse_gate_up;
    };
    constexpr std::array<Case, 3> kCases = {{
        {"auto_nocalib_4over6_mse", false, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Mse, false},
        {"gptq_static_fp8_gptq", true, Nvfp4QuantMethod::GptqStatic, Fp8QuantMethod::Gptq, true},
        {"awq_lite_46_fp8_absmax", true, Nvfp4QuantMethod::AwqLite46, Fp8QuantMethod::Absmax,
         false},
    }};

    for (const Case& tc : kCases) {
        const auto out_warp = tmp.path / std::format("{}.warp", tc.tag);
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = out_warp;
        opts.num_threads = 2U;
        opts.calibration_dir = tc.use_calib ? calib_dir : std::filesystem::path{};
        opts.nvfp4_method = tc.nvfp4;
        opts.fp8_method = tc.fp8;
        opts.fuse_gate_up = tc.fuse_gate_up;

        GpuQuantizerSession session(opts.device_index, opts.calibration_dir);
        const ConvertQuantBackend backend = session.backend();
        const auto res = convert_hf_to_warp(opts, &backend);
        ASSERT_TRUE(res.ok()) << tc.tag << ": " << res.error;
        EXPECT_EQ(res.value->arch_id, WarpArchId::QWEN3_5);

        const VerifyReport vr =
            verify_warp_file(out_warp, VerifyOptions{.quick = false, .num_threads = 2U});
        ASSERT_TRUE(vr.valid) << tc.tag << ": " << verify_report_to_text(vr);

        auto wf_res = WarpFile::open(out_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto idx_res = wf_res.value->load_tensor_index();
        ASSERT_TRUE(idx_res.ok()) << idx_res.error;
        auto dense_res = wf_res.value->read_section_bytes("dense");
        ASSERT_TRUE(dense_res.ok()) << dense_res.error;

        for (const WarpTensorDesc& desc : idx_res.value->tensors) {
            if (desc.codec != WarpCodec::NVFP4_PLANES) {
                continue;
            }
            const auto codes_span = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(dense_res.value->data() + desc.data_offset),
                static_cast<size_t>(desc.data_size));
            const auto scales_span = std::span<const uint8_t>(
                reinterpret_cast<const uint8_t*>(dense_res.value->data() + desc.scales_offset),
                static_cast<size_t>(desc.scales_size));
            for (const uint8_t b : scales_span) {
                ASSERT_LE(b, kWarpNvfp4ScaleMax) << tc.tag << " " << desc.name;
            }
            const auto dq = dequantize_nvfp4_planes(codes_span, scales_span, desc.global_scale,
                                                    desc.shape[0], desc.shape[1]);
            ASSERT_TRUE(dq.ok()) << tc.tag << " " << desc.name << ": " << dq.error;
            for (const float v : *dq.value) {
                ASSERT_TRUE(std::isfinite(v)) << tc.tag << " " << desc.name;
            }
        }
    }
}

TEST(ConvertGpuTest, ExtremeMixedScalePositiveBlockUnderflowSaturatesToMinScale) {
    ScopedTempDir tmp;
    const auto calib_dir = tmp.path / "calib_extreme";
    constexpr uint64_t kRows = 128ULL;
    constexpr uint64_t kCols = 64ULL;

    // Diagonal identity Hessian + uniform unit act_absmean so GPTQ / AWQ-lite preserve the
    // tiny positive block's magnitude while exercising every NVFP4 quantization path.
    SyntheticCalibrationData id_cal;
    id_cal.h_f32.assign(static_cast<size_t>(kCols * kCols), 0.0F);
    for (uint64_t i = 0; i < kCols; ++i) {
        id_cal.h_f32[static_cast<size_t>((i * kCols) + i)] = 1.0F;
    }
    id_cal.act_absmean.assign(static_cast<size_t>(kCols), 1.0F);
    id_cal.act_absmax.assign(static_cast<size_t>(kCols), 1.0F);
    id_cal.num_tokens = 16;
    write_calibration_shard(calib_dir, 0, {{"mlp_in", id_cal}});

    std::vector<float> vals(static_cast<size_t>(kRows * kCols), 0.0F);
    // Block (row=0, kg=0): exact all-zero block -> scale 0x00.
    // Block (row=0, kg=1): huge outlier (1e35F) -> global_scale ~= 3.72e31F, scale 0x7E.
    vals[16U] = 1e35F;
    vals[17U] = -1e35F;
    // Block (row=0, kg=2): tiny positive block (1e-18F) -> raw scale 1e-18/(6*3.72e31) underflows
    // FP32 to +0.0F, so positive-block saturation MUST emit 0x01 (NEVER 0x00) with zero NaNs.
    for (uint64_t j = 0; j < 16ULL; ++j) {
        vals[32U + static_cast<size_t>(j)] = ((j & 1ULL) == 0ULL) ? 1e-18F : -1e-18F;
    }
    // Block (row=0, kg=3): moderate values mixed with zeros.
    vals[48U] = 1.0F;

    const std::vector<std::byte> raw_f32 = pack_f32(vals);
    const std::vector<std::byte> raw_bf16 = pack_bf16(vals);

    GpuQuantizerSession session(0, calib_dir);
    const ConvertQuantBackend ops = session.backend();
    ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());

    const std::array<std::pair<DType, std::span<const std::byte>>, 2> inputs = {{
        {DType::F32, raw_f32},
        {DType::BF16, raw_bf16},
    }};
    const std::array<Nvfp4QuantMethod, 5> methods = {
        Nvfp4QuantMethod::Rtn,  Nvfp4QuantMethod::FourOverSix, Nvfp4QuantMethod::AwqLite46,
        Nvfp4QuantMethod::Gptq, Nvfp4QuantMethod::GptqStatic,
    };

    for (const auto& [src_dtype, src_bytes] : inputs) {
        for (const Nvfp4QuantMethod method : methods) {
            const ConvertQuantRequest req = make_quant_req(
                "layers.0.mlp.gate_proj.weight", src_bytes, src_dtype, WarpCodec::NVFP4_PLANES,
                kRows, kCols, 0, method, Fp8QuantMethod::Auto);
            std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
            std::vector<std::byte> scales_b(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
            ConvertQuantOutput out = make_quant_out(codes, scales_b);
            const auto res = ops.quantize_tensor(ops.ctx, req, out);
            ASSERT_TRUE(res.ok()) << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method)
                                  << ": " << res.error;
            ASSERT_TRUE(std::isfinite(out.global_scale_out));
            ASSERT_GT(out.global_scale_out, 0.0F);

            std::vector<uint8_t> scales_u8(scales_b.size());
            for (size_t i = 0; i < scales_b.size(); ++i) {
                scales_u8[i] = std::to_integer<uint8_t>(scales_b[i]);
                ASSERT_LE(scales_u8[i], kWarpNvfp4ScaleMax)
                    << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method);
            }

            EXPECT_EQ(scales_u8[warp_nvfp4_scale_index(0ULL, 0ULL, kCols)], kWarpNvfp4ScaleZero)
                << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method);
            EXPECT_EQ(scales_u8[warp_nvfp4_scale_index(0ULL, 1ULL, kCols)], kWarpNvfp4ScaleMax)
                << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method);
            EXPECT_EQ(scales_u8[warp_nvfp4_scale_index(0ULL, 2ULL, kCols)],
                      kWarpNvfp4ScaleMinNonZero)
                << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method);

            const auto dq =
                dequantize_nvfp4_planes(codes, scales_u8, out.global_scale_out, kRows, kCols);
            ASSERT_TRUE(dq.ok()) << dq.error;
            for (const float v : *dq.value) {
                ASSERT_TRUE(std::isfinite(v))
                    << dtype_name(src_dtype) << "/" << nvfp4_quant_method_name(method);
            }
        }
    }

    ops.end_layer(ops.ctx, 0);
}

TEST(ConvertGpuTest, SubnormalF32TensorClampsGlobalScaleAndEmitsZeroNans) {
    GpuQuantizerSession session(0);
    const ConvertQuantBackend ops = session.backend();

    constexpr uint64_t kRows = 128ULL;
    constexpr uint64_t kCols = 64ULL;
    std::vector<float> vals(static_cast<size_t>(kRows * kCols), 0.0F);
    for (size_t i = 0; i < vals.size(); ++i) {
        // Mix exact zeros with tiny F32 subnormals (1e-42F) so any global_scale == 0.0F underflow
        // immediately causes 0/0 -> NaN (0x7F/0xFF in FP8).
        if ((i % 3U) == 0U) {
            vals[i] = 1e-42F;
        } else if ((i % 3U) == 1U) {
            vals[i] = -1e-42F;
        }
    }
    const std::vector<std::byte> raw_f32 = pack_f32(vals);
    const float min_normal = std::numeric_limits<float>::min();

    for (const Fp8QuantMethod method : {Fp8QuantMethod::Absmax, Fp8QuantMethod::Mse}) {
        const ConvertQuantRequest req =
            make_quant_req("layers.0.self_attn.q_proj.weight", raw_f32, DType::F32, WarpCodec::FP8,
                           kRows, kCols, 0, Nvfp4QuantMethod::Auto, method);
        const auto cal = ops.calibrate_global_scale(ops.ctx, req);
        ASSERT_TRUE(cal.ok()) << fp8_quant_method_name(method) << ": " << cal.error;
        ASSERT_TRUE(std::isfinite(*cal.value));
        EXPECT_GE(*cal.value, min_normal) << fp8_quant_method_name(method);

        // Sentinel-prefill with FP8 NaN (0x7F) so any skipped byte is caught immediately.
        std::vector<uint8_t> codes(static_cast<size_t>(kRows * kCols), 0x7FU);
        ConvertQuantOutput out = make_quant_out(codes);
        const auto q = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(q.ok()) << fp8_quant_method_name(method) << ": " << q.error;
        EXPECT_EQ(std::bit_cast<uint32_t>(out.global_scale_out),
                  std::bit_cast<uint32_t>(*cal.value))
            << fp8_quant_method_name(method);
        for (size_t i = 0; i < codes.size(); ++i) {
            ASSERT_NE(codes[i], 0x7FU) << fp8_quant_method_name(method) << " idx=" << i;
            ASSERT_NE(codes[i], 0xFFU) << fp8_quant_method_name(method) << " idx=" << i;
        }
    }

    {
        const ConvertQuantRequest req = make_quant_req(
            "layers.0.mlp.gate_proj.weight", raw_f32, DType::F32, WarpCodec::NVFP4_PLANES, kRows,
            kCols, 0, Nvfp4QuantMethod::Rtn, Fp8QuantMethod::Auto);
        const auto cal = ops.calibrate_global_scale(ops.ctx, req);
        ASSERT_TRUE(cal.ok()) << cal.error;
        ASSERT_TRUE(std::isfinite(*cal.value));
        EXPECT_GE(*cal.value, min_normal);

        std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(kRows, kCols), 0xA5U);
        std::vector<std::byte> scales_b(warp_nvfp4_scale_bytes(kRows, kCols), std::byte{0xFFU});
        ConvertQuantOutput out = make_quant_out(codes, scales_b);
        const auto q = ops.quantize_tensor(ops.ctx, req, out);
        ASSERT_TRUE(q.ok()) << q.error;
        EXPECT_EQ(std::bit_cast<uint32_t>(out.global_scale_out),
                  std::bit_cast<uint32_t>(*cal.value));

        std::vector<uint8_t> scales_u8(scales_b.size());
        for (size_t i = 0; i < scales_b.size(); ++i) {
            scales_u8[i] = std::to_integer<uint8_t>(scales_b[i]);
            ASSERT_LE(scales_u8[i], kWarpNvfp4ScaleMax);
        }
        EXPECT_EQ(scales_u8[warp_nvfp4_scale_index(0ULL, 0ULL, kCols)], kWarpNvfp4ScaleMinNonZero);
        const auto dq =
            dequantize_nvfp4_planes(codes, scales_u8, out.global_scale_out, kRows, kCols);
        ASSERT_TRUE(dq.ok()) << dq.error;
        for (const float v : *dq.value) {
            ASSERT_TRUE(std::isfinite(v));
        }
    }
}

TEST(ConvertGpuTest, Fp8MsePropagatesExplicitCalibrationDirErrorsWithoutSilentFallback) {
    ScopedTempDir tmp;
    constexpr uint64_t kRows = 64ULL;
    constexpr uint64_t kCols = 64ULL;
    std::vector<float> vals(static_cast<size_t>(kRows * kCols), 0.25F);
    vals[0] = 2.0F;
    const std::vector<std::byte> raw_bf16 = pack_bf16(vals);

    const ConvertQuantRequest mapped_req = make_quant_req(
        "model.language_model.layers.0.self_attn.q_proj.weight", raw_bf16, DType::BF16,
        WarpCodec::FP8, kRows, kCols, 0, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Mse);

    auto assert_mse_fails = [&](const std::filesystem::path& calib_dir, const char* label) {
        GpuQuantizerSession session(0, calib_dir);
        const ConvertQuantBackend ops = session.backend();
        ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());

        const auto cal = ops.calibrate_global_scale(ops.ctx, mapped_req);
        EXPECT_FALSE(cal.ok()) << label << " calibrate_global_scale must not silently fall back";

        std::vector<uint8_t> codes(static_cast<size_t>(kRows * kCols), 0xA5U);
        ConvertQuantOutput out = make_quant_out(codes);
        const auto q = ops.quantize_tensor(ops.ctx, mapped_req, out);
        EXPECT_FALSE(q.ok()) << label << " quantize_tensor must not silently fall back";

        ops.end_layer(ops.ctx, 0);
    };

    // 1. Explicitly passed non-existent calibration_dir (missing layer_00.safetensors).
    assert_mse_fails(tmp.path / "does_not_exist", "missing_dir");

    // 2. Explicitly passed calibration_dir containing a corrupt layer_00.safetensors file.
    const auto corrupt_dir = tmp.path / "corrupt_calib";
    write_text_file(corrupt_dir / "layer_00.safetensors", "corrupt-safetensors-payload");
    assert_mse_fails(corrupt_dir, "corrupt_shard");

    // 3. Valid layer_00.safetensors missing the mapped slot's act_absmean tensor.
    const auto incomplete_dir = tmp.path / "incomplete_calib";
    uint32_t rng = 0x11223344U;
    const SyntheticCalibrationData only_mlp = make_correlated_calibration(kCols, 64ULL, rng);
    write_calibration_shard(incomplete_dir, 0, {{"mlp_in", only_mlp}});
    assert_mse_fails(incomplete_dir, "missing_act_absmean");

    // Positive control: unmapped projection & non-layer tensor still succeed when calib_dir is set.
    {
        GpuQuantizerSession session(0, incomplete_dir);
        const ConvertQuantBackend ops = session.backend();
        const ConvertQuantRequest unmapped_req = make_quant_req(
            "model.language_model.layers.0.linear_attn.in_proj_a.weight", raw_bf16, DType::BF16,
            WarpCodec::FP8, kRows, kCols, 0, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Mse);
        EXPECT_TRUE(ops.calibrate_global_scale(ops.ctx, unmapped_req).ok());

        const ConvertQuantRequest non_layer_req =
            make_quant_req("lm_head.weight", raw_bf16, DType::BF16, WarpCodec::FP8, kRows, kCols,
                           -1, Nvfp4QuantMethod::Auto, Fp8QuantMethod::Mse);
        EXPECT_TRUE(ops.calibrate_global_scale(ops.ctx, non_layer_req).ok());
    }
}

SyntheticCalibrationData make_fast_spd_calibration(uint64_t dim, float diag_base) {
    SyntheticCalibrationData out;
    out.h_f32.assign(static_cast<size_t>(dim * dim), 0.0F);
    out.act_absmean.assign(static_cast<size_t>(dim), 1.0F);
    out.act_absmax.assign(static_cast<size_t>(dim), 2.0F);
    out.num_tokens = 128;

    for (uint64_t i = 0; i < dim; ++i) {
        const float d = diag_base + (((i % 16ULL) == 0ULL) ? 6.0F : 0.5F);
        out.h_f32[static_cast<size_t>((i * dim) + i)] = d;
        out.act_absmean[static_cast<size_t>(i)] = ((i % 16ULL) == 0ULL) ? 3.0F : 0.75F;
        if (i + 1ULL < dim) {
            out.h_f32[static_cast<size_t>((i * dim) + i + 1ULL)] = 0.25F;
            out.h_f32[static_cast<size_t>(((i + 1ULL) * dim) + i)] = 0.25F;
        }
    }
    return out;
}

TEST(ConvertGpuTest, MoeNvfp4512x2048ExpertQuantizationScalesAndCalibrationSlotSeparation) {
    ScopedTempDir tmp;
    uint32_t rng = 0x14002048U;

    constexpr uint32_t kLayers = 1U;
    constexpr uint32_t kExperts = 2U;
    constexpr uint32_t kTopK = 1U;
    constexpr uint32_t kHidden = 2048U;
    constexpr uint32_t kInter = 512U;

    const auto layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = kLayers,
        .num_experts = kExperts,
        .top_k = kTopK,
        .hidden_size = kHidden,
        .intermediate_size = kInter,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(layout_res.ok()) << layout_res.error;
    const MoeExpertBlobLayout& layout = *layout_res.value;
    EXPECT_EQ(layout.blob_stride_bytes, 1769472ULL);
    EXPECT_EQ(layout.blob_stride_bytes % kWarpAlign4K, 0ULL);
    EXPECT_EQ(layout.tail_pad_bytes, 0ULL);
    EXPECT_EQ(layout.experts_scales_bytes,
              static_cast<uint64_t>(kLayers * kExperts * kWarpMoeNvfp4GlobalScalesPerExpert) *
                  sizeof(float));

    struct SyntheticExpert {
        std::vector<std::byte> gate_bf16;
        std::vector<std::byte> up_bf16;
        std::vector<std::byte> down_bf16;
    };
    std::array<SyntheticExpert, kExperts> experts;
    for (uint32_t e = 0U; e < kExperts; ++e) {
        const float exp_mul = 1.0F + (0.25F * static_cast<float>(e));
        experts[e].gate_bf16 =
            make_bf16_raw_tensor("gate", {kInter, kHidden}, rng, 0.8F * exp_mul).bytes;
        experts[e].up_bf16 =
            make_bf16_raw_tensor("up", {kInter, kHidden}, rng, 2.7F * exp_mul).bytes;
        experts[e].down_bf16 =
            make_bf16_raw_tensor("down", {kHidden, kInter}, rng, 0.35F * exp_mul).bytes;
    }

    // 1. Calibrate {s_gate, s_up, s_down} into experts.scales and quantize 512x2048 expert blobs
    //    with 0xFF sentinel pre-fill, then audit UE4M3 <= 0x7E, dequant parity, and warp-verify.
    {
        GpuQuantizerSession session(0);
        const ConvertQuantBackend ops = session.backend();

        std::vector<float> experts_scales(
            static_cast<size_t>(kLayers * kExperts * kWarpMoeNvfp4GlobalScalesPerExpert), 0.0F);
        std::vector<std::byte> experts_section(static_cast<size_t>(layout.total_experts_bytes),
                                               std::byte{0xFFU});

        for (uint32_t e = 0U; e < kExperts; ++e) {
            const MoeExpertSourceView src{
                .layer_index = 0,
                .expert_index = e,
                .gate_bytes = experts[e].gate_bf16,
                .up_bytes = experts[e].up_bf16,
                .down_bytes = experts[e].down_bf16,
                .gate_up_dtype = DType::BF16,
                .down_dtype = DType::BF16,
            };
            const auto cal =
                calibrate_moe_nvfp4_expert_scales(ops, layout, src, Nvfp4QuantMethod::FourOverSix);
            ASSERT_TRUE(cal.ok()) << cal.error;
            const auto& gs = *cal.value;
            EXPECT_GT(gs[0], 0.0F);
            EXPECT_GT(gs[1], 0.0F);
            EXPECT_GT(gs[2], 0.0F);
            EXPECT_TRUE(std::isfinite(gs[0]) && std::isfinite(gs[1]) && std::isfinite(gs[2]));
            // Distinct source dynamic ranges produce distinct {s_gate, s_up, s_down}.
            EXPECT_NE(std::bit_cast<uint32_t>(gs[0]), std::bit_cast<uint32_t>(gs[1]));
            EXPECT_NE(std::bit_cast<uint32_t>(gs[0]), std::bit_cast<uint32_t>(gs[2]));
            EXPECT_NE(std::bit_cast<uint32_t>(gs[1]), std::bit_cast<uint32_t>(gs[2]));

            const size_t scale_base = static_cast<size_t>(e) * kWarpMoeNvfp4GlobalScalesPerExpert;
            experts_scales[scale_base + 0U] = gs[0];
            experts_scales[scale_base + 1U] = gs[1];
            experts_scales[scale_base + 2U] = gs[2];

            const auto blob_span =
                std::span<std::byte>(experts_section.data() + layout.expert_blob_offset(0U, e),
                                     static_cast<size_t>(layout.blob_stride_bytes));
            const auto q_res = quantize_moe_nvfp4_expert_blob(ops, layout, src, gs, blob_span,
                                                              Nvfp4QuantMethod::FourOverSix);
            ASSERT_TRUE(q_res.ok()) << q_res.error;

            auto check_plane = [&](std::string_view label, uint64_t c_off, uint64_t c_bytes,
                                   uint64_t s_off, uint64_t s_bytes, float global_scale,
                                   uint64_t rows, uint64_t cols,
                                   std::span<const std::byte> ref_bf16) {
                const auto codes_u8 = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(blob_span.data() + c_off),
                    static_cast<size_t>(c_bytes));
                const auto scales_u8 = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(blob_span.data() + s_off),
                    static_cast<size_t>(s_bytes));
                for (size_t i = 0; i < scales_u8.size(); ++i) {
                    ASSERT_LE(scales_u8[i], kWarpNvfp4ScaleMax) << label << " idx=" << i;
                }
                const auto dq =
                    dequantize_nvfp4_planes(codes_u8, scales_u8, global_scale, rows, cols);
                ASSERT_TRUE(dq.ok()) << label << ": " << dq.error;
                const std::vector<double> ref_f64 = decode_bf16_f64(ref_bf16);
                const std::vector<double> got_f64 = floats_to_doubles(*dq.value);
                const auto rl2 = rel_l2_err(ref_f64, got_f64);
                ASSERT_TRUE(rl2.ok()) << label << ": " << rl2.error;
                EXPECT_LT(*rl2.value, 0.15) << label;
            };

            check_plane("gate", layout.planes.gate_codes_offset, layout.planes.gate_codes_bytes,
                        layout.planes.gate_scales_offset, layout.planes.gate_scales_bytes, gs[0],
                        kInter, kHidden, experts[e].gate_bf16);
            check_plane("up", layout.planes.up_codes_offset, layout.planes.up_codes_bytes,
                        layout.planes.up_scales_offset, layout.planes.up_scales_bytes, gs[1],
                        kInter, kHidden, experts[e].up_bf16);
            check_plane("down", layout.planes.down_codes_offset, layout.planes.down_codes_bytes,
                        layout.planes.down_scales_offset, layout.planes.down_scales_bytes, gs[2],
                        kHidden, kInter, experts[e].down_bf16);
        }

        // Package into a .warp container and certify with full warp-verify (including 100% UE4M3
        // scale scan inside experts and experts.scales audit).
        const auto warp_path = tmp.path / "moe_nvfp4_512x2048.warp";
        const std::string layout_json = serialize_moe_layout_json(layout);
        const auto prof = make_uniform_moe_profile(kLayers, kExperts);
        ASSERT_TRUE(prof.ok());
        const auto prof_bytes = serialize_moe_prof(*prof.value);
        ASSERT_TRUE(prof_bytes.ok());
        const auto scales_bytes = std::as_bytes(std::span<const float>(experts_scales));
        const std::string tok_json = R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0}}})";
        const std::vector<std::byte> emb_bytes(16U * 128U * 2U, std::byte{0});
        const std::vector<std::byte> dense_bytes(128U * 2U, std::byte{0});

        WarpTensorIndex idx;
        idx.schema_version = 1U;
        WarpTensorDesc emb_desc;
        emb_desc.name = "model.language_model.embed_tokens.weight";
        emb_desc.section = "embeddings";
        emb_desc.codec = WarpCodec::BF16;
        emb_desc.shape = {16U, 128U};
        emb_desc.data_offset = 0ULL;
        emb_desc.data_size = emb_bytes.size();
        idx.tensors.push_back(std::move(emb_desc));

        WarpTensorDesc norm_desc;
        norm_desc.name = "model.language_model.norm.weight";
        norm_desc.section = "dense";
        norm_desc.codec = WarpCodec::BF16;
        norm_desc.shape = {128U};
        norm_desc.data_offset = 0ULL;
        norm_desc.data_size = dense_bytes.size();
        idx.tensors.push_back(std::move(norm_desc));
        const std::string idx_text = serialize_tensor_index(idx);

        auto build_meta = [&](uint64_t meta_sz) {
            return std::format("{{\n"
                               "  \"schema_version\": 1,\n"
                               "  \"model_id\": \"moe-nvfp4-gpu-test\",\n"
                               "  \"arch\": \"qwen4_moe\",\n"
                               "  \"embed_placement\": \"vram\",\n"
                               "  \"footprint\": {{\n"
                               "    \"meta\": {},\n"
                               "    \"tokenizer\": {},\n"
                               "    \"tensors.index\": {},\n"
                               "    \"experts.layout\": {},\n"
                               "    \"experts.scales\": {},\n"
                               "    \"experts.prof\": {},\n"
                               "    \"embeddings\": {},\n"
                               "    \"dense\": {},\n"
                               "    \"experts\": {}\n"
                               "  }}\n"
                               "}}\n",
                               meta_sz, tok_json.size(), idx_text.size(), layout_json.size(),
                               scales_bytes.size(), prof_bytes.value->size(), emb_bytes.size(),
                               dense_bytes.size(), experts_section.size());
        };
        std::string meta_text;
        uint64_t meta_sz = 0ULL;
        for (int iter = 0; iter < 8; ++iter) {
            meta_text = build_meta(meta_sz);
            if (meta_text.size() == meta_sz) {
                break;
            }
            meta_sz = meta_text.size();
        }
        ASSERT_EQ(meta_text.size(), meta_sz);

        auto writer_res = WarpWriter::create(warp_path, WarpArchId::QWEN4EXP);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& writer = *writer_res.value;
        ASSERT_TRUE(writer
                        .write_section("meta", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(meta_text)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section("tokenizer", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(tok_json)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section("tensors.index", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(idx_text)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section(kSectionExpertsLayout, kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(layout_json)))
                        .ok());
        ASSERT_TRUE(writer.write_section(kSectionExpertsScales, kWarpAlign4K, scales_bytes).ok());
        ASSERT_TRUE(
            writer.write_section(kSectionExpertsProf, kWarpAlign4K, *prof_bytes.value).ok());
        ASSERT_TRUE(writer.write_section("embeddings", kWarpAlign2M, emb_bytes).ok());
        ASSERT_TRUE(writer.write_section("dense", kWarpAlign2M, dense_bytes).ok());
        ASSERT_TRUE(writer.write_section(kSectionExperts, kWarpAlign2M, experts_section).ok());
        ASSERT_TRUE(writer.finalize().ok());

        const VerifyReport vr = verify_warp_file(warp_path, VerifyOptions{.quick = false});
        ASSERT_TRUE(vr.valid) << verify_report_to_text(vr);
    }

    // 2. Verify calibration_slot_for_tensor() strictly separates .experts. ("expert_in" /
    //    "expert_down_in") from dense MLP ("mlp_in" / "down_in") inside the same layer shard.
    {
        const auto calib_dir = tmp.path / "calib_moe_slots";
        write_calibration_shard(calib_dir, 0,
                                {
                                    {"mlp_in", make_fast_spd_calibration(128ULL, 2.0F)},
                                    {"down_in", make_fast_spd_calibration(128ULL, 2.0F)},
                                    {"expert_in", make_fast_spd_calibration(kHidden, 4.0F)},
                                    {"expert_down_in", make_fast_spd_calibration(kInter, 4.0F)},
                                });

        GpuQuantizerSession session(0, calib_dir);
        const ConvertQuantBackend ops = session.backend();
        ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());

        // Dense MLP 128x128 uses mlp_in and down_in (dims=128).
        const std::vector<std::byte> dense_w =
            make_bf16_raw_tensor("dense", {128ULL, 128ULL}, rng, 1.0F).bytes;
        for (const std::string_view dense_name :
             {"model.language_model.layers.0.mlp.gate_proj.weight",
              "model.language_model.layers.0.mlp.down_proj.weight"}) {
            const ConvertQuantRequest req =
                make_quant_req(dense_name, dense_w, DType::BF16, WarpCodec::NVFP4_PLANES, 128ULL,
                               128ULL, 0, Nvfp4QuantMethod::GptqStatic, Fp8QuantMethod::Auto);
            std::vector<uint8_t> codes(warp_nvfp4_codes_bytes(128ULL, 128ULL), 0xA5U);
            std::vector<std::byte> scales(warp_nvfp4_scale_bytes(128ULL, 128ULL), std::byte{0xFFU});
            ConvertQuantOutput out = make_quant_out(codes, scales);
            const auto q = ops.quantize_tensor(ops.ctx, req, out);
            ASSERT_TRUE(q.ok()) << dense_name << ": " << q.error;
        }

        // MoE expert 512x2048 uses expert_in (dim=2048) and expert_down_in (dim=512).
        const MoeExpertSourceView src{
            .layer_index = 0,
            .expert_index = 0U,
            .gate_bytes = experts[0].gate_bf16,
            .up_bytes = experts[0].up_bf16,
            .down_bytes = experts[0].down_bf16,
            .gate_up_dtype = DType::BF16,
            .down_dtype = DType::BF16,
        };
        for (const Nvfp4QuantMethod method :
             {Nvfp4QuantMethod::GptqStatic, Nvfp4QuantMethod::AwqLite46}) {
            const auto cal = calibrate_moe_nvfp4_expert_scales(ops, layout, src, method);
            ASSERT_TRUE(cal.ok()) << nvfp4_quant_method_name(method) << ": " << cal.error;
            std::vector<std::byte> blob(static_cast<size_t>(layout.blob_stride_bytes),
                                        std::byte{0xFFU});
            const auto q =
                quantize_moe_nvfp4_expert_blob(ops, layout, src, *cal.value, blob, method);
            ASSERT_TRUE(q.ok()) << nvfp4_quant_method_name(method) << ": " << q.error;
        }
        ops.end_layer(ops.ctx, 0);
    }

    // 3. Negative control: calibration shard containing ONLY dense mlp_in / down_in (even with
    //    matching dimensions!) MUST fail for .experts. tensors instead of colliding with mlp_in.
    {
        const auto dense_only_dir = tmp.path / "calib_dense_only";
        write_calibration_shard(dense_only_dir, 0,
                                {
                                    {"mlp_in", make_fast_spd_calibration(kHidden, 4.0F)},
                                    {"down_in", make_fast_spd_calibration(kInter, 4.0F)},
                                });

        GpuQuantizerSession session(0, dense_only_dir);
        const ConvertQuantBackend ops = session.backend();
        ASSERT_TRUE(ops.begin_layer(ops.ctx, 0).ok());

        const MoeExpertSourceView src{
            .layer_index = 0,
            .expert_index = 0U,
            .gate_bytes = experts[0].gate_bf16,
            .up_bytes = experts[0].up_bf16,
            .down_bytes = experts[0].down_bf16,
            .gate_up_dtype = DType::BF16,
            .down_dtype = DType::BF16,
        };
        for (const Nvfp4QuantMethod method :
             {Nvfp4QuantMethod::GptqStatic, Nvfp4QuantMethod::AwqLite46}) {
            const auto cal = calibrate_moe_nvfp4_expert_scales(ops, layout, src, method);
            ASSERT_TRUE(cal.ok()) << cal.error;
            std::vector<std::byte> blob(static_cast<size_t>(layout.blob_stride_bytes),
                                        std::byte{0xFFU});
            const auto q =
                quantize_moe_nvfp4_expert_blob(ops, layout, src, *cal.value, blob, method);
            EXPECT_FALSE(q.ok()) << nvfp4_quant_method_name(method);
            EXPECT_NE(q.error.find("expert_in"), std::string::npos) << q.error;
        }
        ops.end_layer(ops.ctx, 0);
    }
}

TEST(ConvertGpuTest, Qwen4Qsa4HcPleCalibrationSlotsAndNonLayerAutoFp8) {
    ScopedTempDir tmp;
    uint32_t rng = 0x5157454EU;

    constexpr uint64_t kHidden = 128ULL;
    constexpr uint64_t kHcHidden = 256ULL;
    constexpr uint64_t kHcLowrank = 64ULL;
    constexpr uint64_t kPleDim = 128ULL;

    const auto calib_dir = tmp.path / "calib_qwen4_slots";
    write_calibration_shard(calib_dir, 1,
                            {
                                {"attn_in", make_fast_spd_calibration(kHidden, 2.0F)},
                                {"attn_hc_in", make_fast_spd_calibration(kHcHidden, 2.5F)},
                                {"attn_hc_up_in", make_fast_spd_calibration(kHcLowrank, 3.0F)},
                                {"mlp_hc_in", make_fast_spd_calibration(kHcHidden, 2.5F)},
                                {"mlp_hc_up_in", make_fast_spd_calibration(kHcLowrank, 3.0F)},
                                {"ple_in", make_fast_spd_calibration(kPleDim, 3.5F)},
                            });

    GpuQuantizerSession session(0, calib_dir);
    const ConvertQuantBackend ops = session.backend();
    ASSERT_TRUE(ops.begin_layer(ops.ctx, 1).ok());

    struct SlotCase {
        std::string_view name;
        uint64_t rows;
        uint64_t cols;
        int32_t layer_idx;
    };
    const std::array<SlotCase, 8> cases{{
        {"model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight", 64ULL, kHidden, 1},
        {"model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight",
         kHcLowrank, kHcHidden, 1},
        {"model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight",
         kHcHidden, kHcLowrank, 1},
        {"model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down.weight",
         kHcLowrank, kHcHidden, 1},
        {"model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight", kHcHidden,
         kHcLowrank, 1},
        {"model.language_model.layers.1.ple.key_proj.weight", kHcHidden, kPleDim, 1},
        {"model.language_model.layers.1.ple.value_proj.weight", kHidden, kPleDim, 1},
        // Non-layer lm_head (layer_idx = -1) must cleanly use Absmax under Auto even with calib_dir.
        {"model.language_model.lm_head.weight", 128ULL, kHidden, -1},
    }};

    for (const SlotCase& tc : cases) {
        const std::vector<std::byte> w =
            make_bf16_raw_tensor(std::string(tc.name), {tc.rows, tc.cols}, rng, 1.0F).bytes;
        const ConvertQuantRequest cal_req =
            make_quant_req(tc.name, w, DType::BF16, WarpCodec::FP8, tc.rows, tc.cols, tc.layer_idx,
                           Nvfp4QuantMethod::Auto, Fp8QuantMethod::Auto);
        const auto gs = ops.calibrate_global_scale(ops.ctx, cal_req);
        ASSERT_TRUE(gs.ok()) << tc.name << ": " << gs.error;
        EXPECT_GT(*gs.value, 0.0F);

        const ConvertQuantRequest q_req =
            make_quant_req(tc.name, w, DType::BF16, WarpCodec::FP8, tc.rows, tc.cols, tc.layer_idx,
                           Nvfp4QuantMethod::Auto, Fp8QuantMethod::Auto, *gs.value);
        std::vector<uint8_t> codes(static_cast<size_t>(tc.rows * tc.cols), 0xA5U);
        std::vector<std::byte> scales;
        ConvertQuantOutput out = make_quant_out(codes, scales);
        const auto q = ops.quantize_tensor(ops.ctx, q_req, out);
        ASSERT_TRUE(q.ok()) << tc.name << ": " << q.error;
        EXPECT_FLOAT_EQ(out.global_scale_out, *gs.value);
    }
    ops.end_layer(ops.ctx, 1);
}

} // namespace
} // namespace warp
