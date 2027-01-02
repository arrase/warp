#include "gemma4_12b/gemma4_12b_runner.hpp"
#include "gemma4_mtp_drafter.hpp"
#include "golden.hpp"
#include "warp/attn/attn.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/pdl_state.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::speculative::mtp {
namespace {

inline constexpr uint32_t kSentinelI32 = 0x5A5A5A5AU;
inline constexpr uint16_t kSentinelU16 = 0x5A5AU;
inline constexpr int kSwaHeadDim = 256;
inline constexpr int kGlobalHeadDim = 512;
inline constexpr int kNumHeads = 16;
inline constexpr int kSwaKvHeads = 8;
inline constexpr int kSlidingWindow = 1024;
inline constexpr double kSwaRopeTheta = 10000.0;
inline constexpr double kSwaPartialFactor = 1.0;
inline constexpr double kGlobalRopeTheta = 1000000.0;
inline constexpr double kGlobalPartialFactor = 0.25;
inline constexpr float kRmsEps = 1.0e-6F;

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] uint16_t f32_to_bf16_bits(float v) noexcept {
    return warp::f32_to_bf16(v);
}

[[nodiscard]] float bf16_bits_to_f32(uint16_t bits) noexcept {
    return warp::bf16_to_f32(bits);
}

[[nodiscard]] uint8_t f32_to_fp8_e4m3(float v) noexcept {
    const __nv_fp8_e4m3 f8(v);
    uint8_t bits = 0U;
    std::memcpy(&bits, &f8, sizeof(bits));
    return bits;
}

[[nodiscard]] float fp8_e4m3_to_f32(uint8_t bits) noexcept {
    __nv_fp8_e4m3 f8{};
    std::memcpy(&f8, &bits, sizeof(f8));
    return static_cast<float>(f8);
}

[[nodiscard]] float det_val(uint64_t seed, size_t idx, float scale) noexcept {
    uint64_t x = seed + (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    const double u = (static_cast<double>(x >> 11U) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    return static_cast<float>(u * static_cast<double>(scale));
}

[[nodiscard]] uint64_t fnv1a_bytes(std::span<const std::byte> data) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (const std::byte b : data) {
        h ^= static_cast<uint8_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

[[nodiscard]] uint64_t checksum_kv_arena(const KvArena& arena) {
    const size_t bytes = arena.mapped_pages() * kVmmPageBytes;
    if (bytes == 0U) {
        return 0ULL;
    }
    std::vector<std::byte> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), reinterpret_cast<const void*>(arena.base_va()), bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return fnv1a_bytes(host);
}

[[nodiscard]] std::vector<double> to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

[[nodiscard]] std::vector<double> bf16_to_f64(std::span<const uint16_t> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(bf16_bits_to_f32(src[i]));
    }
    return out;
}

[[nodiscard]] double compute_cos_f32(std::span<const float> ref, std::span<const float> got) {
    const auto res = cosine_similarity(to_f64(ref), to_f64(got));
    EXPECT_TRUE(res.ok()) << res.error;
    return res.ok() ? *res.value : -1.0;
}

void upload_on_stream(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    ASSERT_EQ(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t p_opts{};
        p_opts.struct_size = sizeof(warp_prober_options_t);
        p_opts.device_index = 0;
        p_opts.flags = WARP_PROBER_FLAG_NONE;
        warp_prober_result_t res{};
        res.struct_size = sizeof(warp_prober_result_t);
        EXPECT_EQ(warp_prober_run(&p_opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

[[nodiscard]] std::unique_ptr<core::PipelineARuntime> create_test_runtime() {
    auto rt_res = core::PipelineARuntime::create(cached_gpu_prober(), 0);
    EXPECT_TRUE(rt_res.ok()) << rt_res.error;
    return rt_res.ok() ? std::move(*rt_res.value) : nullptr;
}

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(std::string_view tag) {
        const auto base = std::filesystem::temp_directory_path();
        path = base / std::format("warp_mtp_test_{}_{}", tag, static_cast<long>(getpid()));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct UploadedRope {
    kernels::RopeTab tab{};
    CudaDeviceArena lo_buf;
    CudaDeviceArena hi_buf;
};

[[nodiscard]] UploadedRope make_rope_table_gpu(int head_dim, int rotary_pairs, double theta,
                                               int64_t max_positions) {
    std::vector<float> h_lo(kernels::rope_lo_floats(rotary_pairs));
    std::vector<float> h_hi(kernels::rope_hi_floats(rotary_pairs, max_positions));
    EXPECT_EQ(kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi),
              WARP_OK);

    auto lo_res = CudaDeviceArena::allocate(h_lo.size() * sizeof(float));
    auto hi_res = CudaDeviceArena::allocate(h_hi.size() * sizeof(float));
    EXPECT_TRUE(lo_res.ok() && hi_res.ok());
    EXPECT_EQ(cudaMemcpy(lo_res.value->data(), h_lo.data(), h_lo.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hi_res.value->data(), h_hi.data(), h_hi.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    UploadedRope out{};
    out.lo_buf = std::move(*lo_res.value);
    out.hi_buf = std::move(*hi_res.value);
    out.tab = kernels::RopeTab{
        .lo = static_cast<const float*>(out.lo_buf.data()),
        .hi = static_cast<const float*>(out.hi_buf.data()),
        .head_dim = head_dim,
        .rotary_pairs = rotary_pairs,
        .max_positions = max_positions,
    };
    return out;
}

// ---- Clean-room FP64 CPU reference for synthetic FROZEN_KV_MTP verification ----

struct SynthLinearRef {
    int n = 0;
    int k = 0;
    std::vector<double> w_f64; // dequantized [n, k]
};

struct SynthLayerRef {
    bool is_global = false;
    int head_dim = 0;
    std::vector<double> input_norm;
    SynthLinearRef q_proj;
    std::vector<double> q_norm;
    SynthLinearRef o_proj;
    std::vector<double> post_attn_norm;
    std::vector<double> pre_ffw_norm;
    SynthLinearRef gate_up_proj;
    SynthLinearRef down_proj;
    std::vector<double> post_ffw_norm;
    double layer_scalar = 1.0;
};

struct SynthMtpOracle {
    int backbone_hidden = 256;
    int hidden_size = 256;
    int intermediate_size = 512;
    int vocab_size = 512;
    int num_layers = 4;
    int n_global_kv = 1;
    float embed_scale = 16.0F;

    std::vector<uint16_t> embed_bf16;
    std::vector<uint16_t> global_k_norm_bf16;
    SynthLinearRef pre_proj;
    std::vector<SynthLayerRef> layers;
    std::vector<double> final_norm;
    SynthLinearRef post_proj;
    std::vector<double> lm_head_f64; // dequantized MXFP8 [vocab, hidden]
};

void append_aligned_zeros(std::vector<std::byte>& buf, uint64_t align) {
    const uint64_t next = round_up_u64(buf.size(), align);
    buf.resize(static_cast<size_t>(next), std::byte{0});
}

void pack_bf16_1d(std::vector<std::byte>& sec, WarpTensorIndex& idx, std::string name,
                  std::span<const float> vals, std::vector<double>* out_ref = nullptr) {
    append_aligned_zeros(sec, kWarpPlaneAlign);
    const uint64_t off = sec.size();
    std::vector<uint16_t> bf(vals.size());
    if (out_ref != nullptr) {
        out_ref->resize(vals.size());
    }
    for (size_t i = 0U; i < vals.size(); ++i) {
        bf[i] = f32_to_bf16_bits(vals[i]);
        if (out_ref != nullptr) {
            (*out_ref)[i] = static_cast<double>(bf16_bits_to_f32(bf[i]));
        }
    }
    const auto* raw = reinterpret_cast<const std::byte*>(bf.data());
    sec.insert(sec.end(), raw, raw + (bf.size() * sizeof(uint16_t)));

    WarpTensorDesc desc{};
    desc.name = std::move(name);
    desc.section = "drafter/mtp";
    desc.codec = WarpCodec::BF16;
    desc.shape = {static_cast<uint64_t>(vals.size())};
    desc.data_offset = off;
    desc.data_size = bf.size() * sizeof(uint16_t);
    idx.tensors.push_back(std::move(desc));
}

void pack_linear_tensor(std::vector<std::byte>& sec, WarpTensorIndex& idx, std::string name,
                        WarpCodec codec, int n, int k, std::span<const float> src_f32,
                        SynthLinearRef* out_ref = nullptr) {
    WarpTensorDesc desc{};
    desc.name = std::move(name);
    desc.section = "drafter/mtp";
    desc.codec = codec;
    desc.shape = {static_cast<uint64_t>(n), static_cast<uint64_t>(k)};

    if (codec == WarpCodec::INT4_SYM_G32) {
        const size_t codes_bytes = static_cast<size_t>(
            int4_sym_g32_codes_bytes(static_cast<uint64_t>(n), static_cast<uint64_t>(k)));
        const size_t scales_count = static_cast<size_t>(int4_sym_g32_scales_bytes(
                                        static_cast<uint64_t>(n), static_cast<uint64_t>(k))) /
                                    sizeof(uint16_t);
        std::vector<uint8_t> codes(codes_bytes);
        std::vector<uint16_t> scales(scales_count);
        const std::span<const std::byte> src_bytes(
            reinterpret_cast<const std::byte*>(src_f32.data()), src_f32.size() * sizeof(float));
        auto q_res = quantize_qat_int4_sym_g32(src_bytes, DType::F32, static_cast<uint64_t>(n),
                                               static_cast<uint64_t>(k), codes, scales, 4U);
        ASSERT_TRUE(q_res.ok()) << q_res.error;

        append_aligned_zeros(sec, kWarpPlaneAlign);
        desc.data_offset = sec.size();
        desc.data_size = codes.size();
        const auto* c_raw = reinterpret_cast<const std::byte*>(codes.data());
        sec.insert(sec.end(), c_raw, c_raw + codes.size());

        append_aligned_zeros(sec, kWarpPlaneAlign);
        desc.scales_offset = sec.size();
        desc.scales_size = scales.size() * sizeof(uint16_t);
        const auto* s_raw = reinterpret_cast<const std::byte*>(scales.data());
        sec.insert(sec.end(), s_raw, s_raw + desc.scales_size);
        desc.scales_dtype = std::string(kWarpInt4ScalesDtype);
        desc.scale_layout = std::string(kWarpInt4ScaleLayout);
        desc.codes_layout = std::string(kWarpInt4CodesLayout);
        desc.group_size = kWarpInt4GroupSize;

        if (out_ref != nullptr) {
            auto dq = dequantize_int4_sym_g32(codes, scales, static_cast<uint64_t>(n),
                                              static_cast<uint64_t>(k));
            ASSERT_TRUE(dq.ok()) << dq.error;
            out_ref->n = n;
            out_ref->k = k;
            out_ref->w_f64 = to_f64(*dq.value);
        }
    } else {
        ASSERT_EQ(codec, WarpCodec::FP8);
        float amax = 0.0F;
        for (const float v : src_f32) {
            amax = std::max(amax, std::fabs(v));
        }
        const float global_scale = (amax > 0.0F) ? (amax / kWarpFp8MaxVal) : 1.0F;
        std::vector<uint8_t> codes(src_f32.size());
        if (out_ref != nullptr) {
            out_ref->n = n;
            out_ref->k = k;
            out_ref->w_f64.resize(src_f32.size());
        }
        for (size_t i = 0U; i < src_f32.size(); ++i) {
            const float scaled =
                std::clamp(src_f32[i] / global_scale, -kWarpFp8MaxVal, kWarpFp8MaxVal);
            codes[i] = f32_to_fp8_e4m3(scaled);
            if (out_ref != nullptr) {
                out_ref->w_f64[i] = static_cast<double>(fp8_e4m3_to_f32(codes[i])) *
                                    static_cast<double>(global_scale);
            }
        }
        append_aligned_zeros(sec, kWarpPlaneAlign);
        desc.data_offset = sec.size();
        desc.data_size = codes.size();
        const auto* c_raw = reinterpret_cast<const std::byte*>(codes.data());
        sec.insert(sec.end(), c_raw, c_raw + codes.size());
        desc.scales_dtype = std::string(kWarpFp8ScalesDtype);
        desc.global_scale = global_scale;
    }

    idx.tensors.push_back(std::move(desc));
}

void pack_mxfp8_lm_head(std::vector<std::byte>& sec, WarpTensorIndex& idx, int vocab, int hidden,
                        std::span<const uint16_t> src_bf16,
                        std::vector<double>* out_ref = nullptr) {
    const size_t codes_bytes = static_cast<size_t>(vocab) * static_cast<size_t>(hidden);
    const size_t scale_bytes = static_cast<size_t>(
        warp_mxfp8_scale_bytes(static_cast<uint64_t>(vocab), static_cast<uint64_t>(hidden)));
    std::vector<uint8_t> codes(codes_bytes);
    std::vector<uint8_t> scales(scale_bytes);
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_rows(src_bf16, static_cast<uint64_t>(vocab),
                                             static_cast<uint64_t>(hidden), codes, scales));

    WarpTensorDesc desc{};
    desc.name = "drafter.mtp.lm_head.weight";
    desc.section = "drafter/mtp";
    desc.codec = WarpCodec::MXFP8;
    desc.shape = {static_cast<uint64_t>(vocab), static_cast<uint64_t>(hidden)};

    append_aligned_zeros(sec, kWarpPlaneAlign);
    desc.data_offset = sec.size();
    desc.data_size = codes.size();
    const auto* c_raw = reinterpret_cast<const std::byte*>(codes.data());
    sec.insert(sec.end(), c_raw, c_raw + codes.size());

    append_aligned_zeros(sec, kWarpPlaneAlign);
    desc.scales_offset = sec.size();
    desc.scales_size = scales.size();
    const auto* s_raw = reinterpret_cast<const std::byte*>(scales.data());
    sec.insert(sec.end(), s_raw, s_raw + scales.size());
    desc.scales_dtype = std::string(kWarpMxfp8ScalesDtype);
    desc.scale_layout = std::string(kWarpMxfp8ScaleLayout);
    desc.group_size = kWarpMxfp8GroupSize;
    idx.tensors.push_back(std::move(desc));

    if (out_ref != nullptr) {
        out_ref->resize(codes_bytes);
        for (int r = 0; r < vocab; ++r) {
            for (int c = 0; c < hidden; ++c) {
                const uint8_t code = codes[(static_cast<size_t>(r) * static_cast<size_t>(hidden)) +
                                           static_cast<size_t>(c)];
                const size_t s_idx =
                    warp_mxfp8_scale_index(static_cast<uint64_t>(r), static_cast<uint64_t>(c / 32),
                                           static_cast<uint64_t>(hidden));
                const uint8_t ue8m0 = scales[s_idx];
                const double scale_val = std::ldexp(1.0, static_cast<int>(ue8m0) - 127);
                (*out_ref)[(static_cast<size_t>(r) * static_cast<size_t>(hidden)) +
                           static_cast<size_t>(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * scale_val;
            }
        }
    }
}

void write_synthetic_mtp_warp(const std::filesystem::path& out_path, WarpCodec body_codec,
                              SynthMtpOracle& oracle) {
    oracle.embed_bf16.resize(static_cast<size_t>(oracle.vocab_size) *
                             static_cast<size_t>(oracle.backbone_hidden));
    for (size_t i = 0U; i < oracle.embed_bf16.size(); ++i) {
        oracle.embed_bf16[i] = f32_to_bf16_bits(det_val(101ULL, i, 0.05F));
    }
    oracle.global_k_norm_bf16.resize(static_cast<size_t>(kGlobalHeadDim));
    for (size_t i = 0U; i < oracle.global_k_norm_bf16.size(); ++i) {
        oracle.global_k_norm_bf16[i] = f32_to_bf16_bits(1.0F + det_val(202ULL, i, 0.1F));
    }

    std::vector<std::byte> sec;
    WarpTensorIndex idx{};

    auto make_f32 = [](uint64_t seed, size_t count, float scale, float bias = 0.0F) {
        std::vector<float> v(count);
        for (size_t i = 0U; i < count; ++i) {
            v[i] = bias + det_val(seed, i, scale);
        }
        return v;
    };

    const auto pre_w = make_f32(1000ULL,
                                static_cast<size_t>(oracle.hidden_size) *
                                    static_cast<size_t>(oracle.backbone_hidden * 2),
                                0.04F);
    pack_linear_tensor(sec, idx, "drafter.mtp.pre_projection.weight", body_codec,
                       oracle.hidden_size, oracle.backbone_hidden * 2, pre_w, &oracle.pre_proj);

    oracle.layers.resize(static_cast<size_t>(oracle.num_layers));
    for (int l = 0; l < oracle.num_layers; ++l) {
        const bool is_global = (l == oracle.num_layers - 1);
        const int hd = is_global ? kGlobalHeadDim : kSwaHeadDim;
        const int q_dim = kNumHeads * hd;
        const std::string pfx = std::format("drafter.mtp.layers.{}.", l);
        const uint64_t base_seed = 2000ULL + (static_cast<uint64_t>(l) * 100ULL);

        SynthLayerRef& lr = oracle.layers[static_cast<size_t>(l)];
        lr.is_global = is_global;
        lr.head_dim = hd;

        pack_bf16_1d(
            sec, idx, pfx + "input_layernorm.weight",
            make_f32(base_seed + 1ULL, static_cast<size_t>(oracle.hidden_size), 0.15F, 1.0F),
            &lr.input_norm);
        pack_linear_tensor(
            sec, idx, pfx + "self_attn.q_proj.weight", body_codec, q_dim, oracle.hidden_size,
            make_f32(base_seed + 2ULL, static_cast<size_t>(q_dim) * oracle.hidden_size, 0.04F),
            &lr.q_proj);
        pack_bf16_1d(sec, idx, pfx + "self_attn.q_norm.weight",
                     make_f32(base_seed + 3ULL, static_cast<size_t>(hd), 0.02F,
                              1.0F / std::sqrt(static_cast<float>(hd))),
                     &lr.q_norm);
        pack_linear_tensor(
            sec, idx, pfx + "self_attn.o_proj.weight", body_codec, oracle.hidden_size, q_dim,
            make_f32(base_seed + 4ULL, static_cast<size_t>(oracle.hidden_size) * q_dim, 0.03F),
            &lr.o_proj);
        pack_bf16_1d(
            sec, idx, pfx + "post_attention_layernorm.weight",
            make_f32(base_seed + 5ULL, static_cast<size_t>(oracle.hidden_size), 0.15F, 1.0F),
            &lr.post_attn_norm);
        pack_bf16_1d(
            sec, idx, pfx + "pre_feedforward_layernorm.weight",
            make_f32(base_seed + 6ULL, static_cast<size_t>(oracle.hidden_size), 0.15F, 1.0F),
            &lr.pre_ffw_norm);
        pack_linear_tensor(
            sec, idx, pfx + "mlp.gate_up_proj.weight", body_codec, oracle.intermediate_size * 2,
            oracle.hidden_size,
            make_f32(base_seed + 7ULL,
                     static_cast<size_t>(oracle.intermediate_size * 2) * oracle.hidden_size, 0.04F),
            &lr.gate_up_proj);
        pack_linear_tensor(
            sec, idx, pfx + "mlp.down_proj.weight", body_codec, oracle.hidden_size,
            oracle.intermediate_size,
            make_f32(base_seed + 8ULL,
                     static_cast<size_t>(oracle.hidden_size) * oracle.intermediate_size, 0.03F),
            &lr.down_proj);
        pack_bf16_1d(
            sec, idx, pfx + "post_feedforward_layernorm.weight",
            make_f32(base_seed + 9ULL, static_cast<size_t>(oracle.hidden_size), 0.15F, 1.0F),
            &lr.post_ffw_norm);
        const std::array<float, 1U> scalar_val{0.85F - (0.07F * static_cast<float>(l))};
        std::vector<double> scalar_ref;
        pack_bf16_1d(sec, idx, pfx + "layer_scalar", scalar_val, &scalar_ref);
        lr.layer_scalar = scalar_ref[0];
    }

    pack_bf16_1d(sec, idx, "drafter.mtp.norm.weight",
                 make_f32(3000ULL, static_cast<size_t>(oracle.hidden_size), 0.15F, 1.0F),
                 &oracle.final_norm);
    pack_linear_tensor(
        sec, idx, "drafter.mtp.post_projection.weight", body_codec, oracle.backbone_hidden,
        oracle.hidden_size,
        make_f32(3001ULL, static_cast<size_t>(oracle.backbone_hidden) * oracle.hidden_size, 0.04F),
        &oracle.post_proj);

    std::vector<uint16_t> lm_bf16(static_cast<size_t>(oracle.vocab_size) *
                                  static_cast<size_t>(oracle.hidden_size));
    for (size_t i = 0U; i < lm_bf16.size(); ++i) {
        lm_bf16[i] = f32_to_bf16_bits(det_val(3002ULL, i, 0.08F));
    }
    pack_mxfp8_lm_head(sec, idx, oracle.vocab_size, oracle.hidden_size, lm_bf16,
                       &oracle.lm_head_f64);

    const std::string idx_text = serialize_tensor_index(idx);
    const nlohmann::json meta = {
        {"format_version", 1},
        {"arch", "gemma4_unified"},
        {"model_id", "synthetic-mtp"},
        {"hf_config", {{"text_config", {{"vocab_size", oracle.vocab_size}}}}},
        {"drafter",
         {
             {"type", "frozen_kv_mtp"},
             {"model_type", "gemma4_unified_assistant"},
             {"hidden_size", oracle.hidden_size},
             {"intermediate_size", oracle.intermediate_size},
             {"num_layers", oracle.num_layers},
             {"layer_types",
              {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
             {"backbone_hidden_size", oracle.backbone_hidden},
             {"target_swa_layer", 46},
             {"target_global_layer", 47},
             {"head_dim", kSwaHeadDim},
             {"global_head_dim", kGlobalHeadDim},
             {"num_attention_heads", kNumHeads},
             {"num_key_value_heads", kSwaKvHeads},
             {"num_global_key_value_heads", oracle.n_global_kv},
             {"sliding_window", kSlidingWindow},
             {"rms_norm_eps", kRmsEps},
             {"final_logit_softcapping", 0.0},
             {"use_ordered_embeddings", false},
             {"body_codec", std::string(warp_codec_name(body_codec))},
             {"lm_head_codec", "MXFP8"},
             {"repo", "synthetic"},
             {"revision", "test"},
         }},
    };
    const std::string meta_text = meta.dump();

    auto writer_res = WarpWriter::create(out_path, WarpArchId::GEMMA4_UNIFIED);
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& w = *writer_res.value;
    auto m_res = w.write_section(
        "meta", kWarpAlign4K,
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(meta_text.data()),
                                   meta_text.size()));
    ASSERT_TRUE(m_res.ok()) << m_res.error;
    auto i_res =
        w.write_section("tensors.index", kWarpAlign4K,
                        std::span<const std::byte>(
                            reinterpret_cast<const std::byte*>(idx_text.data()), idx_text.size()));
    ASSERT_TRUE(i_res.ok()) << i_res.error;
    auto d_res = w.write_section("drafter/mtp", kWarpAlign2M, sec);
    ASSERT_TRUE(d_res.ok()) << d_res.error;
    auto fin = w.finalize();
    ASSERT_TRUE(fin.ok()) << fin.error;
}

[[nodiscard]] std::vector<double> cpu_rmsnorm(std::span<const double> x, std::span<const double> w,
                                              double eps) {
    double ss = 0.0;
    for (const double v : x) {
        ss += v * v;
    }
    const double inv = 1.0 / std::sqrt((ss / static_cast<double>(x.size())) + eps);
    std::vector<double> out(x.size());
    for (size_t i = 0U; i < x.size(); ++i) {
        out[i] = x[i] * inv * (w.empty() ? 1.0 : w[i]);
    }
    return out;
}

[[nodiscard]] std::vector<double> cpu_linear(std::span<const double> x, const SynthLinearRef& lin) {
    std::vector<double> out(static_cast<size_t>(lin.n), 0.0);
    for (int r = 0; r < lin.n; ++r) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(lin.k);
        for (int c = 0; c < lin.k; ++c) {
            acc += x[static_cast<size_t>(c)] * lin.w_f64[base + static_cast<size_t>(c)];
        }
        out[static_cast<size_t>(r)] = acc;
    }
    return out;
}

void cpu_apply_rope_head(std::span<double> head, int pos, double theta, double partial_factor) {
    const int hd = static_cast<int>(head.size());
    const int half = hd / 2;
    const int rot = static_cast<int>(std::llround(static_cast<double>(half) * partial_factor));
    for (int j = 0; j < rot; ++j) {
        const double inv_freq =
            std::pow(theta, -2.0 * static_cast<double>(j) / static_cast<double>(hd));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double x1 = head[static_cast<size_t>(j)];
        const double x2 = head[static_cast<size_t>(half + j)];
        head[static_cast<size_t>(j)] = (x1 * c) - (x2 * s);
        head[static_cast<size_t>(half + j)] = (x2 * c) + (x1 * s);
    }
}

struct CpuMtpStepRef {
    std::vector<double> pre_proj;
    std::vector<std::vector<double>> layer_outs;
    std::vector<double> final_norm;
    std::vector<double> post_proj;
    std::vector<double> logits;
    int32_t token_id = -1;
};

[[nodiscard]] std::vector<CpuMtpStepRef> run_cpu_mtp_reference(
    const SynthMtpOracle& o, int32_t anchor_tok, std::span<const uint16_t> target_x_norm_bf16,
    int kv_len, int draft_pos, int draft_steps, std::span<const uint16_t> swa_k_bf16,
    std::span<const uint16_t> swa_v_bf16, std::span<const uint16_t> global_v_bf16) {
    // Reconstruct global K on the fly matching Split-D k_eq_v: K[t, h] = rope(V[t, h] * k_norm_w).
    std::vector<double> global_k(static_cast<size_t>(kv_len) * static_cast<size_t>(o.n_global_kv) *
                                 static_cast<size_t>(kGlobalHeadDim));
    for (int t = 0; t < kv_len; ++t) {
        for (int h = 0; h < o.n_global_kv; ++h) {
            const size_t base = ((static_cast<size_t>(t) * static_cast<size_t>(o.n_global_kv)) +
                                 static_cast<size_t>(h)) *
                                static_cast<size_t>(kGlobalHeadDim);
            for (int d = 0; d < kGlobalHeadDim; ++d) {
                global_k[base + static_cast<size_t>(d)] =
                    static_cast<double>(
                        bf16_bits_to_f32(global_v_bf16[base + static_cast<size_t>(d)])) *
                    static_cast<double>(
                        bf16_bits_to_f32(o.global_k_norm_bf16[static_cast<size_t>(d)]));
            }
            cpu_apply_rope_head(
                std::span<double>(global_k.data() + base, static_cast<size_t>(kGlobalHeadDim)), t,
                kGlobalRopeTheta, kGlobalPartialFactor);
        }
    }

    std::vector<CpuMtpStepRef> results(static_cast<size_t>(draft_steps));
    int32_t cur_tok = anchor_tok;
    std::vector<double> cur_h = bf16_to_f64(target_x_norm_bf16);

    for (int step = 0; step < draft_steps; ++step) {
        std::vector<double> concat_in(static_cast<size_t>(o.backbone_hidden * 2));
        const size_t e_base = static_cast<size_t>(cur_tok) * static_cast<size_t>(o.backbone_hidden);
        for (int i = 0; i < o.backbone_hidden; ++i) {
            const float scaled =
                bf16_bits_to_f32(o.embed_bf16[e_base + static_cast<size_t>(i)]) * o.embed_scale;
            concat_in[static_cast<size_t>(i)] =
                static_cast<double>(bf16_bits_to_f32(f32_to_bf16_bits(scaled)));
            concat_in[static_cast<size_t>(o.backbone_hidden + i)] = cur_h[static_cast<size_t>(i)];
        }

        std::vector<double> x = cpu_linear(concat_in, o.pre_proj);
        results[static_cast<size_t>(step)].pre_proj = x;
        results[static_cast<size_t>(step)].layer_outs.resize(static_cast<size_t>(o.num_layers));

        for (int l = 0; l < o.num_layers; ++l) {
            const SynthLayerRef& lr = o.layers[static_cast<size_t>(l)];
            const std::vector<double> xn = cpu_rmsnorm(x, lr.input_norm, kRmsEps);
            std::vector<double> q = cpu_linear(xn, lr.q_proj);

            const double theta = lr.is_global ? kGlobalRopeTheta : kSwaRopeTheta;
            const double pfac = lr.is_global ? kGlobalPartialFactor : kSwaPartialFactor;
            for (int h = 0; h < kNumHeads; ++h) {
                std::span<double> qh(q.data() + (static_cast<size_t>(h) * lr.head_dim),
                                     static_cast<size_t>(lr.head_dim));
                const std::vector<double> qn = cpu_rmsnorm(qh, lr.q_norm, kRmsEps);
                std::copy(qn.begin(), qn.end(), qh.begin());
                cpu_apply_rope_head(qh, draft_pos, theta, pfac);
            }

            const int n_kv = lr.is_global ? o.n_global_kv : kSwaKvHeads;
            const int group = kNumHeads / n_kv;
            const int k_start = lr.is_global ? 0 : std::max(0, draft_pos - kSlidingWindow + 1);
            const int k_end = std::min(draft_pos + 1, kv_len);

            std::vector<double> ctx(static_cast<size_t>(kNumHeads) * lr.head_dim, 0.0);
            for (int h = 0; h < kNumHeads; ++h) {
                const int kvh = h / group;
                const size_t q_base = static_cast<size_t>(h) * static_cast<size_t>(lr.head_dim);
                std::vector<double> scores(static_cast<size_t>(k_end - k_start));
                double max_s = -std::numeric_limits<double>::infinity();
                for (int t = k_start; t < k_end; ++t) {
                    const size_t kv_base = ((static_cast<size_t>(t) * static_cast<size_t>(n_kv)) +
                                            static_cast<size_t>(kvh)) *
                                           static_cast<size_t>(lr.head_dim);
                    double dot = 0.0;
                    for (int d = 0; d < lr.head_dim; ++d) {
                        const double k_val =
                            lr.is_global ? global_k[kv_base + static_cast<size_t>(d)]
                                         : static_cast<double>(bf16_bits_to_f32(
                                               swa_k_bf16[kv_base + static_cast<size_t>(d)]));
                        dot += q[q_base + static_cast<size_t>(d)] * k_val;
                    }
                    scores[static_cast<size_t>(t - k_start)] = dot;
                    max_s = std::max(max_s, dot);
                }
                double sum_e = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                for (int t = k_start; t < k_end; ++t) {
                    const double p = scores[static_cast<size_t>(t - k_start)] / sum_e;
                    const size_t kv_base = ((static_cast<size_t>(t) * static_cast<size_t>(n_kv)) +
                                            static_cast<size_t>(kvh)) *
                                           static_cast<size_t>(lr.head_dim);
                    for (int d = 0; d < lr.head_dim; ++d) {
                        const double v_val = static_cast<double>(bf16_bits_to_f32(
                            lr.is_global ? global_v_bf16[kv_base + static_cast<size_t>(d)]
                                         : swa_v_bf16[kv_base + static_cast<size_t>(d)]));
                        ctx[q_base + static_cast<size_t>(d)] += p * v_val;
                    }
                }
            }

            const std::vector<double> o_out = cpu_linear(ctx, lr.o_proj);
            const std::vector<double> o_norm = cpu_rmsnorm(o_out, lr.post_attn_norm, kRmsEps);
            for (size_t i = 0U; i < x.size(); ++i) {
                x[i] += o_norm[i];
            }

            const std::vector<double> ffn_in = cpu_rmsnorm(x, lr.pre_ffw_norm, kRmsEps);
            const std::vector<double> gu = cpu_linear(ffn_in, lr.gate_up_proj);
            std::vector<double> act(static_cast<size_t>(o.intermediate_size));
            constexpr double kSqrt2OverPi = 0.7978845608028654;
            for (int i = 0; i < o.intermediate_size; ++i) {
                const double g = gu[static_cast<size_t>(i)];
                const double u = gu[static_cast<size_t>(o.intermediate_size + i)];
                const double gelu =
                    0.5 * g * (1.0 + std::tanh(kSqrt2OverPi * (g + (0.044715 * g * g * g))));
                act[static_cast<size_t>(i)] = gelu * u;
            }
            const std::vector<double> dn = cpu_linear(act, lr.down_proj);
            const std::vector<double> dn_norm = cpu_rmsnorm(dn, lr.post_ffw_norm, kRmsEps);
            for (size_t i = 0U; i < x.size(); ++i) {
                x[i] = (x[i] + dn_norm[i]) * lr.layer_scalar;
            }
            results[static_cast<size_t>(step)].layer_outs[static_cast<size_t>(l)] = x;
        }

        const std::vector<double> fn = cpu_rmsnorm(x, o.final_norm, kRmsEps);
        const std::vector<double> pp = cpu_linear(fn, o.post_proj);
        std::vector<double> logits(static_cast<size_t>(o.vocab_size), 0.0);
        int32_t best_id = 0;
        double best_v = -std::numeric_limits<double>::infinity();
        for (int r = 0; r < o.vocab_size; ++r) {
            double acc = 0.0;
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(o.hidden_size);
            for (int c = 0; c < o.hidden_size; ++c) {
                acc += fn[static_cast<size_t>(c)] * o.lm_head_f64[base + static_cast<size_t>(c)];
            }
            logits[static_cast<size_t>(r)] = acc;
            if (acc > best_v) {
                best_v = acc;
                best_id = r;
            }
        }

        results[static_cast<size_t>(step)].final_norm = fn;
        results[static_cast<size_t>(step)].post_proj = pp;
        results[static_cast<size_t>(step)].logits = std::move(logits);
        results[static_cast<size_t>(step)].token_id = best_id;

        cur_tok = best_id;
        cur_h = pp;
    }
    return results;
}

struct PopulatedKvFixture {
    KvArena swa_kv;
    KvArena global_kv;
    attn::AttnLayerConfig swa_cfg{};
    attn::AttnLayerConfig global_cfg{};
    CudaDeviceArena swa_tbl_dev;
    CudaDeviceArena global_tbl_dev;
    int max_swa_blocks = 0;
    int max_global_blocks = 0;
};

void populate_kv_fixture(core::PipelineARuntime& rt, int kv_len, int n_global_kv,
                         std::span<const uint16_t> swa_k_t_h_d,
                         std::span<const uint16_t> swa_v_t_h_d,
                         std::span<const uint16_t> global_v_t_h_d, cudaStream_t stream,
                         PopulatedKvFixture& out) {
    out.swa_cfg = attn::AttnLayerConfig{
        .n_head = kNumHeads,
        .n_kv = kSwaKvHeads,
        .head_dim = kSwaHeadDim,
        .window_size = kSlidingWindow,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 64,
    };
    out.global_cfg = attn::AttnLayerConfig{
        .n_head = kNumHeads,
        .n_kv = n_global_kv,
        .head_dim = kGlobalHeadDim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = attn::kDefaultGlobalSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 64,
    };

    attn::KvBlockGeometry swa_g{};
    attn::KvBlockGeometry glob_g{};
    ASSERT_EQ(attn::compute_kv_block_geometry(out.swa_cfg, swa_g), WARP_OK);
    ASSERT_EQ(attn::compute_kv_block_geometry(out.global_cfg, glob_g), WARP_OK);

    auto swa_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                   KvArenaConfig{.va_capacity_bytes = 16ULL * kMiB,
                                                 .sub_block_bytes = kKvSubBlock64KiB,
                                                 .max_pages = 8U});
    auto glob_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                    KvArenaConfig{.va_capacity_bytes = 16ULL * kMiB,
                                                  .sub_block_bytes = kKvSubBlock64KiB,
                                                  .max_pages = 8U});
    ASSERT_TRUE(swa_res.ok() && glob_res.ok());
    out.swa_kv = std::move(*swa_res.value);
    out.global_kv = std::move(*glob_res.value);

    out.max_swa_blocks = (kv_len + swa_g.block_tokens - 1) / swa_g.block_tokens;
    out.max_global_blocks = (kv_len + glob_g.block_tokens - 1) / glob_g.block_tokens;

    std::vector<uint32_t> h_swa_tbl(static_cast<size_t>(out.max_swa_blocks));
    for (uint32_t& id : h_swa_tbl) {
        auto b = out.swa_kv.acquire_block();
        ASSERT_TRUE(b.ok());
        id = *b.value;
    }
    std::vector<uint32_t> h_glob_tbl(static_cast<size_t>(out.max_global_blocks));
    for (uint32_t& id : h_glob_tbl) {
        auto b = out.global_kv.acquire_block();
        ASSERT_TRUE(b.ok());
        id = *b.value;
    }

    // Sentinel pre-fill entire mapped KV pages so checksum_kv_arena catches stray writes cleanly
    // and compute-sanitizer initcheck sees zero uninitialized page-tail bytes.
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(out.swa_kv.base_va()), 0xA5,
                              out.swa_kv.mapped_pages() * kVmmPageBytes, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(out.global_kv.base_va()), 0xA5,
                              out.global_kv.mapped_pages() * kVmmPageBytes, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    auto st_dev = CudaDeviceArena::allocate(h_swa_tbl.size() * sizeof(uint32_t));
    auto gt_dev = CudaDeviceArena::allocate(h_glob_tbl.size() * sizeof(uint32_t));
    ASSERT_TRUE(st_dev.ok() && gt_dev.ok());
    out.swa_tbl_dev = std::move(*st_dev.value);
    out.global_tbl_dev = std::move(*gt_dev.value);
    upload_on_stream(out.swa_tbl_dev.data(), h_swa_tbl.data(), h_swa_tbl.size() * sizeof(uint32_t),
                     stream);
    upload_on_stream(out.global_tbl_dev.data(), h_glob_tbl.data(),
                     h_glob_tbl.size() * sizeof(uint32_t), stream);

    std::vector<int32_t> h_pos(static_cast<size_t>(kv_len));
    for (int i = 0; i < kv_len; ++i) {
        h_pos[static_cast<size_t>(i)] = i;
    }
    auto d_pos = CudaDeviceArena::allocate(h_pos.size() * sizeof(int32_t));
    auto d_sk = CudaDeviceArena::allocate(swa_k_t_h_d.size() * sizeof(uint16_t));
    auto d_sv = CudaDeviceArena::allocate(swa_v_t_h_d.size() * sizeof(uint16_t));
    auto d_gv = CudaDeviceArena::allocate(global_v_t_h_d.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_pos.ok() && d_sk.ok() && d_sv.ok() && d_gv.ok());
    upload_on_stream(d_pos.value->data(), h_pos.data(), h_pos.size() * sizeof(int32_t), stream);
    upload_on_stream(d_sk.value->data(), swa_k_t_h_d.data(), swa_k_t_h_d.size() * sizeof(uint16_t),
                     stream);
    upload_on_stream(d_sv.value->data(), swa_v_t_h_d.data(), swa_v_t_h_d.size() * sizeof(uint16_t),
                     stream);
    upload_on_stream(d_gv.value->data(), global_v_t_h_d.data(),
                     global_v_t_h_d.size() * sizeof(uint16_t), stream);

    const attn::AttnAppendParams swa_app{
        .k_src = static_cast<const __nv_bfloat16*>(d_sk.value->data()),
        .v_src = static_cast<const __nv_bfloat16*>(d_sv.value->data()),
        .k_row_stride = 0LL,
        .v_row_stride = 0LL,
        .total_rows = kv_len,
        .d_row_to_seq = nullptr,
        .d_positions = static_cast<const int32_t*>(d_pos.value->data()),
        .kv_table =
            attn::AttnKvTableDeviceView{
                .kv_base_va = reinterpret_cast<void*>(out.swa_kv.base_va()),
                .d_block_tables = static_cast<const uint32_t*>(out.swa_tbl_dev.data()),
                .max_logical_blocks_per_seq = out.max_swa_blocks,
                .guard_block_id = out.swa_kv.guard_block_id(),
            },
        .cfg = out.swa_cfg,
    };
    ASSERT_EQ(attn::kv_cache_append_bf16(swa_app, stream), WARP_OK);

    const attn::AttnAppendParams glob_app{
        .k_src = nullptr,
        .v_src = static_cast<const __nv_bfloat16*>(d_gv.value->data()),
        .k_row_stride = 0LL,
        .v_row_stride = 0LL,
        .total_rows = kv_len,
        .d_row_to_seq = nullptr,
        .d_positions = static_cast<const int32_t*>(d_pos.value->data()),
        .kv_table =
            attn::AttnKvTableDeviceView{
                .kv_base_va = reinterpret_cast<void*>(out.global_kv.base_va()),
                .d_block_tables = static_cast<const uint32_t*>(out.global_tbl_dev.data()),
                .max_logical_blocks_per_seq = out.max_global_blocks,
                .guard_block_id = out.global_kv.guard_block_id(),
            },
        .cfg = out.global_cfg,
    };
    ASSERT_EQ(attn::kv_cache_append_bf16(glob_app, stream), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
}

TEST(SpeculativeMtpGpu, SyntheticInt4OracleEagerParityAndToggle) {
    constexpr std::string_view tag = "int4";
    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    ScopedTempDir tmp(tag);
    const auto warp_path = tmp.path / "synth_mtp.warp";
    SynthMtpOracle oracle{};
    write_synthetic_mtp_warp(warp_path, WarpCodec::INT4_SYM_G32, oracle);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    const int kv_len = 24;
    const int draft_pos = kv_len;
    const int32_t anchor_tok = 17;

    std::vector<uint16_t> swa_k(static_cast<size_t>(kv_len) * kSwaKvHeads * kSwaHeadDim);
    std::vector<uint16_t> swa_v(static_cast<size_t>(kv_len) * kSwaKvHeads * kSwaHeadDim);
    std::vector<uint16_t> glob_v(static_cast<size_t>(kv_len) * oracle.n_global_kv * kGlobalHeadDim);
    for (size_t i = 0U; i < swa_k.size(); ++i) {
        swa_k[i] = f32_to_bf16_bits(det_val(4001ULL, i, 0.25F));
        swa_v[i] = f32_to_bf16_bits(det_val(4002ULL, i, 0.25F));
    }
    for (size_t i = 0U; i < glob_v.size(); ++i) {
        glob_v[i] = f32_to_bf16_bits(det_val(4003ULL, i, 0.25F));
    }

    PopulatedKvFixture kv{};
    populate_kv_fixture(*rt, kv_len, oracle.n_global_kv, swa_k, swa_v, glob_v, rt->compute_stream(),
                        kv);

    const uint64_t swa_cksum_before = checksum_kv_arena(kv.swa_kv);
    const uint64_t glob_cksum_before = checksum_kv_arena(kv.global_kv);

    auto d_embed = CudaDeviceArena::allocate(oracle.embed_bf16.size() * sizeof(uint16_t));
    auto d_knorm = CudaDeviceArena::allocate(oracle.global_k_norm_bf16.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_embed.ok() && d_knorm.ok());
    upload_on_stream(d_embed.value->data(), oracle.embed_bf16.data(),
                     oracle.embed_bf16.size() * sizeof(uint16_t), rt->compute_stream());
    upload_on_stream(d_knorm.value->data(), oracle.global_k_norm_bf16.data(),
                     oracle.global_k_norm_bf16.size() * sizeof(uint16_t), rt->compute_stream());

    const UploadedRope swa_rope =
        make_rope_table_gpu(kSwaHeadDim, kSwaHeadDim / 2, kSwaRopeTheta, 256);
    const UploadedRope glob_rope =
        make_rope_table_gpu(kGlobalHeadDim, kGlobalHeadDim / 8, kGlobalRopeTheta, 256);

    const scheduler::TargetFrozenKvViews views{
        .d_embed_table = static_cast<const uint16_t*>(d_embed.value->data()),
        .embed_scale = oracle.embed_scale,
        .vocab_size = oracle.vocab_size,
        .hidden_size = oracle.backbone_hidden,
        .last_swa_group_idx = 39,
        .last_global_group_idx = 7,
        .d_last_global_k_norm_w = static_cast<const uint16_t*>(d_knorm.value->data()),
        .swa_rope_tab = swa_rope.tab,
        .global_rope_tab = glob_rope.tab,
    };

    const Gemma4MtpOptions opts{
        .warp_file = &wf,
        .reservoir = &rt->reservoir(),
        .quiescer = &rt->quiescer(),
        .cublaslt = &rt->cublaslt_executor(),
        .swa_kv_arena = &kv.swa_kv,
        .global_kv_arena = &kv.global_kv,
        .swa_attn_cfg = kv.swa_cfg,
        .global_attn_cfg = kv.global_cfg,
        .target_views = views,
        .sm_count = static_cast<int>(rt->prober_result().sm_count),
        .max_context_tokens = 256,
        .start_enabled = true,
        .cublaslt_pipeline = &rt->cublaslt_pipeline(),
    };

    auto drafter_res = Gemma4MtpDrafter::create(opts);
    ASSERT_TRUE(drafter_res.ok()) << drafter_res.error;
    Gemma4MtpDrafter& drafter = **drafter_res.value;
    EXPECT_TRUE(drafter.is_ready());
    const SectionEntry* sec = wf.find_section("drafter/mtp");
    ASSERT_NE(sec, nullptr);
    const uint64_t expected_vram = round_up_u64(sec->size, kVmmPageBytes);
    EXPECT_EQ(drafter.vram_bytes(), expected_vram);

    std::vector<uint16_t> h_xnorm(static_cast<size_t>(oracle.backbone_hidden));
    for (size_t i = 0U; i < h_xnorm.size(); ++i) {
        h_xnorm[i] = f32_to_bf16_bits(det_val(5001ULL, i, 0.35F));
    }
    auto d_xnorm = CudaDeviceArena::allocate(h_xnorm.size() * sizeof(uint16_t));
    auto d_toks_out = CudaDeviceArena::allocate(kMaxSpecDraftTokens * sizeof(int32_t));
    ASSERT_TRUE(d_xnorm.ok() && d_toks_out.ok());
    upload_on_stream(d_xnorm.value->data(), h_xnorm.data(), h_xnorm.size() * sizeof(uint16_t),
                     rt->compute_stream());

    // Sentinel pre-fill (anti-zeroing contract).
    const std::array<int32_t, kMaxSpecDraftTokens> sentinel_toks{
        static_cast<int32_t>(kSentinelI32), static_cast<int32_t>(kSentinelI32),
        static_cast<int32_t>(kSentinelI32), static_cast<int32_t>(kSentinelI32),
        static_cast<int32_t>(kSentinelI32), static_cast<int32_t>(kSentinelI32),
        static_cast<int32_t>(kSentinelI32),
    };
    upload_on_stream(d_toks_out.value->data(), sentinel_toks.data(),
                     sentinel_toks.size() * sizeof(int32_t), rt->compute_stream());

    const std::vector<CpuMtpStepRef> cpu_refs = run_cpu_mtp_reference(
        oracle, anchor_tok, h_xnorm, kv_len, draft_pos, kMaxSpecDraftTokens, swa_k, swa_v, glob_v);

    // Stage-by-stage trace verification (eager with hooks) against clean-room FP64 oracle.
    int hooks_called = 0;
    MtpTraceHooks hooks{};
    hooks.on_pre_proj = [&](int step, const float* d_pre, int h) {
        std::vector<float> got(static_cast<size_t>(h));
        ASSERT_EQ(cudaMemcpy(got.data(), d_pre, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const auto cos =
            cosine_similarity(cpu_refs[static_cast<size_t>(step)].pre_proj, to_f64(got));
        ASSERT_TRUE(cos.ok());
        EXPECT_GT(*cos.value, 0.999) << tag << " step=" << step << " pre_proj";
        ++hooks_called;
    };
    hooks.on_layer_out = [&](int step, int layer_idx, const float* d_out, int h) {
        std::vector<float> got(static_cast<size_t>(h));
        ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const auto cos = cosine_similarity(
            cpu_refs[static_cast<size_t>(step)].layer_outs[static_cast<size_t>(layer_idx)],
            to_f64(got));
        ASSERT_TRUE(cos.ok());
        EXPECT_GT(*cos.value, 0.995) << tag << " step=" << step << " layer=" << layer_idx;
        ++hooks_called;
    };
    hooks.on_final_norm = [&](int step, const uint16_t* d_fn, int h) {
        std::vector<uint16_t> got(static_cast<size_t>(h));
        ASSERT_EQ(
            cudaMemcpy(got.data(), d_fn, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
        const auto cos =
            cosine_similarity(cpu_refs[static_cast<size_t>(step)].final_norm, bf16_to_f64(got));
        ASSERT_TRUE(cos.ok());
        EXPECT_GT(*cos.value, 0.995) << tag << " step=" << step << " final_norm";
        ++hooks_called;
    };
    hooks.on_post_proj = [&](int step, const uint16_t* d_pp, int e) {
        std::vector<uint16_t> got(static_cast<size_t>(e));
        ASSERT_EQ(
            cudaMemcpy(got.data(), d_pp, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
        const auto cos =
            cosine_similarity(cpu_refs[static_cast<size_t>(step)].post_proj, bf16_to_f64(got));
        ASSERT_TRUE(cos.ok());
        EXPECT_GT(*cos.value, 0.995) << tag << " step=" << step << " post_proj";
        ++hooks_called;
    };

    NeuralDraftRequest req{};
    req.slot_idx = 0;
    req.seq_id = 0;
    req.draft_len = kMaxSpecDraftTokens;
    req.anchor_position = draft_pos;
    req.kv_len_before = kv_len;
    req.anchor_token_id = anchor_tok;
    req.d_target_x_norm = static_cast<const uint16_t*>(d_xnorm.value->data());
    req.kv.d_swa_block_table = static_cast<const uint32_t*>(kv.swa_tbl_dev.data());
    req.kv.d_global_block_table = static_cast<const uint32_t*>(kv.global_tbl_dev.data());
    req.kv.max_swa_blocks_per_seq = kv.max_swa_blocks;
    req.kv.max_global_blocks_per_seq = kv.max_global_blocks;
    req.d_draft_tokens_out = static_cast<int32_t*>(d_toks_out.value->data());
    req.output_draft_probs = true;

    drafter.set_trace_hooks(&hooks);
    NeuralDraftResult eager_res{};
    ASSERT_EQ(drafter.draft_tokens(req, eager_res, rt->compute_stream()), WARP_OK);
    drafter.set_trace_hooks(nullptr);

    EXPECT_FALSE(eager_res.used_cuda_graph);
    EXPECT_EQ(hooks_called, kMaxSpecDraftTokens * (1 + oracle.num_layers + 1 + 1));
    ASSERT_NE(eager_res.d_draft_logits, nullptr);

    std::vector<float> eager_logits(static_cast<size_t>(kMaxSpecDraftTokens) * oracle.vocab_size);
    ASSERT_EQ(cudaMemcpy(eager_logits.data(), eager_res.d_draft_logits,
                         eager_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    std::array<int32_t, kMaxSpecDraftTokens> dev_toks{};
    ASSERT_EQ(cudaMemcpy(dev_toks.data(), d_toks_out.value->data(),
                         dev_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (int step = 0; step < kMaxSpecDraftTokens; ++step) {
        EXPECT_NE(dev_toks[static_cast<size_t>(step)], static_cast<int32_t>(kSentinelI32));
        EXPECT_EQ(dev_toks[static_cast<size_t>(step)],
                  eager_res.proposal.token_ids[static_cast<size_t>(step)]);
        EXPECT_EQ(eager_res.proposal.token_ids[static_cast<size_t>(step)],
                  cpu_refs[static_cast<size_t>(step)].token_id)
            << tag << " step=" << step;

        const std::span<const float> row(eager_logits.data() +
                                             (static_cast<size_t>(step) * oracle.vocab_size),
                                         static_cast<size_t>(oracle.vocab_size));
        const auto cos = cosine_similarity(cpu_refs[static_cast<size_t>(step)].logits, to_f64(row));
        ASSERT_TRUE(cos.ok());
        EXPECT_GT(*cos.value, 0.995) << tag << " step=" << step << " logits";
    }

    // Verify ZERO mutation of target VA_KV.
    EXPECT_EQ(checksum_kv_arena(kv.swa_kv), swa_cksum_before);
    EXPECT_EQ(checksum_kv_arena(kv.global_kv), glob_cksum_before);

    // Verify Eager deterministic repeat bit-exact parity and 0 B CudaGraphsPoolBudget usage.
    const uint64_t budget_before = rt->graphs_budget().reserved_bytes();
    NeuralDraftResult repeat_res{};
    ASSERT_EQ(drafter.draft_tokens(req, repeat_res, rt->compute_stream()), WARP_OK);
    EXPECT_FALSE(repeat_res.used_cuda_graph);
    EXPECT_EQ(rt->graphs_budget().reserved_bytes(), budget_before);

    std::vector<float> repeat_logits(eager_logits.size());
    ASSERT_EQ(cudaMemcpy(repeat_logits.data(), repeat_res.d_draft_logits,
                         repeat_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(eager_res.proposal.token_ids, repeat_res.proposal.token_ids);
    EXPECT_EQ(
        std::memcmp(eager_logits.data(), repeat_logits.data(), eager_logits.size() * sizeof(float)),
        0)
        << tag << " repeated Eager logits must be bit-exact";

    // Also test K=1 and K=4 without output_draft_probs.
    for (const int k_sub : {1, 4}) {
        NeuralDraftRequest sub_req = req;
        sub_req.draft_len = k_sub;
        sub_req.output_draft_probs = false;
        NeuralDraftResult sub_res{};
        ASSERT_EQ(drafter.draft_tokens(sub_req, sub_res, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(sub_res.used_cuda_graph);
        EXPECT_EQ(sub_res.d_draft_logits, nullptr);
        for (int s = 0; s < k_sub; ++s) {
            EXPECT_EQ(sub_res.proposal.token_ids[static_cast<size_t>(s)],
                      eager_res.proposal.token_ids[static_cast<size_t>(s)]);
        }
    }

    // Verify set_enabled(false) -> 0 B VRAM -> set_enabled(true) bit-exact recovery.
    ASSERT_EQ(drafter.set_enabled(false), WARP_OK);
    EXPECT_FALSE(drafter.is_ready());
    EXPECT_EQ(drafter.vram_bytes(), 0ULL);
    EXPECT_EQ(drafter.weight_arena()->mapped_pages(), 0U);
    EXPECT_EQ(rt->graphs_budget().reserved_bytes(), budget_before);

    NeuralDraftResult disabled_res{};
    EXPECT_EQ(drafter.draft_tokens(req, disabled_res, rt->compute_stream()), WARP_ERR_BUSY);

    ASSERT_EQ(drafter.set_enabled(true), WARP_OK);
    EXPECT_TRUE(drafter.is_ready());
    EXPECT_EQ(drafter.vram_bytes(), expected_vram);

    NeuralDraftResult restored_res{};
    ASSERT_EQ(drafter.draft_tokens(req, restored_res, rt->compute_stream()), WARP_OK);
    EXPECT_FALSE(restored_res.used_cuda_graph);
    std::vector<float> restored_logits(eager_logits.size());
    ASSERT_EQ(cudaMemcpy(restored_logits.data(), restored_res.d_draft_logits,
                         restored_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(restored_res.proposal.token_ids, eager_res.proposal.token_ids);
    EXPECT_EQ(std::memcmp(restored_logits.data(), eager_logits.data(),
                          eager_logits.size() * sizeof(float)),
              0)
        << tag << " restored outputs after disable/enable must be bit-exact";

    // Final KV checksum check.
    EXPECT_EQ(checksum_kv_arena(kv.swa_kv), swa_cksum_before);
    EXPECT_EQ(checksum_kv_arena(kv.global_kv), glob_cksum_before);

    // No-op invalidate_graphs() leaves 0 B reserved in graphs budget.
    drafter.invalidate_graphs();
    EXPECT_EQ(rt->graphs_budget().reserved_bytes(), budget_before);
}

TEST(SpeculativeMtpGpu, StartDisabledZeroVramAndNegativeRedControls) {
    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    ScopedTempDir tmp("neg");
    const auto warp_path = tmp.path / "synth_mtp.warp";
    SynthMtpOracle oracle{};
    write_synthetic_mtp_warp(warp_path, WarpCodec::INT4_SYM_G32, oracle);

    // 1. Negative test: .warp missing drafter/mtp section fails cleanly.
    const auto no_drafter_path = tmp.path / "no_drafter.warp";
    {
        auto wr = WarpWriter::create(no_drafter_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(wr.ok());
        const std::string empty_meta = R"({"format_version":1,"arch":"gemma4_unified"})";
        ASSERT_TRUE(wr.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::span<const std::byte>(
                                            reinterpret_cast<const std::byte*>(empty_meta.data()),
                                            empty_meta.size()))
                        .ok());
        ASSERT_TRUE(wr.value->finalize().ok());
    }
    auto no_wf = WarpFile::open(no_drafter_path);
    ASSERT_TRUE(no_wf.ok());

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok());
    const WarpFile& wf = *wf_res.value;

    const int kv_len = 16;
    std::vector<uint16_t> swa_k(static_cast<size_t>(kv_len) * kSwaKvHeads * kSwaHeadDim);
    std::vector<uint16_t> swa_v(swa_k.size());
    std::vector<uint16_t> glob_v(static_cast<size_t>(kv_len) * oracle.n_global_kv * kGlobalHeadDim);
    for (size_t i = 0U; i < swa_k.size(); ++i) {
        swa_k[i] = f32_to_bf16_bits(det_val(7001ULL, i, 0.35F));
        swa_v[i] = f32_to_bf16_bits(det_val(7002ULL, i, 0.35F));
    }
    for (size_t i = 0U; i < glob_v.size(); ++i) {
        glob_v[i] = f32_to_bf16_bits(det_val(7003ULL, i, 0.35F));
    }
    PopulatedKvFixture kv{};
    populate_kv_fixture(*rt, kv_len, oracle.n_global_kv, swa_k, swa_v, glob_v, rt->compute_stream(),
                        kv);

    auto d_embed = CudaDeviceArena::allocate(oracle.embed_bf16.size() * sizeof(uint16_t));
    auto d_knorm = CudaDeviceArena::allocate(oracle.global_k_norm_bf16.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_embed.ok() && d_knorm.ok());
    upload_on_stream(d_embed.value->data(), oracle.embed_bf16.data(),
                     oracle.embed_bf16.size() * sizeof(uint16_t), rt->compute_stream());
    upload_on_stream(d_knorm.value->data(), oracle.global_k_norm_bf16.data(),
                     oracle.global_k_norm_bf16.size() * sizeof(uint16_t), rt->compute_stream());

    const UploadedRope swa_rope =
        make_rope_table_gpu(kSwaHeadDim, kSwaHeadDim / 2, kSwaRopeTheta, 128);
    const UploadedRope glob_rope =
        make_rope_table_gpu(kGlobalHeadDim, kGlobalHeadDim / 8, kGlobalRopeTheta, 128);

    const scheduler::TargetFrozenKvViews views{
        .d_embed_table = static_cast<const uint16_t*>(d_embed.value->data()),
        .embed_scale = oracle.embed_scale,
        .vocab_size = oracle.vocab_size,
        .hidden_size = oracle.backbone_hidden,
        .last_swa_group_idx = 39,
        .last_global_group_idx = 7,
        .d_last_global_k_norm_w = static_cast<const uint16_t*>(d_knorm.value->data()),
        .swa_rope_tab = swa_rope.tab,
        .global_rope_tab = glob_rope.tab,
    };

    Gemma4MtpOptions opts{
        .warp_file = &(*no_wf.value),
        .reservoir = &rt->reservoir(),
        .quiescer = &rt->quiescer(),
        .cublaslt = &rt->cublaslt_executor(),
        .swa_kv_arena = &kv.swa_kv,
        .global_kv_arena = &kv.global_kv,
        .swa_attn_cfg = kv.swa_cfg,
        .global_attn_cfg = kv.global_cfg,
        .target_views = views,
        .sm_count = static_cast<int>(rt->prober_result().sm_count),
        .max_context_tokens = 128,
        .start_enabled = false,
    };
    // Missing section fails cleanly.
    EXPECT_FALSE(Gemma4MtpDrafter::create(opts).ok());

    // 1b. Negative red-control: non-INT4 body codec (FP8) in drafter/mtp MUST be rejected!
    {
        const auto fp8_warp_path = tmp.path / "synth_mtp_fp8_rejected.warp";
        SynthMtpOracle fp8_oracle{};
        write_synthetic_mtp_warp(fp8_warp_path, WarpCodec::FP8, fp8_oracle);
        auto fp8_wf = WarpFile::open(fp8_warp_path);
        ASSERT_TRUE(fp8_wf.ok()) << fp8_wf.error;
        Gemma4MtpOptions fp8_opts = opts;
        fp8_opts.warp_file = &(*fp8_wf.value);
        auto fp8_res = Gemma4MtpDrafter::create(fp8_opts);
        EXPECT_FALSE(fp8_res.ok());
        EXPECT_NE(fp8_res.error.find("INT4_SYM_G32"), std::string::npos) << fp8_res.error;
    }

    // 2. start_enabled = false maps 0 B VRAM (also tests private CublasLtPipelineState fallback
    // when cublaslt_pipeline == nullptr!).
    opts.warp_file = &wf;
    const size_t pages_before = rt->reservoir().in_use_pages();
    auto dr_res = Gemma4MtpDrafter::create(opts);
    ASSERT_TRUE(dr_res.ok()) << dr_res.error;
    Gemma4MtpDrafter& drafter = **dr_res.value;
    EXPECT_FALSE(drafter.is_ready());
    EXPECT_EQ(drafter.vram_bytes(), 0ULL);
    EXPECT_EQ(rt->reservoir().in_use_pages(), pages_before);

    ASSERT_EQ(drafter.set_enabled(true), WARP_OK);
    EXPECT_TRUE(drafter.is_ready());
    EXPECT_GT(drafter.vram_bytes(), 0ULL);

    std::vector<uint16_t> h_xnorm(static_cast<size_t>(oracle.backbone_hidden),
                                  f32_to_bf16_bits(0.2F));
    auto d_xnorm = CudaDeviceArena::allocate(h_xnorm.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_xnorm.ok());
    ASSERT_EQ(cudaMemcpy(d_xnorm.value->data(), h_xnorm.data(), h_xnorm.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    NeuralDraftRequest bad_req{};
    bad_req.draft_len = 0; // invalid
    bad_req.anchor_position = kv_len;
    bad_req.kv_len_before = kv_len;
    bad_req.anchor_token_id = 3;
    bad_req.d_target_x_norm = static_cast<const uint16_t*>(d_xnorm.value->data());
    bad_req.kv.d_swa_block_table = static_cast<const uint32_t*>(kv.swa_tbl_dev.data());
    bad_req.kv.d_global_block_table = static_cast<const uint32_t*>(kv.global_tbl_dev.data());
    bad_req.kv.max_swa_blocks_per_seq = kv.max_swa_blocks;
    bad_req.kv.max_global_blocks_per_seq = kv.max_global_blocks;

    NeuralDraftResult res{};
    EXPECT_EQ(drafter.draft_tokens(bad_req, res, rt->compute_stream()), WARP_ERR_INVALID_ARG);
    bad_req.draft_len = kMaxSpecDraftTokens + 1;
    EXPECT_EQ(drafter.draft_tokens(bad_req, res, rt->compute_stream()), WARP_ERR_INVALID_ARG);
    bad_req.draft_len = 2;
    bad_req.anchor_position = 128; // == max_context_tokens (out of range)
    EXPECT_EQ(drafter.draft_tokens(bad_req, res, rt->compute_stream()), WARP_ERR_INVALID_ARG);

    // 3. Red-control positive check: corrupting anchor_position measurably alters logits vs clean.
    NeuralDraftRequest good_req = bad_req;
    good_req.anchor_position = kv_len;
    good_req.output_draft_probs = true;
    NeuralDraftResult clean_res{};
    ASSERT_EQ(drafter.draft_tokens(good_req, clean_res, rt->compute_stream()), WARP_OK);
    std::vector<float> clean_logits(static_cast<size_t>(good_req.draft_len) * oracle.vocab_size);
    ASSERT_EQ(cudaMemcpy(clean_logits.data(), clean_res.d_draft_logits,
                         clean_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    NeuralDraftRequest wrong_pos_req = good_req;
    wrong_pos_req.anchor_position = kv_len + 17;
    NeuralDraftResult wrong_res{};
    ASSERT_EQ(drafter.draft_tokens(wrong_pos_req, wrong_res, rt->compute_stream()), WARP_OK);
    std::vector<float> wrong_logits(clean_logits.size());
    ASSERT_EQ(cudaMemcpy(wrong_logits.data(), wrong_res.d_draft_logits,
                         wrong_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_NE(
        std::memcmp(clean_logits.data(), wrong_logits.data(), clean_logits.size() * sizeof(float)),
        0)
        << "positive red control: shifted RoPE position must change draft logits";

    // 4. B > 1 draft_batch() with output_draft_probs == true requires distinct non-null
    //    d_draft_logits_out buffers so per-request logits are never overwritten.
    {
        std::array<NeuralDraftRequest, 2U> batch_reqs{good_req, wrong_pos_req};
        std::array<NeuralDraftResult, 2U> batch_outs{};
        EXPECT_EQ(drafter.draft_batch(batch_reqs, batch_outs, rt->compute_stream()),
                  WARP_ERR_INVALID_ARG);

        auto d_out0 = CudaDeviceArena::allocate(clean_logits.size() * sizeof(float));
        auto d_out1 = CudaDeviceArena::allocate(clean_logits.size() * sizeof(float));
        ASSERT_TRUE(d_out0.ok() && d_out1.ok());

        batch_reqs[0].d_draft_logits_out = static_cast<float*>(d_out0.value->data());
        batch_reqs[1].d_draft_logits_out = static_cast<float*>(d_out0.value->data()); // duplicate!
        EXPECT_EQ(drafter.draft_batch(batch_reqs, batch_outs, rt->compute_stream()),
                  WARP_ERR_INVALID_ARG);

        batch_reqs[1].d_draft_logits_out = static_cast<float*>(d_out1.value->data());
        ASSERT_EQ(drafter.draft_batch(batch_reqs, batch_outs, rt->compute_stream()), WARP_OK);
        EXPECT_EQ(batch_outs[0].d_draft_logits, batch_reqs[0].d_draft_logits_out);
        EXPECT_EQ(batch_outs[1].d_draft_logits, batch_reqs[1].d_draft_logits_out);

        std::vector<float> b0_logits(clean_logits.size());
        std::vector<float> b1_logits(clean_logits.size());
        ASSERT_EQ(cudaMemcpy(b0_logits.data(), batch_outs[0].d_draft_logits,
                             b0_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(b1_logits.data(), batch_outs[1].d_draft_logits,
                             b1_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(
            std::memcmp(b0_logits.data(), clean_logits.data(), b0_logits.size() * sizeof(float)),
            0);
        EXPECT_EQ(
            std::memcmp(b1_logits.data(), wrong_logits.data(), b1_logits.size() * sizeof(float)),
            0);
    }
}

// ---- Official HF Golden Trace Helpers (12B & 26B QAT Assistants) ----

[[nodiscard]] std::vector<uint16_t> transpose_h_s_d_to_s_h_d_bf16(std::span<const float> h_s_d_f32,
                                                                  int n_kv, int seq_len, int hd) {
    std::vector<uint16_t> out(static_cast<size_t>(seq_len) * n_kv * hd);
    for (int h = 0; h < n_kv; ++h) {
        for (int s = 0; s < seq_len; ++s) {
            const size_t src_base =
                ((static_cast<size_t>(h) * seq_len) + static_cast<size_t>(s)) * hd;
            const size_t dst_base = ((static_cast<size_t>(s) * n_kv) + static_cast<size_t>(h)) * hd;
            for (int d = 0; d < hd; ++d) {
                out[dst_base + static_cast<size_t>(d)] =
                    f32_to_bf16_bits(h_s_d_f32[src_base + static_cast<size_t>(d)]);
            }
        }
    }
    return out;
}

void run_hf_golden_mtp_parity(std::string_view label, std::string_view trace_subdir,
                              std::string_view target_warp_filename, int backbone_hidden,
                              float embed_scale, int n_global_kv, int target_global_layer) {
    const auto trace_dir = source_root() / ".warp_golden" / trace_subdir;
    const auto target_warp = source_root() / ".warp_golden" / target_warp_filename;
    if (!std::filesystem::is_directory(trace_dir) ||
        !std::filesystem::is_regular_file(target_warp)) {
        GTEST_SKIP() << "missing golden trace or canonical .warp for " << label;
    }

    auto pkg_res = GoldenPackage::open(trace_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto anchor_res = pkg.read_i32("anchor_token_id");
    auto pos_res = pkg.read_i32("draft_position_id");
    auto kv_len_res = pkg.read_i32("kv_len");
    auto ref_toks_res = pkg.read_i32("draft_token_ids");
    auto ref_logits_res = pkg.read_f32("draft_logits");
    auto xnorm_res = pkg.read_f32("target_x_norm");
    auto swa_k_res = pkg.read_f32("target_swa_k");
    auto swa_v_res = pkg.read_f32("target_swa_v");
    auto full_v_res = pkg.read_f32("target_full_v");
    ASSERT_TRUE(anchor_res.ok() && pos_res.ok() && kv_len_res.ok() && ref_toks_res.ok() &&
                ref_logits_res.ok() && xnorm_res.ok() && swa_k_res.ok() && swa_v_res.ok() &&
                full_v_res.ok());

    const int32_t anchor_tok = (*anchor_res.value)[0];
    const int draft_pos = (*pos_res.value)[0];
    const int kv_len = (*kv_len_res.value)[0];
    const int steps = static_cast<int>(ref_toks_res.value->size());
    ASSERT_EQ(steps, kMaxSpecDraftTokens);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    // Load canonical .warp directly (embeddings in PortableMapped pinned RAM + embedded
    // drafter/mtp INT4 section).
    auto twf_res = WarpFile::open(target_warp);
    ASSERT_TRUE(twf_res.ok()) << twf_res.error;
    const WarpFile& twf = *twf_res.value;
    ASSERT_NE(twf.find_section("drafter/mtp"), nullptr)
        << "canonical " << target_warp_filename << " must contain embedded drafter/mtp section";
    auto tidx_res = twf.load_tensor_index();
    ASSERT_TRUE(tidx_res.ok()) << tidx_res.error;

    PinnedLoadOptions pin_opts{};
    pin_opts.register_mode = HostRegisterMode::PortableMapped;
    auto emb_pin_res = PinnedWarpLoader::load_section(twf, "embeddings", pin_opts);
    ASSERT_TRUE(emb_pin_res.ok()) << emb_pin_res.error;
    PinnedWarpArena emb_pin = std::move(*emb_pin_res.value);

    const std::string knorm_name =
        std::format("model.language_model.layers.{}.self_attn.k_norm.weight", target_global_layer);
    const WarpTensorDesc* knorm_desc = tidx_res.value->find(knorm_name);
    const SectionEntry* dense_sec = twf.find_section("dense");
    ASSERT_NE(knorm_desc, nullptr);
    ASSERT_NE(dense_sec, nullptr);
    std::vector<std::byte> knorm_host(static_cast<size_t>(knorm_desc->data_size));
    auto kn_rd =
        twf.read_chunk_into(dense_sec->offset + knorm_desc->data_offset, knorm_desc->data_size,
                            knorm_host.data(), WarpReadMode::BufferedOnly);
    ASSERT_TRUE(kn_rd.ok()) << kn_rd.error;
    auto d_knorm = CudaDeviceArena::allocate(knorm_host.size());
    ASSERT_TRUE(d_knorm.ok());
    upload_on_stream(d_knorm.value->data(), knorm_host.data(), knorm_host.size(),
                     rt->compute_stream());

    const auto swa_k_bf16 =
        transpose_h_s_d_to_s_h_d_bf16(*swa_k_res.value, kSwaKvHeads, kv_len, kSwaHeadDim);
    const auto swa_v_bf16 =
        transpose_h_s_d_to_s_h_d_bf16(*swa_v_res.value, kSwaKvHeads, kv_len, kSwaHeadDim);
    const auto full_v_bf16 =
        transpose_h_s_d_to_s_h_d_bf16(*full_v_res.value, n_global_kv, kv_len, kGlobalHeadDim);

    PopulatedKvFixture kv{};
    populate_kv_fixture(*rt, kv_len, n_global_kv, swa_k_bf16, swa_v_bf16, full_v_bf16,
                        rt->compute_stream(), kv);
    const uint64_t swa_cksum_before = checksum_kv_arena(kv.swa_kv);
    const uint64_t glob_cksum_before = checksum_kv_arena(kv.global_kv);

    const UploadedRope swa_rope =
        make_rope_table_gpu(kSwaHeadDim, kSwaHeadDim / 2, kSwaRopeTheta, 2048);
    const UploadedRope glob_rope =
        make_rope_table_gpu(kGlobalHeadDim, kGlobalHeadDim / 8, kGlobalRopeTheta, 2048);

    const bool is_26b = (target_global_layer == 29);
    const scheduler::TargetFrozenKvViews views{
        .d_embed_table = static_cast<const uint16_t*>(emb_pin.device_ptr()),
        .embed_scale = embed_scale,
        .vocab_size = 262144,
        .hidden_size = backbone_hidden,
        .last_swa_group_idx = is_26b ? 24 : 39,
        .last_global_group_idx = is_26b ? 4 : 7,
        .d_last_global_k_norm_w = static_cast<const uint16_t*>(d_knorm.value->data()),
        .swa_rope_tab = swa_rope.tab,
        .global_rope_tab = glob_rope.tab,
    };

    const Gemma4MtpOptions opts{
        .warp_file = &twf,
        .reservoir = &rt->reservoir(),
        .quiescer = &rt->quiescer(),
        .cublaslt = &rt->cublaslt_executor(),
        .swa_kv_arena = &kv.swa_kv,
        .global_kv_arena = &kv.global_kv,
        .swa_attn_cfg = kv.swa_cfg,
        .global_attn_cfg = kv.global_cfg,
        .target_views = views,
        .sm_count = static_cast<int>(rt->prober_result().sm_count),
        .max_context_tokens = 2048,
        .start_enabled = true,
        .cublaslt_pipeline = &rt->cublaslt_pipeline(),
    };

    auto dr_res = Gemma4MtpDrafter::create(opts);
    ASSERT_TRUE(dr_res.ok()) << dr_res.error;
    Gemma4MtpDrafter& drafter = **dr_res.value;

    std::vector<uint16_t> h_xnorm(xnorm_res.value->size());
    for (size_t i = 0U; i < h_xnorm.size(); ++i) {
        h_xnorm[i] = f32_to_bf16_bits((*xnorm_res.value)[i]);
    }
    auto d_xnorm = CudaDeviceArena::allocate(h_xnorm.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_xnorm.ok());
    ASSERT_EQ(cudaMemcpy(d_xnorm.value->data(), h_xnorm.data(), h_xnorm.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    NeuralDraftRequest req{};
    req.draft_len = kMaxSpecDraftTokens;
    req.anchor_position = draft_pos;
    req.kv_len_before = kv_len;
    req.anchor_token_id = anchor_tok;
    req.d_target_x_norm = static_cast<const uint16_t*>(d_xnorm.value->data());
    req.kv.d_swa_block_table = static_cast<const uint32_t*>(kv.swa_tbl_dev.data());
    req.kv.d_global_block_table = static_cast<const uint32_t*>(kv.global_tbl_dev.data());
    req.kv.max_swa_blocks_per_seq = kv.max_swa_blocks;
    req.kv.max_global_blocks_per_seq = kv.max_global_blocks;
    req.output_draft_probs = true;

    auto step_in_toks_res = pkg.read_i32("step_input_token_ids");
    ASSERT_TRUE(step_in_toks_res.ok());

    // 1. Teacher-forced step-by-step verification across ALL 7 steps (k = 0..6):
    //    eliminates autoregressive near-tie branching and validates every single stage & step.
    for (int step = 0; step < steps; ++step) {
        std::vector<float> step_h_f32;
        if (step == 0) {
            step_h_f32 = *xnorm_res.value;
        } else {
            auto prev_pp = pkg.read_f32(std::format("steps.{}.post_proj_out", step - 1));
            ASSERT_TRUE(prev_pp.ok());
            step_h_f32 = std::move(*prev_pp.value);
        }
        std::vector<uint16_t> step_h_bf16(step_h_f32.size());
        for (size_t i = 0U; i < step_h_f32.size(); ++i) {
            step_h_bf16[i] = f32_to_bf16_bits(step_h_f32[i]);
        }
        upload_on_stream(d_xnorm.value->data(), step_h_bf16.data(),
                         step_h_bf16.size() * sizeof(uint16_t), rt->compute_stream());

        MtpTraceHooks tf_hooks{};
        tf_hooks.on_pre_proj = [&](int /*s*/, const float* d_pre, int h) {
            std::vector<float> got(static_cast<size_t>(h));
            ASSERT_EQ(
                cudaMemcpy(got.data(), d_pre, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
            auto ref = pkg.read_f32(std::format("steps.{}.pre_proj_out", step));
            ASSERT_TRUE(ref.ok());
            EXPECT_GT(compute_cos_f32(*ref.value, got), 0.995)
                << label << " tf step=" << step << " pre_proj";
        };
        tf_hooks.on_layer_out = [&](int /*s*/, int layer_idx, const float* d_out, int h) {
            std::vector<float> got(static_cast<size_t>(h));
            ASSERT_EQ(
                cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
            auto ref = pkg.read_f32(std::format("steps.{}.layers.{}.out", step, layer_idx));
            ASSERT_TRUE(ref.ok());
            EXPECT_GT(compute_cos_f32(*ref.value, got), 0.99)
                << label << " tf step=" << step << " layer=" << layer_idx;
        };
        tf_hooks.on_final_norm = [&](int /*s*/, const uint16_t* d_fn, int h) {
            std::vector<uint16_t> got_bf(static_cast<size_t>(h));
            ASSERT_EQ(cudaMemcpy(got_bf.data(), d_fn, got_bf.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            auto ref = pkg.read_f32(std::format("steps.{}.final_norm_out", step));
            ASSERT_TRUE(ref.ok());
            const auto cos = cosine_similarity(to_f64(*ref.value), bf16_to_f64(got_bf));
            ASSERT_TRUE(cos.ok());
            EXPECT_GT(*cos.value, 0.99) << label << " tf step=" << step << " final_norm";
        };
        tf_hooks.on_post_proj = [&](int /*s*/, const uint16_t* d_pp, int e) {
            std::vector<uint16_t> got_bf(static_cast<size_t>(e));
            ASSERT_EQ(cudaMemcpy(got_bf.data(), d_pp, got_bf.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            auto ref = pkg.read_f32(std::format("steps.{}.post_proj_out", step));
            ASSERT_TRUE(ref.ok());
            const auto cos = cosine_similarity(to_f64(*ref.value), bf16_to_f64(got_bf));
            ASSERT_TRUE(cos.ok());
            EXPECT_GT(*cos.value, 0.99) << label << " tf step=" << step << " post_proj";
        };

        NeuralDraftRequest tf_req = req;
        tf_req.draft_len = 1;
        tf_req.anchor_token_id = (*step_in_toks_res.value)[static_cast<size_t>(step)];
        drafter.set_trace_hooks(&tf_hooks);
        NeuralDraftResult tf_res{};
        ASSERT_EQ(drafter.draft_tokens(tf_req, tf_res, rt->compute_stream()), WARP_OK);
        drafter.set_trace_hooks(nullptr);

        std::vector<float> got_row(262144U);
        ASSERT_EQ(cudaMemcpy(got_row.data(), tf_res.d_draft_logits, got_row.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const std::span<const float> ref_row(
            ref_logits_res.value->data() + (static_cast<size_t>(step) * 262144U), 262144U);
        const double cos = compute_cos_f32(ref_row, got_row);
        const int32_t ref_tok = (*ref_toks_res.value)[static_cast<size_t>(step)];
        const int32_t got_tok = tf_res.proposal.token_ids[0];
        const float ref_top1 = ref_row[static_cast<size_t>(ref_tok)];
        const float ref_got_logit = ref_row[static_cast<size_t>(got_tok)];
        const float margin_gap = ref_top1 - ref_got_logit;
        std::cout << "[MTP Golden TF " << label << "] step=" << step << " cos=" << cos
                  << " ref_tok=" << ref_tok << " got_tok=" << got_tok << " gap=" << margin_gap
                  << "\n";
        EXPECT_GT(cos, 0.995) << label << " tf step=" << step << " draft_logits cosine";
        EXPECT_LE(margin_gap, 0.25F)
            << label << " tf step=" << step << " predicted token must match top-1 or near-tie";
    }

    // 2. Full 7-step autonomous Eager GPU rollout (--repeat 2 bit-exact + 0 B graph budget).
    upload_on_stream(d_xnorm.value->data(), h_xnorm.data(), h_xnorm.size() * sizeof(uint16_t),
                     rt->compute_stream());

    const uint64_t budget_before = rt->graphs_budget().reserved_bytes();
    NeuralDraftResult trace_res{};
    ASSERT_EQ(drafter.draft_tokens(req, trace_res, rt->compute_stream()), WARP_OK);
    EXPECT_FALSE(trace_res.used_cuda_graph);
    EXPECT_EQ(rt->graphs_budget().reserved_bytes(), budget_before);

    std::vector<float> got_logits(static_cast<size_t>(steps) * 262144U);
    ASSERT_EQ(cudaMemcpy(got_logits.data(), trace_res.d_draft_logits,
                         got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (int step = 0; step < steps; ++step) {
        const std::span<const float> ref_row(
            ref_logits_res.value->data() + (static_cast<size_t>(step) * 262144U), 262144U);
        const std::span<const float> got_row(
            got_logits.data() + (static_cast<size_t>(step) * 262144U), 262144U);
        const double cos = compute_cos_f32(ref_row, got_row);
        const int32_t ref_tok = (*ref_toks_res.value)[static_cast<size_t>(step)];
        const int32_t got_tok = trace_res.proposal.token_ids[static_cast<size_t>(step)];
        std::cout << "[MTP Golden Rollout " << label << "] step=" << step << " cos=" << cos
                  << " ref_tok=" << ref_tok << " got_tok=" << got_tok << "\n";
        if (step == 0) {
            EXPECT_GT(cos, 0.998) << label << " step 0 draft_logits cosine";
            EXPECT_EQ(got_tok, ref_tok) << label << " step 0 top-1 draft token";
        }
    }

    // Repeated Eager rollout matches bit-for-bit on real canonical weights.
    NeuralDraftResult repeat_res{};
    ASSERT_EQ(drafter.draft_tokens(req, repeat_res, rt->compute_stream()), WARP_OK);
    EXPECT_FALSE(repeat_res.used_cuda_graph);
    EXPECT_EQ(repeat_res.proposal.token_ids, trace_res.proposal.token_ids);
    std::vector<float> repeat_logits(got_logits.size());
    ASSERT_EQ(cudaMemcpy(repeat_logits.data(), repeat_res.d_draft_logits,
                         repeat_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(
        std::memcmp(got_logits.data(), repeat_logits.data(), got_logits.size() * sizeof(float)), 0)
        << label << " repeated Eager logits must be bit-exact on real HF weights";

    // Stochastic FullDistribution (T = 0.8) on real HF 262K-vocab weights: Eager repeat
    // bit-exact parity + unmutated step-0 draft logits.
    {
        NeuralDraftRequest stoch_req = req;
        stoch_req.draft_len = 2;
        stoch_req.output_draft_probs = true;
        stoch_req.temperature = 0.8F;
        stoch_req.seed = 2026ULL;
        stoch_req.step_idx = 3ULL;

        NeuralDraftResult stoch_r1{};
        ASSERT_EQ(drafter.draft_tokens(stoch_req, stoch_r1, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(stoch_r1.used_cuda_graph);

        NeuralDraftResult stoch_r2{};
        ASSERT_EQ(drafter.draft_tokens(stoch_req, stoch_r2, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(stoch_r2.used_cuda_graph);
        EXPECT_EQ(stoch_r2.proposal.token_ids, stoch_r1.proposal.token_ids);

        std::vector<float> stoch_step0_logits(262144U);
        ASSERT_EQ(cudaMemcpy(stoch_step0_logits.data(), stoch_r2.d_draft_logits,
                             stoch_step0_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(stoch_step0_logits.data(), got_logits.data(),
                              stoch_step0_logits.size() * sizeof(float)),
                  0)
            << label << " stochastic step-0 logits must remain identical to greedy step-0 logits";
    }

    // Zero KV mutation on real HF trace.
    EXPECT_EQ(checksum_kv_arena(kv.swa_kv), swa_cksum_before);
    EXPECT_EQ(checksum_kv_arena(kv.global_kv), glob_cksum_before);

    // Toggle VRAM release + restore.
    const uint64_t mapped_bytes = drafter.vram_bytes();
    ASSERT_GT(mapped_bytes, 0ULL);
    ASSERT_EQ(drafter.set_enabled(false), WARP_OK);
    EXPECT_EQ(drafter.vram_bytes(), 0ULL);
    ASSERT_EQ(drafter.set_enabled(true), WARP_OK);
    EXPECT_EQ(drafter.vram_bytes(), mapped_bytes);
    NeuralDraftResult after_res{};
    ASSERT_EQ(drafter.draft_tokens(req, after_res, rt->compute_stream()), WARP_OK);
    EXPECT_EQ(after_res.proposal.token_ids, trace_res.proposal.token_ids);
}

TEST(SpeculativeMtpGpu, OfficialHfGoldenParity12B) {
    run_hf_golden_mtp_parity("12b", "gemma4_12b_mtp_trace", "gemma4:12b-it-qat-mxfp8.warp", 3840,
                             62.0F, 1, 47);
}

TEST(SpeculativeMtpGpu, OfficialHfGoldenParity26B) {
    run_hf_golden_mtp_parity("26b", "gemma4_26b_mtp_trace", "gemma4:26b-a4b-it-qat.warp", 2816,
                             53.0F, 2, 29);
}

TEST(SpeculativeMtpGpu, Gemma4_12bBackendFinalNormTapAndFrozenKvViews) {
    const auto warp_path = source_root() / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
    if (!std::filesystem::is_regular_file(warp_path)) {
        GTEST_SKIP() << "missing " << warp_path;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    models::gemma4_12b::Gemma4_12bOptions opts{};
    opts.warp_path = warp_path;
    opts.runtime = rt.get();
    opts.scheduler.max_batch = 1;
    opts.scheduler.max_context_tokens = 256;
    opts.scheduler.max_chunk_tokens = 64;
    opts.scheduler.eval_lm_head_micro_batch = 16;

    auto be_res = models::gemma4_12b::Gemma4_12bBackend::create(opts);
    ASSERT_TRUE(be_res.ok()) << be_res.error;
    models::gemma4_12b::Gemma4_12bBackend& backend = **be_res.value;

    const scheduler::TargetFrozenKvViews views = backend.target_frozen_kv_views();
    EXPECT_NE(views.d_embed_table, nullptr);
    EXPECT_FLOAT_EQ(views.embed_scale, 62.0F);
    EXPECT_EQ(views.vocab_size, 262144);
    EXPECT_EQ(views.hidden_size, 3840);
    EXPECT_EQ(views.last_swa_group_idx, 39);
    EXPECT_EQ(views.last_global_group_idx, 7);
    EXPECT_NE(views.d_last_global_k_norm_w, nullptr);
    EXPECT_NE(views.swa_rope_tab.lo, nullptr);
    EXPECT_NE(views.global_rope_tab.lo, nullptr);

    // Allocate 1 block per layer for a single 1-token decode step to test d_final_norm_out_optional.
    const scheduler::BackendAttnGeometry attn_geom = backend.attn_geometry();
    const scheduler::BackendRuntimeRefs rt_refs = backend.runtime_refs();
    attn::KvBlockGeometry swa_g{};
    attn::KvBlockGeometry glob_g{};
    ASSERT_EQ(attn::compute_kv_block_geometry(*attn_geom.swa_attn_config, swa_g), WARP_OK);
    ASSERT_EQ(attn::compute_kv_block_geometry(*attn_geom.global_attn_config, glob_g), WARP_OK);
    const int swa_blocks_per_seq =
        attn_geom.swa_attn_config->ring_capacity_tokens / swa_g.block_tokens;
    const int glob_blocks_per_seq = (256 + glob_g.block_tokens - 1) / glob_g.block_tokens;

    std::vector<uint32_t> h_swa_tbl(static_cast<size_t>(attn_geom.num_swa_layers) *
                                        static_cast<size_t>(swa_blocks_per_seq),
                                    rt_refs.swa_kv_arena->guard_block_id());
    for (int l = 0; l < attn_geom.num_swa_layers; ++l) {
        auto b = rt_refs.swa_kv_arena->acquire_block();
        ASSERT_TRUE(b.ok());
        h_swa_tbl[static_cast<size_t>(l) * static_cast<size_t>(swa_blocks_per_seq)] = *b.value;
    }
    std::vector<uint32_t> h_glob_tbl(static_cast<size_t>(attn_geom.num_global_layers) *
                                         static_cast<size_t>(glob_blocks_per_seq),
                                     rt_refs.global_kv_arena->guard_block_id());
    for (int l = 0; l < attn_geom.num_global_layers; ++l) {
        auto b = rt_refs.global_kv_arena->acquire_block();
        ASSERT_TRUE(b.ok());
        h_glob_tbl[static_cast<size_t>(l) * static_cast<size_t>(glob_blocks_per_seq)] = *b.value;
    }

    auto d_swa_tbl = CudaDeviceArena::allocate(h_swa_tbl.size() * sizeof(uint32_t));
    auto d_glob_tbl = CudaDeviceArena::allocate(h_glob_tbl.size() * sizeof(uint32_t));
    auto d_tok = CudaDeviceArena::allocate(sizeof(int32_t));
    auto d_pos = CudaDeviceArena::allocate(sizeof(int32_t));
    auto d_kvlen = CudaDeviceArena::allocate(sizeof(int32_t));
    auto d_tap_aligned = CudaDeviceArena::allocate(3840U * sizeof(uint16_t));
    auto d_tap_unaligned_slab = CudaDeviceArena::allocate((3840U + 16U) * sizeof(uint16_t));
    auto d_logits_ref = CudaDeviceArena::allocate(262144U * sizeof(float));
    auto d_logits_from_tap = CudaDeviceArena::allocate(262144U * sizeof(float));
    ASSERT_TRUE(d_swa_tbl.ok() && d_glob_tbl.ok() && d_tok.ok() && d_pos.ok() && d_kvlen.ok() &&
                d_tap_aligned.ok() && d_tap_unaligned_slab.ok() && d_logits_ref.ok() &&
                d_logits_from_tap.ok());

    const int32_t tok = 2;
    const int32_t pos = 0;
    const int32_t kvl = 1;
    upload_on_stream(d_swa_tbl.value->data(), h_swa_tbl.data(), h_swa_tbl.size() * sizeof(uint32_t),
                     rt->compute_stream());
    upload_on_stream(d_glob_tbl.value->data(), h_glob_tbl.data(),
                     h_glob_tbl.size() * sizeof(uint32_t), rt->compute_stream());
    upload_on_stream(d_tok.value->data(), &tok, sizeof(int32_t), rt->compute_stream());
    upload_on_stream(d_pos.value->data(), &pos, sizeof(int32_t), rt->compute_stream());
    upload_on_stream(d_kvlen.value->data(), &kvl, sizeof(int32_t), rt->compute_stream());

    // Sentinel pre-fill both tap buffers.
    std::vector<uint16_t> sentinel_bf(3840U, kSentinelU16);
    upload_on_stream(d_tap_aligned.value->data(), sentinel_bf.data(),
                     sentinel_bf.size() * sizeof(uint16_t), rt->compute_stream());
    auto* d_tap_unaligned = static_cast<uint16_t*>(d_tap_unaligned_slab.value->data()) + 8U;
    upload_on_stream(d_tap_unaligned, sentinel_bf.data(), sentinel_bf.size() * sizeof(uint16_t),
                     rt->compute_stream());

    scheduler::DecodeRunArgs dargs{};
    dargs.d_token_ids = static_cast<const int32_t*>(d_tok.value->data());
    dargs.d_positions = static_cast<const int32_t*>(d_pos.value->data());
    dargs.d_kv_lens = static_cast<const int32_t*>(d_kvlen.value->data());
    dargs.d_swa_block_tables = static_cast<const uint32_t*>(d_swa_tbl.value->data());
    dargs.d_global_block_tables = static_cast<const uint32_t*>(d_glob_tbl.value->data());
    dargs.max_swa_blocks_per_seq = swa_blocks_per_seq;
    dargs.max_global_blocks_per_seq = glob_blocks_per_seq;
    dargs.swa_layer_stride_entries = swa_blocks_per_seq;
    dargs.global_layer_stride_entries = glob_blocks_per_seq;
    dargs.total_rows = 1;
    dargs.max_kv_len = 256;
    dargs.d_final_norm_out_optional = static_cast<uint16_t*>(d_tap_aligned.value->data());

    ASSERT_EQ(backend.forward_decode_batch(dargs, static_cast<float*>(d_logits_ref.value->data()),
                                           rt->compute_stream()),
              WARP_OK);
    ASSERT_EQ(backend.forward_lm_head_rows(dargs.d_final_norm_out_optional, 1LL,
                                           static_cast<float*>(d_logits_from_tap.value->data()),
                                           rt->compute_stream()),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(rt->compute_stream()), cudaSuccess);

    std::vector<float> l_ref(262144U);
    std::vector<float> l_tap(262144U);
    ASSERT_EQ(cudaMemcpy(l_ref.data(), d_logits_ref.value->data(), l_ref.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(l_tap.data(), d_logits_from_tap.value->data(),
                         l_tap.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(l_ref.data(), l_tap.data(), l_ref.size() * sizeof(float)), 0)
        << "aligned d_final_norm_out_optional tap must reproduce forward_decode_batch logits "
           "bit-for-bit";

    // Also test non-256B-aligned tap fallback path.
    dargs.d_final_norm_out_optional = d_tap_unaligned;
    ASSERT_EQ(backend.forward_decode_batch(dargs, static_cast<float*>(d_logits_ref.value->data()),
                                           rt->compute_stream()),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(rt->compute_stream()), cudaSuccess);
    std::vector<uint16_t> h_aligned(3840U);
    std::vector<uint16_t> h_unaligned(3840U);
    ASSERT_EQ(cudaMemcpy(h_aligned.data(), d_tap_aligned.value->data(),
                         h_aligned.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_unaligned.data(), d_tap_unaligned, h_unaligned.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(h_aligned, h_unaligned);

    // If the .warp carries drafter/mtp, verify hot-toggle via reconfigure().
    if (backend.neural_drafter() != nullptr) {
        const uint64_t enabled_bytes = backend.memory_stats().vram_drafter_bytes;
        EXPECT_GT(enabled_bytes, 0ULL);
        scheduler::SchedulerConfig off_cfg = opts.scheduler;
        off_cfg.speculative = WARP_SPECULATIVE_DISABLED;
        ASSERT_EQ(backend.reconfigure(off_cfg, rt_refs.swa_kv_arena->max_pages(),
                                      rt_refs.global_kv_arena->max_pages()),
                  WARP_OK);
        EXPECT_EQ(backend.memory_stats().vram_drafter_bytes, 0ULL);
        scheduler::SchedulerConfig on_cfg = opts.scheduler;
        on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
        ASSERT_EQ(backend.reconfigure(on_cfg, rt_refs.swa_kv_arena->max_pages(),
                                      rt_refs.global_kv_arena->max_pages()),
                  WARP_OK);
        EXPECT_EQ(backend.memory_stats().vram_drafter_bytes, enabled_bytes);
    }
}

TEST(SpeculativeMtpGpu, StochasticFullDistributionSamplingAndVerifierLosslessness) {
    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    ScopedTempDir tmp("stoch_full_dist");
    const auto warp_path = tmp.path / "synth_mtp_stoch.warp";
    SynthMtpOracle oracle{};
    write_synthetic_mtp_warp(warp_path, WarpCodec::INT4_SYM_G32, oracle);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    const int kv_len = 16;
    const int draft_pos = kv_len;
    const int32_t anchor_tok = 19;

    std::vector<uint16_t> swa_k(static_cast<size_t>(kv_len) * kSwaKvHeads * kSwaHeadDim);
    std::vector<uint16_t> swa_v(swa_k.size());
    std::vector<uint16_t> glob_v(static_cast<size_t>(kv_len) * oracle.n_global_kv * kGlobalHeadDim);
    for (size_t i = 0U; i < swa_k.size(); ++i) {
        swa_k[i] = f32_to_bf16_bits(det_val(8001ULL, i, 0.25F));
        swa_v[i] = f32_to_bf16_bits(det_val(8002ULL, i, 0.25F));
    }
    for (size_t i = 0U; i < glob_v.size(); ++i) {
        glob_v[i] = f32_to_bf16_bits(det_val(8003ULL, i, 0.25F));
    }
    PopulatedKvFixture kv{};
    populate_kv_fixture(*rt, kv_len, oracle.n_global_kv, swa_k, swa_v, glob_v, rt->compute_stream(),
                        kv);

    auto d_embed = CudaDeviceArena::allocate(oracle.embed_bf16.size() * sizeof(uint16_t));
    auto d_knorm = CudaDeviceArena::allocate(oracle.global_k_norm_bf16.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_embed.ok() && d_knorm.ok());
    upload_on_stream(d_embed.value->data(), oracle.embed_bf16.data(),
                     oracle.embed_bf16.size() * sizeof(uint16_t), rt->compute_stream());
    upload_on_stream(d_knorm.value->data(), oracle.global_k_norm_bf16.data(),
                     oracle.global_k_norm_bf16.size() * sizeof(uint16_t), rt->compute_stream());

    const UploadedRope swa_rope =
        make_rope_table_gpu(kSwaHeadDim, kSwaHeadDim / 2, kSwaRopeTheta, 128);
    const UploadedRope glob_rope =
        make_rope_table_gpu(kGlobalHeadDim, kGlobalHeadDim / 8, kGlobalRopeTheta, 128);

    const scheduler::TargetFrozenKvViews views{
        .d_embed_table = static_cast<const uint16_t*>(d_embed.value->data()),
        .embed_scale = oracle.embed_scale,
        .vocab_size = oracle.vocab_size,
        .hidden_size = oracle.backbone_hidden,
        .last_swa_group_idx = 39,
        .last_global_group_idx = 7,
        .d_last_global_k_norm_w = static_cast<const uint16_t*>(d_knorm.value->data()),
        .swa_rope_tab = swa_rope.tab,
        .global_rope_tab = glob_rope.tab,
    };

    const Gemma4MtpOptions opts{
        .warp_file = &wf,
        .reservoir = &rt->reservoir(),
        .quiescer = &rt->quiescer(),
        .cublaslt = &rt->cublaslt_executor(),
        .swa_kv_arena = &kv.swa_kv,
        .global_kv_arena = &kv.global_kv,
        .swa_attn_cfg = kv.swa_cfg,
        .global_attn_cfg = kv.global_cfg,
        .target_views = views,
        .sm_count = static_cast<int>(rt->prober_result().sm_count),
        .max_context_tokens = 128,
        .start_enabled = true,
        .cublaslt_pipeline = &rt->cublaslt_pipeline(),
    };

    auto dr_res = Gemma4MtpDrafter::create(opts);
    ASSERT_TRUE(dr_res.ok()) << dr_res.error;
    Gemma4MtpDrafter& drafter = **dr_res.value;

    std::vector<uint16_t> h_xnorm(static_cast<size_t>(oracle.backbone_hidden));
    for (size_t i = 0U; i < h_xnorm.size(); ++i) {
        h_xnorm[i] = f32_to_bf16_bits(det_val(8005ULL, i, 0.45F));
    }
    auto d_xnorm = CudaDeviceArena::allocate(h_xnorm.size() * sizeof(uint16_t));
    ASSERT_TRUE(d_xnorm.ok());
    upload_on_stream(d_xnorm.value->data(), h_xnorm.data(), h_xnorm.size() * sizeof(uint16_t),
                     rt->compute_stream());

    NeuralDraftRequest base_req{};
    base_req.draft_len = 1;
    base_req.anchor_position = draft_pos;
    base_req.kv_len_before = kv_len;
    base_req.anchor_token_id = anchor_tok;
    base_req.d_target_x_norm = static_cast<const uint16_t*>(d_xnorm.value->data());
    base_req.kv.d_swa_block_table = static_cast<const uint32_t*>(kv.swa_tbl_dev.data());
    base_req.kv.d_global_block_table = static_cast<const uint32_t*>(kv.global_tbl_dev.data());
    base_req.kv.max_swa_blocks_per_seq = kv.max_swa_blocks;
    base_req.kv.max_global_blocks_per_seq = kv.max_global_blocks;
    base_req.output_draft_probs = true;

    // 1. Negative temperature / NaN rejected cleanly.
    {
        NeuralDraftRequest bad = base_req;
        bad.temperature = -0.5F;
        NeuralDraftResult bad_res{};
        EXPECT_EQ(drafter.draft_tokens(bad, bad_res, rt->compute_stream()), WARP_ERR_INVALID_ARG);
        bad.temperature = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(drafter.draft_tokens(bad, bad_res, rt->compute_stream()), WARP_ERR_INVALID_ARG);
    }

    // 2. Capture greedy baseline step-0 logits & argmax.
    NeuralDraftResult greedy_res{};
    ASSERT_EQ(drafter.draft_tokens(base_req, greedy_res, rt->compute_stream()), WARP_OK);
    const int32_t greedy_tok = greedy_res.proposal.token_ids[0];
    std::vector<float> step0_logits(static_cast<size_t>(oracle.vocab_size));
    ASSERT_EQ(cudaMemcpy(step0_logits.data(), greedy_res.d_draft_logits,
                         step0_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    // 3. Eager --repeat 2 bit-exact parity for multi-step stochastic drafting (T = 0.8).
    constexpr float kTemp = 0.8F;
    {
        NeuralDraftRequest s4 = base_req;
        s4.draft_len = 4;
        s4.temperature = kTemp;
        s4.seed = 2026ULL;
        s4.step_idx = 7ULL;

        NeuralDraftResult eager_s4{};
        ASSERT_EQ(drafter.draft_tokens(s4, eager_s4, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(eager_s4.used_cuda_graph);
        std::vector<float> eager_s4_logits(4U * static_cast<size_t>(oracle.vocab_size));
        ASSERT_EQ(cudaMemcpy(eager_s4_logits.data(), eager_s4.d_draft_logits,
                             eager_s4_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        NeuralDraftResult repeat_s4{};
        ASSERT_EQ(drafter.draft_tokens(s4, repeat_s4, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(repeat_s4.used_cuda_graph);
        std::vector<float> repeat_s4_logits(eager_s4_logits.size());
        ASSERT_EQ(cudaMemcpy(repeat_s4_logits.data(), repeat_s4.d_draft_logits,
                             repeat_s4_logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        EXPECT_EQ(repeat_s4.proposal.token_ids, eager_s4.proposal.token_ids);
        EXPECT_EQ(std::memcmp(repeat_s4_logits.data(), eager_s4_logits.data(),
                              repeat_s4_logits.size() * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(repeat_s4_logits.data(), step0_logits.data(),
                              step0_logits.size() * sizeof(float)),
                  0)
            << "stochastic sampling must leave step-0 logits untouched";
    }

    // 4. Monte Carlo verification of Gemma4MtpDrafter draws ~ softmax(step0_logits / 0.8).
    std::vector<double> expected_q(static_cast<size_t>(oracle.vocab_size), 0.0);
    {
        double max_z = -std::numeric_limits<double>::infinity();
        for (const float v : step0_logits) {
            max_z = std::max(max_z, static_cast<double>(v) / static_cast<double>(kTemp));
        }
        double sum_q = 0.0;
        for (size_t i = 0U; i < expected_q.size(); ++i) {
            expected_q[i] = std::exp(
                (static_cast<double>(step0_logits[i]) / static_cast<double>(kTemp)) - max_z);
            sum_q += expected_q[i];
        }
        for (double& p : expected_q) {
            p /= sum_q;
        }
    }

    constexpr int kTrials = 2048;
    constexpr int kNumBins = 8;
    std::array<uint64_t, kNumBins> emp_bins{};
    std::array<double, kNumBins> exp_bins{};
    for (int v = 0; v < oracle.vocab_size; ++v) {
        exp_bins[static_cast<size_t>((v * kNumBins) / oracle.vocab_size)] +=
            expected_q[static_cast<size_t>(v)];
    }

    std::vector<int32_t> drawn_tokens(static_cast<size_t>(kTrials), -1);
    std::unordered_set<int32_t> unique_draws;
    uint64_t greedy_hits = 0ULL;
    const float* d_step0_draft_logits = nullptr;

    for (int t = 0; t < kTrials; ++t) {
        NeuralDraftRequest s_req = base_req;
        s_req.draft_len = 1;
        s_req.temperature = kTemp;
        s_req.seed = 2026ULL;
        s_req.step_idx = static_cast<uint64_t>(t);
        NeuralDraftResult s_res{};
        ASSERT_EQ(drafter.draft_tokens(s_req, s_res, rt->compute_stream()), WARP_OK);
        EXPECT_FALSE(s_res.used_cuda_graph);
        d_step0_draft_logits = s_res.d_draft_logits;
        const int32_t tok = s_res.proposal.token_ids[0];
        ASSERT_GE(tok, 0);
        ASSERT_LT(tok, oracle.vocab_size);
        drawn_tokens[static_cast<size_t>(t)] = tok;
        unique_draws.insert(tok);
        if (tok == greedy_tok) {
            ++greedy_hits;
        }
        ++emp_bins[static_cast<size_t>((tok * kNumBins) / oracle.vocab_size)];
    }

    // Must be genuinely stochastic (not collapsed to greedy!).
    EXPECT_GE(unique_draws.size(), 16U) << "drafter collapsed to near-greedy draws";
    EXPECT_LT(greedy_hits, static_cast<uint64_t>(kTrials / 2))
        << "drafter collapsed onto greedy argmax token";

    double draft_tvd = 0.0;
    double draft_chi2 = 0.0;
    for (int b = 0; b < kNumBins; ++b) {
        const double emp_p =
            static_cast<double>(emp_bins[static_cast<size_t>(b)]) / static_cast<double>(kTrials);
        draft_tvd += 0.5 * std::abs(emp_p - exp_bins[static_cast<size_t>(b)]);
        const double exp_cnt = exp_bins[static_cast<size_t>(b)] * static_cast<double>(kTrials);
        if (exp_cnt > 0.0) {
            const double diff = static_cast<double>(emp_bins[static_cast<size_t>(b)]) - exp_cnt;
            draft_chi2 += (diff * diff) / exp_cnt;
        }
    }
    std::cout << "[MTP Stochastic Draft T=0.8] unique=" << unique_draws.size()
              << " greedy_hits=" << greedy_hits << "/" << kTrials << " tvd=" << draft_tvd
              << " chi2=" << draft_chi2 << "\n";
    EXPECT_LT(draft_tvd, 0.04);
    EXPECT_LT(draft_chi2, 24.0);

    // 5. Feed real Gemma4MtpDrafter draws + d_draft_logits into speculative_verify_and_resample_f32
    //    (FullDistribution) and verify lossless target recovery!
    std::vector<float> h_target_logits(static_cast<size_t>(oracle.vocab_size), -4.0F);
    const std::array<int32_t, 8U> hot_ids = {3, 17, 64, 129, 200, 311, 405, 501};
    const std::array<float, 8U> hot_vals = {2.6F, 2.2F, 1.9F, 1.7F, 1.5F, 1.2F, 1.0F, 0.8F};
    for (size_t i = 0U; i < hot_ids.size(); ++i) {
        h_target_logits[static_cast<size_t>(hot_ids[i])] = hot_vals[i];
    }

    std::vector<double> target_p(static_cast<size_t>(oracle.vocab_size), 0.0);
    {
        double max_p = -std::numeric_limits<double>::infinity();
        for (const float v : h_target_logits) {
            max_p = std::max(max_p, static_cast<double>(v) / static_cast<double>(kTemp));
        }
        double sum_p = 0.0;
        for (size_t i = 0U; i < target_p.size(); ++i) {
            target_p[i] = std::exp(
                (static_cast<double>(h_target_logits[i]) / static_cast<double>(kTemp)) - max_p);
            sum_p += target_p[i];
        }
        for (double& p : target_p) {
            p /= sum_p;
        }
    }

    constexpr int kVerifyBatch = 256;
    std::vector<float> h_target_batch(static_cast<size_t>(kVerifyBatch * oracle.vocab_size));
    for (int r = 0; r < kVerifyBatch; ++r) {
        std::copy(h_target_logits.begin(), h_target_logits.end(),
                  h_target_batch.begin() + static_cast<ptrdiff_t>(r * oracle.vocab_size));
    }
    auto d_target_logits = CudaDeviceArena::allocate(h_target_batch.size() * sizeof(float));
    auto d_verify_params =
        CudaDeviceArena::allocate(kVerifyBatch * sizeof(sampling::SpecVerifyRowParams));
    auto d_verify_out =
        CudaDeviceArena::allocate(kVerifyBatch * sizeof(sampling::SpecVerifyRowOutput));
    auto d_verify_scratch =
        CudaDeviceArena::allocate(sampling::sampling_scratch_bytes(kVerifyBatch));
    ASSERT_TRUE(d_target_logits.ok() && d_verify_params.ok() && d_verify_out.ok() &&
                d_verify_scratch.ok());

    std::array<uint64_t, 9U> verified_bins{};
    std::array<double, 9U> target_bins{};
    for (int v = 0; v < oracle.vocab_size; ++v) {
        size_t bin = 8U;
        for (size_t i = 0U; i < hot_ids.size(); ++i) {
            if (hot_ids[i] == v) {
                bin = i;
                break;
            }
        }
        target_bins[bin] += target_p[static_cast<size_t>(v)];
    }

    std::vector<sampling::SpecVerifyRowParams> h_vparams(kVerifyBatch);
    std::vector<sampling::SpecVerifyRowOutput> h_vout(kVerifyBatch);
    for (int base = 0; base < kTrials; base += kVerifyBatch) {
        upload_on_stream(d_target_logits.value->data(), h_target_batch.data(),
                         h_target_batch.size() * sizeof(float), rt->compute_stream());
        for (int r = 0; r < kVerifyBatch; ++r) {
            auto& vp = h_vparams[static_cast<size_t>(r)];
            vp = sampling::SpecVerifyRowParams{};
            vp.sample_params.temperature = kTemp;
            vp.sample_params.top_p = 1.0F;
            vp.sample_params.seed = 9090ULL;
            vp.sample_params.step_idx = static_cast<uint64_t>(base + r);
            vp.draft_token_id = drawn_tokens[static_cast<size_t>(base + r)];
            vp.d_draft_logits = d_step0_draft_logits;
            vp.draft_temperature = kTemp;
            vp.reject_mode = static_cast<uint8_t>(sampling::SpecRejectMode::FullDistribution);
        }
        upload_on_stream(d_verify_params.value->data(), h_vparams.data(),
                         h_vparams.size() * sizeof(sampling::SpecVerifyRowParams),
                         rt->compute_stream());
        {
            const PdlScope pdl_scope;
            ASSERT_EQ(sampling::speculative_verify_and_resample_f32(
                          static_cast<float*>(d_target_logits.value->data()),
                          static_cast<const sampling::SpecVerifyRowParams*>(
                              d_verify_params.value->data()),
                          nullptr,
                          static_cast<sampling::SpecVerifyRowOutput*>(d_verify_out.value->data()),
                          d_verify_scratch.value->data(), d_verify_scratch.value->size(),
                          kVerifyBatch, oracle.vocab_size, 0U, 0.0F, rt->compute_stream()),
                      WARP_OK);
        }
        ASSERT_EQ(cudaMemcpyAsync(h_vout.data(), d_verify_out.value->data(),
                                  h_vout.size() * sizeof(sampling::SpecVerifyRowOutput),
                                  cudaMemcpyDeviceToHost, rt->compute_stream()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(rt->compute_stream()), cudaSuccess);

        for (int r = 0; r < kVerifyBatch; ++r) {
            const int32_t tok = h_vout[static_cast<size_t>(r)].token_result.sampled_id;
            ASSERT_GE(tok, 0);
            ASSERT_LT(tok, oracle.vocab_size);
            size_t bin = 8U;
            for (size_t i = 0U; i < hot_ids.size(); ++i) {
                if (hot_ids[i] == tok) {
                    bin = i;
                    break;
                }
            }
            ++verified_bins[bin];
        }
    }

    double ver_tvd = 0.0;
    double ver_chi2 = 0.0;
    for (size_t b = 0U; b < 9U; ++b) {
        const double emp_p = static_cast<double>(verified_bins[b]) / static_cast<double>(kTrials);
        ver_tvd += 0.5 * std::abs(emp_p - target_bins[b]);
        const double exp_cnt = target_bins[b] * static_cast<double>(kTrials);
        if (exp_cnt > 0.0) {
            const double diff = static_cast<double>(verified_bins[b]) - exp_cnt;
            ver_chi2 += (diff * diff) / exp_cnt;
        }
    }
    std::cout << "[MTP FullDist Lossless Verify] tvd=" << ver_tvd << " chi2=" << ver_chi2 << "\n";
    EXPECT_LT(ver_tvd, 0.04);
    EXPECT_LT(ver_chi2, 26.0);
}

} // namespace
} // namespace warp::speculative::mtp
