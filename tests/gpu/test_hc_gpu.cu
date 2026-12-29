#include "warp/cublaslt_executor.hpp"
#include "warp/hc/hc.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace warp::hc {
namespace {

constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kSentinelByte = 0xA5;

struct GpuBuf {
    std::byte* ptr = nullptr;
    size_t bytes = 0U;

    explicit GpuBuf(size_t n_bytes) : bytes(n_bytes) {
        if (n_bytes > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n_bytes), cudaSuccess);
            ptr = static_cast<std::byte*>(raw);
        }
    }
    ~GpuBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&&) = delete;
    GpuBuf& operator=(GpuBuf&&) = delete;

    void upload(const void* src, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(ptr, src, n_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        // Transfers <= 64 KiB from pageable host memory return before stream 0 DMA completes;
        // sync stream 0 so subsequent kernels on cudaStreamNonBlocking see the uploaded bytes.
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
    void download(void* dst, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(dst, ptr, n_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    }
    void download_slice(size_t byte_offset, void* dst, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(dst, ptr + byte_offset, n_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    }
    void fill_sentinel(cudaStream_t stream) const {
        if (bytes > 0U) {
            ASSERT_EQ(cudaMemsetAsync(ptr, kSentinelByte, bytes, stream), cudaSuccess);
        }
    }

    template <typename T> [[nodiscard]] T* as() const noexcept { return reinterpret_cast<T*>(ptr); }
};

struct GpuStream {
    cudaStream_t handle = nullptr;

    GpuStream() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~GpuStream() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }

    GpuStream(const GpuStream&) = delete;
    GpuStream& operator=(const GpuStream&) = delete;
    GpuStream(GpuStream&&) = delete;
    GpuStream& operator=(GpuStream&&) = delete;
};

[[nodiscard]] uint32_t next_rng(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_signed(uint32_t& state, float scale) noexcept {
    return ((static_cast<float>(next_rng(state) & 0xFFFFU) / 32768.0F) - 1.0F) * scale;
}

[[nodiscard]] double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

[[nodiscard]] double silu_f64(double x) noexcept {
    return x * sigmoid_f64(x);
}

// Deterministic per-(t, d) value that never repeats across 131,072 tokens, so any 32-bit offset
// overflow or 2048-token aliasing immediately corrupts boundary tokens.
__host__ __device__ __forceinline__ float synthetic_embed_val(int64_t t, uint32_t d) noexcept {
    const uint64_t h =
        (static_cast<uint64_t>(t) * 2654435761ULL) ^ (static_cast<uint64_t>(d) * 40503ULL);
    const uint32_t mixed = static_cast<uint32_t>((h ^ (h >> 16U)) & 0xFFFFU);
    return ((static_cast<float>(mixed) / 32768.0F) - 1.0F) * 0.75F;
}

__host__ __device__ __forceinline__ float synthetic_sublayer_val(int64_t t, uint32_t d) noexcept {
    const uint64_t h =
        (static_cast<uint64_t>(t) * 2246822519ULL) ^ (static_cast<uint64_t>(d) * 3266489917ULL);
    const uint32_t mixed = static_cast<uint32_t>((h ^ (h >> 15U)) & 0xFFFFU);
    return ((static_cast<float>(mixed) / 32768.0F) - 1.0F) * 0.45F;
}

__host__ __device__ __forceinline__ float synthetic_inj_val(int64_t t, uint32_t s) noexcept {
    const uint32_t mixed =
        static_cast<uint32_t>(((static_cast<uint64_t>(t) * 131ULL) + (s * 997ULL)) & 0x3FFU);
    return 0.25F + (static_cast<float>(mixed) / 1024.0F);
}

__global__ void test_fill_long_seq_inputs_kernel(__nv_bfloat16* embed_out,
                                                 __nv_bfloat16* sublayer_out, float* prev_inj_out,
                                                 int64_t num_tokens, uint32_t hc_count,
                                                 uint32_t hidden_size) {
    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
         t += static_cast<int64_t>(gridDim.x)) {
        for (uint32_t d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            const int64_t idx = (t * hidden_i64) + static_cast<int64_t>(d);
            embed_out[idx] = __float2bfloat16_rn(synthetic_embed_val(t, d));
            sublayer_out[idx] = __float2bfloat16_rn(synthetic_sublayer_val(t, d));
        }
        if (threadIdx.x < hc_count) {
            prev_inj_out[(t * hc_i64) + static_cast<int64_t>(threadIdx.x)] =
                synthetic_inj_val(t, threadIdx.x);
        }
    }
}

__global__ void test_set_i32_kernel(int32_t* dst, int32_t val) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *dst = val;
    }
}

struct HostHcWeights {
    CublasLtPrecision precision = CublasLtPrecision::BF16;
    uint32_t hc_count = 4U;
    uint32_t hidden_size = 2048U;
    uint32_t hc_lowrank = 256U;
    bool has_inject = true;
    bool fp8_unit_scale = false;

    std::vector<__nv_bfloat16> norm_w;
    std::vector<__nv_bfloat16> inject_w;

    // Raw device weight payloads and scales.
    std::vector<std::byte> down_raw;
    std::vector<std::byte> up_raw;
    std::vector<std::byte> down_scales_raw;
    std::vector<std::byte> up_scales_raw;

    // Exact dequantized FP64 weights for clean-room oracle.
    std::vector<double> down_f64;
    std::vector<double> up_f64;

    std::unique_ptr<GpuBuf> d_norm_w;
    std::unique_ptr<GpuBuf> d_down;
    std::unique_ptr<GpuBuf> d_down_scales;
    std::unique_ptr<GpuBuf> d_up;
    std::unique_ptr<GpuBuf> d_up_scales;
    std::unique_ptr<GpuBuf> d_inject_w;

    [[nodiscard]] HcWeights view() const noexcept {
        return HcWeights{
            .norm_weight = d_norm_w->as<const __nv_bfloat16>(),
            .input_mix_weight_down = d_down->ptr,
            .input_mix_weight_down_scales =
                (d_down_scales != nullptr) ? d_down_scales->ptr : nullptr,
            .input_mix_weight_up = d_up->ptr,
            .input_mix_weight_up_scales = (d_up_scales != nullptr) ? d_up_scales->ptr : nullptr,
            .block_inject_weight = (has_inject && d_inject_w != nullptr)
                                       ? d_inject_w->as<const __nv_bfloat16>()
                                       : nullptr,
            .mix_proj_precision = precision,
        };
    }
};

void build_matrix_payload(CublasLtPrecision precision, uint64_t rows, uint64_t cols,
                          bool fp8_unit_scale, uint32_t& rng, std::vector<std::byte>& raw,
                          std::vector<std::byte>& scales_raw, std::vector<double>& exact_f64) {
    const float std_scale = 1.0F / std::sqrt(static_cast<float>(cols));
    exact_f64.assign(static_cast<size_t>(rows * cols), 0.0);

    if (precision == CublasLtPrecision::BF16) {
        raw.resize(static_cast<size_t>(rows * cols) * sizeof(__nv_bfloat16));
        scales_raw.clear();
        auto* dst = reinterpret_cast<__nv_bfloat16*>(raw.data());
        for (size_t i = 0U; i < exact_f64.size(); ++i) {
            const __nv_bfloat16 v = __float2bfloat16_rn(rand_signed(rng, std_scale * 2.0F));
            dst[i] = v;
            exact_f64[i] = static_cast<double>(__bfloat162float(v));
        }
        return;
    }

    // FP8 E4M3 codes + optional per-tensor FP32 scale.
    raw.resize(static_cast<size_t>(rows * cols));
    const float s_w = fp8_unit_scale ? 1.0F : (std_scale * 1.75F);
    if (fp8_unit_scale) {
        scales_raw.clear();
    } else {
        scales_raw.resize(sizeof(float));
        std::memcpy(scales_raw.data(), &s_w, sizeof(float));
    }
    for (size_t i = 0U; i < exact_f64.size(); ++i) {
        const float raw_val = rand_signed(rng, fp8_unit_scale ? (std_scale * 2.0F) : 1.5F);
        const __nv_fp8_e4m3 q(raw_val);
        raw[i] = static_cast<std::byte>(q.__x);
        exact_f64[i] = static_cast<double>(static_cast<float>(q)) * static_cast<double>(s_w);
    }
}

HostHcWeights make_host_hc_weights(const HcConfig& cfg, CublasLtPrecision precision,
                                   bool has_inject, bool fp8_unit_scale, uint32_t& rng) {
    HostHcWeights w{};
    w.precision = precision;
    w.hc_count = cfg.hc_count;
    w.hidden_size = cfg.hidden_size;
    w.hc_lowrank = cfg.hc_lowrank;
    w.has_inject = has_inject;
    w.fp8_unit_scale = fp8_unit_scale;

    const uint64_t hc_hidden =
        static_cast<uint64_t>(cfg.hc_count) * static_cast<uint64_t>(cfg.hidden_size);
    w.norm_w.resize(static_cast<size_t>(hc_hidden));
    for (auto& v : w.norm_w) {
        v = __float2bfloat16_rn(rand_signed(rng, 0.35F) + 0.05F);
    }

    build_matrix_payload(precision, cfg.hc_lowrank, hc_hidden, fp8_unit_scale, rng, w.down_raw,
                         w.down_scales_raw, w.down_f64);
    build_matrix_payload(precision, hc_hidden, cfg.hc_lowrank, fp8_unit_scale, rng, w.up_raw,
                         w.up_scales_raw, w.up_f64);

    if (has_inject) {
        const float s_inj = 1.0F / std::sqrt(static_cast<float>(hc_hidden));
        w.inject_w.resize(static_cast<size_t>(static_cast<uint64_t>(cfg.hc_count) * hc_hidden));
        for (auto& v : w.inject_w) {
            v = __float2bfloat16_rn(rand_signed(rng, s_inj * 2.0F));
        }
    }

    w.d_norm_w = std::make_unique<GpuBuf>(w.norm_w.size() * sizeof(__nv_bfloat16));
    w.d_norm_w->upload(w.norm_w.data(), w.d_norm_w->bytes);

    w.d_down = std::make_unique<GpuBuf>(w.down_raw.size());
    w.d_down->upload(w.down_raw.data(), w.d_down->bytes);
    if (!w.down_scales_raw.empty()) {
        w.d_down_scales = std::make_unique<GpuBuf>(w.down_scales_raw.size());
        w.d_down_scales->upload(w.down_scales_raw.data(), w.d_down_scales->bytes);
    }

    w.d_up = std::make_unique<GpuBuf>(w.up_raw.size());
    w.d_up->upload(w.up_raw.data(), w.d_up->bytes);
    if (!w.up_scales_raw.empty()) {
        w.d_up_scales = std::make_unique<GpuBuf>(w.up_scales_raw.size());
        w.d_up_scales->upload(w.up_scales_raw.data(), w.d_up_scales->bytes);
    }

    if (has_inject) {
        w.d_inject_w = std::make_unique<GpuBuf>(w.inject_w.size() * sizeof(__nv_bfloat16));
        w.d_inject_w->upload(w.inject_w.data(), w.d_inject_w->bytes);
    }
    return w;
}

struct OracleMixOutput {
    std::vector<double> block_input;
    std::vector<double> injection_weights;
};

// Clean-room FP64 reference matching tools/golden/src/warp_golden/hc_oracle.py.
OracleMixOutput hc_mix_oracle_f64(const std::vector<double>& streams, const HostHcWeights& w,
                                  const HcConfig& cfg, int64_t num_tokens) {
    const auto t_sz = static_cast<size_t>(num_tokens);
    const auto s_sz = static_cast<size_t>(cfg.hc_count);
    const auto e_sz = static_cast<size_t>(cfg.hidden_size);
    const auto r_sz = static_cast<size_t>(cfg.hc_lowrank);
    const size_t hc_hidden = s_sz * e_sz;
    const double inv_s = 1.0 / static_cast<double>(cfg.hc_count);

    std::vector<double> normed(t_sz * hc_hidden, 0.0);
    for (size_t t = 0U; t < t_sz; ++t) {
        for (size_t s = 0U; s < s_sz; ++s) {
            const size_t base = (t * hc_hidden) + (s * e_sz);
            double ss = 0.0;
            for (size_t d = 0U; d < e_sz; ++d) {
                const double x = streams[base + d];
                ss += x * x;
            }
            const double inv_rms = 1.0 / std::sqrt((ss / static_cast<double>(e_sz)) +
                                                   static_cast<double>(cfg.rms_norm_eps));
            for (size_t d = 0U; d < e_sz; ++d) {
                const double nw = static_cast<double>(__bfloat162float(w.norm_w[(s * e_sz) + d]));
                normed[base + d] = streams[base + d] * inv_rms * (1.0 + nw);
            }
        }
    }

    std::vector<double> mix_down(t_sz * r_sz, 0.0);
    for (size_t t = 0U; t < t_sz; ++t) {
        for (size_t r = 0U; r < r_sz; ++r) {
            double acc = 0.0;
            for (size_t k = 0U; k < hc_hidden; ++k) {
                acc += normed[(t * hc_hidden) + k] * w.down_f64[(r * hc_hidden) + k];
            }
            mix_down[(t * r_sz) + r] = silu_f64(acc * inv_s);
        }
    }

    OracleMixOutput out{};
    out.block_input.assign(t_sz * e_sz, 0.0);
    for (size_t t = 0U; t < t_sz; ++t) {
        for (size_t d = 0U; d < e_sz; ++d) {
            double acc = 0.0;
            for (size_t s = 0U; s < s_sz; ++s) {
                const size_t row = (s * e_sz) + d;
                double up_val = 0.0;
                for (size_t r = 0U; r < r_sz; ++r) {
                    up_val += mix_down[(t * r_sz) + r] * w.up_f64[(row * r_sz) + r];
                }
                acc += sigmoid_f64(up_val) * normed[(t * hc_hidden) + row];
            }
            out.block_input[(t * e_sz) + d] = acc * inv_s;
        }
    }

    if (w.has_inject) {
        out.injection_weights.assign(t_sz * s_sz, 0.0);
        for (size_t t = 0U; t < t_sz; ++t) {
            for (size_t out_s = 0U; out_s < s_sz; ++out_s) {
                double acc = 0.0;
                for (size_t k = 0U; k < hc_hidden; ++k) {
                    const double wi =
                        static_cast<double>(__bfloat162float(w.inject_w[(out_s * hc_hidden) + k]));
                    acc += normed[(t * hc_hidden) + k] * wi;
                }
                out.injection_weights[(t * s_sz) + out_s] = 2.0 * sigmoid_f64(acc * inv_s);
            }
        }
    }
    return out;
}

std::vector<double> hc_combine_oracle_f64(const std::vector<double>& streams,
                                          const std::vector<__nv_bfloat16>& sublayer_out,
                                          const std::vector<float>& inj_weights,
                                          const HcConfig& cfg, int64_t num_tokens) {
    const auto t_sz = static_cast<size_t>(num_tokens);
    const auto s_sz = static_cast<size_t>(cfg.hc_count);
    const auto e_sz = static_cast<size_t>(cfg.hidden_size);
    const size_t hc_hidden = s_sz * e_sz;

    std::vector<double> out(t_sz * hc_hidden, 0.0);
    for (size_t t = 0U; t < t_sz; ++t) {
        for (size_t s = 0U; s < s_sz; ++s) {
            const double iw = static_cast<double>(inj_weights[(t * s_sz) + s]);
            for (size_t d = 0U; d < e_sz; ++d) {
                const size_t idx = (t * hc_hidden) + (s * e_sz) + d;
                const double sub =
                    static_cast<double>(__bfloat162float(sublayer_out[(t * e_sz) + d]));
                out[idx] = streams[idx] + (sub * iw);
            }
        }
    }
    return out;
}

class HcGpuTest : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_TRUE(CublasLtSession::shared().available());
        ws_buf_ = std::make_unique<GpuBuf>(kCublasWorkspaceBytes);
        ASSERT_NE(ws_buf_->ptr, nullptr);
        ASSERT_EQ(pipeline_.init(CublasLtSession::shared(), ws_buf_->ptr, ws_buf_->bytes), WARP_OK);
    }

    void TearDown() override {
        pipeline_.reset();
        ws_buf_.reset();
    }

    void prepare_hc_gemm_keys(const HcConfig& cfg, const HostHcWeights& w, bool prepare_decode,
                              bool prepare_prefill) {
        const uint64_t hc_hidden =
            static_cast<uint64_t>(cfg.hc_count) * static_cast<uint64_t>(cfg.hidden_size);
        const auto add_regime = [&](CublasLtRegime regime) {
            const CublasLtAlgoKey down_key{
                .precision = w.precision,
                .n = cfg.hc_lowrank,
                .k = hc_hidden,
                .regime = regime,
                .output_dtype = CublasLtOutputDtype::BF16,
                .output_layout = CublasLtOutputLayout::RowMajor,
                .pointer_mode = CublasLtPointerMode::Host,
            };
            const CublasLtAlgoKey up_key{
                .precision = w.precision,
                .n = hc_hidden,
                .k = cfg.hc_lowrank,
                .regime = regime,
                .output_dtype = CublasLtOutputDtype::BF16,
                .output_layout = CublasLtOutputLayout::RowMajor,
                .pointer_mode = CublasLtPointerMode::Host,
            };
            if (!executor_.cache().contains(down_key)) {
                ASSERT_EQ(executor_.prepare_one(pipeline_,
                                                {.key = down_key,
                                                 .weight_sample = w.d_down->ptr,
                                                 .weight_scale_sample = (w.d_down_scales != nullptr)
                                                                            ? w.d_down_scales->ptr
                                                                            : nullptr},
                                                stream_.handle),
                          WARP_OK);
            }
            if (!executor_.cache().contains(up_key)) {
                ASSERT_EQ(executor_.prepare_one(pipeline_,
                                                {.key = up_key,
                                                 .weight_sample = w.d_up->ptr,
                                                 .weight_scale_sample = (w.d_up_scales != nullptr)
                                                                            ? w.d_up_scales->ptr
                                                                            : nullptr},
                                                stream_.handle),
                          WARP_OK);
            }
        };
        if (prepare_decode) {
            add_regime(CublasLtRegime::Decode);
        }
        if (prepare_prefill) {
            add_regime(CublasLtRegime::Prefill);
        }
    }

    GpuStream stream_;
    std::unique_ptr<GpuBuf> ws_buf_;
    CublasLtPipelineState pipeline_;
    CublasLtExecutor executor_;
};

TEST_F(HcGpuTest, InitStreamsAndCombineParity) {
    uint32_t rng = 0x11223344U;
    for (const uint32_t hc_count : {1U, 4U, 8U}) {
        for (const uint32_t hidden : {64U, 2048U, 3072U}) {
            HcConfig cfg{};
            cfg.hc_count = hc_count;
            cfg.hidden_size = hidden;
            cfg.hc_lowrank = 64U;
            ASSERT_EQ(hc_prepare(cfg), WARP_OK);

            constexpr int64_t kT = 5LL;
            const size_t emb_elems = static_cast<size_t>(kT) * hidden;
            const size_t stream_elems = emb_elems * hc_count;
            const size_t stream_bytes = compute_hc_stream_bytes(cfg, kT);

            std::vector<__nv_bfloat16> h_embed(emb_elems);
            std::vector<__nv_bfloat16> h_sub(emb_elems);
            std::vector<float> h_inj(static_cast<size_t>(kT) * hc_count);
            for (auto& v : h_embed) {
                v = __float2bfloat16_rn(rand_signed(rng, 1.25F));
            }
            for (auto& v : h_sub) {
                v = __float2bfloat16_rn(rand_signed(rng, 0.75F));
            }
            for (auto& v : h_inj) {
                v = 0.25F + std::fabs(rand_signed(rng, 1.5F));
            }

            GpuBuf d_embed(emb_elems * sizeof(__nv_bfloat16));
            GpuBuf d_sub(emb_elems * sizeof(__nv_bfloat16));
            GpuBuf d_inj(h_inj.size() * sizeof(float));
            GpuBuf d_hyper(stream_bytes);
            GpuBuf d_hyper_out(stream_bytes);
            d_embed.upload(h_embed.data(), d_embed.bytes);
            d_sub.upload(h_sub.data(), d_sub.bytes);
            d_inj.upload(h_inj.data(), d_inj.bytes);
            d_hyper.fill_sentinel(stream_.handle);
            d_hyper_out.fill_sentinel(stream_.handle);

            {
                PdlScope pdl;
                ASSERT_EQ(hc_init_streams(d_embed.as<const __nv_bfloat16>(),
                                          d_hyper.as<__nv_bfloat16>(), kT, cfg, stream_.handle),
                          WARP_OK);
                const HcCombineParams out_of_place{
                    .hyper_in = d_hyper.as<const __nv_bfloat16>(),
                    .sublayer_out = d_sub.as<const __nv_bfloat16>(),
                    .injection_weights = d_inj.as<const float>(),
                    .hyper_out = d_hyper_out.as<__nv_bfloat16>(),
                    .num_tokens = kT,
                    .cfg = cfg,
                };
                ASSERT_EQ(hc_combine(out_of_place, stream_.handle), WARP_OK);

                // Also test in-place aliasing safety: hyper_out == hyper_in.
                const HcCombineParams in_place{
                    .hyper_in = d_hyper.as<const __nv_bfloat16>(),
                    .sublayer_out = d_sub.as<const __nv_bfloat16>(),
                    .injection_weights = d_inj.as<const float>(),
                    .hyper_out = d_hyper.as<__nv_bfloat16>(),
                    .num_tokens = kT,
                    .cfg = cfg,
                };
                ASSERT_EQ(hc_combine(in_place, stream_.handle), WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            std::vector<double> init_ref(stream_elems);
            for (size_t t = 0U; t < static_cast<size_t>(kT); ++t) {
                for (size_t s = 0U; s < hc_count; ++s) {
                    for (size_t d = 0U; d < hidden; ++d) {
                        init_ref[((t * hc_count) + s) * hidden + d] =
                            static_cast<double>(__bfloat162float(h_embed[(t * hidden) + d]));
                    }
                }
            }
            const std::vector<double> comb_ref =
                hc_combine_oracle_f64(init_ref, h_sub, h_inj, cfg, kT);

            std::vector<__nv_bfloat16> got_oop(stream_elems);
            std::vector<__nv_bfloat16> got_ip(stream_elems);
            d_hyper_out.download(got_oop.data(), stream_bytes);
            d_hyper.download(got_ip.data(), stream_bytes);
            EXPECT_EQ(std::memcmp(got_oop.data(), got_ip.data(), stream_bytes), 0);

            for (size_t i = 0U; i < stream_elems; ++i) {
                const double v = static_cast<double>(__bfloat162float(got_oop[i]));
                const double tol = 0.01 * std::fabs(comb_ref[i]) + 0.015;
                EXPECT_NEAR(v, comb_ref[i], tol) << "i=" << i;
            }
        }
    }
}

TEST_F(HcGpuTest, MixCombineAndMixFinalMixerMatrixParity) {
    uint32_t rng = 0x5A6B7C8DU;

    struct CaseSpec {
        uint32_t hidden_size;
        uint32_t lowrank;
        CublasLtPrecision precision;
        bool fp8_unit_scale;
        int64_t num_tokens;
    };

    const std::vector<CaseSpec> cases = {
        // Hybrid dispatch: T <= 4 uses FusedSmallM; T >= 5 uses cuBLASLt.
        {2048U, 256U, CublasLtPrecision::BF16, false, 1LL},
        {2048U, 256U, CublasLtPrecision::BF16, false, 2LL},
        {2048U, 320U, CublasLtPrecision::BF16, false, 4LL},
        {2048U, 256U, CublasLtPrecision::BF16, false, 5LL},
        {2048U, 320U, CublasLtPrecision::BF16, false, 8LL},
        {2048U, 256U, CublasLtPrecision::FP8, false, 1LL},
        {2048U, 256U, CublasLtPrecision::FP8, true, 4LL},
        {2048U, 256U, CublasLtPrecision::FP8, false, 8LL},
        {2048U, 320U, CublasLtPrecision::FP8, false, 16LL},
        // Non-8-multiple lowrank exercises scalar tail in FusedSmallM.
        {128U, 12U, CublasLtPrecision::BF16, false, 3LL},
        // Lowrank > 512 exercises multi-chunk SMEM loop & barrier in FusedSmallM mix_up collapse.
        {64U, 576U, CublasLtPrecision::BF16, false, 4LL},
        // Small shape with cuBLASLt FP8 (T=8 > 4).
        {64U, 64U, CublasLtPrecision::FP8, false, 8LL},
    };

    for (const CaseSpec& tc : cases) {
        SCOPED_TRACE(::testing::Message()
                     << "E=" << tc.hidden_size << " R=" << tc.lowrank
                     << " prec=" << static_cast<int>(tc.precision) << " T=" << tc.num_tokens);

        HcConfig cfg{};
        cfg.hc_count = 4U;
        cfg.hidden_size = tc.hidden_size;
        cfg.hc_lowrank = tc.lowrank;

        const bool will_use_cublas = tc.num_tokens > static_cast<int64_t>(cfg.small_m_max_tokens);
        const bool need_quant = will_use_cublas && (tc.precision == CublasLtPrecision::FP8);

        HostHcWeights w_attn =
            make_host_hc_weights(cfg, tc.precision, true, tc.fp8_unit_scale, rng);
        HostHcWeights w_mlp = make_host_hc_weights(cfg, tc.precision, true, tc.fp8_unit_scale, rng);
        HostHcWeights w_final =
            make_host_hc_weights(cfg, tc.precision, false, tc.fp8_unit_scale, rng);

        if (will_use_cublas) {
            prepare_hc_gemm_keys(cfg, w_attn, true, false);
        }

        const auto t_sz = static_cast<size_t>(tc.num_tokens);
        const size_t e_sz = cfg.hidden_size;
        const size_t hc_hidden = static_cast<size_t>(cfg.hc_count) * e_sz;
        const size_t stream_bytes = compute_hc_stream_bytes(cfg, tc.num_tokens);

        std::vector<double> h_streams_f64(t_sz * hc_hidden);
        std::vector<__nv_bfloat16> h_streams_bf16(t_sz * hc_hidden);
        for (size_t i = 0U; i < h_streams_f64.size(); ++i) {
            const __nv_bfloat16 bv = __float2bfloat16_rn(rand_signed(rng, 0.9F));
            h_streams_bf16[i] = bv;
            h_streams_f64[i] = static_cast<double>(__bfloat162float(bv));
        }

        std::vector<__nv_bfloat16> h_attn_out(t_sz * e_sz);
        for (auto& v : h_attn_out) {
            v = __float2bfloat16_rn(rand_signed(rng, 0.6F));
        }

        HcScratchPlan plan{};
        ASSERT_EQ(compute_hc_scratch_plan(cfg, tc.num_tokens, false, plan, need_quant), WARP_OK);

        GpuBuf d_scratch(plan.total_bytes);
        GpuBuf d_streams_fused(stream_bytes);
        GpuBuf d_streams_sep(stream_bytes);
        GpuBuf d_attn_out(h_attn_out.size() * sizeof(__nv_bfloat16));
        GpuBuf d_block_in(t_sz * e_sz * sizeof(__nv_bfloat16));
        GpuBuf d_inj(t_sz * cfg.hc_count * sizeof(float));
        GpuBuf d_mlp_in_fused(t_sz * e_sz * sizeof(__nv_bfloat16));
        GpuBuf d_mlp_inj_fused(t_sz * cfg.hc_count * sizeof(float));
        GpuBuf d_mlp_in_sep(t_sz * e_sz * sizeof(__nv_bfloat16));
        GpuBuf d_mlp_inj_sep(t_sz * cfg.hc_count * sizeof(float));
        GpuBuf d_final_out(t_sz * e_sz * sizeof(__nv_bfloat16));

        d_streams_fused.upload(h_streams_bf16.data(), stream_bytes);
        d_streams_sep.upload(h_streams_bf16.data(), stream_bytes);
        d_attn_out.upload(h_attn_out.data(), d_attn_out.bytes);

        d_scratch.fill_sentinel(stream_.handle);
        d_block_in.fill_sentinel(stream_.handle);
        d_inj.fill_sentinel(stream_.handle);
        d_mlp_in_fused.fill_sentinel(stream_.handle);
        d_mlp_inj_fused.fill_sentinel(stream_.handle);
        d_mlp_in_sep.fill_sentinel(stream_.handle);
        d_mlp_inj_sep.fill_sentinel(stream_.handle);
        d_final_out.fill_sentinel(stream_.handle);

        const CublasLtExecutor* exec_ptr = will_use_cublas ? &executor_ : nullptr;
        CublasLtPipelineState* pipe_ptr = will_use_cublas ? &pipeline_ : nullptr;

        {
            PdlScope pdl;
            // 1. hc_mix
            const HcMixParams mix_params{
                .hyper_in = d_streams_fused.as<const __nv_bfloat16>(),
                .block_input_out = d_block_in.as<__nv_bfloat16>(),
                .injection_weights_out = d_inj.as<float>(),
                .num_tokens = tc.num_tokens,
                .weights = w_attn.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = exec_ptr,
                .cublas_pipeline = pipe_ptr,
            };
            ASSERT_EQ(hc_mix(mix_params, stream_.handle), WARP_OK);

            // 2a. Fused hc_combine_and_mix (in-place on d_streams_fused).
            const HcCombineAndMixParams fused_params{
                .hyper_in = d_streams_fused.as<const __nv_bfloat16>(),
                .prev_sublayer_out = d_attn_out.as<const __nv_bfloat16>(),
                .prev_injection_weights = d_inj.as<const float>(),
                .hyper_out = d_streams_fused.as<__nv_bfloat16>(),
                .next_block_input_out = d_mlp_in_fused.as<__nv_bfloat16>(),
                .next_injection_weights_out = d_mlp_inj_fused.as<float>(),
                .num_tokens = tc.num_tokens,
                .next_weights = w_mlp.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = exec_ptr,
                .cublas_pipeline = pipe_ptr,
            };
            ASSERT_EQ(hc_combine_and_mix(fused_params, stream_.handle), WARP_OK);

            // 2b. Unfused hc_combine + hc_mix baseline on identical initial state.
            const HcCombineParams comb_params{
                .hyper_in = d_streams_sep.as<const __nv_bfloat16>(),
                .sublayer_out = d_attn_out.as<const __nv_bfloat16>(),
                .injection_weights = d_inj.as<const float>(),
                .hyper_out = d_streams_sep.as<__nv_bfloat16>(),
                .num_tokens = tc.num_tokens,
                .cfg = cfg,
            };
            ASSERT_EQ(hc_combine(comb_params, stream_.handle), WARP_OK);
            const HcMixParams sep_mix{
                .hyper_in = d_streams_sep.as<const __nv_bfloat16>(),
                .block_input_out = d_mlp_in_sep.as<__nv_bfloat16>(),
                .injection_weights_out = d_mlp_inj_sep.as<float>(),
                .num_tokens = tc.num_tokens,
                .weights = w_mlp.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = exec_ptr,
                .cublas_pipeline = pipe_ptr,
            };
            ASSERT_EQ(hc_mix(sep_mix, stream_.handle), WARP_OK);

            // 3. hc_final_mixer (use_combine = false).
            const HcFinalMixerParams final_params{
                .hyper_in = d_streams_fused.as<const __nv_bfloat16>(),
                .hidden_out = d_final_out.as<__nv_bfloat16>(),
                .num_tokens = tc.num_tokens,
                .weights = w_final.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = exec_ptr,
                .cublas_pipeline = pipe_ptr,
            };
            ASSERT_EQ(hc_final_mixer(final_params, stream_.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        // Verify Gate C1 bit-exact equivalence: DelayedCombine == Separate!
        std::vector<std::byte> h_fused_streams(stream_bytes);
        std::vector<std::byte> h_sep_streams(stream_bytes);
        std::vector<__nv_bfloat16> h_mlp_in_fused(t_sz * e_sz);
        std::vector<__nv_bfloat16> h_mlp_in_sep(t_sz * e_sz);
        std::vector<float> h_mlp_inj_fused(t_sz * cfg.hc_count);
        std::vector<float> h_mlp_inj_sep(t_sz * cfg.hc_count);
        d_streams_fused.download(h_fused_streams.data(), stream_bytes);
        d_streams_sep.download(h_sep_streams.data(), stream_bytes);
        d_mlp_in_fused.download(h_mlp_in_fused.data(), d_mlp_in_fused.bytes);
        d_mlp_in_sep.download(h_mlp_in_sep.data(), d_mlp_in_sep.bytes);
        d_mlp_inj_fused.download(h_mlp_inj_fused.data(), d_mlp_inj_fused.bytes);
        d_mlp_inj_sep.download(h_mlp_inj_sep.data(), d_mlp_inj_sep.bytes);

        EXPECT_EQ(std::memcmp(h_fused_streams.data(), h_sep_streams.data(), stream_bytes), 0);
        EXPECT_EQ(std::memcmp(h_mlp_in_fused.data(), h_mlp_in_sep.data(), d_mlp_in_fused.bytes), 0);
        EXPECT_EQ(std::memcmp(h_mlp_inj_fused.data(), h_mlp_inj_sep.data(), d_mlp_inj_fused.bytes),
                  0);

        // Clean-room FP64 oracle parity check.
        const OracleMixOutput ref_attn =
            hc_mix_oracle_f64(h_streams_f64, w_attn, cfg, tc.num_tokens);
        std::vector<__nv_bfloat16> h_block_in(t_sz * e_sz);
        std::vector<float> h_inj(t_sz * cfg.hc_count);
        d_block_in.download(h_block_in.data(), d_block_in.bytes);
        d_inj.download(h_inj.data(), d_inj.bytes);

        const double block_tol =
            (will_use_cublas && tc.precision != CublasLtPrecision::BF16) ? 0.04 : 0.02;
        const double inj_tol = 0.01;

        for (size_t i = 0U; i < h_block_in.size(); ++i) {
            const double got = static_cast<double>(__bfloat162float(h_block_in[i]));
            const double ref = ref_attn.block_input[i];
            EXPECT_NEAR(got, ref, block_tol + (0.02 * std::fabs(ref))) << "attn block_in i=" << i;
        }
        for (size_t i = 0U; i < h_inj.size(); ++i) {
            EXPECT_NEAR(static_cast<double>(h_inj[i]), ref_attn.injection_weights[i], inj_tol)
                << "attn inj i=" << i;
        }

        // Oracle after combine + MLP mix + final mixer.
        std::vector<float> ref_attn_inj_f32(ref_attn.injection_weights.size());
        for (size_t i = 0U; i < ref_attn_inj_f32.size(); ++i) {
            ref_attn_inj_f32[i] = static_cast<float>(ref_attn.injection_weights[i]);
        }
        const std::vector<double> ref_streams_after =
            hc_combine_oracle_f64(h_streams_f64, h_attn_out, ref_attn_inj_f32, cfg, tc.num_tokens);
        const OracleMixOutput ref_mlp =
            hc_mix_oracle_f64(ref_streams_after, w_mlp, cfg, tc.num_tokens);
        const OracleMixOutput ref_final =
            hc_mix_oracle_f64(ref_streams_after, w_final, cfg, tc.num_tokens);

        for (size_t i = 0U; i < h_mlp_in_fused.size(); ++i) {
            const double got = static_cast<double>(__bfloat162float(h_mlp_in_fused[i]));
            const double ref = ref_mlp.block_input[i];
            EXPECT_NEAR(got, ref, block_tol + (0.025 * std::fabs(ref))) << "mlp block_in i=" << i;
        }
        for (size_t i = 0U; i < h_mlp_inj_fused.size(); ++i) {
            EXPECT_NEAR(static_cast<double>(h_mlp_inj_fused[i]), ref_mlp.injection_weights[i],
                        inj_tol)
                << "mlp inj i=" << i;
        }

        std::vector<__nv_bfloat16> h_final(t_sz * e_sz);
        d_final_out.download(h_final.data(), d_final_out.bytes);
        for (size_t i = 0U; i < h_final.size(); ++i) {
            const double got = static_cast<double>(__bfloat162float(h_final[i]));
            const double ref = ref_final.block_input[i];
            EXPECT_NEAR(got, ref, block_tol + (0.025 * std::fabs(ref))) << "final i=" << i;
        }
    }

    // Verify optional next_injection_weights_out == nullptr in hc_combine_and_mix.
    {
        HcConfig cfg{};
        cfg.hc_count = 4U;
        cfg.hidden_size = 128U;
        cfg.hc_lowrank = 64U;
        HostHcWeights w_no_inj =
            make_host_hc_weights(cfg, CublasLtPrecision::BF16, false, false, rng);
        constexpr int64_t kT = 4LL;
        HcScratchPlan plan{};
        ASSERT_EQ(compute_hc_scratch_plan(cfg, kT, false, plan, false), WARP_OK);
        GpuBuf d_scratch(plan.total_bytes);
        GpuBuf d_hyper(compute_hc_stream_bytes(cfg, kT));
        GpuBuf d_sub(static_cast<size_t>(kT) * cfg.hidden_size * sizeof(__nv_bfloat16));
        GpuBuf d_inj(static_cast<size_t>(kT) * cfg.hc_count * sizeof(float));
        GpuBuf d_out(static_cast<size_t>(kT) * cfg.hidden_size * sizeof(__nv_bfloat16));
        d_hyper.fill_sentinel(stream_.handle);
        d_sub.fill_sentinel(stream_.handle);
        d_out.fill_sentinel(stream_.handle);
        const std::vector<float> ones(static_cast<size_t>(kT) * cfg.hc_count, 1.0F);
        d_inj.upload(ones.data(), d_inj.bytes);

        const HcCombineAndMixParams params{
            .hyper_in = d_hyper.as<const __nv_bfloat16>(),
            .prev_sublayer_out = d_sub.as<const __nv_bfloat16>(),
            .prev_injection_weights = d_inj.as<const float>(),
            .hyper_out = d_hyper.as<__nv_bfloat16>(),
            .next_block_input_out = d_out.as<__nv_bfloat16>(),
            .next_injection_weights_out = nullptr,
            .num_tokens = kT,
            .next_weights = w_no_inj.view(),
            .cfg = cfg,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes,
        };
        ASSERT_EQ(hc_combine_and_mix(params, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
    }
}

TEST_F(HcGpuTest, LongSequenceZeroAliasingAnd64BitOffsets) {
    uint32_t rng = 0xDEADBEEFU;

    // Part A: T in {1, 4, 8, 512, 2048, 2049, 4096, 8192} zero-aliasing sweep (BF16).
    {
        HcConfig cfg{};
        cfg.hc_count = 4U;
        cfg.hidden_size = 128U;
        cfg.hc_lowrank = 64U;

        HostHcWeights w = make_host_hc_weights(cfg, CublasLtPrecision::BF16, true, false, rng);
        prepare_hc_gemm_keys(cfg, w, true, true);

        const std::array<int64_t, 8U> token_counts = {
            1LL, 4LL, 8LL, 512LL, 2048LL, 2049LL, 4096LL, 8192LL,
        };
        for (const int64_t num_tokens : token_counts) {
            SCOPED_TRACE(::testing::Message() << "T=" << num_tokens);
            const size_t stream_bytes = compute_hc_stream_bytes(cfg, num_tokens);
            HcScratchPlan plan{};
            ASSERT_EQ(compute_hc_scratch_plan(cfg, num_tokens, false, plan, false), WARP_OK);

            GpuBuf d_embed(static_cast<size_t>(num_tokens) * cfg.hidden_size *
                           sizeof(__nv_bfloat16));
            GpuBuf d_sub(d_embed.bytes);
            GpuBuf d_prev_inj(static_cast<size_t>(num_tokens) * cfg.hc_count * sizeof(float));
            GpuBuf d_hyper(stream_bytes);
            GpuBuf d_block_in(d_embed.bytes);
            GpuBuf d_inj(d_prev_inj.bytes);
            GpuBuf d_scratch(plan.total_bytes);

            d_hyper.fill_sentinel(stream_.handle);
            d_block_in.fill_sentinel(stream_.handle);
            d_inj.fill_sentinel(stream_.handle);

            const auto fill_blocks = static_cast<uint32_t>(std::min<int64_t>(num_tokens, 4096LL));
            test_fill_long_seq_inputs_kernel<<<fill_blocks, 128U, 0U, stream_.handle>>>(
                d_embed.as<__nv_bfloat16>(), d_sub.as<__nv_bfloat16>(), d_prev_inj.as<float>(),
                num_tokens, cfg.hc_count, cfg.hidden_size);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);

            ASSERT_EQ(hc_init_streams(d_embed.as<const __nv_bfloat16>(),
                                      d_hyper.as<__nv_bfloat16>(), num_tokens, cfg, stream_.handle),
                      WARP_OK);
            const HcCombineAndMixParams cm_params{
                .hyper_in = d_hyper.as<const __nv_bfloat16>(),
                .prev_sublayer_out = d_sub.as<const __nv_bfloat16>(),
                .prev_injection_weights = d_prev_inj.as<const float>(),
                .hyper_out = d_hyper.as<__nv_bfloat16>(),
                .next_block_input_out = d_block_in.as<__nv_bfloat16>(),
                .next_injection_weights_out = d_inj.as<float>(),
                .num_tokens = num_tokens,
                .next_weights = w.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = &executor_,
                .cublas_pipeline = &pipeline_,
            };
            ASSERT_EQ(hc_combine_and_mix(cm_params, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            // Verify first, 2047, 2048, and last tokens against exact clean-room FP64 oracle.
            std::vector<int64_t> check_tokens = {0LL, num_tokens - 1LL};
            if (num_tokens > 2048LL) {
                check_tokens.push_back(2047LL);
                check_tokens.push_back(2048LL);
            }
            for (const int64_t tok : check_tokens) {
                std::vector<double> tok_init(static_cast<size_t>(cfg.hc_count) * cfg.hidden_size);
                std::vector<__nv_bfloat16> tok_sub(cfg.hidden_size);
                std::vector<float> tok_prev_inj(cfg.hc_count);
                for (uint32_t d = 0U; d < cfg.hidden_size; ++d) {
                    const double ev = static_cast<double>(
                        __bfloat162float(__float2bfloat16_rn(synthetic_embed_val(tok, d))));
                    for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
                        tok_init[(static_cast<size_t>(s) * cfg.hidden_size) + d] = ev;
                    }
                    tok_sub[d] = __float2bfloat16_rn(synthetic_sublayer_val(tok, d));
                }
                for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
                    tok_prev_inj[s] = synthetic_inj_val(tok, s);
                }
                const std::vector<double> ref_h =
                    hc_combine_oracle_f64(tok_init, tok_sub, tok_prev_inj, cfg, 1LL);
                const OracleMixOutput ref_m = hc_mix_oracle_f64(ref_h, w, cfg, 1LL);

                std::vector<__nv_bfloat16> got_bi(cfg.hidden_size);
                std::vector<float> got_inj(cfg.hc_count);
                d_block_in.download_slice(static_cast<size_t>(tok) * cfg.hidden_size *
                                              sizeof(__nv_bfloat16),
                                          got_bi.data(), cfg.hidden_size * sizeof(__nv_bfloat16));
                d_inj.download_slice(static_cast<size_t>(tok) * cfg.hc_count * sizeof(float),
                                     got_inj.data(), cfg.hc_count * sizeof(float));

                for (uint32_t d = 0U; d < cfg.hidden_size; ++d) {
                    const double gv = static_cast<double>(__bfloat162float(got_bi[d]));
                    EXPECT_NEAR(gv, ref_m.block_input[d],
                                0.025 + (0.025 * std::fabs(ref_m.block_input[d])))
                        << "tok=" << tok << " d=" << d;
                }
                for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
                    EXPECT_NEAR(static_cast<double>(got_inj[s]), ref_m.injection_weights[s], 0.01)
                        << "tok=" << tok << " s=" << s;
                }
            }
        }
    }

    // Part B: Full-width T = 131,072 (BF16 = 2.0 GiB > INT32_MAX) proving 64-bit offsets
    // across exact boundary tokens {0, 2047, 2048, 65535, 65536, 131071}.
    constexpr int64_t kLongT = 131072LL;
    constexpr std::array<int64_t, 6U> kBoundaryTokens = {
        0LL, 2047LL, 2048LL, 65535LL, 65536LL, 131071LL,
    };

    HcConfig cfg{};
    cfg.hc_count = 4U;
    cfg.hidden_size = 2048U;
    cfg.hc_lowrank = 256U;
    HostHcWeights full_w = make_host_hc_weights(cfg, CublasLtPrecision::BF16, true, false, rng);
    prepare_hc_gemm_keys(cfg, full_w, false, true);

    const size_t stream_bytes = compute_hc_stream_bytes(cfg, kLongT);
    ASSERT_EQ(stream_bytes, size_t{1} << 31U); // Exact 2.0 GiB (> INT32_MAX).

    HcScratchPlan plan{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg, kLongT, false, plan, false), WARP_OK);

    GpuBuf d_embed(static_cast<size_t>(kLongT) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_sub(d_embed.bytes);
    GpuBuf d_prev_inj(static_cast<size_t>(kLongT) * cfg.hc_count * sizeof(float));
    GpuBuf d_hyper(stream_bytes);
    GpuBuf d_block_in(d_embed.bytes);
    GpuBuf d_inj(d_prev_inj.bytes);
    GpuBuf d_scratch(plan.total_bytes);

    d_hyper.fill_sentinel(stream_.handle);
    d_block_in.fill_sentinel(stream_.handle);
    d_inj.fill_sentinel(stream_.handle);

    test_fill_long_seq_inputs_kernel<<<4096U, 256U, 0U, stream_.handle>>>(
        d_embed.as<__nv_bfloat16>(), d_sub.as<__nv_bfloat16>(), d_prev_inj.as<float>(), kLongT,
        cfg.hc_count, cfg.hidden_size);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    ASSERT_EQ(hc_init_streams(d_embed.as<const __nv_bfloat16>(), d_hyper.as<__nv_bfloat16>(),
                              kLongT, cfg, stream_.handle),
              WARP_OK);
    const HcCombineAndMixParams cm_params{
        .hyper_in = d_hyper.as<const __nv_bfloat16>(),
        .prev_sublayer_out = d_sub.as<const __nv_bfloat16>(),
        .prev_injection_weights = d_prev_inj.as<const float>(),
        .hyper_out = d_hyper.as<__nv_bfloat16>(),
        .next_block_input_out = d_block_in.as<__nv_bfloat16>(),
        .next_injection_weights_out = d_inj.as<float>(),
        .num_tokens = kLongT,
        .next_weights = full_w.view(),
        .cfg = cfg,
        .scratch = d_scratch.ptr,
        .scratch_bytes = d_scratch.bytes,
        .cublas_executor = &executor_,
        .cublas_pipeline = &pipeline_,
    };
    ASSERT_EQ(hc_combine_and_mix(cm_params, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    const size_t tok_stream_elems = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    const size_t tok_stream_bytes = tok_stream_elems * sizeof(__nv_bfloat16);

    for (const int64_t tok : kBoundaryTokens) {
        std::vector<double> tok_init(tok_stream_elems);
        std::vector<__nv_bfloat16> tok_sub(cfg.hidden_size);
        std::vector<float> tok_prev_inj(cfg.hc_count);
        for (uint32_t d = 0U; d < cfg.hidden_size; ++d) {
            const double ev = static_cast<double>(
                __bfloat162float(__float2bfloat16_rn(synthetic_embed_val(tok, d))));
            for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
                tok_init[(static_cast<size_t>(s) * cfg.hidden_size) + d] = ev;
            }
            tok_sub[d] = __float2bfloat16_rn(synthetic_sublayer_val(tok, d));
        }
        for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
            tok_prev_inj[s] = synthetic_inj_val(tok, s);
        }

        const std::vector<double> ref_h =
            hc_combine_oracle_f64(tok_init, tok_sub, tok_prev_inj, cfg, 1LL);
        const OracleMixOutput ref_m = hc_mix_oracle_f64(ref_h, full_w, cfg, 1LL);

        std::vector<__nv_bfloat16> got_h(tok_stream_elems);
        std::vector<__nv_bfloat16> got_bi(cfg.hidden_size);
        std::vector<float> got_inj(cfg.hc_count);

        d_hyper.download_slice(static_cast<size_t>(tok) * tok_stream_bytes, got_h.data(),
                               tok_stream_bytes);
        d_block_in.download_slice(static_cast<size_t>(tok) * cfg.hidden_size *
                                      sizeof(__nv_bfloat16),
                                  got_bi.data(), cfg.hidden_size * sizeof(__nv_bfloat16));
        d_inj.download_slice(static_cast<size_t>(tok) * cfg.hc_count * sizeof(float),
                             got_inj.data(), cfg.hc_count * sizeof(float));

        for (size_t i = 0U; i < tok_stream_elems; ++i) {
            const double hv = static_cast<double>(__bfloat162float(got_h[i]));
            const double h_tol = (0.01 * std::fabs(ref_h[i])) + 0.015;
            EXPECT_NEAR(hv, ref_h[i], h_tol) << "tok=" << tok << " h_i=" << i;
        }
        for (uint32_t d = 0U; d < cfg.hidden_size; ++d) {
            const double gv = static_cast<double>(__bfloat162float(got_bi[d]));
            EXPECT_NEAR(gv, ref_m.block_input[d], 0.025 + (0.025 * std::fabs(ref_m.block_input[d])))
                << "tok=" << tok << " d=" << d;
        }
        for (uint32_t s = 0U; s < cfg.hc_count; ++s) {
            EXPECT_NEAR(static_cast<double>(got_inj[s]), ref_m.injection_weights[s], 0.01)
                << "tok=" << tok << " s=" << s;
        }
    }
}

TEST_F(HcGpuTest, DualLaneLayerTapCaptureCommitAndCudaGraph) {
    uint32_t rng = 0x778899AAU;
    const LayerTapConfig tap_cfg{}; // layers {20, 24, 28, 32, 36}, E=2048, prefill=2048, decode=64
    LayerTapLayout tap_layout{};
    ASSERT_EQ(compute_layer_tap_layout(tap_cfg, tap_layout), WARP_OK);

    HcConfig cfg{};
    cfg.hc_count = 4U;
    cfg.hidden_size = tap_cfg.hidden_size;
    cfg.hc_lowrank = 256U;

    HostHcWeights w = make_host_hc_weights(cfg, CublasLtPrecision::BF16, true, false, rng);
    prepare_hc_gemm_keys(cfg, w, true, true);

    GpuBuf d_tap(tap_layout.total_bytes);
    d_tap.fill_sentinel(stream_.handle);

    // 1. Multi-chunk prefill capture spanning ring wrap across prefill_lane_capacity = 2048
    //    across all 5 tapped layers {20, 24, 28, 32, 36}.
    constexpr int64_t kChunk1 = 1500LL;
    constexpr int64_t kChunk2 = 700LL; // Total 2200 -> wraps into ring slots [0..151].
    constexpr int64_t kPrefillTotal = kChunk1 + kChunk2;

    HcScratchPlan pre_plan{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg, kChunk1, false, pre_plan, false), WARP_OK);
    GpuBuf d_scratch(pre_plan.total_bytes);
    GpuBuf d_hyper(compute_hc_stream_bytes(cfg, kChunk1));
    GpuBuf d_block_in(static_cast<size_t>(kChunk1) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_inj(static_cast<size_t>(kChunk1) * cfg.hc_count * sizeof(float));

    // Host golden mirror of prefill_lane [5, 2048, 2048] BF16.
    std::vector<std::vector<__nv_bfloat16>> ref_prefill_lane(
        tap_cfg.num_tap_layers,
        std::vector<__nv_bfloat16>(static_cast<size_t>(tap_cfg.prefill_lane_capacity) *
                                   tap_cfg.hidden_size));

    const auto run_prefill_chunk = [&](int64_t chunk_len, uint32_t write_pos, uint32_t layer_idx) {
        const int32_t slot = find_tap_slot(tap_cfg, layer_idx);
        ASSERT_GE(slot, 0);
        const int64_t lane_byte_off = layer_tap_slice_offset_bytes(
            tap_cfg, LayerTapLane::Prefill, static_cast<uint32_t>(slot), 0LL);
        ASSERT_GE(lane_byte_off, 0LL);

        // Give each layer & chunk distinct stream values.
        const auto fill_val = static_cast<uint32_t>((layer_idx * 17U) + write_pos);
        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(chunk_len) * cfg.hidden_size);
        for (int64_t t = 0LL; t < chunk_len; ++t) {
            for (uint32_t d = 0U; d < cfg.hidden_size; ++d) {
                h_emb[(static_cast<size_t>(t) * cfg.hidden_size) + d] =
                    __float2bfloat16_rn(synthetic_embed_val(t + static_cast<int64_t>(fill_val), d));
            }
        }
        GpuBuf d_emb(h_emb.size() * sizeof(__nv_bfloat16));
        d_emb.upload(h_emb.data(), d_emb.bytes);
        ASSERT_EQ(hc_init_streams(d_emb.as<const __nv_bfloat16>(), d_hyper.as<__nv_bfloat16>(),
                                  chunk_len, cfg, stream_.handle),
                  WARP_OK);

        d_block_in.fill_sentinel(stream_.handle);
        const HcMixParams mp{
            .hyper_in = d_hyper.as<const __nv_bfloat16>(),
            .block_input_out = d_block_in.as<__nv_bfloat16>(),
            .injection_weights_out = d_inj.as<float>(),
            .tap_lane_base = reinterpret_cast<__nv_bfloat16*>(d_tap.ptr + lane_byte_off),
            .tap_lane_capacity = tap_cfg.prefill_lane_capacity,
            .tap_write_pos = write_pos,
            .num_tokens = chunk_len,
            .weights = w.view(),
            .cfg = cfg,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes,
            .cublas_executor = &executor_,
            .cublas_pipeline = &pipeline_,
        };
        ASSERT_EQ(hc_mix(mp, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> got_bi(static_cast<size_t>(chunk_len) * cfg.hidden_size);
        d_block_in.download(got_bi.data(), got_bi.size() * sizeof(__nv_bfloat16));
        for (int64_t t = 0LL; t < chunk_len; ++t) {
            const uint64_t ring_row =
                (static_cast<uint64_t>(write_pos) + static_cast<uint64_t>(t)) %
                static_cast<uint64_t>(tap_cfg.prefill_lane_capacity);
            std::memcpy(ref_prefill_lane[static_cast<size_t>(slot)].data() +
                            (ring_row * cfg.hidden_size),
                        got_bi.data() + (static_cast<size_t>(t) * cfg.hidden_size),
                        cfg.hidden_size * sizeof(__nv_bfloat16));
        }
    };

    for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
        const uint32_t layer_id = tap_cfg.tap_layers[s];
        run_prefill_chunk(kChunk1, 0U, layer_id);
        run_prefill_chunk(kChunk2, static_cast<uint32_t>(kChunk1), layer_id);
    }

    // Set GPU metadata via layer_tap_reset_gpu (prefill_len = 2200, min_pos = 152).
    ASSERT_EQ(
        layer_tap_reset_gpu(d_tap.ptr, tap_cfg, static_cast<int32_t>(kPrefillTotal),
                            static_cast<int32_t>(kPrefillTotal - tap_cfg.prefill_lane_capacity),
                            stream_.handle),
        WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    LayerTapGpuMeta got_meta{};
    d_tap.download_slice(tap_layout.meta_offset, &got_meta, sizeof(got_meta));
    EXPECT_EQ(got_meta.prefill_len, static_cast<int32_t>(kPrefillTotal));
    EXPECT_EQ(got_meta.min_pos, 152);
    EXPECT_EQ(got_meta.ctx_rows, static_cast<int32_t>(tap_cfg.prefill_lane_capacity));
    EXPECT_EQ(got_meta.decode_rows, 0);

    // Verify all 5 tapped prefill_lane ring buffers match block_input_out bit-for-bit!
    for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
        const int64_t lane_off =
            layer_tap_slice_offset_bytes(tap_cfg, LayerTapLane::Prefill, s, 0LL);
        std::vector<__nv_bfloat16> got_lane(ref_prefill_lane[s].size());
        d_tap.download_slice(static_cast<size_t>(lane_off), got_lane.data(),
                             got_lane.size() * sizeof(__nv_bfloat16));
        EXPECT_EQ(std::memcmp(got_lane.data(), ref_prefill_lane[s].data(),
                              got_lane.size() * sizeof(__nv_bfloat16)),
                  0)
            << "prefill_lane mismatch at tap slot " << s;
    }

    // 2. Test decode_lane fused capture + layer_tap_commit_gpu across NT in {0, 1..8}
    //    (including non-zero decode_row_offset and ring wrap!).
    GpuBuf d_accept(sizeof(int32_t));
    int32_t expected_prefill_len = static_cast<int32_t>(kPrefillTotal);
    for (int32_t accept = 0; accept <= 8; ++accept) {
        constexpr int32_t kMaxAccept = 8;
        const int32_t decode_off = (accept % 2 == 0) ? 0 : 8;
        std::vector<std::vector<__nv_bfloat16>> captured_decode(
            tap_cfg.num_tap_layers,
            std::vector<__nv_bfloat16>(static_cast<size_t>(kMaxAccept) * cfg.hidden_size));

        for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
            const int64_t dec_lane_off =
                layer_tap_slice_offset_bytes(tap_cfg, LayerTapLane::Decode, s, 0LL);
            std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(kMaxAccept) * cfg.hidden_size);
            for (size_t i = 0U; i < h_emb.size(); ++i) {
                h_emb[i] = __float2bfloat16_rn(rand_signed(rng, 0.9F));
            }
            GpuBuf d_emb(h_emb.size() * sizeof(__nv_bfloat16));
            d_emb.upload(h_emb.data(), d_emb.bytes);
            ASSERT_EQ(hc_init_streams(d_emb.as<const __nv_bfloat16>(), d_hyper.as<__nv_bfloat16>(),
                                      kMaxAccept, cfg, stream_.handle),
                      WARP_OK);

            // Writes decode_lane at write_pos = decode_off.
            const HcMixParams mp{
                .hyper_in = d_hyper.as<const __nv_bfloat16>(),
                .block_input_out = d_block_in.as<__nv_bfloat16>(),
                .injection_weights_out = d_inj.as<float>(),
                .tap_lane_base = reinterpret_cast<__nv_bfloat16*>(d_tap.ptr + dec_lane_off),
                .tap_lane_capacity = tap_cfg.decode_lane_capacity,
                .tap_write_pos = static_cast<uint32_t>(decode_off),
                .num_tokens = kMaxAccept,
                .weights = w.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = &executor_,
                .cublas_pipeline = &pipeline_,
            };
            ASSERT_EQ(hc_mix(mp, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
            d_block_in.download(captured_decode[s].data(),
                                captured_decode[s].size() * sizeof(__nv_bfloat16));
        }

        d_accept.upload(&accept, sizeof(accept));
        const LayerTapCommitParams commit_params{
            .tap_base_va = d_tap.ptr,
            .d_accept_count = d_accept.as<const int32_t>(),
            .decode_row_offset = decode_off,
            .max_accept_count = kMaxAccept,
            .cfg = tap_cfg,
        };
        {
            PdlScope pdl;
            ASSERT_EQ(layer_tap_commit_gpu(commit_params, stream_.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        for (int32_t r = 0; r < accept; ++r) {
            const uint64_t ring_row = static_cast<uint64_t>(expected_prefill_len + r) %
                                      static_cast<uint64_t>(tap_cfg.prefill_lane_capacity);
            for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
                std::memcpy(ref_prefill_lane[s].data() + (ring_row * cfg.hidden_size),
                            captured_decode[s].data() + (static_cast<size_t>(r) * cfg.hidden_size),
                            cfg.hidden_size * sizeof(__nv_bfloat16));
            }
        }
        expected_prefill_len += accept;

        d_tap.download_slice(tap_layout.meta_offset, &got_meta, sizeof(got_meta));
        EXPECT_EQ(got_meta.prefill_len, expected_prefill_len);
        EXPECT_EQ(got_meta.min_pos,
                  expected_prefill_len - static_cast<int32_t>(tap_cfg.prefill_lane_capacity));
        EXPECT_EQ(got_meta.ctx_rows, static_cast<int32_t>(tap_cfg.prefill_lane_capacity));
        EXPECT_EQ(got_meta.decode_rows, 0);
    }

    for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
        const int64_t lane_off =
            layer_tap_slice_offset_bytes(tap_cfg, LayerTapLane::Prefill, s, 0LL);
        std::vector<__nv_bfloat16> got_lane(ref_prefill_lane[s].size());
        d_tap.download_slice(static_cast<size_t>(lane_off), got_lane.data(),
                             got_lane.size() * sizeof(__nv_bfloat16));
        EXPECT_EQ(std::memcmp(got_lane.data(), ref_prefill_lane[s].data(),
                              got_lane.size() * sizeof(__nv_bfloat16)),
                  0)
            << "post-commit prefill_lane mismatch at tap slot " << s;
    }

    // 3. CUDA Graph capture vs eager equivalence (zero D2H syncs across multi-replay commits!).
    constexpr int64_t kNt = 8LL;
    GpuBuf d_tap_eager(tap_layout.total_bytes);
    GpuBuf d_tap_graph(tap_layout.total_bytes);
    d_tap_eager.fill_sentinel(stream_.handle);
    d_tap_graph.fill_sentinel(stream_.handle);

    GpuBuf d_hyper_e(compute_hc_stream_bytes(cfg, kNt));
    GpuBuf d_hyper_g(compute_hc_stream_bytes(cfg, kNt));
    GpuBuf d_prev_sub(static_cast<size_t>(kNt) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_prev_inj(static_cast<size_t>(kNt) * cfg.hc_count * sizeof(float));
    GpuBuf d_bi_e(static_cast<size_t>(kNt) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_bi_g(static_cast<size_t>(kNt) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_inj_e(static_cast<size_t>(kNt) * cfg.hc_count * sizeof(float));
    GpuBuf d_inj_g(static_cast<size_t>(kNt) * cfg.hc_count * sizeof(float));

    std::vector<__nv_bfloat16> h_init_e(static_cast<size_t>(kNt) * cfg.hidden_size);
    std::vector<__nv_bfloat16> h_psub(static_cast<size_t>(kNt) * cfg.hidden_size);
    std::vector<float> h_pinj(static_cast<size_t>(kNt) * cfg.hc_count);
    for (auto& v : h_init_e) {
        v = __float2bfloat16_rn(rand_signed(rng, 0.8F));
    }
    for (auto& v : h_psub) {
        v = __float2bfloat16_rn(rand_signed(rng, 0.4F));
    }
    for (auto& v : h_pinj) {
        v = 0.75F;
    }
    GpuBuf d_init_emb(h_init_e.size() * sizeof(__nv_bfloat16));
    d_init_emb.upload(h_init_e.data(), d_init_emb.bytes);
    d_prev_sub.upload(h_psub.data(), d_prev_sub.bytes);
    d_prev_inj.upload(h_pinj.data(), d_prev_inj.bytes);

    ASSERT_EQ(hc_init_streams(d_init_emb.as<const __nv_bfloat16>(), d_hyper_e.as<__nv_bfloat16>(),
                              kNt, cfg, stream_.handle),
              WARP_OK);
    ASSERT_EQ(hc_init_streams(d_init_emb.as<const __nv_bfloat16>(), d_hyper_g.as<__nv_bfloat16>(),
                              kNt, cfg, stream_.handle),
              WARP_OK);
    ASSERT_EQ(layer_tap_reset_gpu(d_tap_eager.ptr, tap_cfg, 2042, 0, stream_.handle), WARP_OK);
    ASSERT_EQ(layer_tap_reset_gpu(d_tap_graph.ptr, tap_cfg, 2042, 0, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    const auto enqueue_step = [&](GpuBuf& tap_buf, GpuBuf& hyper_buf, GpuBuf& bi_buf,
                                  GpuBuf& inj_buf, cudaStream_t st) {
        PdlScope pdl;
        for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
            const int64_t dec_off =
                layer_tap_slice_offset_bytes(tap_cfg, LayerTapLane::Decode, s, 0LL);
            const HcCombineAndMixParams cm{
                .hyper_in = hyper_buf.as<const __nv_bfloat16>(),
                .prev_sublayer_out = d_prev_sub.as<const __nv_bfloat16>(),
                .prev_injection_weights = d_prev_inj.as<const float>(),
                .hyper_out = hyper_buf.as<__nv_bfloat16>(),
                .next_block_input_out = bi_buf.as<__nv_bfloat16>(),
                .next_injection_weights_out = inj_buf.as<float>(),
                .tap_lane_base = reinterpret_cast<__nv_bfloat16*>(tap_buf.ptr + dec_off),
                .tap_lane_capacity = tap_cfg.decode_lane_capacity,
                .tap_write_pos = 0U,
                .num_tokens = kNt,
                .next_weights = w.view(),
                .cfg = cfg,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes,
                .cublas_executor = &executor_,
                .cublas_pipeline = &pipeline_,
            };
            ASSERT_EQ(hc_combine_and_mix(cm, st), WARP_OK);
        }
        const LayerTapCommitParams cp{
            .tap_base_va = tap_buf.ptr,
            .d_accept_count = d_accept.as<const int32_t>(),
            .decode_row_offset = 0,
            .max_accept_count = static_cast<int32_t>(kNt),
            .cfg = tap_cfg,
        };
        ASSERT_EQ(layer_tap_commit_gpu(cp, st), WARP_OK);
    };

    // Capture the entire 5-layer combine_and_mix + decode tap + GPU commit into 1 CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    enqueue_step(d_tap_graph, d_hyper_g, d_bi_g, d_inj_g, stream_.handle);
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0U), cudaSuccess);

    // Replay 4 times with varying GPU-resident accept counts crossing ring wrap (2042 -> 2059)
    // with ZERO D2H syncs between replays!
    constexpr std::array<int32_t, 4U> kReplayAccepts = {3, 5, 1, 8};
    for (const int32_t acc : kReplayAccepts) {
        test_set_i32_kernel<<<1U, 1U, 0U, stream_.handle>>>(d_accept.as<int32_t>(), acc);
        ASSERT_EQ(cudaGraphLaunch(graph_exec, stream_.handle), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    // Run identical sequence eagerly.
    for (const int32_t acc : kReplayAccepts) {
        test_set_i32_kernel<<<1U, 1U, 0U, stream_.handle>>>(d_accept.as<int32_t>(), acc);
        enqueue_step(d_tap_eager, d_hyper_e, d_bi_e, d_inj_e, stream_.handle);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    (void)cudaGraphExecDestroy(graph_exec);
    (void)cudaGraphDestroy(graph);

    std::vector<std::byte> h_tap_eager(tap_layout.total_bytes);
    std::vector<std::byte> h_tap_graph(tap_layout.total_bytes);
    d_tap_eager.download(h_tap_eager.data(), tap_layout.total_bytes);
    d_tap_graph.download(h_tap_graph.data(), tap_layout.total_bytes);
    EXPECT_EQ(std::memcmp(h_tap_eager.data(), h_tap_graph.data(), tap_layout.total_bytes), 0);

    LayerTapGpuMeta final_meta{};
    std::memcpy(&final_meta, h_tap_graph.data() + tap_layout.meta_offset, sizeof(final_meta));
    EXPECT_EQ(final_meta.prefill_len, 2042 + 3 + 5 + 1 + 8);
    EXPECT_EQ(final_meta.min_pos, (2042 + 17) - 2048);
    EXPECT_EQ(final_meta.ctx_rows, 2048);
    EXPECT_EQ(final_meta.decode_rows, 0);
}

TEST_F(HcGpuTest, NegativeRedControls) {
    uint32_t rng = 0x33445566U;
    HcConfig cfg{};
    cfg.hc_count = 4U;
    cfg.hidden_size = 128U;
    cfg.hc_lowrank = 64U;

    HostHcWeights w = make_host_hc_weights(cfg, CublasLtPrecision::BF16, true, false, rng);
    constexpr int64_t kT = 4LL;
    HcScratchPlan plan{};
    ASSERT_EQ(compute_hc_scratch_plan(cfg, kT, false, plan, false), WARP_OK);

    GpuBuf d_scratch(plan.total_bytes + 512U);
    GpuBuf d_hyper(compute_hc_stream_bytes(cfg, kT));
    GpuBuf d_block_in(static_cast<size_t>(kT) * cfg.hidden_size * sizeof(__nv_bfloat16));
    GpuBuf d_inj(static_cast<size_t>(kT) * cfg.hc_count * sizeof(float));
    d_block_in.fill_sentinel(stream_.handle);
    d_inj.fill_sentinel(stream_.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    const HcMixParams valid_mix{
        .hyper_in = d_hyper.as<const __nv_bfloat16>(),
        .block_input_out = d_block_in.as<__nv_bfloat16>(),
        .injection_weights_out = d_inj.as<float>(),
        .num_tokens = kT,
        .weights = w.view(),
        .cfg = cfg,
        .scratch = d_scratch.ptr,
        .scratch_bytes = plan.total_bytes,
    };

    // Invalid hc_count (0 and > kHcMaxStreams).
    {
        HcMixParams bad = valid_mix;
        bad.cfg.hc_count = 0U;
        EXPECT_EQ(hc_prepare(bad.cfg), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.cfg.hc_count = kHcMaxStreams + 1U;
        EXPECT_EQ(hc_prepare(bad.cfg), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }

    // Misaligned scratch (+128 B != 256 B alignment) and undersized scratch.
    {
        HcMixParams bad = valid_mix;
        bad.scratch = d_scratch.ptr + 128U;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.scratch_bytes = plan.total_bytes - 1U;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.scratch = nullptr;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }

    // Null required pointers / invalid precision / missing cuBLASLt executor.
    {
        HcMixParams bad = valid_mix;
        bad.injection_weights_out = nullptr;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.weights.mix_proj_precision = CublasLtPrecision::MXFP8;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.weights.input_mix_weight_down_scales = d_scratch.ptr; // BF16 forbids scales.
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        HcMixParams bad = valid_mix;
        bad.cfg.small_m_max_tokens = 0U; // forces cuBLASLt path
        bad.cublas_executor = nullptr;
        bad.cublas_pipeline = nullptr;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        // cuBLASLt with FP8 requires quant_scratch (rejects plan without quant_scratch).
        HcMixParams bad = valid_mix;
        bad.cfg.small_m_max_tokens = 0U;
        bad.weights.mix_proj_precision = CublasLtPrecision::FP8;
        bad.cublas_executor = &executor_;
        bad.cublas_pipeline = &pipeline_;
        EXPECT_EQ(hc_mix(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }

    // Verify all rejected calls left sentinel outputs completely untouched!
    std::vector<uint8_t> bi_bytes(d_block_in.bytes);
    d_block_in.download(bi_bytes.data(), bi_bytes.size());
    for (const uint8_t b : bi_bytes) {
        EXPECT_EQ(b, static_cast<uint8_t>(kSentinelByte));
    }

    // Invalid hc_init_streams & hc_combine arguments.
    EXPECT_EQ(hc_init_streams(nullptr, d_hyper.as<__nv_bfloat16>(), kT, cfg, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(hc_init_streams(d_block_in.as<const __nv_bfloat16>(), d_hyper.as<__nv_bfloat16>(),
                              0LL, cfg, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(hc_combine(HcCombineParams{}, stream_.handle), WARP_ERR_INVALID_ARG);

    // LayerTapBuffer negative red controls.
    const LayerTapConfig tap_cfg{};
    LayerTapLayout tap_layout{};
    ASSERT_EQ(compute_layer_tap_layout(tap_cfg, tap_layout), WARP_OK);
    GpuBuf d_tap(tap_layout.total_bytes + 256U);
    GpuBuf d_accept(sizeof(int32_t));

    EXPECT_EQ(layer_tap_reset_gpu(nullptr, tap_cfg, 0, 0, stream_.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(layer_tap_reset_gpu(d_tap.ptr + 128U, tap_cfg, 0, 0, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(layer_tap_reset_gpu(d_tap.ptr, tap_cfg, -1, 0, stream_.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(layer_tap_reset_gpu(d_tap.ptr, tap_cfg, 10, 11, stream_.handle),
              WARP_ERR_INVALID_ARG);

    const LayerTapCommitParams valid_commit{
        .tap_base_va = d_tap.ptr,
        .d_accept_count = d_accept.as<const int32_t>(),
        .decode_row_offset = 0,
        .max_accept_count = 8,
        .cfg = tap_cfg,
    };
    {
        LayerTapCommitParams bad = valid_commit;
        bad.tap_base_va = d_tap.ptr + 64U;
        EXPECT_EQ(layer_tap_commit_gpu(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        LayerTapCommitParams bad = valid_commit;
        bad.d_accept_count = nullptr;
        EXPECT_EQ(layer_tap_commit_gpu(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        LayerTapCommitParams bad = valid_commit;
        bad.max_accept_count = 0;
        EXPECT_EQ(layer_tap_commit_gpu(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
    {
        LayerTapCommitParams bad = valid_commit;
        bad.decode_row_offset = 60;
        bad.max_accept_count = 8; // 60 + 8 = 68 > decode_lane_capacity (64)
        EXPECT_EQ(layer_tap_commit_gpu(bad, stream_.handle), WARP_ERR_INVALID_ARG);
    }
}

} // namespace
} // namespace warp::hc
