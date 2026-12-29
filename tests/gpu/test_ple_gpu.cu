#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/ple/ple.hpp"
#include "warp/ple/ple_host.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace warp::ple {
namespace {

constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr uint8_t kSentinelByteA = 0xA5U;
constexpr uint8_t kSentinelByteB = 0x5AU;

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

    template <typename T> [[nodiscard]] T* as() const noexcept { return reinterpret_cast<T*>(ptr); }

    void upload(const void* src, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(ptr, src, n_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
    void download(void* dst, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(dst, ptr, n_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    }
    void fill(uint8_t val) const {
        if (bytes > 0U) {
            ASSERT_EQ(cudaMemset(ptr, static_cast<int>(val), bytes), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }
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

struct TempFileGuard {
    std::filesystem::path path;

    explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
};

[[nodiscard]] uint32_t next_xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

[[nodiscard]] float rand_signed(uint32_t& s, float scale) noexcept {
    return ((static_cast<float>(next_xorshift32(s) & 0xFFFFU) / 32768.0F) - 1.0F) * scale;
}

[[nodiscard]] __nv_bfloat16 f32_to_bf16(float v) noexcept {
    return __float2bfloat16_rn(v);
}

[[nodiscard]] float bf16_to_f32(__nv_bfloat16 v) noexcept {
    return __bfloat162float(v);
}

// Independent clean-room FP64/FP32 IQ4_NL_ROW dequantization oracle matching ple_oracle.py.
void dequant_iq4_nl_row_oracle(const uint8_t* packed, uint32_t num_rows,
                               std::vector<__nv_bfloat16>& out_bf16) {
    out_bf16.resize(static_cast<size_t>(num_rows) * kPleRowDim);
    for (uint32_t r = 0U; r < num_rows; ++r) {
        for (uint32_t b = 0U; b < kPleBlocksPerRow; ++b) {
            const uint8_t* const blk = packed + (static_cast<size_t>(r) * kPleRowBytes) +
                                       (static_cast<size_t>(b) * kPleBlockBytes);
            const auto raw_u16 = static_cast<uint16_t>(static_cast<uint16_t>(blk[0]) |
                                                       (static_cast<uint16_t>(blk[1]) << 8U));
            __half_raw h_raw{};
            h_raw.x = raw_u16;
            const __half h_scale(h_raw);
            const double scale = static_cast<double>(__half2float(h_scale));
            __nv_bfloat16* const dst =
                out_bf16.data() + (static_cast<size_t>(r) * kPleRowDim) + (b * kPleBlockElems);
            for (uint32_t j = 0U; j < kPleBlockHalfElems; ++j) {
                const uint8_t q = blk[kPleBlockNibblesOffsetBytes + j];
                const double lo = scale * static_cast<double>(kIq4NlLut[q & 0x0FU]);
                const double hi = scale * static_cast<double>(kIq4NlLut[(q >> 4U) & 0x0FU]);
                dst[j] = f32_to_bf16(static_cast<float>(lo));
                dst[j + kPleBlockHalfElems] = f32_to_bf16(static_cast<float>(hi));
            }
        }
    }
}

void pack_iq4_nl_row_synth(uint32_t row_idx, float scale_f32, uint32_t& rng, uint8_t* dst_72b) {
    for (uint32_t b = 0U; b < kPleBlocksPerRow; ++b) {
        uint8_t* const blk = dst_72b + (b * kPleBlockBytes);
        const float signed_scale = (((row_idx + b) & 1U) != 0U) ? -scale_f32 : scale_f32;
        const __half h = __float2half_rn(signed_scale);
        uint16_t raw = 0U;
        std::memcpy(&raw, &h, sizeof(raw));
        blk[0] = static_cast<uint8_t>(raw & 0xFFU);
        blk[1] = static_cast<uint8_t>((raw >> 8U) & 0xFFU);
        for (uint32_t j = 0U; j < kPleBlockNibbleBytes; ++j) {
            const uint32_t r = next_xorshift32(rng);
            blk[kPleBlockNibblesOffsetBytes + j] = static_cast<uint8_t>(r & 0xFFU);
        }
    }
}

struct PleRefWeightsHost {
    std::vector<__nv_bfloat16> key_proj;
    std::vector<__nv_bfloat16> value_proj;
    std::vector<__nv_bfloat16> norm_key_w;
    std::vector<__nv_bfloat16> norm_query_w;
    std::vector<__nv_bfloat16> norm_conv_w;
    std::vector<__nv_bfloat16> conv1d_w;
};

[[nodiscard]] PleConfig make_compact_config() noexcept {
    PleConfig cfg{};
    cfg.hidden_size = 128U;
    cfg.hc_count = 4U;
    cfg.ple_embed_dim = 512U;
    cfg.ple_conv_kernel_size = 4U;
    cfg.ngram_size = 3U;
    cfg.heads_per_ngram = 2U;
    cfg.row_count = 4096ULL;
    cfg.rms_norm_eps = 1.0e-6F;
    return cfg;
}

[[nodiscard]] PleRefWeightsHost make_random_weights(const PleConfig& cfg, uint32_t& rng) {
    const size_t hc_hidden = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    const float proj_scale = 1.0F / std::sqrt(static_cast<float>(cfg.ple_embed_dim));
    PleRefWeightsHost w;
    w.key_proj.resize(hc_hidden * cfg.ple_embed_dim);
    w.value_proj.resize(static_cast<size_t>(cfg.hidden_size) * cfg.ple_embed_dim);
    w.norm_key_w.resize(hc_hidden);
    w.norm_query_w.resize(hc_hidden);
    w.norm_conv_w.resize(hc_hidden);
    w.conv1d_w.resize(hc_hidden * cfg.ple_conv_kernel_size);
    for (auto& v : w.key_proj) {
        v = f32_to_bf16(rand_signed(rng, proj_scale));
    }
    for (auto& v : w.value_proj) {
        v = f32_to_bf16(rand_signed(rng, proj_scale));
    }
    for (auto& v : w.norm_key_w) {
        v = f32_to_bf16(rand_signed(rng, 0.35F));
    }
    for (auto& v : w.norm_query_w) {
        v = f32_to_bf16(rand_signed(rng, 0.35F));
    }
    for (auto& v : w.norm_conv_w) {
        v = f32_to_bf16(rand_signed(rng, 0.35F));
    }
    for (auto& v : w.conv1d_w) {
        v = f32_to_bf16(rand_signed(rng, 0.35F));
    }
    return w;
}

// Independent clean-room FP64/FP32 reference for the full PLE layer math matching ple_oracle.py.
void ple_layer_ref_f64(const PleConfig& cfg, const std::vector<double>& hidden_in,
                       const std::vector<double>& key_proj, const std::vector<double>& value_proj,
                       const PleRefWeightsHost& w, const std::vector<int32_t>& cu_seqlens,
                       const std::vector<uint8_t>* conv_mask, bool residual_add,
                       bool mutate_conv_state, std::vector<std::vector<double>>& conv_states,
                       std::vector<double>& hidden_out) {
    const size_t s_cnt = cfg.hc_count;
    const size_t e_dim = cfg.hidden_size;
    const size_t h_dim = s_cnt * e_dim;
    const size_t total_tokens = static_cast<size_t>(cu_seqlens.back());
    const size_t batch_size = cu_seqlens.size() - 1U;
    const size_t k_conv = cfg.ple_conv_kernel_size;
    const size_t dil = cfg.ngram_size;
    const size_t state_len = short_conv_state_len(cfg);
    const double eps = static_cast<double>(cfg.rms_norm_eps);

    std::vector<double> gated_value(total_tokens * h_dim, 0.0);
    std::vector<double> conv_in(total_tokens * h_dim, 0.0);

    for (size_t t = 0U; t < total_tokens; ++t) {
        for (size_t s = 0U; s < s_cnt; ++s) {
            const size_t base = ((t * s_cnt) + s) * e_dim;
            const size_t w_base = s * e_dim;
            double ss_k = 0.0;
            double ss_q = 0.0;
            for (size_t d = 0U; d < e_dim; ++d) {
                const double kv = key_proj[base + d];
                const double qv = hidden_in[base + d];
                ss_k += kv * kv;
                ss_q += qv * qv;
            }
            const double inv_k = 1.0 / std::sqrt((ss_k / static_cast<double>(e_dim)) + eps);
            const double inv_q = 1.0 / std::sqrt((ss_q / static_cast<double>(e_dim)) + eps);

            float dot_f32 = 0.0F;
            for (size_t d = 0U; d < e_dim; ++d) {
                const double kn =
                    key_proj[base + d] * inv_k *
                    (1.0 + static_cast<double>(bf16_to_f32(w.norm_key_w[w_base + d])));
                const double qn =
                    hidden_in[base + d] * inv_q *
                    (1.0 + static_cast<double>(bf16_to_f32(w.norm_query_w[w_base + d])));
                dot_f32 += static_cast<float>(kn) * static_cast<float>(qn);
            }
            const float raw_gate = dot_f32 / std::sqrt(static_cast<float>(e_dim));
            const float sign_g = (raw_gate > 0.0F) ? 1.0F : ((raw_gate < 0.0F) ? -1.0F : 0.0F);
            const float signed_sqrt = std::sqrt(std::max(std::fabs(raw_gate), 1.0e-6F)) * sign_g;
            const double gate_sig = 1.0 / (1.0 + std::exp(-static_cast<double>(signed_sqrt)));

            const bool masked = (conv_mask != nullptr && (*conv_mask)[t] == 0U);
            double ss_gv = 0.0;
            for (size_t d = 0U; d < e_dim; ++d) {
                const double gv = masked ? 0.0 : (gate_sig * value_proj[(t * e_dim) + d]);
                gated_value[base + d] = gv;
                ss_gv += gv * gv;
            }
            const double inv_c = 1.0 / std::sqrt((ss_gv / static_cast<double>(e_dim)) + eps);
            for (size_t d = 0U; d < e_dim; ++d) {
                conv_in[base + d] =
                    masked ? 0.0
                           : (gated_value[base + d] * inv_c *
                              (1.0 + static_cast<double>(bf16_to_f32(w.norm_conv_w[w_base + d]))));
            }
        }
    }

    hidden_out.assign(total_tokens * h_dim, 0.0);
    for (size_t b = 0U; b < batch_size; ++b) {
        const size_t seq_start = static_cast<size_t>(cu_seqlens[b]);
        const size_t seq_end = static_cast<size_t>(cu_seqlens[b + 1U]);
        const size_t seg_len = seq_end - seq_start;
        for (size_t ch = 0U; ch < h_dim; ++ch) {
            std::vector<double> buf(state_len + seg_len, 0.0);
            for (size_t k = 0U; k < state_len; ++k) {
                buf[k] = conv_states[b][(ch * state_len) + k];
            }
            for (size_t lt = 0U; lt < seg_len; ++lt) {
                buf[state_len + lt] = conv_in[((seq_start + lt) * h_dim) + ch];
            }
            for (size_t lt = 0U; lt < seg_len; ++lt) {
                double acc = 0.0;
                for (size_t tap = 0U; tap < k_conv; ++tap) {
                    const double wt =
                        static_cast<double>(bf16_to_f32(w.conv1d_w[(ch * k_conv) + tap]));
                    acc += buf[(tap * dil) + lt] * wt;
                }
                const double c_out = acc / (1.0 + std::exp(-acc));
                const size_t tok_idx = ((seq_start + lt) * h_dim) + ch;
                hidden_out[tok_idx] =
                    (residual_add ? hidden_in[tok_idx] : 0.0) + gated_value[tok_idx] + c_out;
            }
            if (mutate_conv_state) {
                for (size_t k = 0U; k < state_len; ++k) {
                    conv_states[b][(ch * state_len) + k] = buf[seg_len + k];
                }
            }
        }
    }
}

void matmul_ref_bf16_f64(const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& w,
                         size_t m, size_t n, size_t k, std::vector<double>& out) {
    out.assign(m * n, 0.0);
    for (size_t r = 0U; r < m; ++r) {
        for (size_t c = 0U; c < n; ++c) {
            double acc = 0.0;
            for (size_t i = 0U; i < k; ++i) {
                acc += static_cast<double>(bf16_to_f32(x[(r * k) + i])) *
                       static_cast<double>(bf16_to_f32(w[(c * k) + i]));
            }
            out[(r * n) + c] = acc;
        }
    }
}

class PleGpuTest : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_TRUE(CublasLtSession::shared().available());
        ws_buf_ = std::make_unique<GpuBuf>(kCublasWorkspaceBytes);
        ASSERT_NE(ws_buf_->ptr, nullptr);
        ASSERT_EQ(pipeline_.init(CublasLtSession::shared(), ws_buf_->ptr, ws_buf_->bytes), WARP_OK);
        ASSERT_EQ(ple_prepare(PleConfig{}), WARP_OK);
    }

    void TearDown() override {
        pipeline_.reset();
        ws_buf_.reset();
    }

    void prepare_proj_keys(const PleConfig& cfg, CublasLtPrecision prec,
                           bool graph_warmup = false) {
        const uint64_t hc_hidden =
            static_cast<uint64_t>(cfg.hc_count) * static_cast<uint64_t>(cfg.hidden_size);
        const uint64_t hidden = cfg.hidden_size;
        const uint64_t k = cfg.ple_embed_dim;
        const std::array<CublasLtPrepareSpec, 4U> specs = {{
            {.key = {.precision = prec,
                     .n = hc_hidden,
                     .k = k,
                     .regime = CublasLtRegime::Decode,
                     .output_dtype = CublasLtOutputDtype::BF16}},
            {.key = {.precision = prec,
                     .n = hc_hidden,
                     .k = k,
                     .regime = CublasLtRegime::Prefill,
                     .output_dtype = CublasLtOutputDtype::BF16}},
            {.key = {.precision = prec,
                     .n = hidden,
                     .k = k,
                     .regime = CublasLtRegime::Decode,
                     .output_dtype = CublasLtOutputDtype::BF16}},
            {.key = {.precision = prec,
                     .n = hidden,
                     .k = k,
                     .regime = CublasLtRegime::Prefill,
                     .output_dtype = CublasLtOutputDtype::BF16}},
        }};
        ASSERT_EQ(executor_.prepare(pipeline_, specs, stream_.handle, graph_warmup), WARP_OK);
    }

    GpuStream stream_;
    std::unique_ptr<GpuBuf> ws_buf_;
    CublasLtPipelineState pipeline_;
    CublasLtExecutor executor_;
};

// ============================================================================
// 1. IQ4_NL_ROW Dequantization: Bit-Exact Parity + 0 B VRAM PortableMapped UVA
// ============================================================================

TEST_F(PleGpuTest, DequantIq4NlRowBitExactAndZeroVramMappedHost) {
    constexpr uint32_t kNumRows = 64U;
    std::vector<uint8_t> h_packed(static_cast<size_t>(kNumRows) * kPleRowBytes, 0U);

    // Row 0: all zeros.
    // Row 1: exhaustive 16-entry LUT sweep in both low and high nibbles with positive FP16 scale.
    // Row 2: exhaustive 16-entry LUT sweep with negative FP16 scale.
    auto fill_exhaustive = [&](uint32_t row, float scale) {
        const __half h = __float2half_rn(scale);
        uint16_t raw = 0U;
        std::memcpy(&raw, &h, sizeof(raw));
        for (uint32_t b = 0U; b < kPleBlocksPerRow; ++b) {
            uint8_t* const blk =
                h_packed.data() + (static_cast<size_t>(row) * kPleRowBytes) + (b * kPleBlockBytes);
            blk[0] = static_cast<uint8_t>(raw & 0xFFU);
            blk[1] = static_cast<uint8_t>((raw >> 8U) & 0xFFU);
            for (uint32_t j = 0U; j < kPleBlockHalfElems; ++j) {
                const uint8_t lo = static_cast<uint8_t>(j & 0x0FU);
                const uint8_t hi = static_cast<uint8_t>((15U - j) & 0x0FU);
                blk[kPleBlockNibblesOffsetBytes + j] = static_cast<uint8_t>(lo | (hi << 4U));
            }
        }
    };
    fill_exhaustive(1U, 0.03125F);
    fill_exhaustive(2U, -0.0625F);

    uint32_t rng = 0x13579BDFU;
    for (uint32_t r = 3U; r < kNumRows; ++r) {
        pack_iq4_nl_row_synth(r, 0.015625F * static_cast<float>((r % 7U) + 1U), rng,
                              h_packed.data() + (static_cast<size_t>(r) * kPleRowBytes));
    }

    std::vector<__nv_bfloat16> ref_bf16;
    dequant_iq4_nl_row_oracle(h_packed.data(), kNumRows, ref_bf16);

    GpuBuf d_out(ref_bf16.size() * sizeof(__nv_bfloat16));
    std::vector<__nv_bfloat16> got_bf16(ref_bf16.size());

    // Path A: device-resident packed rows.
    GpuBuf d_packed(h_packed.size());
    d_packed.upload(h_packed.data(), h_packed.size());
    d_out.fill(kSentinelByteA);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_dequant_iq4_nl_row(
                      PleDequantParams{
                          .d_packed_rows = d_packed.as<const uint8_t>(),
                          .d_out_bf16 = d_out.as<__nv_bfloat16>(),
                          .num_rows = kNumRows,
                      },
                      stream_.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
    d_out.download(got_bf16.data(), got_bf16.size() * sizeof(__nv_bfloat16));
    EXPECT_EQ(
        std::memcmp(got_bf16.data(), ref_bf16.data(), ref_bf16.size() * sizeof(__nv_bfloat16)), 0);

    // Path B: PleHostRamTable (PagePacked56Per4K) -> PortableMapped UVA pinned staging (0 B VRAM).
    std::vector<uint8_t> h_page_packed(static_cast<size_t>(compute_ple_section_bytes(kNumRows)),
                                       0U);
    for (uint32_t r = 0U; r < kNumRows; ++r) {
        const PleDiskReadSpan span = compute_ple_disk_read_span(0ULL, r);
        const size_t dst_off =
            static_cast<size_t>(span.aligned_offset + static_cast<uint64_t>(span.intra_offset));
        std::memcpy(h_page_packed.data() + dst_off,
                    h_packed.data() + (static_cast<size_t>(r) * kPleRowBytes), kPleRowBytes);
    }
    PleHostRamTable host_table;
    ASSERT_EQ(host_table.attach_external(h_page_packed.data(), h_page_packed.size(), kNumRows),
              WARP_OK);

    size_t vram_free_before = 0U;
    size_t vram_total = 0U;
    ASSERT_EQ(cudaMemGetInfo(&vram_free_before, &vram_total), cudaSuccess);

    auto res = PinnedHostMemory::global().reserve_unregistered(h_packed.size());
    ASSERT_TRUE(res.ok()) << res.error;
    ASSERT_TRUE(res.block->pin_with_cuda(HostRegisterMode::PortableMapped).ok());

    std::vector<uint64_t> all_ids(kNumRows);
    for (uint32_t r = 0U; r < kNumRows; ++r) {
        all_ids[r] = r;
    }
    ASSERT_EQ(host_table.fetch_rows(all_ids.data(), all_ids.size(),
                                    reinterpret_cast<uint8_t*>(res.block->data())),
              WARP_OK);

    size_t vram_free_after = 0U;
    ASSERT_EQ(cudaMemGetInfo(&vram_free_after, &vram_total), cudaSuccess);
    // Zero device VRAM allocations for the packed PLE rows themselves.
    EXPECT_EQ(vram_free_after, vram_free_before);

    d_out.fill(kSentinelByteB);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_dequant_iq4_nl_row(
                      PleDequantParams{
                          .d_packed_rows = static_cast<const uint8_t*>(res.block->device_ptr()),
                          .d_out_bf16 = d_out.as<__nv_bfloat16>(),
                          .num_rows = kNumRows,
                      },
                      stream_.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
    d_out.download(got_bf16.data(), got_bf16.size() * sizeof(__nv_bfloat16));
    EXPECT_EQ(
        std::memcmp(got_bf16.data(), ref_bf16.data(), ref_bf16.size() * sizeof(__nv_bfloat16)), 0);

    // Negative guards leave sentinel buffer untouched.
    d_out.fill(kSentinelByteA);
    EXPECT_EQ(ple_dequant_iq4_nl_row(PleDequantParams{}, stream_.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ple_dequant_iq4_nl_row(PleDequantParams{.d_packed_rows = d_packed.as<const uint8_t>(),
                                                      .d_out_bf16 = d_out.as<__nv_bfloat16>(),
                                                      .num_rows = 0U},
                                     stream_.handle),
              WARP_ERR_INVALID_ARG);
    std::vector<uint8_t> sentinel_bytes(d_out.bytes, 0U);
    d_out.download(sentinel_bytes.data(), sentinel_bytes.size());
    for (const uint8_t b : sentinel_bytes) {
        EXPECT_EQ(b, kSentinelByteA);
    }
}

// ============================================================================
// 2. Full PLE Layer Parity: Automatic Fused (T <= 16) & Split (T > 16) ==
//    Clean-Room FP64/FP32 Reference across BF16/FP8/MXFP8 projections
// ============================================================================

TEST_F(PleGpuTest, FullLayerParityFusedAndSplitBf16) {
    // Exercise production full width (E=2048, D_ple=2048), compact width (E=128, D_ple=512),
    // and non-multiple-of-8 general path (E=100, D_ple=512) in both Fused (T <= 16) and Split
    // (T > 16) automatic dispatch regimes.
    const std::array<PleConfig, 3U> configs = {{
        PleConfig{},
        make_compact_config(),
        [] {
            PleConfig c = make_compact_config();
            c.hidden_size = 100U;
            return c;
        }(),
    }};

    uint32_t rng = 0x24681357U;
    for (const PleConfig& cfg : configs) {
        const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
        const size_t state_len = short_conv_state_len(cfg);
        const uint32_t num_heads = ple_ngram_heads(cfg);

        prepare_proj_keys(cfg, CublasLtPrecision::BF16);
        const PleRefWeightsHost w = make_random_weights(cfg, rng);

        constexpr int32_t kMaxSeq = 20; // > kPleFusedMaxTokens (16) -> Split path
        const int32_t fused_seq = (cfg.hidden_size == 2048U) ? 4 : 11;

        std::vector<uint8_t> h_packed(static_cast<size_t>(kMaxSeq) * num_heads * kPleRowBytes);
        for (uint32_t r = 0U; r < static_cast<uint32_t>(kMaxSeq) * num_heads; ++r) {
            pack_iq4_nl_row_synth(r, 0.015F, rng,
                                  h_packed.data() + (static_cast<size_t>(r) * kPleRowBytes));
        }
        std::vector<__nv_bfloat16> emb_bf16;
        dequant_iq4_nl_row_oracle(h_packed.data(), static_cast<uint32_t>(kMaxSeq) * num_heads,
                                  emb_bf16);

        std::vector<double> key_ref;
        std::vector<double> val_ref;
        matmul_ref_bf16_f64(emb_bf16, w.key_proj, static_cast<size_t>(kMaxSeq), h_dim,
                            cfg.ple_embed_dim, key_ref);
        matmul_ref_bf16_f64(emb_bf16, w.value_proj, static_cast<size_t>(kMaxSeq), cfg.hidden_size,
                            cfg.ple_embed_dim, val_ref);

        std::vector<__nv_bfloat16> h_in_bf16(static_cast<size_t>(kMaxSeq) * h_dim);
        std::vector<double> h_in_ref(h_in_bf16.size());
        for (size_t i = 0U; i < h_in_bf16.size(); ++i) {
            h_in_bf16[i] = f32_to_bf16(rand_signed(rng, 0.8F));
            h_in_ref[i] = static_cast<double>(bf16_to_f32(h_in_bf16[i]));
        }

        std::vector<__nv_bfloat16> init_state_bf16(h_dim * state_len);
        std::vector<double> init_state_f64(h_dim * state_len);
        for (size_t i = 0U; i < init_state_bf16.size(); ++i) {
            init_state_bf16[i] = f32_to_bf16(rand_signed(rng, 0.5F));
            init_state_f64[i] = static_cast<double>(bf16_to_f32(init_state_bf16[i]));
        }

        GpuBuf d_packed(h_packed.size());
        GpuBuf d_w_key(w.key_proj.size() * sizeof(__nv_bfloat16));
        GpuBuf d_w_val(w.value_proj.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_conv_w(w.conv1d_w.size() * sizeof(__nv_bfloat16));
        d_packed.upload(h_packed.data(), d_packed.bytes);
        d_w_key.upload(w.key_proj.data(), d_w_key.bytes);
        d_w_val.upload(w.value_proj.data(), d_w_val.bytes);
        d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
        d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
        d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
        d_conv_w.upload(w.conv1d_w.data(), d_conv_w.bytes);

        GpuBuf d_state_buf(init_state_bf16.size() * sizeof(__nv_bfloat16));
        __nv_bfloat16* state_ptr = d_state_buf.as<__nv_bfloat16>();
        GpuBuf d_state_ptrs(sizeof(__nv_bfloat16*));
        d_state_ptrs.upload(&state_ptr, sizeof(state_ptr));

        PleScratchPlan plan{};
        ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(kMaxSeq), plan), WARP_OK);
        GpuBuf d_scratch(plan.total_bytes);

        GpuBuf d_hidden_in(h_in_bf16.size() * sizeof(__nv_bfloat16));
        GpuBuf d_hidden_out(h_in_bf16.size() * sizeof(__nv_bfloat16));
        d_hidden_in.upload(h_in_bf16.data(), d_hidden_in.bytes);

        std::vector<double> fused_vals;
        std::vector<double> split_vals;
        for (const int32_t seq_len : {fused_seq, kMaxSeq}) {
            const bool is_fused = (seq_len <= kPleFusedMaxTokens);
            const size_t seq_elems = static_cast<size_t>(seq_len) * h_dim;
            const std::vector<double> sub_in(h_in_ref.begin(), h_in_ref.begin() + seq_elems);
            const std::vector<double> sub_key(key_ref.begin(), key_ref.begin() + seq_elems);
            const std::vector<double> sub_val(val_ref.begin(),
                                              val_ref.begin() +
                                                  (static_cast<size_t>(seq_len) * cfg.hidden_size));
            std::vector<std::vector<double>> ref_states = {init_state_f64};
            std::vector<double> ref_out;
            ple_layer_ref_f64(cfg, sub_in, sub_key, sub_val, w, {0, seq_len}, nullptr, true, true,
                              ref_states, ref_out);

            d_state_buf.upload(init_state_bf16.data(), d_state_buf.bytes);
            d_scratch.fill(kSentinelByteA);
            d_hidden_out.fill(kSentinelByteB);

            PleLayerParams p{};
            p.d_hidden_states = d_hidden_in.as<const __nv_bfloat16>();
            p.d_hidden_out = d_hidden_out.as<__nv_bfloat16>();
            p.residual_add = true;
            p.d_packed_rows = d_packed.as<const uint8_t>();
            p.d_conv_state_ptrs = d_state_ptrs.as<__nv_bfloat16* const>();
            p.batch_size = 1;
            p.seq_len = seq_len;
            p.total_tokens = seq_len;
            p.mutate_conv_state = true;
            p.d_scratch = d_scratch.ptr;
            p.scratch_bytes = d_scratch.bytes;
            p.cublas_executor = &executor_;
            p.cublas_pipeline = &pipeline_;
            p.weights.key_proj_bf16 = d_w_key.as<const __nv_bfloat16>();
            p.weights.value_proj_bf16 = d_w_val.as<const __nv_bfloat16>();
            p.weights.proj_precision = CublasLtPrecision::BF16;
            p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
            p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
            p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
            p.weights.conv1d_w = d_conv_w.as<const __nv_bfloat16>();
            p.cfg = cfg;

            {
                const PdlScope pdl;
                ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            std::vector<__nv_bfloat16> got(seq_elems);
            d_hidden_out.download(got.data(), seq_elems * sizeof(__nv_bfloat16));
            std::vector<double>& dst_vals = is_fused ? fused_vals : split_vals;
            dst_vals.resize(seq_elems);
            double max_err = 0.0;
            for (size_t i = 0U; i < seq_elems; ++i) {
                const float fv = bf16_to_f32(got[i]);
                ASSERT_TRUE(std::isfinite(fv));
                dst_vals[i] = static_cast<double>(fv);
                max_err = std::max(max_err, std::fabs(dst_vals[i] - ref_out[i]));
            }
            const double tol = is_fused ? 0.05 : 0.08;
            EXPECT_LT(max_err, tol) << "E=" << cfg.hidden_size << " seq_len=" << seq_len;

            // Verify final conv state parity against reference.
            std::vector<__nv_bfloat16> got_state(init_state_bf16.size());
            d_state_buf.download(got_state.data(), d_state_buf.bytes);
            double max_state_err = 0.0;
            for (size_t i = 0U; i < got_state.size(); ++i) {
                max_state_err = std::max(
                    max_state_err,
                    std::fabs(static_cast<double>(bf16_to_f32(got_state[i])) - ref_states[0][i]));
            }
            EXPECT_LT(max_state_err, 0.05);
        }

        // Causal prefix equivalence between Fused (T <= 16) and Split (T = 20).
        double max_fs_diff = 0.0;
        for (size_t i = 0U; i < fused_vals.size(); ++i) {
            max_fs_diff = std::max(max_fs_diff, std::fabs(fused_vals[i] - split_vals[i]));
        }
        EXPECT_LT(max_fs_diff, 0.06);
    }
}

TEST_F(PleGpuTest, ProjectionsFp8AndMxfp8Parity) {
    const PleConfig cfg = make_compact_config();
    constexpr int32_t kTokens = 4;
    const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    const size_t e_dim = cfg.hidden_size;
    const size_t k_dim = cfg.ple_embed_dim;

    uint32_t rng = 0x9E3779B9U;
    const PleRefWeightsHost w = make_random_weights(cfg, rng);
    std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(kTokens) * k_dim);
    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(kTokens) * h_dim);
    for (auto& v : h_emb) {
        v = f32_to_bf16(rand_signed(rng, 0.6F));
    }
    for (auto& v : h_in) {
        v = f32_to_bf16(rand_signed(rng, 0.6F));
    }

    GpuBuf d_emb(h_emb.size() * sizeof(__nv_bfloat16));
    GpuBuf d_in(h_in.size() * sizeof(__nv_bfloat16));
    GpuBuf d_out(h_in.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_cw(w.conv1d_w.size() * sizeof(__nv_bfloat16));
    d_emb.upload(h_emb.data(), d_emb.bytes);
    d_in.upload(h_in.data(), d_in.bytes);
    d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
    d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
    d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
    d_cw.upload(w.conv1d_w.data(), d_cw.bytes);

    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(kTokens), plan), WARP_OK);
    GpuBuf d_scratch(plan.total_bytes);

    std::vector<double> key_ref;
    std::vector<double> val_ref;
    matmul_ref_bf16_f64(h_emb, w.key_proj, kTokens, h_dim, k_dim, key_ref);
    matmul_ref_bf16_f64(h_emb, w.value_proj, kTokens, e_dim, k_dim, val_ref);
    std::vector<double> h_in_f64(h_in.size());
    for (size_t i = 0U; i < h_in.size(); ++i) {
        h_in_f64[i] = static_cast<double>(bf16_to_f32(h_in[i]));
    }
    std::vector<std::vector<double>> ref_states = {
        std::vector<double>(h_dim * short_conv_state_len(cfg), 0.0)};
    std::vector<double> ref_out;
    ple_layer_ref_f64(cfg, h_in_f64, key_ref, val_ref, w, {0, kTokens}, nullptr, true, false,
                      ref_states, ref_out);

    // --- FP8 per-tensor projection ---
    prepare_proj_keys(cfg, CublasLtPrecision::FP8);
    {
        GpuBuf d_wk_bf16(w.key_proj.size() * sizeof(__nv_bfloat16));
        GpuBuf d_wv_bf16(w.value_proj.size() * sizeof(__nv_bfloat16));
        d_wk_bf16.upload(w.key_proj.data(), d_wk_bf16.bytes);
        d_wv_bf16.upload(w.value_proj.data(), d_wv_bf16.bytes);

        GpuBuf d_wk_fp8(w.key_proj.size());
        GpuBuf d_wv_fp8(w.value_proj.size());
        GpuBuf d_sk_fp8(256U);
        GpuBuf d_sv_fp8(256U);
        GpuBuf d_amax(warp::kernels::kActAmaxScratchBytes);
        ASSERT_EQ(warp::kernels::act_fp8_bf16(
                      d_wk_bf16.as<const __nv_bfloat16>(), d_wk_fp8.as<uint8_t>(),
                      d_sk_fp8.as<float>(), static_cast<int64_t>(h_dim),
                      static_cast<int64_t>(k_dim), d_amax.ptr, d_amax.bytes, stream_.handle),
                  WARP_OK);
        ASSERT_EQ(warp::kernels::act_fp8_bf16(
                      d_wv_bf16.as<const __nv_bfloat16>(), d_wv_fp8.as<uint8_t>(),
                      d_sv_fp8.as<float>(), static_cast<int64_t>(e_dim),
                      static_cast<int64_t>(k_dim), d_amax.ptr, d_amax.bytes, stream_.handle),
                  WARP_OK);

        d_out.fill(kSentinelByteA);
        d_scratch.fill(kSentinelByteB);
        PleLayerParams p{};
        p.d_hidden_states = d_in.as<const __nv_bfloat16>();
        p.d_hidden_out = d_out.as<__nv_bfloat16>();
        p.residual_add = true;
        p.d_ple_embeddings = d_emb.as<const __nv_bfloat16>();
        p.batch_size = 1;
        p.seq_len = kTokens;
        p.total_tokens = kTokens;
        p.mutate_conv_state = false;
        p.d_scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor_;
        p.cublas_pipeline = &pipeline_;
        p.weights.key_proj_q = d_wk_fp8.ptr;
        p.weights.key_proj_scale = d_sk_fp8.ptr;
        p.weights.value_proj_q = d_wv_fp8.ptr;
        p.weights.value_proj_scale = d_sv_fp8.ptr;
        p.weights.proj_precision = CublasLtPrecision::FP8;
        p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
        p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
        p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
        p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
        p.cfg = cfg;

        {
            const PdlScope pdl;
            ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> got(h_in.size());
        d_out.download(got.data(), d_out.bytes);
        double max_err = 0.0;
        for (size_t i = 0U; i < got.size(); ++i) {
            const float fv = bf16_to_f32(got[i]);
            ASSERT_TRUE(std::isfinite(fv));
            max_err = std::max(max_err, std::fabs(static_cast<double>(fv) - ref_out[i]));
        }
        EXPECT_LT(max_err, 0.25);
    }

    // --- MXFP8 block-32 projection ---
    prepare_proj_keys(cfg, CublasLtPrecision::MXFP8);
    {
        GpuBuf d_wk_bf16(w.key_proj.size() * sizeof(__nv_bfloat16));
        GpuBuf d_wv_bf16(w.value_proj.size() * sizeof(__nv_bfloat16));
        d_wk_bf16.upload(w.key_proj.data(), d_wk_bf16.bytes);
        d_wv_bf16.upload(w.value_proj.data(), d_wv_bf16.bytes);

        GpuBuf d_wk_mx(w.key_proj.size());
        GpuBuf d_wv_mx(w.value_proj.size());
        GpuBuf d_sk_mx(warp::kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(h_dim),
                                                               static_cast<int64_t>(k_dim)));
        GpuBuf d_sv_mx(warp::kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(e_dim),
                                                               static_cast<int64_t>(k_dim)));
        ASSERT_EQ(warp::kernels::act_mxfp8_g32_bf16(d_wk_bf16.as<const __nv_bfloat16>(),
                                                    d_wk_mx.as<uint8_t>(), d_sk_mx.as<uint8_t>(),
                                                    static_cast<int64_t>(h_dim),
                                                    static_cast<int64_t>(k_dim), stream_.handle),
                  WARP_OK);
        ASSERT_EQ(warp::kernels::act_mxfp8_g32_bf16(d_wv_bf16.as<const __nv_bfloat16>(),
                                                    d_wv_mx.as<uint8_t>(), d_sv_mx.as<uint8_t>(),
                                                    static_cast<int64_t>(e_dim),
                                                    static_cast<int64_t>(k_dim), stream_.handle),
                  WARP_OK);

        d_out.fill(kSentinelByteA);
        d_scratch.fill(kSentinelByteB);
        PleLayerParams p{};
        p.d_hidden_states = d_in.as<const __nv_bfloat16>();
        p.d_hidden_out = d_out.as<__nv_bfloat16>();
        p.residual_add = true;
        p.d_ple_embeddings = d_emb.as<const __nv_bfloat16>();
        p.batch_size = 1;
        p.seq_len = kTokens;
        p.total_tokens = kTokens;
        p.mutate_conv_state = false;
        p.d_scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor_;
        p.cublas_pipeline = &pipeline_;
        p.weights.key_proj_q = d_wk_mx.ptr;
        p.weights.key_proj_scale = d_sk_mx.ptr;
        p.weights.value_proj_q = d_wv_mx.ptr;
        p.weights.value_proj_scale = d_sv_mx.ptr;
        p.weights.proj_precision = CublasLtPrecision::MXFP8;
        p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
        p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
        p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
        p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
        p.cfg = cfg;

        {
            const PdlScope pdl;
            ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> got(h_in.size());
        d_out.download(got.data(), d_out.bytes);
        double max_err = 0.0;
        for (size_t i = 0U; i < got.size(); ++i) {
            const float fv = bf16_to_f32(got[i]);
            ASSERT_TRUE(std::isfinite(fv));
            max_err = std::max(max_err, std::fabs(static_cast<double>(fv) - ref_out[i]));
        }
        EXPECT_LT(max_err, 0.25);
    }
}

TEST_F(PleGpuTest, SmallSignedSqrtGateFp32StabilityAndSignExactness) {
    // Construct 4 BF16 streams of token 0 with exact controlled FP32 raw dot-product gates
    // |s| < 1e-5 by isolating the tiny perturbation in element 0 (preserving full BF16 exponent
    // range without cancellation against 1.0F):
    //   stream 0: delta == 0.0    -> s == 0.0     -> sigmoid(g) == 0.5
    //   stream 1: delta == +1e-7  -> s ~= +9e-9   -> finite, bounded by BF16 ULP
    //   stream 2: delta == -1e-7  -> s ~= -9e-9   -> finite, bounded by BF16 ULP
    //   stream 3: delta == +4e-5  -> s ~= +3.6e-6 -> finite, bounded by BF16 ULP
    const PleConfig cfg = make_compact_config();
    const size_t e_dim = cfg.hidden_size; // 128
    const size_t h_dim = static_cast<size_t>(cfg.hc_count) * e_dim;

    std::vector<__nv_bfloat16> h_key(h_dim, f32_to_bf16(0.0F));
    std::vector<__nv_bfloat16> h_query(h_dim, f32_to_bf16(0.0F));
    std::vector<__nv_bfloat16> h_val(e_dim, f32_to_bf16(2.0F));
    std::vector<__nv_bfloat16> zeros_w(h_dim, f32_to_bf16(0.0F));
    std::vector<__nv_bfloat16> zeros_conv_w(h_dim * cfg.ple_conv_kernel_size, f32_to_bf16(0.0F));

    const std::array<float, 4U> deltas = {0.0F, 1.0e-7F, -1.0e-7F, 4.0e-5F};
    for (size_t s = 0U; s < cfg.hc_count; ++s) {
        const size_t base = s * e_dim;
        h_key[base + 0U] = f32_to_bf16(1.0F);
        h_key[base + 1U] = f32_to_bf16(0.0F);
        h_query[base + 0U] = f32_to_bf16(deltas[s]);
        h_query[base + 1U] = f32_to_bf16(0.0F);
        for (size_t d = 2U; d < e_dim; ++d) {
            h_key[base + d] = f32_to_bf16(1.0F);
            h_query[base + d] = f32_to_bf16((d < (2U + ((e_dim - 2U) / 2U))) ? 1.0F : -1.0F);
        }
    }

    // Compute exact expected values via reference.
    std::vector<double> key_f64(h_dim);
    std::vector<double> query_f64(h_dim);
    std::vector<double> val_f64(e_dim);
    for (size_t i = 0U; i < h_dim; ++i) {
        key_f64[i] = static_cast<double>(bf16_to_f32(h_key[i]));
        query_f64[i] = static_cast<double>(bf16_to_f32(h_query[i]));
    }
    for (size_t i = 0U; i < e_dim; ++i) {
        val_f64[i] = static_cast<double>(bf16_to_f32(h_val[i]));
    }
    PleRefWeightsHost w_zero;
    w_zero.norm_key_w = zeros_w;
    w_zero.norm_query_w = zeros_w;
    w_zero.norm_conv_w = zeros_w;
    w_zero.conv1d_w = zeros_conv_w;
    std::vector<std::vector<double>> ref_states = {
        std::vector<double>(h_dim * short_conv_state_len(cfg), 0.0)};
    std::vector<double> ref_out;
    ple_layer_ref_f64(cfg, query_f64, key_f64, val_f64, w_zero, {0, 1}, nullptr, false, false,
                      ref_states, ref_out);

    GpuBuf d_key(h_key.size() * sizeof(__nv_bfloat16));
    GpuBuf d_val(h_val.size() * sizeof(__nv_bfloat16));
    GpuBuf d_query(h_query.size() * sizeof(__nv_bfloat16));
    GpuBuf d_out(h_query.size() * sizeof(__nv_bfloat16));
    GpuBuf d_zw(zeros_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_zcw(zeros_conv_w.size() * sizeof(__nv_bfloat16));
    d_key.upload(h_key.data(), d_key.bytes);
    d_val.upload(h_val.data(), d_val.bytes);
    d_query.upload(h_query.data(), d_query.bytes);
    d_zw.upload(zeros_w.data(), d_zw.bytes);
    d_zcw.upload(zeros_conv_w.data(), d_zcw.bytes);

    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, 1U, plan), WARP_OK);
    GpuBuf d_scratch(plan.total_bytes);
    d_out.fill(kSentinelByteA);

    PleLayerParams p{};
    p.d_hidden_states = d_query.as<const __nv_bfloat16>();
    p.d_hidden_out = d_out.as<__nv_bfloat16>();
    p.residual_add = false;
    p.d_key_proj_out = d_key.as<const __nv_bfloat16>();
    p.d_value_proj_out = d_val.as<const __nv_bfloat16>();
    p.batch_size = 1;
    p.seq_len = 1;
    p.total_tokens = 1;
    p.mutate_conv_state = false;
    p.d_scratch = d_scratch.ptr;
    p.scratch_bytes = d_scratch.bytes;
    p.weights.norm_key_w = d_zw.as<const __nv_bfloat16>();
    p.weights.norm_query_w = d_zw.as<const __nv_bfloat16>();
    p.weights.norm_conv_w = d_zw.as<const __nv_bfloat16>();
    p.weights.conv1d_w = d_zcw.as<const __nv_bfloat16>();
    p.cfg = cfg;

    {
        const PdlScope pdl;
        ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<__nv_bfloat16> got(h_dim, f32_to_bf16(0.0F));
    d_out.download(got.data(), d_out.bytes);
    for (size_t s = 0U; s < cfg.hc_count; ++s) {
        const float v = bf16_to_f32(got[s * e_dim]);
        ASSERT_TRUE(std::isfinite(v));
        EXPECT_NEAR(static_cast<double>(v), ref_out[s * e_dim], 1.0e-2);
    }
    EXPECT_FLOAT_EQ(bf16_to_f32(got[0U * e_dim]), 1.0F);

    // Next verify FP32 signed-sqrt amplification on tiny gates s ~= +/-1e-4:
    //   linear sigmoid(+/-1e-4) = 0.5 +/- 2.5e-5 (invisible in BF16),
    //   whereas signed-sqrt maps +/-1e-4 -> +/-0.01 -> sigmoid = 0.5025 / 0.4975,
    //   which cleanly separates in BF16 (0.50390625 > 0.5 > 0.498046875)!
    const float amp_delta = 1.0e-4F * std::sqrt(static_cast<float>(e_dim));
    h_query[1U * e_dim] = f32_to_bf16(amp_delta);
    h_query[2U * e_dim] = f32_to_bf16(-amp_delta);
    d_query.upload(h_query.data(), d_query.bytes);
    std::vector<__nv_bfloat16> h_val_unit(e_dim, f32_to_bf16(1.0F));
    d_val.upload(h_val_unit.data(), d_val.bytes);
    d_out.fill(kSentinelByteA);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
    d_out.download(got.data(), d_out.bytes);
    EXPECT_FLOAT_EQ(bf16_to_f32(got[0U * e_dim]), 0.5F);
    EXPECT_GT(bf16_to_f32(got[1U * e_dim]), 0.5F);
    EXPECT_LT(bf16_to_f32(got[2U * e_dim]), 0.5F);
}

// ============================================================================
// 3. NT = 1..8 Non-Mutating Verify + Commit/Rollback + Snapshot/Restore
// ============================================================================

TEST_F(PleGpuTest, NonMutatingVerifyRollbackAndSnapshotRestoreBitExact) {
    const PleConfig cfg = make_compact_config();
    constexpr int32_t kPrefillLen = 11; // > short_conv_state_len (9)
    constexpr int32_t kVerifyNt = 8;
    constexpr int32_t kFollowLen = 3;
    constexpr int32_t kTotal = kPrefillLen + kVerifyNt + kFollowLen;
    constexpr int32_t kMaxSlots = 4;

    const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    const size_t state_len = short_conv_state_len(cfg);
    const size_t slot_state_elems = h_dim * state_len;
    const size_t slot_stage_elems = static_cast<size_t>(kVerifyNt) * h_dim;

    prepare_proj_keys(cfg, CublasLtPrecision::BF16);

    uint32_t rng = 0xCAFEBABEU;
    const PleRefWeightsHost w = make_random_weights(cfg, rng);
    std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(kTotal) * cfg.ple_embed_dim);
    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(kTotal) * h_dim);
    for (auto& v : h_emb) {
        v = f32_to_bf16(rand_signed(rng, 0.5F));
    }
    for (auto& v : h_in) {
        v = f32_to_bf16(rand_signed(rng, 0.7F));
    }

    GpuBuf d_emb(h_emb.size() * sizeof(__nv_bfloat16));
    GpuBuf d_in(h_in.size() * sizeof(__nv_bfloat16));
    GpuBuf d_w_key(w.key_proj.size() * sizeof(__nv_bfloat16));
    GpuBuf d_w_val(w.value_proj.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_cw(w.conv1d_w.size() * sizeof(__nv_bfloat16));
    d_emb.upload(h_emb.data(), d_emb.bytes);
    d_in.upload(h_in.data(), d_in.bytes);
    d_w_key.upload(w.key_proj.data(), d_w_key.bytes);
    d_w_val.upload(w.value_proj.data(), d_w_val.bytes);
    d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
    d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
    d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
    d_cw.upload(w.conv1d_w.data(), d_cw.bytes);

    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(kTotal), plan), WARP_OK);
    GpuBuf d_scratch(plan.total_bytes);

    const uint64_t all_state_bytes = compute_ple_conv_state_bytes(cfg, kMaxSlots);
    const uint64_t all_stage_bytes = compute_ple_conv_stage_bytes(cfg, kMaxSlots, kVerifyNt);
    ASSERT_GT(all_state_bytes, 0ULL);
    ASSERT_GT(all_stage_bytes, 0ULL);

    GpuBuf d_conv_states(all_state_bytes);
    GpuBuf d_staged(all_stage_bytes);
    d_conv_states.fill(0U);
    d_staged.fill(kSentinelByteA);

    auto make_base_params = [&](int32_t tok_offset, int32_t nt, __nv_bfloat16* d_out_ptr,
                                __nv_bfloat16* const* state_ptrs, __nv_bfloat16* const* stage_ptrs,
                                bool mutate) {
        PleLayerParams p{};
        p.d_hidden_states =
            d_in.as<const __nv_bfloat16>() + (static_cast<size_t>(tok_offset) * h_dim);
        p.d_hidden_out = d_out_ptr;
        p.residual_add = true;
        p.d_ple_embeddings =
            d_emb.as<const __nv_bfloat16>() + (static_cast<size_t>(tok_offset) * cfg.ple_embed_dim);
        p.d_conv_state_ptrs = state_ptrs;
        p.d_conv_stage_ptrs = stage_ptrs;
        p.batch_size = 1;
        p.seq_len = nt;
        p.total_tokens = nt;
        p.mutate_conv_state = mutate;
        p.d_scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor_;
        p.cublas_pipeline = &pipeline_;
        p.weights.key_proj_bf16 = d_w_key.as<const __nv_bfloat16>();
        p.weights.value_proj_bf16 = d_w_val.as<const __nv_bfloat16>();
        p.weights.proj_precision = CublasLtPrecision::BF16;
        p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
        p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
        p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
        p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
        p.cfg = cfg;
        return p;
    };

    // Prefill slot 2 (non-zero slot to verify slot_ids handling).
    constexpr int32_t kSlot = 2;
    __nv_bfloat16* slot_state =
        d_conv_states.as<__nv_bfloat16>() + (static_cast<size_t>(kSlot) * slot_state_elems);
    __nv_bfloat16* slot_stage =
        d_staged.as<__nv_bfloat16>() + (static_cast<size_t>(kSlot) * slot_stage_elems);
    GpuBuf d_state_ptr(sizeof(__nv_bfloat16*));
    GpuBuf d_stage_ptr(sizeof(__nv_bfloat16*));
    d_state_ptr.upload(&slot_state, sizeof(slot_state));
    d_stage_ptr.upload(&slot_stage, sizeof(slot_stage));

    GpuBuf d_prefill_out(static_cast<size_t>(kPrefillLen) * h_dim * sizeof(__nv_bfloat16));
    d_prefill_out.fill(kSentinelByteA);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_layer_forward(
                      make_base_params(0, kPrefillLen, d_prefill_out.as<__nv_bfloat16>(),
                                       d_state_ptr.as<__nv_bfloat16* const>(), nullptr, true),
                      stream_.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    // Test ple_conv_snapshot -> poison device state -> ple_conv_restore bit-exact round-trip.
    const size_t slot_bytes = static_cast<size_t>(compute_ple_conv_state_bytes(cfg, 1U));
    std::vector<__nv_bfloat16> snap_host(slot_state_elems);
    std::memset(static_cast<void*>(snap_host.data()), kSentinelByteB, slot_bytes);
    ASSERT_EQ(ple_conv_snapshot(slot_state, snap_host.data(), cfg, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    ASSERT_EQ(cudaMemsetAsync(slot_state, kSentinelByteA, slot_bytes, stream_.handle), cudaSuccess);
    ASSERT_EQ(ple_conv_restore(snap_host.data(), slot_state, cfg, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<__nv_bfloat16> restored_check(slot_state_elems);
    ASSERT_EQ(cudaMemcpy(restored_check.data(), slot_state, slot_bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(restored_check.data(), snap_host.data(), slot_bytes), 0);

    // Run NT = 8 non-mutating verify and verify:
    //   (a) live slot_state is 100% unchanged;
    //   (b) verify outputs match step-by-step NT=1 decode bit-for-bit;
    //   (c) commit_or_rollback for accept in {0, 1, 5, 8} matches step-by-step decode bit-for-bit!
    GpuBuf d_verify_out(static_cast<size_t>(kVerifyNt) * h_dim * sizeof(__nv_bfloat16));
    d_verify_out.fill(kSentinelByteB);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_layer_forward(make_base_params(kPrefillLen, kVerifyNt,
                                                     d_verify_out.as<__nv_bfloat16>(),
                                                     d_state_ptr.as<__nv_bfloat16* const>(),
                                                     d_stage_ptr.as<__nv_bfloat16* const>(), false),
                                    stream_.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    // Live state must remain bit-identical to prefill snapshot!
    std::vector<__nv_bfloat16> state_after_verify(slot_state_elems);
    ASSERT_EQ(cudaMemcpy(state_after_verify.data(), slot_state, slot_bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(state_after_verify.data(), snap_host.data(), slot_bytes), 0);

    std::vector<__nv_bfloat16> verify_out_host(static_cast<size_t>(kVerifyNt) * h_dim);
    d_verify_out.download(verify_out_host.data(), d_verify_out.bytes);

    // Compare against step-by-step NT=1 decode from identical prefill snapshot.
    GpuBuf d_ref_state(slot_bytes);
    __nv_bfloat16* ref_state_ptr = d_ref_state.as<__nv_bfloat16>();
    GpuBuf d_ref_state_ptrs(sizeof(__nv_bfloat16*));
    d_ref_state_ptrs.upload(&ref_state_ptr, sizeof(ref_state_ptr));
    GpuBuf d_step_out(h_dim * sizeof(__nv_bfloat16));

    // Also capture reference state after each step 0..8!
    std::array<std::vector<__nv_bfloat16>, kVerifyNt + 1> ref_state_at_step;
    ref_state_at_step[0] = snap_host;
    d_ref_state.upload(snap_host.data(), slot_bytes);
    for (int32_t step = 0; step < kVerifyNt; ++step) {
        d_step_out.fill(kSentinelByteA);
        {
            const PdlScope pdl;
            ASSERT_EQ(
                ple_layer_forward(
                    make_base_params(kPrefillLen + step, 1, d_step_out.as<__nv_bfloat16>(),
                                     d_ref_state_ptrs.as<__nv_bfloat16* const>(), nullptr, true),
                    stream_.handle),
                WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
        std::vector<__nv_bfloat16> step_got(h_dim);
        d_step_out.download(step_got.data(), d_step_out.bytes);
        EXPECT_EQ(std::memcmp(step_got.data(),
                              verify_out_host.data() + (static_cast<size_t>(step) * h_dim),
                              h_dim * sizeof(__nv_bfloat16)),
                  0)
            << "NT=8 verify mismatch vs NT=1 decode at step " << step;

        ref_state_at_step[static_cast<size_t>(step + 1)].resize(slot_state_elems);
        d_ref_state.download(ref_state_at_step[static_cast<size_t>(step + 1)].data(), slot_bytes);
    }

    // Check commit_or_rollback for 0% (0), partial (1, 5), and 100% (8) acceptance.
    GpuBuf d_slot_ids(sizeof(int32_t));
    GpuBuf d_accept_counts(sizeof(int32_t));
    d_slot_ids.upload(&kSlot, sizeof(kSlot));

    GpuBuf d_follow_a(static_cast<size_t>(kFollowLen) * h_dim * sizeof(__nv_bfloat16));
    GpuBuf d_follow_b(static_cast<size_t>(kFollowLen) * h_dim * sizeof(__nv_bfloat16));

    for (const int32_t accept : {0, 1, 5, 8}) {
        // Restore prefill snapshot into slot, then commit `accept` staged inputs.
        ASSERT_EQ(ple_conv_restore(snap_host.data(), slot_state, cfg, stream_.handle), WARP_OK);
        d_accept_counts.upload(&accept, sizeof(accept));
        {
            const PdlScope pdl;
            ASSERT_EQ(ple_conv_commit_or_rollback(
                          PleConvRollbackParams{
                              .d_conv_state = d_conv_states.as<__nv_bfloat16>(),
                              .d_staged_inputs = d_staged.as<const __nv_bfloat16>(),
                              .d_slot_ids = d_slot_ids.as<const int32_t>(),
                              .d_accept_counts = d_accept_counts.as<const int32_t>(),
                              .batch_size = 1,
                              .max_slots = kMaxSlots,
                              .max_spec_steps = kVerifyNt,
                              .cfg = cfg,
                          },
                          stream_.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> committed_state(slot_state_elems);
        ASSERT_EQ(
            cudaMemcpy(committed_state.data(), slot_state, slot_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_EQ(std::memcmp(committed_state.data(),
                              ref_state_at_step[static_cast<size_t>(accept)].data(), slot_bytes),
                  0)
            << "conv_state mismatch after commit/rollback accept=" << accept;

        // Verify follow-up tokens run identically from committed state vs reference state.
        d_ref_state.upload(ref_state_at_step[static_cast<size_t>(accept)].data(), slot_bytes);
        d_follow_a.fill(kSentinelByteA);
        d_follow_b.fill(kSentinelByteB);
        {
            const PdlScope pdl;
            ASSERT_EQ(ple_layer_forward(make_base_params(kPrefillLen + kVerifyNt, kFollowLen,
                                                         d_follow_a.as<__nv_bfloat16>(),
                                                         d_state_ptr.as<__nv_bfloat16* const>(),
                                                         nullptr, true),
                                        stream_.handle),
                      WARP_OK);
            ASSERT_EQ(ple_layer_forward(
                          make_base_params(
                              kPrefillLen + kVerifyNt, kFollowLen, d_follow_b.as<__nv_bfloat16>(),
                              d_ref_state_ptrs.as<__nv_bfloat16* const>(), nullptr, true),
                          stream_.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
        std::vector<__nv_bfloat16> fa(static_cast<size_t>(kFollowLen) * h_dim);
        std::vector<__nv_bfloat16> fb(static_cast<size_t>(kFollowLen) * h_dim);
        d_follow_a.download(fa.data(), d_follow_a.bytes);
        d_follow_b.download(fb.data(), d_follow_b.bytes);
        EXPECT_EQ(std::memcmp(fa.data(), fb.data(), d_follow_a.bytes), 0)
            << "follow-up decode mismatch after accept=" << accept;
    }
}

// ============================================================================
// 4. End-to-End PleIoWorker (liburing O_DIRECT PagePacked56Per4K) +
//    GpuPollKernel Pre-layers.1 Sync + Abort-Sentinel Anti-Deadlock Red Control
// ============================================================================

TEST_F(PleGpuTest, EndToEndIoUringOdirectAndGpuPollSyncAndAbortRedControl) {
    const PleConfig cfg = make_compact_config();
    constexpr uint64_t kTableRows = 4096ULL;
    const uint32_t num_heads = ple_ngram_heads(cfg); // 4 heads * 128 = 512
    constexpr int32_t kTokens = 4;                   // 16 row lookups total
    const size_t batch_rows = static_cast<size_t>(kTokens) * num_heads;

    // Build real PagePacked56Per4K backing file in current directory (ext4/NVMe for O_DIRECT).
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const TempFileGuard backing_file(std::filesystem::current_path() /
                                     ("warp_ple_gpu_test_" + std::to_string(now_ns) + ".bin"));

    std::vector<uint8_t> table_rows(static_cast<size_t>(kTableRows) * kPleRowBytes);
    std::vector<uint8_t> page_packed_bytes(
        static_cast<size_t>(compute_ple_section_bytes(kTableRows)), 0U);
    uint32_t rng = 0x55AA33CCU;
    for (uint64_t r = 0ULL; r < kTableRows; ++r) {
        uint8_t* const row_src = table_rows.data() + (static_cast<size_t>(r) * kPleRowBytes);
        pack_iq4_nl_row_synth(static_cast<uint32_t>(r), 0.02F, rng, row_src);
        const PleDiskReadSpan span = compute_ple_disk_read_span(0ULL, r);
        const size_t dst_off =
            static_cast<size_t>(span.aligned_offset + static_cast<uint64_t>(span.intra_offset));
        std::memcpy(page_packed_bytes.data() + dst_off, row_src, kPleRowBytes);
    }
    {
        std::ofstream ofs(backing_file.path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(page_packed_bytes.data()),
                  static_cast<std::streamsize>(page_packed_bytes.size()));
        ASSERT_TRUE(ofs.good());
    }

    // Exercise rows across 56-row page boundaries (slots 0 and 55) + duplicates + tail row 4095.
    const std::array<uint64_t, 16U> row_ids = {
        55ULL,  56ULL,  111ULL, 112ULL, 0ULL,    1ULL,    56ULL,  4095ULL,
        167ULL, 168ULL, 223ULL, 224ULL, 1024ULL, 2048ULL, 112ULL, 3000ULL,
    };
    ASSERT_EQ(row_ids.size(), batch_rows);
    for (const uint64_t rid : row_ids) {
        ASSERT_EQ(compute_ple_disk_read_span(0ULL, rid).read_bytes, kPlePageBytes);
    }

    std::vector<uint8_t> expected_packed(batch_rows * kPleRowBytes);
    for (size_t i = 0U; i < batch_rows; ++i) {
        std::memcpy(expected_packed.data() + (i * kPleRowBytes),
                    table_rows.data() + (row_ids[i] * kPleRowBytes), kPleRowBytes);
    }
    std::vector<__nv_bfloat16> expected_deq;
    dequant_iq4_nl_row_oracle(expected_packed.data(), static_cast<uint32_t>(batch_rows),
                              expected_deq);

    // Allocate PortableMapped pinned staging buffer + 4 KiB pinned sync flag (0 B VRAM!).
    auto staging_res =
        PinnedHostMemory::global().reserve_unregistered(batch_rows * kPleRowBytes + kPlePageBytes);
    ASSERT_TRUE(staging_res.ok()) << staging_res.error;
    ASSERT_TRUE(staging_res.block->pin_with_cuda(HostRegisterMode::PortableMapped).ok());
    auto* const h_staging = reinterpret_cast<uint8_t*>(staging_res.block->data());
    auto* const d_staging = static_cast<const uint8_t*>(staging_res.block->device_ptr());

    auto flag_res = PinnedHostMemory::global().reserve_unregistered(kPlePinnedSyncFlagBytes);
    ASSERT_TRUE(flag_res.ok()) << flag_res.error;
    ASSERT_TRUE(flag_res.block->pin_with_cuda(HostRegisterMode::PortableMapped).ok());
    auto* const h_sync_flag = new (flag_res.block->data()) std::atomic<uint32_t>(0U);
    auto* const d_sync_flag = static_cast<const uint32_t*>(flag_res.block->device_ptr());

    PleIoWorker worker;
    PleIoUringConfig io_cfg{};
    io_cfg.file_path = backing_file.path.string();
    io_cfg.section_file_offset = 0ULL;
    io_cfg.row_count = kTableRows;
    io_cfg.queue_depth = 32U;
    io_cfg.keepalive_interval_ms = 0U;
    ASSERT_EQ(worker.open(io_cfg), WARP_OK);

    GpuBuf d_deq_out(expected_deq.size() * sizeof(__nv_bfloat16));
    GpuBuf d_abort_obs(sizeof(uint32_t));

    // Verify end-to-end live PleIoWorker async NVMe fetch + GpuPollKernel sync + dequant!
    std::memset(h_staging, kSentinelByteA, batch_rows * kPleRowBytes);
    d_deq_out.fill(kSentinelByteB);
    d_abort_obs.fill(0xFFU);

    uint64_t job_id = 0U;
    constexpr uint32_t kSeq = 1U;
    ASSERT_EQ(worker.submit_async(row_ids, h_staging, h_sync_flag, kSeq, &job_id), WARP_OK);
    {
        const PdlScope pdl;
        ASSERT_EQ(ple_wait_pinned_flag(
                      PleSyncWaitParams{
                          .d_pinned_sync_flag = d_sync_flag,
                          .expected_seq = kSeq,
                          .d_abort_observed = d_abort_obs.as<uint32_t>(),
                      },
                      stream_.handle),
                  WARP_OK);
        ASSERT_EQ(ple_dequant_iq4_nl_row(
                      PleDequantParams{
                          .d_packed_rows = d_staging,
                          .d_out_bf16 = d_deq_out.as<__nv_bfloat16>(),
                          .num_rows = static_cast<uint32_t>(batch_rows),
                      },
                      stream_.handle),
                  WARP_OK);
    }

    ASSERT_EQ(worker.wait_job(job_id), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    uint32_t abort_obs = 0xDEADBEEFU;
    d_abort_obs.download(&abort_obs, sizeof(abort_obs));
    EXPECT_EQ(abort_obs, 0U);

    std::vector<__nv_bfloat16> got_deq(expected_deq.size());
    d_deq_out.download(got_deq.data(), d_deq_out.bytes);
    EXPECT_EQ(std::memcmp(got_deq.data(), expected_deq.data(), d_deq_out.bytes), 0);
    worker.close();

    // --- Mandatory Abort-Sentinel Red Control (anti-deadlock on kPleSyncAbortBit) ---
    {
        h_sync_flag->store(0U, std::memory_order_release);
        d_abort_obs.fill(0U);

        // Wait on a high sequence number (0x20000000U) while host publishes kPleSyncAbortBit | 0U
        // (proving bit-30 abort sentinel wakes immediately for ANY S' and wait_seq!).
        constexpr uint32_t kWaitSeq = 0x20000000U;
        std::thread abort_publisher([h_sync_flag] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            h_sync_flag->store(kPleSyncAbortBit, std::memory_order_release);
        });
        const warp_status_t wait_st = ple_wait_pinned_flag(
            PleSyncWaitParams{
                .d_pinned_sync_flag = d_sync_flag,
                .expected_seq = kWaitSeq,
                .d_abort_observed = d_abort_obs.as<uint32_t>(),
            },
            stream_.handle);
        const cudaError_t sync_err = cudaStreamSynchronize(stream_.handle);
        abort_publisher.join();
        ASSERT_EQ(wait_st, WARP_OK);
        ASSERT_EQ(sync_err, cudaSuccess);

        uint32_t obs = 0U;
        d_abort_obs.download(&obs, sizeof(obs));
        EXPECT_EQ(obs, 1U);
    }

    // --- 30-bit Cyclic Sequence Wraparound (0x3FFFFFFF -> wrapped expected_seq = 1U) ---
    {
        h_sync_flag->store(kPleSyncSeqMask, std::memory_order_release);
        d_abort_obs.fill(0xFFU);

        ASSERT_EQ(ple_wait_pinned_flag(
                      PleSyncWaitParams{
                          .d_pinned_sync_flag = d_sync_flag,
                          .expected_seq = 1U,
                          .d_abort_observed = d_abort_obs.as<uint32_t>(),
                      },
                      stream_.handle),
                  WARP_OK);
        // Must stay waiting while flag holds 0x3FFFFFFF (mod-2^30 distance -2 from 1).
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const cudaError_t mid_status = cudaStreamQuery(stream_.handle);
        h_sync_flag->store(1U, std::memory_order_release);
        const cudaError_t sync_err = cudaStreamSynchronize(stream_.handle);
        EXPECT_EQ(mid_status, cudaErrorNotReady);
        ASSERT_EQ(sync_err, cudaSuccess);

        uint32_t obs = 0xDEADBEEFU;
        d_abort_obs.download(&obs, sizeof(obs));
        EXPECT_EQ(obs, 0U);
    }
}

// ============================================================================
// 5. CUDA Graph Capture vs. Eager Bit-Exact Equivalence (GpuPollKernel)
// ============================================================================

TEST_F(PleGpuTest, CudaGraphCaptureVsEagerBitExactWithGpuPollKernel) {
    const PleConfig cfg = make_compact_config();
    constexpr int32_t kVerifyNt = 4;
    constexpr int32_t kAccept = 3;
    const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    const uint32_t num_heads = ple_ngram_heads(cfg);
    const size_t state_elems = h_dim * short_conv_state_len(cfg);
    const size_t stage_elems = static_cast<size_t>(kVerifyNt) * h_dim;

    prepare_proj_keys(cfg, CublasLtPrecision::BF16, /*graph_warmup=*/true);

    uint32_t rng = 0xA1B2C3D4U;
    const PleRefWeightsHost w = make_random_weights(cfg, rng);
    std::vector<uint8_t> h_packed(static_cast<size_t>(kVerifyNt) * num_heads * kPleRowBytes);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(kVerifyNt) * num_heads; ++r) {
        pack_iq4_nl_row_synth(r, 0.02F, rng,
                              h_packed.data() + (static_cast<size_t>(r) * kPleRowBytes));
    }
    std::vector<__nv_bfloat16> h_in(static_cast<size_t>(kVerifyNt) * h_dim);
    std::vector<__nv_bfloat16> h_init_state(state_elems);
    for (auto& v : h_in) {
        v = f32_to_bf16(rand_signed(rng, 0.7F));
    }
    for (auto& v : h_init_state) {
        v = f32_to_bf16(rand_signed(rng, 0.4F));
    }

    auto flag_res = PinnedHostMemory::global().reserve_unregistered(kPlePinnedSyncFlagBytes);
    ASSERT_TRUE(flag_res.ok()) << flag_res.error;
    ASSERT_TRUE(flag_res.block->pin_with_cuda(HostRegisterMode::PortableMapped).ok());
    auto* const h_sync_flag = new (flag_res.block->data()) std::atomic<uint32_t>(0U);
    auto* const d_sync_flag = static_cast<const uint32_t*>(flag_res.block->device_ptr());

    GpuBuf d_packed(h_packed.size());
    GpuBuf d_in(h_in.size() * sizeof(__nv_bfloat16));
    GpuBuf d_out(h_in.size() * sizeof(__nv_bfloat16));
    GpuBuf d_w_key(w.key_proj.size() * sizeof(__nv_bfloat16));
    GpuBuf d_w_val(w.value_proj.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_cw(w.conv1d_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_state(state_elems * sizeof(__nv_bfloat16));
    GpuBuf d_stage(stage_elems * sizeof(__nv_bfloat16));
    GpuBuf d_accept(sizeof(int32_t));
    GpuBuf d_abort_obs(sizeof(uint32_t));

    d_packed.upload(h_packed.data(), d_packed.bytes);
    d_in.upload(h_in.data(), d_in.bytes);
    d_w_key.upload(w.key_proj.data(), d_w_key.bytes);
    d_w_val.upload(w.value_proj.data(), d_w_val.bytes);
    d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
    d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
    d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
    d_cw.upload(w.conv1d_w.data(), d_cw.bytes);
    d_accept.upload(&kAccept, sizeof(kAccept));

    __nv_bfloat16* state_ptr = d_state.as<__nv_bfloat16>();
    __nv_bfloat16* stage_ptr = d_stage.as<__nv_bfloat16>();
    GpuBuf d_state_ptrs(sizeof(__nv_bfloat16*));
    GpuBuf d_stage_ptrs(sizeof(__nv_bfloat16*));
    d_state_ptrs.upload(&state_ptr, sizeof(state_ptr));
    d_stage_ptrs.upload(&stage_ptr, sizeof(stage_ptr));

    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(kVerifyNt), plan), WARP_OK);
    GpuBuf d_scratch(plan.total_bytes);

    constexpr uint32_t kGraphSeq = 7U;
    const auto launch_sequence = [&]() {
        const PdlScope pdl;
        ASSERT_EQ(ple_wait_pinned_flag(
                      PleSyncWaitParams{
                          .d_pinned_sync_flag = d_sync_flag,
                          .expected_seq = kGraphSeq,
                          .d_abort_observed = d_abort_obs.as<uint32_t>(),
                      },
                      stream_.handle),
                  WARP_OK);
        PleLayerParams p{};
        p.d_hidden_states = d_in.as<const __nv_bfloat16>();
        p.d_hidden_out = d_out.as<__nv_bfloat16>();
        p.residual_add = true;
        p.d_packed_rows = d_packed.as<const uint8_t>();
        p.d_conv_state_ptrs = d_state_ptrs.as<__nv_bfloat16* const>();
        p.d_conv_stage_ptrs = d_stage_ptrs.as<__nv_bfloat16* const>();
        p.batch_size = 1;
        p.seq_len = kVerifyNt;
        p.total_tokens = kVerifyNt;
        p.mutate_conv_state = false;
        p.d_scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor_;
        p.cublas_pipeline = &pipeline_;
        p.weights.key_proj_bf16 = d_w_key.as<const __nv_bfloat16>();
        p.weights.value_proj_bf16 = d_w_val.as<const __nv_bfloat16>();
        p.weights.proj_precision = CublasLtPrecision::BF16;
        p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
        p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
        p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
        p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
        p.cfg = cfg;
        ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);

        ASSERT_EQ(ple_conv_commit_or_rollback(
                      PleConvRollbackParams{
                          .d_conv_state = d_state.as<__nv_bfloat16>(),
                          .d_staged_inputs = d_stage.as<const __nv_bfloat16>(),
                          .d_slot_ids = nullptr,
                          .d_accept_counts = d_accept.as<const int32_t>(),
                          .batch_size = 1,
                          .max_slots = 1,
                          .max_spec_steps = kVerifyNt,
                          .cfg = cfg,
                      },
                      stream_.handle),
                  WARP_OK);
    };

    // Eager run.
    d_state.upload(h_init_state.data(), d_state.bytes);
    d_out.fill(kSentinelByteA);
    d_scratch.fill(kSentinelByteB);
    d_abort_obs.fill(0xFFU);
    h_sync_flag->store(kGraphSeq, std::memory_order_release);
    launch_sequence();
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<__nv_bfloat16> eager_out(h_in.size());
    std::vector<__nv_bfloat16> eager_state(state_elems);
    d_out.download(eager_out.data(), d_out.bytes);
    d_state.download(eager_state.data(), d_state.bytes);

    // Capture single CUDA Graph with GpuPollKernel + dequant + projections + PLE + commit!
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    launch_sequence();
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);

    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0U), cudaSuccess);

    // Replay graph while sync_flag starts at 0 and a host thread publishes kGraphSeq mid-flight!
    d_state.upload(h_init_state.data(), d_state.bytes);
    d_out.fill(kSentinelByteB);
    d_scratch.fill(kSentinelByteA);
    d_abort_obs.fill(0xFFU);
    h_sync_flag->store(0U, std::memory_order_release);

    std::thread publisher([h_sync_flag] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        h_sync_flag->store(kGraphSeq, std::memory_order_release);
    });
    const cudaError_t launch_err = cudaGraphLaunch(graph_exec, stream_.handle);
    const cudaError_t sync_err = cudaStreamSynchronize(stream_.handle);
    publisher.join();
    ASSERT_EQ(launch_err, cudaSuccess);
    ASSERT_EQ(sync_err, cudaSuccess);

    uint32_t abort_obs = 0xDEADBEEFU;
    d_abort_obs.download(&abort_obs, sizeof(abort_obs));
    EXPECT_EQ(abort_obs, 0U);

    std::vector<__nv_bfloat16> graph_out(h_in.size());
    std::vector<__nv_bfloat16> graph_state(state_elems);
    d_out.download(graph_out.data(), d_out.bytes);
    d_state.download(graph_state.data(), d_state.bytes);
    EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes), 0);
    EXPECT_EQ(std::memcmp(graph_state.data(), eager_state.data(), d_state.bytes), 0);

    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

// ============================================================================
// 6. Variable-Length Packed Batch (d_cu_seqlens) + d_conv_mask + In-Place
// ============================================================================

TEST_F(PleGpuTest, PackedVarlenBatchConvMaskAndInPlaceUpdate) {
    // Exercise both cached (E=128) and general (E=100) kernels in both Fused (T=12 <= 16) and
    // Split (T=20 > 16) automatic dispatch paths.
    const std::array<PleConfig, 2U> configs = {{
        make_compact_config(),
        [] {
            PleConfig c = make_compact_config();
            c.hidden_size = 100U;
            return c;
        }(),
    }};
    struct VarlenCase {
        std::vector<int32_t> cu_seqlens;
        std::vector<uint8_t> mask;
        std::array<size_t, 2U> zero_conv_masked_tokens;
    };
    const std::array<VarlenCase, 2U> cases = {{
        {
            .cu_seqlens = {0, 3, 8, 12},
            .mask = {1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0},
            .zero_conv_masked_tokens = {2U, 4U},
        },
        {
            .cu_seqlens = {0, 5, 13, 20},
            .mask = {1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0},
            .zero_conv_masked_tokens = {2U, 6U},
        },
    }};

    uint32_t rng = 0x77771111U;
    for (const PleConfig& cfg : configs) {
        const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
        const size_t state_len = short_conv_state_len(cfg);
        const PleRefWeightsHost w = make_random_weights(cfg, rng);

        GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_cw(w.conv1d_w.size() * sizeof(__nv_bfloat16));
        d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
        d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
        d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
        d_cw.upload(w.conv1d_w.data(), d_cw.bytes);

        for (const VarlenCase& vc : cases) {
            const auto batch_size = static_cast<int32_t>(vc.cu_seqlens.size() - 1U);
            const int32_t total_tokens = vc.cu_seqlens.back();
            const bool is_fused = (total_tokens <= kPleFusedMaxTokens);

            std::vector<__nv_bfloat16> h_in(static_cast<size_t>(total_tokens) * h_dim);
            std::vector<__nv_bfloat16> h_key(static_cast<size_t>(total_tokens) * h_dim);
            std::vector<__nv_bfloat16> h_val(static_cast<size_t>(total_tokens) * cfg.hidden_size);
            for (auto& v : h_in) {
                v = f32_to_bf16(rand_signed(rng, 0.8F));
            }
            for (auto& v : h_key) {
                v = f32_to_bf16(rand_signed(rng, 0.8F));
            }
            for (auto& v : h_val) {
                v = f32_to_bf16(rand_signed(rng, 0.8F));
            }

            std::vector<double> in_f64(h_in.size());
            std::vector<double> key_f64(h_key.size());
            std::vector<double> val_f64(h_val.size());
            for (size_t i = 0U; i < h_in.size(); ++i) {
                in_f64[i] = static_cast<double>(bf16_to_f32(h_in[i]));
                key_f64[i] = static_cast<double>(bf16_to_f32(h_key[i]));
            }
            for (size_t i = 0U; i < h_val.size(); ++i) {
                val_f64[i] = static_cast<double>(bf16_to_f32(h_val[i]));
            }
            std::vector<std::vector<double>> ref_states(
                static_cast<size_t>(batch_size), std::vector<double>(h_dim * state_len, 0.0));
            std::vector<double> ref_out;
            ple_layer_ref_f64(cfg, in_f64, key_f64, val_f64, w, vc.cu_seqlens, &vc.mask, true, true,
                              ref_states, ref_out);

            GpuBuf d_hidden(h_in.size() * sizeof(__nv_bfloat16));
            GpuBuf d_key(h_key.size() * sizeof(__nv_bfloat16));
            GpuBuf d_val(h_val.size() * sizeof(__nv_bfloat16));
            GpuBuf d_cu(vc.cu_seqlens.size() * sizeof(int32_t));
            GpuBuf d_mask(vc.mask.size());
            GpuBuf d_states(static_cast<size_t>(batch_size) * h_dim * state_len *
                            sizeof(__nv_bfloat16));
            d_hidden.upload(h_in.data(), d_hidden.bytes);
            d_key.upload(h_key.data(), d_key.bytes);
            d_val.upload(h_val.data(), d_val.bytes);
            d_cu.upload(vc.cu_seqlens.data(), d_cu.bytes);
            d_mask.upload(vc.mask.data(), d_mask.bytes);
            d_states.fill(0U);

            std::array<__nv_bfloat16*, 3U> state_ptrs_host{};
            for (int32_t b = 0; b < batch_size; ++b) {
                state_ptrs_host[static_cast<size_t>(b)] =
                    d_states.as<__nv_bfloat16>() + (static_cast<size_t>(b) * h_dim * state_len);
            }
            GpuBuf d_state_ptrs(state_ptrs_host.size() * sizeof(__nv_bfloat16*));
            d_state_ptrs.upload(state_ptrs_host.data(), d_state_ptrs.bytes);

            PleScratchPlan plan{};
            ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(total_tokens), plan),
                      WARP_OK);
            GpuBuf d_scratch(plan.total_bytes);
            d_scratch.fill(kSentinelByteA);

            // Exercise in-place update: d_hidden_out == d_hidden_states.
            PleLayerParams p{};
            p.d_hidden_states = d_hidden.as<const __nv_bfloat16>();
            p.d_hidden_out = d_hidden.as<__nv_bfloat16>();
            p.residual_add = true;
            p.d_key_proj_out = d_key.as<const __nv_bfloat16>();
            p.d_value_proj_out = d_val.as<const __nv_bfloat16>();
            p.d_conv_state_ptrs = d_state_ptrs.as<__nv_bfloat16* const>();
            p.d_cu_seqlens = d_cu.as<const int32_t>();
            p.d_conv_mask = d_mask.as<const uint8_t>();
            p.batch_size = batch_size;
            p.seq_len = 0;
            p.total_tokens = total_tokens;
            p.mutate_conv_state = true;
            p.d_scratch = d_scratch.ptr;
            p.scratch_bytes = d_scratch.bytes;
            p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
            p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
            p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
            p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
            p.cfg = cfg;

            {
                const PdlScope pdl;
                ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            std::vector<__nv_bfloat16> got(h_in.size());
            d_hidden.download(got.data(), d_hidden.bytes);
            double max_err = 0.0;
            for (size_t i = 0U; i < got.size(); ++i) {
                max_err = std::max(
                    max_err, std::fabs(static_cast<double>(bf16_to_f32(got[i])) - ref_out[i]));
            }
            const double tol = is_fused ? 0.05 : 0.08;
            EXPECT_LT(max_err, tol) << "E=" << cfg.hidden_size << " T=" << total_tokens;

            // Masked tokens with local_t < dilation (3) and zero initial state have conv_out == 0
            // AND gated_value == 0 -> output must equal hidden_in bit-for-bit!
            for (const size_t masked_t : vc.zero_conv_masked_tokens) {
                EXPECT_EQ(std::memcmp(got.data() + (masked_t * h_dim),
                                      h_in.data() + (masked_t * h_dim),
                                      h_dim * sizeof(__nv_bfloat16)),
                          0)
                    << "Masked token " << masked_t
                    << " leaked non-zero gated_value (E=" << cfg.hidden_size
                    << ", T=" << total_tokens << ")";
            }
        }
    }
}

TEST_F(PleGpuTest, SmallHiddenScratchPlanCoversFp8AndMxfp8Quant) {
    // Small hidden_size with large ple_embed_dim=2048 at NT=1: activation quantization tail
    // exceeds the 3*hc_hidden slice tail, so compute_ple_scratch_plan must cover both FP8 & MXFP8.
    uint32_t rng = 0x31415926U;
    for (const uint32_t hidden_size : {64U, 256U}) {
        PleConfig cfg{};
        cfg.hidden_size = hidden_size;
        cfg.hc_count = 4U;
        cfg.ple_embed_dim = 2048U;
        cfg.ngram_size = 3U;
        cfg.heads_per_ngram = 8U;
        cfg.row_count = 4096ULL;
        ASSERT_EQ(validate_ple_config(cfg), WARP_OK);

        constexpr int32_t kTokens = 1;
        const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
        const size_t e_dim = cfg.hidden_size;
        const size_t k_dim = cfg.ple_embed_dim;

        PleScratchPlan plan{};
        ASSERT_EQ(compute_ple_scratch_plan(cfg, static_cast<uint32_t>(kTokens), plan), WARP_OK);
        EXPECT_EQ(plan.total_bytes % kPleScratchAlignBytes, 0U);
        GpuBuf d_scratch(plan.total_bytes);

        const PleRefWeightsHost w = make_random_weights(cfg, rng);
        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(kTokens) * k_dim);
        std::vector<__nv_bfloat16> h_in(static_cast<size_t>(kTokens) * h_dim);
        for (auto& v : h_emb) {
            v = f32_to_bf16(rand_signed(rng, 0.5F));
        }
        for (auto& v : h_in) {
            v = f32_to_bf16(rand_signed(rng, 0.5F));
        }

        std::vector<double> key_ref;
        std::vector<double> val_ref;
        matmul_ref_bf16_f64(h_emb, w.key_proj, kTokens, h_dim, k_dim, key_ref);
        matmul_ref_bf16_f64(h_emb, w.value_proj, kTokens, e_dim, k_dim, val_ref);
        std::vector<double> h_in_f64(h_in.size());
        for (size_t i = 0U; i < h_in.size(); ++i) {
            h_in_f64[i] = static_cast<double>(bf16_to_f32(h_in[i]));
        }
        std::vector<std::vector<double>> ref_states = {
            std::vector<double>(h_dim * short_conv_state_len(cfg), 0.0)};
        std::vector<double> ref_out;
        ple_layer_ref_f64(cfg, h_in_f64, key_ref, val_ref, w, {0, kTokens}, nullptr, true, false,
                          ref_states, ref_out);

        GpuBuf d_emb(h_emb.size() * sizeof(__nv_bfloat16));
        GpuBuf d_in(h_in.size() * sizeof(__nv_bfloat16));
        GpuBuf d_out(h_in.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nk(w.norm_key_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nq(w.norm_query_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_nc(w.norm_conv_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_cw(w.conv1d_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_wk_bf16(w.key_proj.size() * sizeof(__nv_bfloat16));
        GpuBuf d_wv_bf16(w.value_proj.size() * sizeof(__nv_bfloat16));
        d_emb.upload(h_emb.data(), d_emb.bytes);
        d_in.upload(h_in.data(), d_in.bytes);
        d_nk.upload(w.norm_key_w.data(), d_nk.bytes);
        d_nq.upload(w.norm_query_w.data(), d_nq.bytes);
        d_nc.upload(w.norm_conv_w.data(), d_nc.bytes);
        d_cw.upload(w.conv1d_w.data(), d_cw.bytes);
        d_wk_bf16.upload(w.key_proj.data(), d_wk_bf16.bytes);
        d_wv_bf16.upload(w.value_proj.data(), d_wv_bf16.bytes);

        for (const CublasLtPrecision prec : {CublasLtPrecision::FP8, CublasLtPrecision::MXFP8}) {
            prepare_proj_keys(cfg, prec);
            GpuBuf d_wk_q(w.key_proj.size());
            GpuBuf d_wv_q(w.value_proj.size());
            const size_t sk_bytes =
                (prec == CublasLtPrecision::FP8)
                    ? 256U
                    : warp::kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(h_dim),
                                                              static_cast<int64_t>(k_dim));
            const size_t sv_bytes =
                (prec == CublasLtPrecision::FP8)
                    ? 256U
                    : warp::kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(e_dim),
                                                              static_cast<int64_t>(k_dim));
            GpuBuf d_sk(sk_bytes);
            GpuBuf d_sv(sv_bytes);
            if (prec == CublasLtPrecision::FP8) {
                GpuBuf d_amax(warp::kernels::kActAmaxScratchBytes);
                ASSERT_EQ(warp::kernels::act_fp8_bf16(d_wk_bf16.as<const __nv_bfloat16>(),
                                                      d_wk_q.as<uint8_t>(), d_sk.as<float>(),
                                                      static_cast<int64_t>(h_dim),
                                                      static_cast<int64_t>(k_dim), d_amax.ptr,
                                                      d_amax.bytes, stream_.handle),
                          WARP_OK);
                ASSERT_EQ(warp::kernels::act_fp8_bf16(d_wv_bf16.as<const __nv_bfloat16>(),
                                                      d_wv_q.as<uint8_t>(), d_sv.as<float>(),
                                                      static_cast<int64_t>(e_dim),
                                                      static_cast<int64_t>(k_dim), d_amax.ptr,
                                                      d_amax.bytes, stream_.handle),
                          WARP_OK);
            } else {
                ASSERT_EQ(warp::kernels::act_mxfp8_g32_bf16(
                              d_wk_bf16.as<const __nv_bfloat16>(), d_wk_q.as<uint8_t>(),
                              d_sk.as<uint8_t>(), static_cast<int64_t>(h_dim),
                              static_cast<int64_t>(k_dim), stream_.handle),
                          WARP_OK);
                ASSERT_EQ(warp::kernels::act_mxfp8_g32_bf16(
                              d_wv_bf16.as<const __nv_bfloat16>(), d_wv_q.as<uint8_t>(),
                              d_sv.as<uint8_t>(), static_cast<int64_t>(e_dim),
                              static_cast<int64_t>(k_dim), stream_.handle),
                          WARP_OK);
            }

            d_out.fill(kSentinelByteA);
            d_scratch.fill(kSentinelByteB);
            PleLayerParams p{};
            p.d_hidden_states = d_in.as<const __nv_bfloat16>();
            p.d_hidden_out = d_out.as<__nv_bfloat16>();
            p.residual_add = true;
            p.d_ple_embeddings = d_emb.as<const __nv_bfloat16>();
            p.batch_size = 1;
            p.seq_len = kTokens;
            p.total_tokens = kTokens;
            p.mutate_conv_state = false;
            p.d_scratch = d_scratch.ptr;
            p.scratch_bytes = d_scratch.bytes;
            p.cublas_executor = &executor_;
            p.cublas_pipeline = &pipeline_;
            p.weights.key_proj_q = d_wk_q.ptr;
            p.weights.key_proj_scale = d_sk.ptr;
            p.weights.value_proj_q = d_wv_q.ptr;
            p.weights.value_proj_scale = d_sv.ptr;
            p.weights.proj_precision = prec;
            p.weights.norm_key_w = d_nk.as<const __nv_bfloat16>();
            p.weights.norm_query_w = d_nq.as<const __nv_bfloat16>();
            p.weights.norm_conv_w = d_nc.as<const __nv_bfloat16>();
            p.weights.conv1d_w = d_cw.as<const __nv_bfloat16>();
            p.cfg = cfg;

            {
                const PdlScope pdl;
                ASSERT_EQ(ple_layer_forward(p, stream_.handle), WARP_OK)
                    << "E=" << hidden_size << " prec=" << static_cast<int>(prec);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            std::vector<__nv_bfloat16> got(h_in.size());
            d_out.download(got.data(), d_out.bytes);
            double max_err = 0.0;
            for (size_t i = 0U; i < got.size(); ++i) {
                const float fv = bf16_to_f32(got[i]);
                ASSERT_TRUE(std::isfinite(fv));
                max_err = std::max(max_err, std::fabs(static_cast<double>(fv) - ref_out[i]));
            }
            EXPECT_LT(max_err, 0.25) << "E=" << hidden_size << " prec=" << static_cast<int>(prec);
        }
    }
}

TEST_F(PleGpuTest, NegativeGuardsPreserveSentinelOutputs) {
    const PleConfig cfg = make_compact_config();
    PleConfig bad_cfg = cfg;
    bad_cfg.ple_embed_dim = 100U;
    EXPECT_EQ(ple_prepare(bad_cfg), WARP_ERR_INVALID_ARG);

    EXPECT_EQ(ple_wait_pinned_flag(PleSyncWaitParams{.expected_seq = 0U}, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ple_wait_pinned_flag(PleSyncWaitParams{.expected_seq = kPleSyncAbortBit | 1U},
                                   stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ple_wait_pinned_flag(PleSyncWaitParams{.expected_seq = 1U}, stream_.handle),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(ple_conv_snapshot(nullptr, nullptr, cfg, stream_.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ple_conv_restore(nullptr, nullptr, cfg, stream_.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(ple_conv_commit_or_rollback(PleConvRollbackParams{.cfg = cfg}, stream_.handle),
              WARP_ERR_INVALID_ARG);

    // Insufficient scratch leaves sentinel-filled hidden_out untouched.
    const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
    GpuBuf d_in(h_dim * sizeof(__nv_bfloat16));
    GpuBuf d_out(h_dim * sizeof(__nv_bfloat16));
    GpuBuf d_w(h_dim * cfg.ple_conv_kernel_size * sizeof(__nv_bfloat16));
    GpuBuf d_small_scratch(256U);
    d_out.fill(kSentinelByteA);

    PleLayerParams bad_p{};
    bad_p.d_hidden_states = d_in.as<const __nv_bfloat16>();
    bad_p.d_hidden_out = d_out.as<__nv_bfloat16>();
    bad_p.d_key_proj_out = d_in.as<const __nv_bfloat16>();
    bad_p.d_value_proj_out = d_in.as<const __nv_bfloat16>();
    bad_p.d_scratch = d_small_scratch.ptr;
    bad_p.scratch_bytes = d_small_scratch.bytes;
    bad_p.weights.norm_key_w = d_w.as<const __nv_bfloat16>();
    bad_p.weights.norm_query_w = d_w.as<const __nv_bfloat16>();
    bad_p.weights.norm_conv_w = d_w.as<const __nv_bfloat16>();
    bad_p.weights.conv1d_w = d_w.as<const __nv_bfloat16>();
    bad_p.cfg = cfg;
    EXPECT_EQ(ple_layer_forward(bad_p, stream_.handle), WARP_ERR_INVALID_ARG);

    std::vector<uint8_t> check(d_out.bytes, 0U);
    d_out.download(check.data(), check.size());
    for (const uint8_t b : check) {
        EXPECT_EQ(b, kSentinelByteA);
    }

    // Invalid value_proj or uninitialized pipeline must fail BEFORE launching dequant, activation
    // quantization, or key_proj onto stream (both d_scratch and d_hidden_out remain untouched!).
    prepare_proj_keys(cfg, CublasLtPrecision::BF16);
    prepare_proj_keys(cfg, CublasLtPrecision::MXFP8);
    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, 1U, plan), WARP_OK);
    GpuBuf d_scratch(plan.total_bytes);
    GpuBuf d_packed(static_cast<size_t>(ple_ngram_heads(cfg)) * kPleRowBytes);
    GpuBuf d_wk_bf16(h_dim * cfg.ple_embed_dim * sizeof(__nv_bfloat16));
    GpuBuf d_wv_bf16(static_cast<size_t>(cfg.hidden_size) * cfg.ple_embed_dim *
                     sizeof(__nv_bfloat16));
    GpuBuf d_wk_mx(h_dim * cfg.ple_embed_dim);
    GpuBuf d_wv_mx(static_cast<size_t>(cfg.hidden_size) * cfg.ple_embed_dim);
    GpuBuf d_sk_mx(warp::kernels::mxfp8_scale_buffer_bytes(
        static_cast<int64_t>(h_dim), static_cast<int64_t>(cfg.ple_embed_dim)));

    const auto assert_untouched = [&]() {
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
        std::vector<uint8_t> out_bytes(d_out.bytes, 0U);
        std::vector<uint8_t> scr_bytes(d_scratch.bytes, 0U);
        d_out.download(out_bytes.data(), out_bytes.size());
        d_scratch.download(scr_bytes.data(), scr_bytes.size());
        for (const uint8_t b : out_bytes) {
            ASSERT_EQ(b, kSentinelByteA);
        }
        for (const uint8_t b : scr_bytes) {
            ASSERT_EQ(b, kSentinelByteB);
        }
    };

    // Case 1: BF16 with valid key_proj + d_packed_rows, null value_proj_bf16.
    d_out.fill(kSentinelByteA);
    d_scratch.fill(kSentinelByteB);
    PleLayerParams bad_proj{};
    bad_proj.d_hidden_states = d_in.as<const __nv_bfloat16>();
    bad_proj.d_hidden_out = d_out.as<__nv_bfloat16>();
    bad_proj.d_packed_rows = d_packed.as<const uint8_t>();
    bad_proj.batch_size = 1;
    bad_proj.seq_len = 1;
    bad_proj.total_tokens = 1;
    bad_proj.d_scratch = d_scratch.ptr;
    bad_proj.scratch_bytes = d_scratch.bytes;
    bad_proj.cublas_executor = &executor_;
    bad_proj.cublas_pipeline = &pipeline_;
    bad_proj.weights.key_proj_bf16 = d_wk_bf16.as<const __nv_bfloat16>();
    bad_proj.weights.value_proj_bf16 = nullptr;
    bad_proj.weights.proj_precision = CublasLtPrecision::BF16;
    bad_proj.weights.norm_key_w = d_w.as<const __nv_bfloat16>();
    bad_proj.weights.norm_query_w = d_w.as<const __nv_bfloat16>();
    bad_proj.weights.norm_conv_w = d_w.as<const __nv_bfloat16>();
    bad_proj.weights.conv1d_w = d_w.as<const __nv_bfloat16>();
    bad_proj.cfg = cfg;
    EXPECT_EQ(ple_layer_forward(bad_proj, stream_.handle), WARP_ERR_INVALID_ARG);
    assert_untouched();

    // Case 2: MXFP8 with valid key_proj + scale + value_proj_q, null value_proj_scale.
    d_out.fill(kSentinelByteA);
    d_scratch.fill(kSentinelByteB);
    bad_proj.weights.proj_precision = CublasLtPrecision::MXFP8;
    bad_proj.weights.key_proj_q = d_wk_mx.ptr;
    bad_proj.weights.key_proj_scale = d_sk_mx.ptr;
    bad_proj.weights.value_proj_q = d_wv_mx.ptr;
    bad_proj.weights.value_proj_scale = nullptr;
    EXPECT_EQ(ple_layer_forward(bad_proj, stream_.handle), WARP_ERR_INVALID_ARG);
    assert_untouched();

    // Case 3: Uninitialized CublasLtPipelineState with valid BF16 weights.
    d_out.fill(kSentinelByteA);
    d_scratch.fill(kSentinelByteB);
    CublasLtPipelineState empty_pipeline{};
    bad_proj.cublas_pipeline = &empty_pipeline;
    bad_proj.weights.proj_precision = CublasLtPrecision::BF16;
    bad_proj.weights.key_proj_bf16 = d_wk_bf16.as<const __nv_bfloat16>();
    bad_proj.weights.value_proj_bf16 = d_wv_bf16.as<const __nv_bfloat16>();
    EXPECT_EQ(ple_layer_forward(bad_proj, stream_.handle), WARP_ERR_INVALID_ARG);
    assert_untouched();
}

} // namespace
} // namespace warp::ple
