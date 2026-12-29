#include "warp/pdl_state.hpp"
#include "warp/qsa/qsa.hpp"
#include "warp/qsa/qsa_types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace warp::qsa {
namespace {

constexpr uint8_t kByteSentinel = 0xA5U;
constexpr uint16_t kBf16SentinelBits = 0x7E5AU; // quiet NaN sentinel
constexpr uint32_t kF32SentinelBits = 0x7FC0DEADU;
constexpr int32_t kI32Sentinel = 0x5A5A5A5A;

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    explicit DevBuf(size_t n = 0U) : count(n) {
        if (n > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n * sizeof(T)), cudaSuccess);
            ptr = static_cast<T*>(raw);
        }
    }
    explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) { upload(host); }
    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&&) = delete;
    DevBuf& operator=(DevBuf&&) = delete;

    void upload(const std::vector<T>& host, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(host.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(
            cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> out(count);
        if (count > 0U) {
            EXPECT_EQ(
                cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        return out;
    }

    void fill_byte(uint8_t byte_val, cudaStream_t stream = nullptr) const {
        if (count > 0U) {
            ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, count * sizeof(T), stream), cudaSuccess);
        }
    }

    void fill_value(T val, cudaStream_t stream = nullptr) const {
        if (count > 0U) {
            std::vector<T> pat(count, val);
            upload(pat, stream);
        }
    }
};

struct ScopedStream {
    cudaStream_t handle = nullptr;
    ScopedStream() = default;
    ~ScopedStream() noexcept {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
    void init() {
        ASSERT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
};

[[nodiscard]] int query_sm_count() {
    int dev = 0;
    EXPECT_EQ(cudaGetDevice(&dev), cudaSuccess);
    int sms = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), cudaSuccess);
    return (sms > 0) ? sms : 36;
}

[[nodiscard]] __nv_bfloat16 f32_to_bf16(float v) noexcept {
    return __float2bfloat16_rn(v);
}
[[nodiscard]] float bf16_to_f32(__nv_bfloat16 v) noexcept {
    return __bfloat162float(v);
}
[[nodiscard]] uint16_t bf16_bits(__nv_bfloat16 v) noexcept {
    return __bfloat16_as_ushort(v);
}
[[nodiscard]] __nv_bfloat16 bf16_from_bits(uint16_t b) noexcept {
    return __ushort_as_bfloat16(b);
}
[[nodiscard]] float f32_from_bits(uint32_t b) noexcept {
    float v = 0.0F;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

[[nodiscard]] bool has_bf16_sentinel(const std::vector<__nv_bfloat16>& buf) noexcept {
    for (const __nv_bfloat16 v : buf) {
        if (bf16_bits(v) == kBf16SentinelBits) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool has_i32_sentinel(const std::vector<int32_t>& buf) noexcept {
    for (const int32_t v : buf) {
        if (v == kI32Sentinel) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Independent Clean-Room CPU Oracles (FP64 / FP32)
// ============================================================================

void cpu_mrope_cos_sin(const QsaConfig& cfg, const std::vector<int32_t>& positions,
                       int total_tokens, bool positions_are_3d, std::vector<float>& cos_out,
                       std::vector<float>& sin_out) {
    const uint32_t half_dim = cfg.rotary_dim / 2U;
    std::vector<float> inv_freq;
    ASSERT_EQ(compute_mrope_inv_freq(cfg, inv_freq), WARP_OK);
    std::vector<uint8_t> axis_map;
    ASSERT_EQ(compute_mrope_axis_map(cfg, axis_map), WARP_OK);

    cos_out.resize(static_cast<size_t>(total_tokens) * half_dim);
    sin_out.resize(static_cast<size_t>(total_tokens) * half_dim);

    for (int t = 0; t < total_tokens; ++t) {
        for (uint32_t j = 0U; j < half_dim; ++j) {
            const uint32_t axis = positions_are_3d ? static_cast<uint32_t>(axis_map[j]) : 0U;
            const int32_t pos =
                positions[(static_cast<size_t>(axis) * static_cast<size_t>(total_tokens)) + t];
            const double angle = static_cast<double>(pos) * static_cast<double>(inv_freq[j]);
            const size_t idx = (static_cast<size_t>(t) * half_dim) + j;
            cos_out[idx] = static_cast<float>(std::cos(angle));
            sin_out[idx] = static_cast<float>(std::sin(angle));
        }
    }
}

void cpu_rmsnorm_one_plus_w(const float* x, const __nv_bfloat16* w, float* out, uint32_t dim,
                            float eps) {
    double ss = 0.0;
    for (uint32_t i = 0U; i < dim; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const double inv_rms =
        1.0 / std::sqrt((ss / static_cast<double>(dim)) + static_cast<double>(eps));
    for (uint32_t i = 0U; i < dim; ++i) {
        out[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms *
                                    (1.0 + static_cast<double>(bf16_to_f32(w[i]))));
    }
}

void cpu_apply_partial_mrope(float* vec, const float* cos_half, const float* sin_half,
                             uint32_t rotary_dim) {
    const uint32_t half = rotary_dim / 2U;
    for (uint32_t j = 0U; j < half; ++j) {
        const double x0 = vec[j];
        const double x1 = vec[j + half];
        const double c = cos_half[j];
        const double s = sin_half[j];
        vec[j] = static_cast<float>((x0 * c) - (x1 * s));
        vec[j + half] = static_cast<float>((x1 * c) + (x0 * s));
    }
}

void cpu_fwht256_f64(const double* in, double* out) {
    std::copy(in, in + 256, out);
    for (int stride = 1; stride < 256; stride <<= 1) {
        for (int base = 0; base < 256; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const double a = out[base + i];
                const double b = out[base + stride + i];
                out[base + i] = a + b;
                out[base + stride + i] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        out[i] /= 16.0;
    }
}

[[nodiscard]] double cpu_sigmoid_f64(double x) noexcept {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
}

void cpu_quant_dequant_int8_vec(const float* in, float* out, uint32_t dim, uint32_t group_size) {
    for (uint32_t g = 0U; g < dim; g += group_size) {
        float amax = 0.0F;
        for (uint32_t i = 0U; i < group_size; ++i) {
            amax = std::max(amax, std::abs(in[g + i]));
        }
        const __half sh =
            (amax > 0.0F) ? __float2half_rn(std::min(amax / 127.0F, 65504.0F)) : __float2half(0.0F);
        const float sf = __half2float(sh);
        for (uint32_t i = 0U; i < group_size; ++i) {
            if (sf > 0.0F) {
                const float q = std::clamp(std::nearbyint(in[g + i] / sf), -127.0F, 127.0F);
                out[g + i] = q * sf;
            } else {
                out[g + i] = 0.0F;
            }
        }
    }
}

[[nodiscard]] float cpu_ue4m3_to_f32(uint8_t code) noexcept {
    const uint32_t exp = (code >> 3U) & 0xFU;
    const uint32_t mant = code & 0x7U;
    if (exp == 0U) {
        return static_cast<float>(mant) * (1.0F / 512.0F);
    }
    return (1.0F + (static_cast<float>(mant) / 8.0F)) * std::ldexp(1.0F, static_cast<int>(exp) - 7);
}

[[nodiscard]] uint8_t cpu_f32_to_ue4m3_sat(float v) noexcept {
    if (!(v > 0.0F)) {
        return 0U;
    }
    const float clamped = std::clamp(v, 1.0F / 512.0F, 448.0F);
    uint8_t best = 1U;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint32_t c = 1U; c <= 0x7EU; ++c) {
        const float val = cpu_ue4m3_to_f32(static_cast<uint8_t>(c));
        const float err = std::abs(val - clamped);
        if (err < best_err || (err == best_err && ((c & 1U) == 0U))) {
            best_err = err;
            best = static_cast<uint8_t>(c);
        }
    }
    return best;
}

[[nodiscard]] float cpu_quant_dequant_e2m1(float v) noexcept {
    constexpr std::array<float, 8> kMags = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float ax = std::abs(v);
    uint32_t m = 0U;
    if (ax > 0.25F) {
        m = 1U;
    }
    if (ax >= 0.75F) {
        m = 2U;
    }
    if (ax > 1.25F) {
        m = 3U;
    }
    if (ax >= 1.75F) {
        m = 4U;
    }
    if (ax > 2.5F) {
        m = 5U;
    }
    if (ax >= 3.5F) {
        m = 6U;
    }
    if (ax > 5.0F) {
        m = 7U;
    }
    return std::copysign(kMags[m], v);
}

void cpu_quant_dequant_nvfp4_fwht256_vec(const float* in_spatial, float* out_spatial) {
    std::array<double, 256> in_d{};
    std::array<double, 256> rot_d{};
    for (int i = 0; i < 256; ++i) {
        in_d[i] = in_spatial[i];
    }
    cpu_fwht256_f64(in_d.data(), rot_d.data());

    float vec_amax = 0.0F;
    std::array<float, 256> rot_f{};
    for (int i = 0; i < 256; ++i) {
        rot_f[i] = static_cast<float>(rot_d[i]);
        vec_amax = std::max(vec_amax, std::abs(rot_f[i]));
    }
    const float g_scale = (vec_amax > 0.0F) ? (vec_amax / (448.0F * 6.0F)) : 1.0F;

    std::array<double, 256> dq_rot{};
    for (int g = 0; g < 256; g += 16) {
        float grp_amax = 0.0F;
        for (int i = 0; i < 16; ++i) {
            grp_amax = std::max(grp_amax, std::abs(rot_f[g + i]));
        }
        if (grp_amax > 0.0F) {
            const uint8_t s_u8 = cpu_f32_to_ue4m3_sat(grp_amax / (6.0F * g_scale));
            const float tot = cpu_ue4m3_to_f32(s_u8) * g_scale;
            for (int i = 0; i < 16; ++i) {
                dq_rot[g + i] =
                    static_cast<double>(cpu_quant_dequant_e2m1(rot_f[g + i] / tot) * tot);
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                dq_rot[g + i] = 0.0;
            }
        }
    }
    std::array<double, 256> spatial_d{};
    cpu_fwht256_f64(dq_rot.data(), spatial_d.data());
    for (int i = 0; i < 256; ++i) {
        out_spatial[i] = static_cast<float>(spatial_d[i]);
    }
}

void cpu_sparse_attn_exact_row(const QsaConfig& cfg, const std::vector<float>& q_spatial,
                               const std::vector<float>& gate_row,
                               const std::vector<float>& k_all_spatial,
                               const std::vector<float>& v_all_spatial, const int32_t* sel_indices,
                               int sel_count, std::vector<float>& o_out) {
    const uint32_t qh = cfg.num_q_heads;
    const uint32_t kvh = cfg.num_kv_heads;
    const uint32_t hd = cfg.head_dim;
    const uint32_t group_sz = qh / kvh;

    o_out.assign(static_cast<size_t>(qh) * hd, 0.0F);
    if (sel_count <= 0) {
        return;
    }

    std::vector<double> logits(static_cast<size_t>(sel_count));
    for (uint32_t h = 0U; h < qh; ++h) {
        const uint32_t kv_h = h / group_sz;
        const float* qh_ptr = q_spatial.data() + (static_cast<size_t>(h) * hd);

        double max_l = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < sel_count; ++i) {
            const int32_t pos = sel_indices[i];
            const float* kh_ptr =
                k_all_spatial.data() + (((static_cast<size_t>(pos) * kvh) + kv_h) * hd);
            double dot = 0.0;
            for (uint32_t d = 0U; d < hd; ++d) {
                dot += static_cast<double>(qh_ptr[d]) * static_cast<double>(kh_ptr[d]);
            }
            logits[i] = dot * static_cast<double>(cfg.attn_scale);
            max_l = std::max(max_l, logits[i]);
        }

        double denom = 0.0;
        for (int i = 0; i < sel_count; ++i) {
            logits[i] = std::exp(logits[i] - max_l);
            denom += logits[i];
        }

        std::vector<double> acc(hd, 0.0);
        for (int i = 0; i < sel_count; ++i) {
            const double w = logits[i] / denom;
            const int32_t pos = sel_indices[i];
            const float* vh_ptr =
                v_all_spatial.data() + (((static_cast<size_t>(pos) * kvh) + kv_h) * hd);
            for (uint32_t d = 0U; d < hd; ++d) {
                acc[d] += w * static_cast<double>(vh_ptr[d]);
            }
        }

        const float* gh_ptr = gate_row.data() + (static_cast<size_t>(h) * hd);
        for (uint32_t d = 0U; d < hd; ++d) {
            o_out[(static_cast<size_t>(h) * hd) + d] =
                static_cast<float>(acc[d] * cpu_sigmoid_f64(static_cast<double>(gh_ptr[d])));
        }
    }
}

[[nodiscard]] std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float stddev) {
    std::normal_distribution<float> dist(0.0F, stddev);
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0U; i < n; ++i) {
        v[i] = f32_to_bf16(dist(rng));
    }
    return v;
}

[[nodiscard]] std::vector<uint32_t> shuffled_block_table(uint32_t num_blocks, uint32_t seed) {
    std::vector<uint32_t> table(num_blocks);
    std::iota(table.begin(), table.end(), 0U);
    std::mt19937 rng(seed);
    std::shuffle(table.begin(), table.end(), rng);
    return table;
}

struct ErrorStats {
    float max_abs = 0.0F;
    double rel_l2 = 0.0;
    double cosine = 0.0;
};

[[nodiscard]] ErrorStats compare_bf16_vs_f32(const std::vector<__nv_bfloat16>& got,
                                             const std::vector<float>& ref) {
    EXPECT_EQ(got.size(), ref.size());
    ErrorStats st{};
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    for (size_t i = 0U; i < got.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got[i]));
        const double r = static_cast<double>(ref[i]);
        EXPECT_TRUE(std::isfinite(g)) << "Non-finite output at index " << i;
        const double diff = std::abs(g - r);
        st.max_abs = std::max(st.max_abs, static_cast<float>(diff));
        err_sq += diff * diff;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    st.cosine = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 1.0;
    return st;
}

// ============================================================================
// Test 1: 3D M-RoPE Parity vs Clean-Room Formula
// ============================================================================
TEST(QsaGpuTest, Mrope3dParity) {
    ScopedStream stream;
    stream.init();

    const QsaConfig cfg{};
    ASSERT_EQ(qsa_prepare(cfg), WARP_OK);

    std::vector<float> inv_freq;
    ASSERT_EQ(compute_mrope_inv_freq(cfg, inv_freq), WARP_OK);
    DevBuf<float> d_inv_freq(inv_freq);

    const int T = 16;
    const uint32_t half_dim = cfg.rotary_dim / 2U;
    // Mixed multimodal (T, H, W) positions including large context offsets.
    std::vector<int32_t> pos_3d = {
        0, 1, 2, 2, 2, 2, 5, 17, 64, 511, 4095, 32768, 65535, 90000, 131071, 200000,
        0, 1, 2, 2, 3, 3, 5, 18, 65, 512, 4096, 32768, 65535, 90001, 131071, 200000,
        0, 1, 2, 3, 2, 3, 5, 19, 66, 513, 4097, 32768, 65535, 90002, 131071, 200000,
    };
    DevBuf<int32_t> d_pos_3d(pos_3d);
    DevBuf<float> d_cos(static_cast<size_t>(T) * half_dim);
    DevBuf<float> d_sin(static_cast<size_t>(T) * half_dim);

    for (const bool interleaved : {true, false}) {
        for (const bool is_3d : {true, false}) {
            QsaConfig run_cfg = cfg;
            run_cfg.mrope_interleaved = interleaved;

            d_cos.fill_value(f32_from_bits(kF32SentinelBits), stream.handle);
            d_sin.fill_value(f32_from_bits(kF32SentinelBits), stream.handle);

            QsaMropeParams p{};
            p.d_positions = d_pos_3d.ptr;
            p.d_inv_freq = d_inv_freq.ptr;
            p.cos_out = d_cos.ptr;
            p.sin_out = d_sin.ptr;
            p.total_tokens = T;
            p.positions_are_3d = is_3d;
            p.cfg = run_cfg;

            ASSERT_EQ(qsa_mrope_compute(p, stream.handle), WARP_OK);
            const std::vector<float> got_cos = d_cos.download(stream.handle);
            const std::vector<float> got_sin = d_sin.download(stream.handle);

            std::vector<float> ref_cos;
            std::vector<float> ref_sin;
            cpu_mrope_cos_sin(run_cfg, pos_3d, T, is_3d, ref_cos, ref_sin);

            for (size_t i = 0U; i < got_cos.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got_cos[i]));
                ASSERT_TRUE(std::isfinite(got_sin[i]));
                EXPECT_NEAR(got_cos[i], ref_cos[i], 2.0e-5F)
                    << "cos mismatch at " << i << " (interleaved=" << interleaved
                    << ", 3d=" << is_3d << ")";
                EXPECT_NEAR(got_sin[i], ref_sin[i], 2.0e-5F)
                    << "sin mismatch at " << i << " (interleaved=" << interleaved
                    << ", 3d=" << is_3d << ")";
            }
        }
    }
}

// ============================================================================
// Test 2: FWHT256 Self-Inverse + Orthogonality + UE4M3 Scale Bounds
// ============================================================================
TEST(QsaGpuTest, Fwht256SelfInverseAndOrthogonality) {
    ScopedStream stream;
    stream.init();

    QsaConfig cfg{};
    cfg.kv_codec = QsaKvCodec::Nvfp4Fwht256;
    QsaKvBlockGeometry geom{};
    ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

    const int T = 8;
    const uint32_t qh = cfg.num_q_heads;
    const uint32_t kvh = cfg.num_kv_heads;
    const uint32_t hd = cfg.head_dim;
    const uint32_t half_rot = cfg.rotary_dim / 2U;

    std::mt19937 rng(20260421);
    const std::vector<__nv_bfloat16> h_q_proj =
        rand_bf16(rng, static_cast<size_t>(T) * 2U * qh * hd, 1.2F);
    const std::vector<__nv_bfloat16> h_k = rand_bf16(rng, static_cast<size_t>(T) * kvh * hd, 1.1F);
    const std::vector<__nv_bfloat16> h_v = rand_bf16(rng, static_cast<size_t>(T) * kvh * hd, 1.3F);
    const std::vector<__nv_bfloat16> h_q_norm = rand_bf16(rng, hd, 0.25F);
    const std::vector<__nv_bfloat16> h_k_norm = rand_bf16(rng, hd, 0.25F);

    std::vector<int32_t> h_pos(T);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    std::vector<float> h_cos;
    std::vector<float> h_sin;
    cpu_mrope_cos_sin(cfg, h_pos, T, false, h_cos, h_sin);

    DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
    DevBuf<__nv_bfloat16> d_k(h_k);
    DevBuf<__nv_bfloat16> d_v(h_v);
    DevBuf<__nv_bfloat16> d_qn(h_q_norm);
    DevBuf<__nv_bfloat16> d_kn(h_k_norm);
    DevBuf<float> d_cos(h_cos);
    DevBuf<float> d_sin(h_sin);
    DevBuf<int32_t> d_pos(h_pos);

    const uint32_t num_blks = 2U;
    DevBuf<uint32_t> d_bt(std::vector<uint32_t>{1U, 0U});
    DevBuf<uint8_t> d_kv_warp(static_cast<size_t>(num_blks) * geom.sub_block_bytes);
    DevBuf<__nv_bfloat16> d_q_warp(static_cast<size_t>(T) * qh * hd);
    DevBuf<__nv_bfloat16> d_gate_out(static_cast<size_t>(T) * qh * hd);

    d_kv_warp.fill_byte(kByteSentinel, stream.handle);
    d_q_warp.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
    d_gate_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);

    QsaKvAppendParams p{};
    p.q_proj = d_q_proj.ptr;
    p.k_src = d_k.ptr;
    p.v_src = d_v.ptr;
    p.q_norm_w = d_qn.ptr;
    p.k_norm_w = d_kn.ptr;
    p.cos = d_cos.ptr;
    p.sin = d_sin.ptr;
    p.q_out = d_q_warp.ptr;
    p.gate_out = d_gate_out.ptr;
    p.total_rows = T;
    p.d_positions = d_pos.ptr;
    p.kv_table = {d_kv_warp.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
    p.cfg = cfg;
    ASSERT_EQ(qsa_kv_append(p, stream.handle), WARP_OK);

    const auto q_warp = d_q_warp.download(stream.handle);
    const auto kv_warp = d_kv_warp.download(stream.handle);
    ASSERT_FALSE(has_bf16_sentinel(q_warp));

    // Verify all UE4M3 scales in VA_KV strictly <= 0x7E (never 0x7F NaN or bit 7).
    for (int t = 0; t < T; ++t) {
        QsaKvTokenLocation loc{};
        ASSERT_EQ(resolve_qsa_kv_token(cfg, static_cast<uint32_t>(t), loc), WARP_OK);
        const uint32_t phys = (loc.logical_block_idx == 0U) ? 1U : 0U;
        const size_t blk_base = static_cast<size_t>(phys) * geom.sub_block_bytes;
        for (uint32_t b = 0U; b < geom.k_scale_bytes_per_token; ++b) {
            EXPECT_LE(kv_warp[blk_base + loc.k_scales_byte_offset + b], uint8_t{0x7EU});
            EXPECT_LE(kv_warp[blk_base + loc.v_scales_byte_offset + b], uint8_t{0x7EU});
        }
    }

    // Verify FWHT256 self-inverse & orthogonality against clean-room FP64 FWHT256 oracle!
    for (int t = 0; t < T; ++t) {
        for (uint32_t h = 0U; h < qh; ++h) {
            std::vector<float> q_raw(hd);
            std::vector<float> q_prepped(hd);
            for (uint32_t d = 0U; d < hd; ++d) {
                q_raw[d] = bf16_to_f32(
                    h_q_proj[(static_cast<size_t>(t) * 2U * qh * hd) + (h * 2U * hd) + d]);
            }
            cpu_rmsnorm_one_plus_w(q_raw.data(), h_q_norm.data(), q_prepped.data(), hd,
                                   cfg.rms_norm_eps);
            cpu_apply_partial_mrope(
                q_prepped.data(), h_cos.data() + (static_cast<size_t>(t) * half_rot),
                h_sin.data() + (static_cast<size_t>(t) * half_rot), cfg.rotary_dim);

            std::array<double, 256> in_d{};
            std::array<double, 256> rot_d{};
            std::array<double, 256> inv_d{};
            std::array<double, 256> gpu_rot_d{};
            std::array<double, 256> gpu_inv_d{};
            double norm_in = 0.0;
            double norm_gpu = 0.0;
            for (uint32_t d = 0U; d < hd; ++d) {
                in_d[d] = q_prepped[d];
                gpu_rot_d[d] = bf16_to_f32(q_warp[(((static_cast<size_t>(t) * qh) + h) * hd) + d]);
                norm_in += in_d[d] * in_d[d];
                norm_gpu += gpu_rot_d[d] * gpu_rot_d[d];
            }
            cpu_fwht256_f64(in_d.data(), rot_d.data());
            cpu_fwht256_f64(rot_d.data(), inv_d.data());
            cpu_fwht256_f64(gpu_rot_d.data(), gpu_inv_d.data());

            // Orthogonality: ||FWHT(x)||_2 == ||x||_2 within BF16 rounding
            EXPECT_NEAR(norm_gpu, norm_in, norm_in * 0.01);
            // Self-inverse: FWHT(GPU_FWHT(x)) == x within BF16 tolerance
            for (uint32_t d = 0U; d < hd; ++d) {
                EXPECT_NEAR(inv_d[d], in_d[d], 1.0e-12);
                EXPECT_NEAR(gpu_rot_d[d], rot_d[d], std::max(0.03, std::abs(rot_d[d]) * 0.015));
                EXPECT_NEAR(gpu_inv_d[d], in_d[d], std::max(0.03, std::abs(in_d[d]) * 0.015));
            }
        }
    }
}

void run_indexer_topk_lengths(ScopedStream& stream, const std::vector<int>& test_lens) {
    for (const int kv_len : test_lens) {
        QsaConfig cfg{};
        cfg.kv_codec = QsaKvCodec::Nvfp4Fwht256;
        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

        const uint32_t R = cfg.indexer_compress_ratio;
        const uint32_t qh = cfg.indexer_q_heads;
        const uint32_t hd = cfg.indexer_head_dim;
        const uint32_t max_sel = cfg.indexer_budget + R - 1U;
        const uint32_t num_blks =
            static_cast<uint32_t>(compute_qsa_kv_blocks_for_tokens(cfg, kv_len));

        std::mt19937 rng(1000U + static_cast<uint32_t>(kv_len));
        // Generate full kv_len K tokens (with deliberate exact-tie identical groups 10..29!)
        // and evaluate queries on the last `q_eval` tokens (for 32768, prefill in chunks then
        // evaluate 8 decode/verify rows; for <= 4096 evaluate full/tail rows).
        std::vector<__nv_bfloat16> h_k_all = rand_bf16(rng, static_cast<size_t>(kv_len) * hd, 0.9F);
        // Inject 20 exact-tie groups (groups 10..29 identical raw K + identical cos/sin via pos
        // override? No, positions differ so M-RoPE differs — instead make K strictly zero on
        // groups 10..29 so their score is identically +0.0f regardless of M-RoPE!).
        for (int g = 10; g < 30; ++g) {
            for (uint32_t t = 0U; t < R; ++t) {
                const size_t base = static_cast<size_t>((g * R) + t) * hd;
                for (uint32_t d = 0U; d < hd; ++d) {
                    h_k_all[base + d] = f32_to_bf16(0.0F);
                }
            }
        }
        const std::vector<__nv_bfloat16> h_qn = rand_bf16(rng, hd, 0.2F);
        const std::vector<__nv_bfloat16> h_kn = rand_bf16(rng, hd, 0.2F);

        std::vector<int32_t> h_pos_all(kv_len);
        std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
        std::vector<float> h_cos_all;
        std::vector<float> h_sin_all;
        cpu_mrope_cos_sin(cfg, h_pos_all, kv_len, false, h_cos_all, h_sin_all);

        const int q_eval = (kv_len <= 2048) ? 16 : 6;
        const int eval_start = kv_len - q_eval;
        std::vector<__nv_bfloat16> h_q_all(static_cast<size_t>(kv_len) * qh * hd);
        {
            const auto rand_q = rand_bf16(rng, static_cast<size_t>(q_eval) * qh * hd, 1.0F);
            std::copy(rand_q.begin(), rand_q.end(),
                      h_q_all.begin() + (static_cast<size_t>(eval_start) * qh * hd));
        }

        // Compute clean-room CPU oracle on the last q_eval rows
        std::vector<int32_t> oracle_idx_all;
        std::vector<int32_t> oracle_cnt_all;
        // Only need oracle on the last q_eval rows for speed at kv_len=32768!
        const uint32_t total_groups = static_cast<uint32_t>(kv_len) / R;
        const uint32_t half_rot = cfg.rotary_dim / 2U;
        std::vector<float> comp_k(static_cast<size_t>(total_groups) * hd, 0.0F);
        std::vector<float> mean_buf(hd);
        for (uint32_t g = 0U; g < total_groups; ++g) {
            for (uint32_t d = 0U; d < hd; ++d) {
                float sum = 0.0F;
                for (uint32_t t = 0U; t < R; ++t) {
                    sum += bf16_to_f32(h_k_all[(static_cast<size_t>((g * R) + t) * hd) + d]);
                }
                mean_buf[d] = bf16_to_f32(f32_to_bf16(sum / static_cast<float>(R)));
            }
            float* dst = comp_k.data() + (static_cast<size_t>(g) * hd);
            cpu_rmsnorm_one_plus_w(mean_buf.data(), h_kn.data(), dst, hd, cfg.rms_norm_eps);
            cpu_apply_partial_mrope(dst, h_cos_all.data() + (static_cast<size_t>(g * R) * half_rot),
                                    h_sin_all.data() + (static_cast<size_t>(g * R) * half_rot),
                                    cfg.rotary_dim);
            for (uint32_t d = 0U; d < hd; ++d) {
                dst[d] = bf16_to_f32(f32_to_bf16(dst[d]));
            }
        }

        const uint32_t k_groups = cfg.indexer_budget / R;
        const float inv_sqrt_hd = 1.0F / std::sqrt(static_cast<float>(hd));
        oracle_idx_all.assign(static_cast<size_t>(q_eval) * max_sel, -1);
        oracle_cnt_all.assign(static_cast<size_t>(q_eval), 0);
        std::vector<std::vector<float>> oracle_raw_scores(static_cast<size_t>(q_eval));
        for (int qr = 0; qr < q_eval; ++qr) {
            const int r = eval_start + qr;
            const uint32_t eff_kv = static_cast<uint32_t>(r + 1);
            const uint32_t cg = eff_kv / R;
            const uint32_t tail = eff_kv % R;
            const uint32_t sel_g = std::min(cg, k_groups);
            oracle_cnt_all[qr] = static_cast<int32_t>((sel_g * R) + tail);

            std::vector<float> q_prep(static_cast<size_t>(qh) * hd);
            std::vector<float> q_raw(hd);
            for (uint32_t h = 0U; h < qh; ++h) {
                for (uint32_t d = 0U; d < hd; ++d) {
                    q_raw[d] = bf16_to_f32(h_q_all[(((static_cast<size_t>(r) * qh) + h) * hd) + d]);
                }
                float* dst = q_prep.data() + (static_cast<size_t>(h) * hd);
                cpu_rmsnorm_one_plus_w(q_raw.data(), h_qn.data(), dst, hd, cfg.rms_norm_eps);
                cpu_apply_partial_mrope(dst, h_cos_all.data() + (static_cast<size_t>(r) * half_rot),
                                        h_sin_all.data() + (static_cast<size_t>(r) * half_rot),
                                        cfg.rotary_dim);
            }
            std::vector<std::pair<float, uint32_t>> scored(cg);
            oracle_raw_scores[qr].resize(cg);
            for (uint32_t g = 0U; g < cg; ++g) {
                const float* kg = comp_k.data() + (static_cast<size_t>(g) * hd);
                float relu_sum = 0.0F;
                for (uint32_t h = 0U; h < qh; ++h) {
                    const float* qh_ptr = q_prep.data() + (static_cast<size_t>(h) * hd);
                    float dot = 0.0F;
                    for (uint32_t d = 0U; d < hd; ++d) {
                        dot += qh_ptr[d] * kg[d];
                    }
                    relu_sum += std::max(0.0F, dot);
                }
                const float sc = relu_sum * inv_sqrt_hd;
                scored[g] = {sc, g};
                oracle_raw_scores[qr][g] = sc;
            }
            std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            int32_t* out_row = oracle_idx_all.data() + (static_cast<size_t>(qr) * max_sel);
            for (uint32_t s = 0U; s < sel_g; ++s) {
                for (uint32_t off = 0U; off < R; ++off) {
                    out_row[(s * R) + off] = static_cast<int32_t>((scored[s].second * R) + off);
                }
            }
            for (uint32_t t = 0U; t < tail; ++t) {
                out_row[(sel_g * R) + t] = static_cast<int32_t>((cg * R) + t);
            }
        }

        // Upload KV/Q/weights once and populate prefix [0..eval_start) into VA_KV, then evaluate
        // the final q_eval rows.
        DevBuf<uint32_t> d_bt(shuffled_block_table(num_blks, 77U + static_cast<uint32_t>(kv_len)));
        DevBuf<uint8_t> d_kv(static_cast<size_t>(num_blks) * geom.sub_block_bytes);
        DevBuf<__nv_bfloat16> d_qn(h_qn);
        DevBuf<__nv_bfloat16> d_kn(h_kn);
        DevBuf<__nv_bfloat16> d_q_all(h_q_all);
        DevBuf<__nv_bfloat16> d_k_all(h_k_all);
        DevBuf<float> d_cos_all(h_cos_all);
        DevBuf<float> d_sin_all(h_sin_all);
        DevBuf<int32_t> d_pos_all(h_pos_all);

        const size_t tail_bytes = compute_qsa_tail_state_bytes(cfg, 1U, 1U);
        DevBuf<uint8_t> d_tail(tail_bytes);
        const int chunk = 512;
        const size_t scratch_bytes = compute_qsa_scratch_bytes(cfg, static_cast<uint32_t>(chunk),
                                                               static_cast<uint32_t>(kv_len), 36U);
        DevBuf<uint8_t> d_scratch(scratch_bytes);
        DevBuf<int32_t> d_sel_tmp(static_cast<size_t>(chunk) * max_sel);
        DevBuf<int32_t> d_cnt_tmp(chunk);
        DevBuf<int32_t> d_zero_kv_lens(std::vector<int32_t>(chunk, 0));

        // Populate prefix [0 .. eval_start) compressed K groups and tail state once.
        d_kv.fill_byte(kByteSentinel, stream.handle);
        d_tail.fill_byte(0U, stream.handle);
        for (int off = 0; off < eval_start; off += chunk) {
            const int n = std::min(chunk, eval_start - off);
            QsaIndexerParams p{};
            p.q_in = d_q_all.ptr + (static_cast<size_t>(off) * qh * hd);
            p.k_in = d_k_all.ptr + (static_cast<size_t>(off) * hd);
            p.q_norm_w = d_qn.ptr;
            p.k_norm_w = d_kn.ptr;
            p.cos = d_cos_all.ptr + (static_cast<size_t>(off) * half_rot);
            p.sin = d_sin_all.ptr + (static_cast<size_t>(off) * half_rot);
            p.total_rows = n;
            p.max_kv_len = off + n;
            p.d_positions = d_pos_all.ptr + off;
            // Skip discarded prefix-row topk while running full K-compression and tail update.
            p.d_kv_lens = d_zero_kv_lens.ptr;
            p.d_tail_states = d_tail.ptr;
            p.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
            p.scratch = d_scratch.ptr;
            p.scratch_bytes = scratch_bytes;
            p.selected_indices_out = d_sel_tmp.ptr;
            p.selected_counts_out = d_cnt_tmp.ptr;
            p.cfg = cfg;
            ASSERT_EQ(qsa_indexer_update_and_topk(p, stream.handle), WARP_OK);
        }

        // Evaluate final q_eval rows with sentinel pre-fill!
        DevBuf<int32_t> d_sel_eval(static_cast<size_t>(q_eval) * max_sel);
        DevBuf<int32_t> d_cnt_eval(q_eval);
        d_sel_eval.fill_value(kI32Sentinel, stream.handle);
        d_cnt_eval.fill_value(kI32Sentinel, stream.handle);

        QsaIndexerParams pe{};
        pe.q_in = d_q_all.ptr + (static_cast<size_t>(eval_start) * qh * hd);
        pe.k_in = d_k_all.ptr + (static_cast<size_t>(eval_start) * hd);
        pe.q_norm_w = d_qn.ptr;
        pe.k_norm_w = d_kn.ptr;
        pe.cos = d_cos_all.ptr + (static_cast<size_t>(eval_start) * half_rot);
        pe.sin = d_sin_all.ptr + (static_cast<size_t>(eval_start) * half_rot);
        pe.total_rows = q_eval;
        pe.max_kv_len = kv_len;
        pe.d_positions = d_pos_all.ptr + eval_start;
        pe.d_tail_states = d_tail.ptr;
        pe.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
        pe.scratch = d_scratch.ptr;
        pe.scratch_bytes = scratch_bytes;
        pe.selected_indices_out = d_sel_eval.ptr;
        pe.selected_counts_out = d_cnt_eval.ptr;
        pe.cfg = cfg;
        ASSERT_EQ(qsa_indexer_update_and_topk(pe, stream.handle), WARP_OK);

        const auto got_idx = d_sel_eval.download(stream.handle);
        const auto got_cnt = d_cnt_eval.download(stream.handle);
        ASSERT_FALSE(has_i32_sentinel(got_idx));
        ASSERT_FALSE(has_i32_sentinel(got_cnt));

        // Exact count & exact trailing -1 padding & 100% top-K set reproduction vs CPU oracle
        // (allowing 1-ULP FP32 FMA boundary swaps only).
        EXPECT_EQ(got_cnt, oracle_cnt_all) << "kv_len=" << kv_len;
        for (int qr = 0; qr < q_eval; ++qr) {
            const int cnt = got_cnt[qr];
            const int32_t* g_row = got_idx.data() + (static_cast<size_t>(qr) * max_sel);
            const int32_t* o_row = oracle_idx_all.data() + (static_cast<size_t>(qr) * max_sel);
            // Exact tail tokens at [sel_g * R .. cnt) and -1 at [cnt .. max_sel)
            const int r = eval_start + qr;
            const uint32_t cg = static_cast<uint32_t>(r + 1) / R;
            const uint32_t tail = static_cast<uint32_t>(r + 1) % R;
            const uint32_t sel_g = std::min(cg, k_groups);
            for (uint32_t t = 0U; t < tail; ++t) {
                EXPECT_EQ(g_row[(sel_g * R) + t], static_cast<int32_t>((cg * R) + t));
            }
            for (uint32_t p = static_cast<uint32_t>(cnt); p < max_sel; ++p) {
                EXPECT_EQ(g_row[p], -1);
            }
            // Verify 100% exact top-K set reproduction and tight adjacent-tie gap!
            std::vector<uint32_t> gpu_groups(sel_g);
            std::vector<uint32_t> ref_groups(sel_g);
            for (uint32_t s = 0U; s < sel_g; ++s) {
                const uint32_t gg = static_cast<uint32_t>(g_row[s * R]) / R;
                const uint32_t og = static_cast<uint32_t>(o_row[s * R]) / R;
                gpu_groups[s] = gg;
                ref_groups[s] = og;
                for (uint32_t off = 0U; off < R; ++off) {
                    EXPECT_EQ(g_row[(s * R) + off], static_cast<int32_t>((gg * R) + off));
                }
                if (gg != og) {
                    // Any rank swap between GPU FP32-norm and CPU FP64-norm oracle (after BF16
                    // comp_k quantization) must come from near-identical scores (<= 5e-4 rel).
                    const float denom = std::max(1.0F, std::abs(oracle_raw_scores[qr][og]));
                    const float rel_gap =
                        std::abs(oracle_raw_scores[qr][gg] - oracle_raw_scores[qr][og]) / denom;
                    EXPECT_LE(rel_gap, 5.0e-4F)
                        << "kv_len=" << kv_len << " qr=" << qr << " slot=" << s << " gg=" << gg
                        << " (" << oracle_raw_scores[qr][gg] << ") og=" << og << " ("
                        << oracle_raw_scores[qr][og] << ")";
                }
            }
            std::sort(gpu_groups.begin(), gpu_groups.end());
            std::sort(ref_groups.begin(), ref_groups.end());
            EXPECT_EQ(gpu_groups, ref_groups) << "Top-K group set mismatch at kv_len=" << kv_len;
        }
    }
}

// ============================================================================
// Test 3a: Indexer + TopK Exact Reproduction (BF16 Indexer K),
// ReLU-Before-Sum, Tail Inclusion, and Deterministic Tie-Break
// ============================================================================
TEST(QsaGpuTest, IndexerTopkExactAndTieBreak) {
    ScopedStream stream;
    stream.init();

    run_indexer_topk_lengths(stream, {512, 2048, 4096});

    // 3b. Dedicated adversarial test for ReLU-BEFORE-sum AND exact all-zero tie-breaking!
    {
        QsaConfig cfg{};
        cfg.indexer_budget = 16U; // topk_4 groups + 3 tail = 19 max_selected
        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

        const int T = 43; // 10 complete groups (0..9) + 3 tail tokens (40, 41, 42)
        const uint32_t qh = cfg.indexer_q_heads;
        const uint32_t hd = cfg.indexer_head_dim;
        const uint32_t half_rot = cfg.rotary_dim / 2U;
        const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;

        std::vector<__nv_bfloat16> h_qn(hd, f32_to_bf16(0.0F));
        std::vector<__nv_bfloat16> h_kn(hd, f32_to_bf16(0.0F));
        std::vector<float> h_cos(static_cast<size_t>(T) * half_rot, 1.0F);
        std::vector<float> h_sin(static_cast<size_t>(T) * half_rot, 0.0F);
        std::vector<int32_t> h_pos(T);
        std::iota(h_pos.begin(), h_pos.end(), 0);

        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(T) * hd, f32_to_bf16(0.0F));
        for (int t = 20; t < 24; ++t) {
            for (uint32_t d = 64U; d < 128U; ++d) {
                h_k[(static_cast<size_t>(t) * hd) + d] = f32_to_bf16(1.0F);
            }
        }
        for (int t = 28; t < 32; ++t) {
            for (uint32_t d = 64U; d < 96U; ++d) {
                h_k[(static_cast<size_t>(t) * hd) + d] = f32_to_bf16(1.0F);
            }
        }

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T) * qh * hd, f32_to_bf16(0.0F));
        for (uint32_t d = 64U; d < 128U; ++d) {
            h_q[(((static_cast<size_t>(42) * qh) + 0U) * hd) + d] = f32_to_bf16(1.0F);
            h_q[(((static_cast<size_t>(42) * qh) + 1U) * hd) + d] = f32_to_bf16(-1.0F);
            h_q[(((static_cast<size_t>(42) * qh) + 2U) * hd) + d] = f32_to_bf16(-1.0F);
            h_q[(((static_cast<size_t>(42) * qh) + 3U) * hd) + d] = f32_to_bf16(-1.0F);
        }

        DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U, 1U});
        DevBuf<uint8_t> d_kv(2U * geom.sub_block_bytes);
        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_qn(h_qn);
        DevBuf<__nv_bfloat16> d_kn(h_kn);
        DevBuf<float> d_cos(h_cos);
        DevBuf<float> d_sin(h_sin);
        DevBuf<int32_t> d_pos(h_pos);
        DevBuf<uint8_t> d_tail(compute_qsa_tail_state_bytes(cfg, 1U, 1U));
        const size_t sb = compute_qsa_scratch_bytes(cfg, T, T, 36U);
        DevBuf<uint8_t> d_scratch(sb);
        DevBuf<int32_t> d_sel(static_cast<size_t>(T) * max_sel);
        DevBuf<int32_t> d_cnt(T);

        d_kv.fill_byte(kByteSentinel, stream.handle);
        d_tail.fill_byte(0U, stream.handle);
        d_sel.fill_value(kI32Sentinel, stream.handle);
        d_cnt.fill_value(kI32Sentinel, stream.handle);

        QsaIndexerParams p{};
        p.q_in = d_q.ptr;
        p.k_in = d_k.ptr;
        p.q_norm_w = d_qn.ptr;
        p.k_norm_w = d_kn.ptr;
        p.cos = d_cos.ptr;
        p.sin = d_sin.ptr;
        p.total_rows = T;
        p.max_kv_len = T;
        p.d_positions = d_pos.ptr;
        p.d_tail_states = d_tail.ptr;
        p.kv_table = {d_kv.ptr, d_bt.ptr, 2, 0U};
        p.scratch = d_scratch.ptr;
        p.scratch_bytes = sb;
        p.selected_indices_out = d_sel.ptr;
        p.selected_counts_out = d_cnt.ptr;
        p.cfg = cfg;
        ASSERT_EQ(qsa_indexer_update_and_topk(p, stream.handle), WARP_OK);

        const auto sel = d_sel.download(stream.handle);
        const auto cnt = d_cnt.download(stream.handle);
        ASSERT_EQ(cnt[42], 19); // 4 groups * 4 + 3 tail
        const int32_t* row42 = sel.data() + (static_cast<size_t>(42) * max_sel);
        const std::array<int32_t, 19> expected = {
            20, 21, 22, 23, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 40, 41, 42,
        };
        for (size_t i = 0U; i < expected.size(); ++i) {
            EXPECT_EQ(row42[i], expected[i]) << "mismatch at slot " << i;
        }
        EXPECT_EQ(cnt[0], 1);
        EXPECT_EQ(sel[0], 0);
        EXPECT_EQ(sel[1], -1);
        EXPECT_EQ(cnt[2], 3);
        EXPECT_EQ(sel[2 * max_sel + 0], 0);
        EXPECT_EQ(sel[2 * max_sel + 1], 1);
        EXPECT_EQ(sel[2 * max_sel + 2], 2);
        EXPECT_EQ(sel[2 * max_sel + 3], -1);
    }

    // 3c. Tail-only path (max_kv_len = 3 < compress_ratio) + multi-sequence batching
    // (num_seqs = 3 with d_cu_seqlens, d_row_to_seq, d_slot_ids, and q_tile = 4 tiling).
    {
        QsaConfig cfg{};
        cfg.indexer_budget = 16U;
        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);
        const uint32_t qh = cfg.indexer_q_heads;
        const uint32_t hd = cfg.indexer_head_dim;
        const uint32_t half_rot = cfg.rotary_dim / 2U;
        const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;

        std::mt19937 rng(31337U);
        // Tail-only max_kv_len = 3
        {
            const int T = 3;
            DevBuf<__nv_bfloat16> d_q(rand_bf16(rng, static_cast<size_t>(T) * qh * hd, 1.0F));
            DevBuf<__nv_bfloat16> d_k(rand_bf16(rng, static_cast<size_t>(T) * hd, 1.0F));
            DevBuf<__nv_bfloat16> d_qn(rand_bf16(rng, hd, 0.1F));
            DevBuf<__nv_bfloat16> d_kn(rand_bf16(rng, hd, 0.1F));
            DevBuf<float> d_cos(std::vector<float>(static_cast<size_t>(T) * half_rot, 1.0F));
            DevBuf<float> d_sin(std::vector<float>(static_cast<size_t>(T) * half_rot, 0.0F));
            DevBuf<int32_t> d_pos(std::vector<int32_t>{0, 1, 2});
            DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U});
            DevBuf<uint8_t> d_kv(geom.sub_block_bytes);
            DevBuf<uint8_t> d_tail(compute_qsa_tail_state_bytes(cfg, 1U, 1U));
            d_tail.fill_byte(0U, stream.handle);
            DevBuf<int32_t> d_sel(static_cast<size_t>(T) * max_sel);
            DevBuf<int32_t> d_cnt(T);
            d_sel.fill_value(kI32Sentinel, stream.handle);
            d_cnt.fill_value(kI32Sentinel, stream.handle);

            QsaIndexerParams p{};
            p.q_in = d_q.ptr;
            p.k_in = d_k.ptr;
            p.q_norm_w = d_qn.ptr;
            p.k_norm_w = d_kn.ptr;
            p.cos = d_cos.ptr;
            p.sin = d_sin.ptr;
            p.total_rows = T;
            p.max_kv_len = T;
            p.d_positions = d_pos.ptr;
            p.d_tail_states = d_tail.ptr;
            p.kv_table = {d_kv.ptr, d_bt.ptr, 1, 0U};
            p.selected_indices_out = d_sel.ptr;
            p.selected_counts_out = d_cnt.ptr;
            p.cfg = cfg;
            ASSERT_EQ(qsa_indexer_update_and_topk(p, stream.handle), WARP_OK);

            const auto cnt = d_cnt.download(stream.handle);
            const auto sel = d_sel.download(stream.handle);
            EXPECT_EQ(cnt, (std::vector<int32_t>{1, 2, 3}));
            for (int r = 0; r < T; ++r) {
                for (int i = 0; i <= r; ++i) {
                    EXPECT_EQ(sel[(static_cast<size_t>(r) * max_sel) + i], i);
                }
                EXPECT_EQ(sel[(static_cast<size_t>(r) * max_sel) + r + 1], -1);
            }
        }

        // Multi-sequence batching (3 seqs of lengths 9, 6, 11 -> total_rows = 26, q_tile = 4)
        {
            const std::vector<int32_t> cu_seqlens = {0, 9, 15, 26};
            const std::vector<int32_t> slot_ids = {2, 0, 1};
            const int total_rows = 26;
            const int max_kv = 11;
            std::vector<int32_t> row_to_seq(total_rows);
            std::vector<int32_t> positions(total_rows);
            for (int s = 0; s < 3; ++s) {
                for (int r = cu_seqlens[s]; r < cu_seqlens[s + 1]; ++r) {
                    row_to_seq[r] = s;
                    positions[r] = r - cu_seqlens[s];
                }
            }

            DevBuf<__nv_bfloat16> d_q(
                rand_bf16(rng, static_cast<size_t>(total_rows) * qh * hd, 1.0F));
            DevBuf<__nv_bfloat16> d_k(rand_bf16(rng, static_cast<size_t>(total_rows) * hd, 1.0F));
            DevBuf<__nv_bfloat16> d_qn(rand_bf16(rng, hd, 0.2F));
            DevBuf<__nv_bfloat16> d_kn(rand_bf16(rng, hd, 0.2F));
            std::vector<float> h_cos;
            std::vector<float> h_sin;
            cpu_mrope_cos_sin(cfg, positions, total_rows, false, h_cos, h_sin);
            DevBuf<float> d_cos(h_cos);
            DevBuf<float> d_sin(h_sin);
            DevBuf<int32_t> d_cu(cu_seqlens);
            DevBuf<int32_t> d_r2s(row_to_seq);
            DevBuf<int32_t> d_pos(positions);
            DevBuf<int32_t> d_slots(slot_ids);
            DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U, 1U, 2U});
            DevBuf<uint8_t> d_kv(3U * geom.sub_block_bytes);
            DevBuf<uint8_t> d_tail(compute_qsa_tail_state_bytes(cfg, 3U, 1U));
            d_tail.fill_byte(0U, stream.handle);
            const size_t sb = compute_qsa_scratch_bytes(cfg, total_rows, max_kv, 36U, 4U);
            DevBuf<uint8_t> d_scratch(sb);
            DevBuf<int32_t> d_sel(static_cast<size_t>(total_rows) * max_sel);
            DevBuf<int32_t> d_cnt(total_rows);
            d_sel.fill_value(kI32Sentinel, stream.handle);
            d_cnt.fill_value(kI32Sentinel, stream.handle);

            QsaIndexerParams p{};
            p.q_in = d_q.ptr;
            p.k_in = d_k.ptr;
            p.q_norm_w = d_qn.ptr;
            p.k_norm_w = d_kn.ptr;
            p.cos = d_cos.ptr;
            p.sin = d_sin.ptr;
            p.total_rows = total_rows;
            p.max_kv_len = max_kv;
            p.num_seqs = 3U;
            p.d_cu_seqlens = d_cu.ptr;
            p.d_row_to_seq = d_r2s.ptr;
            p.d_positions = d_pos.ptr;
            p.d_slot_ids = d_slots.ptr;
            p.d_tail_states = d_tail.ptr;
            p.kv_table = {d_kv.ptr, d_bt.ptr, 1, 0U};
            p.q_tile = 4U;
            p.scratch = d_scratch.ptr;
            p.scratch_bytes = sb;
            p.selected_indices_out = d_sel.ptr;
            p.selected_counts_out = d_cnt.ptr;
            p.cfg = cfg;
            ASSERT_EQ(qsa_indexer_update_and_topk(p, stream.handle), WARP_OK);

            const auto cnt = d_cnt.download(stream.handle);
            const auto sel = d_sel.download(stream.handle);
            ASSERT_FALSE(has_i32_sentinel(cnt));
            ASSERT_FALSE(has_i32_sentinel(sel));
            for (int r = 0; r < total_rows; ++r) {
                EXPECT_EQ(cnt[r], positions[r] + 1);
                EXPECT_EQ(sel[(static_cast<size_t>(r) * max_sel) + cnt[r]], -1);
            }
        }
    }
}

// Test 3b: Long-context 32K Indexer + TopK exact reproduction.
TEST(QsaGpuTest, IndexerTopkLongContext32K) {
    ScopedStream stream;
    stream.init();
    run_indexer_topk_lengths(stream, {32768});
}

void run_sparse_attn_lengths(ScopedStream& stream, int sm_count, const std::vector<int>& ctx_lens) {
    struct CodecCase {
        QsaKvCodec codec;
        double max_rel_l2;
        double min_cosine;
    };
    const std::array<CodecCase, 2> kCases = {{
        {QsaKvCodec::Int8, 0.02, 0.9997},
        {QsaKvCodec::Nvfp4Fwht256, 0.16, 0.985},
    }};

    for (const int kv_len : ctx_lens) {
        std::mt19937 rng(4200U + static_cast<uint32_t>(kv_len));
        const uint32_t qh = 16U;
        const uint32_t kvh = 2U;
        const uint32_t hd = 256U;
        const uint32_t half_rot = 32U;
        const uint32_t max_sel = kQsaDefaultMaxSelectedTokens;

        // Choose deterministic UNIQUE sparse key indices covering [0 .. kv_len) including block
        // boundaries and 3 disjoint incomplete tail tokens (kv_len - 3 .. kv_len - 1)!
        const int sel_count = std::min(kv_len, static_cast<int>(max_sel));
        std::vector<int32_t> h_sel_idx(max_sel, -1);
        if (kv_len <= static_cast<int>(max_sel)) {
            std::iota(h_sel_idx.begin(), h_sel_idx.begin() + sel_count, 0);
        } else {
            const uint32_t safe_groups = static_cast<uint32_t>(kv_len - 3) / 4U;
            // Spread 512 strictly disjoint groups uniformly across [0 .. safe_groups - 1]
            for (uint32_t s = 0U; s < 512U; ++s) {
                const uint32_t g =
                    static_cast<uint32_t>((static_cast<uint64_t>(s) * (safe_groups - 1U)) / 511U);
                for (uint32_t off = 0U; off < 4U; ++off) {
                    h_sel_idx[(s * 4U) + off] = static_cast<int32_t>((g * 4U) + off);
                }
            }
            // Add 3 disjoint tail indices [kv_len - 3 .. kv_len - 1] (all >= safe_groups * 4)
            for (int t = 0; t < sel_count - 2048; ++t) {
                h_sel_idx[2048 + t] = kv_len - 3 + t;
            }
        }
        std::vector<int32_t> h_sel_cnt = {sel_count};

        // Generate 1 query row + sparse K/V only at selected positions (and populate those
        // positions in the full paged VA_KV of size `kv_len`!). That tests real 131K-context
        // paged VA_KV tables & block lookup in < 0.5s total!
        const std::vector<__nv_bfloat16> h_q_proj = rand_bf16(rng, 2U * qh * hd, 0.9F);
        const std::vector<__nv_bfloat16> h_k_sel =
            rand_bf16(rng, static_cast<size_t>(sel_count) * kvh * hd, 0.85F);
        const std::vector<__nv_bfloat16> h_v_sel =
            rand_bf16(rng, static_cast<size_t>(sel_count) * kvh * hd, 0.95F);
        const std::vector<__nv_bfloat16> h_qn = rand_bf16(rng, hd, 0.25F);
        const std::vector<__nv_bfloat16> h_kn = rand_bf16(rng, hd, 0.25F);

        std::vector<int32_t> h_kv_positions(h_sel_idx.begin(), h_sel_idx.begin() + sel_count);
        std::vector<int32_t> h_q_pos = {kv_len - 1};
        std::vector<float> h_kv_cos;
        std::vector<float> h_kv_sin;
        std::vector<float> h_q_cos;
        std::vector<float> h_q_sin;
        QsaConfig base_cfg{};
        cpu_mrope_cos_sin(base_cfg, h_kv_positions, sel_count, false, h_kv_cos, h_kv_sin);
        cpu_mrope_cos_sin(base_cfg, h_q_pos, 1, false, h_q_cos, h_q_sin);

        // Compute clean-room exact FP64 spatial reference on the selected keys
        std::vector<float> q_spatial(static_cast<size_t>(qh) * hd);
        std::vector<float> gate_row(static_cast<size_t>(qh) * hd);
        std::vector<float> tmp_raw(hd);
        for (uint32_t h = 0U; h < qh; ++h) {
            for (uint32_t d = 0U; d < hd; ++d) {
                tmp_raw[d] = bf16_to_f32(h_q_proj[(h * 2U * hd) + d]);
                gate_row[(h * hd) + d] = bf16_to_f32(h_q_proj[(h * 2U * hd) + hd + d]);
            }
            float* dst = q_spatial.data() + (static_cast<size_t>(h) * hd);
            cpu_rmsnorm_one_plus_w(tmp_raw.data(), h_qn.data(), dst, hd, base_cfg.rms_norm_eps);
            cpu_apply_partial_mrope(dst, h_q_cos.data(), h_q_sin.data(), base_cfg.rotary_dim);
        }

        // Pack compact selected K/V at indices 0..sel_count-1 for clean-room CPU reference
        std::vector<float> k_compact(static_cast<size_t>(sel_count) * kvh * hd);
        std::vector<float> v_compact(static_cast<size_t>(sel_count) * kvh * hd);
        for (int i = 0; i < sel_count; ++i) {
            for (uint32_t h = 0U; h < kvh; ++h) {
                for (uint32_t d = 0U; d < hd; ++d) {
                    tmp_raw[d] =
                        bf16_to_f32(h_k_sel[(((static_cast<size_t>(i) * kvh) + h) * hd) + d]);
                    v_compact[(((static_cast<size_t>(i) * kvh) + h) * hd) + d] =
                        bf16_to_f32(h_v_sel[(((static_cast<size_t>(i) * kvh) + h) * hd) + d]);
                }
                float* dst = k_compact.data() + (((static_cast<size_t>(i) * kvh) + h) * hd);
                cpu_rmsnorm_one_plus_w(tmp_raw.data(), h_kn.data(), dst, hd, base_cfg.rms_norm_eps);
                cpu_apply_partial_mrope(dst, h_kv_cos.data() + (static_cast<size_t>(i) * half_rot),
                                        h_kv_sin.data() + (static_cast<size_t>(i) * half_rot),
                                        base_cfg.rotary_dim);
            }
        }
        std::vector<int32_t> compact_sel(sel_count);
        std::iota(compact_sel.begin(), compact_sel.end(), 0);
        std::vector<float> ref_o;
        cpu_sparse_attn_exact_row(base_cfg, q_spatial, gate_row, k_compact, v_compact,
                                  compact_sel.data(), sel_count, ref_o);

        DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
        DevBuf<__nv_bfloat16> d_k_sel(h_k_sel);
        DevBuf<__nv_bfloat16> d_v_sel(h_v_sel);
        DevBuf<__nv_bfloat16> d_qn(h_qn);
        DevBuf<__nv_bfloat16> d_kn(h_kn);
        DevBuf<float> d_kv_cos(h_kv_cos);
        DevBuf<float> d_kv_sin(h_kv_sin);
        DevBuf<float> d_q_cos(h_q_cos);
        DevBuf<float> d_q_sin(h_q_sin);
        DevBuf<int32_t> d_kv_pos(h_kv_positions);
        DevBuf<int32_t> d_q_pos(h_q_pos);
        DevBuf<int32_t> d_sel_idx(h_sel_idx);
        DevBuf<int32_t> d_sel_cnt(h_sel_cnt);

        for (const auto& tc : kCases) {
            QsaConfig cfg{};
            cfg.kv_codec = tc.codec;
            QsaKvBlockGeometry geom{};
            ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

            const uint32_t num_blks =
                static_cast<uint32_t>(compute_qsa_kv_blocks_for_tokens(cfg, kv_len));
            DevBuf<uint32_t> d_bt(
                shuffled_block_table(num_blks, 900U + static_cast<uint32_t>(kv_len)));
            DevBuf<uint8_t> d_kv(static_cast<size_t>(num_blks) * geom.sub_block_bytes);
            d_kv.fill_byte(kByteSentinel, stream.handle);

            // Append all selected K/V at their true paged positions inside [0 .. kv_len)
            {
                QsaKvAppendParams ap{};
                ap.k_src = d_k_sel.ptr;
                ap.v_src = d_v_sel.ptr;
                ap.k_norm_w = d_kn.ptr;
                ap.cos = d_kv_cos.ptr;
                ap.sin = d_kv_sin.ptr;
                ap.total_rows = sel_count;
                ap.d_positions = d_kv_pos.ptr;
                ap.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
                ap.cfg = cfg;
                ASSERT_EQ(qsa_kv_append(ap, stream.handle), WARP_OK);
            }

            // Prep Q + gate_out (using the last token's K/V as harmless rewrite at its own pos)
            DevBuf<__nv_bfloat16> d_q_out(static_cast<size_t>(qh) * hd);
            DevBuf<__nv_bfloat16> d_gate_out(static_cast<size_t>(qh) * hd);
            d_q_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
            d_gate_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
            {
                QsaKvAppendParams qp{};
                qp.q_proj = d_q_proj.ptr;
                qp.k_src = d_k_sel.ptr + (static_cast<size_t>(sel_count - 1) * kvh * hd);
                qp.v_src = d_v_sel.ptr + (static_cast<size_t>(sel_count - 1) * kvh * hd);
                qp.q_norm_w = d_qn.ptr;
                qp.k_norm_w = d_kn.ptr;
                qp.cos = d_q_cos.ptr;
                qp.sin = d_q_sin.ptr;
                qp.q_out = d_q_out.ptr;
                qp.gate_out = d_gate_out.ptr;
                qp.total_rows = 1;
                qp.d_positions = d_kv_pos.ptr + (sel_count - 1);
                qp.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
                qp.cfg = cfg;
                ASSERT_EQ(qsa_kv_append(qp, stream.handle), WARP_OK);
            }

            const size_t sb = compute_qsa_scratch_bytes(cfg, 1U, static_cast<uint32_t>(kv_len),
                                                        static_cast<uint32_t>(sm_count));
            DevBuf<uint8_t> d_scratch(sb);
            DevBuf<__nv_bfloat16> d_out_base(static_cast<size_t>(qh) * hd);
            d_out_base.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
            d_scratch.fill_byte(kByteSentinel, stream.handle);

            QsaAttnParams att{};
            att.q = d_q_out.ptr;
            att.gate = d_gate_out.ptr;
            att.selected_indices = d_sel_idx.ptr;
            att.selected_counts = d_sel_cnt.ptr;
            att.out = d_out_base.ptr;
            att.total_rows = 1;
            att.max_kv_len = kv_len;
            att.sm_count = sm_count;
            att.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
            att.scratch = d_scratch.ptr;
            att.scratch_bytes = sb;
            att.cfg = cfg;
            ASSERT_EQ(qsa_sparse_attn(att, stream.handle), WARP_OK);

            const auto got_base = d_out_base.download(stream.handle);
            ASSERT_FALSE(has_bf16_sentinel(got_base));

            // 1. Check quantization quality against unquantized exact FP64 KV oracle
            const ErrorStats err = compare_bf16_vs_f32(got_base, ref_o);
            EXPECT_LE(err.rel_l2, tc.max_rel_l2)
                << "kv_len=" << kv_len << " codec=" << static_cast<int>(tc.codec);
            EXPECT_GE(err.cosine, tc.min_cosine)
                << "kv_len=" << kv_len << " codec=" << static_cast<int>(tc.codec);

            // 2. Check tight BF16 kernel parity against clean-room quantized-KV CPU oracle!
            std::vector<float> k_q_cpu(k_compact.size());
            std::vector<float> v_q_cpu(v_compact.size());
            for (int i = 0; i < sel_count; ++i) {
                for (uint32_t h = 0U; h < kvh; ++h) {
                    const size_t off = (((static_cast<size_t>(i) * kvh) + h) * hd);
                    if (tc.codec == QsaKvCodec::Int8) {
                        cpu_quant_dequant_int8_vec(k_compact.data() + off, k_q_cpu.data() + off, hd,
                                                   32U);
                        cpu_quant_dequant_int8_vec(v_compact.data() + off, v_q_cpu.data() + off, hd,
                                                   32U);
                    } else {
                        cpu_quant_dequant_nvfp4_fwht256_vec(k_compact.data() + off,
                                                            k_q_cpu.data() + off);
                        cpu_quant_dequant_nvfp4_fwht256_vec(v_compact.data() + off,
                                                            v_q_cpu.data() + off);
                    }
                }
            }
            std::vector<float> ref_o_quant;
            cpu_sparse_attn_exact_row(base_cfg, q_spatial, gate_row, k_q_cpu, v_q_cpu,
                                      compact_sel.data(), sel_count, ref_o_quant);
            const ErrorStats q_err = compare_bf16_vs_f32(got_base, ref_o_quant);
            EXPECT_LE(q_err.rel_l2, 0.01) << "Quantized-KV parity failed: kv_len=" << kv_len
                                          << " codec=" << static_cast<int>(tc.codec);
            EXPECT_GE(q_err.cosine, 0.9999) << "Quantized-KV cosine failed: kv_len=" << kv_len
                                            << " codec=" << static_cast<int>(tc.codec);

            // Check interleaved gate_interleaved_q_proj == true is bit-exact!
            DevBuf<__nv_bfloat16> d_out_inter(static_cast<size_t>(qh) * hd);
            d_out_inter.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
            att.gate = d_q_proj.ptr;
            att.gate_interleaved_q_proj = true;
            att.out = d_out_inter.ptr;
            ASSERT_EQ(qsa_sparse_attn(att, stream.handle), WARP_OK);
            const auto got_inter = d_out_inter.download(stream.handle);
            for (size_t i = 0U; i < got_base.size(); ++i) {
                EXPECT_EQ(bf16_bits(got_inter[i]), bf16_bits(got_base[i]));
            }
        }
    }
}

// ============================================================================
// Test 4a: INT8 & NVFP4+FWHT256 Sparse GQA + Fused o * sigmoid(gate) Parity
// across kv_len in {512, 4096}
// ============================================================================
TEST(QsaGpuTest, SparseAttnInt8AndNvfp4Parity) {
    ScopedStream stream;
    stream.init();
    run_sparse_attn_lengths(stream, query_sm_count(), {512, 4096});
}

// Test 4b: Long-context 32K & 128K Sparse GQA Parity
TEST(QsaGpuTest, SparseAttnLongContext32K128K) {
    ScopedStream stream;
    stream.init();
    run_sparse_attn_lengths(stream, query_sm_count(), {32768, 131072});
}

// Test 4c: Bit-exact B/NT-invariant split-KV (num_splits == 8 > 1) at kv_len = 4096,
// sel_count = 2048 for both INT8 and NVFP4+FWHT256 codecs.
TEST(QsaGpuTest, SparseAttnSplitKvBatchInvarianceBitExact) {
    ScopedStream stream;
    stream.init();
    const int sm_count = query_sm_count();

    constexpr int kKvLen = 4096;
    constexpr int kSelCount = 2048;
    constexpr int kBatchRows = 8;
    constexpr int kNumSeqs = 2;
    constexpr uint32_t kQHeads = 16U;
    constexpr uint32_t kKvHeads = 2U;
    constexpr uint32_t kHeadDim = 256U;
    constexpr uint32_t kMaxSel = kQsaDefaultMaxSelectedTokens;
    constexpr size_t kRowElems = static_cast<size_t>(kQHeads) * kHeadDim;

    // 512 disjoint 4-token groups spread across [0 .. 4087], leaving [4092 .. 4095] disjoint.
    std::vector<int32_t> base_positions(kSelCount);
    for (uint32_t s = 0U; s < 512U; ++s) {
        const uint32_t g = static_cast<uint32_t>((static_cast<uint64_t>(s) * 1021U) / 511U);
        for (uint32_t off = 0U; off < 4U; ++off) {
            base_positions[(s * 4U) + off] = static_cast<int32_t>((g * 4U) + off);
        }
    }

    // Build 2 sequences x 2048 KV positions for paged VA_KV population.
    std::vector<int32_t> h_kv_pos(static_cast<size_t>(kNumSeqs) * kSelCount);
    std::vector<int32_t> h_kv_r2s(static_cast<size_t>(kNumSeqs) * kSelCount);
    for (int seq = 0; seq < kNumSeqs; ++seq) {
        for (int i = 0; i < kSelCount; ++i) {
            const size_t idx = (static_cast<size_t>(seq) * kSelCount) + static_cast<size_t>(i);
            h_kv_pos[idx] = base_positions[static_cast<size_t>(i)];
            h_kv_r2s[idx] = seq;
        }
    }

    // 8 query rows across 2 sequences (4 rows/seq -> exercises both multi-B and multi-NT) with
    // distinct rotated selected_indices orderings and identical sel_count = 2048.
    const std::vector<int32_t> h_q_r2s = {0, 0, 0, 0, 1, 1, 1, 1};
    const std::vector<int32_t> h_q_pos = {4092, 4093, 4094, 4095, 4092, 4093, 4094, 4095};
    std::vector<int32_t> h_sel_idx(static_cast<size_t>(kBatchRows) * kMaxSel, -1);
    const std::vector<int32_t> h_sel_cnt(kBatchRows, kSelCount);
    for (int r = 0; r < kBatchRows; ++r) {
        const size_t rot = (static_cast<size_t>(r) * 137U) % static_cast<size_t>(kSelCount);
        int32_t* const dst = h_sel_idx.data() + (static_cast<size_t>(r) * kMaxSel);
        for (int i = 0; i < kSelCount; ++i) {
            dst[i] =
                base_positions[(static_cast<size_t>(i) + rot) % static_cast<size_t>(kSelCount)];
        }
    }

    std::mt19937 rng(20261230U);
    const auto h_q_proj = rand_bf16(rng, static_cast<size_t>(kBatchRows) * 2U * kRowElems, 0.9F);
    const auto h_k_all =
        rand_bf16(rng, static_cast<size_t>(kNumSeqs) * kSelCount * kKvHeads * kHeadDim, 0.85F);
    const auto h_v_all =
        rand_bf16(rng, static_cast<size_t>(kNumSeqs) * kSelCount * kKvHeads * kHeadDim, 0.95F);
    const auto h_k_dummy =
        rand_bf16(rng, static_cast<size_t>(kBatchRows) * kKvHeads * kHeadDim, 0.5F);
    const auto h_v_dummy =
        rand_bf16(rng, static_cast<size_t>(kBatchRows) * kKvHeads * kHeadDim, 0.5F);
    const auto h_qn = rand_bf16(rng, kHeadDim, 0.25F);
    const auto h_kn = rand_bf16(rng, kHeadDim, 0.25F);

    QsaConfig base_cfg{};
    std::vector<float> h_kv_cos;
    std::vector<float> h_kv_sin;
    std::vector<float> h_q_cos;
    std::vector<float> h_q_sin;
    cpu_mrope_cos_sin(base_cfg, h_kv_pos, kNumSeqs * kSelCount, false, h_kv_cos, h_kv_sin);
    cpu_mrope_cos_sin(base_cfg, h_q_pos, kBatchRows, false, h_q_cos, h_q_sin);

    DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
    DevBuf<__nv_bfloat16> d_k_all(h_k_all);
    DevBuf<__nv_bfloat16> d_v_all(h_v_all);
    DevBuf<__nv_bfloat16> d_k_dummy(h_k_dummy);
    DevBuf<__nv_bfloat16> d_v_dummy(h_v_dummy);
    DevBuf<__nv_bfloat16> d_qn(h_qn);
    DevBuf<__nv_bfloat16> d_kn(h_kn);
    DevBuf<float> d_kv_cos(h_kv_cos);
    DevBuf<float> d_kv_sin(h_kv_sin);
    DevBuf<float> d_q_cos(h_q_cos);
    DevBuf<float> d_q_sin(h_q_sin);
    DevBuf<int32_t> d_kv_pos(h_kv_pos);
    DevBuf<int32_t> d_kv_r2s(h_kv_r2s);
    DevBuf<int32_t> d_q_pos(h_q_pos);
    DevBuf<int32_t> d_q_r2s(h_q_r2s);
    DevBuf<int32_t> d_sel_idx(h_sel_idx);
    DevBuf<int32_t> d_sel_cnt(h_sel_cnt);

    for (const QsaKvCodec codec : {QsaKvCodec::Int8, QsaKvCodec::Nvfp4Fwht256}) {
        QsaConfig cfg{};
        cfg.kv_codec = codec;
        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

        QsaScratchPlan plan_b8{};
        QsaScratchPlan plan_b1{};
        ASSERT_EQ(plan_qsa_scratch(cfg, static_cast<uint32_t>(kBatchRows),
                                   static_cast<uint32_t>(kKvLen), static_cast<uint32_t>(sm_count),
                                   plan_b8),
                  WARP_OK);
        ASSERT_EQ(plan_qsa_scratch(cfg, 1U, static_cast<uint32_t>(kKvLen),
                                   static_cast<uint32_t>(sm_count), plan_b1),
                  WARP_OK);
        EXPECT_GT(plan_b1.num_splits, 1U);
        EXPECT_EQ(plan_b8.num_splits, plan_b1.num_splits);

        const uint32_t blks_per_seq =
            static_cast<uint32_t>(compute_qsa_kv_blocks_for_tokens(cfg, kKvLen));
        const uint32_t total_blks = static_cast<uint32_t>(kNumSeqs) * blks_per_seq;
        DevBuf<uint32_t> d_bt(
            shuffled_block_table(total_blks, 5150U + static_cast<uint32_t>(codec)));
        DevBuf<uint8_t> d_kv(static_cast<size_t>(total_blks) * geom.sub_block_bytes);
        d_kv.fill_byte(kByteSentinel, stream.handle);

        const QsaKvTableDeviceView kv_view{d_kv.ptr, d_bt.ptr, static_cast<int>(blks_per_seq), 0U};

        // Populate all 2048 selected KV positions in both sequences.
        {
            QsaKvAppendParams ap{};
            ap.k_src = d_k_all.ptr;
            ap.v_src = d_v_all.ptr;
            ap.k_norm_w = d_kn.ptr;
            ap.cos = d_kv_cos.ptr;
            ap.sin = d_kv_sin.ptr;
            ap.total_rows = kNumSeqs * kSelCount;
            ap.d_row_to_seq = d_kv_r2s.ptr;
            ap.d_positions = d_kv_pos.ptr;
            ap.kv_table = kv_view;
            ap.cfg = cfg;
            ASSERT_EQ(qsa_kv_append(ap, stream.handle), WARP_OK);
        }

        // Prep all 8 Q + gate rows (writes unused positions [4092..4095], disjoint from KV set).
        DevBuf<__nv_bfloat16> d_q_out(static_cast<size_t>(kBatchRows) * kRowElems);
        DevBuf<__nv_bfloat16> d_gate_out(static_cast<size_t>(kBatchRows) * kRowElems);
        d_q_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        d_gate_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        {
            QsaKvAppendParams qp{};
            qp.q_proj = d_q_proj.ptr;
            qp.k_src = d_k_dummy.ptr;
            qp.v_src = d_v_dummy.ptr;
            qp.q_norm_w = d_qn.ptr;
            qp.k_norm_w = d_kn.ptr;
            qp.cos = d_q_cos.ptr;
            qp.sin = d_q_sin.ptr;
            qp.q_out = d_q_out.ptr;
            qp.gate_out = d_gate_out.ptr;
            qp.total_rows = kBatchRows;
            qp.d_row_to_seq = d_q_r2s.ptr;
            qp.d_positions = d_q_pos.ptr;
            qp.kv_table = kv_view;
            qp.cfg = cfg;
            ASSERT_EQ(qsa_kv_append(qp, stream.handle), WARP_OK);
        }

        // 1. Run total_rows = 8 with sentinel-pre-filled output and scratch.
        DevBuf<uint8_t> d_scratch_b8(plan_b8.total_scratch_bytes);
        DevBuf<__nv_bfloat16> d_out_b8(static_cast<size_t>(kBatchRows) * kRowElems);
        d_scratch_b8.fill_byte(kByteSentinel, stream.handle);
        d_out_b8.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);

        QsaAttnParams att8{};
        att8.q = d_q_out.ptr;
        att8.gate = d_gate_out.ptr;
        att8.selected_indices = d_sel_idx.ptr;
        att8.selected_counts = d_sel_cnt.ptr;
        att8.out = d_out_b8.ptr;
        att8.total_rows = kBatchRows;
        att8.d_row_to_seq = d_q_r2s.ptr;
        att8.max_kv_len = kKvLen;
        att8.sm_count = sm_count;
        att8.kv_table = kv_view;
        att8.scratch = d_scratch_b8.ptr;
        att8.scratch_bytes = plan_b8.total_scratch_bytes;
        att8.cfg = cfg;
        ASSERT_EQ(qsa_sparse_attn(att8, stream.handle), WARP_OK);

        const auto got_b8 = d_out_b8.download(stream.handle);
        ASSERT_FALSE(has_bf16_sentinel(got_b8));

        // 2. Compare every row r in [0..7] bit-for-bit against total_rows = 1 (sentinel-pre-filled).
        DevBuf<uint8_t> d_scratch_b1(plan_b1.total_scratch_bytes);
        DevBuf<__nv_bfloat16> d_out_b1(kRowElems);
        for (int r = 0; r < kBatchRows; ++r) {
            d_scratch_b1.fill_byte(kByteSentinel, stream.handle);
            d_out_b1.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);

            QsaAttnParams att1{};
            att1.q = d_q_out.ptr + (static_cast<size_t>(r) * kRowElems);
            att1.gate = d_gate_out.ptr + (static_cast<size_t>(r) * kRowElems);
            att1.selected_indices = d_sel_idx.ptr + (static_cast<size_t>(r) * kMaxSel);
            att1.selected_counts = d_sel_cnt.ptr + r;
            att1.out = d_out_b1.ptr;
            att1.total_rows = 1;
            att1.d_row_to_seq = d_q_r2s.ptr + r;
            att1.max_kv_len = kKvLen;
            att1.sm_count = sm_count;
            att1.kv_table = kv_view;
            att1.scratch = d_scratch_b1.ptr;
            att1.scratch_bytes = plan_b1.total_scratch_bytes;
            att1.cfg = cfg;
            ASSERT_EQ(qsa_sparse_attn(att1, stream.handle), WARP_OK);

            const auto got_b1 = d_out_b1.download(stream.handle);
            ASSERT_FALSE(has_bf16_sentinel(got_b1));
            for (size_t i = 0U; i < kRowElems; ++i) {
                EXPECT_EQ(bf16_bits(got_b8[(static_cast<size_t>(r) * kRowElems) + i]),
                          bf16_bits(got_b1[i]))
                    << "split-KV B/NT invariance mismatch: codec=" << static_cast<int>(codec)
                    << " row=" << r << " elem=" << i;
            }
        }
    }
}

// ============================================================================
// Test 5: Bit-Exact NT = 1..8 Speculative Verify Crossing compress_ratio=4
// Boundaries + qsa_rollback_slot Equivalence vs Step-by-Step Decode
// ============================================================================
TEST(QsaGpuTest, SpeculativeVerifyAndRollbackBitExact) {
    ScopedStream stream;
    stream.init();
    const int sm_count = query_sm_count();

    QsaConfig cfg{};
    cfg.kv_codec = QsaKvCodec::Nvfp4Fwht256;
    cfg.indexer_budget = 16U; // topk_4 + 3 tail = 19 max_selected
    QsaKvBlockGeometry geom{};
    ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

    const int prefill_len = 21; // 5 complete groups + 1 tail token
    const int verify_nt = 8; // positions 21..28 (crosses group 5 at pos 23 and group 6 at pos 27)
    const int next_nt = 3;
    const int total_max = prefill_len + verify_nt + next_nt;
    const uint32_t qh = cfg.num_q_heads;
    const uint32_t kvh = cfg.num_kv_heads;
    const uint32_t hd = cfg.head_dim;
    const uint32_t idx_qh = cfg.indexer_q_heads;
    const uint32_t idx_hd = cfg.indexer_head_dim;
    const uint32_t half_rot = cfg.rotary_dim / 2U;
    const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;
    const uint32_t num_blks = 4U;

    std::mt19937 rng(20261229);
    const auto h_idx_q = rand_bf16(rng, static_cast<size_t>(total_max) * idx_qh * idx_hd, 1.0F);
    const auto h_idx_k = rand_bf16(rng, static_cast<size_t>(total_max) * idx_hd, 1.0F);
    const auto h_idx_qn = rand_bf16(rng, idx_hd, 0.2F);
    const auto h_idx_kn = rand_bf16(rng, idx_hd, 0.2F);
    const auto h_q_proj = rand_bf16(rng, static_cast<size_t>(total_max) * 2U * qh * hd, 1.0F);
    const auto h_k_src = rand_bf16(rng, static_cast<size_t>(total_max) * kvh * hd, 1.0F);
    const auto h_v_src = rand_bf16(rng, static_cast<size_t>(total_max) * kvh * hd, 1.0F);
    const auto h_qn = rand_bf16(rng, hd, 0.2F);
    const auto h_kn = rand_bf16(rng, hd, 0.2F);

    std::vector<int32_t> h_pos_all(total_max);
    std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
    std::vector<float> h_cos_all;
    std::vector<float> h_sin_all;
    cpu_mrope_cos_sin(cfg, h_pos_all, total_max, false, h_cos_all, h_sin_all);

    DevBuf<__nv_bfloat16> d_idx_q(h_idx_q);
    DevBuf<__nv_bfloat16> d_idx_k(h_idx_k);
    DevBuf<__nv_bfloat16> d_idx_qn(h_idx_qn);
    DevBuf<__nv_bfloat16> d_idx_kn(h_idx_kn);
    DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
    DevBuf<__nv_bfloat16> d_k_src(h_k_src);
    DevBuf<__nv_bfloat16> d_v_src(h_v_src);
    DevBuf<__nv_bfloat16> d_qn(h_qn);
    DevBuf<__nv_bfloat16> d_kn(h_kn);
    DevBuf<float> d_cos(h_cos_all);
    DevBuf<float> d_sin(h_sin_all);
    DevBuf<int32_t> d_pos(h_pos_all);
    DevBuf<uint32_t> d_bt(std::vector<uint32_t>{2U, 0U, 3U, 1U});

    const size_t tail_bytes = compute_qsa_tail_state_bytes(cfg, 1U, 1U);
    const size_t sb = compute_qsa_scratch_bytes(cfg, total_max, total_max, sm_count);

    // Helper: run one QSA step [off .. off + n) at logical positions d_pos_ptr
    auto run_step = [&](int off, int n, const int32_t* d_pos_ptr, int max_kv, bool spec_verify,
                        DevBuf<uint8_t>& d_kv, DevBuf<uint8_t>& d_tail, DevBuf<uint8_t>& d_scratch,
                        DevBuf<int32_t>& d_sel, DevBuf<int32_t>& d_cnt,
                        DevBuf<__nv_bfloat16>& d_q_out, DevBuf<__nv_bfloat16>& d_gate_out,
                        DevBuf<__nv_bfloat16>& d_attn_out) {
        QsaIndexerParams ip{};
        ip.q_in = d_idx_q.ptr + (static_cast<size_t>(off) * idx_qh * idx_hd);
        ip.k_in = d_idx_k.ptr + (static_cast<size_t>(off) * idx_hd);
        ip.q_norm_w = d_idx_qn.ptr;
        ip.k_norm_w = d_idx_kn.ptr;
        ip.cos = d_cos.ptr + (static_cast<size_t>(off) * half_rot);
        ip.sin = d_sin.ptr + (static_cast<size_t>(off) * half_rot);
        ip.total_rows = n;
        ip.max_kv_len = max_kv;
        ip.d_positions = d_pos_ptr;
        ip.d_tail_states = d_tail.ptr;
        ip.speculative_verify = spec_verify;
        ip.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
        ip.scratch = d_scratch.ptr;
        ip.scratch_bytes = sb;
        ip.selected_indices_out = d_sel.ptr;
        ip.selected_counts_out = d_cnt.ptr;
        ip.cfg = cfg;
        ASSERT_EQ(qsa_indexer_update_and_topk(ip, stream.handle), WARP_OK);

        QsaKvAppendParams ap{};
        ap.q_proj = d_q_proj.ptr + (static_cast<size_t>(off) * 2U * qh * hd);
        ap.k_src = d_k_src.ptr + (static_cast<size_t>(off) * kvh * hd);
        ap.v_src = d_v_src.ptr + (static_cast<size_t>(off) * kvh * hd);
        ap.q_norm_w = d_qn.ptr;
        ap.k_norm_w = d_kn.ptr;
        ap.cos = d_cos.ptr + (static_cast<size_t>(off) * half_rot);
        ap.sin = d_sin.ptr + (static_cast<size_t>(off) * half_rot);
        ap.q_out = d_q_out.ptr;
        ap.gate_out = d_gate_out.ptr;
        ap.total_rows = n;
        ap.d_positions = d_pos_ptr;
        ap.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
        ap.cfg = cfg;
        ASSERT_EQ(qsa_kv_append(ap, stream.handle), WARP_OK);

        QsaAttnParams sp{};
        sp.q = d_q_out.ptr;
        sp.gate = d_gate_out.ptr;
        sp.selected_indices = d_sel.ptr;
        sp.selected_counts = d_cnt.ptr;
        sp.out = d_attn_out.ptr;
        sp.total_rows = n;
        sp.max_kv_len = max_kv;
        sp.sm_count = sm_count;
        sp.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
        sp.scratch = d_scratch.ptr;
        sp.scratch_bytes = sb;
        sp.cfg = cfg;
        ASSERT_EQ(qsa_sparse_attn(sp, stream.handle), WARP_OK);
    };

    // Part A: Compare 1-shot NT=8 speculative verify vs 8 step-by-step NT=1 decodes (BIT-EXACT!).
    DevBuf<uint8_t> d_kv_spec(num_blks * geom.sub_block_bytes);
    DevBuf<uint8_t> d_kv_step(num_blks * geom.sub_block_bytes);
    DevBuf<uint8_t> d_tail_spec(tail_bytes);
    DevBuf<uint8_t> d_tail_step(tail_bytes);
    DevBuf<uint8_t> d_scratch(sb);

    DevBuf<int32_t> d_sel_prefill(static_cast<size_t>(prefill_len) * max_sel);
    DevBuf<int32_t> d_cnt_prefill(prefill_len);
    DevBuf<__nv_bfloat16> d_q_prefill(static_cast<size_t>(prefill_len) * qh * hd);
    DevBuf<__nv_bfloat16> d_g_prefill(static_cast<size_t>(prefill_len) * qh * hd);
    DevBuf<__nv_bfloat16> d_o_prefill(static_cast<size_t>(prefill_len) * qh * hd);

    d_kv_spec.fill_byte(kByteSentinel, stream.handle);
    d_kv_step.fill_byte(kByteSentinel, stream.handle);
    d_tail_spec.fill_byte(0U, stream.handle);
    d_tail_step.fill_byte(0U, stream.handle);

    run_step(0, prefill_len, d_pos.ptr, prefill_len, false, d_kv_spec, d_tail_spec, d_scratch,
             d_sel_prefill, d_cnt_prefill, d_q_prefill, d_g_prefill, d_o_prefill);
    run_step(0, prefill_len, d_pos.ptr, prefill_len, false, d_kv_step, d_tail_step, d_scratch,
             d_sel_prefill, d_cnt_prefill, d_q_prefill, d_g_prefill, d_o_prefill);

    // Speculative NT=8 verify in one call
    DevBuf<int32_t> d_sel_ver(static_cast<size_t>(verify_nt) * max_sel);
    DevBuf<int32_t> d_cnt_ver(verify_nt);
    DevBuf<__nv_bfloat16> d_q_ver(static_cast<size_t>(verify_nt) * qh * hd);
    DevBuf<__nv_bfloat16> d_g_ver(static_cast<size_t>(verify_nt) * qh * hd);
    DevBuf<__nv_bfloat16> d_o_ver(static_cast<size_t>(verify_nt) * qh * hd);
    d_sel_ver.fill_value(kI32Sentinel, stream.handle);
    d_cnt_ver.fill_value(kI32Sentinel, stream.handle);
    d_o_ver.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);

    run_step(prefill_len, verify_nt, d_pos.ptr + prefill_len, prefill_len + verify_nt, true,
             d_kv_spec, d_tail_spec, d_scratch, d_sel_ver, d_cnt_ver, d_q_ver, d_g_ver, d_o_ver);

    const auto ver_sel = d_sel_ver.download(stream.handle);
    const auto ver_cnt = d_cnt_ver.download(stream.handle);
    const auto ver_o = d_o_ver.download(stream.handle);

    // Step-by-step NT=1 decode for each of the 8 tokens
    DevBuf<int32_t> d_sel_1(max_sel);
    DevBuf<int32_t> d_cnt_1(1);
    DevBuf<__nv_bfloat16> d_q_1(static_cast<size_t>(qh) * hd);
    DevBuf<__nv_bfloat16> d_g_1(static_cast<size_t>(qh) * hd);
    DevBuf<__nv_bfloat16> d_o_1(static_cast<size_t>(qh) * hd);
    for (int t = 0; t < verify_nt; ++t) {
        d_sel_1.fill_value(kI32Sentinel, stream.handle);
        d_cnt_1.fill_value(kI32Sentinel, stream.handle);
        d_o_1.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        run_step(prefill_len + t, 1, d_pos.ptr + prefill_len + t, prefill_len + t + 1, false,
                 d_kv_step, d_tail_step, d_scratch, d_sel_1, d_cnt_1, d_q_1, d_g_1, d_o_1);
        const auto s1 = d_sel_1.download(stream.handle);
        const auto c1 = d_cnt_1.download(stream.handle);
        const auto o1 = d_o_1.download(stream.handle);

        EXPECT_EQ(ver_cnt[t], c1[0]) << "verify step " << t;
        for (uint32_t k = 0U; k < max_sel; ++k) {
            EXPECT_EQ(ver_sel[(static_cast<size_t>(t) * max_sel) + k], s1[k])
                << "verify step " << t << " slot " << k;
        }
        for (size_t i = 0U; i < o1.size(); ++i) {
            EXPECT_EQ(bf16_bits(ver_o[(static_cast<size_t>(t) * qh * hd) + i]), bf16_bits(o1[i]))
                << "BIT-EXACT mismatch at verify token " << t << " elem " << i;
        }
    }

    // Part B: Test qsa_rollback_slot across accept_count in {0, 1, 2, 3, 5, 8} followed by next_nt
    // new tokens vs clean shadow state!
    for (const int accept : {0, 1, 2, 3, 5, 8}) {
        DevBuf<uint8_t> d_kv_rb(num_blks * geom.sub_block_bytes);
        DevBuf<uint8_t> d_tail_rb(tail_bytes);
        DevBuf<uint8_t> d_kv_clean(num_blks * geom.sub_block_bytes);
        DevBuf<uint8_t> d_tail_clean(tail_bytes);
        d_kv_rb.fill_byte(kByteSentinel, stream.handle);
        d_kv_clean.fill_byte(kByteSentinel, stream.handle);
        d_tail_rb.fill_byte(0U, stream.handle);
        d_tail_clean.fill_byte(0U, stream.handle);

        // Both prefill [0..21)
        run_step(0, prefill_len, d_pos.ptr, prefill_len, false, d_kv_rb, d_tail_rb, d_scratch,
                 d_sel_prefill, d_cnt_prefill, d_q_prefill, d_g_prefill, d_o_prefill);
        run_step(0, prefill_len, d_pos.ptr, prefill_len, false, d_kv_clean, d_tail_clean, d_scratch,
                 d_sel_prefill, d_cnt_prefill, d_q_prefill, d_g_prefill, d_o_prefill);

        // Rollback path: verify NT=8 then rollback to `accept`
        run_step(prefill_len, verify_nt, d_pos.ptr + prefill_len, prefill_len + verify_nt, true,
                 d_kv_rb, d_tail_rb, d_scratch, d_sel_ver, d_cnt_ver, d_q_ver, d_g_ver, d_o_ver);

        DevBuf<int32_t> d_accept(std::vector<int32_t>{accept});
        QsaRollbackParams rp{};
        rp.d_tail_states = d_tail_rb.ptr;
        rp.d_accept_counts = d_accept.ptr;
        rp.batch_size = 1;
        rp.cfg = cfg;
        ASSERT_EQ(qsa_rollback_slot(rp, stream.handle), WARP_OK);

        // Clean path: only advance `accept` tokens (if accept > 0)
        if (accept > 0) {
            run_step(prefill_len, accept, d_pos.ptr + prefill_len, prefill_len + accept, false,
                     d_kv_clean, d_tail_clean, d_scratch, d_sel_ver, d_cnt_ver, d_q_ver, d_g_ver,
                     d_o_ver);
        }

        // Now run `next_nt` new tokens (from data offset prefill_len + verify_nt) at logical
        // positions [prefill_len + accept .. prefill_len + accept + next_nt)!
        const int next_data_off = prefill_len + verify_nt;
        const int next_pos_start = prefill_len + accept;
        DevBuf<int32_t> d_sel_rb(static_cast<size_t>(next_nt) * max_sel);
        DevBuf<int32_t> d_cnt_rb(next_nt);
        DevBuf<__nv_bfloat16> d_q_rb(static_cast<size_t>(next_nt) * qh * hd);
        DevBuf<__nv_bfloat16> d_g_rb(static_cast<size_t>(next_nt) * qh * hd);
        DevBuf<__nv_bfloat16> d_o_rb(static_cast<size_t>(next_nt) * qh * hd);

        DevBuf<int32_t> d_sel_cl(static_cast<size_t>(next_nt) * max_sel);
        DevBuf<int32_t> d_cnt_cl(next_nt);
        DevBuf<__nv_bfloat16> d_q_cl(static_cast<size_t>(next_nt) * qh * hd);
        DevBuf<__nv_bfloat16> d_g_cl(static_cast<size_t>(next_nt) * qh * hd);
        DevBuf<__nv_bfloat16> d_o_cl(static_cast<size_t>(next_nt) * qh * hd);

        run_step(next_data_off, next_nt, d_pos.ptr + next_pos_start, next_pos_start + next_nt,
                 false, d_kv_rb, d_tail_rb, d_scratch, d_sel_rb, d_cnt_rb, d_q_rb, d_g_rb, d_o_rb);
        run_step(next_data_off, next_nt, d_pos.ptr + next_pos_start, next_pos_start + next_nt,
                 false, d_kv_clean, d_tail_clean, d_scratch, d_sel_cl, d_cnt_cl, d_q_cl, d_g_cl,
                 d_o_cl);

        EXPECT_EQ(d_cnt_rb.download(stream.handle), d_cnt_cl.download(stream.handle))
            << "accept=" << accept;
        EXPECT_EQ(d_sel_rb.download(stream.handle), d_sel_cl.download(stream.handle))
            << "accept=" << accept;
        const auto o_rb = d_o_rb.download(stream.handle);
        const auto o_cl = d_o_cl.download(stream.handle);
        for (size_t i = 0U; i < o_rb.size(); ++i) {
            EXPECT_EQ(bf16_bits(o_rb[i]), bf16_bits(o_cl[i]))
                << "Rollback BIT-EXACT mismatch for accept=" << accept << " elem=" << i;
        }
    }
}

// ============================================================================
// Test 6: CUDA Graph Capture vs Eager Equivalence (0 D2H Syncs, PdlScope Active)
// ============================================================================
TEST(QsaGpuTest, CudaGraphCaptureVsEagerBitExact) {
    ScopedStream stream;
    stream.init();
    const int sm_count = query_sm_count();

    for (const auto codec : {QsaKvCodec::Nvfp4Fwht256, QsaKvCodec::Int8}) {
        QsaConfig cfg{};
        cfg.kv_codec = codec;
        QsaKvBlockGeometry geom{};
        ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);
        ASSERT_EQ(qsa_prepare(cfg), WARP_OK);

        const int T = 64;
        const uint32_t qh = cfg.num_q_heads;
        const uint32_t kvh = cfg.num_kv_heads;
        const uint32_t hd = cfg.head_dim;
        const uint32_t idx_qh = cfg.indexer_q_heads;
        const uint32_t idx_hd = cfg.indexer_head_dim;
        const uint32_t half_rot = cfg.rotary_dim / 2U;
        const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;
        const uint32_t num_blks = 2U;

        std::mt19937 rng(999U);
        std::vector<float> inv_freq;
        ASSERT_EQ(compute_mrope_inv_freq(cfg, inv_freq), WARP_OK);
        std::vector<int32_t> h_pos(T);
        std::iota(h_pos.begin(), h_pos.end(), 0);

        DevBuf<float> d_inv_freq(inv_freq);
        DevBuf<int32_t> d_pos(h_pos);
        DevBuf<float> d_cos(static_cast<size_t>(T) * half_rot);
        DevBuf<float> d_sin(static_cast<size_t>(T) * half_rot);
        DevBuf<__nv_bfloat16> d_idx_q(
            rand_bf16(rng, static_cast<size_t>(T) * idx_qh * idx_hd, 1.0F));
        DevBuf<__nv_bfloat16> d_idx_k(rand_bf16(rng, static_cast<size_t>(T) * idx_hd, 1.0F));
        DevBuf<__nv_bfloat16> d_idx_qn(rand_bf16(rng, idx_hd, 0.2F));
        DevBuf<__nv_bfloat16> d_idx_kn(rand_bf16(rng, idx_hd, 0.2F));
        DevBuf<__nv_bfloat16> d_q_proj(rand_bf16(rng, static_cast<size_t>(T) * 2U * qh * hd, 1.0F));
        DevBuf<__nv_bfloat16> d_k_src(rand_bf16(rng, static_cast<size_t>(T) * kvh * hd, 1.0F));
        DevBuf<__nv_bfloat16> d_v_src(rand_bf16(rng, static_cast<size_t>(T) * kvh * hd, 1.0F));
        DevBuf<__nv_bfloat16> d_qn(rand_bf16(rng, hd, 0.2F));
        DevBuf<__nv_bfloat16> d_kn(rand_bf16(rng, hd, 0.2F));
        DevBuf<uint32_t> d_bt(std::vector<uint32_t>{1U, 0U});
        DevBuf<uint8_t> d_kv(num_blks * geom.sub_block_bytes);
        DevBuf<uint8_t> d_tail(compute_qsa_tail_state_bytes(cfg, 1U, 1U));
        const size_t sb = compute_qsa_scratch_bytes(cfg, T, T, sm_count);
        DevBuf<uint8_t> d_scratch(sb);
        DevBuf<int32_t> d_sel(static_cast<size_t>(T) * max_sel);
        DevBuf<int32_t> d_cnt(T);
        DevBuf<__nv_bfloat16> d_q_out(static_cast<size_t>(T) * qh * hd);
        DevBuf<__nv_bfloat16> d_g_out(static_cast<size_t>(T) * qh * hd);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(T) * qh * hd);

        auto enqueue_pipeline = [&](cudaStream_t s) {
            warp::PdlScope pdl{};
            QsaMropeParams mp{};
            mp.d_positions = d_pos.ptr;
            mp.d_inv_freq = d_inv_freq.ptr;
            mp.cos_out = d_cos.ptr;
            mp.sin_out = d_sin.ptr;
            mp.total_tokens = T;
            mp.positions_are_3d = false;
            mp.cfg = cfg;
            ASSERT_EQ(qsa_mrope_compute(mp, s), WARP_OK);

            QsaIndexerParams ip{};
            ip.q_in = d_idx_q.ptr;
            ip.k_in = d_idx_k.ptr;
            ip.q_norm_w = d_idx_qn.ptr;
            ip.k_norm_w = d_idx_kn.ptr;
            ip.cos = d_cos.ptr;
            ip.sin = d_sin.ptr;
            ip.total_rows = T;
            ip.max_kv_len = T;
            ip.d_positions = d_pos.ptr;
            ip.d_tail_states = d_tail.ptr;
            ip.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
            ip.scratch = d_scratch.ptr;
            ip.scratch_bytes = sb;
            ip.selected_indices_out = d_sel.ptr;
            ip.selected_counts_out = d_cnt.ptr;
            ip.cfg = cfg;
            ASSERT_EQ(qsa_indexer_update_and_topk(ip, s), WARP_OK);

            QsaKvAppendParams ap{};
            ap.q_proj = d_q_proj.ptr;
            ap.k_src = d_k_src.ptr;
            ap.v_src = d_v_src.ptr;
            ap.q_norm_w = d_qn.ptr;
            ap.k_norm_w = d_kn.ptr;
            ap.cos = d_cos.ptr;
            ap.sin = d_sin.ptr;
            ap.q_out = d_q_out.ptr;
            ap.gate_out = d_g_out.ptr;
            ap.total_rows = T;
            ap.d_positions = d_pos.ptr;
            ap.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
            ap.cfg = cfg;
            ASSERT_EQ(qsa_kv_append(ap, s), WARP_OK);

            QsaAttnParams sp{};
            sp.q = d_q_out.ptr;
            sp.gate = d_g_out.ptr;
            sp.selected_indices = d_sel.ptr;
            sp.selected_counts = d_cnt.ptr;
            sp.out = d_out.ptr;
            sp.total_rows = T;
            sp.max_kv_len = T;
            sp.sm_count = sm_count;
            sp.kv_table = {d_kv.ptr, d_bt.ptr, static_cast<int>(num_blks), 0U};
            sp.scratch = d_scratch.ptr;
            sp.scratch_bytes = sb;
            sp.cfg = cfg;
            ASSERT_EQ(qsa_sparse_attn(sp, s), WARP_OK);
        };

        // 1. Eager run
        d_kv.fill_byte(kByteSentinel, stream.handle);
        d_tail.fill_byte(0U, stream.handle);
        d_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        enqueue_pipeline(stream.handle);
        const auto eager_out = d_out.download(stream.handle);
        ASSERT_FALSE(has_bf16_sentinel(eager_out));

        // 2. Capture graph (strict zero D2H syncs — any D2H sync would fail stream capture!)
        d_kv.fill_byte(kByteSentinel, stream.handle);
        d_tail.fill_byte(0U, stream.handle);
        d_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        enqueue_pipeline(stream.handle);
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph), cudaSuccess);
        ASSERT_NE(graph, nullptr);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0U), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream.handle), cudaSuccess);

        const auto graph_out = d_out.download(stream.handle);
        ASSERT_FALSE(has_bf16_sentinel(graph_out));
        for (size_t i = 0U; i < eager_out.size(); ++i) {
            EXPECT_EQ(bf16_bits(graph_out[i]), bf16_bits(eager_out[i]))
                << "Graph vs Eager mismatch at " << i;
        }

        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

// ============================================================================
// Test 7: Positive Red-Control & Invalid Argument Rejection (WARP_ERR_INVALID_ARG)
// ============================================================================
TEST(QsaGpuTest, NegativeControlsAndSentinelRedControl) {
    ScopedStream stream;
    stream.init();

    // Positive red-control: verify sentinel detector deterministically flags an untouched buffer.
    {
        DevBuf<__nv_bfloat16> d_untouched(16);
        d_untouched.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);
        EXPECT_TRUE(has_bf16_sentinel(d_untouched.download(stream.handle)));
    }

    // Invalid config rejected by qsa_prepare
    {
        QsaConfig bad{};
        bad.head_dim = 128U; // invalid for Nvfp4Fwht256
        EXPECT_EQ(qsa_prepare(bad), WARP_ERR_INVALID_ARG);
    }
    // Null / bad args rejected by all 5 GPU entrypoints without mutating sentinel buffers
    {
        QsaMropeParams mp{};
        EXPECT_EQ(qsa_mrope_compute(mp, stream.handle), WARP_ERR_INVALID_ARG);

        QsaIndexerParams ip{};
        EXPECT_EQ(qsa_indexer_update_and_topk(ip, stream.handle), WARP_ERR_INVALID_ARG);

        QsaKvAppendParams ap{};
        EXPECT_EQ(qsa_kv_append(ap, stream.handle), WARP_ERR_INVALID_ARG);

        QsaAttnParams sp{};
        EXPECT_EQ(qsa_sparse_attn(sp, stream.handle), WARP_ERR_INVALID_ARG);

        QsaRollbackParams rp{};
        EXPECT_EQ(qsa_rollback_slot(rp, stream.handle), WARP_ERR_INVALID_ARG);
    }
    // Undersized scratch & invalid enum rejected cleanly
    {
        QsaConfig cfg{};
        DevBuf<__nv_bfloat16> d_q(16U * 256U);
        DevBuf<__nv_bfloat16> d_g(16U * 256U);
        DevBuf<__nv_bfloat16> d_out(16U * 256U);
        DevBuf<int32_t> d_sel(2051);
        DevBuf<int32_t> d_cnt(1);
        DevBuf<uint32_t> d_bt(1);
        DevBuf<uint8_t> d_kv(cfg.sub_block_bytes);
        DevBuf<uint8_t> d_tiny_scratch(64);
        d_out.fill_value(bf16_from_bits(kBf16SentinelBits), stream.handle);

        QsaAttnParams sp{};
        sp.q = d_q.ptr;
        sp.gate = d_g.ptr;
        sp.selected_indices = d_sel.ptr;
        sp.selected_counts = d_cnt.ptr;
        sp.out = d_out.ptr;
        sp.total_rows = 1;
        sp.max_kv_len = 4096; // triggers split-KV > 1
        sp.sm_count = 36;
        sp.kv_table = {d_kv.ptr, d_bt.ptr, 1, 0U};
        sp.scratch = d_tiny_scratch.ptr;
        sp.scratch_bytes = 64U; // too small for split-KV scratch!
        sp.cfg = cfg;
        EXPECT_EQ(qsa_sparse_attn(sp, stream.handle), WARP_ERR_INVALID_ARG);
        // Output buffer must still carry untouched sentinel!
        EXPECT_TRUE(has_bf16_sentinel(d_out.download(stream.handle)));

        // Invalid kv_codec enum
        sp.max_kv_len = 16; // no split-KV needed
        sp.cfg.kv_codec = std::bit_cast<QsaKvCodec>(uint8_t{99U});
        EXPECT_EQ(qsa_sparse_attn(sp, stream.handle), WARP_ERR_INVALID_ARG);
    }
}

// ============================================================================
// Test 8: Permuted d_row_to_seq Indexer Update + Scoring (Zero Cross-Seq KV Corruption)
// ============================================================================
TEST(QsaGpuTest, IndexerPermutedRowToSeqNoCrossSeqCorruption) {
    ScopedStream stream;
    stream.init();

    QsaConfig cfg{};
    cfg.indexer_budget = 8U; // top-2 groups + up to 3 tail = 11 max_selected
    QsaKvBlockGeometry geom{};
    ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

    const uint32_t qh = cfg.indexer_q_heads;
    const uint32_t hd = cfg.indexer_head_dim;
    const uint32_t half_rot = cfg.rotary_dim / 2U;
    const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;

    // 3-slot kv_table (slots 0, 1, 2 -> distinct physical blocks 0, 1, 2).
    // Batch of 2 seqs: batch seq 0 -> kv_seq 2 (22 tokens), batch seq 1 -> kv_seq 0 (19 tokens).
    // Slot 1 is untouched and must keep 100% sentinel bytes (catching seq_idx vs d_row_to_seq bug!).
    const std::vector<int32_t> cu_seqlens = {0, 22, 41};
    const std::vector<int32_t> slot_ids = {2, 0};
    const int total_rows = 41;
    const int max_kv = 22;

    std::vector<int32_t> row_to_seq(total_rows);
    std::vector<int32_t> positions(total_rows);
    for (int r = 0; r < 22; ++r) {
        row_to_seq[r] = 2;
        positions[r] = r;
    }
    for (int r = 22; r < 41; ++r) {
        row_to_seq[r] = 0;
        positions[r] = r - 22;
    }

    std::vector<__nv_bfloat16> h_qn(hd, f32_to_bf16(0.0F));
    std::vector<__nv_bfloat16> h_kn(hd, f32_to_bf16(0.0F));
    std::vector<float> h_cos(static_cast<size_t>(total_rows) * half_rot, 1.0F);
    std::vector<float> h_sin(static_cast<size_t>(total_rows) * half_rot, 0.0F);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(total_rows) * hd, f32_to_bf16(0.0F));
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(total_rows) * qh * hd, f32_to_bf16(0.0F));

    // Batch seq 0 (kv_seq 2): group 3 (pos 12..15) highest (+1 on [64..127]),
    // group 1 (pos 4..7) second (+1 on [64..95]).
    for (int pos = 12; pos < 16; ++pos) {
        for (uint32_t d = 64U; d < 128U; ++d) {
            h_k[(static_cast<size_t>(pos) * hd) + d] = f32_to_bf16(1.0F);
        }
    }
    for (int pos = 4; pos < 8; ++pos) {
        for (uint32_t d = 64U; d < 96U; ++d) {
            h_k[(static_cast<size_t>(pos) * hd) + d] = f32_to_bf16(1.0F);
        }
    }
    for (uint32_t h = 0U; h < qh; ++h) {
        for (uint32_t d = 64U; d < 128U; ++d) {
            h_q[(((static_cast<size_t>(21) * qh) + h) * hd) + d] = f32_to_bf16(1.0F);
        }
    }

    // Batch seq 1 (kv_seq 0, rows 22..40): group 2 (pos 8..11) highest (+1 on [64..127]),
    // group 0 (pos 0..3) second (+1 on [64..95]).
    for (int pos = 8; pos < 12; ++pos) {
        for (uint32_t d = 64U; d < 128U; ++d) {
            h_k[(static_cast<size_t>(22 + pos) * hd) + d] = f32_to_bf16(1.0F);
        }
    }
    for (int pos = 0; pos < 4; ++pos) {
        for (uint32_t d = 64U; d < 96U; ++d) {
            h_k[(static_cast<size_t>(22 + pos) * hd) + d] = f32_to_bf16(1.0F);
        }
    }
    for (uint32_t h = 0U; h < qh; ++h) {
        for (uint32_t d = 64U; d < 128U; ++d) {
            h_q[(((static_cast<size_t>(40) * qh) + h) * hd) + d] = f32_to_bf16(1.0F);
        }
    }

    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_k(h_k);
    DevBuf<__nv_bfloat16> d_qn(h_qn);
    DevBuf<__nv_bfloat16> d_kn(h_kn);
    DevBuf<float> d_cos(h_cos);
    DevBuf<float> d_sin(h_sin);
    DevBuf<int32_t> d_cu(cu_seqlens);
    DevBuf<int32_t> d_r2s(row_to_seq);
    DevBuf<int32_t> d_pos(positions);
    DevBuf<int32_t> d_slots(slot_ids);
    DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U, 1U, 2U});
    DevBuf<uint8_t> d_kv(3U * geom.sub_block_bytes);
    DevBuf<uint8_t> d_tail(compute_qsa_tail_state_bytes(cfg, 3U, 1U));
    const size_t sb = compute_qsa_scratch_bytes(cfg, total_rows, max_kv, 36U);
    DevBuf<uint8_t> d_scratch(sb);
    DevBuf<int32_t> d_sel(static_cast<size_t>(total_rows) * max_sel);
    DevBuf<int32_t> d_cnt(total_rows);

    d_kv.fill_byte(kByteSentinel, stream.handle);
    d_tail.fill_byte(0U, stream.handle);
    d_sel.fill_value(kI32Sentinel, stream.handle);
    d_cnt.fill_value(kI32Sentinel, stream.handle);

    QsaIndexerParams p{};
    p.q_in = d_q.ptr;
    p.k_in = d_k.ptr;
    p.q_norm_w = d_qn.ptr;
    p.k_norm_w = d_kn.ptr;
    p.cos = d_cos.ptr;
    p.sin = d_sin.ptr;
    p.total_rows = total_rows;
    p.max_kv_len = max_kv;
    p.num_seqs = 2U;
    p.d_cu_seqlens = d_cu.ptr;
    p.d_row_to_seq = d_r2s.ptr;
    p.d_positions = d_pos.ptr;
    p.d_slot_ids = d_slots.ptr;
    p.d_tail_states = d_tail.ptr;
    p.kv_table = {d_kv.ptr, d_bt.ptr, 1, 0U};
    p.scratch = d_scratch.ptr;
    p.scratch_bytes = sb;
    p.selected_indices_out = d_sel.ptr;
    p.selected_counts_out = d_cnt.ptr;
    p.cfg = cfg;
    ASSERT_EQ(qsa_indexer_update_and_topk(p, stream.handle), WARP_OK);

    const auto got_cnt = d_cnt.download(stream.handle);
    const auto got_sel = d_sel.download(stream.handle);
    const auto got_kv = d_kv.download(stream.handle);
    ASSERT_FALSE(has_i32_sentinel(got_cnt));
    ASSERT_FALSE(has_i32_sentinel(got_sel));

    // Slot 1 physical block must be 100% untouched sentinel!
    for (size_t off = geom.sub_block_bytes; off < 2U * geom.sub_block_bytes; ++off) {
        ASSERT_EQ(got_kv[off], kByteSentinel) << "Slot 1 KV corrupted at offset " << off;
    }

    // Batch seq 0 (row 21, kv_seq 2): groups 3 (12..15), 1 (4..7), tail (20, 21), pad (-1).
    EXPECT_EQ(got_cnt[21], 10);
    const std::array<int32_t, 11> exp_seq0 = {12, 13, 14, 15, 4, 5, 6, 7, 20, 21, -1};
    for (size_t i = 0U; i < exp_seq0.size(); ++i) {
        EXPECT_EQ(got_sel[(static_cast<size_t>(21) * max_sel) + i], exp_seq0[i])
            << "seq0 mismatch at slot " << i;
    }

    // Batch seq 1 (row 40, kv_seq 0): groups 2 (8..11), 0 (0..3), tail (16, 17, 18).
    EXPECT_EQ(got_cnt[40], 11);
    const std::array<int32_t, 11> exp_seq1 = {8, 9, 10, 11, 0, 1, 2, 3, 16, 17, 18};
    for (size_t i = 0U; i < exp_seq1.size(); ++i) {
        EXPECT_EQ(got_sel[(static_cast<size_t>(40) * max_sel) + i], exp_seq1[i])
            << "seq1 mismatch at slot " << i;
    }

    // Single-sequence (num_seqs == 1, d_cu_seqlens == nullptr) with non-zero d_row_to_seq == 2
    // must write strictly to slot 2 while leaving slots 0 and 1 untouched.
    d_kv.fill_byte(kByteSentinel, stream.handle);
    d_tail.fill_byte(0U, stream.handle);
    d_sel.fill_value(kI32Sentinel, stream.handle);
    d_cnt.fill_value(kI32Sentinel, stream.handle);

    QsaIndexerParams p1 = p;
    p1.total_rows = 22;
    p1.num_seqs = 1U;
    p1.d_cu_seqlens = nullptr;
    ASSERT_EQ(qsa_indexer_update_and_topk(p1, stream.handle), WARP_OK);

    const auto got_cnt1 = d_cnt.download(stream.handle);
    const auto got_sel1 = d_sel.download(stream.handle);
    const auto got_kv1 = d_kv.download(stream.handle);
    EXPECT_EQ(got_cnt1[21], 10);
    for (size_t i = 0U; i < exp_seq0.size(); ++i) {
        EXPECT_EQ(got_sel1[(static_cast<size_t>(21) * max_sel) + i], exp_seq0[i]);
    }
    for (size_t off = 0U; off < 2U * geom.sub_block_bytes; ++off) {
        ASSERT_EQ(got_kv1[off], kByteSentinel) << "Slot 0/1 corrupted at offset " << off;
    }
}

// ============================================================================
// Test 9: qsa_rollback_slot on Unstaged Slot (staged_nt == 0) with Non-Zero Tail
// ============================================================================
TEST(QsaGpuTest, RollbackOnUnstagedNonZeroTailIsNoOp) {
    ScopedStream stream;
    stream.init();

    QsaConfig cfg{};
    cfg.indexer_budget = 16U;
    QsaKvBlockGeometry geom{};
    ASSERT_EQ(compute_qsa_kv_block_geometry(cfg, geom), WARP_OK);

    const int prefix_len = 7; // past_kv_len % 4 == 3 -> 1 complete group + 3 live tail tokens
    const int total_len = 8;  // token 7 completes group 1 (tokens 4..7)
    const uint32_t qh = cfg.indexer_q_heads;
    const uint32_t hd = cfg.indexer_head_dim;
    const uint32_t half_rot = cfg.rotary_dim / 2U;
    const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;

    std::mt19937 rng(0x51A7BEEFU);
    const auto h_q = rand_bf16(rng, static_cast<size_t>(total_len) * qh * hd, 1.0F);
    const auto h_k = rand_bf16(rng, static_cast<size_t>(total_len) * hd, 1.0F);
    const auto h_qn = rand_bf16(rng, hd, 0.2F);
    const auto h_kn = rand_bf16(rng, hd, 0.2F);
    std::vector<int32_t> h_pos(total_len);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    std::vector<float> h_cos;
    std::vector<float> h_sin;
    cpu_mrope_cos_sin(cfg, h_pos, total_len, false, h_cos, h_sin);

    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_k(h_k);
    DevBuf<__nv_bfloat16> d_qn(h_qn);
    DevBuf<__nv_bfloat16> d_kn(h_kn);
    DevBuf<float> d_cos(h_cos);
    DevBuf<float> d_sin(h_sin);
    DevBuf<int32_t> d_pos(h_pos);
    DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U});

    const size_t tail_bytes = compute_qsa_tail_state_bytes(cfg, 1U, 1U);
    const size_t sb = compute_qsa_scratch_bytes(cfg, total_len, total_len, 36U);
    DevBuf<uint8_t> d_scratch(sb);

    DevBuf<uint8_t> d_kv_rb(geom.sub_block_bytes);
    DevBuf<uint8_t> d_kv_ref(geom.sub_block_bytes);
    DevBuf<uint8_t> d_tail_rb(tail_bytes);
    DevBuf<uint8_t> d_tail_ref(tail_bytes);
    DevBuf<int32_t> d_sel_rb(static_cast<size_t>(total_len) * max_sel);
    DevBuf<int32_t> d_cnt_rb(total_len);
    DevBuf<int32_t> d_sel_ref(static_cast<size_t>(total_len) * max_sel);
    DevBuf<int32_t> d_cnt_ref(total_len);

    d_kv_rb.fill_byte(kByteSentinel, stream.handle);
    d_kv_ref.fill_byte(kByteSentinel, stream.handle);
    d_tail_rb.fill_byte(0U, stream.handle);
    d_tail_ref.fill_byte(0U, stream.handle);

    auto make_params = [&](int off, int n, int max_kv, DevBuf<uint8_t>& d_kv,
                           DevBuf<uint8_t>& d_tail, DevBuf<int32_t>& d_sel,
                           DevBuf<int32_t>& d_cnt) {
        QsaIndexerParams p{};
        p.q_in = d_q.ptr + (static_cast<size_t>(off) * qh * hd);
        p.k_in = d_k.ptr + (static_cast<size_t>(off) * hd);
        p.q_norm_w = d_qn.ptr;
        p.k_norm_w = d_kn.ptr;
        p.cos = d_cos.ptr + (static_cast<size_t>(off) * half_rot);
        p.sin = d_sin.ptr + (static_cast<size_t>(off) * half_rot);
        p.total_rows = n;
        p.max_kv_len = max_kv;
        p.d_positions = d_pos.ptr + off;
        p.d_tail_states = d_tail.ptr;
        p.kv_table = {d_kv.ptr, d_bt.ptr, 1, 0U};
        p.scratch = d_scratch.ptr;
        p.scratch_bytes = sb;
        p.selected_indices_out = d_sel.ptr;
        p.selected_counts_out = d_cnt.ptr;
        p.cfg = cfg;
        return p;
    };

    // Normal non-speculative prefill of 7 tokens -> staged_nt == 0, live_tail == 3.
    ASSERT_EQ(qsa_indexer_update_and_topk(
                  make_params(0, prefix_len, prefix_len, d_kv_rb, d_tail_rb, d_sel_rb, d_cnt_rb),
                  stream.handle),
              WARP_OK);
    ASSERT_EQ(qsa_indexer_update_and_topk(make_params(0, prefix_len, prefix_len, d_kv_ref,
                                                      d_tail_ref, d_sel_ref, d_cnt_ref),
                                          stream.handle),
              WARP_OK);

    const auto tail_before = d_tail_rb.download(stream.handle);

    // Invoke qsa_rollback_slot on the unstaged slot with both 0 and non-zero accept_counts.
    for (const int32_t accept : {0, 3}) {
        DevBuf<int32_t> d_accept(std::vector<int32_t>{accept});
        QsaRollbackParams rp{};
        rp.d_tail_states = d_tail_rb.ptr;
        rp.d_accept_counts = d_accept.ptr;
        rp.batch_size = 1;
        rp.cfg = cfg;
        ASSERT_EQ(qsa_rollback_slot(rp, stream.handle), WARP_OK);
    }

    const auto tail_after = d_tail_rb.download(stream.handle);
    EXPECT_EQ(tail_after, tail_before);

    // Advance 1 token (pos 7) to complete group 1 from live_tail; output & KV must be bit-exact!
    d_sel_rb.fill_value(kI32Sentinel, stream.handle);
    d_cnt_rb.fill_value(kI32Sentinel, stream.handle);
    d_sel_ref.fill_value(kI32Sentinel, stream.handle);
    d_cnt_ref.fill_value(kI32Sentinel, stream.handle);

    ASSERT_EQ(qsa_indexer_update_and_topk(
                  make_params(prefix_len, 1, total_len, d_kv_rb, d_tail_rb, d_sel_rb, d_cnt_rb),
                  stream.handle),
              WARP_OK);
    ASSERT_EQ(qsa_indexer_update_and_topk(
                  make_params(prefix_len, 1, total_len, d_kv_ref, d_tail_ref, d_sel_ref, d_cnt_ref),
                  stream.handle),
              WARP_OK);

    EXPECT_EQ(d_cnt_rb.download(stream.handle)[0], d_cnt_ref.download(stream.handle)[0]);
    const auto sel_rb = d_sel_rb.download(stream.handle);
    const auto sel_ref = d_sel_ref.download(stream.handle);
    for (uint32_t i = 0U; i < max_sel; ++i) {
        EXPECT_EQ(sel_rb[i], sel_ref[i]) << "slot " << i;
    }
    EXPECT_EQ(d_kv_rb.download(stream.handle), d_kv_ref.download(stream.handle));
}

} // namespace
} // namespace warp::qsa
