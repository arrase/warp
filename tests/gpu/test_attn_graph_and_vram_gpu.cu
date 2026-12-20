#include "vmm_test_helpers.cuh"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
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
#include <optional>
#include <queue>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

using warp::vmm_test::device_ptr_cast;
using warp::vmm_test::ScopedCudaStream;
using warp::vmm_test::ScopedStreamRegistration;

constexpr int kSentinelByte = 0xA5;
constexpr float kEps = 1.0e-6F;
constexpr double kSwaRopeTheta = 10000.0;
constexpr double kGlobalRopeTheta = 1000000.0;
constexpr int kSwaRotaryPairs = 128;
constexpr int kGlobalRotaryPairs = 64;
constexpr int kPeriodicPeriod = 64;

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    explicit DevBuf(size_t n) : count(n) {
        if (n > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n * sizeof(T)), cudaSuccess);
            ptr = static_cast<T*>(raw);
        }
    }
    explicit DevBuf(const std::vector<T>& src) : DevBuf(src.size()) { upload(src); }
    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&&) = delete;
    DevBuf& operator=(DevBuf&&) = delete;

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(cudaMemcpy(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        return dst;
    }

    void fill_sentinel(int byte_val = kSentinelByte, cudaStream_t stream = nullptr) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, bytes(), stream), cudaSuccess);
        if (stream == nullptr) {
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }
};

struct ScopedCudaGraph {
    cudaGraph_t handle = nullptr;
    ~ScopedCudaGraph() {
        if (handle != nullptr) {
            (void)cudaGraphDestroy(handle);
        }
    }
    ScopedCudaGraph() = default;
    ScopedCudaGraph(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph& operator=(const ScopedCudaGraph&) = delete;
};

struct ScopedCudaGraphExec {
    cudaGraphExec_t handle = nullptr;
    ~ScopedCudaGraphExec() {
        if (handle != nullptr) {
            (void)cudaGraphExecDestroy(handle);
        }
    }
    ScopedCudaGraphExec() = default;
    ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
};

struct VmmEnv {
    VmmDriverOps ops{};
    ScopedCudaStream stream;
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    std::optional<StreamQuiescer> quiescer;
    std::optional<ScopedStreamRegistration> stream_reg;

    void init(uint64_t max_pages) {
        auto ops_out = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_out.ok()) << ops_out.error;
        ops = *ops_out.value;
        ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = max_pages;
        res_cfg.init_stream = stream.handle();
        auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir = std::move(*res_out.value);

        quiescer.emplace(ops);
        stream_reg.emplace(*quiescer, stream.handle());
        ASSERT_EQ(stream_reg->register_now(), WARP_OK);
    }
};

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_sym(uint32_t& state, float scale = 1.0F) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] __nv_bfloat16 f32_to_bf16(float x) noexcept {
    return __float2bfloat16_rn(x);
}

[[nodiscard]] float bf16_to_f32(__nv_bfloat16 x) noexcept {
    return __bfloat162float(x);
}

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_rand_bf16(size_t count, float scale, uint32_t& rng) {
    std::vector<__nv_bfloat16> out(count);
    for (auto& v : out) {
        v = f32_to_bf16(rand_sym(rng, scale));
    }
    return out;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_norm_weights(int head_dim, float base, float span,
                                                           uint32_t& rng) {
    std::vector<__nv_bfloat16> w(static_cast<size_t>(head_dim));
    for (int d = 0; d < head_dim; ++d) {
        const float u = static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F;
        w[static_cast<size_t>(d)] = f32_to_bf16(base + (span * u));
    }
    return w;
}

[[nodiscard]] AttnLayerConfig make_swa_hd256_cfg() noexcept {
    return AttnLayerConfig{
        .n_head = 16,
        .n_kv = 8,
        .head_dim = 256,
        .window_size = 1024,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = KvStorageLayout::UnifiedKV,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = 1536,
        .max_chunk_tokens = 512,
    };
}

[[nodiscard]] AttnLayerConfig make_global_hd512_cfg(int n_kv, uint32_t sub_block_bytes) noexcept {
    return AttnLayerConfig{
        .n_head = 16,
        .n_kv = n_kv,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = sub_block_bytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
}

struct DeviceRopeTable {
    DevBuf<float> lo;
    DevBuf<float> hi;
    warp::kernels::RopeTab view{};

    DeviceRopeTable(int head_dim, int rotary_pairs, double theta, int64_t max_positions)
        : lo(warp::kernels::rope_lo_floats(rotary_pairs)),
          hi(warp::kernels::rope_hi_floats(rotary_pairs, max_positions)) {
        std::vector<float> h_lo(lo.count);
        std::vector<float> h_hi(hi.count);
        EXPECT_EQ(warp::kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions,
                                                  h_lo, h_hi),
                  WARP_OK);
        lo.upload(h_lo);
        hi.upload(h_hi);
        view = warp::kernels::RopeTab{
            .lo = lo.ptr,
            .hi = hi.ptr,
            .head_dim = head_dim,
            .rotary_pairs = rotary_pairs,
            .max_positions = max_positions,
        };
    }
};

struct RopeTableFp64 {
    int rotary_pairs = 0;
    std::vector<double> lo_cos;
    std::vector<double> lo_sin;
    std::vector<double> hi_cos;
    std::vector<double> hi_sin;

    RopeTableFp64(int head_dim, int rp, double theta, int64_t max_positions) : rotary_pairs(rp) {
        if (rp <= 0 || max_positions <= 0LL) {
            return;
        }
        const auto rp_sz = static_cast<size_t>(rp);
        const int64_t hi_rows = ((max_positions - 1LL) / warp::kernels::kRopeLoEntries) + 1LL;
        lo_cos.resize(static_cast<size_t>(warp::kernels::kRopeLoEntries) * rp_sz);
        lo_sin.resize(lo_cos.size());
        hi_cos.resize(static_cast<size_t>(hi_rows) * rp_sz);
        hi_sin.resize(hi_cos.size());

        const auto hd_f64 = static_cast<double>(head_dim);
        for (int j = 0; j < rp; ++j) {
            const double inv_freq = std::pow(theta, (-2.0 * static_cast<double>(j)) / hd_f64);
            for (int64_t b = 0LL; b < warp::kernels::kRopeLoEntries; ++b) {
                const double angle = static_cast<double>(b) * inv_freq;
                const size_t idx = (static_cast<size_t>(b) * rp_sz) + static_cast<size_t>(j);
                lo_cos[idx] = std::cos(angle);
                lo_sin[idx] = std::sin(angle);
            }
            for (int64_t a = 0LL; a < hi_rows; ++a) {
                const double angle =
                    static_cast<double>(a * warp::kernels::kRopeLoEntries) * inv_freq;
                const size_t idx = (static_cast<size_t>(a) * rp_sz) + static_cast<size_t>(j);
                hi_cos[idx] = std::cos(angle);
                hi_sin[idx] = std::sin(angle);
            }
        }
    }

    void cos_sin_row(int32_t pos, double* out_cos, double* out_sin) const noexcept {
        const auto u_pos = static_cast<uint32_t>(pos);
        const auto rp_sz = static_cast<size_t>(rotary_pairs);
        const size_t lo_base = static_cast<size_t>(u_pos & 255U) * rp_sz;
        const size_t hi_base = static_cast<size_t>(u_pos >> 8U) * rp_sz;
        for (int j = 0; j < rotary_pairs; ++j) {
            const double lc = lo_cos[lo_base + static_cast<size_t>(j)];
            const double ls = lo_sin[lo_base + static_cast<size_t>(j)];
            const double hc = hi_cos[hi_base + static_cast<size_t>(j)];
            const double hs = hi_sin[hi_base + static_cast<size_t>(j)];
            out_cos[j] = (hc * lc) - (hs * ls);
            out_sin[j] = (hs * lc) + (hc * ls);
        }
    }
};

void cpu_rmsnorm_rope_head_fp64(const __nv_bfloat16* src, const __nv_bfloat16* norm_w, int head_dim,
                                float eps, bool apply_rope, int rotary_pairs, double theta,
                                int32_t pos, __nv_bfloat16* dst) {
    double ss = 0.0;
    for (int d = 0; d < head_dim; ++d) {
        const double v = static_cast<double>(bf16_to_f32(src[d]));
        ss += v * v;
    }
    const double inv_rms =
        1.0 / std::sqrt((ss / static_cast<double>(head_dim)) + static_cast<double>(eps));

    std::vector<double> tmp(static_cast<size_t>(head_dim));
    for (int d = 0; d < head_dim; ++d) {
        double v = static_cast<double>(bf16_to_f32(src[d])) * inv_rms;
        if (norm_w != nullptr) {
            v *= static_cast<double>(bf16_to_f32(norm_w[d]));
        }
        tmp[static_cast<size_t>(d)] = v;
    }

    const int half = head_dim / 2;
    if (apply_rope && rotary_pairs > 0) {
        const auto hd_f64 = static_cast<double>(head_dim);
        for (int j = 0; j < rotary_pairs; ++j) {
            const double inv_freq = std::pow(theta, (-2.0 * static_cast<double>(j)) / hd_f64);
            const double angle = static_cast<double>(pos) * inv_freq;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const double x0 = tmp[static_cast<size_t>(j)];
            const double x1 = tmp[static_cast<size_t>(j + half)];
            tmp[static_cast<size_t>(j)] = (x0 * c) - (x1 * s);
            tmp[static_cast<size_t>(j + half)] = (x1 * c) + (x0 * s);
        }
    }

    for (int d = 0; d < head_dim; ++d) {
        dst[d] = f32_to_bf16(static_cast<float>(tmp[static_cast<size_t>(d)]));
    }
}

[[nodiscard]] std::vector<double>
cpu_attn_decode_row_fp64(const AttnLayerConfig& cfg, const __nv_bfloat16* q_row,
                         const __nv_bfloat16* k_seq, const __nv_bfloat16* v_seq, int32_t base_pos,
                         const __nv_bfloat16* k_norm_w, int rotary_pairs, double rope_theta,
                         int32_t q_pos, int32_t kv_len) {
    const int hd = cfg.head_dim;
    const int half = hd / 2;
    const int group_size = cfg.n_head / cfg.n_kv;
    std::vector<double> out(static_cast<size_t>(cfg.n_head * hd), 0.0);

    if (q_pos < 0 || kv_len <= 0) {
        return out;
    }
    const int k_start =
        (cfg.window_size > 0 && q_pos >= cfg.window_size) ? (q_pos - cfg.window_size + 1) : 0;
    const int k_end = std::min(q_pos + 1, kv_len);
    if (k_start >= k_end) {
        return out;
    }

    const int n_active = k_end - k_start;
    std::vector<double> inv_freqs;
    if (cfg.k_eq_v && rotary_pairs > 0) {
        inv_freqs.resize(static_cast<size_t>(rotary_pairs));
        for (int j = 0; j < rotary_pairs; ++j) {
            inv_freqs[static_cast<size_t>(j)] =
                std::pow(rope_theta, (-2.0 * static_cast<double>(j)) / static_cast<double>(hd));
        }
    }

    std::vector<double> k_buf(static_cast<size_t>(hd));
    std::vector<double> scores(static_cast<size_t>(group_size * n_active));
    const size_t kv_row_stride = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(hd);

    for (int kvh = 0; kvh < cfg.n_kv; ++kvh) {
        const size_t kvh_off = static_cast<size_t>(kvh) * static_cast<size_t>(hd);
        for (int idx = 0; idx < n_active; ++idx) {
            const int32_t p = k_start + idx;
            const size_t rel = static_cast<size_t>(p - base_pos);
            const __nv_bfloat16* v_ptr = v_seq + (rel * kv_row_stride) + kvh_off;

            if (cfg.k_eq_v) {
                for (int d = 0; d < hd; ++d) {
                    k_buf[static_cast<size_t>(d)] = static_cast<double>(bf16_to_f32(v_ptr[d])) *
                                                    static_cast<double>(bf16_to_f32(k_norm_w[d]));
                }
                for (int j = 0; j < rotary_pairs; ++j) {
                    const double angle = static_cast<double>(p) * inv_freqs[static_cast<size_t>(j)];
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    const double x0 = k_buf[static_cast<size_t>(j)];
                    const double x1 = k_buf[static_cast<size_t>(j + half)];
                    k_buf[static_cast<size_t>(j)] = (x0 * c) - (x1 * s);
                    k_buf[static_cast<size_t>(j + half)] = (x1 * c) + (x0 * s);
                }
            } else {
                const __nv_bfloat16* k_ptr = k_seq + (rel * kv_row_stride) + kvh_off;
                for (int d = 0; d < hd; ++d) {
                    k_buf[static_cast<size_t>(d)] = static_cast<double>(bf16_to_f32(k_ptr[d]));
                }
            }

            for (int g = 0; g < group_size; ++g) {
                const int h = (kvh * group_size) + g;
                const __nv_bfloat16* q_ptr = q_row + (static_cast<size_t>(h) * hd);
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot +=
                        static_cast<double>(bf16_to_f32(q_ptr[d])) * k_buf[static_cast<size_t>(d)];
                }
                scores[(static_cast<size_t>(g) * static_cast<size_t>(n_active)) +
                       static_cast<size_t>(idx)] = static_cast<double>(cfg.attn_scale) * dot;
            }
        }

        for (int g = 0; g < group_size; ++g) {
            const int h = (kvh * group_size) + g;
            const double* s_row = scores.data() + (static_cast<size_t>(g) * n_active);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int idx = 0; idx < n_active; ++idx) {
                max_s = std::max(max_s, s_row[idx]);
            }
            double sum_w = 0.0;
            std::vector<double> weights(static_cast<size_t>(n_active));
            for (int idx = 0; idx < n_active; ++idx) {
                const double w = std::exp(s_row[idx] - max_s);
                weights[static_cast<size_t>(idx)] = w;
                sum_w += w;
            }
            double* out_h = out.data() + (static_cast<size_t>(h) * hd);
            const double inv_z = 1.0 / sum_w;
            for (int idx = 0; idx < n_active; ++idx) {
                const int32_t p = k_start + idx;
                const size_t rel = static_cast<size_t>(p - base_pos);
                const __nv_bfloat16* v_ptr = v_seq + (rel * kv_row_stride) + kvh_off;
                const double w = weights[static_cast<size_t>(idx)] * inv_z;
                for (int d = 0; d < hd; ++d) {
                    out_h[d] += w * static_cast<double>(bf16_to_f32(v_ptr[d]));
                }
            }
        }
    }
    return out;
}

struct NeedleToken {
    int32_t pos = 0;
    std::vector<__nv_bfloat16> v; // [n_kv, head_dim]
};

// Exact independent FP64 oracle for long-context k_eq_v HD=512 attention whose V cache is
// periodic with period kPeriodicPeriod plus arbitrary non-periodic needle overrides.
[[nodiscard]] std::vector<double> cpu_attn_decode_periodic_keqv_fp64(
    const AttnLayerConfig& cfg, const __nv_bfloat16* q_rows, int num_rows,
    const int32_t* q_positions, const std::vector<__nv_bfloat16>& v_pat,
    const std::vector<NeedleToken>& needles, const std::vector<__nv_bfloat16>& k_norm_w,
    const RopeTableFp64& rope_f64) {
    const int hd = cfg.head_dim;
    const int half = hd / 2;
    const int rp = rope_f64.rotary_pairs;
    const int group_size = cfg.n_head / cfg.n_kv;
    const size_t kv_row_stride = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(hd);
    const size_t q_row_stride = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(hd);

    int32_t max_pos = -1;
    for (int r = 0; r < num_rows; ++r) {
        max_pos = std::max(max_pos, q_positions[r]);
    }

    std::vector<double> out(static_cast<size_t>(num_rows) * q_row_stride, 0.0);
    if (max_pos < 0) {
        return out;
    }

    std::vector<double> w_f64(static_cast<size_t>(hd));
    for (int d = 0; d < hd; ++d) {
        w_f64[static_cast<size_t>(d)] = static_cast<double>(bf16_to_f32(k_norm_w[d]));
    }

    std::unordered_map<int32_t, size_t> needle_map;
    needle_map.reserve(needles.size());
    for (size_t i = 0U; i < needles.size(); ++i) {
        needle_map.emplace(needles[i].pos, i);
    }

    std::vector<double> cos_p(static_cast<size_t>(rp));
    std::vector<double> sin_p(static_cast<size_t>(rp));

    for (int kvh = 0; kvh < cfg.n_kv; ++kvh) {
        const size_t kvh_off = static_cast<size_t>(kvh) * static_cast<size_t>(hd);
        const int total_rg = num_rows * group_size;

        std::vector<double> v_pat_f64(static_cast<size_t>(kPeriodicPeriod) * hd);
        for (int m = 0; m < kPeriodicPeriod; ++m) {
            const __nv_bfloat16* vp =
                v_pat.data() + (static_cast<size_t>(m) * kv_row_stride) + kvh_off;
            for (int d = 0; d < hd; ++d) {
                v_pat_f64[(static_cast<size_t>(m) * hd) + d] =
                    static_cast<double>(bf16_to_f32(vp[d]));
            }
        }

        std::vector<double> needle_v_f64(needles.size() * hd);
        for (size_t ni = 0U; ni < needles.size(); ++ni) {
            const __nv_bfloat16* vp = needles[ni].v.data() + kvh_off;
            for (int d = 0; d < hd; ++d) {
                needle_v_f64[(ni * hd) + d] = static_cast<double>(bf16_to_f32(vp[d]));
            }
        }

        // Precompute per-(row, g, m) unrotated dot products and RoPE cos/sin coefficients.
        std::vector<double> unrot_dot(static_cast<size_t>(total_rg) * kPeriodicPeriod, 0.0);
        std::vector<double> rot_a(static_cast<size_t>(total_rg) * kPeriodicPeriod * rp, 0.0);
        std::vector<double> rot_b(static_cast<size_t>(total_rg) * kPeriodicPeriod * rp, 0.0);
        std::vector<double> needle_unrot(static_cast<size_t>(total_rg) * needles.size(), 0.0);
        std::vector<double> needle_rot_a(static_cast<size_t>(total_rg) * needles.size() * rp, 0.0);
        std::vector<double> needle_rot_b(static_cast<size_t>(total_rg) * needles.size() * rp, 0.0);

        for (int r = 0; r < num_rows; ++r) {
            for (int g = 0; g < group_size; ++g) {
                const int rg = (r * group_size) + g;
                const int h = (kvh * group_size) + g;
                const __nv_bfloat16* q_ptr = q_rows + (static_cast<size_t>(r) * q_row_stride) +
                                             (static_cast<size_t>(h) * hd);

                std::vector<double> q_f64(static_cast<size_t>(hd));
                for (int d = 0; d < hd; ++d) {
                    q_f64[static_cast<size_t>(d)] = static_cast<double>(bf16_to_f32(q_ptr[d]));
                }

                for (int m = 0; m < kPeriodicPeriod; ++m) {
                    const double* vp = v_pat_f64.data() + (static_cast<size_t>(m) * hd);
                    double u = 0.0;
                    for (int d = rp; d < half; ++d) {
                        u += q_f64[d] * vp[d] * w_f64[d];
                        u += q_f64[d + half] * vp[d + half] * w_f64[d + half];
                    }
                    unrot_dot[(static_cast<size_t>(rg) * kPeriodicPeriod) + m] = u;

                    double* ra =
                        rot_a.data() + (((static_cast<size_t>(rg) * kPeriodicPeriod) + m) * rp);
                    double* rb =
                        rot_b.data() + (((static_cast<size_t>(rg) * kPeriodicPeriod) + m) * rp);
                    for (int j = 0; j < rp; ++j) {
                        const double x0 = vp[j] * w_f64[j];
                        const double x1 = vp[j + half] * w_f64[j + half];
                        ra[j] = (q_f64[j] * x0) + (q_f64[j + half] * x1);
                        rb[j] = (q_f64[j + half] * x0) - (q_f64[j] * x1);
                    }
                }

                for (size_t ni = 0U; ni < needles.size(); ++ni) {
                    const double* vp = needle_v_f64.data() + (ni * hd);
                    double u = 0.0;
                    for (int d = rp; d < half; ++d) {
                        u += q_f64[d] * vp[d] * w_f64[d];
                        u += q_f64[d + half] * vp[d + half] * w_f64[d + half];
                    }
                    needle_unrot[(static_cast<size_t>(rg) * needles.size()) + ni] = u;

                    double* ra = needle_rot_a.data() +
                                 (((static_cast<size_t>(rg) * needles.size()) + ni) * rp);
                    double* rb = needle_rot_b.data() +
                                 (((static_cast<size_t>(rg) * needles.size()) + ni) * rp);
                    for (int j = 0; j < rp; ++j) {
                        const double x0 = vp[j] * w_f64[j];
                        const double x1 = vp[j + half] * w_f64[j + half];
                        ra[j] = (q_f64[j] * x0) + (q_f64[j + half] * x1);
                        rb[j] = (q_f64[j + half] * x0) - (q_f64[j] * x1);
                    }
                }
            }
        }

        std::vector<double> max_s(static_cast<size_t>(total_rg),
                                  -std::numeric_limits<double>::infinity());
        std::vector<double> sum_exp(static_cast<size_t>(total_rg), 0.0);
        std::vector<double> w_by_mod(static_cast<size_t>(total_rg) * kPeriodicPeriod, 0.0);
        std::vector<double> w_needle(static_cast<size_t>(total_rg) * needles.size(), 0.0);

        const auto scale = static_cast<double>(cfg.attn_scale);
        for (int32_t p = 0; p <= max_pos; ++p) {
            rope_f64.cos_sin_row(p, cos_p.data(), sin_p.data());
            const auto it = needle_map.find(p);
            const bool is_needle = (it != needle_map.end());
            const size_t ni = is_needle ? it->second : 0U;
            const int m = p & (kPeriodicPeriod - 1);

            for (int r = 0; r < num_rows; ++r) {
                if (p > q_positions[r]) {
                    continue;
                }
                for (int g = 0; g < group_size; ++g) {
                    const int rg = (r * group_size) + g;
                    double dot = 0.0;
                    if (is_needle) {
                        dot = needle_unrot[(static_cast<size_t>(rg) * needles.size()) + ni];
                        const double* ra = needle_rot_a.data() +
                                           (((static_cast<size_t>(rg) * needles.size()) + ni) * rp);
                        const double* rb = needle_rot_b.data() +
                                           (((static_cast<size_t>(rg) * needles.size()) + ni) * rp);
                        for (int j = 0; j < rp; ++j) {
                            dot += (ra[j] * cos_p[j]) + (rb[j] * sin_p[j]);
                        }
                    } else {
                        dot = unrot_dot[(static_cast<size_t>(rg) * kPeriodicPeriod) + m];
                        const double* ra =
                            rot_a.data() + (((static_cast<size_t>(rg) * kPeriodicPeriod) + m) * rp);
                        const double* rb =
                            rot_b.data() + (((static_cast<size_t>(rg) * kPeriodicPeriod) + m) * rp);
                        for (int j = 0; j < rp; ++j) {
                            dot += (ra[j] * cos_p[j]) + (rb[j] * sin_p[j]);
                        }
                    }

                    const double score = scale * dot;
                    double* mod_row = w_by_mod.data() + (static_cast<size_t>(rg) * kPeriodicPeriod);
                    double* ndl_row = w_needle.data() + (static_cast<size_t>(rg) * needles.size());
                    if (score > max_s[rg]) {
                        const double alpha = std::exp(max_s[rg] - score);
                        sum_exp[rg] = (sum_exp[rg] * alpha) + 1.0;
                        for (int m2 = 0; m2 < kPeriodicPeriod; ++m2) {
                            mod_row[m2] *= alpha;
                        }
                        for (size_t nj = 0U; nj < needles.size(); ++nj) {
                            ndl_row[nj] *= alpha;
                        }
                        max_s[rg] = score;
                        if (is_needle) {
                            ndl_row[ni] += 1.0;
                        } else {
                            mod_row[m] += 1.0;
                        }
                    } else {
                        const double w = std::exp(score - max_s[rg]);
                        sum_exp[rg] += w;
                        if (is_needle) {
                            ndl_row[ni] += w;
                        } else {
                            mod_row[m] += w;
                        }
                    }
                }
            }
        }

        for (int r = 0; r < num_rows; ++r) {
            for (int g = 0; g < group_size; ++g) {
                const int rg = (r * group_size) + g;
                const int h = (kvh * group_size) + g;
                const double inv_z = 1.0 / sum_exp[rg];
                const double* mod_row =
                    w_by_mod.data() + (static_cast<size_t>(rg) * kPeriodicPeriod);
                const double* ndl_row =
                    w_needle.data() + (static_cast<size_t>(rg) * needles.size());
                double* out_h = out.data() + (static_cast<size_t>(r) * q_row_stride) +
                                (static_cast<size_t>(h) * hd);

                for (int m = 0; m < kPeriodicPeriod; ++m) {
                    const double w = mod_row[m] * inv_z;
                    const double* vp = v_pat_f64.data() + (static_cast<size_t>(m) * hd);
                    for (int d = 0; d < hd; ++d) {
                        out_h[d] += w * vp[d];
                    }
                }
                for (size_t ni = 0U; ni < needles.size(); ++ni) {
                    const double w = ndl_row[ni] * inv_z;
                    const double* vp = needle_v_f64.data() + (ni * hd);
                    for (int d = 0; d < hd; ++d) {
                        out_h[d] += w * vp[d];
                    }
                }
            }
        }
    }

    return out;
}

void expect_attn_matches_fp64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref,
                              double max_abs_tol = 1.0e-2, double min_cosine = 0.9999) {
    ASSERT_EQ(got.size(), ref.size());
    const std::vector<std::byte> sentinel(got.size() * sizeof(__nv_bfloat16),
                                          static_cast<std::byte>(kSentinelByte));
    EXPECT_NE(std::memcmp(got.data(), sentinel.data(), sentinel.size()), 0);

    double max_abs = 0.0;
    double dot = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    for (size_t i = 0U; i < got.size(); ++i) {
        const float g_f32 = bf16_to_f32(got[i]);
        ASSERT_TRUE(std::isfinite(g_f32)) << "non-finite output at index " << i;
        const auto g = static_cast<double>(g_f32);
        const double r = ref[i];
        max_abs = std::max(max_abs, std::fabs(g - r));
        dot += g * r;
        norm_g += g * g;
        norm_r += r * r;
    }

    EXPECT_LT(max_abs, max_abs_tol);
    if (norm_r > 1.0e-12) {
        ASSERT_GT(norm_g, 0.0);
        const double cosine = dot / std::sqrt(norm_g * norm_r);
        EXPECT_GT(cosine, min_cosine);
    }
}

[[nodiscard]] std::vector<bool> extract_graph_kernel_programmatic_edges(cudaGraph_t graph) {
    size_t num_nodes = 0U;
    EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (num_nodes > 0U) {
        EXPECT_EQ(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), cudaSuccess);
    }

    size_t num_edges = 0U;
    EXPECT_EQ(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &num_edges), cudaSuccess);
    std::vector<cudaGraphNode_t> from(num_edges);
    std::vector<cudaGraphNode_t> to(num_edges);
    std::vector<cudaGraphEdgeData> edge_data(num_edges);
    if (num_edges > 0U) {
        EXPECT_EQ(cudaGraphGetEdges(graph, from.data(), to.data(), edge_data.data(), &num_edges),
                  cudaSuccess);
    }

    std::unordered_map<cudaGraphNode_t, size_t> index_of;
    index_of.reserve(num_nodes);
    for (size_t i = 0U; i < num_nodes; ++i) {
        index_of.emplace(nodes[i], i);
    }

    std::vector<std::vector<size_t>> adj(num_nodes);
    std::vector<size_t> indeg(num_nodes, 0U);
    std::vector<bool> has_programmatic_in_edge(num_nodes, false);
    for (size_t e = 0U; e < num_edges; ++e) {
        const size_t u = index_of.at(from[e]);
        const size_t v = index_of.at(to[e]);
        adj[u].push_back(v);
        ++indeg[v];
        if (edge_data[e].from_port == cudaGraphKernelNodePortProgrammatic &&
            edge_data[e].type == cudaGraphDependencyTypeProgrammatic) {
            has_programmatic_in_edge[v] = true;
        }
    }

    std::queue<size_t> q;
    for (size_t i = 0U; i < num_nodes; ++i) {
        if (indeg[i] == 0U) {
            q.push(i);
        }
    }

    std::vector<bool> pdl_flags;
    while (!q.empty()) {
        const size_t u = q.front();
        q.pop();

        cudaGraphNodeType node_type = cudaGraphNodeTypeEmpty;
        EXPECT_EQ(cudaGraphNodeGetType(nodes[u], &node_type), cudaSuccess);
        if (node_type == cudaGraphNodeTypeKernel) {
            pdl_flags.push_back(has_programmatic_in_edge[u]);
        }

        for (const size_t v : adj[u]) {
            if (--indeg[v] == 0U) {
                q.push(v);
            }
        }
    }
    return pdl_flags;
}

void run_graph_replay_growing_seq_test(const AttnLayerConfig& cfg, int rotary_pairs,
                                       double rope_theta, uint32_t seed) {
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    KvBlockGeometry geom{};
    ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(geom.block_ids_per_logical_block, 1);

    const int sm = device_sm_count();
    constexpr int kMaxKvLen = 2048;
    constexpr int kPrefixLen = 480;
    constexpr int kEndPos = 540;
    constexpr int kTotalTokens = kEndPos + 1;

    ASSERT_EQ(choose_attn_split_kv(kPrefixLen + 1, cfg.n_kv, sm), 1);
    ASSERT_GT(choose_attn_split_kv(kEndPos + 1, cfg.n_kv, sm), 1);

    const int max_active = compute_active_kv_len(kMaxKvLen, cfg.window_size);
    const AttnSplitKvPlan plan =
        plan_attn_decode_scratch(1, cfg.n_head, cfg.head_dim, max_active, cfg.n_kv, sm);
    ASSERT_GT(plan.num_splits, 1);
    ASSERT_GT(plan.total_scratch_bytes, 0U);

    const int max_logical_blocks = (cfg.ring_capacity_tokens > 0)
                                       ? (cfg.ring_capacity_tokens / geom.block_tokens)
                                       : ((kMaxKvLen + geom.block_tokens - 1) / geom.block_tokens);

    VmmEnv vmm;
    ASSERT_NO_FATAL_FAILURE(vmm.init(32ULL));

    auto kv_out = KvArena::create(
        *vmm.reservoir, *vmm.quiescer,
        KvArenaConfig{.va_capacity_bytes = 16ULL * kMiB, .sub_block_bytes = cfg.sub_block_bytes});
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv_arena = std::move(*kv_out.value);

    auto scratch_out = ScratchArena::create(
        *vmm.reservoir, *vmm.quiescer,
        ScratchArenaConfig{.slab_bytes = 8ULL * kMiB, .encoder_region_bytes = kVmmPageBytes});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch_arena = std::move(*scratch_out.value);
    const cudaStream_t s_handle = vmm.stream.get();

    const int heads_per_row = cfg.n_head + ((cfg.k_eq_v ? 1 : 2) * cfg.n_kv);
    const size_t qkv_row_elems =
        static_cast<size_t>(heads_per_row) * static_cast<size_t>(cfg.head_dim);
    const size_t qo_elems = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);

    auto s_pos = scratch_arena.alloc(sizeof(int32_t), kAttnScratchAlignBytes);
    auto s_kv_len = scratch_arena.alloc(sizeof(int32_t), kAttnScratchAlignBytes);
    auto s_row_to_seq = scratch_arena.alloc(sizeof(int32_t), kAttnScratchAlignBytes);
    auto s_bt = scratch_arena.alloc(static_cast<size_t>(max_logical_blocks) * sizeof(uint32_t),
                                    kAttnScratchAlignBytes);
    auto s_qkv = scratch_arena.alloc(qkv_row_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
    auto s_q = scratch_arena.alloc(qo_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
    auto s_out = scratch_arena.alloc(qo_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
    auto s_split = scratch_arena.alloc(plan.total_scratch_bytes, kAttnScratchAlignBytes);
    ASSERT_TRUE(s_pos.ok() && s_kv_len.ok() && s_row_to_seq.ok() && s_bt.ok() && s_qkv.ok() &&
                s_q.ok() && s_out.ok() && s_split.ok());

    auto* d_pos = device_ptr_cast<int32_t>(s_pos.value->va);
    auto* d_kv_len = device_ptr_cast<int32_t>(s_kv_len.value->va);
    auto* d_row_to_seq = device_ptr_cast<int32_t>(s_row_to_seq.value->va);
    auto* d_bt = device_ptr_cast<uint32_t>(s_bt.value->va);
    auto* d_qkv = device_ptr_cast<__nv_bfloat16>(s_qkv.value->va);
    auto* d_q = device_ptr_cast<__nv_bfloat16>(s_q.value->va);
    auto* d_out = device_ptr_cast<__nv_bfloat16>(s_out.value->va);
    auto* d_split = device_ptr_cast<void>(s_split.value->va);

    uint32_t rng = seed;
    const float w_base = cfg.k_eq_v ? 0.18F : 0.22F;
    const std::vector<__nv_bfloat16> h_q_norm_w =
        make_norm_weights(cfg.head_dim, w_base, 0.08F, rng);
    const std::vector<__nv_bfloat16> h_k_norm_w =
        make_norm_weights(cfg.head_dim, w_base, 0.08F, rng);
    const DevBuf<__nv_bfloat16> d_q_norm_w(h_q_norm_w);
    const DevBuf<__nv_bfloat16> d_k_norm_w(h_k_norm_w);
    const DeviceRopeTable rope(cfg.head_dim, rotary_pairs, rope_theta, kMaxKvLen);

    const std::vector<__nv_bfloat16> h_all_qkv =
        make_rand_bf16(static_cast<size_t>(kTotalTokens) * qkv_row_elems, 0.85F, rng);

    std::vector<uint32_t> h_bt(static_cast<size_t>(max_logical_blocks), kv_arena.guard_block_id());
    const auto ensure_block_for_pos = [&](int32_t pos) {
        const int32_t ring_pos =
            (cfg.ring_capacity_tokens > 0) ? (pos % cfg.ring_capacity_tokens) : pos;
        const int32_t blk = ring_pos / geom.block_tokens;
        ASSERT_LT(blk, max_logical_blocks);
        if (h_bt[static_cast<size_t>(blk)] == kv_arena.guard_block_id()) {
            auto blk_out = kv_arena.acquire_block();
            ASSERT_TRUE(blk_out.ok()) << blk_out.error;
            h_bt[static_cast<size_t>(blk)] = *blk_out.value;
            ASSERT_EQ(kv_arena.upload_block_table_async(s_bt.value->va,
                                                        static_cast<size_t>(max_logical_blocks),
                                                        h_bt, vmm.stream.handle()),
                      WARP_OK);
        }
    };

    for (int32_t p = 0; p < kPrefixLen; ++p) {
        ASSERT_NO_FATAL_FAILURE(ensure_block_for_pos(p));
    }
    const int32_t zero_seq = 0;
    ASSERT_EQ(
        cudaMemcpyAsync(d_row_to_seq, &zero_seq, sizeof(int32_t), cudaMemcpyHostToDevice, s_handle),
        cudaSuccess);

    const AttnKvTableDeviceView kv_table{
        .kv_base_va = device_ptr_cast<void>(kv_arena.base_va()),
        .d_block_tables = d_bt,
        .max_logical_blocks_per_seq = max_logical_blocks,
        .guard_block_id = kv_arena.guard_block_id(),
    };

    // Pre-populate KV cache with initial prefix [0..kPrefixLen - 1].
    {
        const DevBuf<__nv_bfloat16> d_prefix_qkv(std::vector<__nv_bfloat16>(
            h_all_qkv.begin(),
            h_all_qkv.begin() + static_cast<std::ptrdiff_t>(kPrefixLen * qkv_row_elems)));
        DevBuf<__nv_bfloat16> d_prefix_q(static_cast<size_t>(kPrefixLen) * qo_elems);
        d_prefix_q.fill_sentinel(kSentinelByte, s_handle);
        std::vector<int32_t> h_prefix_pos(static_cast<size_t>(kPrefixLen));
        for (int32_t p = 0; p < kPrefixLen; ++p) {
            h_prefix_pos[static_cast<size_t>(p)] = p;
        }
        const DevBuf<int32_t> d_prefix_pos(h_prefix_pos);
        const AttnPrepAppendParams prefix_params{
            .qkv_src = d_prefix_qkv.ptr,
            .qkv_row_stride = 0LL,
            .q_out = d_prefix_q.ptr,
            .q_norm_w = d_q_norm_w.ptr,
            .k_norm_w = cfg.k_eq_v ? nullptr : d_k_norm_w.ptr,
            .eps = kEps,
            .rope_tab = rope.view,
            .total_rows = kPrefixLen,
            .d_row_to_seq = nullptr,
            .d_positions = d_prefix_pos.ptr,
            .kv_table = kv_table,
            .cfg = cfg,
        };
        ASSERT_EQ(attn_prep_and_kv_append_bf16(prefix_params, s_handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
    }

    const size_t mapped_pages_before_replay = kv_arena.mapped_pages();

    const AttnPrepAppendParams step_prep{
        .qkv_src = d_qkv,
        .qkv_row_stride = 0LL,
        .q_out = d_q,
        .q_norm_w = d_q_norm_w.ptr,
        .k_norm_w = cfg.k_eq_v ? nullptr : d_k_norm_w.ptr,
        .eps = kEps,
        .rope_tab = rope.view,
        .total_rows = 1,
        .d_row_to_seq = d_row_to_seq,
        .d_positions = d_pos,
        .kv_table = kv_table,
        .cfg = cfg,
    };
    const AttnDecodeParams step_decode{
        .q = d_q,
        .out = d_out,
        .total_rows = 1,
        .d_row_to_seq = d_row_to_seq,
        .d_positions = d_pos,
        .d_kv_lens = d_kv_len,
        .max_kv_len = kMaxKvLen,
        .k_norm_w = cfg.k_eq_v ? d_k_norm_w.ptr : nullptr,
        .rope_tab = cfg.k_eq_v ? rope.view : warp::kernels::RopeTab{},
        .kv_table = kv_table,
        .cfg = cfg,
        .sm_count = sm,
        .min_kv_per_split = kAttnMinKvPerSplit,
        .scratch = d_split,
        .scratch_bytes = plan.total_scratch_bytes,
    };

    const auto run_step = [&](cudaStream_t s) {
        const PdlScope pdl;
        ASSERT_EQ(attn_prep_and_kv_append_bf16(step_prep, s), WARP_OK);
        ASSERT_EQ(attn_decode_paged_bf16(step_decode, s), WARP_OK);
    };

    // Capture ONE CUDA Graph containing PdlScope(attn_prep_and_kv_append + attn_decode_paged).
    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(s_handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(run_step(s_handle));
    ASSERT_EQ(cudaStreamEndCapture(s_handle, &graph.handle), cudaSuccess);
    ASSERT_NE(graph.handle, nullptr);

    const std::vector<bool> pdl_flags = extract_graph_kernel_programmatic_edges(graph.handle);
    ASSERT_EQ(pdl_flags.size(), 3U);
    EXPECT_FALSE(pdl_flags[0]); // attn_prep_and_kv_append: first in PdlScope -> plain
    EXPECT_TRUE(pdl_flags[1]);  // split-KV decode kernel -> PDL
    EXPECT_TRUE(pdl_flags[2]);  // split-KV combine kernel -> PDL

    ScopedCudaGraphExec graph_exec;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
    ASSERT_NE(graph_exec.handle, nullptr);

    constexpr std::array<int32_t, 9U> kCheckpoints = {480, 487, 488, 510, 511, 512, 527, 528, 540};
    std::vector<__nv_bfloat16> final_graph_out(qo_elems);

    std::vector<int32_t> h_step_pos(static_cast<size_t>(kTotalTokens));
    std::vector<int32_t> h_step_kvl(static_cast<size_t>(kTotalTokens));
    for (int32_t p = 0; p < kTotalTokens; ++p) {
        h_step_pos[static_cast<size_t>(p)] = p;
        h_step_kvl[static_cast<size_t>(p)] = p + 1;
    }

    for (int32_t pos = kPrefixLen; pos <= kEndPos; ++pos) {
        ASSERT_NO_FATAL_FAILURE(ensure_block_for_pos(pos));

        const int32_t kv_len = pos + 1;
        ASSERT_EQ(cudaMemcpyAsync(
                      d_qkv, h_all_qkv.data() + (static_cast<size_t>(pos) * qkv_row_elems),
                      qkv_row_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s_handle),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_pos, &h_step_pos[static_cast<size_t>(pos)], sizeof(int32_t),
                                  cudaMemcpyHostToDevice, s_handle),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_kv_len, &h_step_kvl[static_cast<size_t>(pos)], sizeof(int32_t),
                                  cudaMemcpyHostToDevice, s_handle),
                  cudaSuccess);

        const bool is_checkpoint =
            std::find(kCheckpoints.begin(), kCheckpoints.end(), pos) != kCheckpoints.end();
        if (!is_checkpoint) {
            ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, s_handle), cudaSuccess);
            continue;
        }

        SCOPED_TRACE(::testing::Message()
                     << "hd=" << cfg.head_dim << " pos=" << pos
                     << " row_splits=" << choose_attn_split_kv(kv_len, cfg.n_kv, sm));

        ASSERT_EQ(cudaMemsetAsync(d_q, kSentinelByte, s_q.value->size_bytes, s_handle),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_out, kSentinelByte, s_out.value->size_bytes, s_handle),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_split, kSentinelByte, s_split.value->size_bytes, s_handle),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, s_handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

        std::vector<__nv_bfloat16> got_graph(qo_elems);
        ASSERT_EQ(cudaMemcpy(got_graph.data(), d_out, qo_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        // Eager execution with distinct sentinel 0x5A must match graph replay bit-for-bit.
        ASSERT_EQ(cudaMemsetAsync(d_q, 0x5A, s_q.value->size_bytes, s_handle), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_out, 0x5A, s_out.value->size_bytes, s_handle), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_split, 0x5A, s_split.value->size_bytes, s_handle), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run_step(s_handle));
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

        std::vector<__nv_bfloat16> got_eager(qo_elems);
        ASSERT_EQ(cudaMemcpy(got_eager.data(), d_out, qo_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        EXPECT_EQ(std::memcmp(got_graph.data(), got_eager.data(), qo_elems * sizeof(__nv_bfloat16)),
                  0);
        if (pos == kEndPos) {
            final_graph_out = std::move(got_graph);
        }
    }

    if (!cfg.k_eq_v) {
        // SWA 64 KiB (256 tok / 2 MiB page) crosses page 1 -> page 2 at pos=512 mid-replay.
        EXPECT_GT(kv_arena.mapped_pages(), mapped_pages_before_replay);
    }

    // Independent FP64 CPU verification of the final step (pos == kEndPos).
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    std::vector<__nv_bfloat16> h_q_final(qo_elems);
    std::vector<__nv_bfloat16> h_k_seq(
        cfg.k_eq_v ? 0U : (static_cast<size_t>(kTotalTokens) * kv_row_elems));
    std::vector<__nv_bfloat16> h_v_seq(static_cast<size_t>(kTotalTokens) * kv_row_elems);

    for (int h = 0; h < cfg.n_head; ++h) {
        cpu_rmsnorm_rope_head_fp64(
            h_all_qkv.data() + (static_cast<size_t>(kEndPos) * qkv_row_elems) +
                (static_cast<size_t>(h) * cfg.head_dim),
            h_q_norm_w.data(), cfg.head_dim, kEps, true, rotary_pairs, rope_theta, kEndPos,
            h_q_final.data() + (static_cast<size_t>(h) * cfg.head_dim));
    }
    for (int32_t p = 0; p < kTotalTokens; ++p) {
        const __nv_bfloat16* row_ptr = h_all_qkv.data() + (static_cast<size_t>(p) * qkv_row_elems);
        for (int kvh = 0; kvh < cfg.n_kv; ++kvh) {
            if (!cfg.k_eq_v) {
                cpu_rmsnorm_rope_head_fp64(
                    row_ptr + (static_cast<size_t>(cfg.n_head + kvh) * cfg.head_dim),
                    h_k_norm_w.data(), cfg.head_dim, kEps, true, rotary_pairs, rope_theta, p,
                    h_k_seq.data() + (static_cast<size_t>(p) * kv_row_elems) +
                        (static_cast<size_t>(kvh) * cfg.head_dim));
            }
            const int v_slot = cfg.n_head + (cfg.k_eq_v ? 0 : cfg.n_kv) + kvh;
            cpu_rmsnorm_rope_head_fp64(row_ptr + (static_cast<size_t>(v_slot) * cfg.head_dim),
                                       nullptr, cfg.head_dim, kEps, false, 0, rope_theta, p,
                                       h_v_seq.data() + (static_cast<size_t>(p) * kv_row_elems) +
                                           (static_cast<size_t>(kvh) * cfg.head_dim));
        }
    }

    const std::vector<double> ref_final = cpu_attn_decode_row_fp64(
        cfg, h_q_final.data(), cfg.k_eq_v ? nullptr : h_k_seq.data(), h_v_seq.data(), 0,
        cfg.k_eq_v ? h_k_norm_w.data() : nullptr, rotary_pairs, rope_theta, kEndPos, kTotalTokens);
    ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(final_graph_out, ref_final));
}

void run_invariance_and_q_only_test(const AttnLayerConfig& cfg, int rotary_pairs, double rope_theta,
                                    uint32_t seed) {
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    KvBlockGeometry geom{};
    ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(geom.block_ids_per_logical_block, 1);

    const int sm = device_sm_count();
    constexpr std::array<int, 4U> kSeqLens = {17, 150, 600, 1500};
    constexpr int kMaxSeqLen = 1500;
    constexpr int kNumSeqs = 4;

    ASSERT_EQ(choose_attn_split_kv(kSeqLens[0], cfg.n_kv, sm), 1);
    ASSERT_EQ(choose_attn_split_kv(kSeqLens[1], cfg.n_kv, sm), 1);
    ASSERT_GT(choose_attn_split_kv(kSeqLens[2], cfg.n_kv, sm), 1);
    ASSERT_GT(
        choose_attn_split_kv(compute_active_kv_len(kSeqLens[3], cfg.window_size), cfg.n_kv, sm), 1);

    const int max_logical_blocks = (cfg.ring_capacity_tokens > 0)
                                       ? (cfg.ring_capacity_tokens / geom.block_tokens)
                                       : ((kMaxSeqLen + geom.block_tokens - 1) / geom.block_tokens);

    VmmEnv vmm;
    ASSERT_NO_FATAL_FAILURE(vmm.init(64ULL));
    const cudaStream_t s_handle = vmm.stream.get();

    auto kv_out = KvArena::create(
        *vmm.reservoir, *vmm.quiescer,
        KvArenaConfig{.va_capacity_bytes = 64ULL * kMiB, .sub_block_bytes = cfg.sub_block_bytes});
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv_arena = std::move(*kv_out.value);

    std::vector<uint32_t> h_bt(static_cast<size_t>(kNumSeqs * max_logical_blocks),
                               kv_arena.guard_block_id());
    for (int s = 0; s < kNumSeqs; ++s) {
        const int blocks_needed =
            (kSeqLens[static_cast<size_t>(s)] + geom.block_tokens - 1) / geom.block_tokens;
        for (int b = 0; b < blocks_needed; ++b) {
            auto blk_out = kv_arena.acquire_block();
            ASSERT_TRUE(blk_out.ok()) << blk_out.error;
            h_bt[(static_cast<size_t>(s) * max_logical_blocks) + b] = *blk_out.value;
        }
    }
    const DevBuf<uint32_t> d_bt(h_bt);

    const AttnKvTableDeviceView kv_table{
        .kv_base_va = device_ptr_cast<void>(kv_arena.base_va()),
        .d_block_tables = d_bt.ptr,
        .max_logical_blocks_per_seq = max_logical_blocks,
        .guard_block_id = kv_arena.guard_block_id(),
    };

    uint32_t rng = seed;
    const float qkv_scale = cfg.k_eq_v ? 0.24F : 0.32F;
    const std::vector<__nv_bfloat16> h_k_norm_w =
        cfg.k_eq_v ? make_norm_weights(cfg.head_dim, 0.80F, 0.40F, rng)
                   : std::vector<__nv_bfloat16>{};
    const DevBuf<__nv_bfloat16> d_k_norm_w(h_k_norm_w);
    const DeviceRopeTable rope(cfg.head_dim, cfg.k_eq_v ? rotary_pairs : 0, rope_theta,
                               kMaxSeqLen + 64);

    // Populate KV cache for all 4 sequences; retain seq 1 host K/V for q_only FP64 oracle.
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    std::vector<__nv_bfloat16> h_seq1_k;
    std::vector<__nv_bfloat16> h_seq1_v;
    for (int s = 0; s < kNumSeqs; ++s) {
        const int len = kSeqLens[static_cast<size_t>(s)];
        std::vector<__nv_bfloat16> h_k =
            cfg.k_eq_v ? std::vector<__nv_bfloat16>{}
                       : make_rand_bf16(static_cast<size_t>(len) * kv_row_elems, qkv_scale, rng);
        std::vector<__nv_bfloat16> h_v =
            make_rand_bf16(static_cast<size_t>(len) * kv_row_elems, qkv_scale, rng);
        std::vector<int32_t> h_pos(static_cast<size_t>(len));
        std::vector<int32_t> h_seq(static_cast<size_t>(len), s);
        for (int i = 0; i < len; ++i) {
            h_pos[static_cast<size_t>(i)] = i;
        }
        const DevBuf<__nv_bfloat16> d_k(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);
        const DevBuf<int32_t> d_pos(h_pos);
        const DevBuf<int32_t> d_seq(h_seq);
        const AttnAppendParams app{
            .k_src = cfg.k_eq_v ? nullptr : d_k.ptr,
            .v_src = d_v.ptr,
            .k_row_stride = 0LL,
            .v_row_stride = 0LL,
            .total_rows = len,
            .d_row_to_seq = d_seq.ptr,
            .d_positions = d_pos.ptr,
            .kv_table = kv_table,
            .cfg = cfg,
        };
        ASSERT_EQ(kv_cache_append_bf16(app, s_handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
        if (s == 1) {
            h_seq1_k = std::move(h_k);
            h_seq1_v = std::move(h_v);
        }
    }

    const size_t q_row_elems = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
    const size_t q_row_bytes = q_row_elems * sizeof(__nv_bfloat16);
    const size_t max_scratch =
        attn_decode_scratch_bytes(8, cfg.n_head, cfg.head_dim,
                                  compute_active_kv_len(kMaxSeqLen, cfg.window_size), cfg.n_kv, sm);
    DevBuf<std::byte> d_scratch(std::max<size_t>(max_scratch, 256U));

    const auto run_decode =
        [&](const std::vector<__nv_bfloat16>& h_q, const std::vector<int32_t>& h_seq_ids,
            const std::vector<int32_t>& h_positions, const std::vector<int32_t>* h_kv_lens,
            int max_kv_len, int sentinel) -> std::vector<__nv_bfloat16> {
        const int rows = static_cast<int>(h_positions.size());
        const DevBuf<__nv_bfloat16> d_q(h_q);
        const DevBuf<int32_t> d_seq(h_seq_ids);
        const DevBuf<int32_t> d_pos(h_positions);
        const DevBuf<int32_t> d_kv_lens(h_kv_lens != nullptr ? *h_kv_lens : std::vector<int32_t>{});
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(rows) * q_row_elems);
        d_out.fill_sentinel(sentinel, s_handle);
        d_scratch.fill_sentinel(sentinel, s_handle);

        const size_t req_scratch = attn_decode_scratch_bytes(
            rows, cfg.n_head, cfg.head_dim, compute_active_kv_len(max_kv_len, cfg.window_size),
            cfg.n_kv, sm);
        EXPECT_LE(req_scratch, d_scratch.bytes());

        const AttnDecodeParams params{
            .q = d_q.ptr,
            .out = d_out.ptr,
            .total_rows = rows,
            .d_row_to_seq = d_seq.ptr,
            .d_positions = d_pos.ptr,
            .d_kv_lens = (h_kv_lens != nullptr) ? d_kv_lens.ptr : nullptr,
            .max_kv_len = max_kv_len,
            .k_norm_w = cfg.k_eq_v ? d_k_norm_w.ptr : nullptr,
            .rope_tab = cfg.k_eq_v ? rope.view : warp::kernels::RopeTab{},
            .kv_table = kv_table,
            .cfg = cfg,
            .sm_count = sm,
            .min_kv_per_split = kAttnMinKvPerSplit,
            .scratch = (req_scratch > 0U) ? d_scratch.ptr : nullptr,
            .scratch_bytes = req_scratch,
        };
        EXPECT_EQ(attn_decode_paged_bf16(params, s_handle), WARP_OK);
        EXPECT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
        return d_out.download();
    };

    // 1. Heterogeneous B = 4 ({17, 150, 600, 1500}) & B = 2 ({17, 1500}) vs B = 1 bit-exact.
    const std::vector<__nv_bfloat16> h_q_b4 = make_rand_bf16(4U * q_row_elems, qkv_scale, rng);
    const std::vector<int32_t> b4_seqs = {0, 1, 2, 3};
    const std::vector<int32_t> b4_pos = {kSeqLens[0] - 1, kSeqLens[1] - 1, kSeqLens[2] - 1,
                                         kSeqLens[3] - 1};
    const std::vector<__nv_bfloat16> out_b4 =
        run_decode(h_q_b4, b4_seqs, b4_pos, nullptr, kMaxSeqLen, 0xA5);

    std::vector<__nv_bfloat16> h_q_b2(2U * q_row_elems);
    std::copy_n(h_q_b4.data(), q_row_elems, h_q_b2.data());
    std::copy_n(h_q_b4.data() + (3U * q_row_elems), q_row_elems, h_q_b2.data() + q_row_elems);
    const std::vector<__nv_bfloat16> out_b2 =
        run_decode(h_q_b2, {0, 3}, {b4_pos[0], b4_pos[3]}, nullptr, kMaxSeqLen, 0x5A);
    EXPECT_EQ(std::memcmp(out_b2.data(), out_b4.data(), q_row_bytes), 0);
    EXPECT_EQ(
        std::memcmp(out_b2.data() + q_row_elems, out_b4.data() + (3U * q_row_elems), q_row_bytes),
        0);

    for (size_t r = 0U; r < 4U; ++r) {
        SCOPED_TRACE(::testing::Message()
                     << "B-invariance hd=" << cfg.head_dim << " n_kv=" << cfg.n_kv << " row=" << r
                     << " seq_len=" << kSeqLens[r]);
        const std::vector<__nv_bfloat16> h_q1(
            h_q_b4.begin() + static_cast<std::ptrdiff_t>(r * q_row_elems),
            h_q_b4.begin() + static_cast<std::ptrdiff_t>((r + 1U) * q_row_elems));
        const std::vector<__nv_bfloat16> out_b1_shared_max =
            run_decode(h_q1, {b4_seqs[r]}, {b4_pos[r]}, nullptr, kMaxSeqLen, 0x3C);
        const std::vector<__nv_bfloat16> out_b1_exact_max =
            run_decode(h_q1, {b4_seqs[r]}, {b4_pos[r]}, nullptr, kSeqLens[r], 0xC3);
        const __nv_bfloat16* b4_row = out_b4.data() + (r * q_row_elems);
        EXPECT_EQ(std::memcmp(out_b1_shared_max.data(), b4_row, q_row_bytes), 0);
        EXPECT_EQ(std::memcmp(out_b1_exact_max.data(), b4_row, q_row_bytes), 0);
    }

    // 2. Multi-token verify NT = 2, 4, 8 on seq 2 (pos 508..515, crossing row_splits 1 -> 2).
    constexpr int32_t kNtPos0 = 508;
    const std::vector<__nv_bfloat16> h_q_nt8 = make_rand_bf16(8U * q_row_elems, qkv_scale, rng);
    std::vector<int32_t> nt8_seqs(8U, 2);
    std::vector<int32_t> nt8_pos(8U);
    for (int t = 0; t < 8; ++t) {
        nt8_pos[static_cast<size_t>(t)] = kNtPos0 + t;
    }
    const std::vector<__nv_bfloat16> out_nt8 =
        run_decode(h_q_nt8, nt8_seqs, nt8_pos, nullptr, kSeqLens[2], 0xA5);

    const std::vector<__nv_bfloat16> h_q_nt4(
        h_q_nt8.begin(), h_q_nt8.begin() + static_cast<std::ptrdiff_t>(4U * q_row_elems));
    const std::vector<__nv_bfloat16> out_nt4 =
        run_decode(h_q_nt4, {2, 2, 2, 2}, {kNtPos0, kNtPos0 + 1, kNtPos0 + 2, kNtPos0 + 3}, nullptr,
                   kSeqLens[2], 0x5A);
    EXPECT_EQ(std::memcmp(out_nt4.data(), out_nt8.data(), 4U * q_row_bytes), 0);

    const std::vector<__nv_bfloat16> h_q_nt2(
        h_q_nt8.begin() + static_cast<std::ptrdiff_t>(2U * q_row_elems),
        h_q_nt8.begin() + static_cast<std::ptrdiff_t>(4U * q_row_elems));
    const std::vector<__nv_bfloat16> out_nt2 =
        run_decode(h_q_nt2, {2, 2}, {kNtPos0 + 2, kNtPos0 + 3}, nullptr, kSeqLens[2], 0x3C);
    EXPECT_EQ(std::memcmp(out_nt2.data(), out_nt8.data() + (2U * q_row_elems), 2U * q_row_bytes),
              0);

    for (int t = 0; t < 8; ++t) {
        SCOPED_TRACE(::testing::Message() << "NT-invariance hd=" << cfg.head_dim << " n_kv="
                                          << cfg.n_kv << " t=" << t << " pos=" << (kNtPos0 + t));
        const std::vector<__nv_bfloat16> h_q1(
            h_q_nt8.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(t) * q_row_elems),
            h_q_nt8.begin() +
                static_cast<std::ptrdiff_t>(static_cast<size_t>(t + 1) * q_row_elems));
        const std::vector<__nv_bfloat16> out_nt1_shared =
            run_decode(h_q1, {2}, {kNtPos0 + t}, nullptr, kSeqLens[2], 0x77);
        const std::vector<__nv_bfloat16> out_nt1_exact =
            run_decode(h_q1, {2}, {kNtPos0 + t}, nullptr, kNtPos0 + t + 1, 0x88);
        const __nv_bfloat16* nt8_row = out_nt8.data() + (static_cast<size_t>(t) * q_row_elems);
        EXPECT_EQ(std::memcmp(out_nt1_shared.data(), nt8_row, q_row_bytes), 0);
        EXPECT_EQ(std::memcmp(out_nt1_exact.data(), nt8_row, q_row_bytes), 0);
    }

    // 3. Decoupled q_only mode: kv_len = 40 < q_pos + 1 AND kv_len = 80 > q_pos + 1 (causal clamp).
    const std::vector<__nv_bfloat16> h_q_single = make_rand_bf16(q_row_elems, qkv_scale, rng);
    std::vector<__nv_bfloat16> h_q_qonly(3U * q_row_elems);
    for (size_t r = 0U; r < 3U; ++r) {
        std::copy_n(h_q_single.data(), q_row_elems, h_q_qonly.data() + (r * q_row_elems));
    }
    const std::vector<int32_t> qonly_seqs = {1, 1, 1};
    const std::vector<int32_t> qonly_pos = {50, 50, 50};
    const std::vector<int32_t> qonly_kv_lens = {40, 80, 51};

    const std::vector<__nv_bfloat16> out_qonly_direct =
        run_decode(h_q_qonly, qonly_seqs, qonly_pos, &qonly_kv_lens, 80, 0xA5);
    const std::vector<__nv_bfloat16> out_qonly_split =
        run_decode(h_q_qonly, qonly_seqs, qonly_pos, &qonly_kv_lens, 1024, 0x5A);
    EXPECT_EQ(std::memcmp(out_qonly_direct.data(), out_qonly_split.data(), 3U * q_row_bytes), 0);

    const std::vector<__nv_bfloat16> row_kv40(out_qonly_direct.begin(),
                                              out_qonly_direct.begin() +
                                                  static_cast<std::ptrdiff_t>(q_row_elems));
    const std::vector<__nv_bfloat16> row_kv80(
        out_qonly_direct.begin() + static_cast<std::ptrdiff_t>(q_row_elems),
        out_qonly_direct.begin() + static_cast<std::ptrdiff_t>(2U * q_row_elems));
    const std::vector<__nv_bfloat16> row_kv51(out_qonly_direct.begin() +
                                                  static_cast<std::ptrdiff_t>(2U * q_row_elems),
                                              out_qonly_direct.end());

    // kv_len = 40 must differ from kv_len = 51; kv_len = 80 must causally clamp bit-exact to 51.
    EXPECT_NE(std::memcmp(row_kv40.data(), row_kv51.data(), q_row_bytes), 0);
    EXPECT_EQ(std::memcmp(row_kv80.data(), row_kv51.data(), q_row_bytes), 0);

    const std::vector<double> ref_kv40 = cpu_attn_decode_row_fp64(
        cfg, h_q_single.data(), cfg.k_eq_v ? nullptr : h_seq1_k.data(), h_seq1_v.data(), 0,
        cfg.k_eq_v ? h_k_norm_w.data() : nullptr, rotary_pairs, rope_theta, 50, 40);
    const std::vector<double> ref_kv80 = cpu_attn_decode_row_fp64(
        cfg, h_q_single.data(), cfg.k_eq_v ? nullptr : h_seq1_k.data(), h_seq1_v.data(), 0,
        cfg.k_eq_v ? h_k_norm_w.data() : nullptr, rotary_pairs, rope_theta, 50, 80);
    ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(row_kv40, ref_kv40));
    ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(row_kv80, ref_kv80));
}

void run_short_q_long_kv_swa_test(uint32_t seed) {
    const AttnLayerConfig cfg = make_swa_hd256_cfg();
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    KvBlockGeometry geom{};
    ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
    const int sm = device_sm_count();
    const int ring_blocks = cfg.ring_capacity_tokens / geom.block_tokens;

    VmmEnv vmm;
    ASSERT_NO_FATAL_FAILURE(vmm.init(16ULL));
    const cudaStream_t s_handle = vmm.stream.get();

    auto kv_out = KvArena::create(
        *vmm.reservoir, *vmm.quiescer,
        KvArenaConfig{.va_capacity_bytes = 16ULL * kMiB, .sub_block_bytes = cfg.sub_block_bytes});
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv_arena = std::move(*kv_out.value);

    std::vector<uint32_t> h_bt(static_cast<size_t>(ring_blocks));
    for (int b = 0; b < ring_blocks; ++b) {
        auto blk = kv_arena.acquire_block();
        ASSERT_TRUE(blk.ok()) << blk.error;
        h_bt[static_cast<size_t>(b)] = *blk.value;
    }
    const DevBuf<uint32_t> d_bt(h_bt);
    const AttnKvTableDeviceView kv_table{
        .kv_base_va = device_ptr_cast<void>(kv_arena.base_va()),
        .d_block_tables = d_bt.ptr,
        .max_logical_blocks_per_seq = ring_blocks,
        .guard_block_id = kv_arena.guard_block_id(),
    };

    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    const size_t q_row_elems = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
    const size_t scratch_max =
        attn_decode_scratch_bytes(8, cfg.n_head, cfg.head_dim, cfg.window_size, cfg.n_kv, sm, 2);
    DevBuf<std::byte> d_scratch(scratch_max);

    uint32_t rng = seed;
    constexpr std::array<int, 3U> kLkvList = {1024, 8192, 32768};
    constexpr std::array<int, 4U> kLqList = {1, 2, 4, 8};

    for (const int lkv : kLkvList) {
        const int fill_len = std::min(lkv, cfg.ring_capacity_tokens);
        const int32_t base_pos = lkv - fill_len;
        const std::vector<__nv_bfloat16> h_k =
            make_rand_bf16(static_cast<size_t>(fill_len) * kv_row_elems, 0.30F, rng);
        const std::vector<__nv_bfloat16> h_v =
            make_rand_bf16(static_cast<size_t>(fill_len) * kv_row_elems, 0.30F, rng);
        std::vector<int32_t> h_pos(static_cast<size_t>(fill_len));
        for (int i = 0; i < fill_len; ++i) {
            h_pos[static_cast<size_t>(i)] = base_pos + i;
        }
        const DevBuf<__nv_bfloat16> d_k(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);
        const DevBuf<int32_t> d_pos(h_pos);
        const AttnAppendParams app{
            .k_src = d_k.ptr,
            .v_src = d_v.ptr,
            .total_rows = fill_len,
            .d_positions = d_pos.ptr,
            .kv_table = kv_table,
            .cfg = cfg,
        };
        ASSERT_EQ(kv_cache_append_bf16(app, s_handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

        const std::vector<__nv_bfloat16> h_q8 = make_rand_bf16(8U * q_row_elems, 0.30F, rng);
        std::array<std::vector<double>, 8U> refs;
        for (int r = 0; r < 8; ++r) {
            const int32_t q_pos = lkv - 8 + r;
            refs[static_cast<size_t>(r)] = cpu_attn_decode_row_fp64(
                cfg, h_q8.data() + (static_cast<size_t>(r) * q_row_elems), h_k.data(), h_v.data(),
                base_pos, nullptr, 0, kSwaRopeTheta, q_pos, q_pos + 1);
        }

        for (const int lq : kLqList) {
            SCOPED_TRACE(::testing::Message() << "SWA Lkv=" << lkv << " Lq=" << lq);
            const int start_r = 8 - lq;
            const std::vector<__nv_bfloat16> h_q(
                h_q8.begin() +
                    static_cast<std::ptrdiff_t>(static_cast<size_t>(start_r) * q_row_elems),
                h_q8.end());
            std::vector<int32_t> q_pos(static_cast<size_t>(lq));
            for (int r = 0; r < lq; ++r) {
                q_pos[static_cast<size_t>(r)] = lkv - lq + r;
            }
            const DevBuf<__nv_bfloat16> d_q(h_q);
            const DevBuf<int32_t> d_qpos(q_pos);
            DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(lq) * q_row_elems);
            d_out.fill_sentinel(kSentinelByte, s_handle);
            d_scratch.fill_sentinel(kSentinelByte, s_handle);

            const size_t req_scratch = attn_decode_scratch_bytes(lq, cfg.n_head, cfg.head_dim,
                                                                 cfg.window_size, cfg.n_kv, sm);
            const AttnDecodeParams dec{
                .q = d_q.ptr,
                .out = d_out.ptr,
                .total_rows = lq,
                .d_positions = d_qpos.ptr,
                .max_kv_len = lkv,
                .kv_table = kv_table,
                .cfg = cfg,
                .sm_count = sm,
                .min_kv_per_split = kAttnMinKvPerSplit,
                .scratch = d_scratch.ptr,
                .scratch_bytes = req_scratch,
            };
            ASSERT_EQ(attn_decode_paged_bf16(dec, s_handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

            const std::vector<__nv_bfloat16> got = d_out.download();
            for (int r = 0; r < lq; ++r) {
                const std::vector<__nv_bfloat16> row_got(
                    got.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(r) * q_row_elems),
                    got.begin() +
                        static_cast<std::ptrdiff_t>(static_cast<size_t>(r + 1) * q_row_elems));
                ASSERT_NO_FATAL_FAILURE(
                    expect_attn_matches_fp64(row_got, refs[static_cast<size_t>(start_r + r)]));
            }
        }
    }

    // Empty-splits edge cases with max_kv_len = 32768 (kv_len = 3, kv_len = 17 with active empty
    // splits, and kv_len = 0 all-empty).
    {
        constexpr int kTinyLen = 32;
        const std::vector<__nv_bfloat16> h_k =
            make_rand_bf16(static_cast<size_t>(kTinyLen) * kv_row_elems, 0.30F, rng);
        const std::vector<__nv_bfloat16> h_v =
            make_rand_bf16(static_cast<size_t>(kTinyLen) * kv_row_elems, 0.30F, rng);
        std::vector<int32_t> h_pos(static_cast<size_t>(kTinyLen));
        for (int i = 0; i < kTinyLen; ++i) {
            h_pos[static_cast<size_t>(i)] = i;
        }
        const DevBuf<__nv_bfloat16> d_k(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);
        const DevBuf<int32_t> d_pos(h_pos);
        ASSERT_EQ(kv_cache_append_bf16(AttnAppendParams{.k_src = d_k.ptr,
                                                        .v_src = d_v.ptr,
                                                        .total_rows = kTinyLen,
                                                        .d_positions = d_pos.ptr,
                                                        .kv_table = kv_table,
                                                        .cfg = cfg},
                                       s_handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

        const std::vector<__nv_bfloat16> h_q1 = make_rand_bf16(q_row_elems, 0.30F, rng);
        const DevBuf<__nv_bfloat16> d_q1(h_q1);
        DevBuf<__nv_bfloat16> d_out1(q_row_elems);

        // Case A: max_kv_len = 32768, actual kv_len = 3 -> nearly all splits inactive.
        {
            const DevBuf<int32_t> d_qpos(std::vector<int32_t>{2});
            d_out1.fill_sentinel(kSentinelByte, s_handle);
            d_scratch.fill_sentinel(kSentinelByte, s_handle);
            const size_t req = attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim,
                                                         cfg.window_size, cfg.n_kv, sm);
            ASSERT_EQ(
                attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                        .out = d_out1.ptr,
                                                        .total_rows = 1,
                                                        .d_positions = d_qpos.ptr,
                                                        .max_kv_len = 32768,
                                                        .kv_table = kv_table,
                                                        .cfg = cfg,
                                                        .sm_count = sm,
                                                        .min_kv_per_split = kAttnMinKvPerSplit,
                                                        .scratch = d_scratch.ptr,
                                                        .scratch_bytes = req},
                                       s_handle),
                WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
            const std::vector<double> ref = cpu_attn_decode_row_fp64(
                cfg, h_q1.data(), h_k.data(), h_v.data(), 0, nullptr, 0, kSwaRopeTheta, 2, 3);
            ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out1.download(), ref));
        }

        // Case B: actual kv_len = 17, min_kv_per_split = 2 -> active splits include empty tail.
        {
            const DevBuf<int32_t> d_qpos(std::vector<int32_t>{16});
            d_out1.fill_sentinel(kSentinelByte, s_handle);
            d_scratch.fill_sentinel(kSentinelByte, s_handle);
            const size_t req = attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim,
                                                         cfg.window_size, cfg.n_kv, sm, 2);
            ASSERT_EQ(attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                              .out = d_out1.ptr,
                                                              .total_rows = 1,
                                                              .d_positions = d_qpos.ptr,
                                                              .max_kv_len = 32768,
                                                              .kv_table = kv_table,
                                                              .cfg = cfg,
                                                              .sm_count = sm,
                                                              .min_kv_per_split = 2,
                                                              .scratch = d_scratch.ptr,
                                                              .scratch_bytes = req},
                                             s_handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
            const std::vector<double> ref = cpu_attn_decode_row_fp64(
                cfg, h_q1.data(), h_k.data(), h_v.data(), 0, nullptr, 0, kSwaRopeTheta, 16, 17);
            ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out1.download(), ref));
        }

        // Case C: kv_len = 0 -> all splits empty -> exact zero output (no NaN, no sentinel).
        {
            const DevBuf<int32_t> d_qpos(std::vector<int32_t>{5});
            const DevBuf<int32_t> d_kvl(std::vector<int32_t>{0});
            d_out1.fill_sentinel(kSentinelByte, s_handle);
            d_scratch.fill_sentinel(kSentinelByte, s_handle);
            const size_t req = attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim,
                                                         cfg.window_size, cfg.n_kv, sm);
            ASSERT_EQ(
                attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                        .out = d_out1.ptr,
                                                        .total_rows = 1,
                                                        .d_positions = d_qpos.ptr,
                                                        .d_kv_lens = d_kvl.ptr,
                                                        .max_kv_len = 32768,
                                                        .kv_table = kv_table,
                                                        .cfg = cfg,
                                                        .sm_count = sm,
                                                        .min_kv_per_split = kAttnMinKvPerSplit,
                                                        .scratch = d_scratch.ptr,
                                                        .scratch_bytes = req},
                                       s_handle),
                WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
            for (const __nv_bfloat16 v : d_out1.download()) {
                EXPECT_EQ(bf16_to_f32(v), 0.0F);
            }
        }
    }
}

void populate_periodic_keqv_arena(const AttnLayerConfig& cfg, int total_tokens,
                                  const std::vector<__nv_bfloat16>& v_pat,
                                  const std::vector<NeedleToken>& needles,
                                  const AttnKvTableDeviceView& kv_table, cudaStream_t stream) {
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    constexpr int kChunkTokens = 2048;
    static_assert((kChunkTokens % kPeriodicPeriod) == 0);

    std::vector<__nv_bfloat16> h_chunk(static_cast<size_t>(kChunkTokens) * kv_row_elems);
    for (int t = 0; t < kChunkTokens; ++t) {
        const int m = t % kPeriodicPeriod;
        std::copy_n(v_pat.data() + (static_cast<size_t>(m) * kv_row_elems), kv_row_elems,
                    h_chunk.data() + (static_cast<size_t>(t) * kv_row_elems));
    }
    const DevBuf<__nv_bfloat16> d_chunk(h_chunk);

    std::vector<int32_t> h_all_pos(static_cast<size_t>(total_tokens));
    for (int i = 0; i < total_tokens; ++i) {
        h_all_pos[static_cast<size_t>(i)] = i;
    }
    const DevBuf<int32_t> d_all_pos(h_all_pos);

    for (int base = 0; base < total_tokens; base += kChunkTokens) {
        const int n = std::min(kChunkTokens, total_tokens - base);
        const AttnAppendParams app{
            .k_src = nullptr,
            .v_src = d_chunk.ptr,
            .total_rows = n,
            .d_positions = d_all_pos.ptr + base,
            .kv_table = kv_table,
            .cfg = cfg,
        };
        ASSERT_EQ(kv_cache_append_bf16(app, stream), WARP_OK);
    }

    std::vector<__nv_bfloat16> h_needle_v;
    std::vector<int32_t> h_needle_pos;
    h_needle_v.reserve(needles.size() * kv_row_elems);
    h_needle_pos.reserve(needles.size());
    for (const auto& needle : needles) {
        ASSERT_LT(needle.pos, total_tokens);
        ASSERT_EQ(needle.v.size(), kv_row_elems);
        h_needle_v.insert(h_needle_v.end(), needle.v.begin(), needle.v.end());
        h_needle_pos.push_back(needle.pos);
    }
    const DevBuf<__nv_bfloat16> d_needle_v(h_needle_v);
    const DevBuf<int32_t> d_needle_pos(h_needle_pos);
    if (!needles.empty()) {
        const AttnAppendParams app{
            .k_src = nullptr,
            .v_src = d_needle_v.ptr,
            .total_rows = static_cast<int>(needles.size()),
            .d_positions = d_needle_pos.ptr,
            .kv_table = kv_table,
            .cfg = cfg,
        };
        ASSERT_EQ(kv_cache_append_bf16(app, stream), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
}

void run_short_q_long_kv_split_d_test(int n_kv, uint32_t sub_block_bytes, uint32_t seed) {
    const AttnLayerConfig cfg = make_global_hd512_cfg(n_kv, sub_block_bytes);
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    KvBlockGeometry geom{};
    ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
    const int sm = device_sm_count();
    constexpr int kMaxLkv = 32768;
    const int num_blocks = kMaxLkv / geom.block_tokens;

    VmmEnv vmm;
    ASSERT_NO_FATAL_FAILURE(vmm.init(48ULL));
    const cudaStream_t s_handle = vmm.stream.get();

    auto kv_out = KvArena::create(
        *vmm.reservoir, *vmm.quiescer,
        KvArenaConfig{.va_capacity_bytes = 64ULL * kMiB, .sub_block_bytes = cfg.sub_block_bytes});
    ASSERT_TRUE(kv_out.ok()) << kv_out.error;
    KvArena kv_arena = std::move(*kv_out.value);

    std::vector<uint32_t> h_bt(static_cast<size_t>(num_blocks));
    for (int b = 0; b < num_blocks; ++b) {
        auto blk = kv_arena.acquire_block();
        ASSERT_TRUE(blk.ok()) << blk.error;
        h_bt[static_cast<size_t>(b)] = *blk.value;
    }
    const DevBuf<uint32_t> d_bt(h_bt);
    const AttnKvTableDeviceView kv_table{
        .kv_base_va = device_ptr_cast<void>(kv_arena.base_va()),
        .d_block_tables = d_bt.ptr,
        .max_logical_blocks_per_seq = num_blocks,
        .guard_block_id = kv_arena.guard_block_id(),
    };

    uint32_t rng = seed;
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    const size_t q_row_elems = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);

    const std::vector<__nv_bfloat16> h_k_norm_w =
        make_norm_weights(cfg.head_dim, 0.75F, 0.45F, rng);
    const DevBuf<__nv_bfloat16> d_k_norm_w(h_k_norm_w);
    const DeviceRopeTable rope(cfg.head_dim, kGlobalRotaryPairs, kGlobalRopeTheta, kMaxLkv);
    const RopeTableFp64 rope_f64(cfg.head_dim, kGlobalRotaryPairs, kGlobalRopeTheta, kMaxLkv);

    const std::vector<__nv_bfloat16> v_pat =
        make_rand_bf16(static_cast<size_t>(kPeriodicPeriod) * kv_row_elems, 0.22F, rng);
    const std::vector<NeedleToken> needles = {
        NeedleToken{.pos = 13, .v = make_rand_bf16(kv_row_elems, 0.45F, rng)},
        NeedleToken{.pos = 4099, .v = make_rand_bf16(kv_row_elems, 0.45F, rng)},
        NeedleToken{.pos = 32755, .v = make_rand_bf16(kv_row_elems, 0.45F, rng)},
    };
    ASSERT_NO_FATAL_FAILURE(
        populate_periodic_keqv_arena(cfg, kMaxLkv, v_pat, needles, kv_table, s_handle));

    const size_t scratch_max =
        std::max(attn_decode_scratch_bytes(8, cfg.n_head, cfg.head_dim, kMaxLkv, cfg.n_kv, sm),
                 attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kMaxLkv, cfg.n_kv, sm, 2));
    DevBuf<std::byte> d_scratch(scratch_max);

    constexpr std::array<int, 3U> kLkvList = {1024, 8192, 32768};
    constexpr std::array<int, 4U> kLqList = {1, 2, 4, 8};

    for (const int lkv : kLkvList) {
        const std::vector<__nv_bfloat16> h_q8 = make_rand_bf16(8U * q_row_elems, 0.22F, rng);
        std::array<int32_t, 8U> q8_pos{};
        for (int r = 0; r < 8; ++r) {
            q8_pos[static_cast<size_t>(r)] = lkv - 8 + r;
        }
        const std::vector<double> ref_all8 = cpu_attn_decode_periodic_keqv_fp64(
            cfg, h_q8.data(), 8, q8_pos.data(), v_pat, needles, h_k_norm_w, rope_f64);

        for (const int lq : kLqList) {
            if (n_kv == 2 && lkv == 32768 && lq != 1 && lq != 8) {
                continue;
            }
            SCOPED_TRACE(::testing::Message()
                         << "SplitD n_kv=" << n_kv << " Lkv=" << lkv << " Lq=" << lq);
            const int start_r = 8 - lq;
            const std::vector<__nv_bfloat16> h_q(
                h_q8.begin() +
                    static_cast<std::ptrdiff_t>(static_cast<size_t>(start_r) * q_row_elems),
                h_q8.end());
            std::vector<int32_t> q_pos(q8_pos.begin() + start_r, q8_pos.end());
            const DevBuf<__nv_bfloat16> d_q(h_q);
            const DevBuf<int32_t> d_qpos(q_pos);
            DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(lq) * q_row_elems);
            d_out.fill_sentinel(kSentinelByte, s_handle);
            d_scratch.fill_sentinel(kSentinelByte, s_handle);

            const size_t req_scratch =
                attn_decode_scratch_bytes(lq, cfg.n_head, cfg.head_dim, lkv, cfg.n_kv, sm);
            const AttnDecodeParams dec{
                .q = d_q.ptr,
                .out = d_out.ptr,
                .total_rows = lq,
                .d_positions = d_qpos.ptr,
                .max_kv_len = lkv,
                .k_norm_w = d_k_norm_w.ptr,
                .rope_tab = rope.view,
                .kv_table = kv_table,
                .cfg = cfg,
                .sm_count = sm,
                .min_kv_per_split = kAttnMinKvPerSplit,
                .scratch = d_scratch.ptr,
                .scratch_bytes = req_scratch,
            };
            ASSERT_EQ(attn_decode_paged_bf16(dec, s_handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

            const std::vector<double> ref_slice(
                ref_all8.begin() +
                    static_cast<std::ptrdiff_t>(static_cast<size_t>(start_r) * q_row_elems),
                ref_all8.end());
            ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out.download(), ref_slice));
        }
    }

    // Empty-splits edge cases with max_kv_len = 32768 (kv_len = 3, kv_len = 17 with active empty
    // splits, and kv_len = 0).
    const std::vector<__nv_bfloat16> h_q1 = make_rand_bf16(q_row_elems, 0.22F, rng);
    const DevBuf<__nv_bfloat16> d_q1(h_q1);
    DevBuf<__nv_bfloat16> d_out1(q_row_elems);

    // Case A: max_kv_len = 32768, actual kv_len = 3 (nearly all splits early-exit).
    {
        const int32_t pos = 2;
        const DevBuf<int32_t> d_qpos(std::vector<int32_t>{pos});
        d_out1.fill_sentinel(kSentinelByte, s_handle);
        d_scratch.fill_sentinel(kSentinelByte, s_handle);
        const size_t req =
            attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kMaxLkv, cfg.n_kv, sm);
        ASSERT_EQ(attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                          .out = d_out1.ptr,
                                                          .total_rows = 1,
                                                          .d_positions = d_qpos.ptr,
                                                          .max_kv_len = kMaxLkv,
                                                          .k_norm_w = d_k_norm_w.ptr,
                                                          .rope_tab = rope.view,
                                                          .kv_table = kv_table,
                                                          .cfg = cfg,
                                                          .sm_count = sm,
                                                          .min_kv_per_split = kAttnMinKvPerSplit,
                                                          .scratch = d_scratch.ptr,
                                                          .scratch_bytes = req},
                                         s_handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
        const std::vector<double> ref = cpu_attn_decode_periodic_keqv_fp64(
            cfg, h_q1.data(), 1, &pos, v_pat, needles, h_k_norm_w, rope_f64);
        ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out1.download(), ref));
    }

    // Case B: max_kv_len = 32768, actual kv_len = 17, min_kv_per_split = 2 -> active empty splits.
    {
        const int32_t pos = 16;
        const DevBuf<int32_t> d_qpos(std::vector<int32_t>{pos});
        d_out1.fill_sentinel(kSentinelByte, s_handle);
        d_scratch.fill_sentinel(kSentinelByte, s_handle);
        const size_t req =
            attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kMaxLkv, cfg.n_kv, sm, 2);
        ASSERT_EQ(attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                          .out = d_out1.ptr,
                                                          .total_rows = 1,
                                                          .d_positions = d_qpos.ptr,
                                                          .max_kv_len = kMaxLkv,
                                                          .k_norm_w = d_k_norm_w.ptr,
                                                          .rope_tab = rope.view,
                                                          .kv_table = kv_table,
                                                          .cfg = cfg,
                                                          .sm_count = sm,
                                                          .min_kv_per_split = 2,
                                                          .scratch = d_scratch.ptr,
                                                          .scratch_bytes = req},
                                         s_handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
        const std::vector<double> ref = cpu_attn_decode_periodic_keqv_fp64(
            cfg, h_q1.data(), 1, &pos, v_pat, needles, h_k_norm_w, rope_f64);
        ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out1.download(), ref));
    }

    // Case C: max_kv_len = 32768, actual kv_len = 0 -> exact zero output (no NaN, no sentinel).
    {
        const DevBuf<int32_t> d_qpos(std::vector<int32_t>{5});
        const DevBuf<int32_t> d_kvl(std::vector<int32_t>{0});
        d_out1.fill_sentinel(kSentinelByte, s_handle);
        d_scratch.fill_sentinel(kSentinelByte, s_handle);
        const size_t req =
            attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kMaxLkv, cfg.n_kv, sm);
        ASSERT_EQ(attn_decode_paged_bf16(AttnDecodeParams{.q = d_q1.ptr,
                                                          .out = d_out1.ptr,
                                                          .total_rows = 1,
                                                          .d_positions = d_qpos.ptr,
                                                          .d_kv_lens = d_kvl.ptr,
                                                          .max_kv_len = kMaxLkv,
                                                          .k_norm_w = d_k_norm_w.ptr,
                                                          .rope_tab = rope.view,
                                                          .kv_table = kv_table,
                                                          .cfg = cfg,
                                                          .sm_count = sm,
                                                          .min_kv_per_split = kAttnMinKvPerSplit,
                                                          .scratch = d_scratch.ptr,
                                                          .scratch_bytes = req},
                                         s_handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);
        for (const __nv_bfloat16 v : d_out1.download()) {
            EXPECT_EQ(bf16_to_f32(v), 0.0F);
        }
    }
}

TEST(AttnGraphAndVramGpuTest, CudaGraphCaptureAndReplayGrowingSeqLen) {
    ASSERT_NO_FATAL_FAILURE(run_graph_replay_growing_seq_test(make_swa_hd256_cfg(), kSwaRotaryPairs,
                                                              kSwaRopeTheta, 0x11223344U));
    ASSERT_NO_FATAL_FAILURE(
        run_graph_replay_growing_seq_test(make_global_hd512_cfg(1, kKvSubBlock16KiB),
                                          kGlobalRotaryPairs, kGlobalRopeTheta, 0x55667788U));
}

TEST(AttnGraphAndVramGpuTest, BitExactBatchAndMultiTokenInvarianceAndQOnly) {
    ASSERT_NO_FATAL_FAILURE(run_invariance_and_q_only_test(make_swa_hd256_cfg(), kSwaRotaryPairs,
                                                           kSwaRopeTheta, 0x2468ACE0U));
    ASSERT_NO_FATAL_FAILURE(
        run_invariance_and_q_only_test(make_global_hd512_cfg(1, kKvSubBlock16KiB),
                                       kGlobalRotaryPairs, kGlobalRopeTheta, 0x13579BDFU));
    ASSERT_NO_FATAL_FAILURE(
        run_invariance_and_q_only_test(make_global_hd512_cfg(2, kKvSubBlock32KiB),
                                       kGlobalRotaryPairs, kGlobalRopeTheta, 0x98765432U));
}

TEST(AttnGraphAndVramGpuTest, ShortQLongKvRegressionAndEmptySplits) {
    ASSERT_NO_FATAL_FAILURE(run_short_q_long_kv_swa_test(0x31415926U));
    ASSERT_NO_FATAL_FAILURE(run_short_q_long_kv_split_d_test(1, kKvSubBlock16KiB, 0x27182818U));
    ASSERT_NO_FATAL_FAILURE(run_short_q_long_kv_split_d_test(2, kKvSubBlock32KiB, 0x16180339U));
}

TEST(AttnGraphAndVramGpuTest, LongContextVramBudgetAnd100kDecode) {
    const AttnLayerConfig swa_chunked = make_swa_hd256_cfg();
    AttnLayerConfig swa_dynamic_decode = swa_chunked;
    swa_dynamic_decode.ring_capacity_tokens = 0;
    swa_dynamic_decode.max_chunk_tokens = 1;
    const AttnLayerConfig global_12b = make_global_hd512_cfg(1, kKvSubBlock16KiB);
    const AttnLayerConfig global_26b = make_global_hd512_cfg(2, kKvSubBlock32KiB);

    ASSERT_EQ(attn_prepare(global_12b), WARP_OK);

    KvBlockGeometry swa_geom{};
    KvBlockGeometry global_geom{};
    KvBlockGeometry global_26b_geom{};
    ASSERT_EQ(compute_kv_block_geometry(swa_chunked, swa_geom), WARP_OK);
    ASSERT_EQ(compute_kv_block_geometry(global_12b, global_geom), WARP_OK);
    ASSERT_EQ(compute_kv_block_geometry(global_26b, global_26b_geom), WARP_OK);

    VmmEnv vmm;
    ASSERT_NO_FATAL_FAILURE(vmm.init(1100ULL)); // 2.20 GiB cap (fits cleanly on 16 GB GPU)
    auto& reservoir = *vmm.reservoir;
    auto& quiescer = *vmm.quiescer;
    const cudaStream_t s_handle = vmm.stream.get();

    // Part A: gemma4:12b-it-qat (40L SWA + 8L Global 1KV HD=512 V-only) across 100K, 128K, 200K.
    {
        auto swa_out = KvArena::create(
            reservoir, quiescer,
            KvArenaConfig{.va_capacity_bytes = 512ULL * kMiB, .sub_block_bytes = kKvSubBlock64KiB});
        ASSERT_TRUE(swa_out.ok()) << swa_out.error;
        KvArena swa_arena = std::move(*swa_out.value);

        auto global_out = KvArena::create(
            reservoir, quiescer,
            KvArenaConfig{.va_capacity_bytes = 2ULL * kGiB, .sub_block_bytes = kKvSubBlock16KiB});
        ASSERT_TRUE(global_out.ok()) << global_out.error;
        KvArena global_arena = std::move(*global_out.value);

        constexpr int kSwaLayers = 40;
        constexpr int kGlobalLayers = 8;
        const auto kBudget133GiB = static_cast<uint64_t>(1.33 * static_cast<double>(kGiB));
        const auto kBudget213GiB = static_cast<uint64_t>(2.13 * static_cast<double>(kGiB));

        const size_t swa_chunked_blocks =
            static_cast<size_t>(kSwaLayers) *
            static_cast<size_t>(swa_chunked.ring_capacity_tokens / swa_geom.block_tokens);
        const size_t swa_decode_blocks =
            static_cast<size_t>(kSwaLayers) *
            static_cast<size_t>((swa_chunked.window_size + swa_geom.block_tokens - 1) /
                                    swa_geom.block_tokens +
                                1); // 129 blocks/layer (straddling dynamic SWA window)

        std::vector<uint32_t> swa_ids;
        swa_ids.reserve(swa_chunked_blocks);
        std::vector<uint32_t> global_ids;
        global_ids.reserve(100000U);

        const auto grow_to = [](KvArena& arena, std::vector<uint32_t>& ids, size_t target) {
            while (ids.size() < target) {
                auto blk = arena.acquire_block();
                ASSERT_TRUE(blk.ok()) << blk.error;
                ids.push_back(*blk.value);
            }
        };
        const auto shrink_and_reclaim = [](KvArena& arena, std::vector<uint32_t>& ids,
                                           size_t target) {
            while (ids.size() > target) {
                ASSERT_EQ(arena.release_block(ids.back()), WARP_OK);
                ids.pop_back();
            }
            auto rec = arena.reclaim_empty_pages();
            ASSERT_TRUE(rec.ok()) << rec.error;
        };

        // 100,000 tokens (chunked-prefill SWA ring 480 MiB + 8L Global V-only 782 MiB = 1.23 GiB).
        const size_t global_100k =
            static_cast<size_t>(kGlobalLayers) *
            static_cast<size_t>((100000 + global_geom.block_tokens - 1) / global_geom.block_tokens);
        ASSERT_NO_FATAL_FAILURE(grow_to(swa_arena, swa_ids, swa_chunked_blocks));
        ASSERT_NO_FATAL_FAILURE(grow_to(global_arena, global_ids, global_100k));

        const uint64_t mapped_100k =
            (swa_arena.mapped_pages() + global_arena.mapped_pages()) * kVmmPageBytes;
        EXPECT_EQ(reservoir.in_use_pages(), swa_arena.mapped_pages() + global_arena.mapped_pages());
        EXPECT_EQ(mapped_100k, estimate_model_kv_bytes(kSwaLayers, swa_chunked, kGlobalLayers,
                                                       global_12b, 100000LL, 1));
        EXPECT_LT(mapped_100k + reservoir.zero_page_bytes(), kBudget133GiB);

        // 131,072 (128K) tokens (decode dynamic SWA 324 MiB + 8L Global V-only 1024 MiB = 1.32 GiB).
        const size_t global_128k =
            static_cast<size_t>(kGlobalLayers) *
            static_cast<size_t>((131072 + global_geom.block_tokens - 1) / global_geom.block_tokens);
        ASSERT_NO_FATAL_FAILURE(shrink_and_reclaim(swa_arena, swa_ids, swa_decode_blocks));
        ASSERT_NO_FATAL_FAILURE(grow_to(global_arena, global_ids, global_128k));

        const uint64_t mapped_128k =
            (swa_arena.mapped_pages() + global_arena.mapped_pages()) * kVmmPageBytes;
        EXPECT_EQ(reservoir.in_use_pages(), swa_arena.mapped_pages() + global_arena.mapped_pages());
        EXPECT_EQ(mapped_128k, estimate_model_kv_bytes(kSwaLayers, swa_dynamic_decode,
                                                       kGlobalLayers, global_12b, 131072LL, 1));
        EXPECT_LT(mapped_128k + reservoir.zero_page_bytes(), kBudget133GiB);

        // 200,000 tokens (chunked-prefill SWA 480 MiB + 8L Global V-only 1564 MiB = 2.00 GiB).
        const size_t global_200k =
            static_cast<size_t>(kGlobalLayers) *
            static_cast<size_t>((200000 + global_geom.block_tokens - 1) / global_geom.block_tokens);
        ASSERT_NO_FATAL_FAILURE(grow_to(swa_arena, swa_ids, swa_chunked_blocks));
        ASSERT_NO_FATAL_FAILURE(grow_to(global_arena, global_ids, global_200k));

        const uint64_t mapped_200k =
            (swa_arena.mapped_pages() + global_arena.mapped_pages()) * kVmmPageBytes;
        EXPECT_EQ(reservoir.in_use_pages(), swa_arena.mapped_pages() + global_arena.mapped_pages());
        EXPECT_EQ(mapped_200k, estimate_model_kv_bytes(kSwaLayers, swa_chunked, kGlobalLayers,
                                                       global_12b, 200000LL, 1));
        EXPECT_LT(mapped_200k + reservoir.zero_page_bytes(), kBudget213GiB);
    }

    // Part A2: gemma4:26b 30-layer topology (25L SWA 64 KiB + 5L Global 2KV 32 KiB V-only)
    // across 100,000 tokens (chunked SWA ring < 1.33 GiB) and 200,000 tokens (dynamic decode SWA
    // < 2.13 GiB).
    {
        auto swa_out = KvArena::create(
            reservoir, quiescer,
            KvArenaConfig{.va_capacity_bytes = 512ULL * kMiB, .sub_block_bytes = kKvSubBlock64KiB});
        ASSERT_TRUE(swa_out.ok()) << swa_out.error;
        KvArena swa_arena = std::move(*swa_out.value);

        auto global_out = KvArena::create(
            reservoir, quiescer,
            KvArenaConfig{.va_capacity_bytes = 2ULL * kGiB, .sub_block_bytes = kKvSubBlock32KiB});
        ASSERT_TRUE(global_out.ok()) << global_out.error;
        KvArena global_arena = std::move(*global_out.value);

        constexpr int kSwaLayers26b = 25;
        constexpr int kGlobalLayers26b = 5;
        const auto kBudget133GiB = static_cast<uint64_t>(1.33 * static_cast<double>(kGiB));
        const auto kBudget213GiB = static_cast<uint64_t>(2.13 * static_cast<double>(kGiB));

        const size_t swa_chunked_blocks =
            static_cast<size_t>(kSwaLayers26b) *
            static_cast<size_t>(swa_chunked.ring_capacity_tokens / swa_geom.block_tokens);
        const size_t swa_decode_blocks =
            static_cast<size_t>(kSwaLayers26b) *
            static_cast<size_t>(
                (swa_chunked.window_size + swa_geom.block_tokens - 1) / swa_geom.block_tokens + 1);

        std::vector<uint32_t> swa_ids;
        swa_ids.reserve(swa_chunked_blocks);
        std::vector<uint32_t> global_ids;
        global_ids.reserve(65536U);

        const auto grow_to = [](KvArena& arena, std::vector<uint32_t>& ids, size_t target) {
            while (ids.size() < target) {
                auto blk = arena.acquire_block();
                ASSERT_TRUE(blk.ok()) << blk.error;
                ids.push_back(*blk.value);
            }
        };
        const auto shrink_and_reclaim = [](KvArena& arena, std::vector<uint32_t>& ids,
                                           size_t target) {
            while (ids.size() > target) {
                ASSERT_EQ(arena.release_block(ids.back()), WARP_OK);
                ids.pop_back();
            }
            auto rec = arena.reclaim_empty_pages();
            ASSERT_TRUE(rec.ok()) << rec.error;
        };

        // 100,000 tokens (25L chunked SWA ring 300 MiB + 5L Global 2KV V-only 978 MiB = 1.25 GiB).
        const size_t global_100k = static_cast<size_t>(kGlobalLayers26b) *
                                   static_cast<size_t>((100000 + global_26b_geom.block_tokens - 1) /
                                                       global_26b_geom.block_tokens);
        ASSERT_NO_FATAL_FAILURE(grow_to(swa_arena, swa_ids, swa_chunked_blocks));
        ASSERT_NO_FATAL_FAILURE(grow_to(global_arena, global_ids, global_100k));

        const uint64_t mapped_100k =
            (swa_arena.mapped_pages() + global_arena.mapped_pages()) * kVmmPageBytes;
        EXPECT_EQ(reservoir.in_use_pages(), swa_arena.mapped_pages() + global_arena.mapped_pages());
        EXPECT_EQ(mapped_100k, estimate_model_kv_bytes(kSwaLayers26b, swa_chunked, kGlobalLayers26b,
                                                       global_26b, 100000LL, 1));
        EXPECT_LT(mapped_100k + reservoir.zero_page_bytes(), kBudget133GiB);

        // 200,000 tokens (25L dynamic decode SWA 202 MiB + 5L Global 2KV V-only 1954 MiB = 2.11 GiB).
        const size_t global_200k = static_cast<size_t>(kGlobalLayers26b) *
                                   static_cast<size_t>((200000 + global_26b_geom.block_tokens - 1) /
                                                       global_26b_geom.block_tokens);
        ASSERT_NO_FATAL_FAILURE(shrink_and_reclaim(swa_arena, swa_ids, swa_decode_blocks));
        ASSERT_NO_FATAL_FAILURE(grow_to(global_arena, global_ids, global_200k));

        const uint64_t mapped_200k =
            (swa_arena.mapped_pages() + global_arena.mapped_pages()) * kVmmPageBytes;
        EXPECT_EQ(reservoir.in_use_pages(), swa_arena.mapped_pages() + global_arena.mapped_pages());
        EXPECT_EQ(mapped_200k, estimate_model_kv_bytes(kSwaLayers26b, swa_dynamic_decode,
                                                       kGlobalLayers26b, global_26b, 200000LL, 1));
        EXPECT_LT(mapped_200k + reservoir.zero_page_bytes(), kBudget213GiB);
    }

    ASSERT_EQ(reservoir.trim_free_pool(64U), WARP_OK);

    // Part B: Live Split-D HD=512 k_eq_v decode over 102,400 (100K) tokens (100 MiB V-only).
    {
        constexpr int kTokens100k = 102400;
        const int blocks_100k = kTokens100k / global_geom.block_tokens;
        ASSERT_EQ(blocks_100k, 6400);

        auto kv_out = KvArena::create(
            reservoir, quiescer,
            KvArenaConfig{.va_capacity_bytes = 128ULL * kMiB, .sub_block_bytes = kKvSubBlock16KiB});
        ASSERT_TRUE(kv_out.ok()) << kv_out.error;
        KvArena kv_arena = std::move(*kv_out.value);

        std::vector<uint32_t> h_bt(static_cast<size_t>(blocks_100k));
        for (int b = 0; b < blocks_100k; ++b) {
            auto blk = kv_arena.acquire_block();
            ASSERT_TRUE(blk.ok()) << blk.error;
            h_bt[static_cast<size_t>(b)] = *blk.value;
        }
        // Exactly 100 MiB (50 x 2 MiB physical pages) V-only — zero k16_ materialization!
        EXPECT_EQ(kv_arena.mapped_pages() * kVmmPageBytes, 100ULL * kMiB);

        const DevBuf<uint32_t> d_bt(h_bt);
        const AttnKvTableDeviceView kv_table{
            .kv_base_va = device_ptr_cast<void>(kv_arena.base_va()),
            .d_block_tables = d_bt.ptr,
            .max_logical_blocks_per_seq = blocks_100k,
            .guard_block_id = kv_arena.guard_block_id(),
        };

        uint32_t rng = 0xCAFE100FU;
        const size_t kv_row_elems = static_cast<size_t>(global_12b.head_dim);
        const size_t q_row_elems =
            static_cast<size_t>(global_12b.n_head) * static_cast<size_t>(global_12b.head_dim);

        const std::vector<__nv_bfloat16> h_k_norm_w =
            make_norm_weights(global_12b.head_dim, 0.75F, 0.45F, rng);
        const DevBuf<__nv_bfloat16> d_k_norm_w(h_k_norm_w);
        const DeviceRopeTable rope(global_12b.head_dim, kGlobalRotaryPairs, kGlobalRopeTheta,
                                   kTokens100k);
        const RopeTableFp64 rope_f64(global_12b.head_dim, kGlobalRotaryPairs, kGlobalRopeTheta,
                                     kTokens100k);

        const std::vector<__nv_bfloat16> v_pat =
            make_rand_bf16(static_cast<size_t>(kPeriodicPeriod) * kv_row_elems, 0.20F, rng);
        const std::vector<NeedleToken> needles = {
            NeedleToken{.pos = 17, .v = make_rand_bf16(kv_row_elems, 0.50F, rng)},
            NeedleToken{.pos = 51203, .v = make_rand_bf16(kv_row_elems, 0.50F, rng)},
            NeedleToken{.pos = 102395, .v = make_rand_bf16(kv_row_elems, 0.50F, rng)},
        };
        ASSERT_NO_FATAL_FAILURE(populate_periodic_keqv_arena(global_12b, kTokens100k, v_pat,
                                                             needles, kv_table, s_handle));

        const int sm = device_sm_count();
        const size_t req_scratch = attn_decode_scratch_bytes(
            1, global_12b.n_head, global_12b.head_dim, kTokens100k, global_12b.n_kv, sm);
        ASSERT_GT(req_scratch, 0U);
        DevBuf<std::byte> d_scratch(req_scratch);
        d_scratch.fill_sentinel(kSentinelByte, s_handle);

        const std::vector<__nv_bfloat16> h_q = make_rand_bf16(q_row_elems, 0.20F, rng);
        const DevBuf<__nv_bfloat16> d_q(h_q);
        const int32_t q_pos = kTokens100k - 1;
        const DevBuf<int32_t> d_qpos(std::vector<int32_t>{q_pos});
        DevBuf<__nv_bfloat16> d_out(q_row_elems);
        d_out.fill_sentinel(kSentinelByte, s_handle);

        const AttnDecodeParams dec{
            .q = d_q.ptr,
            .out = d_out.ptr,
            .total_rows = 1,
            .d_positions = d_qpos.ptr,
            .max_kv_len = kTokens100k,
            .k_norm_w = d_k_norm_w.ptr,
            .rope_tab = rope.view,
            .kv_table = kv_table,
            .cfg = global_12b,
            .sm_count = sm,
            .min_kv_per_split = kAttnMinKvPerSplit,
            .scratch = d_scratch.ptr,
            .scratch_bytes = req_scratch,
        };
        ASSERT_EQ(attn_decode_paged_bf16(dec, s_handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s_handle), cudaSuccess);

        const std::vector<double> ref_100k = cpu_attn_decode_periodic_keqv_fp64(
            global_12b, h_q.data(), 1, &q_pos, v_pat, needles, h_k_norm_w, rope_f64);
        ASSERT_NO_FATAL_FAILURE(expect_attn_matches_fp64(d_out.download(), ref_100k));
    }
}

} // namespace
} // namespace warp::attn
