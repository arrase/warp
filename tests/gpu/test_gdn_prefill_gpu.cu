#include "golden.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::gdn {
namespace {

constexpr uint16_t kBf16SentinelBits = 0x7E5AU;
constexpr uint32_t kF32SentinelBits = 0x7FC0DEADU;
constexpr size_t kVaScratchCeilingBytes = 224ULL * 1024ULL * 1024ULL;

__global__ void fill_u16_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    if (idx < n) {
        dst[idx] = val;
    }
}

__global__ void fill_u32_kernel(uint32_t* dst, size_t n, uint32_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    if (idx < n) {
        dst[idx] = val;
    }
}

void fill_bf16_sentinel(void* ptr, size_t count, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    const auto blocks = static_cast<uint32_t>((count + 255U) / 256U);
    fill_u16_kernel<<<blocks, 256U, 0U, stream>>>(static_cast<uint16_t*>(ptr), count,
                                                  kBf16SentinelBits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_f32_sentinel(void* ptr, size_t count, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    const auto blocks = static_cast<uint32_t>((count + 255U) / 256U);
    fill_u32_kernel<<<blocks, 256U, 0U, stream>>>(static_cast<uint32_t*>(ptr), count,
                                                  kF32SentinelBits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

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

    void upload(const std::vector<T>& src, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(src.size(), count);
        if (count > 0U) {
            ASSERT_EQ(
                cudaMemcpyAsync(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(
                cudaMemcpyAsync(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        return dst;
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

[[nodiscard]] GoldenPackage open_golden(std::string_view subdir) {
    const std::filesystem::path dir =
        std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / std::string(subdir);
    auto pkg = GoldenPackage::open(dir);
    if (!pkg.ok()) {
        ADD_FAILURE() << "Failed to open golden package " << dir << ": " << pkg.error;
        return {};
    }
    return std::move(*pkg.value);
}

[[nodiscard]] std::vector<__nv_bfloat16> read_bf16(const GoldenPackage& pkg,
                                                   std::string_view name) {
    auto r = pkg.read_f32(name);
    if (!r.ok()) {
        ADD_FAILURE() << "Failed to read " << name << ": " << r.error;
        return {};
    }
    std::vector<__nv_bfloat16> out(r.value->size());
    for (size_t i = 0U; i < out.size(); ++i) {
        out[i] = __float2bfloat16_rn((*r.value)[i]);
    }
    return out;
}

[[nodiscard]] std::vector<float> read_f32(const GoldenPackage& pkg, std::string_view name) {
    auto r = pkg.read_f32(name);
    if (!r.ok()) {
        ADD_FAILURE() << "Failed to read " << name << ": " << r.error;
        return {};
    }
    return std::move(*r.value);
}

[[nodiscard]] std::vector<double> read_f64(const GoldenPackage& pkg, std::string_view name) {
    auto r = pkg.read_f64(name);
    if (!r.ok()) {
        ADD_FAILURE() << "Failed to read " << name << ": " << r.error;
        return {};
    }
    return std::move(*r.value);
}

[[nodiscard]] std::vector<int32_t> read_i32(const GoldenPackage& pkg, std::string_view name) {
    auto r = pkg.read_i32(name);
    if (!r.ok()) {
        ADD_FAILURE() << "Failed to read " << name << ": " << r.error;
        return {};
    }
    return std::move(*r.value);
}

[[nodiscard]] std::vector<double> bf16_to_f64(std::span<const __nv_bfloat16> src) {
    std::vector<double> dst(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = static_cast<double>(__bfloat162float(src[i]));
    }
    return dst;
}

[[nodiscard]] std::vector<double> f32_to_f64(std::span<const float> src) {
    std::vector<double> dst(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = static_cast<double>(src[i]);
    }
    return dst;
}

// Transpose GPU canonical HeadVK [N, HV, V, K] -> golden oracle HeadKV [N, HV, K, V].
[[nodiscard]] std::vector<double> transpose_vk_to_kv_f64(std::span<const float> src, int n_states,
                                                         int n_v_heads, int head_dim) {
    std::vector<double> dst(src.size());
    const size_t hd = static_cast<size_t>(head_dim);
    const size_t head_stride = hd * hd;
    const size_t state_stride = static_cast<size_t>(n_v_heads) * head_stride;
    for (int s = 0; s < n_states; ++s) {
        for (int h = 0; h < n_v_heads; ++h) {
            const size_t base =
                (static_cast<size_t>(s) * state_stride) + (static_cast<size_t>(h) * head_stride);
            for (int v = 0; v < head_dim; ++v) {
                for (int k = 0; k < head_dim; ++k) {
                    dst[base + (static_cast<size_t>(k) * hd) + static_cast<size_t>(v)] =
                        static_cast<double>(
                            src[base + (static_cast<size_t>(v) * hd) + static_cast<size_t>(k)]);
                }
            }
        }
    }
    return dst;
}

// Clean-room FP64 reference for the final recurrent state [num_seqs, HV, K, V] when the
// recurrence consumes an already-quantized BF16 mixed_qkv buffer (gdn_conv4_prefill output).
[[nodiscard]] std::vector<double>
fp64_state_from_bf16_mixed_qkv(std::span<const __nv_bfloat16> mixed_qkv,
                               std::span<const __nv_bfloat16> a_in,
                               std::span<const __nv_bfloat16> b_in, std::span<const float> a_log,
                               std::span<const float> dt_bias, std::span<const int32_t> cu,
                               const GdnConfig& cfg, const GdnLayerGeometry& geom) {
    const int num_seqs = static_cast<int>(cu.size()) - 1;
    const int hd = cfg.head_k_dim;
    const size_t hd_u = static_cast<size_t>(hd);
    const size_t head_stride = hd_u * hd_u;
    const size_t state_stride = static_cast<size_t>(cfg.n_v_heads) * head_stride;
    std::vector<double> states(static_cast<size_t>(num_seqs) * state_stride, 0.0);

    for (int s = 0; s < num_seqs; ++s) {
        double* const s_base = states.data() + (static_cast<size_t>(s) * state_stride);
        for (int t = cu[static_cast<size_t>(s)]; t < cu[static_cast<size_t>(s) + 1U]; ++t) {
            const size_t row = static_cast<size_t>(t) * static_cast<size_t>(geom.conv_dim);
            for (int vh = 0; vh < cfg.n_v_heads; ++vh) {
                const int kh = vh / geom.group_size;
                double k_vec[128];
                double k_sq = 0.0;
                const size_t k_off =
                    row + static_cast<size_t>(geom.key_dim) + (static_cast<size_t>(kh) * hd_u);
                for (int i = 0; i < hd; ++i) {
                    k_vec[i] = static_cast<double>(__bfloat162float(mixed_qkv[k_off + i]));
                    k_sq += k_vec[i] * k_vec[i];
                }
                const double inv_k = 1.0 / std::sqrt(k_sq + static_cast<double>(cfg.eps));
                for (int i = 0; i < hd; ++i) {
                    k_vec[i] *= inv_k;
                }

                const size_t ab_off = (static_cast<size_t>(t) * cfg.n_v_heads) + vh;
                const double ax = static_cast<double>(__bfloat162float(a_in[ab_off])) +
                                  static_cast<double>(dt_bias[static_cast<size_t>(vh)]);
                const double sp = (ax > 20.0) ? ax : std::log1p(std::exp(ax));
                const double g_exp =
                    std::exp(-std::exp(static_cast<double>(a_log[static_cast<size_t>(vh)])) * sp);
                const double bx = static_cast<double>(__bfloat162float(b_in[ab_off]));
                const double beta = 1.0 / (1.0 + std::exp(-bx));

                double* const sh = s_base + (static_cast<size_t>(vh) * head_stride);
                const size_t v_off = row + (2U * static_cast<size_t>(geom.key_dim)) +
                                     (static_cast<size_t>(vh) * hd_u);
                for (int v = 0; v < hd; ++v) {
                    double kv = 0.0;
                    for (int k = 0; k < hd; ++k) {
                        const double decayed = sh[(static_cast<size_t>(k) * hd_u) + v] * g_exp;
                        sh[(static_cast<size_t>(k) * hd_u) + v] = decayed;
                        kv += decayed * k_vec[k];
                    }
                    const double vt = static_cast<double>(__bfloat162float(mixed_qkv[v_off + v]));
                    const double delta = (vt - kv) * beta;
                    for (int k = 0; k < hd; ++k) {
                        sh[(static_cast<size_t>(k) * hd_u) + v] += k_vec[k] * delta;
                    }
                }
            }
        }
    }
    return states;
}

void expect_parity(std::span<const double> ref, std::span<const double> got, double max_rel_l2,
                   double min_cos, std::string_view label) {
    const std::array<uint64_t, 1> shape{static_cast<uint64_t>(ref.size())};
    const Tolerances tol{
        .max_abs_err = 1.0e9,
        .max_rel_l2_err = max_rel_l2,
        .min_cosine_similarity = min_cos,
    };
    const CompareReport rep = compare_tensors(ref, got, shape, tol);
    EXPECT_TRUE(rep.passed) << label << ": " << rep.error << " (rel_l2=" << rep.metrics.rel_l2_err
                            << ", cos=" << rep.metrics.cosine_similarity
                            << ", max_abs=" << rep.metrics.max_abs_err << ")";
}

void run_single_seq_golden_check(const GoldenPackage& pkg, std::string_view prefix, int t_len,
                                 GdnGate gate) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    cfg.gate = gate;
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    const std::string p(prefix);
    const auto h_a = read_bf16(pkg, p + ".a");
    const auto h_b = read_bf16(pkg, p + ".b");
    const auto h_a_log = read_f32(pkg, p + ".a_log");
    const auto h_dt_bias = read_f32(pkg, p + ".dt_bias");
    const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, p + ".qkv"));
    const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, p + ".z"));
    const DevBuf<__nv_bfloat16> d_a(h_a);
    const DevBuf<__nv_bfloat16> d_b(h_b);
    const DevBuf<__nv_bfloat16> d_conv_w(read_bf16(pkg, p + ".conv_w"));
    const DevBuf<float> d_a_log(h_a_log);
    const DevBuf<float> d_dt_bias(h_dt_bias);
    const DevBuf<__nv_bfloat16> d_norm_w(read_bf16(pkg, p + ".norm_w"));

    const auto conv_ref = read_f64(pkg, p + ".conv_out_ref");
    const auto out_ref = read_f64(pkg, p + ".out_ref_f32");
    const auto state_ref = read_f64(pkg, p + ".final_state_ref");
    const auto fconv_ref = read_f64(pkg, p + ".final_conv_ref");

    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(t_len) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(t_len) * geom.value_dim);
    DevBuf<float> d_state(geom.state_elems_per_layer);
    DevBuf<float> d_fconv(geom.conv_history_elems_per_layer);
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, t_len, 1, false);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

    // 1. Standalone gdn_conv4_prefill + gdn_recurrence_chunked.
    fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);
    fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_conv_w.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.final_conv_state = d_fconv.ptr;
    cp.total_tokens = t_len;
    cp.num_seqs = 1;
    cp.cfg = cfg;
    ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_mixed.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_a_log.ptr;
    rp.dt_bias = d_dt_bias.ptr;
    rp.norm_w = d_norm_w.ptr;
    rp.out = d_out.ptr;
    rp.final_state = d_state.ptr;
    rp.total_tokens = t_len;
    rp.num_seqs = 1;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    const auto mixed_host = d_mixed.download(stream.handle);
    expect_parity(conv_ref, bf16_to_f64(mixed_host), 5.0e-3, 0.9999, p + " standalone conv_out");
    expect_parity(fconv_ref, f32_to_f64(d_fconv.download(stream.handle)), 1.0e-4, 0.99999,
                  p + " standalone final_conv");
    expect_parity(out_ref, bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                  p + " standalone out");
    const std::array<int32_t, 2> single_cu{0, t_len};
    const auto bf16_in_state_ref = fp64_state_from_bf16_mixed_qkv(mixed_host, h_a, h_b, h_a_log,
                                                                  h_dt_bias, single_cu, cfg, geom);
    expect_parity(
        bf16_in_state_ref,
        transpose_vk_to_kv_f64(d_state.download(stream.handle), 1, cfg.n_v_heads, cfg.head_k_dim),
        1.0e-4, 0.99999, p + " standalone final_state (vs FP64 on BF16 mixed_qkv)");

    // 2. Gate C fused conv4 + recurrence path (conv_w != nullptr).
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);
    fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

    rp.mixed_qkv = d_qkv.ptr;
    rp.conv_w = d_conv_w.ptr;
    rp.final_conv_state = d_fconv.ptr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    expect_parity(fconv_ref, f32_to_f64(d_fconv.download(stream.handle)), 1.0e-4, 0.99999,
                  p + " fused final_conv");
    expect_parity(out_ref, bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                  p + " fused out");
    expect_parity(
        state_ref,
        transpose_vk_to_kv_f64(d_state.download(stream.handle), 1, cfg.n_v_heads, cfg.head_k_dim),
        1.0e-4, 0.99999, p + " fused final_state");

    // 3. Transient mode: final_state and final_conv_state are ignored (sentinel untouched).
    const size_t sc_tr = gdn_prefill_scratch_bytes(cfg, t_len, 1, true);
    DevBuf<uint32_t> d_scratch_tr((sc_tr + 3U) / 4U);
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);
    fill_f32_sentinel(d_scratch_tr.ptr, d_scratch_tr.count, stream.handle);

    rp.transient_mode = true;
    rp.scratch = d_scratch_tr.ptr;
    rp.scratch_bytes = sc_tr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    expect_parity(out_ref, bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                  p + " transient out");
    const auto untouched_state = d_state.download(stream.handle);
    const auto untouched_conv = d_fconv.download(stream.handle);
    for (float f : untouched_state) {
        uint32_t bits = 0U;
        std::memcpy(&bits, &f, sizeof(bits));
        ASSERT_EQ(bits, kF32SentinelBits);
    }
    for (float f : untouched_conv) {
        uint32_t bits = 0U;
        std::memcpy(&bits, &f, sizeof(bits));
        ASSERT_EQ(bits, kF32SentinelBits);
    }
}

TEST(GdnPrefillGpu, SiluSeqStandaloneFusedAndTransientParity) {
    const GoldenPackage pkg = open_golden("phase11_gdn_ref");
    ASSERT_FALSE(HasFailure());
    run_single_seq_golden_check(pkg, "gdn_silu_seq", 73, GdnGate::Silu);
}

TEST(GdnPrefillGpu, SigmoidSeqStandaloneFusedAndTransientParity) {
    const GoldenPackage pkg = open_golden("phase11_gdn_ref");
    ASSERT_FALSE(HasFailure());
    run_single_seq_golden_check(pkg, "gdn_sigmoid_seq", 67, GdnGate::Sigmoid);
}

TEST(GdnPrefillGpu, VarlenSeparateParityAndPerturbationInvariance) {
    const GoldenPackage pkg = open_golden("phase11_gdn_ref");
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    const auto cu = read_i32(pkg, "gdn_varlen_sep.cu_seqlens");
    const int total_tokens = cu.back();
    const int num_seqs = static_cast<int>(cu.size()) - 1;
    ASSERT_EQ(total_tokens, 69);
    ASSERT_EQ(num_seqs, 3);

    auto h_qkv = read_bf16(pkg, "gdn_varlen_sep.qkv");
    const auto h_a = read_bf16(pkg, "gdn_varlen_sep.a");
    const auto h_b = read_bf16(pkg, "gdn_varlen_sep.b");
    const auto h_a_log = read_f32(pkg, "gdn_varlen_sep.a_log");
    const auto h_dt_bias = read_f32(pkg, "gdn_varlen_sep.dt_bias");
    const DevBuf<__nv_bfloat16> d_qkv(h_qkv);
    const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "gdn_varlen_sep.z"));
    const DevBuf<__nv_bfloat16> d_a(h_a);
    const DevBuf<__nv_bfloat16> d_b(h_b);
    const DevBuf<__nv_bfloat16> d_conv_w(read_bf16(pkg, "gdn_varlen_sep.conv_w"));
    const DevBuf<float> d_a_log(h_a_log);
    const DevBuf<float> d_dt_bias(h_dt_bias);
    const DevBuf<__nv_bfloat16> d_norm_w(read_bf16(pkg, "gdn_varlen_sep.norm_w"));
    const DevBuf<int32_t> d_cu(cu);

    const auto conv_ref = read_f64(pkg, "gdn_varlen_sep.conv_out_ref");
    const auto out_ref = read_f64(pkg, "gdn_varlen_sep.out_ref_f32");
    const auto state_ref = read_f64(pkg, "gdn_varlen_sep.final_state_ref");
    const auto fconv_ref = read_f64(pkg, "gdn_varlen_sep.final_conv_ref");

    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(total_tokens) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(total_tokens) * geom.value_dim);
    DevBuf<float> d_state(static_cast<size_t>(num_seqs) * geom.state_elems_per_layer);
    DevBuf<float> d_fconv(static_cast<size_t>(num_seqs) * geom.conv_history_elems_per_layer);
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, total_tokens, num_seqs, false);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

    // Standalone conv4 + recurrence.
    fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);
    fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_conv_w.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.final_conv_state = d_fconv.ptr;
    cp.d_cu_seqlens = d_cu.ptr;
    cp.total_tokens = total_tokens;
    cp.num_seqs = num_seqs;
    cp.cfg = cfg;
    ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_mixed.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_a_log.ptr;
    rp.dt_bias = d_dt_bias.ptr;
    rp.norm_w = d_norm_w.ptr;
    rp.out = d_out.ptr;
    rp.final_state = d_state.ptr;
    rp.d_cu_seqlens = d_cu.ptr;
    rp.total_tokens = total_tokens;
    rp.num_seqs = num_seqs;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    const auto mixed_host = d_mixed.download(stream.handle);
    expect_parity(conv_ref, bf16_to_f64(mixed_host), 5.0e-3, 0.9999, "varlen standalone conv");
    expect_parity(fconv_ref, f32_to_f64(d_fconv.download(stream.handle)), 1.0e-4, 0.99999,
                  "varlen standalone final_conv");
    expect_parity(out_ref, bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                  "varlen standalone out");
    const auto bf16_varlen_state_ref =
        fp64_state_from_bf16_mixed_qkv(mixed_host, h_a, h_b, h_a_log, h_dt_bias, cu, cfg, geom);
    expect_parity(bf16_varlen_state_ref,
                  transpose_vk_to_kv_f64(d_state.download(stream.handle), num_seqs, cfg.n_v_heads,
                                         cfg.head_k_dim),
                  1.0e-4, 0.99999, "varlen standalone final_state (vs FP64 on BF16 mixed_qkv)");

    // Fused conv4 + recurrence baseline.
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);
    rp.mixed_qkv = d_qkv.ptr;
    rp.conv_w = d_conv_w.ptr;
    rp.final_conv_state = d_fconv.ptr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    const auto base_out = d_out.download(stream.handle);
    const auto base_state = d_state.download(stream.handle);
    const auto base_fconv = d_fconv.download(stream.handle);
    expect_parity(out_ref, bf16_to_f64(base_out), 5.0e-3, 0.9999, "varlen fused out");
    expect_parity(state_ref,
                  transpose_vk_to_kv_f64(base_state, num_seqs, cfg.n_v_heads, cfg.head_k_dim),
                  1.0e-4, 0.99999, "varlen fused final_state");
    expect_parity(fconv_ref, f32_to_f64(base_fconv), 1.0e-4, 0.99999, "varlen fused final_conv");

    // Causal perturbation: mutate future token t=7 inside seq 0 -> tokens 0..6 bit-identical,
    // and seq 1 & seq 2 completely bit-identical.
    auto mut_future_qkv = h_qkv;
    for (int c = 0; c < geom.conv_dim; ++c) {
        mut_future_qkv[(7U * static_cast<size_t>(geom.conv_dim)) + c] = __float2bfloat16_rn(3.25F);
    }
    const DevBuf<__nv_bfloat16> d_mut_future(mut_future_qkv);
    rp.mixed_qkv = d_mut_future.ptr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);
    const auto fut_out = d_out.download(stream.handle);
    EXPECT_EQ(std::memcmp(base_out.data(), fut_out.data(),
                          7U * static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16)),
              0);
    EXPECT_NE(std::memcmp(base_out.data() + (7U * geom.value_dim),
                          fut_out.data() + (7U * geom.value_dim),
                          static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(base_out.data() + (static_cast<size_t>(cu[1]) * geom.value_dim),
                          fut_out.data() + (static_cast<size_t>(cu[1]) * geom.value_dim),
                          static_cast<size_t>(total_tokens - cu[1]) * geom.value_dim *
                              sizeof(__nv_bfloat16)),
              0);

    // Cross-sequence isolation: mutate seq 1 [cu[1], cu[2]) -> seq 0 & seq 2 bit-exact.
    auto mut_seq1_qkv = h_qkv;
    for (int t = cu[1]; t < cu[2]; ++t) {
        for (int c = 0; c < geom.conv_dim; ++c) {
            mut_seq1_qkv[(static_cast<size_t>(t) * geom.conv_dim) + c] = __float2bfloat16_rn(-2.5F);
        }
    }
    const DevBuf<__nv_bfloat16> d_mut_seq1(mut_seq1_qkv);
    rp.mixed_qkv = d_mut_seq1.ptr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);
    const auto s1_out = d_out.download(stream.handle);
    const auto s1_state = d_state.download(stream.handle);
    const auto s1_fconv = d_fconv.download(stream.handle);

    EXPECT_EQ(std::memcmp(base_out.data(), s1_out.data(),
                          static_cast<size_t>(cu[1]) * geom.value_dim * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(base_out.data() + (static_cast<size_t>(cu[2]) * geom.value_dim),
                          s1_out.data() + (static_cast<size_t>(cu[2]) * geom.value_dim),
                          static_cast<size_t>(total_tokens - cu[2]) * geom.value_dim *
                              sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(base_state.data(), s1_state.data(), geom.state_bytes_per_layer), 0);
    EXPECT_EQ(std::memcmp(base_state.data() + (2U * geom.state_elems_per_layer),
                          s1_state.data() + (2U * geom.state_elems_per_layer),
                          geom.state_bytes_per_layer),
              0);
    EXPECT_EQ(std::memcmp(base_fconv.data(), s1_fconv.data(), geom.conv_history_bytes_per_layer),
              0);
    EXPECT_EQ(std::memcmp(base_fconv.data() + (2U * geom.conv_history_elems_per_layer),
                          s1_fconv.data() + (2U * geom.conv_history_elems_per_layer),
                          geom.conv_history_bytes_per_layer),
              0);
}

TEST(GdnPrefillGpu, IsolatedForkParityAndPerturbationInvariance) {
    const GoldenPackage pkg = open_golden("phase11_gdn_ref");
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    const auto segs = read_i32(pkg, "gdn_isolated_fork.segments");
    const auto prev_idx = read_i32(pkg, "gdn_isolated_fork.prev_idx");
    ASSERT_EQ(segs.size(), 4U);
    const int state_len = segs[0];
    int total_tokens = 0;
    for (int s : segs) {
        total_tokens += s;
    }
    const int q_tokens = total_tokens - state_len;
    const int num_q = static_cast<int>(segs.size()) - 1;

    std::vector<int32_t> cu_q_local(static_cast<size_t>(num_q) + 1U, 0);
    std::vector<int32_t> cu_q_global(static_cast<size_t>(num_q) + 1U, state_len);
    for (int i = 0; i < num_q; ++i) {
        cu_q_local[static_cast<size_t>(i) + 1U] = cu_q_local[static_cast<size_t>(i)] + segs[i + 1];
        cu_q_global[static_cast<size_t>(i) + 1U] =
            cu_q_global[static_cast<size_t>(i)] + segs[i + 1];
    }
    const std::vector<int32_t> init_idx(static_cast<size_t>(num_q), 0);

    auto h_qkv = read_bf16(pkg, "gdn_isolated_fork.qkv");
    const auto h_a = read_bf16(pkg, "gdn_isolated_fork.a");
    const auto h_b = read_bf16(pkg, "gdn_isolated_fork.b");
    const auto h_a_log = read_f32(pkg, "gdn_isolated_fork.a_log");
    const auto h_dt_bias = read_f32(pkg, "gdn_isolated_fork.dt_bias");
    const DevBuf<__nv_bfloat16> d_qkv(h_qkv);
    const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "gdn_isolated_fork.z"));
    const DevBuf<__nv_bfloat16> d_a(h_a);
    const DevBuf<__nv_bfloat16> d_b(h_b);
    const DevBuf<__nv_bfloat16> d_conv_w(read_bf16(pkg, "gdn_isolated_fork.conv_w"));
    const DevBuf<float> d_a_log(h_a_log);
    const DevBuf<float> d_dt_bias(h_dt_bias);
    const DevBuf<__nv_bfloat16> d_norm_w(read_bf16(pkg, "gdn_isolated_fork.norm_w"));
    const DevBuf<int32_t> d_prev(prev_idx);
    const DevBuf<int32_t> d_cu_q_local(cu_q_local);
    const DevBuf<int32_t> d_cu_q_global(cu_q_global);
    const DevBuf<int32_t> d_init_idx(init_idx);

    const auto conv_ref = read_f64(pkg, "gdn_isolated_fork.conv_out_ref");
    const auto out_ref = read_f64(pkg, "gdn_isolated_fork.out_ref_f32");
    const auto state_ref = read_f64(pkg, "gdn_isolated_fork.state_final_ref");
    const auto sconv_ref = read_f64(pkg, "gdn_isolated_fork.state_conv_ref");

    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(total_tokens) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(total_tokens) * geom.value_dim);
    DevBuf<float> d_state(geom.state_elems_per_layer);
    DevBuf<float> d_sconv(geom.conv_history_elems_per_layer);
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, total_tokens, num_q, true);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

    // Path A: standalone gdn_conv4_prefill(prev_idx) + 2-phase recurrence (STATE -> Q blocks).
    fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_sconv.ptr, d_sconv.count, stream.handle);

    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_conv_w.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.d_prev_idx = d_prev.ptr;
    cp.total_tokens = total_tokens;
    cp.num_seqs = 1;
    cp.cfg = cfg;
    ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);
    const auto mixed_host = d_mixed.download(stream.handle);
    expect_parity(conv_ref, bf16_to_f64(mixed_host), 5.0e-3, 0.9999,
                  "isolated standalone prev_idx conv_out");

    GdnRecurrenceChunkedParams rp_state{};
    rp_state.mixed_qkv = d_mixed.ptr;
    rp_state.z = d_z.ptr;
    rp_state.a = d_a.ptr;
    rp_state.b = d_b.ptr;
    rp_state.a_log = d_a_log.ptr;
    rp_state.dt_bias = d_dt_bias.ptr;
    rp_state.norm_w = d_norm_w.ptr;
    rp_state.out = d_out.ptr;
    rp_state.final_state = d_state.ptr;
    rp_state.total_tokens = state_len;
    rp_state.num_seqs = 1;
    rp_state.scratch = d_scratch.ptr;
    rp_state.scratch_bytes = sc_bytes;
    rp_state.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp_state, stream.handle), WARP_OK);

    GdnRecurrenceChunkedParams rp_q{};
    rp_q.mixed_qkv = d_mixed.ptr + (static_cast<size_t>(state_len) * geom.conv_dim);
    rp_q.z = d_z.ptr + (static_cast<size_t>(state_len) * geom.value_dim);
    rp_q.a = d_a.ptr + (static_cast<size_t>(state_len) * cfg.n_v_heads);
    rp_q.b = d_b.ptr + (static_cast<size_t>(state_len) * cfg.n_v_heads);
    rp_q.a_log = d_a_log.ptr;
    rp_q.dt_bias = d_dt_bias.ptr;
    rp_q.norm_w = d_norm_w.ptr;
    rp_q.out = d_out.ptr + (static_cast<size_t>(state_len) * geom.value_dim);
    rp_q.initial_state = d_state.ptr;
    rp_q.d_cu_seqlens = d_cu_q_local.ptr;
    rp_q.d_initial_state_idx = d_init_idx.ptr;
    rp_q.total_tokens = q_tokens;
    rp_q.num_seqs = num_q;
    rp_q.transient_mode = true;
    rp_q.scratch = d_scratch.ptr;
    rp_q.scratch_bytes = sc_bytes;
    rp_q.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp_q, stream.handle), WARP_OK);

    const std::array<int32_t, 2> state_cu{0, state_len};
    const auto bf16_iso_state_ref = fp64_state_from_bf16_mixed_qkv(mixed_host, h_a, h_b, h_a_log,
                                                                   h_dt_bias, state_cu, cfg, geom);
    expect_parity(
        bf16_iso_state_ref,
        transpose_vk_to_kv_f64(d_state.download(stream.handle), 1, cfg.n_v_heads, cfg.head_k_dim),
        1.0e-4, 0.99999, "isolated standalone state_final (vs FP64 on BF16 mixed_qkv)");
    expect_parity(out_ref, bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                  "isolated standalone out");

    // Path B: Gate C fused conv4 + prev_idx (zero intermediate mixed_qkv).
    auto run_fused_isolated = [&](const __nv_bfloat16* qkv_dev) {
        fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
        fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
        fill_f32_sentinel(d_sconv.ptr, d_sconv.count, stream.handle);

        GdnRecurrenceChunkedParams fs{};
        fs.mixed_qkv = qkv_dev;
        fs.z = d_z.ptr;
        fs.a = d_a.ptr;
        fs.b = d_b.ptr;
        fs.a_log = d_a_log.ptr;
        fs.dt_bias = d_dt_bias.ptr;
        fs.norm_w = d_norm_w.ptr;
        fs.out = d_out.ptr;
        fs.final_state = d_state.ptr;
        fs.conv_w = d_conv_w.ptr;
        fs.final_conv_state = d_sconv.ptr;
        fs.total_tokens = state_len;
        fs.num_seqs = 1;
        fs.scratch = d_scratch.ptr;
        fs.scratch_bytes = sc_bytes;
        fs.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(fs, stream.handle), WARP_OK);

        GdnRecurrenceChunkedParams fq{};
        fq.mixed_qkv = qkv_dev;
        fq.z = d_z.ptr;
        fq.a = d_a.ptr;
        fq.b = d_b.ptr;
        fq.a_log = d_a_log.ptr;
        fq.dt_bias = d_dt_bias.ptr;
        fq.norm_w = d_norm_w.ptr;
        fq.out = d_out.ptr;
        fq.initial_state = d_state.ptr;
        fq.d_cu_seqlens = d_cu_q_global.ptr;
        fq.d_initial_state_idx = d_init_idx.ptr;
        fq.conv_w = d_conv_w.ptr;
        fq.d_prev_idx = d_prev.ptr;
        fq.total_tokens = total_tokens;
        fq.num_seqs = num_q;
        fq.transient_mode = true;
        fq.scratch = d_scratch.ptr;
        fq.scratch_bytes = sc_bytes;
        fq.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(fq, stream.handle), WARP_OK);
    };

    ASSERT_NO_FATAL_FAILURE(run_fused_isolated(d_qkv.ptr));
    const auto base_out = d_out.download(stream.handle);
    const auto base_state = d_state.download(stream.handle);
    const auto base_sconv = d_sconv.download(stream.handle);

    expect_parity(out_ref, bf16_to_f64(base_out), 5.0e-3, 0.9999, "isolated fused out");
    expect_parity(state_ref, transpose_vk_to_kv_f64(base_state, 1, cfg.n_v_heads, cfg.head_k_dim),
                  1.0e-4, 0.99999, "isolated fused state_final");
    expect_parity(sconv_ref, f32_to_f64(base_sconv), 1.0e-4, 0.99999, "isolated fused state_conv");

    // Perturbation invariance: mutate question 1 [cu_q_global[1], cu_q_global[2]) -> STATE,
    // question 0, and question 2 (incl. first 3 conv4 tokens!) remain bit-identical.
    auto mut_q1 = h_qkv;
    for (int t = cu_q_global[1]; t < cu_q_global[2]; ++t) {
        for (int c = 0; c < geom.conv_dim; ++c) {
            mut_q1[(static_cast<size_t>(t) * geom.conv_dim) + c] = __float2bfloat16_rn(4.5F);
        }
    }
    const DevBuf<__nv_bfloat16> d_mut_q1(mut_q1);
    ASSERT_NO_FATAL_FAILURE(run_fused_isolated(d_mut_q1.ptr));
    const auto mut_out = d_out.download(stream.handle);
    const auto mut_state = d_state.download(stream.handle);

    EXPECT_EQ(std::memcmp(base_state.data(), mut_state.data(), geom.state_bytes_per_layer), 0);
    // STATE + Q0 ([0, cu_q_global[1])) untouched:
    EXPECT_EQ(
        std::memcmp(base_out.data(), mut_out.data(),
                    static_cast<size_t>(cu_q_global[1]) * geom.value_dim * sizeof(__nv_bfloat16)),
        0);
    // Q1 changed:
    EXPECT_NE(std::memcmp(base_out.data() + (static_cast<size_t>(cu_q_global[1]) * geom.value_dim),
                          mut_out.data() + (static_cast<size_t>(cu_q_global[1]) * geom.value_dim),
                          static_cast<size_t>(cu_q_global[2] - cu_q_global[1]) * geom.value_dim *
                              sizeof(__nv_bfloat16)),
              0);
    // Q2 ([cu_q_global[2], total_tokens)) untouched (including its first 3 conv4 tokens!):
    EXPECT_EQ(std::memcmp(base_out.data() + (static_cast<size_t>(cu_q_global[2]) * geom.value_dim),
                          mut_out.data() + (static_cast<size_t>(cu_q_global[2]) * geom.value_dim),
                          static_cast<size_t>(total_tokens - cu_q_global[2]) * geom.value_dim *
                              sizeof(__nv_bfloat16)),
              0);
}

TEST(GdnPrefillGpu, RealInternalActivationsSeparateAndIsolatedParity) {
    const GoldenPackage pkg = open_golden("phase11_pplx_internal");
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    const DevBuf<__nv_bfloat16> d_conv_w(read_bf16(pkg, "l0.conv1d_weight"));
    const DevBuf<float> d_a_log(read_f32(pkg, "l0.A_log"));
    const DevBuf<float> d_dt_bias(read_f32(pkg, "l0.dt_bias"));
    const DevBuf<__nv_bfloat16> d_norm_w(read_bf16(pkg, "l0.norm_weight"));

    // 1. Real mode="separate" (2 sequences, T=317).
    {
        const auto cu = read_i32(pkg, "sep.cu_seqlens");
        const int t_len = cu.back();
        const int n_seq = static_cast<int>(cu.size()) - 1;
        const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, "sep.l0.in_proj_qkv"));
        const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "sep.l0.in_proj_z"));
        const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, "sep.l0.in_proj_a"));
        const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, "sep.l0.in_proj_b"));
        const DevBuf<int32_t> d_cu(cu);

        DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(t_len) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(t_len) * geom.value_dim);
        const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, t_len, n_seq, true);
        DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

        fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
        fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);

        GdnConv4PrefillParams cp{};
        cp.qkv_in = d_qkv.ptr;
        cp.conv_w = d_conv_w.ptr;
        cp.mixed_qkv_out = d_mixed.ptr;
        cp.d_cu_seqlens = d_cu.ptr;
        cp.total_tokens = t_len;
        cp.num_seqs = n_seq;
        cp.cfg = cfg;
        ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

        expect_parity(read_f64(pkg, "sep.l0.conv_out"),
                      bf16_to_f64(d_mixed.download(stream.handle)), 5.0e-3, 0.9999,
                      "real sep.l0 conv_out");

        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_a_log.ptr;
        rp.dt_bias = d_dt_bias.ptr;
        rp.norm_w = d_norm_w.ptr;
        rp.out = d_out.ptr;
        rp.d_cu_seqlens = d_cu.ptr;
        rp.conv_w = d_conv_w.ptr;
        rp.total_tokens = t_len;
        rp.num_seqs = n_seq;
        rp.transient_mode = true;
        rp.scratch = d_scratch.ptr;
        rp.scratch_bytes = sc_bytes;
        rp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        expect_parity(read_f64(pkg, "sep.l0.gated_norm_out"),
                      bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                      "real sep.l0 gated_norm_out (fused)");
    }

    // 2. Real mode="isolated" (context + 3 questions, T=235).
    {
        const auto segs = read_i32(pkg, "iso.segments");
        const auto prev_idx = read_i32(pkg, "iso.prev_idx");
        const int state_len = segs[0];
        int t_len = 0;
        for (int s : segs) {
            t_len += s;
        }
        const int num_q = static_cast<int>(segs.size()) - 1;
        std::vector<int32_t> cu_q_global(static_cast<size_t>(num_q) + 1U, state_len);
        for (int i = 0; i < num_q; ++i) {
            cu_q_global[static_cast<size_t>(i) + 1U] =
                cu_q_global[static_cast<size_t>(i)] + segs[i + 1];
        }
        const std::vector<int32_t> init_idx(static_cast<size_t>(num_q), 0);

        const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, "iso.l0.in_proj_qkv"));
        const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "iso.l0.in_proj_z"));
        const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, "iso.l0.in_proj_a"));
        const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, "iso.l0.in_proj_b"));
        const DevBuf<int32_t> d_prev(prev_idx);
        const DevBuf<int32_t> d_cu_q_global(cu_q_global);
        const DevBuf<int32_t> d_init_idx(init_idx);

        DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(t_len) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(t_len) * geom.value_dim);
        DevBuf<float> d_state(geom.state_elems_per_layer);
        const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, t_len, num_q, true);
        DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

        fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
        fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
        fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);

        GdnConv4PrefillParams cp{};
        cp.qkv_in = d_qkv.ptr;
        cp.conv_w = d_conv_w.ptr;
        cp.mixed_qkv_out = d_mixed.ptr;
        cp.d_prev_idx = d_prev.ptr;
        cp.total_tokens = t_len;
        cp.num_seqs = 1;
        cp.cfg = cfg;
        ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);
        expect_parity(read_f64(pkg, "iso.l0.conv_out"),
                      bf16_to_f64(d_mixed.download(stream.handle)), 5.0e-3, 0.9999,
                      "real iso.l0 conv_out");

        GdnRecurrenceChunkedParams fs{};
        fs.mixed_qkv = d_qkv.ptr;
        fs.z = d_z.ptr;
        fs.a = d_a.ptr;
        fs.b = d_b.ptr;
        fs.a_log = d_a_log.ptr;
        fs.dt_bias = d_dt_bias.ptr;
        fs.norm_w = d_norm_w.ptr;
        fs.out = d_out.ptr;
        fs.final_state = d_state.ptr;
        fs.conv_w = d_conv_w.ptr;
        fs.total_tokens = state_len;
        fs.num_seqs = 1;
        fs.scratch = d_scratch.ptr;
        fs.scratch_bytes = sc_bytes;
        fs.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(fs, stream.handle), WARP_OK);

        GdnRecurrenceChunkedParams fq{};
        fq.mixed_qkv = d_qkv.ptr;
        fq.z = d_z.ptr;
        fq.a = d_a.ptr;
        fq.b = d_b.ptr;
        fq.a_log = d_a_log.ptr;
        fq.dt_bias = d_dt_bias.ptr;
        fq.norm_w = d_norm_w.ptr;
        fq.out = d_out.ptr;
        fq.initial_state = d_state.ptr;
        fq.d_cu_seqlens = d_cu_q_global.ptr;
        fq.d_initial_state_idx = d_init_idx.ptr;
        fq.conv_w = d_conv_w.ptr;
        fq.d_prev_idx = d_prev.ptr;
        fq.total_tokens = t_len;
        fq.num_seqs = num_q;
        fq.transient_mode = true;
        fq.scratch = d_scratch.ptr;
        fq.scratch_bytes = sc_bytes;
        fq.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(fq, stream.handle), WARP_OK);

        expect_parity(read_f64(pkg, "iso.l0.gated_norm_out"),
                      bf16_to_f64(d_out.download(stream.handle)), 5.0e-3, 0.9999,
                      "real iso.l0 gated_norm_out (fused)");
    }
}

__global__ void synth_gdn_inputs_kernel(__nv_bfloat16* qkv, __nv_bfloat16* z, __nv_bfloat16* a,
                                        __nv_bfloat16* b, int total_tokens, int conv_dim,
                                        int value_dim, int n_v_heads) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t qkv_n = static_cast<size_t>(total_tokens) * conv_dim;
    if (idx < qkv_n) {
        const uint32_t h = static_cast<uint32_t>(idx * 2654435761ULL) ^ 0x9E3779B9U;
        const float u = (static_cast<float>(h & 0xFFFFU) / 32768.0F) - 1.0F;
        qkv[idx] = __float2bfloat16_rn(0.35F * u);
    }
    const size_t z_n = static_cast<size_t>(total_tokens) * value_dim;
    if (idx < z_n) {
        const uint32_t h = static_cast<uint32_t>(idx * 2246822519ULL) ^ 0x85EBCA6BU;
        const float u = (static_cast<float>(h & 0xFFFFU) / 32768.0F) - 1.0F;
        z[idx] = __float2bfloat16_rn(0.8F * u);
    }
    const size_t ab_n = static_cast<size_t>(total_tokens) * n_v_heads;
    if (idx < ab_n) {
        const uint32_t h = static_cast<uint32_t>(idx * 3266489917ULL) ^ 0xC2B2AE35U;
        const float u = (static_cast<float>(h & 0xFFFFU) / 32768.0F) - 1.0F;
        a[idx] = __float2bfloat16_rn(-0.5F + (0.6F * u));
        b[idx] = __float2bfloat16_rn(0.5F * u);
    }
}

__global__ void count_nonfinite_bf16_kernel(const __nv_bfloat16* x, size_t n, uint32_t* bad_count) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    if (idx < n) {
        const float v = __bfloat162float(x[idx]);
        if (!isfinite(v)) {
            atomicAdd(bad_count, 1U);
        }
    }
}

__global__ void count_nonfinite_f32_kernel(const float* x, size_t n, uint32_t* bad_count) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    if (idx < n) {
        if (!isfinite(x[idx])) {
            atomicAdd(bad_count, 1U);
        }
    }
}

void expect_bf16_parity(std::span<const __nv_bfloat16> ref, std::span<const __nv_bfloat16> got,
                        double max_rel_l2, double min_cos, std::string_view label) {
    ASSERT_EQ(ref.size(), got.size()) << label;
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0U; i < ref.size(); ++i) {
        const double r = static_cast<double>(__bfloat162float(ref[i]));
        const double g = static_cast<double>(__bfloat162float(got[i]));
        ASSERT_TRUE(std::isfinite(r) && std::isfinite(g)) << label << " non-finite at idx=" << i;
        const double d = g - r;
        diff_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += r * g;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    const double cos =
        (ref_sq > 0.0 && got_sq > 0.0) ? (dot / (std::sqrt(ref_sq) * std::sqrt(got_sq))) : 1.0;
    EXPECT_LE(rel_l2, max_rel_l2) << label << " rel_l2=" << rel_l2 << " cos=" << cos
                                  << " max_abs=" << max_abs;
    EXPECT_GE(cos, min_cos) << label << " rel_l2=" << rel_l2 << " cos=" << cos
                            << " max_abs=" << max_abs;
}

// Clean-room FP32 step-by-step GDN recurrence oracle (1 warp per (vh, v_quad), zero __shared__
// memory for fast sanitizer verification up to 32K tokens).
__global__ void __launch_bounds__(32)
    ref_step_gdn_f32_kernel(const __nv_bfloat16* qkv, const __nv_bfloat16* conv_w,
                            const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
                            const float* a_log, const float* dt_bias, float* y_pre_f32,
                            float* snap_state_0, int snap_t0, float* snap_state_1, int snap_t1,
                            float* snap_state_2, int snap_t2, float* final_state, int total_tokens,
                            int n_k_heads, int n_v_heads, int key_dim, int value_dim, int conv_dim,
                            float eps) {
    const int vh = static_cast<int>(blockIdx.x);
    const int v_quad = static_cast<int>(blockIdx.y);
    const int v_base = v_quad * 4;
    const int group_size = n_v_heads / n_k_heads;
    const int kh = vh / group_size;
    const int lane = static_cast<int>(threadIdx.x);

    auto warp_sum = [](float x) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x += __shfl_xor_sync(0xFFFFFFFFU, x, off);
        }
        return x;
    };
    auto silu = [](float x) -> float { return x / (1.0F + expf(-x)); };
    auto softplus = [](float x) -> float { return (x > 20.0F) ? x : log1pf(expf(x)); };
    auto sigmoid = [](float x) -> float { return 1.0F / (1.0F + expf(-x)); };

    float wq[4][4];
    float wk[4][4];
    float hq[4][3] = {};
    float hk[4][3] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k_col = lane + (i * 32);
        const int ch_q = (kh * 128) + k_col;
        const int ch_k = key_dim + (kh * 128) + k_col;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            wq[i][tap] = __bfloat162float(conv_w[(static_cast<size_t>(ch_q) * 4U) + tap]);
            wk[i][tap] = __bfloat162float(conv_w[(static_cast<size_t>(ch_k) * 4U) + tap]);
        }
    }

    float wv[4] = {};
    float hv[3] = {};
    const int my_v_ch = (2 * key_dim) + (vh * 128) + v_base + (lane & 3);
    if (lane < 4) {
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            wv[tap] = __bfloat162float(conv_w[(static_cast<size_t>(my_v_ch) * 4U) + tap]);
        }
    }

    const float neg_exp_alog = -expf(a_log[vh]);
    const float dt_bias_v = dt_bias[vh];
    const float q_scale = rsqrtf(128.0F);
    float s[4][4] = {};

    auto dump_state = [&](float* dst) {
        if (dst == nullptr) {
            return;
        }
        float* const head_dst = dst + (static_cast<size_t>(vh) * 128U * 128U);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                head_dst[(static_cast<size_t>(v_base + j) * 128U) + lane + (i * 32)] = s[j][i];
            }
        }
    };

    for (int t = 0; t < total_tokens; ++t) {
        const size_t row = static_cast<size_t>(t) * static_cast<size_t>(conv_dim);
        float q_v[4];
        float k_v[4];
        float q_sq = 0.0F;
        float k_sq = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k_col = lane + (i * 32);
            const float xq = __bfloat162float(qkv[row + (kh * 128) + k_col]);
            const float xk = __bfloat162float(qkv[row + key_dim + (kh * 128) + k_col]);
            const float sq =
                fmaf(xq, wq[i][3],
                     fmaf(hq[i][2], wq[i][2], fmaf(hq[i][1], wq[i][1], hq[i][0] * wq[i][0])));
            const float sk =
                fmaf(xk, wk[i][3],
                     fmaf(hk[i][2], wk[i][2], fmaf(hk[i][1], wk[i][1], hk[i][0] * wk[i][0])));
            hq[i][0] = hq[i][1];
            hq[i][1] = hq[i][2];
            hq[i][2] = xq;
            hk[i][0] = hk[i][1];
            hk[i][1] = hk[i][2];
            hk[i][2] = xk;
            q_v[i] = silu(sq);
            k_v[i] = silu(sk);
            q_sq = fmaf(q_v[i], q_v[i], q_sq);
            k_sq = fmaf(k_v[i], k_v[i], k_sq);
        }
        const float inv_q = rsqrtf(warp_sum(q_sq) + eps) * q_scale;
        const float inv_k = rsqrtf(warp_sum(k_sq) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_v[i] *= inv_q;
            k_v[i] *= inv_k;
        }

        float my_v_val = 0.0F;
        if (lane < 4) {
            const float xv = __bfloat162float(qkv[row + my_v_ch]);
            const float sv = fmaf(xv, wv[3], fmaf(hv[2], wv[2], fmaf(hv[1], wv[1], hv[0] * wv[0])));
            hv[0] = hv[1];
            hv[1] = hv[2];
            hv[2] = xv;
            my_v_val = silu(sv);
        }

        const size_t ab_off = (static_cast<size_t>(t) * static_cast<size_t>(n_v_heads)) + vh;
        const float g_exp =
            expf(neg_exp_alog * softplus(__bfloat162float(a_in[ab_off]) + dt_bias_v));
        const float beta = sigmoid(__bfloat162float(b_in[ab_off]));

        float o_vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v_col = __shfl_sync(0xFFFFFFFFU, my_v_val, j);
            float kv_part = 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv_part = fmaf(s[j][i], k_v[i], kv_part);
            }
            const float kv_col = warp_sum(kv_part);
            const float delta = fmaf(-g_exp, kv_col, v_col) * beta;
            float o_part = 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = fmaf(g_exp, s[j][i], k_v[i] * delta);
                o_part = fmaf(s[j][i], q_v[i], o_part);
            }
            o_vals[j] = warp_sum(o_part);
        }

        if (lane < 4) {
            const size_t y_off =
                (static_cast<size_t>(t) * static_cast<size_t>(value_dim)) + (vh * 128) + v_base;
            y_pre_f32[y_off + lane] = (lane == 0)   ? o_vals[0]
                                      : (lane == 1) ? o_vals[1]
                                      : (lane == 2) ? o_vals[2]
                                                    : o_vals[3];
        }

        if (t + 1 == snap_t0) {
            dump_state(snap_state_0);
        }
        if (t + 1 == snap_t1) {
            dump_state(snap_state_1);
        }
        if (t + 1 == snap_t2) {
            dump_state(snap_state_2);
        }
    }
    dump_state(final_state);
}

__global__ void __launch_bounds__(32)
    ref_norm_gated_bf16_kernel(const float* y_pre_f32, const __nv_bfloat16* z,
                               const __nv_bfloat16* norm_w, __nv_bfloat16* out, int value_dim,
                               float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(value_dim)) + (vh * 128);
    float vals[4];
    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = y_pre_f32[base + lane + (i * 32)];
        sq = fmaf(vals[i], vals[i], sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    const float inv = rsqrtf((sq / 128.0F) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + (i * 32);
        const float gam = __bfloat162float(norm_w[col]);
        const float zv = __bfloat162float(z[base + col]);
        const float gate = zv / (1.0F + expf(-zv));
        out[base + col] = __float2bfloat16_rn(vals[i] * inv * gam * gate);
    }
}

TEST(GdnPrefillGpu, MultiSeqMacroChunkStraddlingParity) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    // cu = {0, 2060, 4120, 4200}:
    //   seq 0: 129 chunks [0, 129)   -> straddles macro 0 -> 1 (reads carry_in[1] in macro 1)
    //   seq 1: 129 chunks [129, 258) -> concurrently writes carry_out[0] in macro 1 -> macro 2!
    //   seq 2:   5 chunks [258, 263) -> lives in macro 2
    const std::vector<int32_t> cu{0, 2060, 4120, 4200};
    constexpr int kTotal = 4200;
    constexpr int kSeqs = 3;

    DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kTotal) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kTotal) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kTotal) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kTotal) * cfg.n_v_heads);
    const DevBuf<int32_t> d_cu(cu);

    std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(geom.conv_dim) * 4U);
    for (int c = 0; c < geom.conv_dim; ++c) {
        h_conv_w[(static_cast<size_t>(c) * 4U) + 0U] = __float2bfloat16_rn(0.12F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 1U] = __float2bfloat16_rn(-0.18F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 2U] = __float2bfloat16_rn(0.22F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 3U] = __float2bfloat16_rn(0.72F);
    }
    const DevBuf<__nv_bfloat16> d_conv_w(h_conv_w);
    const DevBuf<float> d_a_log(std::vector<float>(cfg.n_v_heads, -1.6F));
    const DevBuf<float> d_dt_bias(std::vector<float>(cfg.n_v_heads, -0.4F));
    const DevBuf<__nv_bfloat16> d_norm_w(
        std::vector<__nv_bfloat16>(cfg.head_v_dim, __float2bfloat16_rn(1.05F)));

    const size_t total_qkv = static_cast<size_t>(kTotal) * geom.conv_dim;
    synth_gdn_inputs_kernel<<<static_cast<uint32_t>((total_qkv + 255U) / 256U), 256U, 0U,
                              stream.handle>>>(d_qkv.ptr, d_z.ptr, d_a.ptr, d_b.ptr, kTotal,
                                               geom.conv_dim, geom.value_dim, cfg.n_v_heads);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kTotal, kSeqs, false);
    ASSERT_GT(sc_bytes, 0U);
    ASSERT_LT(sc_bytes, kVaScratchCeilingBytes);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);

    // 1. Multi-sequence fused conv4 + recurrence.
    DevBuf<__nv_bfloat16> d_out_fused(static_cast<size_t>(kTotal) * geom.value_dim);
    DevBuf<float> d_state_fused(static_cast<size_t>(kSeqs) * geom.state_elems_per_layer);
    DevBuf<float> d_fconv_fused(static_cast<size_t>(kSeqs) * geom.conv_history_elems_per_layer);
    fill_bf16_sentinel(d_out_fused.ptr, d_out_fused.count, stream.handle);
    fill_f32_sentinel(d_state_fused.ptr, d_state_fused.count, stream.handle);
    fill_f32_sentinel(d_fconv_fused.ptr, d_fconv_fused.count, stream.handle);
    fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_qkv.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_a_log.ptr;
    rp.dt_bias = d_dt_bias.ptr;
    rp.norm_w = d_norm_w.ptr;
    rp.out = d_out_fused.ptr;
    rp.final_state = d_state_fused.ptr;
    rp.d_cu_seqlens = d_cu.ptr;
    rp.conv_w = d_conv_w.ptr;
    rp.final_conv_state = d_fconv_fused.ptr;
    rp.total_tokens = kTotal;
    rp.num_seqs = kSeqs;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    // 2. Multi-sequence standalone conv4 + recurrence.
    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kTotal) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_out_stand(static_cast<size_t>(kTotal) * geom.value_dim);
    DevBuf<float> d_state_stand(static_cast<size_t>(kSeqs) * geom.state_elems_per_layer);
    DevBuf<float> d_fconv_stand(static_cast<size_t>(kSeqs) * geom.conv_history_elems_per_layer);
    fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
    fill_bf16_sentinel(d_out_stand.ptr, d_out_stand.count, stream.handle);
    fill_f32_sentinel(d_state_stand.ptr, d_state_stand.count, stream.handle);
    fill_f32_sentinel(d_fconv_stand.ptr, d_fconv_stand.count, stream.handle);
    fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_conv_w.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.final_conv_state = d_fconv_stand.ptr;
    cp.d_cu_seqlens = d_cu.ptr;
    cp.total_tokens = kTotal;
    cp.num_seqs = kSeqs;
    cp.cfg = cfg;
    ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

    rp.mixed_qkv = d_mixed.ptr;
    rp.conv_w = nullptr;
    rp.final_conv_state = nullptr;
    rp.out = d_out_stand.ptr;
    rp.final_state = d_state_stand.ptr;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    const auto multi_fused_out = d_out_fused.download(stream.handle);
    const auto multi_fused_state = d_state_fused.download(stream.handle);
    const auto multi_fused_conv = d_fconv_fused.download(stream.handle);
    const auto multi_stand_out = d_out_stand.download(stream.handle);
    const auto multi_stand_state = d_state_stand.download(stream.handle);
    const auto multi_stand_conv = d_fconv_stand.download(stream.handle);

    EXPECT_EQ(std::memcmp(multi_fused_conv.data(), multi_stand_conv.data(),
                          multi_fused_conv.size() * sizeof(float)),
              0);

    // 3. Per-sequence single-seq runs (both fused and standalone) must match bit-for-bit!
    for (int s = 0; s < kSeqs; ++s) {
        const int beg = cu[static_cast<size_t>(s)];
        const int len = cu[static_cast<size_t>(s) + 1U] - beg;
        const size_t s_sc = gdn_prefill_scratch_bytes(cfg, len, 1, false);

        DevBuf<__nv_bfloat16> d_s_out(static_cast<size_t>(len) * geom.value_dim);
        DevBuf<float> d_s_state(geom.state_elems_per_layer);
        DevBuf<float> d_s_fconv(geom.conv_history_elems_per_layer);
        fill_bf16_sentinel(d_s_out.ptr, d_s_out.count, stream.handle);
        fill_f32_sentinel(d_s_state.ptr, d_s_state.count, stream.handle);
        fill_f32_sentinel(d_s_fconv.ptr, d_s_fconv.count, stream.handle);
        fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

        GdnRecurrenceChunkedParams srp{};
        srp.mixed_qkv = d_qkv.ptr + (static_cast<size_t>(beg) * geom.conv_dim);
        srp.z = d_z.ptr + (static_cast<size_t>(beg) * geom.value_dim);
        srp.a = d_a.ptr + (static_cast<size_t>(beg) * cfg.n_v_heads);
        srp.b = d_b.ptr + (static_cast<size_t>(beg) * cfg.n_v_heads);
        srp.a_log = d_a_log.ptr;
        srp.dt_bias = d_dt_bias.ptr;
        srp.norm_w = d_norm_w.ptr;
        srp.out = d_s_out.ptr;
        srp.final_state = d_s_state.ptr;
        srp.conv_w = d_conv_w.ptr;
        srp.final_conv_state = d_s_fconv.ptr;
        srp.total_tokens = len;
        srp.num_seqs = 1;
        srp.scratch = d_scratch.ptr;
        srp.scratch_bytes = s_sc;
        srp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(srp, stream.handle), WARP_OK);

        const auto single_fused_out = d_s_out.download(stream.handle);
        const auto single_fused_state = d_s_state.download(stream.handle);
        const auto single_fused_conv = d_s_fconv.download(stream.handle);
        EXPECT_EQ(std::memcmp(single_fused_out.data(),
                              multi_fused_out.data() + (static_cast<size_t>(beg) * geom.value_dim),
                              static_cast<size_t>(len) * geom.value_dim * sizeof(__nv_bfloat16)),
                  0)
            << "multi vs single fused out mismatch on seq " << s;
        EXPECT_EQ(std::memcmp(single_fused_state.data(),
                              multi_fused_state.data() +
                                  (static_cast<size_t>(s) * geom.state_elems_per_layer),
                              geom.state_bytes_per_layer),
                  0)
            << "multi vs single fused state mismatch on seq " << s;
        EXPECT_EQ(std::memcmp(single_fused_conv.data(),
                              multi_fused_conv.data() +
                                  (static_cast<size_t>(s) * geom.conv_history_elems_per_layer),
                              geom.conv_history_bytes_per_layer),
                  0)
            << "multi vs single fused conv mismatch on seq " << s;

        DevBuf<__nv_bfloat16> d_s_mixed(static_cast<size_t>(len) * geom.conv_dim);
        fill_bf16_sentinel(d_s_mixed.ptr, d_s_mixed.count, stream.handle);
        fill_bf16_sentinel(d_s_out.ptr, d_s_out.count, stream.handle);
        fill_f32_sentinel(d_s_state.ptr, d_s_state.count, stream.handle);
        fill_f32_sentinel(d_s_fconv.ptr, d_s_fconv.count, stream.handle);
        fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

        GdnConv4PrefillParams scp{};
        scp.qkv_in = d_qkv.ptr + (static_cast<size_t>(beg) * geom.conv_dim);
        scp.conv_w = d_conv_w.ptr;
        scp.mixed_qkv_out = d_s_mixed.ptr;
        scp.final_conv_state = d_s_fconv.ptr;
        scp.total_tokens = len;
        scp.num_seqs = 1;
        scp.cfg = cfg;
        ASSERT_EQ(gdn_conv4_prefill(scp, stream.handle), WARP_OK);

        srp.mixed_qkv = d_s_mixed.ptr;
        srp.conv_w = nullptr;
        srp.final_conv_state = nullptr;
        ASSERT_EQ(gdn_recurrence_chunked(srp, stream.handle), WARP_OK);

        const auto single_stand_out = d_s_out.download(stream.handle);
        const auto single_stand_state = d_s_state.download(stream.handle);
        const auto single_stand_conv = d_s_fconv.download(stream.handle);
        EXPECT_EQ(std::memcmp(single_stand_out.data(),
                              multi_stand_out.data() + (static_cast<size_t>(beg) * geom.value_dim),
                              static_cast<size_t>(len) * geom.value_dim * sizeof(__nv_bfloat16)),
                  0)
            << "multi vs single standalone out mismatch on seq " << s;
        EXPECT_EQ(std::memcmp(single_stand_state.data(),
                              multi_stand_state.data() +
                                  (static_cast<size_t>(s) * geom.state_elems_per_layer),
                              geom.state_bytes_per_layer),
                  0)
            << "multi vs single standalone state mismatch on seq " << s;
        EXPECT_EQ(std::memcmp(single_stand_conv.data(),
                              multi_stand_conv.data() +
                                  (static_cast<size_t>(s) * geom.conv_history_elems_per_layer),
                              geom.conv_history_bytes_per_layer),
                  0)
            << "multi vs single standalone conv mismatch on seq " << s;
    }

    // 4. Clean-room FP32 step-by-step reference across all 3 sequences (0 SMEM -> racecheck-fast),
    //    plus direct sequential gdn_step_decode cross-check on seq 2 (len = 80).
    DevBuf<float> d_ref_y_pre(static_cast<size_t>(kTotal) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_ref_out(static_cast<size_t>(kTotal) * geom.value_dim);
    DevBuf<float> d_ref_states(static_cast<size_t>(kSeqs) * geom.state_elems_per_layer);
    for (int s = 0; s < kSeqs; ++s) {
        const int beg = cu[static_cast<size_t>(s)];
        const int len = cu[static_cast<size_t>(s) + 1U] - beg;
        ref_step_gdn_f32_kernel<<<dim3(static_cast<uint32_t>(cfg.n_v_heads), 32U), 32U, 0U,
                                  stream.handle>>>(
            d_qkv.ptr + (static_cast<size_t>(beg) * geom.conv_dim), d_conv_w.ptr,
            d_a.ptr + (static_cast<size_t>(beg) * cfg.n_v_heads),
            d_b.ptr + (static_cast<size_t>(beg) * cfg.n_v_heads), d_a_log.ptr, d_dt_bias.ptr,
            d_ref_y_pre.ptr + (static_cast<size_t>(beg) * geom.value_dim), nullptr, -1, nullptr, -1,
            nullptr, -1, d_ref_states.ptr + (static_cast<size_t>(s) * geom.state_elems_per_layer),
            len, cfg.n_k_heads, cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim,
            cfg.eps);
        ref_norm_gated_bf16_kernel<<<dim3(static_cast<uint32_t>(len),
                                          static_cast<uint32_t>(cfg.n_v_heads)),
                                     32U, 0U, stream.handle>>>(
            d_ref_y_pre.ptr + (static_cast<size_t>(beg) * geom.value_dim),
            d_z.ptr + (static_cast<size_t>(beg) * geom.value_dim), d_norm_w.ptr,
            d_ref_out.ptr + (static_cast<size_t>(beg) * geom.value_dim), geom.value_dim, cfg.eps);
    }
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    const auto ref_out_all = d_ref_out.download(stream.handle);
    const auto ref_states = d_ref_states.download(stream.handle);

    expect_bf16_parity(ref_out_all, multi_fused_out, 2.0e-3, 0.99995,
                       "multi-seq straddle fused vs step oracle out");
    expect_parity(f32_to_f64(ref_states), f32_to_f64(multi_fused_state), 1.0e-4, 0.99999,
                  "multi-seq straddle fused vs step oracle state");

    // Standalone conv4 introduces intermediate BF16 rounding before recurrence.
    expect_bf16_parity(ref_out_all, multi_stand_out, 5.0e-3, 0.9999,
                       "multi-seq straddle standalone vs step oracle out");
    expect_parity(f32_to_f64(ref_states), f32_to_f64(multi_stand_state), 5.0e-3, 0.9999,
                  "multi-seq straddle standalone vs step oracle state");

    // Direct sequential gdn_step_decode check on seq 2 (len = 80).
    {
        const int s2_beg = cu[2];
        const int s2_len = cu[3] - cu[2];
        DevBuf<float> d_s2_state(std::vector<float>(geom.state_elems_per_layer, 0.0F));
        DevBuf<float> d_s2_conv(std::vector<float>(geom.conv_history_elems_per_layer, 0.0F));
        DevBuf<__nv_bfloat16> d_s2_out(static_cast<size_t>(s2_len) * geom.value_dim);
        fill_bf16_sentinel(d_s2_out.ptr, d_s2_out.count, stream.handle);
        const DevBuf<float*> d_sp(std::vector<float*>{d_s2_state.ptr});
        const DevBuf<float*> d_cp(std::vector<float*>{d_s2_conv.ptr});
        for (int t = 0; t < s2_len; ++t) {
            const int tok = s2_beg + t;
            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(tok) * geom.conv_dim);
            sp.z = d_z.ptr + (static_cast<size_t>(tok) * geom.value_dim);
            sp.a = d_a.ptr + (static_cast<size_t>(tok) * cfg.n_v_heads);
            sp.b = d_b.ptr + (static_cast<size_t>(tok) * cfg.n_v_heads);
            sp.conv_w = d_conv_w.ptr;
            sp.a_log = d_a_log.ptr;
            sp.dt_bias = d_dt_bias.ptr;
            sp.norm_w = d_norm_w.ptr;
            sp.out = d_s2_out.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.d_state_ptrs = d_sp.ptr;
            sp.d_conv_ptrs = d_cp.ptr;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
        }
        const auto s2_step_out = d_s2_out.download(stream.handle);
        const auto s2_step_state = d_s2_state.download(stream.handle);
        const auto s2_step_conv = d_s2_conv.download(stream.handle);

        expect_bf16_parity(s2_step_out,
                           std::span<const __nv_bfloat16>(multi_fused_out)
                               .subspan(static_cast<size_t>(s2_beg) * geom.value_dim,
                                        static_cast<size_t>(s2_len) * geom.value_dim),
                           2.0e-3, 0.99995, "multi-seq straddle seq2 fused vs gdn_step_decode out");
        expect_parity(
            f32_to_f64(s2_step_state),
            f32_to_f64(std::span<const float>(multi_fused_state)
                           .subspan(2U * geom.state_elems_per_layer, geom.state_elems_per_layer)),
            1.0e-4, 0.99999, "multi-seq straddle seq2 fused vs gdn_step_decode state");
        EXPECT_EQ(std::memcmp(s2_step_conv.data(),
                              multi_fused_conv.data() + (2U * geom.conv_history_elems_per_layer),
                              geom.conv_history_bytes_per_layer),
                  0);
        expect_parity(
            f32_to_f64(s2_step_state),
            f32_to_f64(std::span<const float>(ref_states)
                           .subspan(2U * geom.state_elems_per_layer, geom.state_elems_per_layer)),
            1.0e-5, 0.999999, "seq2 step oracle vs gdn_step_decode state");
    }
}

TEST(GdnPrefillGpu, ShortSeqInitialConvEmptyVarlenAndNegInitIdx) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(geom.conv_dim) * 4U);
    for (int c = 0; c < geom.conv_dim; ++c) {
        h_conv_w[(static_cast<size_t>(c) * 4U) + 0U] = __float2bfloat16_rn(0.15F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 1U] = __float2bfloat16_rn(-0.2F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 2U] = __float2bfloat16_rn(0.25F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 3U] = __float2bfloat16_rn(0.7F);
    }
    const DevBuf<__nv_bfloat16> d_conv_w(h_conv_w);
    const DevBuf<float> d_a_log(std::vector<float>(cfg.n_v_heads, -1.5F));
    const DevBuf<float> d_dt_bias(std::vector<float>(cfg.n_v_heads, -0.3F));
    const DevBuf<__nv_bfloat16> d_norm_w(
        std::vector<__nv_bfloat16>(cfg.head_v_dim, __float2bfloat16_rn(0.95F)));

    // Part 1: initial_conv_state != nullptr with len in {0, 1, 2, 5} (both conv4_prefill and fused).
    {
        const std::vector<int32_t> cu{0, 0, 1, 3, 8};
        constexpr int kT = 8;
        constexpr int kS = 4;
        DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kT) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kT) * cfg.n_v_heads);
        DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kT) * cfg.n_v_heads);
        const DevBuf<int32_t> d_cu(cu);
        const size_t total_qkv = static_cast<size_t>(kT) * geom.conv_dim;
        synth_gdn_inputs_kernel<<<static_cast<uint32_t>((total_qkv + 255U) / 256U), 256U, 0U,
                                  stream.handle>>>(d_qkv.ptr, d_z.ptr, d_a.ptr, d_b.ptr, kT,
                                                   geom.conv_dim, geom.value_dim, cfg.n_v_heads);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        std::vector<float> h_init_s(static_cast<size_t>(kS) * geom.state_elems_per_layer);
        std::vector<float> h_init_c(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer);
        for (int s = 0; s < kS; ++s) {
            const float sign = (s % 2 == 0) ? 1.0F : -1.0F;
            for (size_t i = 0U; i < geom.state_elems_per_layer; ++i) {
                h_init_s[(static_cast<size_t>(s) * geom.state_elems_per_layer) + i] =
                    sign * 0.02F *
                    static_cast<float>(
                        static_cast<int>((i + (static_cast<size_t>(s) * 13U)) % 29U) - 14);
            }
            for (size_t i = 0U; i < geom.conv_history_elems_per_layer; ++i) {
                h_init_c[(static_cast<size_t>(s) * geom.conv_history_elems_per_layer) + i] =
                    sign * 0.05F *
                    static_cast<float>(static_cast<int>((i + (static_cast<size_t>(s) * 7U)) % 19U) -
                                       9);
            }
        }
        const DevBuf<float> d_init_s(h_init_s);
        const DevBuf<float> d_init_c(h_init_c);

        // Standalone gdn_conv4_prefill with initial_conv_state.
        DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kT) * geom.conv_dim);
        DevBuf<float> d_fconv_stand(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer);
        fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
        fill_f32_sentinel(d_fconv_stand.ptr, d_fconv_stand.count, stream.handle);

        GdnConv4PrefillParams cp{};
        cp.qkv_in = d_qkv.ptr;
        cp.conv_w = d_conv_w.ptr;
        cp.mixed_qkv_out = d_mixed.ptr;
        cp.initial_conv_state = d_init_c.ptr;
        cp.final_conv_state = d_fconv_stand.ptr;
        cp.d_cu_seqlens = d_cu.ptr;
        cp.total_tokens = kT;
        cp.num_seqs = kS;
        cp.cfg = cfg;
        ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

        // Fused gdn_recurrence_chunked with initial_state + initial_conv_state.
        const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, kS, false);
        DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
        DevBuf<__nv_bfloat16> d_out_fused(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<float> d_fstate_fused(static_cast<size_t>(kS) * geom.state_elems_per_layer);
        DevBuf<float> d_fconv_fused(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer);
        fill_bf16_sentinel(d_out_fused.ptr, d_out_fused.count, stream.handle);
        fill_f32_sentinel(d_fstate_fused.ptr, d_fstate_fused.count, stream.handle);
        fill_f32_sentinel(d_fconv_fused.ptr, d_fconv_fused.count, stream.handle);
        fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_a_log.ptr;
        rp.dt_bias = d_dt_bias.ptr;
        rp.norm_w = d_norm_w.ptr;
        rp.out = d_out_fused.ptr;
        rp.initial_state = d_init_s.ptr;
        rp.final_state = d_fstate_fused.ptr;
        rp.d_cu_seqlens = d_cu.ptr;
        rp.conv_w = d_conv_w.ptr;
        rp.initial_conv_state = d_init_c.ptr;
        rp.final_conv_state = d_fconv_fused.ptr;
        rp.total_tokens = kT;
        rp.num_seqs = kS;
        rp.scratch = d_scratch.ptr;
        rp.scratch_bytes = sc_bytes;
        rp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        // Standalone recurrence consuming gdn_conv4_prefill output.
        DevBuf<__nv_bfloat16> d_out_stand(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<float> d_fstate_stand(static_cast<size_t>(kS) * geom.state_elems_per_layer);
        fill_bf16_sentinel(d_out_stand.ptr, d_out_stand.count, stream.handle);
        fill_f32_sentinel(d_fstate_stand.ptr, d_fstate_stand.count, stream.handle);
        rp.mixed_qkv = d_mixed.ptr;
        rp.conv_w = nullptr;
        rp.initial_conv_state = nullptr;
        rp.final_conv_state = nullptr;
        rp.out = d_out_stand.ptr;
        rp.final_state = d_fstate_stand.ptr;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        // Reference via sequential gdn_step_decode from (init_s[s], init_c[s]).
        DevBuf<float> d_ref_s(h_init_s);
        DevBuf<float> d_ref_c(h_init_c);
        DevBuf<__nv_bfloat16> d_ref_out(static_cast<size_t>(kT) * geom.value_dim);
        for (int s = 0; s < kS; ++s) {
            const DevBuf<float*> d_sp(std::vector<float*>{
                d_ref_s.ptr + (static_cast<size_t>(s) * geom.state_elems_per_layer)});
            const DevBuf<float*> d_cp(std::vector<float*>{
                d_ref_c.ptr + (static_cast<size_t>(s) * geom.conv_history_elems_per_layer)});
            for (int t = cu[static_cast<size_t>(s)]; t < cu[static_cast<size_t>(s) + 1U]; ++t) {
                GdnStepDecodeParams sp{};
                sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
                sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.a = d_a.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.b = d_b.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.conv_w = d_conv_w.ptr;
                sp.a_log = d_a_log.ptr;
                sp.dt_bias = d_dt_bias.ptr;
                sp.norm_w = d_norm_w.ptr;
                sp.out = d_ref_out.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.d_state_ptrs = d_sp.ptr;
                sp.d_conv_ptrs = d_cp.ptr;
                sp.batch_size = 1;
                sp.cfg = cfg;
                ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
            }
        }

        const auto ref_out = d_ref_out.download(stream.handle);
        const auto ref_s = d_ref_s.download(stream.handle);
        const auto ref_c = d_ref_c.download(stream.handle);
        const auto got_fused_out = d_out_fused.download(stream.handle);
        const auto got_fused_s = d_fstate_fused.download(stream.handle);
        const auto got_fused_c = d_fconv_fused.download(stream.handle);
        const auto got_stand_out = d_out_stand.download(stream.handle);
        const auto got_stand_s = d_fstate_stand.download(stream.handle);
        const auto got_stand_c = d_fconv_stand.download(stream.handle);

        // Both standalone conv4_prefill and fused conv4 must match gdn_step_decode final_conv
        // bit-for-bit across len in {0, 1, 2, 5}!
        EXPECT_EQ(std::memcmp(ref_c.data(), got_fused_c.data(), ref_c.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(ref_c.data(), got_stand_c.data(), ref_c.size() * sizeof(float)), 0);
        // Empty seq 0 must preserve initial_state bit-for-bit!
        EXPECT_EQ(std::memcmp(h_init_s.data(), got_fused_s.data(), geom.state_bytes_per_layer), 0);
        EXPECT_EQ(std::memcmp(h_init_s.data(), got_stand_s.data(), geom.state_bytes_per_layer), 0);

        expect_bf16_parity(ref_out, got_fused_out, 2.0e-3, 0.99995, "short initial_conv fused out");
        expect_parity(f32_to_f64(ref_s), f32_to_f64(got_fused_s), 1.0e-4, 0.99999,
                      "short initial_conv fused state");
        expect_bf16_parity(ref_out, got_stand_out, 5.0e-3, 0.9999,
                           "short initial_conv standalone out");
        expect_parity(f32_to_f64(ref_s), f32_to_f64(got_stand_s), 5.0e-3, 0.9999,
                      "short initial_conv standalone state");
    }

    // Part 2: Empty varlen sequences cu = {0, 0, 19, 19, 37} + negative d_initial_state_idx (< 0).
    {
        const std::vector<int32_t> cu{0, 0, 19, 19, 37};
        const std::vector<int32_t> init_idx{-1, 0, 1, -1};
        constexpr int kT = 37;
        constexpr int kS = 4;

        DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kT) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kT) * cfg.n_v_heads);
        DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kT) * cfg.n_v_heads);
        const DevBuf<int32_t> d_cu(cu);
        const DevBuf<int32_t> d_init_idx(init_idx);
        const size_t total_qkv = static_cast<size_t>(kT) * geom.conv_dim;
        synth_gdn_inputs_kernel<<<static_cast<uint32_t>((total_qkv + 255U) / 256U), 256U, 0U,
                                  stream.handle>>>(d_qkv.ptr, d_z.ptr, d_a.ptr, d_b.ptr, kT,
                                                   geom.conv_dim, geom.value_dim, cfg.n_v_heads);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        std::vector<float> h_pool_s(2U * geom.state_elems_per_layer);
        for (size_t i = 0U; i < geom.state_elems_per_layer; ++i) {
            h_pool_s[i] = 0.03F * static_cast<float>(static_cast<int>(i % 23U) - 11);
            h_pool_s[geom.state_elems_per_layer + i] =
                -0.04F * static_cast<float>(static_cast<int>(i % 17U) - 8);
        }
        const DevBuf<float> d_pool_s(h_pool_s);

        const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, kS, false);
        DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
        DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kT) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_out_fused(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<__nv_bfloat16> d_out_stand(static_cast<size_t>(kT) * geom.value_dim);
        DevBuf<float> d_fstate_fused(static_cast<size_t>(kS) * geom.state_elems_per_layer);
        DevBuf<float> d_fstate_stand(static_cast<size_t>(kS) * geom.state_elems_per_layer);
        DevBuf<float> d_fconv_fused(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer);
        DevBuf<float> d_fconv_stand(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer);

        fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
        fill_bf16_sentinel(d_out_fused.ptr, d_out_fused.count, stream.handle);
        fill_bf16_sentinel(d_out_stand.ptr, d_out_stand.count, stream.handle);
        fill_f32_sentinel(d_fstate_fused.ptr, d_fstate_fused.count, stream.handle);
        fill_f32_sentinel(d_fstate_stand.ptr, d_fstate_stand.count, stream.handle);
        fill_f32_sentinel(d_fconv_fused.ptr, d_fconv_fused.count, stream.handle);
        fill_f32_sentinel(d_fconv_stand.ptr, d_fconv_stand.count, stream.handle);
        fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

        // Fused path.
        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_a_log.ptr;
        rp.dt_bias = d_dt_bias.ptr;
        rp.norm_w = d_norm_w.ptr;
        rp.out = d_out_fused.ptr;
        rp.initial_state = d_pool_s.ptr;
        rp.final_state = d_fstate_fused.ptr;
        rp.d_cu_seqlens = d_cu.ptr;
        rp.d_initial_state_idx = d_init_idx.ptr;
        rp.conv_w = d_conv_w.ptr;
        rp.final_conv_state = d_fconv_fused.ptr;
        rp.total_tokens = kT;
        rp.num_seqs = kS;
        rp.scratch = d_scratch.ptr;
        rp.scratch_bytes = sc_bytes;
        rp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        // Standalone path.
        GdnConv4PrefillParams cp{};
        cp.qkv_in = d_qkv.ptr;
        cp.conv_w = d_conv_w.ptr;
        cp.mixed_qkv_out = d_mixed.ptr;
        cp.final_conv_state = d_fconv_stand.ptr;
        cp.d_cu_seqlens = d_cu.ptr;
        cp.total_tokens = kT;
        cp.num_seqs = kS;
        cp.cfg = cfg;
        ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);

        rp.mixed_qkv = d_mixed.ptr;
        rp.conv_w = nullptr;
        rp.final_conv_state = nullptr;
        rp.out = d_out_stand.ptr;
        rp.final_state = d_fstate_stand.ptr;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        // Sequential gdn_step_decode reference for seq 1 (init=pool[0]) and seq 3 (init=0).
        std::vector<float> ref_init_s(static_cast<size_t>(kS) * geom.state_elems_per_layer, 0.0F);
        std::memcpy(ref_init_s.data() + geom.state_elems_per_layer, h_pool_s.data(),
                    geom.state_bytes_per_layer);
        std::memcpy(ref_init_s.data() + (2U * geom.state_elems_per_layer),
                    h_pool_s.data() + geom.state_elems_per_layer, geom.state_bytes_per_layer);
        DevBuf<float> d_ref_s(ref_init_s);
        DevBuf<float> d_ref_c(
            std::vector<float>(static_cast<size_t>(kS) * geom.conv_history_elems_per_layer, 0.0F));
        DevBuf<__nv_bfloat16> d_ref_out(static_cast<size_t>(kT) * geom.value_dim);
        for (int s = 0; s < kS; ++s) {
            const DevBuf<float*> d_sp(std::vector<float*>{
                d_ref_s.ptr + (static_cast<size_t>(s) * geom.state_elems_per_layer)});
            const DevBuf<float*> d_cp(std::vector<float*>{
                d_ref_c.ptr + (static_cast<size_t>(s) * geom.conv_history_elems_per_layer)});
            for (int t = cu[static_cast<size_t>(s)]; t < cu[static_cast<size_t>(s) + 1U]; ++t) {
                GdnStepDecodeParams sp{};
                sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
                sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.a = d_a.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.b = d_b.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.conv_w = d_conv_w.ptr;
                sp.a_log = d_a_log.ptr;
                sp.dt_bias = d_dt_bias.ptr;
                sp.norm_w = d_norm_w.ptr;
                sp.out = d_ref_out.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.d_state_ptrs = d_sp.ptr;
                sp.d_conv_ptrs = d_cp.ptr;
                sp.batch_size = 1;
                sp.cfg = cfg;
                ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
            }
        }

        const auto ref_out = d_ref_out.download(stream.handle);
        const auto ref_s = d_ref_s.download(stream.handle);
        const auto ref_c = d_ref_c.download(stream.handle);
        const auto fused_out = d_out_fused.download(stream.handle);
        const auto fused_s = d_fstate_fused.download(stream.handle);
        const auto fused_c = d_fconv_fused.download(stream.handle);
        const auto stand_out = d_out_stand.download(stream.handle);
        const auto stand_s = d_fstate_stand.download(stream.handle);
        const auto stand_c = d_fconv_stand.download(stream.handle);

        // seq 0 (empty, init_idx=-1): strictly zeros; seq 2 (empty, init_idx=1): exact pool[1].
        const std::vector<float> zero_state(geom.state_elems_per_layer, 0.0F);
        EXPECT_EQ(std::memcmp(zero_state.data(), fused_s.data(), geom.state_bytes_per_layer), 0);
        EXPECT_EQ(std::memcmp(zero_state.data(), stand_s.data(), geom.state_bytes_per_layer), 0);
        EXPECT_EQ(std::memcmp(h_pool_s.data() + geom.state_elems_per_layer,
                              fused_s.data() + (2U * geom.state_elems_per_layer),
                              geom.state_bytes_per_layer),
                  0);
        EXPECT_EQ(std::memcmp(h_pool_s.data() + geom.state_elems_per_layer,
                              stand_s.data() + (2U * geom.state_elems_per_layer),
                              geom.state_bytes_per_layer),
                  0);
        EXPECT_EQ(std::memcmp(ref_c.data(), fused_c.data(), ref_c.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(ref_c.data(), stand_c.data(), ref_c.size() * sizeof(float)), 0);

        expect_bf16_parity(ref_out, fused_out, 2.0e-3, 0.99995, "empty varlen + neg idx fused out");
        expect_parity(f32_to_f64(ref_s), f32_to_f64(fused_s), 1.0e-4, 0.99999,
                      "empty varlen + neg idx fused state");
        expect_bf16_parity(ref_out, stand_out, 5.0e-3, 0.9999,
                           "empty varlen + neg idx standalone out");
        expect_parity(f32_to_f64(ref_s), f32_to_f64(stand_s), 5.0e-3, 0.9999,
                      "empty varlen + neg idx standalone state");
    }
}

TEST(GdnPrefillGpu, LongSequence32KAndRemainderWithinVaScratch) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    // Back workspace with a real 224 MiB ScratchArena (zero extra cudaMalloc for scratch).
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 120U;
    res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(stream.handle);
    auto res_out = PhysicalPageReservoir::create(*ops_out.value, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto reservoir = std::move(*res_out.value);
    StreamQuiescer quiescer(*ops_out.value);
    ASSERT_EQ(quiescer.register_stream(reinterpret_cast<VmmStreamHandle>(stream.handle)), WARP_OK);

    ScratchArenaConfig sc_cfg{};
    sc_cfg.slab_bytes = kVaScratchCeilingBytes;
    sc_cfg.encoder_region_bytes = kVmmPageBytes;
    auto sc_out = ScratchArena::create(*reservoir, quiescer, sc_cfg);
    ASSERT_TRUE(sc_out.ok()) << sc_out.error;
    ScratchArena scratch_arena = std::move(*sc_out.value);

    constexpr int kMaxT = 32773;
    DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kMaxT) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kMaxT) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kMaxT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kMaxT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kMaxT) * geom.value_dim);
    DevBuf<float> d_state(geom.state_elems_per_layer);
    DevBuf<uint32_t> d_bad(1U);

    std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(geom.conv_dim) * 4U);
    for (int c = 0; c < geom.conv_dim; ++c) {
        h_conv_w[(static_cast<size_t>(c) * 4U) + 0U] = __float2bfloat16_rn(0.1F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 1U] = __float2bfloat16_rn(-0.15F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 2U] = __float2bfloat16_rn(0.2F);
        h_conv_w[(static_cast<size_t>(c) * 4U) + 3U] = __float2bfloat16_rn(0.75F);
    }
    std::vector<float> h_a_log(static_cast<size_t>(cfg.n_v_heads), -1.8F);
    std::vector<float> h_dt_bias(static_cast<size_t>(cfg.n_v_heads), -0.5F);
    std::vector<__nv_bfloat16> h_norm_w(static_cast<size_t>(cfg.head_v_dim),
                                        __float2bfloat16_rn(1.0F));
    const DevBuf<__nv_bfloat16> d_conv_w(h_conv_w);
    const DevBuf<float> d_a_log(h_a_log);
    const DevBuf<float> d_dt_bias(h_dt_bias);
    const DevBuf<__nv_bfloat16> d_norm_w(h_norm_w);

    const size_t total_qkv = static_cast<size_t>(kMaxT) * geom.conv_dim;
    synth_gdn_inputs_kernel<<<static_cast<uint32_t>((total_qkv + 255U) / 256U), 256U, 0U,
                              stream.handle>>>(d_qkv.ptr, d_z.ptr, d_a.ptr, d_b.ptr, kMaxT,
                                               geom.conv_dim, geom.value_dim, cfg.n_v_heads);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    // Clean-room FP32 step-by-step reference across 0..32772 snapshotting T=64, 4096, 32768, 32773.
    DevBuf<float> d_ref_y_pre(static_cast<size_t>(kMaxT) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_ref_out(static_cast<size_t>(kMaxT) * geom.value_dim);
    DevBuf<float> d_ref_state_64(geom.state_elems_per_layer);
    DevBuf<float> d_ref_state_4096(geom.state_elems_per_layer);
    DevBuf<float> d_ref_state_32768(geom.state_elems_per_layer);
    DevBuf<float> d_ref_state_32773(geom.state_elems_per_layer);
    ref_step_gdn_f32_kernel<<<dim3(static_cast<uint32_t>(cfg.n_v_heads), 32U), 32U, 0U,
                              stream.handle>>>(
        d_qkv.ptr, d_conv_w.ptr, d_a.ptr, d_b.ptr, d_a_log.ptr, d_dt_bias.ptr, d_ref_y_pre.ptr,
        d_ref_state_64.ptr, 64, d_ref_state_4096.ptr, 4096, d_ref_state_32768.ptr, 32768,
        d_ref_state_32773.ptr, kMaxT, cfg.n_k_heads, cfg.n_v_heads, geom.key_dim, geom.value_dim,
        geom.conv_dim, cfg.eps);
    ref_norm_gated_bf16_kernel<<<dim3(static_cast<uint32_t>(kMaxT),
                                      static_cast<uint32_t>(cfg.n_v_heads)),
                                 32U, 0U, stream.handle>>>(d_ref_y_pre.ptr, d_z.ptr, d_norm_w.ptr,
                                                           d_ref_out.ptr, geom.value_dim, cfg.eps);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    // Cross-check the clean-room step oracle against gdn_step_decode on the first 64 tokens.
    {
        DevBuf<float> d_dec_s(std::vector<float>(geom.state_elems_per_layer, 0.0F));
        DevBuf<float> d_dec_c(std::vector<float>(geom.conv_history_elems_per_layer, 0.0F));
        DevBuf<__nv_bfloat16> d_dec_o(64U * geom.value_dim);
        const DevBuf<float*> d_sp(std::vector<float*>{d_dec_s.ptr});
        const DevBuf<float*> d_cp(std::vector<float*>{d_dec_c.ptr});
        for (int t = 0; t < 64; ++t) {
            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
            sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.a = d_a.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            sp.b = d_b.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            sp.conv_w = d_conv_w.ptr;
            sp.a_log = d_a_log.ptr;
            sp.dt_bias = d_dt_bias.ptr;
            sp.norm_w = d_norm_w.ptr;
            sp.out = d_dec_o.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.d_state_ptrs = d_sp.ptr;
            sp.d_conv_ptrs = d_cp.ptr;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
        }
        expect_parity(f32_to_f64(d_dec_s.download(stream.handle)),
                      f32_to_f64(d_ref_state_64.download(stream.handle)), 1.0e-5, 0.999999,
                      "step oracle vs gdn_step_decode T=64 state");
    }

    const auto ref_out_all = d_ref_out.download(stream.handle);
    const std::array<std::pair<int, const DevBuf<float>*>, 3> cases{{
        {4096, &d_ref_state_4096},
        {32768, &d_ref_state_32768},
        {32773, &d_ref_state_32773},
    }};
    for (const auto& [t_len, ref_state_buf] : cases) {
        const size_t req_bytes = gdn_prefill_scratch_bytes(cfg, t_len, 1, false);
        ASSERT_GT(req_bytes, 0U);
        ASSERT_LE(req_bytes, kVaScratchCeilingBytes);

        scratch_arena.reset_all();
        auto slice_out = scratch_arena.alloc(req_bytes, kGdnScratchAlignBytes);
        ASSERT_TRUE(slice_out.ok()) << slice_out.error;
        void* const scratch_ptr =
            reinterpret_cast<void*>(static_cast<uintptr_t>(slice_out.value->va));

        const size_t out_n = static_cast<size_t>(t_len) * geom.value_dim;
        fill_bf16_sentinel(d_out.ptr, out_n, stream.handle);
        fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);

        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_a_log.ptr;
        rp.dt_bias = d_dt_bias.ptr;
        rp.norm_w = d_norm_w.ptr;
        rp.out = d_out.ptr;
        rp.final_state = d_state.ptr;
        rp.conv_w = d_conv_w.ptr;
        rp.total_tokens = t_len;
        rp.num_seqs = 1;
        rp.scratch = scratch_ptr;
        rp.scratch_bytes = req_bytes;
        rp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        ASSERT_EQ(cudaMemsetAsync(d_bad.ptr, 0, sizeof(uint32_t), stream.handle), cudaSuccess);
        count_nonfinite_bf16_kernel<<<static_cast<uint32_t>((out_n + 255U) / 256U), 256U, 0U,
                                      stream.handle>>>(d_out.ptr, out_n, d_bad.ptr);
        count_nonfinite_f32_kernel<<<static_cast<uint32_t>((d_state.count + 255U) / 256U), 256U, 0U,
                                     stream.handle>>>(d_state.ptr, d_state.count, d_bad.ptr);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        const auto bad = d_bad.download(stream.handle);
        EXPECT_EQ(bad[0], 0U) << "Non-finite output or state at T=" << t_len;

        std::vector<__nv_bfloat16> got_out(out_n);
        ASSERT_EQ(cudaMemcpyAsync(got_out.data(), d_out.ptr, out_n * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost, stream.handle),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::string tag = "T=" + std::to_string(t_len);
        expect_bf16_parity(std::span<const __nv_bfloat16>(ref_out_all).subspan(0U, out_n), got_out,
                           2.0e-3, 0.99995, tag + " chunked vs step out");
        expect_parity(f32_to_f64(ref_state_buf->download(stream.handle)),
                      f32_to_f64(d_state.download(stream.handle)), 1.0e-4, 0.99999,
                      tag + " chunked vs step state");
    }

    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(stream.handle)),
              WARP_OK);
}

} // namespace
} // namespace warp::gdn
