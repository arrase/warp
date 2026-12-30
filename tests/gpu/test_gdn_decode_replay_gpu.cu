#include "golden.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
    ~ScopedStream() noexcept {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    void init() {
        ASSERT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
};

struct ScopedEvent {
    cudaEvent_t handle = nullptr;
    ~ScopedEvent() noexcept {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
        }
    }
    void init() {
        ASSERT_EQ(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), cudaSuccess);
    }
};

[[nodiscard]] GoldenPackage open_gdn_golden() {
    const std::filesystem::path dir =
        std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "phase11_gdn_ref";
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

[[nodiscard]] std::vector<float> transpose_state_f32(std::span<const float> src, int n_v_heads,
                                                     int head_dim) {
    std::vector<float> dst(src.size());
    const size_t hd = static_cast<size_t>(head_dim);
    const size_t head_stride = hd * hd;
    for (int h = 0; h < n_v_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * head_stride;
        for (int i = 0; i < head_dim; ++i) {
            for (int j = 0; j < head_dim; ++j) {
                dst[base + (static_cast<size_t>(j) * hd) + static_cast<size_t>(i)] =
                    src[base + (static_cast<size_t>(i) * hd) + static_cast<size_t>(j)];
            }
        }
    }
    return dst;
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
                            << ", cos=" << rep.metrics.cosine_similarity << ")";
}

void run_step_vs_chunked_golden(const GoldenPackage& pkg, std::string_view prefix, int t_len,
                                GdnGate gate) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    cfg.gate = gate;
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    const std::string p(prefix);
    const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, p + ".qkv"));
    const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, p + ".z"));
    const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, p + ".a"));
    const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, p + ".b"));
    const DevBuf<__nv_bfloat16> d_conv_w(read_bf16(pkg, p + ".conv_w"));
    const DevBuf<float> d_a_log(read_f32(pkg, p + ".a_log"));
    const DevBuf<float> d_dt_bias(read_f32(pkg, p + ".dt_bias"));
    const DevBuf<__nv_bfloat16> d_norm_w(read_bf16(pkg, p + ".norm_w"));

    DevBuf<float> d_state_step(std::vector<float>(geom.state_elems_per_layer, 0.0F));
    DevBuf<float> d_conv_step(std::vector<float>(geom.conv_history_elems_per_layer, 0.0F));
    DevBuf<__nv_bfloat16> d_out_step(static_cast<size_t>(t_len) * geom.value_dim);
    fill_bf16_sentinel(d_out_step.ptr, d_out_step.count, stream.handle);

    const DevBuf<float*> d_sptr(std::vector<float*>{d_state_step.ptr});
    const DevBuf<float*> d_cptr(std::vector<float*>{d_conv_step.ptr});

    for (int t = 0; t < t_len; ++t) {
        GdnStepDecodeParams sp{};
        sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
        sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
        sp.a = d_a.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
        sp.b = d_b.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
        sp.conv_w = d_conv_w.ptr;
        sp.a_log = d_a_log.ptr;
        sp.dt_bias = d_dt_bias.ptr;
        sp.norm_w = d_norm_w.ptr;
        sp.out = d_out_step.ptr + (static_cast<size_t>(t) * geom.value_dim);
        sp.d_state_ptrs = d_sptr.ptr;
        sp.d_conv_ptrs = d_cptr.ptr;
        sp.batch_size = 1;
        sp.cfg = cfg;
        ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
    }

    const auto step_out = d_out_step.download(stream.handle);
    const auto step_state = d_state_step.download(stream.handle);
    const auto step_conv = d_conv_step.download(stream.handle);

    expect_parity(read_f64(pkg, p + ".out_ref_f32"), bf16_to_f64(step_out), 5.0e-3, 0.9999,
                  p + " step vs golden out");
    expect_parity(read_f64(pkg, p + ".final_state_ref"),
                  f32_to_f64(transpose_state_f32(step_state, cfg.n_v_heads, cfg.head_k_dim)),
                  1.0e-4, 0.99999, p + " step vs golden state");
    expect_parity(read_f64(pkg, p + ".final_conv_ref"), f32_to_f64(step_conv), 1.0e-4, 0.99999,
                  p + " step vs golden conv");

    // Chunked vs step-by-step parity on identical inputs.
    DevBuf<__nv_bfloat16> d_out_chunk(static_cast<size_t>(t_len) * geom.value_dim);
    DevBuf<float> d_state_chunk(geom.state_elems_per_layer);
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, t_len, 1, false);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
    fill_bf16_sentinel(d_out_chunk.ptr, d_out_chunk.count, stream.handle);
    fill_f32_sentinel(d_state_chunk.ptr, d_state_chunk.count, stream.handle);

    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_qkv.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_a_log.ptr;
    rp.dt_bias = d_dt_bias.ptr;
    rp.norm_w = d_norm_w.ptr;
    rp.out = d_out_chunk.ptr;
    rp.final_state = d_state_chunk.ptr;
    rp.conv_w = d_conv_w.ptr;
    rp.total_tokens = t_len;
    rp.num_seqs = 1;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;
    ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

    expect_parity(bf16_to_f64(step_out), bf16_to_f64(d_out_chunk.download(stream.handle)), 2.0e-3,
                  0.99995, p + " chunked vs step out");
    expect_parity(f32_to_f64(step_state), f32_to_f64(d_state_chunk.download(stream.handle)), 1.0e-4,
                  0.99999, p + " chunked vs step state");
}

TEST(GdnDecodeReplayGpu, StepDecodeGoldenAndChunkedParity) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());
    run_step_vs_chunked_golden(pkg, "gdn_silu_seq", 73, GdnGate::Silu);
    run_step_vs_chunked_golden(pkg, "gdn_sigmoid_seq", 67, GdnGate::Sigmoid);

    // Also exercise group_size == 1 (16K/16V) and group_size == 4 (8K/32V) decode paths.
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());
    for (const auto [nk, nv] : std::array<std::pair<int, int>, 2>{{{16, 16}, {8, 32}}}) {
        GdnConfig cfg{};
        cfg.n_k_heads = nk;
        cfg.n_v_heads = nv;
        GdnLayerGeometry geom{};
        ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
        ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

        constexpr int kT = 20;
        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(kT) * geom.conv_dim);
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(kT) * geom.value_dim);
        std::vector<__nv_bfloat16> h_a(static_cast<size_t>(kT) * nv);
        std::vector<__nv_bfloat16> h_b(static_cast<size_t>(kT) * nv);
        std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(geom.conv_dim) * 4U);
        std::vector<float> h_al(static_cast<size_t>(nv), -1.5F);
        std::vector<float> h_dt(static_cast<size_t>(nv), 0.2F);
        std::vector<__nv_bfloat16> h_nw(128U, __float2bfloat16_rn(0.9F));
        for (size_t i = 0U; i < h_qkv.size(); ++i) {
            h_qkv[i] = __float2bfloat16_rn(0.01F * static_cast<float>((i * 17U) % 97U) - 0.45F);
        }
        for (size_t i = 0U; i < h_z.size(); ++i) {
            h_z[i] = __float2bfloat16_rn(0.02F * static_cast<float>((i * 31U) % 89U) - 0.85F);
        }
        for (size_t i = 0U; i < h_a.size(); ++i) {
            h_a[i] = __float2bfloat16_rn(-0.3F + (0.01F * static_cast<float>(i % 41U)));
            h_b[i] = __float2bfloat16_rn(-0.4F + (0.02F * static_cast<float>(i % 43U)));
        }
        for (size_t i = 0U; i < h_cw.size(); ++i) {
            h_cw[i] = __float2bfloat16_rn((i % 4U == 3U) ? 0.65F : 0.12F);
        }

        const DevBuf<__nv_bfloat16> d_qkv(h_qkv);
        const DevBuf<__nv_bfloat16> d_z(h_z);
        const DevBuf<__nv_bfloat16> d_a(h_a);
        const DevBuf<__nv_bfloat16> d_b(h_b);
        const DevBuf<__nv_bfloat16> d_cw(h_cw);
        const DevBuf<float> d_al(h_al);
        const DevBuf<float> d_dt(h_dt);
        const DevBuf<__nv_bfloat16> d_nw(h_nw);

        DevBuf<float> d_st_step(std::vector<float>(geom.state_elems_per_layer, 0.0F));
        DevBuf<float> d_cv_step(std::vector<float>(geom.conv_history_elems_per_layer, 0.0F));
        DevBuf<__nv_bfloat16> d_out_step(static_cast<size_t>(kT) * geom.value_dim);
        const DevBuf<float*> d_sp(std::vector<float*>{d_st_step.ptr});
        const DevBuf<float*> d_cp(std::vector<float*>{d_cv_step.ptr});

        for (int t = 0; t < kT; ++t) {
            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
            sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.a = d_a.ptr + (static_cast<size_t>(t) * nv);
            sp.b = d_b.ptr + (static_cast<size_t>(t) * nv);
            sp.conv_w = d_cw.ptr;
            sp.a_log = d_al.ptr;
            sp.dt_bias = d_dt.ptr;
            sp.norm_w = d_nw.ptr;
            sp.out = d_out_step.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.d_state_ptrs = d_sp.ptr;
            sp.d_conv_ptrs = d_cp.ptr;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
        }

        DevBuf<float> d_st_ch(geom.state_elems_per_layer);
        DevBuf<__nv_bfloat16> d_out_ch(static_cast<size_t>(kT) * geom.value_dim);
        const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, 1, false);
        DevBuf<uint32_t> d_sc((sc_bytes + 3U) / 4U);
        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_al.ptr;
        rp.dt_bias = d_dt.ptr;
        rp.norm_w = d_nw.ptr;
        rp.out = d_out_ch.ptr;
        rp.final_state = d_st_ch.ptr;
        rp.conv_w = d_cw.ptr;
        rp.total_tokens = kT;
        rp.num_seqs = 1;
        rp.scratch = d_sc.ptr;
        rp.scratch_bytes = sc_bytes;
        rp.cfg = cfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        expect_parity(bf16_to_f64(d_out_step.download(stream.handle)),
                      bf16_to_f64(d_out_ch.download(stream.handle)), 2.0e-3, 0.99995,
                      "group_size parity out");
        expect_parity(f32_to_f64(d_st_step.download(stream.handle)),
                      f32_to_f64(d_st_ch.download(stream.handle)), 1.0e-4, 0.99999,
                      "group_size parity state");
    }
}

TEST(GdnDecodeReplayGpu, VerifyWindowNonMutatingBitExactAllNT) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    for (const GdnGate gate : {GdnGate::Silu, GdnGate::Sigmoid}) {
        GdnConfig cfg{};
        cfg.gate = gate;
        GdnLayerGeometry geom{};
        ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
        ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

        const auto init_state_vk = transpose_state_f32(
            read_f32(pkg, "gdn_decode_replay.init_state"), cfg.n_v_heads, cfg.head_k_dim);
        const auto init_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
        const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, "gdn_decode_replay.cand_qkv"));
        const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "gdn_decode_replay.cand_z"));
        const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, "gdn_decode_replay.cand_a"));
        const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, "gdn_decode_replay.cand_b"));
        const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
        const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
        const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
        const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));

        // Reference sequential gdn_step_decode across all 8 steps.
        DevBuf<float> d_ref_state(init_state_vk);
        DevBuf<float> d_ref_conv(init_conv);
        DevBuf<__nv_bfloat16> d_seq_out(8U * geom.value_dim);
        const DevBuf<float*> d_ref_sp(std::vector<float*>{d_ref_state.ptr});
        const DevBuf<float*> d_ref_cp(std::vector<float*>{d_ref_conv.ptr});
        for (int t = 0; t < 8; ++t) {
            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
            sp.z = d_z.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.a = d_a.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            sp.b = d_b.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            sp.conv_w = d_cw.ptr;
            sp.a_log = d_al.ptr;
            sp.dt_bias = d_dt.ptr;
            sp.norm_w = d_nw.ptr;
            sp.out = d_seq_out.ptr + (static_cast<size_t>(t) * geom.value_dim);
            sp.d_state_ptrs = d_ref_sp.ptr;
            sp.d_conv_ptrs = d_ref_cp.ptr;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
        }
        const auto seq_out = d_seq_out.download(stream.handle);

        DevBuf<float> d_live_state(init_state_vk);
        DevBuf<float> d_live_conv(init_conv);
        DevBuf<uint32_t> d_commit_buf((8U * geom.commit_row_bytes_per_layer) / 4U);
        const DevBuf<const float*> d_live_sp(std::vector<const float*>{d_live_state.ptr});
        const DevBuf<const float*> d_live_cp(std::vector<const float*>{d_live_conv.ptr});
        const DevBuf<void*> d_crp(std::vector<void*>{d_commit_buf.ptr});

        for (int nt = 1; nt <= kGdnMaxSpecWindow; ++nt) {
            DevBuf<__nv_bfloat16> d_vout(static_cast<size_t>(nt) * geom.value_dim);
            fill_bf16_sentinel(d_vout.ptr, d_vout.count, stream.handle);
            fill_f32_sentinel(d_commit_buf.ptr, d_commit_buf.count, stream.handle);

            GdnVerifyWindowParams vp{};
            vp.qkv_in = d_qkv.ptr;
            vp.z = d_z.ptr;
            vp.a = d_a.ptr;
            vp.b = d_b.ptr;
            vp.conv_w = d_cw.ptr;
            vp.a_log = d_al.ptr;
            vp.dt_bias = d_dt.ptr;
            vp.norm_w = d_nw.ptr;
            vp.out = d_vout.ptr;
            vp.d_state_ptrs = d_live_sp.ptr;
            vp.d_conv_ptrs = d_live_cp.ptr;
            vp.d_commit_row_ptrs = d_crp.ptr;
            vp.batch_size = 1;
            vp.num_steps = nt;
            vp.cfg = cfg;
            ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);

            const auto vout = d_vout.download(stream.handle);
            const auto live_state_after = d_live_state.download(stream.handle);
            const auto live_conv_after = d_live_conv.download(stream.handle);

            ASSERT_EQ(std::memcmp(seq_out.data(), vout.data(),
                                  static_cast<size_t>(nt) * geom.value_dim * sizeof(__nv_bfloat16)),
                      0)
                << "NT=" << nt << " output diverged from sequential step_decode";
            ASSERT_EQ(std::memcmp(init_state_vk.data(), live_state_after.data(),
                                  geom.state_bytes_per_layer),
                      0)
                << "NT=" << nt << " mutated live state";
            ASSERT_EQ(std::memcmp(init_conv.data(), live_conv_after.data(),
                                  geom.conv_history_bytes_per_layer),
                      0)
                << "NT=" << nt << " mutated live conv";

            if (gate == GdnGate::Silu && nt == 8) {
                expect_parity(read_f64(pkg, "gdn_decode_replay.cand_out_ref_f32"),
                              bf16_to_f64(vout), 5.0e-3, 0.9999, "verify NT=8 vs golden");
            }
        }
    }
}

TEST(GdnDecodeReplayGpu, MultiSlotCommitReplayBitExactAndGolden) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    constexpr int kB = 6;
    constexpr int kSteps = 8;
    const std::array<int32_t, kB> accepts{0, 1, 2, 3, 5, 8};

    const auto base_init_state = transpose_state_f32(read_f32(pkg, "gdn_decode_replay.init_state"),
                                                     cfg.n_v_heads, cfg.head_k_dim);
    const auto base_init_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
    const auto cand_qkv = read_bf16(pkg, "gdn_decode_replay.cand_qkv");
    const auto cand_z = read_bf16(pkg, "gdn_decode_replay.cand_z");
    const auto cand_a = read_bf16(pkg, "gdn_decode_replay.cand_a");
    const auto cand_b = read_bf16(pkg, "gdn_decode_replay.cand_b");
    const auto next_qkv = read_bf16(pkg, "gdn_decode_replay.next_qkv");
    const auto next_z = read_bf16(pkg, "gdn_decode_replay.next_z");
    const auto next_a = read_bf16(pkg, "gdn_decode_replay.next_a");
    const auto next_b = read_bf16(pkg, "gdn_decode_replay.next_b");
    const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
    const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
    const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
    const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));

    // Build batched inputs [B, 8, ...] and [B, 1, ...]; perturb slots 0..3 initial states & conv
    // histories (with distinct taps per channel so n_keep=1 and n_keep=2 shift branches are
    // strictly verified) while slots 4 & 5 match the exact golden fixture (accept5/accept8).
    std::vector<std::vector<float>> slot_init_s(kB, base_init_state);
    std::vector<std::vector<float>> slot_init_c(kB, base_init_conv);
    const std::array<float, 4> s_scale{-0.75F, 0.85F, -1.15F, 1.25F};
    const std::array<float, 4> c_bias{0.25F, -0.35F, 0.45F, -0.15F};
    for (int b = 0; b < 4; ++b) {
        for (size_t i = 0U; i < slot_init_s[b].size(); ++i) {
            slot_init_s[b][i] *= s_scale[static_cast<size_t>(b)];
        }
        for (size_t i = 0U; i < slot_init_c[b].size(); ++i) {
            const float tap_offset = 0.1F * static_cast<float>((i % 3U) + 1U);
            slot_init_c[b][i] += c_bias[static_cast<size_t>(b)] + tap_offset;
        }
    }

    auto repeat_batch = [](const auto& one, int b) {
        std::vector<typename std::decay_t<decltype(one)>::value_type> out;
        out.reserve(one.size() * static_cast<size_t>(b));
        for (int i = 0; i < b; ++i) {
            out.insert(out.end(), one.begin(), one.end());
        }
        return out;
    };

    const DevBuf<__nv_bfloat16> d_cqkv(repeat_batch(cand_qkv, kB));
    const DevBuf<__nv_bfloat16> d_cz(repeat_batch(cand_z, kB));
    const DevBuf<__nv_bfloat16> d_ca(repeat_batch(cand_a, kB));
    const DevBuf<__nv_bfloat16> d_cb(repeat_batch(cand_b, kB));
    const DevBuf<__nv_bfloat16> d_nqkv(repeat_batch(next_qkv, kB));
    const DevBuf<__nv_bfloat16> d_nz(repeat_batch(next_z, kB));
    const DevBuf<__nv_bfloat16> d_na(repeat_batch(next_a, kB));
    const DevBuf<__nv_bfloat16> d_nb(repeat_batch(next_b, kB));

    std::vector<std::unique_ptr<DevBuf<float>>> d_states;
    std::vector<std::unique_ptr<DevBuf<float>>> d_convs;
    std::vector<std::unique_ptr<DevBuf<uint32_t>>> d_commits;
    std::vector<float*> h_sptrs;
    std::vector<float*> h_cptrs;
    std::vector<const float*> h_csptrs;
    std::vector<const float*> h_ccptrs;
    std::vector<void*> h_crptrs;
    std::vector<const void*> h_ccrptrs;
    for (int b = 0; b < kB; ++b) {
        d_states.push_back(std::make_unique<DevBuf<float>>(slot_init_s[b]));
        d_convs.push_back(std::make_unique<DevBuf<float>>(slot_init_c[b]));
        d_commits.push_back(
            std::make_unique<DevBuf<uint32_t>>((kSteps * geom.commit_row_bytes_per_layer) / 4U));
        fill_f32_sentinel(d_commits.back()->ptr, d_commits.back()->count, stream.handle);
        h_sptrs.push_back(d_states.back()->ptr);
        h_cptrs.push_back(d_convs.back()->ptr);
        h_csptrs.push_back(d_states.back()->ptr);
        h_ccptrs.push_back(d_convs.back()->ptr);
        h_crptrs.push_back(d_commits.back()->ptr);
        h_ccrptrs.push_back(d_commits.back()->ptr);
    }

    const DevBuf<float*> d_sp(h_sptrs);
    const DevBuf<float*> d_cp(h_cptrs);
    const DevBuf<const float*> d_csp(h_csptrs);
    const DevBuf<const float*> d_ccp(h_ccptrs);
    const DevBuf<void*> d_crp(h_crptrs);
    const DevBuf<const void*> d_ccrp(h_ccrptrs);
    const DevBuf<int32_t> d_accepts(std::vector<int32_t>(accepts.begin(), accepts.end()));

    DevBuf<__nv_bfloat16> d_vout(static_cast<size_t>(kB) * kSteps * geom.value_dim);
    DevBuf<__nv_bfloat16> d_nout(static_cast<size_t>(kB) * geom.value_dim);
    fill_bf16_sentinel(d_vout.ptr, d_vout.count, stream.handle);
    fill_bf16_sentinel(d_nout.ptr, d_nout.count, stream.handle);

    // 1. Verify window (non-mutating).
    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_cqkv.ptr;
    vp.z = d_cz.ptr;
    vp.a = d_ca.ptr;
    vp.b = d_cb.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = d_vout.ptr;
    vp.d_state_ptrs = d_csp.ptr;
    vp.d_conv_ptrs = d_ccp.ptr;
    vp.d_commit_row_ptrs = d_crp.ptr;
    vp.batch_size = kB;
    vp.num_steps = kSteps;
    vp.cfg = cfg;
    ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);

    // 2. Commit replay using device-resident d_accept_counts = {0, 1, 2, 3, 5, 8}.
    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = d_sp.ptr;
    crp.d_conv_ptrs = d_cp.ptr;
    crp.d_commit_row_ptrs = d_ccrp.ptr;
    crp.d_accept_counts = d_accepts.ptr;
    crp.batch_size = kB;
    crp.max_spec_steps = kSteps;
    crp.cfg = cfg;
    ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);

    std::vector<std::vector<float>> committed_s(kB);
    std::vector<std::vector<float>> committed_c(kB);
    for (int b = 0; b < kB; ++b) {
        committed_s[b] = d_states[b]->download(stream.handle);
        committed_c[b] = d_convs[b]->download(stream.handle);
    }

    // Slot 0 (n_keep == 0): state & conv 100% untouched.
    EXPECT_EQ(std::memcmp(slot_init_s[0].data(), committed_s[0].data(), geom.state_bytes_per_layer),
              0);
    EXPECT_EQ(std::memcmp(slot_init_c[0].data(), committed_c[0].data(),
                          geom.conv_history_bytes_per_layer),
              0);

    // Golden checks on slot 4 (accept5) and slot 5 (accept8) post-commit state & conv.
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept5_state_ref"),
                  f32_to_f64(transpose_state_f32(committed_s[4], cfg.n_v_heads, cfg.head_k_dim)),
                  1.0e-4, 0.99999, "accept5 state vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept5_conv_ref"), f32_to_f64(committed_c[4]),
                  1.0e-4, 0.99999, "accept5 conv vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept8_state_ref"),
                  f32_to_f64(transpose_state_f32(committed_s[5], cfg.n_v_heads, cfg.head_k_dim)),
                  1.0e-4, 0.99999, "accept8 state vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept8_conv_ref"), f32_to_f64(committed_c[5]),
                  1.0e-4, 0.99999, "accept8 conv vs golden");

    // 3. Advance 1 subsequent decode step on all 6 slots.
    GdnStepDecodeParams sp{};
    sp.qkv_in = d_nqkv.ptr;
    sp.z = d_nz.ptr;
    sp.a = d_na.ptr;
    sp.b = d_nb.ptr;
    sp.conv_w = d_cw.ptr;
    sp.a_log = d_al.ptr;
    sp.dt_bias = d_dt.ptr;
    sp.norm_w = d_nw.ptr;
    sp.out = d_nout.ptr;
    sp.d_state_ptrs = d_sp.ptr;
    sp.d_conv_ptrs = d_cp.ptr;
    sp.batch_size = kB;
    sp.cfg = cfg;
    ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);

    const auto next_out_all = d_nout.download(stream.handle);

    // Golden checks on accept5_next and accept8_next.
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept5_next_out_ref_f32"),
                  bf16_to_f64(std::span<const __nv_bfloat16>(next_out_all)
                                  .subspan(4U * geom.value_dim, geom.value_dim)),
                  5.0e-3, 0.9999, "accept5 next_out vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept5_next_conv_ref"),
                  f32_to_f64(d_convs[4]->download(stream.handle)), 1.0e-4, 0.99999,
                  "accept5 next_conv vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept8_next_out_ref_f32"),
                  bf16_to_f64(std::span<const __nv_bfloat16>(next_out_all)
                                  .subspan(5U * geom.value_dim, geom.value_dim)),
                  5.0e-3, 0.9999, "accept8 next_out vs golden");
    expect_parity(read_f64(pkg, "gdn_decode_replay.accept8_next_conv_ref"),
                  f32_to_f64(d_convs[5]->download(stream.handle)), 1.0e-4, 0.99999,
                  "accept8 next_conv vs golden");

    // 4. Bit-exactness check: compare every slot against clean sequential decode that NEVER ran
    //    the rejected tokens!
    for (int b = 0; b < kB; ++b) {
        DevBuf<float> d_rs(slot_init_s[b]);
        DevBuf<float> d_rc(slot_init_c[b]);
        DevBuf<__nv_bfloat16> d_ro(geom.value_dim);
        const DevBuf<float*> d_rsp(std::vector<float*>{d_rs.ptr});
        const DevBuf<float*> d_rcp(std::vector<float*>{d_rc.ptr});

        for (int t = 0; t < accepts[b]; ++t) {
            GdnStepDecodeParams ref_sp{};
            ref_sp.qkv_in = d_cqkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
            ref_sp.z = d_cz.ptr + (static_cast<size_t>(t) * geom.value_dim);
            ref_sp.a = d_ca.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            ref_sp.b = d_cb.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
            ref_sp.conv_w = d_cw.ptr;
            ref_sp.a_log = d_al.ptr;
            ref_sp.dt_bias = d_dt.ptr;
            ref_sp.norm_w = d_nw.ptr;
            ref_sp.out = d_ro.ptr;
            ref_sp.d_state_ptrs = d_rsp.ptr;
            ref_sp.d_conv_ptrs = d_rcp.ptr;
            ref_sp.batch_size = 1;
            ref_sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(ref_sp, stream.handle), WARP_OK);
        }

        const auto ref_comm_s = d_rs.download(stream.handle);
        const auto ref_comm_c = d_rc.download(stream.handle);
        ASSERT_EQ(std::memcmp(ref_comm_s.data(), committed_s[b].data(), geom.state_bytes_per_layer),
                  0)
            << "Slot " << b << " post-commit state not bit-exact";
        ASSERT_EQ(std::memcmp(ref_comm_c.data(), committed_c[b].data(),
                              geom.conv_history_bytes_per_layer),
                  0)
            << "Slot " << b << " post-commit conv not bit-exact";

        // Now run the 1 subsequent step on the clean reference.
        GdnStepDecodeParams ref_next{};
        ref_next.qkv_in = d_nqkv.ptr;
        ref_next.z = d_nz.ptr;
        ref_next.a = d_na.ptr;
        ref_next.b = d_nb.ptr;
        ref_next.conv_w = d_cw.ptr;
        ref_next.a_log = d_al.ptr;
        ref_next.dt_bias = d_dt.ptr;
        ref_next.norm_w = d_nw.ptr;
        ref_next.out = d_ro.ptr;
        ref_next.d_state_ptrs = d_rsp.ptr;
        ref_next.d_conv_ptrs = d_rcp.ptr;
        ref_next.batch_size = 1;
        ref_next.cfg = cfg;
        ASSERT_EQ(gdn_step_decode(ref_next, stream.handle), WARP_OK);

        const auto ref_next_s = d_rs.download(stream.handle);
        const auto ref_next_c = d_rc.download(stream.handle);
        const auto ref_next_o = d_ro.download(stream.handle);
        const auto got_next_s = d_states[b]->download(stream.handle);
        const auto got_next_c = d_convs[b]->download(stream.handle);

        ASSERT_EQ(std::memcmp(ref_next_s.data(), got_next_s.data(), geom.state_bytes_per_layer), 0)
            << "Slot " << b << " post-next state not bit-exact";
        ASSERT_EQ(
            std::memcmp(ref_next_c.data(), got_next_c.data(), geom.conv_history_bytes_per_layer), 0)
            << "Slot " << b << " post-next conv not bit-exact";
        ASSERT_EQ(std::memcmp(ref_next_o.data(),
                              next_out_all.data() + (static_cast<size_t>(b) * geom.value_dim),
                              static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16)),
                  0)
            << "Slot " << b << " post-next out not bit-exact";
    }
}

TEST(GdnDecodeReplayGpu, CudaGraphCaptureVerifyAndCommitReplay) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    constexpr int kB = 4;
    constexpr int kSteps = 8;

    const auto init_state = transpose_state_f32(read_f32(pkg, "gdn_decode_replay.init_state"),
                                                cfg.n_v_heads, cfg.head_k_dim);
    const auto init_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
    auto rep = [](const auto& v) {
        std::vector<typename std::decay_t<decltype(v)>::value_type> out;
        out.reserve(v.size() * kB);
        for (int i = 0; i < kB; ++i) {
            out.insert(out.end(), v.begin(), v.end());
        }
        return out;
    };
    const DevBuf<__nv_bfloat16> d_qkv(rep(read_bf16(pkg, "gdn_decode_replay.cand_qkv")));
    const DevBuf<__nv_bfloat16> d_z(rep(read_bf16(pkg, "gdn_decode_replay.cand_z")));
    const DevBuf<__nv_bfloat16> d_a(rep(read_bf16(pkg, "gdn_decode_replay.cand_a")));
    const DevBuf<__nv_bfloat16> d_b(rep(read_bf16(pkg, "gdn_decode_replay.cand_b")));
    const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
    const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
    const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
    const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));

    auto make_state_set = [&]() {
        struct Set {
            std::vector<std::unique_ptr<DevBuf<float>>> s;
            std::vector<std::unique_ptr<DevBuf<float>>> c;
            std::vector<std::unique_ptr<DevBuf<uint32_t>>> cr;
            std::unique_ptr<DevBuf<float*>> sp;
            std::unique_ptr<DevBuf<float*>> cp;
            std::unique_ptr<DevBuf<const float*>> csp;
            std::unique_ptr<DevBuf<const float*>> ccp;
            std::unique_ptr<DevBuf<void*>> crp;
            std::unique_ptr<DevBuf<const void*>> ccrp;
            std::unique_ptr<DevBuf<__nv_bfloat16>> out;
        } res;
        std::vector<float*> sp_h, cp_h;
        std::vector<const float*> csp_h, ccp_h;
        std::vector<void*> crp_h;
        std::vector<const void*> ccrp_h;
        for (int b = 0; b < kB; ++b) {
            res.s.push_back(std::make_unique<DevBuf<float>>(init_state));
            res.c.push_back(std::make_unique<DevBuf<float>>(init_conv));
            res.cr.push_back(std::make_unique<DevBuf<uint32_t>>(
                (kSteps * geom.commit_row_bytes_per_layer) / 4U));
            sp_h.push_back(res.s.back()->ptr);
            cp_h.push_back(res.c.back()->ptr);
            csp_h.push_back(res.s.back()->ptr);
            ccp_h.push_back(res.c.back()->ptr);
            crp_h.push_back(res.cr.back()->ptr);
            ccrp_h.push_back(res.cr.back()->ptr);
        }
        res.sp = std::make_unique<DevBuf<float*>>(sp_h);
        res.cp = std::make_unique<DevBuf<float*>>(cp_h);
        res.csp = std::make_unique<DevBuf<const float*>>(csp_h);
        res.ccp = std::make_unique<DevBuf<const float*>>(ccp_h);
        res.crp = std::make_unique<DevBuf<void*>>(crp_h);
        res.ccrp = std::make_unique<DevBuf<const void*>>(ccrp_h);
        res.out = std::make_unique<DevBuf<__nv_bfloat16>>(static_cast<size_t>(kB) * kSteps *
                                                          geom.value_dim);
        return res;
    };

    auto graph_set = make_state_set();
    auto eager_set = make_state_set();
    DevBuf<int32_t> d_accepts(std::vector<int32_t>{0, 0, 0, 0});

    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_qkv.ptr;
    vp.z = d_z.ptr;
    vp.a = d_a.ptr;
    vp.b = d_b.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = graph_set.out->ptr;
    vp.d_state_ptrs = graph_set.csp->ptr;
    vp.d_conv_ptrs = graph_set.ccp->ptr;
    vp.d_commit_row_ptrs = graph_set.crp->ptr;
    vp.batch_size = kB;
    vp.num_steps = kSteps;
    vp.cfg = cfg;

    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = graph_set.sp->ptr;
    crp.d_conv_ptrs = graph_set.cp->ptr;
    crp.d_commit_row_ptrs = graph_set.ccrp->ptr;
    crp.d_accept_counts = d_accepts.ptr;
    crp.batch_size = kB;
    crp.max_spec_steps = kSteps;
    crp.cfg = cfg;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);
    ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);

    size_t num_nodes = 0U;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    EXPECT_GE(num_nodes, 2U);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);

    const std::array<std::array<int32_t, kB>, 3> rounds{{
        {0, 8, 2, 5},
        {7, 1, 0, 4},
        {8, 0, 8, 1},
    }};
    for (const auto& r : rounds) {
        ASSERT_EQ(cudaMemcpyAsync(d_accepts.ptr, r.data(), sizeof(r), cudaMemcpyHostToDevice,
                                  stream.handle),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream.handle), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    // Eager reference across identical rounds.
    vp.out = eager_set.out->ptr;
    vp.d_state_ptrs = eager_set.csp->ptr;
    vp.d_conv_ptrs = eager_set.ccp->ptr;
    vp.d_commit_row_ptrs = eager_set.crp->ptr;
    crp.d_state_ptrs = eager_set.sp->ptr;
    crp.d_conv_ptrs = eager_set.cp->ptr;
    crp.d_commit_row_ptrs = eager_set.ccrp->ptr;
    for (const auto& r : rounds) {
        ASSERT_EQ(cudaMemcpyAsync(d_accepts.ptr, r.data(), sizeof(r), cudaMemcpyHostToDevice,
                                  stream.handle),
                  cudaSuccess);
        ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);
        ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto g_out = graph_set.out->download(stream.handle);
    const auto e_out = eager_set.out->download(stream.handle);
    EXPECT_EQ(std::memcmp(g_out.data(), e_out.data(), g_out.size() * sizeof(__nv_bfloat16)), 0);
    for (int b = 0; b < kB; ++b) {
        const auto gs = graph_set.s[b]->download(stream.handle);
        const auto es = eager_set.s[b]->download(stream.handle);
        const auto gc = graph_set.c[b]->download(stream.handle);
        const auto ec = eager_set.c[b]->download(stream.handle);
        EXPECT_EQ(std::memcmp(gs.data(), es.data(), geom.state_bytes_per_layer), 0);
        EXPECT_EQ(std::memcmp(gc.data(), ec.data(), geom.conv_history_bytes_per_layer), 0);
    }

    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(GdnDecodeReplayGpu, CudaGraphCaptureStepDecodeClusterDims) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);
    ASSERT_EQ(geom.group_size, 2); // Exercises __cluster_dims__(2,1,1) decode kernel.

    const auto base_state = transpose_state_f32(read_f32(pkg, "gdn_decode_replay.init_state"),
                                                cfg.n_v_heads, cfg.head_k_dim);
    const auto base_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
    const auto cand_qkv = read_bf16(pkg, "gdn_decode_replay.cand_qkv");
    const auto cand_z = read_bf16(pkg, "gdn_decode_replay.cand_z");
    const auto cand_a = read_bf16(pkg, "gdn_decode_replay.cand_a");
    const auto cand_b = read_bf16(pkg, "gdn_decode_replay.cand_b");
    const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
    const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
    const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
    const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));

    constexpr int kReplaySteps = 4;
    for (const int batch_size : {1, 4}) {
        std::vector<std::unique_ptr<DevBuf<float>>> gs, gc, es, ec;
        std::vector<float*> g_sp_h, g_cp_h, e_sp_h, e_cp_h;
        for (int b = 0; b < batch_size; ++b) {
            auto st_init = base_state;
            auto cv_init = base_conv;
            const float scale = 1.0F + (0.15F * static_cast<float>(b));
            for (float& x : st_init) {
                x *= scale;
            }
            for (float& x : cv_init) {
                x += 0.1F * static_cast<float>(b);
            }
            gs.push_back(std::make_unique<DevBuf<float>>(st_init));
            gc.push_back(std::make_unique<DevBuf<float>>(cv_init));
            es.push_back(std::make_unique<DevBuf<float>>(st_init));
            ec.push_back(std::make_unique<DevBuf<float>>(cv_init));
            g_sp_h.push_back(gs.back()->ptr);
            g_cp_h.push_back(gc.back()->ptr);
            e_sp_h.push_back(es.back()->ptr);
            e_cp_h.push_back(ec.back()->ptr);
        }
        const DevBuf<float*> d_g_sp(g_sp_h);
        const DevBuf<float*> d_g_cp(g_cp_h);
        const DevBuf<float*> d_e_sp(e_sp_h);
        const DevBuf<float*> d_e_cp(e_cp_h);

        DevBuf<__nv_bfloat16> d_step_qkv(static_cast<size_t>(batch_size) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_step_z(static_cast<size_t>(batch_size) * geom.value_dim);
        DevBuf<__nv_bfloat16> d_step_a(static_cast<size_t>(batch_size) * cfg.n_v_heads);
        DevBuf<__nv_bfloat16> d_step_b(static_cast<size_t>(batch_size) * cfg.n_v_heads);
        DevBuf<__nv_bfloat16> d_g_out(static_cast<size_t>(batch_size) * geom.value_dim);
        DevBuf<__nv_bfloat16> d_e_out(static_cast<size_t>(batch_size) * geom.value_dim);

        GdnStepDecodeParams gsp{};
        gsp.qkv_in = d_step_qkv.ptr;
        gsp.z = d_step_z.ptr;
        gsp.a = d_step_a.ptr;
        gsp.b = d_step_b.ptr;
        gsp.conv_w = d_cw.ptr;
        gsp.a_log = d_al.ptr;
        gsp.dt_bias = d_dt.ptr;
        gsp.norm_w = d_nw.ptr;
        gsp.out = d_g_out.ptr;
        gsp.d_state_ptrs = d_g_sp.ptr;
        gsp.d_conv_ptrs = d_g_cp.ptr;
        gsp.batch_size = batch_size;
        gsp.cfg = cfg;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_EQ(gdn_step_decode(gsp, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph), cudaSuccess);
        ASSERT_NE(graph, nullptr);
        size_t num_nodes = 0U;
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
        EXPECT_GE(num_nodes, 1U);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);

        GdnStepDecodeParams esp = gsp;
        esp.out = d_e_out.ptr;
        esp.d_state_ptrs = d_e_sp.ptr;
        esp.d_conv_ptrs = d_e_cp.ptr;

        for (int t = 0; t < kReplaySteps; ++t) {
            std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(batch_size) * geom.conv_dim);
            std::vector<__nv_bfloat16> h_z(static_cast<size_t>(batch_size) * geom.value_dim);
            std::vector<__nv_bfloat16> h_a(static_cast<size_t>(batch_size) * cfg.n_v_heads);
            std::vector<__nv_bfloat16> h_b(static_cast<size_t>(batch_size) * cfg.n_v_heads);
            for (int b = 0; b < batch_size; ++b) {
                const int src_step = (t + b) % 8;
                std::memcpy(h_qkv.data() + (static_cast<size_t>(b) * geom.conv_dim),
                            cand_qkv.data() + (static_cast<size_t>(src_step) * geom.conv_dim),
                            static_cast<size_t>(geom.conv_dim) * sizeof(__nv_bfloat16));
                std::memcpy(h_z.data() + (static_cast<size_t>(b) * geom.value_dim),
                            cand_z.data() + (static_cast<size_t>(src_step) * geom.value_dim),
                            static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16));
                std::memcpy(h_a.data() + (static_cast<size_t>(b) * cfg.n_v_heads),
                            cand_a.data() + (static_cast<size_t>(src_step) * cfg.n_v_heads),
                            static_cast<size_t>(cfg.n_v_heads) * sizeof(__nv_bfloat16));
                std::memcpy(h_b.data() + (static_cast<size_t>(b) * cfg.n_v_heads),
                            cand_b.data() + (static_cast<size_t>(src_step) * cfg.n_v_heads),
                            static_cast<size_t>(cfg.n_v_heads) * sizeof(__nv_bfloat16));
            }
            d_step_qkv.upload(h_qkv, stream.handle);
            d_step_z.upload(h_z, stream.handle);
            d_step_a.upload(h_a, stream.handle);
            d_step_b.upload(h_b, stream.handle);
            fill_bf16_sentinel(d_g_out.ptr, d_g_out.count, stream.handle);
            fill_bf16_sentinel(d_e_out.ptr, d_e_out.count, stream.handle);

            ASSERT_EQ(cudaGraphLaunch(exec, stream.handle), cudaSuccess);
            ASSERT_EQ(gdn_step_decode(esp, stream.handle), WARP_OK);

            const auto g_out = d_g_out.download(stream.handle);
            const auto e_out = d_e_out.download(stream.handle);
            ASSERT_EQ(std::memcmp(g_out.data(), e_out.data(), g_out.size() * sizeof(__nv_bfloat16)),
                      0)
                << "B=" << batch_size << " step=" << t << " graph decode out diverged";
        }

        for (int b = 0; b < batch_size; ++b) {
            const auto g_s = gs[static_cast<size_t>(b)]->download(stream.handle);
            const auto e_s = es[static_cast<size_t>(b)]->download(stream.handle);
            const auto g_c = gc[static_cast<size_t>(b)]->download(stream.handle);
            const auto e_c = ec[static_cast<size_t>(b)]->download(stream.handle);
            ASSERT_EQ(std::memcmp(g_s.data(), e_s.data(), geom.state_bytes_per_layer), 0)
                << "B=" << batch_size << " slot=" << b << " graph decode state diverged";
            ASSERT_EQ(std::memcmp(g_c.data(), e_c.data(), geom.conv_history_bytes_per_layer), 0)
                << "B=" << batch_size << " slot=" << b << " graph decode conv diverged";
        }

        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

TEST(GdnDecodeReplayGpu, ActivePdlScopeParityAcrossAllLaunchers) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    constexpr int kPrefillT = 73;
    constexpr int kSpecSteps = 8;
    const DevBuf<__nv_bfloat16> d_pqkv(read_bf16(pkg, "gdn_silu_seq.qkv"));
    const DevBuf<__nv_bfloat16> d_pz(read_bf16(pkg, "gdn_silu_seq.z"));
    const DevBuf<__nv_bfloat16> d_pa(read_bf16(pkg, "gdn_silu_seq.a"));
    const DevBuf<__nv_bfloat16> d_pb(read_bf16(pkg, "gdn_silu_seq.b"));
    const DevBuf<__nv_bfloat16> d_pcw(read_bf16(pkg, "gdn_silu_seq.conv_w"));
    const DevBuf<float> d_pal(read_f32(pkg, "gdn_silu_seq.a_log"));
    const DevBuf<float> d_pdt(read_f32(pkg, "gdn_silu_seq.dt_bias"));
    const DevBuf<__nv_bfloat16> d_pnw(read_bf16(pkg, "gdn_silu_seq.norm_w"));

    const DevBuf<__nv_bfloat16> d_cqkv(read_bf16(pkg, "gdn_decode_replay.cand_qkv"));
    const DevBuf<__nv_bfloat16> d_cz(read_bf16(pkg, "gdn_decode_replay.cand_z"));
    const DevBuf<__nv_bfloat16> d_ca(read_bf16(pkg, "gdn_decode_replay.cand_a"));
    const DevBuf<__nv_bfloat16> d_cb(read_bf16(pkg, "gdn_decode_replay.cand_b"));
    const DevBuf<__nv_bfloat16> d_nqkv(read_bf16(pkg, "gdn_decode_replay.next_qkv"));
    const DevBuf<__nv_bfloat16> d_nz(read_bf16(pkg, "gdn_decode_replay.next_z"));
    const DevBuf<__nv_bfloat16> d_na(read_bf16(pkg, "gdn_decode_replay.next_a"));
    const DevBuf<__nv_bfloat16> d_nb(read_bf16(pkg, "gdn_decode_replay.next_b"));
    const DevBuf<__nv_bfloat16> d_dcw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
    const DevBuf<float> d_dal(read_f32(pkg, "gdn_decode_replay.a_log"));
    const DevBuf<float> d_ddt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
    const DevBuf<__nv_bfloat16> d_dnw(read_bf16(pkg, "gdn_decode_replay.norm_w"));
    const DevBuf<int32_t> d_acc(std::vector<int32_t>{5});

    struct RunResult {
        std::vector<__nv_bfloat16> mixed;
        std::vector<__nv_bfloat16> stand_out;
        std::vector<float> stand_state;
        std::vector<__nv_bfloat16> fused_out;
        std::vector<__nv_bfloat16> step_out;
        std::vector<__nv_bfloat16> verify_out;
        std::vector<__nv_bfloat16> post_commit_out;
        std::vector<float> final_state;
        std::vector<float> final_conv;
    };

    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kPrefillT, 1, false);
    auto run_chain = [&](bool use_pdl) -> RunResult {
        DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
        DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kPrefillT) * geom.conv_dim);
        DevBuf<__nv_bfloat16> d_stand_out(static_cast<size_t>(kPrefillT) * geom.value_dim);
        DevBuf<float> d_stand_state(geom.state_elems_per_layer);
        DevBuf<__nv_bfloat16> d_fused_out(static_cast<size_t>(kPrefillT) * geom.value_dim);
        DevBuf<float> d_live_state(geom.state_elems_per_layer);
        DevBuf<float> d_live_conv(geom.conv_history_elems_per_layer);
        DevBuf<uint32_t> d_commit((kSpecSteps * geom.commit_row_bytes_per_layer) / 4U);
        DevBuf<__nv_bfloat16> d_step_out(2U * geom.value_dim);
        DevBuf<__nv_bfloat16> d_verify_out(kSpecSteps * geom.value_dim);
        DevBuf<__nv_bfloat16> d_post_out(geom.value_dim);

        const DevBuf<float*> d_sp(std::vector<float*>{d_live_state.ptr});
        const DevBuf<float*> d_cp(std::vector<float*>{d_live_conv.ptr});
        const DevBuf<const float*> d_csp(std::vector<const float*>{d_live_state.ptr});
        const DevBuf<const float*> d_ccp(std::vector<const float*>{d_live_conv.ptr});
        const DevBuf<void*> d_crp(std::vector<void*>{d_commit.ptr});
        const DevBuf<const void*> d_ccrp(std::vector<const void*>{d_commit.ptr});

        fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
        fill_bf16_sentinel(d_stand_out.ptr, d_stand_out.count, stream.handle);
        fill_f32_sentinel(d_stand_state.ptr, d_stand_state.count, stream.handle);
        fill_bf16_sentinel(d_fused_out.ptr, d_fused_out.count, stream.handle);
        fill_f32_sentinel(d_live_state.ptr, d_live_state.count, stream.handle);
        fill_f32_sentinel(d_live_conv.ptr, d_live_conv.count, stream.handle);
        fill_f32_sentinel(d_commit.ptr, d_commit.count, stream.handle);
        fill_bf16_sentinel(d_step_out.ptr, d_step_out.count, stream.handle);
        fill_bf16_sentinel(d_verify_out.ptr, d_verify_out.count, stream.handle);
        fill_bf16_sentinel(d_post_out.ptr, d_post_out.count, stream.handle);
        fill_f32_sentinel(d_scratch.ptr, d_scratch.count, stream.handle);

        auto launch_all = [&]() {
            GdnConv4PrefillParams cp{};
            cp.qkv_in = d_pqkv.ptr;
            cp.conv_w = d_pcw.ptr;
            cp.mixed_qkv_out = d_mixed.ptr;
            cp.final_conv_state = d_live_conv.ptr;
            cp.total_tokens = kPrefillT;
            cp.num_seqs = 1;
            cp.cfg = cfg;
            ASSERT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_OK);
            if (use_pdl) {
                EXPECT_TRUE(warp::pdl_thread_state().active);
                EXPECT_FALSE(warp::pdl_thread_state().first_plain);
            }

            GdnRecurrenceChunkedParams srp{};
            srp.mixed_qkv = d_mixed.ptr;
            srp.z = d_pz.ptr;
            srp.a = d_pa.ptr;
            srp.b = d_pb.ptr;
            srp.a_log = d_pal.ptr;
            srp.dt_bias = d_pdt.ptr;
            srp.norm_w = d_pnw.ptr;
            srp.out = d_stand_out.ptr;
            srp.final_state = d_stand_state.ptr;
            srp.total_tokens = kPrefillT;
            srp.num_seqs = 1;
            srp.scratch = d_scratch.ptr;
            srp.scratch_bytes = sc_bytes;
            srp.cfg = cfg;
            ASSERT_EQ(gdn_recurrence_chunked(srp, stream.handle), WARP_OK);

            GdnRecurrenceChunkedParams frp = srp;
            frp.mixed_qkv = d_pqkv.ptr;
            frp.conv_w = d_pcw.ptr;
            frp.out = d_fused_out.ptr;
            frp.final_state = d_live_state.ptr;
            frp.final_conv_state = d_live_conv.ptr;
            ASSERT_EQ(gdn_recurrence_chunked(frp, stream.handle), WARP_OK);

            // 2 consecutive decode steps (cluster_dims(2,1,1)) under active PDL.
            for (int t = 0; t < 2; ++t) {
                GdnStepDecodeParams sp{};
                sp.qkv_in = d_cqkv.ptr + (static_cast<size_t>(t) * geom.conv_dim);
                sp.z = d_cz.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.a = d_ca.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.b = d_cb.ptr + (static_cast<size_t>(t) * cfg.n_v_heads);
                sp.conv_w = d_dcw.ptr;
                sp.a_log = d_dal.ptr;
                sp.dt_bias = d_ddt.ptr;
                sp.norm_w = d_dnw.ptr;
                sp.out = d_step_out.ptr + (static_cast<size_t>(t) * geom.value_dim);
                sp.d_state_ptrs = d_sp.ptr;
                sp.d_conv_ptrs = d_cp.ptr;
                sp.batch_size = 1;
                sp.cfg = cfg;
                ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
            }

            GdnVerifyWindowParams vp{};
            vp.qkv_in = d_cqkv.ptr;
            vp.z = d_cz.ptr;
            vp.a = d_ca.ptr;
            vp.b = d_cb.ptr;
            vp.conv_w = d_dcw.ptr;
            vp.a_log = d_dal.ptr;
            vp.dt_bias = d_ddt.ptr;
            vp.norm_w = d_dnw.ptr;
            vp.out = d_verify_out.ptr;
            vp.d_state_ptrs = d_csp.ptr;
            vp.d_conv_ptrs = d_ccp.ptr;
            vp.d_commit_row_ptrs = d_crp.ptr;
            vp.batch_size = 1;
            vp.num_steps = kSpecSteps;
            vp.cfg = cfg;
            ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);

            GdnCommitReplayParams crp{};
            crp.d_state_ptrs = d_sp.ptr;
            crp.d_conv_ptrs = d_cp.ptr;
            crp.d_commit_row_ptrs = d_ccrp.ptr;
            crp.d_accept_counts = d_acc.ptr;
            crp.batch_size = 1;
            crp.max_spec_steps = kSpecSteps;
            crp.cfg = cfg;
            ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);

            GdnStepDecodeParams post_sp{};
            post_sp.qkv_in = d_nqkv.ptr;
            post_sp.z = d_nz.ptr;
            post_sp.a = d_na.ptr;
            post_sp.b = d_nb.ptr;
            post_sp.conv_w = d_dcw.ptr;
            post_sp.a_log = d_dal.ptr;
            post_sp.dt_bias = d_ddt.ptr;
            post_sp.norm_w = d_dnw.ptr;
            post_sp.out = d_post_out.ptr;
            post_sp.d_state_ptrs = d_sp.ptr;
            post_sp.d_conv_ptrs = d_cp.ptr;
            post_sp.batch_size = 1;
            post_sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(post_sp, stream.handle), WARP_OK);
        };

        if (use_pdl) {
            const warp::PdlScope pdl;
            launch_all();
        } else {
            launch_all();
        }

        return RunResult{
            .mixed = d_mixed.download(stream.handle),
            .stand_out = d_stand_out.download(stream.handle),
            .stand_state = d_stand_state.download(stream.handle),
            .fused_out = d_fused_out.download(stream.handle),
            .step_out = d_step_out.download(stream.handle),
            .verify_out = d_verify_out.download(stream.handle),
            .post_commit_out = d_post_out.download(stream.handle),
            .final_state = d_live_state.download(stream.handle),
            .final_conv = d_live_conv.download(stream.handle),
        };
    };

    const RunResult plain = run_chain(false);
    const RunResult pdl = run_chain(true);

    EXPECT_EQ(std::memcmp(plain.mixed.data(), pdl.mixed.data(),
                          plain.mixed.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.stand_out.data(), pdl.stand_out.data(),
                          plain.stand_out.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.stand_state.data(), pdl.stand_state.data(),
                          plain.stand_state.size() * sizeof(float)),
              0);
    EXPECT_EQ(std::memcmp(plain.fused_out.data(), pdl.fused_out.data(),
                          plain.fused_out.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.step_out.data(), pdl.step_out.data(),
                          plain.step_out.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.verify_out.data(), pdl.verify_out.data(),
                          plain.verify_out.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.post_commit_out.data(), pdl.post_commit_out.data(),
                          plain.post_commit_out.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(plain.final_state.data(), pdl.final_state.data(),
                          plain.final_state.size() * sizeof(float)),
              0);
    EXPECT_EQ(std::memcmp(plain.final_conv.data(), pdl.final_conv.data(),
                          plain.final_conv.size() * sizeof(float)),
              0);
}

TEST(GdnDecodeReplayGpu, GdnStatePoolAsyncD2hH2dDeferralSnapshotRoundTrip) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream compute_stream;
    ScopedStream copy_stream;
    ScopedStream other_stream;
    ASSERT_NO_FATAL_FAILURE(compute_stream.init());
    ASSERT_NO_FATAL_FAILURE(copy_stream.init());
    ASSERT_NO_FATAL_FAILURE(other_stream.init());

    ScopedEvent def_ready_0;
    ScopedEvent d2h_done_0;
    ScopedEvent def_ready_1;
    ScopedEvent d2h_done_1;
    ScopedEvent h2d_done;
    ASSERT_NO_FATAL_FAILURE(def_ready_0.init());
    ASSERT_NO_FATAL_FAILURE(d2h_done_0.init());
    ASSERT_NO_FATAL_FAILURE(def_ready_1.init());
    ASSERT_NO_FATAL_FAILURE(d2h_done_1.init());
    ASSERT_NO_FATAL_FAILURE(h2d_done.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 64U;
    res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(compute_stream.handle);
    auto res_out = PhysicalPageReservoir::create(*ops_out.value, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(*ops_out.value);
    ASSERT_EQ(quiescer.register_stream(reinterpret_cast<VmmStreamHandle>(compute_stream.handle)),
              WARP_OK);
    ASSERT_EQ(quiescer.register_stream(reinterpret_cast<VmmStreamHandle>(copy_stream.handle)),
              WARP_OK);
    ASSERT_EQ(quiescer.register_stream(reinterpret_cast<VmmStreamHandle>(other_stream.handle)),
              WARP_OK);

    constexpr int kLayers = 4;
    GdnStatePoolConfig pcfg{};
    pcfg.layer_cfg = cfg;
    pcfg.n_layers = kLayers;
    pcfg.max_slots = 4;
    pcfg.initial_active_slots = 3;
    pcfg.max_spec_steps = 8;

    const size_t snap_bytes = static_cast<size_t>(gdn_snapshot_pinned_bytes(kLayers, 1, cfg));
    PinnedHostMemory pinned_mgr(snap_bytes * 4U);

    {
        auto pool_out = GdnStatePool::create(*reservoir, quiescer, pcfg);
        ASSERT_TRUE(pool_out.ok()) << pool_out.error;
        GdnStatePool pool = std::move(*pool_out.value);
        ASSERT_EQ(pool.slot_bytes(), snap_bytes);

        auto s0 = pool.acquire_slot();
        auto s1 = pool.acquire_slot();
        auto s2 = pool.acquire_slot();
        ASSERT_TRUE(s0.ok() && s1.ok() && s2.ok());
        const int slot0 = *s0.value;
        const int slot1 = *s1.value;
        const int slot2 = *s2.value;

        auto pin_a = pinned_mgr.reserve_unregistered(snap_bytes);
        auto pin_b = pinned_mgr.reserve_unregistered(snap_bytes);
        ASSERT_TRUE(pin_a.ok() && pin_b.ok());
        ASSERT_TRUE(pin_a.block->pin_with_cuda(HostRegisterMode::Portable).ok());
        ASSERT_TRUE(pin_b.block->pin_with_cuda(HostRegisterMode::Portable).ok());
        std::memset(pin_a.block->data(), 0xA5, snap_bytes);
        std::memset(pin_b.block->data(), 0x5A, snap_bytes);

        // Initialize slot0 and slot1 across all 4 layers with distinct patterns and run step decode.
        const auto init_state = transpose_state_f32(read_f32(pkg, "gdn_decode_replay.init_state"),
                                                    cfg.n_v_heads, cfg.head_k_dim);
        const auto init_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
        const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, "gdn_decode_replay.cand_qkv"));
        const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "gdn_decode_replay.cand_z"));
        const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, "gdn_decode_replay.cand_a"));
        const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, "gdn_decode_replay.cand_b"));
        const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
        const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
        const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
        const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));
        DevBuf<__nv_bfloat16> d_out0(geom.value_dim);
        DevBuf<__nv_bfloat16> d_out1(geom.value_dim);
        DevBuf<__nv_bfloat16> d_out_restored(geom.value_dim);

        std::vector<float*> s0_s(kLayers), s0_c(kLayers), s1_s(kLayers), s1_c(kLayers),
            s2_s(kLayers), s2_c(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto va_s0 = pool.slot_state_va(slot0, l);
            auto va_c0 = pool.slot_conv_va(slot0, l);
            auto va_s1 = pool.slot_state_va(slot1, l);
            auto va_c1 = pool.slot_conv_va(slot1, l);
            auto va_s2 = pool.slot_state_va(slot2, l);
            auto va_c2 = pool.slot_conv_va(slot2, l);
            ASSERT_TRUE(va_s0.ok() && va_c0.ok() && va_s1.ok() && va_c1.ok() && va_s2.ok() &&
                        va_c2.ok());
            s0_s[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_s0.value));
            s0_c[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_c0.value));
            s1_s[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_s1.value));
            s1_c[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_c1.value));
            s2_s[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_s2.value));
            s2_c[l] = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_c2.value));

            ASSERT_EQ(cudaMemcpyAsync(s0_s[l], init_state.data(), geom.state_bytes_per_layer,
                                      cudaMemcpyHostToDevice, compute_stream.handle),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(s0_c[l], init_conv.data(), geom.conv_history_bytes_per_layer,
                                      cudaMemcpyHostToDevice, compute_stream.handle),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(s1_s[l], init_state.data(), geom.state_bytes_per_layer,
                                      cudaMemcpyHostToDevice, other_stream.handle),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(s1_c[l], init_conv.data(), geom.conv_history_bytes_per_layer,
                                      cudaMemcpyHostToDevice, other_stream.handle),
                      cudaSuccess);
        }

        const DevBuf<float*> d_s0_s(s0_s);
        const DevBuf<float*> d_s0_c(s0_c);
        const DevBuf<float*> d_s1_s(s1_s);
        const DevBuf<float*> d_s1_c(s1_c);
        const DevBuf<float*> d_s2_s(s2_s);
        const DevBuf<float*> d_s2_c(s2_c);

        // Advance slot0 by step 0 across all 4 layers.
        for (int l = 0; l < kLayers; ++l) {
            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr + (static_cast<size_t>(l) * geom.conv_dim);
            sp.z = d_z.ptr + (static_cast<size_t>(l) * geom.value_dim);
            sp.a = d_a.ptr + (static_cast<size_t>(l) * cfg.n_v_heads);
            sp.b = d_b.ptr + (static_cast<size_t>(l) * cfg.n_v_heads);
            sp.conv_w = d_cw.ptr;
            sp.a_log = d_al.ptr;
            sp.dt_bias = d_dt.ptr;
            sp.norm_w = d_nw.ptr;
            sp.out = d_out0.ptr;
            sp.d_state_ptrs = d_s0_s.ptr + l;
            sp.d_conv_ptrs = d_s0_c.ptr + l;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, compute_stream.handle), WARP_OK);
        }

        // Capture golden copy of slot0 before evacuation & expected next-step output.
        std::vector<std::byte> expected_slot0(snap_bytes);
        ASSERT_EQ(cudaMemcpyAsync(expected_slot0.data(),
                                  reinterpret_cast<const void*>(
                                      static_cast<uintptr_t>(pool.slot_base_va(slot0))),
                                  snap_bytes, cudaMemcpyDeviceToHost, compute_stream.handle),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

        // Evacuate slot0 -> pinned A asynchronously while other_stream concurrently advances slot1!
        GdnSnapshotEvacuateParams ev0{};
        ev0.pool = &pool;
        ev0.slot_id = slot0;
        ev0.dst_pinned_host = pin_a.block->data();
        ev0.dst_capacity_bytes = snap_bytes;
        ev0.compute_stream = compute_stream.handle;
        ev0.copy_stream = copy_stream.handle;
        ev0.deferral_ready_event = def_ready_0.handle;
        ev0.d2h_done_event = d2h_done_0.handle;
        ASSERT_EQ(gdn_snapshot_evacuate_d2h_async(ev0), WARP_OK);

        // Immediately advance slot0 on compute_stream (step 5 on layer 0) to prove deferral snapshot
        // is atomic and captures the pre-advance state, while other_stream concurrently steps slot1!
        GdnStepDecodeParams sp_next{};
        sp_next.qkv_in = d_qkv.ptr + (5U * geom.conv_dim);
        sp_next.z = d_z.ptr + (5U * geom.value_dim);
        sp_next.a = d_a.ptr + (5U * cfg.n_v_heads);
        sp_next.b = d_b.ptr + (5U * cfg.n_v_heads);
        sp_next.conv_w = d_cw.ptr;
        sp_next.a_log = d_al.ptr;
        sp_next.dt_bias = d_dt.ptr;
        sp_next.norm_w = d_nw.ptr;
        sp_next.out = d_out0.ptr;
        sp_next.d_state_ptrs = d_s0_s.ptr;
        sp_next.d_conv_ptrs = d_s0_c.ptr;
        sp_next.batch_size = 1;
        sp_next.cfg = cfg;
        ASSERT_EQ(gdn_step_decode(sp_next, compute_stream.handle), WARP_OK);

        for (int l = 0; l < kLayers; ++l) {
            GdnStepDecodeParams sp1 = sp_next;
            sp1.qkv_in = d_qkv.ptr + (static_cast<size_t>(l + 2) * geom.conv_dim);
            sp1.z = d_z.ptr + (static_cast<size_t>(l + 2) * geom.value_dim);
            sp1.a = d_a.ptr + (static_cast<size_t>(l + 2) * cfg.n_v_heads);
            sp1.b = d_b.ptr + (static_cast<size_t>(l + 2) * cfg.n_v_heads);
            sp1.out = d_out1.ptr;
            sp1.d_state_ptrs = d_s1_s.ptr + l;
            sp1.d_conv_ptrs = d_s1_c.ptr + l;
            ASSERT_EQ(gdn_step_decode(sp1, other_stream.handle), WARP_OK);
        }

        // Back-to-back evacuation of slot1 serialized via prev_d2h_done_event = d2h_done_0!
        GdnSnapshotEvacuateParams ev1{};
        ev1.pool = &pool;
        ev1.slot_id = slot1;
        ev1.dst_pinned_host = pin_b.block->data();
        ev1.dst_capacity_bytes = snap_bytes;
        ev1.compute_stream = other_stream.handle;
        ev1.copy_stream = copy_stream.handle;
        ev1.prev_d2h_done_event = d2h_done_0.handle;
        ev1.deferral_ready_event = def_ready_1.handle;
        ev1.d2h_done_event = d2h_done_1.handle;
        ASSERT_EQ(gdn_snapshot_evacuate_d2h_async(ev1), WARP_OK);

        ASSERT_EQ(cudaStreamSynchronize(copy_stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(other_stream.handle), cudaSuccess);

        // Verify pinned snapshot A matches pre-advance slot0 bit-for-bit across all 4 layers.
        for (int l = 0; l < kLayers; ++l) {
            const size_t base = static_cast<size_t>(l) * geom.slot_bytes_per_layer;
            EXPECT_EQ(std::memcmp(expected_slot0.data() + base, pin_a.block->data() + base,
                                  geom.state_bytes_per_layer),
                      0);
            EXPECT_EQ(std::memcmp(expected_slot0.data() + base + geom.conv_offset_in_layer_bytes,
                                  pin_a.block->data() + base + geom.conv_offset_in_layer_bytes,
                                  geom.conv_history_bytes_per_layer),
                      0);
        }

        // Verify pinned snapshot B matches post-step slot1 bit-for-bit.
        std::vector<std::byte> actual_slot1(snap_bytes);
        ASSERT_EQ(cudaMemcpy(actual_slot1.data(),
                             reinterpret_cast<const void*>(
                                 static_cast<uintptr_t>(pool.slot_base_va(slot1))),
                             snap_bytes, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int l = 0; l < kLayers; ++l) {
            const size_t base = static_cast<size_t>(l) * geom.slot_bytes_per_layer;
            EXPECT_EQ(std::memcmp(actual_slot1.data() + base, pin_b.block->data() + base,
                                  geom.state_bytes_per_layer),
                      0);
            EXPECT_EQ(std::memcmp(actual_slot1.data() + base + geom.conv_offset_in_layer_bytes,
                                  pin_b.block->data() + base + geom.conv_offset_in_layer_bytes,
                                  geom.conv_history_bytes_per_layer),
                      0);
        }

        // Poison slot2 with sentinel, restore pinned snapshot A asynchronously into slot2, and
        // immediately run step 5 on compute_stream (synchronized solely by h2d_done_event).
        fill_f32_sentinel(reinterpret_cast<void*>(static_cast<uintptr_t>(pool.slot_base_va(slot2))),
                          snap_bytes / 4U, compute_stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

        GdnSnapshotRestoreParams rs{};
        rs.pool = &pool;
        rs.dst_slot_id = slot2;
        rs.src_pinned_host = pin_a.block->data();
        rs.src_bytes = snap_bytes;
        rs.copy_stream = copy_stream.handle;
        rs.compute_stream = compute_stream.handle;
        rs.h2d_done_event = h2d_done.handle;
        ASSERT_EQ(gdn_snapshot_restore_h2d_async(rs), WARP_OK);

        GdnStepDecodeParams sp_restored = sp_next;
        sp_restored.out = d_out_restored.ptr;
        sp_restored.d_state_ptrs = d_s2_s.ptr;
        sp_restored.d_conv_ptrs = d_s2_c.ptr;
        ASSERT_EQ(gdn_step_decode(sp_restored, compute_stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

        // Restored slot2 post-step output and layer 0 state/conv MUST match slot0 bit-for-bit!
        const auto out_orig = d_out0.download(compute_stream.handle);
        const auto out_rest = d_out_restored.download(compute_stream.handle);
        EXPECT_EQ(std::memcmp(out_orig.data(), out_rest.data(),
                              static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16)),
                  0);
        std::vector<float> s0_l0(geom.state_elems_per_layer), s2_l0(geom.state_elems_per_layer);
        ASSERT_EQ(
            cudaMemcpy(s0_l0.data(), s0_s[0], geom.state_bytes_per_layer, cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(s2_l0.data(), s2_s[0], geom.state_bytes_per_layer, cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_EQ(std::memcmp(s0_l0.data(), s2_l0.data(), geom.state_bytes_per_layer), 0);

        ASSERT_EQ(pool.release_slot(slot0), WARP_OK);
        ASSERT_EQ(pool.release_slot(slot1), WARP_OK);
        ASSERT_EQ(pool.release_slot(slot2), WARP_OK);
        pool.reset();
        pin_a.block->reset();
        pin_b.block->reset();
    }

    // Zero leaked 2 MiB VMM pages and zero leaked pinned host bytes after teardown!
    EXPECT_EQ(reservoir->in_use_pages(), 0U);
    EXPECT_EQ(pinned_mgr.active_pinned_bytes(), 0U);

    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(compute_stream.handle)),
              WARP_OK);
    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(copy_stream.handle)),
              WARP_OK);
    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(other_stream.handle)),
              WARP_OK);
}

TEST(GdnDecodeReplayGpu, GdnStatePoolParkUnparkResizeOnSilicon) {
    const GoldenPackage pkg = open_gdn_golden();
    ASSERT_FALSE(HasFailure());

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 32U;
    res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(stream.handle);
    auto res_out = PhysicalPageReservoir::create(*ops_out.value, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(*ops_out.value);
    ASSERT_EQ(quiescer.register_stream(reinterpret_cast<VmmStreamHandle>(stream.handle)), WARP_OK);

    GdnStatePoolConfig pcfg{};
    pcfg.layer_cfg = cfg;
    pcfg.n_layers = 2;
    pcfg.max_slots = 3;
    pcfg.initial_active_slots = 2;
    pcfg.max_spec_steps = 4;

    const auto init_state = transpose_state_f32(read_f32(pkg, "gdn_decode_replay.init_state"),
                                                cfg.n_v_heads, cfg.head_k_dim);
    const auto init_conv = read_f32(pkg, "gdn_decode_replay.init_conv");
    const DevBuf<__nv_bfloat16> d_qkv(read_bf16(pkg, "gdn_decode_replay.cand_qkv"));
    const DevBuf<__nv_bfloat16> d_z(read_bf16(pkg, "gdn_decode_replay.cand_z"));
    const DevBuf<__nv_bfloat16> d_a(read_bf16(pkg, "gdn_decode_replay.cand_a"));
    const DevBuf<__nv_bfloat16> d_b(read_bf16(pkg, "gdn_decode_replay.cand_b"));
    const DevBuf<__nv_bfloat16> d_cw(read_bf16(pkg, "gdn_decode_replay.conv_w"));
    const DevBuf<float> d_al(read_f32(pkg, "gdn_decode_replay.a_log"));
    const DevBuf<float> d_dt(read_f32(pkg, "gdn_decode_replay.dt_bias"));
    const DevBuf<__nv_bfloat16> d_nw(read_bf16(pkg, "gdn_decode_replay.norm_w"));
    DevBuf<__nv_bfloat16> d_out_before(geom.value_dim);
    DevBuf<__nv_bfloat16> d_out_after(geom.value_dim);

    {
        auto pool_out = GdnStatePool::create(*reservoir, quiescer, pcfg);
        ASSERT_TRUE(pool_out.ok()) << pool_out.error;
        GdnStatePool pool = std::move(*pool_out.value);

        const GdnStatePoolMetrics init_m = pool.metrics();
        ASSERT_EQ(init_m.slot_pages, 3U);
        ASSERT_EQ(init_m.commit_pages, 1U);
        ASSERT_EQ(init_m.mapped_pages, 10U);
        ASSERT_EQ(reservoir->in_use_pages(), 10U);

        // Checked-out slot blocks parking.
        const auto s0 = pool.acquire_slot();
        ASSERT_TRUE(s0.ok());
        EXPECT_EQ(pool.park_all(), WARP_ERR_BUSY);
        EXPECT_FALSE(pool.is_parked());

        const auto run_step_on_slot = [&](int slot_id, DevBuf<__nv_bfloat16>& dst_out,
                                          bool alt_sentinel) {
            auto va_s = pool.slot_state_va(slot_id, 0);
            auto va_c = pool.slot_conv_va(slot_id, 0);
            ASSERT_TRUE(va_s.ok() && va_c.ok());
            auto* const p_state = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_s.value));
            auto* const p_conv = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_c.value));
            ASSERT_EQ(cudaMemcpyAsync(p_state, init_state.data(), geom.state_bytes_per_layer,
                                      cudaMemcpyHostToDevice, stream.handle),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(p_conv, init_conv.data(), geom.conv_history_bytes_per_layer,
                                      cudaMemcpyHostToDevice, stream.handle),
                      cudaSuccess);
            if (alt_sentinel) {
                ASSERT_EQ(cudaMemsetAsync(dst_out.ptr, 0xA5, dst_out.count * sizeof(__nv_bfloat16),
                                          stream.handle),
                          cudaSuccess);
            } else {
                fill_bf16_sentinel(dst_out.ptr, dst_out.count, stream.handle);
            }
            const DevBuf<float*> d_sp(std::vector<float*>{p_state});
            const DevBuf<float*> d_cp(std::vector<float*>{p_conv});

            GdnStepDecodeParams sp{};
            sp.qkv_in = d_qkv.ptr;
            sp.z = d_z.ptr;
            sp.a = d_a.ptr;
            sp.b = d_b.ptr;
            sp.conv_w = d_cw.ptr;
            sp.a_log = d_al.ptr;
            sp.dt_bias = d_dt.ptr;
            sp.norm_w = d_nw.ptr;
            sp.out = dst_out.ptr;
            sp.d_state_ptrs = d_sp.ptr;
            sp.d_conv_ptrs = d_cp.ptr;
            sp.batch_size = 1;
            sp.cfg = cfg;
            ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        };

        ASSERT_NO_FATAL_FAILURE(run_step_on_slot(*s0.value, d_out_before, false));
        ASSERT_EQ(pool.release_slot(*s0.value), WARP_OK);

        // Park releases 100% of VMM pages back to the reservoir (0 B VRAM).
        ASSERT_EQ(pool.park_all(), WARP_OK);
        EXPECT_TRUE(pool.is_parked());
        EXPECT_EQ(pool.metrics().mapped_pages, 0U);
        EXPECT_EQ(pool.metrics().vram_bytes, 0ULL);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.slot_state_va(0, 0).status, WARP_ERR_BUSY);

        // Reconfigure active_slots while parked without mapping VRAM.
        ASSERT_EQ(pool.resize_slots(3), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 3);
        EXPECT_EQ(pool.metrics().mapped_pages, 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);

        // Unpark restores deferral (3) + 3 active slots (9) + commit (1) = 13 pages.
        ASSERT_EQ(pool.unpark_all(), WARP_OK);
        EXPECT_FALSE(pool.is_parked());
        EXPECT_EQ(pool.metrics().mapped_pages, 13U);
        EXPECT_EQ(pool.metrics().vram_bytes, 13ULL * kVmmPageBytes);
        EXPECT_EQ(reservoir->in_use_pages(), 13U);

        const auto a0 = pool.acquire_slot();
        const auto a1 = pool.acquire_slot();
        const auto a2 = pool.acquire_slot();
        ASSERT_TRUE(a0.ok() && a1.ok() && a2.ok());
        EXPECT_EQ(*a2.value, 2);
        EXPECT_EQ(pool.acquire_slot().status, WARP_REFUSED_CAPACITY);

        // Newly active slot 2 after park -> resize -> unpark matches pre-park decode bit-for-bit.
        ASSERT_NO_FATAL_FAILURE(run_step_on_slot(*a2.value, d_out_after, true));
        const auto before_h = d_out_before.download(stream.handle);
        const auto after_h = d_out_after.download(stream.handle);
        EXPECT_EQ(std::memcmp(before_h.data(), after_h.data(),
                              static_cast<size_t>(geom.value_dim) * sizeof(__nv_bfloat16)),
                  0);

        ASSERT_EQ(pool.release_slot(*a0.value), WARP_OK);
        ASSERT_EQ(pool.release_slot(*a1.value), WARP_OK);
        ASSERT_EQ(pool.release_slot(*a2.value), WARP_OK);
        pool.reset();
    }

    EXPECT_EQ(reservoir->in_use_pages(), 0U);
    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(stream.handle)),
              WARP_OK);
}

} // namespace
} // namespace warp::gdn
