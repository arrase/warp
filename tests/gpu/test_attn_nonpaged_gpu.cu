#include "golden.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/elementwise.hpp"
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
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

using warp::vmm_test::device_ptr_cast;
using warp::vmm_test::ScopedCudaStream;
using warp::vmm_test::ScopedStreamRegistration;

constexpr uint16_t kOutSentinelBits = 0x7E5AU;
constexpr int kSentinelByte = 0xA5;
constexpr int kHeads = 16;
constexpr int kKvHeads = 4;
constexpr int kHd = 256;
constexpr int kRotaryDim = 64;
constexpr int kRotaryPairs = 32;
constexpr double kRopeTheta = 1.0e7;
constexpr float kAttnScale = 0.0625F;
constexpr float kEps = 1.0e-6F;

__global__ void fill_u16_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

__global__ void fill_bf16_pattern_kernel(__nv_bfloat16* dst, size_t n, uint32_t seed) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        uint32_t x = static_cast<uint32_t>(i) ^ (seed * 0x9E3779B9U);
        x ^= x >> 16U;
        x *= 0x7FEB352DU;
        x ^= x >> 15U;
        const float u = static_cast<float>(x & 0xFFFFU) / 65536.0F;
        dst[i] = __float2bfloat16_rn((u * 1.5F) - 0.75F);
    }
}

__global__ void check_bf16_finite_non_sentinel_kernel(const __nv_bfloat16* src, size_t n,
                                                      uint16_t sentinel, uint32_t* bad_count) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    uint32_t local_bad = 0U;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t bits = 0U;
        memcpy(&bits, &src[i], sizeof(bits));
        const float v = __bfloat162float(src[i]);
        if (!isfinite(v) || bits == sentinel) {
            ++local_bad;
        }
    }
    if (local_bad > 0U) {
        atomicAdd(bad_count, local_bad);
    }
}

void launch_fill_u16(void* ptr, size_t count, uint16_t val, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint16_t*>(ptr), count, val);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void launch_fill_bf16_pattern(__nv_bfloat16* ptr, size_t count, uint32_t seed,
                              cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_bf16_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(ptr, count, seed);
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

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpyAsync(ptr, src.data(), bytes(), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(cudaMemcpyAsync(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        return dst;
    }

    void fill_bf16_sentinel(cudaStream_t stream, uint16_t pattern = kOutSentinelBits) const {
        static_assert(sizeof(T) == sizeof(uint16_t));
        launch_fill_u16(ptr, count, pattern, stream);
    }

    void fill_byte_sentinel(int byte_val = kSentinelByte, cudaStream_t stream = nullptr) const {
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

struct DeviceRopeTable {
    std::unique_ptr<DevBuf<float>> d_lo;
    std::unique_ptr<DevBuf<float>> d_hi;
    warp::kernels::RopeTab tab{};

    void init(int head_dim, int rotary_pairs, double theta, int64_t max_positions) {
        std::vector<float> h_lo(warp::kernels::rope_lo_floats(rotary_pairs));
        std::vector<float> h_hi(warp::kernels::rope_hi_floats(rotary_pairs, max_positions));
        ASSERT_EQ(warp::kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions,
                                                  h_lo, h_hi),
                  WARP_OK);
        d_lo = std::make_unique<DevBuf<float>>(h_lo);
        d_hi = std::make_unique<DevBuf<float>>(h_hi);
        tab = warp::kernels::RopeTab{
            .lo = d_lo->ptr,
            .hi = d_hi->ptr,
            .head_dim = head_dim,
            .rotary_pairs = rotary_pairs,
            .max_positions = max_positions,
        };
    }
};

template <typename T>
[[nodiscard]] const T* byte_offset_const(const void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + offset_bytes);
}

template <typename T> [[nodiscard]] T* byte_offset(void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset_bytes);
}

[[nodiscard]] GoldenPackage open_golden(std::string_view pkg_name) {
    const std::filesystem::path dir =
        std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / std::string(pkg_name);
    auto pkg = GoldenPackage::open(dir);
    if (!pkg.ok()) {
        ADD_FAILURE() << "Failed to open golden package " << dir << ": " << pkg.error;
        return {};
    }
    return std::move(*pkg.value);
}

[[nodiscard]] std::vector<__nv_bfloat16> load_golden_bf16(const GoldenPackage& pkg,
                                                          std::string_view name) {
    auto res = pkg.read_f32(name);
    if (!res.ok()) {
        ADD_FAILURE() << name << ": " << res.error;
        return {};
    }
    std::vector<__nv_bfloat16> dst(res.value->size());
    for (size_t i = 0U; i < dst.size(); ++i) {
        dst[i] = __float2bfloat16_rn((*res.value)[i]);
    }
    return dst;
}

[[nodiscard]] std::vector<double> load_golden_f64(const GoldenPackage& pkg, std::string_view name) {
    auto res = pkg.read_f64(name);
    if (!res.ok()) {
        ADD_FAILURE() << name << ": " << res.error;
        return {};
    }
    return std::move(*res.value);
}

[[nodiscard]] std::vector<int32_t> load_golden_i32(const GoldenPackage& pkg,
                                                   std::string_view name) {
    auto res = pkg.read_i32(name);
    if (!res.ok()) {
        ADD_FAILURE() << name << ": " << res.error;
        return {};
    }
    return std::move(*res.value);
}

[[nodiscard]] std::vector<double> bf16_to_f64_vec(std::span<const __nv_bfloat16> src) {
    std::vector<double> dst(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = static_cast<double>(__bfloat162float(src[i]));
    }
    return dst;
}

void expect_all_finite_non_sentinel(std::span<const __nv_bfloat16> buf, std::string_view label) {
    for (size_t i = 0U; i < buf.size(); ++i) {
        uint16_t bits = 0U;
        std::memcpy(&bits, &buf[i], sizeof(bits));
        ASSERT_NE(bits, kOutSentinelBits) << label << ": untouched sentinel at index " << i;
        ASSERT_TRUE(std::isfinite(__bfloat162float(buf[i])))
            << label << ": non-finite value at index " << i;
    }
}

void expect_parity(std::span<const double> ref_f64, std::span<const __nv_bfloat16> got_bf16,
                   std::span<const uint64_t> shape, double max_rel_l2, double min_cos,
                   std::string_view label) {
    ASSERT_NO_FATAL_FAILURE(expect_all_finite_non_sentinel(got_bf16, label));
    const std::vector<double> got_f64 = bf16_to_f64_vec(got_bf16);
    const Tolerances tol{
        .max_abs_err = std::numeric_limits<double>::max(),
        .max_rel_l2_err = max_rel_l2,
        .min_cosine_similarity = min_cos,
        .max_kld = std::nullopt,
    };
    const CompareReport rep = compare_tensors(ref_f64, got_f64, shape, tol);
    EXPECT_TRUE(rep.passed) << label << ": " << rep.error << " (rel_l2=" << rep.metrics.rel_l2_err
                            << ", cos=" << rep.metrics.cosine_similarity
                            << ", max_abs=" << rep.metrics.max_abs_err << ")";
}

void expect_bit_exact_bf16(std::span<const __nv_bfloat16> a, std::span<const __nv_bfloat16> b,
                           std::string_view label) {
    ASSERT_EQ(a.size(), b.size()) << label;
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16)), 0) << label;
}

[[nodiscard]] double max_abs_diff_rows(std::span<const __nv_bfloat16> a,
                                       std::span<const __nv_bfloat16> b, int row_beg, int row_end,
                                       size_t row_elems) {
    double m = 0.0;
    for (int r = row_beg; r < row_end; ++r) {
        const size_t base = static_cast<size_t>(r) * row_elems;
        for (size_t e = 0U; e < row_elems; ++e) {
            const double d = std::abs(static_cast<double>(__bfloat162float(a[base + e])) -
                                      static_cast<double>(__bfloat162float(b[base + e])));
            m = std::max(m, d);
        }
    }
    return m;
}

[[nodiscard]] std::vector<__nv_bfloat16> gather_rows(std::span<const __nv_bfloat16> src,
                                                     std::span<const int32_t> row_indices,
                                                     size_t row_elems) {
    std::vector<__nv_bfloat16> dst(row_indices.size() * row_elems);
    for (size_t i = 0U; i < row_indices.size(); ++i) {
        const size_t src_off = static_cast<size_t>(row_indices[i]) * row_elems;
        std::memcpy(dst.data() + (i * row_elems), src.data() + src_off,
                    row_elems * sizeof(__nv_bfloat16));
    }
    return dst;
}

[[nodiscard]] std::vector<int32_t> gather_i32(std::span<const int32_t> src,
                                              std::span<const int32_t> indices) {
    std::vector<int32_t> dst(indices.size());
    for (size_t i = 0U; i < indices.size(); ++i) {
        dst[i] = src[static_cast<size_t>(indices[i])];
    }
    return dst;
}

// ============================================================================
// 1. MUST RUN FIRST: Unprepared non-paged launch inside active CUDA Graph
//    capture returns WARP_ERR_INVALID_ARG with zero kernel launch!
// ============================================================================
TEST(AttnNonPagedGpu, UnpreparedCaptureRejectedWithoutLaunch) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    const DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(64) * kHeads * kHd);
    const DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(64) * kKvHeads * kHd);
    const DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(64) * kKvHeads * kHd);
    const DevBuf<__nv_bfloat16> d_gate(static_cast<size_t>(64) * kHeads * kHd);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(64) * kHeads * kHd);
    d_out.fill_bf16_sentinel(s);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

    const std::vector<AttnNonPagedQTileDesc> h_tiles = {{
        .q_row_start = 0,
        .q_row_count = 64,
        .span0_k_beg = 0,
        .span0_k_end = 64,
        .span1_k_beg = 0,
        .span1_k_end = 0,
    }};
    const DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);

    for (const AttnNonPagedMask mask :
         {AttnNonPagedMask::BidirectionalVarlen, AttnNonPagedMask::IsolatedQuestions}) {
        for (const __nv_bfloat16* const gate_ptr :
             std::array<const __nv_bfloat16*, 2U>{nullptr, d_gate.ptr}) {
            const AttnNonPagedParams params{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = d_out.ptr,
                .gate = gate_ptr,
                .total_q = 64,
                .total_k = 64,
                .d_tiles = d_tiles.ptr,
                .num_q_tiles = 1,
                .cfg =
                    AttnNonPagedConfig{
                        .n_head = kHeads,
                        .n_kv = kKvHeads,
                        .head_dim = kHd,
                        .attn_scale = kAttnScale,
                        .mask = mask,
                    },
            };

            ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
            EXPECT_EQ(attn_nonpaged_bf16(params, s), WARP_ERR_INVALID_ARG);
            ScopedCudaGraph graph;
            ASSERT_EQ(cudaStreamEndCapture(s, &graph.handle), cudaSuccess);
            size_t num_nodes = 1U;
            ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
            EXPECT_EQ(num_nodes, 0U);
        }
    }

    const auto got = d_out.download(s);
    for (const __nv_bfloat16 v : got) {
        uint16_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        ASSERT_EQ(bits, kOutSentinelBits);
    }
}

// ============================================================================
// 2. Synthetic Golden Parity (phase11_gdn_ref: attn_bidir_varlen & attn_isolated)
// ============================================================================
TEST(AttnNonPagedGpu, SyntheticGoldenParityBidirAndIsolated) {
    const GoldenPackage pkg = open_golden("phase11_gdn_ref");

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kRotaryDim, kRotaryPairs, kRopeTheta, 256LL));

    // --- (a) attn_bidir_varlen ---
    {
        SCOPED_TRACE("attn_bidir_varlen");
        const auto h_q_proj = load_golden_bf16(pkg, "attn_bidir_varlen.q_proj");
        const auto h_k = load_golden_bf16(pkg, "attn_bidir_varlen.k");
        const auto h_v = load_golden_bf16(pkg, "attn_bidir_varlen.v");
        const auto h_qn_w = load_golden_bf16(pkg, "attn_bidir_varlen.q_norm_w");
        const auto h_kn_w = load_golden_bf16(pkg, "attn_bidir_varlen.k_norm_w");
        const auto h_pos = load_golden_i32(pkg, "attn_bidir_varlen.positions");
        const auto h_cu = load_golden_i32(pkg, "attn_bidir_varlen.cu_seqlens");
        const auto h_prune_cu_q = load_golden_i32(pkg, "attn_bidir_varlen.prune_cu_q");
        const auto h_prune_offs = load_golden_i32(pkg, "attn_bidir_varlen.prune_q_row_offsets");
        const auto ref_q_prep = load_golden_f64(pkg, "attn_bidir_varlen.q_prepped_ref");
        const auto ref_k_prep = load_golden_f64(pkg, "attn_bidir_varlen.k_prepped_ref");
        const auto ref_o_pre = load_golden_f64(pkg, "attn_bidir_varlen.o_pre_gate_ref");
        const auto ref_o_gated = load_golden_f64(pkg, "attn_bidir_varlen.o_gated_ref");
        const auto ref_o_prune = load_golden_f64(pkg, "attn_bidir_varlen.o_prune_last_ref");
        const int total_t = static_cast<int>(h_pos.size());
        const int prune_q = static_cast<int>(h_prune_offs.size());

        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kAttnScale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
        const DevBuf<__nv_bfloat16> d_k_in(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);
        const DevBuf<__nv_bfloat16> d_qn_w(h_qn_w);
        const DevBuf<__nv_bfloat16> d_kn_w(h_kn_w);
        const DevBuf<int32_t> d_pos(h_pos);

        DevBuf<__nv_bfloat16> d_q_prepped(static_cast<size_t>(total_t) * kHeads * kHd);
        DevBuf<__nv_bfloat16> d_k_prepped(h_k.size());
        d_q_prepped.fill_bf16_sentinel(s);
        d_k_prepped.fill_bf16_sentinel(s);

        const AttnNonPagedQkvPrepParams prep{
            .q_proj = d_q_proj.ptr,
            .q_out = d_q_prepped.ptr,
            .q_norm_w = d_qn_w.ptr,
            .d_q_positions = d_pos.ptr,
            .q_rows = total_t,
            .q_in_head_stride = 0,
            .k_in = d_k_in.ptr,
            .k_out = d_k_prepped.ptr,
            .k_norm_w = d_kn_w.ptr,
            .d_k_positions = d_pos.ptr,
            .k_rows = total_t,
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .eps = kEps,
            .weight_offset = 1.0F,
            .rope_tab = rope.tab,
        };
        ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

        const std::array<uint64_t, 3> q_shape = {static_cast<uint64_t>(total_t), kHeads, kHd};
        const std::array<uint64_t, 3> k_shape = {static_cast<uint64_t>(total_t), kKvHeads, kHd};
        const auto got_q_prep = d_q_prepped.download(s);
        const auto got_k_prep = d_k_prepped.download(s);
        expect_parity(ref_q_prep, got_q_prep, q_shape, 5.0e-3, 0.9999, "bidir q_prepped");
        expect_parity(ref_k_prep, got_k_prep, k_shape, 5.0e-3, 0.9999, "bidir k_prepped");

        // Verify in-place K prep (k_out == k_in) is bit-exact with out-of-place.
        DevBuf<__nv_bfloat16> d_k_inplace(h_k);
        AttnNonPagedQkvPrepParams k_only = prep;
        k_only.q_rows = 0;
        k_only.k_in = d_k_inplace.ptr;
        k_only.k_out = d_k_inplace.ptr;
        ASSERT_EQ(attn_qkv_prep_gated_bf16(k_only, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        expect_bit_exact_bf16(got_k_prep, d_k_inplace.download(s), "bidir k inplace");

        std::vector<AttnNonPagedQTileDesc> tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(h_cu, h_cu, total_t, total_t, tiles), WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

        // Ungated FA2.
        DevBuf<__nv_bfloat16> d_o_pre(d_q_prepped.count);
        d_o_pre.fill_bf16_sentinel(s);
        AttnNonPagedParams p_pre{
            .q = d_q_prepped.ptr,
            .k = d_k_prepped.ptr,
            .v = d_v.ptr,
            .out = d_o_pre.ptr,
            .gate = nullptr,
            .total_q = total_t,
            .total_k = total_t,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p_pre, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        expect_parity(ref_o_pre, d_o_pre.download(s), q_shape, 5.0e-3, 0.9999, "bidir o_pre_gate");

        // Gated FA2 reading interleaved gate directly from q_proj + 256.
        DevBuf<__nv_bfloat16> d_o_gated(d_q_prepped.count);
        d_o_gated.fill_bf16_sentinel(s);
        AttnNonPagedParams p_gated = p_pre;
        p_gated.out = d_o_gated.ptr;
        p_gated.gate = d_q_proj.ptr + kHd;
        p_gated.gate_head_stride = 2 * kHd;
        ASSERT_EQ(attn_nonpaged_bf16(p_gated, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        const auto got_o_gated = d_o_gated.download(s);
        expect_parity(ref_o_gated, got_o_gated, q_shape, 5.0e-3, 0.9999, "bidir o_gated");

        // Asymmetric prune_last (marker rows only) vs golden AND bit-exact vs sliced full-Q.
        const auto h_prune_q_proj =
            gather_rows(h_q_proj, h_prune_offs, static_cast<size_t>(kHeads) * 2U * kHd);
        const auto h_prune_pos = gather_i32(h_pos, h_prune_offs);
        const DevBuf<__nv_bfloat16> d_prune_q_proj(h_prune_q_proj);
        const DevBuf<int32_t> d_prune_pos(h_prune_pos);
        DevBuf<__nv_bfloat16> d_prune_q(static_cast<size_t>(prune_q) * kHeads * kHd);
        DevBuf<__nv_bfloat16> d_prune_o(d_prune_q.count);
        d_prune_q.fill_bf16_sentinel(s);
        d_prune_o.fill_bf16_sentinel(s);

        AttnNonPagedQkvPrepParams q_only = prep;
        q_only.q_proj = d_prune_q_proj.ptr;
        q_only.q_out = d_prune_q.ptr;
        q_only.d_q_positions = d_prune_pos.ptr;
        q_only.q_rows = prune_q;
        q_only.k_rows = 0;
        ASSERT_EQ(attn_qkv_prep_gated_bf16(q_only, s), WARP_OK);

        std::vector<AttnNonPagedQTileDesc> prune_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(h_prune_cu_q, h_cu, prune_q, total_t, prune_tiles),
                  WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_prune_tiles(prune_tiles);
        AttnNonPagedParams p_prune = p_gated;
        p_prune.q = d_prune_q.ptr;
        p_prune.out = d_prune_o.ptr;
        p_prune.gate = d_prune_q_proj.ptr + kHd;
        p_prune.total_q = prune_q;
        p_prune.d_tiles = d_prune_tiles.ptr;
        p_prune.num_q_tiles = static_cast<int>(prune_tiles.size());
        ASSERT_EQ(attn_nonpaged_bf16(p_prune, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

        const auto got_o_prune = d_prune_o.download(s);
        const std::array<uint64_t, 3> prune_shape = {static_cast<uint64_t>(prune_q), kHeads, kHd};
        expect_parity(ref_o_prune, got_o_prune, prune_shape, 5.0e-3, 0.9999, "bidir o_prune_last");
        expect_bit_exact_bf16(
            got_o_prune, gather_rows(got_o_gated, h_prune_offs, static_cast<size_t>(kHeads) * kHd),
            "bidir prune_last bit-exact vs full");
    }

    // --- (b) attn_isolated ---
    {
        SCOPED_TRACE("attn_isolated");
        const auto h_q_proj = load_golden_bf16(pkg, "attn_isolated.q_proj");
        const auto h_k = load_golden_bf16(pkg, "attn_isolated.k");
        const auto h_v = load_golden_bf16(pkg, "attn_isolated.v");
        const auto h_qn_w = load_golden_bf16(pkg, "attn_isolated.q_norm_w");
        const auto h_kn_w = load_golden_bf16(pkg, "attn_isolated.k_norm_w");
        const auto h_pos = load_golden_i32(pkg, "attn_isolated.positions");
        const auto u0 = load_golden_i32(pkg, "attn_isolated.unit0_segments");
        const auto u1 = load_golden_i32(pkg, "attn_isolated.unit1_segments");
        const auto h_prune_offs = load_golden_i32(pkg, "attn_isolated.prune_q_row_offsets");
        const auto ref_q_prep = load_golden_f64(pkg, "attn_isolated.q_prepped_ref");
        const auto ref_k_prep = load_golden_f64(pkg, "attn_isolated.k_prepped_ref");
        const auto ref_o_pre = load_golden_f64(pkg, "attn_isolated.o_pre_gate_ref");
        const auto ref_o_gated = load_golden_f64(pkg, "attn_isolated.o_gated_ref");
        const auto ref_o_prune = load_golden_f64(pkg, "attn_isolated.o_prune_last_ref");
        const int total_t = static_cast<int>(h_pos.size());
        const int prune_q = static_cast<int>(h_prune_offs.size());

        std::vector<int32_t> unit_offs = {0, static_cast<int32_t>(u0.size()),
                                          static_cast<int32_t>(u0.size() + u1.size())};
        std::vector<int32_t> seg_lens = u0;
        seg_lens.insert(seg_lens.end(), u1.begin(), u1.end());

        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kAttnScale,
            .mask = AttnNonPagedMask::IsolatedQuestions,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
        const DevBuf<__nv_bfloat16> d_k_in(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);
        const DevBuf<__nv_bfloat16> d_qn_w(h_qn_w);
        const DevBuf<__nv_bfloat16> d_kn_w(h_kn_w);
        const DevBuf<int32_t> d_pos(h_pos);

        DevBuf<__nv_bfloat16> d_q_prepped(static_cast<size_t>(total_t) * kHeads * kHd);
        DevBuf<__nv_bfloat16> d_k_prepped(h_k.size());
        d_q_prepped.fill_bf16_sentinel(s);
        d_k_prepped.fill_bf16_sentinel(s);

        const AttnNonPagedQkvPrepParams prep{
            .q_proj = d_q_proj.ptr,
            .q_out = d_q_prepped.ptr,
            .q_norm_w = d_qn_w.ptr,
            .d_q_positions = d_pos.ptr,
            .q_rows = total_t,
            .k_in = d_k_in.ptr,
            .k_out = d_k_prepped.ptr,
            .k_norm_w = d_kn_w.ptr,
            .d_k_positions = d_pos.ptr,
            .k_rows = total_t,
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .eps = kEps,
            .weight_offset = 1.0F,
            .rope_tab = rope.tab,
        };
        ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

        const std::array<uint64_t, 3> q_shape = {static_cast<uint64_t>(total_t), kHeads, kHd};
        const std::array<uint64_t, 3> k_shape = {static_cast<uint64_t>(total_t), kKvHeads, kHd};
        expect_parity(ref_q_prep, d_q_prepped.download(s), q_shape, 5.0e-3, 0.9999,
                      "iso q_prepped");
        expect_parity(ref_k_prep, d_k_prepped.download(s), k_shape, 5.0e-3, 0.9999,
                      "iso k_prepped");

        std::vector<AttnNonPagedQTileDesc> tiles;
        ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, total_t, {}, tiles),
                  WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

        DevBuf<__nv_bfloat16> d_o_pre(d_q_prepped.count);
        d_o_pre.fill_bf16_sentinel(s);
        AttnNonPagedParams p_pre{
            .q = d_q_prepped.ptr,
            .k = d_k_prepped.ptr,
            .v = d_v.ptr,
            .out = d_o_pre.ptr,
            .gate = nullptr,
            .total_q = total_t,
            .total_k = total_t,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p_pre, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        expect_parity(ref_o_pre, d_o_pre.download(s), q_shape, 5.0e-3, 0.9999, "iso o_pre_gate");

        DevBuf<__nv_bfloat16> d_o_gated(d_q_prepped.count);
        d_o_gated.fill_bf16_sentinel(s);
        AttnNonPagedParams p_gated = p_pre;
        p_gated.out = d_o_gated.ptr;
        p_gated.gate = d_q_proj.ptr + kHd;
        p_gated.gate_head_stride = 2 * kHd;
        ASSERT_EQ(attn_nonpaged_bf16(p_gated, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        const auto got_o_gated = d_o_gated.download(s);
        expect_parity(ref_o_gated, got_o_gated, q_shape, 5.0e-3, 0.9999, "iso o_gated");

        // Marker-only prune_last vs golden AND bit-exact vs full-Q sliced at prune_q_row_offsets.
        const auto h_prune_q_proj =
            gather_rows(h_q_proj, h_prune_offs, static_cast<size_t>(kHeads) * 2U * kHd);
        const auto h_prune_pos = gather_i32(h_pos, h_prune_offs);
        const DevBuf<__nv_bfloat16> d_prune_q_proj(h_prune_q_proj);
        const DevBuf<int32_t> d_prune_pos(h_prune_pos);
        DevBuf<__nv_bfloat16> d_prune_q(static_cast<size_t>(prune_q) * kHeads * kHd);
        DevBuf<__nv_bfloat16> d_prune_o(d_prune_q.count);
        d_prune_q.fill_bf16_sentinel(s);
        d_prune_o.fill_bf16_sentinel(s);

        AttnNonPagedQkvPrepParams q_only = prep;
        q_only.q_proj = d_prune_q_proj.ptr;
        q_only.q_out = d_prune_q.ptr;
        q_only.d_q_positions = d_prune_pos.ptr;
        q_only.q_rows = prune_q;
        q_only.k_rows = 0;
        ASSERT_EQ(attn_qkv_prep_gated_bf16(q_only, s), WARP_OK);

        std::vector<AttnNonPagedQTileDesc> prune_tiles;
        ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, total_t, h_prune_offs,
                                                   prune_tiles),
                  WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_prune_tiles(prune_tiles);
        AttnNonPagedParams p_prune = p_gated;
        p_prune.q = d_prune_q.ptr;
        p_prune.out = d_prune_o.ptr;
        p_prune.gate = d_prune_q_proj.ptr + kHd;
        p_prune.total_q = prune_q;
        p_prune.d_tiles = d_prune_tiles.ptr;
        p_prune.num_q_tiles = static_cast<int>(prune_tiles.size());
        ASSERT_EQ(attn_nonpaged_bf16(p_prune, s), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

        const auto got_o_prune = d_prune_o.download(s);
        const std::array<uint64_t, 3> prune_shape = {static_cast<uint64_t>(prune_q), kHeads, kHd};
        expect_parity(ref_o_prune, got_o_prune, prune_shape, 5.0e-3, 0.9999, "iso o_prune_last");
        expect_bit_exact_bf16(
            got_o_prune, gather_rows(got_o_gated, h_prune_offs, static_cast<size_t>(kHeads) * kHd),
            "iso prune_last bit-exact vs full");
    }
}

// ============================================================================
// 3. Real HF Internal Layer Parity (phase11_pplx_internal: sep & iso, L3 & L31)
// ============================================================================
TEST(AttnNonPagedGpu, RealActivationLayerParitySeparateAndIsolated) {
    const GoldenPackage pkg = open_golden("phase11_pplx_internal");

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kRotaryDim, kRotaryPairs, kRopeTheta, 1024LL));

    const auto sep_cu = load_golden_i32(pkg, "sep.cu_seqlens");
    const auto sep_pos = load_golden_i32(pkg, "sep.positions");
    const auto sep_markers = load_golden_i32(pkg, "sep.marker_offsets");
    const auto sep_prune_cu_q = load_golden_i32(pkg, "sep.prune_cu_q");

    const auto iso_segs = load_golden_i32(pkg, "iso.segments");
    const auto iso_pos = load_golden_i32(pkg, "iso.positions");
    const auto iso_markers = load_golden_i32(pkg, "iso.marker_offsets");
    const std::array<int32_t, 2> iso_unit_offs = {0, static_cast<int32_t>(iso_segs.size())};

    const AttnNonPagedConfig cfg_sep{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    const AttnNonPagedConfig cfg_iso{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::IsolatedQuestions,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg_sep), WARP_OK);
    ASSERT_EQ(attn_nonpaged_prepare(cfg_iso), WARP_OK);

    for (const int layer : {3, 31}) {
        const std::string ltag = "l" + std::to_string(layer);
        const auto h_qn_w = load_golden_bf16(pkg, ltag + ".q_norm_w");
        const auto h_kn_w = load_golden_bf16(pkg, ltag + ".k_norm_w");
        const DevBuf<__nv_bfloat16> d_qn_w(h_qn_w);
        const DevBuf<__nv_bfloat16> d_kn_w(h_kn_w);

        for (const bool is_iso : {false, true}) {
            const std::string mode = is_iso ? "iso" : "sep";
            const std::string pfx = mode + "." + ltag;
            SCOPED_TRACE(pfx);

            const auto& h_pos = is_iso ? iso_pos : sep_pos;
            const auto& h_markers = is_iso ? iso_markers : sep_markers;
            const int total_t = static_cast<int>(h_pos.size());

            const auto h_q_proj = load_golden_bf16(pkg, pfx + ".q_proj_out");
            const auto h_k_in = load_golden_bf16(pkg, pfx + ".k_proj_out");
            const auto h_v = load_golden_bf16(pkg, pfx + ".v_proj_out");
            const auto ref_q_prep = load_golden_f64(pkg, pfx + ".q_prepped");
            const auto ref_k_prep = load_golden_f64(pkg, pfx + ".k_prepped");
            const auto ref_o_pre = load_golden_f64(pkg, pfx + ".attn_pre_gate_out");
            const auto ref_o_gated = load_golden_f64(pkg, pfx + ".attn_gated_out");

            const DevBuf<__nv_bfloat16> d_q_proj(h_q_proj);
            const DevBuf<__nv_bfloat16> d_k_in(h_k_in);
            const DevBuf<__nv_bfloat16> d_v(h_v);
            const DevBuf<int32_t> d_pos(h_pos);
            DevBuf<__nv_bfloat16> d_q_prep(static_cast<size_t>(total_t) * kHeads * kHd);
            DevBuf<__nv_bfloat16> d_k_prep(h_k_in.size());
            d_q_prep.fill_bf16_sentinel(s);
            d_k_prep.fill_bf16_sentinel(s);

            const AttnNonPagedQkvPrepParams prep{
                .q_proj = d_q_proj.ptr,
                .q_out = d_q_prep.ptr,
                .q_norm_w = d_qn_w.ptr,
                .d_q_positions = d_pos.ptr,
                .q_rows = total_t,
                .k_in = d_k_in.ptr,
                .k_out = d_k_prep.ptr,
                .k_norm_w = d_kn_w.ptr,
                .d_k_positions = d_pos.ptr,
                .k_rows = total_t,
                .n_head = kHeads,
                .n_kv = kKvHeads,
                .head_dim = kHd,
                .eps = kEps,
                .weight_offset = 1.0F,
                .rope_tab = rope.tab,
            };
            ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

            const std::array<uint64_t, 3> q_shape = {static_cast<uint64_t>(total_t), kHeads, kHd};
            const std::array<uint64_t, 3> k_shape = {static_cast<uint64_t>(total_t), kKvHeads, kHd};
            expect_parity(ref_q_prep, d_q_prep.download(s), q_shape, 1.0e-2, 0.9999,
                          pfx + " q_prepped");
            expect_parity(ref_k_prep, d_k_prep.download(s), k_shape, 1.0e-2, 0.9999,
                          pfx + " k_prepped");

            std::vector<AttnNonPagedQTileDesc> tiles;
            if (is_iso) {
                ASSERT_EQ(
                    build_isolated_questions_q_tiles(iso_unit_offs, iso_segs, total_t, {}, tiles),
                    WARP_OK);
            } else {
                ASSERT_EQ(build_nonpaged_varlen_q_tiles(sep_cu, sep_cu, total_t, total_t, tiles),
                          WARP_OK);
            }
            const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

            DevBuf<__nv_bfloat16> d_o_pre(d_q_prep.count);
            DevBuf<__nv_bfloat16> d_o_gated(d_q_prep.count);
            d_o_pre.fill_bf16_sentinel(s);
            d_o_gated.fill_bf16_sentinel(s);

            const AttnNonPagedParams p_pre{
                .q = d_q_prep.ptr,
                .k = d_k_prep.ptr,
                .v = d_v.ptr,
                .out = d_o_pre.ptr,
                .gate = nullptr,
                .total_q = total_t,
                .total_k = total_t,
                .d_tiles = d_tiles.ptr,
                .num_q_tiles = static_cast<int>(tiles.size()),
                .cfg = is_iso ? cfg_iso : cfg_sep,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p_pre, s), WARP_OK);

            AttnNonPagedParams p_gated = p_pre;
            p_gated.out = d_o_gated.ptr;
            p_gated.gate = d_q_proj.ptr + kHd;
            p_gated.gate_head_stride = 2 * kHd;
            ASSERT_EQ(attn_nonpaged_bf16(p_gated, s), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

            const auto got_o_pre = d_o_pre.download(s);
            const auto got_o_gated = d_o_gated.download(s);
            expect_parity(ref_o_pre, got_o_pre, q_shape, 1.0e-2, 0.9999, pfx + " pre_gate");
            expect_parity(ref_o_gated, got_o_gated, q_shape, 1.0e-2, 0.9999, pfx + " gated");

            // Layer 31 prune_last validation.
            if (layer == 31) {
                const auto ref_prune_pre = load_golden_f64(pkg, pfx + ".prune_last_pre_gate_out");
                const auto ref_prune_gated = load_golden_f64(pkg, pfx + ".prune_last_gated_out");
                const int m_cnt = static_cast<int>(h_markers.size());

                const auto h_m_qproj =
                    gather_rows(h_q_proj, h_markers, static_cast<size_t>(kHeads) * 2U * kHd);
                const auto h_m_pos = gather_i32(h_pos, h_markers);
                const DevBuf<__nv_bfloat16> d_m_qproj(h_m_qproj);
                const DevBuf<int32_t> d_m_pos(h_m_pos);
                DevBuf<__nv_bfloat16> d_m_q(static_cast<size_t>(m_cnt) * kHeads * kHd);
                DevBuf<__nv_bfloat16> d_m_pre(d_m_q.count);
                DevBuf<__nv_bfloat16> d_m_gated(d_m_q.count);
                d_m_q.fill_bf16_sentinel(s);
                d_m_pre.fill_bf16_sentinel(s);
                d_m_gated.fill_bf16_sentinel(s);

                AttnNonPagedQkvPrepParams q_only = prep;
                q_only.q_proj = d_m_qproj.ptr;
                q_only.q_out = d_m_q.ptr;
                q_only.d_q_positions = d_m_pos.ptr;
                q_only.q_rows = m_cnt;
                q_only.k_rows = 0;
                ASSERT_EQ(attn_qkv_prep_gated_bf16(q_only, s), WARP_OK);

                std::vector<AttnNonPagedQTileDesc> prune_tiles;
                if (is_iso) {
                    ASSERT_EQ(build_isolated_questions_q_tiles(iso_unit_offs, iso_segs, total_t,
                                                               h_markers, prune_tiles),
                              WARP_OK);
                } else {
                    ASSERT_EQ(build_nonpaged_varlen_q_tiles(sep_prune_cu_q, sep_cu, m_cnt, total_t,
                                                            prune_tiles),
                              WARP_OK);
                }
                const DevBuf<AttnNonPagedQTileDesc> d_ptiles(prune_tiles);

                AttnNonPagedParams pm_pre = p_pre;
                pm_pre.q = d_m_q.ptr;
                pm_pre.out = d_m_pre.ptr;
                pm_pre.total_q = m_cnt;
                pm_pre.d_tiles = d_ptiles.ptr;
                pm_pre.num_q_tiles = static_cast<int>(prune_tiles.size());
                ASSERT_EQ(attn_nonpaged_bf16(pm_pre, s), WARP_OK);

                AttnNonPagedParams pm_gated = pm_pre;
                pm_gated.out = d_m_gated.ptr;
                pm_gated.gate = d_m_qproj.ptr + kHd;
                pm_gated.gate_head_stride = 2 * kHd;
                ASSERT_EQ(attn_nonpaged_bf16(pm_gated, s), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

                const auto got_m_pre = d_m_pre.download(s);
                const auto got_m_gated = d_m_gated.download(s);
                const std::array<uint64_t, 3> m_shape = {static_cast<uint64_t>(m_cnt), kHeads, kHd};
                expect_parity(ref_prune_pre, got_m_pre, m_shape, 1.0e-2, 0.9999,
                              pfx + " prune_pre");
                expect_parity(ref_prune_gated, got_m_gated, m_shape, 1.0e-2, 0.9999,
                              pfx + " prune_gated");
                expect_bit_exact_bf16(
                    got_m_gated,
                    gather_rows(got_o_gated, h_markers, static_cast<size_t>(kHeads) * kHd),
                    pfx + " prune_gated bit-exact vs full");
            }
        }
    }
}

// ============================================================================
// 4. Explicit Mask & Perturbation Invariants (Bidirectional + Isolated)
// ============================================================================
TEST(AttnNonPagedGpu, MaskAndPerturbationInvariants) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    const size_t q_row_elems = static_cast<size_t>(kHeads) * kHd;
    const size_t kv_row_elems = static_cast<size_t>(kKvHeads) * kHd;

    // --- (a) bidirectional_varlen: future token changes past; sequence b != a is bit-exact ---
    {
        const std::array<int32_t, 4> cu = {0, 41, 118, 173};
        constexpr int kT = 173;
        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kAttnScale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(kT) * q_row_elems);
        DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(kT) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(kT) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_o_base(d_q.count);
        DevBuf<__nv_bfloat16> d_o_mut(d_q.count);
        launch_fill_bf16_pattern(d_q.ptr, d_q.count, 1001U, s);
        launch_fill_bf16_pattern(d_k.ptr, d_k.count, 1002U, s);
        launch_fill_bf16_pattern(d_v.ptr, d_v.count, 1003U, s);

        std::vector<AttnNonPagedQTileDesc> tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kT, kT, tiles), WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

        const auto run_once = [&](DevBuf<__nv_bfloat16>& dst) {
            dst.fill_bf16_sentinel(s);
            const AttnNonPagedParams p{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = dst.ptr,
                .total_q = kT,
                .total_k = kT,
                .d_tiles = d_tiles.ptr,
                .num_q_tiles = static_cast<int>(tiles.size()),
                .cfg = cfg,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p, s), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        };

        ASSERT_NO_FATAL_FAILURE(run_once(d_o_base));
        const auto h_base = d_o_base.download(s);
        const auto h_v_orig = d_v.download(s);

        // Positive control: mutate last token of seq 0 (row 40) -> earlier rows [0..39] MUST change,
        // while seq 1 [41..118) and seq 2 [118..173) remain bit-exact!
        auto h_v_mut = h_v_orig;
        for (size_t e = 0U; e < kv_row_elems; ++e) {
            h_v_mut[(40U * kv_row_elems) + e] = __float2bfloat16_rn(6.0F);
        }
        d_v.upload(h_v_mut, s);
        ASSERT_NO_FATAL_FAILURE(run_once(d_o_mut));
        const auto h_mut = d_o_mut.download(s);

        EXPECT_GT(max_abs_diff_rows(h_base, h_mut, 0, 40, q_row_elems), 1.0e-2)
            << "bidirectional positive control: future token mutation must alter earlier rows";
        expect_bit_exact_bf16(
            std::span<const __nv_bfloat16>(h_base.data() + (41U * q_row_elems),
                                           static_cast<size_t>(kT - 41) * q_row_elems),
            std::span<const __nv_bfloat16>(h_mut.data() + (41U * q_row_elems),
                                           static_cast<size_t>(kT - 41) * q_row_elems),
            "bidirectional sequence isolation: seq 1 & 2 untouched");
    }

    // --- (b) isolated_questions: allowed = (key==STATE)|(query==key)|(query==STATE) ---
    {
        // Unit 0: STATE [0,37), Q0 [37,59), Q1 [59,95), Q2 [95,119) -> total 119
        // Unit 1: STATE [119,145), Q0 [145,167), Q1 [167,190) -> total 71; grand total = 190
        const std::array<int32_t, 3> unit_offs = {0, 4, 7};
        const std::array<int32_t, 7> seg_lens = {37, 22, 36, 24, 26, 22, 23};
        constexpr int kT = 190;
        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kAttnScale,
            .mask = AttnNonPagedMask::IsolatedQuestions,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(kT) * q_row_elems);
        DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(kT) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(kT) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_o_base(d_q.count);
        DevBuf<__nv_bfloat16> d_o_mut(d_q.count);
        launch_fill_bf16_pattern(d_q.ptr, d_q.count, 2001U, s);
        launch_fill_bf16_pattern(d_k.ptr, d_k.count, 2002U, s);
        launch_fill_bf16_pattern(d_v.ptr, d_v.count, 2003U, s);

        std::vector<AttnNonPagedQTileDesc> tiles;
        ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kT, {}, tiles), WARP_OK);
        const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

        const auto run_once = [&](DevBuf<__nv_bfloat16>& dst) {
            dst.fill_bf16_sentinel(s);
            const AttnNonPagedParams p{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = dst.ptr,
                .total_q = kT,
                .total_k = kT,
                .d_tiles = d_tiles.ptr,
                .num_q_tiles = static_cast<int>(tiles.size()),
                .cfg = cfg,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p, s), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        };

        ASSERT_NO_FATAL_FAILURE(run_once(d_o_base));
        const auto h_base = d_o_base.download(s);
        const auto h_v_orig = d_v.download(s);

        // 1. Mutate last token of Unit 0 Q1 (row 94):
        //    - MUST change Unit 0 STATE [0, 37) (positive control: STATE attends to all questions)
        //    - MUST change earlier tokens of Unit 0 Q1 [59, 94) (intra-question bidirectionality)
        //    - MUST leave Unit 0 Q0 [37, 59), Unit 0 Q2 [95, 119), and ALL Unit 1 [119, 190) bit-exact!
        auto h_v_q1 = h_v_orig;
        for (size_t e = 0U; e < kv_row_elems; ++e) {
            h_v_q1[(94U * kv_row_elems) + e] = __float2bfloat16_rn(8.0F);
        }
        d_v.upload(h_v_q1, s);
        ASSERT_NO_FATAL_FAILURE(run_once(d_o_mut));
        const auto h_mut_q1 = d_o_mut.download(s);

        EXPECT_GT(max_abs_diff_rows(h_base, h_mut_q1, 0, 37, q_row_elems), 1.0e-3)
            << "isolated positive control: mutating Q1 must change Unit 0 STATE";
        EXPECT_GT(max_abs_diff_rows(h_base, h_mut_q1, 59, 94, q_row_elems), 1.0e-3)
            << "isolated positive control: mutating future token of Q1 must change earlier Q1";
        expect_bit_exact_bf16(
            std::span<const __nv_bfloat16>(h_base.data() + (37U * q_row_elems), 22U * q_row_elems),
            std::span<const __nv_bfloat16>(h_mut_q1.data() + (37U * q_row_elems),
                                           22U * q_row_elems),
            "isolated Q0 bit-exact under Q1 mutation");
        expect_bit_exact_bf16(
            std::span<const __nv_bfloat16>(h_base.data() + (95U * q_row_elems), 24U * q_row_elems),
            std::span<const __nv_bfloat16>(h_mut_q1.data() + (95U * q_row_elems),
                                           24U * q_row_elems),
            "isolated Q2 bit-exact under Q1 mutation");
        expect_bit_exact_bf16(
            std::span<const __nv_bfloat16>(h_base.data() + (119U * q_row_elems), 71U * q_row_elems),
            std::span<const __nv_bfloat16>(h_mut_q1.data() + (119U * q_row_elems),
                                           71U * q_row_elems),
            "isolated Unit 1 bit-exact under Unit 0 Q1 mutation");

        // 2. Mutate Unit 0 STATE (row 10):
        //    - MUST change Unit 0 Q0, Q1, Q2
        //    - MUST leave Unit 1 [119, 190) bit-exact!
        auto h_v_st = h_v_orig;
        for (size_t e = 0U; e < kv_row_elems; ++e) {
            h_v_st[(10U * kv_row_elems) + e] = __float2bfloat16_rn(-8.0F);
        }
        d_v.upload(h_v_st, s);
        ASSERT_NO_FATAL_FAILURE(run_once(d_o_mut));
        const auto h_mut_st = d_o_mut.download(s);

        EXPECT_GT(max_abs_diff_rows(h_base, h_mut_st, 37, 59, q_row_elems), 1.0e-3)
            << "mutating STATE must change Q0";
        EXPECT_GT(max_abs_diff_rows(h_base, h_mut_st, 59, 95, q_row_elems), 1.0e-3)
            << "mutating STATE must change Q1";
        EXPECT_GT(max_abs_diff_rows(h_base, h_mut_st, 95, 119, q_row_elems), 1.0e-3)
            << "mutating STATE must change Q2";
        expect_bit_exact_bf16(
            std::span<const __nv_bfloat16>(h_base.data() + (119U * q_row_elems), 71U * q_row_elems),
            std::span<const __nv_bfloat16>(h_mut_st.data() + (119U * q_row_elems),
                                           71U * q_row_elems),
            "isolated Unit 1 bit-exact under Unit 0 STATE mutation");
    }
}

// ============================================================================
// 5. Q-Chunking Bit-Exactness (T=4096) & 32K inside 224 MiB VA_Scratch (0 extra cudaMalloc)
// ============================================================================
TEST(AttnNonPagedGpu, QChunkingBitExact4KAnd32KInside224MiBScratch) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    const AttnNonPagedConfig cfg_bidir{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    const AttnNonPagedConfig cfg_iso{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::IsolatedQuestions,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg_bidir), WARP_OK);
    ASSERT_EQ(attn_nonpaged_prepare(cfg_iso), WARP_OK);

    // --- (a) T = 4096 Q-chunked vs single-pass bit-exactness (both bidir & isolated) ---
    {
        constexpr int kT4 = 4096;
        constexpr int kChunk = 1024;
        const size_t q_row_elems = static_cast<size_t>(kHeads) * kHd;
        const size_t kv_row_elems = static_cast<size_t>(kKvHeads) * kHd;

        DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(kT4) * q_row_elems);
        DevBuf<__nv_bfloat16> d_q_proj(static_cast<size_t>(kT4) * q_row_elems * 2U);
        DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(kT4) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(kT4) * kv_row_elems);
        DevBuf<__nv_bfloat16> d_o_full(d_q.count);
        DevBuf<__nv_bfloat16> d_o_chunked(d_q.count);
        launch_fill_bf16_pattern(d_q.ptr, d_q.count, 3001U, s);
        launch_fill_bf16_pattern(d_q_proj.ptr, d_q_proj.count, 3002U, s);
        launch_fill_bf16_pattern(d_k.ptr, d_k.count, 3003U, s);
        launch_fill_bf16_pattern(d_v.ptr, d_v.count, 3004U, s);

        // Bidirectional varlen with sequence boundaries crossing 1024-row chunk edges.
        {
            const std::array<int32_t, 4> cu_k = {0, 1500, 3200, 4096};
            std::vector<AttnNonPagedQTileDesc> full_tiles;
            ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_k, cu_k, kT4, kT4, full_tiles), WARP_OK);
            const DevBuf<AttnNonPagedQTileDesc> d_full_tiles(full_tiles);

            d_o_full.fill_bf16_sentinel(s);
            const AttnNonPagedParams p_full{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = d_o_full.ptr,
                .gate = d_q_proj.ptr + kHd,
                .gate_head_stride = 2 * kHd,
                .total_q = kT4,
                .total_k = kT4,
                .d_tiles = d_full_tiles.ptr,
                .num_q_tiles = static_cast<int>(full_tiles.size()),
                .cfg = cfg_bidir,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p_full, s), WARP_OK);

            d_o_chunked.fill_bf16_sentinel(s);
            for (int c_beg = 0; c_beg < kT4; c_beg += kChunk) {
                const int c_end = std::min(kT4, c_beg + kChunk);
                const int c_len = c_end - c_beg;
                std::array<int32_t, 4> cu_q{};
                cu_q[0] = 0;
                for (size_t si = 0U; si < 3U; ++si) {
                    const int lo = std::max(c_beg, static_cast<int>(cu_k[si]));
                    const int hi = std::min(c_end, static_cast<int>(cu_k[si + 1U]));
                    cu_q[si + 1U] = cu_q[si] + std::max(0, hi - lo);
                }
                std::vector<AttnNonPagedQTileDesc> c_tiles;
                ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_q, cu_k, c_len, kT4, c_tiles), WARP_OK);
                const DevBuf<AttnNonPagedQTileDesc> d_ct(c_tiles);

                AttnNonPagedParams pc = p_full;
                pc.q = d_q.ptr + (static_cast<size_t>(c_beg) * q_row_elems);
                pc.out = d_o_chunked.ptr + (static_cast<size_t>(c_beg) * q_row_elems);
                pc.gate = d_q_proj.ptr + (static_cast<size_t>(c_beg) * q_row_elems * 2U) + kHd;
                pc.total_q = c_len;
                pc.d_tiles = d_ct.ptr;
                pc.num_q_tiles = static_cast<int>(c_tiles.size());
                ASSERT_EQ(attn_nonpaged_bf16(pc, s), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
            }
            expect_bit_exact_bf16(d_o_full.download(s), d_o_chunked.download(s),
                                  "4K bidir Q-chunked bit-exact vs single-pass");
        }

        // Isolated questions with STATE & question segments straddling 1024-row chunk boundaries.
        {
            const std::array<int32_t, 2> unit_offs = {0, 6};
            const std::array<int32_t, 6> seg_lens = {2200, 450, 500, 350, 300, 296};
            std::vector<AttnNonPagedQTileDesc> full_tiles;
            ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kT4, {}, full_tiles),
                      WARP_OK);
            const DevBuf<AttnNonPagedQTileDesc> d_full_tiles(full_tiles);

            d_o_full.fill_bf16_sentinel(s);
            const AttnNonPagedParams p_full{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = d_o_full.ptr,
                .gate = d_q_proj.ptr + kHd,
                .gate_head_stride = 2 * kHd,
                .total_q = kT4,
                .total_k = kT4,
                .d_tiles = d_full_tiles.ptr,
                .num_q_tiles = static_cast<int>(full_tiles.size()),
                .cfg = cfg_iso,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p_full, s), WARP_OK);

            d_o_chunked.fill_bf16_sentinel(s);
            for (int c_beg = 0; c_beg < kT4; c_beg += kChunk) {
                const int c_len = std::min(kChunk, kT4 - c_beg);
                std::vector<int32_t> chunk_offs(static_cast<size_t>(c_len));
                std::iota(chunk_offs.begin(), chunk_offs.end(), c_beg);
                std::vector<AttnNonPagedQTileDesc> c_tiles;
                ASSERT_EQ(
                    build_isolated_questions_q_tiles(unit_offs, seg_lens, kT4, chunk_offs, c_tiles),
                    WARP_OK);
                const DevBuf<AttnNonPagedQTileDesc> d_ct(c_tiles);

                AttnNonPagedParams pc = p_full;
                pc.q = d_q.ptr + (static_cast<size_t>(c_beg) * q_row_elems);
                pc.out = d_o_chunked.ptr + (static_cast<size_t>(c_beg) * q_row_elems);
                pc.gate = d_q_proj.ptr + (static_cast<size_t>(c_beg) * q_row_elems * 2U) + kHd;
                pc.total_q = c_len;
                pc.d_tiles = d_ct.ptr;
                pc.num_q_tiles = static_cast<int>(c_tiles.size());
                ASSERT_EQ(attn_nonpaged_bf16(pc, s), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
            }
            expect_bit_exact_bf16(d_o_full.download(s), d_o_chunked.download(s),
                                  "4K isolated Q-chunked bit-exact vs single-pass");
        }
    }

    // --- (b) T = 32768 inside 224 MiB ScratchArena (0 extra cudaMalloc) ---
    {
        auto ops_out = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_out.ok()) << ops_out.error;
        const VmmDriverOps ops = *ops_out.value;

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = 113U; // 224 MiB slab + 2 MiB encoder region
        res_cfg.init_stream = stream.handle();
        auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        auto& reservoir = **res_out.value;

        StreamQuiescer quiescer(ops);
        ScopedStreamRegistration stream_reg(quiescer, stream.handle());
        ASSERT_EQ(stream_reg.register_now(), WARP_OK);

        ScratchArenaConfig sc_cfg{};
        sc_cfg.slab_bytes = 224ULL * kMiB;
        sc_cfg.encoder_region_bytes = 2ULL * kMiB;
        auto sc_out = ScratchArena::create(reservoir, quiescer, sc_cfg);
        ASSERT_TRUE(sc_out.ok()) << sc_out.error;
        ScratchArena scratch = std::move(*sc_out.value);

        constexpr int kT32 = 32768;
        constexpr int kChunk = 2048;
        const size_t kv_elems = static_cast<size_t>(kT32) * kKvHeads * kHd;
        const size_t q_proj_chunk_elems = static_cast<size_t>(kChunk) * kHeads * 2U * kHd;
        const size_t q_chunk_elems = static_cast<size_t>(kChunk) * kHeads * kHd;

        // Allocate everything strictly inside the 224 MiB VA_Scratch slab.
        auto k_slice = scratch.alloc(kv_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
        auto v_slice = scratch.alloc(kv_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
        auto qproj_slice =
            scratch.alloc(q_proj_chunk_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
        auto q_slice = scratch.alloc(q_chunk_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
        auto o_slice = scratch.alloc(q_chunk_elems * sizeof(__nv_bfloat16), kAttnScratchAlignBytes);
        auto tiles_slice = scratch.alloc(
            static_cast<size_t>(kChunk) * sizeof(AttnNonPagedQTileDesc), kAttnScratchAlignBytes);
        auto bad_slice = scratch.alloc(sizeof(uint32_t), kAttnScratchAlignBytes);
        ASSERT_TRUE(k_slice.ok() && v_slice.ok() && qproj_slice.ok() && q_slice.ok() &&
                    o_slice.ok() && tiles_slice.ok() && bad_slice.ok());
        EXPECT_LE(scratch.used_bytes(), 224ULL * kMiB);

        auto* d_k = device_ptr_cast<__nv_bfloat16>(k_slice.value->va);
        auto* d_v = device_ptr_cast<__nv_bfloat16>(v_slice.value->va);
        auto* d_qproj = device_ptr_cast<__nv_bfloat16>(qproj_slice.value->va);
        auto* d_q = device_ptr_cast<__nv_bfloat16>(q_slice.value->va);
        auto* d_o = device_ptr_cast<__nv_bfloat16>(o_slice.value->va);
        auto* d_tiles = device_ptr_cast<AttnNonPagedQTileDesc>(tiles_slice.value->va);
        auto* d_bad = device_ptr_cast<uint32_t>(bad_slice.value->va);

        launch_fill_bf16_pattern(d_k, kv_elems, 4001U, s);
        launch_fill_bf16_pattern(d_v, kv_elems, 4002U, s);
        launch_fill_bf16_pattern(d_qproj, q_proj_chunk_elems, 4003U, s);
        launch_fill_bf16_pattern(d_q, q_chunk_elems, 4004U, s);
        ASSERT_EQ(cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), s), cudaSuccess);

        // 1. 32K bidirectional_varlen packed [10000, 12768, 10000].
        const std::array<int32_t, 4> cu_k = {0, 10000, 22768, kT32};
        for (int c_beg = 0; c_beg < kT32; c_beg += kChunk) {
            const int c_end = c_beg + kChunk;
            std::array<int32_t, 4> cu_q{};
            cu_q[0] = 0;
            for (size_t si = 0U; si < 3U; ++si) {
                const int lo = std::max(c_beg, static_cast<int>(cu_k[si]));
                const int hi = std::min(c_end, static_cast<int>(cu_k[si + 1U]));
                cu_q[si + 1U] = cu_q[si] + std::max(0, hi - lo);
            }
            std::vector<AttnNonPagedQTileDesc> c_tiles;
            ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu_q, cu_k, kChunk, kT32, c_tiles), WARP_OK);
            ASSERT_EQ(cudaMemcpyAsync(d_tiles, c_tiles.data(),
                                      c_tiles.size() * sizeof(AttnNonPagedQTileDesc),
                                      cudaMemcpyHostToDevice, s),
                      cudaSuccess);
            launch_fill_u16(d_o, q_chunk_elems, kOutSentinelBits, s);
            const AttnNonPagedParams p{
                .q = d_q,
                .k = d_k,
                .v = d_v,
                .out = d_o,
                .gate = d_qproj + kHd,
                .gate_head_stride = 2 * kHd,
                .total_q = kChunk,
                .total_k = kT32,
                .d_tiles = d_tiles,
                .num_q_tiles = static_cast<int>(c_tiles.size()),
                .cfg = cfg_bidir,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p, s), WARP_OK);
            check_bf16_finite_non_sentinel_kernel<<<256, 256, 0, s>>>(d_o, q_chunk_elems,
                                                                      kOutSentinelBits, d_bad);
        }

        // 2. 32K isolated_questions: STATE=16384 + 64 questions x 256 tokens = 32768.
        std::vector<int32_t> iso_seg_lens(65U, 256);
        iso_seg_lens[0] = 16384;
        const std::array<int32_t, 2> iso_uoffs = {0, 65};
        for (int c_beg = 0; c_beg < kT32; c_beg += kChunk) {
            std::vector<int32_t> chunk_offs(static_cast<size_t>(kChunk));
            std::iota(chunk_offs.begin(), chunk_offs.end(), c_beg);
            std::vector<AttnNonPagedQTileDesc> c_tiles;
            ASSERT_EQ(build_isolated_questions_q_tiles(iso_uoffs, iso_seg_lens, kT32, chunk_offs,
                                                       c_tiles),
                      WARP_OK);
            ASSERT_EQ(cudaMemcpyAsync(d_tiles, c_tiles.data(),
                                      c_tiles.size() * sizeof(AttnNonPagedQTileDesc),
                                      cudaMemcpyHostToDevice, s),
                      cudaSuccess);
            launch_fill_u16(d_o, q_chunk_elems, kOutSentinelBits, s);
            const AttnNonPagedParams p{
                .q = d_q,
                .k = d_k,
                .v = d_v,
                .out = d_o,
                .gate = d_qproj + kHd,
                .gate_head_stride = 2 * kHd,
                .total_q = kChunk,
                .total_k = kT32,
                .d_tiles = d_tiles,
                .num_q_tiles = static_cast<int>(c_tiles.size()),
                .cfg = cfg_iso,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p, s), WARP_OK);
            check_bf16_finite_non_sentinel_kernel<<<256, 256, 0, s>>>(d_o, q_chunk_elems,
                                                                      kOutSentinelBits, d_bad);
        }

        uint32_t h_bad = 1U;
        ASSERT_EQ(cudaMemcpyAsync(&h_bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, s),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
        EXPECT_EQ(h_bad, 0U) << "32K Q-chunked inside 224 MiB VA_Scratch produced NaN/Inf/sentinel";
    }
}

// ============================================================================
// 6. Active PdlScope & CUDA Graph Capture/Replay Bit-Exactness
// ============================================================================
TEST(AttnNonPagedGpu, PdlScopeAndCudaGraphCaptureReplay) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kRotaryDim, kRotaryPairs, kRopeTheta, 256LL));

    constexpr int kT = 135;
    const std::array<int32_t, 2> unit_offs = {0, 4};
    const std::array<int32_t, 4> seg_lens = {55, 25, 31, 24};

    const AttnNonPagedConfig cfg_iso{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::IsolatedQuestions,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg_iso), WARP_OK);

    DevBuf<__nv_bfloat16> d_q_proj(static_cast<size_t>(kT) * kHeads * 2U * kHd);
    DevBuf<__nv_bfloat16> d_k_in(static_cast<size_t>(kT) * kKvHeads * kHd);
    DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(kT) * kKvHeads * kHd);
    DevBuf<__nv_bfloat16> d_qn_w(kHd);
    DevBuf<__nv_bfloat16> d_kn_w(kHd);
    DevBuf<__nv_bfloat16> d_q_prep(static_cast<size_t>(kT) * kHeads * kHd);
    DevBuf<__nv_bfloat16> d_k_prep(d_k_in.count);
    DevBuf<__nv_bfloat16> d_o_eager(d_q_prep.count);
    DevBuf<__nv_bfloat16> d_o_pdl(d_q_prep.count);
    DevBuf<__nv_bfloat16> d_o_graph(d_q_prep.count);

    launch_fill_bf16_pattern(d_q_proj.ptr, d_q_proj.count, 5001U, s);
    launch_fill_bf16_pattern(d_k_in.ptr, d_k_in.count, 5002U, s);
    launch_fill_bf16_pattern(d_v.ptr, d_v.count, 5003U, s);
    launch_fill_bf16_pattern(d_qn_w.ptr, d_qn_w.count, 5004U, s);
    launch_fill_bf16_pattern(d_kn_w.ptr, d_kn_w.count, 5005U, s);

    std::vector<int32_t> h_pos(kT);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    const DevBuf<int32_t> d_pos(h_pos);

    std::vector<AttnNonPagedQTileDesc> tiles;
    ASSERT_EQ(build_isolated_questions_q_tiles(unit_offs, seg_lens, kT, {}, tiles), WARP_OK);
    const DevBuf<AttnNonPagedQTileDesc> d_tiles(tiles);

    const AttnNonPagedQkvPrepParams prep{
        .q_proj = d_q_proj.ptr,
        .q_out = d_q_prep.ptr,
        .q_norm_w = d_qn_w.ptr,
        .d_q_positions = d_pos.ptr,
        .q_rows = kT,
        .k_in = d_k_in.ptr,
        .k_out = d_k_prep.ptr,
        .k_norm_w = d_kn_w.ptr,
        .d_k_positions = d_pos.ptr,
        .k_rows = kT,
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .eps = kEps,
        .weight_offset = 1.0F,
        .rope_tab = rope.tab,
    };

    const auto make_fa2 = [&](__nv_bfloat16* out_ptr) {
        return AttnNonPagedParams{
            .q = d_q_prep.ptr,
            .k = d_k_prep.ptr,
            .v = d_v.ptr,
            .out = out_ptr,
            .gate = d_q_proj.ptr + kHd,
            .gate_head_stride = 2 * kHd,
            .total_q = kT,
            .total_k = kT,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(tiles.size()),
            .cfg = cfg_iso,
        };
    };

    // 1. Eager without PDL.
    d_q_prep.fill_bf16_sentinel(s);
    d_k_prep.fill_bf16_sentinel(s);
    d_o_eager.fill_bf16_sentinel(s);
    ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
    ASSERT_EQ(attn_nonpaged_bf16(make_fa2(d_o_eager.ptr), s), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

    // 2. Eager with active PdlScope.
    d_q_prep.fill_bf16_sentinel(s);
    d_k_prep.fill_bf16_sentinel(s);
    d_o_pdl.fill_bf16_sentinel(s);
    {
        const warp::PdlScope pdl;
        ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
        ASSERT_EQ(attn_nonpaged_bf16(make_fa2(d_o_pdl.ptr), s), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_bit_exact_bf16(d_o_eager.download(s), d_o_pdl.download(s), "PdlScope bit-exact");

    // 3. CUDA Graph capture + replay.
    ScopedCudaGraph graph;
    ScopedCudaGraphExec exec;
    ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    {
        const warp::PdlScope pdl;
        ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
        ASSERT_EQ(attn_nonpaged_bf16(make_fa2(d_o_graph.ptr), s), WARP_OK);
    }
    ASSERT_EQ(cudaStreamEndCapture(s, &graph.handle), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

    d_q_prep.fill_bf16_sentinel(s);
    d_k_prep.fill_bf16_sentinel(s);
    d_o_graph.fill_bf16_sentinel(s);
    ASSERT_EQ(cudaGraphLaunch(exec.handle, s), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_bit_exact_bf16(d_o_eager.download(s), d_o_graph.download(s), "CUDA Graph replay 1");

    // Update inputs in-place and verify second replay matches fresh eager run bit-exact!
    launch_fill_bf16_pattern(d_q_proj.ptr, d_q_proj.count, 9001U, s);
    launch_fill_bf16_pattern(d_v.ptr, d_v.count, 9002U, s);
    d_o_eager.fill_bf16_sentinel(s);
    ASSERT_EQ(attn_qkv_prep_gated_bf16(prep, s), WARP_OK);
    ASSERT_EQ(attn_nonpaged_bf16(make_fa2(d_o_eager.ptr), s), WARP_OK);
    d_o_graph.fill_bf16_sentinel(s);
    ASSERT_EQ(cudaGraphLaunch(exec.handle, s), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_bit_exact_bf16(d_o_eager.download(s), d_o_graph.download(s), "CUDA Graph replay 2");
}

// ============================================================================
// 7. Negative Launcher Matrix (zero kernel launch, sentinel intact)
// ============================================================================
TEST(AttnNonPagedGpu, NegativeLauncherMatrixZeroKernelLaunch) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kRotaryDim, kRotaryPairs, kRopeTheta, 256LL));

    const DevBuf<uint8_t> d_in(65536U);
    const DevBuf<uint8_t> d_norm_w(4096U);
    const DevBuf<uint8_t> d_pos(256U);
    const DevBuf<uint8_t> d_tiles(256U);
    DevBuf<uint8_t> d_out(65536U);
    d_out.fill_byte_sentinel(kSentinelByte);

    const AttnNonPagedConfig good_cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kAttnScale,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };

    // 1. attn_nonpaged_prepare rejections.
    for (const int bad_hd : {-256, 0, 64, 128, 512}) {
        AttnNonPagedConfig c = good_cfg;
        c.head_dim = bad_hd;
        EXPECT_EQ(attn_nonpaged_prepare(c), WARP_ERR_INVALID_ARG);
    }
    {
        AttnNonPagedConfig c = good_cfg;
        c.mask = static_cast<AttnNonPagedMask>(7U);
        EXPECT_EQ(attn_nonpaged_prepare(c), WARP_ERR_INVALID_ARG);
    }

    // 2. attn_qkv_prep_gated_bf16 rejections.
    const AttnNonPagedQkvPrepParams base_prep{
        .q_proj = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr),
        .q_out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .q_norm_w = reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
        .d_q_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
        .q_rows = 4,
        .q_in_head_stride = 0,
        .k_in = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr),
        .k_out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .k_norm_w = reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
        .d_k_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
        .k_rows = 4,
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .eps = kEps,
        .weight_offset = 1.0F,
        .rope_tab = rope.tab,
    };
    {
        AttnNonPagedQkvPrepParams p = base_prep;
        p.q_rows = 0;
        p.k_rows = 0;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.head_dim = 128;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_proj = nullptr;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_out = byte_offset<__nv_bfloat16>(d_out.ptr, 8U);
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_in_head_stride = 260; // not % 8
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.k_norm_w = nullptr;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.eps = -1.0e-6F;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.weight_offset = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.rope_tab.head_dim = 24; // not % 16
        p.rope_tab.rotary_pairs = 12;
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.rope_tab.head_dim = 512; // > head_dim
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.rope_tab.lo = byte_offset_const<float>(rope.tab.lo, 4U);
        EXPECT_EQ(attn_qkv_prep_gated_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    // 3. attn_nonpaged_bf16 rejections.
    const AttnNonPagedParams base_fa2{
        .q = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr),
        .k = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr),
        .v = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr),
        .out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .gate = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr) + kHd,
        .gate_head_stride = 2 * kHd,
        .total_q = 4,
        .total_k = 4,
        .d_tiles = reinterpret_cast<const AttnNonPagedQTileDesc*>(d_tiles.ptr),
        .num_q_tiles = 1,
        .cfg = good_cfg,
    };
    {
        AttnNonPagedParams p = base_fa2;
        p.q = nullptr;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.k = nullptr;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.v = nullptr;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.out = nullptr;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.d_tiles = nullptr;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.d_tiles = byte_offset_const<AttnNonPagedQTileDesc>(d_tiles.ptr, 8U);
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.gate = byte_offset_const<__nv_bfloat16>(d_in.ptr, 8U);
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.gate_head_stride = 252; // < head_dim
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.gate_head_stride = 260; // not % 8
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.q_row_stride = 16LL; // < packed
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.total_q = 0;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.total_k = 0;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.num_q_tiles = 0;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.cfg.attn_scale = 0.0F;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_fa2;
        p.cfg.head_dim = 128;
        EXPECT_EQ(attn_nonpaged_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    const auto got = d_out.download();
    const std::vector<uint8_t> expected(got.size(), static_cast<uint8_t>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), got.size()), 0);
}

} // namespace
} // namespace warp::attn
