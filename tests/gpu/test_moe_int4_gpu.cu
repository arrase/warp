#include "vmm_test_helpers.cuh"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr int64_t kTargetH = 2816LL;
constexpr int64_t kTargetI = 704LL;
constexpr int32_t kTargetE = 128;
constexpr int32_t kTargetTopK = 8;
constexpr int32_t kBlockM = kMoeDefaultPrefillBlockM; // 64
constexpr double kGeluSqrt2OverPi = 0.79788456080286535588;
constexpr double kGeluCubicCoeff = 0.044715;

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

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        EXPECT_EQ(cudaMemcpy(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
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

struct ScopedStream {
    cudaStream_t handle = nullptr;
    ScopedStream() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~ScopedStream() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
};

struct ScopedGraph {
    cudaGraph_t handle = nullptr;
    ScopedGraph() = default;
    ~ScopedGraph() {
        if (handle != nullptr) {
            (void)cudaGraphDestroy(handle);
        }
    }
    ScopedGraph(const ScopedGraph&) = delete;
    ScopedGraph& operator=(const ScopedGraph&) = delete;
};

struct ScopedGraphExec {
    cudaGraphExec_t handle = nullptr;
    ScopedGraphExec() = default;
    ~ScopedGraphExec() {
        if (handle != nullptr) {
            (void)cudaGraphExecDestroy(handle);
        }
    }
    ScopedGraphExec(const ScopedGraphExec&) = delete;
    ScopedGraphExec& operator=(const ScopedGraphExec&) = delete;
};

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_sym(uint32_t& state, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] float rand_pos(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
}

[[nodiscard]] uint16_t f32_to_f16_bits(float x) noexcept {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] float f16_bits_to_f32(uint16_t bits) noexcept {
    __half_raw raw{};
    raw.x = bits;
    return __half2float(__half(raw));
}

[[nodiscard]] double ulp_bf16(double x) noexcept {
    const double ax = std::fabs(x);
    if (ax == 0.0) {
        return std::ldexp(1.0, -133);
    }
    int exp2 = 0;
    (void)std::frexp(ax, &exp2);
    return std::ldexp(1.0, std::max(exp2 - 8, -133));
}

[[nodiscard]] double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
    EXPECT_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0;
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

[[nodiscard]] double gelu_pytorch_tanh_f64(double x) noexcept {
    const double inner = kGeluSqrt2OverPi * (x + (kGeluCubicCoeff * x * x * x));
    return 0.5 * x * (1.0 + std::tanh(inner));
}

[[nodiscard]] double silu_f64(double x) noexcept {
    return x / (1.0 + std::exp(-x));
}

// Fill one INT4_SYM_G32 matrix [n, k] into row_k_lo_hi codes and tile_n64_k32 F16 scales.
void fill_int4_matrix(uint8_t* codes, uint16_t* scales, int64_t n, int64_t k, uint32_t& rng,
                      float scale_lo = 0.0012F, float scale_hi = 0.0055F) {
    const int64_t k_groups = k / 32LL;
    const int64_t half_k = k / 2LL;
    for (int64_t row = 0LL; row < n; ++row) {
        uint8_t* wrow = codes + (static_cast<size_t>(row) * static_cast<size_t>(half_k));
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const float sc = rand_pos(rng, scale_lo, scale_hi);
            scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))] = f32_to_f16_bits(sc);
            uint8_t* cgrp = wrow + (static_cast<size_t>(g) * 16U);
            for (int b = 0; b < 16; ++b) {
                const uint32_t r = xorshift32(rng);
                cgrp[b] = static_cast<uint8_t>(r & 0xFFU);
            }
        }
    }
}

// Fill one packed INT4_SYM_G32 expert blob matching MoeExpertBlobLayout with zero tail-pad.
void fill_int4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    fill_int4_matrix(blob + layout.planes.gate_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.gate_scales_offset), inter, h,
                     rng);
    fill_int4_matrix(blob + layout.planes.up_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.up_scales_offset), inter, h,
                     rng);
    fill_int4_matrix(blob + layout.planes.down_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.down_scales_offset), h, inter,
                     rng);
}

// Clean-room FP64 INT4_SYM_G32 matvec: y[n] = x[k] * dequant(codes[n, k/2], scales)^T.
void ref_int4_matvec_f64(const double* x, const uint8_t* codes, const uint16_t* scales, int64_t n,
                         int64_t k, std::vector<double>& y_out,
                         std::vector<double>* abs_sum_out = nullptr) {
    const int64_t k_groups = k / 32LL;
    const int64_t half_k = k / 2LL;
    y_out.assign(static_cast<size_t>(n), 0.0);
    if (abs_sum_out != nullptr) {
        abs_sum_out->assign(static_cast<size_t>(n), 0.0);
    }

    for (int64_t col = 0LL; col < n; ++col) {
        const uint8_t* wrow = codes + (static_cast<size_t>(col) * static_cast<size_t>(half_k));
        double acc = 0.0;
        double abs_acc = 0.0;
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const uint16_t dw_bits = scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(col), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))];
            const double dw = static_cast<double>(f16_bits_to_f32(dw_bits));
            const uint8_t* cgrp = wrow + (static_cast<size_t>(g) * 16U);
            const double* xgrp = x + (static_cast<size_t>(g) * 32U);
            double g_acc = 0.0;
            double g_abs = 0.0;
            for (int b = 0; b < 16; ++b) {
                const uint8_t packed = cgrp[b];
                const double q0 = static_cast<double>(static_cast<int>(packed & 0x0FU) - 8);
                const double q1 = static_cast<double>(static_cast<int>((packed >> 4U) & 0x0FU) - 8);
                const double p0 = xgrp[2 * b] * q0;
                const double p1 = xgrp[(2 * b) + 1] * q1;
                g_acc += p0 + p1;
                g_abs += std::fabs(p0) + std::fabs(p1);
            }
            acc += g_acc * dw;
            abs_acc += g_abs * std::fabs(dw);
        }
        y_out[static_cast<size_t>(col)] = acc;
        if (abs_sum_out != nullptr) {
            (*abs_sum_out)[static_cast<size_t>(col)] = abs_acc;
        }
    }
}

struct MoeFp64Ref {
    std::vector<double> y_gpu;
    std::vector<double> y_cpu;
    std::vector<double> y_total;
};

// Clean-room CPU FP64 MoE layer oracle for selected token indices `rows_to_eval`.
[[nodiscard]] MoeFp64Ref
ref_moe_layer_f64_rows(const std::vector<__nv_bfloat16>& x_bf16,
                       const std::vector<int32_t>& topk_indices,
                       const std::vector<float>& topk_weights, const uint8_t* host_blobs_base,
                       const std::vector<int32_t>* expert_slot, const MoeExpertBlobLayout& layout,
                       MoeActivation activation, const std::vector<int64_t>& rows_to_eval) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    const auto top_k = static_cast<int32_t>(layout.top_k);
    const size_t n_rows = rows_to_eval.size();

    MoeFp64Ref ref;
    ref.y_gpu.assign(n_rows * static_cast<size_t>(h), 0.0);
    ref.y_cpu.assign(n_rows * static_cast<size_t>(h), 0.0);
    ref.y_total.assign(n_rows * static_cast<size_t>(h), 0.0);

    std::vector<double> x_row(static_cast<size_t>(h));
    std::vector<double> gate_out;
    std::vector<double> up_out;
    std::vector<double> act_out(static_cast<size_t>(inter));
    std::vector<double> down_out;

    for (size_t ri = 0U; ri < n_rows; ++ri) {
        const int64_t tok = rows_to_eval[ri];
        for (int64_t c = 0LL; c < h; ++c) {
            x_row[static_cast<size_t>(c)] =
                static_cast<double>(__bfloat162float(x_bf16[(static_cast<size_t>(tok) * h) + c]));
        }
        const size_t dst_row = ri * static_cast<size_t>(h);
        for (int32_t k = 0; k < top_k; ++k) {
            const size_t p_idx = (static_cast<size_t>(tok) * static_cast<size_t>(top_k)) + k;
            const int32_t e = topk_indices[p_idx];
            const double w = static_cast<double>(topk_weights[p_idx]);
            const bool is_hot =
                (expert_slot == nullptr) || ((*expert_slot)[static_cast<size_t>(e)] >= 0);
            const int32_t blob_idx =
                (expert_slot != nullptr && is_hot) ? (*expert_slot)[static_cast<size_t>(e)] : e;
            const uint8_t* blob = host_blobs_base + (static_cast<size_t>(blob_idx) *
                                                     static_cast<size_t>(layout.blob_stride_bytes));

            ref_int4_matvec_f64(
                x_row.data(), blob + layout.planes.gate_codes_offset,
                reinterpret_cast<const uint16_t*>(blob + layout.planes.gate_scales_offset), inter,
                h, gate_out);
            ref_int4_matvec_f64(
                x_row.data(), blob + layout.planes.up_codes_offset,
                reinterpret_cast<const uint16_t*>(blob + layout.planes.up_scales_offset), inter, h,
                up_out);
            for (int64_t c = 0LL; c < inter; ++c) {
                const double g = gate_out[static_cast<size_t>(c)];
                const double u = up_out[static_cast<size_t>(c)];
                act_out[static_cast<size_t>(c)] = (activation == MoeActivation::GeGlu)
                                                      ? (gelu_pytorch_tanh_f64(g) * u)
                                                      : (silu_f64(g) * u);
            }
            ref_int4_matvec_f64(
                act_out.data(), blob + layout.planes.down_codes_offset,
                reinterpret_cast<const uint16_t*>(blob + layout.planes.down_scales_offset), h,
                inter, down_out);
            for (int64_t c = 0LL; c < h; ++c) {
                const double contrib = w * down_out[static_cast<size_t>(c)];
                ref.y_total[dst_row + static_cast<size_t>(c)] += contrib;
                if (is_hot) {
                    ref.y_gpu[dst_row + static_cast<size_t>(c)] += contrib;
                } else {
                    ref.y_cpu[dst_row + static_cast<size_t>(c)] += contrib;
                }
            }
        }
    }
    return ref;
}

struct RoutingFixture {
    std::vector<int32_t> indices;
    std::vector<float> weights;
};

[[nodiscard]] RoutingFixture make_routing(int64_t m, int32_t num_experts, int32_t top_k, bool zipf,
                                          uint32_t& rng) {
    RoutingFixture rf;
    rf.indices.resize(static_cast<size_t>(m * top_k));
    rf.weights.resize(static_cast<size_t>(m * top_k));

    std::vector<double> cdf(static_cast<size_t>(num_experts), 0.0);
    if (zipf) {
        double total = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            total += 1.0 / std::pow(static_cast<double>(e + 1), 1.05);
            cdf[static_cast<size_t>(e)] = total;
        }
        for (double& v : cdf) {
            v /= total;
        }
    }

    std::vector<uint8_t> used(static_cast<size_t>(num_experts), 0U);
    for (int64_t t = 0LL; t < m; ++t) {
        std::fill(used.begin(), used.end(), 0U);
        float w_sum = 0.0F;
        for (int32_t s = 0; s < top_k; ++s) {
            int32_t picked = 0;
            if (!zipf) {
                picked = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(num_experts));
            } else {
                const double u = static_cast<double>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0;
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                picked =
                    static_cast<int32_t>(std::min<ptrdiff_t>(it - cdf.begin(), num_experts - 1));
            }
            while (used[static_cast<size_t>(picked)] != 0U) {
                picked = (picked + 1) % num_experts;
            }
            used[static_cast<size_t>(picked)] = 1U;
            const float w = rand_pos(rng, 0.1F, 1.0F);
            const size_t idx = (static_cast<size_t>(t) * static_cast<size_t>(top_k)) + s;
            rf.indices[idx] = picked;
            rf.weights[idx] = w;
            w_sum += w;
        }
        for (int32_t s = 0; s < top_k; ++s) {
            rf.weights[(static_cast<size_t>(t) * static_cast<size_t>(top_k)) + s] /= w_sum;
        }
    }
    return rf;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_bf16_input(int64_t m, int64_t hidden, uint32_t& rng) {
    std::vector<__nv_bfloat16> x(static_cast<size_t>(m * hidden));
    for (auto& v : x) {
        v = __float2bfloat16_rn(rand_sym(rng, 0.35F));
    }
    return x;
}

// Reference using individual dense Phase 05 act_q8_g32_bf16 + w4a8_tma_gemm_bf16 + geglu_q8_g32.
[[nodiscard]] std::vector<double> run_summed_dense_w4a8_reference(
    const std::vector<__nv_bfloat16>& h_x, const std::vector<int32_t>& h_idx,
    const std::vector<float>& h_w, const uint8_t* d_experts_base, const MoeExpertBlobLayout& layout,
    int64_t m, int32_t num_experts, int32_t top_k, cudaStream_t stream) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);

    std::vector<std::vector<int32_t>> expert_pairs(static_cast<size_t>(num_experts));
    for (int64_t t = 0LL; t < m; ++t) {
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t p = static_cast<int32_t>((t * top_k) + s);
            expert_pairs[static_cast<size_t>(h_idx[static_cast<size_t>(p)])].push_back(p);
        }
    }

    std::vector<__nv_bfloat16> slot_out_host(static_cast<size_t>(m * top_k * h));
    for (int32_t e = 0; e < num_experts; ++e) {
        const auto& pairs = expert_pairs[static_cast<size_t>(e)];
        if (pairs.empty()) {
            continue;
        }
        const auto me = static_cast<int64_t>(pairs.size());
        std::vector<__nv_bfloat16> x_e(static_cast<size_t>(me * h));
        for (int64_t r = 0LL; r < me; ++r) {
            const int32_t tok = pairs[static_cast<size_t>(r)] / top_k;
            std::memcpy(x_e.data() + (static_cast<size_t>(r) * static_cast<size_t>(h)),
                        h_x.data() + (static_cast<size_t>(tok) * static_cast<size_t>(h)),
                        static_cast<size_t>(h) * sizeof(__nv_bfloat16));
        }

        const DevBuf<__nv_bfloat16> d_x_e(x_e);
        DevBuf<int8_t> d_a1_c(static_cast<size_t>(me * h));
        DevBuf<float> d_a1_s(static_cast<size_t>(me * (h / 32LL)));
        DevBuf<__nv_bfloat16> d_gu(static_cast<size_t>(me * 2LL * inter));
        DevBuf<int8_t> d_a2_c(static_cast<size_t>(me * inter));
        DevBuf<float> d_a2_s(static_cast<size_t>(me * (inter / 32LL)));
        DevBuf<__nv_bfloat16> d_dn(static_cast<size_t>(me * h));

        const uint8_t* blob_e = d_experts_base + (static_cast<size_t>(e) *
                                                  static_cast<size_t>(layout.blob_stride_bytes));
        EXPECT_EQ(act_q8_g32_bf16(d_x_e.ptr, d_a1_c.ptr, d_a1_s.ptr, nullptr, me, h, stream),
                  WARP_OK);
        EXPECT_EQ(w4a8_tma_gemm_bf16(
                      d_a1_c.ptr, d_a1_s.ptr, blob_e + layout.planes.gate_codes_offset,
                      reinterpret_cast<const uint16_t*>(blob_e + layout.planes.gate_scales_offset),
                      d_gu.ptr, me, 2LL * inter, h, stream),
                  WARP_OK);
        EXPECT_EQ(geglu_q8_g32_bf16(d_gu.ptr, d_a2_c.ptr, d_a2_s.ptr, me, inter, stream), WARP_OK);
        EXPECT_EQ(w4a8_tma_gemm_bf16(
                      d_a2_c.ptr, d_a2_s.ptr, blob_e + layout.planes.down_codes_offset,
                      reinterpret_cast<const uint16_t*>(blob_e + layout.planes.down_scales_offset),
                      d_dn.ptr, me, h, inter, stream),
                  WARP_OK);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const std::vector<__nv_bfloat16> dn_host = d_dn.download();
        for (int64_t r = 0LL; r < me; ++r) {
            const int32_t pair_idx = pairs[static_cast<size_t>(r)];
            std::memcpy(slot_out_host.data() +
                            (static_cast<size_t>(pair_idx) * static_cast<size_t>(h)),
                        dn_host.data() + (static_cast<size_t>(r) * static_cast<size_t>(h)),
                        static_cast<size_t>(h) * sizeof(__nv_bfloat16));
        }
    }

    std::vector<double> y_dense(static_cast<size_t>(m * h), 0.0);
    for (int64_t t = 0LL; t < m; ++t) {
        for (int32_t s = 0; s < top_k; ++s) {
            const size_t p_idx = (static_cast<size_t>(t) * static_cast<size_t>(top_k)) + s;
            const double w = static_cast<double>(h_w[p_idx]);
            for (int64_t c = 0LL; c < h; ++c) {
                const double v = static_cast<double>(
                    __bfloat162float(slot_out_host[(p_idx * static_cast<size_t>(h)) + c]));
                y_dense[(static_cast<size_t>(t) * static_cast<size_t>(h)) + c] += w * v;
            }
        }
    }
    return y_dense;
}

template <typename T> void expect_all_sentinel_bytes(const DevBuf<T>& buf, const char* label) {
    std::vector<uint8_t> raw(buf.bytes());
    ASSERT_EQ(cudaMemcpy(raw.data(), buf.ptr, buf.bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0U; i < raw.size(); ++i) {
        if (raw[i] != static_cast<uint8_t>(kSentinelByte)) {
            ADD_FAILURE() << label << " byte[" << i << "] modified: got 0x" << std::hex
                          << static_cast<unsigned>(raw[i]) << " expected 0x"
                          << static_cast<unsigned>(kSentinelByte);
            return;
        }
    }
}

// MUST RUN FIRST: Dynamic SMEM preparation cache is process-wide. Verify that unprepared
// > 48 KiB dynamic SMEM launches (W4A16 m = 16 and W4A8 max_tiles <= sm_count) are rejected
// inside CUDA Graph capture with WARP_ERR_INVALID_ARG, record 0 graph nodes, and leave all
// sentinel-filled output/scratch buffers untouched.
TEST(MoeInt4GpuTest, UnpreparedCudaGraphCaptureRejectedSentinelUntouched) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x01020304U;

    // 1. Unprepared W4A16 m = 16 (> 48 KiB dynamic SMEM).
    {
        constexpr int32_t kE = 8;
        constexpr int32_t kK = 2;
        constexpr int64_t kM = 16LL;
        constexpr int64_t kH = 256LL;
        constexpr int64_t kI = 128LL;
        auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::INT4_SYM_G32,
            .activation = MoeActivation::GeGlu,
            .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
            .num_layers = 1U,
            .num_experts = static_cast<uint32_t>(kE),
            .top_k = static_cast<uint32_t>(kK),
            .hidden_size = static_cast<uint32_t>(kH),
            .intermediate_size = static_cast<uint32_t>(kI),
        });
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(kE) * layout.blob_stride_bytes, 0U);
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);
        const RoutingFixture rt = make_routing(kM, kE, kK, false, rng);
        const DevBuf<__nv_bfloat16> d_x(make_bf16_input(kM, kH, rng));
        const DevBuf<__nv_bfloat16> d_act(make_bf16_input(kM * kK, kI, rng));
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kK, 17LL,
                                      kBlockM, d_align.ptr, d_align.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(kM, kH, kI, kE, kK, sm);
        ASSERT_EQ(tile_lay.m_cols, kMoeTileMediumMCols);
        DevBuf<uint8_t> d_tscratch(tile_lay.total_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kH));
        DevBuf<__nv_bfloat16> d_act_out(static_cast<size_t>(kM * kK * kI));
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kK * kH));
        d_tscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
        d_act_out.fill_sentinel(kSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        ScopedGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        EXPECT_EQ(moe_int4_w4a16_tile_layer_bf16(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_bf16.ptr, kM, kH, kI, kE, kK,
                      MoeActivation::GeGlu, sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                      d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_f32.ptr, kM, kH, kI, kE, kK,
                      MoeActivation::SwiGlu, sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                      d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a16_tile_gate_up_act(d_x.ptr, w_desc, ws, d_act_out.ptr, kM, kH, kI,
                                                  kE, kK, MoeActivation::GeGlu, sm,
                                                  MoeExpertFilter::AllResident, d_tscratch.ptr,
                                                  d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a16_tile_down(d_act.ptr, w_desc, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                           kK, sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                           d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        size_t num_nodes = 999U;
        ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
        EXPECT_EQ(num_nodes, 0U) << "Unprepared W4A16 capture must not record partial kernels";

        expect_all_sentinel_bytes(d_tscratch, "unprepared_w4a16_scratch");
        expect_all_sentinel_bytes(d_out_f32, "unprepared_w4a16_out_f32");
        expect_all_sentinel_bytes(d_out_bf16, "unprepared_w4a16_out_bf16");
        expect_all_sentinel_bytes(d_act_out, "unprepared_w4a16_act_out");
        expect_all_sentinel_bytes(d_slot_out, "unprepared_w4a16_slot_out");
    }

    // 2. Unprepared W4A8 max_tiles <= sm_count (kStages = 4, > 48 KiB dynamic SMEM).
    {
        constexpr int32_t kE = 4;
        constexpr int32_t kK = 1;
        constexpr int64_t kM = 4LL;
        constexpr int64_t kH = 256LL; // kKAligned128 = true for Pass 1
        constexpr int64_t kI = 192LL; // kKAligned128 = false for Pass 2
        auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::INT4_SYM_G32,
            .activation = MoeActivation::GeGlu,
            .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
            .num_layers = 1U,
            .num_experts = static_cast<uint32_t>(kE),
            .top_k = static_cast<uint32_t>(kK),
            .hidden_size = static_cast<uint32_t>(kH),
            .intermediate_size = static_cast<uint32_t>(kI),
        });
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(kE) * layout.blob_stride_bytes, 0U);
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);
        DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kE));
        ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kE, kH, kI, d_tma.ptr, stream.handle),
                  WARP_OK);

        const RoutingFixture rt = make_routing(kM, kE, kK, false, rng);
        const DevBuf<__nv_bfloat16> d_x(make_bf16_input(kM, kH, rng));
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kK, 17LL,
                                      kBlockM, d_align.ptr, d_align.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        ASSERT_LE((kI / 64LL) * ws.max_m_blocks, static_cast<int64_t>(sm));
        ASSERT_LE(((kH + 127LL) / 128LL) * ws.max_m_blocks, static_cast<int64_t>(sm));

        const MoeInt4W4A8ScratchLayout g_lay =
            moe_int4_w4a8_grouped_scratch_layout(kM, kH, kI, kE, kK, kBlockM);
        DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kH));
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        auto* act1_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act1_codes_offset);
        auto* act1_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act1_scales_offset);
        auto* act2_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act2_codes_offset);
        auto* act2_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act2_scales_offset);
        auto* slot_out =
            reinterpret_cast<__nv_bfloat16*>(d_gscratch.ptr + g_lay.slot_out_bf16_offset);

        ScopedGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        EXPECT_EQ(moe_int4_w4a8_grouped_layer_bf16(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false, ws, d_out_bf16.ptr, kM,
                      kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident,
                      0LL, d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false, ws, d_out_f32.ptr, kM,
                      kH, kI, kE, kK, kBlockM, MoeActivation::SwiGlu, MoeExpertFilter::AllResident,
                      0LL, d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a8_grouped_gate_up_act(
                      act1_c, act1_s, w_desc, d_tma.ptr, false, ws, act2_c, act2_s, kH, kI, kBlockM,
                      MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL, stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a8_grouped_down(act2_c, act2_s, w_desc, d_tma.ptr, false, ws, slot_out,
                                             kM, kH, kI, kK, kBlockM, MoeExpertFilter::AllResident,
                                             0LL, stream.handle),
                  WARP_ERR_INVALID_ARG);
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        size_t num_nodes = 999U;
        ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
        EXPECT_EQ(num_nodes, 0U) << "Unprepared W4A8 capture must not record partial kernels";

        expect_all_sentinel_bytes(d_gscratch, "unprepared_w4a8_scratch");
        expect_all_sentinel_bytes(d_out_f32, "unprepared_w4a8_out_f32");
        expect_all_sentinel_bytes(d_out_bf16, "unprepared_w4a8_out_bf16");
    }
}

TEST(MoeInt4GpuTest, W4A16SingleGemmTightRoundingFloorAndSplitK) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x10203040U;

    // Test both ks == 1 (N=2816, K=704, K % 256 != 0) and ks > 1 (N=768, K=2816, split-K).
    struct Shape {
        int64_t hidden_out;
        int64_t inter_in;
        bool expect_split_k;
    };
    const std::array<Shape, 2U> shapes = {{{kTargetH, kTargetI, false}, {768LL, 2816LL, true}}};
    constexpr int32_t kE = 16;
    constexpr int32_t kK = 4;
    constexpr int64_t kM = 6LL;

    for (const Shape& sh : shapes) {
        auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::INT4_SYM_G32,
            .activation = MoeActivation::GeGlu,
            .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
            .num_layers = 1U,
            .num_experts = static_cast<uint32_t>(kE),
            .top_k = static_cast<uint32_t>(kK),
            .hidden_size = static_cast<uint32_t>(sh.hidden_out),
            .intermediate_size = static_cast<uint32_t>(sh.inter_in),
        });
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(kE) *
                                     static_cast<size_t>(layout.blob_stride_bytes));
        for (int32_t e = 0; e < kE; ++e) {
            fill_int4_expert_blob(
                h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes), layout, rng);
        }

        const RoutingFixture rt = make_routing(kM, kE, kK, false, rng);
        const std::vector<__nv_bfloat16> h_act = make_bf16_input(kM * kK, sh.inter_in, rng);

        const DevBuf<uint8_t> d_blobs(h_blobs);
        const DevBuf<__nv_bfloat16> d_act(h_act);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
        d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);

        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kK, 17LL,
                                      kBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);

        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(kM, sh.hidden_out, sh.inter_in, kE, kK, sm);
        ASSERT_GT(tile_lay.total_bytes, 0U);
        if (sh.expect_split_k) {
            ASSERT_GT(tile_lay.ks_down, 1);
        } else {
            ASSERT_EQ(tile_lay.ks_down, 1);
        }
        DevBuf<uint8_t> d_tile_scratch(tile_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kK * sh.hidden_out));
        d_tile_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);

        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);
        ASSERT_EQ(moe_int4_w4a16_tile_down(d_act.ptr, w_desc, ws, d_slot_out.ptr, kM, sh.hidden_out,
                                           sh.inter_in, kE, kK, sm, MoeExpertFilter::AllResident,
                                           d_tile_scratch.ptr, d_tile_scratch.bytes(),
                                           stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<__nv_bfloat16> got = d_slot_out.download();
        const double eps_k = std::ldexp(1.0, -16);
        std::vector<double> x_row(static_cast<size_t>(sh.inter_in));
        std::vector<double> y_ref;
        std::vector<double> abs_sum;

        for (int64_t p = 0LL; p < kM * kK; ++p) {
            const int32_t e = rt.indices[static_cast<size_t>(p)];
            const uint8_t* blob =
                h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes);
            for (int64_t c = 0LL; c < sh.inter_in; ++c) {
                x_row[static_cast<size_t>(c)] = static_cast<double>(
                    __bfloat162float(h_act[(static_cast<size_t>(p) * sh.inter_in) + c]));
            }
            ref_int4_matvec_f64(
                x_row.data(), blob + layout.planes.down_codes_offset,
                reinterpret_cast<const uint16_t*>(blob + layout.planes.down_scales_offset),
                sh.hidden_out, sh.inter_in, y_ref, &abs_sum);
            for (int64_t col = 0LL; col < sh.hidden_out; ++col) {
                const double g = static_cast<double>(
                    __bfloat162float(got[(static_cast<size_t>(p) * sh.hidden_out) + col]));
                ASSERT_TRUE(std::isfinite(g));
                const double r = y_ref[static_cast<size_t>(col)];
                const double bound = ulp_bf16(r) + (eps_k * abs_sum[static_cast<size_t>(col)]);
                EXPECT_LE(std::fabs(g - r), bound) << "N=" << sh.hidden_out << " K=" << sh.inter_in
                                                   << " pair=" << p << " col=" << col;
            }
        }
    }
}

TEST(MoeInt4GpuTest, W4A16FullLayerOracleAndIndirectPointers) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x20304050U;
    ASSERT_EQ(moe_int4_w4a16_tile_prepare(16LL), WARP_OK);

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    // 32 active experts in compact slots, mapped via scrambled d_expert_slot & indirect ptrs.
    constexpr int32_t kNumSlots = 32;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(kNumSlots) * layout.blob_stride_bytes);
    for (int32_t s = 0; s < kNumSlots; ++s) {
        fill_int4_expert_blob(h_blobs.data() + (static_cast<size_t>(s) * layout.blob_stride_bytes),
                              layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);

    std::vector<int32_t> h_slot(static_cast<size_t>(kTargetE), kMoeColdSlot);
    std::vector<const void*> h_ptrs(static_cast<size_t>(kTargetE), nullptr);
    for (int32_t s = 0; s < kNumSlots; ++s) {
        const int32_t e = (s * 4) + 1;
        h_slot[static_cast<size_t>(e)] = kNumSlots - 1 - s; // Reversed compact slot mapping
        h_ptrs[static_cast<size_t>(e)] =
            d_blobs.ptr +
            (static_cast<size_t>(h_slot[static_cast<size_t>(e)]) * layout.blob_stride_bytes);
    }
    const DevBuf<int32_t> d_slot(h_slot);
    const DevBuf<const void*> d_ptrs(h_ptrs);

    constexpr int64_t kM = 6LL;
    RoutingFixture rt;
    rt.indices.resize(static_cast<size_t>(kM * kTargetTopK));
    rt.weights.resize(static_cast<size_t>(kM * kTargetTopK));
    for (int64_t t = 0LL; t < kM; ++t) {
        for (int32_t k = 0; k < kTargetTopK; ++k) {
            const int32_t slot_pick = static_cast<int32_t>(((t * 3LL) + k) % kNumSlots);
            const size_t p = (static_cast<size_t>(t) * kTargetTopK) + k;
            rt.indices[p] = (slot_pick * 4) + 1;
            rt.weights[p] = 0.05F + (0.03F * static_cast<float>(k + 1));
        }
    }

    const std::vector<__nv_bfloat16> h_x = make_bf16_input(kM, kTargetH, rng);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    const MoeAlignScratchLayout align_lay =
        moe_align_scratch_layout(kM, kTargetE, kTargetTopK, kBlockM);
    DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
    d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slot.ptr, nullptr, kM, kTargetE,
                                  kTargetTopK, 17LL, kBlockM, d_align_scratch.ptr,
                                  d_align_scratch.bytes(), nullptr, &ws, stream.handle),
              WARP_OK);

    const MoeInt4W4A16ScratchLayout tile_lay =
        moe_int4_w4a16_tile_scratch_layout(kM, kTargetH, kTargetI, kTargetE, kTargetTopK, sm);
    DevBuf<uint8_t> d_tile_scratch(tile_lay.total_bytes);
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kTargetH));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kTargetH));

    std::vector<int64_t> all_rows(static_cast<size_t>(kM));
    std::iota(all_rows.begin(), all_rows.end(), 0LL);

    for (const MoeActivation act : {MoeActivation::GeGlu, MoeActivation::SwiGlu}) {
        const MoeFp64Ref ref = ref_moe_layer_f64_rows(h_x, rt.indices, rt.weights, h_blobs.data(),
                                                      &h_slot, layout, act, all_rows);
        for (const bool use_ptrs : {false, true}) {
            const MoeInt4ExpertWeights w_desc =
                use_ptrs ? make_moe_int4_expert_weights(layout, nullptr, d_slot.ptr, d_ptrs.ptr)
                         : make_moe_int4_expert_weights(layout, d_blobs.ptr, d_slot.ptr, nullptr);

            d_tile_scratch.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_f32(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_f32.ptr, kM, kTargetH,
                          kTargetI, kTargetE, kTargetTopK, act, sm, MoeExpertFilter::AllResident,
                          d_tile_scratch.ptr, d_tile_scratch.bytes(), stream.handle),
                      WARP_OK);

            d_tile_scratch.fill_sentinel(kSentinelByte, stream.handle);
            d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_bf16(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_bf16.ptr, kM, kTargetH,
                          kTargetI, kTargetE, kTargetTopK, act, sm, MoeExpertFilter::AllResident,
                          d_tile_scratch.ptr, d_tile_scratch.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<float> got_f32 = d_out_f32.download();
            const std::vector<__nv_bfloat16> got_bf16 = d_out_bf16.download();
            std::vector<double> got_f32_d(got_f32.size());
            std::vector<double> got_bf16_d(got_bf16.size());
            for (size_t i = 0U; i < got_f32.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got_f32[i]));
                got_f32_d[i] = static_cast<double>(got_f32[i]);
                got_bf16_d[i] = static_cast<double>(__bfloat162float(got_bf16[i]));
                EXPECT_EQ(__float2bfloat16_rn(got_f32[i]), got_bf16[i]);
            }
            EXPECT_GT(cosine_similarity(got_f32_d, ref.y_gpu), 0.9999)
                << "act=" << static_cast<int>(act) << " use_ptrs=" << use_ptrs;
            EXPECT_GT(cosine_similarity(got_bf16_d, ref.y_gpu), 0.9999);
        }
    }
}

TEST(MoeInt4GpuTest, W4A16BitExactNt1To8Invariance) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x33445566U;

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    // 24 experts reused densely across NT = 1..8 so multiple tokens share experts (M_e > 1).
    constexpr int32_t kActiveE = 24;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(kActiveE) * layout.blob_stride_bytes);
    for (int32_t e = 0; e < kActiveE; ++e) {
        fill_int4_expert_blob(h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes),
                              layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);

    constexpr int64_t kMaxNt = 8LL;
    const std::vector<__nv_bfloat16> h_x = make_bf16_input(kMaxNt, kTargetH, rng);
    const RoutingFixture rt = make_routing(kMaxNt, kActiveE, kTargetTopK, true, rng);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    // Baseline NT = 1 independently for each row 0..7.
    std::vector<float> nt1_f32(static_cast<size_t>(kMaxNt * kTargetH));
    std::vector<__nv_bfloat16> nt1_bf16(static_cast<size_t>(kMaxNt * kTargetH));
    {
        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(1LL, kActiveE, kTargetTopK, kBlockM);
        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(1LL, kTargetH, kTargetI, kActiveE, kTargetTopK, sm);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_tile(tile_lay.total_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(kTargetH));
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kTargetH));

        for (int64_t r = 0LL; r < kMaxNt; ++r) {
            d_align.fill_sentinel(kSentinelByte, stream.handle);
            d_tile.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
            d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);

            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr + (r * kTargetTopK),
                                          d_w.ptr + (r * kTargetTopK), nullptr, nullptr, 1LL,
                                          kActiveE, kTargetTopK, 17LL, kBlockM, d_align.ptr,
                                          d_align.bytes(), nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_f32(
                          d_x.ptr + (r * kTargetH), d_idx.ptr + (r * kTargetTopK),
                          d_w.ptr + (r * kTargetTopK), w_desc, ws, d_out_f32.ptr, 1LL, kTargetH,
                          kTargetI, kActiveE, kTargetTopK, MoeActivation::GeGlu, sm,
                          MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_bf16(
                          d_x.ptr + (r * kTargetH), d_idx.ptr + (r * kTargetTopK),
                          d_w.ptr + (r * kTargetTopK), w_desc, ws, d_out_bf16.ptr, 1LL, kTargetH,
                          kTargetI, kActiveE, kTargetTopK, MoeActivation::GeGlu, sm,
                          MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<float> row_f32 = d_out_f32.download();
            const std::vector<__nv_bfloat16> row_bf16 = d_out_bf16.download();
            std::copy(row_f32.begin(), row_f32.end(),
                      nt1_f32.begin() + static_cast<ptrdiff_t>(r * kTargetH));
            std::copy(row_bf16.begin(), row_bf16.end(),
                      nt1_bf16.begin() + static_cast<ptrdiff_t>(r * kTargetH));
        }
    }

    // Verify every NT in {2, 3, 4, 5, 6, 7, 8} matches NT = 1 bit-for-bit on every row.
    for (const int64_t nt : {2LL, 3LL, 4LL, 5LL, 6LL, 7LL, 8LL}) {
        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(nt, kActiveE, kTargetTopK, kBlockM);
        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(nt, kTargetH, kTargetI, kActiveE, kTargetTopK, sm);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_tile(tile_lay.total_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(nt * kTargetH));
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(nt * kTargetH));
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_tile.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);

        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, nt, kActiveE,
                                      kTargetTopK, 17LL, kBlockM, d_align.ptr, d_align.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_int4_w4a16_tile_layer_f32(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_f32.ptr, nt, kTargetH,
                      kTargetI, kActiveE, kTargetTopK, MoeActivation::GeGlu, sm,
                      MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_int4_w4a16_tile_layer_bf16(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out_bf16.ptr, nt, kTargetH,
                      kTargetI, kActiveE, kTargetTopK, MoeActivation::GeGlu, sm,
                      MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<float> got_f32 = d_out_f32.download();
        const std::vector<__nv_bfloat16> got_bf16 = d_out_bf16.download();
        EXPECT_EQ(std::memcmp(got_f32.data(), nt1_f32.data(), got_f32.size() * sizeof(float)), 0)
            << "NT=" << nt << " FP32 not bit-identical to NT=1";
        EXPECT_EQ(
            std::memcmp(got_bf16.data(), nt1_bf16.data(), got_bf16.size() * sizeof(__nv_bfloat16)),
            0)
            << "NT=" << nt << " BF16 not bit-identical to NT=1";
    }
}

TEST(MoeInt4GpuTest, W4A8GroupedParityVsDenseAndFp64) {
    ScopedStream stream;
    uint32_t rng = 0x44556677U;
    ASSERT_EQ(moe_int4_w4a8_grouped_prepare(), WARP_OK);

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    constexpr int32_t kNumE = 32;
    constexpr int64_t kM = 48LL;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(kNumE) * layout.blob_stride_bytes);
    for (int32_t e = 0; e < kNumE; ++e) {
        fill_int4_expert_blob(h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes),
                              layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);

    DevBuf<MoeInt4SlotTmaDescs> d_tma_slots(static_cast<size_t>(kNumE));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kNumE, kTargetH, kTargetI, d_tma_slots.ptr,
                                              stream.handle),
              WARP_OK);

    std::vector<const void*> h_ptrs(static_cast<size_t>(kNumE));
    for (int32_t e = 0; e < kNumE; ++e) {
        h_ptrs[static_cast<size_t>(e)] =
            d_blobs.ptr + (static_cast<size_t>(e) * layout.blob_stride_bytes);
    }
    DevBuf<MoeInt4SlotTmaDescs> d_tma_ptrs(static_cast<size_t>(kNumE));
    ASSERT_EQ(moe_int4_encode_tma_table_ptrs(h_ptrs.data(), kNumE, w_desc, kTargetH, kTargetI,
                                             d_tma_ptrs.ptr, stream.handle),
              WARP_OK);

    const std::vector<__nv_bfloat16> h_x = make_bf16_input(kM, kTargetH, rng);
    const RoutingFixture rt = make_routing(kM, kNumE, kTargetTopK, true, rng);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    const MoeAlignScratchLayout align_lay =
        moe_align_scratch_layout(kM, kNumE, kTargetTopK, kBlockM);
    DevBuf<uint8_t> d_align(align_lay.total_bytes);
    d_align.fill_sentinel(kSentinelByte, stream.handle);
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kNumE, kTargetTopK,
                                  17LL, kBlockM, d_align.ptr, d_align.bytes(), nullptr, &ws,
                                  stream.handle),
              WARP_OK);

    const std::vector<double> ref_dense = run_summed_dense_w4a8_reference(
        h_x, rt.indices, rt.weights, d_blobs.ptr, layout, kM, kNumE, kTargetTopK, stream.handle);
    const std::vector<int64_t> sample_rows = {0LL, 1LL, 7LL, 15LL, 31LL, 47LL};
    const MoeFp64Ref ref_geglu_fp64 =
        ref_moe_layer_f64_rows(h_x, rt.indices, rt.weights, h_blobs.data(), nullptr, layout,
                               MoeActivation::GeGlu, sample_rows);
    const MoeFp64Ref ref_swiglu_fp64 =
        ref_moe_layer_f64_rows(h_x, rt.indices, rt.weights, h_blobs.data(), nullptr, layout,
                               MoeActivation::SwiGlu, sample_rows);

    const MoeInt4W4A8ScratchLayout g_lay =
        moe_int4_w4a8_grouped_scratch_layout(kM, kTargetH, kTargetI, kNumE, kTargetTopK, kBlockM);
    ASSERT_GT(g_lay.total_bytes, 0U);
    DevBuf<uint8_t> d_scratch(g_lay.total_bytes);
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kTargetH));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kTargetH));

    for (const bool by_expert : {false, true}) {
        const MoeInt4SlotTmaDescs* tma_tbl = by_expert ? d_tma_ptrs.ptr : d_tma_slots.ptr;
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_int4_w4a8_grouped_layer_f32(
                      d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, tma_tbl, by_expert, ws, d_out_f32.ptr,
                      kM, kTargetH, kTargetI, kNumE, kTargetTopK, kBlockM, MoeActivation::GeGlu,
                      MoeExpertFilter::AllResident, 0LL, d_scratch.ptr, d_scratch.bytes(),
                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<float> got_f32 = d_out_f32.download();
        std::vector<double> got_all(got_f32.size());
        for (size_t i = 0U; i < got_f32.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got_f32[i]));
            got_all[i] = static_cast<double>(got_f32[i]);
        }
        const double cos_dense = cosine_similarity(got_all, ref_dense);
        EXPECT_GT(cos_dense, 0.9995) << "by_expert=" << by_expert;

        std::vector<double> got_sample;
        got_sample.reserve(sample_rows.size() * static_cast<size_t>(kTargetH));
        for (const int64_t r : sample_rows) {
            for (int64_t c = 0LL; c < kTargetH; ++c) {
                got_sample.push_back(got_all[(static_cast<size_t>(r) * kTargetH) + c]);
            }
        }
        EXPECT_GT(cosine_similarity(got_sample, ref_geglu_fp64.y_gpu), 0.995)
            << "GeGLU FP64 parity by_expert=" << by_expert;
    }

    // Verify SwiGLU path and BF16 finalize output against FP64 oracle.
    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(moe_int4_w4a8_grouped_layer_bf16(d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma_slots.ptr,
                                               false, ws, d_out_bf16.ptr, kM, kTargetH, kTargetI,
                                               kNumE, kTargetTopK, kBlockM, MoeActivation::SwiGlu,
                                               MoeExpertFilter::AllResident, 0LL, d_scratch.ptr,
                                               d_scratch.bytes(), stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const std::vector<__nv_bfloat16> got_swi = d_out_bf16.download();
    std::vector<double> got_swi_sample;
    got_swi_sample.reserve(sample_rows.size() * static_cast<size_t>(kTargetH));
    for (const int64_t r : sample_rows) {
        for (int64_t c = 0LL; c < kTargetH; ++c) {
            got_swi_sample.push_back(static_cast<double>(
                __bfloat162float(got_swi[(static_cast<size_t>(r) * kTargetH) + c])));
        }
    }
    EXPECT_GT(cosine_similarity(got_swi_sample, ref_swiglu_fp64.y_gpu), 0.995)
        << "SwiGLU FP64 parity";
}

TEST(MoeInt4GpuTest, AdversarialRoutingMatrixAndHybridMeSplit) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x55667788U;
    ASSERT_EQ(moe_int4_w4a16_tile_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_int4_w4a8_grouped_prepare(), WARP_OK);

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    std::vector<uint8_t> h_blobs(static_cast<size_t>(kTargetE) * layout.blob_stride_bytes);
    for (int32_t e = 0; e < kTargetE; ++e) {
        fill_int4_expert_blob(h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes),
                              layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);

    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kTargetE));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kTargetE, kTargetH, kTargetI, d_tma.ptr,
                                              stream.handle),
              WARP_OK);

    // Case 1: Single-expert saturation (M = 150, top_k = 1 -> 3 blocks: 64, 64, 22; 127 empty).
    {
        constexpr int64_t kSatM = 150LL;
        constexpr int32_t kSatK = 1;
        std::vector<int32_t> h_idx(static_cast<size_t>(kSatM), 42);
        std::vector<float> h_w(static_cast<size_t>(kSatM), 0.75F);
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(kSatM, kTargetH, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(h_idx);
        const DevBuf<float> d_w(h_w);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kSatM, kTargetE, kSatK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kSatM, kTargetE, kSatK,
                                      17LL, kBlockM, d_align.ptr, d_align.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);

        auto sat_lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::INT4_SYM_G32,
            .activation = MoeActivation::GeGlu,
            .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
            .num_layers = 1U,
            .num_experts = static_cast<uint32_t>(kTargetE),
            .top_k = 1U,
            .hidden_size = static_cast<uint32_t>(kTargetH),
            .intermediate_size = static_cast<uint32_t>(kTargetI),
        });
        ASSERT_TRUE(sat_lay_res.ok());
        const std::vector<int64_t> check_rows = {0LL, 63LL, 64LL, 127LL, 128LL, 149LL};
        const MoeFp64Ref ref =
            ref_moe_layer_f64_rows(h_x, h_idx, h_w, h_blobs.data(), nullptr, *sat_lay_res.value,
                                   MoeActivation::GeGlu, check_rows);

        // Verify moe_tile W4A16 on M_e = 150 (10 chunks of 16).
        const MoeInt4W4A16ScratchLayout t_lay =
            moe_int4_w4a16_tile_scratch_layout(kSatM, kTargetH, kTargetI, kTargetE, kSatK, sm);
        DevBuf<uint8_t> d_tscratch(t_lay.total_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(kSatM * kTargetH));
        d_tscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws,
                                                d_out_f32.ptr, kSatM, kTargetH, kTargetI, kTargetE,
                                                kSatK, MoeActivation::GeGlu, sm,
                                                MoeExpertFilter::AllResident, d_tscratch.ptr,
                                                d_tscratch.bytes(), stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<float> got_tile = d_out_f32.download();
        std::vector<double> tile_sample;
        for (const int64_t r : check_rows) {
            for (int64_t c = 0LL; c < kTargetH; ++c) {
                tile_sample.push_back(
                    static_cast<double>(got_tile[(static_cast<size_t>(r) * kTargetH) + c]));
            }
        }
        EXPECT_GT(cosine_similarity(tile_sample, ref.y_gpu), 0.9999);

        // Verify grouped W4A8 on M_e = 150.
        {
            const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
                kSatM, kTargetH, kTargetI, kTargetE, kSatK, kBlockM);
            DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
            d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(moe_int4_w4a8_grouped_layer_f32(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false, ws, d_out_f32.ptr,
                          kSatM, kTargetH, kTargetI, kTargetE, kSatK, kBlockM, MoeActivation::GeGlu,
                          MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr, d_gscratch.bytes(),
                          stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const std::vector<float> got_g = d_out_f32.download();
            std::vector<double> g_sample;
            for (const int64_t r : check_rows) {
                for (int64_t c = 0LL; c < kTargetH; ++c) {
                    g_sample.push_back(
                        static_cast<double>(got_g[(static_cast<size_t>(r) * kTargetH) + c]));
                }
            }
            EXPECT_GT(cosine_similarity(g_sample, ref.y_gpu), 0.995);
        }
    }

    // Case 2: Sweep M in {1, 4, 8, 16, 32, 64, 128, 256, 512} with Zipf routing, testing
    // hybrid SmallOnly (moe_tile) + LargeOnly (grouped W4A8) -> single moe_weighted_finalize_f32!
    constexpr std::array<int64_t, 9U> kMSweep = {1LL,  4LL,   8LL,   16LL, 32LL,
                                                 64LL, 128LL, 256LL, 512LL};
    constexpr int64_t kSwitch = kMoeDefaultMSwitchInt4;

    for (const int64_t m : kMSweep) {
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, kTargetH, rng);
        const RoutingFixture rt = make_routing(m, kTargetE, kTargetTopK, true, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(m, kTargetE, kTargetTopK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kTargetE,
                                      kTargetTopK, kSwitch, kBlockM, d_align.ptr, d_align.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);

        const MoeInt4W4A16ScratchLayout t_lay =
            moe_int4_w4a16_tile_scratch_layout(m, kTargetH, kTargetI, kTargetE, kTargetTopK, sm);
        const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
            m, kTargetH, kTargetI, kTargetE, kTargetTopK, kBlockM);
        DevBuf<uint8_t> d_tscratch(t_lay.total_bytes);
        DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_shared_slots(static_cast<size_t>(m * kTargetTopK * kTargetH));
        DevBuf<float> d_out_f32(static_cast<size_t>(m * kTargetH));
        d_tscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_shared_slots.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

        // Small experts via moe_tile -> d_shared_slots; large experts via grouped W4A8 -> same buf!
        auto* tile_act = reinterpret_cast<__nv_bfloat16*>(d_tscratch.ptr + t_lay.act_bf16_offset);
        ASSERT_EQ(moe_int4_w4a16_tile_gate_up_act(
                      d_x.ptr, w_desc, ws, tile_act, m, kTargetH, kTargetI, kTargetE, kTargetTopK,
                      MoeActivation::GeGlu, sm, MoeExpertFilter::SmallOnly, d_tscratch.ptr,
                      d_tscratch.bytes(), stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_int4_w4a16_tile_down(tile_act, w_desc, ws, d_shared_slots.ptr, m, kTargetH,
                                           kTargetI, kTargetE, kTargetTopK, sm,
                                           MoeExpertFilter::SmallOnly, d_tscratch.ptr,
                                           d_tscratch.bytes(), stream.handle),
                  WARP_OK);

        auto* act1_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act1_codes_offset);
        auto* act1_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act1_scales_offset);
        auto* act2_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act2_codes_offset);
        auto* act2_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act2_scales_offset);
        ASSERT_EQ(moe_permute_act_q8_g32_bf16(d_x.ptr, ws, act1_c, act1_s, m, kTargetH, kTargetTopK,
                                              kBlockM, MoeExpertFilter::LargeOnly, kSwitch,
                                              stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_int4_w4a8_grouped_gate_up_act(
                      act1_c, act1_s, w_desc, d_tma.ptr, false, ws, act2_c, act2_s, kTargetH,
                      kTargetI, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::LargeOnly, kSwitch,
                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_int4_w4a8_grouped_down(act2_c, act2_s, w_desc, d_tma.ptr, false, ws,
                                             d_shared_slots.ptr, m, kTargetH, kTargetI, kTargetTopK,
                                             kBlockM, MoeExpertFilter::LargeOnly, kSwitch,
                                             stream.handle),
                  WARP_OK);

        ASSERT_EQ(moe_weighted_finalize_f32(d_shared_slots.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                            nullptr, d_out_f32.ptr, m, kTargetH, kTargetE,
                                            kTargetTopK, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        std::vector<int64_t> check_rows;
        check_rows.push_back(0LL);
        if (m > 1LL) {
            check_rows.push_back(m / 2LL);
            check_rows.push_back(m - 1LL);
        }
        const MoeFp64Ref ref =
            ref_moe_layer_f64_rows(h_x, rt.indices, rt.weights, h_blobs.data(), nullptr, layout,
                                   MoeActivation::GeGlu, check_rows);
        const std::vector<float> got = d_out_f32.download();
        std::vector<double> got_sample;
        for (const int64_t r : check_rows) {
            for (int64_t c = 0LL; c < kTargetH; ++c) {
                const float v = got[(static_cast<size_t>(r) * kTargetH) + c];
                ASSERT_TRUE(std::isfinite(v)) << "M=" << m << " row=" << r << " col=" << c;
                got_sample.push_back(static_cast<double>(v));
            }
        }
        EXPECT_GT(cosine_similarity(got_sample, ref.y_gpu), 0.995) << "hybrid M=" << m;
    }
}

TEST(MoeInt4GpuTest, VirtualArenaZeroPageStraddleAndZeroHotTokenHybridMerge) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    vmm_test::ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    // 16 compact hot slots -> 26 mapped 2 MiB pages + 1 trailing PROT_READ Zero-Page guard.
    // Slot 15 down.codes straddles a 2 MiB cuMemMap boundary at [2 MiB - 32, 2 MiB + 32).
    constexpr int32_t kHotSlots = 16;
    const size_t hot_bytes = static_cast<size_t>(kHotSlots) * layout.blob_stride_bytes;
    const size_t mapped_pages = (hot_bytes + kVmmPageBytes - 1U) / kVmmPageBytes;

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = mapped_pages + 2ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    vmm_test::ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    auto arena_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = mapped_pages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    VirtualArena arena = std::move(*arena_out.value);
    for (size_t p = 0U; p < mapped_pages; ++p) {
        ASSERT_EQ(arena.map_page(p), WARP_OK);
    }

    uint32_t rng = 0x66778899U;
    // Generate full 128-expert host bank (so CPU cold experts also have real weights).
    std::vector<uint8_t> h_all_blobs(static_cast<size_t>(kTargetE) * layout.blob_stride_bytes);
    for (int32_t e = 0; e < kTargetE; ++e) {
        fill_int4_expert_blob(
            h_all_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes), layout, rng);
    }

    // Map experts 16..31 into VA_MoE hot slots 0..15; experts 0..15 & 32..127 are cold (-1).
    std::vector<int32_t> h_slot(static_cast<size_t>(kTargetE), kMoeColdSlot);
    for (int32_t s = 0; s < kHotSlots; ++s) {
        const int32_t e = 16 + s;
        h_slot[static_cast<size_t>(e)] = s;
        ASSERT_EQ(cudaMemcpyAsync(vmm_test::device_ptr_cast<uint8_t>(arena.base_va()) +
                                      (static_cast<size_t>(s) * layout.blob_stride_bytes),
                                  h_all_blobs.data() +
                                      (static_cast<size_t>(e) * layout.blob_stride_bytes),
                                  layout.blob_stride_bytes, cudaMemcpyHostToDevice, stream.get()),
                  cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    // Build 4 tokens:
    //   tok 0: 0/8 hot (experts 0..7, all cold -> GPU partial MUST be bit-exact 0.0f!)
    //   tok 1: 4/8 hot (4 cold + 4 hot including slot 15 straddling 2 MiB boundary)
    //   tok 2: 8/8 hot (experts 24..31, all hot including slot 15)
    //   tok 3: 1/8 hot (7 cold + expert 31 at slot 15)
    constexpr int64_t kM = 4LL;
    const std::vector<int32_t> h_idx = {
        0,  1,  2,  3,  4,  5,  6,  7,  // tok 0: 0/8 hot
        0,  16, 1,  20, 2,  28, 3,  31, // tok 1: 4/8 hot
        24, 25, 26, 27, 28, 29, 30, 31, // tok 2: 8/8 hot
        8,  9,  10, 11, 12, 13, 14, 31, // tok 3: 1/8 hot
    };
    std::vector<float> h_w(static_cast<size_t>(kM * kTargetTopK), 0.125F);
    const std::vector<__nv_bfloat16> h_x = make_bf16_input(kM, kTargetH, rng);

    // Clean-room FP64 reference over logical expert bank (note: for hot experts e, slot_blobs[s]
    // == h_all_blobs[e], so passing nullptr slot to index h_all_blobs[e] while splitting hot/cold
    // manually gives exact y_gpu, y_cpu, y_total).
    MoeFp64Ref ref;
    ref.y_gpu.assign(static_cast<size_t>(kM * kTargetH), 0.0);
    ref.y_cpu.assign(static_cast<size_t>(kM * kTargetH), 0.0);
    ref.y_total.assign(static_cast<size_t>(kM * kTargetH), 0.0);
    {
        std::vector<double> x_row(static_cast<size_t>(kTargetH));
        std::vector<double> gate_out;
        std::vector<double> up_out;
        std::vector<double> act_out(static_cast<size_t>(kTargetI));
        std::vector<double> down_out;
        for (int64_t t = 0LL; t < kM; ++t) {
            for (int64_t c = 0LL; c < kTargetH; ++c) {
                x_row[static_cast<size_t>(c)] = static_cast<double>(
                    __bfloat162float(h_x[(static_cast<size_t>(t) * kTargetH) + c]));
            }
            for (int32_t k = 0; k < kTargetTopK; ++k) {
                const size_t p = (static_cast<size_t>(t) * kTargetTopK) + k;
                const int32_t e = h_idx[p];
                const double w = static_cast<double>(h_w[p]);
                const uint8_t* blob =
                    h_all_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes);
                ref_int4_matvec_f64(
                    x_row.data(), blob + layout.planes.gate_codes_offset,
                    reinterpret_cast<const uint16_t*>(blob + layout.planes.gate_scales_offset),
                    kTargetI, kTargetH, gate_out);
                ref_int4_matvec_f64(
                    x_row.data(), blob + layout.planes.up_codes_offset,
                    reinterpret_cast<const uint16_t*>(blob + layout.planes.up_scales_offset),
                    kTargetI, kTargetH, up_out);
                for (int64_t c = 0LL; c < kTargetI; ++c) {
                    act_out[static_cast<size_t>(c)] =
                        gelu_pytorch_tanh_f64(gate_out[static_cast<size_t>(c)]) *
                        up_out[static_cast<size_t>(c)];
                }
                ref_int4_matvec_f64(
                    act_out.data(), blob + layout.planes.down_codes_offset,
                    reinterpret_cast<const uint16_t*>(blob + layout.planes.down_scales_offset),
                    kTargetH, kTargetI, down_out);
                const bool hot = h_slot[static_cast<size_t>(e)] >= 0;
                for (int64_t c = 0LL; c < kTargetH; ++c) {
                    const double contrib = w * down_out[static_cast<size_t>(c)];
                    const size_t idx = (static_cast<size_t>(t) * kTargetH) + c;
                    ref.y_total[idx] += contrib;
                    if (hot) {
                        ref.y_gpu[idx] += contrib;
                    } else {
                        ref.y_cpu[idx] += contrib;
                    }
                }
            }
        }
    }

    std::vector<float> h_y_cpu_f32(ref.y_cpu.size());
    for (size_t i = 0U; i < ref.y_cpu.size(); ++i) {
        h_y_cpu_f32[i] = static_cast<float>(ref.y_cpu[i]);
    }

    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(h_idx);
    const DevBuf<float> d_w(h_w);
    const DevBuf<int32_t> d_slot(h_slot);
    const DevBuf<float> d_y_cpu_f32(h_y_cpu_f32);

    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(
        layout, vmm_test::device_ptr_cast<const void>(arena.base_va()), d_slot.ptr, nullptr);

    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kHotSlots));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kHotSlots, kTargetH, kTargetI, d_tma.ptr,
                                              stream.get()),
              WARP_OK);

    const MoeAlignScratchLayout align_lay =
        moe_align_scratch_layout(kM, kTargetE, kTargetTopK, kBlockM);
    DevBuf<uint8_t> d_align(align_lay.total_bytes);
    d_align.fill_sentinel(kSentinelByte, stream.get());
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slot.ptr, nullptr, kM, kTargetE,
                                  kTargetTopK, 17LL, kBlockM, d_align.ptr, d_align.bytes(), nullptr,
                                  &ws, stream.get()),
              WARP_OK);

    const int sm = device_sm_count();
    const MoeInt4W4A16ScratchLayout t_lay =
        moe_int4_w4a16_tile_scratch_layout(kM, kTargetH, kTargetI, kTargetE, kTargetTopK, sm);
    const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
        kM, kTargetH, kTargetI, kTargetE, kTargetTopK, kBlockM);
    DevBuf<uint8_t> d_tscratch(t_lay.total_bytes);
    DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
    DevBuf<float> d_y_gpu_f32(static_cast<size_t>(kM * kTargetH));
    DevBuf<__nv_bfloat16> d_y_merged_bf16(static_cast<size_t>(kM * kTargetH));

    auto verify_gpu_and_merge = [&](const char* label, double min_cos) {
        ASSERT_EQ(moe_merge_gpu_cpu_f32_to_bf16(d_y_gpu_f32.ptr, d_y_cpu_f32.ptr,
                                                d_y_merged_bf16.ptr, kM, kTargetH, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const std::vector<float> got_gpu = d_y_gpu_f32.download();
        const std::vector<__nv_bfloat16> got_merged = d_y_merged_bf16.download();

        // Token 0 (0/8 hot): GPU partial MUST be bit-exact 0.0f (zero sentinel bytes!).
        for (int64_t c = 0LL; c < kTargetH; ++c) {
            uint32_t bits = 0U;
            std::memcpy(&bits, &got_gpu[static_cast<size_t>(c)], sizeof(uint32_t));
            EXPECT_EQ(bits, 0U) << label << " tok0 col=" << c << " must be exact +0.0f";
        }

        std::vector<double> got_gpu_d(got_gpu.size());
        std::vector<double> got_tot_d(got_merged.size());
        for (size_t i = 0U; i < got_gpu.size(); ++i) {
            got_gpu_d[i] = static_cast<double>(got_gpu[i]);
            got_tot_d[i] = static_cast<double>(__bfloat162float(got_merged[i]));
        }
        EXPECT_GT(cosine_similarity(got_gpu_d, ref.y_gpu), min_cos) << label << " y_gpu";
        EXPECT_GT(cosine_similarity(got_tot_d, ref.y_total), min_cos) << label << " y_total";
    };

    // 1. W4A16 moe_tile over VirtualArena + Zero-Page.
    d_tscratch.fill_sentinel(kSentinelByte, stream.get());
    d_y_gpu_f32.fill_sentinel(kSentinelByte, stream.get());
    d_y_merged_bf16.fill_sentinel(kSentinelByte, stream.get());
    ASSERT_EQ(moe_int4_w4a16_tile_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_y_gpu_f32.ptr, kM, kTargetH, kTargetI,
                  kTargetE, kTargetTopK, MoeActivation::GeGlu, sm, MoeExpertFilter::AllResident,
                  d_tscratch.ptr, d_tscratch.bytes(), stream.get()),
              WARP_OK);
    verify_gpu_and_merge("W4A16_VMM", 0.9999);

    // 2. W4A8 grouped 2D TMA SWIZZLE_64B crossing 2 MiB boundaries inside VirtualArena.
    ASSERT_EQ(moe_int4_w4a8_grouped_prepare(), WARP_OK);
    d_gscratch.fill_sentinel(kSentinelByte, stream.get());
    d_y_gpu_f32.fill_sentinel(kSentinelByte, stream.get());
    d_y_merged_bf16.fill_sentinel(kSentinelByte, stream.get());
    ASSERT_EQ(moe_int4_w4a8_grouped_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false,
                                              ws, d_y_gpu_f32.ptr, kM, kTargetH, kTargetI, kTargetE,
                                              kTargetTopK, kBlockM, MoeActivation::GeGlu,
                                              MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr,
                                              d_gscratch.bytes(), stream.get()),
              WARP_OK);
    verify_gpu_and_merge("W4A8_VMM", 0.995);
}

TEST(MoeInt4GpuTest, CudaGraphCaptureAndReplayFullResident) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x778899AAU;

    ASSERT_EQ(moe_int4_w4a16_tile_prepare(16LL), WARP_OK);
    ASSERT_EQ(moe_int4_w4a8_grouped_prepare(), WARP_OK);

    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kTargetE),
        .top_k = static_cast<uint32_t>(kTargetTopK),
        .hidden_size = static_cast<uint32_t>(kTargetH),
        .intermediate_size = static_cast<uint32_t>(kTargetI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    constexpr int32_t kNumE = 32;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(kNumE) * layout.blob_stride_bytes);
    for (int32_t e = 0; e < kNumE; ++e) {
        fill_int4_expert_blob(h_blobs.data() + (static_cast<size_t>(e) * layout.blob_stride_bytes),
                              layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(layout, d_blobs.ptr);
    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kNumE));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kNumE, kTargetH, kTargetI, d_tma.ptr,
                                              stream.handle),
              WARP_OK);

    // 1. Decode FULL_RESIDENT graph: align -> moe_tile W4A16 -> finalize (NT = 8).
    {
        constexpr int64_t kNt = 8LL;
        const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(kNt, kTargetH, rng);
        const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(kNt, kTargetH, rng);
        const RoutingFixture rt_cap = make_routing(kNt, kNumE, kTargetTopK, false, rng);
        const RoutingFixture rt_rep = make_routing(kNt, kNumE, kTargetTopK, true, rng);

        DevBuf<__nv_bfloat16> d_x(h_x_cap);
        DevBuf<int32_t> d_idx(rt_cap.indices);
        DevBuf<float> d_w(rt_cap.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kNt, kNumE, kTargetTopK, kBlockM);
        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(kNt, kTargetH, kTargetI, kNumE, kTargetTopK, sm);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_tile(tile_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kNt * kTargetH));

        auto run_decode_chain = [&]() {
            const PdlScope pdl;
            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kNt, kNumE,
                                          kTargetTopK, 17LL, kBlockM, d_align.ptr, d_align.bytes(),
                                          nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_bf16(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out.ptr, kNt, kTargetH,
                          kTargetI, kNumE, kTargetTopK, MoeActivation::GeGlu, sm,
                          MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ScopedGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        run_decode_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        d_x.upload(h_x_rep);
        d_idx.upload(rt_rep.indices);
        d_w.upload(rt_rep.weights);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_tile.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> graph_out = d_out.download();

        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_tile.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        run_decode_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> eager_out = d_out.download();

        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(),
                              graph_out.size() * sizeof(__nv_bfloat16)),
                  0);
    }

    // 2. Prefill FULL_RESIDENT graph: align -> grouped W4A8 -> finalize (M = 64).
    {
        constexpr int64_t kM = 64LL;
        const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(kM, kTargetH, rng);
        const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(kM, kTargetH, rng);
        const RoutingFixture rt_cap = make_routing(kM, kNumE, kTargetTopK, false, rng);
        const RoutingFixture rt_rep = make_routing(kM, kNumE, kTargetTopK, true, rng);

        DevBuf<__nv_bfloat16> d_x(h_x_cap);
        DevBuf<int32_t> d_idx(rt_cap.indices);
        DevBuf<float> d_w(rt_cap.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kM, kNumE, kTargetTopK, kBlockM);
        const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
            kM, kTargetH, kTargetI, kNumE, kTargetTopK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kTargetH));

        auto run_prefill_chain = [&]() {
            const PdlScope pdl;
            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kNumE,
                                          kTargetTopK, 17LL, kBlockM, d_align.ptr, d_align.bytes(),
                                          nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a8_grouped_layer_bf16(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false, ws, d_out.ptr, kM,
                          kTargetH, kTargetI, kNumE, kTargetTopK, kBlockM, MoeActivation::GeGlu,
                          MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr, d_gscratch.bytes(),
                          stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ScopedGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        run_prefill_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        d_x.upload(h_x_rep);
        d_idx.upload(rt_rep.indices);
        d_w.upload(rt_rep.weights);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> graph_out = d_out.download();

        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        run_prefill_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> eager_out = d_out.download();

        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(),
                              graph_out.size() * sizeof(__nv_bfloat16)),
                  0)
            << "W4A8 graph replay mismatch";
    }

    // 3. > 48 KiB SMEM W4A16 m = 16 CUDA Graph capture & bit-exact replay after prepare().
    {
        constexpr int64_t kM16 = 16LL;
        const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(kM16, kTargetH, rng);
        const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(kM16, kTargetH, rng);
        const RoutingFixture rt_cap = make_routing(kM16, kNumE, kTargetTopK, false, rng);
        const RoutingFixture rt_rep = make_routing(kM16, kNumE, kTargetTopK, true, rng);

        DevBuf<__nv_bfloat16> d_x(h_x_cap);
        DevBuf<int32_t> d_idx(rt_cap.indices);
        DevBuf<float> d_w(rt_cap.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kM16, kNumE, kTargetTopK, kBlockM);
        const MoeInt4W4A16ScratchLayout tile_lay =
            moe_int4_w4a16_tile_scratch_layout(kM16, kTargetH, kTargetI, kNumE, kTargetTopK, sm);
        ASSERT_EQ(tile_lay.m_cols, kMoeTileMediumMCols);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_tile(tile_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM16 * kTargetH));

        auto run_m16_chain = [&]() {
            const PdlScope pdl;
            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM16, kNumE,
                                          kTargetTopK, 17LL, kBlockM, d_align.ptr, d_align.bytes(),
                                          nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a16_tile_layer_bf16(
                          d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out.ptr, kM16, kTargetH,
                          kTargetI, kNumE, kTargetTopK, MoeActivation::GeGlu, sm,
                          MoeExpertFilter::AllResident, d_tile.ptr, d_tile.bytes(), stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ScopedGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        run_m16_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        d_x.upload(h_x_rep);
        d_idx.upload(rt_rep.indices);
        d_w.upload(rt_rep.weights);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_tile.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> graph_out = d_out.download();

        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_tile.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        run_m16_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> eager_out = d_out.download();

        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(),
                              graph_out.size() * sizeof(__nv_bfloat16)),
                  0)
            << "W4A16 m=16 (>48 KiB SMEM) graph replay mismatch";
    }

    // 4. > 48 KiB SMEM W4A8 max_tiles <= sm_count (ST4) CUDA Graph capture & replay.
    {
        constexpr int32_t kSmallE = 4;
        constexpr int32_t kSmallK = 1;
        constexpr int64_t kSmallM = 4LL;
        constexpr int64_t kSmallH = 256LL; // kKAligned128 = true in Pass 1
        constexpr int64_t kSmallI = 192LL; // kKAligned128 = false in Pass 2
        auto small_lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::INT4_SYM_G32,
            .activation = MoeActivation::GeGlu,
            .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
            .num_layers = 1U,
            .num_experts = static_cast<uint32_t>(kSmallE),
            .top_k = static_cast<uint32_t>(kSmallK),
            .hidden_size = static_cast<uint32_t>(kSmallH),
            .intermediate_size = static_cast<uint32_t>(kSmallI),
        });
        ASSERT_TRUE(small_lay_res.ok()) << small_lay_res.error;
        const MoeExpertBlobLayout& small_lay = *small_lay_res.value;

        std::vector<uint8_t> h_small_blobs(static_cast<size_t>(kSmallE) *
                                           small_lay.blob_stride_bytes);
        for (int32_t e = 0; e < kSmallE; ++e) {
            fill_int4_expert_blob(h_small_blobs.data() +
                                      (static_cast<size_t>(e) * small_lay.blob_stride_bytes),
                                  small_lay, rng);
        }
        const DevBuf<uint8_t> d_small_blobs(h_small_blobs);
        const MoeInt4ExpertWeights small_w =
            make_moe_int4_expert_weights(small_lay, d_small_blobs.ptr);
        DevBuf<MoeInt4SlotTmaDescs> d_small_tma(static_cast<size_t>(kSmallE));
        ASSERT_EQ(moe_int4_encode_tma_table_slots(small_w, kSmallE, kSmallH, kSmallI,
                                                  d_small_tma.ptr, stream.handle),
                  WARP_OK);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kSmallM, kSmallE, kSmallK, kBlockM);
        ASSERT_LE((kSmallI / 64LL) * align_lay.max_m_blocks, static_cast<int64_t>(sm));
        ASSERT_LE(((kSmallH + 127LL) / 128LL) * align_lay.max_m_blocks, static_cast<int64_t>(sm));

        const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(kSmallM, kSmallH, rng);
        const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(kSmallM, kSmallH, rng);
        const RoutingFixture rt_cap = make_routing(kSmallM, kSmallE, kSmallK, false, rng);
        const RoutingFixture rt_rep = make_routing(kSmallM, kSmallE, kSmallK, true, rng);

        DevBuf<__nv_bfloat16> d_x(h_x_cap);
        DevBuf<int32_t> d_idx(rt_cap.indices);
        DevBuf<float> d_w(rt_cap.weights);
        const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
            kSmallM, kSmallH, kSmallI, kSmallE, kSmallK, kBlockM);
        DevBuf<uint8_t> d_align(align_lay.total_bytes);
        DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kSmallM * kSmallH));

        auto run_st4_chain = [&]() {
            const PdlScope pdl;
            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kSmallM, kSmallE,
                                          kSmallK, 17LL, kBlockM, d_align.ptr, d_align.bytes(),
                                          nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_int4_w4a8_grouped_layer_bf16(
                          d_x.ptr, d_idx.ptr, d_w.ptr, small_w, d_small_tma.ptr, false, ws,
                          d_out.ptr, kSmallM, kSmallH, kSmallI, kSmallE, kSmallK, kBlockM,
                          MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr,
                          d_gscratch.bytes(), stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ScopedGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        run_st4_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        d_x.upload(h_x_rep);
        d_idx.upload(rt_rep.indices);
        d_w.upload(rt_rep.weights);
        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> graph_out = d_out.download();

        d_align.fill_sentinel(kSentinelByte, stream.handle);
        d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        run_st4_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> eager_out = d_out.download();

        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(),
                              graph_out.size() * sizeof(__nv_bfloat16)),
                  0)
            << "W4A8 ST4 (>48 KiB SMEM) graph replay mismatch";
    }
}

TEST(MoeInt4GpuTest, NegativeArgsReturnInvalidArg) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x8899AABB;

    constexpr int32_t kE = 8;
    constexpr int32_t kK = 2;
    constexpr int64_t kM = 4LL;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kI = 128LL;
    auto lay_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(kE),
        .top_k = static_cast<uint32_t>(kK),
        .hidden_size = static_cast<uint32_t>(kH),
        .intermediate_size = static_cast<uint32_t>(kI),
    });
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& layout = *lay_res.value;

    std::vector<uint8_t> h_blobs(static_cast<size_t>(kE) * layout.blob_stride_bytes, 0U);
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights good_w = make_moe_int4_expert_weights(layout, d_blobs.ptr);
    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kE));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(good_w, kE, kH, kI, d_tma.ptr, stream.handle),
              WARP_OK);

    const RoutingFixture rt = make_routing(kM, kE, kK, false, rng);
    const DevBuf<__nv_bfloat16> d_x(make_bf16_input(kM, kH, rng));
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
    DevBuf<uint8_t> d_align(align_lay.total_bytes);
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kK, 17LL, kBlockM,
                                  d_align.ptr, d_align.bytes(), nullptr, &ws, stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const MoeInt4W4A16ScratchLayout t_lay =
        moe_int4_w4a16_tile_scratch_layout(kM, kH, kI, kE, kK, sm);
    const MoeInt4W4A8ScratchLayout g_lay =
        moe_int4_w4a8_grouped_scratch_layout(kM, kH, kI, kE, kK, kBlockM);
    DevBuf<uint8_t> d_tscratch(t_lay.total_bytes);
    DevBuf<uint8_t> d_gscratch(g_lay.total_bytes);
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kK * kH));

    d_tscratch.fill_sentinel(kSentinelByte, stream.handle);
    d_gscratch.fill_sentinel(kSentinelByte, stream.handle);
    d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
    d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto bad_act = static_cast<MoeActivation>(99U);
    const auto bad_filter = static_cast<MoeExpertFilter>(99U);
    const MoeInt4ExpertWeights bad_w{};
    const MoeAlignWorkspace empty_ws{};
    const auto* misalign_ptrs =
        reinterpret_cast<const void* const*>(reinterpret_cast<const uint8_t*>(d_blobs.ptr) + 4U);

    // Finalize & merge invalid args.
    EXPECT_EQ(moe_weighted_finalize_f32(static_cast<const __nv_bfloat16*>(nullptr), d_idx.ptr,
                                        d_w.ptr, nullptr, nullptr, d_out_f32.ptr, kM, kH, kE, kK,
                                        stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, misalign_ptrs,
                                        d_out_f32.ptr, kM, kH, kE, kK, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_weighted_finalize_bf16(d_out_f32.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                         d_out_bf16.ptr, kM, kH, kE, kE + 1, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_merge_gpu_cpu_f32_to_bf16(nullptr, d_out_f32.ptr, d_out_bf16.ptr, kM, kH,
                                            stream.handle),
              WARP_ERR_INVALID_ARG);

    // Scratch layout invalid block_m & overflow-safe guards.
    EXPECT_EQ(moe_int4_w4a8_grouped_scratch_layout(kM, kH, kI, kE, kK, 32).total_bytes, 0U);
    EXPECT_EQ(moe_int4_w4a16_tile_scratch_layout(kM, kH, std::numeric_limits<int64_t>::max() - 63LL,
                                                 kE, kK, sm)
                  .total_bytes,
              0U);

    // W4A16 prepare & layer invalid args (including HIGH #1 SmallOnly/LargeOnly rejection,
    // invalid enums, misaligned pointers, and UB-free intermediate_size overflow).
    EXPECT_EQ(moe_int4_w4a16_tile_prepare(0LL), WARP_ERR_INVALID_ARG);
    for (const MoeExpertFilter filt :
         {MoeExpertFilter::SmallOnly, MoeExpertFilter::LargeOnly, bad_filter}) {
        EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, ws,
                                                d_out_f32.ptr, kM, kH, kI, kE, kK,
                                                MoeActivation::GeGlu, sm, filt, d_tscratch.ptr,
                                                d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a16_tile_layer_bf16(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, ws,
                                                 d_out_bf16.ptr, kM, kH, kI, kE, kK,
                                                 MoeActivation::GeGlu, sm, filt, d_tscratch.ptr,
                                                 d_tscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
    }
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, bad_w, empty_ws,
                                            d_out_f32.ptr, kM, kH, kI, kE, kK, MoeActivation::GeGlu,
                                            sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, ws, d_out_f32.ptr,
                                            kM, kH, kI, kE, kK, bad_act, sm,
                                            MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, good_w, ws, d_out_f32.ptr, kM, kH,
                  (static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2LL) + 64LL, kE, kK,
                  MoeActivation::GeGlu, sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                  d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    // Misaligned pointers on W4A16 layer must fail upfront before launching worklist kernel.
    const auto* misalign_x =
        reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(d_x.ptr) + 2U);
    const auto* misalign_idx =
        reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_idx.ptr) + 1U);
    const auto* misalign_w =
        reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_w.ptr) + 1U);
    auto* misalign_out_f32 =
        reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_out_f32.ptr) + 1U);
    MoeInt4ExpertWeights misalign_slot_w = good_w;
    misalign_slot_w.d_expert_slot = misalign_idx;
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(misalign_x, d_idx.ptr, d_w.ptr, good_w, ws,
                                            d_out_f32.ptr, kM, kH, kI, kE, kK, MoeActivation::GeGlu,
                                            sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, misalign_idx, d_w.ptr, good_w, ws,
                                            d_out_f32.ptr, kM, kH, kI, kE, kK, MoeActivation::GeGlu,
                                            sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, misalign_w, good_w, ws,
                                            d_out_f32.ptr, kM, kH, kI, kE, kK, MoeActivation::GeGlu,
                                            sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, ws,
                                            misalign_out_f32, kM, kH, kI, kE, kK,
                                            MoeActivation::GeGlu, sm, MoeExpertFilter::AllResident,
                                            d_tscratch.ptr, d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a16_tile_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, misalign_slot_w, ws,
                                            d_out_f32.ptr, kM, kH, kI, kE, kK, MoeActivation::GeGlu,
                                            sm, MoeExpertFilter::AllResident, d_tscratch.ptr,
                                            d_tscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);

    // W4A8 grouped invalid args (HIGH #1 SmallOnly/LargeOnly on layer, invalid enums,
    // ws bounds > scratch layout, null d_tma_table, misaligned pointers — ALL rejected upfront
    // with zero partial launches).
    EXPECT_EQ(moe_int4_encode_tma_table_slots(bad_w, 1, kH, kI, d_tma.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    auto* act1_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act1_codes_offset);
    auto* act1_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act1_scales_offset);
    auto* act2_c = reinterpret_cast<int8_t*>(d_gscratch.ptr + g_lay.act2_codes_offset);
    auto* act2_s = reinterpret_cast<float*>(d_gscratch.ptr + g_lay.act2_scales_offset);
    EXPECT_EQ(moe_permute_act_q8_g32_bf16(d_x.ptr, empty_ws, act1_c, act1_s, kM, kH, kK, 32,
                                          MoeExpertFilter::AllResident, 0LL, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_gate_up_act(act1_c, act1_s, good_w, nullptr, false, ws, act2_c,
                                                act2_s, kH, kI, kBlockM, MoeActivation::GeGlu,
                                                MoeExpertFilter::AllResident, 0LL, stream.handle),
              WARP_ERR_INVALID_ARG);
    for (const MoeExpertFilter filt :
         {MoeExpertFilter::SmallOnly, MoeExpertFilter::LargeOnly, bad_filter}) {
        EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                      d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false, ws, d_out_f32.ptr, kM,
                      kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, filt, 17LL, d_gscratch.ptr,
                      d_gscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe_int4_w4a8_grouped_layer_bf16(
                      d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false, ws, d_out_bf16.ptr, kM,
                      kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, filt, 17LL, d_gscratch.ptr,
                      d_gscratch.bytes(), stream.handle),
                  WARP_ERR_INVALID_ARG);
    }
    // Null d_tma_table, invalid enum, misaligned pointers, and ws > scratch bounds on W4A8 layer.
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, good_w, nullptr, false, ws, d_out_f32.ptr, kM, kH,
                  kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL,
                  d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false,
                                              ws, d_out_f32.ptr, kM, kH, kI, kE, kK, kBlockM,
                                              bad_act, MoeExpertFilter::AllResident, 0LL,
                                              d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    MoeAlignWorkspace ws_over_blocks = ws;
    ws_over_blocks.max_m_blocks = g_lay.max_m_blocks + 1LL;
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false,
                                              ws_over_blocks, d_out_f32.ptr, kM, kH, kI, kE, kK,
                                              kBlockM, MoeActivation::GeGlu,
                                              MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr,
                                              d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    MoeAlignWorkspace ws_over_padded = ws;
    ws_over_padded.max_padded_tokens = g_lay.max_padded_tokens + 64LL;
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false,
                                              ws_over_padded, d_out_f32.ptr, kM, kH, kI, kE, kK,
                                              kBlockM, MoeActivation::GeGlu,
                                              MoeExpertFilter::AllResident, 0LL, d_gscratch.ptr,
                                              d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    const auto* misalign_x_byte =
        reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(d_x.ptr) + 1U);
    MoeInt4ExpertWeights misalign_ptrs_w = good_w;
    misalign_ptrs_w.d_expert_ptrs = misalign_ptrs;
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  misalign_x_byte, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false, ws, d_out_f32.ptr,
                  kM, kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident,
                  0LL, d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, misalign_slot_w, d_tma.ptr, false, ws, d_out_f32.ptr,
                  kM, kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident,
                  0LL, d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, misalign_ptrs_w, d_tma.ptr, false, ws, d_out_f32.ptr,
                  kM, kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident,
                  0LL, d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, misalign_idx, d_w.ptr, good_w, d_tma.ptr, false, ws, d_out_f32.ptr, kM,
                  kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL,
                  d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, d_idx.ptr, misalign_w, good_w, d_tma.ptr, false, ws, d_out_f32.ptr, kM,
                  kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL,
                  d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_w4a8_grouped_layer_f32(
                  d_x.ptr, d_idx.ptr, d_w.ptr, good_w, d_tma.ptr, false, ws, misalign_out_f32, kM,
                  kH, kI, kE, kK, kBlockM, MoeActivation::GeGlu, MoeExpertFilter::AllResident, 0LL,
                  d_gscratch.ptr, d_gscratch.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    expect_all_sentinel_bytes(d_tscratch, "neg_w4a16_scratch");
    expect_all_sentinel_bytes(d_gscratch, "neg_w4a8_scratch");
    expect_all_sentinel_bytes(d_out_f32, "neg_out_f32");
    expect_all_sentinel_bytes(d_out_bf16, "neg_out_bf16");
    expect_all_sentinel_bytes(d_slot_out, "neg_slot_out");
}

} // namespace
} // namespace warp::kernels
