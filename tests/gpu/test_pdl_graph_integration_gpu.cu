#include "l2_flush.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedStreamRegistration;

constexpr int kSentinelByte = 0xA5;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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

    [[nodiscard]] std::byte* raw_bytes() noexcept { return reinterpret_cast<std::byte*>(ptr); }
    [[nodiscard]] const std::byte* raw_bytes() const noexcept {
        return reinterpret_cast<const std::byte*>(ptr);
    }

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

[[nodiscard]] uint16_t f32_to_f16_bits(float x) noexcept {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

struct Int4WeightsHost {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;
};

[[nodiscard]] Int4WeightsHost make_int4_weights(int64_t n, int64_t k, uint32_t& rng) {
    const int64_t k_groups = k / 32LL;
    Int4WeightsHost w;
    w.codes.resize(static_cast<size_t>(n) * static_cast<size_t>(k / 2LL));
    w.scales.resize(static_cast<size_t>(n / 64LL) * static_cast<size_t>(k_groups) * 64U);

    for (int64_t row = 0LL; row < n; ++row) {
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const float sc =
                0.0015F + (0.0045F * (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F));
            w.scales[int4_sym_g32_scale_index(static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                                              static_cast<uint64_t>(k_groups))] =
                f32_to_f16_bits(sc);
            for (int64_t j = 0LL; j < 16LL; ++j) {
                const auto lo = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                const auto hi = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                w.codes[(static_cast<size_t>(row) * static_cast<size_t>(k / 2LL)) +
                        (static_cast<size_t>(g) * 16U) + static_cast<size_t>(j)] =
                    static_cast<uint8_t>(lo | (hi << 4U));
            }
        }
    }
    return w;
}

struct Mxfp8WeightsHost {
    std::vector<__nv_fp8_e4m3> codes;
    std::vector<uint8_t> scales_swizzled;
};

[[nodiscard]] Mxfp8WeightsHost make_mxfp8_weights(uint64_t n, uint64_t k, uint32_t& rng) {
    const uint64_t k_groups = k / kCublasLtMxfp8GroupSize;
    Mxfp8WeightsHost w;
    w.codes.resize(static_cast<size_t>(n * k));
    for (auto& v : w.codes) {
        v = __nv_fp8_e4m3(rand_sym(rng, 0.35F));
    }
    w.scales_swizzled.assign(cublaslt_mxfp8_scale_bytes(n, k), kMxfp8ScaleUnit);
    for (uint64_t r = 0ULL; r < n; ++r) {
        for (uint64_t g = 0ULL; g < k_groups; ++g) {
            // UE8M0 codes in [0x7C, 0x7E] => [0.125, 0.5] keep pre-softcap logits well in (-cap,
            // cap).
            const auto code = static_cast<uint8_t>(0x7CU + (xorshift32(rng) % 3U));
            w.scales_swizzled[cublaslt_mxfp8_scale_index(r, g, k)] = code;
        }
    }
    return w;
}

[[nodiscard]] uint32_t count_straddling_2d_boxes(uint64_t rel_start, uint32_t height_rows,
                                                 uint64_t stride_bytes, uint32_t box_x,
                                                 uint32_t box_y) noexcept {
    const uint32_t tiles_y = (height_rows + box_y - 1U) / box_y;
    uint32_t count = 0U;
    for (uint32_t ty = 0U; ty < tiles_y; ++ty) {
        const uint32_t first_row = ty * box_y;
        const uint32_t last_row = std::min(first_row + box_y, height_rows) - 1U;
        const uint64_t first_byte = rel_start + (static_cast<uint64_t>(first_row) * stride_bytes);
        const uint64_t last_byte =
            rel_start + (static_cast<uint64_t>(last_row) * stride_bytes) + (box_x - 1U);
        if ((first_byte / kVmmPageBytes) < (last_byte / kVmmPageBytes)) {
            ++count;
        }
    }
    return count;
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

TEST(PdlGraphIntegrationGpuTest, FullPdlScopeEagerVsGraphReplayBitExact) {
    ASSERT_TRUE(CublasLtSession::shared().available());

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr int64_t kM = 4LL;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kV = 256LL;
    constexpr float kEps = 1.0e-6F;
    constexpr float kSoftcap = 30.0F;
    const int sm = device_sm_count();

    uint32_t rng = 0x51A7F00DU;
    std::vector<float> h_res_init(static_cast<size_t>(kM * kH));
    for (float& v : h_res_init) {
        v = rand_sym(rng, 1.25F);
    }
    std::vector<__nv_bfloat16> h_norm1_w(static_cast<size_t>(kH));
    std::vector<__nv_bfloat16> h_post_w(static_cast<size_t>(kH));
    std::vector<__nv_bfloat16> h_final_w(static_cast<size_t>(kH));
    for (size_t i = 0U; i < static_cast<size_t>(kH); ++i) {
        h_norm1_w[i] = f32_to_bf16(0.85F + (0.30F * (static_cast<float>(i % 17U) / 16.0F)));
        h_post_w[i] = f32_to_bf16(0.90F + (0.25F * (static_cast<float>(i % 13U) / 12.0F)));
        h_final_w[i] = f32_to_bf16(0.80F + (0.35F * (static_cast<float>(i % 19U) / 18.0F)));
    }
    const std::vector<__nv_bfloat16> h_layer_scalar{f32_to_bf16(0.92F)};

    const Int4WeightsHost w4 = make_int4_weights(kH, kH, rng);
    const Mxfp8WeightsHost lm =
        make_mxfp8_weights(static_cast<uint64_t>(kV), static_cast<uint64_t>(kH), rng);

    const DevBuf<float> d_res_init(h_res_init);
    const DevBuf<__nv_bfloat16> d_norm1_w(h_norm1_w);
    const DevBuf<uint8_t> d_w4_codes(w4.codes);
    const DevBuf<uint16_t> d_w4_scales(w4.scales);
    const DevBuf<__nv_bfloat16> d_post_w(h_post_w);
    const DevBuf<__nv_bfloat16> d_layer_scalar(h_layer_scalar);
    const DevBuf<__nv_bfloat16> d_final_w(h_final_w);
    const DevBuf<__nv_fp8_e4m3> d_lm_w(lm.codes);
    const DevBuf<uint8_t> d_lm_sw(lm.scales_swizzled);

    DevBuf<std::byte> d_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.bytes()), WARP_OK);

    const CublasLtAlgoKey lm_key{
        .precision = CublasLtPrecision::MXFP8,
        .n = static_cast<uint64_t>(kV),
        .k = static_cast<uint64_t>(kH),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const std::array<CublasLtPrepareSpec, 1U> specs{{
        {.key = lm_key,
         .weight_sample = d_lm_w.raw_bytes(),
         .weight_scale_sample = d_lm_sw.raw_bytes()},
    }};
    CublasLtExecutor executor;
    ASSERT_EQ(executor.prepare(pipeline, specs, stream.get()), WARP_OK);

    const size_t w4_scratch_bytes = w4a16_decode_scratch_bytes(kM, kH, kH, sm);
    DevBuf<std::byte> d_w4_scratch(w4_scratch_bytes);
    DevBuf<float> d_res(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_norm1(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_mlp_out(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_norm2(static_cast<size_t>(kM * kH));
    DevBuf<uint8_t> d_mxfp8_codes(static_cast<size_t>(kM * kH));
    DevBuf<uint8_t> d_mxfp8_scales(mxfp8_scale_buffer_bytes(kM, kH));
    DevBuf<float> d_logits(static_cast<size_t>(kM * kV));

    const auto reset_buffers = [&](int sentinel, cudaStream_t s) {
        d_norm1.fill_sentinel(sentinel, s);
        d_mlp_out.fill_sentinel(sentinel, s);
        d_norm2.fill_sentinel(sentinel, s);
        d_mxfp8_codes.fill_sentinel(sentinel, s);
        d_mxfp8_scales.fill_sentinel(sentinel, s);
        d_logits.fill_sentinel(sentinel, s);
        d_w4_scratch.fill_sentinel(sentinel, s);
        d_ws.fill_sentinel(sentinel, s);
        ASSERT_EQ(
            cudaMemcpyAsync(d_res.ptr, d_res_init.ptr, d_res.bytes(), cudaMemcpyDeviceToDevice, s),
            cudaSuccess);
    };

    const auto run_chain = [&](cudaStream_t s) {
        const PdlScope pdl;
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_res.ptr, d_norm1_w.ptr, WarpElemDType::BF16, d_norm1.ptr,
                                      kM, kH, kEps, s),
                  WARP_OK);
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_norm1.ptr, d_w4_codes.ptr, d_w4_scales.ptr,
                                         d_mlp_out.ptr, kM, kH, kH, sm, d_w4_scratch.ptr,
                                         w4_scratch_bytes, s),
                  WARP_OK);
        ASSERT_EQ(residual_add_rmsnorm_scale(d_res.ptr, d_mlp_out.ptr, d_post_w.ptr,
                                             WarpElemDType::BF16, d_layer_scalar.ptr,
                                             WarpElemDType::BF16, kM, kH, kEps, s),
                  WARP_OK);
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_res.ptr, d_final_w.ptr, WarpElemDType::BF16, d_norm2.ptr,
                                      kM, kH, kEps, s),
                  WARP_OK);
        ASSERT_EQ(act_mxfp8_g32_bf16(d_norm2.ptr, d_mxfp8_codes.ptr, d_mxfp8_scales.ptr, kM, kH, s),
                  WARP_OK);
        const CublasLtOperands lm_ops{
            .m = static_cast<uint64_t>(kM),
            .weight = d_lm_w.raw_bytes(),
            .activation = d_mxfp8_codes.raw_bytes(),
            .output = d_logits.raw_bytes(),
            .weight_scales = d_lm_sw.raw_bytes(),
            .activation_scales = d_mxfp8_scales.raw_bytes(),
        };
        ASSERT_EQ(executor.execute(pipeline, lm_key, lm_ops, s), WARP_OK);
        ASSERT_EQ(logit_softcap_f32(d_logits.ptr, kM * kV, kSoftcap, s), WARP_OK);
    };

    // Eager reference run with 0xA5 sentinel pre-fill across all intermediate/output buffers.
    reset_buffers(kSentinelByte, stream.get());
    ASSERT_NO_FATAL_FAILURE(run_chain(stream.get()));
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    const std::vector<float> eager_logits = d_logits.download();
    const std::vector<float> eager_res = d_res.download();

    float max_abs_logit = 0.0F;
    for (const float v : eager_logits) {
        ASSERT_TRUE(std::isfinite(v));
        ASSERT_LT(std::fabs(v), kSoftcap);
        max_abs_logit = std::max(max_abs_logit, std::fabs(v));
    }
    EXPECT_GT(max_abs_logit, 1.0e-3F);
    for (const float v : eager_res) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_NE(std::memcmp(eager_res.data(), h_res_init.data(), eager_res.size() * sizeof(float)),
              0);

    // Capture the entire PdlScope chain into a CUDA Graph.
    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(run_chain(stream.get()));
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
    ASSERT_NE(graph.handle, nullptr);

    ScopedCudaGraphExec graph_exec;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
    ASSERT_NE(graph_exec.handle, nullptr);

    // Replay 3 times with distinct non-zero sentinels before each replay and assert bit-exactness.
    constexpr std::array<int, 3U> kReplaySentinels = {0xA5, 0x5A, 0xC3};
    for (size_t replay = 0U; replay < kReplaySentinels.size(); ++replay) {
        SCOPED_TRACE(::testing::Message() << "replay=" << replay);
        reset_buffers(kReplaySentinels[replay], stream.get());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const std::vector<float> got_logits = d_logits.download();
        const std::vector<float> got_res = d_res.download();
        EXPECT_EQ(std::memcmp(got_logits.data(), eager_logits.data(),
                              eager_logits.size() * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(got_res.data(), eager_res.data(), eager_res.size() * sizeof(float)),
                  0);
    }
}

TEST(PdlGraphIntegrationGpuTest, PdlScopeBoundaryTransitionsAcrossCublasLt) {
    ASSERT_TRUE(CublasLtSession::shared().available());

    // 1. Direct state-machine & nested PdlScope assertions.
    ASSERT_FALSE(pdl_thread_state().active);
    EXPECT_FALSE(pdl_consume_launch_flag());
    {
        const PdlScope outer;
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_FALSE(pdl_thread_state().first_plain);
        EXPECT_TRUE(pdl_consume_launch_flag());

        pdl_mark_plain_boundary();
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());

        {
            const PdlScope inner;
            EXPECT_TRUE(pdl_thread_state().active);
            EXPECT_TRUE(pdl_thread_state().first_plain);
            EXPECT_FALSE(pdl_consume_launch_flag());
            EXPECT_TRUE(pdl_consume_launch_flag());
        }
        // Restores outer state (active=true, first_plain=false).
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_FALSE(pdl_thread_state().first_plain);
        EXPECT_TRUE(pdl_consume_launch_flag());

        // Inner scope ending at a plain boundary propagates first_plain == true to outer.
        {
            const PdlScope inner_boundary;
            EXPECT_FALSE(pdl_consume_launch_flag());
            pdl_mark_plain_boundary();
            EXPECT_TRUE(pdl_thread_state().first_plain);
        }
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());
    }
    EXPECT_FALSE(pdl_thread_state().active);
    EXPECT_FALSE(pdl_consume_launch_flag());

    // 2. Live kernel + CublasLtExecutor transitions & captured CUDA Graph attribute audit.
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr int64_t kM = 4LL;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kV = 256LL;
    constexpr float kEps = 1.0e-6F;
    constexpr float kSoftcap = 30.0F;
    const int sm = device_sm_count();

    uint32_t rng = 0xB00B1E55U;
    std::vector<float> h_res(static_cast<size_t>(kM * kH));
    for (float& v : h_res) {
        v = rand_sym(rng, 1.0F);
    }
    const std::vector<__nv_bfloat16> h_norm_w(static_cast<size_t>(kH), f32_to_bf16(1.0F));
    const Int4WeightsHost w4 = make_int4_weights(kH, kH, rng);
    const Mxfp8WeightsHost lm =
        make_mxfp8_weights(static_cast<uint64_t>(kV), static_cast<uint64_t>(kH), rng);

    const DevBuf<float> d_res(h_res);
    const DevBuf<__nv_bfloat16> d_norm_w(h_norm_w);
    const DevBuf<uint8_t> d_w4_codes(w4.codes);
    const DevBuf<uint16_t> d_w4_scales(w4.scales);
    const DevBuf<__nv_fp8_e4m3> d_lm_w(lm.codes);
    const DevBuf<uint8_t> d_lm_sw(lm.scales_swizzled);

    DevBuf<std::byte> d_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.bytes()), WARP_OK);

    const CublasLtAlgoKey lm_key{
        .precision = CublasLtPrecision::MXFP8,
        .n = static_cast<uint64_t>(kV),
        .k = static_cast<uint64_t>(kH),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    CublasLtExecutor executor;
    ASSERT_EQ(executor.prepare_one(pipeline,
                                   {.key = lm_key,
                                    .weight_sample = d_lm_w.raw_bytes(),
                                    .weight_scale_sample = d_lm_sw.raw_bytes()},
                                   stream.get()),
              WARP_OK);

    const size_t w4_scratch_bytes = w4a16_decode_scratch_bytes(kM, kH, kH, sm);
    ASSERT_EQ(w4_scratch_bytes, 0U);
    DevBuf<__nv_bfloat16> d_norm(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_mlp(static_cast<size_t>(kM * kH));
    DevBuf<uint8_t> d_mxfp8_codes(static_cast<size_t>(kM * kH));
    DevBuf<uint8_t> d_mxfp8_scales(mxfp8_scale_buffer_bytes(kM, kH));
    DevBuf<float> d_logits(static_cast<size_t>(kM * kV));
    DevBuf<float> d_logits_tail(static_cast<size_t>(kM * kV));
    d_norm.fill_sentinel(kSentinelByte, stream.get());
    d_mlp.fill_sentinel(kSentinelByte, stream.get());
    d_mxfp8_codes.fill_sentinel(kSentinelByte, stream.get());
    d_mxfp8_scales.fill_sentinel(kSentinelByte, stream.get());
    d_logits.fill_sentinel(kSentinelByte, stream.get());
    d_ws.fill_sentinel(kSentinelByte, stream.get());
    d_logits_tail.upload(std::vector<float>(static_cast<size_t>(kM * kV), 0.5F));

    const CublasLtOperands lm_ops{
        .m = static_cast<uint64_t>(kM),
        .weight = d_lm_w.raw_bytes(),
        .activation = d_mxfp8_codes.raw_bytes(),
        .output = d_logits.raw_bytes(),
        .weight_scales = d_lm_sw.raw_bytes(),
        .activation_scales = d_mxfp8_scales.raw_bytes(),
    };

    const auto run_and_check_state = [&](cudaStream_t s) {
        const PdlScope pdl;
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);

        // Kernel 0: first in PdlScope -> consumes use_pdl == false, clears first_plain.
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_res.ptr, d_norm_w.ptr, WarpElemDType::BF16, d_norm.ptr, kM,
                                      kH, kEps, s),
                  WARP_OK);
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_FALSE(pdl_thread_state().first_plain);

        // Kernel 1: subsequent custom kernel -> consumes use_pdl == true.
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_norm.ptr, d_w4_codes.ptr, d_w4_scales.ptr, d_mlp.ptr, kM,
                                         kH, kH, sm, nullptr, 0U, s),
                  WARP_OK);
        EXPECT_FALSE(pdl_thread_state().first_plain);

        // Kernel 2: subsequent custom kernel -> consumes use_pdl == true.
        ASSERT_EQ(act_mxfp8_g32_bf16(d_mlp.ptr, d_mxfp8_codes.ptr, d_mxfp8_scales.ptr, kM, kH, s),
                  WARP_OK);
        EXPECT_FALSE(pdl_thread_state().first_plain);

        // cuBLASLt boundary inside a nested PdlScope must leave first_plain == true in outer scope.
        {
            const PdlScope nested;
            ASSERT_EQ(executor.execute(pipeline, lm_key, lm_ops, s), WARP_OK);
            EXPECT_TRUE(pdl_thread_state().active);
            EXPECT_TRUE(pdl_thread_state().first_plain);
        }
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);

        // Kernel after nested cuBLASLt: consumes use_pdl == false (plain), clears first_plain.
        ASSERT_EQ(logit_softcap_f32(d_logits.ptr, kM * kV, kSoftcap, s), WARP_OK);
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_FALSE(pdl_thread_state().first_plain);

        // Next custom kernel re-enters PDL (consumes use_pdl == true).
        ASSERT_EQ(logit_softcap_f32(d_logits_tail.ptr, kM * kV, kSoftcap, s), WARP_OK);
        EXPECT_FALSE(pdl_thread_state().first_plain);
    };

    ASSERT_NO_FATAL_FAILURE(run_and_check_state(stream.get()));
    EXPECT_FALSE(pdl_thread_state().active);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    for (const float v : d_logits.download()) {
        ASSERT_TRUE(std::isfinite(v));
        ASSERT_LT(std::fabs(v), kSoftcap);
    }

    // Capture the exact same chain and verify the recorded CUDA Graph kernel launch attributes.
    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(run_and_check_state(stream.get()));
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
    EXPECT_FALSE(pdl_thread_state().active);

    const std::vector<bool> pdl_flags = extract_graph_kernel_programmatic_edges(graph.handle);
    ASSERT_GE(pdl_flags.size(), 6U);
    EXPECT_FALSE(pdl_flags[0]); // rmsnorm_f32_to_bf16: first_plain -> plain launch
    EXPECT_TRUE(pdl_flags[1]);  // w4a16_decode_gemm_bf16: PDL enabled
    EXPECT_TRUE(pdl_flags[2]);  // act_mxfp8_g32_bf16: PDL enabled
    for (size_t i = 3U; i + 2U < pdl_flags.size(); ++i) {
        EXPECT_FALSE(pdl_flags[i]) << "cuBLASLt kernel node " << i << " must be plain";
    }
    EXPECT_FALSE(pdl_flags[pdl_flags.size() - 2U]); // logit_softcap_f32 #1: plain after cuBLASLt
    EXPECT_TRUE(pdl_flags[pdl_flags.size() - 1U]);  // logit_softcap_f32 #2: re-entered PDL
}

TEST(PdlGraphIntegrationGpuTest, UnpreparedCublasLtRejectedDuringGraphCapture) {
    ASSERT_TRUE(CublasLtSession::shared().available());

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr uint64_t kM = 4ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    DevBuf<std::byte> d_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.bytes()), WARP_OK);

    const DevBuf<__nv_fp8_e4m3> d_w(static_cast<size_t>(kN * kK));
    const DevBuf<__nv_fp8_e4m3> d_x(static_cast<size_t>(kM * kK));
    const DevBuf<uint8_t> d_sw(cublaslt_mxfp8_scale_bytes(kN, kK));
    const DevBuf<uint8_t> d_sx(cublaslt_mxfp8_scale_bytes(kM, kK));
    DevBuf<float> d_out(static_cast<size_t>(kM * kN));
    d_out.fill_sentinel(kSentinelByte);

    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::MXFP8,
        .n = kN,
        .k = kK,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtOperands ops{
        .m = kM,
        .weight = d_w.raw_bytes(),
        .activation = d_x.raw_bytes(),
        .output = d_out.raw_bytes(),
        .weight_scales = d_sw.raw_bytes(),
        .activation_scales = d_sx.raw_bytes(),
    };

    CublasLtExecutor executor;
    ASSERT_FALSE(executor.cache().contains(key));

    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    ASSERT_EQ(cudaStreamIsCapturing(stream.get(), &cap_status), cudaSuccess);
    ASSERT_EQ(cap_status, cudaStreamCaptureStatusActive);

    EXPECT_EQ(executor.execute(pipeline, key, ops, stream.get()), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = key}, stream.get()), WARP_ERR_INVALID_ARG);

    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
    ASSERT_NE(graph.handle, nullptr);

    EXPECT_FALSE(executor.cache().contains(key));
    const std::vector<float> got = d_out.download();
    const std::vector<std::byte> expected(d_out.bytes(), static_cast<std::byte>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), expected.size()), 0);
}

TEST(PdlGraphIntegrationGpuTest, W4A8TmaOverVmmArenasStraddlingTwoMiB) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = 16ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    // Dimensions chosen so K % 128 == 0 (all 4 TMA descriptors active, kBT=64, kBR=128)
    // and every 2D TMA tensor straddles a 2 MiB cuMemMap physical page boundary.
    constexpr int64_t kM = 128LL;
    constexpr int64_t kN = 256LL;
    constexpr int64_t kK = 3840LL;
    constexpr int64_t kGroups = kK / 32LL;
    constexpr uint64_t kWCodeRowBytes = static_cast<uint64_t>(kK / 2LL);
    constexpr uint64_t kWCodeBytes = static_cast<uint64_t>(kN) * kWCodeRowBytes;
    constexpr uint64_t kWScaleRows =
        static_cast<uint64_t>(kN / 64LL) * static_cast<uint64_t>(kGroups);
    constexpr uint64_t kWScaleBytes = kWScaleRows * 128ULL;
    constexpr uint64_t kActBf16Bytes = static_cast<uint64_t>(kM * kK) * sizeof(__nv_bfloat16);
    constexpr uint64_t kActCodeBytes = static_cast<uint64_t>(kM * kK);
    constexpr uint64_t kActScaleRowBytes = static_cast<uint64_t>(kGroups) * sizeof(float);
    constexpr uint64_t kActScaleBytes = static_cast<uint64_t>(kM) * kActScaleRowBytes;
    constexpr uint64_t kOutBytes = static_cast<uint64_t>(kM * kN) * sizeof(__nv_bfloat16);

    // Dense weight arena: 3 x 2 MiB mapped pages + trailing Zero-Page guard.
    constexpr size_t kDensePages = 3U;
    auto dense_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = kDensePages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(dense_out.ok()) << dense_out.error;
    VirtualArena dense_arena = std::move(*dense_out.value);
    ASSERT_EQ(dense_arena.map_range(0U, kDensePages), WARP_OK);

    // Place w_codes so TMA box ry=0 [rows 0..127] crosses page 0 -> page 1 (at row 64).
    const uint64_t w_codes_off = kVmmPageBytes - (64ULL * kWCodeRowBytes);
    ASSERT_EQ(w_codes_off % 256ULL, 0ULL);
    // Place w_scales so TMA box 0 [rows 0..3] crosses page 1 -> page 2 (at row 2).
    const uint64_t w_scales_off = (2ULL * kVmmPageBytes) - 256ULL;
    ASSERT_GT(w_scales_off, w_codes_off + kWCodeBytes);
    ASSERT_LE(w_scales_off + kWScaleBytes, dense_arena.usable_bytes());

    ASSERT_GE(count_straddling_2d_boxes(w_codes_off, static_cast<uint32_t>(kN), kWCodeRowBytes, 64U,
                                        128U),
              1U);
    ASSERT_GE(count_straddling_2d_boxes(w_scales_off, static_cast<uint32_t>(kWScaleRows), 128ULL,
                                        128U, 4U),
              1U);

    // VA_Scratch arena: 4 x 2 MiB always-resident slab + internal guard + 1 page encoder VA.
    auto scratch_out =
        ScratchArena::create(reservoir, quiescer,
                             ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                .encoder_region_bytes = kVmmPageBytes});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch_arena = std::move(*scratch_out.value);

    auto s_act_bf16 = scratch_arena.alloc(kActBf16Bytes, 256ULL);
    ASSERT_TRUE(s_act_bf16.ok()) << s_act_bf16.error;

    // Bump-pad so act_codes TMA box ty=0 [rows 0..63] crosses page 0 -> page 1 (at row 32).
    const uint64_t act_codes_target = kVmmPageBytes - (32ULL * static_cast<uint64_t>(kK));
    ASSERT_GT(act_codes_target, scratch_arena.used_bytes());
    auto pad0 = scratch_arena.alloc(act_codes_target - scratch_arena.used_bytes(), 256ULL);
    ASSERT_TRUE(pad0.ok()) << pad0.error;
    auto s_act_codes = scratch_arena.alloc(kActCodeBytes, 256ULL);
    ASSERT_TRUE(s_act_codes.ok()) << s_act_codes.error;
    ASSERT_EQ(s_act_codes.value->offset_bytes, act_codes_target);

    // Bump-pad so act_scales TMA box ty=0 [rows 0..63] crosses page 1 -> page 2 (at row 32).
    const uint64_t act_scales_target = (2ULL * kVmmPageBytes) - (32ULL * kActScaleRowBytes);
    ASSERT_GT(act_scales_target, scratch_arena.used_bytes());
    auto pad1 = scratch_arena.alloc(act_scales_target - scratch_arena.used_bytes(), 256ULL);
    ASSERT_TRUE(pad1.ok()) << pad1.error;
    auto s_act_scales = scratch_arena.alloc(kActScaleBytes, 256ULL);
    ASSERT_TRUE(s_act_scales.ok()) << s_act_scales.error;
    ASSERT_EQ(s_act_scales.value->offset_bytes, act_scales_target);

    // Bump-pad so output BF16 buffer also straddles page 2 -> page 3.
    const uint64_t out_target = (3ULL * kVmmPageBytes) - (kOutBytes / 2ULL);
    ASSERT_GT(out_target, scratch_arena.used_bytes());
    auto pad2 = scratch_arena.alloc(out_target - scratch_arena.used_bytes(), 256ULL);
    ASSERT_TRUE(pad2.ok()) << pad2.error;
    auto s_out = scratch_arena.alloc(kOutBytes, 256ULL);
    ASSERT_TRUE(s_out.ok()) << s_out.error;
    ASSERT_EQ(s_out.value->offset_bytes, out_target);

    ASSERT_GE(count_straddling_2d_boxes(s_act_codes.value->offset_bytes, static_cast<uint32_t>(kM),
                                        static_cast<uint64_t>(kK), 128U, 64U),
              1U);
    ASSERT_GE(count_straddling_2d_boxes(s_act_scales.value->offset_bytes, static_cast<uint32_t>(kM),
                                        kActScaleRowBytes, 16U, 64U),
              1U);

    // Deterministic synthetic activations and INT4_SYM_G32 weights.
    uint32_t rng = 0x7A4A2B1DU;
    std::vector<__nv_bfloat16> h_act(static_cast<size_t>(kM * kK));
    for (__nv_bfloat16& v : h_act) {
        v = f32_to_bf16(rand_sym(rng, 0.35F));
    }
    const Int4WeightsHost w4 = make_int4_weights(kN, kK, rng);

    auto* const vmm_w_codes = device_ptr_cast<uint8_t>(dense_arena.base_va() + w_codes_off);
    auto* const vmm_w_scales = device_ptr_cast<uint16_t>(dense_arena.base_va() + w_scales_off);
    auto* const vmm_act_bf16 = device_ptr_cast<__nv_bfloat16>(s_act_bf16.value->va);
    auto* const vmm_act_codes = device_ptr_cast<int8_t>(s_act_codes.value->va);
    auto* const vmm_act_scales = device_ptr_cast<float>(s_act_scales.value->va);
    auto* const vmm_out = device_ptr_cast<__nv_bfloat16>(s_out.value->va);

    ASSERT_EQ(cudaMemcpyAsync(vmm_w_codes, w4.codes.data(), kWCodeBytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vmm_w_scales, w4.scales.data(), kWScaleBytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vmm_act_bf16, h_act.data(), kActBf16Bytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_act_codes, kSentinelByte, kActCodeBytes, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_act_scales, kSentinelByte, kActScaleBytes, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out, kSentinelByte, kOutBytes, stream.get()), cudaSuccess);

    {
        const PdlScope pdl;
        ASSERT_EQ(act_q8_g32_bf16(vmm_act_bf16, vmm_act_codes, vmm_act_scales, nullptr, kM, kK,
                                  stream.get()),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(vmm_act_codes, vmm_act_scales, vmm_w_codes, vmm_w_scales,
                                     vmm_out, kM, kN, kK, stream.get()),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    std::vector<__nv_bfloat16> h_vmm_out(static_cast<size_t>(kM * kN));
    ASSERT_EQ(cudaMemcpy(h_vmm_out.data(), vmm_out, kOutBytes, cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Reference execution in plain contiguous cudaMalloc memory.
    const DevBuf<__nv_bfloat16> ref_act(h_act);
    const DevBuf<uint8_t> ref_w_codes(w4.codes);
    const DevBuf<uint16_t> ref_w_scales(w4.scales);
    DevBuf<int8_t> ref_act_codes(static_cast<size_t>(kM * kK));
    DevBuf<float> ref_act_scales(static_cast<size_t>(kM * kGroups));
    DevBuf<__nv_bfloat16> ref_out(static_cast<size_t>(kM * kN));
    ref_act_codes.fill_sentinel(kSentinelByte, stream.get());
    ref_act_scales.fill_sentinel(kSentinelByte, stream.get());
    ref_out.fill_sentinel(kSentinelByte, stream.get());

    {
        const PdlScope pdl;
        ASSERT_EQ(act_q8_g32_bf16(ref_act.ptr, ref_act_codes.ptr, ref_act_scales.ptr, nullptr, kM,
                                  kK, stream.get()),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(ref_act_codes.ptr, ref_act_scales.ptr, ref_w_codes.ptr,
                                     ref_w_scales.ptr, ref_out.ptr, kM, kN, kK, stream.get()),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    const std::vector<__nv_bfloat16> h_ref_out = ref_out.download();
    EXPECT_EQ(std::memcmp(h_vmm_out.data(), h_ref_out.data(), kOutBytes), 0);

    float max_abs = 0.0F;
    for (const __nv_bfloat16 v : h_vmm_out) {
        const float f = __bfloat162float(v);
        ASSERT_TRUE(std::isfinite(f));
        max_abs = std::max(max_abs, std::fabs(f));
    }
    EXPECT_GT(max_abs, 1.0e-3F);
}

TEST(PdlGraphIntegrationGpuTest, W4A16ColdL2DeterminismUnderSanitizers) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    const int sm = device_sm_count();
    int dev_l2_bytes = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&dev_l2_bytes, cudaDevAttrL2CacheSize, 0), cudaSuccess);
    const uint64_t l2_arg =
        std::max<uint64_t>(static_cast<uint64_t>(dev_l2_bytes), 20ULL * 1024ULL * 1024ULL);
    L2Flush l2_flush(l2_arg);
    ASSERT_TRUE(l2_flush.valid());
    ASSERT_GT(l2_flush.bytes(), 32ULL * 1024ULL * 1024ULL);

    struct ColdCase {
        const char* label;
        int64_t m;
        int64_t n;
        int64_t k;
        bool expect_split_k;
    };
    constexpr std::array<ColdCase, 4U> kCases{{
        {"M1_ks1", 1LL, 256LL, 512LL, false},
        {"M8_ks1", 8LL, 256LL, 512LL, false},
        {"M1_splitk", 1LL, 256LL, 4096LL, true},
        {"M8_splitk", 8LL, 256LL, 4096LL, true},
    }};
    constexpr std::array<int, 3U> kIterSentinels = {0xA5, 0x5A, 0x3C};

    uint32_t rng = 0xC01D1234U;
    for (const ColdCase& c : kCases) {
        SCOPED_TRACE(c.label);
        const int ks = choose_w4a16_split_k(c.n, c.k, sm);
        const size_t scratch_bytes = w4a16_decode_scratch_bytes(c.m, c.n, c.k, sm);
        if (c.expect_split_k) {
            ASSERT_GT(ks, 1);
            ASSERT_GT(scratch_bytes, 0U);
        } else {
            ASSERT_EQ(ks, 1);
            ASSERT_EQ(scratch_bytes, 0U);
        }

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.m * c.k));
        for (__nv_bfloat16& v : h_x) {
            v = f32_to_bf16(rand_sym(rng, 0.30F));
        }
        const Int4WeightsHost w4 = make_int4_weights(c.n, c.k, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w_codes(w4.codes);
        const DevBuf<uint16_t> d_w_scales(w4.scales);
        DevBuf<__nv_bfloat16> d_out_plain(static_cast<size_t>(c.m * c.n));
        DevBuf<__nv_bfloat16> d_out_pdl(static_cast<size_t>(c.m * c.n));
        DevBuf<std::byte> d_scratch(scratch_bytes);

        std::vector<__nv_bfloat16> baseline;
        for (size_t iter = 0U; iter < kIterSentinels.size(); ++iter) {
            const int sentinel = kIterSentinels[iter];
            ASSERT_EQ(l2_flush.flush(stream.get()), cudaSuccess);
            d_out_plain.fill_sentinel(sentinel, stream.get());
            d_out_pdl.fill_sentinel(sentinel, stream.get());
            d_scratch.fill_sentinel(sentinel, stream.get());

            {
                const PdlScope pdl;
                ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w_codes.ptr, d_w_scales.ptr,
                                                 d_out_plain.ptr, c.m, c.n, c.k, sm, d_scratch.ptr,
                                                 scratch_bytes, stream.get()),
                          WARP_OK);
                ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w_codes.ptr, d_w_scales.ptr,
                                                 d_out_pdl.ptr, c.m, c.n, c.k, sm, d_scratch.ptr,
                                                 scratch_bytes, stream.get()),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            const std::vector<__nv_bfloat16> got_plain = d_out_plain.download();
            const std::vector<__nv_bfloat16> got_pdl = d_out_pdl.download();
            EXPECT_EQ(std::memcmp(got_plain.data(), got_pdl.data(), d_out_plain.bytes()), 0);

            if (iter == 0U) {
                baseline = got_plain;
                float max_abs = 0.0F;
                for (const __nv_bfloat16 v : baseline) {
                    const float f = __bfloat162float(v);
                    ASSERT_TRUE(std::isfinite(f));
                    max_abs = std::max(max_abs, std::fabs(f));
                }
                EXPECT_GT(max_abs, 1.0e-3F);
            } else {
                EXPECT_EQ(std::memcmp(got_plain.data(), baseline.data(), d_out_plain.bytes()), 0);
            }
        }
    }
}

__global__ void dynamic_smem_echo_kernel(const uint32_t* __restrict__ in,
                                         uint32_t* __restrict__ out, uint32_t count,
                                         uint32_t smem_words) {
    extern __shared__ uint32_t smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;

    for (uint32_t i = tid; i < smem_words; i += stride) {
        smem[i] = in[i % count] ^ (i * 0x9E3779B1U);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t far_idx = smem_words - 1U - tid;
        out[tid] = smem[tid] ^ smem[far_idx];
    }
}

__global__ void static_plus_dynamic_smem_kernel(const uint32_t* __restrict__ in,
                                                uint32_t* __restrict__ out, uint32_t count,
                                                uint32_t dyn_words) {
    constexpr uint32_t kStaticWords = (24U * 1024U) / sizeof(uint32_t);
    __shared__ uint32_t static_smem[kStaticWords];
    extern __shared__ uint32_t dyn_smem[];

    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;
    for (uint32_t i = tid; i < kStaticWords; i += stride) {
        static_smem[i] = in[i % count] ^ (i * 0x85EBCA6BU);
    }
    for (uint32_t i = tid; i < dyn_words; i += stride) {
        dyn_smem[i] = in[i % count] ^ (i * 0xC2B2AE35U);
    }
    __syncthreads();

    if (tid < count) {
        const uint32_t static_far = kStaticWords - 1U - tid;
        const uint32_t dyn_far = dyn_words - 1U - tid;
        out[tid] = static_smem[static_far] ^ dyn_smem[dyn_far];
    }
}

TEST(PdlGraphIntegrationGpuTest, DynamicSmemPreCaptureGuardrailAndGraphReplay) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr size_t kDynSmemBytes = 64U * 1024U;
    constexpr uint32_t kCount = 128U;
    constexpr uint32_t kSmemWords = static_cast<uint32_t>(kDynSmemBytes / sizeof(uint32_t));

    uint32_t rng = 0xD7A51E42U;
    std::vector<uint32_t> h_in(kCount);
    for (uint32_t& v : h_in) {
        v = xorshift32(rng);
    }

    const DevBuf<uint32_t> d_in(h_in);
    DevBuf<uint32_t> d_out(kCount);
    d_out.fill_sentinel(kSentinelByte);

    EXPECT_EQ(prepare_dynamic_smem(dynamic_smem_echo_kernel, kMaxDynamicSmemBytes + 16U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(prepare_dynamic_smem(static_cast<const void*>(nullptr), kDynSmemBytes),
              WARP_ERR_INVALID_ARG);

    // Unprepared > 48 KiB dynamic SMEM launch inside capture must fail cleanly.
    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    ASSERT_EQ(cudaStreamIsCapturing(stream.get(), &cap_status), cudaSuccess);
    ASSERT_EQ(cap_status, cudaStreamCaptureStatusActive);

    EXPECT_EQ(launch_pdl(dynamic_smem_echo_kernel, dim3(1U), dim3(kCount), kDynSmemBytes,
                         stream.get(), d_in.ptr, d_out.ptr, kCount, kSmemWords),
              WARP_ERR_INVALID_ARG);

    ScopedCudaGraph rejected_graph;
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), &rejected_graph.handle), cudaSuccess);
    ASSERT_NE(rejected_graph.handle, nullptr);

    const std::vector<uint32_t> untouched = d_out.download();
    const std::vector<std::byte> expected_sentinel(d_out.bytes(),
                                                   static_cast<std::byte>(kSentinelByte));
    EXPECT_EQ(std::memcmp(untouched.data(), expected_sentinel.data(), expected_sentinel.size()), 0);

    // Prepare outside capture, then capture and replay without any prior eager launch.
    ASSERT_EQ(prepare_dynamic_smem(dynamic_smem_echo_kernel, kDynSmemBytes), WARP_OK);
    ASSERT_EQ(prepare_dynamic_smem(dynamic_smem_echo_kernel, kDynSmemBytes), WARP_OK);

    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(launch_pdl(dynamic_smem_echo_kernel, dim3(1U), dim3(kCount), kDynSmemBytes,
                         stream.get(), d_in.ptr, d_out.ptr, kCount, kSmemWords),
              WARP_OK);
    ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
    ASSERT_NE(graph.handle, nullptr);

    ScopedCudaGraphExec graph_exec;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
    ASSERT_NE(graph_exec.handle, nullptr);

    d_out.fill_sentinel(0x5A, stream.get());
    ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    const std::vector<uint32_t> graph_out = d_out.download();

    d_out.fill_sentinel(kSentinelByte, stream.get());
    ASSERT_EQ(launch_pdl(dynamic_smem_echo_kernel, dim3(1U), dim3(kCount), kDynSmemBytes,
                         stream.get(), d_in.ptr, d_out.ptr, kCount, kSmemWords),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    const std::vector<uint32_t> eager_out = d_out.download();

    EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes()), 0);
    for (uint32_t i = 0U; i < kCount; ++i) {
        const uint32_t far_idx = kSmemWords - 1U - i;
        const uint32_t expected_val =
            (h_in[i] ^ (i * 0x9E3779B1U)) ^ (h_in[far_idx % kCount] ^ (far_idx * 0x9E3779B1U));
        EXPECT_EQ(eager_out[i], expected_val);
    }

    // Kernel with 24 KiB static + 32 KiB dynamic SMEM = 56 KiB (> 48 KiB total, dynamic <= 48 KiB).
    constexpr size_t kStaticBytes = 24U * 1024U;
    constexpr uint32_t kStaticWords = static_cast<uint32_t>(kStaticBytes / sizeof(uint32_t));
    constexpr size_t kSub48DynBytes = 32U * 1024U;
    constexpr uint32_t kSub48DynWords = static_cast<uint32_t>(kSub48DynBytes / sizeof(uint32_t));
    constexpr size_t kOverflowStaticPlusDyn = kMaxDynamicSmemBytes - (16U * 1024U);

    cudaFuncAttributes combined_attr{};
    ASSERT_EQ(cudaFuncGetAttributes(&combined_attr, static_plus_dynamic_smem_kernel), cudaSuccess);
    ASSERT_GE(combined_attr.sharedSizeBytes, kStaticBytes);
    ASSERT_LT(static_cast<size_t>(combined_attr.maxDynamicSharedSizeBytes), kSub48DynBytes);

    // static (24 KiB) + dynamic (83 KiB) > kMaxDynamicSmemBytes (99 KiB) must fail cleanly.
    EXPECT_EQ(prepare_dynamic_smem(static_plus_dynamic_smem_kernel, kOverflowStaticPlusDyn),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(prepare_dynamic_smem(static_plus_dynamic_smem_kernel, kSub48DynBytes), WARP_OK);
    d_out.fill_sentinel(kSentinelByte, stream.get());
    ASSERT_EQ(launch_pdl(static_plus_dynamic_smem_kernel, dim3(1U), dim3(kCount), kSub48DynBytes,
                         stream.get(), d_in.ptr, d_out.ptr, kCount, kSub48DynWords),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    const std::vector<uint32_t> combined_out = d_out.download();
    for (uint32_t i = 0U; i < kCount; ++i) {
        const uint32_t static_far = kStaticWords - 1U - i;
        const uint32_t dyn_far = kSub48DynWords - 1U - i;
        const uint32_t expected_val = (h_in[static_far % kCount] ^ (static_far * 0x85EBCA6BU)) ^
                                      (h_in[dyn_far % kCount] ^ (dyn_far * 0xC2B2AE35U));
        EXPECT_EQ(combined_out[i], expected_val);
    }
}

} // namespace
} // namespace warp::kernels
