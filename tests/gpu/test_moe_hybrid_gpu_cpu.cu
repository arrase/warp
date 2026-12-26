#include "vmm_test_helpers.cuh"
#include "warp.h"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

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
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr float kSentinelF32 = 1234.5F;
constexpr uint16_t kSentinelBf16Bits = 0x7E00U;
constexpr float kDefaultRouterEps = 1.0e-6F;
constexpr float kNvfp4FixedMidGs = 0.03125F;

constexpr int32_t kTopK = 8;
constexpr int64_t kInt4H = 2816LL;
constexpr int64_t kInt4I = 704LL;
constexpr int64_t kNvfp4H = 2048LL;
constexpr int64_t kNvfp4I = 512LL;

__global__ void fill_f32_kernel(float* dst, float val, size_t count) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx < count) {
        dst[idx] = val;
    }
}

__global__ void fill_u16_kernel(uint16_t* dst, uint16_t val, size_t count) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx < count) {
        dst[idx] = val;
    }
}

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    DevBuf() = default;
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
    DevBuf(DevBuf&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), count(std::exchange(other.count, 0U)) {}
    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) {
                (void)cudaFree(ptr);
            }
            ptr = std::exchange(other.ptr, nullptr);
            count = std::exchange(other.count, 0U);
        }
        return *this;
    }

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    }

    void upload_raw(const void* src, size_t nbytes) const {
        ASSERT_EQ(nbytes, bytes());
        if (nbytes == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpy(ptr, src, nbytes, cudaMemcpyHostToDevice), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(cudaMemcpy(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        return dst;
    }

    void fill_byte(int byte_val, cudaStream_t stream) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, bytes(), stream), cudaSuccess);
    }
};

void fill_dev_f32(const DevBuf<float>& buf, float val, cudaStream_t stream) {
    if (buf.count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks = static_cast<uint32_t>((buf.count + kThreads - 1U) / kThreads);
    fill_f32_kernel<<<blocks, kThreads, 0U, stream>>>(buf.ptr, val, buf.count);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_dev_bf16_bits(const DevBuf<__nv_bfloat16>& buf, uint16_t bits, cudaStream_t stream) {
    if (buf.count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks = static_cast<uint32_t>((buf.count + kThreads - 1U) / kThreads);
    fill_u16_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint16_t*>(buf.ptr), bits,
                                                      buf.count);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

template <typename T> struct MappedHostBuf {
    T* host_ptr = nullptr;
    T* dev_ptr = nullptr;
    size_t count = 0U;

    explicit MappedHostBuf(size_t n) : count(n) {
        if (n > 0U) {
            void* raw_host = nullptr;
            void* raw_dev = nullptr;
            EXPECT_EQ(cudaHostAlloc(&raw_host, n * sizeof(T), cudaHostAllocMapped), cudaSuccess);
            EXPECT_EQ(cudaHostGetDevicePointer(&raw_dev, raw_host, 0U), cudaSuccess);
            host_ptr = static_cast<T*>(raw_host);
            dev_ptr = static_cast<T*>(raw_dev);
        }
    }
    ~MappedHostBuf() {
        if (host_ptr != nullptr) {
            (void)cudaFreeHost(host_ptr);
        }
    }

    MappedHostBuf(const MappedHostBuf&) = delete;
    MappedHostBuf& operator=(const MappedHostBuf&) = delete;

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }
    [[nodiscard]] T* host() const noexcept { return host_ptr; }
    [[nodiscard]] T* dev() const noexcept { return dev_ptr; }

    void fill_byte(int byte_val) const {
        if (count > 0U) {
            std::memset(static_cast<void*>(host_ptr), byte_val, bytes());
        }
    }

    void fill_val(const T& val) const {
        if (count > 0U) {
            std::fill_n(host_ptr, count, val);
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

    [[nodiscard]] VmmStreamHandle vmm_handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(handle);
    }
};

struct ScopedEvent {
    cudaEvent_t handle = nullptr;
    explicit ScopedEvent(unsigned int flags = cudaEventDisableTiming) {
        EXPECT_EQ(cudaEventCreateWithFlags(&handle, flags), cudaSuccess);
    }
    ~ScopedEvent() {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
        }
    }
    ScopedEvent(const ScopedEvent&) = delete;
    ScopedEvent& operator=(const ScopedEvent&) = delete;
};

struct ProbeInfo {
    warp_prober_result_t raw{};
    std::vector<uint32_t> worker_cpu_ids;
};

[[nodiscard]] ProbeInfo probe_hardware_fast() {
    ProbeInfo info;
    warp_prober_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.device_index = 0;
    opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
    info.raw.struct_size = sizeof(info.raw);
    EXPECT_EQ(warp_prober_run(&opts, &info.raw), WARP_OK);

    const size_t n_workers =
        std::min<size_t>(info.raw.cpu_worker_count, static_cast<size_t>(WARP_PROBER_MAX_WORKERS));
    info.worker_cpu_ids.assign(info.raw.worker_cpu_ids, info.raw.worker_cpu_ids + n_workers);
    return info;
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

[[nodiscard]] double cosine_similarity_bf16_row(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                                int64_t len) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (int64_t i = 0LL; i < len; ++i) {
        const double va = static_cast<double>(__bfloat162float(a[i]));
        const double vb = static_cast<double>(__bfloat162float(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0;
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

[[nodiscard]] double rel_l2_error_bf16_row(const __nv_bfloat16* ref, const __nv_bfloat16* got,
                                           int64_t len) noexcept {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (int64_t i = 0LL; i < len; ++i) {
        const double vr = static_cast<double>(__bfloat162float(ref[i]));
        const double vg = static_cast<double>(__bfloat162float(got[i]));
        const double d = vg - vr;
        diff_sq += d * d;
        ref_sq += vr * vr;
    }
    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq / ref_sq);
}

[[nodiscard]] MoeLayerGeometry make_int4_geom(int32_t num_experts) noexcept {
    return MoeLayerGeometry{
        .hidden_size = kInt4H,
        .intermediate_size = kInt4I,
        .num_experts = num_experts,
        .top_k = kTopK,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

[[nodiscard]] MoeLayerGeometry make_nvfp4_geom(int32_t num_experts) noexcept {
    return MoeLayerGeometry{
        .hidden_size = kNvfp4H,
        .intermediate_size = kNvfp4I,
        .num_experts = num_experts,
        .top_k = kTopK,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

[[nodiscard]] MoeBlobLayoutSpec make_blob_layout_spec(const MoeLayerGeometry& geom) noexcept {
    return MoeBlobLayoutSpec{
        .codec = geom.codec,
        .activation = geom.activation,
        .router_policy = geom.router_policy,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(geom.num_experts),
        .top_k = static_cast<uint32_t>(geom.top_k),
        .hidden_size = static_cast<uint32_t>(geom.hidden_size),
        .intermediate_size = static_cast<uint32_t>(geom.intermediate_size),
        .norm_topk_prob = geom.norm_topk_prob,
    };
}

[[nodiscard]] std::vector<__nv_bfloat16> make_bf16_input(int64_t m, int64_t hidden, uint32_t& rng,
                                                         float scale = 0.35F) {
    std::vector<__nv_bfloat16> x(static_cast<size_t>(m * hidden));
    for (__nv_bfloat16& v : x) {
        v = __float2bfloat16_rn(rand_sym(rng, scale));
    }
    return x;
}

void fill_int4_matrix(uint8_t* codes, uint16_t* scales, int64_t n, int64_t k, uint32_t& rng) {
    const int64_t k_groups = k / 32LL;
    const size_t code_u32_count = static_cast<size_t>((n * (k / 2LL)) / 4LL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    for (int64_t row = 0LL; row < n; ++row) {
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const float sc = rand_pos(rng, 0.0012F, 0.0055F);
            scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))] = f32_to_f16_bits(sc);
        }
    }
}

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

void fill_packed_nvfp4_plane(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                             uint32_t& rng) {
    const size_t code_u32_count = static_cast<size_t>((rows * (cols / 2ULL)) / 4ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes_dst);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const uint64_t scale_bytes = warp::warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, kNvfp4ScalePad, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / static_cast<uint64_t>(kNvfp4GroupSize);
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            scales_dst[warp::warp_nvfp4_scale_index(r, kg, cols)] =
                static_cast<uint8_t>(0x24U + (xorshift32(rng) % 21U));
        }
    }
}

void fill_nvfp4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    fill_packed_nvfp4_plane(blob + layout.planes.gate_codes_offset,
                            blob + layout.planes.gate_scales_offset, layout.intermediate_size,
                            layout.hidden_size, rng);
    fill_packed_nvfp4_plane(blob + layout.planes.up_codes_offset,
                            blob + layout.planes.up_scales_offset, layout.intermediate_size,
                            layout.hidden_size, rng);
    fill_packed_nvfp4_plane(blob + layout.planes.down_codes_offset,
                            blob + layout.planes.down_scales_offset, layout.hidden_size,
                            layout.intermediate_size, rng);
}

[[nodiscard]] std::vector<float> make_nvfp4_expert_scales(int32_t num_experts, int64_t hidden_size,
                                                          int64_t intermediate_size,
                                                          uint32_t& rng) {
    std::vector<float> scales(static_cast<size_t>(num_experts) * 3U);
    const float h_norm = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    const float i_norm = 1.0F / std::sqrt(static_cast<float>(intermediate_size));
    for (int32_t e = 0; e < num_experts; ++e) {
        const float sg = rand_pos(rng, 1.5F * h_norm, 3.5F * h_norm);
        const float su = rand_pos(rng, 6.0F * h_norm, 14.0F * h_norm);
        const float sd = rand_pos(rng, 0.4F * i_norm, 1.4F * i_norm);
        scales[static_cast<size_t>((e * 3) + 0)] = sg;
        scales[static_cast<size_t>((e * 3) + 1)] = su;
        scales[static_cast<size_t>((e * 3) + 2)] = sd;
    }
    return scales;
}

struct RoutingData {
    std::vector<int32_t> indices;
    std::vector<float> weights;
};

[[nodiscard]] RoutingData make_explicit_cold_routing(const std::vector<int32_t>& hot_experts,
                                                     const std::vector<int32_t>& cold_experts,
                                                     const std::vector<int32_t>& cold_counts,
                                                     uint32_t& rng) {
    const auto m = static_cast<int64_t>(cold_counts.size());
    RoutingData rt;
    rt.indices.resize(static_cast<size_t>(m * kTopK));
    rt.weights.resize(static_cast<size_t>(m * kTopK));

    for (int64_t t = 0LL; t < m; ++t) {
        const int32_t n_cold = cold_counts[static_cast<size_t>(t)];
        const int32_t n_hot = kTopK - n_cold;
        EXPECT_GE(n_cold, 0);
        EXPECT_LE(n_cold, kTopK);
        EXPECT_LE(static_cast<size_t>(n_hot), hot_experts.size());
        EXPECT_LE(static_cast<size_t>(n_cold), cold_experts.size());

        std::array<int32_t, kTopK> picked{};
        const size_t hot_start = (static_cast<size_t>(t) * 3U) % hot_experts.size();
        const size_t cold_start = (static_cast<size_t>(t) * 2U) % cold_experts.size();
        for (int32_t i = 0; i < n_hot; ++i) {
            picked[static_cast<size_t>(i)] =
                hot_experts[(hot_start + static_cast<size_t>(i)) % hot_experts.size()];
        }
        for (int32_t i = 0; i < n_cold; ++i) {
            picked[static_cast<size_t>(n_hot + i)] =
                cold_experts[(cold_start + static_cast<size_t>(i)) % cold_experts.size()];
        }

        // Deterministic Fisher-Yates shuffle so cold experts occupy arbitrary top-8 slots.
        for (int32_t s = kTopK - 1; s > 0; --s) {
            const auto j = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(s + 1));
            std::swap(picked[static_cast<size_t>(s)], picked[static_cast<size_t>(j)]);
        }

        float w_sum = 0.0F;
        const size_t row_base = static_cast<size_t>(t * kTopK);
        for (int32_t s = 0; s < kTopK; ++s) {
            const float w = rand_pos(rng, 0.1F, 1.0F);
            rt.indices[row_base + static_cast<size_t>(s)] = picked[static_cast<size_t>(s)];
            rt.weights[row_base + static_cast<size_t>(s)] = w;
            w_sum += w;
        }
        for (int32_t s = 0; s < kTopK; ++s) {
            rt.weights[row_base + static_cast<size_t>(s)] /= w_sum;
        }
    }
    return rt;
}

// Holds real CudaPinned host experts + real VMM VA_MoE hot-slot arena + device slot table.
// Member declaration order matches strict reverse teardown order (moe_arena -> reservoir ->
// stream registrations -> quiescer -> streams).
struct HybridTestEnv {
    MoeLayerGeometry geom{};
    MoeExpertBlobLayout blob_layout{};
    PinnedWarpArena pinned_experts;
    std::vector<float> h_nvfp4_scales;
    DevBuf<float> d_nvfp4_scales;

    ScopedStream compute_stream;
    ScopedStream copy_stream;
    std::unique_ptr<StreamQuiescer> quiescer;
    std::unique_ptr<vmm_test::ScopedStreamRegistration> reg_compute;
    std::unique_ptr<vmm_test::ScopedStreamRegistration> reg_copy;
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    DevBuf<int32_t> d_expert_slot;
    std::unique_ptr<MoeArena> moe_arena;

    std::vector<int32_t> hot_experts;
    std::vector<int32_t> cold_experts;

    [[nodiscard]] const uint8_t* va_moe_base() const noexcept {
        return reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(moe_arena->virtual_arena().base_va()));
    }

    [[nodiscard]] CpuMoeLayerView cpu_layer_view() const noexcept {
        return CpuMoeLayerView{
            .layout = blob_layout,
            .host_experts_base = moe_arena->host_expert_ptr(0U, 0U),
            .host_experts_scales = h_nvfp4_scales.empty() ? nullptr : h_nvfp4_scales.data(),
        };
    }

    void init(const MoeLayerGeometry& g, size_t initial_pages, const VmmDriverOps& vmm_ops,
              PinnedHostMemory& pinned_mgr, uint32_t& rng) {
        geom = g;
        const bool is_int4 = (geom.codec == WarpCodec::INT4_SYM_G32);

        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        blob_layout = *lay_res.value;

        auto arena_res = PinnedWarpArena::allocate_unregistered(
            static_cast<size_t>(blob_layout.total_experts_bytes), pinned_mgr);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        pinned_experts = std::move(*arena_res.value);

        auto* host_raw = reinterpret_cast<uint8_t*>(pinned_experts.data());
        for (uint32_t e = 0U; e < blob_layout.num_experts; ++e) {
            uint8_t* blob = host_raw + (static_cast<size_t>(e) *
                                        static_cast<size_t>(blob_layout.blob_stride_bytes));
            if (is_int4) {
                fill_int4_expert_blob(blob, blob_layout, rng);
            } else {
                fill_nvfp4_expert_blob(blob, blob_layout, rng);
            }
        }
        auto reg_res = pinned_experts.register_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(reg_res.ok()) << reg_res.error;
        ASSERT_TRUE(pinned_experts.is_registered());

        if (!is_int4) {
            h_nvfp4_scales = make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size,
                                                      geom.intermediate_size, rng);
            for (int32_t e = 0; e < geom.num_experts; ++e) {
                const float sg = h_nvfp4_scales[static_cast<size_t>((e * 3) + 0)];
                const float su = h_nvfp4_scales[static_cast<size_t>((e * 3) + 1)];
                const float sd = h_nvfp4_scales[static_cast<size_t>((e * 3) + 2)];
                ASSERT_NE(sg, su);
                ASSERT_NE(su, sd);
                ASSERT_NE(sg, sd);
            }
            d_nvfp4_scales = DevBuf<float>(h_nvfp4_scales);
        }

        quiescer = std::make_unique<StreamQuiescer>(vmm_ops);
        reg_compute = std::make_unique<vmm_test::ScopedStreamRegistration>(
            *quiescer, compute_stream.vmm_handle());
        reg_copy = std::make_unique<vmm_test::ScopedStreamRegistration>(*quiescer,
                                                                        copy_stream.vmm_handle());
        ASSERT_EQ(reg_compute->register_now(), WARP_OK);
        ASSERT_EQ(reg_copy->register_now(), WARP_OK);

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = initial_pages + 2U; // +1 Zero-Page + 1 spare
        res_cfg.init_stream = compute_stream.vmm_handle();
        auto res_out = PhysicalPageReservoir::create(vmm_ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir = std::move(*res_out.value);

        d_expert_slot = DevBuf<int32_t>(static_cast<size_t>(geom.num_experts));
        d_expert_slot.fill_byte(kSentinelByte, compute_stream.handle);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 1U;
        moe_cfg.num_experts = static_cast<uint32_t>(geom.num_experts);
        moe_cfg.blob_stride_bytes = blob_layout.blob_stride_bytes;
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        moe_cfg.host_experts_base = pinned_experts.data();
        moe_cfg.host_experts_bytes = pinned_experts.size();
        moe_cfg.d_expert_slot_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(d_expert_slot.ptr));
        moe_cfg.min_pages = 1U;
        moe_cfg.max_pages = initial_pages;
        moe_cfg.default_compute_stream = compute_stream.vmm_handle();
        moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

        auto moe_out = MoeArena::create(*reservoir, *quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        moe_arena = std::move(*moe_out.value);

        std::vector<float> profile(static_cast<size_t>(geom.num_experts));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            profile[static_cast<size_t>(e)] = static_cast<float>(geom.num_experts - e) * 10.0F;
        }
        ASSERT_EQ(moe_arena->seed_from_profile(profile, initial_pages, copy_stream.vmm_handle(),
                                               compute_stream.vmm_handle()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(copy_stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

        const std::vector<int32_t> slot_table = moe_arena->snapshot_slot_table();
        ASSERT_EQ(d_expert_slot.download(), slot_table);

        hot_experts.clear();
        cold_experts.clear();
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            if (slot_table[static_cast<size_t>(e)] >= 0) {
                hot_experts.push_back(e);
            } else {
                cold_experts.push_back(e);
            }
        }
        ASSERT_EQ(hot_experts.size(), moe_arena->stats().hot_expert_count);
        ASSERT_EQ(hot_experts.size() + cold_experts.size(), static_cast<size_t>(geom.num_experts));
    }
};

struct HybridStepResult {
    std::vector<__nv_bfloat16> out_e1;
    std::vector<__nv_bfloat16> out_e2;
    std::vector<float> y_gpu_f32;
    std::vector<float> y_cpu_f32;
    CpuColdWorklist worklist{};
};

void dispatch_gpu_layer_f32(const HybridTestEnv& env, const MoeDispatchCalibration& cal,
                            const __nv_bfloat16* d_x, const int32_t* d_idx, const float* d_w,
                            int64_t m, void* d_scratch, size_t scratch_bytes,
                            CpuColdWorklist* d_worklist, cudaEvent_t ev_cold_ready,
                            float* d_y_gpu_f32, cudaStream_t stream) {
    const PdlScope pdl;
    if (env.geom.codec == WarpCodec::INT4_SYM_G32) {
        const MoeInt4DispatchParams dp{
            .x_bf16 = d_x,
            .topk_indices = d_idx,
            .topk_weights = d_w,
            .weights = make_moe_int4_expert_weights(env.blob_layout, env.va_moe_base(),
                                                    env.d_expert_slot.ptr),
            .d_tma_table = nullptr,
            .tma_indexed_by_expert = false,
            .m = m,
            .geom = env.geom,
            .cal = cal,
            .scratch = d_scratch,
            .scratch_bytes = scratch_bytes,
            .d_online_counts = nullptr,
            .d_pinned_cold_worklist = d_worklist,
            .ev_cold_worklist_ready = ev_cold_ready,
        };
        ASSERT_EQ(moe_int4_dispatch_layer_f32(dp, d_y_gpu_f32, stream), WARP_OK);
    } else {
        const MoeNvfp4DispatchParams dp{
            .x_bf16 = d_x,
            .topk_indices = d_idx,
            .topk_weights = d_w,
            .experts = make_moe_nvfp4_expert_table(env.blob_layout, env.va_moe_base(),
                                                   env.d_expert_slot.ptr, env.d_nvfp4_scales.ptr),
            .m = m,
            .geom = env.geom,
            .cal = cal,
            .scratch = d_scratch,
            .scratch_bytes = scratch_bytes,
            .fixed_mid_global_scale = kNvfp4FixedMidGs,
            .d_online_counts = nullptr,
            .d_pinned_cold_worklist = d_worklist,
            .ev_cold_worklist_ready = ev_cold_ready,
        };
        ASSERT_EQ(moe_nvfp4_dispatch_layer_f32(dp, d_y_gpu_f32, stream), WARP_OK);
    }
}

void run_gpu_100pct_reference(const HybridTestEnv& env, const DevBuf<uint8_t>& d_all_blobs,
                              const MoeDispatchCalibration& cal, const __nv_bfloat16* d_x,
                              const int32_t* d_idx, const float* d_w, int64_t m,
                              const DevBuf<uint8_t>& d_scratch,
                              const DevBuf<__nv_bfloat16>& d_ref_bf16, cudaStream_t stream) {
    d_scratch.fill_byte(kSentinelByte, stream);
    fill_dev_bf16_bits(d_ref_bf16, kSentinelBf16Bits, stream);
    {
        const PdlScope pdl;
        if (env.geom.codec == WarpCodec::INT4_SYM_G32) {
            const MoeInt4DispatchParams dp{
                .x_bf16 = d_x,
                .topk_indices = d_idx,
                .topk_weights = d_w,
                .weights = make_moe_int4_expert_weights(env.blob_layout, d_all_blobs.ptr),
                .d_tma_table = nullptr,
                .tma_indexed_by_expert = false,
                .m = m,
                .geom = env.geom,
                .cal = cal,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes(),
            };
            ASSERT_EQ(moe_int4_dispatch_layer_bf16(dp, d_ref_bf16.ptr, stream), WARP_OK);
        } else {
            const MoeNvfp4DispatchParams dp{
                .x_bf16 = d_x,
                .topk_indices = d_idx,
                .topk_weights = d_w,
                .experts = make_moe_nvfp4_expert_table(env.blob_layout, d_all_blobs.ptr, nullptr,
                                                       env.d_nvfp4_scales.ptr),
                .m = m,
                .geom = env.geom,
                .cal = cal,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes(),
                .fixed_mid_global_scale = kNvfp4FixedMidGs,
            };
            ASSERT_EQ(moe_nvfp4_dispatch_layer_bf16(dp, d_ref_bf16.ptr, stream), WARP_OK);
        }
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
}

[[nodiscard]] size_t dispatch_scratch_bytes_for(const MoeLayerGeometry& geom, int64_t m,
                                                const MoeDispatchCalibration& cal) noexcept {
    if (geom.codec == WarpCodec::INT4_SYM_G32) {
        return moe_int4_dispatch_scratch_layout(m, geom, cal).total_bytes;
    }
    return moe_nvfp4_dispatch_scratch_layout(m, geom, cal, kNvfp4FixedMidGs).total_bytes;
}

void run_overlapped_hybrid_parity_suite(const MoeLayerGeometry& geom, size_t initial_pages,
                                        size_t expected_hot, uint32_t seed) {
    const bool is_int4 = (geom.codec == WarpCodec::INT4_SYM_G32);
    SCOPED_TRACE(is_int4 ? "INT4_SYM_G32 GeGLU hybrid parity"
                         : "NVFP4_PLANES SwiGLU hybrid parity");

    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    const ProbeInfo probe = probe_hardware_fast();
    ASSERT_GT(probe.raw.sm_count, 0U);
    ASSERT_FALSE(probe.worker_cpu_ids.empty());

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps vmm_ops = *ops_out.value;

    PinnedHostMemory& pinned_mgr = PinnedHostMemory::global(probe.raw.max_pinned_ram_budget_bytes);
    uint32_t rng = seed;

    HybridTestEnv env;
    env.init(geom, initial_pages, vmm_ops, pinned_mgr, rng);
    ASSERT_EQ(env.hot_experts.size(), expected_hot);
    ASSERT_GE(env.hot_experts.size(), static_cast<size_t>(kTopK));
    ASSERT_GE(env.cold_experts.size(), static_cast<size_t>(kTopK));

    if (is_int4) {
        EXPECT_EQ(env.blob_layout.planes.down_codes_bytes, static_cast<uint64_t>(kInt4H) * 352ULL);
        EXPECT_EQ(env.blob_layout.tail_pad_bytes, 1024ULL);
    } else {
        EXPECT_EQ(env.blob_layout.planes.gate_scales_bytes,
                  warp::warp_nvfp4_scale_bytes(static_cast<uint64_t>(kNvfp4I),
                                               static_cast<uint64_t>(kNvfp4H)));
        EXPECT_EQ(env.blob_layout.planes.down_scales_bytes,
                  warp::warp_nvfp4_scale_bytes(static_cast<uint64_t>(kNvfp4H),
                                               static_cast<uint64_t>(kNvfp4I)));
    }

    // 100% GPU resident copy of the exact same SoA weights for clean parity oracle.
    DevBuf<uint8_t> d_all_blobs(static_cast<size_t>(env.blob_layout.total_experts_bytes));
    d_all_blobs.upload_raw(env.pinned_experts.data(), d_all_blobs.bytes());

    const MoeDispatchCalibration cal =
        default_moe_dispatch_calibration(static_cast<int>(probe.raw.sm_count));
    const CpuMoeLayerView layer_view = env.cpu_layer_view();
    ASSERT_NE(layer_view.host_experts_base, nullptr);

    ExpertPool expert_pool(CpuMoeConfig{
        .worker_cpu_ids = probe.worker_cpu_ids,
        .isa_override = std::nullopt,
        .lazy_start = true,
        .spin_us = 200U,
    });
    ASSERT_EQ(expert_pool.ensure_started(), WARP_OK);

    constexpr int64_t kMaxM = 16LL;
    const auto max_elems = static_cast<size_t>(kMaxM * geom.hidden_size);
    const size_t max_scratch_bytes = dispatch_scratch_bytes_for(geom, kMaxM, cal);
    ASSERT_GT(max_scratch_bytes, 0U);

    DevBuf<uint8_t> d_scratch(max_scratch_bytes);
    DevBuf<float> d_y_gpu_f32(max_elems);
    DevBuf<float> d_y_cpu_f32(max_elems);
    DevBuf<__nv_bfloat16> d_out_e1_bf16(max_elems);
    DevBuf<__nv_bfloat16> d_out_e2_bf16(max_elems);
    DevBuf<__nv_bfloat16> d_ref_gpu_bf16(max_elems);

    MappedHostBuf<uint16_t> h_x_bf16(max_elems);
    MappedHostBuf<float> h_y_cpu_f32(max_elems);
    MappedHostBuf<CpuColdWorklist> h_worklist(1U);
    ScopedEvent ev_cold_ready(cudaEventDisableTiming);

    auto execute_overlapped_step = [&](const DevBuf<__nv_bfloat16>& d_x,
                                       const DevBuf<int32_t>& d_idx, const DevBuf<float>& d_w,
                                       int64_t m, HybridStepResult& res) {
        const auto m_elems = static_cast<size_t>(m * geom.hidden_size);
        const size_t sc_bytes = dispatch_scratch_bytes_for(geom, m, cal);
        ASSERT_GT(sc_bytes, 0U);
        ASSERT_LE(sc_bytes, d_scratch.bytes());

        // Sentinel pre-fill on every GPU & host output/scratch buffer before launching.
        d_scratch.fill_byte(kSentinelByte, env.compute_stream.handle);
        fill_dev_f32(d_y_gpu_f32, kSentinelF32, env.compute_stream.handle);
        fill_dev_f32(d_y_cpu_f32, kSentinelF32, env.compute_stream.handle);
        fill_dev_bf16_bits(d_out_e1_bf16, kSentinelBf16Bits, env.compute_stream.handle);
        fill_dev_bf16_bits(d_out_e2_bf16, kSentinelBf16Bits, env.compute_stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);

        h_x_bf16.fill_val(kSentinelBf16Bits);
        h_y_cpu_f32.fill_val(kSentinelF32);
        h_worklist.fill_byte(kSentinelByte);

        // 1. D2H activations + GPU dispatch with ev_cold_worklist_ready (overlaps GPU moe_tile).
        ASSERT_EQ(cudaMemcpyAsync(h_x_bf16.host(), d_x.ptr, m_elems * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, env.compute_stream.handle),
                  cudaSuccess);
        dispatch_gpu_layer_f32(env, cal, d_x.ptr, d_idx.ptr, d_w.ptr, m, d_scratch.ptr, sc_bytes,
                               h_worklist.dev(), ev_cold_ready.handle, d_y_gpu_f32.ptr,
                               env.compute_stream.handle);

        // 2. Host waits on cold worklist ready and executes cold experts concurrently with GPU.
        ASSERT_EQ(cudaEventSynchronize(ev_cold_ready.handle), cudaSuccess);
        ASSERT_EQ(expert_pool.execute_layer(*h_worklist.host(), h_x_bf16.host(), layer_view,
                                            h_y_cpu_f32.host()),
                  WARP_OK);

        // 3. Merge via BOTH (E1) explicit H2D + merge AND (E2) direct pinned-host UVA merge.
        ASSERT_EQ(cudaMemcpyAsync(d_y_cpu_f32.ptr, h_y_cpu_f32.host(), m_elems * sizeof(float),
                                  cudaMemcpyHostToDevice, env.compute_stream.handle),
                  cudaSuccess);
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_merge_gpu_cpu_f32_to_bf16(d_y_gpu_f32.ptr, d_y_cpu_f32.ptr,
                                                    d_out_e1_bf16.ptr, m, geom.hidden_size,
                                                    env.compute_stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_merge_gpu_cpu_f32_to_bf16(d_y_gpu_f32.ptr, h_y_cpu_f32.dev(),
                                                    d_out_e2_bf16.ptr, m, geom.hidden_size,
                                                    env.compute_stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);

        res.out_e1.resize(m_elems);
        res.out_e2.resize(m_elems);
        res.y_gpu_f32.resize(m_elems);
        res.y_cpu_f32.assign(h_y_cpu_f32.host(), h_y_cpu_f32.host() + m_elems);
        ASSERT_EQ(cudaMemcpy(res.out_e1.data(), d_out_e1_bf16.ptr, m_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(res.out_e2.data(), d_out_e2_bf16.ptr, m_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(res.y_gpu_f32.data(), d_y_gpu_f32.ptr, m_elems * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        std::memcpy(&res.worklist, h_worklist.host(), sizeof(CpuColdWorklist));
    };

    // ---- 1. Parity across M in {1, 2, 4, 8, 16} with 0/8, 3/8, and 8/8 cold tokens ----
    struct BatchCase {
        std::string label;
        std::vector<int32_t> cold_counts;
    };
    const std::vector<BatchCase> cases = {
        {"M=1_cold0", {0}},
        {"M=1_cold3", {3}},
        {"M=1_cold8", {8}},
        {"M=2_cold0_cold8", {0, 8}},
        {"M=2_cold3_cold3", {3, 3}},
        {"M=4_mixed", {0, 3, 8, 3}},
        {"M=8_mixed", {0, 3, 8, 3, 5, 0, 8, 2}},
        {"M=16_mixed", {0, 3, 8, 3, 5, 0, 8, 2, 1, 4, 6, 7, 0, 3, 8, 5}},
    };

    for (const BatchCase& bc : cases) {
        const auto m = static_cast<int64_t>(bc.cold_counts.size());
        SCOPED_TRACE(bc.label);

        const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, geom.hidden_size, rng);
        const RoutingData rt =
            make_explicit_cold_routing(env.hot_experts, env.cold_experts, bc.cold_counts, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        HybridStepResult hyb;
        execute_overlapped_step(d_x, d_idx, d_w, m, hyb);

        // E1 (explicit H2D) and E2 (pinned-host UVA zero-copy) must be bit-exact identical.
        ASSERT_EQ(std::memcmp(hyb.out_e1.data(), hyb.out_e2.data(),
                              hyb.out_e1.size() * sizeof(__nv_bfloat16)),
                  0);

        // 100% GPU moe_tile reference on exact same SoA weights.
        run_gpu_100pct_reference(env, d_all_blobs, cal, d_x.ptr, d_idx.ptr, d_w.ptr, m, d_scratch,
                                 d_ref_gpu_bf16, env.compute_stream.handle);
        const auto m_elems = static_cast<size_t>(m * geom.hidden_size);
        std::vector<__nv_bfloat16> ref_gpu(m_elems);
        ASSERT_EQ(cudaMemcpy(ref_gpu.data(), d_ref_gpu_bf16.ptr, m_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        for (int64_t t = 0LL; t < m; ++t) {
            const size_t off = static_cast<size_t>(t * geom.hidden_size);
            const int32_t n_cold = bc.cold_counts[static_cast<size_t>(t)];
            if (n_cold == 0) {
                for (int64_t c = 0LL; c < geom.hidden_size; ++c) {
                    ASSERT_EQ(hyb.y_cpu_f32[off + static_cast<size_t>(c)], 0.0F);
                }
                EXPECT_EQ(
                    std::memcmp(hyb.out_e1.data() + off, ref_gpu.data() + off,
                                static_cast<size_t>(geom.hidden_size) * sizeof(__nv_bfloat16)),
                    0)
                    << "0/8 cold token " << t << " should match 100% GPU bit-exact";
            }
            if (n_cold == kTopK) {
                for (int64_t c = 0LL; c < geom.hidden_size; ++c) {
                    ASSERT_EQ(hyb.y_gpu_f32[off + static_cast<size_t>(c)], 0.0F);
                }
            }

            const double cos_sim = cosine_similarity_bf16_row(
                ref_gpu.data() + off, hyb.out_e1.data() + off, geom.hidden_size);
            const double rel_l2 = rel_l2_error_bf16_row(ref_gpu.data() + off,
                                                        hyb.out_e1.data() + off, geom.hidden_size);
            EXPECT_GT(cos_sim, 0.9999)
                << bc.label << " token=" << t << " cold=" << n_cold << "/8 rel_l2=" << rel_l2;
            EXPECT_LT(rel_l2, 0.015)
                << bc.label << " token=" << t << " cold=" << n_cold << "/8 cos=" << cos_sim;
        }
    }

    // ---- 2. Bit-exact --repeat 2 determinism at M = 8 and M = 16 ----
    for (const int64_t rep_m : {8LL, 16LL}) {
        SCOPED_TRACE(::testing::Message() << "repeat2 M=" << rep_m);
        std::vector<int32_t> cold_counts(static_cast<size_t>(rep_m));
        for (int64_t t = 0LL; t < rep_m; ++t) {
            constexpr std::array<int32_t, 4U> kPattern = {0, 3, 8, 5};
            cold_counts[static_cast<size_t>(t)] = kPattern[static_cast<size_t>(t % 4LL)];
        }
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(rep_m, geom.hidden_size, rng);
        const RoutingData rt =
            make_explicit_cold_routing(env.hot_experts, env.cold_experts, cold_counts, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        HybridStepResult r1;
        HybridStepResult r2;
        execute_overlapped_step(d_x, d_idx, d_w, rep_m, r1);
        execute_overlapped_step(d_x, d_idx, d_w, rep_m, r2);

        EXPECT_EQ(std::memcmp(r1.out_e1.data(), r2.out_e1.data(),
                              r1.out_e1.size() * sizeof(__nv_bfloat16)),
                  0);
        EXPECT_EQ(std::memcmp(r1.out_e2.data(), r2.out_e2.data(),
                              r1.out_e2.size() * sizeof(__nv_bfloat16)),
                  0);
        EXPECT_EQ(std::memcmp(r1.y_cpu_f32.data(), r2.y_cpu_f32.data(),
                              r1.y_cpu_f32.size() * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(r1.y_gpu_f32.data(), r2.y_gpu_f32.data(),
                              r1.y_gpu_f32.size() * sizeof(float)),
                  0);
    }

    // ---- 3. NT = 1 vs NT = 8 bit-exact invariance on row 0 (3/8 cold and 8/8 cold) ----
    for (const int32_t tok0_cold : {3, 8}) {
        SCOPED_TRACE(::testing::Message() << "NT=1 vs NT=8 invariance tok0_cold=" << tok0_cold);
        const std::vector<int32_t> cold8 = {tok0_cold, 3, 8, 3, 5, 0, 8, 3};
        const std::vector<__nv_bfloat16> h_x8 = make_bf16_input(8LL, geom.hidden_size, rng);
        const RoutingData rt8 =
            make_explicit_cold_routing(env.hot_experts, env.cold_experts, cold8, rng);

        const std::vector<__nv_bfloat16> h_x1(
            h_x8.begin(), h_x8.begin() + static_cast<ptrdiff_t>(geom.hidden_size));
        const std::vector<int32_t> idx1(rt8.indices.begin(), rt8.indices.begin() + kTopK);
        const std::vector<float> w1(rt8.weights.begin(), rt8.weights.begin() + kTopK);

        const DevBuf<__nv_bfloat16> d_x1(h_x1);
        const DevBuf<int32_t> d_idx1(idx1);
        const DevBuf<float> d_w1(w1);

        const DevBuf<__nv_bfloat16> d_x8(h_x8);
        const DevBuf<int32_t> d_idx8(rt8.indices);
        const DevBuf<float> d_w8(rt8.weights);

        HybridStepResult r_nt1;
        HybridStepResult r_nt8;
        execute_overlapped_step(d_x1, d_idx1, d_w1, 1LL, r_nt1);
        execute_overlapped_step(d_x8, d_idx8, d_w8, 8LL, r_nt8);

        const auto row_elems = static_cast<size_t>(geom.hidden_size);
        EXPECT_EQ(
            std::memcmp(r_nt1.y_cpu_f32.data(), r_nt8.y_cpu_f32.data(), row_elems * sizeof(float)),
            0);
        EXPECT_EQ(
            std::memcmp(r_nt1.y_gpu_f32.data(), r_nt8.y_gpu_f32.data(), row_elems * sizeof(float)),
            0);
        EXPECT_EQ(std::memcmp(r_nt1.out_e1.data(), r_nt8.out_e1.data(),
                              row_elems * sizeof(__nv_bfloat16)),
                  0);
        EXPECT_EQ(std::memcmp(r_nt1.out_e2.data(), r_nt8.out_e2.data(),
                              row_elems * sizeof(__nv_bfloat16)),
                  0);
    }

    expert_pool.quiesce();
}

// =========================================================================
// Test 1: INT4_SYM_G32 (GeGLU, H=2816, I=704, 11 hot / 9 cold)
// Overlapped GPU + CPU Hybrid Parity, E1==E2, --repeat 2, NT=1 vs NT=8.
// =========================================================================
TEST(MoeHybridGpuCpuTest, Int4SymG32OverlappedHybridParityAndDeterminism) {
    // 18 VMM pages (36 MiB) -> 11 hot slots; E = 20 -> 11 hot / 9 cold.
    run_overlapped_hybrid_parity_suite(make_int4_geom(20), 18U, 11U, 0x15140001U);
}

// =========================================================================
// Test 2: NVFP4_PLANES (SwiGLU + experts.scales, H=2048, I=512, 8 hot / 12 cold)
// Overlapped GPU + CPU Hybrid Parity, E1==E2, --repeat 2, NT=1 vs NT=8.
// =========================================================================
TEST(MoeHybridGpuCpuTest, Nvfp4PlanesOverlappedHybridParityAndDeterminism) {
    // 7 VMM pages (14 MiB) -> 8 hot slots; E = 20 -> 8 hot / 12 cold (40% hot).
    run_overlapped_hybrid_parity_suite(make_nvfp4_geom(20), 7U, 8U, 0x15F40002U);
}

// =========================================================================
// Test 3: Negative Control — illegal scale_ue4m3 = 0x7F in cold NVFP4 expert
// on host RAM returns WARP_ERR_INVALID_ARG cleanly without crashing or
// corrupting GPU state.
// =========================================================================
TEST(MoeHybridGpuCpuTest, NegativeIllegalNvfp4ScaleOnColdExpertRejectedCleanly) {
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    const ProbeInfo probe = probe_hardware_fast();
    ASSERT_GT(probe.raw.sm_count, 0U);
    ASSERT_FALSE(probe.worker_cpu_ids.empty());

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps vmm_ops = *ops_out.value;

    PinnedHostMemory& pinned_mgr = PinnedHostMemory::global(probe.raw.max_pinned_ram_budget_bytes);
    uint32_t rng = 0x15BAD07FU;

    const MoeLayerGeometry geom = make_nvfp4_geom(20);
    HybridTestEnv env;
    env.init(geom, 7U, vmm_ops, pinned_mgr, rng);
    ASSERT_EQ(env.hot_experts.size(), 8U);
    ASSERT_EQ(env.cold_experts.size(), 12U);

    DevBuf<uint8_t> d_all_blobs(static_cast<size_t>(env.blob_layout.total_experts_bytes));
    d_all_blobs.upload_raw(env.pinned_experts.data(), d_all_blobs.bytes());

    const MoeDispatchCalibration cal =
        default_moe_dispatch_calibration(static_cast<int>(probe.raw.sm_count));
    const CpuMoeLayerView layer_view = env.cpu_layer_view();

    ExpertPool expert_pool(CpuMoeConfig{
        .worker_cpu_ids = probe.worker_cpu_ids,
        .isa_override = std::nullopt,
        .lazy_start = true,
        .spin_us = 200U,
    });
    ASSERT_EQ(expert_pool.ensure_started(), WARP_OK);

    constexpr int64_t kM = 4LL;
    const auto elems = static_cast<size_t>(kM * geom.hidden_size);
    const std::vector<int32_t> cold_counts = {0, 3, 8, 3};
    const std::vector<__nv_bfloat16> h_x = make_bf16_input(kM, geom.hidden_size, rng);
    const RoutingData rt =
        make_explicit_cold_routing(env.hot_experts, env.cold_experts, cold_counts, rng);

    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    const size_t sc_bytes = dispatch_scratch_bytes_for(geom, kM, cal);
    DevBuf<uint8_t> d_scratch(sc_bytes);
    DevBuf<float> d_y_gpu_f32(elems);
    DevBuf<__nv_bfloat16> d_out_bf16(elems);
    DevBuf<__nv_bfloat16> d_ref_bf16(elems);

    MappedHostBuf<uint16_t> h_x_bf16(elems);
    MappedHostBuf<float> h_y_cpu_f32(elems);
    MappedHostBuf<CpuColdWorklist> h_worklist(1U);
    ScopedEvent ev_cold_ready(cudaEventDisableTiming);

    // Pick an active cold expert present in the routed top-8 indices.
    int32_t bad_cold_e = -1;
    for (const int32_t e : rt.indices) {
        if (env.moe_arena->expert_slot(0U, static_cast<uint32_t>(e)) == -1) {
            bad_cold_e = e;
            break;
        }
    }
    ASSERT_GE(bad_cold_e, 0);
    ASSERT_EQ(env.moe_arena->expert_slot(0U, static_cast<uint32_t>(bad_cold_e)), -1);

    auto* host_raw = reinterpret_cast<uint8_t*>(env.pinned_experts.data());
    uint8_t* bad_blob =
        host_raw + (static_cast<size_t>(bad_cold_e) * env.blob_layout.blob_stride_bytes);

    auto run_corrupted_plane = [&](uint64_t plane_offset, uint64_t cols, const char* label) {
        SCOPED_TRACE(label);
        uint8_t* scale_byte_ptr =
            bad_blob + plane_offset + warp::warp_nvfp4_scale_index(17ULL, 3ULL, cols);
        const uint8_t saved_byte = *scale_byte_ptr;
        *scale_byte_ptr = 0x7FU;

        d_scratch.fill_byte(kSentinelByte, env.compute_stream.handle);
        fill_dev_f32(d_y_gpu_f32, kSentinelF32, env.compute_stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);
        h_x_bf16.fill_val(kSentinelBf16Bits);
        h_y_cpu_f32.fill_val(kSentinelF32);
        h_worklist.fill_byte(kSentinelByte);

        ASSERT_EQ(cudaMemcpyAsync(h_x_bf16.host(), d_x.ptr, elems * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, env.compute_stream.handle),
                  cudaSuccess);
        dispatch_gpu_layer_f32(env, cal, d_x.ptr, d_idx.ptr, d_w.ptr, kM, d_scratch.ptr, sc_bytes,
                               h_worklist.dev(), ev_cold_ready.handle, d_y_gpu_f32.ptr,
                               env.compute_stream.handle);

        ASSERT_EQ(cudaEventSynchronize(ev_cold_ready.handle), cudaSuccess);
        EXPECT_EQ(expert_pool.execute_layer(*h_worklist.host(), h_x_bf16.host(), layer_view,
                                            h_y_cpu_f32.host()),
                  WARP_ERR_INVALID_ARG);

        // GPU stream must finish cleanly without errors or corrupted outputs.
        ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        const std::vector<float> y_gpu = d_y_gpu_f32.download();
        for (const float v : y_gpu) {
            ASSERT_TRUE(std::isfinite(v));
        }
        // Token 2 (8/8 cold) must still have deterministic 0.0F GPU output.
        const size_t tok2_off = static_cast<size_t>(2LL * geom.hidden_size);
        for (int64_t c = 0LL; c < geom.hidden_size; ++c) {
            EXPECT_EQ(y_gpu[tok2_off + static_cast<size_t>(c)], 0.0F);
        }

        *scale_byte_ptr = saved_byte;
    };

    run_corrupted_plane(env.blob_layout.planes.gate_scales_offset,
                        static_cast<uint64_t>(geom.hidden_size), "illegal_0x7F_in_gate_scales");
    run_corrupted_plane(env.blob_layout.planes.down_scales_offset,
                        static_cast<uint64_t>(geom.intermediate_size),
                        "illegal_0x7F_in_down_scales");

    // Verify clean recovery after restoring the valid scale byte.
    d_scratch.fill_byte(kSentinelByte, env.compute_stream.handle);
    fill_dev_f32(d_y_gpu_f32, kSentinelF32, env.compute_stream.handle);
    fill_dev_bf16_bits(d_out_bf16, kSentinelBf16Bits, env.compute_stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);
    h_y_cpu_f32.fill_val(kSentinelF32);
    h_worklist.fill_byte(kSentinelByte);

    ASSERT_EQ(cudaMemcpyAsync(h_x_bf16.host(), d_x.ptr, elems * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, env.compute_stream.handle),
              cudaSuccess);
    dispatch_gpu_layer_f32(env, cal, d_x.ptr, d_idx.ptr, d_w.ptr, kM, d_scratch.ptr, sc_bytes,
                           h_worklist.dev(), ev_cold_ready.handle, d_y_gpu_f32.ptr,
                           env.compute_stream.handle);
    ASSERT_EQ(cudaEventSynchronize(ev_cold_ready.handle), cudaSuccess);
    ASSERT_EQ(expert_pool.execute_layer(*h_worklist.host(), h_x_bf16.host(), layer_view,
                                        h_y_cpu_f32.host()),
              WARP_OK);
    {
        const PdlScope pdl;
        ASSERT_EQ(moe_merge_gpu_cpu_f32_to_bf16(d_y_gpu_f32.ptr, h_y_cpu_f32.dev(), d_out_bf16.ptr,
                                                kM, geom.hidden_size, env.compute_stream.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(env.compute_stream.handle), cudaSuccess);

    run_gpu_100pct_reference(env, d_all_blobs, cal, d_x.ptr, d_idx.ptr, d_w.ptr, kM, d_scratch,
                             d_ref_bf16, env.compute_stream.handle);
    const std::vector<__nv_bfloat16> got = d_out_bf16.download();
    const std::vector<__nv_bfloat16> ref = d_ref_bf16.download();
    for (int64_t t = 0LL; t < kM; ++t) {
        const size_t off = static_cast<size_t>(t * geom.hidden_size);
        EXPECT_GT(cosine_similarity_bf16_row(ref.data() + off, got.data() + off, geom.hidden_size),
                  0.9999);
    }

    expert_pool.quiesce();
}

} // namespace
} // namespace warp::kernels
