#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int64_t kOverInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL;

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

    void fill_sentinel(cudaStream_t stream = nullptr) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, kSentinelByte, bytes(), stream), cudaSuccess);
        if (stream == nullptr) {
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }
};

struct StreamGuard {
    cudaStream_t handle = nullptr;
    StreamGuard() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~StreamGuard() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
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

template <typename T> void expect_all_sentinel(const DevBuf<T>& buf) {
    const std::vector<T> got = buf.download();
    const std::vector<std::byte> expected(buf.bytes(), static_cast<std::byte>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), expected.size()), 0);
}

template <typename T> [[nodiscard]] T* byte_offset(void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset_bytes);
}

template <typename T>
[[nodiscard]] const T* byte_offset_const(const void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + offset_bytes);
}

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

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

TEST(Int4NegativeGpuTest, W4A8TmaGemmNegativeMatrix) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;

    // Padded allocations allow exercising misaligned sub-128 B offsets safely.
    const DevBuf<uint8_t> d_ac(16384U);
    const DevBuf<uint8_t> d_as(4096U);
    const DevBuf<uint8_t> d_wc(16384U);
    const DevBuf<uint8_t> d_ws(4096U);
    DevBuf<uint8_t> d_out(16384U);
    d_out.fill_sentinel();

    const auto* ac = reinterpret_cast<const int8_t*>(d_ac.ptr);
    const auto* as = reinterpret_cast<const float*>(d_as.ptr);
    const auto* wc = d_wc.ptr;
    const auto* ws = reinterpret_cast<const uint16_t*>(d_ws.ptr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr);

    // Invalid M, N, K dimensions (N % 64 != 0, K % 32 != 0, <= 0, > INT32_MAX).
    constexpr std::array<std::array<int64_t, 3U>, 12U> kBadDims{{
        {0LL, 64LL, 32LL},
        {-1LL, 64LL, 32LL},
        {16LL, 0LL, 32LL},
        {16LL, -64LL, 32LL},
        {16LL, 63LL, 32LL},
        {16LL, 96LL, 32LL},
        {16LL, 64LL, 0LL},
        {16LL, 64LL, -32LL},
        {16LL, 64LL, 16LL},
        {16LL, 64LL, 48LL},
        {kOverInt32, 64LL, 32LL},
        {16LL, 64LL, kOverInt32 + 31LL},
    }};
    for (const auto& d : kBadDims) {
        EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, wc, ws, out, d[0], d[1], d[2], s),
                  WARP_ERR_INVALID_ARG);
    }

    // Null pointers.
    EXPECT_EQ(w4a8_tma_gemm_bf16(nullptr, as, wc, ws, out, 16LL, 64LL, 128LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(ac, nullptr, wc, ws, out, 16LL, 64LL, 128LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, nullptr, ws, out, 16LL, 64LL, 128LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, wc, nullptr, out, 16LL, 64LL, 128LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, wc, ws, nullptr, 16LL, 64LL, 128LL, s),
              WARP_ERR_INVALID_ARG);

    // Misaligned < 128 B TMA pointers (+16 B and +64 B) for both K % 128 == 0 and K % 128 != 0.
    for (const int64_t k_dim : {128LL, 96LL}) {
        for (const size_t bad_off : {16U, 64U}) {
            EXPECT_EQ(w4a8_tma_gemm_bf16(byte_offset_const<int8_t>(ac, bad_off), as, wc, ws, out,
                                         16LL, 64LL, k_dim, s),
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(w4a8_tma_gemm_bf16(ac, byte_offset_const<float>(as, bad_off), wc, ws, out,
                                         16LL, 64LL, k_dim, s),
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, byte_offset_const<uint8_t>(wc, bad_off), ws, out,
                                         16LL, 64LL, k_dim, s),
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, wc, byte_offset_const<uint16_t>(ws, bad_off), out,
                                         16LL, 64LL, k_dim, s),
                      WARP_ERR_INVALID_ARG);
        }
        // Output requires 4 B alignment (sizeof(__nv_bfloat162)).
        EXPECT_EQ(w4a8_tma_gemm_bf16(ac, as, wc, ws, byte_offset<__nv_bfloat16>(out, 2U), 16LL,
                                     64LL, k_dim, s),
                  WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out);
}

TEST(Int4NegativeGpuTest, W4A16DecodeGemmNegativeMatrix) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;
    const int sm = device_sm_count();

    constexpr int64_t kSplitN = 256LL;
    constexpr int64_t kSplitK = 4096LL;
    ASSERT_GT(choose_w4a16_split_k(kSplitN, kSplitK, sm), 1);
    const size_t split_req = w4a16_decode_scratch_bytes(1LL, kSplitN, kSplitK, sm);
    ASSERT_GT(split_req, 0U);

    const DevBuf<uint8_t> d_x(16384U);
    const DevBuf<uint8_t> d_wc(65536U);
    const DevBuf<uint8_t> d_ws(65536U);
    DevBuf<uint8_t> d_out(16384U);
    DevBuf<uint8_t> d_scratch(split_req + 256U);
    d_out.fill_sentinel();
    d_scratch.fill_sentinel();

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.ptr);
    const auto* wc = d_wc.ptr;
    const auto* ws = reinterpret_cast<const uint16_t*>(d_ws.ptr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr);

    // Invalid dims and sm_count.
    constexpr std::array<std::array<int64_t, 3U>, 10U> kBadDims{{
        {0LL, 64LL, 32LL},
        {-2LL, 64LL, 32LL},
        {1LL, 0LL, 32LL},
        {1LL, -64LL, 32LL},
        {1LL, 63LL, 32LL},
        {1LL, 96LL, 32LL},
        {1LL, 64LL, 0LL},
        {1LL, 64LL, -32LL},
        {1LL, 64LL, 16LL},
        {1LL, 64LL, 48LL},
    }};
    for (const auto& d : kBadDims) {
        EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, out, d[0], d[1], d[2], sm, nullptr, 0U, s),
                  WARP_ERR_INVALID_ARG);
    }
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, 64LL, 32LL, 0, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, 64LL, 32LL, -4, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);

    // Null pointers.
    EXPECT_EQ(w4a16_decode_gemm_bf16(nullptr, wc, ws, out, 1LL, 64LL, 32LL, sm, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, nullptr, ws, out, 1LL, 64LL, 32LL, sm, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, nullptr, out, 1LL, 64LL, 32LL, sm, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, nullptr, 1LL, 64LL, 32LL, sm, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);

    // Misaligned < 16 B pointers (+2 B, +8 B) and misaligned out (+1 B).
    for (const size_t bad_off : {2U, 8U}) {
        EXPECT_EQ(w4a16_decode_gemm_bf16(byte_offset_const<__nv_bfloat16>(x, bad_off), wc, ws, out,
                                         1LL, 64LL, 32LL, sm, nullptr, 0U, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(w4a16_decode_gemm_bf16(x, byte_offset_const<uint8_t>(wc, bad_off), ws, out, 1LL,
                                         64LL, 32LL, sm, nullptr, 0U, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, byte_offset_const<uint16_t>(ws, bad_off), out, 1LL,
                                         64LL, 32LL, sm, nullptr, 0U, s),
                  WARP_ERR_INVALID_ARG);
    }
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, byte_offset<__nv_bfloat16>(out, 1U), 1LL, 64LL,
                                     32LL, sm, nullptr, 0U, s),
              WARP_ERR_INVALID_ARG);

    // Split-K > 1 scratch requirements: null, undersized, or misaligned < 16 B.
    EXPECT_EQ(
        w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, kSplitN, kSplitK, sm, nullptr, split_req, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, kSplitN, kSplitK, sm, d_scratch.ptr, 0U, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, kSplitN, kSplitK, sm, d_scratch.ptr,
                                     split_req - 1U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(x, wc, ws, out, 1LL, kSplitN, kSplitK, sm,
                                     byte_offset<void>(d_scratch.ptr, 8U), split_req, s),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out);
    expect_all_sentinel(d_scratch);
}

TEST(Int4NegativeGpuTest, Int4SymG32DispatcherNegativeMatrix) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;
    const int sm = device_sm_count();
    const Int4GemmCalibration cal = default_int4_gemm_calibration(sm);

    constexpr int64_t kSplitN = 256LL;
    constexpr int64_t kSplitK = 4096LL;
    const size_t split_req = int4_gemm_scratch_bytes(cal, 1LL, kSplitN, kSplitK);
    const size_t w4a8_req = int4_gemm_scratch_bytes(cal, cal.m_switch, 128LL, 128LL);
    ASSERT_GT(split_req, 0U);
    ASSERT_GT(w4a8_req, 0U);

    const DevBuf<uint8_t> d_x(32768U);
    const DevBuf<uint8_t> d_wc(65536U);
    const DevBuf<uint8_t> d_ws(65536U);
    DevBuf<uint8_t> d_y(32768U);
    DevBuf<uint8_t> d_scratch(std::max(split_req, w4a8_req) + 256U);
    d_y.fill_sentinel();
    d_scratch.fill_sentinel();

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.ptr);
    const auto* wc = d_wc.ptr;
    const auto* ws = reinterpret_cast<const uint16_t*>(d_ws.ptr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(d_y.ptr);

    // Invalid calibration parameters.
    const Int4GemmCalibration bad_mswitch0{.sm_count = sm, .m_switch = 0LL};
    const Int4GemmCalibration bad_mswitch_neg{.sm_count = sm, .m_switch = -5LL};
    const Int4GemmCalibration bad_sm0{.sm_count = 0, .m_switch = kDefaultInt4MSwitch};
    const Int4GemmCalibration bad_sm_neg{.sm_count = -1, .m_switch = kDefaultInt4MSwitch};
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 64LL, 32LL, bad_mswitch0, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 64LL, 32LL, bad_mswitch_neg, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 64LL, 32LL, bad_sm0, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 64LL, 32LL, bad_sm_neg, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);

    // Invalid dims and null pointers.
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 0LL, 64LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 96LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, 64LL, 48LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(nullptr, wc, ws, y, 1LL, 64LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, nullptr, ws, y, 1LL, 64LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, nullptr, y, 1LL, 64LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, nullptr, 1LL, 64LL, 32LL, cal, d_scratch.ptr,
                                     d_scratch.bytes(), s),
              WARP_ERR_INVALID_ARG);

    // W4A16 split-K regime (M < m_switch): null / undersized scratch.
    EXPECT_EQ(
        int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, kSplitN, kSplitK, cal, nullptr, split_req, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, 1LL, kSplitN, kSplitK, cal, d_scratch.ptr,
                                     split_req - 1U, s),
              WARP_ERR_INVALID_ARG);

    // W4A8 prefill regime (M >= m_switch): null / undersized / misaligned scratch & pointers.
    EXPECT_EQ(
        int4_sym_g32_gemm_bf16(x, wc, ws, y, cal.m_switch, 128LL, 128LL, cal, nullptr, w4a8_req, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, cal.m_switch, 128LL, 128LL, cal, d_scratch.ptr,
                                     w4a8_req - 1U, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, y, cal.m_switch, 128LL, 128LL, cal,
                                     byte_offset<void>(d_scratch.ptr, 64U), w4a8_req, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, byte_offset_const<uint8_t>(wc, 64U), ws, y, cal.m_switch,
                                     128LL, 128LL, cal, d_scratch.ptr, w4a8_req, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, byte_offset_const<uint16_t>(ws, 64U), y, cal.m_switch,
                                     128LL, 128LL, cal, d_scratch.ptr, w4a8_req, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(x, wc, ws, byte_offset<__nv_bfloat16>(y, 2U), cal.m_switch,
                                     128LL, 128LL, cal, d_scratch.ptr, w4a8_req, s),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_y);
    expect_all_sentinel(d_scratch);
}

TEST(Int4NegativeGpuTest, QuantizeAndGateDFusedNegativeMatrix) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;

    const DevBuf<__nv_bfloat16> d_x_bf16(256U);
    const DevBuf<float> d_x_f32(256U);
    const DevBuf<__nv_bfloat16> d_w_bf16(128U);
    DevBuf<int8_t> d_q8_codes(256U);
    DevBuf<float> d_q8_scales(64U);
    DevBuf<int32_t> d_q8_sums(64U);
    DevBuf<uint8_t> d_mx_codes(256U);
    DevBuf<uint8_t> d_mx_scales(mxfp8_scale_buffer_bytes(4LL, 64LL));
    d_q8_codes.fill_sentinel();
    d_q8_scales.fill_sentinel();
    d_q8_sums.fill_sentinel();
    d_mx_codes.fill_sentinel();
    d_mx_scales.fill_sentinel();

    // Null pointers.
    EXPECT_EQ(
        act_q8_g32_bf16(nullptr, d_q8_codes.ptr, d_q8_scales.ptr, d_q8_sums.ptr, 2LL, 64LL, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_q8_g32_bf16(d_x_bf16.ptr, nullptr, d_q8_scales.ptr, d_q8_sums.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_q8_g32_bf16(d_x_bf16.ptr, d_q8_codes.ptr, nullptr, d_q8_sums.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(act_mxfp8_g32_bf16(nullptr, d_mx_codes.ptr, d_mx_scales.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_mxfp8_g32_bf16(d_x_bf16.ptr, nullptr, d_mx_scales.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_mxfp8_g32_bf16(d_x_bf16.ptr, d_mx_codes.ptr, nullptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(geglu_q8_g32_bf16(nullptr, d_q8_codes.ptr, d_q8_scales.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_x_bf16.ptr, nullptr, d_q8_scales.ptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_x_bf16.ptr, d_q8_codes.ptr, nullptr, 2LL, 64LL, s),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(rmsnorm_q8_g32_f32(nullptr, d_w_bf16.ptr, WarpElemDType::BF16, d_q8_codes.ptr,
                                 d_q8_scales.ptr, 2LL, 64LL, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, nullptr,
                                 d_q8_scales.ptr, 2LL, 64LL, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_q8_codes.ptr,
                                 nullptr, 2LL, 64LL, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);

    // Invalid dims (rows <= 0, dim <= 0, dim % 32 != 0, > INT32_MAX).
    constexpr std::array<std::pair<int64_t, int64_t>, 7U> kBadShape{{
        {0LL, 32LL},
        {-1LL, 32LL},
        {2LL, 0LL},
        {2LL, -32LL},
        {2LL, 16LL},
        {2LL, 48LL},
        {kOverInt32, 32LL},
    }};
    for (const auto& [rows, dim] : kBadShape) {
        EXPECT_EQ(act_q8_g32_bf16(d_x_bf16.ptr, d_q8_codes.ptr, d_q8_scales.ptr, d_q8_sums.ptr,
                                  rows, dim, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(act_mxfp8_g32_bf16(d_x_bf16.ptr, d_mx_codes.ptr, d_mx_scales.ptr, rows, dim, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(geglu_q8_g32_bf16(d_x_bf16.ptr, d_q8_codes.ptr, d_q8_scales.ptr, rows, dim, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_q8_codes.ptr,
                                     d_q8_scales.ptr, rows, dim, 1.0e-6F, s),
                  WARP_ERR_INVALID_ARG);
    }

    // rmsnorm_q8_g32_f32: invalid eps and non-BF16 weight dtype.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    for (const float bad_eps : {-1.0e-6F, kNan, kInf}) {
        EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_q8_codes.ptr,
                                     d_q8_scales.ptr, 2LL, 64LL, bad_eps, s),
                  WARP_ERR_INVALID_ARG);
    }
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::F32, d_q8_codes.ptr,
                                 d_q8_scales.ptr, 2LL, 64LL, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_x_f32.ptr, d_w_bf16.ptr, WarpElemDType::F16, d_q8_codes.ptr,
                                 d_q8_scales.ptr, 2LL, 64LL, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_q8_codes);
    expect_all_sentinel(d_q8_scales);
    expect_all_sentinel(d_q8_sums);
    expect_all_sentinel(d_mx_codes);
    expect_all_sentinel(d_mx_scales);
}

TEST(Int4NegativeGpuTest, Gemma4PrimitivesNegativeMatrix) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    const DevBuf<float> d_in_f32(256U);
    const DevBuf<__nv_bfloat16> d_in_bf16(512U);
    const DevBuf<__nv_bfloat16> d_w_bf16(256U);
    const DevBuf<__nv_bfloat16> d_scalar(1U);
    const DevBuf<int32_t> d_ids(8U);
    const DevBuf<float> d_rope_lo(rope_lo_floats(32));
    const DevBuf<float> d_rope_hi(rope_hi_floats(32, 64LL));

    DevBuf<__nv_bfloat16> d_out_bf16(256U);
    DevBuf<float> d_res_f32(256U);
    DevBuf<float> d_logits(256U);
    DevBuf<__nv_bfloat16> d_rope_x(256U);
    d_out_bf16.fill_sentinel();
    d_res_f32.fill_sentinel();
    d_logits.fill_sentinel();
    d_rope_x.fill_sentinel();

    // rmsnorm_f32_to_bf16
    EXPECT_EQ(rmsnorm_f32_to_bf16(nullptr, d_w_bf16.ptr, WarpElemDType::BF16, d_out_bf16.ptr, 2LL,
                                  64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, nullptr, 2LL, 64,
                                  1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::F32, d_out_bf16.ptr,
                                  2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_out_bf16.ptr,
                                  0LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_out_bf16.ptr,
                                  2LL, 0, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_out_bf16.ptr,
                                  2LL, 64, -1.0F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_f32_to_bf16(d_in_f32.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_out_bf16.ptr,
                                  2LL, 64, kNan, s),
              WARP_ERR_INVALID_ARG);

    // rmsnorm_bf16_to_bf16
    EXPECT_EQ(rmsnorm_bf16_to_bf16(nullptr, d_w_bf16.ptr, WarpElemDType::BF16, true, d_out_bf16.ptr,
                                   2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_bf16_to_bf16(d_in_bf16.ptr, nullptr, WarpElemDType::BF16, true,
                                   d_out_bf16.ptr, 2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_bf16_to_bf16(d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::F16, true,
                                   d_out_bf16.ptr, 2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_bf16_to_bf16(d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, true, nullptr,
                                   2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_bf16_to_bf16(d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, false,
                                   d_out_bf16.ptr, 0LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_bf16_to_bf16(d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, false,
                                   d_out_bf16.ptr, 2LL, -8, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);

    // residual_add_rmsnorm / residual_add_rmsnorm_scale / residual_add_rmsnorm_scale_next_norm
    EXPECT_EQ(residual_add_rmsnorm(nullptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, 2LL,
                                   64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm(d_res_f32.ptr, nullptr, d_w_bf16.ptr, WarpElemDType::BF16, 2LL,
                                   64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm(d_res_f32.ptr, d_in_bf16.ptr, nullptr, WarpElemDType::BF16, 2LL,
                                   64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm(d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::F32,
                                   2LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm(d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16,
                                   0LL, 64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(residual_add_rmsnorm_scale(d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr,
                                         WarpElemDType::BF16, nullptr, WarpElemDType::BF16, 2LL, 64,
                                         1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_scale(d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr,
                                         WarpElemDType::BF16, d_scalar.ptr, WarpElemDType::F32, 2LL,
                                         64, 1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_scale(d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr,
                                         WarpElemDType::BF16, d_scalar.ptr, WarpElemDType::BF16,
                                         2LL, 64, kInf, s),
              WARP_ERR_INVALID_ARG);

    EXPECT_EQ(residual_add_rmsnorm_scale_next_norm(
                  d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_scalar.ptr,
                  WarpElemDType::BF16, nullptr, WarpElemDType::BF16, d_out_bf16.ptr, 2LL, 64,
                  1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_scale_next_norm(
                  d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_scalar.ptr,
                  WarpElemDType::BF16, d_w_bf16.ptr, WarpElemDType::F16, d_out_bf16.ptr, 2LL, 64,
                  1.0e-6F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_scale_next_norm(
                  d_res_f32.ptr, d_in_bf16.ptr, d_w_bf16.ptr, WarpElemDType::BF16, d_scalar.ptr,
                  WarpElemDType::BF16, d_w_bf16.ptr, WarpElemDType::BF16, nullptr, 2LL, 64, 1.0e-6F,
                  s),
              WARP_ERR_INVALID_ARG);

    // geglu_bf16
    EXPECT_EQ(geglu_bf16(nullptr, d_out_bf16.ptr, 2LL, 64, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_bf16(d_in_bf16.ptr, nullptr, 2LL, 64, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_bf16(d_in_bf16.ptr, d_out_bf16.ptr, 0LL, 64, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_bf16(d_in_bf16.ptr, d_out_bf16.ptr, 2LL, 0, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_bf16(d_in_bf16.ptr, d_out_bf16.ptr, 2LL, -16, s), WARP_ERR_INVALID_ARG);

    // rope_apply_bf16
    const RopeTab good_tab{
        .lo = d_rope_lo.ptr,
        .hi = d_rope_hi.ptr,
        .head_dim = 64,
        .rotary_pairs = 32,
        .max_positions = 64LL,
    };
    EXPECT_EQ(rope_apply_bf16(nullptr, d_ids.ptr, good_tab, 2LL, 2, 64, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, nullptr, good_tab, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, good_tab, 0LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, good_tab, 2LL, 0, 64, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, good_tab, 2LL, 65536, 64, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, good_tab, 2LL, 2, 63, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_odd = good_tab;
    bad_odd.head_dim = 63;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_odd, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_pairs_neg = good_tab;
    bad_pairs_neg.rotary_pairs = -1;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_pairs_neg, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_pairs_hi = good_tab;
    bad_pairs_hi.rotary_pairs = 33;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_pairs_hi, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_max_pos = good_tab;
    bad_max_pos.max_positions = 0LL;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_max_pos, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_lo = good_tab;
    bad_lo.lo = nullptr;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_lo, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    RopeTab bad_hi = good_tab;
    bad_hi.hi = nullptr;
    EXPECT_EQ(rope_apply_bf16(d_rope_x.ptr, d_ids.ptr, bad_hi, 2LL, 2, 64, s),
              WARP_ERR_INVALID_ARG);

    // embed_gather_bf16_to_f32
    EXPECT_EQ(embed_gather_bf16_to_f32(nullptr, d_ids.ptr, d_res_f32.ptr, 2LL, 64, 8LL, 1.0F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, nullptr, d_res_f32.ptr, 2LL, 64, 8LL, 1.0F, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, nullptr, 2LL, 64, 8LL, 1.0F, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, d_res_f32.ptr, 0LL, 64, 8LL, 1.0F, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, d_res_f32.ptr, 2LL, 0, 8LL, 1.0F, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, d_res_f32.ptr, 2LL, 64, 0LL, 1.0F, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, d_res_f32.ptr, 2LL, 64, 8LL, kNan, s),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        embed_gather_bf16_to_f32(d_in_bf16.ptr, d_ids.ptr, d_res_f32.ptr, 2LL, 64, 8LL, kInf, s),
        WARP_ERR_INVALID_ARG);

    // logit_softcap_f32
    EXPECT_EQ(logit_softcap_f32(nullptr, 64LL, 30.0F, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, 0LL, 30.0F, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, -4LL, 30.0F, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, 64LL, 0.0F, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, 64LL, -30.0F, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, 64LL, kNan, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(logit_softcap_f32(d_logits.ptr, 64LL, kInf, s), WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out_bf16);
    expect_all_sentinel(d_res_f32);
    expect_all_sentinel(d_logits);
    expect_all_sentinel(d_rope_x);
}

TEST(Int4NegativeGpuTest, CublasLtExecutorNegativeMatrix) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    StreamGuard stream;
    const cudaStream_t s = stream.handle;

    constexpr uint64_t kM = 4ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    DevBuf<std::byte> d_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.bytes()), WARP_OK);

    // Misaligned workspace init must fail.
    CublasLtPipelineState bad_pipeline;
    EXPECT_EQ(
        bad_pipeline.init(CublasLtSession::shared(), byte_offset<std::byte>(d_ws.ptr, 128U), 4096U),
        WARP_ERR_INVALID_ARG);
    EXPECT_FALSE(bad_pipeline.valid());

    // Prepare valid MXFP8 and BF16 keys so we can test execute() argument guards directly.
    const CublasLtAlgoKey mxfp8_key{
        .precision = CublasLtPrecision::MXFP8,
        .n = kN,
        .k = kK,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtAlgoKey bf16_key{
        .precision = CublasLtPrecision::BF16,
        .n = kN,
        .k = kK,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtAlgoKey uncached_key{
        .precision = CublasLtPrecision::MXFP8,
        .n = 256ULL,
        .k = 256ULL,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };

    CublasLtExecutor executor;
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = mxfp8_key}, s), WARP_OK);
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = bf16_key}, s), WARP_OK);

    const DevBuf<std::byte> d_w((kN * kK * sizeof(__nv_bfloat16)) + 512U);
    const DevBuf<std::byte> d_x((kM * kK * sizeof(__nv_bfloat16)) + 512U);
    const DevBuf<std::byte> d_sw(cublaslt_mxfp8_scale_bytes(kN, kK) + 512U);
    const DevBuf<std::byte> d_sx(cublaslt_mxfp8_scale_bytes(kM, kK) + 512U);
    const DevBuf<std::byte> d_res((kM * kN * sizeof(float)) + 512U);
    DevBuf<std::byte> d_out((kM * kN * sizeof(float)) + 512U);
    d_out.fill_sentinel();

    const CublasLtOperands valid_mxfp8_ops{
        .m = kM,
        .weight = d_w.ptr,
        .activation = d_x.ptr,
        .output = d_out.ptr,
        .weight_scales = d_sw.ptr,
        .activation_scales = d_sx.ptr,
    };
    const CublasLtOperands valid_bf16_ops{
        .m = kM,
        .weight = d_w.ptr,
        .activation = d_x.ptr,
        .output = d_out.ptr,
    };

    // Uninitialized pipeline and uncached key.
    EXPECT_EQ(executor.execute(bad_pipeline, mxfp8_key, valid_mxfp8_ops, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor.execute(pipeline, uncached_key, valid_mxfp8_ops, s), WARP_ERR_INVALID_ARG);

    // Invalid prepare_one keys & misaligned sample pointers.
    CublasLtAlgoKey bad_key = mxfp8_key;
    bad_key.n = 0ULL;
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.k = 0ULL;
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.k = 48ULL; // MXFP8 requires K % 32 == 0
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.precision = static_cast<CublasLtPrecision>(99U);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.regime = static_cast<CublasLtRegime>(99U);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.output_dtype = static_cast<CublasLtOutputDtype>(99U);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    bad_key = mxfp8_key;
    bad_key.output_layout = static_cast<CublasLtOutputLayout>(99U);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = bad_key}, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor.prepare_one(pipeline,
                                   {.key = uncached_key,
                                    .weight_sample = byte_offset_const<std::byte>(d_w.ptr, 128U)},
                                   s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        executor.prepare_one(pipeline,
                             {.key = uncached_key,
                              .weight_scale_sample = byte_offset_const<std::byte>(d_sw.ptr, 64U)},
                             s),
        WARP_ERR_INVALID_ARG);

    // Zero M and null pointers.
    CublasLtOperands ops = valid_mxfp8_ops;
    ops.m = 0ULL;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.weight = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.activation = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.output = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.weight_scales = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.activation_scales = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_mxfp8_ops;
    ops.beta = 1.0F;
    ops.residual = nullptr;
    EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);

    // BF16 must reject non-null scale pointers.
    ops = valid_bf16_ops;
    ops.weight_scales = d_sw.ptr;
    EXPECT_EQ(executor.execute(pipeline, bf16_key, ops, s), WARP_ERR_INVALID_ARG);
    ops = valid_bf16_ops;
    ops.activation_scales = d_sx.ptr;
    EXPECT_EQ(executor.execute(pipeline, bf16_key, ops, s), WARP_ERR_INVALID_ARG);

    // < 256 B misaligned pointers (+16 B, +128 B).
    for (const size_t bad_off : {16U, 128U}) {
        ops = valid_mxfp8_ops;
        ops.weight = byte_offset_const<std::byte>(d_w.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
        ops = valid_mxfp8_ops;
        ops.activation = byte_offset_const<std::byte>(d_x.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
        ops = valid_mxfp8_ops;
        ops.output = byte_offset<std::byte>(d_out.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
        ops = valid_mxfp8_ops;
        ops.weight_scales = byte_offset_const<std::byte>(d_sw.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
        ops = valid_mxfp8_ops;
        ops.activation_scales = byte_offset_const<std::byte>(d_sx.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
        ops = valid_mxfp8_ops;
        ops.beta = 1.0F;
        ops.residual = byte_offset_const<std::byte>(d_res.ptr, bad_off);
        EXPECT_EQ(executor.execute(pipeline, mxfp8_key, ops, s), WARP_ERR_INVALID_ARG);
    }

    // Un-prepared shape inside active CUDA Graph capture must fail cleanly without autotuning.
    ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_EQ(executor.execute(pipeline, uncached_key, valid_mxfp8_ops, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor.prepare_one(pipeline, {.key = uncached_key}, s), WARP_ERR_INVALID_ARG);
    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamEndCapture(s, &graph.handle), cudaSuccess);
    EXPECT_FALSE(executor.cache().contains(uncached_key));

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out);
}

TEST(Int4NegativeGpuTest, Int4SymG32BoundaryShapeMatrix) {
    ASSERT_EQ(std::fegetround(), FE_TONEAREST);
    StreamGuard stream;
    const cudaStream_t s = stream.handle;
    const int sm = device_sm_count();
    const Int4GemmCalibration cal = default_int4_gemm_calibration(sm);
    ASSERT_EQ(cal.m_switch, 17LL);

    constexpr std::array<int64_t, 5U> kMValues = {1LL, 16LL, 17LL, 18LL, 129LL};
    constexpr std::array<std::pair<int64_t, int64_t>, 4U> kNKShapes{{
        {64LL, 32LL},   // k_groups=1 (%4 == 1)
        {192LL, 64LL},  // k_groups=2 (%4 == 2)
        {64LL, 96LL},   // k_groups=3 (%4 == 3)
        {192LL, 160LL}, // k_groups=5 (%4 == 1, > 128 with non-128 tail)
    }};

    const double eps_k = std::ldexp(1.0, -16);
    uint32_t rng = 0x5A17BEEFU;

    for (const auto& [n, k] : kNKShapes) {
        const int64_t k_groups = k / 32LL;
        std::vector<uint8_t> h_w_codes(static_cast<size_t>(n) * static_cast<size_t>(k / 2LL));
        std::vector<uint16_t> h_w_scales(static_cast<size_t>(n / 64LL) *
                                         static_cast<size_t>(k_groups) * 64U);
        std::vector<double> w_dequant(static_cast<size_t>(n * k));

        for (int64_t row = 0LL; row < n; ++row) {
            for (int64_t g = 0LL; g < k_groups; ++g) {
                const float sc =
                    0.002F + (0.006F * (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F));
                const uint16_t sc_bits = f32_to_f16_bits(sc);
                h_w_scales[int4_sym_g32_scale_index(static_cast<uint64_t>(row),
                                                    static_cast<uint64_t>(g),
                                                    static_cast<uint64_t>(k_groups))] = sc_bits;
                const double dw = static_cast<double>(f16_bits_to_f32(sc_bits));
                for (int64_t j = 0LL; j < 16LL; ++j) {
                    const auto lo = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                    const auto hi = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                    h_w_codes[(static_cast<size_t>(row) * static_cast<size_t>(k / 2LL)) +
                              (static_cast<size_t>(g) * 16U) + static_cast<size_t>(j)] =
                        static_cast<uint8_t>(lo | (hi << 4U));
                    w_dequant[(static_cast<size_t>(row) * static_cast<size_t>(k)) +
                              (static_cast<size_t>(g) * 32U) + (2U * static_cast<size_t>(j))] =
                        static_cast<double>(static_cast<int>(lo) - 8) * dw;
                    w_dequant[(static_cast<size_t>(row) * static_cast<size_t>(k)) +
                              (static_cast<size_t>(g) * 32U) + (2U * static_cast<size_t>(j)) + 1U] =
                        static_cast<double>(static_cast<int>(hi) - 8) * dw;
                }
            }
        }

        const DevBuf<uint8_t> d_w_codes(h_w_codes);
        const DevBuf<uint16_t> d_w_scales(h_w_scales);

        for (const int64_t m : kMValues) {
            SCOPED_TRACE(::testing::Message() << "M=" << m << " N=" << n << " K=" << k);
            const Int4GemmRegime regime = select_int4_gemm_regime(cal, m, n, k);
            if (m < cal.m_switch) {
                ASSERT_EQ(regime, Int4GemmRegime::DecodeW4A16);
            } else {
                ASSERT_EQ(regime, Int4GemmRegime::PrefillW4A8);
            }

            std::vector<__nv_bfloat16> h_x(static_cast<size_t>(m * k));
            for (__nv_bfloat16& v : h_x) {
                v = f32_to_bf16(rand_sym(rng, 0.35F));
            }

            // Clean-room FP64 effective activation representation:
            // W4A16 uses BF16 activations directly; W4A8 uses G32 symmetric Q8 activations.
            std::vector<double> x_exact(static_cast<size_t>(m * k));
            std::vector<double> x_unquant(static_cast<size_t>(m * k));
            for (int64_t r = 0LL; r < m; ++r) {
                for (int64_t g = 0LL; g < k_groups; ++g) {
                    const size_t base = (static_cast<size_t>(r) * static_cast<size_t>(k)) +
                                        (static_cast<size_t>(g) * 32U);
                    float amax = 0.0F;
                    for (size_t j = 0U; j < 32U; ++j) {
                        const float fv = bf16_to_f32(h_x[base + j]);
                        x_unquant[base + j] = static_cast<double>(fv);
                        amax = std::max(amax, std::fabs(fv));
                    }
                    if (regime == Int4GemmRegime::DecodeW4A16) {
                        for (size_t j = 0U; j < 32U; ++j) {
                            x_exact[base + j] = x_unquant[base + j];
                        }
                    } else {
                        const float d = amax / 127.0F;
                        for (size_t j = 0U; j < 32U; ++j) {
                            if (d == 0.0F) {
                                x_exact[base + j] = 0.0;
                            } else {
                                const float fv = bf16_to_f32(h_x[base + j]);
                                const int32_t q = std::clamp(
                                    static_cast<int32_t>(std::lrintf(fv / d)), -127, 127);
                                x_exact[base + j] = static_cast<double>(q) * static_cast<double>(d);
                            }
                        }
                    }
                }
            }

            const size_t scratch_bytes = int4_gemm_scratch_bytes(cal, m, n, k);
            const DevBuf<__nv_bfloat16> d_x(h_x);
            DevBuf<__nv_bfloat16> d_y(static_cast<size_t>(m * n));
            DevBuf<std::byte> d_scratch(scratch_bytes);
            d_y.fill_sentinel(s);
            d_scratch.fill_sentinel(s);

            {
                const PdlScope pdl;
                ASSERT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w_codes.ptr, d_w_scales.ptr, d_y.ptr, m,
                                                 n, k, cal, d_scratch.ptr, scratch_bytes, s),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);

            const std::vector<__nv_bfloat16> h_y = d_y.download();
            double dot_uq = 0.0;
            double norm_got_sq = 0.0;
            double norm_uq_sq = 0.0;
            double diff_uq_sq = 0.0;

            for (int64_t r = 0LL; r < m; ++r) {
                for (int64_t c = 0LL; c < n; ++c) {
                    const size_t out_idx =
                        (static_cast<size_t>(r) * static_cast<size_t>(n)) + static_cast<size_t>(c);
                    const double got = static_cast<double>(bf16_to_f32(h_y[out_idx]));
                    ASSERT_TRUE(std::isfinite(got)) << "row=" << r << " col=" << c;

                    double ref = 0.0;
                    double abs_sum = 0.0;
                    double ref_uq = 0.0;
                    const size_t x_off = static_cast<size_t>(r) * static_cast<size_t>(k);
                    const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(k);
                    for (int64_t kk = 0LL; kk < k; ++kk) {
                        const double wv = w_dequant[w_off + static_cast<size_t>(kk)];
                        const double prod = x_exact[x_off + static_cast<size_t>(kk)] * wv;
                        ref += prod;
                        abs_sum += std::fabs(prod);
                        ref_uq += x_unquant[x_off + static_cast<size_t>(kk)] * wv;
                    }
                    const double tol = ulp_bf16(ref) + (eps_k * abs_sum);
                    EXPECT_LE(std::fabs(got - ref), tol)
                        << "row=" << r << " col=" << c << " got=" << got << " ref=" << ref;

                    dot_uq += got * ref_uq;
                    norm_got_sq += got * got;
                    norm_uq_sq += ref_uq * ref_uq;
                    const double d_uq = got - ref_uq;
                    diff_uq_sq += d_uq * d_uq;
                }
            }

            const double cos_uq = dot_uq / std::sqrt(norm_got_sq * norm_uq_sq);
            const double rel_l2_uq = std::sqrt(diff_uq_sq / norm_uq_sq);
            EXPECT_GT(cos_uq, 0.9995) << "cos_uq=" << cos_uq;
            EXPECT_LT(rel_l2_uq, 0.02) << "rel_l2_uq=" << rel_l2_uq;
        }
    }
}

} // namespace
} // namespace warp::kernels
