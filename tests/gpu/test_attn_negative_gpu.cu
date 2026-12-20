#include "vmm_test_helpers.cuh"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/kernels/pdl.cuh"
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
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

using warp::vmm_test::device_ptr_cast;
using warp::vmm_test::ScopedCudaStream;
using warp::vmm_test::ScopedStreamRegistration;

constexpr int kSentinelByte = 0xA5;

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

template <typename T> void expect_all_sentinel(const DevBuf<T>& buf) {
    const std::vector<T> got = buf.download();
    const std::vector<std::byte> expected(buf.bytes(), static_cast<std::byte>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), expected.size()), 0);
}

void expect_all_finite_non_sentinel(const DevBuf<__nv_bfloat16>& buf) {
    constexpr uint16_t kSentinelWord = static_cast<uint16_t>(
        (static_cast<uint16_t>(kSentinelByte) << 8U) | static_cast<uint16_t>(kSentinelByte));
    const std::vector<__nv_bfloat16> got = buf.download();
    for (const __nv_bfloat16 v : got) {
        EXPECT_TRUE(std::isfinite(__bfloat162float(v)));
        uint16_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        EXPECT_NE(bits, kSentinelWord);
    }
}

template <typename T> [[nodiscard]] T* byte_offset(void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset_bytes);
}

template <typename T>
[[nodiscard]] const T* byte_offset_const(const void* base, size_t offset_bytes) noexcept {
    return reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + offset_bytes);
}

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

[[nodiscard]] AttnLayerConfig make_swa_cfg() noexcept {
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

[[nodiscard]] AttnLayerConfig make_global_keqv_cfg() noexcept {
    return AttnLayerConfig{
        .n_head = 16,
        .n_kv = 1,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = kKvSubBlock16KiB,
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

TEST(AttnNegativeGpuTest, ConfigAndLayoutNegativeMatrix) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();
    const int sm = device_sm_count();

    const DevBuf<uint8_t> d_q(65536U);
    const DevBuf<uint8_t> d_kv_src(65536U);
    const DevBuf<uint8_t> d_norm_w(4096U);
    const DevBuf<uint8_t> d_pos(256U);
    const DevBuf<uint8_t> d_bt(1024U);
    DevBuf<uint8_t> d_kv_pool(65536U);
    DevBuf<uint8_t> d_out(65536U);
    DevBuf<uint8_t> d_scratch(262144U);
    d_kv_pool.fill_sentinel();
    d_out.fill_sentinel();
    d_scratch.fill_sentinel();

    const DeviceRopeTable rope512(512, 64, 1000000.0, 2048LL);
    const DeviceRopeTable rope256(256, 128, 10000.0, 2048LL);

    const AttnKvTableDeviceView good_kv{
        .kv_base_va = d_kv_pool.ptr,
        .d_block_tables = reinterpret_cast<const uint32_t*>(d_bt.ptr),
        .max_logical_blocks_per_seq = 192,
        .guard_block_id = 192U,
    };

    const auto make_decode = [&](const AttnLayerConfig& cfg) {
        return AttnDecodeParams{
            .q = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
            .out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
            .total_rows = 1,
            .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
            .max_kv_len = 16,
            .k_norm_w = cfg.k_eq_v ? reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr) : nullptr,
            .rope_tab = cfg.k_eq_v ? rope512.view : warp::kernels::RopeTab{},
            .kv_table = good_kv,
            .cfg = cfg,
            .sm_count = sm,
            .min_kv_per_split = kAttnMinKvPerSplit,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes(),
        };
    };

    const auto make_prefill = [&](const AttnLayerConfig& cfg) {
        return AttnPrefillParams{
            .q = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
            .out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
            .q_len = 8,
            .q_offset = 0,
            .kv_len = 8,
            .seq_id = 0,
            .k_norm_w = cfg.k_eq_v ? reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr) : nullptr,
            .rope_tab = cfg.k_eq_v ? rope512.view : warp::kernels::RopeTab{},
            .kv_table = good_kv,
            .cfg = cfg,
        };
    };

    const auto make_append = [&](const AttnLayerConfig& cfg) {
        return AttnAppendParams{
            .k_src = cfg.k_eq_v ? nullptr : reinterpret_cast<const __nv_bfloat16*>(d_kv_src.ptr),
            .v_src = reinterpret_cast<const __nv_bfloat16*>(d_kv_src.ptr),
            .total_rows = 1,
            .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
            .kv_table = good_kv,
            .cfg = cfg,
        };
    };

    const auto make_prep = [&](const AttnLayerConfig& cfg) {
        return AttnPrepAppendParams{
            .qkv_src = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
            .q_out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
            .q_norm_w = reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
            .k_norm_w = cfg.k_eq_v ? nullptr : reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
            .eps = 1.0e-6F,
            .rope_tab = (cfg.head_dim == 512) ? rope512.view : rope256.view,
            .total_rows = 1,
            .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
            .kv_table = good_kv,
            .cfg = cfg,
        };
    };

    const AttnLayerConfig base_swa = make_swa_cfg();
    const AttnLayerConfig base_keqv = make_global_keqv_cfg();

    // 1. Unsupported head_dim (32, 96, 1024 + invalid <= 0 / non-multiple-of-16).
    for (const int bad_hd : {32, 96, 1024}) {
        AttnLayerConfig cfg = base_swa;
        cfg.head_dim = bad_hd;
        cfg.ring_capacity_tokens = 0;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
    }
    for (const int bad_hd : {0, -16, 15, 72}) {
        AttnLayerConfig cfg = base_swa;
        cfg.head_dim = bad_hd;
        cfg.ring_capacity_tokens = 0;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(make_prep(cfg), s), WARP_ERR_INVALID_ARG);
    }

    // 2. n_head % n_kv != 0 and G > 16 (32Q/1KV, 17Q/1KV).
    for (const std::pair<int, int> bad_heads :
         std::array<std::pair<int, int>, 5U>{{{0, 8}, {16, 0}, {16, 3}, {32, 1}, {17, 1}}}) {
        AttnLayerConfig cfg = base_swa;
        cfg.n_head = bad_heads.first;
        cfg.n_kv = bad_heads.second;
        cfg.ring_capacity_tokens = 0;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(make_prep(cfg), s), WARP_ERR_INVALID_ARG);
    }

    // 3. Non-finite or <= 0 attn_scale.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    for (const float bad_scale : {0.0F, -1.0F, kNan, kInf, -kInf}) {
        AttnLayerConfig cfg = base_swa;
        cfg.attn_scale = bad_scale;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(make_prep(cfg), s), WARP_ERR_INVALID_ARG);
    }

    // 4. k_eq_v <-> kv_layout mismatches + k_eq_v on HD != 512.
    {
        AttnLayerConfig c1 = base_keqv;
        c1.kv_layout = KvStorageLayout::UnifiedKV;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(c1), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(c1), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(c1), s), WARP_ERR_INVALID_ARG);

        AttnLayerConfig c2 = base_keqv;
        c2.kv_layout = KvStorageLayout::SplitKV;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(c2), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(c2), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(c2), s), WARP_ERR_INVALID_ARG);

        AttnLayerConfig c3 = base_swa;
        c3.kv_layout = KvStorageLayout::VOnly;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(c3), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(c3), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(c3), s), WARP_ERR_INVALID_ARG);

        AttnLayerConfig c4 = base_keqv;
        c4.head_dim = 256;
        AttnDecodeParams dec_c4 = make_decode(c4);
        dec_c4.rope_tab = rope256.view;
        AttnPrefillParams pre_c4 = make_prefill(c4);
        pre_c4.rope_tab = rope256.view;
        EXPECT_EQ(attn_decode_paged_bf16(dec_c4, s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(pre_c4, s), WARP_ERR_INVALID_ARG);
    }

    // 5. k_eq_v = true with null/misaligned k_norm_w or invalid rope_tab.
    {
        AttnDecodeParams dec = make_decode(base_keqv);
        dec.k_norm_w = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(dec, s), WARP_ERR_INVALID_ARG);
        dec.k_norm_w = byte_offset_const<__nv_bfloat16>(d_norm_w.ptr, 1U);
        EXPECT_EQ(attn_decode_paged_bf16(dec, s), WARP_ERR_INVALID_ARG);

        AttnPrefillParams pre = make_prefill(base_keqv);
        pre.k_norm_w = nullptr;
        EXPECT_EQ(attn_prefill_paged_bf16(pre, s), WARP_ERR_INVALID_ARG);
        pre.k_norm_w = byte_offset_const<__nv_bfloat16>(d_norm_w.ptr, 1U);
        EXPECT_EQ(attn_prefill_paged_bf16(pre, s), WARP_ERR_INVALID_ARG);

        const std::array<warp::kernels::RopeTab, 8U> kBadRopes{{
            {.lo = rope512.lo.ptr,
             .hi = rope512.hi.ptr,
             .head_dim = 256,
             .rotary_pairs = 64,
             .max_positions = 2048LL},
            {.lo = rope512.lo.ptr,
             .hi = rope512.hi.ptr,
             .head_dim = 512,
             .rotary_pairs = 257,
             .max_positions = 2048LL},
            {.lo = rope512.lo.ptr,
             .hi = rope512.hi.ptr,
             .head_dim = 512,
             .rotary_pairs = -1,
             .max_positions = 2048LL},
            {.lo = nullptr,
             .hi = rope512.hi.ptr,
             .head_dim = 512,
             .rotary_pairs = 64,
             .max_positions = 2048LL},
            {.lo = rope512.lo.ptr,
             .hi = nullptr,
             .head_dim = 512,
             .rotary_pairs = 64,
             .max_positions = 2048LL},
            {.lo = byte_offset_const<float>(rope512.lo.ptr, 4U),
             .hi = rope512.hi.ptr,
             .head_dim = 512,
             .rotary_pairs = 64,
             .max_positions = 2048LL},
            {.lo = rope512.lo.ptr,
             .hi = byte_offset_const<float>(rope512.hi.ptr, 4U),
             .head_dim = 512,
             .rotary_pairs = 64,
             .max_positions = 2048LL},
            {.lo = rope512.lo.ptr,
             .hi = rope512.hi.ptr,
             .head_dim = 512,
             .rotary_pairs = 64,
             .max_positions = 0LL},
        }};
        for (const auto& bad_rope : kBadRopes) {
            AttnDecodeParams d = make_decode(base_keqv);
            d.rope_tab = bad_rope;
            EXPECT_EQ(attn_decode_paged_bf16(d, s), WARP_ERR_INVALID_ARG);

            AttnPrefillParams p = make_prefill(base_keqv);
            p.rope_tab = bad_rope;
            EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        }

        // max_kv_len / kv_len > rope_tab.max_positions.
        {
            AttnDecodeParams d = make_decode(base_keqv);
            d.max_kv_len = 2049;
            EXPECT_EQ(attn_decode_paged_bf16(d, s), WARP_ERR_INVALID_ARG);

            AttnPrefillParams p = make_prefill(base_keqv);
            p.kv_len = 2049;
            EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        }
    }

    // 6. SWA ring invariants & q_len > max_chunk_tokens when ring_capacity_tokens > 0.
    for (const int bad_ring : {1024, 1528, 1535, 1540}) {
        AttnLayerConfig cfg = base_swa;
        cfg.ring_capacity_tokens = bad_ring;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(cfg), s), WARP_ERR_INVALID_ARG);
    }
    {
        AttnPrefillParams p = make_prefill(base_swa);
        p.q_len = 513;
        p.kv_len = 513;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    // 7. Invalid sub_block_bytes (including 128 KiB).
    for (const uint32_t bad_sb : {0U, 8U * 1024U, 48U * 1024U, 128U * 1024U}) {
        AttnLayerConfig cfg = base_swa;
        cfg.sub_block_bytes = bad_sb;
        EXPECT_EQ(attn_decode_paged_bf16(make_decode(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(make_prefill(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(kv_cache_append_bf16(make_append(cfg), s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(make_prep(cfg), s), WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out);
    expect_all_sentinel(d_kv_pool);
    expect_all_sentinel(d_scratch);
}

TEST(AttnNegativeGpuTest, PointersAlignmentDecodeAndPrefillNegativeMatrix) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();
    const int sm = device_sm_count();

    const AttnLayerConfig swa = make_swa_cfg();
    const size_t split_req =
        attn_decode_scratch_bytes(1, swa.n_head, swa.head_dim, swa.window_size, swa.n_kv, sm);
    ASSERT_GT(split_req, 0U);

    const DevBuf<uint8_t> d_q(65536U);
    const DevBuf<uint8_t> d_kv_src(65536U);
    const DevBuf<uint8_t> d_norm_w(4096U);
    const DevBuf<uint8_t> d_pos(256U);
    const DevBuf<uint8_t> d_seq(256U);
    const DevBuf<uint8_t> d_kvl(256U);
    const DevBuf<uint8_t> d_bt(1024U);
    DevBuf<uint8_t> d_kv_pool(65536U);
    DevBuf<uint8_t> d_out(65536U);
    DevBuf<uint8_t> d_scratch(split_req + 256U);
    d_kv_pool.fill_sentinel();
    d_out.fill_sentinel();
    d_scratch.fill_sentinel();

    const DeviceRopeTable rope256(256, 128, 10000.0, 2048LL);

    const AttnKvTableDeviceView good_kv{
        .kv_base_va = d_kv_pool.ptr,
        .d_block_tables = reinterpret_cast<const uint32_t*>(d_bt.ptr),
        .max_logical_blocks_per_seq = 192,
        .guard_block_id = 192U,
    };

    const AttnDecodeParams base_dec{
        .q = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
        .out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .total_rows = 1,
        .d_row_to_seq = reinterpret_cast<const int32_t*>(d_seq.ptr),
        .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
        .d_kv_lens = reinterpret_cast<const int32_t*>(d_kvl.ptr),
        .max_kv_len = 1024,
        .kv_table = good_kv,
        .cfg = swa,
        .sm_count = sm,
        .min_kv_per_split = kAttnMinKvPerSplit,
        .scratch = d_scratch.ptr,
        .scratch_bytes = split_req,
    };

    const AttnPrefillParams base_pre{
        .q = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
        .out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .q_len = 8,
        .q_offset = 4,
        .kv_len = 12,
        .seq_id = 0,
        .kv_table = good_kv,
        .cfg = swa,
    };

    const AttnAppendParams base_app{
        .k_src = reinterpret_cast<const __nv_bfloat16*>(d_kv_src.ptr),
        .v_src = reinterpret_cast<const __nv_bfloat16*>(d_kv_src.ptr),
        .total_rows = 1,
        .d_row_to_seq = reinterpret_cast<const int32_t*>(d_seq.ptr),
        .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
        .kv_table = good_kv,
        .cfg = swa,
    };

    const AttnPrepAppendParams base_prep{
        .qkv_src = reinterpret_cast<const __nv_bfloat16*>(d_q.ptr),
        .q_out = reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
        .q_norm_w = reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
        .k_norm_w = reinterpret_cast<const __nv_bfloat16*>(d_norm_w.ptr),
        .eps = 1.0e-6F,
        .rope_tab = rope256.view,
        .total_rows = 1,
        .d_row_to_seq = reinterpret_cast<const int32_t*>(d_seq.ptr),
        .d_positions = reinterpret_cast<const int32_t*>(d_pos.ptr),
        .kv_table = good_kv,
        .cfg = swa,
    };

    // Null & misaligned pointers on decode.
    {
        AttnDecodeParams p = base_dec;
        p.q = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.out = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.d_positions = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.kv_table.kv_base_va = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.kv_table.d_block_tables = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.kv_table.max_logical_blocks_per_seq = 0;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.kv_table.guard_block_id = 0U;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);

        for (const size_t bad_16 : {2U, 8U}) {
            p = base_dec;
            p.q = byte_offset_const<__nv_bfloat16>(d_q.ptr, bad_16);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.out = byte_offset<__nv_bfloat16>(d_out.ptr, bad_16);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.kv_table.kv_base_va = byte_offset<void>(d_kv_pool.ptr, bad_16);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        }
        for (const size_t bad_4 : {1U, 2U}) {
            p = base_dec;
            p.d_positions = byte_offset_const<int32_t>(d_pos.ptr, bad_4);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.d_row_to_seq = byte_offset_const<int32_t>(d_seq.ptr, bad_4);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.d_kv_lens = byte_offset_const<int32_t>(d_kvl.ptr, bad_4);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.kv_table.d_block_tables = byte_offset_const<uint32_t>(d_bt.ptr, bad_4);
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        }

        // Decode scratch & scalar bounds when num_splits > 1.
        p = base_dec;
        p.scratch = nullptr;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.scratch_bytes = 0U;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.scratch_bytes = split_req - 1U;
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_dec;
        p.scratch = byte_offset<void>(d_scratch.ptr, 8U);
        EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);

        for (const int bad_val : {0, -4}) {
            p = base_dec;
            p.total_rows = bad_val;
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.sm_count = bad_val;
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.max_kv_len = bad_val;
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
            p = base_dec;
            p.min_kv_per_split = bad_val;
            EXPECT_EQ(attn_decode_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        }
    }

    // Null, misaligned, and bounds checks on prefill.
    {
        AttnPrefillParams p = base_pre;
        p.q = nullptr;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.out = nullptr;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.kv_table.kv_base_va = nullptr;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.kv_table.d_block_tables = nullptr;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.q = byte_offset_const<__nv_bfloat16>(d_q.ptr, 8U);
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.out = byte_offset<__nv_bfloat16>(d_out.ptr, 8U);
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.kv_table.kv_base_va = byte_offset<void>(d_kv_pool.ptr, 8U);
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.kv_table.d_block_tables = byte_offset_const<uint32_t>(d_bt.ptr, 2U);
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);

        p = base_pre;
        p.q_len = 0;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.q_len = -2;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.q_offset = -1;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.kv_len = 11; // < q_offset (4) + q_len (8)
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_pre;
        p.seq_id = -1;
        EXPECT_EQ(attn_prefill_paged_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    // Null, misaligned, and stride checks on kv_cache_append_bf16.
    {
        AttnAppendParams p = base_app;
        p.k_src = nullptr;
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.v_src = nullptr;
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.d_positions = nullptr;
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.total_rows = 0;
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.k_src = byte_offset_const<__nv_bfloat16>(d_kv_src.ptr, 8U);
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.v_src = byte_offset_const<__nv_bfloat16>(d_kv_src.ptr, 8U);
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.d_positions = byte_offset_const<int32_t>(d_pos.ptr, 2U);
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.kv_table.kv_base_va = byte_offset<void>(d_kv_pool.ptr, 8U);
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.kv_table.d_block_tables = byte_offset_const<uint32_t>(d_bt.ptr, 2U);
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.k_row_stride = -8LL;
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_app;
        p.v_row_stride = (static_cast<int64_t>(swa.n_kv) * swa.head_dim) + 4LL; // not % 8
        EXPECT_EQ(kv_cache_append_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    // Null, misaligned, eps, and stride checks on attn_prep_and_kv_append_bf16.
    {
        AttnPrepAppendParams p = base_prep;
        p.qkv_src = nullptr;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_out = nullptr;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_norm_w = nullptr;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.k_norm_w = nullptr;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.d_positions = nullptr;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.eps = -1.0e-6F;
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.eps = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.qkv_src = byte_offset_const<__nv_bfloat16>(d_q.ptr, 8U);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.q_out = byte_offset<__nv_bfloat16>(d_out.ptr, 8U);
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
        p = base_prep;
        p.qkv_row_stride = 16LL; // < min_stride
        EXPECT_EQ(attn_prep_and_kv_append_bf16(p, s), WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    expect_all_sentinel(d_out);
    expect_all_sentinel(d_kv_pool);
    expect_all_sentinel(d_scratch);
}

TEST(AttnNegativeGpuTest, GuardBlockIdWritePredicationNoFault) {
    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 8ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    // Real KvArena with hardware PROT_READ Zero-Page mapped at guard_block_id().
    // Any unpredicated write to guard_block_id() triggers cudaErrorIllegalAddress!
    auto swa_arena_out = KvArena::create(reservoir, quiescer,
                                         KvArenaConfig{.va_capacity_bytes = 2ULL * kVmmPageBytes,
                                                       .sub_block_bytes = kKvSubBlock64KiB});
    ASSERT_TRUE(swa_arena_out.ok()) << swa_arena_out.error;
    KvArena swa_arena = std::move(*swa_arena_out.value);

    auto global_arena_out = KvArena::create(reservoir, quiescer,
                                            KvArenaConfig{.va_capacity_bytes = 2ULL * kVmmPageBytes,
                                                          .sub_block_bytes = kKvSubBlock16KiB});
    ASSERT_TRUE(global_arena_out.ok()) << global_arena_out.error;
    KvArena global_arena = std::move(*global_arena_out.value);

    // 1. UnifiedKV & SplitKV SWA HD=256 against guard_block_id() (plus out-of-range block/pos).
    {
        const AttnLayerConfig swa_unified = make_swa_cfg();
        AttnLayerConfig swa_split = swa_unified;
        swa_split.kv_layout = KvStorageLayout::SplitKV;
        swa_split.ring_capacity_tokens = 0;

        constexpr int kMaxBlocks = 8;
        const uint32_t guard_id = swa_arena.guard_block_id();
        std::vector<uint32_t> h_bt(static_cast<size_t>(kMaxBlocks * 2), guard_id);
        h_bt[1] = guard_id + 5U; // Out-of-range ID also clamps to guard_block_id.
        const DevBuf<uint32_t> d_bt(h_bt);

        const AttnKvTableDeviceView kv_table{
            .kv_base_va = device_ptr_cast<void>(swa_arena.base_va()),
            .d_block_tables = d_bt.ptr,
            .max_logical_blocks_per_seq = kMaxBlocks,
            .guard_block_id = guard_id,
        };

        // Rows exercise: guard block 0, clamped guard block 1, pos >= table range, negative pos.
        const DevBuf<int32_t> d_pos(std::vector<int32_t>{0, 8, 500, -1});
        const size_t kv_elems = 4U * static_cast<size_t>(swa_unified.n_kv * swa_unified.head_dim);
        const DevBuf<__nv_bfloat16> d_k(
            std::vector<__nv_bfloat16>(kv_elems, __float2bfloat16_rn(0.5F)));
        const DevBuf<__nv_bfloat16> d_v(
            std::vector<__nv_bfloat16>(kv_elems, __float2bfloat16_rn(-0.25F)));

        ASSERT_EQ(kv_cache_append_bf16(AttnAppendParams{.k_src = d_k.ptr,
                                                        .v_src = d_v.ptr,
                                                        .total_rows = 4,
                                                        .d_positions = d_pos.ptr,
                                                        .kv_table = kv_table,
                                                        .cfg = swa_unified},
                                       stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        ASSERT_EQ(kv_cache_append_bf16(AttnAppendParams{.k_src = d_k.ptr,
                                                        .v_src = d_v.ptr,
                                                        .total_rows = 4,
                                                        .d_positions = d_pos.ptr,
                                                        .kv_table = kv_table,
                                                        .cfg = swa_split},
                                       stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        // attn_prep_and_kv_append_bf16 must predicate KV writes off while still producing valid Q.
        const size_t qkv_elems =
            4U * static_cast<size_t>((swa_unified.n_head + (2 * swa_unified.n_kv)) *
                                     swa_unified.head_dim);
        const size_t q_elems = 4U * static_cast<size_t>(swa_unified.n_head * swa_unified.head_dim);
        const DevBuf<__nv_bfloat16> d_qkv(
            std::vector<__nv_bfloat16>(qkv_elems, __float2bfloat16_rn(0.75F)));
        const DevBuf<__nv_bfloat16> d_norm_w(std::vector<__nv_bfloat16>(
            static_cast<size_t>(swa_unified.head_dim), __float2bfloat16_rn(1.0F)));
        DevBuf<__nv_bfloat16> d_q_out(q_elems);
        d_q_out.fill_sentinel(kSentinelByte, stream.get());
        const DeviceRopeTable rope256(256, 128, 10000.0, 2048LL);

        ASSERT_EQ(attn_prep_and_kv_append_bf16(AttnPrepAppendParams{.qkv_src = d_qkv.ptr,
                                                                    .q_out = d_q_out.ptr,
                                                                    .q_norm_w = d_norm_w.ptr,
                                                                    .k_norm_w = d_norm_w.ptr,
                                                                    .eps = 1.0e-6F,
                                                                    .rope_tab = rope256.view,
                                                                    .total_rows = 4,
                                                                    .d_positions = d_pos.ptr,
                                                                    .kv_table = kv_table,
                                                                    .cfg = swa_unified},
                                               stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        expect_all_finite_non_sentinel(d_q_out);
    }

    // 2. VOnly Global HD=512 k_eq_v against guard_block_id().
    {
        const AttnLayerConfig global_cfg = make_global_keqv_cfg();
        constexpr int kMaxBlocks = 8;
        const uint32_t guard_id = global_arena.guard_block_id();
        const DevBuf<uint32_t> d_bt(std::vector<uint32_t>(kMaxBlocks, guard_id));
        const AttnKvTableDeviceView kv_table{
            .kv_base_va = device_ptr_cast<void>(global_arena.base_va()),
            .d_block_tables = d_bt.ptr,
            .max_logical_blocks_per_seq = kMaxBlocks,
            .guard_block_id = guard_id,
        };

        const DevBuf<int32_t> d_pos(std::vector<int32_t>{0, 16, 500, -1});
        const size_t v_elems = 4U * static_cast<size_t>(global_cfg.n_kv * global_cfg.head_dim);
        const DevBuf<__nv_bfloat16> d_v(
            std::vector<__nv_bfloat16>(v_elems, __float2bfloat16_rn(0.5F)));

        ASSERT_EQ(kv_cache_append_bf16(AttnAppendParams{.k_src = nullptr,
                                                        .v_src = d_v.ptr,
                                                        .total_rows = 4,
                                                        .d_positions = d_pos.ptr,
                                                        .kv_table = kv_table,
                                                        .cfg = global_cfg},
                                       stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const size_t qkv_elems =
            4U * static_cast<size_t>((global_cfg.n_head + global_cfg.n_kv) * global_cfg.head_dim);
        const size_t q_elems = 4U * static_cast<size_t>(global_cfg.n_head * global_cfg.head_dim);
        const DevBuf<__nv_bfloat16> d_qkv(
            std::vector<__nv_bfloat16>(qkv_elems, __float2bfloat16_rn(0.6F)));
        const DevBuf<__nv_bfloat16> d_norm_w(std::vector<__nv_bfloat16>(
            static_cast<size_t>(global_cfg.head_dim), __float2bfloat16_rn(1.0F)));
        DevBuf<__nv_bfloat16> d_q_out(q_elems);
        d_q_out.fill_sentinel(kSentinelByte, stream.get());
        const DeviceRopeTable rope512(512, 64, 1000000.0, 2048LL);

        ASSERT_EQ(attn_prep_and_kv_append_bf16(AttnPrepAppendParams{.qkv_src = d_qkv.ptr,
                                                                    .q_out = d_q_out.ptr,
                                                                    .q_norm_w = d_norm_w.ptr,
                                                                    .k_norm_w = nullptr,
                                                                    .eps = 1.0e-6F,
                                                                    .rope_tab = rope512.view,
                                                                    .total_rows = 4,
                                                                    .d_positions = d_pos.ptr,
                                                                    .kv_table = kv_table,
                                                                    .cfg = global_cfg},
                                               stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        expect_all_finite_non_sentinel(d_q_out);
    }

    // Confirm PROT_READ Zero-Page bytes remain intact zeros and zero CUDA errors occurred.
    std::array<uint8_t, 256U> zero_probe{};
    zero_probe.fill(0xFFU);
    ASSERT_EQ(cudaMemcpy(zero_probe.data(), device_ptr_cast<const void>(swa_arena.guard_page_va()),
                         zero_probe.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const uint8_t b : zero_probe) {
        EXPECT_EQ(b, 0U);
    }
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(AttnNegativeGpuTest, CaptureSafetyRedControlAndAttnPrepareMatrix) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t s = stream.get();
    const int sm = device_sm_count();

    const AttnLayerConfig swa_hd256 = make_swa_cfg();
    const AttnLayerConfig splitd_keqv = make_global_keqv_cfg();
    const AttnLayerConfig splitd_kv{
        .n_head = 16,
        .n_kv = 1,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = KvStorageLayout::UnifiedKV,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };

    const DevBuf<__nv_bfloat16> d_q(
        std::vector<__nv_bfloat16>(16U * 512U, __float2bfloat16_rn(0.2F)));
    const DevBuf<__nv_bfloat16> d_norm_w(
        std::vector<__nv_bfloat16>(512U, __float2bfloat16_rn(1.0F)));
    const DevBuf<uint8_t> d_kv_pool(std::vector<uint8_t>(kKvSubBlock64KiB, 0U));
    const DevBuf<int32_t> d_pos(std::vector<int32_t>{0});
    const DevBuf<uint32_t> d_bt(std::vector<uint32_t>{0U});
    const DeviceRopeTable rope512(512, 64, 1000000.0, 2048LL);
    // Gate C+E Q-folding + 1-stage Vt shrinks rotary_pairs <= 64 decode SMEM to 24.75 KiB
    // (<= 48 KiB default, enabling 3 CTAs/SM); rotary_pairs > 64 exercises the > 48 KiB full-Kt
    // fallback (52.75 KiB). Gate F vectorized SIMT decode for HD <= 256 uses 0 B dynamic SMEM.
    const DeviceRopeTable rope512_full(512, 128, 1000000.0, 2048LL);

    const size_t split_bytes = attn_decode_scratch_bytes(1, 16, 512, 1024, 1, sm);
    ASSERT_GT(split_bytes, 0U);

    DevBuf<__nv_bfloat16> d_out(16U * 512U);
    DevBuf<std::byte> d_scratch(split_bytes);
    d_out.fill_sentinel();
    d_scratch.fill_sentinel();

    const AttnKvTableDeviceView kv_table{
        .kv_base_va = d_kv_pool.ptr,
        .d_block_tables = d_bt.ptr,
        .max_logical_blocks_per_seq = 1,
        .guard_block_id = 1U,
    };

    const AttnDecodeParams dec_hd512_keqv_direct{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .total_rows = 1,
        .d_positions = d_pos.ptr,
        .max_kv_len = 16,
        .k_norm_w = d_norm_w.ptr,
        .rope_tab = rope512_full.view,
        .kv_table = kv_table,
        .cfg = splitd_keqv,
        .sm_count = sm,
    };
    const AttnDecodeParams dec_hd512_keqv_split{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .total_rows = 1,
        .d_positions = d_pos.ptr,
        .max_kv_len = 1024,
        .k_norm_w = d_norm_w.ptr,
        .rope_tab = rope512_full.view,
        .kv_table = kv_table,
        .cfg = splitd_keqv,
        .sm_count = sm,
        .scratch = d_scratch.ptr,
        .scratch_bytes = d_scratch.bytes(),
    };
    const AttnDecodeParams dec_hd512_kv{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .total_rows = 1,
        .d_positions = d_pos.ptr,
        .max_kv_len = 16,
        .kv_table = kv_table,
        .cfg = splitd_kv,
        .sm_count = sm,
    };
    const AttnPrefillParams pre_hd256{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .q_len = 1,
        .q_offset = 0,
        .kv_len = 1,
        .seq_id = 0,
        .kv_table = kv_table,
        .cfg = swa_hd256,
    };
    const AttnPrefillParams pre_hd512_keqv{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .q_len = 1,
        .q_offset = 0,
        .kv_len = 1,
        .seq_id = 0,
        .k_norm_w = d_norm_w.ptr,
        .rope_tab = rope512.view,
        .kv_table = kv_table,
        .cfg = splitd_keqv,
    };

    // 1. Red control: unprepared > 48 KiB dynamic SMEM kernels must fail cleanly inside capture
    //    without corrupting the stream or recording any kernel nodes.
    {
        ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        ASSERT_EQ(cudaStreamIsCapturing(s, &cap_status), cudaSuccess);
        ASSERT_EQ(cap_status, cudaStreamCaptureStatusActive);

        EXPECT_EQ(attn_decode_paged_bf16(dec_hd512_keqv_direct, s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_decode_paged_bf16(dec_hd512_keqv_split, s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_decode_paged_bf16(dec_hd512_kv, s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(pre_hd256, s), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(attn_prefill_paged_bf16(pre_hd512_keqv, s), WARP_ERR_INVALID_ARG);

        ScopedCudaGraph empty_graph;
        ASSERT_EQ(cudaStreamEndCapture(s, &empty_graph.handle), cudaSuccess);
        ASSERT_NE(empty_graph.handle, nullptr);
        size_t num_nodes = 1U;
        ASSERT_EQ(cudaGraphGetNodes(empty_graph.handle, nullptr, &num_nodes), cudaSuccess);
        EXPECT_EQ(num_nodes, 0U);

        expect_all_sentinel(d_out);
        expect_all_sentinel(d_scratch);
    }

    // 2. Dynamic SMEM / attn_prepare verification across ALL valid Phase 06 geometries + rejects.
    for (const int hd : {64, 128, 256}) {
        for (const int window : {0, 1024}) {
            for (const KvStorageLayout layout :
                 {KvStorageLayout::UnifiedKV, KvStorageLayout::SplitKV}) {
                const AttnLayerConfig cfg{
                    .n_head = 16,
                    .n_kv = 8,
                    .head_dim = hd,
                    .window_size = window,
                    .attn_scale = 1.0F,
                    .k_eq_v = false,
                    .kv_layout = layout,
                    .sub_block_bytes = kKvSubBlock64KiB,
                    .ring_capacity_tokens = 0,
                    .max_chunk_tokens = 1,
                };
                EXPECT_EQ(attn_prepare(cfg), WARP_OK) << "hd=" << hd << " window=" << window;
            }
            // k_eq_v = true is unsupported for HD in {64, 128, 256}.
            const AttnLayerConfig bad_keqv{
                .n_head = 16,
                .n_kv = 1,
                .head_dim = hd,
                .window_size = window,
                .attn_scale = 1.0F,
                .k_eq_v = true,
                .kv_layout = KvStorageLayout::VOnly,
                .sub_block_bytes = kKvSubBlock16KiB,
            };
            EXPECT_EQ(attn_prepare(bad_keqv), WARP_ERR_INVALID_ARG);
        }
    }

    for (const int window : {0, 1024}) {
        const AttnLayerConfig hd512_keqv{
            .n_head = 16,
            .n_kv = 1,
            .head_dim = 512,
            .window_size = window,
            .attn_scale = 1.0F,
            .k_eq_v = true,
            .kv_layout = KvStorageLayout::VOnly,
            .sub_block_bytes = kKvSubBlock16KiB,
        };
        EXPECT_EQ(attn_prepare(hd512_keqv), WARP_OK) << "hd=512 keqv=true window=" << window;

        for (const KvStorageLayout layout :
             {KvStorageLayout::UnifiedKV, KvStorageLayout::SplitKV}) {
            const AttnLayerConfig hd512_kv{
                .n_head = 16,
                .n_kv = 1,
                .head_dim = 512,
                .window_size = window,
                .attn_scale = 1.0F,
                .k_eq_v = false,
                .kv_layout = layout,
                .sub_block_bytes = kKvSubBlock64KiB,
            };
            EXPECT_EQ(attn_prepare(hd512_kv), WARP_OK) << "hd=512 keqv=false window=" << window;
        }
    }

    // Invalid configs rejected by attn_prepare.
    for (const int bad_hd : {0, -64, 32, 96, 1024}) {
        AttnLayerConfig cfg = swa_hd256;
        cfg.head_dim = bad_hd;
        cfg.ring_capacity_tokens = 0;
        EXPECT_EQ(attn_prepare(cfg), WARP_ERR_INVALID_ARG);
    }
    {
        AttnLayerConfig c = splitd_keqv;
        c.kv_layout = KvStorageLayout::UnifiedKV;
        EXPECT_EQ(attn_prepare(c), WARP_ERR_INVALID_ARG);

        c = swa_hd256;
        c.kv_layout = KvStorageLayout::VOnly;
        EXPECT_EQ(attn_prepare(c), WARP_ERR_INVALID_ARG);

        c = splitd_keqv;
        c.n_head = 32; // G = 32 > 16
        EXPECT_EQ(attn_prepare(c), WARP_ERR_INVALID_ARG);

        c = swa_hd256;
        c.sub_block_bytes = 128U * 1024U;
        EXPECT_EQ(attn_prepare(c), WARP_ERR_INVALID_ARG);

        c = swa_hd256;
        c.ring_capacity_tokens = 1024; // < W - 1 + max_chunk (512)
        EXPECT_EQ(attn_prepare(c), WARP_ERR_INVALID_ARG);
    }

    // 3. Positive confirmation + kernel SMEM/register/spill attribute audit via captured graphs.
    {
        auto audit_graph_kernels = [](cudaGraph_t graph, size_t max_allowed_smem,
                                      bool strict_lt_max_dyn, size_t& kernel_nodes,
                                      size_t& max_total_smem, const void*& any_func,
                                      const void*& static_smem_func) {
            size_t num_nodes = 0U;
            ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
            std::vector<cudaGraphNode_t> nodes(num_nodes);
            ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), cudaSuccess);

            kernel_nodes = 0U;
            max_total_smem = 0U;
            for (const cudaGraphNode_t node : nodes) {
                cudaGraphNodeType node_type = cudaGraphNodeTypeEmpty;
                ASSERT_EQ(cudaGraphNodeGetType(node, &node_type), cudaSuccess);
                if (node_type != cudaGraphNodeTypeKernel) {
                    continue;
                }
                ++kernel_nodes;

                cudaKernelNodeParams kp{};
                ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &kp), cudaSuccess);
                ASSERT_NE(kp.func, nullptr);

                cudaFuncAttributes attr{};
                ASSERT_EQ(cudaFuncGetAttributes(&attr, kp.func), cudaSuccess);

                const size_t dyn_smem = static_cast<size_t>(kp.sharedMemBytes);
                const size_t total_smem = attr.sharedSizeBytes + dyn_smem;
                EXPECT_LE(total_smem, max_allowed_smem);
                if (strict_lt_max_dyn) {
                    EXPECT_LT(total_smem, warp::kernels::kMaxDynamicSmemBytes);
                }
                EXPECT_EQ(attr.localSizeBytes, 0U);
                EXPECT_LE(attr.numRegs, 255);
                if (dyn_smem > warp::kernels::kDefaultMaxDynamicSmemBytes) {
                    EXPECT_GE(static_cast<size_t>(attr.maxDynamicSharedSizeBytes), dyn_smem);
                }

                max_total_smem = std::max(max_total_smem, total_smem);
                if (any_func == nullptr) {
                    any_func = kp.func;
                }
                if (attr.sharedSizeBytes > 0U && static_smem_func == nullptr) {
                    static_smem_func = kp.func;
                }
            }
        };

        const void* any_kernel_func = nullptr;
        const void* static_smem_kernel_func = nullptr;

        // 3a. Split-D graph: all HD=512 prefill/decode x Causal/SWA x k_eq_v in {true, false}.
        {
            ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
            for (const int window : {0, 1024}) {
                for (const bool keqv : {true, false}) {
                    const AttnLayerConfig cfg{
                        .n_head = 16,
                        .n_kv = 1,
                        .head_dim = 512,
                        .window_size = window,
                        .attn_scale = 1.0F,
                        .k_eq_v = keqv,
                        .kv_layout = keqv ? KvStorageLayout::VOnly : KvStorageLayout::UnifiedKV,
                        .sub_block_bytes = keqv ? kKvSubBlock16KiB : kKvSubBlock64KiB,
                    };
                    const AttnPrefillParams pre{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .q_len = 1,
                        .q_offset = 0,
                        .kv_len = 1,
                        .seq_id = 0,
                        .k_norm_w = keqv ? d_norm_w.ptr : nullptr,
                        .rope_tab = keqv ? rope512.view : warp::kernels::RopeTab{},
                        .kv_table = kv_table,
                        .cfg = cfg,
                    };
                    EXPECT_EQ(attn_prefill_paged_bf16(pre, s), WARP_OK);

                    const AttnDecodeParams dec_direct{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .total_rows = 1,
                        .d_positions = d_pos.ptr,
                        .max_kv_len = 16,
                        .k_norm_w = keqv ? d_norm_w.ptr : nullptr,
                        .rope_tab = keqv ? rope512.view : warp::kernels::RopeTab{},
                        .kv_table = kv_table,
                        .cfg = cfg,
                        .sm_count = sm,
                    };
                    EXPECT_EQ(attn_decode_paged_bf16(dec_direct, s), WARP_OK);

                    const size_t req_scratch =
                        attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, 1024, cfg.n_kv, sm);
                    ASSERT_LE(req_scratch, d_scratch.bytes());
                    const AttnDecodeParams dec_split{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .total_rows = 1,
                        .d_positions = d_pos.ptr,
                        .max_kv_len = 1024,
                        .k_norm_w = keqv ? d_norm_w.ptr : nullptr,
                        .rope_tab = keqv ? rope512.view : warp::kernels::RopeTab{},
                        .kv_table = kv_table,
                        .cfg = cfg,
                        .sm_count = sm,
                        .scratch = d_scratch.ptr,
                        .scratch_bytes = req_scratch,
                    };
                    EXPECT_EQ(attn_decode_paged_bf16(dec_split, s), WARP_OK);
                }
            }

            ScopedCudaGraph splitd_graph;
            ASSERT_EQ(cudaStreamEndCapture(s, &splitd_graph.handle), cudaSuccess);
            ASSERT_NE(splitd_graph.handle, nullptr);

            size_t splitd_nodes = 0U;
            size_t max_splitd_total_smem = 0U;
            ASSERT_NO_FATAL_FAILURE(audit_graph_kernels(
                splitd_graph.handle, kAttnSplitDMaxSmemBytes, true, splitd_nodes,
                max_splitd_total_smem, any_kernel_func, static_smem_kernel_func));
            EXPECT_GE(splitd_nodes, 16U);
            EXPECT_GT(max_splitd_total_smem, warp::kernels::kDefaultMaxDynamicSmemBytes);

            ScopedCudaGraphExec splitd_exec;
            ASSERT_EQ(cudaGraphInstantiate(&splitd_exec.handle, splitd_graph.handle, 0ULL),
                      cudaSuccess);
            ASSERT_NE(splitd_exec.handle, nullptr);
        }

        // 3b. FA2 graph: all HD in {64, 128, 256} prefill/decode x Causal/SWA.
        {
            ASSERT_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), cudaSuccess);
            for (const int hd : {64, 128, 256}) {
                for (const int window : {0, 1024}) {
                    const AttnLayerConfig cfg{
                        .n_head = 16,
                        .n_kv = 8,
                        .head_dim = hd,
                        .window_size = window,
                        .attn_scale = 1.0F,
                        .k_eq_v = false,
                        .kv_layout = KvStorageLayout::UnifiedKV,
                        .sub_block_bytes = kKvSubBlock64KiB,
                    };
                    const AttnPrefillParams pre{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .q_len = 1,
                        .q_offset = 0,
                        .kv_len = 1,
                        .seq_id = 0,
                        .kv_table = kv_table,
                        .cfg = cfg,
                    };
                    EXPECT_EQ(attn_prefill_paged_bf16(pre, s), WARP_OK);

                    const AttnDecodeParams dec_direct{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .total_rows = 1,
                        .d_positions = d_pos.ptr,
                        .max_kv_len = 16,
                        .kv_table = kv_table,
                        .cfg = cfg,
                        .sm_count = sm,
                    };
                    EXPECT_EQ(attn_decode_paged_bf16(dec_direct, s), WARP_OK);

                    const size_t req_scratch =
                        attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, 1024, cfg.n_kv, sm);
                    ASSERT_LE(req_scratch, d_scratch.bytes());
                    const AttnDecodeParams dec_split{
                        .q = d_q.ptr,
                        .out = d_out.ptr,
                        .total_rows = 1,
                        .d_positions = d_pos.ptr,
                        .max_kv_len = 1024,
                        .kv_table = kv_table,
                        .cfg = cfg,
                        .sm_count = sm,
                        .scratch = d_scratch.ptr,
                        .scratch_bytes = req_scratch,
                    };
                    EXPECT_EQ(attn_decode_paged_bf16(dec_split, s), WARP_OK);
                }
            }

            ScopedCudaGraph fa2_graph;
            ASSERT_EQ(cudaStreamEndCapture(s, &fa2_graph.handle), cudaSuccess);
            ASSERT_NE(fa2_graph.handle, nullptr);

            size_t fa2_nodes = 0U;
            size_t max_fa2_total_smem = 0U;
            ASSERT_NO_FATAL_FAILURE(audit_graph_kernels(
                fa2_graph.handle, warp::kernels::kMaxDynamicSmemBytes, false, fa2_nodes,
                max_fa2_total_smem, any_kernel_func, static_smem_kernel_func));
            EXPECT_GE(fa2_nodes, 24U);
            EXPECT_GT(max_fa2_total_smem, warp::kernels::kDefaultMaxDynamicSmemBytes);

            ScopedCudaGraphExec fa2_exec;
            ASSERT_EQ(cudaGraphInstantiate(&fa2_exec.handle, fa2_graph.handle, 0ULL), cudaSuccess);
            ASSERT_NE(fa2_exec.handle, nullptr);
        }

        // 3c. Red control: rejecting dynamic SMEM > 101,376 B (and static + dynamic > 101,376 B).
        ASSERT_NE(any_kernel_func, nullptr);
        ASSERT_NE(static_smem_kernel_func, nullptr);
        EXPECT_EQ(warp::kernels::prepare_dynamic_smem(any_kernel_func,
                                                      warp::kernels::kMaxDynamicSmemBytes + 1U),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp::kernels::prepare_dynamic_smem(static_smem_kernel_func,
                                                      warp::kernels::kMaxDynamicSmemBytes + 1U),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp::kernels::prepare_dynamic_smem(static_smem_kernel_func,
                                                      warp::kernels::kMaxDynamicSmemBytes),
                  WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

} // namespace
} // namespace warp::attn
