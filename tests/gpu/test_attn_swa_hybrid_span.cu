#include "vmm_test_helpers.cuh"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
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
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

using warp::vmm_test::device_ptr_cast;
using warp::vmm_test::ScopedCudaStream;
using warp::vmm_test::ScopedStreamRegistration;

constexpr uint16_t kOutSentinelBits = 0x7F7FU;
constexpr uint16_t kKvPadSentinelBits = 0xC2F7U;
constexpr int kTrailingGuardLogicalBlocks = 4;
constexpr int kSwaHeads = 16;
constexpr int kSwaKvHeads = 8;
constexpr int kSwaHd = 256;
constexpr int kSwaWindow = 1024;
constexpr float kSwaScale = 0.0625F;

__global__ void fill_u16_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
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
    ~DevBuf() noexcept {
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
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(
            cudaMemcpyAsync(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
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

    void fill_bf16_sentinel(cudaStream_t stream, uint16_t bits = kOutSentinelBits) const {
        static_assert(sizeof(T) == sizeof(uint16_t));
        launch_fill_u16(ptr, count, bits, stream);
    }
};

struct VmmContext {
    ScopedCudaStream stream;
    VmmDriverOps ops{};
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    std::unique_ptr<StreamQuiescer> quiescer;
    std::unique_ptr<ScopedStreamRegistration> stream_reg;
    ScratchArena scratch;

    void init(size_t max_pages, size_t scratch_slab_pages = 8U) {
        ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

        auto ops_out = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_out.ok()) << ops_out.error;
        ops = *ops_out.value;

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = max_pages;
        res_cfg.init_stream = stream.handle();
        auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir = std::move(*res_out.value);

        quiescer = std::make_unique<StreamQuiescer>(ops);
        stream_reg = std::make_unique<ScopedStreamRegistration>(*quiescer, stream.handle());
        ASSERT_EQ(stream_reg->register_now(), WARP_OK);

        ScratchArenaConfig sc_cfg{};
        sc_cfg.slab_bytes = static_cast<uint64_t>(scratch_slab_pages) * kVmmPageBytes;
        sc_cfg.encoder_region_bytes = kVmmPageBytes;
        auto sc_out = ScratchArena::create(*reservoir, *quiescer, sc_cfg);
        ASSERT_TRUE(sc_out.ok()) << sc_out.error;
        scratch = std::move(*sc_out.value);
    }
};

struct PagedKvState {
    KvArena kv;
    ScratchSlice bt_slice{};
    AttnKvTableDeviceView view{};
    KvBlockGeometry geom{};

    void init(VmmContext& env, const AttnLayerConfig& cfg, int max_tokens, uint32_t seed) {
        ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
        const int logical_blocks = (cfg.ring_capacity_tokens > 0)
                                       ? (cfg.ring_capacity_tokens / geom.block_tokens)
                                       : ((max_tokens + geom.block_tokens - 1) / geom.block_tokens);
        ASSERT_GT(logical_blocks, 0);

        const int max_logical = logical_blocks + kTrailingGuardLogicalBlocks;
        const size_t live_needed = static_cast<size_t>(logical_blocks) *
                                   static_cast<size_t>(geom.block_ids_per_logical_block);
        const auto blocks_per_page = static_cast<uint32_t>(kVmmPageBytes / cfg.sub_block_bytes);
        const size_t decoy_count = static_cast<size_t>(blocks_per_page) + 3U;
        const size_t total_acquire = live_needed + decoy_count;
        const size_t needed_pages = (total_acquire + blocks_per_page - 1U) / blocks_per_page;

        KvArenaConfig kv_cfg{};
        kv_cfg.va_capacity_bytes = static_cast<uint64_t>(needed_pages + 2U) * kVmmPageBytes;
        kv_cfg.sub_block_bytes = cfg.sub_block_bytes;
        auto kv_out = KvArena::create(*env.reservoir, *env.quiescer, kv_cfg);
        ASSERT_TRUE(kv_out.ok()) << kv_out.error;
        kv = std::move(*kv_out.value);

        std::vector<uint32_t> acquired;
        acquired.reserve(total_acquire);
        for (size_t i = 0U; i < total_acquire; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok()) << blk.error;
            acquired.push_back(*blk.value);
        }

        std::mt19937 rng(seed);
        std::shuffle(acquired.begin(), acquired.end(), rng);
        for (size_t i = live_needed; i < total_acquire; ++i) {
            ASSERT_EQ(kv.release_block(acquired[i]), WARP_OK);
        }
        acquired.resize(live_needed);

        const VirtualArena& va = kv.virtual_arena();
        for (size_t p = 0U; p < va.usable_pages(); ++p) {
            if (va.is_page_mapped(p)) {
                launch_fill_u16(device_ptr_cast<void>(va.page_va(p)),
                                static_cast<size_t>(kVmmPageBytes) / sizeof(uint16_t),
                                kKvPadSentinelBits, env.stream.get());
            }
        }

        const size_t table_entries = static_cast<size_t>(max_logical) *
                                     static_cast<size_t>(geom.block_ids_per_logical_block);
        std::vector<uint32_t> host_table(table_entries, kv.guard_block_id());
        std::copy(acquired.begin(), acquired.end(), host_table.begin());

        auto slice_out =
            env.scratch.alloc(table_entries * sizeof(uint32_t), kAttnScratchAlignBytes);
        ASSERT_TRUE(slice_out.ok()) << slice_out.error;
        bt_slice = *slice_out.value;

        ASSERT_EQ(kv.upload_block_table_async(bt_slice.va, table_entries, host_table,
                                              env.stream.handle()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

        view = AttnKvTableDeviceView{
            .kv_base_va = device_ptr_cast<void>(kv.base_va()),
            .d_block_tables = device_ptr_cast<const uint32_t>(bt_slice.va),
            .max_logical_blocks_per_seq = max_logical,
            .guard_block_id = kv.guard_block_id(),
        };
    }
};

[[nodiscard]] AttnLayerConfig make_swa_cfg(int ring_capacity_tokens = 0,
                                           int max_chunk_tokens = 512) noexcept {
    return AttnLayerConfig{
        .n_head = kSwaHeads,
        .n_kv = kSwaKvHeads,
        .head_dim = kSwaHd,
        .window_size = kSwaWindow,
        .attn_scale = kSwaScale,
        .k_eq_v = false,
        .kv_layout = KvStorageLayout::UnifiedKV,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = ring_capacity_tokens,
        .max_chunk_tokens = max_chunk_tokens,
    };
}

[[nodiscard]] uint16_t bf16_bits(__nv_bfloat16 x) noexcept {
    uint16_t bits = 0U;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_signed(uint32_t& state, float amp) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * amp;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_bf16_tensor(int rows, int n_heads, int hd, float amp,
                                                          bool is_value, uint32_t seed) {
    std::vector<__nv_bfloat16> out(static_cast<size_t>(rows) * static_cast<size_t>(n_heads) *
                                   static_cast<size_t>(hd));
    uint32_t rng = seed;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t base =
                ((static_cast<size_t>(r) * static_cast<size_t>(n_heads)) + static_cast<size_t>(h)) *
                static_cast<size_t>(hd);
            for (int d = 0; d < hd; ++d) {
                float v = rand_signed(rng, amp);
                if (is_value) {
                    v = (0.35F * std::sin((0.029F * static_cast<float>(r)) +
                                          (0.13F * static_cast<float>(d)) +
                                          (0.37F * static_cast<float>(h)))) +
                        (0.35F * v);
                }
                out[base + static_cast<size_t>(d)] = __float2bfloat16_rn(v);
            }
        }
    }
    return out;
}

void expect_no_sentinel_and_finite(std::span<const __nv_bfloat16> buf, std::string_view label) {
    for (size_t i = 0U; i < buf.size(); ++i) {
        ASSERT_NE(bf16_bits(buf[i]), kOutSentinelBits) << label << ": sentinel at idx " << i;
        ASSERT_TRUE(std::isfinite(__bfloat162float(buf[i])))
            << label << ": non-finite at idx " << i;
    }
}

void append_kv_range(const AttnLayerConfig& cfg, const AttnKvTableDeviceView& kv_view,
                     std::span<const __nv_bfloat16> k_all, std::span<const __nv_bfloat16> v_all,
                     int pos_start, int count, cudaStream_t stream) {
    const size_t row_elems = static_cast<size_t>(cfg.n_kv) * static_cast<size_t>(cfg.head_dim);
    const std::vector<__nv_bfloat16> k_slice(
        k_all.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(pos_start) * row_elems),
        k_all.begin() +
            static_cast<std::ptrdiff_t>(static_cast<size_t>(pos_start + count) * row_elems));
    const std::vector<__nv_bfloat16> v_slice(
        v_all.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(pos_start) * row_elems),
        v_all.begin() +
            static_cast<std::ptrdiff_t>(static_cast<size_t>(pos_start + count) * row_elems));
    std::vector<int32_t> h_pos(static_cast<size_t>(count));
    std::iota(h_pos.begin(), h_pos.end(), pos_start);

    DevBuf<__nv_bfloat16> d_k(k_slice);
    DevBuf<__nv_bfloat16> d_v(v_slice);
    DevBuf<int32_t> d_pos(h_pos);

    const AttnAppendParams app{
        .k_src = d_k.ptr,
        .v_src = d_v.ptr,
        .total_rows = count,
        .d_positions = d_pos.ptr,
        .kv_table = kv_view,
        .cfg = cfg,
    };
    ASSERT_EQ(kv_cache_append_bf16(app, stream), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
}

[[nodiscard]] bool oracle_mask_allows(int q_pos, int k_pos, int window_size,
                                      std::span<const AttnBidirSpan> spans) noexcept {
    const int min_k = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    if (k_pos < min_k) {
        return false;
    }
    if (k_pos <= q_pos) {
        return true;
    }
    for (const AttnBidirSpan& s : spans) {
        if (q_pos >= s.start && q_pos < s.end && k_pos >= s.start && k_pos < s.end) {
            return true;
        }
    }
    return false;
}

struct ParityMetrics {
    double cosine = 0.0;
    double max_abs_err = 0.0;
};

// Independent FP64 clean-room oracle for paged SWA + bidirectional spans.
[[nodiscard]] ParityMetrics compare_against_fp64_swa_hybrid_oracle(
    std::span<const __nv_bfloat16> q_chunk, std::span<const __nv_bfloat16> k_all,
    std::span<const __nv_bfloat16> v_all, std::span<const __nv_bfloat16> got_out, int q_offset,
    int kv_len, const AttnLayerConfig& cfg, std::span<const AttnBidirSpan> spans,
    std::span<const int> local_q_rows) {
    const int group_size = cfg.n_head / cfg.n_kv;
    const auto scale_d = static_cast<double>(cfg.attn_scale);

    double dot_rg = 0.0;
    double norm_r = 0.0;
    double norm_g = 0.0;
    double max_abs = 0.0;

    std::vector<int> active_k;
    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(cfg.head_dim), 0.0);

    for (const int local_r : local_q_rows) {
        const int q_pos = q_offset + local_r;
        active_k.clear();
        for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
            if (oracle_mask_allows(q_pos, k_pos, cfg.window_size, spans)) {
                active_k.push_back(k_pos);
            }
        }
        scores.resize(active_k.size());

        for (int h = 0; h < cfg.n_head; ++h) {
            const int kv_h = h / group_size;
            const size_t q_base =
                ((static_cast<size_t>(local_r) * static_cast<size_t>(cfg.n_head)) +
                 static_cast<size_t>(h)) *
                static_cast<size_t>(cfg.head_dim);

            double m = -std::numeric_limits<double>::infinity();
            for (size_t idx = 0U; idx < active_k.size(); ++idx) {
                const int k_pos = active_k[idx];
                const size_t k_base =
                    ((static_cast<size_t>(k_pos) * static_cast<size_t>(cfg.n_kv)) +
                     static_cast<size_t>(kv_h)) *
                    static_cast<size_t>(cfg.head_dim);
                double dp = 0.0;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    dp += static_cast<double>(
                              __bfloat162float(q_chunk[q_base + static_cast<size_t>(d)])) *
                          static_cast<double>(
                              __bfloat162float(k_all[k_base + static_cast<size_t>(d)]));
                }
                const double s = dp * scale_d;
                scores[idx] = s;
                m = std::max(m, s);
            }

            double sum_exp = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t idx = 0U; idx < active_k.size(); ++idx) {
                const double w = std::exp(scores[idx] - m);
                sum_exp += w;
                const int k_pos = active_k[idx];
                const size_t v_base =
                    ((static_cast<size_t>(k_pos) * static_cast<size_t>(cfg.n_kv)) +
                     static_cast<size_t>(kv_h)) *
                    static_cast<size_t>(cfg.head_dim);
                for (int d = 0; d < cfg.head_dim; ++d) {
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(__bfloat162float(
                                                           v_all[v_base + static_cast<size_t>(d)]));
                }
            }

            const double inv = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (int d = 0; d < cfg.head_dim; ++d) {
                const double ref_v = acc[static_cast<size_t>(d)] * inv;
                const double got_v =
                    static_cast<double>(__bfloat162float(got_out[q_base + static_cast<size_t>(d)]));
                dot_rg += ref_v * got_v;
                norm_r += ref_v * ref_v;
                norm_g += got_v * got_v;
                max_abs = std::max(max_abs, std::abs(ref_v - got_v));
            }
        }
    }

    const double denom = std::sqrt(norm_r) * std::sqrt(norm_g);
    return ParityMetrics{
        .cosine = (denom > 0.0) ? (dot_rg / denom) : 0.0,
        .max_abs_err = max_abs,
    };
}

[[nodiscard]] double max_row_range_abs_diff(std::span<const __nv_bfloat16> a,
                                            std::span<const __nv_bfloat16> b, int row_beg,
                                            int row_end, int n_head, int hd) noexcept {
    const size_t row_elems = static_cast<size_t>(n_head) * static_cast<size_t>(hd);
    double max_d = 0.0;
    for (int r = row_beg; r < row_end; ++r) {
        const size_t base = static_cast<size_t>(r) * row_elems;
        for (size_t i = 0U; i < row_elems; ++i) {
            max_d = std::max(max_d, std::abs(static_cast<double>(__bfloat162float(a[base + i])) -
                                             static_cast<double>(__bfloat162float(b[base + i]))));
        }
    }
    return max_d;
}

void expect_row_range_bit_exact(std::span<const __nv_bfloat16> a, std::span<const __nv_bfloat16> b,
                                int row_beg, int row_end, int n_head, int hd,
                                std::string_view label) {
    const size_t row_elems = static_cast<size_t>(n_head) * static_cast<size_t>(hd);
    for (int r = row_beg; r < row_end; ++r) {
        const size_t base = static_cast<size_t>(r) * row_elems;
        for (size_t i = 0U; i < row_elems; ++i) {
            ASSERT_EQ(bf16_bits(a[base + i]), bf16_bits(b[base + i]))
                << label << ": mismatch at row=" << r << " elem=" << i;
        }
    }
}

void perturb_kv_rows(std::vector<__nv_bfloat16>& k, std::vector<__nv_bfloat16>& v, int row_beg,
                     int row_end, int n_kv, int hd) {
    const size_t row_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(hd);
    for (int r = row_beg; r < row_end; ++r) {
        const size_t base = static_cast<size_t>(r) * row_elems;
        for (size_t i = 0U; i < row_elems; ++i) {
            k[base + i] = __float2bfloat16_rn(-2.5F * __bfloat162float(k[base + i]));
            v[base + i] = __float2bfloat16_rn(-2.0F * __bfloat162float(v[base + i]) + 0.8F);
        }
    }
}

[[nodiscard]] std::vector<int> build_chunk_sample_rows(int q_len, int q_offset,
                                                       std::span<const AttnBidirSpan> spans) {
    std::vector<int> rows;
    for (int r = 0; r < q_len; r += 16) {
        rows.push_back(r);
    }
    for (int b = 0; b < q_len; b += 64) {
        rows.push_back(b);
        if ((b + 63) < q_len) {
            rows.push_back(b + 63);
        }
    }
    rows.push_back(q_len - 1);
    for (const AttnBidirSpan& s : spans) {
        for (const int abs_p : {s.start - 2, s.start - 1, s.start, s.start + 1,
                                (s.start + s.end) / 2, s.end - 2, s.end - 1, s.end, s.end + 1}) {
            const int local = abs_p - q_offset;
            if (local >= 0 && local < q_len) {
                rows.push_back(local);
            }
        }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

TEST(AttnSwaHybridSpanGpuTest, SingleImageBoiEoiCausalityAndBidirIsolation) {
    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(32U));

    // Layout (kv_len = 340): text [0, 19), BOI=19, image [20, 300) (280 tok), EOI=300, suffix.
    constexpr int kSeqLen = 340;
    const AttnLayerConfig cfg = make_swa_cfg(0, 512);
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    PagedKvState paged;
    ASSERT_NO_FATAL_FAILURE(paged.init(env, cfg, kSeqLen, 101U));

    const auto h_q = make_bf16_tensor(kSeqLen, kSwaHeads, kSwaHd, 1.2F, false, 11U);
    const auto h_k = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 1.2F, false, 23U);
    const auto h_v = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 0.6F, true, 37U);
    ASSERT_NO_FATAL_FAILURE(
        append_kv_range(cfg, paged.view, h_k, h_v, 0, kSeqLen, env.stream.get()));

    const std::vector<AttnBidirSpan> h_spans{{20, 300}};
    ASSERT_EQ(validate_attn_bidir_spans(h_spans, kSeqLen), WARP_OK);
    DevBuf<AttnBidirSpan> d_spans(h_spans);
    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kSeqLen) * kSwaHeads * kSwaHd);
    d_out.fill_bf16_sentinel(env.stream.get());

    const AttnPrefillParams p{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .q_len = kSeqLen,
        .q_offset = 0,
        .kv_len = kSeqLen,
        .seq_id = 0,
        .kv_table = paged.view,
        .cfg = cfg,
        .d_bidir_spans = d_spans.ptr,
        .num_bidir_spans = static_cast<int>(h_spans.size()),
    };
    ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

    const auto out_base = d_out.download(env.stream.get());
    ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(out_base, "single_img"));

    std::vector<int> all_rows(static_cast<size_t>(kSeqLen));
    std::iota(all_rows.begin(), all_rows.end(), 0);
    const ParityMetrics metrics = compare_against_fp64_swa_hybrid_oracle(
        h_q, h_k, h_v, out_base, 0, kSeqLen, cfg, h_spans, all_rows);
    EXPECT_GT(metrics.cosine, 0.99995);
    EXPECT_LT(metrics.max_abs_err, 1.0e-2);

    // Probe 1: Perturb image tail [250, 300). Prefix text [0, 19) + BOI (19) MUST be bit-exact
    // unchanged; early image [20, 50) + EOI/suffix MUST change.
    {
        auto k_mod = h_k;
        auto v_mod = h_v;
        perturb_kv_rows(k_mod, v_mod, 250, 300, kSwaKvHeads, kSwaHd);
        ASSERT_NO_FATAL_FAILURE(
            append_kv_range(cfg, paged.view, k_mod, v_mod, 250, 50, env.stream.get()));
        d_out.fill_bf16_sentinel(env.stream.get());
        ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);
        const auto out_mod = d_out.download(env.stream.get());

        ASSERT_NO_FATAL_FAILURE(
            expect_row_range_bit_exact(out_base, out_mod, 0, 20, kSwaHeads, kSwaHd, "prefix+BOI"));
        EXPECT_GT(max_row_range_abs_diff(out_base, out_mod, 20, 50, kSwaHeads, kSwaHd), 5.0e-2)
            << "Early image tokens failed to attend bidirectionally to image tail";
        EXPECT_GT(max_row_range_abs_diff(out_base, out_mod, 300, 340, kSwaHeads, kSwaHd), 5.0e-2)
            << "EOI/suffix failed to attend causally to image";

        // Restore clean KV tail.
        ASSERT_NO_FATAL_FAILURE(
            append_kv_range(cfg, paged.view, h_k, h_v, 250, 50, env.stream.get()));
    }

    // Probe 2: Perturb EOI (300) and suffix [301, 340). Image [20, 300) MUST be bit-exact
    // unchanged; perturbing only [301, 340) MUST leave EOI (300) bit-exact unchanged.
    {
        auto k_mod = h_k;
        auto v_mod = h_v;
        perturb_kv_rows(k_mod, v_mod, 301, 340, kSwaKvHeads, kSwaHd);
        ASSERT_NO_FATAL_FAILURE(
            append_kv_range(cfg, paged.view, k_mod, v_mod, 301, 39, env.stream.get()));
        d_out.fill_bf16_sentinel(env.stream.get());
        ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);
        const auto out_suffix = d_out.download(env.stream.get());

        ASSERT_NO_FATAL_FAILURE(expect_row_range_bit_exact(
            out_base, out_suffix, 0, 301, kSwaHeads, kSwaHd, "prefix+BOI+image+EOI vs suffix"));

        perturb_kv_rows(k_mod, v_mod, 300, 301, kSwaKvHeads, kSwaHd);
        ASSERT_NO_FATAL_FAILURE(
            append_kv_range(cfg, paged.view, k_mod, v_mod, 300, 1, env.stream.get()));
        d_out.fill_bf16_sentinel(env.stream.get());
        ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);
        const auto out_eoi = d_out.download(env.stream.get());

        ASSERT_NO_FATAL_FAILURE(expect_row_range_bit_exact(out_base, out_eoi, 0, 300, kSwaHeads,
                                                           kSwaHd, "image vs EOI"));
    }
}

TEST(AttnSwaHybridSpanGpuTest, MultiImageTwoSpansStrictSpanIsolation) {
    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(32U));

    // Layout (kv_len = 640):
    //   text [0, 14), BOI 14, image0 [15, 295), EOI 295,
    //   inter-text [296, 334), BOI 334, image1 [335, 615), EOI 615, suffix [616, 640).
    constexpr int kSeqLen = 640;
    const AttnLayerConfig cfg = make_swa_cfg(0, 1024);
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    PagedKvState paged;
    ASSERT_NO_FATAL_FAILURE(paged.init(env, cfg, kSeqLen, 202U));

    const auto h_q = make_bf16_tensor(kSeqLen, kSwaHeads, kSwaHd, 1.2F, false, 41U);
    const auto h_k = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 1.2F, false, 53U);
    const auto h_v = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 0.6F, true, 67U);
    ASSERT_NO_FATAL_FAILURE(
        append_kv_range(cfg, paged.view, h_k, h_v, 0, kSeqLen, env.stream.get()));

    const std::vector<AttnBidirSpan> h_spans{{15, 295}, {335, 615}};
    ASSERT_EQ(validate_attn_bidir_spans(h_spans, kSeqLen), WARP_OK);
    DevBuf<AttnBidirSpan> d_spans(h_spans);
    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kSeqLen) * kSwaHeads * kSwaHd);
    d_out.fill_bf16_sentinel(env.stream.get());

    const AttnPrefillParams p{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .q_len = kSeqLen,
        .q_offset = 0,
        .kv_len = kSeqLen,
        .seq_id = 0,
        .kv_table = paged.view,
        .cfg = cfg,
        .d_bidir_spans = d_spans.ptr,
        .num_bidir_spans = static_cast<int>(h_spans.size()),
    };
    ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

    const auto out_base = d_out.download(env.stream.get());
    ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(out_base, "multi_img"));

    const std::vector<int> sample_rows = build_chunk_sample_rows(kSeqLen, 0, h_spans);
    const ParityMetrics metrics = compare_against_fp64_swa_hybrid_oracle(
        h_q, h_k, h_v, out_base, 0, kSeqLen, cfg, h_spans, sample_rows);
    EXPECT_GT(metrics.cosine, 0.99995);
    EXPECT_LT(metrics.max_abs_err, 1.0e-2);

    // Perturb tail of image 1 [540, 615): image 0 [15, 295), EOI 295, inter-text, and BOI 334
    // MUST remain bit-exact unchanged; early image 1 [335, 370) MUST change.
    auto k_mod = h_k;
    auto v_mod = h_v;
    perturb_kv_rows(k_mod, v_mod, 540, 615, kSwaKvHeads, kSwaHd);
    ASSERT_NO_FATAL_FAILURE(
        append_kv_range(cfg, paged.view, k_mod, v_mod, 540, 75, env.stream.get()));
    d_out.fill_bf16_sentinel(env.stream.get());
    ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);
    const auto out_mod = d_out.download(env.stream.get());

    ASSERT_NO_FATAL_FAILURE(expect_row_range_bit_exact(out_base, out_mod, 0, 335, kSwaHeads, kSwaHd,
                                                       "image0+inter_text+BOI1 vs image1"));
    EXPECT_GT(max_row_range_abs_diff(out_base, out_mod, 335, 370, kSwaHeads, kSwaHd), 5.0e-2)
        << "Early image 1 tokens failed to attend bidirectionally to image 1 tail";
}

TEST(AttnSwaHybridSpanGpuTest, ChunkedPrefillOffset512AndRingWrap) {
    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(48U));

    constexpr int kChunk = 512;
    constexpr int kTotal = 2048;
    const AttnLayerConfig cfg = make_swa_cfg(1536, kChunk);
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    PagedKvState paged;
    ASSERT_NO_FATAL_FAILURE(paged.init(env, cfg, kTotal, 303U));

    const auto h_q_all = make_bf16_tensor(kTotal, kSwaHeads, kSwaHd, 1.2F, false, 71U);
    const auto h_k_all = make_bf16_tensor(kTotal, kSwaKvHeads, kSwaHd, 1.2F, false, 83U);
    const auto h_v_all = make_bf16_tensor(kTotal, kSwaKvHeads, kSwaHd, 0.6F, true, 97U);

    const size_t q_row_elems = static_cast<size_t>(kSwaHeads) * static_cast<size_t>(kSwaHd);
    DevBuf<__nv_bfloat16> d_q_chunk(static_cast<size_t>(kChunk) * q_row_elems);
    DevBuf<__nv_bfloat16> d_out_chunk(static_cast<size_t>(kChunk) * q_row_elems);

    auto run_chunk = [&](int q_offset, const std::vector<AttnBidirSpan>& spans,
                         std::string_view label) {
        ASSERT_NO_FATAL_FAILURE(
            append_kv_range(cfg, paged.view, h_k_all, h_v_all, q_offset, kChunk, env.stream.get()));

        const std::vector<__nv_bfloat16> q_slice(
            h_q_all.begin() +
                static_cast<std::ptrdiff_t>(static_cast<size_t>(q_offset) * q_row_elems),
            h_q_all.begin() +
                static_cast<std::ptrdiff_t>(static_cast<size_t>(q_offset + kChunk) * q_row_elems));
        d_q_chunk.upload(q_slice, env.stream.get());
        d_out_chunk.fill_bf16_sentinel(env.stream.get());

        std::unique_ptr<DevBuf<AttnBidirSpan>> d_spans;
        if (!spans.empty()) {
            d_spans = std::make_unique<DevBuf<AttnBidirSpan>>(spans);
        }

        const int kv_len = q_offset + kChunk;
        const AttnPrefillParams p{
            .q = d_q_chunk.ptr,
            .out = d_out_chunk.ptr,
            .q_len = kChunk,
            .q_offset = q_offset,
            .kv_len = kv_len,
            .seq_id = 0,
            .kv_table = paged.view,
            .cfg = cfg,
            .d_bidir_spans = (d_spans != nullptr) ? d_spans->ptr : nullptr,
            .num_bidir_spans = static_cast<int>(spans.size()),
        };
        ASSERT_EQ(attn_prefill_paged_bf16(p, env.stream.get()), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

        const auto got = d_out_chunk.download(env.stream.get());
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, label));

        if (!spans.empty()) {
            const std::vector<int> sample_rows = build_chunk_sample_rows(kChunk, q_offset, spans);
            const ParityMetrics metrics = compare_against_fp64_swa_hybrid_oracle(
                q_slice, h_k_all, h_v_all, got, q_offset, kv_len, cfg, spans, sample_rows);
            EXPECT_GT(metrics.cosine, 0.99995) << label;
            EXPECT_LT(metrics.max_abs_err, 1.0e-2) << label;
        }
    };

    // Chunk 0: pure text [0, 512).
    ASSERT_NO_FATAL_FAILURE(run_chunk(0, {}, "chunk0"));
    // Chunk 1: q_offset = 512 with image span [530, 810) (280 tokens).
    ASSERT_NO_FATAL_FAILURE(run_chunk(512, {{530, 810}}, "chunk1_offset512"));
    // Chunk 2: pure text [1024, 1536).
    ASSERT_NO_FATAL_FAILURE(run_chunk(1024, {}, "chunk2"));
    // Chunk 3: ring-wrapped [1536, 2048) with image span [1560, 1840) and active SWA window clip.
    ASSERT_NO_FATAL_FAILURE(run_chunk(1536, {{1560, 1840}}, "chunk3_ring_wrap"));
}

TEST(AttnSwaHybridSpanGpuTest, TextOnlyVsBidirSpanAndNegativeRedControls) {
    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(32U));

    constexpr int kSeqLen = 340;
    const AttnLayerConfig cfg = make_swa_cfg(0, 512);
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    PagedKvState paged;
    ASSERT_NO_FATAL_FAILURE(paged.init(env, cfg, kSeqLen, 404U));

    const auto h_q = make_bf16_tensor(kSeqLen, kSwaHeads, kSwaHd, 1.2F, false, 103U);
    const auto h_k = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 1.2F, false, 107U);
    const auto h_v = make_bf16_tensor(kSeqLen, kSwaKvHeads, kSwaHd, 0.6F, true, 109U);
    ASSERT_NO_FATAL_FAILURE(
        append_kv_range(cfg, paged.view, h_k, h_v, 0, kSeqLen, env.stream.get()));

    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_out_causal(static_cast<size_t>(kSeqLen) * kSwaHeads * kSwaHd);
    DevBuf<__nv_bfloat16> d_out_span(static_cast<size_t>(kSeqLen) * kSwaHeads * kSwaHd);
    d_out_causal.fill_bf16_sentinel(env.stream.get());
    d_out_span.fill_bf16_sentinel(env.stream.get());

    const AttnPrefillParams p_causal{
        .q = d_q.ptr,
        .out = d_out_causal.ptr,
        .q_len = kSeqLen,
        .q_offset = 0,
        .kv_len = kSeqLen,
        .seq_id = 0,
        .kv_table = paged.view,
        .cfg = cfg,
        .d_bidir_spans = nullptr,
        .num_bidir_spans = 0,
    };
    ASSERT_EQ(attn_prefill_paged_bf16(p_causal, env.stream.get()), WARP_OK);

    // Negative red-control: compare pure causal against active bidir span [20, 300).
    const std::vector<AttnBidirSpan> h_spans{{20, 300}};
    DevBuf<AttnBidirSpan> d_spans(h_spans);
    AttnPrefillParams p_span = p_causal;
    p_span.out = d_out_span.ptr;
    p_span.d_bidir_spans = d_spans.ptr;
    p_span.num_bidir_spans = 1;
    ASSERT_EQ(attn_prefill_paged_bf16(p_span, env.stream.get()), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

    const auto out_causal = d_out_causal.download(env.stream.get());
    const auto out_span = d_out_span.download(env.stream.get());

    ASSERT_NO_FATAL_FAILURE(expect_row_range_bit_exact(out_causal, out_span, 0, 20, kSwaHeads,
                                                       kSwaHd, "causal prefix"));
    EXPECT_GT(max_row_range_abs_diff(out_causal, out_span, 20, 299, kSwaHeads, kSwaHd), 5.0e-2)
        << "Red-control failed: enabling bidir span did not alter image rows";

    // API argument rejections leave sentinel output untouched.
    DevBuf<__nv_bfloat16> d_guard(static_cast<size_t>(kSeqLen) * kSwaHeads * kSwaHd);
    d_guard.fill_bf16_sentinel(env.stream.get());
    ASSERT_EQ(cudaStreamSynchronize(env.stream.get()), cudaSuccess);

    AttnPrefillParams bad = p_span;
    bad.out = d_guard.ptr;

    bad.num_bidir_spans = -1;
    EXPECT_EQ(attn_prefill_paged_bf16(bad, env.stream.get()), WARP_ERR_INVALID_ARG);

    bad = p_span;
    bad.out = d_guard.ptr;
    bad.d_bidir_spans = nullptr;
    bad.num_bidir_spans = 1;
    EXPECT_EQ(attn_prefill_paged_bf16(bad, env.stream.get()), WARP_ERR_INVALID_ARG);

    // Non-SWA (window_size == 0) rejects bidir spans.
    bad = p_span;
    bad.out = d_guard.ptr;
    bad.cfg.window_size = 0;
    EXPECT_EQ(attn_prefill_paged_bf16(bad, env.stream.get()), WARP_ERR_INVALID_ARG);

    // HD=128 SWA rejects bidir spans (SwaHybridSpanMask is strictly HD=256 SWA).
    bad = p_span;
    bad.out = d_guard.ptr;
    bad.cfg.head_dim = 128;
    EXPECT_EQ(attn_prefill_paged_bf16(bad, env.stream.get()), WARP_ERR_INVALID_ARG);

    // Global HD=512 (k_eq_v VOnly) rejects bidir spans.
    bad = p_span;
    bad.out = d_guard.ptr;
    bad.cfg.n_kv = 1;
    bad.cfg.head_dim = 512;
    bad.cfg.window_size = 0;
    bad.cfg.k_eq_v = true;
    bad.cfg.kv_layout = KvStorageLayout::VOnly;
    EXPECT_EQ(attn_prefill_paged_bf16(bad, env.stream.get()), WARP_ERR_INVALID_ARG);

    const auto guard_after = d_guard.download(env.stream.get());
    for (const __nv_bfloat16 v : guard_after) {
        ASSERT_EQ(bf16_bits(v), kOutSentinelBits);
    }
}

} // namespace
} // namespace warp::attn
