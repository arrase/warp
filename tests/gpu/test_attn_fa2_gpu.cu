#include "golden.hpp"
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
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

constexpr uint16_t kOutSentinelBits = 0x7E5AU;
constexpr uint16_t kKvPadSentinelBits = 0xC2F7U; // -123.5f in BF16 (finite, non-zero)
constexpr uint32_t kScratchSentinelBits = 0x7FC0DEADU;
constexpr int kTrailingGuardLogicalBlocks = 4;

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

void launch_fill_u16(void* ptr, size_t count, uint16_t val, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks = static_cast<uint32_t>((count + kThreads - 1U) / kThreads);
    fill_u16_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint16_t*>(ptr), count, val);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void launch_fill_u32(void* ptr, size_t count, uint32_t val, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks = static_cast<uint32_t>((count + kThreads - 1U) / kThreads);
    fill_u32_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint32_t*>(ptr), count, val);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

template <typename T> [[nodiscard]] T* va_ptr(VmmDevicePtr va) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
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

    void fill_bf16_sentinel(cudaStream_t stream, uint16_t pattern = kOutSentinelBits) const {
        static_assert(sizeof(T) == sizeof(uint16_t));
        launch_fill_u16(ptr, count, pattern, stream);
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
    ScopedStream(ScopedStream&&) = delete;
    ScopedStream& operator=(ScopedStream&&) = delete;

    void init() {
        ASSERT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }

    [[nodiscard]] VmmStreamHandle vmm_handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(handle);
    }
};

struct ScopedStreamReg {
    StreamQuiescer* quiescer = nullptr;
    VmmStreamHandle stream = nullptr;
    bool registered = false;

    ScopedStreamReg() = default;
    ~ScopedStreamReg() noexcept {
        if (registered && quiescer != nullptr) {
            (void)quiescer->unregister_stream(stream);
        }
    }
    ScopedStreamReg(const ScopedStreamReg&) = delete;
    ScopedStreamReg& operator=(const ScopedStreamReg&) = delete;
    ScopedStreamReg(ScopedStreamReg&&) = delete;
    ScopedStreamReg& operator=(ScopedStreamReg&&) = delete;

    void init(StreamQuiescer& q, VmmStreamHandle s) {
        quiescer = &q;
        stream = s;
        ASSERT_EQ(quiescer->register_stream(stream), WARP_OK);
        registered = true;
    }
};

struct VmmContext {
    ScopedStream stream;
    VmmDriverOps ops{};
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    std::unique_ptr<StreamQuiescer> quiescer;
    ScopedStreamReg stream_reg;
    ScratchArena scratch;
    int sm_count = 0;

    VmmContext() = default;
    ~VmmContext() = default;
    VmmContext(const VmmContext&) = delete;
    VmmContext& operator=(const VmmContext&) = delete;
    VmmContext(VmmContext&&) = delete;
    VmmContext& operator=(VmmContext&&) = delete;

    void init(size_t max_pages, size_t scratch_slab_pages = 8U) {
        ASSERT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0),
                  cudaSuccess);
        ASSERT_GT(sm_count, 0);

        ASSERT_NO_FATAL_FAILURE(stream.init());

        auto ops_out = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_out.ok()) << ops_out.error;
        ops = *ops_out.value;

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = max_pages;
        res_cfg.init_stream = stream.vmm_handle();
        auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir = std::move(*res_out.value);

        quiescer = std::make_unique<StreamQuiescer>(ops);
        ASSERT_NO_FATAL_FAILURE(stream_reg.init(*quiescer, stream.vmm_handle()));

        ScratchArenaConfig sc_cfg{};
        sc_cfg.slab_bytes = static_cast<uint64_t>(scratch_slab_pages) * kVmmPageBytes;
        sc_cfg.encoder_region_bytes = kVmmPageBytes;
        auto sc_out = ScratchArena::create(*reservoir, *quiescer, sc_cfg);
        ASSERT_TRUE(sc_out.ok()) << sc_out.error;
        scratch = std::move(*sc_out.value);
    }
};

struct PagedKvArenaState {
    KvArena kv;
    ScratchSlice bt_slice{};
    AttnKvTableDeviceView view{};
    KvBlockGeometry geom{};
    int logical_blocks = 0;

    void init(VmmContext& env, const AttnLayerConfig& cfg, int max_tokens, uint32_t seed) {
        ASSERT_EQ(compute_kv_block_geometry(cfg, geom), WARP_OK);
        if (cfg.ring_capacity_tokens > 0) {
            logical_blocks = cfg.ring_capacity_tokens / geom.block_tokens;
        } else {
            logical_blocks = (max_tokens + geom.block_tokens - 1) / geom.block_tokens;
        }
        ASSERT_GT(logical_blocks, 0);

        const int max_logical = logical_blocks + kTrailingGuardLogicalBlocks;
        const size_t live_needed = static_cast<size_t>(logical_blocks) *
                                   static_cast<size_t>(geom.block_ids_per_logical_block);
        const uint32_t blocks_per_page = static_cast<uint32_t>(kVmmPageBytes / cfg.sub_block_bytes);
        const size_t decoy_count = static_cast<size_t>(blocks_per_page) + 5U;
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

        // Pre-fill every mapped RW page of VA_KV with a finite non-zero sentinel so unappended
        // tail slots inside live blocks are initialized (initcheck clean) and non-zero.
        const VirtualArena& va = kv.virtual_arena();
        for (size_t p = 0U; p < va.usable_pages(); ++p) {
            if (va.is_page_mapped(p)) {
                launch_fill_u16(va_ptr<void>(va.page_va(p)),
                                static_cast<size_t>(kVmmPageBytes) / sizeof(uint16_t),
                                kKvPadSentinelBits, env.stream.handle);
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
                                              env.stream.vmm_handle()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

        view = AttnKvTableDeviceView{
            .kv_base_va = va_ptr<void>(kv.base_va()),
            .d_block_tables = va_ptr<const uint32_t>(bt_slice.va),
            .max_logical_blocks_per_seq = max_logical,
            .guard_block_id = kv.guard_block_id(),
        };
    }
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

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] __nv_bfloat16 rand_bf16(uint32_t& state, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return __float2bfloat16_rn(((2.0F * u) - 1.0F) * scale);
}

[[nodiscard]] std::vector<__nv_bfloat16> f32_to_bf16_vec(std::span<const float> src) {
    std::vector<__nv_bfloat16> dst(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

[[nodiscard]] std::vector<double> bf16_to_f64_vec(std::span<const __nv_bfloat16> src) {
    std::vector<double> dst(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = static_cast<double>(__bfloat162float(src[i]));
    }
    return dst;
}

[[nodiscard]] GoldenPackage open_phase06_golden() {
    const std::filesystem::path dir =
        std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "phase06_attn";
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
    return f32_to_bf16_vec(*res.value);
}

[[nodiscard]] std::vector<double> load_golden_f64(const GoldenPackage& pkg, std::string_view name) {
    auto res = pkg.read_f64(name);
    if (!res.ok()) {
        ADD_FAILURE() << name << ": " << res.error;
        return {};
    }
    return std::move(*res.value);
}

void expect_all_finite(std::span<const __nv_bfloat16> buf, std::string_view label) {
    for (size_t i = 0U; i < buf.size(); ++i) {
        const float v = __bfloat162float(buf[i]);
        ASSERT_TRUE(std::isfinite(v)) << label << ": non-finite value at index " << i;
    }
}

void expect_synthetic_parity(std::span<const double> ref_f64,
                             std::span<const __nv_bfloat16> got_bf16,
                             std::span<const uint64_t> shape, std::string_view label) {
    ASSERT_NO_FATAL_FAILURE(expect_all_finite(got_bf16, label));
    const std::vector<double> got_f64 = bf16_to_f64_vec(got_bf16);
    const Tolerances tol{
        .max_abs_err = 1.0e-2,
        .max_rel_l2_err = std::numeric_limits<double>::max(),
        .min_cosine_similarity = 0.9999,
        .max_kld = std::nullopt,
    };
    const CompareReport report = compare_tensors(ref_f64, got_f64, shape, tol);
    EXPECT_TRUE(report.passed) << label << ": " << report.error
                               << " (max_abs=" << report.metrics.max_abs_err
                               << ", cos=" << report.metrics.cosine_similarity << ")";
    EXPECT_LT(report.metrics.max_abs_err, 1.0e-2) << label;
    EXPECT_GT(report.metrics.cosine_similarity, 0.9999) << label;
}

void expect_real_gemma4_parity(std::span<const double> ref_f32_f64,
                               std::span<const double> ref_bf16in_f64,
                               std::span<const __nv_bfloat16> got_bf16,
                               std::span<const uint64_t> shape, std::string_view label) {
    ASSERT_NO_FATAL_FAILURE(expect_all_finite(got_bf16, label));
    const std::vector<double> got_f64 = bf16_to_f64_vec(got_bf16);

    const Tolerances tol_f32{
        .max_abs_err = std::numeric_limits<double>::max(),
        .max_rel_l2_err = 1.0e-2,
        .min_cosine_similarity = 0.9999,
        .max_kld = std::nullopt,
    };
    const CompareReport r_f32 = compare_tensors(ref_f32_f64, got_f64, shape, tol_f32);
    EXPECT_TRUE(r_f32.passed) << label << " vs o_ref_f32: " << r_f32.error
                              << " (rel_l2=" << r_f32.metrics.rel_l2_err
                              << ", cos=" << r_f32.metrics.cosine_similarity << ")";
    EXPECT_LT(r_f32.metrics.rel_l2_err, 1.0e-2) << label << " vs o_ref_f32";
    EXPECT_GT(r_f32.metrics.cosine_similarity, 0.9999) << label << " vs o_ref_f32";

    const Tolerances tol_bf16in{
        .max_abs_err = std::numeric_limits<double>::max(),
        .max_rel_l2_err = 0.004,
        .min_cosine_similarity = 0.99995,
        .max_kld = std::nullopt,
    };
    const CompareReport r_bf16in = compare_tensors(ref_bf16in_f64, got_f64, shape, tol_bf16in);
    EXPECT_TRUE(r_bf16in.passed) << label << " vs o_ref_bf16in_f32: " << r_bf16in.error
                                 << " (rel_l2=" << r_bf16in.metrics.rel_l2_err
                                 << ", cos=" << r_bf16in.metrics.cosine_similarity << ")";
    EXPECT_LT(r_bf16in.metrics.rel_l2_err, 0.004) << label << " vs o_ref_bf16in_f32";
    EXPECT_GT(r_bf16in.metrics.cosine_similarity, 0.99995) << label << " vs o_ref_bf16in_f32";
}

void expect_fused_q_parity(std::span<const __nv_bfloat16> ref_q_bf16,
                           std::span<const __nv_bfloat16> got_q_bf16,
                           std::span<const uint64_t> shape, std::string_view label) {
    ASSERT_NO_FATAL_FAILURE(expect_all_finite(got_q_bf16, label));
    const std::vector<double> ref_f64 = bf16_to_f64_vec(ref_q_bf16);
    const std::vector<double> got_f64 = bf16_to_f64_vec(got_q_bf16);
    const Tolerances tol{
        .max_abs_err = std::numeric_limits<double>::max(),
        .max_rel_l2_err = 0.004,
        .min_cosine_similarity = 0.99995,
        .max_kld = std::nullopt,
    };
    const CompareReport report = compare_tensors(ref_f64, got_f64, shape, tol);
    EXPECT_TRUE(report.passed) << label << ": " << report.error
                               << " (rel_l2=" << report.metrics.rel_l2_err
                               << ", cos=" << report.metrics.cosine_similarity << ")";
    EXPECT_LT(report.metrics.rel_l2_err, 0.004) << label;
    EXPECT_GT(report.metrics.cosine_similarity, 0.99995) << label;
}

// Independent clean-room FP64 attention oracle for one query row at position q_pos.
[[nodiscard]] std::vector<double>
attention_row_ref_f64(std::span<const __nv_bfloat16> q_row, std::span<const __nv_bfloat16> k_all,
                      std::span<const __nv_bfloat16> v_all, int q_pos, int kv_len, int n_head,
                      int n_kv, int head_dim, int window_size, double attn_scale) {
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end = std::min(q_pos + 1, kv_len);
    const int active_len = std::max(0, k_end - k_start);
    const int group = n_head / n_kv;
    const size_t kv_row_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);

    std::vector<double> out(static_cast<size_t>(n_head) * static_cast<size_t>(head_dim), 0.0);
    if (active_len == 0) {
        return out;
    }

    std::vector<double> scores(static_cast<size_t>(active_len), 0.0);
    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / group;
        const size_t q_base = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        double max_score = -std::numeric_limits<double>::infinity();

        for (int i = 0; i < active_len; ++i) {
            const int t = k_start + i;
            const size_t k_base = (static_cast<size_t>(t) * kv_row_elems) +
                                  (static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim));
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(__bfloat162float(q_row[q_base + d])) *
                       static_cast<double>(__bfloat162float(k_all[k_base + d]));
            }
            const double s = dot * attn_scale;
            scores[static_cast<size_t>(i)] = s;
            max_score = std::max(max_score, s);
        }

        double sum_exp = 0.0;
        for (int i = 0; i < active_len; ++i) {
            const double w = std::exp(scores[static_cast<size_t>(i)] - max_score);
            scores[static_cast<size_t>(i)] = w;
            sum_exp += w;
        }
        const double inv_sum = 1.0 / sum_exp;

        for (int i = 0; i < active_len; ++i) {
            const double p = scores[static_cast<size_t>(i)] * inv_sum;
            const int t = k_start + i;
            const size_t v_base = (static_cast<size_t>(t) * kv_row_elems) +
                                  (static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim));
            for (int d = 0; d < head_dim; ++d) {
                out[q_base + d] += p * static_cast<double>(__bfloat162float(v_all[v_base + d]));
            }
        }
    }
    return out;
}

void run_decode_with_sentinel(VmmContext& env, const AttnLayerConfig& cfg,
                              const AttnKvTableDeviceView& kv_view,
                              const DevBuf<__nv_bfloat16>& d_q, const DevBuf<int32_t>& d_pos,
                              const int32_t* d_kv_lens, int total_rows, int max_kv_len,
                              int min_kv_per_split, DevBuf<__nv_bfloat16>& d_out,
                              int* out_num_splits = nullptr) {
    const ScratchMark mark = env.scratch.mark();
    const int max_active = compute_active_kv_len(max_kv_len, cfg.window_size);
    const AttnSplitKvPlan plan = plan_attn_decode_scratch(
        total_rows, cfg.n_head, cfg.head_dim, max_active, cfg.n_kv, env.sm_count, min_kv_per_split);
    ASSERT_GT(plan.num_splits, 0);
    if (out_num_splits != nullptr) {
        *out_num_splits = plan.num_splits;
    }

    void* scratch_ptr = nullptr;
    size_t scratch_bytes = 0U;
    if (plan.total_scratch_bytes > 0U) {
        auto sc = env.scratch.alloc(plan.total_scratch_bytes, kAttnScratchAlignBytes);
        ASSERT_TRUE(sc.ok()) << sc.error;
        scratch_ptr = va_ptr<void>(sc.value->va);
        scratch_bytes = static_cast<size_t>(sc.value->size_bytes);
        launch_fill_u32(scratch_ptr, scratch_bytes / sizeof(uint32_t), kScratchSentinelBits,
                        env.stream.handle);
    }

    d_out.fill_bf16_sentinel(env.stream.handle);

    const AttnDecodeParams dec{
        .q = d_q.ptr,
        .out = d_out.ptr,
        .total_rows = total_rows,
        .d_row_to_seq = nullptr,
        .d_positions = d_pos.ptr,
        .d_kv_lens = d_kv_lens,
        .max_kv_len = max_kv_len,
        .k_norm_w = nullptr,
        .rope_tab = {},
        .kv_table = kv_view,
        .cfg = cfg,
        .sm_count = env.sm_count,
        .min_kv_per_split = min_kv_per_split,
        .scratch = scratch_ptr,
        .scratch_bytes = scratch_bytes,
    };
    ASSERT_EQ(attn_decode_paged_bf16(dec, env.stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);
    ASSERT_EQ(env.scratch.reset(mark), WARP_OK);
}

// ============================================================================
// 1. Synthetic Golden Parity (HD in {64, 128, 256}, UnifiedKV & SplitKV)
// ============================================================================
TEST(AttnFa2Gpu, SyntheticGoldenParityUnifiedAndSplitKv) {
    const GoldenPackage pkg = open_phase06_golden();

    struct SynSpec {
        const char* prefix;
        int q_len;
        int kv_len;
        int q_offset;
        int n_head;
        int n_kv;
        int head_dim;
        int window_size;
        float attn_scale;
        int ring_capacity_tokens;
        int max_chunk_tokens;
    };

    const std::array<SynSpec, 5> specs = {{
        {"syn_hd64_causal", 96, 96, 0, 8, 2, 64, 0, 1.0F / std::sqrt(64.0F), 0, 1},
        {"syn_hd128_causal", 113, 113, 0, 8, 4, 128, 0, 1.0F / std::sqrt(128.0F), 0, 1},
        {"syn_hd256_swa", 1152, 1152, 0, 16, 8, 256, 1024, 1.0F, 0, 1},
        {"syn_hd256_swa_chunked", 96, 1176, 1080, 16, 8, 256, 1024, 1.0F, 0, 1},
        // Exercise ring-wrapped SWA directly against the chunked golden oracle (1176 > 1152).
        {"syn_hd256_swa_chunked", 96, 1176, 1080, 16, 8, 256, 1024, 1.0F, 1152, 96},
    }};
    const std::array<KvStorageLayout, 2> layouts = {
        KvStorageLayout::UnifiedKV,
        KvStorageLayout::SplitKV,
    };

    uint32_t seed = 0xFA200001U;
    for (const SynSpec& sp : specs) {
        const std::string pfx(sp.prefix);
        const auto h_q = load_golden_bf16(pkg, pfx + ".q");
        const auto h_k = load_golden_bf16(pkg, pfx + ".k");
        const auto h_v = load_golden_bf16(pkg, pfx + ".v");
        const auto h_ref = load_golden_f64(pkg, pfx + ".o_ref");

        const DevBuf<__nv_bfloat16> d_q(h_q);
        const DevBuf<__nv_bfloat16> d_k(h_k);
        const DevBuf<__nv_bfloat16> d_v(h_v);

        std::vector<int32_t> h_kv_pos(static_cast<size_t>(sp.kv_len));
        std::iota(h_kv_pos.begin(), h_kv_pos.end(), 0);
        const DevBuf<int32_t> d_kv_pos(h_kv_pos);

        for (const KvStorageLayout layout : layouts) {
            const std::string tag = pfx +
                                    (layout == KvStorageLayout::UnifiedKV ? "_unified" : "_split") +
                                    (sp.ring_capacity_tokens > 0 ? "_ring" : "_linear");
            SCOPED_TRACE(tag);

            const AttnLayerConfig cfg{
                .n_head = sp.n_head,
                .n_kv = sp.n_kv,
                .head_dim = sp.head_dim,
                .window_size = sp.window_size,
                .attn_scale = sp.attn_scale,
                .k_eq_v = false,
                .kv_layout = layout,
                .sub_block_bytes = kKvSubBlock64KiB,
                .ring_capacity_tokens = sp.ring_capacity_tokens,
                .max_chunk_tokens = sp.max_chunk_tokens,
            };
            ASSERT_EQ(attn_prepare(cfg), WARP_OK);

            VmmContext env;
            ASSERT_NO_FATAL_FAILURE(env.init(40U, 8U));
            PagedKvArenaState kv_state;
            ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, sp.kv_len, seed++));

            const size_t kv_row_elems =
                static_cast<size_t>(sp.n_kv) * static_cast<size_t>(sp.head_dim);
            const int append_step =
                (cfg.ring_capacity_tokens > 0) ? cfg.ring_capacity_tokens : sp.kv_len;
            for (int off = 0; off < sp.kv_len; off += append_step) {
                const int rows = std::min(append_step, sp.kv_len - off);
                const AttnAppendParams app{
                    .k_src = d_k.ptr + (static_cast<size_t>(off) * kv_row_elems),
                    .v_src = d_v.ptr + (static_cast<size_t>(off) * kv_row_elems),
                    .k_row_stride = 0LL,
                    .v_row_stride = 0LL,
                    .total_rows = rows,
                    .d_row_to_seq = nullptr,
                    .d_positions = d_kv_pos.ptr + off,
                    .kv_table = kv_state.view,
                    .cfg = cfg,
                };
                ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);
            }

            DevBuf<__nv_bfloat16> d_out(h_q.size());
            d_out.fill_bf16_sentinel(env.stream.handle);

            const AttnPrefillParams pre{
                .q = d_q.ptr,
                .out = d_out.ptr,
                .q_len = sp.q_len,
                .q_offset = sp.q_offset,
                .kv_len = sp.kv_len,
                .seq_id = 0,
                .k_norm_w = nullptr,
                .rope_tab = {},
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

            const auto got_pre = d_out.download(env.stream.handle);
            const std::array<uint64_t, 3> out_shape = {static_cast<uint64_t>(sp.q_len),
                                                       static_cast<uint64_t>(sp.n_head),
                                                       static_cast<uint64_t>(sp.head_dim)};
            expect_synthetic_parity(h_ref, got_pre, out_shape, tag + "_prefill");

            // Verify decode parity (including split-KV combine on SWA lengths > 256) on sampled rows.
            std::vector<int> sample_rows = {0, sp.q_len / 2, sp.q_len - 1};
            sample_rows.erase(std::unique(sample_rows.begin(), sample_rows.end()),
                              sample_rows.end());
            const size_t row_elems =
                static_cast<size_t>(sp.n_head) * static_cast<size_t>(sp.head_dim);
            std::vector<__nv_bfloat16> h_q_dec;
            std::vector<int32_t> h_pos_dec;
            std::vector<double> h_ref_dec;
            h_q_dec.reserve(sample_rows.size() * row_elems);
            h_ref_dec.reserve(sample_rows.size() * row_elems);
            for (const int r : sample_rows) {
                const size_t off = static_cast<size_t>(r) * row_elems;
                h_q_dec.insert(h_q_dec.end(), h_q.begin() + static_cast<ptrdiff_t>(off),
                               h_q.begin() + static_cast<ptrdiff_t>(off + row_elems));
                h_ref_dec.insert(h_ref_dec.end(), h_ref.begin() + static_cast<ptrdiff_t>(off),
                                 h_ref.begin() + static_cast<ptrdiff_t>(off + row_elems));
                h_pos_dec.push_back(sp.q_offset + r);
            }

            const DevBuf<__nv_bfloat16> d_q_dec(h_q_dec);
            const DevBuf<int32_t> d_pos_dec(h_pos_dec);
            DevBuf<__nv_bfloat16> d_out_dec(h_q_dec.size());
            ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(
                env, cfg, kv_state.view, d_q_dec, d_pos_dec, nullptr,
                static_cast<int>(sample_rows.size()), sp.kv_len, kAttnMinKvPerSplit, d_out_dec));

            const auto got_dec = d_out_dec.download(env.stream.handle);
            const std::array<uint64_t, 3> dec_shape = {static_cast<uint64_t>(sample_rows.size()),
                                                       static_cast<uint64_t>(sp.n_head),
                                                       static_cast<uint64_t>(sp.head_dim)};
            expect_synthetic_parity(h_ref_dec, got_dec, dec_shape, tag + "_decode");
        }
    }
}

// ============================================================================
// 2. Real Gemma 4 Layer 0 (HD = 256, SWA W = 1024) Golden Parity
// ============================================================================
TEST(AttnFa2Gpu, RealGemma4Layer0GoldenParity) {
    constexpr int kSeq = 64;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 8;
    constexpr int kHd = 256;
    constexpr int kWindow = 1024;
    constexpr int kRotaryPairs = 128;
    constexpr double kTheta = 10000.0;
    constexpr float kEps = 1.0e-6F;

    const GoldenPackage pkg = open_phase06_golden();
    const auto h_q = load_golden_bf16(pkg, "l0.q_bf16");
    const auto h_k = load_golden_bf16(pkg, "l0.k_bf16");
    const auto h_v = load_golden_bf16(pkg, "l0.v_bf16");
    const auto h_qkv = load_golden_bf16(pkg, "l0.qkv_bf16");
    const auto h_q_norm = load_golden_bf16(pkg, "l0.q_norm");
    const auto h_k_norm = load_golden_bf16(pkg, "l0.k_norm");
    const auto h_ref_f32 = load_golden_f64(pkg, "l0.o_ref_f32");
    const auto h_ref_bf16in = load_golden_f64(pkg, "l0.o_ref_bf16in_f32");

    const DevBuf<__nv_bfloat16> d_q_prepped(h_q);
    const DevBuf<__nv_bfloat16> d_k_prepped(h_k);
    const DevBuf<__nv_bfloat16> d_v_prepped(h_v);
    const DevBuf<__nv_bfloat16> d_qkv(h_qkv);
    const DevBuf<__nv_bfloat16> d_q_norm(h_q_norm);
    const DevBuf<__nv_bfloat16> d_k_norm(h_k_norm);

    std::vector<int32_t> h_pos(kSeq);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    const DevBuf<int32_t> d_pos(h_pos);

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kHd, kRotaryPairs, kTheta, 256LL));

    const std::array<uint64_t, 3> full_shape = {kSeq, kHeads, kHd};
    const std::array<KvStorageLayout, 2> layouts = {
        KvStorageLayout::UnifiedKV,
        KvStorageLayout::SplitKV,
    };

    uint32_t seed = 0x6E440000U;
    for (const KvStorageLayout layout : layouts) {
        const std::string ltag = (layout == KvStorageLayout::UnifiedKV) ? "l0_unified" : "l0_split";
        SCOPED_TRACE(ltag);

        const AttnLayerConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .window_size = kWindow,
            .attn_scale = 1.0F,
            .k_eq_v = false,
            .kv_layout = layout,
            .sub_block_bytes = kKvSubBlock64KiB,
            .ring_capacity_tokens = 0,
            .max_chunk_tokens = 1,
        };
        ASSERT_EQ(attn_prepare(cfg), WARP_OK);

        // Path (a): Standalone kv_cache_append_bf16 -> prefill.
        {
            VmmContext env;
            ASSERT_NO_FATAL_FAILURE(env.init(24U, 4U));
            PagedKvArenaState kv_state;
            ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, seed++));

            const AttnAppendParams app{
                .k_src = d_k_prepped.ptr,
                .v_src = d_v_prepped.ptr,
                .k_row_stride = 0LL,
                .v_row_stride = 0LL,
                .total_rows = kSeq,
                .d_row_to_seq = nullptr,
                .d_positions = d_pos.ptr,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);

            DevBuf<__nv_bfloat16> d_out(h_q.size());
            d_out.fill_bf16_sentinel(env.stream.handle);

            const AttnPrefillParams pre{
                .q = d_q_prepped.ptr,
                .out = d_out.ptr,
                .q_len = kSeq,
                .q_offset = 0,
                .kv_len = kSeq,
                .seq_id = 0,
                .k_norm_w = nullptr,
                .rope_tab = {},
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

            const auto got = d_out.download(env.stream.handle);
            expect_real_gemma4_parity(h_ref_f32, h_ref_bf16in, got, full_shape,
                                      ltag + "_standalone_prefill");
        }

        // Path (b): Fused attn_prep_and_kv_append_bf16 -> prefill + token-by-token decode.
        {
            VmmContext env;
            ASSERT_NO_FATAL_FAILURE(env.init(24U, 4U));
            PagedKvArenaState kv_state;
            ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, seed++));

            DevBuf<__nv_bfloat16> d_q_fused(h_q.size());
            d_q_fused.fill_bf16_sentinel(env.stream.handle);

            const AttnPrepAppendParams prep{
                .qkv_src = d_qkv.ptr,
                .qkv_row_stride = 0LL,
                .q_out = d_q_fused.ptr,
                .q_norm_w = d_q_norm.ptr,
                .k_norm_w = d_k_norm.ptr,
                .eps = kEps,
                .rope_tab = rope.tab,
                .total_rows = kSeq,
                .d_row_to_seq = nullptr,
                .d_positions = d_pos.ptr,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prep_and_kv_append_bf16(prep, env.stream.handle), WARP_OK);

            DevBuf<__nv_bfloat16> d_out(h_q.size());
            d_out.fill_bf16_sentinel(env.stream.handle);

            const AttnPrefillParams pre{
                .q = d_q_fused.ptr,
                .out = d_out.ptr,
                .q_len = kSeq,
                .q_offset = 0,
                .kv_len = kSeq,
                .seq_id = 0,
                .k_norm_w = nullptr,
                .rope_tab = {},
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

            const auto got_pre = d_out.download(env.stream.handle);
            expect_real_gemma4_parity(h_ref_f32, h_ref_bf16in, got_pre, full_shape,
                                      ltag + "_fused_prefill");

            // Token-by-token decode on sampled positions (both single-split and forced split-KV).
            const std::array<int, 7> sample_pos = {0, 1, 7, 15, 31, 47, 63};
            const size_t row_elems = static_cast<size_t>(kHeads) * static_cast<size_t>(kHd);
            const auto h_q_fused = d_q_fused.download(env.stream.handle);
            expect_fused_q_parity(h_q, h_q_fused, full_shape, ltag + "_fused_q");

            for (const int min_kv_split : {kAttnMinKvPerSplit, 16}) {
                std::vector<__nv_bfloat16> dec_all;
                std::vector<double> ref_f32_sel;
                std::vector<double> ref_bf16in_sel;
                dec_all.reserve(sample_pos.size() * row_elems);
                ref_f32_sel.reserve(sample_pos.size() * row_elems);
                ref_bf16in_sel.reserve(sample_pos.size() * row_elems);

                DevBuf<__nv_bfloat16> d_q1(row_elems);
                DevBuf<int32_t> d_p1(1U);
                DevBuf<__nv_bfloat16> d_o1(row_elems);
                int max_splits = 0;

                for (const int pos : sample_pos) {
                    const size_t off = static_cast<size_t>(pos) * row_elems;
                    std::vector<__nv_bfloat16> q1(h_q_fused.begin() + static_cast<ptrdiff_t>(off),
                                                  h_q_fused.begin() +
                                                      static_cast<ptrdiff_t>(off + row_elems));
                    d_q1.upload(q1, env.stream.handle);
                    d_p1.upload(std::vector<int32_t>{pos}, env.stream.handle);

                    int splits = 0;
                    ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(env, cfg, kv_state.view, d_q1,
                                                                     d_p1, nullptr, 1, pos + 1,
                                                                     min_kv_split, d_o1, &splits));
                    max_splits = std::max(max_splits, splits);
                    const auto o1 = d_o1.download(env.stream.handle);
                    dec_all.insert(dec_all.end(), o1.begin(), o1.end());
                    ref_f32_sel.insert(ref_f32_sel.end(),
                                       h_ref_f32.begin() + static_cast<ptrdiff_t>(off),
                                       h_ref_f32.begin() + static_cast<ptrdiff_t>(off + row_elems));
                    ref_bf16in_sel.insert(
                        ref_bf16in_sel.end(), h_ref_bf16in.begin() + static_cast<ptrdiff_t>(off),
                        h_ref_bf16in.begin() + static_cast<ptrdiff_t>(off + row_elems));
                }
                if (min_kv_split == 16) {
                    EXPECT_GT(max_splits, 1) << ltag << ": expected split-KV path to activate";
                }

                const std::array<uint64_t, 3> dec_shape = {static_cast<uint64_t>(sample_pos.size()),
                                                           kHeads, kHd};
                expect_real_gemma4_parity(ref_f32_sel, ref_bf16in_sel, dec_all, dec_shape,
                                          ltag + "_fused_decode_minsplit" +
                                              std::to_string(min_kv_split));
            }
        }
    }
}

// ============================================================================
// 3. Irregular Lengths & Chunked SWA W = 1024 Wrap-Around Crossings
// ============================================================================
TEST(AttnFa2Gpu, IrregularLengthsAndChunkedSwaWrapAround) {
    constexpr int kTotalSeq = 4096;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 8;
    constexpr int kHd = 256;
    constexpr int kWindow = 1024;
    constexpr int kMaxChunk = 512;
    constexpr int kRingCap = 1536; // >= (1024 - 1) + 512 = 1535, multiple of 8 and 16.
    constexpr size_t kQRowElems = static_cast<size_t>(kHeads) * static_cast<size_t>(kHd);
    constexpr size_t kKvRowElems = static_cast<size_t>(kKvHeads) * static_cast<size_t>(kHd);

    uint32_t rng = 0x57A10240U;
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kTotalSeq) * kQRowElems);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(kTotalSeq) * kKvRowElems);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kTotalSeq) * kKvRowElems);
    for (__nv_bfloat16& x : h_q) {
        x = rand_bf16(rng, 1.0F);
    }
    for (__nv_bfloat16& x : h_k) {
        x = rand_bf16(rng, 1.0F / std::sqrt(static_cast<float>(kHd)));
    }
    for (__nv_bfloat16& x : h_v) {
        x = rand_bf16(rng, 0.5F);
    }

    // Chunk endpoints hit every crossing in {1, 5, 8, 16, 1023, 1024, 1025, 2049, 4096}
    // while keeping every chunk <= kMaxChunk (512).
    const std::array<int, 15> chunk_ends = {1,    5,    8,    16,   528,  1023, 1024, 1025,
                                            1536, 2048, 2049, 2561, 3073, 3585, 4096};
    const std::array<int, 9> crossings = {1, 5, 8, 16, 1023, 1024, 1025, 2049, 4096};

    auto is_crossing = [&](int len) {
        return std::find(crossings.begin(), crossings.end(), len) != crossings.end();
    };

    // Precompute independent FP64 CPU references once for every sampled row across all crossings.
    struct CrossingRef {
        int kv_len = 0;
        int q_offset = 0;
        int q_len = 0;
        std::vector<int> local_rows;
        std::vector<std::vector<double>> refs;
    };
    std::vector<CrossingRef> crossing_refs;
    {
        int prev_end = 0;
        for (const int end : chunk_ends) {
            const int q_len = end - prev_end;
            if (is_crossing(end)) {
                CrossingRef cr{};
                cr.kv_len = end;
                cr.q_offset = prev_end;
                cr.q_len = q_len;
                cr.local_rows.push_back(0);
                if (q_len > 2) {
                    cr.local_rows.push_back(q_len / 2);
                }
                if (q_len > 1) {
                    cr.local_rows.push_back(q_len - 1);
                }
                for (const int lr : cr.local_rows) {
                    const int pos = prev_end + lr;
                    const std::span<const __nv_bfloat16> q_row(
                        h_q.data() + (static_cast<size_t>(pos) * kQRowElems), kQRowElems);
                    cr.refs.push_back(attention_row_ref_f64(q_row, h_k, h_v, pos, end, kHeads,
                                                            kKvHeads, kHd, kWindow, 1.0));
                }
                crossing_refs.push_back(std::move(cr));
            }
            prev_end = end;
        }
    }

    const DevBuf<__nv_bfloat16> d_q_all(h_q);
    const DevBuf<__nv_bfloat16> d_k_all(h_k);
    const DevBuf<__nv_bfloat16> d_v_all(h_v);
    std::vector<int32_t> h_pos_all(kTotalSeq);
    std::iota(h_pos_all.begin(), h_pos_all.end(), 0);
    const DevBuf<int32_t> d_pos_all(h_pos_all);

    const std::array<uint64_t, 3> single_row_shape = {1ULL, kHeads, kHd};
    const std::array<KvStorageLayout, 2> layouts = {
        KvStorageLayout::UnifiedKV,
        KvStorageLayout::SplitKV,
    };

    uint32_t seed = 0x57A99001U;
    for (const KvStorageLayout layout : layouts) {
        const std::string ltag =
            (layout == KvStorageLayout::UnifiedKV) ? "swa_ring_unified" : "swa_ring_split";
        SCOPED_TRACE(ltag);

        const AttnLayerConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .window_size = kWindow,
            .attn_scale = 1.0F,
            .k_eq_v = false,
            .kv_layout = layout,
            .sub_block_bytes = kKvSubBlock64KiB,
            .ring_capacity_tokens = kRingCap,
            .max_chunk_tokens = kMaxChunk,
        };
        ASSERT_EQ(attn_prepare(cfg), WARP_OK);

        VmmContext env;
        ASSERT_NO_FATAL_FAILURE(env.init(32U, 8U));
        PagedKvArenaState kv_state;
        ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kRingCap, seed++));

        DevBuf<__nv_bfloat16> d_pre_out(static_cast<size_t>(kMaxChunk) * kQRowElems);
        DevBuf<__nv_bfloat16> d_dec_out(kQRowElems);

        int prev_end = 0;
        size_t ref_idx = 0U;
        for (const int end : chunk_ends) {
            const int q_len = end - prev_end;
            const AttnAppendParams app{
                .k_src = d_k_all.ptr + (static_cast<size_t>(prev_end) * kKvRowElems),
                .v_src = d_v_all.ptr + (static_cast<size_t>(prev_end) * kKvRowElems),
                .k_row_stride = 0LL,
                .v_row_stride = 0LL,
                .total_rows = q_len,
                .d_row_to_seq = nullptr,
                .d_positions = d_pos_all.ptr + prev_end,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);

            if (is_crossing(end)) {
                const CrossingRef& cr = crossing_refs[ref_idx++];
                ASSERT_EQ(cr.kv_len, end);

                d_pre_out.fill_bf16_sentinel(env.stream.handle);
                const AttnPrefillParams pre{
                    .q = d_q_all.ptr + (static_cast<size_t>(prev_end) * kQRowElems),
                    .out = d_pre_out.ptr,
                    .q_len = q_len,
                    .q_offset = prev_end,
                    .kv_len = end,
                    .seq_id = 0,
                    .k_norm_w = nullptr,
                    .rope_tab = {},
                    .kv_table = kv_state.view,
                    .cfg = cfg,
                };
                ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

                const auto pre_out = d_pre_out.download(env.stream.handle);
                for (size_t i = 0U; i < cr.local_rows.size(); ++i) {
                    const int lr = cr.local_rows[i];
                    const std::span<const __nv_bfloat16> got_row(
                        pre_out.data() + (static_cast<size_t>(lr) * kQRowElems), kQRowElems);
                    expect_synthetic_parity(cr.refs[i], got_row, single_row_shape,
                                            ltag + "_prefill_len" + std::to_string(end) + "_r" +
                                                std::to_string(lr));
                }

                // Decode at the crossing boundary position (end - 1).
                const int last_pos = end - 1;
                const DevBuf<__nv_bfloat16> d_q1(std::vector<__nv_bfloat16>(
                    h_q.begin() +
                        static_cast<ptrdiff_t>(static_cast<size_t>(last_pos) * kQRowElems),
                    h_q.begin() +
                        static_cast<ptrdiff_t>(static_cast<size_t>(last_pos + 1) * kQRowElems)));
                const DevBuf<int32_t> d_p1(std::vector<int32_t>{last_pos});
                ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(env, cfg, kv_state.view, d_q1,
                                                                 d_p1, nullptr, 1, end,
                                                                 kAttnMinKvPerSplit, d_dec_out));

                const auto dec_out = d_dec_out.download(env.stream.handle);
                expect_synthetic_parity(cr.refs.back(), dec_out, single_row_shape,
                                        ltag + "_decode_len" + std::to_string(end));
            }
            prev_end = end;
        }
        ASSERT_EQ(ref_idx, crossing_refs.size());
    }
}

// ============================================================================
// 4. Causal & SWA Window Perturbation Invariants + Mandatory Positive Control
// ============================================================================
TEST(AttnFa2Gpu, CausalAndSwaPerturbationInvariantsWithPositiveControl) {
    constexpr int kSeq = 1152;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 8;
    constexpr int kHd = 256;
    constexpr int kWindow = 1024;
    constexpr int kTargetPos =
        1100; // Window is [77, 1100]; outside is [0, 76]; future is [1101, 1151].
    constexpr int kOutsideLast = kTargetPos - kWindow;     // 76
    constexpr int kInsideFirst = kTargetPos - kWindow + 1; // 77
    constexpr size_t kQRowElems = static_cast<size_t>(kHeads) * static_cast<size_t>(kHd);
    constexpr size_t kKvRowElems = static_cast<size_t>(kKvHeads) * static_cast<size_t>(kHd);

    const AttnLayerConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .window_size = kWindow,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = KvStorageLayout::UnifiedKV,
        .sub_block_bytes = kKvSubBlock64KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    uint32_t rng = 0xCA05A101U;
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kSeq) * kQRowElems);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(kSeq) * kKvRowElems);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kSeq) * kKvRowElems);
    for (__nv_bfloat16& x : h_q) {
        x = rand_bf16(rng, 1.0F);
    }
    for (__nv_bfloat16& x : h_k) {
        x = rand_bf16(rng, 1.0F / std::sqrt(static_cast<float>(kHd)));
    }
    for (__nv_bfloat16& x : h_v) {
        x = rand_bf16(rng, 0.5F);
    }

    const DevBuf<__nv_bfloat16> d_q(h_q);
    const DevBuf<__nv_bfloat16> d_q_target(std::vector<__nv_bfloat16>(
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kTargetPos) * kQRowElems),
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kTargetPos + 1) * kQRowElems)));
    const DevBuf<int32_t> d_pos_target(std::vector<int32_t>{kTargetPos});
    const DevBuf<int32_t> d_kvlen_full(std::vector<int32_t>{kSeq});

    std::vector<int32_t> h_all_pos(kSeq);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
    const DevBuf<int32_t> d_all_pos(h_all_pos);

    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(32U, 8U));
    PagedKvArenaState kv_state;
    ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, 0xBADBEEF1U));

    DevBuf<__nv_bfloat16> d_pre_out(h_q.size());
    DevBuf<__nv_bfloat16> d_dec_out(kQRowElems);

    auto run_with_kv =
        [&](const std::vector<__nv_bfloat16>& k_vec, const std::vector<__nv_bfloat16>& v_vec,
            std::vector<__nv_bfloat16>& pre_out, std::vector<__nv_bfloat16>& dec_out) {
            const DevBuf<__nv_bfloat16> d_k(k_vec);
            const DevBuf<__nv_bfloat16> d_v(v_vec);
            const AttnAppendParams app{
                .k_src = d_k.ptr,
                .v_src = d_v.ptr,
                .k_row_stride = 0LL,
                .v_row_stride = 0LL,
                .total_rows = kSeq,
                .d_row_to_seq = nullptr,
                .d_positions = d_all_pos.ptr,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);

            d_pre_out.fill_bf16_sentinel(env.stream.handle);
            const AttnPrefillParams pre{
                .q = d_q.ptr,
                .out = d_pre_out.ptr,
                .q_len = kSeq,
                .q_offset = 0,
                .kv_len = kSeq,
                .seq_id = 0,
                .k_norm_w = nullptr,
                .rope_tab = {},
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);
            pre_out = d_pre_out.download(env.stream.handle);

            ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(env, cfg, kv_state.view, d_q_target,
                                                             d_pos_target, d_kvlen_full.ptr, 1,
                                                             kSeq, kAttnMinKvPerSplit, d_dec_out));
            dec_out = d_dec_out.download(env.stream.handle);
            ASSERT_NO_FATAL_FAILURE(expect_all_finite(pre_out, "fa2_perturb_pre"));
            ASSERT_NO_FATAL_FAILURE(expect_all_finite(dec_out, "fa2_perturb_dec"));
        };

    // Build an adversarial K/V token aligned with Q[kTargetPos, head=0] so that any leak
    // across a mask boundary immediately dominates softmax and mutates output[kTargetPos].
    auto poison_token = [&](std::vector<__nv_bfloat16>& k_vec, std::vector<__nv_bfloat16>& v_vec,
                            int pos) {
        const size_t q_base = static_cast<size_t>(kTargetPos) * kQRowElems;
        const size_t kv_base = static_cast<size_t>(pos) * kKvRowElems;
        for (int kh = 0; kh < kKvHeads; ++kh) {
            for (int d = 0; d < kHd; ++d) {
                const float qv = __bfloat162float(h_q[q_base + static_cast<size_t>(d)]);
                k_vec[kv_base + (static_cast<size_t>(kh) * kHd) + d] =
                    __float2bfloat16_rn(4.0F * qv);
                v_vec[kv_base + (static_cast<size_t>(kh) * kHd) + d] =
                    __float2bfloat16_rn(((d & 1) == 0) ? 12.0F : -12.0F);
            }
        }
    };

    std::vector<__nv_bfloat16> base_pre;
    std::vector<__nv_bfloat16> base_dec;
    ASSERT_NO_FATAL_FAILURE(run_with_kv(h_k, h_v, base_pre, base_dec));

    // Invariant A: Mutating all future tokens (pos > kTargetPos) leaves pos <= kTargetPos bit-exact.
    {
        auto k_fut = h_k;
        auto v_fut = h_v;
        for (int pos = kTargetPos + 1; pos < kSeq; ++pos) {
            poison_token(k_fut, v_fut, pos);
        }
        std::vector<__nv_bfloat16> fut_pre;
        std::vector<__nv_bfloat16> fut_dec;
        ASSERT_NO_FATAL_FAILURE(run_with_kv(k_fut, v_fut, fut_pre, fut_dec));

        const size_t prefix_bytes =
            static_cast<size_t>(kTargetPos + 1) * kQRowElems * sizeof(__nv_bfloat16);
        EXPECT_EQ(std::memcmp(base_pre.data(), fut_pre.data(), prefix_bytes), 0)
            << "Causal leak detected in FA2 prefill for pos <= " << kTargetPos;
        EXPECT_EQ(std::memcmp(base_dec.data(), fut_dec.data(), kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Causal leak detected in FA2 decode at pos == " << kTargetPos;
    }

    // Invariant B: Mutating all tokens outside SWA window (pos <= kTargetPos - 1024) leaves
    // output at pos == kTargetPos bit-exact.
    {
        auto k_swa = h_k;
        auto v_swa = h_v;
        for (int pos = 0; pos <= kOutsideLast; ++pos) {
            poison_token(k_swa, v_swa, pos);
        }
        std::vector<__nv_bfloat16> swa_pre;
        std::vector<__nv_bfloat16> swa_dec;
        ASSERT_NO_FATAL_FAILURE(run_with_kv(k_swa, v_swa, swa_pre, swa_dec));

        const size_t target_off = static_cast<size_t>(kTargetPos) * kQRowElems;
        EXPECT_EQ(std::memcmp(base_pre.data() + target_off, swa_pre.data() + target_off,
                              kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "SWA window leak detected in FA2 prefill at pos == " << kTargetPos;
        EXPECT_EQ(std::memcmp(base_dec.data(), swa_dec.data(), kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "SWA window leak detected in FA2 decode at pos == " << kTargetPos;
    }

    // Positive control: Mutating the oldest in-window token (pos == kTargetPos - 1024 + 1 == 77)
    // MUST change output at pos == kTargetPos.
    {
        auto k_in = h_k;
        auto v_in = h_v;
        poison_token(k_in, v_in, kInsideFirst);

        std::vector<__nv_bfloat16> in_pre;
        std::vector<__nv_bfloat16> in_dec;
        ASSERT_NO_FATAL_FAILURE(run_with_kv(k_in, v_in, in_pre, in_dec));

        const size_t target_off = static_cast<size_t>(kTargetPos) * kQRowElems;
        EXPECT_NE(std::memcmp(base_pre.data() + target_off, in_pre.data() + target_off,
                              kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Positive control failed: mutating in-window token " << kInsideFirst
            << " did not change FA2 prefill output at pos == " << kTargetPos;
        EXPECT_NE(std::memcmp(base_dec.data(), in_dec.data(), kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Positive control failed: mutating in-window token " << kInsideFirst
            << " did not change FA2 decode output at pos == " << kTargetPos;
    }
}

// ============================================================================
// 5. Q-Only Prep (HD in {64, 128, 256, 512}, In-Place, Strided, Unweighted, p-RoPE)
// ============================================================================
TEST(AttnFa2Gpu, PrepQOnlyAllHeadDimsInPlaceStridedAndWeightOffset) {
    auto bf16_ulp_dist = [](__nv_bfloat16 a, __nv_bfloat16 b) noexcept -> uint32_t {
        if (__bfloat162float(a) == __bfloat162float(b)) {
            return 0U;
        }
        const __nv_bfloat16_raw ra = a;
        const __nv_bfloat16_raw rb = b;
        auto ord = [](uint16_t bits) noexcept -> int32_t {
            return ((bits & 0x8000U) != 0U) ? -static_cast<int32_t>(bits & 0x7FFFU)
                                            : static_cast<int32_t>(bits);
        };
        return static_cast<uint32_t>(std::abs(ord(ra.x) - ord(rb.x)));
    };

    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    uint32_t rng = 0x1601A771U;
    constexpr int kRows = 5;
    const std::vector<int32_t> h_pos = {0, 1, 255, 256, 4097};
    const DevBuf<int32_t> d_pos(h_pos);

    struct QOnlyCase {
        int n_head;
        int head_dim;
        int rotary_pairs;
        double theta;
        int64_t extra_row_cols;
        bool in_place;
        bool weighted;
        float weight_offset;
    };
    const std::array<QOnlyCase, 6> cases = {{
        {8, 64, 32, 10000.0, 0LL, false, true, 0.0F},
        {8, 128, 64, 10000.0, 0LL, true, true, 1.0F},
        {16, 256, 128, 10000.0, 8LL * 256LL, false, true, 0.0F},
        {16, 512, 64, 1000000.0, 0LL, false, true, 0.0F},
        {8, 512, 64, 1000000.0, 0LL, true, false, 0.0F},
        {4, 256, 0, 10000.0, 0LL, false, true, 0.0F},
    }};
    constexpr float kEps = 1.0e-6F;

    for (const QOnlyCase& tc : cases) {
        SCOPED_TRACE(
            "hd=" + std::to_string(tc.head_dim) + " rot=" + std::to_string(tc.rotary_pairs) +
            " inplace=" + std::to_string(tc.in_place) + " weighted=" + std::to_string(tc.weighted));

        const int64_t packed = static_cast<int64_t>(tc.n_head) * static_cast<int64_t>(tc.head_dim);
        const int64_t in_stride = packed + tc.extra_row_cols;
        std::vector<__nv_bfloat16> h_src(static_cast<size_t>(kRows * in_stride));
        for (__nv_bfloat16& v : h_src) {
            v = rand_bf16(rng, 2.5F);
        }
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(tc.head_dim));
        for (__nv_bfloat16& v : h_w) {
            v = rand_bf16(rng, 1.25F);
        }

        DeviceRopeTable rope;
        warp::kernels::RopeTab tab{};
        const int32_t* pos_ptr = nullptr;
        if (tc.rotary_pairs > 0) {
            ASSERT_NO_FATAL_FAILURE(rope.init(tc.head_dim, tc.rotary_pairs, tc.theta, 8192LL));
            tab = rope.tab;
            pos_ptr = d_pos.ptr;
        }

        DevBuf<__nv_bfloat16> d_src(h_src);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kRows * packed));
        d_out.fill_bf16_sentinel(stream.handle);

        const AttnPrepQOnlyParams params{
            .q_src = d_src.ptr,
            .q_in_row_stride = (tc.extra_row_cols > 0LL) ? in_stride : 0LL,
            .q_out = tc.in_place ? d_src.ptr : d_out.ptr,
            .q_norm_w = tc.weighted ? d_w.ptr : nullptr,
            .eps = kEps,
            .weight_offset = tc.weight_offset,
            .rope_tab = tab,
            .total_rows = kRows,
            .d_positions = pos_ptr,
            .n_head = tc.n_head,
            .head_dim = tc.head_dim,
        };
        ASSERT_EQ(attn_prep_q_only_bf16(params, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<__nv_bfloat16> got =
            tc.in_place ? d_src.download(stream.handle) : d_out.download(stream.handle);

        // Clean-room FP64 oracle: direct (weight_offset + w) RMSNorm + NeoX RoPE/p-RoPE.
        const int half = tc.head_dim / 2;
        uint32_t max_ulp = 0U;
        size_t offset_red_diffs = 0U;
        for (int r = 0; r < kRows; ++r) {
            for (int h = 0; h < tc.n_head; ++h) {
                const size_t src_base = static_cast<size_t>((r * in_stride) + (h * tc.head_dim));
                const size_t dst_base = static_cast<size_t>((r * packed) + (h * tc.head_dim));
                std::vector<double> norm_v(static_cast<size_t>(tc.head_dim));
                double ss = 0.0;
                for (int d = 0; d < tc.head_dim; ++d) {
                    const double x = static_cast<double>(__bfloat162float(h_src[src_base + d]));
                    ss += x * x;
                }
                const double inv_rms =
                    1.0 / std::sqrt((ss / static_cast<double>(tc.head_dim)) + kEps);
                for (int d = 0; d < tc.head_dim; ++d) {
                    double v = static_cast<double>(__bfloat162float(h_src[src_base + d])) * inv_rms;
                    if (tc.weighted) {
                        const double w = static_cast<double>(__bfloat162float(h_w[d]));
                        v *= (static_cast<double>(tc.weight_offset) + w);
                    }
                    norm_v[d] = v;
                }
                std::vector<double> ref_v = norm_v;
                if (tc.rotary_pairs > 0) {
                    const int32_t pos = h_pos[static_cast<size_t>(r)];
                    for (int j = 0; j < tc.rotary_pairs; ++j) {
                        const double ang =
                            static_cast<double>(pos) *
                            std::pow(tc.theta, (-2.0 * static_cast<double>(j)) / tc.head_dim);
                        const double c = std::cos(ang);
                        const double s = std::sin(ang);
                        ref_v[j] = (norm_v[j] * c) - (norm_v[j + half] * s);
                        ref_v[j + half] = (norm_v[j + half] * c) + (norm_v[j] * s);
                    }
                }
                for (int d = 0; d < tc.head_dim; ++d) {
                    const __nv_bfloat16 ref_bf16 =
                        __float2bfloat16_rn(static_cast<float>(ref_v[d]));
                    ASSERT_TRUE(std::isfinite(__bfloat162float(got[dst_base + d])));
                    max_ulp = std::max(max_ulp, bf16_ulp_dist(got[dst_base + d], ref_bf16));
                    if (tc.weight_offset != 0.0F && tc.weighted) {
                        const double wrong_w = static_cast<double>(__bfloat162float(h_w[d]));
                        const double wrong_v =
                            static_cast<double>(__bfloat162float(h_src[src_base + d])) * inv_rms *
                            wrong_w;
                        if (bf16_ulp_dist(got[dst_base + d],
                                          __float2bfloat16_rn(static_cast<float>(wrong_v))) > 1U) {
                            ++offset_red_diffs;
                        }
                    }
                }
            }
        }
        EXPECT_LE(max_ulp, 1U);
        if (tc.weight_offset != 0.0F && tc.weighted) {
            EXPECT_GT(offset_red_diffs, static_cast<size_t>(kRows * packed) / 2U);
        }
    }

    // CUDA Graph capture & replay bit-exactness on Global HD=512 p-RoPE.
    {
        constexpr int kHeads = 16;
        constexpr int kHd = 512;
        constexpr int kRot = 64;
        const size_t total = static_cast<size_t>(kRows * kHeads * kHd);
        std::vector<__nv_bfloat16> h_q(total);
        std::vector<__nv_bfloat16> h_w(kHd);
        for (__nv_bfloat16& v : h_q) {
            v = rand_bf16(rng, 2.0F);
        }
        for (__nv_bfloat16& v : h_w) {
            v = rand_bf16(rng, 1.0F);
        }
        DeviceRopeTable rope;
        ASSERT_NO_FATAL_FAILURE(rope.init(kHd, kRot, 1000000.0, 8192LL));

        const DevBuf<__nv_bfloat16> d_q(h_q);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_eager(total);
        DevBuf<__nv_bfloat16> d_graph(total);
        d_eager.fill_bf16_sentinel(stream.handle);
        d_graph.fill_bf16_sentinel(stream.handle);

        AttnPrepQOnlyParams p{
            .q_src = d_q.ptr,
            .q_in_row_stride = 0LL,
            .q_out = d_eager.ptr,
            .q_norm_w = d_w.ptr,
            .eps = kEps,
            .weight_offset = 0.0F,
            .rope_tab = rope.tab,
            .total_rows = kRows,
            .d_positions = d_pos.ptr,
            .n_head = kHeads,
            .head_dim = kHd,
        };
        ASSERT_EQ(attn_prep_q_only_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        p.q_out = d_graph.ptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        {
            const warp::PdlScope pdl;
            ASSERT_EQ(attn_prep_q_only_bf16(p, stream.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto eager = d_eager.download(stream.handle);
        const auto graphed = d_graph.download(stream.handle);
        EXPECT_EQ(std::memcmp(eager.data(), graphed.data(), total * sizeof(__nv_bfloat16)), 0);
        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

TEST(AttnFa2Gpu, PrepQOnlyNegativeArgsLeaveSentinelUntouched) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kRows = 2;
    constexpr int kHeads = 4;
    constexpr int kHd = 256;
    const size_t total = static_cast<size_t>(kRows * kHeads * kHd);
    DevBuf<__nv_bfloat16> d_src(total + 512U);
    DevBuf<__nv_bfloat16> d_out(total);
    DevBuf<__nv_bfloat16> d_w(kHd);
    DevBuf<int32_t> d_pos(std::vector<int32_t>{0, 1});
    d_out.fill_bf16_sentinel(stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto sentinel_before = d_out.download(stream.handle);

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kHd, 128, 10000.0, 1024LL));

    const AttnPrepQOnlyParams valid{
        .q_src = d_src.ptr,
        .q_in_row_stride = 0LL,
        .q_out = d_out.ptr,
        .q_norm_w = d_w.ptr,
        .eps = 1.0e-6F,
        .weight_offset = 0.0F,
        .rope_tab = rope.tab,
        .total_rows = kRows,
        .d_positions = d_pos.ptr,
        .n_head = kHeads,
        .head_dim = kHd,
    };

    auto check_bad = [&](AttnPrepQOnlyParams bad, const char* tag) {
        EXPECT_EQ(attn_prep_q_only_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG) << tag;
    };

    {
        auto p = valid;
        p.head_dim = 96;
        check_bad(p, "unsupported_hd_96");
    }
    {
        auto p = valid;
        p.head_dim = 1024;
        check_bad(p, "unsupported_hd_1024");
    }
    {
        auto p = valid;
        p.total_rows = 0;
        check_bad(p, "zero_rows");
    }
    {
        auto p = valid;
        p.n_head = 0;
        check_bad(p, "zero_heads");
    }
    {
        auto p = valid;
        p.q_src = nullptr;
        check_bad(p, "null_q_src");
    }
    {
        auto p = valid;
        p.q_out = nullptr;
        check_bad(p, "null_q_out");
    }
    {
        auto p = valid;
        p.d_positions = nullptr;
        check_bad(p, "null_positions_with_rope");
    }
    {
        auto p = valid;
        p.eps = -1.0e-6F;
        check_bad(p, "neg_eps");
    }
    {
        auto p = valid;
        p.weight_offset = std::numeric_limits<float>::infinity();
        check_bad(p, "inf_weight_offset");
    }
    {
        auto p = valid;
        p.rope_tab.head_dim = 128;
        check_bad(p, "rope_hd_mismatch");
    }
    {
        auto p = valid;
        p.q_in_row_stride = (kHeads * kHd) - 8;
        check_bad(p, "short_stride");
    }
    {
        auto p = valid;
        p.q_in_row_stride = (kHeads * kHd) + 4;
        check_bad(p, "unaligned_stride");
    }
    {
        auto p = valid;
        p.q_out = d_src.ptr;
        p.q_in_row_stride = (kHeads * kHd) + 64;
        check_bad(p, "strided_inplace_multi_row");
    }
    {
        auto p = valid;
        p.q_out = d_out.ptr + 1;
        check_bad(p, "misaligned_q_out");
    }

    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto sentinel_after = d_out.download(stream.handle);
    EXPECT_EQ(std::memcmp(sentinel_before.data(), sentinel_after.data(),
                          sentinel_before.size() * sizeof(__nv_bfloat16)),
              0);
}

} // namespace
} // namespace warp::attn
