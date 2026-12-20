#include "golden.hpp"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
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

constexpr int kGlobalHeadDim = 512;
constexpr int kGlobalRotaryPairs = 64;
constexpr double kGlobalRopeTheta = 1000000.0;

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
        logical_blocks = (max_tokens + geom.block_tokens - 1) / geom.block_tokens;
        ASSERT_GT(logical_blocks, 0);

        const int max_logical = logical_blocks + kTrailingGuardLogicalBlocks;
        const size_t live_needed = static_cast<size_t>(logical_blocks) *
                                   static_cast<size_t>(geom.block_ids_per_logical_block);
        const uint32_t blocks_per_page = static_cast<uint32_t>(kVmmPageBytes / cfg.sub_block_bytes);
        // Add decoy blocks on small allocations so physical IDs always scatter across >= 2 pages.
        const size_t decoy_count = (live_needed >= (static_cast<size_t>(blocks_per_page) * 4U))
                                       ? 0U
                                       : (static_cast<size_t>(blocks_per_page) + 5U);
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

        // Pre-fill every mapped RW page of VA_KV with a finite non-zero sentinel.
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

[[nodiscard]] float rand_sym_f32(uint32_t& state, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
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

void run_decode_with_sentinel(VmmContext& env, const AttnLayerConfig& cfg,
                              const AttnKvTableDeviceView& kv_view,
                              const DevBuf<__nv_bfloat16>& d_q, const DevBuf<int32_t>& d_pos,
                              const int32_t* d_kv_lens, int total_rows, int max_kv_len,
                              int min_kv_per_split, const __nv_bfloat16* k_norm_w,
                              const warp::kernels::RopeTab& rope_tab, DevBuf<__nv_bfloat16>& d_out,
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
        .k_norm_w = k_norm_w,
        .rope_tab = rope_tab,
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
// 1. Synthetic Split-D HD = 512 Golden Parity (16Q/1KV, 16Q/2KV, k_eq_v=false,
//    Extreme +-1e4 Logits) — Full Prefill, Chunked Prefill, & Split-KV Decode
// ============================================================================
TEST(AttnSplitDGpu, SyntheticGoldenParityPrefillChunkedAndDecode) {
    const GoldenPackage pkg = open_phase06_golden();

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kGlobalHeadDim, kGlobalRotaryPairs, kGlobalRopeTheta, 256LL));

    struct SplitDSynSpec {
        const char* prefix;
        int seq_len;
        int n_head;
        int n_kv;
        bool k_eq_v;
        KvStorageLayout kv_layout;
        uint32_t sub_block_bytes;
        int chunk_offset;
    };

    const std::array<SplitDSynSpec, 5> specs = {{
        {"syn_hd512_keqv_12b", 129, 16, 1, true, KvStorageLayout::VOnly, kKvSubBlock16KiB, 37},
        {"syn_hd512_keqv_26b", 129, 16, 2, true, KvStorageLayout::VOnly, kKvSubBlock32KiB, 37},
        {"syn_hd512_nokv_eq", 65, 4, 1, false, KvStorageLayout::UnifiedKV, kKvSubBlock16KiB, 29},
        {"syn_hd512_nokv_eq", 65, 4, 1, false, KvStorageLayout::SplitKV, kKvSubBlock16KiB, 29},
        {"syn_hd512_extreme", 64, 16, 1, true, KvStorageLayout::VOnly, kKvSubBlock16KiB, 29},
    }};

    uint32_t seed = 0xD5120001U;
    for (const SplitDSynSpec& sp : specs) {
        const std::string pfx(sp.prefix);
        const std::string tag =
            pfx + (sp.kv_layout == KvStorageLayout::VOnly
                       ? "_vonly"
                       : (sp.kv_layout == KvStorageLayout::UnifiedKV ? "_unified" : "_split"));
        SCOPED_TRACE(tag);

        const auto h_q = load_golden_bf16(pkg, pfx + ".q");
        const auto h_v = load_golden_bf16(pkg, pfx + ".v");
        const auto h_ref = load_golden_f64(pkg, pfx + ".o_ref");

        const DevBuf<__nv_bfloat16> d_q(h_q);
        const DevBuf<__nv_bfloat16> d_v(h_v);

        std::unique_ptr<DevBuf<__nv_bfloat16>> d_k;
        std::unique_ptr<DevBuf<__nv_bfloat16>> d_k_norm;
        if (sp.k_eq_v) {
            d_k_norm =
                std::make_unique<DevBuf<__nv_bfloat16>>(load_golden_bf16(pkg, pfx + ".k_norm"));
        } else {
            d_k = std::make_unique<DevBuf<__nv_bfloat16>>(load_golden_bf16(pkg, pfx + ".k"));
        }

        std::vector<int32_t> h_pos(static_cast<size_t>(sp.seq_len));
        std::iota(h_pos.begin(), h_pos.end(), 0);
        const DevBuf<int32_t> d_pos(h_pos);

        const AttnLayerConfig cfg{
            .n_head = sp.n_head,
            .n_kv = sp.n_kv,
            .head_dim = kGlobalHeadDim,
            .window_size = 0,
            .attn_scale = 1.0F,
            .k_eq_v = sp.k_eq_v,
            .kv_layout = sp.kv_layout,
            .sub_block_bytes = sp.sub_block_bytes,
            .ring_capacity_tokens = 0,
            .max_chunk_tokens = 1,
        };
        ASSERT_EQ(attn_prepare(cfg), WARP_OK);

        VmmContext env;
        ASSERT_NO_FATAL_FAILURE(env.init(24U, 8U));
        PagedKvArenaState kv_state;
        ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, sp.seq_len, seed++));

        const AttnAppendParams app{
            .k_src = sp.k_eq_v ? nullptr : d_k->ptr,
            .v_src = d_v.ptr,
            .k_row_stride = 0LL,
            .v_row_stride = 0LL,
            .total_rows = sp.seq_len,
            .d_row_to_seq = nullptr,
            .d_positions = d_pos.ptr,
            .kv_table = kv_state.view,
            .cfg = cfg,
        };
        ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);

        const __nv_bfloat16* k_norm_ptr = sp.k_eq_v ? d_k_norm->ptr : nullptr;
        const warp::kernels::RopeTab active_rope = sp.k_eq_v ? rope.tab : warp::kernels::RopeTab{};

        // (a) Full prefill (q_offset = 0).
        DevBuf<__nv_bfloat16> d_pre_full(h_q.size());
        d_pre_full.fill_bf16_sentinel(env.stream.handle);
        const AttnPrefillParams pre_full{
            .q = d_q.ptr,
            .out = d_pre_full.ptr,
            .q_len = sp.seq_len,
            .q_offset = 0,
            .kv_len = sp.seq_len,
            .seq_id = 0,
            .k_norm_w = k_norm_ptr,
            .rope_tab = active_rope,
            .kv_table = kv_state.view,
            .cfg = cfg,
        };
        ASSERT_EQ(attn_prefill_paged_bf16(pre_full, env.stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

        const auto got_full = d_pre_full.download(env.stream.handle);
        const std::array<uint64_t, 3> full_shape = {
            static_cast<uint64_t>(sp.seq_len), static_cast<uint64_t>(sp.n_head), kGlobalHeadDim};
        expect_synthetic_parity(h_ref, got_full, full_shape, tag + "_prefill_full");

        // (b) Chunked prefill (q_offset > 0, non-aligned to Bc=16 / Br=64).
        const int chunk_len = sp.seq_len - sp.chunk_offset;
        const size_t row_elems = static_cast<size_t>(sp.n_head) * kGlobalHeadDim;
        const size_t chunk_off_elems = static_cast<size_t>(sp.chunk_offset) * row_elems;
        DevBuf<__nv_bfloat16> d_pre_chunk(static_cast<size_t>(chunk_len) * row_elems);
        d_pre_chunk.fill_bf16_sentinel(env.stream.handle);

        const AttnPrefillParams pre_chunk{
            .q = d_q.ptr + chunk_off_elems,
            .out = d_pre_chunk.ptr,
            .q_len = chunk_len,
            .q_offset = sp.chunk_offset,
            .kv_len = sp.seq_len,
            .seq_id = 0,
            .k_norm_w = k_norm_ptr,
            .rope_tab = active_rope,
            .kv_table = kv_state.view,
            .cfg = cfg,
        };
        ASSERT_EQ(attn_prefill_paged_bf16(pre_chunk, env.stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

        const auto got_chunk = d_pre_chunk.download(env.stream.handle);
        const std::span<const double> ref_chunk(h_ref.data() + chunk_off_elems,
                                                static_cast<size_t>(chunk_len) * row_elems);
        const std::array<uint64_t, 3> chunk_shape = {
            static_cast<uint64_t>(chunk_len), static_cast<uint64_t>(sp.n_head), kGlobalHeadDim};
        expect_synthetic_parity(ref_chunk, got_chunk, chunk_shape, tag + "_prefill_chunked");

        // (c) Decode parity (single-split + forced split-KV combine) vs golden & vs prefill.
        const std::array<int, 7> sample_pos = {0, 1, 15, 16, 31, 32, sp.seq_len - 1};
        std::vector<__nv_bfloat16> h_q_dec;
        std::vector<int32_t> h_pos_dec;
        std::vector<double> h_ref_dec;
        std::vector<double> h_pre_sel;
        h_q_dec.reserve(sample_pos.size() * row_elems);
        h_ref_dec.reserve(sample_pos.size() * row_elems);
        h_pre_sel.reserve(sample_pos.size() * row_elems);
        for (const int pos : sample_pos) {
            const size_t off = static_cast<size_t>(pos) * row_elems;
            h_q_dec.insert(h_q_dec.end(), h_q.begin() + static_cast<ptrdiff_t>(off),
                           h_q.begin() + static_cast<ptrdiff_t>(off + row_elems));
            h_ref_dec.insert(h_ref_dec.end(), h_ref.begin() + static_cast<ptrdiff_t>(off),
                             h_ref.begin() + static_cast<ptrdiff_t>(off + row_elems));
            for (size_t i = 0U; i < row_elems; ++i) {
                h_pre_sel.push_back(static_cast<double>(__bfloat162float(got_full[off + i])));
            }
            h_pos_dec.push_back(pos);
        }

        const DevBuf<__nv_bfloat16> d_q_dec(h_q_dec);
        const DevBuf<int32_t> d_pos_dec(h_pos_dec);
        DevBuf<__nv_bfloat16> d_out_dec(h_q_dec.size());
        const std::array<uint64_t, 3> dec_shape = {static_cast<uint64_t>(sample_pos.size()),
                                                   static_cast<uint64_t>(sp.n_head),
                                                   kGlobalHeadDim};

        for (const int min_kv_split : {kAttnMinKvPerSplit, 16}) {
            int splits = 0;
            ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(
                env, cfg, kv_state.view, d_q_dec, d_pos_dec, nullptr,
                static_cast<int>(sample_pos.size()), sp.seq_len, min_kv_split, k_norm_ptr,
                active_rope, d_out_dec, &splits));
            if (min_kv_split == 16) {
                EXPECT_GT(splits, 1) << tag << ": expected split-KV path to activate";
            }
            const auto got_dec = d_out_dec.download(env.stream.handle);
            const std::string dtag = tag + "_decode_ms" + std::to_string(min_kv_split);
            expect_synthetic_parity(h_ref_dec, got_dec, dec_shape, dtag + "_vs_ref");
            expect_synthetic_parity(h_pre_sel, got_dec, dec_shape, dtag + "_vs_prefill");
        }
    }
}

// ============================================================================
// 2. Real Gemma 4 Layer 5 & Layer 47 (HD = 512, k_eq_v = true) Golden Parity
// ============================================================================
TEST(AttnSplitDGpu, RealGemma4Layer5AndLayer47GoldenParity) {
    constexpr int kSeq = 64;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 1;
    constexpr float kEps = 1.0e-6F;

    const GoldenPackage pkg = open_phase06_golden();
    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kGlobalHeadDim, kGlobalRotaryPairs, kGlobalRopeTheta, 256LL));

    const AttnLayerConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kGlobalHeadDim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = kKvSubBlock16KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    std::vector<int32_t> h_pos(kSeq);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    const DevBuf<int32_t> d_pos(h_pos);

    const std::array<uint64_t, 3> full_shape = {kSeq, kHeads, kGlobalHeadDim};
    const std::array<int, 2> layers = {5, 47};

    uint32_t seed = 0x6E445047U;
    for (const int layer_idx : layers) {
        const std::string pfx = "l" + std::to_string(layer_idx);
        SCOPED_TRACE(pfx);

        const auto h_q = load_golden_bf16(pkg, pfx + ".q_bf16");
        const auto h_v = load_golden_bf16(pkg, pfx + ".v_bf16");
        const auto h_qk = load_golden_bf16(pkg, pfx + ".qk_bf16");
        const auto h_q_norm = load_golden_bf16(pkg, pfx + ".q_norm");
        const auto h_k_norm = load_golden_bf16(pkg, pfx + ".k_norm");
        const auto h_ref_f32 = load_golden_f64(pkg, pfx + ".o_ref_f32");
        const auto h_ref_bf16in = load_golden_f64(pkg, pfx + ".o_ref_bf16in_f32");

        const DevBuf<__nv_bfloat16> d_q_prepped(h_q);
        const DevBuf<__nv_bfloat16> d_v_prepped(h_v);
        const DevBuf<__nv_bfloat16> d_qk(h_qk);
        const DevBuf<__nv_bfloat16> d_q_norm(h_q_norm);
        const DevBuf<__nv_bfloat16> d_k_norm(h_k_norm);

        // Path (a): Standalone kv_cache_append_bf16 (V-only) -> Split-D prefill.
        {
            VmmContext env;
            ASSERT_NO_FATAL_FAILURE(env.init(16U, 4U));
            PagedKvArenaState kv_state;
            ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, seed++));

            const AttnAppendParams app{
                .k_src = nullptr,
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
                .k_norm_w = d_k_norm.ptr,
                .rope_tab = rope.tab,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

            const auto got = d_out.download(env.stream.handle);
            expect_real_gemma4_parity(h_ref_f32, h_ref_bf16in, got, full_shape,
                                      pfx + "_standalone_prefill");
        }

        // Path (b): Fused attn_prep_and_kv_append_bf16 -> Split-D prefill & split-KV decode.
        {
            VmmContext env;
            ASSERT_NO_FATAL_FAILURE(env.init(16U, 8U));
            PagedKvArenaState kv_state;
            ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, seed++));

            DevBuf<__nv_bfloat16> d_q_fused(h_q.size());
            d_q_fused.fill_bf16_sentinel(env.stream.handle);

            const AttnPrepAppendParams prep{
                .qkv_src = d_qk.ptr,
                .qkv_row_stride = 0LL,
                .q_out = d_q_fused.ptr,
                .q_norm_w = d_q_norm.ptr,
                .k_norm_w = nullptr,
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
                .k_norm_w = d_k_norm.ptr,
                .rope_tab = rope.tab,
                .kv_table = kv_state.view,
                .cfg = cfg,
            };
            ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

            const auto got_pre = d_out.download(env.stream.handle);
            expect_real_gemma4_parity(h_ref_f32, h_ref_bf16in, got_pre, full_shape,
                                      pfx + "_fused_prefill");

            // Decode on sampled positions (both single-split and multi-split combine).
            const std::array<int, 7> sample_pos = {0, 1, 15, 16, 31, 47, 63};
            const size_t row_elems = static_cast<size_t>(kHeads) * kGlobalHeadDim;
            const auto h_q_fused = d_q_fused.download(env.stream.handle);
            expect_fused_q_parity(h_q, h_q_fused, full_shape, pfx + "_fused_q");

            std::vector<__nv_bfloat16> h_q_dec;
            std::vector<int32_t> h_pos_dec;
            std::vector<double> ref_f32_sel;
            std::vector<double> ref_bf16in_sel;
            h_q_dec.reserve(sample_pos.size() * row_elems);
            ref_f32_sel.reserve(sample_pos.size() * row_elems);
            ref_bf16in_sel.reserve(sample_pos.size() * row_elems);
            for (const int pos : sample_pos) {
                const size_t off = static_cast<size_t>(pos) * row_elems;
                h_q_dec.insert(h_q_dec.end(), h_q_fused.begin() + static_cast<ptrdiff_t>(off),
                               h_q_fused.begin() + static_cast<ptrdiff_t>(off + row_elems));
                ref_f32_sel.insert(ref_f32_sel.end(),
                                   h_ref_f32.begin() + static_cast<ptrdiff_t>(off),
                                   h_ref_f32.begin() + static_cast<ptrdiff_t>(off + row_elems));
                ref_bf16in_sel.insert(
                    ref_bf16in_sel.end(), h_ref_bf16in.begin() + static_cast<ptrdiff_t>(off),
                    h_ref_bf16in.begin() + static_cast<ptrdiff_t>(off + row_elems));
                h_pos_dec.push_back(pos);
            }

            const DevBuf<__nv_bfloat16> d_q_dec(h_q_dec);
            const DevBuf<int32_t> d_pos_dec(h_pos_dec);
            DevBuf<__nv_bfloat16> d_out_dec(h_q_dec.size());
            const std::array<uint64_t, 3> dec_shape = {static_cast<uint64_t>(sample_pos.size()),
                                                       kHeads, kGlobalHeadDim};

            for (const int min_kv_split : {kAttnMinKvPerSplit, 16}) {
                int splits = 0;
                ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(
                    env, cfg, kv_state.view, d_q_dec, d_pos_dec, nullptr,
                    static_cast<int>(sample_pos.size()), kSeq, min_kv_split, d_k_norm.ptr, rope.tab,
                    d_out_dec, &splits));
                if (min_kv_split == 16) {
                    EXPECT_GT(splits, 1) << pfx << ": expected split-KV path to activate";
                }
                const auto got_dec = d_out_dec.download(env.stream.handle);
                expect_real_gemma4_parity(ref_f32_sel, ref_bf16in_sel, got_dec, dec_shape,
                                          pfx + "_fused_decode_ms" + std::to_string(min_kv_split));
            }
        }
    }
}

// ============================================================================
// 3. Long-Context (32,768 tokens) Split-D HD = 512 split-KV Decode &
//    Irregular Remainder Lengths (1, 7, 16, 17, 63, 64, 65, 32768)
// ============================================================================
TEST(AttnSplitDGpu, LongContext32768SplitKvDecodeAndIrregularRemainders) {
    constexpr int kMaxLen = 32768;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 1;
    constexpr int kHalfDim = kGlobalHeadDim / 2;
    constexpr size_t kQRowElems = static_cast<size_t>(kHeads) * kGlobalHeadDim;
    const std::array<int, 8> test_lengths = {1, 7, 16, 17, 63, 64, 65, kMaxLen};

    const AttnLayerConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kGlobalHeadDim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = kKvSubBlock16KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    uint32_t rng = 0x32768512U;
    std::vector<__nv_bfloat16> h_q(kQRowElems);
    for (__nv_bfloat16& x : h_q) {
        x = __float2bfloat16_rn(rand_sym_f32(rng, 1.0F));
    }
    std::vector<__nv_bfloat16> h_k_norm(kGlobalHeadDim);
    for (int d = 0; d < kGlobalHeadDim; ++d) {
        const float u = static_cast<float>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0F;
        h_k_norm[static_cast<size_t>(d)] = __float2bfloat16_rn(0.03F + (0.09F * u));
    }

    // Generate 32,768 unit-RMS BF16 V vectors and plant distinct high-signal keys in early,
    // middle, and final splits so dropping or mis-combining any split fails loudly.
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kMaxLen) * kGlobalHeadDim);
    std::array<float, kGlobalHeadDim> tmp_v{};
    for (int t = 0; t < kMaxLen; ++t) {
        double ss = 0.0;
        for (int d = 0; d < kGlobalHeadDim; ++d) {
            const float val = rand_sym_f32(rng, 1.0F);
            tmp_v[static_cast<size_t>(d)] = val;
            ss += static_cast<double>(val) * static_cast<double>(val);
        }
        const double inv_rms = 1.0 / std::sqrt((ss / static_cast<double>(kGlobalHeadDim)) + 1.0e-6);
        const size_t base = static_cast<size_t>(t) * kGlobalHeadDim;
        for (int d = 0; d < kGlobalHeadDim; ++d) {
            h_v[base + static_cast<size_t>(d)] =
                __float2bfloat16_rn(static_cast<float>(tmp_v[static_cast<size_t>(d)] * inv_rms));
        }
    }
    for (const int anchor : {17, 16385, kMaxLen - 1}) {
        const size_t base = static_cast<size_t>(anchor) * kGlobalHeadDim;
        for (int d = kHalfDim + kGlobalRotaryPairs; d < kGlobalHeadDim; ++d) {
            const float q0 = __bfloat162float(h_q[static_cast<size_t>(d)]);
            h_v[base + static_cast<size_t>(d)] = __float2bfloat16_rn(2.0F * q0);
        }
    }

    // Independent clean-room FP64 CPU reference computed in one linear pass over t = 0..32767.
    std::array<std::array<double, kGlobalHeadDim>, kHeads> q_f64{};
    for (int h = 0; h < kHeads; ++h) {
        for (int d = 0; d < kGlobalHeadDim; ++d) {
            q_f64[static_cast<size_t>(h)][static_cast<size_t>(d)] = static_cast<double>(
                __bfloat162float(h_q[(static_cast<size_t>(h) * kGlobalHeadDim) + d]));
        }
    }
    std::array<double, kGlobalHeadDim> kn_f64{};
    for (int d = 0; d < kGlobalHeadDim; ++d) {
        kn_f64[static_cast<size_t>(d)] =
            static_cast<double>(__bfloat162float(h_k_norm[static_cast<size_t>(d)]));
    }
    std::array<double, kGlobalRotaryPairs> inv_freq{};
    for (int p = 0; p < kGlobalRotaryPairs; ++p) {
        inv_freq[static_cast<size_t>(p)] = std::pow(
            kGlobalRopeTheta, -2.0 * static_cast<double>(p) / static_cast<double>(kGlobalHeadDim));
    }

    std::vector<double> all_scores(static_cast<size_t>(kHeads) * static_cast<size_t>(kMaxLen));
    std::array<double, kGlobalHeadDim> k_rot{};
    for (int t = 0; t < kMaxLen; ++t) {
        const size_t v_base = static_cast<size_t>(t) * kGlobalHeadDim;
        for (int d = 0; d < kGlobalHeadDim; ++d) {
            k_rot[static_cast<size_t>(d)] = static_cast<double>(__bfloat162float(h_v[v_base + d])) *
                                            kn_f64[static_cast<size_t>(d)];
        }
        const auto pos_d = static_cast<double>(t);
        for (int p = 0; p < kGlobalRotaryPairs; ++p) {
            const double angle = pos_d * inv_freq[static_cast<size_t>(p)];
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const double x1 = k_rot[static_cast<size_t>(p)];
            const double x2 = k_rot[static_cast<size_t>(kHalfDim + p)];
            k_rot[static_cast<size_t>(p)] = (x1 * c) - (x2 * s);
            k_rot[static_cast<size_t>(kHalfDim + p)] = (x2 * c) + (x1 * s);
        }
        for (int h = 0; h < kHeads; ++h) {
            double dot = 0.0;
            const auto& qh = q_f64[static_cast<size_t>(h)];
            for (int d = 0; d < kGlobalHeadDim; ++d) {
                dot += qh[static_cast<size_t>(d)] * k_rot[static_cast<size_t>(d)];
            }
            all_scores[(static_cast<size_t>(h) * kMaxLen) + static_cast<size_t>(t)] = dot;
        }
    }

    auto compute_prefix_ref_f64 = [&](int len) -> std::vector<double> {
        std::vector<double> out(kQRowElems, 0.0);
        std::vector<double> probs(static_cast<size_t>(len), 0.0);
        for (int h = 0; h < kHeads; ++h) {
            const double* s_row = all_scores.data() + (static_cast<size_t>(h) * kMaxLen);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int t = 0; t < len; ++t) {
                max_s = std::max(max_s, s_row[t]);
            }
            double sum_e = 0.0;
            for (int t = 0; t < len; ++t) {
                const double w = std::exp(s_row[t] - max_s);
                probs[static_cast<size_t>(t)] = w;
                sum_e += w;
            }
            const double inv_sum = 1.0 / sum_e;
            double* out_h = out.data() + (static_cast<size_t>(h) * kGlobalHeadDim);
            for (int t = 0; t < len; ++t) {
                const double p = probs[static_cast<size_t>(t)] * inv_sum;
                const size_t v_base = static_cast<size_t>(t) * kGlobalHeadDim;
                for (int d = 0; d < kGlobalHeadDim; ++d) {
                    out_h[d] += p * static_cast<double>(__bfloat162float(h_v[v_base + d]));
                }
            }
        }
        return out;
    };

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(
        rope.init(kGlobalHeadDim, kGlobalRotaryPairs, kGlobalRopeTheta, kMaxLen));

    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(32U, 8U)); // 16 pages for 2,048 16 KiB blocks + 8 slab pages
    PagedKvArenaState kv_state;
    ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kMaxLen, 0x32768AAAU));
    ASSERT_EQ(kv_state.logical_blocks, 2048);

    const DevBuf<__nv_bfloat16> d_v(h_v);
    const DevBuf<__nv_bfloat16> d_q1(h_q);
    const DevBuf<__nv_bfloat16> d_k_norm(h_k_norm);
    std::vector<int32_t> h_all_pos(kMaxLen);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
    const DevBuf<int32_t> d_all_pos(h_all_pos);

    const AttnAppendParams app{
        .k_src = nullptr,
        .v_src = d_v.ptr,
        .k_row_stride = 0LL,
        .v_row_stride = 0LL,
        .total_rows = kMaxLen,
        .d_row_to_seq = nullptr,
        .d_positions = d_all_pos.ptr,
        .kv_table = kv_state.view,
        .cfg = cfg,
    };
    ASSERT_EQ(kv_cache_append_bf16(app, env.stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

    DevBuf<int32_t> d_pos1(1U);
    DevBuf<__nv_bfloat16> d_out1(kQRowElems);
    const std::array<uint64_t, 3> row_shape = {1ULL, kHeads, kGlobalHeadDim};

    // Save short-prefix references so we can cross-check irregular prefill remainders too.
    std::vector<std::vector<double>> short_refs;
    for (const int len : test_lengths) {
        const std::vector<double> ref = compute_prefix_ref_f64(len);
        if (len <= 65) {
            short_refs.push_back(ref);
        }

        d_pos1.upload(std::vector<int32_t>{len - 1}, env.stream.handle);
        int splits = 0;
        ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(env, cfg, kv_state.view, d_q1, d_pos1,
                                                         nullptr, 1, len, kAttnMinKvPerSplit,
                                                         d_k_norm.ptr, rope.tab, d_out1, &splits));
        if (len == kMaxLen) {
            EXPECT_GT(splits, 1) << "32,768-token decode must exercise multi-split combine";
        }
        const auto got = d_out1.download(env.stream.handle);
        expect_synthetic_parity(ref, got, row_shape, "split_d_decode_len" + std::to_string(len));
    }

    // Verify Split-D prefill across irregular remainder lengths {1, 7, 16, 17, 63, 64, 65}.
    constexpr int kShortMax = 65;
    std::vector<__nv_bfloat16> h_q65(static_cast<size_t>(kShortMax) * kQRowElems);
    for (int r = 0; r < kShortMax; ++r) {
        std::copy(h_q.begin(), h_q.end(),
                  h_q65.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r) * kQRowElems));
    }
    const DevBuf<__nv_bfloat16> d_q65(h_q65);
    DevBuf<__nv_bfloat16> d_pre65(h_q65.size());
    d_pre65.fill_bf16_sentinel(env.stream.handle);

    const AttnPrefillParams pre65{
        .q = d_q65.ptr,
        .out = d_pre65.ptr,
        .q_len = kShortMax,
        .q_offset = 0,
        .kv_len = kShortMax,
        .seq_id = 0,
        .k_norm_w = d_k_norm.ptr,
        .rope_tab = rope.tab,
        .kv_table = kv_state.view,
        .cfg = cfg,
    };
    ASSERT_EQ(attn_prefill_paged_bf16(pre65, env.stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);

    const auto got_pre65 = d_pre65.download(env.stream.handle);
    for (size_t i = 0U; i < short_refs.size(); ++i) {
        const int len = test_lengths[i];
        const size_t row_off = static_cast<size_t>(len - 1) * kQRowElems;
        const std::span<const __nv_bfloat16> got_row(got_pre65.data() + row_off, kQRowElems);
        expect_synthetic_parity(short_refs[i], got_row, row_shape,
                                "split_d_prefill_row_len" + std::to_string(len));
    }
}

// ============================================================================
// 4. Causal Perturbation Invariant + Positive Control (Split-D HD=512, k_eq_v)
// ============================================================================
TEST(AttnSplitDGpu, CausalPerturbationInvariantWithPositiveControl) {
    constexpr int kSeq = 96;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 1;
    constexpr int kTargetPos = 47; // Crosses block/tile boundary 48 inside Br=64 CTA [0..63].
    constexpr int kPastMutPos = 19;
    constexpr int kHalfDim = kGlobalHeadDim / 2;
    constexpr size_t kQRowElems = static_cast<size_t>(kHeads) * kGlobalHeadDim;

    const AttnLayerConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kGlobalHeadDim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = KvStorageLayout::VOnly,
        .sub_block_bytes = kKvSubBlock16KiB,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    ASSERT_EQ(attn_prepare(cfg), WARP_OK);

    DeviceRopeTable rope;
    ASSERT_NO_FATAL_FAILURE(rope.init(kGlobalHeadDim, kGlobalRotaryPairs, kGlobalRopeTheta, 256LL));

    uint32_t rng = 0xCA055120U;
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kSeq) * kQRowElems);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kSeq) * kGlobalHeadDim);
    std::vector<__nv_bfloat16> h_k_norm(kGlobalHeadDim);
    for (__nv_bfloat16& x : h_q) {
        x = __float2bfloat16_rn(rand_sym_f32(rng, 1.0F));
    }
    for (__nv_bfloat16& x : h_v) {
        x = __float2bfloat16_rn(rand_sym_f32(rng, 1.0F));
    }
    for (int d = 0; d < kGlobalHeadDim; ++d) {
        const float u = static_cast<float>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0F;
        h_k_norm[static_cast<size_t>(d)] = __float2bfloat16_rn(0.05F + (0.10F * u));
    }

    const DevBuf<__nv_bfloat16> d_q(h_q);
    const DevBuf<__nv_bfloat16> d_k_norm(h_k_norm);
    const DevBuf<__nv_bfloat16> d_q_target(std::vector<__nv_bfloat16>(
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kTargetPos) * kQRowElems),
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kTargetPos + 1) * kQRowElems)));
    const DevBuf<int32_t> d_pos_target(std::vector<int32_t>{kTargetPos});
    const DevBuf<int32_t> d_kvlen_full(std::vector<int32_t>{kSeq});

    std::vector<int32_t> h_all_pos(kSeq);
    std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
    const DevBuf<int32_t> d_all_pos(h_all_pos);

    VmmContext env;
    ASSERT_NO_FATAL_FAILURE(env.init(16U, 8U));
    PagedKvArenaState kv_state;
    ASSERT_NO_FATAL_FAILURE(kv_state.init(env, cfg, kSeq, 0xD512CA05U));

    DevBuf<__nv_bfloat16> d_pre_out(h_q.size());
    DevBuf<__nv_bfloat16> d_dec_out(kQRowElems);

    auto run_with_v = [&](const std::vector<__nv_bfloat16>& v_vec,
                          std::vector<__nv_bfloat16>& pre_out,
                          std::vector<__nv_bfloat16>& dec_out) {
        const DevBuf<__nv_bfloat16> d_v(v_vec);
        const AttnAppendParams app{
            .k_src = nullptr,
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
            .k_norm_w = d_k_norm.ptr,
            .rope_tab = rope.tab,
            .kv_table = kv_state.view,
            .cfg = cfg,
        };
        ASSERT_EQ(attn_prefill_paged_bf16(pre, env.stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(env.stream.handle), cudaSuccess);
        pre_out = d_pre_out.download(env.stream.handle);

        ASSERT_NO_FATAL_FAILURE(run_decode_with_sentinel(env, cfg, kv_state.view, d_q_target,
                                                         d_pos_target, d_kvlen_full.ptr, 1, kSeq,
                                                         16, d_k_norm.ptr, rope.tab, d_dec_out));
        dec_out = d_dec_out.download(env.stream.handle);
        ASSERT_NO_FATAL_FAILURE(expect_all_finite(pre_out, "split_d_perturb_pre"));
        ASSERT_NO_FATAL_FAILURE(expect_all_finite(dec_out, "split_d_perturb_dec"));
    };

    // Craft adversarial V aligned with Q[kTargetPos, head=0] in unrotated channels [320..511]
    // where p-RoPE is identity and k_norm_w > 0, guaranteeing a dominant positive logit.
    auto poison_v_token = [&](std::vector<__nv_bfloat16>& v_vec, int pos) {
        const size_t q_base = static_cast<size_t>(kTargetPos) * kQRowElems;
        const size_t v_base = static_cast<size_t>(pos) * kGlobalHeadDim;
        for (int d = 0; d < kGlobalHeadDim; ++d) {
            if (d >= (kHalfDim + kGlobalRotaryPairs)) {
                const float qv = __bfloat162float(h_q[q_base + static_cast<size_t>(d)]);
                v_vec[v_base + static_cast<size_t>(d)] = __float2bfloat16_rn(6.0F * qv);
            } else {
                v_vec[v_base + static_cast<size_t>(d)] =
                    __float2bfloat16_rn(((d & 1) == 0) ? 10.0F : -10.0F);
            }
        }
    };

    std::vector<__nv_bfloat16> base_pre;
    std::vector<__nv_bfloat16> base_dec;
    ASSERT_NO_FATAL_FAILURE(run_with_v(h_v, base_pre, base_dec));

    // Causal invariant: Mutating all future V tokens (pos > kTargetPos) leaves pos <= kTargetPos
    // bit-for-bit identical in both prefill and decode.
    {
        auto v_fut = h_v;
        for (int pos = kTargetPos + 1; pos < kSeq; ++pos) {
            poison_v_token(v_fut, pos);
        }
        std::vector<__nv_bfloat16> fut_pre;
        std::vector<__nv_bfloat16> fut_dec;
        ASSERT_NO_FATAL_FAILURE(run_with_v(v_fut, fut_pre, fut_dec));

        const size_t prefix_bytes =
            static_cast<size_t>(kTargetPos + 1) * kQRowElems * sizeof(__nv_bfloat16);
        EXPECT_EQ(std::memcmp(base_pre.data(), fut_pre.data(), prefix_bytes), 0)
            << "Causal leak detected in Split-D prefill for pos <= " << kTargetPos;
        EXPECT_EQ(std::memcmp(base_dec.data(), fut_dec.data(), kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Causal leak detected in Split-D decode at pos == " << kTargetPos;
    }

    // Positive control: Mutating a past V token (pos == 19 <= kTargetPos) MUST change
    // output at pos == kTargetPos in both prefill and decode.
    {
        auto v_past = h_v;
        poison_v_token(v_past, kPastMutPos);

        std::vector<__nv_bfloat16> past_pre;
        std::vector<__nv_bfloat16> past_dec;
        ASSERT_NO_FATAL_FAILURE(run_with_v(v_past, past_pre, past_dec));

        const size_t target_off = static_cast<size_t>(kTargetPos) * kQRowElems;
        EXPECT_NE(std::memcmp(base_pre.data() + target_off, past_pre.data() + target_off,
                              kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Positive control failed: mutating past V token " << kPastMutPos
            << " did not change Split-D prefill output at pos == " << kTargetPos;
        EXPECT_NE(std::memcmp(base_dec.data(), past_dec.data(), kQRowElems * sizeof(__nv_bfloat16)),
                  0)
            << "Positive control failed: mutating past V token " << kPastMutPos
            << " did not change Split-D decode output at pos == " << kTargetPos;
    }
}

} // namespace
} // namespace warp::attn
