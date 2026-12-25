#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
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

void expect_bf16_sentinel_untouched(const DevBuf<__nv_bfloat16>& buf, cudaStream_t stream) {
    const auto vals = buf.download(stream);
    for (const __nv_bfloat16 v : vals) {
        uint16_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        ASSERT_EQ(bits, kBf16SentinelBits);
    }
}

void expect_f32_sentinel_untouched(const DevBuf<float>& buf, cudaStream_t stream) {
    const auto vals = buf.download(stream);
    for (const float v : vals) {
        uint32_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        ASSERT_EQ(bits, kF32SentinelBits);
    }
}

// MUST run first in this test binary before any eager GDN launch calls prepare_gdn_prefill_kernels.
TEST(GdnNegativeGpu, UnpreparedCudaGraphCaptureRedControl) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);

    constexpr int kT = 16;
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, 1, true);
    DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kT) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kT) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kT) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_cw(static_cast<size_t>(geom.conv_dim) * 4U);
    DevBuf<float> d_al(cfg.n_v_heads);
    DevBuf<float> d_dt(cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_nw(cfg.head_v_dim);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kT) * geom.value_dim);
    DevBuf<float> d_state(geom.state_elems_per_layer);
    DevBuf<float> d_conv(geom.conv_history_elems_per_layer);
    DevBuf<uint32_t> d_commit((kGdnMaxSpecWindow * geom.commit_row_bytes_per_layer) / 4U);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
    const DevBuf<float*> d_sp(std::vector<float*>{d_state.ptr});
    const DevBuf<float*> d_cp(std::vector<float*>{d_conv.ptr});
    const DevBuf<const float*> d_csp(std::vector<const float*>{d_state.ptr});
    const DevBuf<const float*> d_ccp(std::vector<const float*>{d_conv.ptr});
    const DevBuf<void*> d_crp(std::vector<void*>{d_commit.ptr});
    const DevBuf<const void*> d_ccrp(std::vector<const void*>{d_commit.ptr});
    const DevBuf<int32_t> d_acc(std::vector<int32_t>{1});

    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_cw.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.total_tokens = kT;
    cp.num_seqs = 1;
    cp.cfg = cfg;

    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_mixed.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_al.ptr;
    rp.dt_bias = d_dt.ptr;
    rp.norm_w = d_nw.ptr;
    rp.out = d_out.ptr;
    rp.total_tokens = kT;
    rp.num_seqs = 1;
    rp.transient_mode = true;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;

    GdnStepDecodeParams sp{};
    sp.qkv_in = d_qkv.ptr;
    sp.z = d_z.ptr;
    sp.a = d_a.ptr;
    sp.b = d_b.ptr;
    sp.conv_w = d_cw.ptr;
    sp.a_log = d_al.ptr;
    sp.dt_bias = d_dt.ptr;
    sp.norm_w = d_nw.ptr;
    sp.out = d_out.ptr;
    sp.d_state_ptrs = d_sp.ptr;
    sp.d_conv_ptrs = d_cp.ptr;
    sp.batch_size = 1;
    sp.cfg = cfg;

    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_qkv.ptr;
    vp.z = d_z.ptr;
    vp.a = d_a.ptr;
    vp.b = d_b.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = d_out.ptr;
    vp.d_state_ptrs = d_csp.ptr;
    vp.d_conv_ptrs = d_ccp.ptr;
    vp.d_commit_row_ptrs = d_crp.ptr;
    vp.batch_size = 1;
    vp.num_steps = 4;
    vp.cfg = cfg;

    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = d_sp.ptr;
    crp.d_conv_ptrs = d_cp.ptr;
    crp.d_commit_row_ptrs = d_ccrp.ptr;
    crp.d_accept_counts = d_acc.ptr;
    crp.batch_size = 1;
    crp.max_spec_steps = 4;
    crp.cfg = cfg;

    // Red control: before gdn_prepare(), EVERY launch inside CUDA Graph capture MUST fail with
    // WARP_ERR_INVALID_ARG and record 0 graph nodes.
    cudaGraph_t bad_graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_EQ(gdn_conv4_prefill(cp, stream.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gdn_step_decode(sp, stream.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gdn_verify_window(vp, stream.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gdn_commit_replay(crp, stream.handle), WARP_ERR_INVALID_ARG);
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &bad_graph), cudaSuccess);
    ASSERT_NE(bad_graph, nullptr);
    size_t bad_nodes = 999U;
    ASSERT_EQ(cudaGraphGetNodes(bad_graph, nullptr, &bad_nodes), cudaSuccess);
    EXPECT_EQ(bad_nodes, 0U);
    ASSERT_EQ(cudaGraphDestroy(bad_graph), cudaSuccess);

    // Positive control: invalid cfg rejected by gdn_prepare, valid cfg prepares and enables capture.
    GdnConfig bad_cfg = cfg;
    bad_cfg.head_k_dim = 64;
    EXPECT_EQ(gdn_prepare(bad_cfg), WARP_ERR_INVALID_ARG);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    cudaGraph_t ok_graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);
    EXPECT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &ok_graph), cudaSuccess);
    size_t ok_nodes = 0U;
    ASSERT_EQ(cudaGraphGetNodes(ok_graph, nullptr, &ok_nodes), cudaSuccess);
    EXPECT_GE(ok_nodes, 2U);
    ASSERT_EQ(cudaGraphDestroy(ok_graph), cudaSuccess);
}

TEST(GdnNegativeGpu, NegativeLauncherMatrixZeroKernelLaunch) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    constexpr int kT = 16;
    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, 1, false);
    DevBuf<__nv_bfloat16> d_qkv(static_cast<size_t>(kT) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_mixed(static_cast<size_t>(kT) * geom.conv_dim);
    DevBuf<__nv_bfloat16> d_z(static_cast<size_t>(kT) * geom.value_dim);
    DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(kT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(kT) * cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_cw(static_cast<size_t>(geom.conv_dim) * 4U);
    DevBuf<float> d_al(cfg.n_v_heads);
    DevBuf<float> d_dt(cfg.n_v_heads);
    DevBuf<__nv_bfloat16> d_nw(cfg.head_v_dim);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kT) * geom.value_dim);
    DevBuf<float> d_state(geom.state_elems_per_layer);
    DevBuf<float> d_conv(geom.conv_history_elems_per_layer);
    DevBuf<uint32_t> d_commit((kGdnMaxSpecWindow * geom.commit_row_bytes_per_layer) / 4U);
    DevBuf<uint32_t> d_scratch((sc_bytes + 3U) / 4U);
    const DevBuf<int32_t> d_i32(std::vector<int32_t>{0, kT});
    const DevBuf<float*> d_sp(std::vector<float*>{d_state.ptr});
    const DevBuf<float*> d_cp(std::vector<float*>{d_conv.ptr});
    const DevBuf<const float*> d_csp(std::vector<const float*>{d_state.ptr});
    const DevBuf<const float*> d_ccp(std::vector<const float*>{d_conv.ptr});
    const DevBuf<void*> d_crp(std::vector<void*>{d_commit.ptr});
    const DevBuf<const void*> d_ccrp(std::vector<const void*>{d_commit.ptr});
    const DevBuf<int32_t> d_acc(std::vector<int32_t>{1});

    fill_bf16_sentinel(d_mixed.ptr, d_mixed.count, stream.handle);
    fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
    fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
    fill_f32_sentinel(d_conv.ptr, d_conv.count, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    // Invalid config variants.
    const std::array<GdnConfig, 6> bad_cfgs = {
        GdnConfig{.n_k_heads = 16, .n_v_heads = 30},
        GdnConfig{.head_k_dim = 64},
        GdnConfig{.conv_kernel = 3},
        GdnConfig{.eps = 0.0F},
        GdnConfig{.eps = std::numeric_limits<float>::quiet_NaN()},
        GdnConfig{.gate = static_cast<GdnGate>(99)},
    };
    for (const auto& bc : bad_cfgs) {
        EXPECT_EQ(gdn_prepare(bc), WARP_ERR_INVALID_ARG);
    }

    // Invalid conv4_prefill cases.
    GdnConv4PrefillParams cp{};
    cp.qkv_in = d_qkv.ptr;
    cp.conv_w = d_cw.ptr;
    cp.mixed_qkv_out = d_mixed.ptr;
    cp.total_tokens = kT;
    cp.num_seqs = 1;
    cp.cfg = cfg;
    {
        auto c = cp;
        c.total_tokens = 0;
        EXPECT_EQ(gdn_conv4_prefill(c, stream.handle), WARP_ERR_INVALID_ARG);
        c = cp;
        c.num_seqs = 2;
        c.d_cu_seqlens = nullptr;
        EXPECT_EQ(gdn_conv4_prefill(c, stream.handle), WARP_ERR_INVALID_ARG);
        c = cp;
        c.d_prev_idx = d_i32.ptr;
        c.initial_conv_state = d_conv.ptr;
        EXPECT_EQ(gdn_conv4_prefill(c, stream.handle), WARP_ERR_INVALID_ARG);
        c = cp;
        c.conv_w =
            reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uintptr_t>(d_cw.ptr) + 2U);
        EXPECT_EQ(gdn_conv4_prefill(c, stream.handle), WARP_ERR_INVALID_ARG);
        c = cp;
        c.qkv_in = nullptr;
        EXPECT_EQ(gdn_conv4_prefill(c, stream.handle), WARP_ERR_INVALID_ARG);
    }

    // Invalid recurrence_chunked cases.
    GdnRecurrenceChunkedParams rp{};
    rp.mixed_qkv = d_qkv.ptr;
    rp.z = d_z.ptr;
    rp.a = d_a.ptr;
    rp.b = d_b.ptr;
    rp.a_log = d_al.ptr;
    rp.dt_bias = d_dt.ptr;
    rp.norm_w = d_nw.ptr;
    rp.out = d_out.ptr;
    rp.final_state = d_state.ptr;
    rp.total_tokens = kT;
    rp.num_seqs = 1;
    rp.scratch = d_scratch.ptr;
    rp.scratch_bytes = sc_bytes;
    rp.cfg = cfg;
    {
        auto r = rp;
        r.scratch_bytes = sc_bytes - 1U;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.scratch = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_scratch.ptr) + 16U);
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.mixed_qkv =
            reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uintptr_t>(d_qkv.ptr) + 4U);
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.num_seqs = 2;
        r.d_cu_seqlens = nullptr;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.d_initial_state_idx = d_i32.ptr;
        r.initial_state = nullptr;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.conv_w = nullptr;
        r.d_prev_idx = d_i32.ptr;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.conv_w = d_cw.ptr;
        r.d_prev_idx = d_i32.ptr;
        r.initial_conv_state = d_conv.ptr;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
        r = rp;
        r.cfg.head_k_dim = 64;
        EXPECT_EQ(gdn_recurrence_chunked(r, stream.handle), WARP_ERR_INVALID_ARG);
    }

    // Invalid step_decode, verify_window, commit_replay cases.
    GdnStepDecodeParams sp{};
    sp.qkv_in = d_qkv.ptr;
    sp.z = d_z.ptr;
    sp.a = d_a.ptr;
    sp.b = d_b.ptr;
    sp.conv_w = d_cw.ptr;
    sp.a_log = d_al.ptr;
    sp.dt_bias = d_dt.ptr;
    sp.norm_w = d_nw.ptr;
    sp.out = d_out.ptr;
    sp.d_state_ptrs = d_sp.ptr;
    sp.d_conv_ptrs = d_cp.ptr;
    sp.batch_size = 0;
    sp.cfg = cfg;
    EXPECT_EQ(gdn_step_decode(sp, stream.handle), WARP_ERR_INVALID_ARG);
    sp.batch_size = 1;
    sp.d_state_ptrs = nullptr;
    EXPECT_EQ(gdn_step_decode(sp, stream.handle), WARP_ERR_INVALID_ARG);

    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_qkv.ptr;
    vp.z = d_z.ptr;
    vp.a = d_a.ptr;
    vp.b = d_b.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = d_out.ptr;
    vp.d_state_ptrs = d_csp.ptr;
    vp.d_conv_ptrs = d_ccp.ptr;
    vp.d_commit_row_ptrs = d_crp.ptr;
    vp.batch_size = 1;
    vp.cfg = cfg;
    vp.num_steps = 0;
    EXPECT_EQ(gdn_verify_window(vp, stream.handle), WARP_ERR_INVALID_ARG);
    vp.num_steps = kGdnMaxSpecWindow + 1;
    EXPECT_EQ(gdn_verify_window(vp, stream.handle), WARP_ERR_INVALID_ARG);
    vp.num_steps = 4;
    vp.d_commit_row_ptrs = nullptr;
    EXPECT_EQ(gdn_verify_window(vp, stream.handle), WARP_ERR_INVALID_ARG);

    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = d_sp.ptr;
    crp.d_conv_ptrs = d_cp.ptr;
    crp.d_commit_row_ptrs = d_ccrp.ptr;
    crp.d_accept_counts = d_acc.ptr;
    crp.batch_size = 1;
    crp.cfg = cfg;
    crp.max_spec_steps = 0;
    EXPECT_EQ(gdn_commit_replay(crp, stream.handle), WARP_ERR_INVALID_ARG);
    crp.max_spec_steps = kGdnMaxSpecWindow + 1;
    EXPECT_EQ(gdn_commit_replay(crp, stream.handle), WARP_ERR_INVALID_ARG);
    crp.max_spec_steps = 4;
    crp.d_accept_counts = nullptr;
    EXPECT_EQ(gdn_commit_replay(crp, stream.handle), WARP_ERR_INVALID_ARG);

    // Invalid snapshot params (null pool, default-constructed invalid pool, missing events).
    GdnStatePool empty_pool;
    ScopedEvent ev1;
    ScopedEvent ev2;
    ASSERT_NO_FATAL_FAILURE(ev1.init());
    ASSERT_NO_FATAL_FAILURE(ev2.init());
    std::array<std::byte, 256> dummy_host{};
    GdnSnapshotEvacuateParams evp{};
    evp.pool = nullptr;
    evp.slot_id = 0;
    evp.dst_pinned_host = dummy_host.data();
    evp.dst_capacity_bytes = dummy_host.size();
    evp.deferral_ready_event = ev1.handle;
    evp.d2h_done_event = ev2.handle;
    EXPECT_EQ(gdn_snapshot_evacuate_d2h_async(evp), WARP_ERR_INVALID_ARG);
    evp.pool = &empty_pool;
    EXPECT_EQ(gdn_snapshot_evacuate_d2h_async(evp), WARP_ERR_INVALID_ARG);

    GdnSnapshotRestoreParams rsp{};
    rsp.pool = &empty_pool;
    rsp.dst_slot_id = 0;
    rsp.src_pinned_host = dummy_host.data();
    rsp.src_bytes = dummy_host.size();
    rsp.h2d_done_event = ev1.handle;
    EXPECT_EQ(gdn_snapshot_restore_h2d_async(rsp), WARP_ERR_INVALID_ARG);

    // Every sentinel buffer MUST remain 100% untouched (zero kernel launch occurred!).
    expect_bf16_sentinel_untouched(d_mixed, stream.handle);
    expect_bf16_sentinel_untouched(d_out, stream.handle);
    expect_f32_sentinel_untouched(d_state, stream.handle);
    expect_f32_sentinel_untouched(d_conv, stream.handle);
}

TEST(GdnNegativeGpu, VirtualArenaTrailingZeroPageGuardIntact) {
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
    pcfg.max_slots = 2;
    pcfg.initial_active_slots = 2;
    pcfg.max_spec_steps = 8;

    auto pool_out = GdnStatePool::create(*reservoir, quiescer, pcfg);
    ASSERT_TRUE(pool_out.ok()) << pool_out.error;
    GdnStatePool pool = std::move(*pool_out.value);

    // Exercise the highest slot & highest commit row directly adjacent to the trailing guard page.
    auto va_s = pool.slot_state_va(1, 1);
    auto va_c = pool.slot_conv_va(1, 1);
    auto va_cr = pool.commit_row_va(1, 0, 1);
    ASSERT_TRUE(va_s.ok() && va_c.ok() && va_cr.ok());

    auto* const p_state = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_s.value));
    auto* const p_conv = reinterpret_cast<float*>(static_cast<uintptr_t>(*va_c.value));
    auto* const p_commit = reinterpret_cast<void*>(static_cast<uintptr_t>(*va_cr.value));
    ASSERT_EQ(cudaMemsetAsync(p_state, 0, geom.state_bytes_per_layer, stream.handle), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(p_conv, 0, geom.conv_history_bytes_per_layer, stream.handle),
              cudaSuccess);

    const DevBuf<__nv_bfloat16> d_qkv(
        std::vector<__nv_bfloat16>(8U * geom.conv_dim, __float2bfloat16_rn(0.25F)));
    const DevBuf<__nv_bfloat16> d_z(
        std::vector<__nv_bfloat16>(8U * geom.value_dim, __float2bfloat16_rn(0.5F)));
    const DevBuf<__nv_bfloat16> d_a(
        std::vector<__nv_bfloat16>(8U * cfg.n_v_heads, __float2bfloat16_rn(-0.5F)));
    const DevBuf<__nv_bfloat16> d_b(
        std::vector<__nv_bfloat16>(8U * cfg.n_v_heads, __float2bfloat16_rn(0.5F)));
    const DevBuf<__nv_bfloat16> d_cw(std::vector<__nv_bfloat16>(
        static_cast<size_t>(geom.conv_dim) * 4U, __float2bfloat16_rn(0.25F)));
    const DevBuf<float> d_al(std::vector<float>(cfg.n_v_heads, -1.0F));
    const DevBuf<float> d_dt(std::vector<float>(cfg.n_v_heads, 0.0F));
    const DevBuf<__nv_bfloat16> d_nw(
        std::vector<__nv_bfloat16>(cfg.head_v_dim, __float2bfloat16_rn(1.0F)));
    DevBuf<__nv_bfloat16> d_out(8U * geom.value_dim);
    const DevBuf<float*> d_sp(std::vector<float*>{p_state});
    const DevBuf<float*> d_cp(std::vector<float*>{p_conv});
    const DevBuf<const float*> d_csp(std::vector<const float*>{p_state});
    const DevBuf<const float*> d_ccp(std::vector<const float*>{p_conv});
    const DevBuf<void*> d_crp(std::vector<void*>{p_commit});
    const DevBuf<const void*> d_ccrp(std::vector<const void*>{p_commit});
    const DevBuf<int32_t> d_acc(std::vector<int32_t>{8});

    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_qkv.ptr;
    vp.z = d_z.ptr;
    vp.a = d_a.ptr;
    vp.b = d_b.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = d_out.ptr;
    vp.d_state_ptrs = d_csp.ptr;
    vp.d_conv_ptrs = d_ccp.ptr;
    vp.d_commit_row_ptrs = d_crp.ptr;
    vp.batch_size = 1;
    vp.num_steps = 8;
    vp.cfg = cfg;
    ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);

    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = d_sp.ptr;
    crp.d_conv_ptrs = d_cp.ptr;
    crp.d_commit_row_ptrs = d_ccrp.ptr;
    crp.d_accept_counts = d_acc.ptr;
    crp.batch_size = 1;
    crp.max_spec_steps = 8;
    crp.cfg = cfg;
    ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);

    GdnStepDecodeParams sp{};
    sp.qkv_in = d_qkv.ptr;
    sp.z = d_z.ptr;
    sp.a = d_a.ptr;
    sp.b = d_b.ptr;
    sp.conv_w = d_cw.ptr;
    sp.a_log = d_al.ptr;
    sp.dt_bias = d_dt.ptr;
    sp.norm_w = d_nw.ptr;
    sp.out = d_out.ptr;
    sp.d_state_ptrs = d_sp.ptr;
    sp.d_conv_ptrs = d_cp.ptr;
    sp.batch_size = 1;
    sp.cfg = cfg;
    ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    // Read the entire 2 MiB trailing PROT_READ Zero-Page guard and assert strictly all zeros.
    std::vector<uint64_t> guard_words(kVmmPageBytes / sizeof(uint64_t), 0xDEADBEEFULL);
    ASSERT_EQ(
        cudaMemcpy(guard_words.data(),
                   reinterpret_cast<const void*>(static_cast<uintptr_t>(pool.guard_page_va())),
                   kVmmPageBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (uint64_t w : guard_words) {
        ASSERT_EQ(w, 0ULL);
    }

    pool.reset();
    ASSERT_EQ(quiescer.unregister_stream(reinterpret_cast<VmmStreamHandle>(stream.handle)),
              WARP_OK);
}

TEST(GdnNegativeGpu, ExtremeNegativeDecayAndUnitBetaZeroNanInf) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    GdnConfig cfg{};
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    ASSERT_EQ(gdn_prepare(cfg), WARP_OK);

    // Choose a_log = +2.5 (exp(2.5) = 12.18) and a + dt_bias = +4.5..10.0 -> g_t in [-55, -122]
    // and b = +24.0 -> beta_t == 1.0 in FP32. Unmasked upper-triangular exp(G_i - G_j) would
    // overflow to +inf and produce 0 * +inf = NaN!
    constexpr int kT = 69;
    const std::vector<int32_t> cu{0, 19, 56, 69};
    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(kT) * geom.conv_dim);
    std::vector<__nv_bfloat16> h_z(static_cast<size_t>(kT) * geom.value_dim);
    std::vector<__nv_bfloat16> h_a(static_cast<size_t>(kT) * cfg.n_v_heads);
    std::vector<__nv_bfloat16> h_b(static_cast<size_t>(kT) * cfg.n_v_heads,
                                   __float2bfloat16_rn(24.0F));
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(geom.conv_dim) * 4U);
    std::vector<float> h_al(cfg.n_v_heads, 2.5F);
    std::vector<float> h_dt(cfg.n_v_heads, 3.0F);
    std::vector<__nv_bfloat16> h_nw(cfg.head_v_dim, __float2bfloat16_rn(1.1F));

    for (size_t i = 0U; i < h_qkv.size(); ++i) {
        h_qkv[i] = __float2bfloat16_rn(0.03F * static_cast<float>((i * 29U) % 101U) - 1.5F);
    }
    for (size_t i = 0U; i < h_z.size(); ++i) {
        h_z[i] = __float2bfloat16_rn(0.04F * static_cast<float>((i * 19U) % 83U) - 1.6F);
    }
    for (size_t i = 0U; i < h_a.size(); ++i) {
        h_a[i] = __float2bfloat16_rn(((i & 1U) == 0U) ? 1.5F : 7.0F);
    }
    for (size_t i = 0U; i < h_cw.size(); ++i) {
        h_cw[i] = __float2bfloat16_rn((i % 4U == 3U) ? 0.8F : -0.15F);
    }

    const DevBuf<__nv_bfloat16> d_qkv(h_qkv);
    const DevBuf<__nv_bfloat16> d_z(h_z);
    const DevBuf<__nv_bfloat16> d_a(h_a);
    const DevBuf<__nv_bfloat16> d_b(h_b);
    const DevBuf<__nv_bfloat16> d_cw(h_cw);
    const DevBuf<float> d_al(h_al);
    const DevBuf<float> d_dt(h_dt);
    const DevBuf<__nv_bfloat16> d_nw(h_nw);
    const DevBuf<int32_t> d_cu(cu);

    const size_t sc_bytes = gdn_prefill_scratch_bytes(cfg, kT, 3, false);
    DevBuf<uint32_t> d_sc((sc_bytes + 3U) / 4U);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kT) * geom.value_dim);
    DevBuf<float> d_state(3U * geom.state_elems_per_layer);
    DevBuf<float> d_fconv(3U * geom.conv_history_elems_per_layer);

    for (const GdnGate gate : {GdnGate::Silu, GdnGate::Sigmoid}) {
        GdnConfig gcfg = cfg;
        gcfg.gate = gate;
        fill_bf16_sentinel(d_out.ptr, d_out.count, stream.handle);
        fill_f32_sentinel(d_state.ptr, d_state.count, stream.handle);
        fill_f32_sentinel(d_fconv.ptr, d_fconv.count, stream.handle);

        GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv.ptr;
        rp.z = d_z.ptr;
        rp.a = d_a.ptr;
        rp.b = d_b.ptr;
        rp.a_log = d_al.ptr;
        rp.dt_bias = d_dt.ptr;
        rp.norm_w = d_nw.ptr;
        rp.out = d_out.ptr;
        rp.final_state = d_state.ptr;
        rp.d_cu_seqlens = d_cu.ptr;
        rp.conv_w = d_cw.ptr;
        rp.final_conv_state = d_fconv.ptr;
        rp.total_tokens = kT;
        rp.num_seqs = 3;
        rp.scratch = d_sc.ptr;
        rp.scratch_bytes = sc_bytes;
        rp.cfg = gcfg;
        ASSERT_EQ(gdn_recurrence_chunked(rp, stream.handle), WARP_OK);

        for (const __nv_bfloat16 v : d_out.download(stream.handle)) {
            ASSERT_TRUE(std::isfinite(__bfloat162float(v)));
        }
        for (const float v : d_state.download(stream.handle)) {
            ASSERT_TRUE(std::isfinite(v));
        }
        for (const float v : d_fconv.download(stream.handle)) {
            ASSERT_TRUE(std::isfinite(v));
        }
    }

    // Also verify decode, verify_window (NT=8), and commit_replay under g_t <= -50 & beta_t = 1.0.
    DevBuf<float> d_s_seq(std::vector<float>(geom.state_elems_per_layer, 0.1F));
    DevBuf<float> d_c_seq(std::vector<float>(geom.conv_history_elems_per_layer, 0.2F));
    DevBuf<float> d_s_ver(std::vector<float>(geom.state_elems_per_layer, 0.1F));
    DevBuf<float> d_c_ver(std::vector<float>(geom.conv_history_elems_per_layer, 0.2F));
    DevBuf<uint32_t> d_cr((8U * geom.commit_row_bytes_per_layer) / 4U);
    DevBuf<__nv_bfloat16> d_o_seq(8U * geom.value_dim);
    DevBuf<__nv_bfloat16> d_o_ver(8U * geom.value_dim);

    const DevBuf<float*> d_sp_seq(std::vector<float*>{d_s_seq.ptr});
    const DevBuf<float*> d_cp_seq(std::vector<float*>{d_c_seq.ptr});
    const DevBuf<float*> d_sp_ver(std::vector<float*>{d_s_ver.ptr});
    const DevBuf<float*> d_cp_ver(std::vector<float*>{d_c_ver.ptr});
    const DevBuf<const float*> d_csp_ver(std::vector<const float*>{d_s_ver.ptr});
    const DevBuf<const float*> d_ccp_ver(std::vector<const float*>{d_c_ver.ptr});
    const DevBuf<void*> d_crp(std::vector<void*>{d_cr.ptr});
    const DevBuf<const void*> d_ccrp(std::vector<const void*>{d_cr.ptr});
    const DevBuf<int32_t> d_acc(std::vector<int32_t>{8});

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
        sp.out = d_o_seq.ptr + (static_cast<size_t>(t) * geom.value_dim);
        sp.d_state_ptrs = d_sp_seq.ptr;
        sp.d_conv_ptrs = d_cp_seq.ptr;
        sp.batch_size = 1;
        sp.cfg = cfg;
        ASSERT_EQ(gdn_step_decode(sp, stream.handle), WARP_OK);
    }

    GdnVerifyWindowParams vp{};
    vp.qkv_in = d_qkv.ptr;
    vp.z = d_z.ptr;
    vp.a = d_a.ptr;
    vp.b = d_b.ptr;
    vp.conv_w = d_cw.ptr;
    vp.a_log = d_al.ptr;
    vp.dt_bias = d_dt.ptr;
    vp.norm_w = d_nw.ptr;
    vp.out = d_o_ver.ptr;
    vp.d_state_ptrs = d_csp_ver.ptr;
    vp.d_conv_ptrs = d_ccp_ver.ptr;
    vp.d_commit_row_ptrs = d_crp.ptr;
    vp.batch_size = 1;
    vp.num_steps = 8;
    vp.cfg = cfg;
    ASSERT_EQ(gdn_verify_window(vp, stream.handle), WARP_OK);

    GdnCommitReplayParams crp{};
    crp.d_state_ptrs = d_sp_ver.ptr;
    crp.d_conv_ptrs = d_cp_ver.ptr;
    crp.d_commit_row_ptrs = d_ccrp.ptr;
    crp.d_accept_counts = d_acc.ptr;
    crp.batch_size = 1;
    crp.max_spec_steps = 8;
    crp.cfg = cfg;
    ASSERT_EQ(gdn_commit_replay(crp, stream.handle), WARP_OK);

    const auto o_seq = d_o_seq.download(stream.handle);
    const auto o_ver = d_o_ver.download(stream.handle);
    const auto s_seq = d_s_seq.download(stream.handle);
    const auto s_ver = d_s_ver.download(stream.handle);
    const auto c_seq = d_c_seq.download(stream.handle);
    const auto c_ver = d_c_ver.download(stream.handle);

    for (const __nv_bfloat16 v : o_ver) {
        ASSERT_TRUE(std::isfinite(__bfloat162float(v)));
    }
    for (const float v : s_ver) {
        ASSERT_TRUE(std::isfinite(v));
    }
    for (const float v : c_ver) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_EQ(std::memcmp(o_seq.data(), o_ver.data(), o_seq.size() * sizeof(__nv_bfloat16)), 0);
    EXPECT_EQ(std::memcmp(s_seq.data(), s_ver.data(), geom.state_bytes_per_layer), 0);
    EXPECT_EQ(std::memcmp(c_seq.data(), c_ver.data(), geom.conv_history_bytes_per_layer), 0);
}

} // namespace
} // namespace warp::gdn
