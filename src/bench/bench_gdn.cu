#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::compute_bw_mbu_pct;
using bench_detail::cuda_check;
using bench_detail::fill_bf16_device;
using bench_detail::fill_f32_device;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::L1TimingEnv;
using bench_detail::make_l1_bench_case;
using bench_detail::measure_timed_case;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;

constexpr uint64_t kGdnBenchMaxReservoirPages = 128ULL;
constexpr uint64_t kGdnBenchScratchSlabBytes = 224ULL * kMiB;
constexpr uint64_t kGdnBenchEncoderRegionBytes = 2ULL * kMiB;

constexpr int kGdnT512 = 512;
constexpr int kGdnT4K = 4096;
constexpr int kGdnT32K = 32768;
constexpr int kGdnIsoCtx = 2048;
constexpr int kGdnIsoNumQ = 32;
constexpr int kGdnIsoQLen = 32;
constexpr int kGdnIsoTotal = kGdnIsoCtx + (kGdnIsoNumQ * kGdnIsoQLen);
constexpr int kGdnSpecSteps = gdn::kGdnMaxSpecWindow;
constexpr int kGdnSnapshotLayers = 30;
constexpr size_t kExpectedGdnCases = 13U;

template <typename T> [[nodiscard]] T* vmm_ptr(VmmDevicePtr va) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] VmmStreamHandle to_vmm_stream(cudaStream_t stream) noexcept {
    return reinterpret_cast<VmmStreamHandle>(stream);
}

std::string format_vmm_error(warp_status_t status, const std::string& detail) {
    return detail.empty() ? std::string(warp_status_name(status)) : detail;
}

template <typename T> T unwrap_vmm(VmmOutcome<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw std::runtime_error(std::string(context) +
                                 " failed: " + format_vmm_error(outcome.status, outcome.error));
    }
    return std::move(*outcome.value);
}

class ScopedStreamRegistration {
  public:
    ScopedStreamRegistration(StreamQuiescer& quiescer, cudaStream_t stream)
        : quiescer_(quiescer), stream_(to_vmm_stream(stream)) {
        warp_check(quiescer_.register_stream(stream_), "StreamQuiescer::register_stream");
    }

    ~ScopedStreamRegistration() noexcept { (void)quiescer_.unregister_stream(stream_); }

    ScopedStreamRegistration(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration& operator=(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration(ScopedStreamRegistration&&) = delete;
    ScopedStreamRegistration& operator=(ScopedStreamRegistration&&) = delete;

  private:
    StreamQuiescer& quiescer_;
    VmmStreamHandle stream_ = nullptr;
};

class ScopedScratchMark {
  public:
    explicit ScopedScratchMark(ScratchArena& scratch) : scratch_(scratch), mark_(scratch.mark()) {}

    ~ScopedScratchMark() noexcept { (void)scratch_.reset(mark_); }

    ScopedScratchMark(const ScopedScratchMark&) = delete;
    ScopedScratchMark& operator=(const ScopedScratchMark&) = delete;
    ScopedScratchMark(ScopedScratchMark&&) = delete;
    ScopedScratchMark& operator=(ScopedScratchMark&&) = delete;

  private:
    ScratchArena& scratch_;
    ScratchMark mark_;
};

[[nodiscard]] std::optional<double> compute_mfu_pct(double flops, double p50_ms,
                                                    const ProberRoofline& roofline) noexcept {
    if (!std::isfinite(p50_ms) || p50_ms <= 0.0 || roofline.bf16_tflops <= 0.0) {
        return std::nullopt;
    }
    const double achieved_tflops = flops / (p50_ms * 1e9);
    return (achieved_tflops / roofline.bf16_tflops) * 100.0;
}

// Algorithmic chunked GDN recurrence FLOPs (CK=16 WY representation):
//   - Inter-chunk state GEMMs (w @ S, q @ S, k^T @ u_corr): 6 * NV * K * V per token
//   - Intra-chunk Gram + WY + causal attention: (4 * NK * CK * K + 2 * NV * CK * (2 * V + K)) / tok
[[nodiscard]] double gdn_prefill_flops(const gdn::GdnConfig& cfg, int total_tokens) noexcept {
    const auto nk = static_cast<double>(cfg.n_k_heads);
    const auto nv = static_cast<double>(cfg.n_v_heads);
    const auto k = static_cast<double>(cfg.head_k_dim);
    const auto v = static_cast<double>(cfg.head_v_dim);
    const auto ck = static_cast<double>(gdn::kGdnChunkSize);
    const double inter = 6.0 * nv * k * v;
    const double intra = (4.0 * nk * ck * k) + (2.0 * nv * ck * ((2.0 * v) + k));
    return static_cast<double>(total_tokens) * (inter + intra);
}

[[nodiscard]] uint64_t gdn_verify_active_bytes(const gdn::GdnConfig& cfg,
                                               const gdn::GdnLayerGeometry& geom, int batch_size,
                                               int num_steps) noexcept {
    const auto steps = static_cast<uint64_t>(num_steps);
    const auto bf16_io_per_step =
        (static_cast<uint64_t>(geom.conv_dim) + (2ULL * static_cast<uint64_t>(geom.value_dim)) +
         (2ULL * static_cast<uint64_t>(cfg.n_v_heads))) *
        sizeof(__nv_bfloat16);
    const uint64_t per_slot = geom.state_bytes_per_layer + geom.conv_history_bytes_per_layer +
                              (steps * (geom.commit_row_bytes_per_layer + bf16_io_per_step));
    const uint64_t shared =
        (2ULL * static_cast<uint64_t>(cfg.n_v_heads) * sizeof(float)) +
        (((static_cast<uint64_t>(geom.conv_dim) * static_cast<uint64_t>(cfg.conv_kernel)) +
          static_cast<uint64_t>(cfg.head_v_dim)) *
         sizeof(__nv_bfloat16));
    return (static_cast<uint64_t>(batch_size) * per_slot) + shared;
}

[[nodiscard]] uint64_t gdn_commit_active_bytes(const gdn::GdnConfig& cfg,
                                               const gdn::GdnLayerGeometry& geom, int batch_size,
                                               int accept_steps) noexcept {
    const auto k = static_cast<uint64_t>(accept_steps);
    const auto conv_taps = static_cast<uint64_t>(std::min(accept_steps, geom.conv_history_taps));
    const uint64_t state_replay_commit_bytes =
        k *
        (static_cast<uint64_t>(geom.key_dim) + static_cast<uint64_t>(geom.value_dim) +
         (2ULL * static_cast<uint64_t>(cfg.n_v_heads))) *
        sizeof(float);
    const uint64_t conv_commit_bytes =
        conv_taps * static_cast<uint64_t>(geom.conv_dim) * sizeof(float);
    const uint64_t per_slot = (2ULL * geom.state_bytes_per_layer) +
                              geom.conv_history_bytes_per_layer + state_replay_commit_bytes +
                              conv_commit_bytes + sizeof(int32_t);
    return static_cast<uint64_t>(batch_size) * per_slot;
}

[[nodiscard]] std::vector<double> ms_to_us(const std::vector<double>& ms_samples) {
    std::vector<double> us_samples;
    us_samples.reserve(ms_samples.size());
    for (const double ms : ms_samples) {
        us_samples.push_back(ms * 1000.0);
    }
    return us_samples;
}

template <typename T> void upload_vec(const ScopedDeviceMem& dst, const std::vector<T>& src) {
    const size_t bytes = src.size() * sizeof(T);
    if (bytes > dst.bytes) {
        throw std::runtime_error("device buffer too small for upload_vec");
    }
    if (bytes > 0U) {
        cuda_check(cudaMemcpy(dst.ptr, src.data(), bytes, cudaMemcpyHostToDevice),
                   "cudaMemcpy(H2D)");
    }
}

struct GdnLayerWeights {
    ScopedDeviceMem conv_w;
    ScopedDeviceMem a_log;
    ScopedDeviceMem dt_bias;
    ScopedDeviceMem norm_w;

    GdnLayerWeights(const gdn::GdnConfig& cfg, const gdn::GdnLayerGeometry& geom,
                    cudaStream_t stream)
        : conv_w(static_cast<size_t>(geom.conv_dim) * static_cast<size_t>(cfg.conv_kernel) *
                 sizeof(__nv_bfloat16)),
          a_log(static_cast<size_t>(cfg.n_v_heads) * sizeof(float)),
          dt_bias(static_cast<size_t>(cfg.n_v_heads) * sizeof(float)),
          norm_w(static_cast<size_t>(cfg.head_v_dim) * sizeof(__nv_bfloat16)) {
        fill_bf16_device(static_cast<__nv_bfloat16*>(conv_w.ptr),
                         static_cast<size_t>(geom.conv_dim) * static_cast<size_t>(cfg.conv_kernel),
                         -0.25F, 0.5F, 1101U, stream);
        fill_f32_device(static_cast<float*>(a_log.ptr), static_cast<size_t>(cfg.n_v_heads), -2.0F,
                        0.8F, 1102U, stream);
        fill_f32_device(static_cast<float*>(dt_bias.ptr), static_cast<size_t>(cfg.n_v_heads), -0.8F,
                        0.6F, 1103U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(norm_w.ptr),
                         static_cast<size_t>(cfg.head_v_dim), 0.75F, 0.5F, 1104U, stream);
    }
};

struct GdnBenchEnv {
    const L1TimingEnv& timing;
    const ProberRoofline& roofline;
    PhysicalPageReservoir& reservoir;
    StreamQuiescer& quiescer;
    cudaStream_t copy_stream = nullptr;
};

void benchmark_gdn_prefill(const GdnBenchEnv& env, const gdn::GdnConfig& silu_cfg,
                           const gdn::GdnConfig& sigmoid_cfg, const gdn::GdnLayerGeometry& geom,
                           const GdnLayerWeights& weights, std::vector<BenchCase>& cases_out) {
    ScratchArena scratch =
        unwrap_vmm(ScratchArena::create(env.reservoir, env.quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = kGdnBenchScratchSlabBytes,
                                            .encoder_region_bytes = kGdnBenchEncoderRegionBytes,
                                        }),
                   "ScratchArena::create(gdn prefill)");

    const size_t qkv_elems = static_cast<size_t>(kGdnT32K) * static_cast<size_t>(geom.conv_dim);
    const size_t val_elems = static_cast<size_t>(kGdnT32K) * static_cast<size_t>(geom.value_dim);
    const size_t ab_elems = static_cast<size_t>(kGdnT32K) * static_cast<size_t>(silu_cfg.n_v_heads);

    const ScopedDeviceMem d_qkv(qkv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_z(val_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_a(ab_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_b(ab_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(val_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_final_state(4U * geom.state_bytes_per_layer);
    const ScopedDeviceMem d_final_conv(4U * geom.conv_history_bytes_per_layer);

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_qkv.ptr), qkv_elems, -0.5F, 1.0F, 1201U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_z.ptr), val_elems, -0.5F, 1.0F, 1202U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_a.ptr), ab_elems, -0.5F, 1.0F, 1203U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_b.ptr), ab_elems, -1.0F, 2.0F, 1204U,
                     env.timing.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, env.timing.stream),
               "cudaMemsetAsync(gdn prefill out)");

    const std::vector<int32_t> cu_4x1k{0, 1024, 2048, 3072, 4096};
    const ScopedDeviceMem d_cu_4x1k(cu_4x1k.size() * sizeof(int32_t));
    upload_vec(d_cu_4x1k, cu_4x1k);

    // Build mode="isolated" metadata: ctx=2048 + 32 questions x 32 tokens with conv-tail fork.
    std::vector<int32_t> cu_iso_q(static_cast<size_t>(kGdnIsoNumQ) + 1U, kGdnIsoCtx);
    for (int q = 0; q < kGdnIsoNumQ; ++q) {
        cu_iso_q[static_cast<size_t>(q) + 1U] = cu_iso_q[static_cast<size_t>(q)] + kGdnIsoQLen;
    }
    const std::vector<int32_t> iso_init_idx(static_cast<size_t>(kGdnIsoNumQ), 0);
    std::vector<int32_t> iso_prev_idx(3U * static_cast<size_t>(kGdnIsoTotal), -1);
    const auto tok_stride = static_cast<size_t>(kGdnIsoTotal);
    for (int t = 0; t < kGdnIsoCtx; ++t) {
        iso_prev_idx[static_cast<size_t>(t)] = (t >= 1) ? (t - 1) : -1;
        iso_prev_idx[tok_stride + static_cast<size_t>(t)] = (t >= 2) ? (t - 2) : -1;
        iso_prev_idx[(2U * tok_stride) + static_cast<size_t>(t)] = (t >= 3) ? (t - 3) : -1;
    }
    for (int q = 0; q < kGdnIsoNumQ; ++q) {
        const int q_beg = cu_iso_q[static_cast<size_t>(q)];
        for (int j = 0; j < kGdnIsoQLen; ++j) {
            const int t = q_beg + j;
            iso_prev_idx[static_cast<size_t>(t)] = (j >= 1) ? (t - 1) : (kGdnIsoCtx - 1);
            iso_prev_idx[tok_stride + static_cast<size_t>(t)] =
                (j >= 2) ? (t - 2) : (kGdnIsoCtx - 2 + j);
            iso_prev_idx[(2U * tok_stride) + static_cast<size_t>(t)] =
                (j >= 3) ? (t - 3) : (kGdnIsoCtx - 3 + j);
        }
    }
    warp_check(gdn::validate_gdn_isolated_prev_idx(iso_prev_idx, kGdnIsoTotal, 3),
               "validate_gdn_isolated_prev_idx");

    const ScopedDeviceMem d_cu_iso_q(cu_iso_q.size() * sizeof(int32_t));
    const ScopedDeviceMem d_iso_init_idx(iso_init_idx.size() * sizeof(int32_t));
    const ScopedDeviceMem d_iso_prev_idx(iso_prev_idx.size() * sizeof(int32_t));
    upload_vec(d_cu_iso_q, cu_iso_q);
    upload_vec(d_iso_init_idx, iso_init_idx);
    upload_vec(d_iso_prev_idx, iso_prev_idx);
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(gdn prefill init)");

    auto make_base_params = [&](const gdn::GdnConfig& cfg) {
        gdn::GdnRecurrenceChunkedParams p{};
        p.mixed_qkv = static_cast<const __nv_bfloat16*>(d_qkv.ptr);
        p.z = static_cast<const __nv_bfloat16*>(d_z.ptr);
        p.a = static_cast<const __nv_bfloat16*>(d_a.ptr);
        p.b = static_cast<const __nv_bfloat16*>(d_b.ptr);
        p.a_log = static_cast<const float*>(weights.a_log.ptr);
        p.dt_bias = static_cast<const float*>(weights.dt_bias.ptr);
        p.norm_w = static_cast<const __nv_bfloat16*>(weights.norm_w.ptr);
        p.out = static_cast<__nv_bfloat16*>(d_out.ptr);
        p.conv_w = static_cast<const __nv_bfloat16*>(weights.conv_w.ptr);
        p.cfg = cfg;
        return p;
    };

    auto run_single_prefill = [&](const char* id, const gdn::GdnConfig& cfg, int total_tokens,
                                  int num_seqs, const int32_t* d_cu, bool transient_mode) {
        const ScopedScratchMark mark(scratch);
        const size_t req_scratch =
            gdn::gdn_prefill_scratch_bytes(cfg, total_tokens, num_seqs, transient_mode);
        if (req_scratch == 0U || req_scratch > kGdnBenchScratchSlabBytes) {
            throw std::runtime_error("GDN prefill scratch exceeds 224 MiB VA_Scratch slab");
        }
        const ScratchSlice sc_slice = unwrap_vmm(
            scratch.alloc(req_scratch, gdn::kGdnScratchAlignBytes), "ScratchArena::alloc(gdn)");

        gdn::GdnRecurrenceChunkedParams p = make_base_params(cfg);
        p.final_state = transient_mode ? nullptr : static_cast<float*>(d_final_state.ptr);
        p.final_conv_state = transient_mode ? nullptr : static_cast<float*>(d_final_conv.ptr);
        p.d_cu_seqlens = d_cu;
        p.total_tokens = total_tokens;
        p.num_seqs = num_seqs;
        p.transient_mode = transient_mode;
        p.scratch = vmm_ptr<void>(sc_slice.va);
        p.scratch_bytes = static_cast<size_t>(sc_slice.size_bytes);

        CaseTelemetry telemetry;
        const std::vector<double> samples = measure_timed_case(
            env.timing, false,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(gdn::gdn_recurrence_chunked(p, env.timing.stream),
                           "gdn_recurrence_chunked");
            },
            telemetry);
        const BenchStats stats = compute_stats(samples);
        const double flops = gdn_prefill_flops(cfg, total_tokens);
        cases_out.push_back(make_l1_bench_case("gdn", id, "gdn_prefill_latency", "ms",
                                               "lower_is_better", stats, telemetry, std::nullopt,
                                               compute_mfu_pct(flops, stats.p50, env.roofline)));
    };

    run_single_prefill("gdn_silu_prefill_512", silu_cfg, kGdnT512, 1, nullptr, false);
    run_single_prefill("gdn_silu_prefill_4k", silu_cfg, kGdnT4K, 4,
                       static_cast<const int32_t*>(d_cu_4x1k.ptr), false);
    run_single_prefill("gdn_silu_prefill_32k", silu_cfg, kGdnT32K, 1, nullptr, true);

    // mode="isolated": context unit (ctx=2048 -> final_state) + 32 forked questions x 32 tokens.
    {
        const ScopedScratchMark mark(scratch);
        const size_t sc_ctx = gdn::gdn_prefill_scratch_bytes(silu_cfg, kGdnIsoCtx, 1, false);
        const size_t sc_q =
            gdn::gdn_prefill_scratch_bytes(silu_cfg, kGdnIsoTotal, kGdnIsoNumQ, true);
        const size_t req_scratch = std::max(sc_ctx, sc_q);
        const ScratchSlice sc_slice = unwrap_vmm(
            scratch.alloc(req_scratch, gdn::kGdnScratchAlignBytes), "ScratchArena::alloc(gdn iso)");

        gdn::GdnRecurrenceChunkedParams ctx_p = make_base_params(silu_cfg);
        ctx_p.final_state = static_cast<float*>(d_final_state.ptr);
        ctx_p.total_tokens = kGdnIsoCtx;
        ctx_p.num_seqs = 1;
        ctx_p.transient_mode = false;
        ctx_p.scratch = vmm_ptr<void>(sc_slice.va);
        ctx_p.scratch_bytes = static_cast<size_t>(sc_slice.size_bytes);

        gdn::GdnRecurrenceChunkedParams q_p = make_base_params(silu_cfg);
        q_p.initial_state = static_cast<const float*>(d_final_state.ptr);
        q_p.d_cu_seqlens = static_cast<const int32_t*>(d_cu_iso_q.ptr);
        q_p.d_initial_state_idx = static_cast<const int32_t*>(d_iso_init_idx.ptr);
        q_p.d_prev_idx = static_cast<const int32_t*>(d_iso_prev_idx.ptr);
        q_p.total_tokens = kGdnIsoTotal;
        q_p.num_seqs = kGdnIsoNumQ;
        q_p.transient_mode = true;
        q_p.scratch = vmm_ptr<void>(sc_slice.va);
        q_p.scratch_bytes = static_cast<size_t>(sc_slice.size_bytes);

        CaseTelemetry telemetry;
        const std::vector<double> samples = measure_timed_case(
            env.timing, false,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(gdn::gdn_recurrence_chunked(ctx_p, env.timing.stream),
                           "gdn_recurrence_chunked(iso ctx)");
                warp_check(gdn::gdn_recurrence_chunked(q_p, env.timing.stream),
                           "gdn_recurrence_chunked(iso questions)");
            },
            telemetry);
        const BenchStats stats = compute_stats(samples);
        const double flops = gdn_prefill_flops(silu_cfg, kGdnIsoTotal);
        cases_out.push_back(make_l1_bench_case("gdn", "gdn_silu_prefill_isolated_2k_q32",
                                               "gdn_prefill_latency", "ms", "lower_is_better",
                                               stats, telemetry, std::nullopt,
                                               compute_mfu_pct(flops, stats.p50, env.roofline)));
    }

    run_single_prefill("gdn_sigmoid_prefill_4k", sigmoid_cfg, kGdnT4K, 1, nullptr, false);
}

void benchmark_gdn_decode_verify_commit(const GdnBenchEnv& env, const gdn::GdnConfig& silu_cfg,
                                        const gdn::GdnConfig& sigmoid_cfg,
                                        const gdn::GdnLayerGeometry& geom,
                                        const GdnLayerWeights& weights,
                                        std::vector<BenchCase>& cases_out) {
    constexpr int kMaxB = 4;
    gdn::GdnStatePool pool =
        unwrap_vmm(gdn::GdnStatePool::create(env.reservoir, env.quiescer,
                                             gdn::GdnStatePoolConfig{
                                                 .layer_cfg = silu_cfg,
                                                 .n_layers = 1,
                                                 .max_slots = kMaxB,
                                                 .initial_active_slots = kMaxB,
                                                 .max_spec_steps = kGdnSpecSteps,
                                             }),
                   "GdnStatePool::create(decode)");

    std::array<int, kMaxB> slots{};
    std::vector<float*> state_ptrs(kMaxB);
    std::vector<float*> conv_ptrs(kMaxB);
    std::vector<const float*> const_state_ptrs(kMaxB);
    std::vector<const float*> const_conv_ptrs(kMaxB);
    std::vector<void*> commit_ptrs(kMaxB);
    std::vector<const void*> const_commit_ptrs(kMaxB);

    for (int b = 0; b < kMaxB; ++b) {
        slots[static_cast<size_t>(b)] =
            unwrap_vmm(pool.acquire_slot(), "GdnStatePool::acquire_slot");
        const int slot_id = slots[static_cast<size_t>(b)];
        const VmmDevicePtr s_va = unwrap_vmm(pool.slot_state_va(slot_id, 0), "slot_state_va");
        const VmmDevicePtr c_va = unwrap_vmm(pool.slot_conv_va(slot_id, 0), "slot_conv_va");
        const VmmDevicePtr cr_va = unwrap_vmm(pool.commit_row_va(slot_id, 0, 0), "commit_row_va");

        state_ptrs[static_cast<size_t>(b)] = vmm_ptr<float>(s_va);
        conv_ptrs[static_cast<size_t>(b)] = vmm_ptr<float>(c_va);
        const_state_ptrs[static_cast<size_t>(b)] = vmm_ptr<const float>(s_va);
        const_conv_ptrs[static_cast<size_t>(b)] = vmm_ptr<const float>(c_va);
        commit_ptrs[static_cast<size_t>(b)] = vmm_ptr<void>(cr_va);
        const_commit_ptrs[static_cast<size_t>(b)] = vmm_ptr<const void>(cr_va);

        fill_f32_device(state_ptrs[static_cast<size_t>(b)],
                        static_cast<size_t>(geom.state_elems_per_layer), -0.05F, 0.1F,
                        1301U + static_cast<uint32_t>(b), env.timing.stream);
        fill_f32_device(conv_ptrs[static_cast<size_t>(b)],
                        static_cast<size_t>(geom.conv_history_elems_per_layer), -0.25F, 0.5F,
                        1311U + static_cast<uint32_t>(b), env.timing.stream);
    }

    const size_t max_rows = static_cast<size_t>(kMaxB) * static_cast<size_t>(kGdnSpecSteps);
    const ScopedDeviceMem d_qkv(max_rows * static_cast<size_t>(geom.conv_dim) *
                                sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_z(max_rows * static_cast<size_t>(geom.value_dim) *
                              sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_a(max_rows * static_cast<size_t>(silu_cfg.n_v_heads) *
                              sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_b(max_rows * static_cast<size_t>(silu_cfg.n_v_heads) *
                              sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(max_rows * static_cast<size_t>(geom.value_dim) *
                                sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_state_ptrs(kMaxB * sizeof(float*));
    const ScopedDeviceMem d_conv_ptrs(kMaxB * sizeof(float*));
    const ScopedDeviceMem d_c_state_ptrs(kMaxB * sizeof(const float*));
    const ScopedDeviceMem d_c_conv_ptrs(kMaxB * sizeof(const float*));
    const ScopedDeviceMem d_commit_ptrs(kMaxB * sizeof(void*));
    const ScopedDeviceMem d_c_commit_ptrs(kMaxB * sizeof(const void*));
    const ScopedDeviceMem d_accept_counts(kMaxB * sizeof(int32_t));

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_qkv.ptr),
                     max_rows * static_cast<size_t>(geom.conv_dim), -0.5F, 1.0F, 1321U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_z.ptr),
                     max_rows * static_cast<size_t>(geom.value_dim), -0.5F, 1.0F, 1322U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_a.ptr),
                     max_rows * static_cast<size_t>(silu_cfg.n_v_heads), -0.5F, 1.0F, 1323U,
                     env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_b.ptr),
                     max_rows * static_cast<size_t>(silu_cfg.n_v_heads), -1.0F, 2.0F, 1324U,
                     env.timing.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, env.timing.stream),
               "cudaMemsetAsync(gdn decode out)");

    upload_vec(d_state_ptrs, state_ptrs);
    upload_vec(d_conv_ptrs, conv_ptrs);
    upload_vec(d_c_state_ptrs, const_state_ptrs);
    upload_vec(d_c_conv_ptrs, const_conv_ptrs);
    upload_vec(d_commit_ptrs, commit_ptrs);
    upload_vec(d_c_commit_ptrs, const_commit_ptrs);
    upload_vec(d_accept_counts, std::vector<int32_t>(kMaxB, kGdnSpecSteps));
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(gdn decode init)");

    auto run_decode_case = [&](const char* id, const gdn::GdnConfig& cfg, int batch_size) {
        gdn::GdnStepDecodeParams p{};
        p.qkv_in = static_cast<const __nv_bfloat16*>(d_qkv.ptr);
        p.z = static_cast<const __nv_bfloat16*>(d_z.ptr);
        p.a = static_cast<const __nv_bfloat16*>(d_a.ptr);
        p.b = static_cast<const __nv_bfloat16*>(d_b.ptr);
        p.conv_w = static_cast<const __nv_bfloat16*>(weights.conv_w.ptr);
        p.a_log = static_cast<const float*>(weights.a_log.ptr);
        p.dt_bias = static_cast<const float*>(weights.dt_bias.ptr);
        p.norm_w = static_cast<const __nv_bfloat16*>(weights.norm_w.ptr);
        p.out = static_cast<__nv_bfloat16*>(d_out.ptr);
        p.d_state_ptrs = static_cast<float* const*>(d_state_ptrs.ptr);
        p.d_conv_ptrs = static_cast<float* const*>(d_conv_ptrs.ptr);
        p.batch_size = batch_size;
        p.cfg = cfg;

        CaseTelemetry telemetry;
        const std::vector<double> ms_samples = measure_timed_case(
            env.timing, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(gdn::gdn_step_decode(p, env.timing.stream), "gdn_step_decode");
            },
            telemetry);
        const BenchStats ms_stats = compute_stats(ms_samples);
        const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));
        const uint64_t active_bytes = gdn::gdn_decode_active_bytes(cfg, batch_size);
        cases_out.push_back(make_l1_bench_case(
            "gdn", id, "gdn_decode_latency", "us", "lower_is_better", us_stats, telemetry,
            compute_bw_mbu_pct(active_bytes, ms_stats.p50, env.roofline)));
    };

    run_decode_case("gdn_silu_decode_b1", silu_cfg, 1);
    run_decode_case("gdn_sigmoid_decode_b1", sigmoid_cfg, 1);
    run_decode_case("gdn_silu_decode_b4", silu_cfg, 4);

    // Populate valid CompactKvRaw commit rows for all 4 slots via gdn_verify_window before timing
    // verify and commit_replay.
    gdn::GdnVerifyWindowParams verify_p{};
    verify_p.qkv_in = static_cast<const __nv_bfloat16*>(d_qkv.ptr);
    verify_p.z = static_cast<const __nv_bfloat16*>(d_z.ptr);
    verify_p.a = static_cast<const __nv_bfloat16*>(d_a.ptr);
    verify_p.b = static_cast<const __nv_bfloat16*>(d_b.ptr);
    verify_p.conv_w = static_cast<const __nv_bfloat16*>(weights.conv_w.ptr);
    verify_p.a_log = static_cast<const float*>(weights.a_log.ptr);
    verify_p.dt_bias = static_cast<const float*>(weights.dt_bias.ptr);
    verify_p.norm_w = static_cast<const __nv_bfloat16*>(weights.norm_w.ptr);
    verify_p.out = static_cast<__nv_bfloat16*>(d_out.ptr);
    verify_p.d_state_ptrs = static_cast<const float* const*>(d_c_state_ptrs.ptr);
    verify_p.d_conv_ptrs = static_cast<const float* const*>(d_c_conv_ptrs.ptr);
    verify_p.d_commit_row_ptrs = static_cast<void* const*>(d_commit_ptrs.ptr);
    verify_p.batch_size = kMaxB;
    verify_p.num_steps = kGdnSpecSteps;
    verify_p.cfg = silu_cfg;
    warp_check(gdn::gdn_verify_window(verify_p, env.timing.stream), "gdn_verify_window(seed)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(verify seed)");

    {
        verify_p.batch_size = 1;
        CaseTelemetry telemetry;
        const std::vector<double> ms_samples = measure_timed_case(
            env.timing, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(gdn::gdn_verify_window(verify_p, env.timing.stream),
                           "gdn_verify_window");
            },
            telemetry);
        const BenchStats ms_stats = compute_stats(ms_samples);
        const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));
        const uint64_t active_bytes = gdn_verify_active_bytes(silu_cfg, geom, 1, kGdnSpecSteps);
        cases_out.push_back(make_l1_bench_case(
            "gdn", "gdn_verify_nt8_b1", "gdn_verify_latency", "us", "lower_is_better", us_stats,
            telemetry, compute_bw_mbu_pct(active_bytes, ms_stats.p50, env.roofline)));
    }

    auto run_commit_case = [&](const char* id, int batch_size) {
        gdn::GdnCommitReplayParams cp{};
        cp.d_state_ptrs = static_cast<float* const*>(d_state_ptrs.ptr);
        cp.d_conv_ptrs = static_cast<float* const*>(d_conv_ptrs.ptr);
        cp.d_commit_row_ptrs = static_cast<const void* const*>(d_c_commit_ptrs.ptr);
        cp.d_accept_counts = static_cast<const int32_t*>(d_accept_counts.ptr);
        cp.batch_size = batch_size;
        cp.max_spec_steps = kGdnSpecSteps;
        cp.cfg = silu_cfg;

        CaseTelemetry telemetry;
        const std::vector<double> ms_samples = measure_timed_case(
            env.timing, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(gdn::gdn_commit_replay(cp, env.timing.stream), "gdn_commit_replay");
            },
            telemetry);
        const BenchStats ms_stats = compute_stats(ms_samples);
        const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));
        const uint64_t active_bytes =
            gdn_commit_active_bytes(silu_cfg, geom, batch_size, kGdnSpecSteps);
        cases_out.push_back(make_l1_bench_case(
            "gdn", id, "gdn_commit_replay_latency", "us", "lower_is_better", us_stats, telemetry,
            compute_bw_mbu_pct(active_bytes, ms_stats.p50, env.roofline)));
    };

    run_commit_case("gdn_commit_replay_k8_b1", 1);
    run_commit_case("gdn_commit_replay_k8_b4", 4);

    for (const int slot_id : slots) {
        warp_check(pool.release_slot(slot_id), "GdnStatePool::release_slot");
    }
}

void benchmark_gdn_snapshot_30l(const GdnBenchEnv& env, const gdn::GdnConfig& cfg,
                                std::vector<BenchCase>& cases_out) {
    gdn::GdnStatePool pool =
        unwrap_vmm(gdn::GdnStatePool::create(env.reservoir, env.quiescer,
                                             gdn::GdnStatePoolConfig{
                                                 .layer_cfg = cfg,
                                                 .n_layers = kGdnSnapshotLayers,
                                                 .max_slots = 1,
                                                 .initial_active_slots = 1,
                                                 .max_spec_steps = 0,
                                             }),
                   "GdnStatePool::create(snapshot 30l)");
    const int slot_id = unwrap_vmm(pool.acquire_slot(), "GdnStatePool::acquire_slot(snapshot)");
    const size_t snap_bytes = static_cast<size_t>(pool.slot_bytes());
    if (snap_bytes !=
        static_cast<size_t>(gdn::gdn_snapshot_pinned_bytes(kGdnSnapshotLayers, 1, cfg))) {
        throw std::runtime_error("GdnStatePool slot_bytes mismatch with gdn_snapshot_pinned_bytes");
    }

    fill_f32_device(vmm_ptr<float>(pool.slot_base_va(slot_id)), snap_bytes / sizeof(float), -0.1F,
                    0.2F, 1401U, env.timing.stream);
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(snapshot init)");

    PinnedHostMemory& pinned_mgr =
        PinnedHostMemory::global(env.timing.ctx.probe_res.max_pinned_ram_budget_bytes);
    pinned_mgr.reset_peak();
    PinnedHostMemory::ReserveOutcome pin_res = pinned_mgr.reserve_unregistered(snap_bytes);
    if (!pin_res.ok()) {
        throw std::runtime_error("PinnedHostMemory::reserve_unregistered failed: " + pin_res.error);
    }
    PinnedHostMemory::CudaPinned pinned_buf = std::move(*pin_res.block);
    if (const auto reg = pinned_buf.pin_with_cuda(HostRegisterMode::Portable); !reg.ok()) {
        throw std::runtime_error("CudaPinned::pin_with_cuda failed: " + reg.error);
    }
    std::memset(pinned_buf.data(), 0, snap_bytes);
    const double pinned_peak_mib =
        static_cast<double>(pinned_mgr.peak_pinned_bytes()) / kBytesPerMib;

    const ScopedCudaEvent deferral_ready;
    const ScopedCudaEvent d2h_done;
    const ScopedCudaEvent h2d_done;

    // 1. Async D2H CheckpointDeferral evacuation (live slot -> deferral D2D -> pinned host D2H).
    {
        const gdn::GdnSnapshotEvacuateParams ev{
            .pool = &pool,
            .slot_id = slot_id,
            .dst_pinned_host = pinned_buf.data(),
            .dst_capacity_bytes = snap_bytes,
            .compute_stream = env.timing.stream,
            .copy_stream = env.copy_stream,
            .prev_d2h_done_event = nullptr,
            .deferral_ready_event = deferral_ready.event,
            .d2h_done_event = d2h_done.event,
        };

        BenchSampleWindow window(env.timing.ctx);
        for (int i = 0; i < env.timing.warmup; ++i) {
            warp_check(gdn::gdn_snapshot_evacuate_d2h_async(ev), "gdn_snapshot_evacuate_d2h_async");
            cuda_check(cudaEventSynchronize(d2h_done.event), "cudaEventSynchronize(d2h warmup)");
        }

        std::vector<double> us_samples;
        us_samples.reserve(static_cast<size_t>(env.timing.iters));
        for (int i = 0; i < env.timing.iters; ++i) {
            cuda_check(cudaEventRecord(env.timing.start_event, env.timing.stream),
                       "cudaEventRecord(d2h start)");
            warp_check(gdn::gdn_snapshot_evacuate_d2h_async(ev), "gdn_snapshot_evacuate_d2h_async");
            cuda_check(cudaEventSynchronize(d2h_done.event), "cudaEventSynchronize(d2h done)");
            float elapsed_ms = 0.0F;
            cuda_check(cudaEventElapsedTime(&elapsed_ms, env.timing.start_event, d2h_done.event),
                       "cudaEventElapsedTime(d2h)");
            us_samples.push_back(static_cast<double>(elapsed_ms) * 1000.0);
            if (i == 0 || (i + 1) == env.timing.iters) {
                window.sample_peak();
            }
        }
        const CaseTelemetry telemetry = window.finish();
        BenchCase c =
            make_l1_bench_case("gdn", "gdn_snapshot_d2h_30l", "gdn_snapshot_d2h_latency", "us",
                               "lower_is_better", compute_stats(us_samples), telemetry);
        c.pinned_ram_peak_mib = pinned_peak_mib;
        cases_out.push_back(std::move(c));
    }

    // 2. Async H2D restore (pinned host -> live slot H2D + compute_stream event handoff).
    {
        const gdn::GdnSnapshotRestoreParams rs{
            .pool = &pool,
            .dst_slot_id = slot_id,
            .src_pinned_host = pinned_buf.data(),
            .src_bytes = snap_bytes,
            .copy_stream = env.copy_stream,
            .compute_stream = env.timing.stream,
            .h2d_done_event = h2d_done.event,
        };

        BenchSampleWindow window(env.timing.ctx);
        for (int i = 0; i < env.timing.warmup; ++i) {
            warp_check(gdn::gdn_snapshot_restore_h2d_async(rs), "gdn_snapshot_restore_h2d_async");
            cuda_check(cudaStreamSynchronize(env.timing.stream),
                       "cudaStreamSynchronize(h2d warmup)");
        }

        std::vector<double> us_samples;
        us_samples.reserve(static_cast<size_t>(env.timing.iters));
        for (int i = 0; i < env.timing.iters; ++i) {
            cuda_check(cudaEventRecord(env.timing.start_event, env.copy_stream),
                       "cudaEventRecord(h2d start)");
            warp_check(gdn::gdn_snapshot_restore_h2d_async(rs), "gdn_snapshot_restore_h2d_async");
            cuda_check(cudaEventRecord(env.timing.stop_event, env.timing.stream),
                       "cudaEventRecord(h2d stop)");
            cuda_check(cudaEventSynchronize(env.timing.stop_event),
                       "cudaEventSynchronize(h2d stop)");
            float elapsed_ms = 0.0F;
            cuda_check(
                cudaEventElapsedTime(&elapsed_ms, env.timing.start_event, env.timing.stop_event),
                "cudaEventElapsedTime(h2d)");
            us_samples.push_back(static_cast<double>(elapsed_ms) * 1000.0);
            if (i == 0 || (i + 1) == env.timing.iters) {
                window.sample_peak();
            }
        }
        const CaseTelemetry telemetry = window.finish();
        BenchCase c =
            make_l1_bench_case("gdn", "gdn_snapshot_h2d_30l", "gdn_snapshot_h2d_latency", "us",
                               "lower_is_better", compute_stats(us_samples), telemetry);
        c.pinned_ram_peak_mib = pinned_peak_mib;
        cases_out.push_back(std::move(c));
    }

    warp_check(pool.release_slot(slot_id), "GdnStatePool::release_slot(snapshot)");
}

} // namespace

BenchResult run_gdn_bench(const GdnBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.cases.reserve(kExpectedGdnCases);

    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");

    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = kGdnBenchMaxReservoirPages,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create");

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration compute_reg(quiescer, compute_stream.stream);
    const ScopedStreamRegistration copy_reg(quiescer, copy_stream.stream);

    const gdn::GdnConfig silu_cfg{.gate = gdn::GdnGate::Silu};
    const gdn::GdnConfig sigmoid_cfg{.gate = gdn::GdnGate::Sigmoid};
    gdn::GdnLayerGeometry geom{};
    warp_check(gdn::compute_gdn_layer_geometry(silu_cfg, geom), "compute_gdn_layer_geometry");
    warp_check(gdn::gdn_prepare(silu_cfg), "gdn_prepare(silu)");
    warp_check(gdn::gdn_prepare(sigmoid_cfg), "gdn_prepare(sigmoid)");

    const GdnLayerWeights weights(silu_cfg, geom, compute_stream.stream);
    cuda_check(cudaStreamSynchronize(compute_stream.stream), "cudaStreamSynchronize(weights)");

    const L1TimingEnv timing_env{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = compute_stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const GdnBenchEnv env{
        .timing = timing_env,
        .roofline = roofline,
        .reservoir = *reservoir,
        .quiescer = quiescer,
        .copy_stream = copy_stream.stream,
    };

    benchmark_gdn_prefill(env, silu_cfg, sigmoid_cfg, geom, weights, result.cases);
    warp_check(reservoir->trim_free_pool(0U), "trim_free_pool(gdn prefill)");

    benchmark_gdn_decode_verify_commit(env, silu_cfg, sigmoid_cfg, geom, weights, result.cases);
    warp_check(reservoir->trim_free_pool(0U), "trim_free_pool(gdn decode)");

    benchmark_gdn_snapshot_30l(env, silu_cfg, result.cases);
    warp_check(reservoir->trim_free_pool(0U), "trim_free_pool(gdn snapshot)");

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
