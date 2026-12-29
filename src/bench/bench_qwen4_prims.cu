#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/hc/hc.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/ple/ple.hpp"
#include "warp/ple/ple_host.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/qsa/qsa.hpp"
#include "warp/qsa/qsa_types.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::compute_bw_mbu_pct;
using bench_detail::cuda_check;
using bench_detail::fill_bf16_device;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::L1TimingEnv;
using bench_detail::make_l1_bench_case;
using bench_detail::measure_timed_case;
using bench_detail::ScopedCpuPin;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;

constexpr std::string_view kSuiteName = "qwen4_prims";
constexpr size_t kCublasWorkspaceBytes = 64ULL * kMiB;
constexpr uint64_t kTempPleBackingBytes = 128ULL * kMiB;
constexpr int kAspmIdlePauseMs = 500;
constexpr int kAspmIdleIters = 10;
constexpr double kSimLayer0TargetUs = 800.0;
constexpr uint32_t kPleZipfVocabTokens = 32768U;
constexpr uint32_t kPleWarmupTokens = 8192U;
constexpr uint32_t kQsaNumLayersProjected = 10U;

template <typename T> [[nodiscard]] T* vmm_ptr(VmmDevicePtr va) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] VmmStreamHandle to_vmm_stream(cudaStream_t s) noexcept {
    return reinterpret_cast<VmmStreamHandle>(s);
}

template <typename T> T unwrap_vmm(VmmOutcome<T> outcome, const char* context) {
    if (!outcome.ok()) {
        const std::string detail =
            outcome.error.empty() ? std::string(warp_status_name(outcome.status)) : outcome.error;
        throw BenchError(std::string(context) + " failed: " + detail);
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

[[nodiscard]] std::vector<double> ms_to_us(const std::vector<double>& ms_samples) {
    std::vector<double> us;
    us.reserve(ms_samples.size());
    for (const double ms : ms_samples) {
        us.push_back(ms * 1000.0);
    }
    return us;
}

template <typename T> void upload_vec(const ScopedDeviceMem& dst, const std::vector<T>& src) {
    const size_t bytes = src.size() * sizeof(T);
    if (bytes > dst.bytes) {
        throw BenchError("device buffer too small for upload_vec");
    }
    if (bytes > 0U) {
        cuda_check(cudaMemcpy(dst.ptr, src.data(), bytes, cudaMemcpyHostToDevice),
                   "cudaMemcpy(H2D)");
        cuda_check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(H2D)");
    }
}

[[nodiscard]] uint32_t next_xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

void merge_case_telemetry(CaseTelemetry& dst, const CaseTelemetry& src) noexcept {
    dst.vram_peak_mib = std::max(dst.vram_peak_mib, src.vram_peak_mib);
    dst.rss_peak_mib = std::max(dst.rss_peak_mib, src.rss_peak_mib);
    if (!src.telemetry.has_value()) {
        return;
    }
    if (!dst.telemetry.has_value()) {
        dst.telemetry = src.telemetry;
        return;
    }
    NvmlTelemetry& dt = *dst.telemetry;
    const NvmlTelemetry& st = *src.telemetry;
    dt.power_w_before = std::max(dt.power_w_before, st.power_w_before);
    dt.power_w_after = std::max(dt.power_w_after, st.power_w_after);
    dt.temp_c_before = std::max(dt.temp_c_before, st.temp_c_before);
    dt.temp_c_after = std::max(dt.temp_c_after, st.temp_c_after);
    dt.clocks_event_reasons |= st.clocks_event_reasons;
}

// ============================================================================
// GPU Helper Kernels (KV Block Init & Simulated layers.0 Compute)
// ============================================================================

__device__ __forceinline__ float hash_unit_f32(uint64_t key) noexcept {
    key ^= key >> 33U;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33U;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33U;
    const uint32_t bits = static_cast<uint32_t>(key & 0xFFFFU);
    return (static_cast<float>(bits) / 32768.0F) - 1.0F;
}

__global__ void init_qsa_kv_blocks_kernel(void* kv_base_va, const uint32_t* d_block_tables,
                                          uint32_t num_logical_blocks, qsa::QsaKvBlockGeometry geom,
                                          qsa::QsaKvCodec kv_codec, uint32_t num_kv_heads,
                                          uint32_t head_dim, uint32_t idx_head_dim) {
    const uint32_t logical_blk = blockIdx.x;
    if (logical_blk >= num_logical_blocks) {
        return;
    }
    const uint32_t phys_blk = d_block_tables[logical_blk];
    auto* const blk = static_cast<uint8_t*>(kv_base_va) +
                      (static_cast<size_t>(phys_blk) * static_cast<size_t>(geom.sub_block_bytes));

    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;

    // 1. Populate K/V code planes with varied finite non-zero codes.
    const uint32_t code_plane_bytes = geom.tokens_per_kv_block * geom.k_code_bytes_per_token;
    uint8_t* const k_codes = blk + geom.k_codes_offset;
    uint8_t* const v_codes = blk + geom.v_codes_offset;
    for (uint32_t i = tid; i < code_plane_bytes; i += stride) {
        if (kv_codec == qsa::QsaKvCodec::Int8) {
            const auto k_val = static_cast<int8_t>(static_cast<int>((i + logical_blk) % 81U) - 40);
            const auto v_val =
                static_cast<int8_t>(static_cast<int>(((i * 3U) + logical_blk) % 81U) - 40);
            k_codes[i] = static_cast<uint8_t>(k_val);
            v_codes[i] = static_cast<uint8_t>(v_val);
        } else {
            const uint8_t lo = static_cast<uint8_t>((i + logical_blk) & 0x0FU);
            const uint8_t hi = static_cast<uint8_t>(((i * 5U) + logical_blk + 3U) & 0x0FU);
            k_codes[i] = static_cast<uint8_t>(lo | (hi << 4U));
            v_codes[i] = static_cast<uint8_t>(hi | (lo << 4U));
        }
    }

    // 2. Populate K/V scale planes + NVFP4 global scales (strictly finite positive).
    if (kv_codec == qsa::QsaKvCodec::Int8) {
        const uint32_t scales_per_head = head_dim / qsa::kQsaInt8GroupSize;
        const uint32_t total_scales = geom.tokens_per_kv_block * num_kv_heads * scales_per_head;
        const __half h_scale = __float2half_rn(0.02F);
        auto* const k_sc = reinterpret_cast<__half*>(blk + geom.k_scales_offset);
        auto* const v_sc = reinterpret_cast<__half*>(blk + geom.v_scales_offset);
        for (uint32_t i = tid; i < total_scales; i += stride) {
            k_sc[i] = h_scale;
            v_sc[i] = h_scale;
        }
    } else {
        const uint32_t scale_plane_bytes = geom.tokens_per_kv_block * geom.k_scale_bytes_per_token;
        uint8_t* const k_sc = blk + geom.k_scales_offset;
        uint8_t* const v_sc = blk + geom.v_scales_offset;
        for (uint32_t i = tid; i < scale_plane_bytes; i += stride) {
            k_sc[i] = 0x30U; // UE4M3 = 0.5F (<= 0x7E)
            v_sc[i] = 0x30U;
        }
        const uint32_t global_scales = geom.tokens_per_kv_block * num_kv_heads;
        auto* const k_gs = reinterpret_cast<float*>(blk + geom.k_global_scales_offset);
        auto* const v_gs = reinterpret_cast<float*>(blk + geom.v_global_scales_offset);
        for (uint32_t i = tid; i < global_scales; i += stride) {
            k_gs[i] = 1.0F;
            v_gs[i] = 1.0F;
        }
    }

    // 3. Populate BF16 compressed Indexer K groups with spread scores for RadixThreshold topk_512.
    const uint32_t total_idx_elems = geom.groups_per_kv_block * idx_head_dim;
    auto* const dst = reinterpret_cast<__nv_bfloat16*>(blk + geom.indexer_k_offset);
    for (uint32_t idx = tid; idx < total_idx_elems; idx += stride) {
        const uint32_t grp_in_blk = idx / idx_head_dim;
        const uint32_t d = idx - (grp_in_blk * idx_head_dim);
        const uint64_t global_g =
            (static_cast<uint64_t>(logical_blk) * geom.groups_per_kv_block) + grp_in_blk;
        const float grp_amp = 0.8F + (0.7F * hash_unit_f32(global_g * 0x9E3779B97F4A7C15ULL + 17U));
        const float val = grp_amp * 0.4F *
                          hash_unit_f32((global_g << 8U) ^ static_cast<uint64_t>(d) ^ 0x5A5A5A5AU);
        dst[idx] = __float2bfloat16_rn(val);
    }
}

__global__ void ple_sim_layer0_compute_kernel(uint64_t* sink, uint64_t target_cycles) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) {
        return;
    }
    const uint64_t start = clock64();
    uint64_t now = start;
    while ((now - start) < target_cycles) {
        now = clock64();
    }
    *sink = now - start;
}

// ============================================================================
// Section 1: QSA Benchmarks (Locked Empirical Winners)
// ============================================================================

struct QsaBenchRunSpec {
    std::string id;
    qsa::QsaConfig cfg;
    uint32_t ctx_tokens = 4096U;
    uint32_t nt = 1U;
};

[[nodiscard]] const char* qsa_codec_name(qsa::QsaKvCodec codec) noexcept {
    return (codec == qsa::QsaKvCodec::Nvfp4Fwht256) ? "nvfp4_fwht256" : "int8";
}

[[nodiscard]] uint64_t qsa_indexer_active_bytes(const qsa::QsaConfig& cfg,
                                                const qsa::QsaKvBlockGeometry& geom,
                                                uint32_t ctx_tokens, uint32_t nt) noexcept {
    const uint64_t groups = static_cast<uint64_t>(ctx_tokens) / cfg.indexer_compress_ratio;
    const uint64_t q_bytes = static_cast<uint64_t>(nt) * cfg.indexer_q_heads *
                             cfg.indexer_head_dim * sizeof(__nv_bfloat16);
    const uint64_t out_bytes = static_cast<uint64_t>(nt) *
                               (cfg.indexer_budget + cfg.indexer_compress_ratio - 1U) *
                               sizeof(int32_t);
    return (groups * geom.indexer_k_bytes_per_group) + q_bytes + out_bytes;
}

[[nodiscard]] uint64_t qsa_sparse_attn_active_bytes(const qsa::QsaConfig& cfg,
                                                    const qsa::QsaKvBlockGeometry& geom,
                                                    uint32_t ctx_tokens, uint32_t nt) noexcept {
    const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;
    const uint64_t active_sel = std::min<uint64_t>(ctx_tokens, max_sel);
    const uint64_t kv_bytes = active_sel * geom.kv_bytes_per_token;
    const uint64_t qgo_bytes =
        3ULL * static_cast<uint64_t>(nt) * cfg.num_q_heads * cfg.head_dim * sizeof(__nv_bfloat16);
    return kv_bytes + qgo_bytes;
}

[[nodiscard]] uint64_t qsa_kv_append_active_bytes(const qsa::QsaConfig& cfg,
                                                  const qsa::QsaKvBlockGeometry& geom,
                                                  uint32_t nt) noexcept {
    const uint64_t q_in_out =
        4ULL * static_cast<uint64_t>(nt) * cfg.num_q_heads * cfg.head_dim * sizeof(__nv_bfloat16);
    const uint64_t kv_in =
        2ULL * static_cast<uint64_t>(nt) * cfg.num_kv_heads * cfg.head_dim * sizeof(__nv_bfloat16);
    const uint64_t kv_out = static_cast<uint64_t>(nt) * geom.kv_bytes_per_token;
    return q_in_out + kv_in + kv_out;
}

struct QsaArenaFixture {
    qsa::QsaConfig cfg;
    qsa::QsaKvBlockGeometry geom{};
    uint32_t ctx_tokens = 0U;
    uint32_t num_blks = 0U;
    uint64_t vmm_pages = 0ULL;
    std::unique_ptr<PhysicalPageReservoir> reservoir;
    std::unique_ptr<StreamQuiescer> quiescer;
    std::unique_ptr<ScopedStreamRegistration> stream_reg;
    KvArena kv_arena;
    ScopedDeviceMem d_bt;
    ScopedDeviceMem d_tail_states;

    QsaArenaFixture(const GpuBenchContext& ctx, const VmmDriverOps& ops, cudaStream_t stream,
                    const qsa::QsaConfig& c, uint32_t ctx_len)
        : cfg(c), ctx_tokens(ctx_len) {
        warp_check(qsa::compute_qsa_kv_block_geometry(cfg, geom), "compute_qsa_kv_block_geometry");
        warp_check(qsa::qsa_prepare(cfg), "qsa_prepare");
        num_blks = static_cast<uint32_t>(qsa::compute_qsa_kv_blocks_for_tokens(cfg, ctx_tokens));
        vmm_pages = qsa::compute_qsa_kv_vmm_pages(cfg, 1U, ctx_tokens, 1U);
        if (num_blks == 0U || vmm_pages == 0ULL) {
            throw BenchError("invalid QSA KV arena geometry");
        }
        reservoir = unwrap_vmm(PhysicalPageReservoir::create(
                                   ops,
                                   PhysicalPageReservoirConfig{
                                       .max_pages = vmm_pages + 4ULL,
                                       .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                                       .pinned_mmu_vram_bytes_provider = {},
                                       .init_stream = to_vmm_stream(stream),
                                   }),
                               "PhysicalPageReservoir::create(qsa)");
        quiescer = std::make_unique<StreamQuiescer>(ops);
        stream_reg = std::make_unique<ScopedStreamRegistration>(*quiescer, stream);
        kv_arena = unwrap_vmm(KvArena::create(*reservoir, *quiescer,
                                              KvArenaConfig{
                                                  .va_capacity_bytes = vmm_pages * kVmmPageBytes,
                                                  .sub_block_bytes = cfg.sub_block_bytes,
                                                  .max_pages = vmm_pages,
                                              }),
                              "KvArena::create(qsa)");

        std::vector<uint32_t> h_bt(num_blks);
        for (uint32_t b = 0U; b < num_blks; ++b) {
            h_bt[b] = unwrap_vmm(kv_arena.acquire_block(), "KvArena::acquire_block(qsa)");
        }
        d_bt = ScopedDeviceMem(num_blks * sizeof(uint32_t));
        upload_vec(d_bt, h_bt);

        init_qsa_kv_blocks_kernel<<<num_blks, 256U, 0U, stream>>>(
            vmm_ptr<void>(kv_arena.base_va()), static_cast<const uint32_t*>(d_bt.ptr), num_blks,
            geom, cfg.kv_codec, cfg.num_kv_heads, cfg.head_dim, cfg.indexer_head_dim);
        cuda_check(cudaGetLastError(), "init_qsa_kv_blocks_kernel");

        const size_t tail_bytes =
            qsa::compute_qsa_tail_state_bytes(cfg, 1U, 1U, qsa::kQsaMaxSpecWindow);
        d_tail_states = ScopedDeviceMem(tail_bytes);
        cuda_check(cudaMemsetAsync(d_tail_states.ptr, 0, tail_bytes, stream),
                   "cudaMemsetAsync(qsa tail)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(qsa fixture)");
    }

    [[nodiscard]] qsa::QsaKvTableDeviceView view() const noexcept {
        return qsa::QsaKvTableDeviceView{
            .kv_base_va = vmm_ptr<void>(kv_arena.base_va()),
            .d_block_tables = static_cast<const uint32_t*>(d_bt.ptr),
            .max_logical_blocks_per_seq = static_cast<int>(num_blks),
            .guard_block_id = kv_arena.guard_block_id(),
        };
    }
};

struct QsaQueryBuffers {
    ScopedDeviceMem d_idx_q;
    ScopedDeviceMem d_idx_k;
    ScopedDeviceMem d_idx_qn;
    ScopedDeviceMem d_idx_kn;
    ScopedDeviceMem d_q_proj;
    ScopedDeviceMem d_k_src;
    ScopedDeviceMem d_v_src;
    ScopedDeviceMem d_qn;
    ScopedDeviceMem d_kn;
    ScopedDeviceMem d_q_out;
    ScopedDeviceMem d_gate_out;
    ScopedDeviceMem d_inv_freq;
    ScopedDeviceMem d_positions;
    ScopedDeviceMem d_cos;
    ScopedDeviceMem d_sin;
    ScopedDeviceMem d_sel_idx;
    ScopedDeviceMem d_sel_cnt;
    ScopedDeviceMem d_scratch;

    QsaQueryBuffers(const qsa::QsaConfig& cfg, uint32_t ctx_tokens, uint32_t q_len, int sm_count,
                    cudaStream_t stream) {
        const size_t q_sz = static_cast<size_t>(q_len);
        const uint32_t max_sel = cfg.indexer_budget + cfg.indexer_compress_ratio - 1U;
        const uint32_t half_rot = cfg.rotary_dim / 2U;

        d_idx_q = ScopedDeviceMem(q_sz * cfg.indexer_q_heads * cfg.indexer_head_dim *
                                  sizeof(__nv_bfloat16));
        d_idx_k = ScopedDeviceMem(q_sz * cfg.indexer_kv_heads * cfg.indexer_head_dim *
                                  sizeof(__nv_bfloat16));
        d_idx_qn =
            ScopedDeviceMem(static_cast<size_t>(cfg.indexer_head_dim) * sizeof(__nv_bfloat16));
        d_idx_kn =
            ScopedDeviceMem(static_cast<size_t>(cfg.indexer_head_dim) * sizeof(__nv_bfloat16));
        d_q_proj =
            ScopedDeviceMem(q_sz * 2U * cfg.num_q_heads * cfg.head_dim * sizeof(__nv_bfloat16));
        d_k_src = ScopedDeviceMem(q_sz * cfg.num_kv_heads * cfg.head_dim * sizeof(__nv_bfloat16));
        d_v_src = ScopedDeviceMem(q_sz * cfg.num_kv_heads * cfg.head_dim * sizeof(__nv_bfloat16));
        d_qn = ScopedDeviceMem(static_cast<size_t>(cfg.head_dim) * sizeof(__nv_bfloat16));
        d_kn = ScopedDeviceMem(static_cast<size_t>(cfg.head_dim) * sizeof(__nv_bfloat16));
        d_q_out = ScopedDeviceMem(q_sz * cfg.num_q_heads * cfg.head_dim * sizeof(__nv_bfloat16));
        d_gate_out = ScopedDeviceMem(q_sz * cfg.num_q_heads * cfg.head_dim * sizeof(__nv_bfloat16));

        fill_bf16_device(static_cast<__nv_bfloat16*>(d_idx_q.ptr),
                         q_sz * cfg.indexer_q_heads * cfg.indexer_head_dim, -0.5F, 1.0F, 3101U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_idx_k.ptr),
                         q_sz * cfg.indexer_kv_heads * cfg.indexer_head_dim, -0.5F, 1.0F, 3102U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_idx_qn.ptr), cfg.indexer_head_dim, -0.2F,
                         0.4F, 3103U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_idx_kn.ptr), cfg.indexer_head_dim, -0.2F,
                         0.4F, 3104U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_q_proj.ptr),
                         q_sz * 2U * cfg.num_q_heads * cfg.head_dim, -0.5F, 1.0F, 3105U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_k_src.ptr),
                         q_sz * cfg.num_kv_heads * cfg.head_dim, -0.5F, 1.0F, 3106U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_v_src.ptr),
                         q_sz * cfg.num_kv_heads * cfg.head_dim, -0.5F, 1.0F, 3107U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_qn.ptr), cfg.head_dim, -0.2F, 0.4F, 3108U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_kn.ptr), cfg.head_dim, -0.2F, 0.4F, 3109U,
                         stream);

        std::vector<float> h_inv_freq;
        warp_check(qsa::compute_mrope_inv_freq(cfg, h_inv_freq), "compute_mrope_inv_freq");
        d_inv_freq = ScopedDeviceMem(h_inv_freq.size() * sizeof(float));
        upload_vec(d_inv_freq, h_inv_freq);

        std::vector<int32_t> h_pos(q_sz);
        const int32_t start_pos = static_cast<int32_t>(ctx_tokens - q_len);
        for (size_t i = 0U; i < q_sz; ++i) {
            h_pos[i] = start_pos + static_cast<int32_t>(i);
        }
        d_positions = ScopedDeviceMem(q_sz * sizeof(int32_t));
        upload_vec(d_positions, h_pos);

        d_cos = ScopedDeviceMem(q_sz * half_rot * sizeof(float));
        d_sin = ScopedDeviceMem(q_sz * half_rot * sizeof(float));
        qsa::QsaMropeParams mp{};
        mp.d_positions = static_cast<const int32_t*>(d_positions.ptr);
        mp.d_inv_freq = static_cast<const float*>(d_inv_freq.ptr);
        mp.cos_out = static_cast<float*>(d_cos.ptr);
        mp.sin_out = static_cast<float*>(d_sin.ptr);
        mp.total_tokens = static_cast<int>(q_len);
        mp.positions_are_3d = false;
        mp.cfg = cfg;
        warp_check(qsa::qsa_mrope_compute(mp, stream), "qsa_mrope_compute");

        d_sel_idx = ScopedDeviceMem(q_sz * max_sel * sizeof(int32_t));
        d_sel_cnt = ScopedDeviceMem(q_sz * sizeof(int32_t));

        const size_t qsa_sc = qsa::compute_qsa_scratch_bytes(
            cfg, q_len, ctx_tokens, static_cast<uint32_t>(sm_count), qsa::kQsaDefaultIndexerQTile);
        d_scratch = ScopedDeviceMem(qsa_sc);
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(qsa query bufs)");
    }
};

void run_qsa_single_case(const L1TimingEnv& timing, const ProberRoofline& roofline,
                         const VmmDriverOps& ops, const QsaBenchRunSpec& spec,
                         std::vector<BenchCase>& cases_out) {
    const QsaArenaFixture arena(timing.ctx, ops, timing.stream, spec.cfg, spec.ctx_tokens);
    const QsaQueryBuffers qb(spec.cfg, spec.ctx_tokens, spec.nt,
                             static_cast<int>(timing.ctx.probe_res.sm_count), timing.stream);
    const ScopedDeviceMem d_attn_out(static_cast<size_t>(spec.nt) * spec.cfg.num_q_heads *
                                     spec.cfg.head_dim * sizeof(__nv_bfloat16));

    qsa::QsaKvAppendParams ap{};
    ap.q_proj = static_cast<const __nv_bfloat16*>(qb.d_q_proj.ptr);
    ap.k_src = static_cast<const __nv_bfloat16*>(qb.d_k_src.ptr);
    ap.v_src = static_cast<const __nv_bfloat16*>(qb.d_v_src.ptr);
    ap.q_norm_w = static_cast<const __nv_bfloat16*>(qb.d_qn.ptr);
    ap.k_norm_w = static_cast<const __nv_bfloat16*>(qb.d_kn.ptr);
    ap.cos = static_cast<const float*>(qb.d_cos.ptr);
    ap.sin = static_cast<const float*>(qb.d_sin.ptr);
    ap.q_out = static_cast<__nv_bfloat16*>(qb.d_q_out.ptr);
    ap.gate_out = static_cast<__nv_bfloat16*>(qb.d_gate_out.ptr);
    ap.total_rows = static_cast<int>(spec.nt);
    ap.d_positions = static_cast<const int32_t*>(qb.d_positions.ptr);
    ap.kv_table = arena.view();
    ap.cfg = spec.cfg;

    qsa::QsaIndexerParams ip{};
    ip.q_in = static_cast<const __nv_bfloat16*>(qb.d_idx_q.ptr);
    ip.k_in = static_cast<const __nv_bfloat16*>(qb.d_idx_k.ptr);
    ip.q_norm_w = static_cast<const __nv_bfloat16*>(qb.d_idx_qn.ptr);
    ip.k_norm_w = static_cast<const __nv_bfloat16*>(qb.d_idx_kn.ptr);
    ip.cos = static_cast<const float*>(qb.d_cos.ptr);
    ip.sin = static_cast<const float*>(qb.d_sin.ptr);
    ip.total_rows = static_cast<int>(spec.nt);
    ip.max_kv_len = static_cast<int>(spec.ctx_tokens);
    ip.num_seqs = 1U;
    ip.d_positions = static_cast<const int32_t*>(qb.d_positions.ptr);
    ip.d_tail_states = arena.d_tail_states.ptr;
    ip.max_spec_steps = qsa::kQsaMaxSpecWindow;
    ip.speculative_verify = (spec.nt <= qsa::kQsaMaxSpecWindow);
    ip.kv_table = arena.view();
    ip.q_tile = qsa::kQsaDefaultIndexerQTile;
    ip.scratch = qb.d_scratch.ptr;
    ip.scratch_bytes = qb.d_scratch.bytes;
    ip.selected_indices_out = static_cast<int32_t*>(qb.d_sel_idx.ptr);
    ip.selected_counts_out = static_cast<int32_t*>(qb.d_sel_cnt.ptr);
    ip.cfg = spec.cfg;

    qsa::QsaAttnParams att{};
    att.q = static_cast<const __nv_bfloat16*>(qb.d_q_out.ptr);
    att.gate = static_cast<const __nv_bfloat16*>(qb.d_gate_out.ptr);
    att.selected_indices = static_cast<const int32_t*>(qb.d_sel_idx.ptr);
    att.selected_counts = static_cast<const int32_t*>(qb.d_sel_cnt.ptr);
    att.out = static_cast<__nv_bfloat16*>(d_attn_out.ptr);
    att.total_rows = static_cast<int>(spec.nt);
    att.max_kv_len = static_cast<int>(spec.ctx_tokens);
    att.sm_count = static_cast<int>(timing.ctx.probe_res.sm_count);
    att.kv_table = arena.view();
    att.scratch = qb.d_scratch.ptr;
    att.scratch_bytes = qb.d_scratch.bytes;
    att.cfg = spec.cfg;

    // Seed selected indices + Q/gate before individual stage timings.
    warp_check(qsa::qsa_kv_append(ap, timing.stream), "qsa_kv_append(seed)");
    warp_check(qsa::qsa_indexer_update_and_topk(ip, timing.stream), "qsa_indexer(seed)");
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(qsa seed)");

    const bool flush_l2 = (spec.nt <= 8U);

    CaseTelemetry append_tel;
    const std::vector<double> append_ms = measure_timed_case(
        timing, flush_l2,
        [&]() {
            const PdlScope pdl;
            warp_check(qsa::qsa_kv_append(ap, timing.stream), "qsa_kv_append");
        },
        append_tel);
    const double append_p50_us = compute_stats(append_ms).p50 * 1000.0;

    CaseTelemetry idx_tel;
    const std::vector<double> idx_ms = measure_timed_case(
        timing, flush_l2,
        [&]() {
            const PdlScope pdl;
            warp_check(qsa::qsa_indexer_update_and_topk(ip, timing.stream),
                       "qsa_indexer_update_and_topk");
        },
        idx_tel);
    const double idx_p50_us = compute_stats(idx_ms).p50 * 1000.0;

    CaseTelemetry attn_tel;
    const std::vector<double> attn_ms = measure_timed_case(
        timing, flush_l2,
        [&]() {
            const PdlScope pdl;
            warp_check(qsa::qsa_sparse_attn(att, timing.stream), "qsa_sparse_attn");
        },
        attn_tel);
    const double attn_p50_us = compute_stats(attn_ms).p50 * 1000.0;

    CaseTelemetry total_tel;
    const std::vector<double> total_ms = measure_timed_case(
        timing, flush_l2,
        [&]() {
            const PdlScope pdl;
            warp_check(qsa::qsa_kv_append(ap, timing.stream), "qsa_kv_append");
            warp_check(qsa::qsa_indexer_update_and_topk(ip, timing.stream),
                       "qsa_indexer_update_and_topk");
            warp_check(qsa::qsa_sparse_attn(att, timing.stream), "qsa_sparse_attn");
        },
        total_tel);
    merge_case_telemetry(total_tel, append_tel);
    merge_case_telemetry(total_tel, idx_tel);
    merge_case_telemetry(total_tel, attn_tel);

    const BenchStats total_ms_stats = compute_stats(total_ms);
    const BenchStats total_us_stats = compute_stats(ms_to_us(total_ms));
    const uint64_t total_bytes =
        qsa_kv_append_active_bytes(spec.cfg, arena.geom, spec.nt) +
        qsa_indexer_active_bytes(spec.cfg, arena.geom, spec.ctx_tokens, spec.nt) +
        qsa_sparse_attn_active_bytes(spec.cfg, arena.geom, spec.ctx_tokens, spec.nt);

    const uint64_t vram_1l = qsa::compute_qsa_kv_vram_bytes(spec.cfg, 1U, spec.ctx_tokens, 1U);
    const uint64_t vram_10l =
        qsa::compute_qsa_kv_vram_bytes(spec.cfg, kQsaNumLayersProjected, spec.ctx_tokens, 1U);
    const uint32_t max_sel = spec.cfg.indexer_budget + spec.cfg.indexer_compress_ratio - 1U;
    const uint32_t active_sel = std::min(spec.ctx_tokens, max_sel);
    const uint32_t num_splits =
        qsa::choose_qsa_split_kv(active_sel, spec.cfg.num_kv_heads, timing.ctx.probe_res.sm_count);

    BenchCase bc = make_l1_bench_case(
        kSuiteName, spec.id, "qsa_step_latency", "us", "lower_is_better", total_us_stats, total_tel,
        compute_bw_mbu_pct(total_bytes, total_ms_stats.p50, roofline));
    bc.extras.emplace("codec", std::string(qsa_codec_name(spec.cfg.kv_codec)));
    bc.extras.emplace("ctx_tokens", static_cast<uint64_t>(spec.ctx_tokens));
    bc.extras.emplace("nt", static_cast<uint64_t>(spec.nt));
    bc.extras.emplace("kv_append_p50_us", append_p50_us);
    bc.extras.emplace("indexer_topk_p50_us", idx_p50_us);
    bc.extras.emplace("sparse_attn_p50_us", attn_p50_us);
    bc.extras.emplace("kv_1layer_vram_mib", static_cast<double>(vram_1l) / kBytesPerMib);
    bc.extras.emplace("kv_10layer_projected_vram_mib",
                      static_cast<double>(vram_10l) / kBytesPerMib);
    bc.extras.emplace("num_splits", static_cast<uint64_t>(num_splits));
    bc.extras.emplace("selected_tokens", static_cast<uint64_t>(active_sel));
    cases_out.push_back(std::move(bc));
}

void benchmark_qsa_default_cases(const L1TimingEnv& timing, const ProberRoofline& roofline,
                                 const VmmDriverOps& ops, const std::set<std::string>& selected,
                                 std::vector<BenchCase>& cases_out) {
    struct Entry {
        const char* id;
        qsa::QsaKvCodec codec;
        uint32_t ctx;
        uint32_t nt;
    };
    constexpr std::array<Entry, 12U> kEntries = {{
        {"qsa_nvfp4_4k", qsa::QsaKvCodec::Nvfp4Fwht256, 4096U, 1U},
        {"qsa_nvfp4_32k", qsa::QsaKvCodec::Nvfp4Fwht256, 32768U, 1U},
        {"qsa_nvfp4_128k", qsa::QsaKvCodec::Nvfp4Fwht256, 131072U, 1U},
        {"qsa_nvfp4_1m", qsa::QsaKvCodec::Nvfp4Fwht256, 1048576U, 1U},
        {"qsa_nvfp4_nt8_4k", qsa::QsaKvCodec::Nvfp4Fwht256, 4096U, 8U},
        {"qsa_nvfp4_nt8_128k", qsa::QsaKvCodec::Nvfp4Fwht256, 131072U, 8U},
        {"qsa_int8_4k", qsa::QsaKvCodec::Int8, 4096U, 1U},
        {"qsa_int8_32k", qsa::QsaKvCodec::Int8, 32768U, 1U},
        {"qsa_int8_128k", qsa::QsaKvCodec::Int8, 131072U, 1U},
        {"qsa_int8_1m", qsa::QsaKvCodec::Int8, 1048576U, 1U},
        {"qsa_int8_nt8_4k", qsa::QsaKvCodec::Int8, 4096U, 8U},
        {"qsa_int8_nt8_128k", qsa::QsaKvCodec::Int8, 131072U, 8U},
    }};

    for (const Entry& e : kEntries) {
        if (!selected.empty() && !selected.contains(e.id)) {
            continue;
        }
        QsaBenchRunSpec spec{};
        spec.id = e.id;
        spec.cfg.kv_codec = e.codec;
        spec.ctx_tokens = e.ctx;
        spec.nt = e.nt;
        run_qsa_single_case(timing, roofline, ops, spec, cases_out);
    }
}

// ============================================================================
// Section 2: 4-HC + LayerTapBuffer Benchmarks (Locked FP8 + BF16 Residual)
// ============================================================================

struct HcWeightDevice {
    CublasLtPrecision precision = CublasLtPrecision::FP8;
    ScopedDeviceMem d_norm_w;
    ScopedDeviceMem d_down;
    ScopedDeviceMem d_down_scales;
    ScopedDeviceMem d_up;
    ScopedDeviceMem d_up_scales;
    ScopedDeviceMem d_inject_w;

    HcWeightDevice(const hc::HcConfig& cfg, CublasLtPrecision prec, cudaStream_t stream)
        : precision(prec) {
        const uint64_t hc_hidden =
            static_cast<uint64_t>(cfg.hc_count) * static_cast<uint64_t>(cfg.hidden_size);
        const uint64_t lowrank = cfg.hc_lowrank;

        d_norm_w = ScopedDeviceMem(static_cast<size_t>(hc_hidden) * sizeof(__nv_bfloat16));
        d_inject_w =
            ScopedDeviceMem(static_cast<size_t>(cfg.hc_count * hc_hidden) * sizeof(__nv_bfloat16));
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_norm_w.ptr), static_cast<size_t>(hc_hidden),
                         -0.2F, 0.4F, 4101U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_inject_w.ptr),
                         static_cast<size_t>(cfg.hc_count * hc_hidden), -0.05F, 0.1F, 4102U,
                         stream);

        const size_t down_bytes = cublaslt_ab_matrix_bytes(prec, lowrank, hc_hidden);
        const size_t up_bytes = cublaslt_ab_matrix_bytes(prec, hc_hidden, lowrank);
        d_down = ScopedDeviceMem(down_bytes);
        d_up = ScopedDeviceMem(up_bytes);

        if (prec == CublasLtPrecision::BF16) {
            fill_bf16_device(static_cast<__nv_bfloat16*>(d_down.ptr),
                             static_cast<size_t>(lowrank * hc_hidden), -0.05F, 0.1F, 4103U, stream);
            fill_bf16_device(static_cast<__nv_bfloat16*>(d_up.ptr),
                             static_cast<size_t>(hc_hidden * lowrank), -0.05F, 0.1F, 4104U, stream);
        } else {
            cuda_check(cudaMemsetAsync(d_down.ptr, 0x28, down_bytes, stream), "memset(hc fp8 dn)");
            cuda_check(cudaMemsetAsync(d_up.ptr, 0x28, up_bytes, stream), "memset(hc fp8 up)");
            static constexpr float kScale = 0.02F;
            d_down_scales = ScopedDeviceMem(sizeof(float));
            d_up_scales = ScopedDeviceMem(sizeof(float));
            cuda_check(cudaMemcpyAsync(d_down_scales.ptr, &kScale, sizeof(float),
                                       cudaMemcpyHostToDevice, stream),
                       "memcpy(hc fp8 dn scale)");
            cuda_check(cudaMemcpyAsync(d_up_scales.ptr, &kScale, sizeof(float),
                                       cudaMemcpyHostToDevice, stream),
                       "memcpy(hc fp8 up scale)");
        }
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(hc weights)");
    }

    [[nodiscard]] hc::HcWeights view() const noexcept {
        return hc::HcWeights{
            .norm_weight = static_cast<const __nv_bfloat16*>(d_norm_w.ptr),
            .input_mix_weight_down = d_down.ptr,
            .input_mix_weight_down_scales = d_down_scales.ptr,
            .input_mix_weight_up = d_up.ptr,
            .input_mix_weight_up_scales = d_up_scales.ptr,
            .block_inject_weight = static_cast<const __nv_bfloat16*>(d_inject_w.ptr),
            .mix_proj_precision = precision,
        };
    }

    [[nodiscard]] uint64_t weight_bytes() const noexcept {
        return d_norm_w.bytes + d_down.bytes + d_down_scales.bytes + d_up.bytes +
               d_up_scales.bytes + d_inject_w.bytes;
    }
};

void prepare_hc_cublas_keys(const hc::HcConfig& cfg, const HcWeightDevice& w,
                            CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                            cudaStream_t stream) {
    const uint64_t hc_hidden =
        static_cast<uint64_t>(cfg.hc_count) * static_cast<uint64_t>(cfg.hidden_size);
    for (const CublasLtRegime regime : {CublasLtRegime::Decode, CublasLtRegime::Prefill}) {
        const CublasLtAlgoKey down_key{
            .precision = w.precision,
            .n = cfg.hc_lowrank,
            .k = hc_hidden,
            .regime = regime,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        const CublasLtAlgoKey up_key{
            .precision = w.precision,
            .n = hc_hidden,
            .k = cfg.hc_lowrank,
            .regime = regime,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        if (!executor.cache().contains(down_key)) {
            warp_check(
                executor.prepare_one(
                    pipeline,
                    CublasLtPrepareSpec{
                        .key = down_key,
                        .weight_sample = static_cast<const std::byte*>(w.d_down.ptr),
                        .weight_scale_sample = static_cast<const std::byte*>(w.d_down_scales.ptr),
                    },
                    stream),
                "CublasLtExecutor::prepare_one(hc down)");
        }
        if (!executor.cache().contains(up_key)) {
            warp_check(
                executor.prepare_one(
                    pipeline,
                    CublasLtPrepareSpec{
                        .key = up_key,
                        .weight_sample = static_cast<const std::byte*>(w.d_up.ptr),
                        .weight_scale_sample = static_cast<const std::byte*>(w.d_up_scales.ptr),
                    },
                    stream),
                "CublasLtExecutor::prepare_one(hc up)");
        }
    }
}

[[nodiscard]] uint64_t hc_combine_mix_active_bytes(const hc::HcConfig& cfg, const HcWeightDevice& w,
                                                   int64_t num_tokens, bool with_tap) noexcept {
    const uint64_t stream_bytes = hc::compute_hc_stream_bytes(cfg, num_tokens);
    const uint64_t tok_e_bytes =
        static_cast<uint64_t>(num_tokens) * cfg.hidden_size * sizeof(__nv_bfloat16);
    const uint64_t inj_bytes = static_cast<uint64_t>(num_tokens) * cfg.hc_count * sizeof(float);
    const uint64_t tap_bytes = with_tap ? tok_e_bytes : 0ULL;
    return w.weight_bytes() + (2ULL * stream_bytes) + (2ULL * tok_e_bytes) + (2ULL * inj_bytes) +
           tap_bytes;
}

void benchmark_hc_default_cases(const L1TimingEnv& timing, const ProberRoofline& roofline,
                                CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                                const std::set<std::string>& selected,
                                std::vector<BenchCase>& cases_out) {
    struct Entry {
        const char* id;
        int64_t num_tokens;
    };
    constexpr std::array<Entry, 4U> kEntries = {{
        {"hc_combine_mix_t1", 1LL},
        {"hc_combine_mix_t8", 8LL},
        {"hc_combine_mix_t512", 512LL},
        {"hc_combine_mix_t4096", 4096LL},
    }};

    bool any_wanted = selected.empty();
    for (const Entry& e : kEntries) {
        if (selected.contains(e.id)) {
            any_wanted = true;
            break;
        }
    }
    if (!any_wanted) {
        return;
    }

    hc::HcConfig cfg{};
    warp_check(hc::hc_prepare(cfg), "hc_prepare");
    const HcWeightDevice weights(cfg, CublasLtPrecision::FP8, timing.stream);
    prepare_hc_cublas_keys(cfg, weights, executor, pipeline, timing.stream);

    hc::LayerTapConfig tap_cfg{};
    tap_cfg.num_tap_layers = 1U;
    tap_cfg.prefill_lane_capacity = 4096U;
    hc::LayerTapLayout tap_layout{};
    warp_check(hc::compute_layer_tap_layout(tap_cfg, tap_layout), "compute_layer_tap_layout");
    const ScopedDeviceMem d_tap(tap_layout.total_bytes);
    warp_check(hc::layer_tap_reset_gpu(d_tap.ptr, tap_cfg, 0, 0, timing.stream),
               "layer_tap_reset_gpu");
    auto* const tap_lane = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(d_tap.ptr) +
                                                            tap_layout.prefill_lane_offset);

    for (const Entry& e : kEntries) {
        if (!selected.empty() && !selected.contains(e.id)) {
            continue;
        }
        const int64_t t = e.num_tokens;
        const size_t stream_bytes = hc::compute_hc_stream_bytes(cfg, t);
        hc::HcScratchPlan plan{};
        warp_check(hc::compute_hc_scratch_plan(cfg, t, false, plan, true),
                   "compute_hc_scratch_plan");

        const ScopedDeviceMem d_hyper_in(stream_bytes);
        const ScopedDeviceMem d_hyper_out(stream_bytes);
        const ScopedDeviceMem d_sub(static_cast<size_t>(t) * cfg.hidden_size *
                                    sizeof(__nv_bfloat16));
        const ScopedDeviceMem d_prev_inj(static_cast<size_t>(t) * cfg.hc_count * sizeof(float));
        const ScopedDeviceMem d_block_in(d_sub.bytes);
        const ScopedDeviceMem d_next_inj(d_prev_inj.bytes);
        const ScopedDeviceMem d_scratch(plan.total_bytes);

        fill_bf16_device(static_cast<__nv_bfloat16*>(d_hyper_in.ptr),
                         stream_bytes / sizeof(__nv_bfloat16), -0.5F, 1.0F, 4201U, timing.stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_sub.ptr),
                         static_cast<size_t>(t) * cfg.hidden_size, -0.3F, 0.6F, 4202U,
                         timing.stream);
        const std::vector<float> h_inj(static_cast<size_t>(t) * cfg.hc_count, 0.5F);
        upload_vec(d_prev_inj, h_inj);
        cuda_check(cudaStreamSynchronize(timing.stream), "sync(hc init)");

        hc::HcCombineAndMixParams p{};
        p.hyper_in = static_cast<const __nv_bfloat16*>(d_hyper_in.ptr);
        p.prev_sublayer_out = static_cast<const __nv_bfloat16*>(d_sub.ptr);
        p.prev_injection_weights = static_cast<const float*>(d_prev_inj.ptr);
        p.hyper_out = static_cast<__nv_bfloat16*>(d_hyper_out.ptr);
        p.next_block_input_out = static_cast<__nv_bfloat16*>(d_block_in.ptr);
        p.next_injection_weights_out = static_cast<float*>(d_next_inj.ptr);
        p.tap_lane_base = tap_lane;
        p.tap_lane_capacity = tap_cfg.prefill_lane_capacity;
        p.tap_write_pos = 0U;
        p.num_tokens = t;
        p.next_weights = weights.view();
        p.cfg = cfg;
        p.scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor;
        p.cublas_pipeline = &pipeline;

        const bool flush_l2 = (t <= 8LL);
        CaseTelemetry tap_tel;
        const std::vector<double> tap_ms = measure_timed_case(
            timing, flush_l2,
            [&]() {
                const PdlScope pdl;
                warp_check(hc::hc_combine_and_mix(p, timing.stream), "hc_combine_and_mix");
            },
            tap_tel);

        // Measure tap-disabled baseline for zero-cost LayerTapBuffer verification.
        p.tap_lane_base = nullptr;
        CaseTelemetry notap_tel;
        const std::vector<double> notap_ms = measure_timed_case(
            timing, flush_l2,
            [&]() {
                const PdlScope pdl;
                warp_check(hc::hc_combine_and_mix(p, timing.stream), "hc_combine_and_mix(no_tap)");
            },
            notap_tel);
        merge_case_telemetry(tap_tel, notap_tel);

        const BenchStats tap_ms_s = compute_stats(tap_ms);
        const double notap_p50_us = compute_stats(notap_ms).p50 * 1000.0;
        const uint64_t active = hc_combine_mix_active_bytes(cfg, weights, t, true);

        BenchCase bc =
            make_l1_bench_case(kSuiteName, e.id, "hc_combine_mix_latency", "us", "lower_is_better",
                               compute_stats(ms_to_us(tap_ms)), tap_tel,
                               compute_bw_mbu_pct(active, tap_ms_s.p50, roofline));
        bc.extras.emplace("num_tokens", static_cast<uint64_t>(t));
        bc.extras.emplace("weight_precision", std::string("fp8"));
        bc.extras.emplace("no_tap_p50_us", notap_p50_us);
        bc.extras.emplace("tap_overhead_us", (tap_ms_s.p50 * 1000.0) - notap_p50_us);
        cases_out.push_back(std::move(bc));
    }
}

// ============================================================================
// Section 3: PLE IQ4_NL_ROW + liburing O_DIRECT Benchmarks (Locked Winners)
// ============================================================================

struct PleBackingInfo {
    std::string file_path;
    uint64_t section_offset = 0ULL;
    uint64_t row_count = 0ULL;
    bool owns_temp_file = false;

    PleBackingInfo() = default;
    ~PleBackingInfo() noexcept { cleanup(); }
    PleBackingInfo(const PleBackingInfo&) = delete;
    PleBackingInfo& operator=(const PleBackingInfo&) = delete;
    PleBackingInfo(PleBackingInfo&& other) noexcept
        : file_path(std::move(other.file_path)), section_offset(other.section_offset),
          row_count(other.row_count), owns_temp_file(other.owns_temp_file) {
        other.owns_temp_file = false;
    }
    PleBackingInfo& operator=(PleBackingInfo&&) = delete;

  private:
    void cleanup() noexcept {
        if (owns_temp_file && !file_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(file_path, ec);
            owns_temp_file = false;
        }
    }
};

[[nodiscard]] std::filesystem::path
pick_odirect_temp_dir(const std::filesystem::path& preferred_dir) {
    std::vector<std::filesystem::path> candidates;
    if (!preferred_dir.empty()) {
        candidates.push_back(preferred_dir);
    }
    candidates.emplace_back("/var/tmp");
    candidates.emplace_back("/tmp");
    for (const std::filesystem::path& dir : candidates) {
        const std::filesystem::path probe =
            dir / std::format(".warp_odirect_probe_{}.tmp", static_cast<long>(::getpid()));
        const int fd = ::open(probe.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
        if (fd >= 0) {
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(probe, ec);
            return dir;
        }
    }
    return std::filesystem::path("/tmp");
}

[[nodiscard]] PleBackingInfo create_temp_ple_backing(uint64_t total_bytes, const char* suffix,
                                                     const std::filesystem::path& dir) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path =
        dir /
        std::format("warp_bench_ple_{}_{}_{}.bin", static_cast<long>(::getpid()), now_ns, suffix);

    // Build a 4 MiB aligned PagePacked56Per4K chunk of valid IQ4_NL_ROW rows (finite FP16 scales).
    constexpr size_t kChunkBytes = 4ULL * kMiB;
    std::vector<uint8_t> chunk(kChunkBytes, 0U);
    uint32_t rng = 0x51A7F00DU;
    auto write_row = [&](uint8_t* dst, uint32_t idx) {
        for (uint32_t b = 0U; b < ple::kPleBlocksPerRow; ++b) {
            uint8_t* const blk = dst + (b * ple::kPleBlockBytes);
            const float sc = (((idx + b) & 1U) != 0U) ? -0.015625F : 0.015625F;
            const __half h = __float2half_rn(sc);
            uint16_t raw = 0U;
            std::memcpy(&raw, &h, sizeof(raw));
            blk[0] = static_cast<uint8_t>(raw & 0xFFU);
            blk[1] = static_cast<uint8_t>((raw >> 8U) & 0xFFU);
            for (uint32_t j = 0U; j < ple::kPleBlockNibbleBytes; ++j) {
                blk[ple::kPleBlockNibblesOffsetBytes + j] =
                    static_cast<uint8_t>(next_xorshift32(rng) & 0xFFU);
            }
        }
    };

    const size_t pages = kChunkBytes / ple::kPlePageBytes;
    for (size_t pg = 0U; pg < pages; ++pg) {
        uint8_t* const page_ptr = chunk.data() + (pg * ple::kPlePageBytes);
        for (uint32_t slot = 0U; slot < ple::kPlePagePackedRowsPer4K; ++slot) {
            write_row(page_ptr + (slot * ple::kPleRowBytes),
                      static_cast<uint32_t>((pg * ple::kPlePagePackedRowsPer4K) + slot));
        }
    }

    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) {
        throw BenchError(
            std::format("failed to create temporary PLE backing file '{}'", path.string()));
    }
    uint64_t remaining = total_bytes;
    while (remaining > 0ULL) {
        const size_t to_write = static_cast<size_t>(std::min<uint64_t>(remaining, kChunkBytes));
        const ssize_t written = ::write(fd, chunk.data(), to_write);
        if (written != static_cast<ssize_t>(to_write)) {
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(path, ec);
            throw BenchError("short write while creating temporary PLE backing file");
        }
        remaining -= static_cast<uint64_t>(written);
    }
    (void)::fsync(fd);
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
    ::close(fd);

    PleBackingInfo info{};
    info.file_path = path.string();
    info.section_offset = 0ULL;
    info.row_count = (total_bytes / ple::kPlePageBytes) * ple::kPlePagePackedRowsPer4K;
    info.owns_temp_file = true;
    return info;
}

[[nodiscard]] PleBackingInfo open_ple_backing_from_warp(const std::string& file_path) {
    auto opened = WarpFile::open(std::filesystem::path(file_path));
    if (!opened.ok()) {
        throw BenchError(
            std::format("failed to open .warp file '{}': {}", file_path, opened.error));
    }
    const WarpFile& wf = *opened.value;
    const SectionEntry* ple_sec = wf.find_section("ple");
    if (ple_sec == nullptr || ple_sec->size == 0ULL) {
        throw BenchError(
            std::format("file '{}' does not contain a non-empty 'ple' section", file_path));
    }

    PleBackingInfo info{};
    info.file_path = file_path;
    info.section_offset = ple_sec->offset;
    info.row_count = (ple_sec->size / ple::kPlePageBytes) * ple::kPlePagePackedRowsPer4K;
    info.owns_temp_file = false;

    if (wf.find_section("meta") != nullptr) {
        if (auto meta_text = wf.read_section_text("meta"); meta_text.ok()) {
            const nlohmann::json meta = nlohmann::json::parse(*meta_text.value, nullptr, false);
            if (!meta.is_discarded() && meta.contains("ple") && meta["ple"].is_object()) {
                const auto& ple_obj = meta["ple"];
                if (ple_obj.contains("ple_layout") && ple_obj["ple_layout"].is_string() &&
                    ple_obj["ple_layout"].get<std::string>() != kWarpPleDiskLayout) {
                    throw BenchError(std::format("unsupported PLE layout '{}' (expected '{}')",
                                                 ple_obj["ple_layout"].get<std::string>(),
                                                 kWarpPleDiskLayout));
                }
                if (ple_obj.contains("row_count") && ple_obj["row_count"].is_number_unsigned()) {
                    info.row_count = ple_obj["row_count"].get<uint64_t>();
                }
            }
        }
    }
    return info;
}

// Generates a realistic Zipf(s=1.07) n-gram row-ID trace mapped into [0, row_count).
[[nodiscard]] std::vector<uint64_t> build_zipf_ple_row_trace(uint64_t row_count,
                                                             uint32_t num_tokens, uint32_t seed) {
    ple::PleConfig cfg{};
    ple::PleNGramHasher hasher;
    warp_check(hasher.init(cfg), "PleNGramHasher::init");
    const uint32_t heads = hasher.num_heads();

    std::vector<double> cdf(kPleZipfVocabTokens);
    double sum = 0.0;
    for (uint32_t i = 0U; i < kPleZipfVocabTokens; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1U), 1.07);
        cdf[i] = sum;
    }
    for (double& v : cdf) {
        v /= sum;
    }

    uint32_t rng = seed;
    std::vector<int64_t> tokens(num_tokens);
    for (uint32_t t = 0U; t < num_tokens; ++t) {
        const double u = static_cast<double>(next_xorshift32(rng)) / 4294967296.0;
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        const auto rank = static_cast<int64_t>(
            std::min<size_t>(static_cast<size_t>(it - cdf.begin()), kPleZipfVocabTokens - 1U));
        tokens[t] = 100LL + rank;
    }

    std::vector<uint64_t> rows(static_cast<size_t>(num_tokens) * heads);
    ple::PleNGramSlotState state = ple::PleNGramSlotState::initial(cfg.eos_token_id);
    ple::PleNGramSlotState next_state{};
    warp_check(hasher.hash_tokens(tokens.data(), tokens.size(), state, rows.data(), &next_state),
               "PleNGramHasher::hash_tokens");
    for (uint64_t& r : rows) {
        r %= row_count;
    }
    return rows;
}

// Generates strictly non-repeating uncached row IDs spread across the 4 KiB pages.
[[nodiscard]] std::vector<uint64_t> build_cold_ple_row_trace(uint64_t row_count, size_t total_rows,
                                                             uint64_t stride) {
    std::vector<uint64_t> rows(total_rows);
    uint64_t cur = 56ULL;
    for (size_t i = 0U; i < total_rows; ++i) {
        rows[i] = cur % row_count;
        cur += stride;
    }
    return rows;
}

void prepare_ple_cublas_keys(const ple::PleConfig& cfg, const ScopedDeviceMem& d_w_key,
                             const ScopedDeviceMem& d_w_val, CublasLtExecutor& executor,
                             CublasLtPipelineState& pipeline, cudaStream_t stream) {
    const uint64_t h_dim = static_cast<uint64_t>(cfg.hc_count) * cfg.hidden_size;
    for (const CublasLtRegime regime : {CublasLtRegime::Decode, CublasLtRegime::Prefill}) {
        const CublasLtAlgoKey key_k{
            .precision = CublasLtPrecision::BF16,
            .n = h_dim,
            .k = cfg.ple_embed_dim,
            .regime = regime,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        const CublasLtAlgoKey val_k{
            .precision = CublasLtPrecision::BF16,
            .n = cfg.hidden_size,
            .k = cfg.ple_embed_dim,
            .regime = regime,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        if (!executor.cache().contains(key_k)) {
            warp_check(executor.prepare_one(
                           pipeline,
                           CublasLtPrepareSpec{
                               .key = key_k,
                               .weight_sample = static_cast<const std::byte*>(d_w_key.ptr),
                           },
                           stream),
                       "CublasLtExecutor::prepare_one(ple key)");
        }
        if (!executor.cache().contains(val_k)) {
            warp_check(executor.prepare_one(
                           pipeline,
                           CublasLtPrepareSpec{
                               .key = val_k,
                               .weight_sample = static_cast<const std::byte*>(d_w_val.ptr),
                           },
                           stream),
                       "CublasLtExecutor::prepare_one(ple val)");
        }
    }
}

struct PleGpuLayerFixture {
    ple::PleConfig cfg{};
    ScopedDeviceMem d_w_key;
    ScopedDeviceMem d_w_val;
    ScopedDeviceMem d_norm_key;
    ScopedDeviceMem d_norm_query;
    ScopedDeviceMem d_norm_conv;
    ScopedDeviceMem d_conv_w;
    ScopedDeviceMem d_hidden_in;
    ScopedDeviceMem d_hidden_out;
    ScopedDeviceMem d_conv_state;
    ScopedDeviceMem d_conv_state_ptrs;
    ScopedDeviceMem d_scratch;
    ScopedDeviceMem d_sim_sink;
    ScopedDeviceMem d_abort_obs;

    PleGpuLayerFixture(int32_t max_tokens, CublasLtExecutor& executor,
                       CublasLtPipelineState& pipeline, cudaStream_t stream) {
        warp_check(ple::ple_prepare(cfg), "ple_prepare");
        const size_t h_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size;
        const size_t e_dim = cfg.hidden_size;
        const size_t state_elems = h_dim * ple::short_conv_state_len(cfg);

        d_w_key = ScopedDeviceMem(h_dim * cfg.ple_embed_dim * sizeof(__nv_bfloat16));
        d_w_val = ScopedDeviceMem(e_dim * cfg.ple_embed_dim * sizeof(__nv_bfloat16));
        d_norm_key = ScopedDeviceMem(h_dim * sizeof(__nv_bfloat16));
        d_norm_query = ScopedDeviceMem(h_dim * sizeof(__nv_bfloat16));
        d_norm_conv = ScopedDeviceMem(h_dim * sizeof(__nv_bfloat16));
        d_conv_w = ScopedDeviceMem(h_dim * cfg.ple_conv_kernel_size * sizeof(__nv_bfloat16));
        d_hidden_in =
            ScopedDeviceMem(static_cast<size_t>(max_tokens) * h_dim * sizeof(__nv_bfloat16));
        d_hidden_out = ScopedDeviceMem(d_hidden_in.bytes);
        d_conv_state = ScopedDeviceMem(state_elems * sizeof(__nv_bfloat16));
        d_conv_state_ptrs = ScopedDeviceMem(sizeof(__nv_bfloat16*));
        d_sim_sink = ScopedDeviceMem(sizeof(uint64_t));
        d_abort_obs = ScopedDeviceMem(sizeof(uint32_t));

        fill_bf16_device(static_cast<__nv_bfloat16*>(d_w_key.ptr), h_dim * cfg.ple_embed_dim,
                         -0.04F, 0.08F, 5101U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_w_val.ptr), e_dim * cfg.ple_embed_dim,
                         -0.04F, 0.08F, 5102U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_norm_key.ptr), h_dim, -0.2F, 0.4F, 5103U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_norm_query.ptr), h_dim, -0.2F, 0.4F, 5104U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_norm_conv.ptr), h_dim, -0.2F, 0.4F, 5105U,
                         stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_conv_w.ptr),
                         h_dim * cfg.ple_conv_kernel_size, -0.2F, 0.4F, 5106U, stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_hidden_in.ptr),
                         static_cast<size_t>(max_tokens) * h_dim, -0.5F, 1.0F, 5107U, stream);
        cuda_check(cudaMemsetAsync(d_conv_state.ptr, 0, d_conv_state.bytes, stream),
                   "memset(ple conv state)");
        cuda_check(cudaMemsetAsync(d_abort_obs.ptr, 0, d_abort_obs.bytes, stream),
                   "memset(ple abort obs)");

        auto* const state_ptr = static_cast<__nv_bfloat16*>(d_conv_state.ptr);
        cuda_check(cudaMemcpy(d_conv_state_ptrs.ptr, &state_ptr, sizeof(state_ptr),
                              cudaMemcpyHostToDevice),
                   "memcpy(ple state ptr)");

        ple::PleScratchPlan plan{};
        warp_check(ple::compute_ple_scratch_plan(cfg, static_cast<uint32_t>(max_tokens), plan),
                   "compute_ple_scratch_plan");
        d_scratch = ScopedDeviceMem(plan.total_bytes);
        prepare_ple_cublas_keys(cfg, d_w_key, d_w_val, executor, pipeline, stream);
        cuda_check(cudaStreamSynchronize(stream), "sync(ple gpu fixture)");
    }

    [[nodiscard]] ple::PleLayerParams make_params(const uint8_t* d_packed_rows, int32_t num_tokens,
                                                  CublasLtExecutor& executor,
                                                  CublasLtPipelineState& pipeline) const noexcept {
        ple::PleLayerParams p{};
        p.d_hidden_states = static_cast<const __nv_bfloat16*>(d_hidden_in.ptr);
        p.d_hidden_out = static_cast<__nv_bfloat16*>(d_hidden_out.ptr);
        p.residual_add = true;
        p.d_packed_rows = d_packed_rows;
        p.d_conv_state_ptrs = static_cast<__nv_bfloat16* const*>(d_conv_state_ptrs.ptr);
        p.batch_size = 1;
        p.seq_len = num_tokens;
        p.total_tokens = num_tokens;
        p.mutate_conv_state = true;
        p.d_scratch = d_scratch.ptr;
        p.scratch_bytes = d_scratch.bytes;
        p.cublas_executor = &executor;
        p.cublas_pipeline = &pipeline;
        p.weights.key_proj_bf16 = static_cast<const __nv_bfloat16*>(d_w_key.ptr);
        p.weights.value_proj_bf16 = static_cast<const __nv_bfloat16*>(d_w_val.ptr);
        p.weights.proj_precision = CublasLtPrecision::BF16;
        p.weights.norm_key_w = static_cast<const __nv_bfloat16*>(d_norm_key.ptr);
        p.weights.norm_query_w = static_cast<const __nv_bfloat16*>(d_norm_query.ptr);
        p.weights.norm_conv_w = static_cast<const __nv_bfloat16*>(d_norm_conv.ptr);
        p.weights.conv1d_w = static_cast<const __nv_bfloat16*>(d_conv_w.ptr);
        p.cfg = cfg;
        return p;
    }
};

struct MappedPinnedPleStaging {
    PinnedHostMemory::CudaPinned staging;
    PinnedHostMemory::CudaPinned sync_flag;
    uint8_t* h_staging = nullptr;
    const uint8_t* d_staging = nullptr;
    std::atomic<uint32_t>* h_sync_flag = nullptr;
    const uint32_t* d_sync_flag = nullptr;

    MappedPinnedPleStaging(const GpuBenchContext& ctx, size_t max_rows) {
        PinnedHostMemory& mgr = PinnedHostMemory::global(ctx.probe_res.max_pinned_ram_budget_bytes);
        const size_t stg_bytes = (max_rows * ple::kPleRowBytes) + ple::kPlePageBytes;
        auto stg_res = mgr.reserve_unregistered(stg_bytes);
        if (!stg_res.ok()) {
            throw BenchError("PinnedHostMemory::reserve_unregistered(ple staging): " +
                             stg_res.error);
        }
        staging = std::move(*stg_res.block);
        if (const auto reg = staging.pin_with_cuda(HostRegisterMode::PortableMapped); !reg.ok()) {
            throw BenchError("CudaPinned::pin_with_cuda(ple staging): " + reg.error);
        }
        h_staging = reinterpret_cast<uint8_t*>(staging.data());
        d_staging = static_cast<const uint8_t*>(staging.device_ptr());

        auto flg_res = mgr.reserve_unregistered(ple::kPlePinnedSyncFlagBytes);
        if (!flg_res.ok()) {
            throw BenchError("PinnedHostMemory::reserve_unregistered(ple flag): " + flg_res.error);
        }
        sync_flag = std::move(*flg_res.block);
        if (const auto reg = sync_flag.pin_with_cuda(HostRegisterMode::PortableMapped); !reg.ok()) {
            throw BenchError("CudaPinned::pin_with_cuda(ple flag): " + reg.error);
        }
        h_sync_flag = new (sync_flag.data()) std::atomic<uint32_t>(0U);
        d_sync_flag = static_cast<const uint32_t*>(sync_flag.device_ptr());
    }
};

void run_ple_iouring_case(const L1TimingEnv& timing, const PleBackingInfo& backing,
                          const std::string& id, uint32_t num_tokens, bool run_warm_zipf,
                          std::vector<BenchCase>& cases_out) {
    const uint32_t heads = ple::ple_ngram_heads(ple::PleConfig{});
    const size_t batch_rows = static_cast<size_t>(num_tokens) * heads;

    // Verify 0 B of PLE table resident in VRAM!
    size_t vram_free_before = 0U;
    size_t vram_total = 0U;
    cuda_check(cudaMemGetInfo(&vram_free_before, &vram_total), "cudaMemGetInfo(ple before)");

    ple::PleRowCache row_cache;
    if (run_warm_zipf) {
        warp_check(row_cache.init(ple::kPleRowCachePayloadRows), "PleRowCache::init");
    }

    ple::PleIoUringConfig io_cfg{};
    io_cfg.file_path = backing.file_path;
    io_cfg.section_file_offset = backing.section_offset;
    io_cfg.row_count = backing.row_count;
    io_cfg.queue_depth = ple::kPleDefaultQueueDepth;
    io_cfg.keepalive_interval_ms = 0U;

    ple::PleIoUringEngine engine;
    warp_check(engine.open(io_cfg, nullptr), "PleIoUringEngine::open(cold)");

    std::vector<uint8_t> dst(batch_rows * ple::kPleRowBytes, 0U);

    size_t vram_free_after = 0U;
    cuda_check(cudaMemGetInfo(&vram_free_after, &vram_total), "cudaMemGetInfo(ple after)");
    const uint64_t ple_table_vram_bytes =
        (vram_free_before > vram_free_after) ? (vram_free_before - vram_free_after) : 0ULL;
    if (ple_table_vram_bytes != 0ULL) {
        throw BenchError(std::format("PLE table unexpectedly consumed {} B of VRAM (must be 0 B)",
                                     ple_table_vram_bytes));
    }

    const size_t total_cold_rows = static_cast<size_t>(timing.warmup + timing.iters) * batch_rows;
    const std::vector<uint64_t> cold_ids =
        build_cold_ple_row_trace(backing.row_count, total_cold_rows, 73ULL);

    BenchSampleWindow window(timing.ctx);
    for (int i = 0; i < timing.warmup; ++i) {
        const uint64_t* batch = cold_ids.data() + (static_cast<size_t>(i) * batch_rows);
        warp_check(engine.fetch_rows(batch, batch_rows, dst.data()), "PleIoUringEngine(warmup)");
    }

    std::vector<double> cold_us;
    cold_us.reserve(static_cast<size_t>(timing.iters));
    for (int i = 0; i < timing.iters; ++i) {
        const uint64_t* batch =
            cold_ids.data() + (static_cast<size_t>(timing.warmup + i) * batch_rows);
        const auto t0 = std::chrono::steady_clock::now();
        warp_check(engine.fetch_rows(batch, batch_rows, dst.data()), "PleIoUringEngine(cold)");
        const auto t1 = std::chrono::steady_clock::now();
        cold_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    const ple::PleIoStats cold_stats = engine.stats();
    const bool used_direct = engine.is_direct_io();
    const bool used_pread_fallback = engine.is_pread_fallback();
    engine.close();

    double warm_p50_us = 0.0;
    double warm_p99_us = 0.0;
    double hit_rate_pct = 0.0;
    if (run_warm_zipf) {
        warp_check(engine.open(io_cfg, &row_cache), "PleIoUringEngine::open(warm)");
        const uint32_t total_zipf_tokens =
            kPleWarmupTokens + (static_cast<uint32_t>(timing.iters) * num_tokens);
        const std::vector<uint64_t> zipf_ids =
            build_zipf_ple_row_trace(backing.row_count, total_zipf_tokens, 6101U);

        // Prime Way8 RowCache with kPleWarmupTokens Zipf tokens in batches of 64 tokens.
        const size_t prime_rows = static_cast<size_t>(kPleWarmupTokens) * heads;
        const size_t prime_chunk = 64U * heads;
        std::vector<uint8_t> prime_dst(prime_chunk * ple::kPleRowBytes, 0U);
        for (size_t off = 0U; off < prime_rows; off += prime_chunk) {
            const size_t n = std::min(prime_chunk, prime_rows - off);
            warp_check(engine.fetch_rows(zipf_ids.data() + off, n, prime_dst.data()),
                       "PleIoUringEngine(prime)");
        }

        const ple::PleRowCacheStats before_rc = row_cache.stats();
        std::vector<double> warm_us;
        warm_us.reserve(static_cast<size_t>(timing.iters));
        for (int i = 0; i < timing.iters; ++i) {
            const uint64_t* batch =
                zipf_ids.data() + prime_rows + (static_cast<size_t>(i) * batch_rows);
            const auto t0 = std::chrono::steady_clock::now();
            warp_check(engine.fetch_rows(batch, batch_rows, dst.data()), "PleIoUringEngine(warm)");
            const auto t1 = std::chrono::steady_clock::now();
            warm_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        const ple::PleRowCacheStats after_rc = row_cache.stats();
        const uint64_t delta_hits = after_rc.hits - before_rc.hits;
        const uint64_t delta_misses = after_rc.misses - before_rc.misses;
        const uint64_t delta_total = delta_hits + delta_misses;
        hit_rate_pct =
            (delta_total > 0ULL)
                ? (100.0 * static_cast<double>(delta_hits) / static_cast<double>(delta_total))
                : 0.0;
        const BenchStats warm_s = compute_stats(warm_us);
        warm_p50_us = warm_s.p50;
        warm_p99_us = warm_s.p99;
        engine.close();
    }

    const CaseTelemetry tel = window.finish();
    const BenchStats cold_s = compute_stats(cold_us);
    BenchCase bc = make_l1_bench_case(kSuiteName, id, "ple_iouring_cold_latency", "us",
                                      "lower_is_better", cold_s, tel);
    bc.extras.emplace("disk_layout", std::string(kWarpPleDiskLayout));
    bc.extras.emplace("num_tokens", static_cast<uint64_t>(num_tokens));
    bc.extras.emplace("batch_rows", static_cast<uint64_t>(batch_rows));
    bc.extras.emplace("direct_io", static_cast<uint64_t>(used_direct ? 1ULL : 0ULL));
    bc.extras.emplace("pread_fallback", static_cast<uint64_t>(used_pread_fallback ? 1ULL : 0ULL));
    bc.extras.emplace("disk_reads_issued", cold_stats.disk_reads_issued);
    bc.extras.emplace("ple_table_vram_bytes", ple_table_vram_bytes);
    if (run_warm_zipf) {
        bc.extras.emplace("warm_p50_us", warm_p50_us);
        bc.extras.emplace("warm_p99_us", warm_p99_us);
        bc.extras.emplace("cache_hit_rate_pct", hit_rate_pct);
        bc.extras.emplace("row_cache_ram_mib",
                          static_cast<double>(row_cache.total_ram_bytes()) / kBytesPerMib);
    }
    cases_out.push_back(std::move(bc));
}

void run_ple_aspm_idle_case(const L1TimingEnv& timing, const PleBackingInfo& backing,
                            const std::string& id, uint32_t keepalive_ms,
                            std::vector<BenchCase>& cases_out) {
    const uint32_t heads = ple::ple_ngram_heads(ple::PleConfig{});
    const size_t batch_rows = heads; // NT = 1 (16 rows)

    ple::PleIoUringConfig io_cfg{};
    io_cfg.file_path = backing.file_path;
    io_cfg.section_file_offset = backing.section_offset;
    io_cfg.row_count = backing.row_count;
    io_cfg.queue_depth = ple::kPleDefaultQueueDepth;
    io_cfg.keepalive_interval_ms = keepalive_ms;

    ple::PleIoWorker worker;
    warp_check(worker.open(io_cfg), "PleIoWorker::open(aspm)");

    std::vector<uint8_t> dst(batch_rows * ple::kPleRowBytes, 0U);
    std::atomic<uint32_t> sync_flag{0U};
    const std::vector<uint64_t> cold_ids = build_cold_ple_row_trace(
        backing.row_count, static_cast<size_t>(kAspmIdleIters + 2) * batch_rows, 97ULL);

    for (int w = 0; w < 2; ++w) {
        uint64_t job_id = 0ULL;
        const std::span<const uint64_t> row_span(
            cold_ids.data() + (static_cast<size_t>(w) * batch_rows), batch_rows);
        warp_check(worker.submit_async(row_span, dst.data(), &sync_flag,
                                       static_cast<uint32_t>(w + 1), &job_id),
                   "PleIoWorker::submit_async(aspm warmup)");
        warp_check(worker.wait_job(job_id), "PleIoWorker::wait_job(aspm warmup)");
    }

    BenchSampleWindow window(timing.ctx);
    std::vector<double> us_samples;
    us_samples.reserve(static_cast<size_t>(kAspmIdleIters));
    for (int i = 0; i < kAspmIdleIters; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kAspmIdlePauseMs));
        uint64_t job_id = 0ULL;
        const std::span<const uint64_t> row_span(
            cold_ids.data() + (static_cast<size_t>(i + 2) * batch_rows), batch_rows);
        const auto t0 = std::chrono::steady_clock::now();
        warp_check(worker.submit_async(row_span, dst.data(), &sync_flag,
                                       static_cast<uint32_t>(i + 3), &job_id),
                   "PleIoWorker::submit_async(aspm)");
        warp_check(worker.wait_job(job_id), "PleIoWorker::wait_job(aspm)");
        const auto t1 = std::chrono::steady_clock::now();
        us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    const ple::PleIoStats st = worker.stats();
    worker.close();

    const CaseTelemetry tel = window.finish();
    BenchCase bc = make_l1_bench_case(kSuiteName, id, "ple_aspm_post_idle_latency", "us",
                                      "lower_is_better", compute_stats(us_samples), tel);
    bc.extras.emplace("idle_pause_ms", static_cast<uint64_t>(kAspmIdlePauseMs));
    bc.extras.emplace("keepalive_interval_ms", static_cast<uint64_t>(keepalive_ms));
    bc.extras.emplace("keepalive_pulses", st.keepalive_pulses);
    bc.extras.emplace("ple_table_vram_bytes", uint64_t{0ULL});
    cases_out.push_back(std::move(bc));
}

void run_ple_overlap_case(const L1TimingEnv& timing, const PleBackingInfo& backing,
                          const PleGpuLayerFixture& gpu_fix, MappedPinnedPleStaging& pinned,
                          CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                          const std::string& id, int32_t num_tokens,
                          std::vector<BenchCase>& cases_out) {
    const uint32_t heads = ple::ple_ngram_heads(gpu_fix.cfg);
    const size_t batch_rows = static_cast<size_t>(num_tokens) * heads;

    ple::PleIoUringConfig io_cfg{};
    io_cfg.file_path = backing.file_path;
    io_cfg.section_file_offset = backing.section_offset;
    io_cfg.row_count = backing.row_count;
    io_cfg.queue_depth = ple::kPleDefaultQueueDepth;
    io_cfg.keepalive_interval_ms = 0U;

    ple::PleIoWorker worker;
    warp_check(worker.open(io_cfg), "PleIoWorker::open(overlap)");

    const size_t total_rows = static_cast<size_t>(timing.warmup + timing.iters) * batch_rows;
    const std::vector<uint64_t> cold_ids =
        build_cold_ple_row_trace(backing.row_count, total_rows, 83ULL);
    const uint64_t sm_mhz =
        (timing.ctx.probe_res.sm_clock_mhz > 0U) ? timing.ctx.probe_res.sm_clock_mhz : 2500ULL;
    const uint64_t target_cycles = static_cast<uint64_t>(kSimLayer0TargetUs * sm_mhz);

    const ScopedCudaEvent ev_start;
    const ScopedCudaEvent ev_after_l0;
    const ScopedCudaEvent ev_after_wait;
    const ScopedCudaEvent ev_end;

    const ple::PleLayerParams layer_p =
        gpu_fix.make_params(pinned.d_staging, num_tokens, executor, pipeline);

    auto run_step = [&](size_t iter_idx, uint32_t seq, double& l0_us_out, double& stall_us_out,
                        double& ple_gpu_us_out) {
        const std::span<const uint64_t> row_span(cold_ids.data() + (iter_idx * batch_rows),
                                                 batch_rows);
        uint64_t job_id = 0ULL;
        warp_check(
            worker.submit_async(row_span, pinned.h_staging, pinned.h_sync_flag, seq, &job_id),
            "PleIoWorker::submit_async(overlap)");

        cuda_check(cudaEventRecord(ev_start.event, timing.stream), "ev_start");
        ple_sim_layer0_compute_kernel<<<1U, 1U, 0U, timing.stream>>>(
            static_cast<uint64_t*>(gpu_fix.d_sim_sink.ptr), target_cycles);
        cuda_check(cudaGetLastError(), "ple_sim_layer0_compute_kernel");
        cuda_check(cudaEventRecord(ev_after_l0.event, timing.stream), "ev_after_l0");
        if (const cudaError_t q_err = cudaStreamQuery(timing.stream);
            q_err != cudaSuccess && q_err != cudaErrorNotReady) {
            cuda_check(q_err, "cudaStreamQuery(flush l0)");
        }

        const ple::PleSyncWaitParams wp{
            .d_pinned_sync_flag = pinned.d_sync_flag,
            .expected_seq = seq,
            .d_abort_observed = static_cast<uint32_t*>(gpu_fix.d_abort_obs.ptr),
        };
        {
            const PdlScope pdl;
            warp_check(ple::ple_wait_pinned_flag(wp, timing.stream), "ple_wait_pinned_flag");
            cuda_check(cudaEventRecord(ev_after_wait.event, timing.stream), "ev_after_wait");
            warp_check(ple::ple_layer_forward(layer_p, timing.stream), "ple_layer_forward");
        }
        cuda_check(cudaEventRecord(ev_end.event, timing.stream), "ev_end");
        cuda_check(cudaEventSynchronize(ev_end.event), "cudaEventSynchronize(ev_end)");
        warp_check(worker.wait_job(job_id), "PleIoWorker::wait_job(overlap)");

        float l0_ms = 0.0F;
        float stall_ms = 0.0F;
        float ple_ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&l0_ms, ev_start.event, ev_after_l0.event), "elapsed l0");
        cuda_check(cudaEventElapsedTime(&stall_ms, ev_after_l0.event, ev_after_wait.event),
                   "elapsed stall");
        cuda_check(cudaEventElapsedTime(&ple_ms, ev_after_wait.event, ev_end.event), "elapsed ple");
        l0_us_out = static_cast<double>(l0_ms) * 1000.0;
        stall_us_out = static_cast<double>(stall_ms) * 1000.0;
        ple_gpu_us_out = static_cast<double>(ple_ms) * 1000.0;
    };

    pinned.h_sync_flag->store(0U, std::memory_order_release);
    uint32_t seq = 1U;
    double dummy_l0 = 0.0;
    double dummy_st = 0.0;
    double dummy_ple = 0.0;
    for (int i = 0; i < timing.warmup; ++i) {
        run_step(static_cast<size_t>(i), seq++, dummy_l0, dummy_st, dummy_ple);
    }

    BenchSampleWindow window(timing.ctx);
    std::vector<double> wait_plus_ple_us;
    std::vector<double> l0_us_vec;
    std::vector<double> stall_us_vec;
    std::vector<double> ple_gpu_us_vec;
    wait_plus_ple_us.reserve(static_cast<size_t>(timing.iters));
    l0_us_vec.reserve(static_cast<size_t>(timing.iters));
    stall_us_vec.reserve(static_cast<size_t>(timing.iters));
    ple_gpu_us_vec.reserve(static_cast<size_t>(timing.iters));

    for (int i = 0; i < timing.iters; ++i) {
        double l0_us = 0.0;
        double stall_us = 0.0;
        double ple_gpu_us = 0.0;
        run_step(static_cast<size_t>(timing.warmup + i), seq++, l0_us, stall_us, ple_gpu_us);
        l0_us_vec.push_back(l0_us);
        stall_us_vec.push_back(stall_us);
        ple_gpu_us_vec.push_back(ple_gpu_us);
        wait_plus_ple_us.push_back(stall_us + ple_gpu_us);
        if (i == 0 || (i + 1) == timing.iters) {
            window.sample_peak();
        }
    }
    worker.close();

    const CaseTelemetry tel = window.finish();
    const double l0_p50 = compute_stats(l0_us_vec).p50;
    const double stall_p50 = compute_stats(stall_us_vec).p50;
    const double ple_p50 = compute_stats(ple_gpu_us_vec).p50;
    const double denom = l0_p50 + stall_p50 + ple_p50;
    const double stall_pct = (denom > 0.0) ? (100.0 * stall_p50 / denom) : 0.0;

    BenchCase bc = make_l1_bench_case(kSuiteName, id, "ple_overlap_wait_plus_gpu_latency", "us",
                                      "lower_is_better", compute_stats(wait_plus_ple_us), tel);
    bc.extras.emplace("num_tokens", static_cast<uint64_t>(num_tokens));
    bc.extras.emplace("layer0_compute_p50_us", l0_p50);
    bc.extras.emplace("gpu_stall_p50_us", stall_p50);
    bc.extras.emplace("gpu_stall_pct", stall_pct);
    bc.extras.emplace("ple_layer_gpu_p50_us", ple_p50);
    bc.extras.emplace("ple_table_vram_bytes", uint64_t{0ULL});
    cases_out.push_back(std::move(bc));
}

void benchmark_ple_default_cases(const L1TimingEnv& timing, const std::string& file_path,
                                 CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                                 const std::set<std::string>& selected,
                                 std::vector<BenchCase>& cases_out) {
    const bool want_nt1 = selected.empty() || selected.contains("ple_iouring_nt1");
    const bool want_nt8 = selected.empty() || selected.contains("ple_iouring_nt8");
    const bool want_m512 = selected.empty() || selected.contains("ple_iouring_m512");
    const bool want_aspm = selected.empty() || selected.contains("ple_aspm_30ms");
    const bool want_ov1 = selected.empty() || selected.contains("ple_overlap_nt1");
    const bool want_ov8 = selected.empty() || selected.contains("ple_overlap_nt8");
    if (!want_nt1 && !want_nt8 && !want_m512 && !want_aspm && !want_ov1 && !want_ov8) {
        return;
    }

    const PleBackingInfo backing =
        file_path.empty()
            ? create_temp_ple_backing(kTempPleBackingBytes, "default", pick_odirect_temp_dir({}))
            : open_ple_backing_from_warp(file_path);

    if (want_nt1) {
        run_ple_iouring_case(timing, backing, "ple_iouring_nt1", 1U, true, cases_out);
    }
    if (want_nt8) {
        run_ple_iouring_case(timing, backing, "ple_iouring_nt8", 8U, true, cases_out);
    }
    if (want_m512) {
        run_ple_iouring_case(timing, backing, "ple_iouring_m512", 512U, false, cases_out);
    }
    if (want_aspm) {
        run_ple_aspm_idle_case(timing, backing, "ple_aspm_30ms",
                               ple::kPleDefaultKeepAliveIntervalMs, cases_out);
    }
    if (want_ov1 || want_ov8) {
        const PleGpuLayerFixture gpu_fix(8, executor, pipeline, timing.stream);
        MappedPinnedPleStaging pinned(timing.ctx, 8U * ple::ple_ngram_heads(gpu_fix.cfg));
        if (want_ov1) {
            run_ple_overlap_case(timing, backing, gpu_fix, pinned, executor, pipeline,
                                 "ple_overlap_nt1", 1, cases_out);
        }
        if (want_ov8) {
            run_ple_overlap_case(timing, backing, gpu_fix, pinned, executor, pipeline,
                                 "ple_overlap_nt8", 8, cases_out);
        }
    }
}

} // namespace

BenchResult run_qwen4_prims_bench(const Qwen4PrimsBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }

    const auto parsed_cases = parse_l1_qwen4_prims_case_filter(options.case_filter);
    if (!parsed_cases.ok()) {
        throw std::invalid_argument(parsed_cases.error);
    }
    const std::set<std::string> selected(parsed_cases.value->begin(), parsed_cases.value->end());

    const GpuBenchContext ctx(options.device_index);
    const ScopedCpuPin cpu_pin(ctx.probe_res);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});

    const VmmDriverOps vmm_ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");

    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const L1TimingEnv timing{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_pipeline;
    warp_check(cublas_pipeline.init(CublasLtSession::shared(),
                                    static_cast<std::byte*>(cublas_ws.ptr), cublas_ws.bytes),
               "CublasLtPipelineState::init");
    CublasLtExecutor cublas_executor(CublasLtSession::shared());

    benchmark_qsa_default_cases(timing, roofline, vmm_ops, selected, result.cases);
    benchmark_hc_default_cases(timing, roofline, cublas_executor, cublas_pipeline, selected,
                               result.cases);
    benchmark_ple_default_cases(timing, options.file_path, cublas_executor, cublas_pipeline,
                                selected, result.cases);

    if (result.cases.empty()) {
        throw BenchError("qwen4_prims produced zero benchmark cases");
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
