#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::cuda_check;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::ScopedCudaEvent;

constexpr uint64_t kAttnBenchMaxReservoirPages = 320ULL;
constexpr uint64_t kAttnBenchScratchSlabBytes = 16ULL * kMiB;
constexpr uint64_t kAttnBenchEncoderRegionBytes = 2ULL * kMiB;

constexpr int kCtx512 = 512;
constexpr int kCtx4K = 4096;
constexpr int kCtx32K = 32768;
constexpr int kCtx128K = 131072;
constexpr int kCtx256K = 262144;
constexpr int kChunkTokens = 512;
constexpr int kSwaRingTokens = 1536;

constexpr double kSwaRopeTheta = 10000.0;
constexpr int kSwaRotaryPairs = 128;
constexpr int64_t kSwaRopeMaxPositions = 4096LL;

constexpr double kGlobalRopeTheta = 1000000.0;
constexpr int kGlobalRotaryPairs = 64;
constexpr int64_t kGlobalRopeMaxPositions = 262144LL;

constexpr float kRmsNormEps = 1.0e-6F;
constexpr size_t kExpectedAttnCases = 27U;

template <typename T> [[nodiscard]] T* vmm_ptr(VmmDevicePtr va) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

std::string format_vmm_error(warp_status_t status, const std::string& detail) {
    return detail.empty() ? std::string(warp_status_name(status)) : detail;
}

void warp_check(warp_status_t status, const char* context) {
    if (status != WARP_OK) {
        throw std::runtime_error(std::string(context) + ": " +
                                 std::string(warp_status_name(status)));
    }
}

template <typename T> T unwrap_vmm(VmmOutcome<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw std::runtime_error(std::string(context) +
                                 " failed: " + format_vmm_error(outcome.status, outcome.error));
    }
    return std::move(*outcome.value);
}

class ScopedCudaStream {
  public:
    ScopedCudaStream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }

    ~ScopedCudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

    [[nodiscard]] VmmStreamHandle vmm_handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(stream_);
    }

  private:
    cudaStream_t stream_ = nullptr;
};

class ScopedStreamRegistration {
  public:
    ScopedStreamRegistration(StreamQuiescer& quiescer, VmmStreamHandle stream)
        : quiescer_(quiescer), stream_(stream) {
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

class ScopedDeviceMem {
  public:
    ScopedDeviceMem() = default;

    explicit ScopedDeviceMem(size_t alloc_bytes) : bytes_(alloc_bytes) {
        if (bytes_ > 0U) {
            cuda_check(cudaMalloc(&ptr_, bytes_), "cudaMalloc");
        }
    }

    ~ScopedDeviceMem() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    ScopedDeviceMem(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem& operator=(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem(ScopedDeviceMem&&) = delete;
    ScopedDeviceMem& operator=(ScopedDeviceMem&&) = delete;

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t bytes() const noexcept { return bytes_; }

    template <typename T> [[nodiscard]] T* as() const noexcept { return static_cast<T*>(ptr_); }

  private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0U;
};

__device__ __forceinline__ float hash_unit_f32(uint64_t idx, uint32_t seed) noexcept {
    uint32_t x = static_cast<uint32_t>(idx) ^ (seed * 0x9E3779B9U);
    x ^= x >> 16U;
    x *= 0x7FEB352DU;
    x ^= x >> 15U;
    x *= 0x846CA68BU;
    x ^= x >> 16U;
    return static_cast<float>(x & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
}

__global__ void fill_bf16_pattern_kernel(__nv_bfloat16* dst, size_t count, float low, float span,
                                         uint32_t seed) {
    const size_t tid = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count; i += stride) {
        dst[i] = __float2bfloat16(low + (hash_unit_f32(i, seed) * span));
    }
}

void fill_bf16_device(__nv_bfloat16* dst, size_t count, float low, float span, uint32_t seed,
                      cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr int kThreads = 256;
    const auto blocks =
        static_cast<unsigned int>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_bf16_pattern_kernel<<<blocks, kThreads, 0, stream>>>(dst, count, low, span, seed);
    cuda_check(cudaGetLastError(), "fill_bf16_pattern_kernel");
}

class DeviceRopeTable {
  public:
    DeviceRopeTable(int head_dim, int rotary_pairs, double theta, int64_t max_positions)
        : lo_(kernels::rope_lo_floats(rotary_pairs) * sizeof(float)),
          hi_(kernels::rope_hi_floats(rotary_pairs, max_positions) * sizeof(float)) {
        std::vector<float> host_lo(kernels::rope_lo_floats(rotary_pairs));
        std::vector<float> host_hi(kernels::rope_hi_floats(rotary_pairs, max_positions));
        warp_check(kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, host_lo,
                                             host_hi),
                   "build_rope_table");
        if (lo_.bytes() > 0U) {
            cuda_check(cudaMemcpy(lo_.data(), host_lo.data(), lo_.bytes(), cudaMemcpyHostToDevice),
                       "cudaMemcpy(rope_lo)");
        }
        if (hi_.bytes() > 0U) {
            cuda_check(cudaMemcpy(hi_.data(), host_hi.data(), hi_.bytes(), cudaMemcpyHostToDevice),
                       "cudaMemcpy(rope_hi)");
        }
        view_ = kernels::RopeTab{
            .lo = lo_.as<const float>(),
            .hi = hi_.as<const float>(),
            .head_dim = head_dim,
            .rotary_pairs = rotary_pairs,
            .max_positions = max_positions,
        };
    }

    [[nodiscard]] const kernels::RopeTab& view() const noexcept { return view_; }

  private:
    ScopedDeviceMem lo_;
    ScopedDeviceMem hi_;
    kernels::RopeTab view_{};
};

struct AttnBenchEnv {
    const GpuBenchContext& ctx;
    const ProberRoofline& roofline;
    PhysicalPageReservoir& reservoir;
    StreamQuiescer& quiescer;
    ScratchArena& scratch;
    L2Flush& l2_flush;
    cudaStream_t stream = nullptr;
    VmmStreamHandle vmm_stream = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    int sm_count = 0;
    int warmup = 10;
    int iters = 50;
};

class PagedKvBenchPool {
  public:
    PagedKvBenchPool(const AttnBenchEnv& env, const attn::AttnLayerConfig& cfg,
                     int num_logical_blocks, uint32_t seed) {
        attn::KvBlockGeometry geom{};
        warp_check(attn::compute_kv_block_geometry(cfg, geom), "compute_kv_block_geometry");
        const uint64_t num_sub_blocks = static_cast<uint64_t>(num_logical_blocks) *
                                        static_cast<uint64_t>(geom.block_ids_per_logical_block);
        const uint64_t raw_bytes = num_sub_blocks * static_cast<uint64_t>(cfg.sub_block_bytes);
        const uint64_t va_capacity =
            std::max<uint64_t>(kVmmPageBytes, align_up_u64(raw_bytes, kVmmPageBytes));

        kv_arena_ = unwrap_vmm(KvArena::create(env.reservoir, env.quiescer,
                                               KvArenaConfig{
                                                   .va_capacity_bytes = va_capacity,
                                                   .sub_block_bytes = cfg.sub_block_bytes,
                                                   .max_pages = std::nullopt,
                                               }),
                               "KvArena::create");

        std::vector<uint32_t> block_ids;
        block_ids.reserve(static_cast<size_t>(num_sub_blocks) +
                          static_cast<size_t>(geom.block_ids_per_logical_block));
        for (uint64_t i = 0ULL; i < num_sub_blocks; ++i) {
            block_ids.push_back(unwrap_vmm(kv_arena_.acquire_block(), "KvArena::acquire_block"));
        }

        // Deterministically shuffle physical sub-blocks to break contiguous page-table locality.
        std::mt19937 rng(seed);
        std::shuffle(block_ids.begin(), block_ids.end(), rng);
        for (int s = 0; s < geom.block_ids_per_logical_block; ++s) {
            block_ids.push_back(kv_arena_.guard_block_id());
        }

        max_logical_blocks_ = num_logical_blocks + 1;
        bt_slice_ = unwrap_vmm(env.scratch.alloc(block_ids.size() * sizeof(uint32_t)),
                               "ScratchArena::alloc(block_table)");
        warp_check(kv_arena_.upload_block_table_async(bt_slice_.va, block_ids.size(), block_ids,
                                                      env.vmm_stream),
                   "KvArena::upload_block_table_async");

        const VirtualArena& va = kv_arena_.virtual_arena();
        const size_t elems_per_page = static_cast<size_t>(kVmmPageBytes) / sizeof(__nv_bfloat16);
        for (size_t page = 0U; page < kv_arena_.total_virtual_pages(); ++page) {
            if (!va.is_page_mapped(page)) {
                continue;
            }
            fill_bf16_device(vmm_ptr<__nv_bfloat16>(va.page_va(page)), elems_per_page, -0.5F, 1.0F,
                             seed + static_cast<uint32_t>(page) + 1U, env.stream);
        }
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(kv pool init)");
    }

    [[nodiscard]] attn::AttnKvTableDeviceView view() const noexcept {
        return attn::AttnKvTableDeviceView{
            .kv_base_va = vmm_ptr<void>(kv_arena_.base_va()),
            .d_block_tables = vmm_ptr<const uint32_t>(bt_slice_.va),
            .max_logical_blocks_per_seq = max_logical_blocks_,
            .guard_block_id = kv_arena_.guard_block_id(),
        };
    }

  private:
    KvArena kv_arena_;
    ScratchSlice bt_slice_{};
    int max_logical_blocks_ = 0;
};

[[nodiscard]] std::optional<double> compute_mbu_pct(uint64_t bytes, double p50_ms,
                                                    const ProberRoofline& roofline) noexcept {
    if (!std::isfinite(p50_ms) || p50_ms <= 0.0 || roofline.gddr7_bw_gbs <= 0.0) {
        return std::nullopt;
    }
    const double achieved_gbs = static_cast<double>(bytes) / (p50_ms * 1e6);
    return (achieved_gbs / roofline.gddr7_bw_gbs) * 100.0;
}

[[nodiscard]] std::optional<double> compute_mfu_pct(double flops, double p50_ms,
                                                    const ProberRoofline& roofline) noexcept {
    if (!std::isfinite(p50_ms) || p50_ms <= 0.0 || roofline.bf16_tflops <= 0.0) {
        return std::nullopt;
    }
    const double achieved_tflops = flops / (p50_ms * 1e9);
    return (achieved_tflops / roofline.bf16_tflops) * 100.0;
}

BenchCase make_attn_case(std::string id, std::string metric, const BenchStats& stats,
                         const CaseTelemetry& telemetry, std::optional<double> mbu_pct,
                         std::optional<double> mfu_pct) {
    BenchCase bench_case;
    bench_case.id = std::move(id);
    bench_case.level = "L1";
    bench_case.suite = "attn";
    bench_case.metric = std::move(metric);
    bench_case.unit = "ms";
    bench_case.direction = "lower_is_better";
    bench_case.stats = stats;
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = 0.0;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.sla_limit = std::nullopt;
    bench_case.mbu_pct = mbu_pct;
    bench_case.mfu_pct = mfu_pct;
    bench_case.ddr_bw_pct = std::nullopt;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

template <typename Fn>
double time_single_launch_ms(const AttnBenchEnv& env, bool flush_l2, Fn&& fn) {
    if (flush_l2) {
        cuda_check(env.l2_flush.flush(env.stream), "L2Flush::flush");
    }
    cuda_check(cudaEventRecord(env.start_event, env.stream), "cudaEventRecord(start)");
    fn();
    cuda_check(cudaEventRecord(env.stop_event, env.stream), "cudaEventRecord(stop)");
    cuda_check(cudaEventSynchronize(env.stop_event), "cudaEventSynchronize");
    float elapsed_ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&elapsed_ms, env.start_event, env.stop_event),
               "cudaEventElapsedTime");
    return static_cast<double>(elapsed_ms);
}

template <typename Fn>
BenchStats measure_launch(const AttnBenchEnv& env, bool flush_l2, Fn&& fn,
                          CaseTelemetry& telemetry_out) {
    BenchSampleWindow window(env.ctx);
    for (int i = 0; i < env.warmup; ++i) {
        fn();
    }
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(warmup)");

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(env.iters));
    for (int i = 0; i < env.iters; ++i) {
        samples.push_back(time_single_launch_ms(env, flush_l2, fn));
        if (i == 0 || (i + 1) == env.iters) {
            window.sample_peak();
        }
    }
    telemetry_out = window.finish();
    return compute_stats(samples);
}

struct PrefillCaseSpec {
    std::string id;
    std::string metric;
    attn::AttnPrefillParams params{};
};

void run_prefill_case(const AttnBenchEnv& env, const PrefillCaseSpec& spec,
                      std::vector<BenchCase>& cases_out) {
    CaseTelemetry telemetry;
    const BenchStats stats = measure_launch(
        env, false,
        [&]() {
            warp_check(attn::attn_prefill_paged_bf16(spec.params, env.stream),
                       "attn_prefill_paged_bf16");
        },
        telemetry);

    const double flops = attn::attn_active_flops(spec.params.cfg.n_head, spec.params.cfg.head_dim,
                                                 spec.params.q_len, spec.params.q_offset,
                                                 spec.params.kv_len, spec.params.cfg.window_size);
    const std::optional<double> mfu_pct = compute_mfu_pct(flops, stats.p50, env.roofline);
    cases_out.push_back(
        make_attn_case(spec.id, spec.metric, stats, telemetry, std::nullopt, mfu_pct));
}

struct DecodeCaseSpec {
    std::string id;
    int ctx_len = 0;
    attn::AttnDecodeParams params{};
    ScratchSlice d_pos_slice{};
};

void run_decode_case(const AttnBenchEnv& env, const DecodeCaseSpec& spec,
                     std::vector<BenchCase>& cases_out) {
    const int32_t pos = spec.ctx_len - 1;
    cuda_check(cudaMemcpyAsync(vmm_ptr<int32_t>(spec.d_pos_slice.va), &pos, sizeof(pos),
                               cudaMemcpyHostToDevice, env.stream),
               "cudaMemcpyAsync(d_pos)");
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(d_pos)");

    attn::AttnDecodeParams params = spec.params;
    params.total_rows = 1;
    params.d_row_to_seq = nullptr;
    params.d_positions = vmm_ptr<const int32_t>(spec.d_pos_slice.va);
    params.d_kv_lens = nullptr;
    params.max_kv_len = spec.ctx_len;
    params.sm_count = env.sm_count;
    params.min_kv_per_split = attn::kAttnMinKvPerSplit;

    const int max_active = attn::compute_active_kv_len(spec.ctx_len, params.cfg.window_size);
    const size_t needed_scratch =
        attn::attn_decode_scratch_bytes(1, params.cfg.n_head, params.cfg.head_dim, max_active,
                                        params.cfg.n_kv, env.sm_count, attn::kAttnMinKvPerSplit);
    if (needed_scratch == 0U) {
        params.scratch = nullptr;
        params.scratch_bytes = 0U;
    } else if (params.scratch_bytes < needed_scratch) {
        throw std::runtime_error("VA_Scratch slice too small for attn split-KV decode");
    }

    CaseTelemetry telemetry;
    const BenchStats stats = measure_launch(
        env, true,
        [&]() {
            const PdlScope pdl_scope;
            warp_check(attn::attn_decode_paged_bf16(params, env.stream), "attn_decode_paged_bf16");
        },
        telemetry);

    const uint64_t active_bytes =
        attn::attn_decode_active_bytes(params.cfg.n_head, params.cfg.n_kv, params.cfg.head_dim,
                                       spec.ctx_len, params.cfg.window_size, params.cfg.k_eq_v);
    const std::optional<double> mbu_pct = compute_mbu_pct(active_bytes, stats.p50, env.roofline);
    cases_out.push_back(
        make_attn_case(spec.id, "attn_decode_latency", stats, telemetry, mbu_pct, std::nullopt));
}

struct PrepAppendCaseSpec {
    std::string id;
    int total_rows = 0;
    attn::AttnPrepAppendParams params{};
    ScratchSlice d_pos_slice{};
};

void run_prep_append_case(const AttnBenchEnv& env, const PrepAppendCaseSpec& spec,
                          std::vector<BenchCase>& cases_out) {
    std::vector<int32_t> host_pos(static_cast<size_t>(spec.total_rows));
    if (spec.total_rows == 1) {
        host_pos[0] = 42;
    } else {
        for (int i = 0; i < spec.total_rows; ++i) {
            host_pos[static_cast<size_t>(i)] = i;
        }
    }
    cuda_check(cudaMemcpyAsync(vmm_ptr<int32_t>(spec.d_pos_slice.va), host_pos.data(),
                               host_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                               env.stream),
               "cudaMemcpyAsync(prep positions)");
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(prep positions)");

    attn::AttnPrepAppendParams params = spec.params;
    params.total_rows = spec.total_rows;
    params.d_row_to_seq = nullptr;
    params.d_positions = vmm_ptr<const int32_t>(spec.d_pos_slice.va);

    CaseTelemetry telemetry;
    const BenchStats stats = measure_launch(
        env, true,
        [&]() {
            warp_check(attn::attn_prep_and_kv_append_bf16(params, env.stream),
                       "attn_prep_and_kv_append_bf16");
        },
        telemetry);

    const uint64_t heads_per_row =
        static_cast<uint64_t>(params.cfg.n_head + ((params.cfg.k_eq_v ? 1 : 2) * params.cfg.n_kv));
    const uint64_t row_elems = heads_per_row * static_cast<uint64_t>(params.cfg.head_dim);
    const uint64_t norm_elems = static_cast<uint64_t>(params.cfg.k_eq_v ? 1 : 2) *
                                static_cast<uint64_t>(params.cfg.head_dim);
    const uint64_t active_bytes =
        ((2ULL * static_cast<uint64_t>(spec.total_rows) * row_elems) + norm_elems) *
        sizeof(__nv_bfloat16);
    const std::optional<double> mbu_pct = compute_mbu_pct(active_bytes, stats.p50, env.roofline);
    cases_out.push_back(make_attn_case(spec.id, "attn_prep_append_latency", stats, telemetry,
                                       mbu_pct, std::nullopt));
}

[[nodiscard]] attn::AttnLayerConfig make_swa_cfg(int ring_capacity_tokens,
                                                 int max_chunk_tokens) noexcept {
    return attn::AttnLayerConfig{
        .n_head = 16,
        .n_kv = 8,
        .head_dim = 256,
        .window_size = 1024,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = ring_capacity_tokens,
        .max_chunk_tokens = max_chunk_tokens,
    };
}

[[nodiscard]] attn::AttnLayerConfig make_global_cfg(int n_kv, uint32_t sub_block_bytes) noexcept {
    return attn::AttnLayerConfig{
        .n_head = 16,
        .n_kv = n_kv,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = sub_block_bytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
}

void benchmark_swa_hd256(const AttnBenchEnv& env, std::vector<BenchCase>& cases_out) {
    const attn::AttnLayerConfig linear_cfg = make_swa_cfg(0, 1);
    const attn::AttnLayerConfig ring_cfg = make_swa_cfg(kSwaRingTokens, kChunkTokens);
    warp_check(attn::attn_prepare(linear_cfg), "attn_prepare(swa linear)");
    warp_check(attn::attn_prepare(ring_cfg), "attn_prepare(swa ring)");

    const size_t qo_elems = static_cast<size_t>(kCtx4K) * static_cast<size_t>(linear_cfg.n_head) *
                            static_cast<size_t>(linear_cfg.head_dim);
    const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
    fill_bf16_device(q_buf.as<__nv_bfloat16>(), qo_elems, -0.5F, 1.0F, 101U, env.stream);
    cuda_check(cudaMemsetAsync(out_buf.data(), 0, out_buf.bytes(), env.stream),
               "cudaMemsetAsync(swa out)");
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(swa init)");

    // Full prefill over linear paged VA_KV (4096 tokens / 8 tok/blk = 512 blocks = 32 MiB).
    {
        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, linear_cfg, kCtx4K / 8, 1001U);

        const std::array<std::pair<const char*, int>, 2> full_cases{{
            {"attn_swa_hd256_prefill_512", kCtx512},
            {"attn_swa_hd256_prefill_4k", kCtx4K},
        }};
        for (const auto& [id, ctx_len] : full_cases) {
            run_prefill_case(env,
                             PrefillCaseSpec{
                                 .id = id,
                                 .metric = "attn_prefill_latency",
                                 .params =
                                     attn::AttnPrefillParams{
                                         .q = q_buf.as<const __nv_bfloat16>(),
                                         .out = out_buf.as<__nv_bfloat16>(),
                                         .q_len = ctx_len,
                                         .q_offset = 0,
                                         .kv_len = ctx_len,
                                         .seq_id = 0,
                                         .k_norm_w = nullptr,
                                         .rope_tab = {},
                                         .kv_table = kv_pool.view(),
                                         .cfg = linear_cfg,
                                     },
                             },
                             cases_out);
        }
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(swa linear)");

    // Chunked prefill + M=1 decode over O(1) 1536-token SWA ring (192 blocks = 12 MiB).
    {
        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, ring_cfg, kSwaRingTokens / 8, 1002U);

        const std::array<std::pair<const char*, int>, 3> chunk_cases{{
            {"attn_swa_hd256_chunk512_32k", kCtx32K},
            {"attn_swa_hd256_chunk512_128k", kCtx128K},
            {"attn_swa_hd256_chunk512_256k", kCtx256K},
        }};
        for (const auto& [id, ctx_len] : chunk_cases) {
            run_prefill_case(env,
                             PrefillCaseSpec{
                                 .id = id,
                                 .metric = "attn_chunk_prefill_latency",
                                 .params =
                                     attn::AttnPrefillParams{
                                         .q = q_buf.as<const __nv_bfloat16>(),
                                         .out = out_buf.as<__nv_bfloat16>(),
                                         .q_len = kChunkTokens,
                                         .q_offset = ctx_len - kChunkTokens,
                                         .kv_len = ctx_len,
                                         .seq_id = 0,
                                         .k_norm_w = nullptr,
                                         .rope_tab = {},
                                         .kv_table = kv_pool.view(),
                                         .cfg = ring_cfg,
                                     },
                             },
                             cases_out);
        }

        const ScratchSlice d_pos_slice =
            unwrap_vmm(env.scratch.alloc(sizeof(int32_t)), "ScratchArena::alloc(swa d_pos)");
        const size_t max_scratch = attn::attn_decode_scratch_bytes(
            1, ring_cfg.n_head, ring_cfg.head_dim, ring_cfg.window_size, ring_cfg.n_kv,
            env.sm_count, attn::kAttnMinKvPerSplit);
        const ScratchSlice decode_scratch =
            (max_scratch > 0U)
                ? unwrap_vmm(env.scratch.alloc(max_scratch), "ScratchArena::alloc(swa split_kv)")
                : ScratchSlice{};

        const std::array<std::pair<const char*, int>, 5> decode_cases{{
            {"attn_swa_hd256_decode_512", kCtx512},
            {"attn_swa_hd256_decode_4k", kCtx4K},
            {"attn_swa_hd256_decode_32k", kCtx32K},
            {"attn_swa_hd256_decode_128k", kCtx128K},
            {"attn_swa_hd256_decode_256k", kCtx256K},
        }};
        for (const auto& [id, ctx_len] : decode_cases) {
            run_decode_case(
                env,
                DecodeCaseSpec{
                    .id = id,
                    .ctx_len = ctx_len,
                    .params =
                        attn::AttnDecodeParams{
                            .q = q_buf.as<const __nv_bfloat16>(),
                            .out = out_buf.as<__nv_bfloat16>(),
                            .k_norm_w = nullptr,
                            .rope_tab = {},
                            .kv_table = kv_pool.view(),
                            .cfg = ring_cfg,
                            .scratch = vmm_ptr<void>(decode_scratch.va),
                            .scratch_bytes = static_cast<size_t>(decode_scratch.size_bytes),
                        },
                    .d_pos_slice = d_pos_slice,
                },
                cases_out);
        }
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(swa ring)");
}

void benchmark_global_12b_hd512(const AttnBenchEnv& env, const DeviceRopeTable& global_rope,
                                const ScopedDeviceMem& k_norm_w,
                                std::vector<BenchCase>& cases_out) {
    const attn::AttnLayerConfig cfg = make_global_cfg(1, attn::kDefaultGlobal12bSubBlockBytes);
    warp_check(attn::attn_prepare(cfg), "attn_prepare(global 12b)");

    const size_t qo_elems = static_cast<size_t>(kCtx4K) * static_cast<size_t>(cfg.n_head) *
                            static_cast<size_t>(cfg.head_dim);
    const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
    fill_bf16_device(q_buf.as<__nv_bfloat16>(), qo_elems, -0.5F, 1.0F, 201U, env.stream);
    cuda_check(cudaMemsetAsync(out_buf.data(), 0, out_buf.bytes(), env.stream),
               "cudaMemsetAsync(global 12b out)");
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(global 12b init)");

    // 1 Global 12b layer at 256K V-only (64 tok/blk -> 4096 blocks = 256 MiB).
    {
        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, cfg, kCtx256K / 64, 2001U);

        const std::array<std::pair<const char*, int>, 2> full_cases{{
            {"attn_splitd_12b_prefill_512", kCtx512},
            {"attn_splitd_12b_prefill_4k", kCtx4K},
        }};
        for (const auto& [id, ctx_len] : full_cases) {
            run_prefill_case(env,
                             PrefillCaseSpec{
                                 .id = id,
                                 .metric = "attn_prefill_latency",
                                 .params =
                                     attn::AttnPrefillParams{
                                         .q = q_buf.as<const __nv_bfloat16>(),
                                         .out = out_buf.as<__nv_bfloat16>(),
                                         .q_len = ctx_len,
                                         .q_offset = 0,
                                         .kv_len = ctx_len,
                                         .seq_id = 0,
                                         .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
                                         .rope_tab = global_rope.view(),
                                         .kv_table = kv_pool.view(),
                                         .cfg = cfg,
                                     },
                             },
                             cases_out);
        }

        const std::array<std::pair<const char*, int>, 3> chunk_cases{{
            {"attn_splitd_12b_chunk512_32k", kCtx32K},
            {"attn_splitd_12b_chunk512_128k", kCtx128K},
            {"attn_splitd_12b_chunk512_256k", kCtx256K},
        }};
        for (const auto& [id, ctx_len] : chunk_cases) {
            run_prefill_case(env,
                             PrefillCaseSpec{
                                 .id = id,
                                 .metric = "attn_chunk_prefill_latency",
                                 .params =
                                     attn::AttnPrefillParams{
                                         .q = q_buf.as<const __nv_bfloat16>(),
                                         .out = out_buf.as<__nv_bfloat16>(),
                                         .q_len = kChunkTokens,
                                         .q_offset = ctx_len - kChunkTokens,
                                         .kv_len = ctx_len,
                                         .seq_id = 0,
                                         .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
                                         .rope_tab = global_rope.view(),
                                         .kv_table = kv_pool.view(),
                                         .cfg = cfg,
                                     },
                             },
                             cases_out);
        }

        const ScratchSlice d_pos_slice =
            unwrap_vmm(env.scratch.alloc(sizeof(int32_t)), "ScratchArena::alloc(12b d_pos)");
        const size_t max_scratch =
            attn::attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kCtx256K, cfg.n_kv,
                                            env.sm_count, attn::kAttnMinKvPerSplit);
        const ScratchSlice decode_scratch =
            (max_scratch > 0U)
                ? unwrap_vmm(env.scratch.alloc(max_scratch), "ScratchArena::alloc(12b split_kv)")
                : ScratchSlice{};

        const std::array<std::pair<const char*, int>, 5> decode_cases{{
            {"attn_splitd_12b_decode_512", kCtx512},
            {"attn_splitd_12b_decode_4k", kCtx4K},
            {"attn_splitd_12b_decode_32k", kCtx32K},
            {"attn_splitd_12b_decode_128k", kCtx128K},
            {"attn_splitd_12b_decode_256k", kCtx256K},
        }};
        for (const auto& [id, ctx_len] : decode_cases) {
            run_decode_case(
                env,
                DecodeCaseSpec{
                    .id = id,
                    .ctx_len = ctx_len,
                    .params =
                        attn::AttnDecodeParams{
                            .q = q_buf.as<const __nv_bfloat16>(),
                            .out = out_buf.as<__nv_bfloat16>(),
                            .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
                            .rope_tab = global_rope.view(),
                            .kv_table = kv_pool.view(),
                            .cfg = cfg,
                            .scratch = vmm_ptr<void>(decode_scratch.va),
                            .scratch_bytes = static_cast<size_t>(decode_scratch.size_bytes),
                        },
                    .d_pos_slice = d_pos_slice,
                },
                cases_out);
        }
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(global 12b)");
}

void benchmark_global_26b_hd512(const AttnBenchEnv& env, const DeviceRopeTable& global_rope,
                                const ScopedDeviceMem& k_norm_w,
                                std::vector<BenchCase>& cases_out) {
    const attn::AttnLayerConfig cfg = make_global_cfg(2, attn::kDefaultGlobal26bSubBlockBytes);
    warp_check(attn::attn_prepare(cfg), "attn_prepare(global 26b)");

    const size_t qo_elems = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
    const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
    fill_bf16_device(q_buf.as<__nv_bfloat16>(), qo_elems, -0.5F, 1.0F, 301U, env.stream);
    cuda_check(cudaMemsetAsync(out_buf.data(), 0, out_buf.bytes(), env.stream),
               "cudaMemsetAsync(global 26b out)");
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(global 26b init)");

    // 1 Global 26b layer at 256K V-only (32 tok/blk -> 8192 blocks = 512 MiB).
    {
        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, cfg, kCtx256K / 32, 3001U);

        const ScratchSlice d_pos_slice =
            unwrap_vmm(env.scratch.alloc(sizeof(int32_t)), "ScratchArena::alloc(26b d_pos)");
        const size_t max_scratch =
            attn::attn_decode_scratch_bytes(1, cfg.n_head, cfg.head_dim, kCtx256K, cfg.n_kv,
                                            env.sm_count, attn::kAttnMinKvPerSplit);
        const ScratchSlice decode_scratch =
            (max_scratch > 0U)
                ? unwrap_vmm(env.scratch.alloc(max_scratch), "ScratchArena::alloc(26b split_kv)")
                : ScratchSlice{};

        const std::array<std::pair<const char*, int>, 3> decode_cases{{
            {"attn_splitd_26b_decode_32k", kCtx32K},
            {"attn_splitd_26b_decode_128k", kCtx128K},
            {"attn_splitd_26b_decode_256k", kCtx256K},
        }};
        for (const auto& [id, ctx_len] : decode_cases) {
            run_decode_case(
                env,
                DecodeCaseSpec{
                    .id = id,
                    .ctx_len = ctx_len,
                    .params =
                        attn::AttnDecodeParams{
                            .q = q_buf.as<const __nv_bfloat16>(),
                            .out = out_buf.as<__nv_bfloat16>(),
                            .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
                            .rope_tab = global_rope.view(),
                            .kv_table = kv_pool.view(),
                            .cfg = cfg,
                            .scratch = vmm_ptr<void>(decode_scratch.va),
                            .scratch_bytes = static_cast<size_t>(decode_scratch.size_bytes),
                        },
                    .d_pos_slice = d_pos_slice,
                },
                cases_out);
        }
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(global 26b)");
}

void benchmark_gate_b_prep_append(const AttnBenchEnv& env, const DeviceRopeTable& global_rope,
                                  std::vector<BenchCase>& cases_out) {
    // SWA fused prep + KV append (16Q/8KV HD=256 W=1024, UnifiedKV 64 KiB, ring=1536).
    {
        const attn::AttnLayerConfig cfg = make_swa_cfg(kSwaRingTokens, kChunkTokens);
        const DeviceRopeTable swa_rope(cfg.head_dim, kSwaRotaryPairs, kSwaRopeTheta,
                                       kSwaRopeMaxPositions);

        const size_t qkv_elems = static_cast<size_t>(kChunkTokens) *
                                 static_cast<size_t>(cfg.n_head + (2 * cfg.n_kv)) *
                                 static_cast<size_t>(cfg.head_dim);
        const size_t q_elems = static_cast<size_t>(kChunkTokens) * static_cast<size_t>(cfg.n_head) *
                               static_cast<size_t>(cfg.head_dim);
        const ScopedDeviceMem qkv_src(qkv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_out(q_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_norm_w(static_cast<size_t>(cfg.head_dim) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_norm_w(static_cast<size_t>(cfg.head_dim) * sizeof(__nv_bfloat16));

        fill_bf16_device(qkv_src.as<__nv_bfloat16>(), qkv_elems, -0.5F, 1.0F, 401U, env.stream);
        fill_bf16_device(q_norm_w.as<__nv_bfloat16>(), static_cast<size_t>(cfg.head_dim), 0.75F,
                         0.5F, 402U, env.stream);
        fill_bf16_device(k_norm_w.as<__nv_bfloat16>(), static_cast<size_t>(cfg.head_dim), 0.75F,
                         0.5F, 403U, env.stream);
        cuda_check(cudaMemsetAsync(q_out.data(), 0, q_out.bytes(), env.stream),
                   "cudaMemsetAsync(prep swa q_out)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(prep swa init)");

        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, cfg, kSwaRingTokens / 8, 4001U);
        const ScratchSlice d_pos_slice =
            unwrap_vmm(env.scratch.alloc(static_cast<size_t>(kChunkTokens) * sizeof(int32_t)),
                       "ScratchArena::alloc(prep swa d_pos)");

        const attn::AttnPrepAppendParams base_params{
            .qkv_src = qkv_src.as<const __nv_bfloat16>(),
            .qkv_row_stride = 0LL,
            .q_out = q_out.as<__nv_bfloat16>(),
            .q_norm_w = q_norm_w.as<const __nv_bfloat16>(),
            .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
            .eps = kRmsNormEps,
            .rope_tab = swa_rope.view(),
            .kv_table = kv_pool.view(),
            .cfg = cfg,
        };
        run_prep_append_case(env,
                             PrepAppendCaseSpec{
                                 .id = "attn_prep_append_swa_m1",
                                 .total_rows = 1,
                                 .params = base_params,
                                 .d_pos_slice = d_pos_slice,
                             },
                             cases_out);
        run_prep_append_case(env,
                             PrepAppendCaseSpec{
                                 .id = "attn_prep_append_swa_m512",
                                 .total_rows = kChunkTokens,
                                 .params = base_params,
                                 .d_pos_slice = d_pos_slice,
                             },
                             cases_out);
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(prep swa)");

    // Global 12b fused prep + V-only KV append (16Q/1KV HD=512, k_eq_v, VOnly 64 KiB).
    {
        const attn::AttnLayerConfig cfg = make_global_cfg(1, attn::kDefaultGlobal12bSubBlockBytes);

        const size_t qkv_elems = static_cast<size_t>(kChunkTokens) *
                                 static_cast<size_t>(cfg.n_head + cfg.n_kv) *
                                 static_cast<size_t>(cfg.head_dim);
        const size_t q_elems = static_cast<size_t>(kChunkTokens) * static_cast<size_t>(cfg.n_head) *
                               static_cast<size_t>(cfg.head_dim);
        const ScopedDeviceMem qkv_src(qkv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_out(q_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_norm_w(static_cast<size_t>(cfg.head_dim) * sizeof(__nv_bfloat16));

        fill_bf16_device(qkv_src.as<__nv_bfloat16>(), qkv_elems, -0.5F, 1.0F, 501U, env.stream);
        fill_bf16_device(q_norm_w.as<__nv_bfloat16>(), static_cast<size_t>(cfg.head_dim), 0.75F,
                         0.5F, 502U, env.stream);
        cuda_check(cudaMemsetAsync(q_out.data(), 0, q_out.bytes(), env.stream),
                   "cudaMemsetAsync(prep global12b q_out)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(prep global12b init)");

        const ScopedScratchMark scratch_scope(env.scratch);
        const PagedKvBenchPool kv_pool(env, cfg, 32, 5001U);
        const ScratchSlice d_pos_slice =
            unwrap_vmm(env.scratch.alloc(static_cast<size_t>(kChunkTokens) * sizeof(int32_t)),
                       "ScratchArena::alloc(prep global12b d_pos)");

        const attn::AttnPrepAppendParams base_params{
            .qkv_src = qkv_src.as<const __nv_bfloat16>(),
            .qkv_row_stride = 0LL,
            .q_out = q_out.as<__nv_bfloat16>(),
            .q_norm_w = q_norm_w.as<const __nv_bfloat16>(),
            .k_norm_w = nullptr,
            .eps = kRmsNormEps,
            .rope_tab = global_rope.view(),
            .kv_table = kv_pool.view(),
            .cfg = cfg,
        };
        run_prep_append_case(env,
                             PrepAppendCaseSpec{
                                 .id = "attn_prep_append_global12b_m1",
                                 .total_rows = 1,
                                 .params = base_params,
                                 .d_pos_slice = d_pos_slice,
                             },
                             cases_out);
        run_prep_append_case(env,
                             PrepAppendCaseSpec{
                                 .id = "attn_prep_append_global12b_m512",
                                 .total_rows = kChunkTokens,
                                 .params = base_params,
                                 .d_pos_slice = d_pos_slice,
                             },
                             cases_out);
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(prep global12b)");
}

} // namespace

BenchResult run_attn_bench(const AttnBenchOptions& options) {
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
    result.cases.reserve(kExpectedAttnCases);

    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");

    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = kAttnBenchMaxReservoirPages,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = stream.vmm_handle(),
                       }),
                   "PhysicalPageReservoir::create");

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration stream_reg(quiescer, stream.vmm_handle());
    ScratchArena scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = kAttnBenchScratchSlabBytes,
                                            .encoder_region_bytes = kAttnBenchEncoderRegionBytes,
                                        }),
                   "ScratchArena::create");

    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const AttnBenchEnv env{
        .ctx = ctx,
        .roofline = roofline,
        .reservoir = *reservoir,
        .quiescer = quiescer,
        .scratch = scratch,
        .l2_flush = l2_flush,
        .stream = stream.get(),
        .vmm_stream = stream.vmm_handle(),
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .sm_count = static_cast<int>(ctx.probe_res.sm_count),
        .warmup = options.warmup,
        .iters = options.iters,
    };

    const DeviceRopeTable global_rope(512, kGlobalRotaryPairs, kGlobalRopeTheta,
                                      kGlobalRopeMaxPositions);
    const ScopedDeviceMem global_k_norm_w(512U * sizeof(__nv_bfloat16));
    fill_bf16_device(global_k_norm_w.as<__nv_bfloat16>(), 512U, 0.75F, 0.5F, 601U, env.stream);
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(global_k_norm_w)");

    benchmark_swa_hd256(env, result.cases);
    benchmark_global_12b_hd512(env, global_rope, global_k_norm_w, result.cases);
    benchmark_global_26b_hd512(env, global_rope, global_k_norm_w, result.cases);
    benchmark_gate_b_prep_append(env, global_rope, result.cases);

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
