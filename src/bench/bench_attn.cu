#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/elementwise.hpp"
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
constexpr size_t kExpectedAttnCases = 33U;
constexpr uint64_t kNonPagedScratchSlabBytes = 224ULL * kMiB;
constexpr int kNonPagedHeads = 16;
constexpr int kNonPagedKvHeads = 4;
constexpr int kNonPagedHd = 256;
constexpr float kNonPagedScale = 0.0625F;
constexpr int kNonPagedRotaryDim = 64;
constexpr int kNonPagedRotaryPairs = 32;
constexpr double kNonPagedRopeTheta = 1.0e7;
constexpr int kNonPagedChunkQ = 2048;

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
    const attn::AttnLayerConfig cfg = make_global_cfg(1, attn::kDefaultGlobalSubBlockBytes);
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
    const attn::AttnLayerConfig cfg = make_global_cfg(2, attn::kDefaultGlobalSubBlockBytes);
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
        const attn::AttnLayerConfig cfg = make_global_cfg(1, attn::kDefaultGlobalSubBlockBytes);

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

void benchmark_nonpaged_hd256(const AttnBenchEnv& env, std::vector<BenchCase>& cases_out) {
    const attn::AttnNonPagedConfig bidir_cfg{
        .n_head = kNonPagedHeads,
        .n_kv = kNonPagedKvHeads,
        .head_dim = kNonPagedHd,
        .attn_scale = kNonPagedScale,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
    };
    const attn::AttnNonPagedConfig iso_cfg{
        .n_head = kNonPagedHeads,
        .n_kv = kNonPagedKvHeads,
        .head_dim = kNonPagedHd,
        .attn_scale = kNonPagedScale,
        .mask = attn::AttnNonPagedMask::IsolatedQuestions,
    };
    warp_check(attn::attn_nonpaged_prepare(bidir_cfg), "attn_nonpaged_prepare(bidir)");
    warp_check(attn::attn_nonpaged_prepare(iso_cfg), "attn_nonpaged_prepare(isolated)");

    auto run_nonpaged_case = [&](const char* id, const attn::AttnNonPagedParams& params,
                                 std::span<const attn::AttnNonPagedQTileDesc> host_tiles) {
        CaseTelemetry telemetry;
        const BenchStats stats = measure_launch(
            env, false,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(attn::attn_nonpaged_bf16(params, env.stream), "attn_nonpaged_bf16");
            },
            telemetry);
        const double flops = attn::attn_nonpaged_tiles_active_flops(
            params.cfg.n_head, params.cfg.head_dim, host_tiles);
        cases_out.push_back(make_attn_case(id, "attn_nonpaged_latency", stats, telemetry,
                                           std::nullopt,
                                           compute_mfu_pct(flops, stats.p50, env.roofline)));
    };

    // 1. Packed bidirectional varlen (T=512 ungated, T=4096 4x1024 gated).
    {
        const size_t qproj_elems = static_cast<size_t>(kCtx4K) * kNonPagedHeads * 2U * kNonPagedHd;
        const size_t qo_elems = static_cast<size_t>(kCtx4K) * kNonPagedHeads * kNonPagedHd;
        const size_t kv_elems = static_cast<size_t>(kCtx4K) * kNonPagedKvHeads * kNonPagedHd;

        const ScopedDeviceMem q_proj(qproj_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_buf(kv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem v_buf(kv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
        fill_bf16_device(q_proj.as<__nv_bfloat16>(), qproj_elems, -0.5F, 1.0F, 701U, env.stream);
        fill_bf16_device(q_buf.as<__nv_bfloat16>(), qo_elems, -0.5F, 1.0F, 702U, env.stream);
        fill_bf16_device(k_buf.as<__nv_bfloat16>(), kv_elems, -0.5F, 1.0F, 703U, env.stream);
        fill_bf16_device(v_buf.as<__nv_bfloat16>(), kv_elems, -0.5F, 1.0F, 704U, env.stream);
        cuda_check(cudaMemsetAsync(out_buf.data(), 0, out_buf.bytes(), env.stream),
                   "cudaMemsetAsync(nonpaged 4k out)");

        std::vector<attn::AttnNonPagedQTileDesc> tiles_512;
        const std::array<int32_t, 2> cu_512{0, kCtx512};
        warp_check(attn::build_nonpaged_varlen_q_tiles(cu_512, cu_512, kCtx512, kCtx512, tiles_512),
                   "build_nonpaged_varlen_q_tiles(512)");
        const ScopedDeviceMem d_tiles_512(tiles_512.size() * sizeof(attn::AttnNonPagedQTileDesc));
        cuda_check(cudaMemcpyAsync(d_tiles_512.data(), tiles_512.data(), d_tiles_512.bytes(),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(tiles_512)");

        std::vector<attn::AttnNonPagedQTileDesc> tiles_4k;
        const std::array<int32_t, 5> cu_4k{0, 1024, 2048, 3072, kCtx4K};
        warp_check(attn::build_nonpaged_varlen_q_tiles(cu_4k, cu_4k, kCtx4K, kCtx4K, tiles_4k),
                   "build_nonpaged_varlen_q_tiles(4k)");
        const ScopedDeviceMem d_tiles_4k(tiles_4k.size() * sizeof(attn::AttnNonPagedQTileDesc));
        cuda_check(cudaMemcpyAsync(d_tiles_4k.data(), tiles_4k.data(), d_tiles_4k.bytes(),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(tiles_4k)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(nonpaged 4k init)");

        run_nonpaged_case("attn_nonpaged_bidir_hd256_512",
                          attn::AttnNonPagedParams{
                              .q = q_buf.as<const __nv_bfloat16>(),
                              .k = k_buf.as<const __nv_bfloat16>(),
                              .v = v_buf.as<const __nv_bfloat16>(),
                              .out = out_buf.as<__nv_bfloat16>(),
                              .gate = nullptr,
                              .total_q = kCtx512,
                              .total_k = kCtx512,
                              .d_tiles = d_tiles_512.as<const attn::AttnNonPagedQTileDesc>(),
                              .num_q_tiles = static_cast<int>(tiles_512.size()),
                              .cfg = bidir_cfg,
                          },
                          tiles_512);

        run_nonpaged_case("attn_nonpaged_bidir_gated_hd256_4k",
                          attn::AttnNonPagedParams{
                              .q = q_buf.as<const __nv_bfloat16>(),
                              .k = k_buf.as<const __nv_bfloat16>(),
                              .v = v_buf.as<const __nv_bfloat16>(),
                              .out = out_buf.as<__nv_bfloat16>(),
                              .gate = q_proj.as<const __nv_bfloat16>() + kNonPagedHd,
                              .gate_head_stride = 2 * kNonPagedHd,
                              .total_q = kCtx4K,
                              .total_k = kCtx4K,
                              .d_tiles = d_tiles_4k.as<const attn::AttnNonPagedQTileDesc>(),
                              .num_q_tiles = static_cast<int>(tiles_4k.size()),
                              .cfg = bidir_cfg,
                          },
                          tiles_4k);
    }

    // 2. 32K Q-chunked (2048 Q rows per chunk) strictly inside 224 MiB VA_Scratch.
    {
        ScratchArena scratch_32k = unwrap_vmm(
            ScratchArena::create(env.reservoir, env.quiescer,
                                 ScratchArenaConfig{
                                     .slab_bytes = kNonPagedScratchSlabBytes,
                                     .encoder_region_bytes = kAttnBenchEncoderRegionBytes,
                                 }),
            "ScratchArena::create(nonpaged 32k)");

        const size_t kv_elems = static_cast<size_t>(kCtx32K) * kNonPagedKvHeads * kNonPagedHd;
        const size_t qproj_chunk_elems =
            static_cast<size_t>(kNonPagedChunkQ) * kNonPagedHeads * 2U * kNonPagedHd;
        const size_t qo_chunk_elems =
            static_cast<size_t>(kNonPagedChunkQ) * kNonPagedHeads * kNonPagedHd;

        std::vector<attn::AttnNonPagedQTileDesc> chunk_tiles;
        const std::array<int32_t, 2> cu_q{0, kNonPagedChunkQ};
        const std::array<int32_t, 2> cu_k{0, kCtx32K};
        warp_check(
            attn::build_nonpaged_varlen_q_tiles(cu_q, cu_k, kNonPagedChunkQ, kCtx32K, chunk_tiles),
            "build_nonpaged_varlen_q_tiles(32k chunk)");

        const ScratchSlice k_slice = unwrap_vmm(
            scratch_32k.alloc(kv_elems * sizeof(__nv_bfloat16), attn::kAttnScratchAlignBytes),
            "ScratchArena::alloc(32k k)");
        const ScratchSlice v_slice = unwrap_vmm(
            scratch_32k.alloc(kv_elems * sizeof(__nv_bfloat16), attn::kAttnScratchAlignBytes),
            "ScratchArena::alloc(32k v)");
        const ScratchSlice qproj_slice =
            unwrap_vmm(scratch_32k.alloc(qproj_chunk_elems * sizeof(__nv_bfloat16),
                                         attn::kAttnScratchAlignBytes),
                       "ScratchArena::alloc(32k qproj)");
        const ScratchSlice q_slice = unwrap_vmm(
            scratch_32k.alloc(qo_chunk_elems * sizeof(__nv_bfloat16), attn::kAttnScratchAlignBytes),
            "ScratchArena::alloc(32k q)");
        const ScratchSlice o_slice = unwrap_vmm(
            scratch_32k.alloc(qo_chunk_elems * sizeof(__nv_bfloat16), attn::kAttnScratchAlignBytes),
            "ScratchArena::alloc(32k o)");
        const ScratchSlice tiles_slice =
            unwrap_vmm(scratch_32k.alloc(chunk_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                                         attn::kAttnScratchAlignBytes),
                       "ScratchArena::alloc(32k tiles)");
        if (scratch_32k.used_bytes() > kNonPagedScratchSlabBytes) {
            throw std::runtime_error("32K Q-chunked non-paged FA2 exceeded 224 MiB VA_Scratch");
        }

        auto* const d_k = vmm_ptr<__nv_bfloat16>(k_slice.va);
        auto* const d_v = vmm_ptr<__nv_bfloat16>(v_slice.va);
        auto* const d_qproj = vmm_ptr<__nv_bfloat16>(qproj_slice.va);
        auto* const d_q = vmm_ptr<__nv_bfloat16>(q_slice.va);
        auto* const d_o = vmm_ptr<__nv_bfloat16>(o_slice.va);
        auto* const d_tiles = vmm_ptr<attn::AttnNonPagedQTileDesc>(tiles_slice.va);

        fill_bf16_device(d_k, kv_elems, -0.5F, 1.0F, 711U, env.stream);
        fill_bf16_device(d_v, kv_elems, -0.5F, 1.0F, 712U, env.stream);
        fill_bf16_device(d_qproj, qproj_chunk_elems, -0.5F, 1.0F, 713U, env.stream);
        fill_bf16_device(d_q, qo_chunk_elems, -0.5F, 1.0F, 714U, env.stream);
        cuda_check(cudaMemsetAsync(d_o, 0, static_cast<size_t>(o_slice.size_bytes), env.stream),
                   "cudaMemsetAsync(32k o)");
        cuda_check(cudaMemcpyAsync(d_tiles, chunk_tiles.data(),
                                   chunk_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(32k tiles)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(32k init)");

        const attn::AttnNonPagedParams chunk_params{
            .q = d_q,
            .k = d_k,
            .v = d_v,
            .out = d_o,
            .gate = d_qproj + kNonPagedHd,
            .gate_head_stride = 2 * kNonPagedHd,
            .total_q = kNonPagedChunkQ,
            .total_k = kCtx32K,
            .d_tiles = d_tiles,
            .num_q_tiles = static_cast<int>(chunk_tiles.size()),
            .cfg = bidir_cfg,
        };
        constexpr int kNumChunks = kCtx32K / kNonPagedChunkQ;
        CaseTelemetry telemetry;
        const BenchStats stats = measure_launch(
            env, false,
            [&]() {
                const PdlScope pdl_scope;
                for (int c = 0; c < kNumChunks; ++c) {
                    warp_check(attn::attn_nonpaged_bf16(chunk_params, env.stream),
                               "attn_nonpaged_bf16(32k chunk)");
                }
            },
            telemetry);
        const double flops = static_cast<double>(kNumChunks) *
                             attn::attn_nonpaged_tiles_active_flops(
                                 bidir_cfg.n_head, bidir_cfg.head_dim, chunk_tiles);
        cases_out.push_back(make_attn_case("attn_nonpaged_bidir_gated_hd256_32k",
                                           "attn_nonpaged_latency", stats, telemetry, std::nullopt,
                                           compute_mfu_pct(flops, stats.p50, env.roofline)));
    }
    warp_check(env.reservoir.trim_free_pool(0U), "trim_free_pool(nonpaged 32k)");

    // 3. Analytical 2-span isolated_questions + fused o * sigmoid(gate) (2k+64x32 and 8k+255x32).
    {
        constexpr int kIso2kCtx = 2048;
        constexpr int kIso2kQ = 64;
        constexpr int kIso8kCtx = 8192;
        constexpr int kIso8kQ = 255;
        constexpr int kIsoQLen = 32;
        constexpr int kIso2kTotal = kIso2kCtx + (kIso2kQ * kIsoQLen);
        constexpr int kIso8kTotal = kIso8kCtx + (kIso8kQ * kIsoQLen);

        const size_t qproj_elems =
            static_cast<size_t>(kIso8kTotal) * kNonPagedHeads * 2U * kNonPagedHd;
        const size_t qo_elems = static_cast<size_t>(kIso8kTotal) * kNonPagedHeads * kNonPagedHd;
        const size_t kv_elems = static_cast<size_t>(kIso8kTotal) * kNonPagedKvHeads * kNonPagedHd;

        const ScopedDeviceMem q_proj(qproj_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_buf(kv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem v_buf(kv_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
        fill_bf16_device(q_proj.as<__nv_bfloat16>(), qproj_elems, -0.5F, 1.0F, 721U, env.stream);
        fill_bf16_device(q_buf.as<__nv_bfloat16>(), qo_elems, -0.5F, 1.0F, 722U, env.stream);
        fill_bf16_device(k_buf.as<__nv_bfloat16>(), kv_elems, -0.5F, 1.0F, 723U, env.stream);
        fill_bf16_device(v_buf.as<__nv_bfloat16>(), kv_elems, -0.5F, 1.0F, 724U, env.stream);
        cuda_check(cudaMemsetAsync(out_buf.data(), 0, out_buf.bytes(), env.stream),
                   "cudaMemsetAsync(nonpaged iso out)");

        std::vector<int32_t> segs_2k(static_cast<size_t>(kIso2kQ) + 1U, kIsoQLen);
        segs_2k[0] = kIso2kCtx;
        const std::array<int32_t, 2> uoffs_2k{0, static_cast<int32_t>(segs_2k.size())};
        std::vector<attn::AttnNonPagedQTileDesc> tiles_2k;
        warp_check(
            attn::build_isolated_questions_q_tiles(uoffs_2k, segs_2k, kIso2kTotal, {}, tiles_2k),
            "build_isolated_questions_q_tiles(2k_q64)");
        const ScopedDeviceMem d_tiles_2k(tiles_2k.size() * sizeof(attn::AttnNonPagedQTileDesc));
        cuda_check(cudaMemcpyAsync(d_tiles_2k.data(), tiles_2k.data(), d_tiles_2k.bytes(),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(tiles_2k)");

        std::vector<int32_t> segs_8k(static_cast<size_t>(kIso8kQ) + 1U, kIsoQLen);
        segs_8k[0] = kIso8kCtx;
        const std::array<int32_t, 2> uoffs_8k{0, static_cast<int32_t>(segs_8k.size())};
        std::vector<attn::AttnNonPagedQTileDesc> tiles_8k;
        warp_check(
            attn::build_isolated_questions_q_tiles(uoffs_8k, segs_8k, kIso8kTotal, {}, tiles_8k),
            "build_isolated_questions_q_tiles(8k_q255)");
        const ScopedDeviceMem d_tiles_8k(tiles_8k.size() * sizeof(attn::AttnNonPagedQTileDesc));
        cuda_check(cudaMemcpyAsync(d_tiles_8k.data(), tiles_8k.data(), d_tiles_8k.bytes(),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(tiles_8k)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(nonpaged iso init)");

        run_nonpaged_case("attn_nonpaged_isolated_gated_hd256_2k_q64",
                          attn::AttnNonPagedParams{
                              .q = q_buf.as<const __nv_bfloat16>(),
                              .k = k_buf.as<const __nv_bfloat16>(),
                              .v = v_buf.as<const __nv_bfloat16>(),
                              .out = out_buf.as<__nv_bfloat16>(),
                              .gate = q_proj.as<const __nv_bfloat16>() + kNonPagedHd,
                              .gate_head_stride = 2 * kNonPagedHd,
                              .total_q = kIso2kTotal,
                              .total_k = kIso2kTotal,
                              .d_tiles = d_tiles_2k.as<const attn::AttnNonPagedQTileDesc>(),
                              .num_q_tiles = static_cast<int>(tiles_2k.size()),
                              .cfg = iso_cfg,
                          },
                          tiles_2k);

        run_nonpaged_case("attn_nonpaged_isolated_gated_hd256_8k_q255",
                          attn::AttnNonPagedParams{
                              .q = q_buf.as<const __nv_bfloat16>(),
                              .k = k_buf.as<const __nv_bfloat16>(),
                              .v = v_buf.as<const __nv_bfloat16>(),
                              .out = out_buf.as<__nv_bfloat16>(),
                              .gate = q_proj.as<const __nv_bfloat16>() + kNonPagedHd,
                              .gate_head_stride = 2 * kNonPagedHd,
                              .total_q = kIso8kTotal,
                              .total_k = kIso8kTotal,
                              .d_tiles = d_tiles_8k.as<const attn::AttnNonPagedQTileDesc>(),
                              .num_q_tiles = static_cast<int>(tiles_8k.size()),
                              .cfg = iso_cfg,
                          },
                          tiles_8k);
    }

    // 4. Gate E fused attn_qkv_prep_gated_bf16 (T=4096, L2Flush).
    {
        const DeviceRopeTable partial_rope(kNonPagedRotaryDim, kNonPagedRotaryPairs,
                                           kNonPagedRopeTheta, kCtx4K);
        const size_t qproj_elems = static_cast<size_t>(kCtx4K) * kNonPagedHeads * 2U * kNonPagedHd;
        const size_t q_elems = static_cast<size_t>(kCtx4K) * kNonPagedHeads * kNonPagedHd;
        const size_t k_elems = static_cast<size_t>(kCtx4K) * kNonPagedKvHeads * kNonPagedHd;

        const ScopedDeviceMem q_proj(qproj_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_out(q_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_in(k_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_out(k_elems * sizeof(__nv_bfloat16));
        const ScopedDeviceMem q_norm_w(static_cast<size_t>(kNonPagedHd) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem k_norm_w(static_cast<size_t>(kNonPagedHd) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem d_pos(static_cast<size_t>(kCtx4K) * sizeof(int32_t));

        fill_bf16_device(q_proj.as<__nv_bfloat16>(), qproj_elems, -0.5F, 1.0F, 731U, env.stream);
        fill_bf16_device(k_in.as<__nv_bfloat16>(), k_elems, -0.5F, 1.0F, 732U, env.stream);
        fill_bf16_device(q_norm_w.as<__nv_bfloat16>(), kNonPagedHd, 0.75F, 0.5F, 733U, env.stream);
        fill_bf16_device(k_norm_w.as<__nv_bfloat16>(), kNonPagedHd, 0.75F, 0.5F, 734U, env.stream);
        cuda_check(cudaMemsetAsync(q_out.data(), 0, q_out.bytes(), env.stream),
                   "cudaMemsetAsync(nonpaged prep q_out)");
        cuda_check(cudaMemsetAsync(k_out.data(), 0, k_out.bytes(), env.stream),
                   "cudaMemsetAsync(nonpaged prep k_out)");

        std::vector<int32_t> h_pos(static_cast<size_t>(kCtx4K));
        for (int i = 0; i < kCtx4K; ++i) {
            h_pos[static_cast<size_t>(i)] = i;
        }
        cuda_check(cudaMemcpyAsync(d_pos.data(), h_pos.data(), d_pos.bytes(),
                                   cudaMemcpyHostToDevice, env.stream),
                   "cudaMemcpyAsync(nonpaged prep pos)");
        cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(nonpaged prep init)");

        const attn::AttnNonPagedQkvPrepParams prep_params{
            .q_proj = q_proj.as<const __nv_bfloat16>(),
            .q_out = q_out.as<__nv_bfloat16>(),
            .q_norm_w = q_norm_w.as<const __nv_bfloat16>(),
            .d_q_positions = d_pos.as<const int32_t>(),
            .q_rows = kCtx4K,
            .q_in_head_stride = 0,
            .k_in = k_in.as<const __nv_bfloat16>(),
            .k_out = k_out.as<__nv_bfloat16>(),
            .k_norm_w = k_norm_w.as<const __nv_bfloat16>(),
            .d_k_positions = d_pos.as<const int32_t>(),
            .k_rows = kCtx4K,
            .n_head = kNonPagedHeads,
            .n_kv = kNonPagedKvHeads,
            .head_dim = kNonPagedHd,
            .eps = kRmsNormEps,
            .weight_offset = 1.0F,
            .rope_tab = partial_rope.view(),
        };

        CaseTelemetry telemetry;
        const BenchStats stats = measure_launch(
            env, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(attn::attn_qkv_prep_gated_bf16(prep_params, env.stream),
                           "attn_qkv_prep_gated_bf16");
            },
            telemetry);

        const uint64_t active_bytes = ((2ULL * static_cast<uint64_t>(kCtx4K) *
                                        static_cast<uint64_t>(kNonPagedHeads + kNonPagedKvHeads) *
                                        static_cast<uint64_t>(kNonPagedHd)) +
                                       (2ULL * static_cast<uint64_t>(kNonPagedHd))) *
                                      sizeof(__nv_bfloat16);
        cases_out.push_back(make_attn_case(
            "attn_nonpaged_qkv_prep_gated_hd256_4k", "attn_nonpaged_prep_latency", stats, telemetry,
            compute_mbu_pct(active_bytes, stats.p50, env.roofline), std::nullopt));
    }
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
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    {
        ScratchArena scratch = unwrap_vmm(
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{
                                     .slab_bytes = kAttnBenchScratchSlabBytes,
                                     .encoder_region_bytes = kAttnBenchEncoderRegionBytes,
                                 }),
            "ScratchArena::create");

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
        benchmark_nonpaged_hd256(env, result.cases);
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
