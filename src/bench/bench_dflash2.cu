#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "dflash2_drafter.hpp"
#include "dflash2_head_topk.hpp"
#include "dflash2_kernels.hpp"
#include "dflash2_types.hpp"
#include "dflash2_weights.hpp"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/host_memory.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::CaseTelemetry;
using bench_detail::cuda_check;
using bench_detail::fill_bf16_device;
using bench_detail::fill_f32_device;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::L1TimingEnv;
using bench_detail::make_l1_bench_case;
using bench_detail::measure_timed_case;
using bench_detail::open_bench_warp;
using bench_detail::OpenedBenchWarp;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;
using speculative_dflash2::Dflash2Config;
using speculative_dflash2::DFlash2Drafter;
using speculative_dflash2::Dflash2Footprint;
using speculative_dflash2::Dflash2GpuSlotMeta;
using speculative_dflash2::Dflash2HeadTopKParams;
using speculative_dflash2::Dflash2LayerWeights;
using speculative_dflash2::Dflash2Options;
using speculative_dflash2::Dflash2RingAttnParams;
using speculative_dflash2::Dflash2SelectorParams;
using speculative_dflash2::Dflash2TargetViews;
using speculative_dflash2::DFlash2Weights;
using speculative_dflash2::kDflash2DraftTokens;

constexpr std::string_view kSuiteName = "dflash2";
constexpr size_t kCublasWorkspaceBytes = 16ULL * kMiB;
constexpr uint64_t kGraphsBudgetBytes = 128ULL * kMiB;
constexpr size_t kMaxBenchBatch = 2U;
constexpr int32_t kCtxShort = 256;
constexpr int32_t kCtxFullWindowPos0 = 2120; // Full 2048 sliding window + ring wrap (> 2112)
constexpr int32_t kKeepDefault = 4;
constexpr uint64_t kBenchSeed = 0x2026DF1A54000001ULL;

[[nodiscard]] VmmStreamHandle to_vmm_stream(cudaStream_t stream) noexcept {
    return reinterpret_cast<VmmStreamHandle>(stream);
}

template <typename T> T unwrap_vmm(VmmOutcome<T> outcome, const char* context) {
    if (!outcome.ok()) {
        const std::string detail =
            outcome.error.empty() ? std::string(warp_status_name(outcome.status)) : outcome.error;
        throw BenchError(std::string(context) + " failed: " + detail);
    }
    return std::move(*outcome.value);
}

template <typename T> T unwrap_result(Result<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw BenchError(std::string(context) + " failed: " + outcome.error);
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

struct Dflash2TargetFixture {
    ScopedDeviceMem d_lm_head_buf;
    ScopedDeviceMem d_lm_head_scale_inv;
    ScopedDeviceMem d_embed_vram;
    PinnedWarpArena embed_pinned;
    Dflash2TargetViews views{};

    Dflash2TargetFixture(const OpenedBenchWarp& opened, const Dflash2Config& cfg,
                         const GpuBenchContext& ctx, cudaStream_t stream) {
        const SectionEntry* dense_sec = opened.file.find_section("dense");
        const SectionEntry* emb_sec = opened.file.find_section("embeddings");
        if (dense_sec == nullptr || emb_sec == nullptr) {
            throw BenchError(".warp file missing required 'dense' or 'embeddings' section");
        }

        const uint64_t expected_lm_bytes =
            static_cast<uint64_t>(cfg.vocab_size) * static_cast<uint64_t>(cfg.hidden_size);
        const WarpTensorDesc* lm_desc = opened.index.find("model.language_model.lm_head.weight");
        if (lm_desc == nullptr || lm_desc->section != "dense" || lm_desc->codec != WarpCodec::FP8 ||
            lm_desc->shape.size() != 2U ||
            lm_desc->shape[0] != static_cast<uint64_t>(cfg.vocab_size) ||
            lm_desc->shape[1] != static_cast<uint64_t>(cfg.hidden_size) ||
            lm_desc->data_size != expected_lm_bytes || (lm_desc->data_offset % 16ULL) != 0ULL ||
            !std::isfinite(lm_desc->global_scale) || lm_desc->global_scale <= 0.0F) {
            throw BenchError("invalid or missing FP8 model.language_model.lm_head.weight");
        }

        uint64_t lm_file_off = 0ULL;
        uint64_t lm_end_in_sec = 0ULL;
        if (!checked_add_u64(lm_desc->data_offset, lm_desc->data_size, lm_end_in_sec) ||
            lm_end_in_sec > dense_sec->size ||
            !checked_add_u64(dense_sec->offset, lm_desc->data_offset, lm_file_off)) {
            throw BenchError("lm_head.weight exceeds dense section bounds");
        }

        const uint64_t aligned_off = (lm_file_off / kWarpAlign4K) * kWarpAlign4K;
        const uint64_t lead_pad = lm_file_off - aligned_off;
        const uint64_t copy_bytes = lead_pad + lm_desc->data_size;
        const uint64_t aligned_read_bytes = round_up_u64(copy_bytes, kWarpAlign4K);
        d_lm_head_buf = ScopedDeviceMem(static_cast<size_t>(copy_bytes));
        (void)unwrap_result(WarpVramStreamer::stream_range(opened.file, aligned_off, copy_bytes,
                                                           aligned_read_bytes, d_lm_head_buf.ptr,
                                                           d_lm_head_buf.bytes),
                            "WarpVramStreamer::stream_range(lm_head)");

        d_lm_head_scale_inv = ScopedDeviceMem(sizeof(float));
        cuda_check(cudaMemcpyAsync(d_lm_head_scale_inv.ptr, &lm_desc->global_scale, sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(lm_head_scale_inv)");

        const uint64_t expected_emb_bytes = expected_lm_bytes * 2ULL;
        const WarpTensorDesc* emb_desc =
            opened.index.find("model.language_model.embed_tokens.weight");
        if (emb_desc == nullptr || emb_desc->section != "embeddings" ||
            emb_desc->codec != WarpCodec::BF16 || emb_desc->shape.size() != 2U ||
            emb_desc->shape[0] != static_cast<uint64_t>(cfg.vocab_size) ||
            emb_desc->shape[1] != static_cast<uint64_t>(cfg.hidden_size) ||
            emb_desc->data_size != expected_emb_bytes || (emb_desc->data_offset % 16ULL) != 0ULL) {
            throw BenchError("invalid or missing BF16 model.language_model.embed_tokens.weight");
        }
        uint64_t emb_end_in_sec = 0ULL;
        if (!checked_add_u64(emb_desc->data_offset, emb_desc->data_size, emb_end_in_sec) ||
            emb_end_in_sec > emb_sec->size) {
            throw BenchError("embed_tokens.weight exceeds embeddings section bounds");
        }

        const bool embed_in_vram =
            (ctx.probe_res.tier_default_profile == WARP_PROFILE_FULL_RESIDENT);
        const __nv_bfloat16* embed_ptr = nullptr;
        if (embed_in_vram) {
            d_embed_vram = ScopedDeviceMem(static_cast<size_t>(emb_sec->size));
            (void)unwrap_result(WarpVramStreamer::stream_section(opened.file, "embeddings",
                                                                 d_embed_vram.ptr,
                                                                 d_embed_vram.bytes),
                                "WarpVramStreamer::stream_section(embeddings)");
            embed_ptr = reinterpret_cast<const __nv_bfloat16*>(
                static_cast<const std::byte*>(d_embed_vram.ptr) + emb_desc->data_offset);
        } else {
            PinnedLoadOptions pin_opts{};
            pin_opts.register_mode = HostRegisterMode::PortableMapped;
            embed_pinned =
                unwrap_result(PinnedWarpLoader::load_section(opened.file, "embeddings", pin_opts),
                              "PinnedWarpLoader::load_section(embeddings)");
            embed_ptr = reinterpret_cast<const __nv_bfloat16*>(
                static_cast<const std::byte*>(embed_pinned.device_ptr()) + emb_desc->data_offset);
        }

        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(target fixture)");

        views = Dflash2TargetViews{
            .d_lm_head_fp8 = static_cast<const uint8_t*>(d_lm_head_buf.ptr) + lead_pad,
            .d_lm_head_scale_inv = static_cast<const float*>(d_lm_head_scale_inv.ptr),
            .d_embed_tokens_bf16 = embed_ptr,
            .embed_is_uva = !embed_in_vram,
            .vocab_size = static_cast<int32_t>(cfg.vocab_size),
            .hidden_size = static_cast<int32_t>(cfg.hidden_size),
        };
    }
};

[[nodiscard]] std::vector<int32_t> collect_unlisted_tokens(const DFlash2Weights& weights) {
    const Dflash2Config& cfg = weights.config();
    const auto& col_of = weights.vocab_table().col_of;
    std::vector<int32_t> unlisted;
    unlisted.reserve(cfg.shortlist.ctx_ring_rows);
    for (uint32_t id = 0U; id < cfg.vocab_size && unlisted.size() < cfg.shortlist.ctx_ring_rows;
         ++id) {
        if (col_of[id] < 0) {
            unlisted.push_back(static_cast<int32_t>(id));
        }
    }
    if (unlisted.size() < cfg.shortlist.ctx_ring_rows) {
        throw BenchError(
            std::format("dflash2 vocab has only {} unlisted tokens (expected at least {})",
                        unlisted.size(), cfg.shortlist.ctx_ring_rows));
    }
    return unlisted;
}

void seed_drafter_state(DFlash2Drafter& drafter, std::span<const int32_t> unlisted_tokens,
                        cudaStream_t stream) {
    DFlash2Weights* const weights = drafter.weights();
    const Dflash2Config& cfg = weights->config();
    const hc::LayerTapLayout& tap_layout = weights->layer_tap_layout();

    auto* const d_decode_tap =
        reinterpret_cast<__nv_bfloat16*>(drafter.layer_tap_va() + tap_layout.decode_lane_offset);
    fill_bf16_device(d_decode_tap, tap_layout.decode_lane_bytes / sizeof(__nv_bfloat16), -0.25F,
                     0.5F, 5101U, stream);

    const size_t ring_elems = static_cast<size_t>(weights->ring_capacity_cells()) *
                              static_cast<size_t>(cfg.num_kv_heads) *
                              static_cast<size_t>(cfg.head_dim);
    for (size_t s = 0U; s < weights->max_batch(); ++s) {
        for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
            const uint32_t seed = 5200U + (static_cast<uint32_t>(s) * 64U) + (l * 2U);
            fill_bf16_device(weights->layer_ring_k(l, s), ring_elems, -0.1F, 0.2F, seed, stream);
            fill_bf16_device(weights->layer_ring_v(l, s), ring_elems, -0.1F, 0.2F, seed + 1U,
                             stream);
        }
    }

    // Populate all 1,024 dynamic context rows so head_topk loads all 25,024 active rows
    // (24,000 base + 1,024 dynamic ctx + 64 tail sentinels, zero skipped CTAs).
    const uint32_t inserted =
        weights->ctx_rows().note_prompt(unlisted_tokens, cfg.shortlist.ctx_ring_rows);
    if (inserted != cfg.shortlist.ctx_ring_rows ||
        weights->ctx_rows().active_ctx_count() != cfg.shortlist.ctx_ring_rows) {
        throw BenchError(std::format("expected {} active dflash2 ctx_rows, got {}",
                                     cfg.shortlist.ctx_ring_rows,
                                     weights->ctx_rows().active_ctx_count()));
    }
    warp_check(weights->sync_ctx_rows_async(stream), "DFlash2Weights::sync_ctx_rows_async");
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(seed_drafter_state)");
    warp_check(weights->sync_ctx_rows_async(stream),
               "DFlash2Weights::sync_ctx_rows_async(complete)");
}

[[nodiscard]] double current_pinned_peak_mib() noexcept {
    return static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
}

void benchmark_pack_tap_case(const L1TimingEnv& timing, const DFlash2Weights& weights,
                             int32_t anchor_tok, std::vector<BenchCase>& cases_out) {
    const Dflash2Config& cfg = weights.config();
    const hc::LayerTapConfig& tap_cfg = weights.layer_tap_config();
    const size_t packed_elems = static_cast<size_t>(cfg.block_size) *
                                static_cast<size_t>(cfg.taps.num_target_layers) *
                                static_cast<size_t>(cfg.hidden_size);
    const ScopedDeviceMem d_packed(packed_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_meta(sizeof(Dflash2GpuSlotMeta));

    const Dflash2GpuSlotMeta h_meta{
        .pos0 = kCtxShort,
        .min_pos = 0,
        .keep = static_cast<int32_t>(cfg.block_size),
        .anchor_token_id = anchor_tok,
        .commit_src_row = 0,
        .commit_pos0 = kCtxShort - static_cast<int32_t>(cfg.block_size),
        .reserved = {0, 0},
    };
    cuda_check(
        cudaMemcpyAsync(d_meta.ptr, &h_meta, sizeof(h_meta), cudaMemcpyHostToDevice, timing.stream),
        "cudaMemcpyAsync(pack_tap meta)");
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(pack_tap init)");

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, /*flush_l2=*/true,
        [&]() {
            const PdlScope pdl;
            warp_check(speculative_dflash2::dflash2_pack_tap_slots_bf16(
                           weights.d_decode_tap_lane(),
                           static_cast<const Dflash2GpuSlotMeta*>(d_meta.ptr),
                           static_cast<__nv_bfloat16*>(d_packed.ptr), cfg.taps.num_target_layers,
                           tap_cfg.decode_lane_capacity, cfg.hidden_size, 1U, cfg.block_size,
                           timing.stream),
                       "dflash2_pack_tap_slots_bf16");
        },
        tel);
    cuda_check(cudaGetLastError(), "dflash2_pack_tap_b1");

    BenchCase bc = make_l1_bench_case(kSuiteName, "dflash2_pack_tap_b1", "latency", "ms",
                                      "lower_is_better", compute_stats(samples), tel);
    bc.pinned_ram_peak_mib = current_pinned_peak_mib();
    bc.extras.emplace("batch_size", uint64_t{1ULL});
    bc.extras.emplace("ctx_len", static_cast<uint64_t>(kCtxShort));
    bc.extras.emplace("rows", static_cast<uint64_t>(cfg.block_size));
    cases_out.push_back(std::move(bc));
}

void benchmark_dyn_conv2_case(const L1TimingEnv& timing, const DFlash2Weights& weights,
                              CublasLtExecutor& cublas_executor,
                              CublasLtPipelineState& cublas_pipeline,
                              std::vector<BenchCase>& cases_out) {
    const Dflash2Config& cfg = weights.config();
    const auto& layers = weights.layers();
    const auto m = static_cast<size_t>(cfg.block_size);
    const auto h = static_cast<size_t>(cfg.hidden_size);
    const auto dyn_n = 4U * static_cast<size_t>(cfg.hidden_size / cfg.selector.conv_group_size);

    const ScopedDeviceMem d_xn(m * h * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_xn_next(m * h * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_x_res(m * h * sizeof(float));
    const ScopedDeviceMem d_dyn(m * dyn_n * sizeof(float));
    const ScopedDeviceMem d_conv_in(m * h * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_sub_out(m * h * sizeof(__nv_bfloat16));

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_xn.ptr), m * h, -0.5F, 1.0F, 5301U,
                     timing.stream);
    fill_f32_device(static_cast<float*>(d_x_res.ptr), m * h, -0.5F, 1.0F, 5302U, timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_sub_out.ptr), m * h, -0.25F, 0.5F, 5303U,
                     timing.stream);
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(dyn_conv2 init)");

    const CublasLtAlgoKey conv_proj_key{
        .precision = CublasLtPrecision::BF16,
        .n = static_cast<uint64_t>(dyn_n),
        .k = static_cast<uint64_t>(h),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = cublas_pipeline.sm_count_target(),
    };

    auto run_conv_pair = [&](const __nv_bfloat16* proj_w, const __nv_bfloat16* base_w,
                             const __nv_bfloat16* next_norm_w, bool skip_anchor) {
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(m),
            .weight = reinterpret_cast<const std::byte*>(proj_w),
            .activation = static_cast<const std::byte*>(d_xn.ptr),
            .output = static_cast<std::byte*>(d_dyn.ptr),
            .residual = nullptr,
            .weight_scales = nullptr,
            .activation_scales = nullptr,
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        warp_check(cublas_executor.execute(cublas_pipeline, conv_proj_key, ops, timing.stream),
                   "cublaslt(dyn_conv2 kernel_proj)");
        warp_check(speculative_dflash2::dflash2_dyn_conv2_pre_bf16(
                       static_cast<const __nv_bfloat16*>(d_xn.ptr), base_w,
                       static_cast<const float*>(d_dyn.ptr),
                       static_cast<__nv_bfloat16*>(d_conv_in.ptr), 1U, cfg.block_size,
                       cfg.hidden_size, cfg.selector.conv_group_size, timing.stream),
                   "dflash2_dyn_conv2_pre_bf16");
        warp_check(speculative_dflash2::dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
                       static_cast<float*>(d_x_res.ptr),
                       static_cast<const __nv_bfloat16*>(d_sub_out.ptr), base_w,
                       static_cast<const float*>(d_dyn.ptr), next_norm_w,
                       static_cast<__nv_bfloat16*>(d_xn_next.ptr), 1U, cfg.block_size,
                       cfg.hidden_size, cfg.selector.conv_group_size, cfg.norm_rope.rms_norm_eps,
                       skip_anchor, timing.stream),
                   "dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16");
    };

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, /*flush_l2=*/true,
        [&]() {
            const PdlScope pdl;
            for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
                const Dflash2LayerWeights& lw = layers[l];
                run_conv_pair(lw.attn_conv_proj_w, lw.attn_conv_base_w,
                              lw.post_attention_layernorm_w, false);
                const bool is_last = (l + 1U) == cfg.num_layers;
                const __nv_bfloat16* const next_norm =
                    is_last ? weights.final_norm_w() : layers[l + 1U].input_layernorm_w;
                run_conv_pair(lw.mlp_conv_proj_w, lw.mlp_conv_base_w, next_norm, is_last);
            }
        },
        tel);
    cuda_check(cudaGetLastError(), "dflash2_dyn_conv2_b1");

    BenchCase bc = make_l1_bench_case(kSuiteName, "dflash2_dyn_conv2_b1", "latency", "ms",
                                      "lower_is_better", compute_stats(samples), tel);
    bc.pinned_ram_peak_mib = current_pinned_peak_mib();
    bc.extras.emplace("layers", static_cast<uint64_t>(cfg.num_layers));
    bc.extras.emplace("batch_size", uint64_t{1ULL});
    bc.extras.emplace("block_size", static_cast<uint64_t>(cfg.block_size));
    cases_out.push_back(std::move(bc));
}

void benchmark_ring_attn_case(const L1TimingEnv& timing, const DFlash2Weights& weights,
                              const char* case_id, int32_t pos0, uint64_t ctx_len,
                              int32_t anchor_tok, std::vector<BenchCase>& cases_out) {
    const Dflash2Config& cfg = weights.config();
    const size_t q_elems = static_cast<size_t>(cfg.block_size) *
                           static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const uint32_t num_splits = speculative_dflash2::dflash2_ring_attn_num_splits(
        cfg.sliding_window, cfg.block_size, 1U, cfg.num_kv_heads, timing.ctx.probe_res.sm_count);
    const size_t partial_bytes = speculative_dflash2::dflash2_ring_attn_scratch_bytes(
        1U, cfg.block_size, cfg.num_heads, cfg.head_dim, num_splits);

    const ScopedDeviceMem d_q(q_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(q_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_partial(partial_bytes);
    const ScopedDeviceMem d_meta(sizeof(Dflash2GpuSlotMeta));

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_q.ptr), q_elems, -0.5F, 1.0F, 5401U,
                     timing.stream);
    const Dflash2GpuSlotMeta h_meta{
        .pos0 = pos0,
        .min_pos = 0,
        .keep = kKeepDefault,
        .anchor_token_id = anchor_tok,
        .commit_src_row = 0,
        .commit_pos0 = pos0 - kKeepDefault,
        .reserved = {0, 0},
    };
    cuda_check(
        cudaMemcpyAsync(d_meta.ptr, &h_meta, sizeof(h_meta), cudaMemcpyHostToDevice, timing.stream),
        "cudaMemcpyAsync(ring_attn meta)");
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(ring_attn init)");

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, /*flush_l2=*/true,
        [&]() {
            const PdlScope pdl;
            for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
                const Dflash2RingAttnParams params{
                    .q = static_cast<const __nv_bfloat16*>(d_q.ptr),
                    .ring_k = weights.layer_ring_k(l, 0U),
                    .ring_v = weights.layer_ring_v(l, 0U),
                    .d_meta = static_cast<const Dflash2GpuSlotMeta*>(d_meta.ptr),
                    .partial_scratch = static_cast<float*>(d_partial.ptr),
                    .out = static_cast<__nv_bfloat16*>(d_out.ptr),
                    .ring_slot_stride_elems = weights.ring_slot_stride_elems(),
                    .num_slots = 1U,
                    .block_size = cfg.block_size,
                    .num_heads = cfg.num_heads,
                    .num_kv_heads = cfg.num_kv_heads,
                    .head_dim = cfg.head_dim,
                    .sliding_window = cfg.sliding_window,
                    .ring_cap = weights.ring_capacity_cells(),
                    .num_splits = num_splits,
                    .is_causal = cfg.is_causal,
                    .attn_scale = attn_scale,
                };
                warp_check(
                    speculative_dflash2::dflash2_ring_window_attn_bf16(params, timing.stream),
                    "dflash2_ring_window_attn_bf16");
            }
        },
        tel);
    cuda_check(cudaGetLastError(), case_id);

    BenchCase bc = make_l1_bench_case(kSuiteName, std::string(case_id), "latency", "ms",
                                      "lower_is_better", compute_stats(samples), tel);
    bc.pinned_ram_peak_mib = current_pinned_peak_mib();
    bc.extras.emplace("layers", static_cast<uint64_t>(cfg.num_layers));
    bc.extras.emplace("ctx_len", ctx_len);
    bc.extras.emplace("batch_size", uint64_t{1ULL});
    bc.extras.emplace("num_splits", static_cast<uint64_t>(num_splits));
    cases_out.push_back(std::move(bc));
}

void benchmark_head_and_candidate_cases(const L1TimingEnv& timing, const DFlash2Weights& weights,
                                        const Dflash2TargetViews& target_views,
                                        std::span<const int32_t> unlisted_tokens, bool run_head,
                                        bool run_candidate, std::vector<BenchCase>& cases_out) {
    if (!run_head && !run_candidate) {
        return;
    }

    const Dflash2Config& cfg = weights.config();
    constexpr int32_t kCols = static_cast<int32_t>(kDflash2DraftTokens);
    const size_t x_elems = static_cast<size_t>(kCols) * static_cast<size_t>(cfg.hidden_size);
    const size_t topk_elems =
        static_cast<size_t>(kCols) * static_cast<size_t>(cfg.selector.selector_top_k);
    const size_t head_scratch_bytes = speculative_dflash2::dflash2_head_topk_scratch_bytes(
        static_cast<int32_t>(cfg.shortlist.padded_head_rows), kCols,
        static_cast<int32_t>(cfg.selector.selector_top_k));

    const ScopedDeviceMem d_x(x_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_topk_ids(topk_elems * sizeof(int32_t));
    const ScopedDeviceMem d_topk_logits(topk_elems * sizeof(float));
    const ScopedDeviceMem d_head_scratch(head_scratch_bytes);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_x.ptr), x_elems, -0.5F, 1.0F, 5501U,
                     timing.stream);

    const Dflash2HeadTopKParams head_params{
        .d_x_bf16 = static_cast<const __nv_bfloat16*>(d_x.ptr),
        .d_lm_head_fp8 = target_views.d_lm_head_fp8,
        .d_lm_head_scale_inv = target_views.d_lm_head_scale_inv,
        .d_row_ids = weights.d_row_ids(),
        .padded_rows = static_cast<int32_t>(cfg.shortlist.padded_head_rows),
        .cols = kCols,
        .hidden_size = static_cast<int32_t>(cfg.hidden_size),
        .vocab_size = static_cast<int32_t>(cfg.vocab_size),
        .top_k = static_cast<int32_t>(cfg.selector.selector_top_k),
        .d_topk_ids_out = static_cast<int32_t*>(d_topk_ids.ptr),
        .d_topk_logits_out = static_cast<float*>(d_topk_logits.ptr),
        .d_scratch = d_head_scratch.ptr,
        .scratch_bytes = d_head_scratch.bytes,
        .use_pdl = true,
    };

    if (run_head) {
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, /*flush_l2=*/true,
            [&]() {
                const PdlScope pdl;
                warp_check(
                    speculative_dflash2::dflash2_head_topk_fp8_sm120(head_params, timing.stream),
                    "dflash2_head_topk_fp8_sm120");
            },
            tel);
        cuda_check(cudaGetLastError(), "dflash2_head_topk_b1");

        BenchCase bc = make_l1_bench_case(kSuiteName, "dflash2_head_topk_b1", "latency", "ms",
                                          "lower_is_better", compute_stats(samples), tel);
        bc.pinned_ram_peak_mib = current_pinned_peak_mib();
        bc.extras.emplace("cols", static_cast<uint64_t>(kCols));
        bc.extras.emplace("padded_head_rows",
                          static_cast<uint64_t>(cfg.shortlist.padded_head_rows));
        bc.extras.emplace("active_ctx_rows",
                          static_cast<uint64_t>(weights.ctx_rows().active_ctx_count()));
        bc.extras.emplace("top_k", static_cast<uint64_t>(cfg.selector.selector_top_k));
        bc.extras.emplace("batch_size", uint64_t{1ULL});
        cases_out.push_back(std::move(bc));
    } else {
        // Seed valid shortlist top-k IDs and finite logits for candidate_path.
        const PdlScope pdl;
        warp_check(speculative_dflash2::dflash2_head_topk_fp8_sm120(head_params, timing.stream),
                   "dflash2_head_topk_fp8_sm120(seed)");
        cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(head_topk seed)");
    }

    if (!run_candidate) {
        return;
    }

    const size_t h_proj_elems =
        static_cast<size_t>(kCols) * static_cast<size_t>(cfg.selector.selector_rank);
    const size_t pairs_bytes = speculative_dflash2::dflash2_selector_pairs_scratch_bytes(
        1U, kDflash2DraftTokens, cfg.selector.selector_top_k);
    const ScopedDeviceMem d_h_proj(h_proj_elems * sizeof(float));
    const ScopedDeviceMem d_pairs(pairs_bytes);
    const ScopedDeviceMem d_meta(sizeof(Dflash2GpuSlotMeta));
    const ScopedDeviceMem d_draft_tokens(static_cast<size_t>(kCols) * sizeof(int32_t));
    const ScopedDeviceMem d_out_topk_ids(topk_elems * sizeof(int32_t));
    const ScopedDeviceMem d_out_topk_probs(topk_elems * sizeof(float));
    const ScopedDeviceMem d_draft_conf(static_cast<size_t>(kCols) * sizeof(float));

    constexpr size_t kUnlistedPerPos = 2U;
    constexpr std::array<size_t, kUnlistedPerPos> kUnlistedSlots = {1U, 9U};
    if (unlisted_tokens.size() < 1U + (static_cast<size_t>(kCols) * kUnlistedPerPos)) {
        throw BenchError("insufficient unlisted tokens to seed dflash2_candidate_path_b1");
    }
    const int32_t unlisted_anchor = unlisted_tokens[0];

    // Patch 2 of 16 candidates per position (~12.5%) with unlisted dynamic-ctx IDs alongside an
    // unlisted anchor so candidate_path exercises both VRAM base_cb and PortableMapped full_cb.
    std::vector<int32_t> h_topk_ids(topk_elems, -1);
    cuda_check(cudaMemcpyAsync(h_topk_ids.data(), d_topk_ids.ptr, topk_elems * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, timing.stream),
               "cudaMemcpyAsync(candidate topk_ids D2H)");
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(candidate topk D2H)");
    size_t next_unlisted = 1U;
    const auto top_k = static_cast<size_t>(cfg.selector.selector_top_k);
    for (size_t p = 0U; p < static_cast<size_t>(kCols); ++p) {
        const size_t row_base = p * top_k;
        const auto row_begin = h_topk_ids.begin() + static_cast<std::ptrdiff_t>(row_base);
        const auto row_end = row_begin + static_cast<std::ptrdiff_t>(top_k);
        for (const size_t slot : kUnlistedSlots) {
            if (slot >= top_k) {
                continue;
            }
            while (next_unlisted < unlisted_tokens.size() &&
                   std::find(row_begin, row_end, unlisted_tokens[next_unlisted]) != row_end) {
                ++next_unlisted;
            }
            if (next_unlisted >= unlisted_tokens.size()) {
                throw BenchError(
                    "exhausted unlisted tokens while seeding dflash2_candidate_path_b1");
            }
            h_topk_ids[row_base + slot] = unlisted_tokens[next_unlisted++];
        }
    }
    cuda_check(cudaMemcpyAsync(d_topk_ids.ptr, h_topk_ids.data(), topk_elems * sizeof(int32_t),
                               cudaMemcpyHostToDevice, timing.stream),
               "cudaMemcpyAsync(candidate topk_ids H2D)");

    fill_f32_device(static_cast<float*>(d_h_proj.ptr), h_proj_elems, -0.5F, 1.0F, 5601U,
                    timing.stream);
    const Dflash2GpuSlotMeta h_meta{
        .pos0 = kCtxShort,
        .min_pos = 0,
        .keep = kKeepDefault,
        .anchor_token_id = unlisted_anchor,
        .commit_src_row = 0,
        .commit_pos0 = kCtxShort - kKeepDefault,
        .reserved = {0, 0},
    };
    cuda_check(
        cudaMemcpyAsync(d_meta.ptr, &h_meta, sizeof(h_meta), cudaMemcpyHostToDevice, timing.stream),
        "cudaMemcpyAsync(candidate meta)");
    cuda_check(cudaStreamSynchronize(timing.stream), "cudaStreamSynchronize(candidate init)");

    const Dflash2SelectorParams sel_params{
        .topk_ids = static_cast<const int32_t*>(d_topk_ids.ptr),
        .topk_logits = static_cast<const float*>(d_topk_logits.ptr),
        .h_proj = static_cast<const float*>(d_h_proj.ptr),
        .pred_base_cb = weights.d_base_pred_cb(),
        .succ_base_cb = weights.d_base_succ_cb(),
        .pred_full_cb = weights.d_full_pred_cb(),
        .succ_full_cb = weights.d_full_succ_cb(),
        .col_of = weights.d_col_of(),
        .d_meta = static_cast<const Dflash2GpuSlotMeta*>(d_meta.ptr),
        .pairs_scratch = static_cast<float*>(d_pairs.ptr),
        .draft_tokens_out = static_cast<int32_t*>(d_draft_tokens.ptr),
        .draft_topk_ids_out = static_cast<int32_t*>(d_out_topk_ids.ptr),
        .draft_topk_probs_out = static_cast<float*>(d_out_topk_probs.ptr),
        .draft_conf_out = static_cast<float*>(d_draft_conf.ptr),
        .d_seeds = nullptr,
        .d_temperatures = nullptr,
        .seed = kBenchSeed,
        .temperature = 0.0F,
        .num_slots = 1U,
        .num_drafts = kDflash2DraftTokens,
        .top_k = cfg.selector.selector_top_k,
        .selector_rank = cfg.selector.selector_rank,
        .vocab_size = cfg.vocab_size,
    };

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, /*flush_l2=*/true,
        [&]() {
            const PdlScope pdl;
            warp_check(
                speculative_dflash2::dflash2_candidate_path_parallel(sel_params, timing.stream),
                "dflash2_candidate_path_parallel");
        },
        tel);
    cuda_check(cudaGetLastError(), "dflash2_candidate_path_b1");

    BenchCase bc = make_l1_bench_case(kSuiteName, "dflash2_candidate_path_b1", "latency", "ms",
                                      "lower_is_better", compute_stats(samples), tel);
    bc.pinned_ram_peak_mib = current_pinned_peak_mib();
    bc.extras.emplace("batch_size", uint64_t{1ULL});
    bc.extras.emplace("top_k", static_cast<uint64_t>(cfg.selector.selector_top_k));
    bc.extras.emplace("selector_rank", static_cast<uint64_t>(cfg.selector.selector_rank));
    cases_out.push_back(std::move(bc));
}

void benchmark_commit_draft_graph_case(const L1TimingEnv& timing, DFlash2Drafter& drafter,
                                       const char* case_id,
                                       std::span<const Dflash2GpuSlotMeta> host_meta,
                                       uint64_t ctx_len, std::optional<double> sla_limit,
                                       std::vector<BenchCase>& cases_out) {
    const DFlash2Weights& weights = *drafter.weights();
    const Dflash2Config& cfg = weights.config();
    const Dflash2Footprint& fp = weights.footprint();
    const size_t batch_size = host_meta.size();

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, /*flush_l2=*/true,
        [&]() {
            warp_check(drafter.run_commit_and_draft_step(host_meta, 0.0F, kBenchSeed,
                                                         /*use_graph=*/true, timing.stream),
                       "DFlash2Drafter::run_commit_and_draft_step");
        },
        tel);
    cuda_check(cudaGetLastError(), case_id);

    if (!drafter.has_captured_graph(batch_size)) {
        throw BenchError(
            std::format("{} expected captured CUDA Graph for batch_size={}", case_id, batch_size));
    }

    BenchCase bc = make_l1_bench_case(kSuiteName, std::string(case_id), "latency", "ms",
                                      "lower_is_better", compute_stats(samples), tel);
    bc.pinned_ram_peak_mib = current_pinned_peak_mib();
    bc.sla_limit = sla_limit;
    bc.extras.emplace("body_codec", std::string(dflash2_body_codec_name(cfg.body_codec)));
    bc.extras.emplace("vram_fixed_mib",
                      static_cast<double>(fp.vram_fixed_vmm_bytes) / kBytesPerMib);
    bc.extras.emplace("vram_slot_ring_mib",
                      static_cast<double>(fp.vram_slot_ring_bytes) / kBytesPerMib);
    bc.extras.emplace("pinned_codebooks_mib",
                      static_cast<double>(weights.pinned_bytes()) / kBytesPerMib);
    bc.extras.emplace("ctx_len", ctx_len);
    bc.extras.emplace("batch_size", static_cast<uint64_t>(batch_size));
    cases_out.push_back(std::move(bc));
}

} // namespace

BenchResult run_dflash2_bench(const Dflash2BenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }
    if (options.file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }

    const auto parsed_cases = parse_l1_dflash2_case_filter(options.case_filter);
    if (!parsed_cases.ok()) {
        throw BenchError(parsed_cases.error);
    }
    const std::set<std::string, std::less<>> selected(parsed_cases.value->begin(),
                                                      parsed_cases.value->end());
    auto is_selected = [&](std::string_view id) noexcept {
        return selected.empty() || selected.contains(id);
    };

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    if (opened.file.find_section(kSectionDrafterDflash2) == nullptr ||
        opened.file.find_section(kSectionDrafterVocab) == nullptr) {
        throw BenchError("--suite dflash2 requires a .warp file containing 'drafter/dflash2' and "
                         "'drafter/vocab' sections");
    }

    const std::string meta_text =
        unwrap_result(opened.file.read_section_text("meta"), "read_section_text(meta)");
    Dflash2Config cfg{};
    warp_check(speculative_dflash2::parse_dflash2_config_from_meta_json(meta_text, cfg),
               "parse_dflash2_config_from_meta_json");
    Dflash2Footprint footprint{};
    warp_check(speculative_dflash2::compute_dflash2_footprint(cfg, kMaxBenchBatch, footprint),
               "compute_dflash2_footprint");

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    const VmmDriverOps vmm_ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");

    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const uint64_t reservoir_pages = (footprint.vram_total_vmm_bytes / kVmmPageBytes) + 8ULL;
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       vmm_ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = reservoir_pages,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(stream.stream),
                       }),
                   "PhysicalPageReservoir::create(dflash2)");

    StreamQuiescer quiescer(vmm_ops);
    const ScopedStreamRegistration stream_reg(quiescer, stream.stream);
    CudaGraphsPoolBudget graphs_budget(kGraphsBudgetBytes);

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_pipeline;
    warp_check(cublas_pipeline.init(CublasLtSession::shared(),
                                    static_cast<std::byte*>(cublas_ws.ptr), cublas_ws.bytes),
               "CublasLtPipelineState::init(dflash2)");
    CublasLtExecutor cublas_executor(CublasLtSession::shared());

    const Dflash2TargetFixture target(opened, cfg, ctx, stream.stream);

    const Dflash2Options drafter_opts{
        .warp_file = &opened.file,
        .reservoir = reservoir.get(),
        .quiescer = &quiescer,
        .graphs_budget = &graphs_budget,
        .cublaslt = &cublas_executor,
        .cublaslt_pipeline = &cublas_pipeline,
        .compute_stream = stream.stream,
        .target_views = target.views,
        .sm_count = ctx.probe_res.sm_count,
        .max_batch = kMaxBenchBatch,
        .start_enabled = true,
        .draft_temp_scale = 0.4F,
    };
    const std::unique_ptr<DFlash2Drafter> drafter =
        unwrap_result(DFlash2Drafter::create(drafter_opts), "DFlash2Drafter::create");
    const DFlash2Weights& weights = *drafter->weights();
    const std::vector<int32_t> unlisted_tokens = collect_unlisted_tokens(weights);
    seed_drafter_state(*drafter, unlisted_tokens, stream.stream);

    const auto& base_ids = weights.vocab_table().base_ids;
    const int32_t anchor_tok0 = static_cast<int32_t>(base_ids[0]);
    const int32_t anchor_tok1 =
        static_cast<int32_t>(base_ids.size() > 1U ? base_ids[1] : base_ids[0]);

    const L1TimingEnv timing{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    if (is_selected("dflash2_pack_tap_b1")) {
        benchmark_pack_tap_case(timing, weights, anchor_tok0, result.cases);
    }
    if (is_selected("dflash2_dyn_conv2_b1")) {
        benchmark_dyn_conv2_case(timing, weights, cublas_executor, cublas_pipeline, result.cases);
    }
    if (is_selected("dflash2_ring_attn_b1_ctx256")) {
        benchmark_ring_attn_case(timing, weights, "dflash2_ring_attn_b1_ctx256", kCtxShort, 256ULL,
                                 anchor_tok0, result.cases);
    }
    if (is_selected("dflash2_ring_attn_b1_ctx2048")) {
        benchmark_ring_attn_case(timing, weights, "dflash2_ring_attn_b1_ctx2048",
                                 kCtxFullWindowPos0, 2048ULL, anchor_tok0, result.cases);
    }

    benchmark_head_and_candidate_cases(timing, weights, target.views, unlisted_tokens,
                                       is_selected("dflash2_head_topk_b1"),
                                       is_selected("dflash2_candidate_path_b1"), result.cases);

    const bool is_fp8 = (cfg.body_codec == Dflash2BodyCodec::Fp8);
    const int sm_count = static_cast<int>(ctx.probe_res.sm_count);
    const double graph_sla_256_ms = (sm_count >= 128) ? 0.35 : (is_fp8 ? 1.10 : 0.85);
    const double graph_sla_2048_ms = (sm_count >= 128) ? 0.40 : (is_fp8 ? 1.15 : 0.90);

    if (is_selected("dflash2_commit_draft_graph_b1_ctx256")) {
        const std::array<Dflash2GpuSlotMeta, 1U> meta_b1_256{{
            Dflash2GpuSlotMeta{
                .pos0 = kCtxShort,
                .min_pos = 0,
                .keep = kKeepDefault,
                .anchor_token_id = anchor_tok0,
                .commit_src_row = 0,
                .commit_pos0 = kCtxShort - kKeepDefault,
                .reserved = {0, 0},
            },
        }};
        benchmark_commit_draft_graph_case(timing, *drafter, "dflash2_commit_draft_graph_b1_ctx256",
                                          meta_b1_256, 256ULL, graph_sla_256_ms, result.cases);
    }

    if (is_selected("dflash2_commit_draft_graph_b1_ctx2048")) {
        const std::array<Dflash2GpuSlotMeta, 1U> meta_b1_2048{{
            Dflash2GpuSlotMeta{
                .pos0 = kCtxFullWindowPos0,
                .min_pos = 0,
                .keep = kKeepDefault,
                .anchor_token_id = anchor_tok0,
                .commit_src_row = 0,
                .commit_pos0 = kCtxFullWindowPos0 - kKeepDefault,
                .reserved = {0, 0},
            },
        }};
        benchmark_commit_draft_graph_case(timing, *drafter, "dflash2_commit_draft_graph_b1_ctx2048",
                                          meta_b1_2048, 2048ULL, graph_sla_2048_ms, result.cases);
    }

    if (is_selected("dflash2_commit_draft_graph_b2_ctx256")) {
        const std::array<Dflash2GpuSlotMeta, 2U> meta_b2_256{{
            Dflash2GpuSlotMeta{
                .pos0 = kCtxShort,
                .min_pos = 0,
                .keep = kKeepDefault,
                .anchor_token_id = anchor_tok0,
                .commit_src_row = 0,
                .commit_pos0 = kCtxShort - kKeepDefault,
                .reserved = {0, 0},
            },
            Dflash2GpuSlotMeta{
                .pos0 = kCtxShort,
                .min_pos = 0,
                .keep = kKeepDefault,
                .anchor_token_id = anchor_tok1,
                .commit_src_row = static_cast<int32_t>(cfg.block_size),
                .commit_pos0 = kCtxShort - kKeepDefault,
                .reserved = {0, 0},
            },
        }};
        benchmark_commit_draft_graph_case(timing, *drafter, "dflash2_commit_draft_graph_b2_ctx256",
                                          meta_b2_256, 256ULL, std::nullopt, result.cases);
    }

    if (result.cases.empty()) {
        throw BenchError("dflash2 produced zero benchmark cases");
    }

    cuda_check(cudaGetLastError(), "run_dflash2_bench");
    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
