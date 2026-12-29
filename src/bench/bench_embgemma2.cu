#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "embeddinggemma2/embgemma2_config.hpp"
#include "gemma4_vit/gemma4_vit.hpp"
#include "l2_flush.hpp"
#include "usm_conformer/usm_conformer.hpp"
#include "warp.h"
#include "warp/attn/attn_nonpaged.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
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
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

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
using bench_detail::open_bench_warp;
using bench_detail::OpenedBenchWarp;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;

constexpr std::string_view kSuiteName = "embgemma2_encoders";
constexpr size_t kCublasWorkspaceBytes = 32ULL * kMiB;

// 16L Gemma4ViTEmbed2 geometry (960 x 672 -> 2520 patches -> 280 soft tokens).
constexpr int kVitEmbed = 768;
constexpr int kVitHeads = 12;
constexpr int kVitHd = 64;
constexpr int kVitImgWidth = 960;
constexpr int kVitImgHeight = 672;
constexpr int kVitImgPatches = 2520;

// 12L USM Conformer audio geometry (1s=99, 10s=999, 30s=2999 mel frames).
constexpr int kAudMel1s = 99;
constexpr int kAudMel10s = 999;
constexpr int kAudMel30s = 2999;
constexpr int kAudTokens30s = 750;
constexpr int kAudBlocks30s = (kAudTokens30s + 11) / 12; // 63

// EmbeddingGemma-2 non-paged bidirectional attention shapes (B=1, S=512).
constexpr int kAttnSeqLen = 512;
constexpr int kAttnSwaHeads = 4;
constexpr int kAttnSwaKvHeads = 2;
constexpr int kAttnSwaHd = 256;
constexpr int32_t kAttnSwaWindow = 512;
constexpr int kAttnSplitDHeads = 4;
constexpr int kAttnSplitDKvHeads = 1;
constexpr int kAttnSplitDHd = 512;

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

template <typename T> T unwrap_result(Result<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw BenchError(std::string(context) + " failed: " + outcome.error);
    }
    return std::move(*outcome.value);
}

[[nodiscard]] std::optional<double> compute_bf16_mfu_pct(double flops, double p50_ms,
                                                         const ProberRoofline& roofline) noexcept {
    if (!std::isfinite(p50_ms) || p50_ms <= 0.0 || roofline.bf16_tflops <= 0.0) {
        return std::nullopt;
    }
    const double achieved_tflops = flops / (p50_ms * 1e9);
    return (achieved_tflops / roofline.bf16_tflops) * 100.0;
}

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

[[nodiscard]] std::pair<size_t, size_t>
require_section_bf16(const WarpTensorIndex& index, std::string_view name, std::string_view section,
                     uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        throw BenchError(std::format("missing {} tensor '{}' in tensors.index", section, name));
    }
    if (desc->section != section || desc->codec != WarpCodec::BF16) {
        throw BenchError(std::format("tensor '{}' expected {}/BF16", name, section));
    }
    const bool scalar_match =
        expected_shape.size() == 1U && expected_shape[0] == 1ULL && desc->shape.empty();
    if (!scalar_match &&
        (desc->shape.size() != expected_shape.size() ||
         !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin()))) {
        throw BenchError(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        throw BenchError(std::format("tensor '{}' exceeds section '{}'", name, section));
    }
    return {static_cast<size_t>(desc->data_offset), static_cast<size_t>(desc->data_size)};
}

// ---- Section 1: 16L Gemma4ViTEmbed2 (VRAM vs EncoderRegion) ----

[[nodiscard]] encoders::gemma4_vit::VisionWeightSource
build_embgemma2_vision_layout(const WarpTensorIndex& index,
                              const models::embeddinggemma2::VisionMetaConfig& vc,
                              uint64_t section_bytes) {
    using namespace encoders::gemma4_vit;

    const auto e = static_cast<uint64_t>(vc.hidden_size);
    const auto ffn = static_cast<uint64_t>(vc.intermediate_size);
    const auto out_dim = static_cast<uint64_t>(vc.vision_out_dim);
    const auto hd = static_cast<uint64_t>(vc.head_dim);
    const auto patch_dim =
        3ULL * static_cast<uint64_t>(vc.patch_size) * static_cast<uint64_t>(vc.patch_size);

    const std::array<uint64_t, 2U> input_shape{e, patch_dim};
    const std::array<uint64_t, 3U> pos_shape{2ULL,
                                             static_cast<uint64_t>(vc.position_embedding_size), e};
    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 1U> hd_shape{hd};
    const std::array<uint64_t, 2U> proj_shape{out_dim, e};

    const auto in_proj =
        require_section_bf16(index, "model.vision_tower.patch_embedder.input_proj.weight",
                             kSectionVision, section_bytes, input_shape);
    const auto pos_emb =
        require_section_bf16(index, "model.vision_tower.patch_embedder.position_embedding_table",
                             kSectionVision, section_bytes, pos_shape);
    const auto emb_proj =
        require_section_bf16(index, "model.embed_vision.embedding_projection.weight",
                             kSectionVision, section_bytes, proj_shape);

    VisionWeightSource src{};
    src.non_layer = VisionNonLayerOffsets{
        .input_proj = in_proj.first,
        .input_proj_bytes = in_proj.second,
        .position_embedding_table = pos_emb.first,
        .position_embedding_size = static_cast<size_t>(vc.position_embedding_size),
        .std_bias = 0U,
        .std_scale = 0U,
        .embed_vision_proj = emb_proj.first,
        .embed_vision_proj_bytes = emb_proj.second,
    };

    const std::array<uint64_t, 2U> ee_shape{e, e};
    const std::array<uint64_t, 2U> qkv_shape{3ULL * e, e};
    const std::array<uint64_t, 2U> gu_shape{2ULL * ffn, e};
    const std::array<uint64_t, 2U> e_ffn_shape{e, ffn};

    src.layers.reserve(static_cast<size_t>(vc.num_layers));
    for (int l = 0; l < vc.num_layers; ++l) {
        const uint64_t l_off = vc.slabs.layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = vc.slabs.layer_sizes[static_cast<size_t>(l)];
        uint64_t l_end = 0ULL;
        if ((l_off % kVisionAlignBytes) != 0ULL || l_sz == 0ULL ||
            !checked_add_u64(l_off, l_sz, l_end) || l_end > section_bytes) {
            throw BenchError(std::format("vision layer {} offset/size out of bounds", l));
        }
        src.layers.push_back(EncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });

        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) {
            const auto [abs_off, sz] = require_section_bf16(index, p + std::string(suffix),
                                                            kSectionVision, section_bytes, shape);
            if (abs_off < l_off || (abs_off - l_off) + sz > l_sz) {
                throw BenchError(
                    std::format("vision tensor '{}{}' outside layer {} blob", p, suffix, l));
            }
            const auto rel = static_cast<size_t>(abs_off - l_off);
            if (l == 0) {
                slot_off = rel;
            } else if (slot_off != rel) {
                throw BenchError(
                    std::format("vision layer {} relative offset mismatch for '{}'", l, suffix));
            }
        };

        auto& lo = src.layer_offsets;
        check_rel("input_layernorm.weight", e_shape, lo.input_layernorm);
        check_rel("self_attn.q_norm.weight", hd_shape, lo.q_norm);
        check_rel("self_attn.k_norm.weight", hd_shape, lo.k_norm);
        check_rel("self_attn.qkv_proj.weight", qkv_shape, lo.qkv_proj);
        check_rel("self_attn.o_proj.weight", ee_shape, lo.o_proj);
        check_rel("post_attention_layernorm.weight", e_shape, lo.post_attention_layernorm);
        check_rel("pre_feedforward_layernorm.weight", e_shape, lo.pre_feedforward_layernorm);
        check_rel("mlp.gate_up_proj.weight", gu_shape, lo.gate_up_proj);
        check_rel("mlp.down_proj.weight", e_ffn_shape, lo.down_proj);
        check_rel("post_feedforward_layernorm.weight", e_shape, lo.post_feedforward_layernorm);
    }

    return src;
}

[[nodiscard]] double compute_vit_embed2_flops(const encoders::gemma4_vit::Gemma4ViTConfig& cfg,
                                              int patches_per_img) noexcept {
    const double m = static_cast<double>(patches_per_img);
    const double soft = m / static_cast<double>(cfg.pooling_kernel_size * cfg.pooling_kernel_size);
    const double e = static_cast<double>(kVitEmbed);
    const double ffn = static_cast<double>(cfg.ffn_dim);
    const double out_d = static_cast<double>(cfg.out_dim);
    const double patch_k =
        3.0 * static_cast<double>(cfg.patch_size) * static_cast<double>(cfg.patch_size);

    const double patch_embed_flops = 2.0 * m * e * patch_k;
    const double layer_gemm_flops = (2.0 * m * (3.0 * e) * e) + (2.0 * m * e * e) +
                                    (2.0 * m * (2.0 * ffn) * e) + (2.0 * m * e * ffn);
    const double layer_attn_flops =
        4.0 * static_cast<double>(kVitHeads) * static_cast<double>(kVitHd) * m * m;
    const double embed_vision_flops = 2.0 * soft * out_d * e;
    return patch_embed_flops +
           (static_cast<double>(cfg.num_layers) * (layer_gemm_flops + layer_attn_flops)) +
           embed_vision_flops;
}

struct SyntheticRgbSingle {
    PinnedWarpArena arena;
    encoders::gemma4_vit::VisionImageInput image{};
};

[[nodiscard]] SyntheticRgbSingle make_synthetic_rgb_single(int width, int height) {
    const size_t img_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * size_t{3U};
    SyntheticRgbSingle out{};
    out.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(img_bytes),
                              "PinnedWarpArena::allocate_unregistered(vit_embed2 rgb8)");
    unwrap_result(out.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(vit_embed2 rgb8)");

    auto* const ptr = reinterpret_cast<uint8_t*>(out.arena.data());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t off =
                (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                size_t{3U};
            ptr[off + 0U] = static_cast<uint8_t>((x * 7 + y * 13) & 0xFF);
            ptr[off + 1U] = static_cast<uint8_t>((x * 11 + y * 5 + 64) & 0xFF);
            ptr[off + 2U] = static_cast<uint8_t>((x * 3 + y * 17 + 128) & 0xFF);
        }
    }
    out.image = encoders::gemma4_vit::VisionImageInput{
        .width = width,
        .height = height,
        .host_rgb8 = ptr,
        .rgb8_bytes = img_bytes,
    };
    return out;
}

void benchmark_vit_embed2(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                          const OpenedBenchWarp& opened,
                          const models::embeddinggemma2::EmbeddingGemma2Config& cfg,
                          const Embgemma2EncodersBenchOptions& options, bool want_vram,
                          bool want_enc, std::vector<BenchCase>& cases_out) {
    using namespace encoders::gemma4_vit;

    const SectionEntry* vision_sec = opened.file.find_section(kSectionVision);
    if (!cfg.vision.present || vision_sec == nullptr) {
        throw BenchError(".warp file missing required 'vision' section for embgemma2_encoders");
    }

    const Gemma4ViTConfig vit_cfg{
        .num_layers = cfg.vision.num_layers,
        .ffn_dim = cfg.vision.intermediate_size,
        .out_dim = cfg.vision.vision_out_dim,
        .patch_size = cfg.vision.patch_size,
        .pooling_kernel_size = cfg.vision.pooling_kernel_size,
        .max_soft_tokens = cfg.vision.max_soft_tokens,
        .rope_theta = cfg.vision.rope_theta,
        .rms_norm_eps = cfg.vision.rms_norm_eps,
    };
    const VisionWeightSource base_layout =
        build_embgemma2_vision_layout(opened.index, cfg.vision, vision_sec->size);

    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");
    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const L1TimingEnv timing{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = compute_stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    // 192 pages = 384 MiB reservoir: 64 MiB local slab (VRAM activations) + 256 MiB EncoderRegion.
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = 192ULL,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create(vit_embed2)");
    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg_comp(quiescer, to_vmm_stream(compute_stream.stream));
    const ScopedStreamRegistration reg_copy(quiescer, to_vmm_stream(copy_stream.stream));

    ScratchArena local_scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 64ULL * kMiB,
                                            .encoder_region_bytes = kVmmPageBytes,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(vit_embed2 local)");
    ScratchArena enc_scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 2ULL * kMiB,
                                            .encoder_region_bytes = 256ULL * kMiB,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(vit_embed2 enc)");

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_state;
    warp_check(cublas_state.init(CublasLtSession::shared(), static_cast<std::byte*>(cublas_ws.ptr),
                                 cublas_ws.bytes),
               "CublasLtPipelineState::init(vit_embed2)");
    CublasLtExecutor cublas(CublasLtSession::shared());
    warp_check(Gemma4ViTEmbed2::prepare(vit_cfg, cublas, cublas_state, compute_stream.stream),
               "Gemma4ViTEmbed2::prepare");

    const size_t out_elems =
        static_cast<size_t>(vit_cfg.max_soft_tokens) * static_cast<size_t>(vit_cfg.out_dim);
    const ScopedDeviceMem d_out_embeds(out_elems * sizeof(__nv_bfloat16));
    const SyntheticRgbSingle rgb = make_synthetic_rgb_single(kVitImgWidth, kVitImgHeight);
    const std::span<const VisionImageInput> imgs(&rgb.image, 1U);
    const double flops = compute_vit_embed2_flops(vit_cfg, kVitImgPatches);

    auto run_once = [&](const VisionWeightSource& src, Gemma4ViTRunStats& stats_out) {
        warp_check(Gemma4ViTEmbed2::encode(
                       vit_cfg, src, imgs, static_cast<__nv_bfloat16*>(d_out_embeds.ptr),
                       enc_scratch, cublas, cublas_state, compute_stream.stream, copy_stream.stream,
                       nullptr, nullptr, &stats_out, &local_scratch),
                   "Gemma4ViTEmbed2::encode");
        if (enc_scratch.encoder_mapped_pages() != 0U) {
            throw BenchError("Gemma4ViTEmbed2::encode left residual mapped EncoderRegion pages");
        }
    };

    if (want_vram) {
        CudaDeviceArena vram_weights =
            unwrap_result(CudaDeviceArena::allocate(static_cast<size_t>(vision_sec->size)),
                          "CudaDeviceArena::allocate(vit_embed2 vram)");
        (void)unwrap_result(WarpVramStreamer::stream_section(opened.file, kSectionVision,
                                                             vram_weights.data(),
                                                             vram_weights.size()),
                            "WarpVramStreamer::stream_section(vision)");

        VisionWeightSource vram_src = base_layout;
        vram_src.is_vram_resident = true;
        vram_src.vram_base =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_weights.data()));
        vram_src.vram_total_bytes = vram_weights.size();

        PinnedHostMemory::global().reset_peak();
        Gemma4ViTRunStats stats{};
        CaseTelemetry tel;
        const std::vector<double> samples =
            measure_timed_case(timing, false, [&]() { run_once(vram_src, stats); }, tel);
        const BenchStats bstats = compute_stats(samples);
        const double pinned_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

        BenchCase bc = make_l1_bench_case(kSuiteName, "vit_embed2_vram_1img", "vit_embed2_latency",
                                          "ms", "lower_is_better", bstats, tel, std::nullopt,
                                          compute_bf16_mfu_pct(flops, bstats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        bc.extras.emplace("image_width", static_cast<uint64_t>(kVitImgWidth));
        bc.extras.emplace("image_height", static_cast<uint64_t>(kVitImgHeight));
        bc.extras.emplace("total_patches", static_cast<uint64_t>(stats.total_patches));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(stats.total_soft_tokens));
        bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(stats.encoder_borrowed_pages));
        bc.extras.emplace("encoder_borrow_time_us", stats.encoder_borrow_time_us);
        cases_out.push_back(std::move(bc));
    }

    if (want_enc) {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::Portable;
        const PinnedWarpArena pinned_vis =
            unwrap_result(PinnedWarpLoader::load_section(opened.file, kSectionVision, pin_opts),
                          "PinnedWarpLoader::load_section(vision)");

        VisionWeightSource host_src = base_layout;
        host_src.is_vram_resident = false;
        host_src.host_base = pinned_vis.data();
        host_src.host_total_bytes = pinned_vis.size();
        const auto reg_ranges = pinned_vis.registered_ranges();
        host_src.pinned_ranges.reserve(reg_ranges.size());
        for (const auto r : reg_ranges) {
            host_src.pinned_ranges.push_back(PinnedRangeSpan{.base = r.data(), .size = r.size()});
        }

        PinnedHostMemory::global().reset_peak();
        Gemma4ViTRunStats stats{};
        CaseTelemetry tel;
        const std::vector<double> samples =
            measure_timed_case(timing, false, [&]() { run_once(host_src, stats); }, tel);
        const BenchStats bstats = compute_stats(samples);
        const double pinned_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

        BenchCase bc = make_l1_bench_case(
            kSuiteName, "vit_embed2_enc_region_1img", "vit_embed2_latency", "ms", "lower_is_better",
            bstats, tel, std::nullopt, compute_bf16_mfu_pct(flops, bstats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        bc.extras.emplace("image_width", static_cast<uint64_t>(kVitImgWidth));
        bc.extras.emplace("image_height", static_cast<uint64_t>(kVitImgHeight));
        bc.extras.emplace("total_patches", static_cast<uint64_t>(stats.total_patches));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(stats.total_soft_tokens));
        bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(stats.encoder_borrowed_pages));
        bc.extras.emplace("encoder_borrow_time_us", stats.encoder_borrow_time_us);
        cases_out.push_back(std::move(bc));
    }
}

// ---- Section 2: 12L UsmConformerAudio (VRAM 1s/10s/30s + EncoderRegion 30s) ----

[[nodiscard]] encoders::usm_conformer::AudioWeightSource
build_embgemma2_audio_layout(const WarpTensorIndex& index,
                             const models::embeddinggemma2::AudioMetaConfig& ac,
                             uint64_t section_bytes) {
    using namespace encoders::usm_conformer;

    const auto e = static_cast<uint64_t>(ac.hidden_size);
    const auto hd = static_cast<uint64_t>(ac.head_dim);
    const auto ffn = static_cast<uint64_t>(ac.intermediate_size);
    const auto out_proj = static_cast<uint64_t>(ac.output_proj_dims);
    const auto out_dim = static_cast<uint64_t>(ac.audio_out_dim);
    const auto c0 = static_cast<uint64_t>(ac.dsp.subsampling_c0);
    const auto c1 = static_cast<uint64_t>(ac.dsp.subsampling_c1);
    const auto conv_k = static_cast<uint64_t>(ac.dsp.conv_kernel_size);
    const uint64_t sscp_in = c1 * (static_cast<uint64_t>(ac.dsp.feature_size) / 4ULL);

    const std::array<uint64_t, 4U> c0_shape{c0, 1ULL, 3ULL, 3ULL};
    const std::array<uint64_t, 1U> n0_shape{c0};
    const std::array<uint64_t, 4U> c1_shape{c1, c0, 3ULL, 3ULL};
    const std::array<uint64_t, 1U> n1_shape{c1};
    const std::array<uint64_t, 2U> sscp_proj_shape{e, sscp_in};
    const std::array<uint64_t, 2U> out_proj_w_shape{out_proj, e};
    const std::array<uint64_t, 1U> out_proj_b_shape{out_proj};
    const std::array<uint64_t, 2U> emb_proj_shape{out_dim, out_proj};

    const std::string sscp = "model.audio_tower.subsample_conv_projection.";
    AudioWeightSource src{};
    src.non_layer = AudioNonLayerOffsets{
        .sscp_layer0_conv = require_section_bf16(index, sscp + "layer0.conv.weight", kSectionAudio,
                                                 section_bytes, c0_shape)
                                .first,
        .sscp_layer0_norm = require_section_bf16(index, sscp + "layer0.norm.weight", kSectionAudio,
                                                 section_bytes, n0_shape)
                                .first,
        .sscp_layer1_conv = require_section_bf16(index, sscp + "layer1.conv.weight", kSectionAudio,
                                                 section_bytes, c1_shape)
                                .first,
        .sscp_layer1_norm = require_section_bf16(index, sscp + "layer1.norm.weight", kSectionAudio,
                                                 section_bytes, n1_shape)
                                .first,
        .sscp_input_proj = require_section_bf16(index, sscp + "input_proj_linear.weight",
                                                kSectionAudio, section_bytes, sscp_proj_shape)
                               .first,
        .output_proj_weight = require_section_bf16(index, "model.audio_tower.output_proj.weight",
                                                   kSectionAudio, section_bytes, out_proj_w_shape)
                                  .first,
        .output_proj_bias = require_section_bf16(index, "model.audio_tower.output_proj.bias",
                                                 kSectionAudio, section_bytes, out_proj_b_shape)
                                .first,
        .embed_audio_proj =
            require_section_bf16(index, "model.embed_audio.embedding_projection.weight",
                                 kSectionAudio, section_bytes, emb_proj_shape)
                .first,
    };

    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 1U> hd_shape{hd};
    const std::array<uint64_t, 1U> s_shape{1ULL};
    const std::array<uint64_t, 2U> sq_shape{e, e};
    const std::array<uint64_t, 2U> ffn_up_shape{ffn, e};
    const std::array<uint64_t, 2U> ffn_dn_shape{e, ffn};
    const std::array<uint64_t, 2U> lconv_start_shape{2ULL * e, e};
    const std::array<uint64_t, 3U> dw_shape{e, 1ULL, conv_k};

    src.layers.reserve(static_cast<size_t>(ac.num_layers));
    for (int l = 0; l < ac.num_layers; ++l) {
        const uint64_t l_off = ac.slabs.layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = ac.slabs.layer_sizes[static_cast<size_t>(l)];
        uint64_t l_end = 0ULL;
        if ((l_off % kAudioAlignBytes) != 0ULL || l_sz == 0ULL ||
            !checked_add_u64(l_off, l_sz, l_end) || l_end > section_bytes) {
            throw BenchError(std::format("audio layer {} offset/size out of bounds", l));
        }
        src.layers.push_back(EncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });

        const std::string p = std::format("model.audio_tower.layers.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) {
            const auto [abs_off, sz] = require_section_bf16(index, p + std::string(suffix),
                                                            kSectionAudio, section_bytes, shape);
            if (abs_off < l_off || (abs_off - l_off) + sz > l_sz) {
                throw BenchError(
                    std::format("audio tensor '{}{}' outside layer {} blob", p, suffix, l));
            }
            const auto rel = static_cast<size_t>(abs_off - l_off);
            if (l == 0) {
                slot_off = rel;
            } else if (slot_off != rel) {
                throw BenchError(
                    std::format("audio layer {} relative offset mismatch for '{}'", l, suffix));
            }
        };

        auto check_clipped = [&](std::string_view base_rel, std::span<const uint64_t> w_shape,
                                 ClippableLinearOffsets& clo) {
            const std::string b(base_rel);
            check_rel(b + ".linear.weight", w_shape, clo.weight);
            check_rel(b + ".input_min", s_shape, clo.input_min);
            check_rel(b + ".input_max", s_shape, clo.input_max);
            check_rel(b + ".output_min", s_shape, clo.output_min);
            check_rel(b + ".output_max", s_shape, clo.output_max);
        };

        auto check_ffn = [&](std::string_view ff_rel, AudioFfnOffsets& ffo) {
            const std::string b(ff_rel);
            check_rel(b + ".pre_layer_norm.weight", e_shape, ffo.pre_layer_norm);
            check_clipped(b + ".ffw_layer_1", ffn_up_shape, ffo.ffw_layer_1);
            check_clipped(b + ".ffw_layer_2", ffn_dn_shape, ffo.ffw_layer_2);
            check_rel(b + ".post_layer_norm.weight", e_shape, ffo.post_layer_norm);
        };

        auto& lo = src.layer_offsets;
        check_ffn("feed_forward1", lo.feed_forward1);
        check_rel("norm_pre_attn.weight", e_shape, lo.norm_pre_attn);
        check_rel("self_attn.per_dim_scale", hd_shape, lo.per_dim_scale);
        check_clipped("self_attn.q_proj", sq_shape, lo.q_proj);
        check_clipped("self_attn.k_proj", sq_shape, lo.k_proj);
        check_clipped("self_attn.v_proj", sq_shape, lo.v_proj);
        check_rel("self_attn.relative_k_proj.weight", sq_shape, lo.relative_k_proj);
        check_clipped("self_attn.post", sq_shape, lo.post);
        check_rel("norm_post_attn.weight", e_shape, lo.norm_post_attn);
        check_rel("lconv1d.pre_layer_norm.weight", e_shape, lo.lconv_pre_layer_norm);
        check_clipped("lconv1d.linear_start", lconv_start_shape, lo.lconv_linear_start);
        check_rel("lconv1d.depthwise_conv1d.weight", dw_shape, lo.lconv_depthwise_conv1d);
        check_rel("lconv1d.conv_norm.weight", e_shape, lo.lconv_conv_norm);
        check_clipped("lconv1d.linear_end", sq_shape, lo.lconv_linear_end);
        check_ffn("feed_forward2", lo.feed_forward2);
        check_rel("norm_out.weight", e_shape, lo.norm_out);
    }

    return src;
}

[[nodiscard]] double compute_conformer_attn_flops(int tokens, int num_heads, int head_dim,
                                                  int window_left) noexcept {
    double active_pairs = 0.0;
    for (int q = 0; q < tokens; ++q) {
        active_pairs += static_cast<double>(std::min(q + 1, window_left));
    }
    // Q*K + Q*R + P*V = 6 * num_heads * head_dim FLOPs per valid (q, k) pair.
    return 6.0 * static_cast<double>(num_heads) * static_cast<double>(head_dim) * active_pairs;
}

[[nodiscard]] double compute_conformer_flops(const encoders::usm_conformer::UsmConformerConfig& cfg,
                                             int mel_frames, int soft_tokens) noexcept {
    const double t1 = static_cast<double>((mel_frames + 1) / 2);
    const double t2 = static_cast<double>(soft_tokens);
    const double e = static_cast<double>(cfg.hidden_size);
    const double ffn = static_cast<double>(cfg.ffn_dim);
    const double op = static_cast<double>(cfg.output_proj_dims);
    const double od = static_cast<double>(cfg.out_dim);

    const double sscp_l0 = 2.0 * (t1 * 64.0) * 128.0 * 9.0;
    const double sscp_l1 = 2.0 * (t2 * 32.0) * 32.0 * (128.0 * 9.0);
    const double sscp_proj = 2.0 * t2 * e * e;

    const double ffn_flops = 2.0 * ((2.0 * t2 * ffn * e) + (2.0 * t2 * e * ffn));
    const double attn_proj = (4.0 * 2.0 * t2 * e * e) + (2.0 * 13.0 * e * e);
    const double attn_core = compute_conformer_attn_flops(soft_tokens, cfg.num_heads, cfg.head_dim,
                                                          cfg.attention_context_left);
    const double lconv_flops =
        (2.0 * t2 * (2.0 * e) * e) + (2.0 * t2 * e * e) + (2.0 * t2 * e * 5.0);
    const double per_layer = ffn_flops + attn_proj + attn_core + lconv_flops;
    const double tail = (2.0 * t2 * op * e) + (2.0 * t2 * od * op);
    return sscp_l0 + sscp_l1 + sscp_proj + (static_cast<double>(cfg.num_layers) * per_layer) + tail;
}

struct SyntheticMelSingle {
    PinnedWarpArena arena;
    encoders::usm_conformer::AudioMelClipInput clip{};
};

[[nodiscard]] SyntheticMelSingle make_synthetic_mel_single(int mel_frames) {
    const size_t floats = static_cast<size_t>(mel_frames) * size_t{128U};
    SyntheticMelSingle out{};
    out.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(floats * sizeof(float)),
                              "PinnedWarpArena::allocate_unregistered(conformer mel128)");
    unwrap_result(out.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(conformer mel128)");

    auto* const ptr = reinterpret_cast<float*>(out.arena.data());
    for (int f = 0; f < mel_frames; ++f) {
        for (int b = 0; b < 128; ++b) {
            const float v = -4.0F + (2.5F * std::sin((0.031F * static_cast<float>(f)) +
                                                     (0.11F * static_cast<float>(b))));
            ptr[(static_cast<size_t>(f) * size_t{128U}) + static_cast<size_t>(b)] = v;
        }
    }
    out.clip = encoders::usm_conformer::AudioMelClipInput{
        .mel_frames = mel_frames,
        .host_mel128 = ptr,
        .mel128_floats = floats,
    };
    return out;
}

void benchmark_conformer_audio(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                               const OpenedBenchWarp& opened,
                               const models::embeddinggemma2::EmbeddingGemma2Config& cfg,
                               const Embgemma2EncodersBenchOptions& options, bool want_vram_1s,
                               bool want_vram_10s, bool want_vram_30s, bool want_enc_30s,
                               std::vector<BenchCase>& cases_out) {
    using namespace encoders::usm_conformer;

    const SectionEntry* audio_sec = opened.file.find_section(kSectionAudio);
    if (!cfg.audio.present || audio_sec == nullptr) {
        throw BenchError(".warp file missing required 'audio' section for embgemma2_encoders");
    }

    const UsmConformerConfig audio_cfg{
        .num_layers = cfg.audio.num_layers,
        .hidden_size = cfg.audio.hidden_size,
        .num_heads = cfg.audio.num_heads,
        .head_dim = cfg.audio.head_dim,
        .ffn_dim = cfg.audio.intermediate_size,
        .output_proj_dims = cfg.audio.output_proj_dims,
        .out_dim = cfg.audio.audio_out_dim,
        .feature_size = cfg.audio.dsp.feature_size,
        .subsampling_c0 = cfg.audio.dsp.subsampling_c0,
        .subsampling_c1 = cfg.audio.dsp.subsampling_c1,
        .conv_kernel_size = cfg.audio.dsp.conv_kernel_size,
        .attention_chunk_size = cfg.audio.attn.chunk_size,
        .attention_context_left = cfg.audio.attn.context_left,
        .attention_context_right = cfg.audio.attn.context_right,
        .max_mel_frames = cfg.audio.dsp.max_mel_frames,
        .max_soft_tokens = cfg.audio.dsp.max_soft_tokens,
        .attention_logit_cap = cfg.audio.attn.logit_cap,
        .attention_invalid_logits_value = cfg.audio.attn.invalid_logits_value,
        .gradient_clipping = cfg.audio.attn.gradient_clipping,
        .residual_weight = cfg.audio.attn.residual_weight,
        .rms_norm_eps = cfg.audio.attn.rms_norm_eps,
    };
    const AudioWeightSource base_layout =
        build_embgemma2_audio_layout(opened.index, cfg.audio, audio_sec->size);

    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");
    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const L1TimingEnv timing{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = compute_stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = 280ULL,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create(conformer)");
    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg_comp(quiescer, to_vmm_stream(compute_stream.stream));
    const ScopedStreamRegistration reg_copy(quiescer, to_vmm_stream(copy_stream.stream));

    ScratchArena local_scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 64ULL * kMiB,
                                            .encoder_region_bytes = kVmmPageBytes,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(conformer local)");
    ScratchArena enc_scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 16ULL * kMiB,
                                            .encoder_region_bytes = 384ULL * kMiB,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(conformer enc)");

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_state;
    warp_check(cublas_state.init(CublasLtSession::shared(), static_cast<std::byte*>(cublas_ws.ptr),
                                 cublas_ws.bytes),
               "CublasLtPipelineState::init(conformer)");
    CublasLtExecutor cublas(CublasLtSession::shared());
    warp_check(UsmConformerAudio::prepare(audio_cfg, cublas, cublas_state, compute_stream.stream),
               "UsmConformerAudio::prepare");

    const size_t max_out_elems =
        static_cast<size_t>(audio_cfg.max_soft_tokens) * static_cast<size_t>(audio_cfg.out_dim);
    const ScopedDeviceMem d_out_embeds(max_out_elems * sizeof(__nv_bfloat16));

    auto run_once = [&](const AudioWeightSource& src, const AudioMelClipInput& clip,
                        UsmConformerRunStats& stats_out) {
        const std::span<const AudioMelClipInput> clips(&clip, 1U);
        warp_check(UsmConformerAudio::encode(
                       audio_cfg, src, clips, static_cast<__nv_bfloat16*>(d_out_embeds.ptr),
                       &enc_scratch, &local_scratch, cublas, cublas_state, compute_stream.stream,
                       copy_stream.stream, nullptr, nullptr, &stats_out),
                   "UsmConformerAudio::encode");
        if (enc_scratch.encoder_mapped_pages() != 0U) {
            throw BenchError("UsmConformerAudio::encode left residual mapped EncoderRegion pages");
        }
    };

    if (want_vram_1s || want_vram_10s || want_vram_30s) {
        CudaDeviceArena vram_audio =
            unwrap_result(CudaDeviceArena::allocate(static_cast<size_t>(audio_sec->size)),
                          "CudaDeviceArena::allocate(conformer vram)");
        (void)unwrap_result(WarpVramStreamer::stream_section(opened.file, kSectionAudio,
                                                             vram_audio.data(), vram_audio.size()),
                            "WarpVramStreamer::stream_section(audio)");

        AudioWeightSource vram_src = base_layout;
        vram_src.is_vram_resident = true;
        vram_src.vram_base =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_audio.data()));
        vram_src.vram_total_bytes = vram_audio.size();

        struct DurationSpec {
            const char* id;
            int mel_frames;
            bool enabled;
        };
        const std::array<DurationSpec, 3U> specs{{
            {.id = "conformer_audio_vram_1s", .mel_frames = kAudMel1s, .enabled = want_vram_1s},
            {.id = "conformer_audio_vram_10s", .mel_frames = kAudMel10s, .enabled = want_vram_10s},
            {.id = "conformer_audio_vram_30s", .mel_frames = kAudMel30s, .enabled = want_vram_30s},
        }};

        for (const DurationSpec& ds : specs) {
            if (!ds.enabled) {
                continue;
            }
            const SyntheticMelSingle mel = make_synthetic_mel_single(ds.mel_frames);
            PinnedHostMemory::global().reset_peak();
            UsmConformerRunStats stats{};
            CaseTelemetry tel;
            const std::vector<double> samples = measure_timed_case(
                timing, false, [&]() { run_once(vram_src, mel.clip, stats); }, tel);
            const BenchStats bstats = compute_stats(samples);
            const int soft_tokens = UsmConformerAudio::compute_sscp_tokens(ds.mel_frames);
            const double flops = compute_conformer_flops(audio_cfg, ds.mel_frames, soft_tokens);
            const double pinned_mib =
                static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

            BenchCase bc = make_l1_bench_case(kSuiteName, ds.id, "conformer_audio_latency", "ms",
                                              "lower_is_better", bstats, tel, std::nullopt,
                                              compute_bf16_mfu_pct(flops, bstats.p50, roofline));
            bc.pinned_ram_peak_mib = pinned_mib;
            bc.extras.emplace("mel_frames", static_cast<uint64_t>(ds.mel_frames));
            bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(soft_tokens));
            bc.extras.emplace("borrowed_pages",
                              static_cast<uint64_t>(stats.encoder_borrowed_pages));
            bc.extras.emplace("encoder_borrow_time_us", stats.encoder_borrow_time_us);
            cases_out.push_back(std::move(bc));
        }
    }

    if (want_enc_30s) {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::Portable;
        const PinnedWarpArena pinned_aud =
            unwrap_result(PinnedWarpLoader::load_section(opened.file, kSectionAudio, pin_opts),
                          "PinnedWarpLoader::load_section(audio)");

        AudioWeightSource host_src = base_layout;
        host_src.is_vram_resident = false;
        host_src.host_base = pinned_aud.data();
        host_src.host_total_bytes = pinned_aud.size();
        const auto reg_ranges = pinned_aud.registered_ranges();
        host_src.pinned_ranges.reserve(reg_ranges.size());
        for (const auto r : reg_ranges) {
            host_src.pinned_ranges.push_back(PinnedRangeSpan{.base = r.data(), .size = r.size()});
        }

        const SyntheticMelSingle mel_30s = make_synthetic_mel_single(kAudMel30s);
        PinnedHostMemory::global().reset_peak();
        UsmConformerRunStats stats{};
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, false, [&]() { run_once(host_src, mel_30s.clip, stats); }, tel);
        const BenchStats bstats = compute_stats(samples);
        const double flops = compute_conformer_flops(audio_cfg, kAudMel30s, kAudTokens30s);
        const double pinned_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

        BenchCase bc =
            make_l1_bench_case(kSuiteName, "conformer_audio_enc_region_30s",
                               "conformer_audio_latency", "ms", "lower_is_better", bstats, tel,
                               std::nullopt, compute_bf16_mfu_pct(flops, bstats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        bc.extras.emplace("mel_frames", static_cast<uint64_t>(kAudMel30s));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(kAudTokens30s));
        bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(stats.encoder_borrowed_pages));
        bc.extras.emplace("encoder_borrow_time_us", stats.encoder_borrow_time_us);
        cases_out.push_back(std::move(bc));
    }
}

// ---- Section 3: Isolated 12x24 Causal-Left Conformer Local Attention (30s = 750 tokens) ----

void read_audio_tensor_into_device(const OpenedBenchWarp& opened, const SectionEntry& audio_sec,
                                   std::string_view tensor_name,
                                   std::span<const uint64_t> expected_shape,
                                   ScopedDeviceMem& dst_dev) {
    const auto [rel_off, sz] = require_section_bf16(opened.index, tensor_name, kSectionAudio,
                                                    audio_sec.size, expected_shape);
    std::vector<std::byte> host_buf(sz);
    (void)unwrap_result(opened.file.read_range_into(audio_sec.offset + rel_off, sz, host_buf.data(),
                                                    1U, WarpReadMode::BufferedOnly),
                        "WarpFile::read_range_into(audio tensor)");
    dst_dev = ScopedDeviceMem(sz);
    cuda_check(cudaMemcpy(dst_dev.ptr, host_buf.data(), sz, cudaMemcpyHostToDevice),
               "cudaMemcpy(audio tensor)");
}

void benchmark_conformer_attn_12x24(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                                    const OpenedBenchWarp& opened,
                                    const models::embeddinggemma2::EmbeddingGemma2Config& cfg,
                                    const Embgemma2EncodersBenchOptions& options,
                                    std::vector<BenchCase>& cases_out) {
    using namespace encoders::usm_conformer;

    const SectionEntry* audio_sec = opened.file.find_section(kSectionAudio);
    if (!cfg.audio.present || audio_sec == nullptr) {
        throw BenchError(".warp file missing required 'audio' section for conformer_attn_12x24");
    }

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

    const size_t qkv_elems =
        static_cast<size_t>(kAudTokens30s) * static_cast<size_t>(UsmConformerAudio::kHiddenSize);
    const size_t rel_elems = static_cast<size_t>(UsmConformerAudio::kRelPosLen) *
                             static_cast<size_t>(UsmConformerAudio::kHiddenSize);

    const ScopedDeviceMem d_q(qkv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_k(qkv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_v(qkv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_rel_k(rel_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(qkv_elems * sizeof(__nv_bfloat16));

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_q.ptr), qkv_elems, -1.0F, 2.0F, 501U,
                     stream.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_k.ptr), qkv_elems, -1.0F, 2.0F, 502U,
                     stream.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_v.ptr), qkv_elems, -1.0F, 2.0F, 503U,
                     stream.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_rel_k.ptr), rel_elems, -0.5F, 1.0F, 504U,
                     stream.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, stream.stream), "memset(conformer out)");

    const std::array<uint64_t, 1U> hd_shape{static_cast<uint64_t>(UsmConformerAudio::kHeadDim)};
    const std::array<uint64_t, 1U> scalar_shape{1ULL};
    ScopedDeviceMem d_pds;
    ScopedDeviceMem d_q_min;
    ScopedDeviceMem d_q_max;
    ScopedDeviceMem d_k_min;
    ScopedDeviceMem d_k_max;
    ScopedDeviceMem d_v_min;
    ScopedDeviceMem d_v_max;
    ScopedDeviceMem d_post_min;
    ScopedDeviceMem d_post_max;

    const std::string p = "model.audio_tower.layers.0.self_attn.";
    read_audio_tensor_into_device(opened, *audio_sec, p + "per_dim_scale", hd_shape, d_pds);
    read_audio_tensor_into_device(opened, *audio_sec, p + "q_proj.output_min", scalar_shape,
                                  d_q_min);
    read_audio_tensor_into_device(opened, *audio_sec, p + "q_proj.output_max", scalar_shape,
                                  d_q_max);
    read_audio_tensor_into_device(opened, *audio_sec, p + "k_proj.output_min", scalar_shape,
                                  d_k_min);
    read_audio_tensor_into_device(opened, *audio_sec, p + "k_proj.output_max", scalar_shape,
                                  d_k_max);
    read_audio_tensor_into_device(opened, *audio_sec, p + "v_proj.output_min", scalar_shape,
                                  d_v_min);
    read_audio_tensor_into_device(opened, *audio_sec, p + "v_proj.output_max", scalar_shape,
                                  d_v_max);
    read_audio_tensor_into_device(opened, *audio_sec, p + "post.input_min", scalar_shape,
                                  d_post_min);
    read_audio_tensor_into_device(opened, *audio_sec, p + "post.input_max", scalar_shape,
                                  d_post_max);

    namespace aud_detail = encoders::usm_conformer::detail;
    std::vector<aud_detail::AudioAttnBlockDesc> h_blocks;
    h_blocks.reserve(static_cast<size_t>(kAudBlocks30s));
    for (int b = 0; b < kAudBlocks30s; ++b) {
        h_blocks.push_back(aud_detail::AudioAttnBlockDesc{
            .clip_offset = 0,
            .clip_len = kAudTokens30s,
            .q_start = b * UsmConformerAudio::kAttnChunkSize,
            .pad0 = 0,
        });
    }
    const ScopedDeviceMem d_blocks(h_blocks.size() * sizeof(aud_detail::AudioAttnBlockDesc));
    cuda_check(cudaMemcpyAsync(d_blocks.ptr, h_blocks.data(), d_blocks.bytes,
                               cudaMemcpyHostToDevice, stream.stream),
               "cudaMemcpyAsync(conformer blocks)");
    cuda_check(cudaStreamSynchronize(stream.stream), "sync(conformer_attn init)");

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, true,
        [&]() {
            const PdlScope pdl_scope;
            warp_check(aud_detail::launch_conformer_local_attn_12x24_bf16(
                           static_cast<const __nv_bfloat16*>(d_q.ptr),
                           static_cast<const __nv_bfloat16*>(d_k.ptr),
                           static_cast<const __nv_bfloat16*>(d_v.ptr),
                           static_cast<const __nv_bfloat16*>(d_rel_k.ptr),
                           static_cast<const __nv_bfloat16*>(d_pds.ptr),
                           static_cast<const __nv_bfloat16*>(d_q_min.ptr),
                           static_cast<const __nv_bfloat16*>(d_q_max.ptr),
                           static_cast<const __nv_bfloat16*>(d_k_min.ptr),
                           static_cast<const __nv_bfloat16*>(d_k_max.ptr),
                           static_cast<const __nv_bfloat16*>(d_v_min.ptr),
                           static_cast<const __nv_bfloat16*>(d_v_max.ptr),
                           static_cast<const __nv_bfloat16*>(d_post_min.ptr),
                           static_cast<const __nv_bfloat16*>(d_post_max.ptr),
                           static_cast<const aud_detail::AudioAttnBlockDesc*>(d_blocks.ptr),
                           static_cast<int>(h_blocks.size()),
                           static_cast<__nv_bfloat16*>(d_out.ptr), cfg.audio.attn.logit_cap,
                           cfg.audio.attn.invalid_logits_value, true, stream.stream),
                       "launch_conformer_local_attn_12x24_bf16");
        },
        tel);

    const BenchStats stats = compute_stats(samples);
    const uint64_t dram_bytes = (4ULL * qkv_elems + rel_elems) * sizeof(__nv_bfloat16);
    const double flops =
        compute_conformer_attn_flops(kAudTokens30s, UsmConformerAudio::kNumHeads,
                                     UsmConformerAudio::kHeadDim, cfg.audio.attn.context_left);
    BenchCase bc = make_l1_bench_case(
        kSuiteName, "conformer_attn_12x24_30s", "conformer_local_attn_latency", "ms",
        "lower_is_better", stats, tel, compute_bw_mbu_pct(dram_bytes, stats.p50, roofline),
        compute_bf16_mfu_pct(flops, stats.p50, roofline));
    bc.extras.emplace("tokens", static_cast<uint64_t>(kAudTokens30s));
    bc.extras.emplace("num_blocks", static_cast<uint64_t>(h_blocks.size()));
    cases_out.push_back(std::move(bc));
}

// ---- Section 4: Non-Paged Bidirectional SWA (|q-k|<=512, HD=256) & Split-D (HD=512) ----

void benchmark_nonpaged_attn_case(const L1TimingEnv& timing, const ProberRoofline& roofline,
                                  const char* id, const char* metric, int n_head, int n_kv,
                                  int head_dim, int32_t window_size, uint32_t seed_base,
                                  std::vector<BenchCase>& cases_out) {
    const attn::AttnNonPagedConfig cfg{
        .n_head = n_head,
        .n_kv = n_kv,
        .head_dim = head_dim,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
        .window_size = window_size,
    };
    warp_check(attn::attn_nonpaged_prepare(cfg), "attn_nonpaged_prepare");

    const std::array<int32_t, 2U> cu{0, kAttnSeqLen};
    std::vector<attn::AttnNonPagedQTileDesc> h_tiles;
    warp_check(attn::build_nonpaged_varlen_q_tiles(cu, cu, kAttnSeqLen, kAttnSeqLen, h_tiles),
               "build_nonpaged_varlen_q_tiles");

    const size_t qo_elems = static_cast<size_t>(kAttnSeqLen) * static_cast<size_t>(n_head) *
                            static_cast<size_t>(head_dim);
    const size_t kv_elems = static_cast<size_t>(kAttnSeqLen) * static_cast<size_t>(n_kv) *
                            static_cast<size_t>(head_dim);

    const ScopedDeviceMem d_q(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_k(kv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_v(kv_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_tiles(h_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc));

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_q.ptr), qo_elems, -0.5F, 1.0F, seed_base,
                     timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_k.ptr), kv_elems, -0.5F, 1.0F, seed_base + 1U,
                     timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(d_v.ptr), kv_elems, -0.5F, 1.0F, seed_base + 2U,
                     timing.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, timing.stream), "memset(attn_nonpaged)");
    cuda_check(cudaMemcpyAsync(d_tiles.ptr, h_tiles.data(), d_tiles.bytes, cudaMemcpyHostToDevice,
                               timing.stream),
               "cudaMemcpyAsync(attn_nonpaged tiles)");
    cuda_check(cudaStreamSynchronize(timing.stream), "sync(attn_nonpaged init)");

    const attn::AttnNonPagedParams params{
        .q = static_cast<const __nv_bfloat16*>(d_q.ptr),
        .k = static_cast<const __nv_bfloat16*>(d_k.ptr),
        .v = static_cast<const __nv_bfloat16*>(d_v.ptr),
        .out = static_cast<__nv_bfloat16*>(d_out.ptr),
        .total_q = kAttnSeqLen,
        .total_k = kAttnSeqLen,
        .d_tiles = static_cast<const attn::AttnNonPagedQTileDesc*>(d_tiles.ptr),
        .num_q_tiles = static_cast<int>(h_tiles.size()),
        .cfg = cfg,
        .window_size = window_size,
    };

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        timing, true,
        [&]() {
            const PdlScope pdl_scope;
            warp_check(attn::attn_nonpaged_bf16(params, timing.stream), "attn_nonpaged_bf16");
        },
        tel);

    const BenchStats stats = compute_stats(samples);
    const double flops = attn::attn_nonpaged_tiles_active_flops(n_head, head_dim, h_tiles);
    const uint64_t dram_bytes = (2ULL * qo_elems + 2ULL * kv_elems) * sizeof(__nv_bfloat16);
    BenchCase bc = make_l1_bench_case(kSuiteName, id, metric, "ms", "lower_is_better", stats, tel,
                                      compute_bw_mbu_pct(dram_bytes, stats.p50, roofline),
                                      compute_bf16_mfu_pct(flops, stats.p50, roofline));
    bc.extras.emplace("n_head", static_cast<uint64_t>(n_head));
    bc.extras.emplace("n_kv", static_cast<uint64_t>(n_kv));
    bc.extras.emplace("head_dim", static_cast<uint64_t>(head_dim));
    bc.extras.emplace("seq_len", static_cast<uint64_t>(kAttnSeqLen));
    bc.extras.emplace("window_size", static_cast<uint64_t>(window_size));
    cases_out.push_back(std::move(bc));
}

void benchmark_nonpaged_attn_embgemma2(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                                       const Embgemma2EncodersBenchOptions& options, bool want_swa,
                                       bool want_splitd, std::vector<BenchCase>& cases_out) {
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

    if (want_swa) {
        benchmark_nonpaged_attn_case(timing, roofline, "attn_nonpaged_swa512_hd256_b1_s512",
                                     "attn_nonpaged_swa512_latency", kAttnSwaHeads, kAttnSwaKvHeads,
                                     kAttnSwaHd, kAttnSwaWindow, 601U, cases_out);
    }
    if (want_splitd) {
        benchmark_nonpaged_attn_case(timing, roofline, "attn_nonpaged_splitd_hd512_b1_s512",
                                     "attn_nonpaged_splitd_latency", kAttnSplitDHeads,
                                     kAttnSplitDKvHeads, kAttnSplitDHd, 0, 701U, cases_out);
    }
}

} // namespace

BenchResult run_embgemma2_encoders_bench(const Embgemma2EncodersBenchOptions& options) {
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

    const auto filter_res = parse_l1_embgemma2_case_filter(options.case_filter);
    if (!filter_res.ok()) {
        throw std::invalid_argument(filter_res.error);
    }
    const std::vector<std::string>& selected_cases = *filter_res.value;
    auto is_enabled = [&](std::string_view id) noexcept {
        return selected_cases.empty() ||
               std::ranges::find(selected_cases, id) != selected_cases.end();
    };

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    if (opened.file.header().arch_id != static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2)) {
        throw BenchError("--suite embgemma2_encoders requires an EMBEDDING_GEMMA2 .warp file");
    }
    const std::string meta_text =
        unwrap_result(opened.file.read_section_text("meta"), "read_section_text(meta)");
    const models::embeddinggemma2::EmbeddingGemma2Config cfg =
        unwrap_result(models::embeddinggemma2::parse_embedding_gemma2_config(meta_text),
                      "parse_embedding_gemma2_config");

    result.model_id = opened.model_id.value_or(cfg.model_id);
    result.model_sha256 = opened.file.header_sha256_hex();

    const bool want_vit_vram = is_enabled("vit_embed2_vram_1img");
    const bool want_vit_enc = is_enabled("vit_embed2_enc_region_1img");
    if (want_vit_vram || want_vit_enc) {
        benchmark_vit_embed2(ctx, roofline, opened, cfg, options, want_vit_vram, want_vit_enc,
                             result.cases);
    }

    const bool want_aud_1s = is_enabled("conformer_audio_vram_1s");
    const bool want_aud_10s = is_enabled("conformer_audio_vram_10s");
    const bool want_aud_30s = is_enabled("conformer_audio_vram_30s");
    const bool want_aud_enc = is_enabled("conformer_audio_enc_region_30s");
    if (want_aud_1s || want_aud_10s || want_aud_30s || want_aud_enc) {
        benchmark_conformer_audio(ctx, roofline, opened, cfg, options, want_aud_1s, want_aud_10s,
                                  want_aud_30s, want_aud_enc, result.cases);
    }

    if (is_enabled("conformer_attn_12x24_30s")) {
        benchmark_conformer_attn_12x24(ctx, roofline, opened, cfg, options, result.cases);
    }

    const bool want_swa = is_enabled("attn_nonpaged_swa512_hd256_b1_s512");
    const bool want_splitd = is_enabled("attn_nonpaged_splitd_hd512_b1_s512");
    if (want_swa || want_splitd) {
        benchmark_nonpaged_attn_embgemma2(ctx, roofline, options, want_swa, want_splitd,
                                          result.cases);
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
