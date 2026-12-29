#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "embeddinggemma2/embgemma2_engine.hpp"
#include "l2_flush.hpp"
#include "qwen_vit/qwen_vit.hpp"
#include "warp.h"
#include "warp/checked_math.hpp"
#include "warp/core/embed_facade.hpp"
#include "warp/core/pipeline_b_runtime.hpp"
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
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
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

constexpr std::string_view kSuiteName = "qwen_vit";
constexpr size_t kCublasWorkspaceBytes = 32ULL * kMiB;
constexpr double kP0UltraSlaMs = 2.0;

constexpr std::array<int32_t, 32U> kP0UltraEmbedTokens = {
    2,   105, 2364, 107,  1200, 1450, 2301, 4096, 8192, 512,  777,  888,  999,  1234, 2345, 3456,
    456, 789, 1024, 2048, 3072, 4097, 5000, 6000, 7000, 8000, 9000, 1111, 2222, 3333, 4444, 106,
};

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

struct LoadedQwenViTSection {
    encoders::qwen_vit::QwenViTConfig cfg{};
    PinnedWarpArena pinned;
    PinnedWarpArena pinned_folded;
    encoders::qwen_vit::QwenViTWeightSource host_src{};
};

[[nodiscard]] std::pair<size_t, size_t>
require_qwen_vis_tensor(const WarpTensorIndex& index, std::string_view name,
                        uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        throw BenchError(std::format("missing qwen_vit tensor '{}' in tensors.index", name));
    }
    if (desc->section != kSectionVision || desc->codec != WarpCodec::BF16) {
        throw BenchError(std::format("qwen_vit tensor '{}' expected vision/BF16", name));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        throw BenchError(std::format("qwen_vit tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if ((desc->data_offset % encoders::qwen_vit::kQwenVisionAlignBytes) != 0ULL ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        throw BenchError(std::format("qwen_vit tensor '{}' alignment/bounds violation", name));
    }
    return {static_cast<size_t>(desc->data_offset), static_cast<size_t>(desc->data_size)};
}

[[nodiscard]] LoadedQwenViTSection load_qwen_vit_section(const OpenedBenchWarp& opened) {
    using namespace encoders::qwen_vit;

    const SectionEntry* vision_sec = opened.file.find_section(kSectionVision);
    if (vision_sec == nullptr) {
        throw BenchError(".warp file missing required 'vision' section for --suite qwen_vit");
    }

    const std::string meta_text =
        unwrap_result(opened.file.read_section_text("meta"), "read_section_text(meta)");
    const nlohmann::json meta = nlohmann::json::parse(meta_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object() || !meta.contains("vision_config") ||
        !meta["vision_config"].is_object()) {
        throw BenchError(".warp meta missing vision_config object");
    }
    const nlohmann::json& vc = meta["vision_config"];
    if (vc.value("vision_arch", std::string{}) != "qwen_vit") {
        throw BenchError(
            "--suite qwen_vit requires a .warp file with meta.vision_config.vision_arch == "
            "'qwen_vit'");
    }

    LoadedQwenViTSection out{};
    QwenViTConfig& cfg = out.cfg;
    cfg.num_layers = vc.at("num_layers").get<uint32_t>();
    cfg.hidden_size = vc.at("hidden_size").get<uint32_t>();
    cfg.num_heads = vc.at("num_heads").get<uint32_t>();
    cfg.head_dim = vc.at("head_dim").get<uint32_t>();
    cfg.padded_head_dim = static_cast<uint32_t>(round_up_u64(cfg.head_dim, 16ULL));
    cfg.intermediate_size = vc.at("intermediate_size").get<uint32_t>();
    cfg.out_hidden_size = vc.at("out_hidden_size").get<uint32_t>();
    cfg.patch_size = vc.at("patch_size").get<uint32_t>();
    cfg.spatial_merge_size = vc.at("spatial_merge_size").get<uint32_t>();
    cfg.temporal_patch_size = vc.at("temporal_patch_size").get<uint32_t>();
    cfg.num_position_embeddings = vc.at("num_position_embeddings").get<uint32_t>();
    cfg.rope_theta = static_cast<float>(vc.at("rope_theta").get<double>());
    cfg.non_layer_bytes = vc.at("non_layer_bytes").get<uint64_t>();
    cfg.max_layer_bytes = vc.at("max_layer_bytes").get<uint64_t>();
    cfg.merger_offset = vc.at("merger_offset").get<uint64_t>();
    cfg.merger_bytes = vc.at("merger_bytes").get<uint64_t>();
    cfg.layer_offsets = vc.at("layer_offsets").get<std::vector<uint64_t>>();
    cfg.layer_sizes = vc.at("layer_sizes").get<std::vector<uint64_t>>();
    cfg.encoder_borrow_pages = vc.at("encoder_borrow_pages").get<uint32_t>();

    if (cfg.layer_offsets.size() != cfg.num_layers || cfg.layer_sizes.size() != cfg.num_layers) {
        throw BenchError("vision_config layer_offsets/layer_sizes count mismatch");
    }

    PinnedLoadOptions pin_opts{};
    pin_opts.register_mode = HostRegisterMode::Portable;
    out.pinned =
        unwrap_result(PinnedWarpLoader::load_section(opened.file, kSectionVision, pin_opts),
                      "PinnedWarpLoader::load_section(vision)");

    const uint64_t sec_bytes = vision_sec->size;
    const uint64_t e = cfg.hidden_size;
    const uint64_t ffn = cfg.intermediate_size;
    const uint64_t out_d = cfg.out_hidden_size;
    const uint64_t merge_area =
        static_cast<uint64_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
    const uint64_t merged_dim = e * merge_area;

    const std::array<uint64_t, 5U> patch_w_shape{e, 3ULL, cfg.temporal_patch_size, cfg.patch_size,
                                                 cfg.patch_size};
    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 2U> pos_shape{cfg.num_position_embeddings, e};
    const std::array<uint64_t, 2U> qkv_w_shape{3ULL * e, e};
    const std::array<uint64_t, 1U> qkv_b_shape{3ULL * e};
    const std::array<uint64_t, 2U> ee_shape{e, e};
    const std::array<uint64_t, 2U> fc1_w_shape{ffn, e};
    const std::array<uint64_t, 1U> fc1_b_shape{ffn};
    const std::array<uint64_t, 2U> fc2_w_shape{e, ffn};
    const std::array<uint64_t, 2U> m_fc1_w_shape{merged_dim, merged_dim};
    const std::array<uint64_t, 1U> m_fc1_b_shape{merged_dim};
    const std::array<uint64_t, 2U> m_fc2_w_shape{out_d, merged_dim};
    const std::array<uint64_t, 1U> m_fc2_b_shape{out_d};

    const auto pe_w = require_qwen_vis_tensor(opened.index, "model.visual.patch_embed.proj.weight",
                                              sec_bytes, patch_w_shape);
    const auto pe_b = require_qwen_vis_tensor(opened.index, "model.visual.patch_embed.proj.bias",
                                              sec_bytes, e_shape);
    const auto pos_w = require_qwen_vis_tensor(opened.index, "model.visual.pos_embed.weight",
                                               sec_bytes, pos_shape);

    QwenViTWeightSource src{};
    src.is_vram_resident = false;
    src.host_base = out.pinned.data();
    src.host_total_bytes = out.pinned.size();
    for (const auto r : out.pinned.registered_ranges()) {
        src.pinned_ranges.push_back(QwenPinnedRangeSpan{.base = r.data(), .size = r.size()});
    }
    src.non_layer = QwenViTNonLayerOffsets{
        .patch_embed_proj_w = pe_w.first,
        .patch_embed_proj_w_bytes = pe_w.second,
        .patch_embed_proj_b = pe_b.first,
        .pos_embed_w = pos_w.first,
        .pos_embed_w_bytes = pos_w.second,
    };

    src.layers.reserve(cfg.num_layers);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const uint64_t l_off = cfg.layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = cfg.layer_sizes[static_cast<size_t>(l)];
        src.layers.push_back(QwenEncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });
        const std::string p = std::format("model.visual.blocks.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) {
            const auto [abs_off, sz] =
                require_qwen_vis_tensor(opened.index, p + std::string(suffix), sec_bytes, shape);
            if (abs_off < l_off || (abs_off - l_off) + sz > l_sz) {
                throw BenchError(
                    std::format("qwen_vit tensor '{}{}' outside block {} blob", p, suffix, l));
            }
            const auto rel = static_cast<size_t>(abs_off - l_off);
            if (l == 0U) {
                slot_off = rel;
            } else if (slot_off != rel) {
                throw BenchError(
                    std::format("qwen_vit block {} relative offset mismatch for '{}'", l, suffix));
            }
        };
        auto& bo = src.block_offsets;
        check_rel("norm1.weight", e_shape, bo.norm1_w);
        check_rel("norm1.bias", e_shape, bo.norm1_b);
        check_rel("attn.qkv.weight", qkv_w_shape, bo.qkv_w);
        check_rel("attn.qkv.bias", qkv_b_shape, bo.qkv_b);
        check_rel("attn.proj.weight", ee_shape, bo.proj_w);
        check_rel("attn.proj.bias", e_shape, bo.proj_b);
        check_rel("norm2.weight", e_shape, bo.norm2_w);
        check_rel("norm2.bias", e_shape, bo.norm2_b);
        check_rel("mlp.linear_fc1.weight", fc1_w_shape, bo.mlp_fc1_w);
        check_rel("mlp.linear_fc1.bias", fc1_b_shape, bo.mlp_fc1_b);
        check_rel("mlp.linear_fc2.weight", fc2_w_shape, bo.mlp_fc2_w);
        check_rel("mlp.linear_fc2.bias", e_shape, bo.mlp_fc2_b);
    }

    src.merger_offset = static_cast<size_t>(cfg.merger_offset);
    src.merger_bytes = static_cast<size_t>(cfg.merger_bytes);
    auto check_m = [&](std::string_view suffix, std::span<const uint64_t> shape, size_t& slot_off) {
        const auto [abs_off, sz] = require_qwen_vis_tensor(
            opened.index, "model.visual.merger." + std::string(suffix), sec_bytes, shape);
        if (abs_off < cfg.merger_offset || (abs_off - cfg.merger_offset) + sz > cfg.merger_bytes) {
            throw BenchError(std::format("qwen_vit merger tensor '{}' outside merger blob", suffix));
        }
        slot_off = static_cast<size_t>(abs_off - cfg.merger_offset);
    };
    check_m("norm.weight", e_shape, src.merger_offsets.norm_w);
    check_m("norm.bias", e_shape, src.merger_offsets.norm_b);
    check_m("linear_fc1.weight", m_fc1_w_shape, src.merger_offsets.fc1_w);
    check_m("linear_fc1.bias", m_fc1_b_shape, src.merger_offsets.fc1_b);
    check_m("linear_fc2.weight", m_fc2_w_shape, src.merger_offsets.fc2_w);
    check_m("linear_fc2.bias", m_fc2_b_shape, src.merger_offsets.fc2_b);

    // Pre-fold Conv3d -> Conv2d HWC [1152, 768] once on load into pinned_folded (leaves .warp
    // untouched).
    const size_t folded_bytes = static_cast<size_t>(cfg.hidden_size) * 3U *
                                static_cast<size_t>(cfg.patch_size) *
                                static_cast<size_t>(cfg.patch_size) * sizeof(__nv_bfloat16);
    out.pinned_folded = unwrap_result(PinnedWarpArena::allocate_unregistered(folded_bytes),
                                      "PinnedWarpArena::allocate_unregistered(folded)");
    warp_check(fold_qwen_patch_embed_weight_host(
                   cfg.hidden_size, cfg.temporal_patch_size, cfg.patch_size,
                   reinterpret_cast<const __nv_bfloat16*>(
                       src.host_base + src.non_layer.patch_embed_proj_w),
                   reinterpret_cast<__nv_bfloat16*>(out.pinned_folded.data())),
               "fold_qwen_patch_embed_weight_host");
    unwrap_result(out.pinned_folded.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(folded)");
    src.folded_patch_embed_host = reinterpret_cast<const __nv_bfloat16*>(out.pinned_folded.data());
    for (const auto r : out.pinned_folded.registered_ranges()) {
        src.folded_patch_embed_host_ranges.push_back(
            QwenPinnedRangeSpan{.base = r.data(), .size = r.size()});
    }

    out.host_src = std::move(src);
    return out;
}

struct SyntheticQwenRgb {
    PinnedWarpArena arena;
    encoders::qwen_vit::QwenVisionImageInput img{};
    uint32_t patches = 0U;
};

[[nodiscard]] SyntheticQwenRgb make_synthetic_square_rgb(uint32_t side_px, uint32_t patch_size) {
    const size_t bytes = static_cast<size_t>(side_px) * static_cast<size_t>(side_px) * 3U;
    SyntheticQwenRgb out{};
    out.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(bytes),
                              "PinnedWarpArena::allocate_unregistered(qwen rgb8)");
    unwrap_result(out.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(qwen rgb8)");
    auto* const p = reinterpret_cast<uint8_t*>(out.arena.data());
    for (size_t i = 0U; i < bytes; ++i) {
        p[i] = static_cast<uint8_t>((i * 131U + 29U) & 0xFFU);
    }
    out.img = encoders::qwen_vit::QwenVisionImageInput{
        .rgb8_host = p,
        .height = side_px,
        .width = side_px,
    };
    out.patches = (side_px / patch_size) * (side_px / patch_size);
    return out;
}

[[nodiscard]] uint32_t side_px_for_patches(uint32_t num_patches, uint32_t patch_size) {
    const auto grid = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(num_patches))));
    if (grid * grid != num_patches) {
        throw BenchError(std::format("patch count {} is not a perfect square", num_patches));
    }
    return grid * patch_size;
}

[[nodiscard]] double compute_qwen_vit_flops(const encoders::qwen_vit::QwenViTConfig& cfg,
                                            uint32_t num_patches) noexcept {
    const double n = static_cast<double>(num_patches);
    const double merge_unit =
        static_cast<double>(cfg.spatial_merge_size) * static_cast<double>(cfg.spatial_merge_size);
    const double m_tok = n / merge_unit;
    const double e = static_cast<double>(cfg.hidden_size);
    const double ffn = static_cast<double>(cfg.intermediate_size);
    const double out_d = static_cast<double>(cfg.out_hidden_size);
    const double merged_dim = e * merge_unit;
    const double patch_k =
        3.0 * static_cast<double>(cfg.patch_size) * static_cast<double>(cfg.patch_size);

    const double patch_flops = 2.0 * n * e * patch_k;
    const double layer_gemm = (2.0 * n * (3.0 * e) * e) + (2.0 * n * e * e) +
                              (2.0 * n * ffn * e) + (2.0 * n * e * ffn);
    const double layer_attn =
        4.0 * static_cast<double>(cfg.num_heads) * static_cast<double>(cfg.head_dim) * n * n;
    const double merger_flops =
        (2.0 * m_tok * merged_dim * merged_dim) + (2.0 * m_tok * out_d * merged_dim);
    return patch_flops + (static_cast<double>(cfg.num_layers) * (layer_gemm + layer_attn)) +
           merger_flops;
}

[[nodiscard]] std::pair<int, int> effective_iters_for_patches(uint32_t num_patches, int warmup,
                                                              int iters) noexcept {
    if (num_patches >= 65536U) {
        return {std::min(warmup, 1), std::min(iters, 3)};
    }
    if (num_patches >= 16384U) {
        return {std::min(warmup, 2), std::min(iters, 10)};
    }
    if (num_patches >= 4096U) {
        return {std::min(warmup, 3), std::min(iters, 20)};
    }
    return {warmup, iters};
}

struct CaseSelection {
    std::vector<std::string> raw;
    bool empty_default = true;
    bool has_embed_file = false;

    [[nodiscard]] bool has_token(std::string_view tok) const noexcept {
        return std::ranges::find(raw, tok) != raw.end();
    }
    [[nodiscard]] bool want_baseline(std::string_view id) const noexcept {
        return empty_default || has_token("baseline") || has_token(id);
    }
    [[nodiscard]] bool want_coexist(std::string_view id) const noexcept {
        return (empty_default && has_embed_file) || has_token("coexist") || has_token(id);
    }
};

void benchmark_patch_rows_micro(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                                const encoders::qwen_vit::QwenViTConfig& cfg,
                                const QwenViTBenchOptions& options, cudaStream_t stream,
                                cudaEvent_t start_ev, cudaEvent_t stop_ev, L2Flush& l2_flush,
                                std::vector<BenchCase>& cases_out) {
    using namespace encoders::qwen_vit;

    constexpr uint32_t kPatches = 65536U;
    const uint32_t side = side_px_for_patches(kPatches, cfg.patch_size);
    const size_t rgb_bytes = static_cast<size_t>(side) * side * 3U;
    const size_t patch_elems = static_cast<size_t>(kPatches) * 3U * cfg.patch_size * cfg.patch_size;

    const ScopedDeviceMem d_rgb(rgb_bytes);
    const ScopedDeviceMem d_out(patch_elems * sizeof(__nv_bfloat16));
    const encoders::qwen_vit::detail::QwenImagePatchDesc h_desc{
        .rgb8_byte_offset = 0ULL,
        .width = static_cast<int32_t>(side),
        .height = static_cast<int32_t>(side),
        .patch_offset = 0,
        .grid_w = static_cast<int32_t>(side / cfg.patch_size),
        .grid_h = static_cast<int32_t>(side / cfg.patch_size),
        .pad0 = 0,
    };
    const ScopedDeviceMem d_desc(sizeof(h_desc));
    cuda_check(cudaMemsetAsync(d_rgb.ptr, 0x5A, rgb_bytes, stream), "memset(d_rgb)");
    cuda_check(cudaMemcpyAsync(d_desc.ptr, &h_desc, sizeof(h_desc), cudaMemcpyHostToDevice, stream),
               "memcpy(d_desc)");
    cuda_check(cudaStreamSynchronize(stream), "sync(patch_rows init)");

    const L1TimingEnv env{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = stream,
        .start_event = start_ev,
        .stop_event = stop_ev,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    CaseTelemetry tel;
    const std::vector<double> samples = measure_timed_case(
        env, true,
        [&]() {
            const PdlScope pdl;
            warp_check(encoders::qwen_vit::detail::launch_qwen_patch_rows_bf16(
                           static_cast<const uint8_t*>(d_rgb.ptr),
                           static_cast<const encoders::qwen_vit::detail::QwenImagePatchDesc*>(d_desc.ptr), 1,
                           static_cast<int>(cfg.patch_size),
                           static_cast<int>(cfg.spatial_merge_size), 0, static_cast<int>(kPatches),
                           static_cast<__nv_bfloat16*>(d_out.ptr), stream),
                       "launch_qwen_patch_rows_bf16");
        },
        tel);
    const BenchStats stats = compute_stats(samples);
    const uint64_t dram_bytes = static_cast<uint64_t>(rgb_bytes) +
                                (static_cast<uint64_t>(patch_elems) * sizeof(__nv_bfloat16));
    BenchCase bc = make_l1_bench_case(kSuiteName, "qwen_patch_rows_65536",
                                      "qwen_patch_rows_latency", "ms", "lower_is_better", stats,
                                      tel, compute_bw_mbu_pct(dram_bytes, stats.p50, roofline));
    bc.extras.emplace("patches", static_cast<uint64_t>(kPatches));
    cases_out.push_back(std::move(bc));
}

struct CoexistContext {
    std::unique_ptr<core::PipelineBRuntime> pipe_b_rt;
    std::unique_ptr<core::EmbedModelFacade> embed_engine;
    std::atomic<uint32_t> pipe_b_pending{0U};
    std::atomic<uint64_t> pipe_a_yields{0ULL};
    std::atomic<uint32_t> pipe_b_active_models{1U};
    std::mutex yield_mu;
    std::condition_variable yield_cv;
};

void run_coexist_case(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                      const LoadedQwenViTSection& vision,
                      const encoders::qwen_vit::QwenViTWeightSource& src,
                      const SyntheticQwenRgb& rgb, std::string_view case_id, ScratchArena& scratch,
                      CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
                      __nv_bfloat16* d_out, cudaStream_t compute_stream, cudaStream_t copy_stream,
                      const QwenViTBenchOptions& bench_opts, CoexistContext& coexist,
                      std::vector<BenchCase>& cases_out) {
    using namespace encoders::qwen_vit;

    constexpr std::array<uint32_t, 2U> kSeqOffsets = {0U, 32U};
    const core::EmbedRunInput embed_in{
        .tokens = kP0UltraEmbedTokens,
        .seq_offsets = kSeqOffsets,
        .media_spans = {},
        .dimensions = 0U,
    };
    std::vector<float> embed_out;
    warp_check(coexist.embed_engine->run_embed(embed_in, embed_out), "embed_engine prime");

    const EncoderPreemptHooks hooks{
        .pipe_b_pending = &coexist.pipe_b_pending,
        .pipe_a_preempt_yields = &coexist.pipe_a_yields,
        .safe_point_pending = nullptr,
        .yield_mu = &coexist.yield_mu,
        .yield_cv = &coexist.yield_cv,
        .pipe_b_active_models = &coexist.pipe_b_active_models,
        .green_ctx_active = (ctx.probe_res.sm_count >= 64U),
        .sm_count = static_cast<int>(ctx.probe_res.sm_count),
    };

    const std::array<QwenVisionImageInput, 1U> imgs{rgb.img};
    std::atomic<bool> stop_vit{false};
    std::atomic<bool> vit_started{false};
    std::atomic<int> vit_err{0};
    std::vector<double> vit_ms_samples;
    QwenViTRunStats last_vit_stats{};
    std::mutex vit_mu;

    const uint64_t yields_before = coexist.pipe_a_yields.load(std::memory_order_acquire);
    BenchSampleWindow window(ctx);

    struct VitThreadGuard {
        std::atomic<bool>& stop;
        std::thread thread;

        VitThreadGuard(std::atomic<bool>& stop_flag, std::thread t) noexcept
            : stop(stop_flag), thread(std::move(t)) {}
        ~VitThreadGuard() noexcept { stop_and_join(); }

        VitThreadGuard(const VitThreadGuard&) = delete;
        VitThreadGuard& operator=(const VitThreadGuard&) = delete;
        VitThreadGuard(VitThreadGuard&&) = delete;
        VitThreadGuard& operator=(VitThreadGuard&&) = delete;

        void stop_and_join() noexcept {
            stop.store(true, std::memory_order_release);
            if (thread.joinable()) {
                thread.join();
            }
        }
    };

    VitThreadGuard vit_guard(
        stop_vit, std::thread([&]() {
            if (cudaSetDevice(bench_opts.device_index) != cudaSuccess) {
                vit_err.store(static_cast<int>(WARP_ERR_CUDA), std::memory_order_release);
                return;
            }
            while (!stop_vit.load(std::memory_order_acquire)) {
                vit_started.store(true, std::memory_order_release);
                QwenViTRunStats st{};
                const auto t0 = std::chrono::steady_clock::now();
                const warp_status_t rc = QwenViT::encode(
                    vision.cfg, src, imgs, d_out, scratch, cublas, cublas_state, compute_stream,
                    copy_stream, &hooks, nullptr, nullptr, &st);
                const auto t1 = std::chrono::steady_clock::now();
                if (rc != WARP_OK) {
                    vit_err.store(static_cast<int>(rc), std::memory_order_release);
                    return;
                }
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const std::scoped_lock lk(vit_mu);
                vit_ms_samples.push_back(ms);
                last_vit_stats = st;
            }
        }));

    while (!vit_started.load(std::memory_order_acquire) &&
           vit_err.load(std::memory_order_acquire) == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    auto probe_p0_once = [&]() -> double {
        coexist.pipe_b_pending.fetch_add(1U, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        const warp_status_t st = coexist.embed_engine->run_embed(embed_in, embed_out);
        const auto t1 = std::chrono::steady_clock::now();
        {
            const std::scoped_lock lk(coexist.yield_mu);
            coexist.pipe_b_pending.fetch_sub(1U, std::memory_order_release);
        }
        coexist.yield_cv.notify_all();
        warp_check(st, "embed_engine::run_embed(coexist)");
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    const int p0_warmup = std::min(bench_opts.warmup, 5);
    for (int i = 0; i < p0_warmup && vit_err.load(std::memory_order_acquire) == 0; ++i) {
        (void)probe_p0_once();
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }

    std::vector<double> p0_samples;
    p0_samples.reserve(static_cast<size_t>(bench_opts.iters));
    for (int i = 0; i < bench_opts.iters && vit_err.load(std::memory_order_acquire) == 0; ++i) {
        p0_samples.push_back(probe_p0_once());
        if (i == 0 || (i + 1) == bench_opts.iters) {
            window.sample_peak();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }

    vit_guard.stop_and_join();

    if (const int err = vit_err.load(std::memory_order_acquire); err != 0) {
        throw BenchError(
            std::format("QwenViT coexist thread failed for '{}' with status {}", case_id, err));
    }

    const CaseTelemetry tel = window.finish();
    const uint64_t yields_delta =
        coexist.pipe_a_yields.load(std::memory_order_acquire) - yields_before;
    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

    BenchCase p0_bc = make_l1_bench_case(kSuiteName, std::format("{}_p0_ultra", case_id),
                                         "p0_ultra_coexist_latency", "ms", "lower_is_better",
                                         compute_stats(p0_samples), tel);
    p0_bc.sla_limit = kP0UltraSlaMs;
    p0_bc.pinned_ram_peak_mib = pinned_mib;
    p0_bc.extras.emplace("patches", static_cast<uint64_t>(rgb.patches));
    p0_bc.extras.emplace("pipe_a_preempt_yields", yields_delta);
    cases_out.push_back(std::move(p0_bc));

    if (!vit_ms_samples.empty()) {
        const BenchStats vstats = compute_stats(vit_ms_samples);
        const double flops = compute_qwen_vit_flops(vision.cfg, rgb.patches);
        BenchCase vit_bc = make_l1_bench_case(
            kSuiteName, std::format("{}_vit", case_id), "qwen_vit_coexist_latency", "ms",
            "lower_is_better", vstats, tel, std::nullopt,
            compute_bf16_mfu_pct(flops, vstats.p50, roofline));
        vit_bc.pinned_ram_peak_mib = pinned_mib;
        vit_bc.extras.emplace("patches", static_cast<uint64_t>(rgb.patches));
        vit_bc.extras.emplace("peak_activation_bytes",
                              static_cast<uint64_t>(last_vit_stats.peak_activation_bytes));
        vit_bc.extras.emplace("borrowed_pages",
                              static_cast<uint64_t>(last_vit_stats.borrowed_pages));
        vit_bc.extras.emplace("yield_count", last_vit_stats.yield_count);
        vit_bc.extras.emplace("measured_vit_passes", static_cast<uint64_t>(vit_ms_samples.size()));
        cases_out.push_back(std::move(vit_bc));
    }
}

} // namespace

BenchResult run_qwen_vit_bench(const QwenViTBenchOptions& options) {
    using namespace encoders::qwen_vit;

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

    const auto parsed_cases = parse_l1_qwen_vit_case_filter(options.case_filter);
    if (!parsed_cases.ok()) {
        throw BenchError(parsed_cases.error);
    }
    const bool has_embed_file = !options.embed_file_path.empty();
    const CaseSelection sel{
        .raw = *parsed_cases.value,
        .empty_default = parsed_cases.value->empty(),
        .has_embed_file = has_embed_file,
    };

    constexpr std::array<std::pair<std::string_view, uint32_t>, 4U> kCoexistCases{{
        {"qwen_vit_coexist_256", 256U},
        {"qwen_vit_coexist_4096", 4096U},
        {"qwen_vit_coexist_16384", 16384U},
        {"qwen_vit_coexist_65536", 65536U},
    }};
    const bool any_coexist = std::ranges::any_of(
        kCoexistCases, [&](const auto& spec) noexcept { return sel.want_coexist(spec.first); });
    if (any_coexist && !has_embed_file) {
        throw BenchError("qwen_vit coexist cases require --embed-file <path.warp>");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    LoadedQwenViTSection vision = load_qwen_vit_section(opened);
    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");

    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const uint64_t reservoir_pages = any_coexist ? 1536ULL : 640ULL;
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = reservoir_pages,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create(qwen_vit)");

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg_comp(quiescer, to_vmm_stream(compute_stream.stream));
    const ScopedStreamRegistration reg_copy(quiescer, to_vmm_stream(copy_stream.stream));

    ScratchArena scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 192ULL * kMiB,
                                            .encoder_region_bytes = 1024ULL * kMiB,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(qwen_vit)");

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_state;
    warp_check(cublas_state.init(CublasLtSession::shared(), static_cast<std::byte*>(cublas_ws.ptr),
                                 cublas_ws.bytes),
               "CublasLtPipelineState::init(qwen_vit)");
    CublasLtExecutor cublas(CublasLtSession::shared());
    warp_check(QwenViT::prepare(vision.cfg, cublas, cublas_state, compute_stream.stream),
               "QwenViT::prepare");

    constexpr size_t kMaxOutTokens = 16384U;
    const ScopedDeviceMem d_out_embeds(kMaxOutTokens *
                                       static_cast<size_t>(vision.cfg.out_hidden_size) *
                                       sizeof(__nv_bfloat16));

    // 0. Microbenchmark qwen_patch_rows_k at 65,536 patches.
    if (sel.want_baseline("qwen_patch_rows_65536")) {
        benchmark_patch_rows_micro(ctx, roofline, vision.cfg, options, compute_stream.stream,
                                   start_event.event, stop_event.event, l2_flush, result.cases);
    }

    // Lazily created synthetic RGB8 images for N in {256, 4096, 16384, 65536}.
    std::optional<SyntheticQwenRgb> rgb_256;
    std::optional<SyntheticQwenRgb> rgb_4096;
    std::optional<SyntheticQwenRgb> rgb_16384;
    std::optional<SyntheticQwenRgb> rgb_65536;
    auto get_rgb = [&](uint32_t patches) -> const SyntheticQwenRgb& {
        auto ensure = [&](std::optional<SyntheticQwenRgb>& slot) -> const SyntheticQwenRgb& {
            if (!slot.has_value()) {
                slot = make_synthetic_square_rgb(side_px_for_patches(patches, vision.cfg.patch_size),
                                                 vision.cfg.patch_size);
            }
            return *slot;
        };
        if (patches == 256U) {
            return ensure(rgb_256);
        }
        if (patches == 4096U) {
            return ensure(rgb_4096);
        }
        if (patches == 16384U) {
            return ensure(rgb_16384);
        }
        return ensure(rgb_65536);
    };

    auto run_standalone = [&](std::string_view id, const QwenViTWeightSource& src,
                              uint32_t num_patches) {
        const SyntheticQwenRgb& rgb = get_rgb(num_patches);
        const std::array<QwenVisionImageInput, 1U> imgs{rgb.img};
        const auto [w_iters, m_iters] =
            effective_iters_for_patches(num_patches, options.warmup, options.iters);

        const L1TimingEnv env{
            .ctx = ctx,
            .l2_flush = l2_flush,
            .stream = compute_stream.stream,
            .start_event = start_event.event,
            .stop_event = stop_event.event,
            .warmup = w_iters,
            .iters = m_iters,
        };

        QwenViTRunStats run_stats{};
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            env, false,
            [&]() {
                warp_check(QwenViT::encode(vision.cfg, src, imgs,
                                           static_cast<__nv_bfloat16*>(d_out_embeds.ptr), scratch,
                                           cublas, cublas_state, compute_stream.stream,
                                           copy_stream.stream, nullptr, nullptr, nullptr,
                                           &run_stats),
                           "QwenViT::encode");
                if (scratch.encoder_mapped_pages() != 0U) {
                    throw BenchError("QwenViT::encode left residual mapped EncoderRegion pages");
                }
            },
            tel);
        const BenchStats bstats = compute_stats(samples);
        const double flops = compute_qwen_vit_flops(vision.cfg, num_patches);
        BenchCase bc = make_l1_bench_case(kSuiteName, std::string(id), "qwen_vit_27l_latency",
                                          "ms", "lower_is_better", bstats, tel, std::nullopt,
                                          compute_bf16_mfu_pct(flops, bstats.p50, roofline));
        bc.pinned_ram_peak_mib =
            static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
        bc.extras.emplace("patches", static_cast<uint64_t>(run_stats.total_patches));
        bc.extras.emplace("merged_tokens", static_cast<uint64_t>(run_stats.total_merged_tokens));
        bc.extras.emplace("peak_activation_bytes",
                          static_cast<uint64_t>(run_stats.peak_activation_bytes));
        bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(run_stats.borrowed_pages));
        bc.extras.emplace("borrow_time_us", run_stats.borrow_time_us);
        bc.extras.emplace("measured_iters", static_cast<uint64_t>(m_iters));
        result.cases.push_back(std::move(bc));
    };

    // 1. VRAM-resident baseline cases (inner scope frees 852 MiB VRAM weights before
    //    EncoderRegion and coexistence cases).
    const bool need_vram =
        sel.want_baseline("qwen_vit_vram_256") || sel.want_baseline("qwen_vit_vram_4096") ||
        sel.want_baseline("qwen_vit_vram_16384") || sel.want_baseline("qwen_vit_vram_65536");

    if (need_vram) {
        CudaDeviceArena vram_weights = unwrap_result(CudaDeviceArena::allocate(vision.pinned.size()),
                                                     "CudaDeviceArena::allocate(qwen_vit vram)");
        CudaDeviceArena vram_folded =
            unwrap_result(CudaDeviceArena::allocate(vision.pinned_folded.size()),
                          "CudaDeviceArena::allocate(qwen_vit folded)");
        const auto vram_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_weights.data()));
        const auto folded_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_folded.data()));
        warp_check(qwen_copy_h2d_async(vram_va, vision.host_src.host_base,
                                       vision.host_src.host_total_bytes,
                                       vision.host_src.pinned_ranges, copy_stream.stream),
                   "qwen_copy_h2d_async(vram)");
        warp_check(qwen_copy_h2d_async(folded_va, vision.pinned_folded.data(),
                                       vision.pinned_folded.size(),
                                       vision.host_src.folded_patch_embed_host_ranges,
                                       copy_stream.stream),
                   "qwen_copy_h2d_async(vram_folded)");
        cuda_check(cudaStreamSynchronize(copy_stream.stream), "sync(qwen_vit vram copy)");

        QwenViTWeightSource vram_src = vision.host_src;
        vram_src.is_vram_resident = true;
        vram_src.vram_base = vram_va;
        vram_src.vram_total_bytes = vram_weights.size();
        vram_src.host_base = nullptr;
        vram_src.host_total_bytes = 0U;
        vram_src.pinned_ranges.clear();
        vram_src.folded_patch_embed_host = nullptr;
        vram_src.folded_patch_embed_host_ranges.clear();
        vram_src.folded_patch_embed_vram =
            reinterpret_cast<const __nv_bfloat16*>(vram_folded.data());

        constexpr std::array<std::pair<std::string_view, uint32_t>, 4U> kVramBaselines{{
            {"qwen_vit_vram_256", 256U},
            {"qwen_vit_vram_4096", 4096U},
            {"qwen_vit_vram_16384", 16384U},
            {"qwen_vit_vram_65536", 65536U},
        }};
        for (const auto& [id, patches] : kVramBaselines) {
            if (sel.want_baseline(id)) {
                run_standalone(id, vram_src, patches);
            }
        }
    }

    // 2. EncoderRegion baseline cases (2-chunk <= 32 MiB N-split PatchMerger overlap).
    constexpr std::array<std::pair<std::string_view, uint32_t>, 4U> kEncBaselines{{
        {"qwen_vit_enc_region_256", 256U},
        {"qwen_vit_enc_region_4096", 4096U},
        {"qwen_vit_enc_region_16384", 16384U},
        {"qwen_vit_enc_region_65536", 65536U},
    }};
    for (const auto& [id, patches] : kEncBaselines) {
        if (sel.want_baseline(id)) {
            run_standalone(id, vision.host_src, patches);
        }
    }

    // 3. Live embeddinggemma-2 B=1 P0-Ultra coexistence cases running locked production
    //    QwenViT::encode cooperative preemption.
    if (any_coexist) {
        CudaGraphsPoolBudget graphs_budget(256ULL * kMiB);
        CoexistContext coexist{};
        const core::PipelineBRuntimeConfig pb_cfg{
            .device_index = options.device_index,
            .reservoir = reservoir.get(),
            .quiescer = &quiescer,
            .graphs_budget = &graphs_budget,
            .encoder_region_scratch = &scratch,
            .green_ctx_partition = nullptr,
            .local_scratch_slab_bytes = 64ULL * kMiB,
            .local_scratch_persistent_bytes = 8ULL * kMiB,
            .cublaslt_workspace_bytes = 0ULL,
        };
        coexist.pipe_b_rt = unwrap_result(core::PipelineBRuntime::create(ctx.probe_res, pb_cfg),
                                          "PipelineBRuntime::create");

        models::embeddinggemma2::EmbeddingGemma2Options emb_opts{};
        emb_opts.model_path = options.embed_file_path;
        emb_opts.runtime = coexist.pipe_b_rt.get();
        emb_opts.max_context_tokens = 2048U;
        emb_opts.max_batch = 8U;
        emb_opts.vision_mode = WARP_VISION_MODE_DISABLED;
        emb_opts.audio_mode = WARP_AUDIO_MODE_DISABLED;
        emb_opts.disable_cuda_graphs = false;
        coexist.embed_engine =
            unwrap_result(models::embeddinggemma2::create_embedding_gemma2_engine(emb_opts),
                          "create_embedding_gemma2_engine");

        for (const auto& [id, patches] : kCoexistCases) {
            if (!sel.want_coexist(id)) {
                continue;
            }
            run_coexist_case(ctx, roofline, vision, vision.host_src, get_rgb(patches), id, scratch,
                             cublas, cublas_state, static_cast<__nv_bfloat16*>(d_out_embeds.ptr),
                             compute_stream.stream, copy_stream.stream, options, coexist,
                             result.cases);
        }
    }

    if (result.cases.empty()) {
        throw BenchError("qwen_vit produced zero benchmark cases");
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
